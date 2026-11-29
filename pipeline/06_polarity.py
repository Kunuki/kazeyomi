"""Polarity-aware trait scores: clause splitting + dependency-parsed negation + WordNet antonyms (no LLM).

Sentence-to-descriptor similarity reads the topic of a sentence, not its direction ("she isn't harsh" scores high on
harsh). This script (1) splits every bio sentence into clauses at contrast cues (but, however, although, though, yet,
whereas, while, instead, ';'), (2) marks a clause as negated when spaCy finds a `neg` dependency or a lexical negator
(never, hardly, without, lack ...) inside it, (3) embeds clauses with the same bge model, and (4) scores descriptors per
clause: a positive clause credits the descriptors it resembles; a negated clause credits their WordNet antonyms that are
in the lexicon (and nothing else). Max-pooling over clauses per character gives
  trait_scores_adj_cl*   clause-level, polarity ignored (isolates the effect of clause splitting)
  trait_scores_adj_pol*  clause-level with negation flips
plus the *_sel_* subsets, clauses.parquet / clause_emb.npy for evidence quoting, and polarity_stats.json.

usage: uv run python pipeline/06_polarity.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TEMPLATE = "a character who is {}"
CONTRAST = {"but", "however", "although", "though", "yet", "whereas", "while", "instead", "nevertheless", "nonetheless"}
META_LINE = re.compile(r"^\s*[A-Z][\w'’ /().-]{0,30}:\s")  # "Height: 172 cm", "Age: Unknown", "Hero Name: ..." (kept for parsing, not for traits)
NEGATORS = {"never", "nothing", "nobody", "none", "hardly", "rarely", "seldom", "barely", "without", "lack", "neither", "nor", "cannot"}


def antonym_map(words: list[str]) -> dict[int, list[int]]:
    """descriptor index -> indices of its antonyms within the lexicon (WordNet adjective antonyms, both directions,
    plus un-/in-/dis-/im- prefix pairs that exist in the lexicon)."""
    import nltk

    try:
        from nltk.corpus import wordnet as wn

        wn.synsets("kind")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        from nltk.corpus import wordnet as wn
    pos = {w: i for i, w in enumerate(words)}
    pairs: set[tuple[int, int]] = set()
    for w, i in pos.items():
        for s in wn.synsets(w, pos=wn.ADJ) + wn.synsets(w, pos=wn.ADJ_SAT):
            for lem in s.lemmas():
                if lem.name().lower() != w:
                    continue
                for ant in lem.antonyms():
                    a = ant.name().lower().replace("_", " ")
                    if a in pos:
                        pairs.add((i, pos[a]))
                        pairs.add((pos[a], i))
        for pre in ("un", "in", "dis", "im", "non"):
            if w.startswith(pre) and w[len(pre):] in pos:
                pairs.add((i, pos[w[len(pre):]]))
                pairs.add((pos[w[len(pre):]], i))
    out: dict[int, list[int]] = {}
    for i, j in sorted(pairs):
        out.setdefault(i, []).append(j)
    return out


COPULA = {"be", "seem", "appear", "become", "look", "act", "remain", "stay", "feel", "sound", "get", "grow", "turn"}


def negation_kind(toks, doc) -> str | None:
    """None (affirmative), 'copula' (the negation scopes over a predicate adjective: "isn't harsh", "never seems calm",
    "doesn't appear intelligent") or 'other' (a negated verb or noun whose meaning is not a descriptor's: "doesn't
    hesitate", "never heard her speak", "has no interest"). Only 'copula' clauses are flipped to antonyms; 'other' clauses
    are dropped from descriptor scoring because their direction depends on the verb."""
    kind = None
    for t in toks:
        low = t.lemma_.lower()
        hit = False
        if t.dep_ == "neg":
            nxt = doc[t.i + 1] if t.i + 1 < len(doc) else None
            if nxt is not None and nxt.lemma_.lower() == "only":  # "not only X but Y" is not a negation
                continue
            hit = True
        elif low in NEGATORS:
            hit = True
        elif low == "no" and t.head.pos_ != "PROPN" and t.dep_ == "det":
            hit = True
        if not hit:
            continue
        head = t.head
        # climb from an auxiliary ("does", "is") to the content head
        while head.dep_ in ("aux", "auxpass") and head.head is not head:
            head = head.head
        copular = head.lemma_.lower() in COPULA or head.pos_ == "ADJ" or any(c.dep_ in ("acomp", "attr") and c.pos_ == "ADJ" for c in head.children)
        kind = "copula" if copular and kind != "other" else "other" if not copular else kind
    return kind


def split_clauses(doc) -> list[tuple[str, str | None]]:
    """[(clause text, negation kind)] for one parsed sentence."""
    clauses: list[list] = [[]]
    for t in doc:
        if (t.lemma_.lower() in CONTRAST or t.text == ";") and clauses[-1]:
            clauses.append([])
            if t.text == ";":
                continue
        clauses[-1].append(t)
    out = []
    for toks in clauses:
        if not toks:
            continue
        text = "".join(t.text_with_ws for t in toks).strip(" ,;")
        if len(text) >= 3:
            out.append((text, "meta" if META_LINE.match(doc.text) else negation_kind(toks, doc)))
    return out


def main() -> None:
    import spacy

    words = C.load_json("trait_names_adj")
    ants = antonym_map(words)
    C.log("%d adjectives, %d with an antonym in the lexicon, e.g. %s", len(words), len(ants),
          ", ".join(f"{words[i]}->{'/'.join(words[j] for j in js[:2])}" for i, js in list(ants.items())[:8]))
    sent = pl.read_parquet(C.OUT / "sentences.parquet")
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"]) if False else spacy.load("en_core_web_sm", disable=["ner"])
    rows = []
    texts = sent["text"].to_list()
    cids_s = sent["character_id"].to_list()
    srcs = sent["source"].to_list()
    sidx = sent["sent_idx"].to_list()
    for i, doc in enumerate(nlp.pipe(texts, batch_size=256)):
        for ci, (txt, kind) in enumerate(split_clauses(doc)):
            rows.append({"character_id": cids_s[i], "source": srcs[i], "sent_idx": sidx[i], "clause_idx": ci, "text": txt,
                         "negated": kind is not None and kind != "meta", "neg_kind": kind or ""})
        if (i + 1) % 20000 == 0:
            C.log("parsed %d/%d sentences", i + 1, len(texts))
    cl = pl.DataFrame(rows)
    cl.write_parquet(C.OUT / "clauses.parquet")
    n_neg = int(cl["negated"].sum())
    n_cop = int((cl["neg_kind"] == "copula").sum())
    n_meta = int((cl["neg_kind"] == "meta").sum())  # "negated" already excludes metadata lines
    C.log("%d clauses from %d sentences; %d metadata lines (Key: value, excluded from trait scoring); %d negated (%.1f%%), of which %d copular (flipped) and %d other (dropped)",
          cl.height, len(texts), n_meta, n_neg, 100 * n_neg / cl.height, n_cop, n_neg - n_cop)

    model = C.embedder()
    D = C.encode(model, [TEMPLATE.format(w) for w in words], 256)  # adj x 768
    cache = C.OUT / "clause_emb.npy"
    if cache.exists() and np.load(cache, mmap_mode="r").shape[0] == cl.height:
        C.log("reusing cached clause embeddings")
        E = np.load(cache).astype(np.float32)
    else:
        C.log("embedding clauses")
        E = C.encode(model, cl["text"].to_list(), 128)
        np.save(cache, E.astype(np.float16))

    # antonym routing matrix: negated clause similarity to d is credited to d's antonyms (equal split)
    A = np.zeros((len(words), len(words)), dtype=np.float32)
    for i, js in ants.items():
        A[i, js] = 1.0 / len(js)
    cids = C.load_json("char_ids")
    pos = {c: i for i, c in enumerate(cids)}
    owner = np.array([pos.get(c, -1) for c in cl["character_id"].to_list()])
    neg = (cl["neg_kind"] == "copula").to_numpy()
    drop = cl["neg_kind"].is_in(["other", "meta"]).to_numpy()
    src = np.array(cl["source"].to_list())
    keep = owner >= 0

    def pooled(mask: np.ndarray, flip: bool) -> np.ndarray:
        out = np.full((len(cids), len(words)), -np.inf, dtype=np.float32)
        idx_all = np.where(mask & keep)[0]
        for s in range(0, len(idx_all), 20000):
            idx = idx_all[s : s + 20000]
            sims = E[idx] @ D.T
            if flip:
                n = neg[idx]
                sims[n] = sims[n] @ A  # copular negation: route to antonyms, drop the direct reading
                sims[drop[idx]] = -np.inf  # negated verbs/nouns: direction unknown, no descriptor credit
            np.maximum.at(out, owner[idx], sims)
        out[~np.isfinite(out)] = np.nan
        return out

    stats = {"n_sentences": len(texts), "n_clauses": cl.height, "n_meta_lines": n_meta, "n_negated": n_neg, "n_copular": n_cop, "n_with_antonym": len(ants)}
    for tag, flip in (("cl", False), ("pol", True)):
        raw = pooled(np.ones(len(owner), dtype=bool), flip)
        mu, sd = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0) + 1e-6
        z = (raw - mu) / sd
        empty = np.isnan(z).all(1)  # no usable clause at all (only metadata lines / dropped negations): corpus mean
        C.log("%s: %d characters without any usable clause -> z = 0", tag, int(empty.sum()))
        z[empty] = 0.0
        stats[f"n_empty_{tag}"] = int(empty.sum())
        C.save_array(f"trait_scores_adj_{tag}", z.astype(np.float32))
        C.save_array(f"trait_scores_adj_{tag}_anilist", ((pooled(src == "anilist", flip) - mu) / sd).astype(np.float32))
        C.save_array(f"trait_scores_adj_{tag}_mal", ((pooled(src == "mal", flip) - mu) / sd).astype(np.float32))
        C.save_json(f"trait_names_adj_{tag}", words)
        sel = C.load_json("trait_names_adj_sel")
        keep_idx = [words.index(w) for w in sel if w in words]
        for suffix in ("", "_anilist", "_mal"):
            C.save_array(f"trait_scores_adj_sel_{tag}{suffix}", C.load_array(f"trait_scores_adj_{tag}{suffix}")[:, keep_idx])
        C.save_json(f"trait_names_adj_sel_{tag}", [words[j] for j in keep_idx])
    # third variant: sentence-level pooling as in 03, only the metadata lines excluded (isolates the metadata effect
    # from the clause split)
    S_sent = np.load(C.OUT / "sent_emb.npy", mmap_mode="r")
    owner_s = np.array([pos.get(c, -1) for c in sent["character_id"].to_list()])
    src_s = np.array(sent["source"].to_list())
    meta_s = np.array([bool(META_LINE.match(t)) for t in texts])
    keep_s = (owner_s >= 0) & ~meta_s

    def pooled_sent(mask: np.ndarray) -> np.ndarray:
        out = np.full((len(cids), len(words)), -np.inf, dtype=np.float32)
        idx_all = np.where(mask & keep_s)[0]
        for s0 in range(0, len(idx_all), 20000):
            idx = idx_all[s0 : s0 + 20000]
            np.maximum.at(out, owner_s[idx], np.asarray(S_sent[idx], dtype=np.float32) @ D.T)
        out[~np.isfinite(out)] = np.nan
        return out

    raw = pooled_sent(np.ones(len(owner_s), dtype=bool))
    mu, sd = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0) + 1e-6
    z = (raw - mu) / sd
    empty = np.isnan(z).all(1)
    z[empty] = 0.0
    stats["n_empty_sm"] = int(empty.sum())
    C.log("sm (sentence-level, %d metadata sentences excluded): %d characters without usable sentence", int(meta_s.sum()), int(empty.sum()))
    C.save_array("trait_scores_adj_sm", z.astype(np.float32))
    C.save_array("trait_scores_adj_sm_anilist", ((pooled_sent(src_s == "anilist") - mu) / sd).astype(np.float32))
    C.save_array("trait_scores_adj_sm_mal", ((pooled_sent(src_s == "mal") - mu) / sd).astype(np.float32))
    C.save_json("trait_names_adj_sm", words)
    sel = C.load_json("trait_names_adj_sel")
    keep_idx = [words.index(w) for w in sel if w in words]
    for suffix in ("", "_anilist", "_mal"):
        C.save_array(f"trait_scores_adj_sel_sm{suffix}", C.load_array(f"trait_scores_adj_sm{suffix}")[:, keep_idx])
    C.save_json("trait_names_adj_sel_sm", [words[j] for j in keep_idx])

    # effect size: how many characters change their top descriptor because of the flips
    Zc, Zp = C.load_array("trait_scores_adj_cl"), C.load_array("trait_scores_adj_pol")
    top_c, top_p = np.nanargmax(np.nan_to_num(Zc, nan=-9), 1), np.nanargmax(np.nan_to_num(Zp, nan=-9), 1)
    stats["share_top_descriptor_changed"] = round(float((top_c != top_p).mean()), 4)
    stats["mean_abs_z_change"] = round(float(np.nanmean(np.abs(Zc - Zp))), 4)
    fam = C.famous_ids(cids)
    examples = []
    for n, c in fam.items():
        i = pos[c]
        rows_c = cl.filter((pl.col("character_id") == c) & (pl.col("neg_kind") == "copula"))["text"].to_list()
        d = Zp[i] - Zc[i]
        up = [words[j] for j in np.argsort(-d)[:3] if d[j] > 0.3]
        down = [words[j] for j in np.argsort(d)[:3] if d[j] < -0.3]
        examples.append({"name": n, "negated_clauses": rows_c[:3], "up": up, "down": down})
        C.log("%-22s neg clauses %2d | up %-40s | down %s", n, len(rows_c), ", ".join(up), ", ".join(down))
    stats["famous"] = examples
    C.save_json("polarity_stats", stats)
    C.log("stats: %s", {k: v for k, v in stats.items() if k != "famous"})


if __name__ == "__main__":
    main()
