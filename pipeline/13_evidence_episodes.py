"""Episode-summary evidence per facet (time-indexed), by name attribution + NLI entailment. No LLM.

For every anime with episode rows (table `episode`, sources wikipedia / mal) the summaries are split into sentences; a
sentence is attributed to every cast member (top-10k characters of that anime) whose canonical name, name token
(capitalised, >= 3 letters) or alias occurs in it, or (pronoun continuation) it names nobody, opens with She / He / The girl ... and
the previous sentence of the same synopsis named exactly one cast member of a fitting gender (column coref = True). Per character and facet the --topk attributed sentences most similar
to the facet hypothesis are scored by the NLI cross-encoder with the hypothesis "{Name} is {high-pole description}."
(the matched name string is the hypothesis subject so the model picks the right person; sentences naming more than two cast members are
skipped). Both poles are tested by entailment ("{Name} is calm, patient."); contradiction is not used because action
sentences contradict almost any trait statement. Each row keeps the
episode number and its position in the show (0 = first episode, 1 = last), so 11_evidence_fuse.py can compute early
vs late profiles. Resumable per anime chunk. Output: evidence_episodes.parquet.

usage: nohup uv run python -u pipeline/13_evidence_episodes.py [--topk 6] [--limit-anime N] > data/logs/evidence_episodes.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import db  # noqa: E402

LEX = Path(__file__).resolve().parent / "lexicon_curated.json"
MODELS = {"base": "cross-encoder/nli-deberta-v3-base", "large": "cross-encoder/nli-deberta-v3-large"}
OUT = C.OUT / "evidence_episodes"
STOP = {"The", "This", "That", "After", "When", "While", "Before", "Later", "Meanwhile", "However", "With", "During", "Then", "Once", "Despite",
        "Although", "Because", "Since", "Where", "There", "Here", "They", "She", "He", "It", "His", "Her", "Their", "One", "Two", "New", "Old", "Man", "Boy", "Girl",
        "King", "Queen", "Princess", "Prince", "Lord", "Master", "Doctor", "Captain", "Team", "Class", "Day", "Night", "Episode", "Season", "Part", "Light"}


PRON = re.compile(r"^(?:[A-Z][^,.;:]{0,40}, )?(She|He|Her|His|[Tt]he (?:same |young |new )?(?:girl|boy|woman|man))\b")


NEW_ENTITY = re.compile(r"\b(?:a|an|another|some) (?:\w+ ){0,3}(?:girl|boy|woman|man|student|child|stranger)\b", re.I)


def pronoun_female(word: str) -> bool:
    w = word.lower()
    return w in ("she", "her") or w.endswith(("girl", "woman"))


def name_patterns(name: str, aliases: list[str]) -> list[re.Pattern]:
    pats: list[re.Pattern] = []
    full = name.strip()
    if full:
        pats.append(re.compile(r"\b" + re.escape(full) + r"\b"))
        for tok in re.split(r"[\s\-]+", full):
            tok = tok.strip(".,'\"")
            if len(tok) >= 3 and tok[0].isupper() and tok not in STOP:
                pats.append(re.compile(r"(?<![\w'])" + re.escape(tok) + r"(?![\w'])"))
    for a in aliases:
        a = a.strip()
        if len(a) >= 3 and a[0].isupper() and a not in STOP and " " in a or (len(a) >= 5 and a[0].isupper() and a not in STOP):
            pats.append(re.compile(r"\b" + re.escape(a) + r"\b"))
    return pats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=3, help="sentences per facet per character; each is tested against the high- and the low-pole hypothesis")
    ap.add_argument("--cue-cap", type=int, default=3, help="additionally up to this many attributed sentences containing a curated word of the facet")
    ap.add_argument("--limit-anime", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=60, help="anime per resumable chunk")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--model", default="large", choices=list(MODELS), help="NLI cross-encoder; large removes most of the base model's spurious entailments (14_nli_compare.py)")
    ap.add_argument("--focus-first", action="store_true", help="order the anime so the focus shows come first (fresh chunk directory only)")
    ap.add_argument("--redo-focus", action="store_true", help="delete the chunks that contain the focus shows (focus_shows.json) before running, so newly appended cast members are scored")
    ap.add_argument("--facets", default=None, help="comma-separated subset of facets scored into evidence_episodes__<facets>/ and merged with the main chunks")
    ap.add_argument("--only-anime", default=None, help="comma-separated anime_ids: score only these, into evidence_episodes__anime_<ids>/ (rows override the main chunks on merge)")
    ap.add_argument("--no-coref", action="store_true", help="switch off the pronoun / epithet continuation (a sentence naming nobody that starts with She / He / The girl ... inherits the single cast member of the previous sentence)")
    a = ap.parse_args()
    global OUT
    lex = json.loads(LEX.read_text())
    facets = list(lex["facets"])
    if a.facets:
        facets = [f for f in a.facets.split(",") if f in lex["facets"]]
        OUT = C.OUT / ("evidence_episodes__" + "_".join(facets))
    only = {int(x) for x in a.only_anime.split(",")} if a.only_anime else None
    if only:
        tag = "_".join(str(x) for x in sorted(only))
        if len(tag) > 80:  # a long id list exceeds the file-name limit: name the side directory by count and hash
            import hashlib
            tag = f"{len(only)}_{hashlib.md5(tag.encode()).hexdigest()[:8]}"
        OUT = C.OUT / ("evidence_episodes__anime_" + tag)
        for old in OUT.glob("chunk_*.parquet"):
            old.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    means = {f: (v.get("high_means") or ", ".join(v["high"][:3])) for f, v in lex["facets"].items()}
    means_low = {f: (v.get("low_means") or ", ".join(v["low"][:3])) for f, v in lex["facets"].items()}
    # one hypothesis per descriptor, not per comma list: the NLI reads "X is eccentric, delusional" as a conjunction and answers
    # neutral when only one holds ("unusual behavior" -> eccentric 1.00, -> "eccentric, delusional" 0.00). Candidates = the
    # means phrase plus the first single-word descriptors of the pole; the pole's p_entail is the max over them.
    def cands(f: str, pole: str) -> list[str]:
        base = means[f] if pole == "high" else means_low[f]
        words = [w for w in lex["facets"][f][pole] if " " not in w][:3]
        out = [base] + [w for w in words if w.lower() not in base.lower()]
        return out[:4]
    cand = {(f, pole): cands(f, pole) for f in facets for pole in ("high", "low")}
    cue_re = {f: {pole: C.cue_regex(lex["facets"][f][pole]) for pole in ("high", "low")} for f in facets}  # hyphen-tolerant ("air-headed")
    cids = C.load_json("char_ids")
    cset = set(cids)
    names = C.names(cids)
    aliases: dict[int, list[str]] = defaultdict(list)
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT character_id, alias FROM character_alias WHERE character_id IN ({q})", tuple(chunk)):
            aliases[r["character_id"]].append(r["alias"])
    gender_of: dict[int, str] = {}
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT character_id, gender FROM character WHERE character_id IN ({q})", tuple(chunk)):
            if r["gender"]:
                gender_of[r["character_id"]] = r["gender"].lower()
    cast: dict[int, list[int]] = defaultdict(list)
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT character_id, anime_id FROM character_anime WHERE character_id IN ({q})", tuple(chunk)):
            cast[r["anime_id"]].append(r["character_id"])
    anime_ids = [r["anime_id"] for r in db.all_rows("SELECT DISTINCT anime_id FROM episode WHERE synopsis IS NOT NULL ORDER BY anime_id")]
    anime_ids = [x for x in anime_ids if cast.get(x)]
    if only:
        anime_ids = [x for x in anime_ids if x in only]
    if a.focus_first:  # focus shows in the first chunks so a partial run already covers them (chunk numbering changes: use on a fresh directory)
        focus = {x for sh in C.focus_shows() for x in sh["anime_ids"]}
        anime_ids = [x for x in anime_ids if x in focus] + [x for x in anime_ids if x not in focus]
    if a.limit_anime:
        anime_ids = anime_ids[: a.limit_anime]
    C.log("%d anime with summaries and top-10k cast", len(anime_ids))
    import spacy
    import torch
    from sentence_transformers import CrossEncoder

    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer", "tagger", "attribute_ruler"])
    nlp.add_pipe("sentencizer")
    model = C.embedder()
    Hm = C.encode(model, [f"This character is {means[f]}." for f in facets], 32)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    nli = CrossEncoder(MODELS[a.model], device=dev, max_length=224)
    if a.redo_focus:
        focus = {x for sh in C.focus_shows() for x in sh["anime_ids"]}
        for c0 in range(0, len(anime_ids), a.chunk):
            if focus & set(anime_ids[c0 : c0 + a.chunk]):
                f = OUT / f"chunk_{c0 // a.chunk:04d}.parquet"
                if f.exists():
                    f.unlink()
                    C.log("redo chunk %d (focus show inside)", c0 // a.chunk)
    done = {int(p.stem.split("_")[1]) for p in OUT.glob("chunk_*.parquet")}
    for c0 in range(0, len(anime_ids), a.chunk):
        cn = c0 // a.chunk
        if cn in done:
            continue
        ids = anime_ids[c0 : c0 + a.chunk]
        q = ",".join("?" * len(ids))
        eps = db.all_rows(f"SELECT anime_id, source, number, synopsis FROM episode WHERE synopsis IS NOT NULL AND anime_id IN ({q}) ORDER BY anime_id, source, number", tuple(ids))
        seen_syn: set[tuple] = set()
        eps = [e for e in eps if not ((e["anime_id"], e["source"], e["synopsis"][:200]) in seen_syn or seen_syn.add((e["anime_id"], e["source"], e["synopsis"][:200])))]
        maxn: dict[tuple[int, str], float] = {}
        for e in eps:
            k = (e["anime_id"], e["source"])
            maxn[k] = max(maxn.get(k, 0.0), e["number"])
        sents: list[dict] = []  # anime_id, source, number, pos, text
        for e, doc in zip(eps, nlp.pipe([e["synopsis"] for e in eps], batch_size=64)):
            mx = maxn[(e["anime_id"], e["source"])]
            for s in doc.sents:
                t = s.text.strip()
                if len(t) >= 20:
                    sents.append({"anime_id": e["anime_id"], "source": e["source"], "number": e["number"], "pos": round(e["number"] / mx, 3) if mx else 0.0, "text": t})
        if not sents:
            pl.DataFrame({"character_id": []}).write_parquet(OUT / f"chunk_{cn:04d}.parquet")
            continue
        E = C.encode(model, [s["text"] for s in sents], 128)
        by_anime: dict[int, list[int]] = defaultdict(list)
        for i, s in enumerate(sents):
            by_anime[s["anime_id"]].append(i)
        pairs, meta, owner, is_list = [], [], [], []
        for aid, rows_i in by_anime.items():
            # which cast members each sentence mentions (surface form kept for the hypothesis subject)
            pats_by_cid = {cid: name_patterns(names.get(cid, ""), aliases.get(cid, [])) for cid in cast[aid]}
            mentions: dict[int, dict[int, str]] = defaultdict(dict)  # sentence -> {cid: matched string}
            for i in rows_i:
                txt = sents[i]["text"]
                for cid, pats in pats_by_cid.items():
                    for p in pats:
                        m = p.search(txt)
                        if m:
                            mentions[i][cid] = m.group(0)
                            break
            # pronoun / epithet continuation (2026-11-10): a sentence that names nobody and opens with She / He / The girl ...
            # inherits the single cast member of the previous sentence of the same synopsis, when the pronoun's gender fits.
            # Shikanoko's first recap calls Noko "the girl" and "she" for a whole paragraph and yielded nothing about her.
            inherited: set[int] = set()
            if not a.no_coref:
                last: dict[tuple, tuple[int, str] | None] = {}
                prev_text: dict[tuple, str] = {}
                for i in rows_i:  # synopsis order: ORDER BY anime_id, source, number, then sentence order
                    key = (sents[i]["source"], sents[i]["number"])
                    if not mentions[i]:
                        m = PRON.match(sents[i]["text"])
                        prev = last.get(key)
                        # an epithet ("The girl ...") after a sentence that introduced an unnamed "a girl" refers to that newcomer,
                        # not to the named character of that sentence (Shikanoko ep 1: "she runs into a girl with antlers. The girl guilts Torako ...")
                        if m and prev is not None and not m.group(1).lower().startswith(("she", "he", "her", "his")) and NEW_ENTITY.search(prev_text.get(key, "")):
                            prev = None
                        prev_text[key] = sents[i]["text"]
                        if m and prev is not None:
                            g = gender_of.get(prev[0])
                            if g not in ("female", "male") or (g == "female") == pronoun_female(m.group(1)):
                                mentions[i][prev[0]] = prev[1]
                                inherited.add(i)
                        if not mentions[i]:
                            if not m:
                                last[key] = None  # a sentence about something else breaks the chain
                            continue
                    prev_text[key] = sents[i]["text"]
                    if len(mentions[i]) == 1:
                        last[key] = next(iter(mentions[i].items()))
                    else:
                        last[key] = None
            for cid in cast[aid]:
                mine = [i for i in rows_i if cid in mentions[i] and len(mentions[i]) <= 2]  # crowded sentences are skipped
                if not mine:
                    continue
                sims = E[mine] @ Hm.T
                for fi, f in enumerate(facets):
                    chosen = list(np.argsort(-sims[:, fi])[: a.topk])
                    cue_of = {}
                    for j, i in enumerate(mine):
                        t = sents[i]["text"]
                        hh, hl = bool(cue_re[f]["high"].search(t)), bool(cue_re[f]["low"].search(t))
                        hit = "both" if hh and hl else "high" if hh else "low" if hl else ""
                        if hit:
                            cue_of[j] = hit
                    chosen += [j for j in sorted(cue_of, key=lambda j: -sims[j, fi]) if j not in set(chosen)][: a.cue_cap]
                    for j in chosen:
                        i = mine[j]
                        subj = mentions[i][cid]
                        for pole in ("high", "low"):  # entailment of each pole; contradiction is not used
                            meta.append((cid, f, aid, sents[i]["source"], sents[i]["number"], sents[i]["pos"], float(sims[j, fi]), sents[i]["text"], pole, cue_of.get(j, ""), i in inherited))
                            for ci, desc in enumerate(cand[(f, pole)]):
                                pairs.append((sents[i]["text"], f"{subj} is {desc}."))
                                owner.append(len(meta) - 1); is_list.append(ci == 0)
        if not pairs:
            pl.DataFrame({"character_id": []}).write_parquet(OUT / f"chunk_{cn:04d}.parquet")
            continue
        raw = np.asarray(nli.predict(pairs, batch_size=a.batch, apply_softmax=True, show_progress_bar=False), dtype=np.float32)
        own = np.asarray(owner)
        # per (clause, pole): a trait needs TWO descriptors of the pole entailed; strength = geometric mean of the two best candidate
        # entailments (one word alone is too loose for this model: "sensitive about her weight" -> warm 0.98; the comma list alone
        # was too strict). The best single candidate is kept as p_entail_max for inspection.
        n_meta = len(meta)
        # monotone rule: the comma-list reading counts exactly as before (candidate 0); single descriptors can only ADD evidence,
        # and only when two of them agree (geometric mean of the two best single-word entailments). Nothing falls below the old run.
        lst = np.zeros(n_meta, dtype=np.float32); best1 = np.zeros(n_meta, dtype=np.float32); best2 = np.zeros(n_meta, dtype=np.float32)
        contra = np.zeros(n_meta, dtype=np.float32); neutral = np.zeros(n_meta, dtype=np.float32)
        isl = np.asarray(is_list)
        for k in range(len(own)):
            o = own[k]; e = raw[k, 1]
            if isl[k]:
                lst[o] = e; contra[o] = raw[k, 0]; neutral[o] = raw[k, 2]
            elif e > best1[o]:
                best2[o] = best1[o]; best1[o] = e
            elif e > best2[o]:
                best2[o] = e
        words = np.sqrt(best1 * best2)
        ent = np.maximum(lst, words)
        probs = np.column_stack([contra, ent, neutral]).astype(np.float32)
        best1 = np.maximum(lst, best1)
        df = pl.DataFrame({
            "character_id": [m[0] for m in meta], "facet": [m[1] for m in meta], "anime_id": [m[2] for m in meta], "source": ["episode_" + m[3] for m in meta],
            "episode": [m[4] for m in meta], "pos": [m[5] for m in meta], "sim": [round(m[6], 4) for m in meta], "text": [m[7][:300] for m in meta],
            "pole": [m[8] for m in meta], "cue": [m[9] for m in meta], "coref": [bool(m[10]) for m in meta], "p_entail": probs[:, 1].round(4), "p_contra": probs[:, 0].round(4), "p_entail_max": best1.round(4),
        })
        df.write_parquet(OUT / f"chunk_{cn:04d}.parquet")
        C.log("episodes chunk %d: %d anime, %d sentences, %d pairs (%d entailed, %d contradicted) | anime %d/%d", cn, len(ids), len(sents), len(pairs),
              int((probs[:, 1] > 0.5).sum()), int((probs[:, 0] > 0.5).sum()), min(len(anime_ids), c0 + a.chunk), len(anime_ids))
    # subset runs override each other in the order they were RUN (newest chunk mtime), not by name (the 11-09 facet-subset run had
    # overridden the 11-10 review-show reruns for its six facets)
    dirs = [C.OUT / "evidence_episodes"] + sorted((d for d in C.OUT.glob("evidence_episodes__*") if d.is_dir()), key=lambda d: max((f.stat().st_mtime for f in d.glob("chunk_*.parquet")), default=0))
    parts = [pl.read_parquet(p) for d in dirs for p in sorted(d.glob("chunk_*.parquet"))]
    parts = [p for p in parts if p.height and "facet" in p.columns]
    if parts:
        all_df = pl.concat(parts, how="diagonal_relaxed").unique(subset=["character_id", "facet", "anime_id", "source", "episode", "text", "pole"], keep="last", maintain_order=True)
        all_df = all_df.filter(pl.col("facet").is_in(list(lex["facets"])))
        all_df.write_parquet(C.OUT / "evidence_episodes.parquet")
        C.log("evidence_episodes.parquet: %d rows, %d characters, %d anime", all_df.height, all_df["character_id"].n_unique(), all_df["anime_id"].n_unique())
        if only:
            record_rescored({c for aid in only for c in cast.get(aid, [])})


def record_rescored(ids: set[int], kind: str = "episodes") -> None:
    """Append the characters scored with the per-descriptor hypotheses to data/scratch/dere/rescored.json (UI badge)."""
    import json as _json
    p = C.OUT / "rescored.json"
    d = _json.loads(p.read_text()) if p.exists() else {}
    cur = set(d.get(kind, []))
    d[kind] = sorted(cur | set(int(x) for x in ids))
    p.write_text(_json.dumps(d))


if __name__ == "__main__":
    main()
