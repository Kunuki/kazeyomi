"""Text evidence per facet by natural-language inference (frozen cross-encoder, no LLM).

For every character and every facet of lexicon_curated.json the --topk bio clauses most similar (bge) to the facet's
hypothesis, plus every clause containing a curated word of the facet (up to --cue-cap; column `cue` names the pole), are scored by an NLI cross-encoder against the hypothesis "This character is {high-pole description}.":
  one hypothesis per pole ("This character is {high}." / "This character is {low}."); p_entail of a pole's hypothesis is the
  evidence for that pole. Direction, negation and contrast are read by the classifier itself.
Metadata lines ("Height: 172 cm") are excluded; everything else is a candidate. Resumable in chunks of characters.
Output: data/scratch/dere/evidence_text.parquet with one row per (character, facet, clause).

usage: nohup uv run python -u pipeline/10_evidence_text.py [--topk 4] > data/logs/evidence_text.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

LEX = Path(__file__).resolve().parent / "lexicon_curated.json"
MODELS = {"base": "cross-encoder/nli-deberta-v3-base", "large": "cross-encoder/nli-deberta-v3-large"}
LABELS = ["contradiction", "entailment", "neutral"]
OUT = C.OUT / "evidence_text"


def hypotheses(lex: dict) -> dict[str, dict[str, str]]:
    """Per facet one hypothesis per pole; both are tested by entailment. Contradiction is not used: an unrelated sentence
    'contradicting' a trait statement is not evidence for the opposite trait, entailment of the opposite pole is."""
    # one hypothesis per descriptor, not per comma list: the NLI reads "is eccentric, delusional" as a conjunction and answers
    # neutral when only one holds; a pole's p_entail is the max over its candidates (the means phrase + the first single-word
    # descriptors of the pole)
    out = {}
    for f, v in lex["facets"].items():
        hi = v.get("high_means") or ", ".join(v["high"][:3])
        lo = v.get("low_means") or ", ".join(v["low"][:3])
        def cands(base, words):
            ws = [w for w in words if " " not in w][:3]
            return ([f"This character is {base}."] + [f"This character is {w}." for w in ws if w.lower() not in base.lower()])[:4]
        out[f] = {"high": cands(hi, v["high"]), "low": cands(lo, v["low"])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=6, help="clauses per facet per character by similarity (max over the two pole phrases); each tested against the high- and the low-pole hypothesis")
    ap.add_argument("--cue-cap", type=int, default=6, help="in addition, up to this many clauses that contain a curated word of the facet (either pole) are always tested")
    ap.add_argument("--chunk", type=int, default=400, help="characters per resumable chunk")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--model", default="large", choices=list(MODELS), help="NLI cross-encoder; large removes most of the base model's spurious entailments (14_nli_compare.py)")
    ap.add_argument("--redo-last", action="store_true", help="recompute the last chunk (characters were appended to char_ids)")
    ap.add_argument("--only-chars", default=None, help="comma-separated character_ids: score only these, into evidence_text__chars_<n>/ (rows override the main chunks on merge)")
    ap.add_argument("--merge-only", action="store_true", help="no scoring: re-merge the existing chunk tables into evidence_text.parquet (after a merge-rule change)")
    ap.add_argument("--facets", default=None, help="comma-separated subset of facets (e.g. a facet added to the lexicon): scored for every character into "
                    "evidence_text__<facets>/ and merged into evidence_text.parquet with the main chunks")
    a = ap.parse_args()
    global OUT
    lex = json.loads(LEX.read_text())
    hyp = hypotheses(lex)
    facets = list(hyp)
    if a.facets:
        facets = [f for f in a.facets.split(",") if f in hyp]
        OUT = C.OUT / ("evidence_text__" + "_".join(facets))
    only_chars = {int(x) for x in a.only_chars.split(",")} if a.only_chars else None
    if only_chars:
        OUT = C.OUT / f"evidence_text__chars_{len(only_chars)}_{min(only_chars)}"
        for old in OUT.glob("chunk_*.parquet"):
            old.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    cids = C.load_json("char_ids")
    pos = {c: i for i, c in enumerate(cids)}
    cl = pl.read_parquet(C.OUT / "clauses.parquet").with_row_index("row")
    E = np.load(C.OUT / "clause_emb.npy").astype(np.float32)
    # 2026-11-10: metadata lines that the clause splitter did not mark ("Ability:", "Race: Fair Oni", "Height: 168 cm") took retrieval
    # slots from the sentences that describe the character (Miyuki, Shuna); they stay in the bio, they are just not trait text
    META_LINE = re.compile(r"^\s*[A-Z][A-Za-z0-9 /()'&.-]{0,40}:\s*(?:\S+\s*){0,6}$")
    keep = (cl["neg_kind"] != "meta").to_numpy() & ~np.array([bool(META_LINE.match(t or "")) for t in cl["text"].to_list()])
    owner = np.array([pos.get(c, -1) for c in cl["character_id"].to_list()])
    texts = cl["text"].to_list()
    negated = cl["negated"].to_numpy() if "negated" in cl.columns else np.zeros(cl.height, bool)
    cue_re = {f: {pole: C.cue_regex(lex["facets"][f][pole]) for pole in ("high", "low")} for f in facets}  # hyphen-tolerant ("air-headed")
    src = cl["source"].to_list()
    sidx = cl["sent_idx"].to_list()
    model = C.embedder()
    # retrieval by the better of the two pole phrases (the combined "high or low" sentence diluted both: "young lady ... smart, well-mannered" never reached the wit facet)
    Hm_hi = C.encode(model, [f"This character is {lex['facets'][f].get('high_means', '')}." for f in facets], 32)
    Hm_lo = C.encode(model, [f"This character is {lex['facets'][f].get('low_means', '')}." for f in facets], 32)
    import torch
    from sentence_transformers import CrossEncoder

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    nli = CrossEncoder(MODELS[a.model], device=dev, max_length=192)
    C.log("NLI %s on %s; %d facets; %d usable clauses", MODELS[a.model], dev, len(facets), int((keep & (owner >= 0)).sum()))
    order = np.argsort(owner, kind="stable")
    bounds = np.flatnonzero(np.diff(owner[order])) + 1
    groups = {int(owner[g[0]]): g for g in np.split(order, bounds) if owner[g[0]] >= 0}
    if a.redo_last:
        last = sorted(OUT.glob("chunk_*.parquet"))
        if last:
            last[-1].unlink()
            C.log("redo %s (characters appended to char_ids)", last[-1].name)
    done = {int(p.stem.split("_")[1]) for p in OUT.glob("chunk_*.parquet")}
    for c0 in ([] if a.merge_only else range(0, len(cids), a.chunk)):
        cn = c0 // a.chunk
        if cn in done:
            continue
        pairs, meta, owner, is_list, copy_from = [], [], [], [], []
        for i in range(c0, min(len(cids), c0 + a.chunk)):
            if only_chars and cids[i] not in only_chars:
                continue
            g = groups.get(i)
            if g is None:
                continue
            g = g[keep[g]]
            if len(g) == 0:
                continue
            # 2026-11-11: the AniList and MAL bios often share sentences; a shared sentence took two of the --topk slots and was
            # scored twice (Hinata: six slots, three distinct clauses). Ranking is over distinct texts; the duplicate rows of the
            # other source are emitted with the same probabilities, so every source keeps its rows and the NLI runs once.
            rep_of: dict[int, int] = {}
            first: dict[str, int] = {}
            for r in g:
                k = re.sub(r"\s+", " ", texts[r].strip().lower())
                rep_of[int(r)] = first.setdefault(k, int(r))
            dups: dict[int, list[int]] = {}
            for r, rp in rep_of.items():
                if r != rp:
                    dups.setdefault(rp, []).append(r)
            g_u = np.array([r for r in g if rep_of[int(r)] == int(r)])
            gpos = {int(r): j for j, r in enumerate(g)}
            sims = np.maximum(E[g] @ Hm_hi.T, E[g] @ Hm_lo.T)  # clauses x facets
            for fi, f in enumerate(facets):
                top = list(g_u[np.argsort(-sims[[gpos[int(r)] for r in g_u], fi])[: a.topk]])
                cue_of: dict[int, str] = {}
                for r in g_u:  # curated words of either pole: the clause is tested whatever its similarity rank
                    hh, hl = bool(cue_re[f]["high"].search(texts[r])), bool(cue_re[f]["low"].search(texts[r]))
                    hit = "both" if hh and hl else "high" if hh else "low" if hl else ""  # a type name ("tsundere") is a cue for both poles
                    if hit:
                        cue_of[int(r)] = hit
                extra = [r for r in sorted(cue_of, key=lambda r: -sims[gpos[r], fi]) if r not in set(top)][: a.cue_cap]
                for r in top + extra:
                    for pole in ("high", "low"):
                        meta.append((cids[i], f, int(r), src[r], int(sidx[r]), float(sims[gpos[int(r)], fi]), pole, cue_of.get(int(r), ""), bool(negated[r]), texts[r]))
                        base = len(meta) - 1
                        for ci, h in enumerate(hyp[f][pole]):
                            pairs.append((texts[r], h))
                            owner.append(base); is_list.append(ci == 0)
                        for d in dups.get(int(r), []):  # same text from the other source: no new pairs, probabilities copied below
                            meta.append((cids[i], f, int(d), src[d], int(sidx[d]), float(sims[gpos[int(r)], fi]), pole, cue_of.get(int(r), ""), bool(negated[d]), texts[d]))
                            copy_from.append((len(meta) - 1, base))
        if not pairs:
            if not only_chars:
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
        for d, b in copy_from:  # duplicate clause of the other bio source
            probs[d] = probs[b]; best1[d] = best1[b]
        df = pl.DataFrame({
            "character_id": [m[0] for m in meta], "facet": [m[1] for m in meta], "clause_row": [m[2] for m in meta], "source": [m[3] for m in meta],
            "sent_idx": [m[4] for m in meta], "sim": [round(m[5], 4) for m in meta], "text": [m[9] for m in meta], "pole": [m[6] for m in meta],
            "cue": [m[7] for m in meta], "negated": [m[8] for m in meta],
            "p_contra": probs[:, 0].round(4), "p_entail": probs[:, 1].round(4), "p_neutral": probs[:, 2].round(4), "p_entail_max": best1.round(4),
        })
        df.write_parquet(OUT / f"chunk_{cn:04d}.parquet")
        C.log("evidence chunk %d: %d pairs (%d entailed, %d contradicted at p>0.5) | characters %d/%d", cn, len(meta),
              int((probs[:, 1] > 0.5).sum()), int((probs[:, 0] > 0.5).sum()), min(len(cids), c0 + a.chunk), len(cids))
    # subset runs override the main chunks and each other in the order they were RUN (newest chunk mtime), not by name: sorting by
    # name had let evidence_text__chars_71_223 (older) override evidence_text__chars_708_21 for the characters in both
    dirs = [C.OUT / "evidence_text"] + sorted((d for d in C.OUT.glob("evidence_text__*") if d.is_dir()), key=lambda d: max((f.stat().st_mtime for f in d.glob("chunk_*.parquet")), default=0))
    parts = [pl.read_parquet(p) for d in dirs for p in sorted(d.glob("chunk_*.parquet"))]
    parts = [p for p in parts if p.height and "facet" in p.columns]
    # 2026-11-11: a later run replaces all rows of the (character, facet) cells it scored. The earlier key
    # (character_id, facet, clause_row, pole) kept old rows whose clause positions had changed (07_refresh_texts.py shifts the
    # clause table), so 1,708 characters carried every clause twice after chain 43.
    main_df = parts[0] if parts else pl.DataFrame({"character_id": []})
    n_main = sum(1 for d in dirs[:1] for _ in sorted(d.glob("chunk_*.parquet")))
    acc = pl.concat(parts[:n_main], how="diagonal_relaxed") if n_main else main_df.head(0)
    for part in parts[n_main:]:
        # override at (character, facet) level: a --only-chars run carries all facets of its characters, a --facets run one facet
        # of every character; either way the later run owns exactly the (character, facet) cells it scored
        cells = part.select("character_id", "facet").unique().with_columns(pl.lit(True).alias("_new"))
        acc = acc.join(cells, on=["character_id", "facet"], how="left").filter(pl.col("_new").is_null()).drop("_new")
        acc = pl.concat([acc, part], how="diagonal_relaxed")
    all_df = acc.unique(subset=["character_id", "facet", "source", "pole", "text"], keep="last", maintain_order=True)
    all_df = all_df.filter(pl.col("facet").is_in(list(hyp)))  # facets removed from the lexicon drop out
    all_df.write_parquet(C.OUT / "evidence_text.parquet")
    if only_chars:
        record_rescored(only_chars)
    C.log("evidence_text.parquet: %d rows, %d characters; entailed %d, contradicted %d (p>0.5)", all_df.height, all_df["character_id"].n_unique(),
          int((all_df["p_entail"] > 0.5).sum()), int((all_df["p_contra"] > 0.5).sum()))


def record_rescored(ids: set[int], kind: str = "text") -> None:
    """Append the characters scored with the per-descriptor hypotheses to data/scratch/dere/rescored.json (UI badge)."""
    import json as _json
    p = C.OUT / "rescored.json"
    d = _json.loads(p.read_text()) if p.exists() else {}
    cur = set(d.get(kind, []))
    d[kind] = sorted(cur | set(int(x) for x in ids))
    p.write_text(_json.dumps(d))


if __name__ == "__main__":
    main()
