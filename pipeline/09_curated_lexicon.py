"""Trait scores against the curated bipolar lexicon (lexicon_curated.json), polarity-aware, no LLM.

For every descriptor of every facet pole the templated phrase "a character who is {w}" is embedded with the same bge
model as the bios. Bio units are the clauses from 06_polarity.py (metadata "Key: value" lines excluded; negation kind
known). A clause credits the descriptors it resembles (max-pooled per character); a copular-negated clause credits the
*opposite pole* of the facet instead (the curated antonym), other negated clauses are dropped. Outputs
  trait_scores_cur{,_anilist,_mal}.npy + trait_names_cur.json   word-level z-scores (text experiments: variant traits_cur_c)
  facet_scores.npy + facet_names.json                            per facet: mean(high-pole words) - mean(low-pole words) (bipolar profile)
  signal experiment "lexicon_curated" (facet cards with their words) for review in the Archetypes panel

usage: uv run python pipeline/09_curated_lexicon.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TEMPLATE = "a character who is {}"
LEX = Path(__file__).resolve().parent / "lexicon_curated.json"


def main() -> None:
    lex = json.loads(LEX.read_text())
    facets = lex["facets"]
    words, facet_of, pole_of = [], [], []
    for f, poles in facets.items():
        for pole in ("high", "low"):
            for w in poles[pole]:
                words.append(w)
                facet_of.append(f)
                pole_of.append(pole)
    facet_names = list(facets)
    fidx = {f: i for i, f in enumerate(facet_names)}
    C.log("curated lexicon: %d facets, %d descriptors", len(facet_names), len(words))
    model = C.embedder()
    D = C.encode(model, [TEMPLATE.format(w) for w in words], 256)
    # opposite-pole routing for negated clauses: equal split over the other pole's words of the same facet
    A = np.zeros((len(words), len(words)), dtype=np.float32)
    for i, (f, p) in enumerate(zip(facet_of, pole_of)):
        others = [j for j, (f2, p2) in enumerate(zip(facet_of, pole_of)) if f2 == f and p2 != p]
        A[i, others] = 1.0 / len(others)

    cl = pl.read_parquet(C.OUT / "clauses.parquet")
    E = np.load(C.OUT / "clause_emb.npy").astype(np.float32)
    cids = C.load_json("char_ids")
    pos = {c: i for i, c in enumerate(cids)}
    owner = np.array([pos.get(c, -1) for c in cl["character_id"].to_list()])
    kind = np.array(cl["neg_kind"].to_list())
    src = np.array(cl["source"].to_list())
    flip = kind == "copula"
    drop = np.isin(kind, ["other", "meta"])
    keep = owner >= 0

    def pooled(mask: np.ndarray) -> np.ndarray:
        out = np.full((len(cids), len(words)), -np.inf, dtype=np.float32)
        idx_all = np.where(mask & keep & ~drop)[0]
        for s in range(0, len(idx_all), 20000):
            idx = idx_all[s : s + 20000]
            sims = E[idx] @ D.T
            f = flip[idx]
            sims[f] = sims[f] @ A
            np.maximum.at(out, owner[idx], sims)
        out[~np.isfinite(out)] = np.nan
        return out

    raw = pooled(np.ones(len(owner), dtype=bool))
    mu, sd = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0) + 1e-6
    z = (raw - mu) / sd
    empty = np.isnan(z).all(1)
    z[empty] = 0.0
    C.save_array("trait_scores_cur", z.astype(np.float32))
    C.save_array("trait_scores_cur_anilist", ((pooled(src == "anilist") - mu) / sd).astype(np.float32))
    C.save_array("trait_scores_cur_mal", ((pooled(src == "mal") - mu) / sd).astype(np.float32))
    C.save_json("trait_names_cur", words)
    # bipolar facet profile
    F = np.zeros((len(cids), len(facet_names)), dtype=np.float32)
    for k, f in enumerate(facet_names):
        hi = [i for i, (ff, p) in enumerate(zip(facet_of, pole_of)) if ff == f and p == "high"]
        lo = [i for i, (ff, p) in enumerate(zip(facet_of, pole_of)) if ff == f and p == "low"]
        F[:, k] = z[:, hi].mean(1) - z[:, lo].mean(1)
    C.save_array("facet_scores", F)
    C.save_json("facet_names", facet_names)
    C.save_json("lexicon_curated_used", {"words": words, "facet": facet_of, "pole": pole_of, "dere_types": lex.get("dere_types", {})})
    C.log("%d characters without usable clause; facet score sd: %s", int(empty.sum()), {f: round(float(F[:, k].std()), 2) for k, f in enumerate(facet_names)})
    cards = []
    for k, f in enumerate(facet_names):
        hi_w = facets[f]["high"]
        lo_w = facets[f]["low"]
        top = np.argsort(-F[:, k])[:20]
        bottom = np.argsort(F[:, k])[:20]
        cards.append({"idx": k, "label": f"{f}: + {hi_w[0]} / − {lo_w[0]}", "keywords": hi_w[:4] + ["¬"] + lo_w[:4],
                      "top_units": [[w, 1.0] for w in hi_w] + [["¬" + w, -1.0] for w in lo_w],
                      "exemplars": [cids[i] for i in top], "exemplars_low": [cids[i] for i in bottom], "mass": round(float(F[:, k].mean()), 3)})
    meta = {"archetypes": cards, "metrics": {"n_facets": len(facet_names), "n_words": len(words), "n_empty": int(empty.sum())},
            "inputs": {"lexicon": str(LEX.relative_to(C.config.PROJECT_ROOT)), "units": "clauses (06_polarity.py), metadata lines excluded, copular negation -> opposite pole"}}
    C.write_experiment("lexicon_curated", "signal", {"facets": len(facet_names)}, meta, {})
    fam = C.famous_ids(cids)
    for n, c in list(fam.items())[:16]:
        i = pos[c]
        o = np.argsort(-np.abs(F[i]))[:4]
        C.log("%-22s %s", n, "  ".join(f"{facet_names[k]}{'+' if F[i, k] > 0 else '-'}{abs(F[i, k]):.2f}" for k in o))


if __name__ == "__main__":
    main()
