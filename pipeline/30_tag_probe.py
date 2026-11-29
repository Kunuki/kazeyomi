"""Design A, step 1: predict a text-derived archetype vector from per-image Danbooru tags (no image model needed).

For each character, the mean tag profile of its Danbooru official_art images and, separately, of its fan_art images
(and fancaps screenshots' auto-tags) is built from image.tags_json. A sparse linear probe (RidgeCV) maps each
profile to the archetype memberships of a chosen text experiment; out-of-fold R^2 per archetype per source says how
much of the text-personality is visible in design (official) vs perception (fan). Coefficients name the visual
predictors ("twintails -> A3"). Results are written as experiment "<text_exp>__tags" (kind image_probe).

usage: uv run python pipeline/30_tag_probe.py --exp aa_bio_embed_k8 [--min-images 3] [--min-df 20]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import db  # noqa: E402

SOURCES = {"official": ("danbooru", "official_art"), "fan": ("danbooru", "fan_art"), "screen": ("fancaps", "screenshot")}


def load_text_experiment(name: str) -> tuple[list[int], np.ndarray, dict]:
    con = sqlite3.connect(f"file:{C.EXP_DB}?mode=ro", uri=True)
    meta = json.loads(con.execute("SELECT meta_json FROM experiment WHERE name=?", (name,)).fetchone()[0])
    rows = con.execute("SELECT character_id, payload_json FROM result WHERE experiment=?", (name,)).fetchall()
    con.close()
    cids = [r[0] for r in rows]
    W = np.array([json.loads(r[1])["w"] for r in rows], dtype=np.float64)
    return cids, W, meta


def tag_profiles(cids: list[int], source: str, kind: str, min_images: int, min_df: int, max_tags: int = 1200):
    """Mean binary tag profile per character over its images of (source, kind). Returns (X csr, kept_idx, vocab)."""
    from collections import Counter

    per: dict[int, Counter] = {}
    n_img: Counter = Counter()
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(
            f"SELECT character_id, tags_json FROM image WHERE source=? AND kind=? AND tags_json IS NOT NULL AND character_id IN ({q})",
            (source, kind, *chunk),
        ):
            try:
                tags = json.loads(r["tags_json"]).get("general") or ""
            except Exception:
                continue
            toks = set(tags.split()) if isinstance(tags, str) else set(tags)
            if not toks:
                continue
            n_img[r["character_id"]] += 1
            per.setdefault(r["character_id"], Counter()).update(toks)
    kept = [i for i, c in enumerate(cids) if n_img[c] >= min_images]
    df: Counter = Counter()
    for i in kept:
        df.update(per[cids[i]].keys())
    vocab = sorted(t for t, d in df.items() if d >= min_df and not t.startswith(("1girl", "1boy", "solo", "highres", "absurdres", "commentary")))
    if len(vocab) > max_tags:  # keep the most widespread tags; dense ridge over many thousands of tags is too slow
        vocab = sorted(sorted(vocab, key=lambda t: -df[t])[:max_tags])
    vi = {t: j for j, t in enumerate(vocab)}
    rows, cols, vals = [], [], []
    for r_i, i in enumerate(kept):
        c = cids[i]
        for t, n in per[c].items():
            j = vi.get(t)
            if j is not None:
                rows.append(r_i)
                cols.append(j)
                vals.append(n / n_img[c])
    X = sp.csr_matrix((vals, (rows, cols)), shape=(len(kept), len(vocab)))
    return X, np.array(kept), vocab, {cids[i]: n_img[cids[i]] for i in kept}


def probe(X, Y, folds: int = 5, seed: int = 0):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold

    Xd = X.toarray() if sp.issparse(X) else X
    Xd = (Xd - Xd.mean(0)) / (Xd.std(0) + 1e-9)
    pred = np.zeros_like(Y)
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(Xd):
        m = RidgeCV(alphas=(1, 10, 100, 1000, 10000)).fit(Xd[tr], Y[tr])
        pred[te] = m.predict(Xd[te])
    r2 = 1 - ((Y - pred) ** 2).sum(0) / (((Y - Y.mean(0)) ** 2).sum(0) + 1e-12)
    full = RidgeCV(alphas=(1, 10, 100, 1000, 10000)).fit(Xd, Y)
    return r2, pred, full.coef_  # coef: k x V


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--min-images", type=int, default=3)
    ap.add_argument("--min-df", type=int, default=20)
    a = ap.parse_args()
    cids, W, meta = load_text_experiment(a.exp)
    k = W.shape[1]
    C.log("text experiment %s: %d characters, k=%d", a.exp, len(cids), k)

    results: dict[str, dict] = {}
    per_char: dict[int, dict] = {c: {"w": [round(float(x), 4) for x in W[i]], "extra": {}} for i, c in enumerate(cids)}
    coefs_out: dict[str, list] = {}
    for src, (source, kind) in SOURCES.items():
        X, kept, vocab, n_img = tag_profiles(cids, source, kind, a.min_images, a.min_df)
        if len(kept) < 200:
            C.log("%s: only %d characters with >=%d tagged images; skipped", src, len(kept), a.min_images)
            continue
        Y = W[kept]
        r2, pred, coef = probe(X, Y)
        # chance level: shuffled targets
        rng = np.random.default_rng(0)
        r2_null, _, _ = probe(X, Y[rng.permutation(len(Y))], folds=3)
        results[src] = {"n_characters": int(len(kept)), "n_tags": len(vocab), "r2": [round(float(x), 3) for x in r2],
                        "r2_mean": round(float(r2.mean()), 3), "r2_null_mean": round(float(r2_null.mean()), 3)}
        C.log("%s: n=%d tags=%d  R2 per archetype %s  mean %.3f (null %.3f)", src, len(kept), len(vocab),
              np.round(r2, 3).tolist(), r2.mean(), r2_null.mean())
        top = []
        for j in range(k):
            order = np.argsort(-coef[j])[:12]
            neg = np.argsort(coef[j])[:6]
            top.append({"archetype": j, "pos": [[vocab[t], round(float(coef[j][t]), 4)] for t in order],
                        "neg": [[vocab[t], round(float(coef[j][t]), 4)] for t in neg]})
            C.log("  A%d <- %s", j, ", ".join(vocab[t] for t in order[:8]))
        coefs_out[src] = top
        for r_i, i in enumerate(kept):
            per_char[cids[i]]["extra"][f"w_{src}"] = [round(float(x), 4) for x in np.clip(pred[r_i], 0, None) / max(np.clip(pred[r_i], 0, None).sum(), 1e-9)]
            per_char[cids[i]]["extra"][f"n_{src}"] = n_img[cids[i]]

    # perception gap: cosine distance between official- and fan-predicted vectors
    gaps = []
    for c, p in per_char.items():
        wo, wf = p["extra"].get("w_official"), p["extra"].get("w_fan")
        if wo and wf:
            wo, wf = np.array(wo), np.array(wf)
            g = 1 - float(wo @ wf / (np.linalg.norm(wo) * np.linalg.norm(wf) + 1e-9))
            p["extra"]["gap_official_fan"] = round(g, 4)
            gaps.append(g)
    if gaps:
        results["gap_official_fan_mean"] = round(float(np.mean(gaps)), 4)

    # official+fan concatenated vs each alone (independence of the two lines of evidence)
    name = f"{a.exp}__tags"
    exp_meta = {"archetypes": meta["archetypes"], "metrics": results, "visual_predictors": coefs_out,
                "inputs": {"text_experiment": a.exp, "sources": list(SOURCES)}}
    C.write_experiment(name, "image_probe", {"text_experiment": a.exp, "min_images": a.min_images, "min_df": a.min_df}, exp_meta, per_char)


if __name__ == "__main__":
    main()
