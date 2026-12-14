"""Train the image -> profile reader (the one combined model) and write its weights.

Input: the WD-EVA02 tagger's embedding of one picture (1024 values). Output: 56 personality poles, 16 dere types, the loli scale
(73 values in 0..1), one hidden layer. Targets are the locked fused results of the picture's character; every solo, identity-checked
picture of a character is a training example, weighted so that every character counts the same. Three settings are tried, the one
with the best validation score (which-pole AUC + dere AUC, validation franchises) is kept; the test franchises are only scored.

Written to experiments/image_profile/weights/:
  reader.safetensors   the weights (hidden layer, output layer, input mean / spread)
  reader.json          output names, display names, how reliable each output is (AUC on held-out franchises, one picture per
                       character), the spread of the outputs over held-out pictures (for "higher than x % of pictures"), scores

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/image_profile/train_reader.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import ip_common as K  # noqa: E402

WEIGHTS = Path(__file__).resolve().parent / "weights"
CONFIGS = [
    {"hidden": 1024, "dropout": 0.6, "wd": 0.1, "lr": 1e-4},
    {"hidden": 1024, "dropout": 0.5, "wd": 0.01, "lr": 3e-4},
    {"hidden": 512, "dropout": 0.5, "wd": 0.001, "lr": 3e-4},
]
DRAWS = 5


def log(msg: str, *args) -> None:
    print(time.strftime("%H:%M:%S"), msg % args if args else msg, flush=True)


def weights_per_picture(owner: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(owner, return_inverse=True, return_counts=True)
    return (1.0 / cnt[inv]).astype(np.float32)


def one_per_character(owner: np.ndarray, rng) -> np.ndarray:
    order = rng.permutation(len(owner))
    return order[np.unique(owner[order], return_index=True)[1]]


class Scorer:
    """Scores for rows of predictions P against the truth Y of the same rows (one row per picture)."""

    def __init__(self, names: list[str], kinds: list[str], facets: list[str]):
        self.names, self.kinds, self.facets = names, kinds, facets
        self.hi = [names.index(f"{f}_high") for f in facets]
        self.lo = [names.index(f"{f}_low") for f in facets]
        self.dj = [j for j, k in enumerate(kinds) if k == "dere"]
        self.lj = names.index("loli_p")

    def per_output(self, P, Y) -> dict[str, float]:
        out = {}
        for j, (n, k) in enumerate(zip(self.names, self.kinds)):
            if k == "loli":
                continue
            pos, neg = K.classes(Y[:, j], k)
            if pos.sum() >= K.MIN_POS and neg.sum() >= K.MIN_POS:
                out[n] = K.auc(P[:, j], pos, neg)
        return out

    def summary(self, P, Y, M, reviewer: np.ndarray | None = None) -> dict[str, float]:
        per = self.per_output(P, Y)
        pol = []
        for h, lo in zip(self.hi, self.lo):
            pos = (Y[:, h] >= K.PRONOUNCED) & (Y[:, lo] == 0)
            neg = (Y[:, lo] >= K.PRONOUNCED) & (Y[:, h] == 0)
            if pos.sum() >= K.MIN_POS and neg.sum() >= K.MIN_POS:
                pol.append(K.auc(P[:, h] - P[:, lo], pos, neg))
        D, Q = Y[:, self.dj], P[:, self.dj]
        ok = D.max(1) > 0
        truth = D[ok].argmax(1)
        order = np.argsort(-Q[ok], axis=1, kind="stable")
        y, m = Y[:, self.lj], M[:, self.lj] > 0
        r = {"which_pole_auc": float(np.mean(pol)),
             "pronounced_auc": float(np.mean([v for n, v in per.items() if not n.startswith("dere_")])),
             "dere_auc": float(np.mean([v for n, v in per.items() if n.startswith("dere_")])),
             "top1": float((order[:, 0] == truth).mean()), "top3": float((order[:, :3] == truth[:, None]).any(1).mean()),
             "top1_guess_most_common": float((truth == np.bincount(truth).argmax()).mean()),
             "loli_vs_locked_call": K.auc(P[:, self.lj], (y >= 0.8) & m, (y < 0.2) & m)}
        if reviewer is not None and ((reviewer == 1).sum() >= 5 and (reviewer == 0).sum() >= 5):
            r["loli_vs_reviewer"] = K.auc(P[:, self.lj], reviewer == 1, reviewer == 0)
        return r


def main() -> None:
    from safetensors.numpy import save_file

    labels = pl.read_parquet(K.LABELS).sort("character_id")
    pics = K.usable_pictures()
    X = K.load_embeddings(pics)
    owner, split = pics["character_id"].to_numpy(), pics["split"].to_numpy()
    tr, va, te = split == "train", split == "validation", split == "test"
    T = K.build_targets(labels, "full")
    rows = np.searchsorted(T.cids, owner)
    Y, M = T.Y[rows], T.M[rows]
    facets = K.facet_names(labels)
    S = Scorer(T.names, T.kinds, facets)
    w = np.zeros(len(X), np.float32)
    for m in (tr, va):
        w[m] = weights_per_picture(owner[m])
    log("pictures: train %d, validation %d, test %d; characters: train %d, test %d", tr.sum(), va.sum(), te.sum(),
        len(np.unique(owner[tr])), len(np.unique(owner[te])))

    best = None
    for cfg in CONFIGS:
        fit = K.train_head(X[tr], Y[tr], M[tr], w[tr], cfg, X[va], Y[va], M[va], w[va], epochs=80, patience=6)
        s = S.summary(K.predict(fit, X[va]), Y[va], M[va])
        log("setting %s: %d passes, validation which-pole %.4f, dere %.4f", json.dumps(cfg), fit.epochs, s["which_pole_auc"], s["dere_auc"])
        if best is None or s["which_pole_auc"] + s["dere_auc"] > best[0]:
            best = (s["which_pole_auc"] + s["dere_auc"], fit)
    fit = best[1]

    # held-out franchises: one random picture per character, DRAWS draws
    con = sqlite3.connect(f"file:{K.ROOT / 'results' / 'kazeyomi.sqlite'}?mode=ro", uri=True)
    rv = dict(con.execute("SELECT character_id, loli_like FROM reviewer_design_label").fetchall())
    ti = np.flatnonzero(te)
    P = K.predict(fit, X[ti])
    rev = np.array([rv.get(int(c), -1) for c in owner[ti]])
    rng = np.random.default_rng(K.SEED)
    acc, per = {}, {}
    for _ in range(DRAWS):
        p = one_per_character(owner[ti], rng)
        for k, v in S.summary(P[p], Y[ti][p], M[ti][p], rev[p]).items():
            acc.setdefault(k, []).append(v)
        for k, v in S.per_output(P[p], Y[ti][p]).items():
            per.setdefault(k, []).append(v)
    scores = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}
    reliability = {k: round(float(np.mean(v)), 4) for k, v in per.items() if len(v) == DRAWS}
    reliability["loli_p"] = scores.get("loli_vs_reviewer", scores["loli_vs_locked_call"])
    log("held-out franchises, one picture per character: %s", json.dumps(scores))

    # spread of the outputs over held-out pictures (101 quantiles), per output and per facet (high - low)
    grid = np.linspace(0, 1, 101)
    quant = {n: np.round(np.quantile(P[:, j], grid), 4).tolist() for j, n in enumerate(T.names)}
    for f, h, lo in zip(facets, S.hi, S.lo):
        quant[f] = np.round(np.quantile(P[:, h] - P[:, lo], grid), 4).tolist()

    # naming the dere type that stands out most against the typical picture (highest rank), instead of the highest raw score
    Q = np.stack([np.interp(P[:, j], quant[T.names[j]], grid) for j in S.dj], 1)
    rng = np.random.default_rng(K.SEED)
    t1, t3 = [], []
    for _ in range(DRAWS):
        p = one_per_character(owner[ti], rng)
        D = Y[ti][p][:, S.dj]
        ok = D.max(1) > 0
        order = np.argsort(-Q[p][ok], axis=1, kind="stable")
        t1.append((order[:, 0] == D[ok].argmax(1)).mean())
        t3.append((order[:, :3] == D[ok].argmax(1)[:, None]).any(1).mean())
    scores["top1_standout"], scores["top3_standout"] = round(float(np.mean(t1)), 4), round(float(np.mean(t3)), 4)

    disp = K.pole_display(facets)
    types = list(K.dere_types())
    WEIGHTS.mkdir(exist_ok=True)
    st = {k: v.numpy() for k, v in fit.state.items()}
    save_file({"hidden.weight": st["1.weight"], "hidden.bias": st["1.bias"], "out.weight": st["4.weight"], "out.bias": st["4.bias"],
               "input.mean": fit.mu, "input.spread": fit.sd}, str(WEIGHTS / "reader.safetensors"))
    card = {
        "model": "KazeYomi image -> profile reader (combined model)",
        "trained": time.strftime("%Y-%m-%d"),
        "input": "WD-EVA02 tagger (SmilingWolf/wd-eva02-large-tagger-v3) pre-logits of one picture: white background, padded to a square, 448 px, BGR, -1..1",
        "layers": "standardise -> linear 1024 -> GELU -> linear 73 -> sigmoid",
        "setting": fit.config, "passes": int(fit.epochs),
        "pictures": {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
        "characters": {"train": int(len(np.unique(owner[tr]))), "validation": int(len(np.unique(owner[va]))), "test": int(len(np.unique(owner[te])))},
        "outputs": T.names,
        "facets": [{"key": f, "low": disp[f"{f}_low"], "high": disp[f"{f}_high"]} for f in facets],
        "dere_types": [{"key": f"dere_{K.col_safe(t)}", "name": t} for t in types],
        "scores": scores,
        "reliability": reliability,
        "quantiles": quant,
    }
    (WEIGHTS / "reader.json").write_text(json.dumps(card, indent=1))
    log("wrote %s and reader.json", WEIGHTS / "reader.safetensors")


if __name__ == "__main__":
    main()
