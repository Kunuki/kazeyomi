"""Stage 1 step A: heads on the stored WD-EVA02 picture embeddings that predict the profile (56 poles, 16 dere scores, loli p).

Two target sets, one model each: 'full' (the locked fused results) and 'text' (text-only poles and the dere scores computed from
them; the honest test, see README). The architecture (linear, or one hidden layer) and its regularisation are chosen on the
validation franchises; the test franchises are never read here except to write their per-picture predictions.
Five more runs per target set train the chosen configuration on labels permuted across the training characters (chance).

A documentation head per target set reads from the picture only how well documented a character is (share of poles with any
evidence): the reference for how much of 'pronounced vs absent' a picture gets without reading any trait.
Outputs under data/experiments/image_profile/: models/{full,text}.pt (+ _shuffled_<k>, _documentation), selection.json,
pred_image.parquet (every usable picture, both models), pred_reference.parquet (test pictures: shuffled-label runs, documentation).

usage: uv run python experiments/image_profile/train.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import ip_common as K  # noqa: E402

GRID = [  # linear heads (logistic regression per target) and one hidden layer; lr / epochs fitted to each (early stopping)
    {"hidden": 0, "dropout": 0.0, "wd": 1e-4, "lr": 3e-3},
    {"hidden": 0, "dropout": 0.2, "wd": 1e-2, "lr": 3e-3},
    {"hidden": 0, "dropout": 0.2, "wd": 1e-1, "lr": 3e-3},
    {"hidden": 512, "dropout": 0.25, "wd": 1e-3, "lr": 3e-4},
    {"hidden": 512, "dropout": 0.5, "wd": 1e-3, "lr": 3e-4},
    {"hidden": 512, "dropout": 0.5, "wd": 1e-1, "lr": 3e-4},
    {"hidden": 1024, "dropout": 0.5, "wd": 1e-2, "lr": 3e-4},
    {"hidden": 1024, "dropout": 0.6, "wd": 1e-1, "lr": 1e-4},
]
MIN_POS_VAL = 10
N_PERMUTATIONS = 5


def log(msg: str, *args) -> None:
    print(time.strftime("%H:%M:%S"), msg % args if args else msg, flush=True)


def picture_weights(owner: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(owner, return_inverse=True, return_counts=True)
    return (1.0 / cnt[inv]).astype(np.float32)


def val_score(pred: np.ndarray, owner: np.ndarray, T: K.Targets) -> tuple[float, dict]:
    """Mean per-character AUC over the targets with >= MIN_POS_VAL pronounced validation characters."""
    cids = np.unique(owner)
    P = K.char_mean(pred, owner, cids)
    rows = np.searchsorted(T.cids, cids)
    Y, M = T.Y[rows], T.M[rows]
    aucs = {}
    for j, (name, kind) in enumerate(zip(T.names, T.kinds)):
        y = Y[:, j]
        if kind == "loli":
            pos, neg = (y >= 0.8) & (M[:, j] > 0), (y < 0.2) & (M[:, j] > 0)
        else:
            pos, neg = K.classes(y, kind)
        if pos.sum() >= MIN_POS_VAL and neg.sum() >= MIN_POS_VAL:
            aucs[name] = K.auc(P[:, j], pos, neg)
    return float(np.mean(list(aucs.values()))), aucs


def run(which: str, X: np.ndarray, pics: pl.DataFrame, labels: pl.DataFrame) -> dict:
    T = K.build_targets(labels, which)
    rows = np.searchsorted(T.cids, pics["character_id"].to_numpy())
    assert (T.cids[rows] == pics["character_id"].to_numpy()).all()
    split = pics["split"].to_numpy()
    tr, va = split == "train", split == "validation"
    owner = pics["character_id"].to_numpy()
    grid = []
    best = None
    for cfg in GRID:
        t0 = time.time()
        fit = K.train_head(X[tr], T.Y[rows[tr]], T.M[rows[tr]], picture_weights(owner[tr]), cfg, X[va], T.Y[rows[va]], T.M[rows[va]],
                           picture_weights(owner[va]), epochs=80, patience=6)
        fit.names = T.names
        score, _ = val_score(K.predict(fit, X[va]), owner[va], T)
        rec = {**cfg, "val_mean_auc": round(score, 4), "epochs": fit.epochs, "val_loss": round(min(h["val_loss"] for h in fit.history), 5),
               "seconds": round(time.time() - t0, 1)}
        grid.append(rec)
        log("%s %s", which, rec)
        if best is None or score > best[0]:
            best = (score, fit)
    fit = best[1]
    K.save_fit(fit, K.OUT / "models" / f"{which}.pt")
    # chance reference: the chosen configuration on labels permuted across the training characters, same number of epochs; several
    # permutations, because one permutation's mean AUC varies by a few points (the poles share their pronounced characters)
    tr_chars = np.unique(owner[tr])
    shuffled, sh_val = [], []
    for k in range(N_PERMUTATIONS):
        rng = np.random.default_rng(K.SEED + 1 + k)
        perm = dict(zip(tr_chars.tolist(), rng.permutation(tr_chars).tolist()))
        rows_sh = np.searchsorted(T.cids, np.array([perm[c] for c in owner[tr]]))
        sh = K.train_head(X[tr], T.Y[rows_sh], T.M[rows_sh], picture_weights(owner[tr]), fit.config, epochs=fit.epochs, seed=K.SEED + 1 + k)
        sh.names = T.names
        K.save_fit(sh, K.OUT / "models" / f"{which}_shuffled_{k}.pt")
        shuffled.append(sh)
        sh_val.append(val_score(K.predict(sh, X[va]), owner[va], T)[0])
    # documentation reference: a head that reads from the picture only how well documented the character is (the share of the 56
    # poles with any evidence). Used as the score for every pole it shows how much of "pronounced vs absent" a picture gets from
    # that alone (well-described characters have many pronounced poles; sparse ones have mostly absent poles)
    pole_j = [j for j, kd in enumerate(T.kinds) if kd == "pole"]
    doc = (T.Y[:, pole_j] > 0).mean(1, keepdims=True).astype(np.float32)
    ones = np.ones_like(doc)
    dfit = K.train_head(X[tr], doc[rows[tr]], ones[rows[tr]], picture_weights(owner[tr]), fit.config, X[va], doc[rows[va]], ones[rows[va]],
                        picture_weights(owner[va]), epochs=80, patience=6)
    dfit.names = ["documentation"]
    K.save_fit(dfit, K.OUT / "models" / f"{which}_documentation.pt")
    log("%s: chose %s (validation mean AUC %.3f, %d epochs); shuffled-label runs on validation %s; documentation head %d epochs",
        which, fit.config, best[0], fit.epochs, [round(v, 3) for v in sh_val], dfit.epochs)
    return {"grid": grid, "chosen": fit.config, "val_mean_auc": round(best[0], 4), "epochs": fit.epochs, "shuffled_val_mean_auc": [round(v, 4) for v in sh_val],
            "n_targets": len(T.names), "fit": fit, "shuffled": shuffled, "documentation": dfit, "targets": T}


def main() -> None:
    K.OUT.mkdir(parents=True, exist_ok=True)
    labels = pl.read_parquet(K.LABELS).sort("character_id")
    pics = K.usable_pictures()
    log("usable pictures with an embedding: %d (%s)", pics.height, dict(pics.group_by("split").len().iter_rows()))
    X = K.load_embeddings(pics)
    log("embeddings %s", X.shape)
    res = {w: run(w, X, pics, labels) for w in ("full", "text")}
    cols = {"image_id": pics["image_id"], "character_id": pics["character_id"], "split": pics["split"], "kind": pics["kind"], "source": pics["source"]}
    te = (pics["split"] == "test").to_numpy()
    ref_cols = {k: v.filter(te) for k, v in cols.items()}  # reference runs: test pictures only
    for w, r in res.items():
        P = K.predict(r["fit"], X)
        for j, n in enumerate(r["targets"].names):
            cols[f"{w}_{n}"] = P[:, j].round(4)
        for k, sh in enumerate(r["shuffled"]):
            S = K.predict(sh, X[te])
            for j, n in enumerate(r["targets"].names):
                ref_cols[f"{w}_shuffled{k}_{n}"] = S[:, j].round(4)
        ref_cols[f"{w}_documentation"] = K.predict(r["documentation"], X[te])[:, 0].round(4)
    pl.DataFrame(cols).with_columns((pl.col("split") == "train").alias("in_training")).write_parquet(K.OUT / "pred_image.parquet", compression="zstd")
    # the typical prediction (mean over the training characters of their mean picture prediction): predict.py shows it for context
    tr = (pics["split"] == "train").to_numpy()
    typical = {}
    for w, r in res.items():
        P = np.stack([np.asarray(cols[f"{w}_{n}"]) for n in r["targets"].names], 1)[tr]
        typical[w] = dict(zip(r["targets"].names, np.nanmean(K.char_mean(P, pics["character_id"].to_numpy()[tr], np.unique(pics["character_id"].to_numpy()[tr])), 0).round(4).tolist()))
    (K.OUT / "models" / "typical.json").write_text(json.dumps(typical, indent=1))
    pl.DataFrame(ref_cols).write_parquet(K.OUT / "pred_reference.parquet", compression="zstd")
    sel = {w: {k: v for k, v in r.items() if k not in ("fit", "shuffled", "documentation", "targets")} for w, r in res.items()}
    sel["n_pictures"] = {s: int(n) for s, n in pics.group_by("split").len().iter_rows()}
    (K.OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    log("wrote %s", K.OUT)


if __name__ == "__main__":
    main()
