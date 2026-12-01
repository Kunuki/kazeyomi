"""Smoke test of the image -> profile experiment (experiments/image_profile) on a tiny synthetic fixture: the dere scoring, the
targets, a training run, the per-character aggregation and the metrics. No real data is read except the locked dere definitions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "image_profile"))
import ip_common as K  # noqa: E402

torch = pytest.importorskip("torch")


def test_dere_scores_follow_the_definition():
    facets = ["warmth", "energy", "temper"]
    defs = {"a": {"groups": [["warmth+", "energy+"]]},  # mean of two poles
            "b": {"groups": [["warmth+"], ["energy-", "temper+"]], "aggs": ["mean", "max"]},  # geometric mean of two groups, second = max
            "c": {"groups": [["warmth+", "!temper+"]]}}  # '!' = 1 when the pole is absent, 0 when >= 0.9
    H = np.array([[0.8, 0.4, 0.0], [0.5, 0.0, 0.95]])
    L = np.array([[0.0, 0.6, 0.0], [0.0, 0.0, 0.0]])
    s = K.dere_scores(H, L, facets, defs)
    assert s["a"].tolist() == [0.6, 0.25]
    assert s["b"].tolist() == [round(float(np.sqrt(0.8 * 0.6)), 3), round(float(np.sqrt(0.5 * 0.95)), 3)]
    assert s["c"].tolist() == [0.9, 0.25]


def _labels(n: int, rng) -> pl.DataFrame:
    facets = ["warmth", "energy"]
    cols = {"character_id": np.arange(1, n + 1)}
    for pre in ("fused", "text"):
        for f in facets:
            for p in ("high", "low"):
                cols[f"{pre}_{f}_{p}"] = np.round(rng.uniform(0, 1, n) * (rng.uniform(0, 1, n) > 0.5), 3)
    for t in K.dere_types():
        cols[f"dere_{K.col_safe(t)}"] = np.round(rng.uniform(0, 1, n), 3)
    loli = rng.uniform(0, 1, n)
    loli[:3] = np.nan
    cols["loli_p"] = loli
    return pl.DataFrame(cols)


def test_targets_shapes_and_mask():
    lab = _labels(30, np.random.default_rng(0))
    for which in ("full", "text"):
        T = K.build_targets(lab, which)
        assert T.Y.shape == (30, 4 + len(K.dere_types()) + 1) and len(T.names) == T.Y.shape[1] == len(T.kinds)
        assert T.names[:4] == ["warmth_high", "warmth_low", "energy_high", "energy_low"] and T.names[-1] == "loli_p"
        assert T.M[:3, -1].sum() == 0 and T.M[3:, -1].all() and np.isfinite(T.Y).all()
        assert (T.Y >= 0).all() and (T.Y <= 1).all()
    full, text = K.build_targets(lab, "full"), K.build_targets(lab, "text")
    assert np.allclose(full.Y[:, 0], lab["fused_warmth_high"].to_numpy()) and np.allclose(text.Y[:, 0], lab["text_warmth_high"].to_numpy())


def test_training_learns_a_planted_signal_and_aggregates_per_character():
    rng = np.random.default_rng(1)
    n_char, per = 120, 3
    owner = np.repeat(np.arange(n_char), per)
    z = rng.normal(size=(n_char, 16))
    X = (z[owner] + 0.3 * rng.normal(size=(len(owner), 16))).astype(np.float32)
    Y = np.zeros((n_char, 3), dtype=np.float32)
    Y[:, 0] = 1 / (1 + np.exp(-3 * z[:, 0]))  # readable from the picture
    Y[:, 1] = rng.uniform(0, 1, n_char)  # noise
    M = np.ones_like(Y)
    M[:10, 2] = 0  # masked target
    w = np.full(len(owner), 1 / per, dtype=np.float32)
    for cfg in ({"hidden": 0, "dropout": 0.0, "wd": 1e-4, "lr": 3e-3, "batch": 32}, {"hidden": 32, "dropout": 0.25, "wd": 1e-3, "lr": 3e-3, "batch": 32}):
        fit = K.train_head(X, Y[owner], M[owner], w, cfg, epochs=30)
        fit.names = ["signal", "noise", "masked"]
        P = K.predict(fit, X)
        assert P.shape == (len(owner), 3) and ((P > 0) & (P < 1)).all()
        C = K.char_mean(P, owner, np.arange(n_char))
        assert np.allclose(C[5], P[owner == 5].mean(0))
        assert K.spearman(C[:, 0], Y[:, 0]) > 0.8
    # early stopping on a validation set keeps the best epoch
    fit = K.train_head(X[:240], Y[owner[:240]], M[owner[:240]], w[:240], {"hidden": 0, "dropout": 0.0, "wd": 1e-4, "lr": 3e-3},
                       X[240:], Y[owner[240:]], M[owner[240:]], w[240:], epochs=20, patience=3)
    assert 1 <= fit.epochs <= 20 and "val_loss" in fit.history[0]


def test_char_mean_ignores_other_characters():
    P = np.array([[1.0], [3.0], [5.0]])
    C = K.char_mean(P, np.array([7, 7, 9]), np.array([7, 8]))
    assert C[0, 0] == 2.0 and np.isnan(C[1, 0])


def test_auc_and_classes():
    s = np.array([0.1, 0.2, 0.8, 0.9])
    pos, neg = np.array([False, False, True, True]), np.array([True, True, False, False])
    assert K.auc(s, pos, neg) == 1.0 and K.auc(-s, pos, neg) == 0.0 and K.auc(np.zeros(4), pos, neg) == 0.5
    lo, hi = K.bootstrap_auc(s, pos, neg, n=50)
    assert lo <= 1.0 <= hi + 1e-9
    p, q = K.classes(np.array([0.0, 0.3, 0.7, 0.9]), "pole")
    assert p.tolist() == [False, False, True, True] and q.tolist() == [True, False, False, False]
    p, _ = K.classes(np.array([0.0, 0.5, 0.49]), "dere")
    assert p.tolist() == [False, True, False]


def test_polarity_uses_only_one_sided_characters():
    import evaluate as E

    T = K.Targets(np.arange(6), np.array([[0.9, 0.0], [0.8, 0.0], [0.0, 0.9], [0.0, 0.7], [0.9, 0.9], [0.0, 0.0]], dtype=np.float32),
                  np.ones((6, 2), dtype=np.float32), ["warmth_high", "warmth_low"], ["pole", "pole"])
    P = np.array([[0.7, 0.1], [0.6, 0.2], [0.2, 0.6], [0.3, 0.5], [0.0, 1.0], [0.0, 1.0]])
    r = E.polarity(P, T, np.arange(6), ["warmth"], min_n=2)["warmth"]
    assert (r["pos"], r["neg"]) == (2, 2) and r["auc"] == 1.0  # the two-sided and the silent character are left out
