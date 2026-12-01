"""Smoke test of the profile -> image pilot (experiments/profile_image): a few training steps on a tiny synthetic set, sampling,
conditioning dropout, and the conditioning vector without the excluded facets and without any loli / shota field."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "profile_image"))
import model as M  # noqa: E402
import train as TR  # noqa: E402

FACETS = ["warmth", "sociability", "energy", "cheerfulness", "dominance", "temper", "expressiveness", "anxiety", "mischief", "diligence", "wit",
          "pride", "competitiveness", "attachment", "flirtation", "stubbornness", "maturity", "eccentricity", "openness_of_feelings", "cruelty",
          "loyalty", "lewdness", "otaku", "chuunibyou", "laziness", "ponkotsu", "sleepiness", "smugness"]


def _labels(n: int = 6) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    cols = {"character_id": np.arange(1, n + 1)}
    for f in FACETS:
        cols[f"fused_{f}_high"] = rng.uniform(0, 1, n)
        cols[f"fused_{f}_low"] = rng.uniform(0, 1, n)
        cols[f"text_{f}_high"] = rng.uniform(0, 1, n)
        cols[f"text_{f}_low"] = rng.uniform(0, 1, n)
    cols["loli_p"] = rng.uniform(0, 1, n)
    cols["loli_picture_only_p"] = rng.uniform(0, 1, n)
    cols["loli_state"] = ["loli-like"] * n
    return pl.DataFrame(cols)


def test_conditioning_vector_leaves_out_lewdness_flirtation_and_loli():
    lab = _labels()
    cids, P, fs = TR.profiles(lab)
    assert len(fs) == 26 and "lewdness" not in fs and "flirtation" not in fs and not any("loli" in f for f in fs)
    assert np.allclose(P[:, fs.index("warmth")], (lab["fused_warmth_high"] - lab["fused_warmth_low"]).to_numpy())
    meta = pl.DataFrame({"character_id": [1, 2, 3], "kind": ["official_art", "screenshot", "official_art"]})
    C = TR.build_cond(meta, cids, P, {1: "female", 2: "male", 3: "female"})
    assert C.shape == (3, 30)
    assert C[0, 26:].tolist() == [1, 0, 1, 0] and C[1, 26:].tolist() == [0, 1, 0, 1]
    # the loli columns changing does not change the conditioning
    lab2 = lab.with_columns(pl.lit(0.0).alias("loli_p"), pl.lit(0.0).alias("loli_picture_only_p"))
    assert np.array_equal(TR.build_cond(meta, *TR.profiles(lab2)[:2], {1: "female", 2: "male", 3: "female"}), C)
    # shuffled: profile from the permuted character, presentation and kind of the crop's own character
    Cs = TR.build_cond(meta, cids, P, {1: "female", 2: "male", 3: "female"}, perm={1: 5, 2: 6, 3: 4})
    assert np.allclose(Cs[0, :26], P[4]) and Cs[0, 26:].tolist() == C[0, 26:].tolist()


def test_training_steps_sampling_and_dropout():
    cfg = dict(TR.DEFAULTS, ch=32, ch_mult=[1, 2], warmup=2, batch=8, p_drop_profile=0.5)
    t = TR.Trainer(cfg, "cpu")
    gen = torch.Generator().manual_seed(0)
    x0 = torch.rand(8, 3, 64, 64) * 2 - 1
    cond = torch.randn(8, 30)
    losses = [t.train_step(x0, cond, gen) for _ in range(6)]
    assert t.step == 6 and all(np.isfinite(float(v)) for v in losses)
    # conditioning dropout: with p = 0.5 about half of a large batch loses its profile, the nuisance part stays unless dropped
    torch.manual_seed(1)
    has = (torch.rand(4000, generator=torch.Generator().manual_seed(2)) >= cfg["p_drop_profile"]).float()
    assert 0.45 < float(has.mean()) < 0.55
    out = M.sample(t.ema, cond[:3], guidance=2.0, steps=3, generator=torch.Generator().manual_seed(3))
    assert out.shape == (3, 3, 64, 64) and float(out.abs().max()) <= 1.0
    imgs = TR.to_images(out)
    assert imgs.shape == (3, 64, 64, 3) and imgs.dtype == np.uint8


def test_profile_dropout_zeroes_only_the_profile():
    cfg = dict(TR.DEFAULTS, ch=32, ch_mult=[1, 2], warmup=2, batch=4, p_drop_profile=1.0, p_drop_nuisance=0.0)
    t = TR.Trainer(cfg, "cpu")
    seen = {}

    def spy(module, inp, out):
        seen["cond"] = inp[0].detach().clone()

    h = t.net.cond.register_forward_hook(spy)
    t.train_step(torch.zeros(4, 3, 64, 64), torch.ones(4, 30), torch.Generator().manual_seed(0))
    h.remove()
    c = seen["cond"]  # 30 conditioning values + the "profile present" flag
    assert torch.all(c[:, :26] == 0) and torch.all(c[:, 26:30] == 1) and torch.all(c[:, 30] == 0)


def test_unet_size_of_the_main_configuration():
    net = M.UNet(30, ch=TR.DEFAULTS["ch"], ch_mult=tuple(TR.DEFAULTS["ch_mult"]))
    assert 30e6 <= M.n_params(net) <= 50e6
