"""Sample sheets from a profile -> image checkpoint: held-out characters' profiles and single-pole pairs at several guidance strengths.

Sheets (PNG) plus one HTML page, under data/experiments/profile_image/<run>/sheets_step<N>/:
  test_characters.png  16 test-franchise characters (their locked fused profile, presentation, official art), one row per guidance,
                       same noise per column;
  pole_<facet>.png     single-pole pairs for every conditioning facet: the neutral profile (all facets 0) with that facet at +1 vs
                       -1, same noise, female and male, at each guidance strength;
  index.html           all sheets with captions.
The test characters are never seen in training; their profiles are only inputs here.

usage: uv run python experiments/profile_image/sample.py [--run run] [--model main|shuffled] [--step N] [--guidance 1 2 3 5]
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

import model as M  # noqa: E402
import train as TR  # noqa: E402

SEED = TR.SEED


def load_ema(run: Path, model: str = "main", step: int | None = None, dev: str = "cpu") -> tuple[torch.nn.Module, int, dict]:
    """The EMA weights of a model: an EMA snapshot run/ema/<model>_step<N>.pt (step given or the latest) or the checkpoint."""
    snaps = sorted((run / "ema").glob(f"{model}_step*.pt"))
    if step is not None:
        snaps = [p for p in snaps if int(p.stem.split("step")[1]) == step]
    if snaps:
        d = torch.load(snaps[-1], map_location="cpu", weights_only=False)
        sd, cfg, st = {k: v.float() if v.is_floating_point() else v for k, v in d["ema"].items()}, d["cfg"], d["step"]
    else:
        d = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
        sd, cfg, st = d[model]["ema"], d["cfg"], d[model]["step"]
    net = M.UNet(30, ch=cfg["ch"], ch_mult=tuple(cfg["ch_mult"]), dropout=cfg["dropout"])
    net.load_state_dict(sd)
    return net.to(dev).eval(), st, cfg


def test_conditions(n: int = 16) -> tuple[np.ndarray, list[str], list[int]]:
    labels = pl.read_parquet(TR.LABELS).sort("character_id")
    chars = pl.read_parquet(TR.CHARACTERS)
    cids, P, fs = TR.profiles(labels)
    have = set()
    for p in sorted(TR.CR.CROPS.glob("meta_*.parquet")):
        have.update(pl.read_parquet(p).filter(pl.col("split") == "test")["character_id"].to_list())
    pick = chars.filter(pl.col("character_id").is_in(list(have))).sort("character_id").sample(min(n, len(have)), seed=SEED + 1)
    pos = {c: i for i, c in enumerate(cids)}
    conds, caps, ids = [], [], []
    for c, name, pres in pick.select("character_id", "name", "presentation").iter_rows():
        conds.append(np.concatenate([P[pos[c]], [1.0, 0.0] if pres == "female" else [0.0, 1.0], [1.0, 0.0]]))
        caps.append(f"{name} ({pres[0]})")
        ids.append(c)
    return np.stack(conds).astype(np.float32), caps, ids


def pole_conditions(facets: list[str], facet: str, seeds: int = 4) -> tuple[np.ndarray, list[str]]:
    """Neutral profile with one facet at +1 / -1; female and male; `seeds` noise columns each."""
    conds, caps = [], []
    for pres in ("female", "male"):
        for sign in (1.0, -1.0):
            for _ in range(seeds):
                v = np.zeros(len(facets), np.float32)
                v[facets.index(facet)] = sign
                conds.append(np.concatenate([v, [1.0, 0.0] if pres == "female" else [0.0, 1.0], [1.0, 0.0]]))
                caps.append(f"{facet}{'+' if sign > 0 else '-'} {pres[0]}")
    return np.stack(conds).astype(np.float32), caps


def run_sheets(run: Path, model: str, step: int | None, guidance: list[float], steps: int, dev: str) -> Path:
    net, st, cfg = load_ema(run, model, step, dev)
    facets = TR.cond_facets(pl.read_parquet(TR.LABELS))
    out = run / f"sheets_{model}_step{st:07d}"
    out.mkdir(parents=True, exist_ok=True)
    blocks = []
    tc, tcap, _ = test_conditions()
    noise = torch.randn((len(tcap), 3, 64, 64), generator=torch.Generator().manual_seed(SEED)).to(dev)
    imgs, caps = [], []
    for w in guidance:
        imgs.append(TR.to_images(M.sample(net, torch.from_numpy(tc).to(dev), guidance=w, steps=steps, noise=noise)))
        caps += [f"w{w:g} {c}" for c in tcap]
    TR.save_sheet(np.concatenate(imgs), caps, out / "test_characters.png", cols=len(tcap), title=f"{model} step {st}: test characters, rows = guidance {guidance}")
    blocks.append(("test_characters.png", "Test-franchise characters (never trained on): their locked profile, presentation, official art. One row per guidance strength, same noise per column."))
    seeds = 4
    for f in facets:
        pc, pcap = pole_conditions(facets, f, seeds)
        base = torch.randn((seeds, 3, 64, 64), generator=torch.Generator().manual_seed(SEED + 7)).to(dev)
        noise_p = base.repeat(len(pcap) // seeds, 1, 1, 1)  # the same noise for +1 and -1
        imgs, caps = [], []
        for w in guidance:
            imgs.append(TR.to_images(M.sample(net, torch.from_numpy(pc).to(dev), guidance=w, steps=steps, noise=noise_p)))
            caps += [f"w{w:g} {c}" for c in pcap]
        TR.save_sheet(np.concatenate(imgs), caps, out / f"pole_{f}.png", cols=len(pcap), title=f"{model} step {st}: {f} +1 vs -1, rest 0; rows = guidance {guidance}")
        blocks.append((f"pole_{f}.png", f"{f}: +1 (left half of each sex) vs -1, every other facet 0, same noise per column; female then male."))
    page = ["<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>",
            "<title>Profile to image samples</title><style>:root{color-scheme:light dark}body{font:15px/1.5 -apple-system,sans-serif;margin:0;padding:16px;"
            "background:Canvas;color:CanvasText}img{max-width:100%;image-rendering:pixelated}figure{margin:0 0 28px}figcaption{color:GrayText}</style></head><body>",
            f"<h1>Profile → image samples: {html.escape(model)} model, step {st}</h1><p>EMA weights; rectified flow, {steps} Heun steps; guidance strengths {guidance}. "
            "Limits of this experiment: general-rated solo pictures only, no fan art, lewdness and flirtation not in the conditioning, the loli / shota result is not a generation control.</p>"]
    for f, cap in blocks:
        page.append(f"<figure><img src='{f}' alt='{html.escape(cap)}'><figcaption>{html.escape(cap)}</figcaption></figure>")
    page.append("</body></html>")
    (out / "index.html").write_text("\n".join(page))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run")
    ap.add_argument("--model", default="main", choices=["main", "shuffled"])
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--guidance", type=float, nargs="+", default=[1.0, 2.0, 3.0, 5.0])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    out = run_sheets(TR.OUT / a.run, a.model, a.step, a.guidance, a.steps, a.device)
    print(out / "index.html")


if __name__ == "__main__":
    main()
