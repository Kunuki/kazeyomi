"""Load image embeddings written by 20_embed_images.py and aggregate them per character and kind."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

KINDS = {"official": "official_art", "fan": "fan_art", "screen": "screenshot"}


def index(model: str) -> pl.DataFrame:
    out = C.OUT / "emb" / model
    parts = sorted(out.glob("index_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no embeddings for {model} under {out}")
    return pl.concat([pl.read_parquet(p) for p in parts])


def character_means(model: str, cids: list[int], min_images: int = 2) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per kind: (M, rows, n_img) where M[r] is the L2-normalised mean embedding of character cids[rows[r]]
    over its images of that kind (only characters with >= min_images)."""
    out_dir = C.OUT / "emb" / model
    idx = index(model)
    pos = {c: i for i, c in enumerate(cids)}
    idx = idx.filter(pl.col("character_id").is_in(cids))
    shards = {s: np.load(out_dir / f"emb_{s:04d}.npy", mmap_mode="r") for s in idx["shard"].unique().to_list()}
    dim = next(iter(shards.values())).shape[1]
    result = {}
    for key, kind in KINDS.items():
        sub = idx.filter(pl.col("kind") == kind)
        if sub.height == 0:
            continue
        sums = np.zeros((len(cids), dim), dtype=np.float64)
        n = np.zeros(len(cids), dtype=np.int64)
        for cid, s, r in sub.select(["character_id", "shard", "row"]).iter_rows():
            i = pos[cid]
            sums[i] += np.asarray(shards[s][r], dtype=np.float64)
            n[i] += 1
        rows = np.where(n >= min_images)[0]
        M = sums[rows] / n[rows, None]
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        result[key] = (M, rows, n[rows])
    return result
