"""Loli / shota model v3, step 2 (idea D): identity-check the embedded images that v2 never looked at.

v2 scores a character only from official art that passed the CCIP identity check, but the identity pass (23_parts -> 25_parts_ccip)
ran on a capped subset: 26,293 official-art images and the 7,944 fancaps screenshots have WD embeddings and were never
face-checked (for the 1,904 characters v2 scored from <= 2 images, ~1,400 such images exist). This script
  1. detects faces in those images (imgutils detect_faces) and extracts CCIP features of single-face images (v3 scores only those;
     group pictures keep their face count), in shards of 2,000
     under data/scratch/dere/loli_v3/parts_ccip/ (index_v3_NNNN.parquet + faces_v3_NNNN.npz, the format of 25_parts_ccip),
  2. links v2's shards (parts/index_*.parquet, parts_ccip/faces_*.npz) into the same folder, unchanged, and
  3. reruns 25_parts_ccip.pass_identity over old + new faces (same threshold, portrait anchors, min face side 48 px), writing
     loli_v3/parts_ccip/identity.parquet. v2's own identity.parquet is never touched (the frozen model reads it).
Thin characters are processed first, so a partial run already helps them. Resumable per shard.
Log: data/logs/loli_v3.log ("faces v3 shard k/n").

usage: uv run python pipeline/101_v3_identity.py [--identity-only]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import imgfeat as F  # noqa: E402

_s = importlib.util.spec_from_file_location("p25", Path(__file__).resolve().parent / "25_parts_ccip.py")
P25 = importlib.util.module_from_spec(_s); _s.loader.exec_module(P25)  # type: ignore[union-attr]

V3 = C.OUT / "loli_v3" / "parts_ccip"
SHARD = 2000


def new_images() -> pl.DataFrame:
    seen = set()
    for p in sorted((C.OUT / "parts").glob("index_*.parquet")):
        seen.update(pl.read_parquet(p, columns=["image_id"])["image_id"].to_list())
    ix = F.index("wd_eva02_mps").filter(pl.col("kind").is_in(["official_art", "screenshot"]) & ~pl.col("image_id").is_in(list(seen)))
    d = json.loads((C.OUT / "design_image_v2.json").read_text())
    n_v2 = {int(k): v["n"] for k, v in d.items() if k != "_meta"}
    rank = {c: i for i, c in enumerate(C.load_json("char_ids"))}
    ix = ix.filter(pl.col("character_id").is_in(list(rank)))
    # thin characters first (fewest v2 images), then corpus order
    ix = ix.with_columns(pl.col("character_id").map_elements(lambda c: n_v2.get(c, 0), return_dtype=pl.Int64).alias("n_v2"),
                         pl.col("character_id").map_elements(lambda c: rank[c], return_dtype=pl.Int64).alias("rank"))
    return ix.sort(["n_v2", "rank", "image_id"]).select(["image_id", "character_id", "kind", "source"])


def pass_new_faces(todo: pl.DataFrame) -> list[Path]:
    from imgutils.detect import detect_faces
    from imgutils.metrics import ccip_batch_extract_features

    V3.mkdir(parents=True, exist_ok=True)
    shards = []
    n_sh = (todo.height + SHARD - 1) // SHARD
    for k in range(n_sh):
        ip = V3 / f"index_v3_{k:04d}.parquet"; fp = V3 / f"faces_v3_{k:04d}.npz"
        shards.append(ip)
        if ip.exists() and fp.exists():
            continue
        part = todo.slice(k * SHARD, SHARD)
        paths = P25._paths(part["image_id"].to_list())
        rows, feats, batch, boxes = [], [], [], []

        def flush():
            if batch:
                feats.extend(np.asarray(f, dtype=np.float32) for f in ccip_batch_extract_features(batch))
                batch.clear()

        for row, iid in enumerate(part["image_id"].to_list()):
            im = P25._open(paths.get(iid))
            faces = [] if im is None else [P25.P23._expand(f, 0.08, *im.size) for f, _, _ in detect_faces(im)][:6]
            boxes.append(json.dumps({"n_faces": len(faces), "face": list(max(faces, key=P25.P23._area)) if faces else None}))
            if len(faces) == 1:  # v3 scores single-face images only, so group pictures need no identity features (3x faster)
                rows.append((row, 0, list(faces[0]))); batch.append(im.crop(faces[0]))
            if len(batch) >= 32:
                flush()
        flush()
        np.savez(fp, row=np.array([r for r, _, _ in rows], dtype=np.int64), face=np.array([j for _, j, _ in rows], dtype=np.int64),
                 box=np.array([b for _, _, b in rows], dtype=np.int32).reshape(-1, 4),
                 feat=np.stack(feats).astype(np.float16) if feats else np.zeros((0, 768), np.float16))
        part.with_columns(pl.lit(k).alias("shard"), pl.Series("row", list(range(part.height))), pl.Series("boxes", boxes)).write_parquet(ip)
        C.log("faces v3 shard %d/%d: %d images, %d faces", k + 1, n_sh, part.height, len(rows))
    return shards


def link_v2() -> list[Path]:
    out = []
    for sp in sorted((C.OUT / "parts").glob("index_*.parquet")):
        if sp.name.startswith("index_v3_"):
            continue
        faces = C.OUT / "parts_ccip" / sp.name.replace("index_", "faces_").replace(".parquet", ".npz")
        if not faces.exists():
            continue
        for src, dst in ((sp, V3 / sp.name), (faces, V3 / faces.name)):
            if not dst.exists():
                os.symlink(src, dst)
        out.append(V3 / sp.name)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--identity-only", action="store_true"); a = ap.parse_args()
    V3.mkdir(parents=True, exist_ok=True)
    if a.identity_only:
        new = sorted(V3.glob("index_v3_*.parquet"))
    else:
        todo = new_images()
        C.log("v3 identity: %d new images (%s)", todo.height, {f"{k}/{s}": n for k, s, n in todo.group_by(["kind", "source"]).len().iter_rows()})
        new = pass_new_faces(todo)
    old = link_v2()
    from imgutils.metrics import ccip_default_threshold
    P25.OUT = V3  # pass_identity reads faces next to each index and writes identity.parquet into OUT
    P25.pass_identity(old + new, float(ccip_default_threshold()), 2, anchors=True, min_side=48)


if __name__ == "__main__":
    main()
