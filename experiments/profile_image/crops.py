"""Pre-extract the 64 x 64 face-and-hair crops for the profile -> image pilot into compact shards (read once, not every epoch).

Pictures: usable (one character, identity-checked) AND general-rated: Danbooru rating general, MAL / AniList portraits,
screenshots rated general; no fan art, no sensitive-rated pictures. All splits are extracted (train for training, validation for
monitoring, test for the read-out's real crops); training reads the train split only.
Crop: the stored face box (detector box widened 8%) -> a square of FACTOR x its longer side, centred Y_SHIFT x side below the face
centre (hair above, some shoulder below); where it would leave the picture it shrinks to fit and shifts inside (no padding), so
small portraits get a tighter crop; transparent pictures put on white; resized to 64 px with Lanczos filtering.
Output data/experiments/profile_image/crops/crops_NNNN.npy (n x 64 x 64 x 3 uint8) + meta_NNNN.parquet (image_id, character_id,
kind, source, rating, split). A rerun adds only pictures that are not extracted yet (a new shard), so new data set pictures can be
added while training runs.

usage: uv run python experiments/profile_image/crops.py [--sheet N]   (--sheet: a contact sheet of N random crops and stop)
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "data" / "dataset" / "v1" / "images.parquet"
OUT = ROOT / "data" / "experiments" / "profile_image"
CROPS = OUT / "crops"
SIZE = 64
FACTOR = 2.2
Y_SHIFT = 0.12
SEED = 20261201


def eligible() -> pl.DataFrame:
    img = pl.read_parquet(IMAGES, columns=["image_id", "character_id", "kind", "source", "rating", "split", "usable", "local_path",
                                           "face_x1", "face_y1", "face_x2", "face_y2"])
    gen = (pl.col("rating") == "g") | pl.col("source").is_in(["mal", "anilist"])
    return img.filter(pl.col("usable") & (pl.col("kind") != "fan_art") & gen & pl.col("face_x1").is_not_null()).sort("image_id")


def crop_box(face: tuple, W: int, H: int, factor: float = FACTOR, y_shift: float = Y_SHIFT) -> tuple[int, int, int, int]:
    """Square of side factor x the face box's longer side, centred y_shift x side below the face centre; where that leaves the
    picture the square shrinks to fit (side <= min(W, H)) and is shifted inside, so every pixel is real (no padding streaks)."""
    x1, y1, x2, y2 = face
    s = min(factor * max(x2 - x1, y2 - y1), W, H)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 + y_shift * s
    bx = min(max(cx - s / 2, 0.0), W - s)
    by = min(max(cy - s / 2, 0.0), H - s)
    return int(round(bx)), int(round(by)), int(round(bx + s)), int(round(by + s))


def extract(path: Path, face: tuple, factor: float = FACTOR, y_shift: float = Y_SHIFT, size: int = SIZE) -> np.ndarray:
    from PIL import Image

    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    box = crop_box(face, im.width, im.height, factor, y_shift)
    out = im.crop(box).resize((size, size), Image.LANCZOS, reducing_gap=3.0)
    return np.asarray(out, dtype=np.uint8)


def done_ids() -> set[int]:
    ids: set[int] = set()
    for p in sorted(CROPS.glob("meta_*.parquet")):
        ids.update(pl.read_parquet(p, columns=["image_id"])["image_id"].to_list())
    return ids


def load_crops(split: str | None = None) -> tuple[np.ndarray, pl.DataFrame]:
    """All extracted crops (n x 64 x 64 x 3 uint8) and their meta, optionally one split."""
    arrs, metas = [], []
    for p in sorted(CROPS.glob("meta_*.parquet")):
        m = pl.read_parquet(p)
        a = np.load(CROPS / p.name.replace("meta_", "crops_").replace(".parquet", ".npy"), mmap_mode="r")
        if split is not None:
            keep = (m["split"] == split).to_numpy()
            m, a = m.filter(pl.Series(keep)), a[keep]
        arrs.append(np.asarray(a))
        metas.append(m)
    if not metas:
        return np.zeros((0, SIZE, SIZE, 3), np.uint8), pl.DataFrame()
    return np.concatenate(arrs), pl.concat(metas)


def n_shards() -> int:
    return len(list(CROPS.glob("meta_*.parquet")))


def run(workers: int = 6) -> None:
    CROPS.mkdir(parents=True, exist_ok=True)
    el = eligible()
    have = done_ids()
    todo = el.filter(~pl.col("image_id").is_in(list(have)))
    print(time.strftime("%H:%M:%S"), f"crops: {el.height} eligible, {len(have)} extracted, {todo.height} to do", flush=True)
    if not todo.height:
        return
    rows = todo.select("local_path", "face_x1", "face_y1", "face_x2", "face_y2").rows()

    def one(r):
        try:
            return extract(ROOT / r[0], r[1:])
        except Exception:  # noqa: BLE001  (unreadable file: skipped)
            return None

    t0 = time.time()
    out = []
    with ThreadPoolExecutor(workers) as ex:
        for i, a in enumerate(ex.map(one, rows, chunksize=16), 1):
            out.append(a)
            if i % 5000 == 0:
                print(time.strftime("%H:%M:%S"), f"crops {i}/{len(rows)} ({i / (time.time() - t0):.0f}/s)", flush=True)
    ok = np.array([a is not None for a in out])
    k = n_shards()
    np.save(CROPS / f"crops_{k:04d}.npy", np.stack([a for a in out if a is not None]))
    todo.filter(pl.Series(ok)).select("image_id", "character_id", "kind", "source", "rating", "split").write_parquet(CROPS / f"meta_{k:04d}.parquet")
    print(time.strftime("%H:%M:%S"), f"crops: wrote shard {k} with {int(ok.sum())} crops ({int((~ok).sum())} unreadable) in {time.time() - t0:.0f} s", flush=True)


def sheet(n: int, path: Path, factors=(1.7, 2.0, 2.4), y_shift: float = Y_SHIFT) -> None:
    """Contact sheet: n random eligible training pictures, one column per widening factor, at 64 px shown x2."""
    from PIL import Image, ImageDraw

    el = eligible().filter(pl.col("split") == "train").sample(n, seed=SEED)
    cell = 128
    out = Image.new("RGB", (len(factors) * cell * 4 + 3 * 8, (n // 4) * (cell + 14) + 16), (250, 250, 250))
    d = ImageDraw.Draw(out)
    for j, f in enumerate(factors):
        d.text((j * (4 * cell + 8) + 4, 2), f"factor {f}", fill=(200, 0, 0))
    for k, r in enumerate(el.iter_rows(named=True)):
        for j, f in enumerate(factors):
            a = extract(ROOT / r["local_path"], (r["face_x1"], r["face_y1"], r["face_x2"], r["face_y2"]), f, y_shift)
            x0 = j * (4 * cell + 8) + (k % 4) * cell
            y0 = 16 + (k // 4) * (cell + 14)
            out.paste(Image.fromarray(a).resize((cell, cell), Image.NEAREST), (x0, y0))
            d.text((x0 + 2, y0 + cell), f"{r['source']}", fill=(90, 90, 90))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.sheet:
        sheet(a.sheet, OUT / "crop_factor_sheet.jpg")
        return
    run(a.workers)


if __name__ == "__main__":
    main()
