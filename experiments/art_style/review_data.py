"""Art style pillar, Checkpoint A: the data behind the review page (app.py).

Reads style_clusters.py's output (style groups under the learned distance and under the untrained reference, one show per
franchise) and designer_metric.py's faces, and builds under data/experiments/art_style/review/:
  review.json      the score table, the groups with eight faces per show, and for the 60 most popular held-out shows their
                   five nearest shows under the two candidates in COMPARE, as lists "A" and "B" in an order drawn per show
  blind_key.json   which list is which candidate (read by the server only when the reviewer asks for the reveal)

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/review_data.py
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from PIL import Image  # noqa: E402

import embed as EM  # noqa: E402
import evaluate as EV  # noqa: E402
import meta_common as M  # noqa: E402

OUT = EM.OUT / "review"
THUMBS = OUT / "thumbs"
FRAMES = 6
SIZE = (320, 180)
TOP = 5
COMPARE = ("untrained", "designer")  # the two candidates in the blind side-by-side
QUERIES = 60  # the most popular held-out shows
ROUND = 4
SEED = "checkpoint-a-round-4"


def rows_unit(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def show_vectors(ids: list[str], X: np.ndarray, pics: pl.DataFrame, shows: list[int]) -> np.ndarray:
    df = pl.DataFrame({"pic_id": ids, "row": np.arange(len(ids))}).join(pics, on="pic_id").filter(pl.col("view") == "screenshot")
    rows = {k[0]: g["row"].to_numpy() for k, g in df.group_by("anime_id")}
    return rows_unit(np.stack([X[rows[s]].mean(0) for s in shows]))


def nearest(S: np.ndarray, top: int = TOP) -> np.ndarray:
    sim = S @ S.T
    np.fill_diagonal(sim, -np.inf)
    return np.argsort(-sim, axis=1)[:, :top]


def thumbs(frames: pl.DataFrame, shows: list[int]) -> dict[int, int]:
    """Three character close-ups and three backgrounds per show (credit and title frames never), spread over its episodes."""
    THUMBS.mkdir(parents=True, exist_ok=True)
    for old in THUMBS.glob("*.jpg"):
        old.unlink()
    count = {}
    ok = frames.filter(~pl.col("credit"))
    for s in shows:
        g = ok.filter(pl.col("anime_id") == s)
        def spread(paths: list[str], n: int) -> list[str]:
            step = max(1, len(paths) // n)
            return paths[step // 2::step][:n]
        chosen = spread(g.filter(pl.col("face"))["local_path"].to_list(), 3) + spread(g.filter(pl.col("background"))["local_path"].to_list(), 3)
        rest = [p for p in spread(g.filter(~pl.col("face") & ~pl.col("background"))["local_path"].to_list(), 6) if p not in chosen]
        chosen = (chosen + rest)[:FRAMES]
        k = 0
        for lp in chosen:
            try:
                Image.open(M.ROOT / lp).convert("RGB").resize(SIZE, Image.LANCZOS).save(THUMBS / f"{s}_{k}.jpg", quality=82)
                k += 1
            except OSError:
                pass
        count[s] = k
    return count


def pick_faces(scored: pl.DataFrame, shows: list[int], n: int = 8) -> dict[int, list[str]]:
    """Per show: the faces drawn largest, half women and half men where the show has both, spread over its episodes."""
    out = {}
    parts = {k[0]: g for k, g in scored.filter(pl.col("anime_id").is_in(shows)).partition_by("anime_id", as_dict=True).items()}
    for s in shows:
        g = parts[s].with_columns((pl.col("face_h") / pl.col("frame_h")).alias("rel")).sort("rel", descending=True).head(60)
        chosen: list[list[str]] = []
        for part in (g.filter(pl.col("female") >= 0.5), g.filter(pl.col("female") < 0.5)):
            seen, ids = set(), []
            for fid, ep in part.select("face_id", "episode_id").iter_rows():  # one face per episode first
                if ep not in seen:
                    seen.add(ep)
                    ids.append(fid)
            ids += [f for f in part["face_id"].to_list() if f not in ids]
            chosen.append(ids)
        a, b = chosen
        take = [x for pair in zip(a, b) for x in pair][:n]
        take += [x for x in a + b if x not in take][:n - len(take)]
        out[s] = take
    return out


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style = EM.OUT / "style_clusters"
    V = json.loads((style / "variants.json").read_text())
    reps = pl.read_parquet(style / "reps.parquet")
    ids = reps["anime_id"].to_list()
    split = dict(reps.select("anime_id", "split").iter_rows())
    scored = pl.read_parquet(EM.OUT / "designer_metric" / "faces.parquet")
    meta = sqlite3.connect(f"file:{M.META_DB}?mode=ro", uri=True)
    studio = dict(meta.execute("SELECT anime_id, min(value) FROM anime_fact WHERE key = 'studio_main' GROUP BY anime_id"))

    names = {v["key"]: v["name"] for v in V["variants"]}
    vectors = {key: np.load(style / f"{key}_shows.npy") for key in COMPARE}
    held = sorted((s for s in ids if split[s] != "train"), key=lambda s: -V["popularity"][str(s)])[:QUERIES]
    pos = {s: i for i, s in enumerate(ids)}
    queries, key = [], {"names": {k: names[k] for k in COMPARE}, "shows": {}}
    for s in held:
        lists = {}
        for k, S in vectors.items():
            sim = S[pos[s]] @ S.T
            sim[pos[s]] = -np.inf
            lists[k] = [ids[j] for j in np.argsort(-sim)[:TOP]]
        flip = hashlib.sha256(f"{SEED}:{s}".encode()).digest()[0] % 2 == 1
        a, b = COMPARE[::-1] if flip else COMPARE
        key["shows"][str(s)] = {"A": a, "B": b}
        queries.append({"id": s, "A": lists[a], "B": lists[b]})

    needed = sorted({m for v in V["variants"] for c in v["clusters"] for m in c["members"]} | {x for q in queries for x in [q["id"], *q["A"], *q["B"]]})
    face_ids = pick_faces(scored, needed)
    ev = V["eval"]
    review = {
        "round": ROUND,
        "shows": {str(s): {"title": V["titles"][str(s)], "year": V["years"][str(s)], "split": split[s], "studio": studio.get(s),
                           "frames": sum((THUMBS / f"{s}_{k}.jpg").exists() for k in range(FRAMES)), "faces": face_ids[s]} for s in needed},
        "variants": V["variants"], "table": V["table"], "eval": ev, "queries": queries,
        "counts": {**ev["counts"], "reps": len(ids), "held_out": sum(split[s] != "train" for s in ids)},
    }
    (OUT / "review.json").write_text(json.dumps(review, ensure_ascii=False))
    (OUT / "blind_key.json").write_text(json.dumps(key))
    same = float(np.mean([len(set(q["A"]) & set(q["B"])) for q in queries]))
    M.log("review data: %d shows on the page, %d held-out queries; the two lists share %.1f of %d shows on average", len(needed), len(queries), same, TOP)


if __name__ == "__main__":
    build()
