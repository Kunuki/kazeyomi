"""Anime-level franchise split, fixed before any art-style or story model is fitted.

The character models' split (pipeline/100_v3_split.py, dataset/build.py) is stored per character and per franchise only. This
rebuilds the anime -> franchise map with the same locked function (the AniList relation queries come from the cache) and gives
every anime the split its franchise already has in results/dataset_v1/splits.parquet, so the test franchises are the same ones.

Anime outside the character corpus (shows that only have screenshots or episode lists) have no franchise there. They get one
from their base title (93_community_check.base_title): the existing franchise of that name if there is one, otherwise a new
franchise. A new franchise is test when the loli-v3 hash holds it out (100_v3_split.held), validation when its salted hash is
below the largest hash among the existing validation franchises (dataset/build.val_hash), else train: the same rules, no result
looked at.

Output: data/experiments/anime_meta/anime_split.parquet (anime_id, franchise, split, origin).
usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/anime_meta/split.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polars as pl  # noqa: E402

import meta_common as M  # noqa: E402


def new_franchise_split(key: str, held, val_hash, val_threshold: float) -> str:
    if held(key):
        return "test"
    return "validation" if val_hash(key) <= val_threshold else "train"


def build() -> pl.DataFrame:
    v3 = M.pipeline_module("100_v3_split.py", "v3split")
    cc = M.pipeline_module("93_community_check.py", "cc93")
    from dataset import build as ds  # val_hash, the validation salt

    cids = v3.C.load_json("char_ids")
    v3.franchises(cids)
    anime_fr: dict[int, str] = dict(v3.ANIME_FRANCHISE)
    known = pl.read_parquet(M.DATASET_SPLITS)
    split_of: dict[str, str] = dict(zip(known["franchise"], known["split"]))
    val_keys = [k for k, s in split_of.items() if s == "validation"]
    val_threshold = max(ds.val_hash(k) for k in val_keys)

    rows = []
    conn = M.main_ro()
    titles = {r["anime_id"]: (r["title_english"] or r["title"] or "") for r in conn.execute("SELECT anime_id, title, title_english FROM anime")}
    n_new = 0
    for aid, title in titles.items():
        key, origin = anime_fr.get(aid), "character corpus"
        if key is None:
            key = cc.base_title(title).lower().strip() or f"anime {aid}"
            origin = "base title"
        split = split_of.get(key)
        if split is None:
            # a franchise whose characters are all outside the data set v1 (or a new base title)
            split = new_franchise_split(key, v3.held, ds.val_hash, val_threshold)
            split_of[key] = split
            n_new += 1
        rows.append((aid, key, split, origin))
    df = pl.DataFrame(rows, schema=["anime_id", "franchise", "split", "origin"], orient="row")
    per = df.group_by("franchise").agg(pl.col("split").n_unique().alias("n"))
    assert per["n"].max() == 1, "a franchise sits in two splits"
    M.log("anime split: %d anime in %d franchises (%d franchises not in data set v1)", len(df), df["franchise"].n_unique(), n_new)
    return df


def main() -> None:
    df = build()
    M.OUT.mkdir(parents=True, exist_ok=True)
    df.write_parquet(M.SPLIT)
    print(df.group_by("split").agg(pl.len().alias("anime"), pl.col("franchise").n_unique().alias("franchises")).sort("split"))
    print(df.group_by("origin").len())


if __name__ == "__main__":
    main()
