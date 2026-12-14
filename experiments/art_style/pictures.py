"""Art style pillar, step A1: which pictures stand for a show.

Screenshots: only the uniformly sampled frames (fancaps_image.reason sample / both: every 40th frame of every episode), not the
character-selected ones, which over-sample close-ups. General-rated only. Per show the frames are spread evenly over the episodes.
Official art: Danbooru posts of kind official_art of the show's characters (fan art is never used: its style is the fan's).
A character appears in several entries of a franchise, so official art is a franchise-level view; it is kept apart (`view`).

Pilot set (--pilot): one show per franchise, the same number of shows per decade where possible, drawn with a fixed seed.

Output: data/experiments/art_style/{pilot,full}_pictures.parquet
  pic_id ('s<fancaps id>' / 'o<image id>'), anime_id, franchise, split, year, view (screenshot / official_art), episode_id, local_path

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/pictures.py --pilot
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import polars as pl  # noqa: E402

import meta_common as M  # noqa: E402

OUT = M.ROOT / "data" / "experiments" / "art_style"
SEED = 20261209
MIN_FRAMES = 100  # a show needs this many general-rated uniform frames to enter the pilot


def spread(items: list, n: int) -> list:
    """n items at even spacing over the list (all of them when it is shorter)."""
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step + step / 2)] for i in range(n)]


def decade(year: int | None) -> int | None:
    return None if year is None else max(1970, (year // 10) * 10)


def choose_shows(shows: list[dict], n: int, seed: int = SEED) -> list[dict]:
    """One show per franchise, decades filled in turn (round robin) so old shows are not crowded out by recent ones."""
    rng = random.Random(seed)
    by_dec: dict[int, list[dict]] = defaultdict(list)
    seen_fr: set[str] = set()
    for s in sorted(shows, key=lambda s: s["anime_id"]):
        by_dec[decade(s["year"])].append(s)
    for lst in by_dec.values():
        rng.shuffle(lst)
    picked: list[dict] = []
    decs = sorted(by_dec)
    while len(picked) < n and any(by_dec[d] for d in decs):
        for d in decs:
            while by_dec[d]:
                s = by_dec[d].pop()
                if s["franchise"] not in seen_fr:
                    seen_fr.add(s["franchise"])
                    picked.append(s)
                    break
            if len(picked) == n:
                break
    return picked


def build(pilot: bool, n_shows: int = 200, per_show: int = 100, art_per_show: int = 30) -> pl.DataFrame:
    main = M.main_ro()
    split = pl.read_parquet(M.SPLIT)
    fr = {a: (f, s) for a, f, s in split.select("anime_id", "franchise", "split").iter_rows()}
    counts = main.execute(
        "SELECT fa.anime_id, a.year, count(*) n FROM fancaps_image fi JOIN fancaps_anime fa USING(bangumi_id) JOIN anime a ON a.anime_id=fa.anime_id "
        "WHERE fi.reason IN ('sample','both') AND fi.rating='general' AND fi.status='done' AND fa.anime_id IS NOT NULL GROUP BY fa.anime_id").fetchall()
    shows = [{"anime_id": r["anime_id"], "year": r["year"], "n": r["n"], "franchise": fr[r["anime_id"]][0], "split": fr[r["anime_id"]][1]}
             for r in counts if r["anime_id"] in fr and r["year"] and r["n"] >= (MIN_FRAMES if pilot else 20)]
    if pilot:
        shows = choose_shows(shows, n_shows)
    rows = []
    for s in shows:
        frames = main.execute(
            "SELECT fi.id, fi.episode_id, fi.local_path FROM fancaps_image fi JOIN fancaps_anime fa USING(bangumi_id) "
            "WHERE fa.anime_id=? AND fi.reason IN ('sample','both') AND fi.rating='general' AND fi.status='done' ORDER BY fi.episode_id, fi.id",
            (s["anime_id"],)).fetchall()
        for f in spread(frames, per_show):
            rows.append((f"s{f['id']}", s["anime_id"], s["franchise"], s["split"], s["year"], "screenshot", f["episode_id"], f["local_path"]))
        art = main.execute(
            "SELECT min(i.image_id) image_id, i.local_path FROM image i JOIN character_anime ca USING(character_id) "
            "WHERE ca.anime_id=? AND i.kind='official_art' AND i.source='danbooru' AND i.local_path IS NOT NULL "
            "AND json_extract(i.tags_json, '$.rating') IN ('g', 'general') GROUP BY i.local_path ORDER BY image_id", (s["anime_id"],)).fetchall()
        for a in spread(art, art_per_show):
            rows.append((f"o{a['image_id']}", s["anime_id"], s["franchise"], s["split"], s["year"], "official_art", None, a["local_path"]))
    return pl.DataFrame(rows, schema=["pic_id", "anime_id", "franchise", "split", "year", "view", "episode_id", "local_path"], orient="row")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--per-show", type=int, default=None)
    a = ap.parse_args()
    df = build(a.pilot, per_show=a.per_show or (100 if a.pilot else 200))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("pilot_pictures.parquet" if a.pilot else "full_pictures.parquet")
    df.write_parquet(path)
    M.log("%s: %d pictures, %d shows", path.name, len(df), df["anime_id"].n_unique())
    print(df.group_by("view").agg(pl.len(), pl.col("anime_id").n_unique().alias("shows")))
    shows = df.unique("anime_id")
    print(shows.group_by("split").len().sort("split"))
    print(shows.with_columns((pl.col("year") // 10 * 10).alias("decade")).group_by("decade").len().sort("decade"))


if __name__ == "__main__":
    main()
