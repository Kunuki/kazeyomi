"""Story pillar, step B2: turn the Fandom arc pages into reference arc boundaries on our own episode lists.

A Fandom arc page gives an episode range in the wiki's own numbering, which is either the numbering of one anime entry
(Hunter x Hunter 2011: 76-148) or a running count over the seasons (My Hero Academia: 1-171). Per wiki:
  1. the wiki's show title is matched to an anime entry, and through it to a franchise (anime_split.parquet);
  2. candidate timelines are built from the repaired episode lists: every single TV entry of the franchise, and the TV entries
     chained in order of first air date;
  3. the timeline is the shortest one that is long enough for the highest episode number on the wiki (within 5 %);
     a wiki no timeline can hold is left out;
  4. arcs that overlap an earlier arc by more than one episode are dropped (spin-off or second-adaptation ranges), and a wiki
     that loses more than a third of its arcs this way is left out;
  5. the episodes between the first and the last arc are labelled with their arc (or 'gap': filler between arcs).
Output: fandom_reference.parquet, one row per episode on a reference timeline (host, franchise, split, position, anime_id,
number, arc), and a printed table per wiki to check by eye.

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/story/fandom_reference.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import polars as pl  # noqa: E402

import episodes as E  # noqa: E402
import meta_common as M  # noqa: E402

REFERENCE = E.OUT / "fandom_reference.parquet"
MIN_ARCS = 3
SLACK = 0.05
TV_TYPES = {"TV", "ONA", None}


def arcs_of(conn: sqlite3.Connection) -> dict[str, tuple[str, list[tuple[int, int, str]]]]:
    """host -> (show title, [(first, last, arc page)]) using the first range of every page."""
    out: dict[str, tuple[str, list]] = {}
    for host, show, page, ranges in conn.execute("SELECT host, show, page, ranges FROM fandom_arc WHERE ranges IS NOT NULL"):
        first = json.loads(ranges)[0]
        a, b = int(first[0]), int(first[1])
        if 0 < a <= b and b - a < 400:
            out.setdefault(host, (show, []))[1].append((a, b, page))
    return {h: (s, sorted(v)) for h, (s, v) in out.items() if len(v) >= MIN_ARCS}


def without_overlaps(arcs: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    kept: list[tuple[int, int, str]] = []
    for a, b, page in arcs:
        if kept and a < kept[-1][1]:  # one shared episode is allowed (an arc ending mid-episode)
            continue
        kept.append((a, b, page))
    return kept


def timelines(franchise_ids: list[int], lists: dict[int, list[int]], starts: dict[int, str], types: dict[int, str | None]) -> list[list[tuple[int, int]]]:
    """Candidate timelines as lists of (anime_id, episode number): each entry alone, then the TV entries chained by air date."""
    have = [a for a in franchise_ids if a in lists and types.get(a) in TV_TYPES]
    have.sort(key=lambda a: (starts.get(a) or "9999", a))
    single = [[(a, n) for n in lists[a]] for a in have]
    chained = [(a, n) for a in have for n in lists[a]]
    return single + ([chained] if len(have) > 1 else [])


def build() -> pl.DataFrame:
    story = sqlite3.connect(f"file:{E.STORY_DB}?mode=ro", uri=True)
    main = M.main_ro()
    meta = sqlite3.connect(f"file:{M.META_DB}?mode=ro", uri=True)
    split = pl.read_parquet(M.SPLIT)
    franchise = dict(split.select("anime_id", "franchise").iter_rows())
    split_of = dict(split.select("franchise", "split").iter_rows())
    members: dict[str, list[int]] = {}
    for a, f in franchise.items():
        members.setdefault(f, []).append(a)
    by_title, types, popularity = {}, {}, {}
    for aid, title, english, kind, pop in main.execute("SELECT anime_id, title, title_english, type, popularity FROM anime"):
        types[aid], popularity[aid] = kind, pop or 0
        for t in (title, english):
            if t and popularity[aid] >= popularity.get(by_title.get(t.lower(), -1), -1):
                by_title[t.lower()] = aid
    starts = dict(meta.execute("SELECT anime_id, min(value) FROM anime_fact WHERE key = 'start_date' GROUP BY anime_id"))
    lists: dict[int, list[int]] = {}
    for aid, number in story.execute("SELECT anime_id, number FROM story_episode ORDER BY anime_id, number"):
        lists.setdefault(aid, []).append(number)

    rows, table = [], []
    for host, (show, arcs) in sorted(arcs_of(story).items()):
        aid = by_title.get(show.lower())
        if aid is None or aid not in franchise:
            table.append((host, show, len(arcs), "show not matched"))
            continue
        kept = without_overlaps(arcs)
        if len(kept) < MIN_ARCS or len(kept) < 2 / 3 * len(arcs):
            table.append((host, show, len(arcs), f"overlapping ranges ({len(kept)} of {len(arcs)} kept)"))
            continue
        top = kept[-1][1]
        fits = [t for t in timelines(members[franchise[aid]], lists, starts, types) if len(t) >= top * (1 - SLACK)]
        if not fits:
            table.append((host, show, len(arcs), f"no episode list reaches episode {top}"))
            continue
        line = min(fits, key=len)
        label = {}
        for a, b, page in kept:
            for n in range(a, b + 1):
                label[n] = page
        lo, hi = kept[0][0], min(top, len(line))
        for pos in range(lo, hi + 1):
            anime_id, number = line[pos - 1]
            rows.append((host, franchise[aid], split_of[franchise[aid]], pos, anime_id, number, label.get(pos, "gap")))
        entries = len({line[p - 1][0] for p in range(lo, hi + 1)})
        table.append((host, show, len(arcs), f"{len(kept)} arcs on episodes {lo}-{hi} of {len(line)} ({entries} entr{'y' if entries == 1 else 'ies'}), {split_of[franchise[aid]]}"))
    for host, show, n, note in table:
        print(f"{host:44s} {show[:34]:34s} {n:3d}  {note}")
    df = pl.DataFrame(rows, schema=["host", "franchise", "split", "position", "anime_id", "number", "arc"], orient="row")
    df.write_parquet(REFERENCE)
    M.log("reference timelines: %d wikis, %d episodes, %d arcs; by split %s", df["host"].n_unique(), len(df),
          df.filter(pl.col("arc") != "gap").select(pl.struct("host", "arc").n_unique()).item(),
          dict(df.group_by("split").agg(pl.col("host").n_unique()).iter_rows()))
    return df


if __name__ == "__main__":
    build()
