"""Story pillar step B1 (experiments/story/episodes.py): the Wikipedia re-parse keeps section headings and air dates, rows go
to the anime entry whose air window contains them, and the anime-level split never puts a franchise on two sides."""
from __future__ import annotations

import datetime as dt
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "anime_meta"))
sys.path.insert(0, str(ROOT / "experiments" / "story"))
import episodes as E  # noqa: E402
import meta_common as M  # noqa: E402


def _row(n: int, k: int, title: str, date: str, text: str) -> str:
    return (f'<tr class="vevent"><th>{n}</th><td>{k}</td><td class="summary">"{title}"<br>Transliteration: "X"</td>'
            f'<td>Month&#160;1,&#160;2011<span>({date})</span>[8]</td></tr>'
            f'<tr class="expand-child"><td class="description" colspan="4">{text}[1]</td></tr>')


PAGE = f"""<div><p>{'The series adapts the manga. ' * 3}</p>
<div class="mw-heading"><h2>Series overview</h2></div><table class="wikitable"><tr><td>1</td></tr></table>
<div class="mw-heading"><h2>Episodes</h2></div>
<div class="mw-heading"><h3>Exam arc (2011)</h3></div>
<table class="wikitable wikiepisodetable"><tbody>{_row(1, 1, 'Departure', '2011-10-02', 'Gon leaves home.')}{_row(2, 2, 'Test', '2011-10-09', 'Gon takes a test.')}</tbody></table>
<div class="mw-heading"><h3>Season 2 (2013)</h3></div>
<table class="wikitable wikiepisodetable"><tbody>{_row(3, 1, 'Return', '2013-04-07', 'Gon returns.')}
<tr class="vevent"><th>4</th><td>2</td><td class="summary">"Undated"</td><td>TBA</td></tr>
<tr class="expand-child"><td class="description">No date yet.</td></tr></tbody></table>
<div class="mw-heading"><h2>References</h2></div></div>"""


def test_parse_page_keeps_headings_dates_and_numbers():
    lead, rows = E.parse_page(PAGE)
    assert lead.startswith("The series adapts the manga.")
    assert [r["title"] for r in rows] == ["Departure", "Test", "Return", "Undated"]
    assert rows[0]["h3"] == "Exam arc (2011)" and rows[2]["h3"] == "Season 2 (2013)" and rows[0]["h2"] == "Episodes"
    assert rows[0]["air_date"] == "2011-10-02" and rows[3]["air_date"] is None
    assert rows[1]["synopsis"] == "Gon takes a test." and (rows[2]["no_overall"], rows[2]["no_season"]) == (3.0, 1.0)
    assert [r["table_idx"] for r in rows] == [0, 0, 1, 1]
    assert E.label_kind("Exam arc (2011)") == "arc" and E.label_kind("Season 2 (2013)") == "season" and E.label_kind(None) is None


def test_rows_go_to_the_entry_whose_air_window_contains_them():
    _, rows = E.parse_page(PAGE)
    win = {1: {"start": dt.date(2011, 10, 2), "end": dt.date(2011, 12, 25), "format": "TV", "episodes": 12, "year": 2011},
           2: {"start": dt.date(2013, 4, 7), "end": None, "format": "TV", "episodes": 12, "year": 2013},
           3: {"start": dt.date(2011, 10, 1), "end": dt.date(2011, 10, 1), "format": "MOVIE", "episodes": 1, "year": 2011}}
    assert E.attribute(rows, [1, 2, 3], win) == [1, 1, 2, 2]  # the undated row follows its table; the TV entry beats the film
    assert E.attribute(rows[:2], [2], win) == [None, None]  # nothing fits: left unattributed, not forced


def test_single_undated_candidate_takes_the_page():
    _, rows = E.parse_page(PAGE)
    win = {9: {"start": None, "end": None, "format": "TV", "episodes": 4, "year": 2011}}
    assert E.attribute(rows, [9], win) == [9, 9, 9, 9]


def test_anime_split_has_no_franchise_on_two_sides():
    if not M.SPLIT.exists():
        pytest.skip("local data: anime_split.parquet not built")
    import polars as pl
    df = pl.read_parquet(M.SPLIT)
    assert df["anime_id"].n_unique() == len(df)
    assert df.group_by("franchise").agg(pl.col("split").n_unique().alias("n"))["n"].max() == 1
    known = pl.read_parquet(M.DATASET_SPLITS)
    both = df.join(known.select("franchise", pl.col("split").alias("v1")), on="franchise").unique("franchise")
    assert (both["split"] == both["v1"]).all()  # the character data set's test franchises stay test


def test_repaired_episodes_of_known_shows():
    if not E.STORY_DB.exists():
        pytest.skip("local data: story.sqlite not built")
    conn = sqlite3.connect(f"file:{E.STORY_DB}?mode=ro", uri=True)
    arcs = [r[0] for r in conn.execute(
        "SELECT arc_label FROM story_episode WHERE anime_id=(SELECT anime_id FROM story_episode WHERE arc_label LIKE 'Chimera Ant arc%' LIMIT 1) "
        "GROUP BY arc_label ORDER BY min(number)")]
    assert [a.split(" arc")[0] for a in arcs] == ["Hunter Exam", "Heavens Arena", "Phantom Troupe", "Greed Island", "Chimera Ant", "Election"]
    main = sqlite3.connect(f"file:{M.MAIN_DB}?mode=ro", uri=True)
    aot = main.execute("SELECT anime_id, episodes FROM anime WHERE title='Shingeki no Kyojin' AND type='TV'").fetchone()
    if aot:
        n = conn.execute("SELECT count(*) FROM story_episode WHERE anime_id=?", (aot[0],)).fetchone()[0]
        assert n == aot[1] == 25


def test_segmentation_metrics_and_change_points():
    import numpy as np
    import segment as S
    assert S.boundaries_from_labels(["a", "a", "b", "b", "b", "c"]) == [2, 5]
    assert S.boundary_f1([2, 5], [2, 5]) == (1.0, 1.0, 1.0)
    assert S.boundary_f1([2, 5], [3]) == (1.0, 0.5, pytest.approx(2 / 3))  # one episode off still counts
    assert S.boundary_f1([2, 5], [8])[2] == 0.0 and S.boundary_f1([], []) == (1.0, 1.0, 1.0)
    assert S.pk([5], [5], 10) == 0.0 and S.window_diff([5], [5], 10) == 0.0
    assert S.pk([5], [], 10) > 0 and S.window_diff([5], [2, 5, 8], 10) > 0
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.05, (6, 4)) + [1, 0, 0, 0], rng.normal(0, 0.05, (5, 4)) + [0, 1, 0, 0], rng.normal(0, 0.05, (7, 4)) + [0, 0, 1, 0]])
    assert S.change_points(X, penalty=0.5) == [6, 11]
    assert S.change_points(X, penalty=1e6) == []  # a high penalty leaves the show in one piece
    assert S.names_in("Gon meets Killua. Later Hisoka attacks the Hunter Association.") == ["Killua", "Hisoka", "Hunter", "Association"]
