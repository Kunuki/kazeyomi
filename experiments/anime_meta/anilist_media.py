"""Anime-level AniList pass: synopsis, genres, ranked tags, studios, staff, typed relations, recommendation edges, cover.

Targets: every anime of the character corpus, every anime with screenshots, every anime with an episode list. Requests go
through kazeyomi.http (cached and rate-limited), so the job is resumable: a second run reads the cache.

Output tables in data/experiments/anime_meta/meta.sqlite:
  anime_text(anime_id, source, kind, text)                         kind 'synopsis' (source 'anilist')
  anime_fact(anime_id, source, key, value)                         key genre / studio / studio_main / source / format / season / cover / cover_color
  anime_tag(anime_id, tag, rank, category, media_spoiler, general_spoiler)
  anime_staff_anilist(anime_id, person_id, name, role)
  anime_relation(anime_id, relation, other_anilist_id, other_anime_id, other_format)
  anime_recommendation(anime_id, other_anilist_id, other_anime_id, rating)   community edges: evaluation only, never a target

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/anime_meta/anilist_media.py [--limit N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import polars as pl  # noqa: E402

import meta_common as M  # noqa: E402

BATCH = 8  # AniList limits query complexity; 8 media with five connections each stays under it
FIELDS = """
  id format source season seasonYear episodes duration status
  startDate { year month day } endDate { year month day }
  description(asHtml: false)
  genres
  coverImage { extraLarge color }
  tags { name rank category isMediaSpoiler isGeneralSpoiler }
  studios { edges { isMain node { id name isAnimationStudio } } }
  staff(perPage: 25, sort: [RELEVANCE, ID]) { edges { role node { id name { full } } } }
  relations { edges { relationType node { id type format } } }
  recommendations(perPage: 25, sort: RATING_DESC) { nodes { rating mediaRecommendation { id type } } }
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS anime_text(anime_id INTEGER, source TEXT, kind TEXT, text TEXT, PRIMARY KEY(anime_id, source, kind));
CREATE TABLE IF NOT EXISTS anime_fact(anime_id INTEGER, source TEXT, key TEXT, value TEXT, PRIMARY KEY(anime_id, source, key, value));
CREATE TABLE IF NOT EXISTS anime_tag(anime_id INTEGER, tag TEXT, rank INTEGER, category TEXT, media_spoiler INTEGER, general_spoiler INTEGER, PRIMARY KEY(anime_id, tag));
CREATE TABLE IF NOT EXISTS anime_staff_anilist(anime_id INTEGER, person_id INTEGER, name TEXT, role TEXT, PRIMARY KEY(anime_id, person_id, role));
CREATE TABLE IF NOT EXISTS anime_relation(anime_id INTEGER, relation TEXT, other_anilist_id INTEGER, other_anime_id INTEGER, other_format TEXT, PRIMARY KEY(anime_id, relation, other_anilist_id));
CREATE TABLE IF NOT EXISTS anime_recommendation(anime_id INTEGER, other_anilist_id INTEGER, other_anime_id INTEGER, rating INTEGER, PRIMARY KEY(anime_id, other_anilist_id));
CREATE TABLE IF NOT EXISTS anilist_done(anime_id INTEGER PRIMARY KEY, found INTEGER);
"""


def targets() -> list[tuple[int, int]]:
    main = M.main_ro()
    ids = {r[0] for r in main.execute("SELECT DISTINCT anime_id FROM episode UNION SELECT anime_id FROM fancaps_anime WHERE anime_id IS NOT NULL")}
    if M.SPLIT.exists():
        sp = pl.read_parquet(M.SPLIT)
        ids |= set(sp.filter(pl.col("origin") == "character corpus")["anime_id"].to_list())
    rows = main.execute("SELECT anime_id, anilist_id FROM anime WHERE anilist_id IS NOT NULL ORDER BY COALESCE(popularity, 0) DESC").fetchall()
    return [(r["anime_id"], r["anilist_id"]) for r in rows if r["anime_id"] in ids]


def store(conn, aid: int, m: dict, by_al: dict[int, int]) -> None:
    from kazeyomi.sources.anilist import clean_description
    text = clean_description(m.get("description"))
    if text:
        conn.execute("INSERT OR REPLACE INTO anime_text VALUES(?,?,?,?)", (aid, "anilist", "synopsis", text))
    facts = [("genre", g) for g in (m.get("genres") or [])]
    for key in ("source", "format", "season", "status", "episodes"):
        if m.get(key):
            facts.append((key, str(m[key])))
    for key, field in (("start_date", "startDate"), ("end_date", "endDate")):
        d = m.get(field) or {}
        if d.get("year"):
            facts.append((key, f"{d['year']:04d}-{d.get('month') or 1:02d}-{d.get('day') or 1:02d}"))
    cover = m.get("coverImage") or {}
    if cover.get("extraLarge"):
        facts.append(("cover", cover["extraLarge"]))
    if cover.get("color"):
        facts.append(("cover_color", cover["color"]))
    for e in ((m.get("studios") or {}).get("edges") or []):
        node = e.get("node") or {}
        if node.get("name") and node.get("isAnimationStudio"):
            facts.append(("studio_main" if e.get("isMain") else "studio", node["name"]))
    conn.executemany("INSERT OR IGNORE INTO anime_fact VALUES(?,?,?,?)", [(aid, "anilist", k, v) for k, v in facts])
    conn.executemany("INSERT OR REPLACE INTO anime_tag VALUES(?,?,?,?,?,?)",
                     [(aid, t["name"], t.get("rank"), t.get("category"), int(bool(t.get("isMediaSpoiler"))), int(bool(t.get("isGeneralSpoiler"))))
                      for t in (m.get("tags") or []) if t.get("name")])
    conn.executemany("INSERT OR IGNORE INTO anime_staff_anilist VALUES(?,?,?,?)",
                     [(aid, e["node"]["id"], (e["node"].get("name") or {}).get("full"), e.get("role"))
                      for e in ((m.get("staff") or {}).get("edges") or []) if e.get("node") and e.get("role")])
    conn.executemany("INSERT OR IGNORE INTO anime_relation VALUES(?,?,?,?,?)",
                     [(aid, e.get("relationType"), e["node"]["id"], by_al.get(e["node"]["id"]), e["node"].get("format"))
                      for e in ((m.get("relations") or {}).get("edges") or []) if (e.get("node") or {}).get("type") == "ANIME"])
    conn.executemany("INSERT OR REPLACE INTO anime_recommendation VALUES(?,?,?,?)",
                     [(aid, n["mediaRecommendation"]["id"], by_al.get(n["mediaRecommendation"]["id"]), n.get("rating"))
                      for n in ((m.get("recommendations") or {}).get("nodes") or [])
                      if (n.get("mediaRecommendation") or {}).get("type") == "ANIME"])


def run(limit: int | None = None) -> None:
    from kazeyomi.sources import anilist
    conn = M.meta_db()
    conn.executescript(SCHEMA)
    todo = targets()
    main = M.main_ro()
    by_al = {r["anilist_id"]: r["anime_id"] for r in main.execute("SELECT anime_id, anilist_id FROM anime WHERE anilist_id IS NOT NULL")}
    done = {r[0] for r in conn.execute("SELECT anime_id FROM anilist_done")}
    todo = [t for t in todo if t[0] not in done][:limit]
    M.log("AniList media pass: %d anime to do (%d done)", len(todo), len(done))
    t0 = time.time()
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        query = "query { " + " ".join(f"m{aid}: Media(id: {al}, type: ANIME) {{ {FIELDS} }}" for aid, al in chunk) + " }"
        try:
            data = anilist._gql(query)
        except Exception as e:  # noqa: BLE001  (one missing id fails the whole batch: retry one by one)
            data = {}
            for aid, al in chunk:
                try:
                    data.update(anilist._gql(f"query {{ m{aid}: Media(id: {al}, type: ANIME) {{ {FIELDS} }} }}"))
                except Exception as e2:  # noqa: BLE001
                    M.log("anime %d (AniList %d): %s", aid, al, str(e2)[:120])
            if not data:
                M.log("batch failed: %s", str(e)[:160])
        for aid, _ in chunk:
            m = data.get(f"m{aid}")
            if m:
                store(conn, aid, m, by_al)
            conn.execute("INSERT OR REPLACE INTO anilist_done VALUES(?,?)", (aid, int(bool(m))))
        conn.commit()
        if (i // BATCH) % 25 == 0:
            M.log("  %d / %d (%.0f s)", i + len(chunk), len(todo), time.time() - t0)
    for t in ("anime_text", "anime_tag", "anime_staff_anilist", "anime_relation", "anime_recommendation"):
        M.log("%s: %d rows, %d anime", t, *conn.execute(f"SELECT count(*), count(DISTINCT anime_id) FROM {t}").fetchone())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    run(ap.parse_args().limit)
