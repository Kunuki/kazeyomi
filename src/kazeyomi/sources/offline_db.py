"""Seed the anime table from manami-project/anime-offline-database.

Gives us AniList ID <-> MAL ID <-> Anime-Planet slug for ~25k anime for free.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import httpx

from .. import config, db

log = logging.getLogger(__name__)

RELEASES_API = "https://api.github.com/repos/manami-project/anime-offline-database/releases/latest"
ASSET_NAME = "anime-offline-database-minified.json"

_RE_ANILIST = re.compile(r"anilist\.co/anime/(\d+)")
_RE_MAL = re.compile(r"myanimelist\.net/anime/(\d+)")
_RE_AP = re.compile(r"anime-planet\.com/anime/([^/?#]+)")


def _download_latest() -> Path:
    dest = config.RAW_DIR / "offline_db" / ASSET_NAME
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(headers={"User-Agent": config.USER_AGENT}, follow_redirects=True, timeout=120) as c:
        rel = c.get(RELEASES_API).json()
        url = next(a["browser_download_url"] for a in rel["assets"] if a["name"] == ASSET_NAME)
        log.info("downloading %s (%s)", url, rel.get("tag_name"))
        with c.stream("GET", url) as r:
            r.raise_for_status()
            with dest.open("wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        db.set_state("offline_db_tag", rel.get("tag_name", ""))
    return dest


def _first(regex: re.Pattern[str], sources: list[str]) -> str | None:
    for s in sources:
        m = regex.search(s)
        if m:
            return m.group(1)
    return None


def seed(include_types: set[str] | None = None) -> int:
    """Populate `anime`. Returns number of rows upserted."""
    path = _download_latest()
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data["data"]
    include_types = include_types or {"TV", "MOVIE", "OVA", "ONA", "SPECIAL"}
    rows = []
    for e in entries:
        if e.get("type") not in include_types:
            continue
        sources = e.get("sources", [])
        anilist = _first(_RE_ANILIST, sources)
        mal = _first(_RE_MAL, sources)
        ap = _first(_RE_AP, sources)
        if not (anilist or mal or ap):
            continue
        season = e.get("animeSeason") or {}
        rows.append(
            (
                e["title"],
                int(anilist) if anilist else None,
                int(mal) if mal else None,
                ap,
                season.get("year"),
                e.get("type"),
                e.get("episodes"),
                json.dumps(e.get("synonyms", []), ensure_ascii=False),
            )
        )
    # Upsert by whichever id exists. SQLite can't upsert on multiple unique keys at once,
    # so we insert and ignore duplicates, then fill missing ids.
    with db.tx() as conn:
        for title, anilist, mal, ap, year, typ, eps, syn in rows:
            existing = None
            if anilist:
                existing = conn.execute("SELECT anime_id FROM anime WHERE anilist_id=?", (anilist,)).fetchone()
            if existing is None and mal:
                existing = conn.execute("SELECT anime_id FROM anime WHERE mal_id=?", (mal,)).fetchone()
            if existing is None and ap:
                existing = conn.execute("SELECT anime_id FROM anime WHERE anime_planet_slug=?", (ap,)).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO anime(title, anilist_id, mal_id, anime_planet_slug, year, type, episodes, synonyms) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (title, anilist, mal, ap, year, typ, eps, syn),
                )
            else:
                conn.execute(
                    "UPDATE anime SET title=COALESCE(title, ?), anilist_id=COALESCE(anilist_id, ?), "
                    "mal_id=COALESCE(mal_id, ?), anime_planet_slug=COALESCE(anime_planet_slug, ?), "
                    "year=COALESCE(year, ?), type=COALESCE(type, ?), episodes=COALESCE(episodes, ?), "
                    "synonyms=COALESCE(synonyms, ?) WHERE anime_id=?",
                    (title, anilist, mal, ap, year, typ, eps, syn, existing["anime_id"]),
                )
    log.info("seeded %d anime", len(rows))
    return len(rows)
