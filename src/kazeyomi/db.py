"""SQLite schema and small helpers. One canonical character_id across sources."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import config

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS anime (
    anime_id        INTEGER PRIMARY KEY,
    title           TEXT NOT NULL,
    title_english   TEXT,
    title_native    TEXT,
    anilist_id      INTEGER UNIQUE,
    mal_id          INTEGER UNIQUE,
    anime_planet_slug TEXT UNIQUE,
    tvtropes_page   TEXT,
    year            INTEGER,
    type            TEXT,
    episodes        INTEGER,
    popularity      INTEGER,
    synonyms        TEXT   -- JSON list
);

CREATE TABLE IF NOT EXISTS character (
    character_id    INTEGER PRIMARY KEY,
    canonical_name  TEXT NOT NULL,
    native_name     TEXT,
    gender          TEXT,
    age             TEXT,
    favourites_anilist INTEGER,
    favourites_mal  INTEGER,
    rank            INTEGER,              -- popularity rank used for processing order
    image_url       TEXT
);
CREATE INDEX IF NOT EXISTS idx_character_rank ON character(rank);

CREATE TABLE IF NOT EXISTS character_source (
    character_id    INTEGER NOT NULL REFERENCES character(character_id),
    source          TEXT NOT NULL,        -- anilist | mal | anime_planet | tvtropes | danbooru
    source_id       TEXT NOT NULL,
    source_url      TEXT,
    raw_path        TEXT,
    fetched_at      REAL,
    match_method    TEXT,                 -- origin | exact | fuzzy | manual
    match_score     REAL,
    PRIMARY KEY (source, source_id)
);
CREATE INDEX IF NOT EXISTS idx_cs_character ON character_source(character_id);

CREATE TABLE IF NOT EXISTS character_anime (
    character_id    INTEGER NOT NULL REFERENCES character(character_id),
    anime_id        INTEGER NOT NULL REFERENCES anime(anime_id),
    role            TEXT,                 -- MAIN | SUPPORTING | BACKGROUND
    source          TEXT NOT NULL,
    PRIMARY KEY (character_id, anime_id, source)
);
CREATE INDEX IF NOT EXISTS idx_ca_anime ON character_anime(anime_id);

CREATE TABLE IF NOT EXISTS character_alias (
    character_id    INTEGER NOT NULL REFERENCES character(character_id),
    alias           TEXT NOT NULL,
    source          TEXT NOT NULL,
    PRIMARY KEY (character_id, alias, source)
);

CREATE TABLE IF NOT EXISTS character_text (
    character_id    INTEGER NOT NULL REFERENCES character(character_id),
    source          TEXT NOT NULL,
    kind            TEXT NOT NULL,        -- bio | description | sheet
    text            TEXT NOT NULL,
    PRIMARY KEY (character_id, source, kind)
);

CREATE TABLE IF NOT EXISTS character_tag (
    character_id    INTEGER NOT NULL REFERENCES character(character_id),
    source          TEXT NOT NULL,        -- anime_planet | danbooru
    tag             TEXT NOT NULL,
    weight          REAL DEFAULT 1.0,
    PRIMARY KEY (character_id, source, tag)
);
CREATE INDEX IF NOT EXISTS idx_tag_tag ON character_tag(source, tag);

CREATE TABLE IF NOT EXISTS character_trope (
    character_id    INTEGER NOT NULL REFERENCES character(character_id),
    trope           TEXT NOT NULL,        -- Main/TropeName
    trope_url       TEXT,
    snippet         TEXT,
    PRIMARY KEY (character_id, trope)
);
CREATE INDEX IF NOT EXISTS idx_trope_trope ON character_trope(trope);

CREATE TABLE IF NOT EXISTS trope (
    trope           TEXT PRIMARY KEY,     -- Main/TropeName
    title           TEXT,
    laconic         TEXT,
    fetched_at      REAL
);

CREATE TABLE IF NOT EXISTS image (
    image_id        INTEGER PRIMARY KEY,
    character_id    INTEGER NOT NULL REFERENCES character(character_id),
    source          TEXT NOT NULL,
    source_id       TEXT,
    source_url      TEXT NOT NULL,
    local_path      TEXT,
    width           INTEGER,
    height          INTEGER,
    tags_json       TEXT,
    score           INTEGER,
    kind            TEXT,                 -- official_art | fan_art | manga_panel | unknown
    UNIQUE (character_id, source, source_url)
);
CREATE INDEX IF NOT EXISTS idx_image_character ON image(character_id);

-- Unresolved records from a source that could not be matched to a canonical character.
CREATE TABLE IF NOT EXISTS unresolved (
    source          TEXT NOT NULL,
    source_id       TEXT NOT NULL,
    anime_id        INTEGER,
    name            TEXT,
    payload         TEXT,                 -- JSON
    reason          TEXT,
    PRIMARY KEY (source, source_id)
);

CREATE TABLE IF NOT EXISTS analysis (
    character_id    INTEGER NOT NULL REFERENCES character(character_id),
    schema_version  TEXT NOT NULL,
    model           TEXT NOT NULL,
    created_at      REAL,
    json_path       TEXT,
    status          TEXT NOT NULL,        -- pending | done | failed
    error           TEXT,
    seconds         REAL,
    PRIMARY KEY (character_id, schema_version, model)
);

CREATE TABLE IF NOT EXISTS fetch_state (
    key             TEXT PRIMARY KEY,
    value           TEXT
);
"""

_local = threading.local()


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def get_conn() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = connect()
        _local.conn = conn
    return conn


@contextmanager
def tx() -> Iterator[sqlite3.Connection]:
    conn = get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def executemany(sql: str, rows: Iterable[tuple[Any, ...]]) -> None:
    with tx() as conn:
        conn.executemany(sql, rows)


def one(sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
    return get_conn().execute(sql, params).fetchone()


def all_rows(sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    return get_conn().execute(sql, params).fetchall()


def scalar(sql: str, params: tuple[Any, ...] = ()) -> Any:
    row = get_conn().execute(sql, params).fetchone()
    return row[0] if row else None


def get_state(key: str, default: str | None = None) -> str | None:
    row = one("SELECT value FROM fetch_state WHERE key=?", (key,))
    return row["value"] if row else default


def set_state(key: str, value: str) -> None:
    with tx() as conn:
        conn.execute(
            "INSERT INTO fetch_state(key, value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )


def character_id_for(source: str, source_id: str) -> int | None:
    row = one("SELECT character_id FROM character_source WHERE source=? AND source_id=?", (source, str(source_id)))
    return int(row["character_id"]) if row else None


def anime_id_for(**kw: Any) -> int | None:
    """anime_id_for(anilist_id=1) / mal_id= / anime_planet_slug="""
    (col, val), = kw.items()
    assert col in {"anilist_id", "mal_id", "anime_planet_slug"}
    row = one(f"SELECT anime_id FROM anime WHERE {col}=?", (val,))
    return int(row["anime_id"]) if row else None


def characters_of_anime(anime_id: int) -> list[int]:
    """Character ids linked to one anime (any source), in rank order."""
    rows = all_rows("SELECT DISTINCT c.character_id FROM character c JOIN character_anime ca USING(character_id) WHERE ca.anime_id=? ORDER BY c.rank IS NULL, c.rank", (anime_id,))
    return [r["character_id"] for r in rows]
