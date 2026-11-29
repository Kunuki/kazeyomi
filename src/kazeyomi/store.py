"""Write normalized CharacterRecords into the database."""
from __future__ import annotations

import json
import time

from . import db
from .models import CharacterRecord


def create_character(rec: CharacterRecord) -> int:
    """Create a new canonical character from a record (used for the origin source)."""
    with db.tx() as conn:
        cur = conn.execute(
            "INSERT INTO character(canonical_name, native_name, gender, age, favourites_anilist, favourites_mal, image_url) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                rec.name,
                rec.native_name,
                rec.gender,
                rec.age,
                rec.favourites if rec.source == "anilist" else None,
                rec.favourites if rec.source == "mal" else None,
                rec.image_url,
            ),
        )
        cid = int(cur.lastrowid)
    attach(rec, cid, match_method="origin", match_score=1.0)
    return cid


def attach(rec: CharacterRecord, character_id: int, *, match_method: str, match_score: float | None = None) -> None:
    """Attach a source record's data to an existing canonical character."""
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO character_source(character_id, source, source_id, source_url, raw_path, fetched_at, match_method, match_score) "
            "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(source, source_id) DO UPDATE SET "
            "character_id=excluded.character_id, source_url=excluded.source_url, raw_path=excluded.raw_path, "
            "fetched_at=excluded.fetched_at, match_method=excluded.match_method, match_score=excluded.match_score",
            (character_id, rec.source, str(rec.source_id), rec.source_url, rec.raw_path, time.time(), match_method, match_score),
        )
        if rec.source == "mal" and rec.favourites is not None:
            conn.execute("UPDATE character SET favourites_mal=? WHERE character_id=?", (rec.favourites, character_id))
        if rec.source == "anilist" and rec.favourites is not None:
            conn.execute("UPDATE character SET favourites_anilist=? WHERE character_id=?", (rec.favourites, character_id))
        if rec.gender:
            conn.execute("UPDATE character SET gender=COALESCE(gender, ?) WHERE character_id=?", (rec.gender, character_id))
        if rec.native_name:
            conn.execute("UPDATE character SET native_name=COALESCE(native_name, ?) WHERE character_id=?", (rec.native_name, character_id))
        if rec.image_url:
            conn.execute("UPDATE character SET image_url=COALESCE(image_url, ?) WHERE character_id=?", (rec.image_url, character_id))
        aliases = {rec.name, *rec.aliases}
        if rec.native_name:
            aliases.add(rec.native_name)
        conn.executemany(
            "INSERT OR IGNORE INTO character_alias(character_id, alias, source) VALUES(?,?,?)",
            [(character_id, a.strip(), rec.source) for a in aliases if a and a.strip()],
        )
        conn.executemany(
            "INSERT INTO character_text(character_id, source, kind, text) VALUES(?,?,?,?) "
            "ON CONFLICT(character_id, source, kind) DO UPDATE SET text=excluded.text",
            [(character_id, rec.source, k, t) for k, t in rec.texts.items() if t and t.strip()],
        )
        conn.executemany(
            "INSERT INTO character_tag(character_id, source, tag, weight) VALUES(?,?,?,?) "
            "ON CONFLICT(character_id, source, tag) DO UPDATE SET weight=excluded.weight",
            [(character_id, rec.source, t, w) for t, w in rec.tags.items()],
        )
        conn.executemany(
            "INSERT INTO character_trope(character_id, trope, trope_url, snippet) VALUES(?,?,?,?) "
            "ON CONFLICT(character_id, trope) DO UPDATE SET snippet=COALESCE(excluded.snippet, snippet)",
            [(character_id, t, u, s) for t, u, s in rec.tropes],
        )
        conn.executemany(
            "INSERT OR IGNORE INTO character_anime(character_id, anime_id, role, source) VALUES(?,?,?,?)",
            [(character_id, aid, role, rec.source) for aid, role in rec.anime],
        )


def mark_unresolved(rec: CharacterRecord, anime_id: int | None, reason: str) -> None:
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO unresolved(source, source_id, anime_id, name, payload, reason) VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(source, source_id) DO UPDATE SET anime_id=excluded.anime_id, name=excluded.name, "
            "payload=excluded.payload, reason=excluded.reason",
            (rec.source, str(rec.source_id), anime_id, rec.name, rec.model_dump_json(), reason),
        )


def recompute_ranks() -> None:
    """Rank = order by max(favourites across sources) desc. Drives all processing order.

    Only *meaningful* characters get a rank: at least one favourite, or a bio, or a MAIN/SUPPORTING role.
    Nameless extras ("Policeman B") keep rank NULL and are skipped by every downstream stage.
    """
    with db.tx() as conn:
        conn.execute("UPDATE character SET rank = NULL")
        conn.execute(
            """
            WITH eligible AS (
                SELECT c.character_id, MAX(COALESCE(c.favourites_anilist,0), COALESCE(c.favourites_mal,0)) AS fav
                FROM character c
                WHERE COALESCE(c.favourites_anilist,0) > 0 OR COALESCE(c.favourites_mal,0) > 0
                   OR EXISTS (SELECT 1 FROM character_text t WHERE t.character_id = c.character_id)
                   OR EXISTS (SELECT 1 FROM character_anime ca WHERE ca.character_id = c.character_id AND ca.role IN ('MAIN','SUPPORTING'))
            ),
            ranked AS (
                SELECT character_id, ROW_NUMBER() OVER (ORDER BY fav DESC, character_id) AS r FROM eligible
            )
            UPDATE character SET rank = (SELECT r FROM ranked WHERE ranked.character_id = character.character_id)
            """
        )
