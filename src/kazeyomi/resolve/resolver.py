"""Match a source record to a canonical character, scoped to shared anime.

Strategy (in order):
  1. native-name exact match among candidates in the same anime
  2. token-set key exact match (any alias) among candidates
  3. rapidfuzz token_set_ratio >= 90 with a margin >= 5 over the runner-up
Candidates = characters already linked to any of the record's anime_ids.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from rapidfuzz import fuzz

from .. import db
from ..models import CharacterRecord
from . import names

log = logging.getLogger(__name__)


@dataclass
class Match:
    character_id: int
    method: str
    score: float


def _candidates(anime_ids: list[int]) -> dict[int, dict]:
    if not anime_ids:
        return {}
    q = ",".join("?" * len(anime_ids))
    rows = db.all_rows(
        f"""SELECT c.character_id, c.canonical_name, c.native_name, a.alias
            FROM character c
            JOIN character_anime ca ON ca.character_id = c.character_id
            LEFT JOIN character_alias a ON a.character_id = c.character_id
            WHERE ca.anime_id IN ({q})""",
        tuple(anime_ids),
    )
    cands: dict[int, dict] = {}
    for r in rows:
        c = cands.setdefault(
            r["character_id"],
            {"name": r["canonical_name"], "native": set(), "keys": set(), "aliases": set()},
        )
        if r["native_name"]:
            c["native"].add(names.normalize_native(r["native_name"]))
        c["keys"].add(names.token_key(r["canonical_name"]))
        if r["alias"]:
            if names.is_cjk(r["alias"]):
                c["native"].add(names.normalize_native(r["alias"]))
            else:
                c["keys"].add(names.token_key(r["alias"]))
                c["aliases"].add(r["alias"])
    return cands


def match(rec: CharacterRecord, anime_ids: list[int], fuzzy_threshold: float = 90.0) -> Match | None:
    cands = _candidates(anime_ids)
    if not cands:
        return None
    # 1. native name
    if rec.native_name:
        nn = names.normalize_native(rec.native_name)
        hits = [cid for cid, c in cands.items() if nn and nn in c["native"]]
        if len(hits) == 1:
            return Match(hits[0], "native", 1.0)
    # 2. token key exact
    keys = names.variants(rec.name, rec.aliases)
    hits = [cid for cid, c in cands.items() if keys & c["keys"]]
    if len(hits) == 1:
        return Match(hits[0], "exact", 1.0)
    if len(hits) > 1:
        # prefer the one whose canonical name matches exactly
        exact = [cid for cid in hits if names.token_key(cands[cid]["name"]) == names.token_key(rec.name)]
        if len(exact) == 1:
            return Match(exact[0], "exact", 0.95)
        return None  # ambiguous; leave unresolved
    # 3. fuzzy
    me = names.normalize(rec.name)
    scored = []
    for cid, c in cands.items():
        best = max(
            (fuzz.token_set_ratio(me, names.normalize(n)) for n in [c["name"], *c["aliases"]]),
            default=0.0,
        )
        scored.append((best, cid))
    scored.sort(reverse=True)
    if scored and scored[0][0] >= fuzzy_threshold:
        if len(scored) == 1 or scored[0][0] - scored[1][0] >= 5:
            return Match(scored[0][1], "fuzzy", scored[0][0] / 100)
    return None


def resolve_pending() -> None:
    """Retry resolution for records previously marked unresolved."""
    from .. import store

    rows = db.all_rows("SELECT source, source_id, anime_id, payload FROM unresolved")
    log.info("retrying %d unresolved records", len(rows))
    fixed = 0
    for r in rows:
        rec = CharacterRecord.model_validate_json(r["payload"])
        anime_ids = [a for a, _ in rec.anime] or ([r["anime_id"]] if r["anime_id"] else [])
        m = match(rec, anime_ids)
        if m:
            store.attach(rec, m.character_id, match_method=m.method, match_score=m.score)
            with db.tx() as conn:
                conn.execute("DELETE FROM unresolved WHERE source=? AND source_id=?", (r["source"], r["source_id"]))
            fixed += 1
    log.info("resolved %d", fixed)
