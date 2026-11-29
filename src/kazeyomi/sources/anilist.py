"""AniList GraphQL: anime popularity stats and per-anime character casts.

AniList caps `Page` listings at 5000 results, so characters are enumerated
per anime (ordered by anime popularity) instead of via Page.characters.
Several anime are batched into one request via GraphQL aliases.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Iterable

from .. import config, db, http, store
from ..models import CharacterRecord

log = logging.getLogger(__name__)
SOURCE = "anilist"

MEDIA_FIELDS = """
  id idMal popularity favourites averageScore episodes format seasonYear
  title { romaji english native } synonyms
"""

CHARACTER_FIELDS = """
  id
  name { full native alternative alternativeSpoiler }
  description(asHtml: false)
  image { large }
  favourites gender age bloodType
  dateOfBirth { year month day }
"""


def _gql(query: str, cache: bool = True) -> dict[str, Any]:
    resp = http.post_json(config.ANILIST_URL, source=SOURCE, body={"query": query}, cache=cache)
    data = resp.json()
    if "errors" in data and not data.get("data"):
        raise RuntimeError(f"AniList error: {data['errors'][:2]}")
    return data["data"]


def _batched(seq: list[Any], n: int) -> Iterable[list[Any]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


# ---------------------------------------------------------------- media stats
def fetch_media_stats(batch: int = 30) -> int:
    """Fill popularity/titles for every anime with an anilist_id. Idempotent."""
    rows = db.all_rows("SELECT anime_id, anilist_id FROM anime WHERE anilist_id IS NOT NULL AND popularity IS NULL")
    ids = [(r["anime_id"], r["anilist_id"]) for r in rows]
    log.info("fetching stats for %d anime", len(ids))
    done = 0
    for chunk in _batched(ids, batch):
        parts = [f"m{aid}: Media(id: {alid}, type: ANIME) {{ {MEDIA_FIELDS} }}" for aid, alid in chunk]
        data = _gql("query { " + " ".join(parts) + " }")
        with db.tx() as conn:
            for aid, _ in chunk:
                m = data.get(f"m{aid}")
                if not m:
                    conn.execute("UPDATE anime SET popularity=0 WHERE anime_id=?", (aid,))
                    continue
                t = m.get("title") or {}
                conn.execute(
                    "UPDATE anime SET popularity=?, title_english=COALESCE(?, title_english), "
                    "title_native=COALESCE(?, title_native), "
                    "year=COALESCE(year, ?), episodes=COALESCE(episodes, ?) WHERE anime_id=?",
                    (m.get("popularity") or 0, t.get("english"), t.get("native"),
                     m.get("seasonYear"), m.get("episodes"), aid),
                )
                if m.get("idMal"):
                    conn.execute(
                        "UPDATE anime SET mal_id=? WHERE anime_id=? AND mal_id IS NULL "
                        "AND NOT EXISTS (SELECT 1 FROM anime a2 WHERE a2.mal_id=?)",
                        (m["idMal"], aid, m["idMal"]),
                    )
        done += len(chunk)
        if done % 400 == 0:
            log.info("stats: %d/%d", done, len(ids))
    return done


# ------------------------------------------------------------ character casts
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_MARK = re.compile(r"(~!|!~|__|\*\*|~~~)")


def clean_description(text: str | None) -> str:
    if not text:
        return ""
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_MARK.sub("", text)
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _record_from_node(node: dict[str, Any], anime_id: int, role: str | None, raw_key: str) -> CharacterRecord:
    name = node.get("name") or {}
    aliases = [a for a in (name.get("alternative") or []) if a] + [a for a in (name.get("alternativeSpoiler") or []) if a]
    desc = clean_description(node.get("description"))
    return CharacterRecord(
        source=SOURCE,
        source_id=str(node["id"]),
        source_url=f"https://anilist.co/character/{node['id']}",
        name=(name.get("full") or "").strip() or f"anilist:{node['id']}",
        native_name=name.get("native"),
        aliases=aliases,
        gender=node.get("gender"),
        age=str(node["age"]) if node.get("age") else None,
        favourites=node.get("favourites"),
        image_url=(node.get("image") or {}).get("large"),
        texts={"bio": desc} if desc else {},
        anime=[(anime_id, role)],
        raw_path=raw_key,
    )


def _ingest_record(rec: CharacterRecord) -> None:
    cid = db.character_id_for(SOURCE, rec.source_id)
    if cid is not None:
        store.attach(rec, cid, match_method="origin", match_score=1.0)
        return
    # Order independence: if another source (e.g. MAL) already created this character in the same anime, merge.
    from ..resolve import resolver

    m = resolver.match(rec, [a for a, _ in rec.anime])
    if m and db.one("SELECT 1 FROM character_source WHERE character_id=? AND source=?", (m.character_id, SOURCE)) is None:
        store.attach(rec, m.character_id, match_method=m.method, match_score=m.score)
        with db.tx() as conn:
            conn.execute("UPDATE character SET canonical_name=?, image_url=COALESCE(?, image_url) WHERE character_id=?",
                         (rec.name, rec.image_url, m.character_id))
        return
    store.create_character(rec)


def fetch_characters(
    target_characters: int | None = None,
    media_per_request: int = 5,
    per_page: int = 25,
    min_popularity: int = 0,
) -> int:
    """Fetch casts for anime in popularity order until `target_characters` distinct characters exist."""
    target = target_characters or config.TARGET_CHARACTERS
    done_ids = {r["anime_id"] for r in db.all_rows("SELECT anime_id FROM anime WHERE tvtropes_page IS NOT NULL OR 0")}  # placeholder no-op
    state = json.loads(db.get_state("anilist_cast_done", "[]") or "[]")
    done_ids = set(state)
    rows = db.all_rows(
        "SELECT anime_id, anilist_id FROM anime WHERE anilist_id IS NOT NULL AND popularity >= ? "
        "ORDER BY popularity DESC, anime_id",
        (min_popularity,),
    )
    todo = [(r["anime_id"], r["anilist_id"]) for r in rows if r["anime_id"] not in done_ids]
    log.info("%d anime pending, %d already done", len(todo), len(done_ids))

    def count() -> int:
        return int(db.scalar("SELECT COUNT(*) FROM character_source WHERE source=?", (SOURCE,)) or 0)

    n = count()
    for chunk in _batched(todo, media_per_request):
        if n >= target:
            log.info("target reached: %d characters", n)
            break
        # page state per media in this chunk
        pending = {aid: (alid, 1) for aid, alid in chunk}
        while pending:
            parts = []
            for aid, (alid, page) in pending.items():
                parts.append(
                    f"m{aid}: Media(id: {alid}, type: ANIME) {{ id characters(page: {page}, perPage: {per_page}, "
                    f"sort: [ROLE, RELEVANCE, ID]) {{ pageInfo {{ hasNextPage }} edges {{ role node {{ {CHARACTER_FIELDS} }} }} }} }}"
                )
            query = "query { " + " ".join(parts) + " }"
            data = _gql(query)
            raw_key = http.raw_path_for(SOURCE, config.ANILIST_URL + "#" + json.dumps({"query": query}, sort_keys=True))
            next_pending: dict[int, tuple[int, int]] = {}
            for aid, (alid, page) in pending.items():
                m = data.get(f"m{aid}")
                if not m:
                    continue
                chars = m.get("characters") or {}
                for edge in chars.get("edges") or []:
                    node = edge.get("node")
                    if not node:
                        continue
                    _ingest_record(_record_from_node(node, aid, edge.get("role"), raw_key))
                if (chars.get("pageInfo") or {}).get("hasNextPage") and page < 40:
                    next_pending[aid] = (alid, page + 1)
            pending = next_pending
        done_ids.update(aid for aid, _ in chunk)
        db.set_state("anilist_cast_done", json.dumps(sorted(done_ids)))
        n = count()
        if len(done_ids) % 50 < media_per_request:
            log.info("casts: %d anime done, %d characters", len(done_ids), n)
    store.recompute_ranks()
    return n
