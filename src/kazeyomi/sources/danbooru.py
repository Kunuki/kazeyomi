"""Danbooru: per-character visual tag profiles and sample illustrations.

Tag resolution for a character:
  1. wiki_pages other_names match on the native (Japanese) name   -> strongest signal
  2. tags.json name_matches on romaji variants (category 4 = character), ordered by post count
A candidate is accepted if its post_count >= MIN_POSTS and (when we know the anime's
copyright tag) the copyright tag co-occurs in the character's posts.
"""
from __future__ import annotations

import logging
import re
from collections import Counter

from .. import config, db, http
from ..resolve import names

log = logging.getLogger(__name__)
SOURCE = "danbooru"
MIN_POSTS = 15
POSTS_SAMPLE = 200

# Tags that say nothing about the character herself.
_EXCLUDE = {"genderswap", "genderswap_(mtf)", "genderswap_(ftm)", "cosplay", "aged_down", "aged_up", "alternate_costume",
            "crossover", "parody", "fusion", "animalization", "furrification", "personification", "chibi", "meme"}
_META_PREFIXES = ("commentary", "translated", "highres", "absurdres", "bad_", "artist_", "official_art", "scan",
                  "patreon", "pixiv", "twitter", "fanbox", "alternate_", "check_", "mixed-language", "partial_commentary",
                  "photoshop", "third-party", "symbol-only", "variant_set", "revision", "resolution_mismatch", "non-web_source")
_META_TAGS = {
    "solo", "1girl", "1boy", "2girls", "2boys", "3girls", "multiple_girls", "multiple_boys", "looking_at_viewer",
    "simple_background", "white_background", "upper_body", "full_body", "cowboy_shot", "portrait", "close-up",
    "blurry", "depth_of_field", "signature", "dated", "english_text", "speech_bubble", "character_name",
    "copyright_name", "text_focus", "monochrome", "greyscale", "sketch", "lineart", "border", "letterboxed",
    "blurry_background", "outdoors", "indoors", "day", "night", "sky", "cloud", "tree", "grass", "water",
    "from_side", "from_behind", "from_above", "from_below", "dutch_angle", "profile", "standing", "sitting",
    "out_of_frame", "twitter_username", "watermark", "web_address", "artist_name", "virtual_youtuber", "6+boys", "6+girls",
    "english_commentary", "chinese_commentary", "korean_commentary", "japanese_commentary", "spanish_commentary",
    "holding", "parody", "cosplay", "crossover", "comic", "4koma", "username", "page_number", "sample_watermark",
}


def _ensure_tables() -> None:
    from . import images

    images.ensure_schema()
    with db.tx() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS danbooru_tag (
                character_id INTEGER PRIMARY KEY REFERENCES character(character_id),
                tag          TEXT,
                post_count   INTEGER,
                method       TEXT,
                status       TEXT NOT NULL   -- found | not_found | ambiguous
            );
            """
        )


def _get_json(path: str, params: dict) -> list | dict:
    resp = http.get(f"{config.DANBOORU_URL}/{path}", source=SOURCE, params=params)
    if resp.status != 200 or not resp.text:
        return []
    return resp.json()


def _romaji_candidates(name: str, aliases: list[str]) -> list[str]:
    """Danbooru uses surname_givenname; we try both orders of the primary name plus aliases."""
    out: list[str] = []
    for n in [name, *aliases]:
        if not n or names.is_cjk(n):
            continue
        toks = names.normalize(n).split()
        if not toks:
            continue
        if len(toks) == 1:
            out.append(toks[0])
        else:
            out.append("_".join(toks))
            out.append("_".join(reversed(toks)))
    seen, uniq = set(), []
    for o in out:
        if o not in seen:
            seen.add(o)
            uniq.append(o)
    return uniq[:6]


def find_tag(character_id: int) -> tuple[str | None, int, str]:
    row = db.one("SELECT canonical_name, native_name FROM character WHERE character_id=?", (character_id,))
    aliases = [r["alias"] for r in db.all_rows("SELECT alias FROM character_alias WHERE character_id=?", (character_id,))]
    cands: list[tuple[str, int, str]] = []
    native = [row["native_name"], *[a for a in aliases if names.is_cjk(a)]] if row else []
    for nn in [n for n in native if n][:3]:
        if cands:
            break
        for w in _get_json("wiki_pages.json", {"search[other_names_match]": nn, "limit": 5}) or []:
            title = w.get("title", "")
            if title:
                t = _get_json("tags.json", {"search[name]": title, "limit": 1})
                if t and t[0].get("category") == 4:
                    cands.append((title, t[0]["post_count"], "native"))
    if not cands and row:
        for q in _romaji_candidates(row["canonical_name"], [a for a in aliases if not names.is_cjk(a)]):
            for t in _get_json(
                "tags.json",
                {"search[name_matches]": f"{q}*", "search[category]": 4, "search[order]": "count", "limit": 5},
            ) or []:
                cands.append((t["name"], t["post_count"], "romaji"))
    cands = [c for c in cands if c[1] >= MIN_POSTS]
    if not cands:
        return None, 0, "not_found"
    cands.sort(key=lambda c: (c[2] != "native", -c[1]))
    best = cands[0]
    # romaji wildcard matches are risky when several strong candidates exist
    if best[2] == "romaji":
        strong = [c for c in cands if c[1] >= best[1] * 0.3]
        if len({c[0] for c in strong}) > 1:
            return best[0], best[1], "ambiguous"
    return best[0], best[1], best[2]


def tag_profile(posts: list[dict]) -> dict[str, float]:
    """Fraction of posts carrying each general tag (meta tags removed)."""
    if not posts:
        return {}
    cnt: Counter[str] = Counter()
    for p in posts:
        for t in (p.get("tag_string_general") or "").split():
            if t in _META_TAGS or t.startswith(_META_PREFIXES):
                continue
            cnt[t] += 1
    n = len(posts)
    return {t: round(c / n, 4) for t, c in cnt.items() if c / n >= 0.08}


def fetch_character(character_id: int, images: bool, tag: str | None = None, method: str | None = None) -> str:
    """Resolve the tag (unless given, e.g. by danbooru_assign) and build the profile."""
    if tag is None:
        tag, post_count, method = find_tag(character_id)
    else:
        post_count = db.scalar("SELECT post_count FROM danbooru_tag WHERE character_id=?", (character_id,)) or 0
        method = method or "anime"
    status = "found" if tag and method != "ambiguous" else method
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO danbooru_tag(character_id, tag, post_count, method, status) VALUES(?,?,?,?,?) "
            "ON CONFLICT(character_id) DO UPDATE SET tag=excluded.tag, post_count=excluded.post_count, "
            "method=excluded.method, status=excluded.status",
            (character_id, tag, post_count, method, status),
        )
    if status != "found":
        return status
    # Anonymous searches allow at most 2 tags (metatags count), so filter rating/solo client-side.
    # Newest general-rated posts (score-ranked posts over-represent fan-service and genderswap art).
    raw = _get_json("posts.json", {"tags": f"{tag} rating:g", "limit": POSTS_SAMPLE}) or []
    raw = [p for p in raw if not p.get("is_deleted") and not (_EXCLUDE & set((p.get("tag_string_general") or "").split()))]
    # Profile only from posts where this is the only character, so other characters' hair/eyes don't leak in.
    posts = [p for p in raw if (p.get("tag_string_character") or "").split() == [tag]]
    if len(posts) < 15:
        posts = raw
    profile = tag_profile(posts)
    with db.tx() as conn:
        conn.execute("DELETE FROM character_tag WHERE character_id=? AND source=?", (character_id, SOURCE))
        conn.executemany(
            "INSERT INTO character_tag(character_id, source, tag, weight) VALUES(?,?,?,?)",
            [(character_id, SOURCE, t, w) for t, w in profile.items()],
        )
        conn.execute(
            "INSERT INTO character_source(character_id, source, source_id, source_url, fetched_at, match_method, match_score) "
            "VALUES(?,?,?,?,strftime('%s','now'),?,?) ON CONFLICT(source, source_id) DO UPDATE SET character_id=excluded.character_id",
            (character_id, SOURCE, tag, f"{config.DANBOORU_URL}/posts?tags={tag}", method, 1.0),
        )
    if images:
        _download_images(character_id, tag, posts)
    return status


def _download_images(character_id: int, tag: str, posts: list[dict]) -> None:
    picked = [
        p for p in posts
        if p.get("large_file_url") and p.get("file_ext") in {"jpg", "png", "webp"} and p.get("rating") == "g"
        and "solo" in (p.get("tag_string_general") or "").split()
    ][: config.IMAGES_PER_CHARACTER]
    for p in picked:
        url = p["large_file_url"]
        ext = url.rsplit(".", 1)[-1].split("?")[0]
        dest = config.IMAGES_DIR / str(character_id) / f"danbooru_{p['id']}.{ext}"
        if http.download(url, dest, source=SOURCE):
            with db.tx() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO image(character_id, source, source_id, source_url, local_path, width, height, tags_json, score, kind) "
                    "VALUES(?,?,?,?,?,?,?,?,?,'fan_art')",
                    (
                        character_id, SOURCE, str(p["id"]), url, str(dest.relative_to(config.PROJECT_ROOT)),
                        p.get("image_width"), p.get("image_height"),
                        __import__("json").dumps({"general": p.get("tag_string_general"), "character": p.get("tag_string_character"),
                                                  "copyright": p.get("tag_string_copyright")}),
                        p.get("score"),
                    ),
                )


def fetch_all(limit: int | None = None, images: bool = True, workers: int = 4, character_ids: list[int] | None = None) -> None:
    """Thread pool: the per-host token bucket is shared, SQLite connections are per thread (WAL)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    _ensure_tables()
    only = ("AND c.character_id IN (" + ",".join(str(int(c)) for c in character_ids) + ") ") if character_ids else ""
    rows = db.all_rows(
        "SELECT c.character_id, c.rank FROM character c "
        "LEFT JOIN danbooru_tag d ON d.character_id = c.character_id "
        "WHERE d.character_id IS NULL AND c.rank IS NOT NULL " + only + "ORDER BY c.rank"
    )
    if limit:
        rows = rows[:limit]
    log.info("danbooru: %d characters to process with %d workers", len(rows), workers)
    stats: Counter[str] = Counter()

    def work(r):
        try:
            return fetch_character(r["character_id"], images=images and r["rank"] <= config.IMAGE_TOP_N)
        except Exception as e:  # noqa: BLE001
            log.warning("danbooru %s failed: %s", r["character_id"], e)
            return "error"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(work, r) for r in rows]
        for i, f in enumerate(as_completed(futures), 1):
            stats[f.result()] += 1
            if i % 200 == 0:
                log.info("danbooru %d/%d %s", i, len(rows), dict(stats))
    log.info("danbooru done: %s", dict(stats))
