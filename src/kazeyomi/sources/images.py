"""Official character imagery: MAL picture galleries, Danbooru `official_art` posts, AniList/MAL portraits.

Every row in `image` carries a `kind`:
  official_art  MAL character pictures (moderated: official art, screenshots, manga panels; fan art is
                not allowed there), Danbooru posts tagged official_art, the AniList/MAL portrait
  fan_art       Danbooru posts without the official_art tag (the original sample images)
  manga_panel   reserved for a later greyscale pass over official_art
  unknown

Progress per (character, source) lives in `image_fetch`, so every command is resumable.
Page fetches are rate-limited per host by `http`; downloads run in a small thread pool.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Iterable

from .. import config, db, http

log = logging.getLogger(__name__)

MAL_BASE = "https://myanimelist.net"
_MAL_IMG = re.compile(r"https://cdn\.myanimelist\.net/images/characters/(\d+)/(\d+)\.(jpg|jpeg|png|webp)")
_EXTS = {"jpg", "jpeg", "png", "webp"}
OFFICIAL_RATINGS = {"g", "s"}  # Danbooru: general + sensitive; questionable/explicit never


# ----------------------------------------------------------------------------- schema


def _unique_cols(conn, table: str) -> list[tuple[str, ...]]:
    out = []
    for ix in conn.execute(f"PRAGMA index_list({table})"):
        if ix["unique"]:
            out.append(tuple(r["name"] for r in conn.execute(f"PRAGMA index_info({ix['name']})")))
    return out


def ensure_schema() -> None:
    """Add image.kind (idempotent), backfill the existing Danbooru samples as fan_art, create image_fetch.

    Also rebuilds `image` when its uniqueness is still (source, source_url): one post may show several
    characters (official group art especially), so the key is (character_id, source, source_url).
    """
    with db.tx() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(image)")}
        if "kind" not in cols:
            conn.execute("ALTER TABLE image ADD COLUMN kind TEXT")
        if ("source", "source_url") in _unique_cols(conn, "image"):
            log.info("migrating image table: unique key -> (character_id, source, source_url)")
            conn.executescript(
                """
                CREATE TABLE image_new (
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
                    kind            TEXT,
                    UNIQUE (character_id, source, source_url)
                );
                INSERT INTO image_new SELECT image_id, character_id, source, source_id, source_url, local_path, width, height, tags_json, score, kind FROM image;
                DROP TABLE image;
                ALTER TABLE image_new RENAME TO image;
                CREATE INDEX IF NOT EXISTS idx_image_character ON image(character_id);
                """
            )
        conn.execute("UPDATE image SET kind='fan_art' WHERE kind IS NULL AND source='danbooru'")
        conn.execute("UPDATE image SET kind='unknown' WHERE kind IS NULL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS image_fetch (
                character_id INTEGER NOT NULL,
                source       TEXT NOT NULL,      -- mal_pics | danbooru_official | portrait
                n_found      INTEGER,
                n_saved      INTEGER,
                fetched_at   REAL,
                PRIMARY KEY (character_id, source)
            )
            """
        )


def _mark(character_id: int, source: str, n_found: int, n_saved: int | None) -> None:
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO image_fetch(character_id, source, n_found, n_saved, fetched_at) VALUES(?,?,?,?,?) "
            "ON CONFLICT(character_id, source) DO UPDATE SET n_found=excluded.n_found, n_saved=excluded.n_saved, fetched_at=excluded.fetched_at",
            (character_id, source, n_found, n_saved, time.time()),
        )


def _insert_image(character_id: int, source: str, source_id: str, url: str, dest: Path, kind: str,
                  width: int | None = None, height: int | None = None, tags: dict | None = None, score: int | None = None) -> None:
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO image(character_id, source, source_id, source_url, local_path, width, height, tags_json, score, kind) "
            "VALUES(?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(character_id, source, source_url) DO UPDATE SET kind=excluded.kind, local_path=COALESCE(image.local_path, excluded.local_path), "
            "width=COALESCE(excluded.width, image.width), height=COALESCE(excluded.height, image.height), "
            "tags_json=COALESCE(excluded.tags_json, image.tags_json), score=COALESCE(excluded.score, image.score)",
            (character_id, source, source_id, url, str(dest.relative_to(config.PROJECT_ROOT)), width, height,
             json.dumps(tags) if tags else None, score, kind),
        )


class _Downloads:
    """Bounded thread pool so page fetching never runs far ahead of downloading."""

    def __init__(self, workers: int, max_pending: int = 64) -> None:
        self.ex = ThreadPoolExecutor(max_workers=workers)
        self.pending: set[Future] = set()
        self.max_pending = max_pending
        self.saved = 0
        self.failed = 0
        self.lock = threading.Lock()

    def submit(self, fn, *args) -> None:
        while len(self.pending) >= self.max_pending:
            done, _ = wait(self.pending, return_when="FIRST_COMPLETED")
            self.pending -= done
        f = self.ex.submit(self._run, fn, *args)
        self.pending.add(f)

    def _run(self, fn, *args) -> None:
        try:
            ok = fn(*args)
        except Exception as e:  # noqa: BLE001
            log.warning("download task failed: %s", e)
            ok = False
        with self.lock:
            if ok:
                self.saved += 1
            else:
                self.failed += 1

    def drain(self) -> None:
        wait(self.pending)
        self.pending.clear()

    def close(self) -> None:
        self.drain()
        self.ex.shutdown()


# ----------------------------------------------------------------------------- MAL pictures


def parse_mal_pictures(html: str) -> list[tuple[str, str]]:
    """(image_id, url) for every full-size character picture on a MAL `/pics` page, in page order, deduplicated."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _MAL_IMG.finditer(html):
        url = m.group(0)
        if url in seen:
            continue
        seen.add(url)
        out.append((m.group(2), url))
    return out


def _save_mal_picture(character_id: int, img_id: str, url: str) -> bool:
    ext = url.rsplit(".", 1)[-1]
    dest = config.IMAGES_DIR / str(character_id) / f"mal_{img_id}.{ext}"
    if not http.download(url, dest, source="mal"):
        return False
    _insert_image(character_id, "mal", img_id, url, dest, "official_art")
    return True


def _only(character_ids: list[int] | None) -> str:
    """SQL fragment restricting a selection to given characters (ids are integers, inlined)."""
    if not character_ids:
        return ""
    return "AND c.character_id IN (" + ",".join(str(int(c)) for c in character_ids) + ")"


def fetch_mal_pictures(limit: int | None = None, workers: int = 4, character_ids: list[int] | None = None) -> None:
    """One `/character/<id>/_/pics` page per character with a MAL id (rank order), download every picture."""
    ensure_schema()
    only = _only(character_ids)
    rows = db.all_rows(
        f"""
        SELECT cs.character_id, cs.source_id AS mal_id FROM character_source cs
        JOIN character c USING(character_id)
        LEFT JOIN image_fetch f ON f.character_id = cs.character_id AND f.source = 'mal_pics'
        WHERE cs.source = 'mal' AND f.character_id IS NULL {only}
        ORDER BY c.rank IS NULL, c.rank
        """
    )
    if limit:
        rows = rows[:limit]
    log.info("mal pictures: %d characters to fetch, %d download workers", len(rows), workers)
    dl = _Downloads(workers)
    stats: Counter[str] = Counter()
    t0 = time.time()
    try:
        for i, r in enumerate(rows, 1):
            cid, mal_id = r["character_id"], r["mal_id"]
            try:
                resp = http.get(f"{MAL_BASE}/character/{mal_id}/_/pics", source="mal", ext="html")
            except Exception as e:  # noqa: BLE001
                log.warning("mal pics %s failed: %s", mal_id, e)
                stats["error"] += 1
                continue
            if resp.status != 200 or not resp.text:
                _mark(cid, "mal_pics", 0, 0)
                stats["missing"] += 1
                continue
            pics = parse_mal_pictures(resp.text)
            for img_id, url in pics:
                dl.submit(_save_mal_picture, cid, img_id, url)
            _mark(cid, "mal_pics", len(pics), None)  # saved count comes from the image table; downloads are idempotent
            stats["ok"] += 1
            stats["pictures"] += len(pics)
            if i % 100 == 0:
                log.info("mal pictures %d/%d %s saved=%d failed=%d (%.0f chars/min)", i, len(rows), dict(stats), dl.saved, dl.failed, i / max(1, time.time() - t0) * 60)
    finally:
        dl.close()
    log.info("mal pictures done: %s saved=%d failed=%d", dict(stats), dl.saved, dl.failed)


# ----------------------------------------------------------------------------- Danbooru official_art


def _danbooru_json(params: dict) -> list:
    resp = http.get(f"{config.DANBOORU_URL}/posts.json", source="danbooru", params=params)
    if resp.status != 200 or not resp.text:
        return []
    data = json.loads(resp.text)
    return data if isinstance(data, list) else []


def official_posts(tag: str, max_posts: int = 0, page_size: int = 200) -> list[dict]:
    """All posts tagged `<tag> official_art` (anonymous API: 2 tags max), newest first, filtered client-side."""
    out: list[dict] = []
    page = 1
    while True:
        batch = _danbooru_json({"tags": f"{tag} official_art", "limit": page_size, "page": page})
        out.extend(filter_official(batch))
        if len(batch) < page_size or (max_posts and len(out) >= max_posts) or page >= 50:
            break
        page += 1
    return out[:max_posts] if max_posts else out


def filter_official(posts: Iterable[dict]) -> list[dict]:
    return [
        p for p in posts
        if not p.get("is_deleted") and not p.get("is_banned") and p.get("rating") in OFFICIAL_RATINGS
        and p.get("large_file_url") and p.get("file_ext") in _EXTS
    ]


def _save_danbooru_post(character_id: int, p: dict) -> bool:
    url = p["large_file_url"]
    ext = url.rsplit(".", 1)[-1].split("?")[0]
    dest = config.IMAGES_DIR / "_shared" / "danbooru" / f"{p['id']}.{ext}"  # one file per post, rows per character
    if not http.download(url, dest, source="danbooru"):
        return False
    _insert_image(
        character_id, "danbooru", str(p["id"]), url, dest, "official_art", p.get("image_width"), p.get("image_height"),
        {"general": p.get("tag_string_general"), "character": p.get("tag_string_character"), "copyright": p.get("tag_string_copyright"),
         "meta": p.get("tag_string_meta"), "rating": p.get("rating")},
        p.get("score"),
    )
    return True


def fetch_danbooru_official(limit: int | None = None, max_per_character: int = 0, workers: int = 2, character_ids: list[int] | None = None) -> None:
    """For every character with a found Danbooru tag: all `official_art` posts (0 = no cap)."""
    ensure_schema()
    only = _only(character_ids)
    rows = db.all_rows(
        f"""
        SELECT d.character_id, d.tag FROM danbooru_tag d
        JOIN character c USING(character_id)
        LEFT JOIN image_fetch f ON f.character_id = d.character_id AND f.source = 'danbooru_official'
        WHERE d.status = 'found' AND d.tag IS NOT NULL AND f.character_id IS NULL {only}
        ORDER BY c.rank IS NULL, c.rank
        """
    )
    if limit:
        rows = rows[:limit]
    log.info("danbooru official_art: %d characters, cap %s per character, %d download workers", len(rows), max_per_character or "none", workers)
    dl = _Downloads(workers)
    stats: Counter[str] = Counter()
    t0 = time.time()
    try:
        for i, r in enumerate(rows, 1):
            cid, tag = r["character_id"], r["tag"]
            try:
                posts = official_posts(tag, max_posts=max_per_character)
            except Exception as e:  # noqa: BLE001
                log.warning("danbooru official %s failed: %s", tag, e)
                stats["error"] += 1
                continue
            for p in posts:
                dl.submit(_save_danbooru_post, cid, p)
            _mark(cid, "danbooru_official", len(posts), None)
            stats["ok" if posts else "none"] += 1
            stats["posts"] += len(posts)
            if i % 100 == 0:
                log.info("danbooru official %d/%d %s saved=%d failed=%d (%.0f chars/min)", i, len(rows), dict(stats), dl.saved, dl.failed, i / max(1, time.time() - t0) * 60)
    finally:
        dl.close()
    log.info("danbooru official done: %s saved=%d failed=%d", dict(stats), dl.saved, dl.failed)


# ----------------------------------------------------------------------------- portraits


def _save_portrait(character_id: int, url: str) -> bool:
    source = "anilist" if "anilist" in url else "mal"
    ext = url.rsplit(".", 1)[-1].split("?")[0].lower()
    if ext not in _EXTS:
        ext = "jpg"
    dest = config.IMAGES_DIR / str(character_id) / f"portrait_{source}.{ext}"
    if not http.download(url, dest, source=source):
        _mark(character_id, "portrait", 1, 0)
        return False
    _insert_image(character_id, source, f"portrait:{character_id}", url, dest, "official_art")
    _mark(character_id, "portrait", 1, 1)
    return True


def fetch_portraits(limit: int | None = None, workers: int = 4, character_ids: list[int] | None = None) -> None:
    """Download the one portrait stored in character.image_url (AniList, else MAL) for every ranked character."""
    ensure_schema()
    only = _only(character_ids)
    rows = db.all_rows(
        f"""
        SELECT c.character_id, c.image_url FROM character c
        LEFT JOIN image_fetch f ON f.character_id = c.character_id AND f.source = 'portrait'
        WHERE c.image_url IS NOT NULL AND c.image_url NOT LIKE '%default%' AND f.character_id IS NULL {only}
        ORDER BY c.rank IS NULL, c.rank
        """
    )
    if limit:
        rows = rows[:limit]
    log.info("portraits: %d to download with %d workers", len(rows), workers)
    dl = _Downloads(workers, max_pending=workers * 4)
    t0 = time.time()
    try:
        for i, r in enumerate(rows, 1):
            dl.submit(_save_portrait, r["character_id"], r["image_url"])
            if i % 500 == 0:
                log.info("portraits %d/%d saved=%d failed=%d (%.0f/min)", i, len(rows), dl.saved, dl.failed, i / max(1, time.time() - t0) * 60)
    finally:
        dl.close()
    log.info("portraits done: saved=%d failed=%d", dl.saved, dl.failed)


def summary() -> list[dict]:
    ensure_schema()
    return [dict(r) for r in db.all_rows(
        "SELECT source, kind, COUNT(*) AS n, COUNT(DISTINCT character_id) AS characters FROM image WHERE local_path IS NOT NULL GROUP BY source, kind ORDER BY n DESC"
    )]
