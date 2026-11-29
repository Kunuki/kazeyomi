"""Anime screenshots from the deepghs mirror of fancaps.net on Hugging Face (`deepghs/fancaps_full`).

fancaps.net itself refuses scripted access (403, robots `ai-train=no`), so everything comes from the mirror,
which is gated: accept the terms on the dataset page, then `uv run hf auth login` once. The hub library reads
the stored token; nothing here handles credentials.

Mirror layout (2025-09-05): 29.0M 1920x1080 JPEGs in 1000 tar shards `images/NNNN.tar` (shard = id % 1000),
each with `images/NNNN.json` giving {filename: {offset, size, sha256}}, so single files are fetched with HTTP
range requests. Nine `tables/table-N.parquet` hold per-image metadata: show (`bangumi_id/name`), episode,
auto-tagger tags (Danbooru vocabulary, 2,503 character tags), rating and face boxes.

Commands:
  al fetch fancaps-meta     download tag vocabulary + tables (~1.9 GB) and print schema / coverage
  al fetch fancaps-select   map shows to our anime, pick the subset, fill fancaps_* tables
  al fetch fancaps-images   download the selected screenshots (resumable), link them to characters
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from .. import config, db, http

log = logging.getLogger(__name__)

REPO = "deepghs/fancaps_full"
INDEX_REPO = "deepghs/fancaps_animes"
HF_DIR = config.RAW_DIR / "fancaps" / "hf"
SHARED_DIR = config.IMAGES_DIR / "_shared" / "fancaps"
N_SHARDS = 1000
OK_RATINGS = ("general", "sensitive")
TITLE_MATCH = 92


# ----------------------------------------------------------------------------- hub files


def _download(repo: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename, cache_dir=str(HF_DIR)))


def _list(repo: str, prefix: str) -> list[str]:
    from huggingface_hub import HfApi

    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix))


def fetch_meta(tables: bool = True) -> dict[str, Path]:
    HF_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {"animes": _download(INDEX_REPO, "animes.parquet"), "tags": _download(REPO, "tags.parquet")}
    if tables:
        for f in _list(REPO, "tables/"):
            log.info("downloading %s", f)
            out[f] = _download(REPO, f)
    return out


def _table_paths() -> list[Path]:
    return sorted(HF_DIR.glob("**/tables/table-*.parquet"))


def inspect(files: dict[str, Path]) -> None:
    import polars as pl

    animes = pl.read_parquet(files["animes"])
    ours = {r["mal_id"] for r in db.all_rows("SELECT mal_id FROM anime WHERE mal_id IS NOT NULL")}
    ids = {int(x) for x in animes["id"].to_list() if x is not None}
    log.info("index: %d anime, %d in our anime table, %d images listed", len(animes), len(ids & ours), animes["fancaps_images"].sum())
    tags = pl.read_parquet(files["tags"])
    log.info("tags.parquet: %s %s", tags.shape, tags.columns)
    print(tags.head(10))
    for name, p in files.items():
        if name.startswith("tables/"):
            lf = pl.scan_parquet(p)
            log.info("%s: %d rows, schema %s", name, lf.select(pl.len()).collect().item(), dict(lf.collect_schema()))
            print(lf.head(5).collect())
            break


# ----------------------------------------------------------------------------- schema


def ensure_schema() -> None:
    with db.tx() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS fancaps_anime (
                bangumi_id   INTEGER PRIMARY KEY,
                bangumi_name TEXT,
                anime_id     INTEGER REFERENCES anime(anime_id),
                method       TEXT,                 -- index | title | none
                n_images     INTEGER,
                n_episodes   INTEGER
            );
            CREATE TABLE IF NOT EXISTS fancaps_image (
                id           INTEGER PRIMARY KEY,  -- fancaps image id; file is images/<id % 1000>.tar
                bangumi_id   INTEGER,
                episode_id   INTEGER,
                episode_name TEXT,
                width        INTEGER,
                height       INTEGER,
                file_size    INTEGER,
                rating       TEXT,
                has_face     INTEGER,
                face_count   INTEGER,
                tags_json    TEXT,
                reason       TEXT NOT NULL,        -- character | sample | both
                status       TEXT NOT NULL DEFAULT 'pending',  -- pending | done | missing | failed
                local_path   TEXT,
                sha256       TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_fi_status ON fancaps_image(status);
            CREATE INDEX IF NOT EXISTS idx_fi_bangumi ON fancaps_image(bangumi_id);
            CREATE TABLE IF NOT EXISTS fancaps_image_character (
                id           INTEGER NOT NULL REFERENCES fancaps_image(id),
                character_id INTEGER NOT NULL,
                tag          TEXT,
                PRIMARY KEY (id, character_id)
            );
            CREATE INDEX IF NOT EXISTS idx_fic_char ON fancaps_image_character(character_id);
            """
        )


# ----------------------------------------------------------------------------- selection


def map_shows(per_show) -> list[tuple[int, str, int | None, str]]:
    """(bangumi_id, name, anime_id, method): index MAL ids first, then fuzzy title match against our anime table."""
    import polars as pl
    from rapidfuzz import fuzz, process

    idx = pl.read_parquet(_download(INDEX_REPO, "animes.parquet")).select(["id", "fancaps_id"])
    by_mal = {r["mal_id"]: r["anime_id"] for r in db.all_rows("SELECT anime_id, mal_id FROM anime WHERE mal_id IS NOT NULL")}
    idx_map = {int(r["fancaps_id"]): by_mal.get(int(r["id"])) for r in idx.iter_rows(named=True) if r["fancaps_id"] is not None and r["id"] is not None}
    cands: dict[str, int] = {}
    for r in db.all_rows("SELECT anime_id, title, title_english, synonyms FROM anime"):
        for t in [r["title"], r["title_english"]] + (json.loads(r["synonyms"]) if r["synonyms"] else []):
            if t:
                cands.setdefault(t.lower(), r["anime_id"])
    names = list(cands)
    out = []
    for b in per_show.iter_rows(named=True):
        bid, name = int(b["bangumi_id"]), b["bangumi_name"] or ""
        if idx_map.get(bid):
            out.append((bid, name, idx_map[bid], "index"))
            continue
        best = process.extractOne(name.lower(), names, scorer=fuzz.token_sort_ratio, score_cutoff=TITLE_MATCH)
        out.append((bid, name, cands[best[0]] if best else None, "title" if best else "none"))
    return out


def select(sample_every: int = 40, max_per_character: int = 0, solo_only: bool = True) -> dict[str, int]:
    """Pick the subset: (a) frames tagged with one of our resolved Danbooru characters (solo by default),
    (b) every `sample_every`-th frame id (ids are sequential within an episode, so this is a uniform per-episode sample).
    Explicit/questionable frames are never selected. Fills fancaps_anime / fancaps_image / fancaps_image_character."""
    import polars as pl

    ensure_schema()
    tabs = _table_paths()
    if not tabs:
        raise SystemExit("no tables downloaded; run `al fetch fancaps-meta` first")
    our_tags = {r["tag"]: r["character_id"] for r in db.all_rows("SELECT tag, character_id FROM danbooru_tag WHERE status='found' AND tag IS NOT NULL")}
    tag_list = list(our_tags)
    cols = ["id", "bangumi_id", "bangumi_name", "episode_id", "episode_name", "width", "height", "file_size", "rating", "has_face", "face_count", "tags"]
    lf = pl.concat([pl.scan_parquet(p).select(cols) for p in tabs])
    per_show = lf.group_by(["bangumi_id", "bangumi_name"]).agg(pl.len().alias("n"), pl.col("episode_id").n_unique().alias("eps")).collect()
    shows = map_shows(per_show)
    counts = {bid: (n, e) for bid, _, n, e in per_show.select(["bangumi_id", "bangumi_name", "n", "eps"]).iter_rows()}
    with db.tx() as conn:
        conn.execute("DELETE FROM fancaps_anime")
        conn.executemany("INSERT INTO fancaps_anime VALUES (?,?,?,?,?,?)", [(bid, name, aid, m, counts[bid][0], counts[bid][1]) for bid, name, aid, m in shows])
    log.info("shows: %d, mapped %s", len(shows), dict(Counter(m for *_, m in shows)))

    has_char = pl.col("tags").list.eval(pl.element().is_in(tag_list)).list.any()
    if solo_only:
        has_char = has_char & pl.col("tags").list.contains("solo")
    is_sample = (pl.col("id") % sample_every == 0) if sample_every else pl.lit(False)
    sel = (
        lf.filter(pl.col("rating").is_in(OK_RATINGS) & (has_char | is_sample))
        .with_columns(has_char.alias("is_char"), is_sample.alias("is_sample"))
        .with_columns(pl.when(pl.col("is_char") & pl.col("is_sample")).then(pl.lit("both")).when(pl.col("is_char")).then(pl.lit("character")).otherwise(pl.lit("sample")).alias("reason"))
    )
    if max_per_character:  # keep the first N character frames per character (by id), drop the rest unless sampled
        ex = sel.filter("is_char").select(["id", "tags"]).explode("tags").filter(pl.col("tags").is_in(tag_list))
        keep = ex.with_columns(pl.col("id").rank("ordinal").over("tags").alias("r")).filter(pl.col("r") <= max_per_character).select("id").unique()
        sel = sel.join(keep.with_columns(pl.lit(True).alias("kept")), on="id", how="left").filter(pl.col("kept").fill_null(False) | pl.col("is_sample"))
        sel = sel.with_columns(pl.when(pl.col("kept").fill_null(False) & pl.col("is_sample")).then(pl.lit("both")).when(pl.col("kept").fill_null(False)).then(pl.lit("character")).otherwise(pl.lit("sample")).alias("reason"))
    df = sel.select(cols + ["reason"]).collect()
    log.info("selected %d frames: %s", len(df), dict(Counter(df["reason"].to_list())))
    done = {r["id"] for r in db.all_rows("SELECT id FROM fancaps_image WHERE status='done'")}
    rows, links = [], []
    for r in df.iter_rows(named=True):
        if r["id"] in done:
            continue
        rows.append((r["id"], r["bangumi_id"], r["episode_id"], r["episode_name"], r["width"], r["height"], r["file_size"], r["rating"],
                     int(bool(r["has_face"])), r["face_count"], json.dumps(r["tags"]), r["reason"]))
        if r["reason"] != "sample":
            for t in r["tags"]:
                if t in our_tags:
                    links.append((r["id"], our_tags[t], t))
    with db.tx() as conn:
        # rows still pending from an earlier selection that this one no longer picks are dropped (downloaded ones stay)
        conn.execute("UPDATE fancaps_image SET reason='stale' WHERE status='pending'")
        conn.executemany(
            "INSERT INTO fancaps_image(id, bangumi_id, episode_id, episode_name, width, height, file_size, rating, has_face, face_count, tags_json, reason) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET reason=excluded.reason, tags_json=excluded.tags_json",
            rows,
        )
        conn.execute("DELETE FROM fancaps_image_character WHERE id IN (SELECT id FROM fancaps_image WHERE reason='stale')")
        conn.execute("DELETE FROM fancaps_image WHERE reason='stale'")
        conn.executemany("INSERT OR IGNORE INTO fancaps_image_character(id, character_id, tag) VALUES (?,?,?)", links)
    stats = {
        "selected": len(df), "new_rows": len(rows), "links": len(links),
        "characters": db.scalar("SELECT COUNT(DISTINCT character_id) FROM fancaps_image_character"),
        "gb": round(df["file_size"].sum() / 1e9, 1),
    }
    log.info("selection: %s", stats)
    return stats


# ----------------------------------------------------------------------------- download


def _shard_index(shard: int) -> dict[str, dict]:
    p = _download(REPO, f"images/{shard:04d}.json")
    return json.loads(p.read_text())["files"]


def _resolve_tar(shard: int) -> str:
    """One authenticated request per shard; the CDN URL it redirects to serves ranges without auth."""
    from huggingface_hub.utils import build_hf_headers

    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/images/{shard:04d}.tar"
    h = build_hf_headers()
    h["Range"] = "bytes=0-0"
    http._bucket("huggingface.co").acquire()
    with httpx.Client(follow_redirects=True, timeout=60) as c:
        r = c.get(url, headers=h)
    if r.status_code not in (200, 206):
        raise RuntimeError(f"resolve {shard}: HTTP {r.status_code}")
    return str(r.url)


class _Shard:
    def __init__(self, shard: int) -> None:
        self.shard = shard
        self.index = _shard_index(shard)
        self.url = _resolve_tar(shard)
        self.lock = threading.Lock()

    def refresh(self) -> None:
        with self.lock:
            self.url = _resolve_tar(self.shard)


def _fetch_one(client: httpx.Client, sh: _Shard, image_id: int) -> tuple[int, str, str | None]:
    """Returns (id, status, sha256)."""
    meta = sh.index.get(f"{image_id}.jpg")
    if not meta:
        return image_id, "missing", None
    dest = SHARED_DIR / f"{image_id}.jpg"
    if dest.exists() and dest.stat().st_size == meta["size"]:
        return image_id, "done", meta["sha256"]
    rng = f"bytes={meta['offset']}-{meta['offset'] + meta['size'] - 1}"
    for attempt in range(4):
        http._bucket(httpx.URL(sh.url).host).acquire()
        try:
            r = client.get(sh.url, headers={"Range": rng})
        except httpx.HTTPError as e:
            log.debug("range %s: %s", image_id, e)
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 206 and len(r.content) == meta["size"]:
            if hashlib.sha256(r.content).hexdigest() != meta["sha256"]:
                return image_id, "failed", None
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            return image_id, "done", meta["sha256"]
        if r.status_code in (401, 403):  # signed CDN URL expired
            sh.refresh()
            continue
        if r.status_code == 429:
            time.sleep(15 * (attempt + 1))
            continue
        log.debug("range %s: HTTP %s len %d", image_id, r.status_code, len(r.content))
        time.sleep(2 * (attempt + 1))
    return image_id, "failed", None


def _record(results: list[tuple[int, str, str | None]]) -> None:
    char_links = {}
    done_ids = [i for i, s, _ in results if s == "done"]
    if done_ids:
        q = ",".join("?" * len(done_ids))
        for r in db.all_rows(f"SELECT id, character_id FROM fancaps_image_character WHERE id IN ({q})", tuple(done_ids)):
            char_links.setdefault(r["id"], []).append(r["character_id"])
        meta = {r["id"]: r for r in db.all_rows(f"SELECT id, width, height, tags_json FROM fancaps_image WHERE id IN ({q})", tuple(done_ids))}
    with db.tx() as conn:
        conn.executemany(
            "UPDATE fancaps_image SET status=?, sha256=?, local_path=? WHERE id=?",
            [(s, h, str((SHARED_DIR / f"{i}.jpg").relative_to(config.PROJECT_ROOT)) if s == "done" else None, i) for i, s, h in results],
        )
        rows = []
        for i in done_ids:
            for cid in char_links.get(i, []):
                m = meta[i]
                rows.append((cid, "fancaps", str(i), f"https://fancaps.net/anime/picture.php?/{i}", str((SHARED_DIR / f"{i}.jpg").relative_to(config.PROJECT_ROOT)),
                             m["width"], m["height"], json.dumps({"general": " ".join(json.loads(m["tags_json"] or "[]"))}), "screenshot"))
        if rows:
            conn.executemany(
                "INSERT INTO image(character_id, source, source_id, source_url, local_path, width, height, tags_json, kind) VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(character_id, source, source_url) DO UPDATE SET local_path=excluded.local_path, kind=excluded.kind",
                rows,
            )


def fetch_images(workers: int = 8, limit: int | None = None, shards: tuple[int, ...] | None = None) -> None:
    """Download every pending selected frame, shard by shard, with range requests. Resumable."""
    from .images import ensure_schema as ensure_image_schema

    ensure_schema()
    ensure_image_schema()
    config.HOST_LIMITS.setdefault("huggingface.co", config.HostLimit(rate_per_sec=2.0, burst=2))
    pending = db.all_rows("SELECT id FROM fancaps_image WHERE status='pending' ORDER BY id % 1000, id")
    if limit:
        pending = pending[:limit]
    by_shard: dict[int, list[int]] = {}
    for r in pending:
        by_shard.setdefault(r["id"] % N_SHARDS, []).append(r["id"])
    if shards is not None:
        by_shard = {s: ids for s, ids in by_shard.items() if s in shards}
    total = sum(len(v) for v in by_shard.values())
    log.info("fancaps images: %d pending in %d shards, %d workers", total, len(by_shard), workers)
    stats: Counter[str] = Counter()
    t0 = time.time()
    n = 0
    with httpx.Client(timeout=120, limits=httpx.Limits(max_keepalive_connections=workers, max_connections=workers * 2)) as client, ThreadPoolExecutor(max_workers=workers) as ex:
        for shard in sorted(by_shard):
            ids = by_shard[shard]
            try:
                sh = _Shard(shard)
            except Exception as e:  # noqa: BLE001
                log.warning("shard %04d unavailable: %s", shard, e)
                stats["shard_error"] += 1
                continue
            cdn_host = httpx.URL(sh.url).host
            config.HOST_LIMITS.setdefault(cdn_host, config.HostLimit(rate_per_sec=float(workers * 3), burst=workers * 3))
            batch: list[tuple[int, str, str | None]] = []
            for fut in as_completed([ex.submit(_fetch_one, client, sh, i) for i in ids]):
                res = fut.result()
                batch.append(res)
                stats[res[1]] += 1
                n += 1
                if len(batch) >= 200:
                    _record(batch)
                    batch = []
                if n % 2000 == 0:
                    el = time.time() - t0
                    log.info("fancaps %d/%d %s (%.1f img/s, shard %04d, ~%.1f h left)", n, total, dict(stats), n / el, shard, (total - n) / max(n / el, 0.1) / 3600)
            if batch:
                _record(batch)
    log.info("fancaps images done: %s in %.0f min", dict(stats), (time.time() - t0) / 60)


def summary() -> dict[str, int]:
    ensure_schema()
    return {
        "shows": db.scalar("SELECT COUNT(*) FROM fancaps_anime"),
        "shows_mapped": db.scalar("SELECT COUNT(*) FROM fancaps_anime WHERE anime_id IS NOT NULL"),
        "selected": db.scalar("SELECT COUNT(*) FROM fancaps_image"),
        "done": db.scalar("SELECT COUNT(*) FROM fancaps_image WHERE status='done'"),
        "failed": db.scalar("SELECT COUNT(*) FROM fancaps_image WHERE status IN ('failed','missing')"),
        "characters": db.scalar("SELECT COUNT(DISTINCT character_id) FROM fancaps_image_character"),
    }
