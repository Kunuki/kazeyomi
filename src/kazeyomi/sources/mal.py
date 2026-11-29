"""MyAnimeList via its public HTML pages (Jikan was unreachable at build time).

Pages used (all allowed for generic crawlers by myanimelist.net/robots.txt):
  /anime/{id}/_/characters      cast list with MAL character ids, roles, favourites
  /character/{id}               bio, native name, member favourites, animeography

Characters are created as new canonical characters only when they cannot be
matched to an existing (AniList-origin) character within the same anime.
"""
from __future__ import annotations

import html as htmllib
import logging
import re
from typing import Iterable

from selectolax.lexbor import LexborHTMLParser

from .. import config, db, http, store
from ..models import CharacterRecord
from ..resolve import resolver

log = logging.getLogger(__name__)
SOURCE = "mal"
BASE = "https://myanimelist.net"

_CHAR_ID = re.compile(r"/character/(\d+)")
_ANIME_ID = re.compile(r"/anime/(\d+)")
_INT = re.compile(r"[\d,]+")

db_schema_extra = """
CREATE TABLE IF NOT EXISTS mal_cast (
    mal_anime_id INTEGER NOT NULL,
    mal_char_id  INTEGER NOT NULL,
    name         TEXT,
    role         TEXT,
    favourites   INTEGER,
    PRIMARY KEY (mal_anime_id, mal_char_id)
);
CREATE INDEX IF NOT EXISTS idx_mal_cast_char ON mal_cast(mal_char_id);
"""


def _ensure_tables() -> None:
    with db.tx() as conn:
        conn.executescript(db_schema_extra)


def _int(text: str | None) -> int | None:
    if not text:
        return None
    m = _INT.search(text)
    return int(m.group(0).replace(",", "")) if m else None


# --------------------------------------------------------------------- parsers
def parse_cast(html: str) -> list[dict]:
    """Return [{mal_char_id, name, role, favourites}] from an anime characters page."""
    tree = LexborHTMLParser(html)
    out = []
    for table in tree.css("table.js-anime-character-table"):
        link = table.css_first("a[href*='/character/']")
        if not link:
            continue
        m = _CHAR_ID.search(link.attributes.get("href", ""))
        if not m:
            continue
        name_el = table.css_first("h3.h3_character_name")
        fav_el = table.css_first(".js-anime-character-favorites")
        role = None
        for div in table.css("div.spaceit_pad"):
            t = div.text(strip=True).replace("\xa0", "")
            if t in {"Main", "Supporting"}:
                role = t.upper()
                break
        out.append(
            {
                "mal_char_id": int(m.group(1)),
                "name": name_el.text(strip=True) if name_el else link.text(strip=True),
                "role": role,
                "favourites": _int(fav_el.text()) if fav_el else None,
            }
        )
    return out


def _bio_text(segment_html: str) -> str:
    """Convert the bio HTML segment to text, keeping spoiler content, dropping ads/buttons."""
    seg = re.sub(r"<input[^>]*>", "", segment_html)
    seg = re.sub(r'<div style="padding: 20px[^"]*"[\s\S]*$', "", seg)  # trailing ad blocks
    seg = re.sub(r"<br\s*/?>", "\n", seg)
    seg = re.sub(r"</div>|</p>", "\n", seg)
    seg = re.sub(r'<span class="spoiler_content"[^>]*>', "[spoiler] ", seg)
    seg = re.sub(r"<[^>]+>", "", seg)
    seg = htmllib.unescape(seg)
    seg = re.sub(r"[ \t]+", " ", seg)
    seg = re.sub(r"\n\s*\n\s*\n+", "\n\n", seg)
    return seg.strip()


def parse_character(html: str, mal_char_id: int) -> CharacterRecord | None:
    tree = LexborHTMLParser(html)
    h2 = tree.css_first("h2.normal_header")
    h1 = tree.css_first("h1.title-name") or tree.css_first(".h1-title")
    if not (h2 or h1):
        return None
    name = (h1.text(strip=True) if h1 else "") or h2.text(strip=True)
    native = None
    if h2:
        small = h2.css_first("small")
        if small:
            native = small.text(strip=True).strip("()")
    fav = None
    m = re.search(r"Member Favorites:\s*(?:</span>)?\s*([\d,]+)", html)
    if m:
        fav = int(m.group(1).replace(",", ""))
    # bio: between the <h2 class="normal_header"> and the next normal_header (Voice Actors)
    bio = ""
    if h2:
        start = html.find("</h2>", html.find('<h2 class="normal_header"'))
        end = html.find('<div class="normal_header">', start)
        if start > 0 and end > start:
            bio = _bio_text(html[start + 5 : end])
    if bio.lower().startswith("no biography written"):
        bio = ""
    # animeography
    anime: list[tuple[int, str | None]] = []
    hdr = tree.css_first("div.normal_header.character-anime")
    if hdr:
        table = hdr.next
        while table is not None and table.tag != "table":
            table = table.next
        if table is not None:
            for tr in table.css("tr"):
                a = tr.css_first("a[href*='/anime/']")
                if not a:
                    continue
                am = _ANIME_ID.search(a.attributes.get("href", ""))
                small = tr.css_first("small")
                role = small.text(strip=True).upper() if small else None
                if am:
                    anime.append((int(am.group(1)), role))
    img = tree.css_first("img[data-src*='/images/characters/']") or tree.css_first("img[src*='/images/characters/']")
    img_url = None
    if img:
        img_url = img.attributes.get("data-src") or img.attributes.get("src")
        img_url = re.sub(r"/r/\d+x\d+/", "/", img_url or "").split("?")[0] or None
    # Nicknames are embedded in quotes: 'Erza "Titania" Scarlet' -> name 'Erza Scarlet', aliases ['Titania']
    aliases = []
    for q in re.findall(r'"([^"]+)"', name):
        aliases += [a.strip() for a in q.split(",") if a.strip()]
    name = re.sub(r'\s*"[^"]*"\s*', " ", name)
    name = re.sub(r"\s+", " ", name).strip(" \"")
    # MAL stores names as "Last, First" in listings but "First Last" in h1; keep both as aliases
    if "," in name:
        last, first = [p.strip() for p in name.split(",", 1)]
        name = f"{first} {last}".strip()
        aliases.append(f"{last}, {first}")
    return CharacterRecord(
        source=SOURCE,
        source_id=str(mal_char_id),
        source_url=f"{BASE}/character/{mal_char_id}",
        name=name,
        native_name=native or None,
        aliases=aliases,
        favourites=fav,
        image_url=img_url,
        texts={"bio": bio} if bio else {},
        anime=[],  # filled by caller after mapping MAL anime ids -> anime_id
        raw_path=None,
        tags={},
    )


# -------------------------------------------------------------------- fetching
def fetch_cast(mal_anime_id: int) -> list[dict]:
    url = f"{BASE}/anime/{mal_anime_id}/_/characters"
    resp = http.get(url, source=SOURCE, ext="html")
    if resp.status != 200 or not resp.text:
        return []
    rows = parse_cast(resp.text)
    with db.tx() as conn:
        conn.executemany(
            "INSERT INTO mal_cast(mal_anime_id, mal_char_id, name, role, favourites) VALUES(?,?,?,?,?) "
            "ON CONFLICT(mal_anime_id, mal_char_id) DO UPDATE SET role=excluded.role, favourites=excluded.favourites",
            [(mal_anime_id, r["mal_char_id"], r["name"], r["role"], r["favourites"]) for r in rows],
        )
    return rows


def _anime_ids_for_mal(mal_ids: Iterable[int]) -> list[int]:
    out = []
    for mid in mal_ids:
        aid = db.anime_id_for(mal_id=mid)
        if aid:
            out.append(aid)
    return out


def fetch_character(mal_char_id: int) -> CharacterRecord | None:
    url = f"{BASE}/character/{mal_char_id}"
    resp = http.get(url, source=SOURCE, ext="html")
    if resp.status != 200 or not resp.text:
        return None
    rec = parse_character(resp.text, mal_char_id)
    if rec is None:
        return None
    rec.raw_path = http.raw_path_for(SOURCE, url, "html")
    # roles from animeography (only anime we know) + cast table
    mal_roles = dict(_parse_animeography_roles(resp.text))
    cast_rows = db.all_rows("SELECT mal_anime_id, role FROM mal_cast WHERE mal_char_id=?", (mal_char_id,))
    for r in cast_rows:
        mal_roles.setdefault(r["mal_anime_id"], r["role"])
    rec.anime = [(aid, role) for mid, role in mal_roles.items() if (aid := db.anime_id_for(mal_id=mid))]
    return rec


def _parse_animeography_roles(html: str) -> list[tuple[int, str | None]]:
    tree = LexborHTMLParser(html)
    hdr = tree.css_first("div.normal_header.character-anime")
    out: list[tuple[int, str | None]] = []
    if not hdr:
        return out
    table = hdr.next
    while table is not None and table.tag != "table":
        table = table.next
    if table is None:
        return out
    for tr in table.css("tr"):
        a = tr.css_first("a[href*='/anime/']")
        if not a:
            continue
        am = _ANIME_ID.search(a.attributes.get("href", ""))
        small = tr.css_first("small")
        if am:
            out.append((int(am.group(1)), small.text(strip=True).upper() if small else None))
    return out


def ingest(rec: CharacterRecord) -> str:
    """Attach to an existing character or create a new one. Returns the method used."""
    existing = db.character_id_for(SOURCE, rec.source_id)
    if existing is not None:
        store.attach(rec, existing, match_method="origin")
        return "existing"
    anime_ids = [a for a, _ in rec.anime]
    m = resolver.match(rec, anime_ids)
    if m:
        store.attach(rec, m.character_id, match_method=m.method, match_score=m.score)
        return m.method
    if not anime_ids:
        store.mark_unresolved(rec, None, "no known anime")
        return "unresolved"
    store.create_character(rec)
    return "new"


def fetch_all(limit: int | None = None, min_popularity: int = 0, anime_id: int | None = None) -> None:
    """1) cast pages for anime with a MAL id (popularity order), 2) character pages by favourites.
    With `anime_id` only that anime's cast page and its characters are fetched, whether or not AniList covered the show
    (used for shows missing from AniList, e.g. without an anilist_id)."""
    _ensure_tables()
    anime_rows = db.all_rows(
        "SELECT anime_id, mal_id FROM anime WHERE mal_id IS NOT NULL AND COALESCE(popularity,0) >= ? "
        "ORDER BY popularity DESC, anime_id",
        (min_popularity,),
    )
    done = set(int(x) for x in (db.get_state("mal_cast_done", "") or "").split(",") if x)
    # Only anime that AniList gave us characters for (keeps MAL scope aligned with AniList's).
    anilist_done = set(__import__("json").loads(db.get_state("anilist_cast_done", "[]")))
    if anime_id is not None:
        anime_rows = db.all_rows("SELECT anime_id, mal_id FROM anime WHERE anime_id=? AND mal_id IS NOT NULL", (anime_id,))
        anilist_done = {anime_id}
        done.discard(anime_id)
    todo = [r for r in anime_rows if r["anime_id"] in anilist_done and r["anime_id"] not in done]
    log.info("MAL cast pages: %d to fetch (%d done)", len(todo), len(done))
    for i, r in enumerate(todo, 1):
        try:
            fetch_cast(r["mal_id"])
        except Exception as e:  # noqa: BLE001
            log.warning("cast %s failed: %s", r["mal_id"], e)
            continue
        done.add(r["anime_id"])
        if i % 25 == 0:
            db.set_state("mal_cast_done", ",".join(map(str, sorted(done))))
            log.info("cast pages %d/%d", i, len(todo))
    db.set_state("mal_cast_done", ",".join(map(str, sorted(done))))

    only = ""
    params: tuple = ()
    if anime_id is not None:
        only, params = "AND mal_anime_id=? ", (anime_rows[0]["mal_id"],) if anime_rows else (-1,)
    chars = db.all_rows(
        "SELECT mal_char_id, MAX(COALESCE(favourites,0)) f FROM mal_cast "
        "WHERE mal_char_id NOT IN (SELECT CAST(source_id AS INTEGER) FROM character_source WHERE source='mal') "
        "AND mal_char_id NOT IN (SELECT CAST(source_id AS INTEGER) FROM unresolved WHERE source='mal') "
        + only + "GROUP BY mal_char_id ORDER BY f DESC", params
    )
    if limit:
        chars = chars[:limit]
    log.info("MAL character pages: %d to fetch", len(chars))
    stats: dict[str, int] = {}
    for i, r in enumerate(chars, 1):
        try:
            rec = fetch_character(r["mal_char_id"])
        except Exception as e:  # noqa: BLE001
            log.warning("character %s failed: %s", r["mal_char_id"], e)
            continue
        if rec is None:
            continue
        how = ingest(rec)
        stats[how] = stats.get(how, 0) + 1
        if i % 100 == 0:
            log.info("characters %d/%d %s", i, len(chars), stats)
    store.recompute_ranks()
    log.info("MAL done: %s", stats)
