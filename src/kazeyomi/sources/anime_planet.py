"""Anime-Planet character tags.

STATUS: blocked. At build time (2026-10-25) www.anime-planet.com answered every scripted
request with HTTP 403 (Cloudflare bot protection), including requests with this project's
honest User-Agent. robots.txt additionally blocks AI-company crawlers. We do not spoof a
browser. Options: (a) the user fetches pages via their own browser session and drops the
HTML into data/raw/anime_planet/manual/<slug>.html, which `ingest_manual()` will parse,
(b) a licensed data provider, (c) skip the source.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from selectolax.lexbor import LexborHTMLParser

from .. import config, db, store
from ..models import CharacterRecord
from ..resolve import resolver

log = logging.getLogger(__name__)
SOURCE = "anime_planet"
MANUAL_DIR = config.RAW_DIR / "anime_planet" / "manual"


def parse_character(html: str, slug: str) -> CharacterRecord:
    """Best-effort parser written against Anime-Planet's public markup (unverified: no page could be fetched)."""
    tree = LexborHTMLParser(html)
    h1 = tree.css_first("h1")
    name = h1.text(strip=True) if h1 else slug.replace("-", " ").title()
    tags = {}
    for a in tree.css(".tags a, .tags li, [class*='tag'] a[href*='/characters/tags/']"):
        t = a.text(strip=True)
        if t:
            tags[t.lower()] = 1.0
    desc_el = tree.css_first(".entrySynopsis, .pure-g .entryBar + p, section#description p")
    texts = {"description": desc_el.text(strip=True)} if desc_el else {}
    body = tree.body.text() if tree.body else ""
    for field in ("Hair Color", "Eye Color", "Age", "Gender"):
        m = re.search(rf"{field}:\s*([A-Za-z \-]+)", body)
        if m:
            tags[f"{field.lower().replace(' ', '_')}:{m.group(1).strip().lower()}"] = 1.0
    return CharacterRecord(source=SOURCE, source_id=slug, source_url=f"{config.ANIME_PLANET_URL}/characters/{slug}",
                           name=name, tags=tags, texts=texts)


def ingest_manual() -> int:
    n = 0
    for p in sorted(Path(MANUAL_DIR).glob("*.html")) if MANUAL_DIR.exists() else []:
        rec = parse_character(p.read_text(encoding="utf-8"), p.stem)
        m = resolver.match(rec, [])  # no anime scoping available from the page alone
        if m:
            store.attach(rec, m.character_id, match_method=m.method, match_score=m.score)
            n += 1
        else:
            store.mark_unresolved(rec, None, "manual page, no match")
    return n


def fetch_all(limit_anime: int | None = None) -> None:
    log.error(
        "Anime-Planet returns HTTP 403 to scripted requests (Cloudflare). This source is disabled. "
        "See the module docstring for options. Parsing %d manually saved pages instead.",
        len(list(MANUAL_DIR.glob('*.html'))) if MANUAL_DIR.exists() else 0,
    )
    log.info("ingested %d manual pages", ingest_manual())
