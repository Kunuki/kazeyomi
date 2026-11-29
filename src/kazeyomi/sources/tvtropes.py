"""TV Tropes character sheets.

STATUS: blocked. At build time (2026-10-25) tvtropes.org answered every scripted request
with HTTP 403 (Cloudflare bot protection), including this project's honest User-Agent.
robots.txt also blocks AI-company crawlers and sets `ai-train=no`. We do not spoof a browser.
Same manual-ingest escape hatch as anime_planet: drop sheet HTML into
data/raw/tvtropes/manual/<WorkName>.html and run `al fetch tvtropes`.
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
SOURCE = "tvtropes"
MANUAL_DIR = config.RAW_DIR / "tvtropes" / "manual"
_TROPE = re.compile(r"/pmwiki/pmwiki\.php/Main/([A-Za-z0-9]+)")


def parse_sheet(html: str, work: str) -> list[CharacterRecord]:
    """Each folder (or h2) = one character; twikilinks to /Main/<Trope> inside = tropes.

    Written against TV Tropes' public markup; unverified because no page could be fetched.
    """
    tree = LexborHTMLParser(html)
    out: list[CharacterRecord] = []
    article = tree.css_first("#main-article") or tree.body
    if article is None:
        return out
    sections: list[tuple[str, list]] = []
    current: tuple[str, list] | None = None
    for node in article.iter():
        if node.tag in {"h2", "h3"}:
            current = (node.text(strip=True), [])
            sections.append(current)
        elif node.tag == "div" and "folder" in (node.attributes.get("class") or ""):
            label = node.prev
            title = label.text(strip=True) if label is not None and "folderlabel" in (label.attributes.get("class") or "") else (current[0] if current else work)
            sections.append((title, [node]))
        elif current is not None:
            current[1].append(node)
    for title, nodes in sections:
        name = re.sub(r"\s*\(.*?\)\s*$", "", title).strip()
        if not name or len(name) > 80:
            continue
        tropes = []
        desc_parts = []
        for n in nodes:
            for li in n.css("li"):
                a = li.css_first("a.twikilink[href*='/Main/']")
                if not a:
                    continue
                m = _TROPE.search(a.attributes.get("href", ""))
                if m:
                    tropes.append((f"Main/{m.group(1)}", f"{config.TVTROPES_URL}{a.attributes['href']}", li.text(strip=True)[:400]))
            for p in n.css("p"):
                desc_parts.append(p.text(strip=True))
        if tropes or desc_parts:
            out.append(CharacterRecord(source=SOURCE, source_id=f"{work}#{name}", source_url=f"{config.TVTROPES_URL}/pmwiki/pmwiki.php/Characters/{work}",
                                       name=name, texts={"sheet": "\n".join(desc_parts)[:4000]} if desc_parts else {}, tropes=tropes))
    return out


def ingest_manual() -> int:
    n = 0
    for p in sorted(Path(MANUAL_DIR).glob("*.html")) if MANUAL_DIR.exists() else []:
        for rec in parse_sheet(p.read_text(encoding="utf-8"), p.stem):
            m = resolver.match(rec, [])
            if m:
                store.attach(rec, m.character_id, match_method=m.method, match_score=m.score)
                n += 1
            else:
                store.mark_unresolved(rec, None, "manual sheet, no match")
    return n


def fetch_all(limit_anime: int | None = None) -> None:
    log.error("TV Tropes returns HTTP 403 to scripted requests (Cloudflare). This source is disabled; see module docstring.")
    log.info("ingested %d manual sheet entries", ingest_manual())
