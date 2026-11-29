"""Episode summaries per anime, from two sources, as time-indexed text for the personality evidence model.

  wikipedia   MediaWiki API (en.wikipedia.org): "List of <title> episodes" or the series article, rendered HTML parsed
              for episode tables (tr.vevent rows + td.description summaries); season sub-pages linked from a hub page
              ("<title> season 2", "List of ... episodes (season 3)") are followed. CC BY-SA text; the page URL is stored.
  mal         myanimelist.net/anime/{id}/_/episode (episode list, titles) and .../episode/{n} (synopsis block). HTML pages,
              same host budget as the character fetch; Jikan is not reachable from this network.

Table episode(anime_id, source, number, title, synopsis, url, fetched_at). Both fetchers are resumable (state keys
episodes_<source>_done) and ordered by anime popularity, so the famous shows come first. Progress lines
"HH:MM:SS episodes <source> N/M" go to the log for `al jobs`.
"""
from __future__ import annotations

import html as htmllib
import logging
import re
import time
from typing import Iterable
from urllib.parse import quote

from selectolax.lexbor import LexborHTMLParser

from .. import config, db, http

log = logging.getLogger(__name__)
WIKI_API = "https://en.wikipedia.org/w/api.php"
MAL = "https://myanimelist.net"

db_schema_extra = """
CREATE TABLE IF NOT EXISTS episode (
    anime_id   INTEGER NOT NULL,
    source     TEXT NOT NULL,
    number     REAL NOT NULL,
    title      TEXT,
    synopsis   TEXT,
    url        TEXT,
    fetched_at REAL,
    PRIMARY KEY (anime_id, source, number)
);
CREATE INDEX IF NOT EXISTS idx_episode_anime ON episode(anime_id);
"""


def _ensure_tables() -> None:
    with db.tx() as conn:
        conn.executescript(db_schema_extra)


def _clean(text: str) -> str:
    text = re.sub(r"\[\d+\]|\[[a-z]\]|\[note \d+\]", "", text)  # reference markers
    text = re.sub(r"\s+", " ", htmllib.unescape(text)).strip()
    return text


# ----------------------------------------------------------------------------- wikipedia


def parse_wikipedia_episodes(html: str) -> list[dict]:
    """Episode rows (number, title, synopsis) from a rendered Wikipedia page's episode tables.

    Each episode is a tr.vevent (number cell(s), td.summary title); its summary is the following tr.expand-child's
    td.description. Rows without a description are kept with synopsis None (the title is still time-indexed data)."""
    tree = LexborHTMLParser(html)
    out: list[dict] = []
    for row in tree.css("tr.vevent"):
        cells = row.css("td, th")
        if not cells:
            continue
        num = None
        for c in cells[:2]:
            m = re.match(r"^\s*(\d{1,5}(?:\.\d{1,3})?)(?!\d)", c.text(strip=True))  # bounded: a long digit string is an id, not an episode
            if m:
                num = float(m.group(1))
                break
        title_node = row.css_first("td.summary")
        title = _clean(title_node.text()) if title_node else None
        if title:
            title = re.sub(r'^"|"$', "", title.split("Transliteration")[0].split("Transcription")[0].strip()).strip(' "')
        syn = None
        nxt = row.next
        while nxt is not None and getattr(nxt, "tag", None) in (None, "-text"):
            nxt = nxt.next
        if nxt is not None and getattr(nxt, "tag", None) == "tr" and "expand-child" in (nxt.attributes.get("class") or ""):
            d = nxt.css_first("td.description")
            if d is not None:
                syn = _clean(d.text()) or None
        if num is None and not title:
            continue
        out.append({"number": num, "title": title, "synopsis": syn})
    # episode numbers may restart per season on sub-pages: make them unique and monotone within this page
    seen: set[float] = set()
    fixed = []
    offset = 0.0
    last = 0.0
    for r in out:
        n = r["number"] if r["number"] is not None else last + 1
        if n + offset <= last:  # restarted numbering (new season table on the same page)
            offset = last
        n = n + offset
        bump = 0
        while n in seen and bump < 1000:
            n += 0.001
            bump += 1
        seen.add(n)
        last = n
        fixed.append({**r, "number": round(n, 3)})
    return fixed


def _wiki_existing(titles: list[str]) -> dict[str, str]:
    """{requested title: canonical title} for the titles that exist (one batched query, redirects followed)."""
    out: dict[str, str] = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i : i + 50]
        r = http.get(WIKI_API, source="wikipedia", params={"action": "query", "format": "json", "titles": "|".join(chunk), "redirects": 1}, ext="json")
        if r.status != 200 or not r.text:
            continue
        data = r.json().get("query", {})
        redirect = {x["from"]: x["to"] for x in data.get("redirects", [])}
        normal = {x["from"]: x["to"] for x in data.get("normalized", [])}
        existing = {p["title"] for p in data.get("pages", {}).values() if "missing" not in p}
        for t in chunk:
            canon = redirect.get(normal.get(t, t), normal.get(t, t))
            if canon in existing:
                out[t] = canon
    return out


def _wiki_page_html(title: str) -> tuple[str | None, str | None]:
    """(rendered html, canonical page title) or (None, None) when the page does not exist."""
    r = http.get(WIKI_API, source="wikipedia", params={"action": "parse", "format": "json", "page": title, "prop": "text", "redirects": 1}, ext="json")
    if r.status != 200 or not r.text:
        return None, None
    data = r.json()
    if "error" in data:
        return None, None
    return data["parse"]["text"]["*"], data["parse"]["title"]


def wikipedia_candidates(title: str, title_english: str | None, synonyms: Iterable[str]) -> list[str]:
    names = [t for t in [title_english, title, *synonyms] if t]
    out: list[str] = []
    for n in names:
        n = re.sub(r"\s*\((?:TV|anime|film|movie|\d{4})\)$", "", n).strip()
        for cand in (f"List of {n} episodes", n):
            if cand not in out:
                out.append(cand)
    return out[:8]


def _season_links(html: str, base: str) -> list[str]:
    """Sub-list pages linked from a hub page: '<base> season N', 'List of ... episodes (season N)', '... (season N)'."""
    tree = LexborHTMLParser(html)
    found: list[str] = []
    stem = re.sub(r"^List of |\s+episodes$", "", base, flags=re.I).lower()[:12]
    for a in tree.css("a[href^='/wiki/']"):
        t = (a.attributes.get("title") or "").strip()
        if not t or re.match(r"^(Category|Template|Template talk|Special|Talk|File|Help|Wikipedia|Portal|Draft|User)\s*:", t):
            continue  # namespace pages; a colon inside a title ("Demon Slayer: Kimetsu no Yaiba season 1") is fine
        if re.search(r"\b(season|part|arc)\b|\bepisodes\b", t, re.I) and (stem in t.lower() or re.search(r"\(season \d+\)|season \d+$", t, re.I)):
            if t != base and t not in found:
                found.append(t)
    return found[:16]


def fetch_wikipedia(anime_id: int, title: str, title_english: str | None, synonyms: Iterable[str]) -> int:
    """Store every episode with a summary found on Wikipedia for this anime; returns the number of rows written."""
    rows: list[dict] = []
    page_url = None
    cands = wikipedia_candidates(title, title_english, synonyms)
    existing = _wiki_existing(cands)  # one request instead of one miss per absent candidate
    seen_canon: set[str] = set()
    for cand in cands:
        if cand not in existing or existing[cand] in seen_canon:
            continue
        seen_canon.add(existing[cand])
        html, canon = _wiki_page_html(existing[cand])
        if not html:
            continue
        eps = parse_wikipedia_episodes(html)
        if eps:
            page_url = f"https://en.wikipedia.org/wiki/{quote(canon.replace(' ', '_'))}"
            rows = eps
        # season sub-pages (hub lists usually carry no summaries themselves)
        if sum(1 for e in eps if e["synopsis"]) < max(3, len(eps) // 2):
            sub_rows: list[dict] = []
            subs = _season_links(html, canon or cand)
            sub_ok = _wiki_existing(subs) if subs else {}
            for sub in subs:
                if sub not in sub_ok:
                    continue
                sh, sc = _wiki_page_html(sub_ok[sub])
                if not sh:
                    continue
                se = parse_wikipedia_episodes(sh)
                if sum(1 for e in se if e["synopsis"]) >= 2:
                    off = max([r["number"] for r in sub_rows], default=0.0)
                    sub_rows += [{**e, "number": round(e["number"] + off, 3), "url": f"https://en.wikipedia.org/wiki/{quote(sc.replace(' ', '_'))}"} for e in se]
            if sum(1 for e in sub_rows if e["synopsis"]) > sum(1 for e in rows if e["synopsis"]):
                rows = sub_rows
        if rows and sum(1 for e in rows if e["synopsis"]) >= 2:
            break
    if not rows:
        return 0
    seen_syn: set[str] = set()
    uniq = []
    for r in rows:  # the same episode can appear in an overview table and a season table: keep the first copy
        key = (r["synopsis"] or "")[:200]
        if key and key in seen_syn:
            continue
        if key:
            seen_syn.add(key)
        uniq.append(r)
    now = time.time()
    with db.tx() as conn:
        conn.executemany(
            "INSERT INTO episode(anime_id, source, number, title, synopsis, url, fetched_at) VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(anime_id, source, number) DO UPDATE SET title=excluded.title, synopsis=excluded.synopsis, url=excluded.url, fetched_at=excluded.fetched_at",
            [(anime_id, "wikipedia", r["number"], r["title"], r["synopsis"], r.get("url", page_url), now) for r in uniq],
        )
    return len(uniq)


# ----------------------------------------------------------------------------- myanimelist


def parse_mal_episode_list(html: str) -> list[dict]:
    """[{number, title, url}] from /anime/{id}/_/episode (one page = up to 100 episodes)."""
    tree = LexborHTMLParser(html)
    out = []
    for a in tree.css("td.episode-title a"):
        href = a.attributes.get("href") or ""
        m = re.search(r"/episode/(\d+)", href)
        if not m:
            continue
        out.append({"number": float(m.group(1)), "title": _clean(a.text()), "url": href})
    return out


def parse_mal_episode_synopsis(html: str) -> str | None:
    """Text of the episode synopsis block (the h2 'Synopsis' that follows the episode heading)."""
    tree = LexborHTMLParser(html)
    heads = [h for h in tree.css("h2") if h.text(strip=True) == "Synopsis"]
    if not heads:
        return None
    h = heads[-1]
    parts: list[str] = []
    n = h.next
    while n is not None:
        tag = getattr(n, "tag", None)
        if tag in ("h2", "div", "table"):
            break
        if tag == "-text":
            parts.append(n.text())
        elif tag == "br":
            parts.append("\n")
        n = n.next
    text = htmllib.unescape("".join(parts))
    text = re.sub(r"\(Source:[^)]*\)", "", text, flags=re.I)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    return text or None


def fetch_mal(anime_id: int, mal_id: int, max_episodes: int | None = None) -> int:
    """Episode titles from the list page(s), then one synopsis page per episode. Returns rows written."""
    eps: list[dict] = []
    offset = 0
    while True:
        r = http.get(f"{MAL}/anime/{mal_id}/_/episode", source="mal", params={"offset": offset} if offset else None, ext="html")
        if r.status != 200 or not r.text:
            break
        page = parse_mal_episode_list(r.text)
        if not page:
            break
        eps += page
        if len(page) < 100:
            break
        offset += 100
        if max_episodes and len(eps) >= max_episodes:
            break
    if max_episodes:
        eps = eps[:max_episodes]
    if not eps:
        return 0
    now = time.time()
    rows = []
    for e in eps:
        r = http.get(f"{MAL}/anime/{mal_id}/_/episode/{int(e['number'])}", source="mal", ext="html")
        syn = parse_mal_episode_synopsis(r.text) if r.status == 200 and r.text else None
        rows.append((anime_id, "mal", e["number"], e["title"], syn, e["url"], now))
    with db.tx() as conn:
        conn.executemany(
            "INSERT INTO episode(anime_id, source, number, title, synopsis, url, fetched_at) VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(anime_id, source, number) DO UPDATE SET title=excluded.title, synopsis=excluded.synopsis, url=excluded.url, fetched_at=excluded.fetched_at",
            rows,
        )
    return len(rows)


# ----------------------------------------------------------------------------- drivers


def _targets(limit: int | None) -> list[dict]:
    """Anime of the top-10k characters, most popular first."""
    rows = db.all_rows(
        """SELECT a.anime_id, a.title, a.title_english, a.synonyms, a.mal_id, a.popularity
           FROM anime a WHERE a.anime_id IN (
             SELECT ca.anime_id FROM character_anime ca JOIN character c USING(character_id) WHERE c.rank IS NOT NULL AND c.rank <= 10000)
           ORDER BY a.popularity IS NULL, a.popularity DESC, a.anime_id"""
    )
    return rows[:limit] if limit else rows


def fetch_all(source: str = "wikipedia", limit: int | None = None, max_episodes: int | None = None) -> None:
    import json

    _ensure_tables()
    targets = _targets(limit)
    key = f"episodes_{source}_done"
    done = set(json.loads(db.get_state(key, "[]")))
    todo = [t for t in targets if t["anime_id"] not in done]
    log.info("episodes %s: %d anime to fetch (%d done)", source, len(todo), len(done))
    total = len(targets)
    n_rows = 0
    for i, t in enumerate(todo, 1):
        try:
            if source == "wikipedia":
                syn = json.loads(t["synonyms"] or "[]") if t["synonyms"] else []
                n_rows += fetch_wikipedia(t["anime_id"], t["title"], t["title_english"], syn)
            elif source == "mal":
                if t["mal_id"]:
                    n_rows += fetch_mal(t["anime_id"], t["mal_id"], max_episodes=max_episodes)
            else:
                raise ValueError(source)
        except Exception as e:  # noqa: BLE001
            log.warning("episodes %s anime %s failed: %s", source, t["anime_id"], e)
        done.add(t["anime_id"])
        if i % 10 == 0 or i == len(todo):
            db.set_state(key, json.dumps(sorted(done)))
            print(time.strftime("%H:%M:%S"), f"episodes {source} {len(done)}/{total} ({n_rows} rows so far)", flush=True)
    db.set_state(key, json.dumps(sorted(done)))
