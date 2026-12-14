"""Story pillar: arc pages of the Fandom wikis, as a second reference for arc boundaries and as fan-written arc summaries.

Wikipedia names arcs for few shows. Fandom wikis often have a category of arc pages ("Story Arcs", "Arcs", "Sagas"), each with
an infobox that gives the arc's episode range and a prose summary. This fetches them through the MediaWiki API (cached under
data/raw/fandom/, 0.5 requests/s, same as the character pages) for the wikis in data/scratch/dere/community/hosts.json.

Output table in data/experiments/story/story.sqlite:
  fandom_arc(host, show, page, ep_first, ep_last, ranges, episode_field, summary)
`ranges` is a JSON list [[first, last, tag], ...] (a wiki covering two adaptations gives one range each, tagged "1999" /
"2011"); ep_first / ep_last are filled when there is exactly one range. `episode_field` keeps the raw infobox line.

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/story/fandom_arcs.py [--limit 40]
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import episodes as E  # noqa: E402
import meta_common as M  # noqa: E402

HOSTS = M.ROOT / "data" / "scratch" / "dere" / "community" / "hosts.json"
CATEGORIES = ["Story Arcs", "Arcs", "Story arcs", "Sagas", "Anime Arcs", "Story Arc", "Arc", "Anime arcs", "Plot"]
MAX_PAGES = 80
SCHEMA = """
CREATE TABLE IF NOT EXISTS fandom_arc(host TEXT, show TEXT, page TEXT, ep_first INTEGER, ep_last INTEGER, ranges TEXT, episode_field TEXT, summary TEXT,
                                      PRIMARY KEY(host, page));
CREATE TABLE IF NOT EXISTS fandom_done(host TEXT PRIMARY KEY, category TEXT, n_pages INTEGER);
"""
_FIELD = re.compile(r"^\s*\|\s*([^=|\n]*(?:episode|anime)[^=|\n]*)=\s*(.+)$", re.I | re.M)
_RANGE = re.compile(r"(\d{1,4})\s*(?:-|–|—|to|through|~)\s*(?:\[\[)?(?:Episodes?\s*)?(\d{1,4})", re.I)
_SINGLE = re.compile(r"\d{1,4}")


def api(host: str, **params):
    from kazeyomi import http
    r = http.get(f"https://{host}.fandom.com/api.php", source="fandom", params={**params, "format": "json"})
    if r.status != 200 or not r.text:
        return {}
    try:
        return r.json()
    except json.JSONDecodeError:
        return {}


def _unlink(text: str) -> str:
    return re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)


def episode_ranges(wikitext: str) -> tuple[list[list], str | None]:
    """([[first, last, tag], ...], raw line) from the first infobox line that mentions episodes and holds a range. A wiki that
    covers two adaptations gives one range per adaptation; the tag is the bracketed note after the range ("1999", "2011")."""
    for m in _FIELD.finditer(wikitext[:6000]):
        value = re.sub(r"\{\{[^{}]*\}\}|'''?", " ", _unlink(m.group(2)))
        out = []
        for part in re.split(r"<br\s*/?>|\n", value):
            part = re.sub(r"<[^>]+>", " ", part)
            rng = _RANGE.search(part)
            if rng and int(rng.group(1)) <= int(rng.group(2)):
                tag = re.search(r"\(([^)]{1,30})\)", part[rng.end():])
                out.append([int(rng.group(1)), int(rng.group(2)), tag.group(1) if tag else None])
        if out:
            return out, m.group(0).strip()[:300]
    return [], None


def rendered_ranges(html: str) -> list[list]:
    """Fallback for wikis whose infobox computes the range in a template: read the rendered infobox text."""
    from selectolax.lexbor import LexborHTMLParser
    box = LexborHTMLParser(html).css_first("aside.portable-infobox, table.infobox, table.wikitable")
    if box is None:
        return []
    text = re.sub(r"\s+", " ", box.text(separator=" "))
    out = []
    for m in re.finditer(r"Episodes?\D{0,12}?(\d{1,4})\s*(?:-|–|—|to)\s*(\d{1,4})", text):
        if int(m.group(1)) <= int(m.group(2)):
            out.append([int(m.group(1)), int(m.group(2)), None])
    return out


def plain(wikitext: str, limit: int = 6000) -> str:
    """Prose of a page: templates, tables, files and references removed; links reduced to their text."""
    t = wikitext
    for _ in range(4):
        t = re.sub(r"\{\{[^{}]*\}\}", " ", t)
    t = re.sub(r"\{\|.*?\|\}", " ", t, flags=re.S)
    t = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>|<[^>]+>", " ", t, flags=re.S)
    t = re.sub(r"\[\[(?:File|Image|Category)[^\]]*\]\]", " ", t, flags=re.I)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"'{2,}|^=+.*?=+\s*$|^[*#:;]+", " ", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip()[:limit]


def fetch_host(conn: sqlite3.Connection, show: str, host: str) -> int:
    members, used = [], None
    for cat in CATEGORIES:
        data = api(host, action="query", list="categorymembers", cmtitle=f"Category:{cat}", cmlimit=200, cmnamespace=0)
        members = [m["title"] for m in (data.get("query") or {}).get("categorymembers") or []]
        if len(members) >= 2:
            used = cat
            break
    n = 0
    for page in members[:MAX_PAGES] if used else []:
        data = api(host, action="parse", page=page, prop="wikitext", redirects=1)
        text = ((data.get("parse") or {}).get("wikitext") or {}).get("*") or ""
        if len(text) < 200:
            continue
        ranges, raw = episode_ranges(text)
        if not ranges:
            html = ((api(host, action="parse", page=page, prop="text", redirects=1).get("parse") or {}).get("text") or {}).get("*") or ""
            ranges, raw = rendered_ranges(html), "rendered infobox"
        first, last = (ranges[0][0], ranges[0][1]) if len(ranges) == 1 else (None, None)
        conn.execute("INSERT OR REPLACE INTO fandom_arc VALUES(?,?,?,?,?,?,?,?)",
                     (host, show, page, first, last, json.dumps(ranges) if ranges else None, raw if ranges else None, plain(text)))
        n += 1
    conn.execute("INSERT OR REPLACE INTO fandom_done VALUES(?,?,?)", (host, used, n))
    conn.commit()
    return n


def run(limit: int | None) -> None:
    hosts = json.loads(HOSTS.read_text())
    conn = sqlite3.connect(E.STORY_DB)
    conn.executescript(SCHEMA)
    done = {r[0] for r in conn.execute("SELECT host FROM fandom_done")}
    seen: set[str] = set()
    todo = []
    for show, host in hosts.items():
        if host and host not in seen:
            seen.add(host)
            if host not in done:
                todo.append((show, host))
    todo = todo[:limit]
    M.log("Fandom arcs: %d wikis to do (%d done)", len(todo), len(done))
    for k, (show, host) in enumerate(todo, 1):
        try:
            n = fetch_host(conn, show, host)
        except Exception as e:  # noqa: BLE001
            M.log("%s: %s", host, str(e)[:120])
            continue
        if n or k % 20 == 0:
            M.log("  %d / %d  %s: %d arc pages", k, len(todo), host, n)
    M.log("wikis with arc pages: %d; arc pages: %d; with an episode range: %d", *conn.execute(
        "SELECT count(DISTINCT host), count(*), sum(ep_first IS NOT NULL) FROM fandom_arc").fetchone())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    run(ap.parse_args().limit)
