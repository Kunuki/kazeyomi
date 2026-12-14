"""Staff and sidebar facts of each anime from the MAL pages that are already in the raw cache (no requests).

Staff (Director, Character Design, Art Director, ...) is on the "Characters & Staff" page (/anime/{id}/_/characters); the sidebar
(Studios, Source, Genres, Themes, Demographic, ...) is on every anime page, so the cached episode-list page (/anime/{id}/_/episode)
serves where the cast page was never fetched.

Output tables in data/experiments/anime_meta/meta.sqlite:
  anime_staff(anime_id, person_id, name, role)       one row per person and role
  anime_fact(anime_id, source, key, value)           source 'mal'; key studio / source / genre / theme / demographic / producer

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/anime_meta/mal_staff.py [--fetch]
  --fetch  also request the cast page of corpus anime that have none cached (resumable, MAL's rate limit applies)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

import meta_common as M  # noqa: E402

MAL = "https://myanimelist.net"
_PERSON = re.compile(r"/people/(\d+)")
SIDEBAR = {"Studios": "studio", "Source": "source", "Genres": "genre", "Genre": "genre", "Themes": "theme", "Theme": "theme",
           "Demographic": "demographic", "Demographics": "demographic", "Producers": "producer"}
EMPTY = {"None found", "add some", "Unknown", "None found, add some"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS anime_staff(anime_id INTEGER, person_id INTEGER, name TEXT, role TEXT, PRIMARY KEY(anime_id, person_id, role));
CREATE TABLE IF NOT EXISTS anime_fact(anime_id INTEGER, source TEXT, key TEXT, value TEXT, PRIMARY KEY(anime_id, source, key, value));
CREATE INDEX IF NOT EXISTS anime_staff_role ON anime_staff(role);
"""


def parse_staff(html: str) -> list[dict]:
    """[{person_id, name, role}] from the Staff block of a Characters & Staff page; one entry per role."""
    i = html.find("Staff</h2>")
    if i < 0:
        return []
    out, seen = [], set()
    tree = LexborHTMLParser(html[i:])
    for table in tree.css("table"):
        small = table.css_first("div.spaceit_pad small")
        link = next((a for a in table.css("a[href*='/people/']") if a.text(strip=True)), None)
        if not small or not link:
            continue
        m = _PERSON.search(link.attributes.get("href", ""))
        if not m:
            continue
        for role in (r.strip() for r in small.text(strip=True).split(",")):
            key = (int(m.group(1)), role)
            if role and key not in seen:
                seen.add(key)
                out.append({"person_id": key[0], "name": link.text(strip=True), "role": role})
    return out


_MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}


def parse_mal_date(text: str) -> str | None:
    """'Apr 7, 2013' -> '2013-04-07'; 'Apr 2013' and '2013' give the first day; '?' and 'Not available' give None."""
    m = re.match(r"^\s*(?:([A-Z][a-z]{2})\s+(?:(\d{1,2}),\s*)?)?(\d{4})\s*$", text)
    if not m:
        return None
    return f"{int(m.group(3)):04d}-{_MONTHS.get(m.group(1), 1):02d}-{int(m.group(2) or 1):02d}"


def parse_sidebar(html: str) -> list[tuple[str, str]]:
    """[(key, value)] for the sidebar lines listed in SIDEBAR."""
    out = []
    tree = LexborHTMLParser(html)
    for span in tree.css("span.dark_text"):
        label = span.text(strip=True).rstrip(":")
        key = SIDEBAR.get(label)
        if (not key and label != "Aired") or span.parent is None:
            continue
        if label == "Aired":
            text = re.sub(r"\s+", " ", span.parent.text(strip=True).split(":", 1)[-1]).strip()
            for k, part in zip(("start_date", "end_date"), text.split(" to ")):
                d = parse_mal_date(part)
                if d:
                    out.append((k, d))
            continue
        links = [a.text(strip=True) for a in span.parent.css("a")]
        if key == "source" and not links:  # plain text when there is no related entry
            links = [span.parent.text(strip=True).split(":", 1)[-1].strip()]
        for v in links:
            if v and v not in EMPTY and (key, v) not in out:
                out.append((key, v))
    return out


def cached(url: str, params: dict | None = None) -> str | None:
    import json

    from kazeyomi import http
    key = url + ("?" + json.dumps(params, sort_keys=True) if params else "")
    p = http._cache_path("mal", key, "html")
    return p.read_text(encoding="utf-8") if p.exists() and p.stat().st_size > 0 else None


def run(fetch: bool = False) -> dict:
    main = M.main_ro()
    anime = [(r["anime_id"], r["mal_id"]) for r in main.execute("SELECT anime_id, mal_id FROM anime WHERE mal_id IS NOT NULL")]
    corpus = {r[0] for r in main.execute("SELECT DISTINCT anime_id FROM episode UNION SELECT DISTINCT anime_id FROM fancaps_anime WHERE anime_id IS NOT NULL")}
    conn = M.meta_db()
    conn.executescript(SCHEMA)
    n_staff = n_side = n_fetched = 0
    for k, (aid, mid) in enumerate(anime):
        cast = cached(f"{MAL}/anime/{mid}/_/characters")
        if cast is None and fetch and aid in corpus:
            from kazeyomi import http
            r = http.get(f"{MAL}/anime/{mid}/_/characters", source="mal", ext="html")
            cast = r.text if r.status == 200 and r.text else None
            n_fetched += 1
        page = cast or cached(f"{MAL}/anime/{mid}/_/episode")
        if page is None:
            continue
        if cast:
            staff = parse_staff(cast)
            if staff:
                n_staff += 1
                conn.executemany("INSERT OR IGNORE INTO anime_staff VALUES(?,?,?,?)", [(aid, s["person_id"], s["name"], s["role"]) for s in staff])
        side = parse_sidebar(page)
        if side:
            n_side += 1
            conn.executemany("INSERT OR IGNORE INTO anime_fact VALUES(?,?,?,?)", [(aid, "mal", key, v) for key, v in side])
        if k % 2000 == 0:
            conn.commit()
    conn.commit()
    out = {"anime_with_staff": n_staff, "anime_with_sidebar": n_side, "fetched": n_fetched}
    M.log("MAL staff: %s", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    run(ap.parse_args().fetch)
    c = M.meta_db()
    for role in ("Director", "Character Design", "Art Director", "Chief Animation Director", "Original Character Design"):
        print(role, c.execute("SELECT count(DISTINCT anime_id) FROM anime_staff WHERE role=?", (role,)).fetchone()[0])
    print(c.execute("SELECT key, count(DISTINCT anime_id) FROM anime_fact GROUP BY key").fetchall())
