"""Story pillar, step B1: repair the episode data.

The main DB's `episode` table attaches a Wikipedia page's rows to every anime entry that resolved to that page (Attack on Titan
season 1 holds 97 rows for 25 episodes) and its parser drops the section headings. This step re-reads the cached pages (no
requests) and writes a clean copy to data/experiments/story/story.sqlite:

  wiki_page(page, url, lead, n_rows)
  wiki_row(page, idx, table_idx, h2, h3, h4, no_overall, no_season, title, synopsis, air_date)   every row, in page order
  story_episode(anime_id, number, title, synopsis, source, air_date, arc_label, label_kind, page, flag)
      one row per episode of one anime entry; `number` is the order within the entry (1..n)

Attribution of a Wikipedia row to an anime entry: the candidates are the entries the old table linked to the page plus the other
entries of their franchise; the row goes to the candidate whose AniList air window (start to end, a week of slack) contains the
row's original air date. TV entries win ties. A row without a date follows the majority of its table. Rows that fit no window
stay unattributed (they belong to an entry outside the corpus) unless the page has one candidate without dates.

MAL rows already carry true per-entry numbers; they fill entries Wikipedia does not cover and are kept as a second text.

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/story/episodes.py
"""
from __future__ import annotations

import datetime as dt
import html as htmllib
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import polars as pl  # noqa: E402
from selectolax.lexbor import LexborHTMLParser  # noqa: E402

import meta_common as M  # noqa: E402

OUT = M.ROOT / "data" / "experiments" / "story"
STORY_DB = OUT / "story.sqlite"
WIKI_API = "https://en.wikipedia.org/w/api.php"
SLACK = dt.timedelta(days=7)
GENERIC_H = re.compile(r"^(episodes?|episode list|list of episodes|series overview|overview|contents|anime|television series|tv series)$", re.I)
ARC_H = re.compile(r"\b(arc|saga|chapter)\b", re.I)
SEASON_H = re.compile(r"\b(season|part|cour|series|volume|phase|stage)\b|\(\d{4}", re.I)
STOP_H2 = re.compile(r"^(notes|references|external links|see also|home media|music|reception|production|release|broadcast|cast|soundtrack)", re.I)
_ISO = re.compile(r"\((\d{4})-(\d{2})-(\d{2})\)")
_NUM = re.compile(r"^\s*(\d{1,4}(?:\.\d)?)(?!\d)")

SCHEMA = """
DROP TABLE IF EXISTS wiki_page; DROP TABLE IF EXISTS wiki_row; DROP TABLE IF EXISTS story_episode;
CREATE TABLE wiki_page(page TEXT PRIMARY KEY, url TEXT, lead TEXT, n_rows INTEGER);
CREATE TABLE wiki_row(page TEXT, idx INTEGER, table_idx INTEGER, h2 TEXT, h3 TEXT, h4 TEXT, no_overall REAL, no_season REAL,
                      title TEXT, synopsis TEXT, air_date TEXT, PRIMARY KEY(page, idx));
CREATE TABLE story_episode(anime_id INTEGER, number INTEGER, title TEXT, synopsis TEXT, source TEXT, air_date TEXT,
                           arc_label TEXT, label_kind TEXT, page TEXT, flag TEXT, PRIMARY KEY(anime_id, number));
"""


def clean(text: str) -> str:
    text = re.sub(r"\[\d+\]|\[[a-z]\]|\[note \d+\]|\[edit\]", "", text)
    return re.sub(r"\s+", " ", htmllib.unescape(text)).strip()


def clean_title(text: str) -> str:
    t = clean(text)
    t = re.split(r"Transliteration:|Transcription:", t)[0]
    return t.strip(' "“”')


def label_kind(label: str | None) -> str | None:
    if not label:
        return None
    if ARC_H.search(label):
        return "arc"
    if SEASON_H.search(label):
        return "season"
    return "other"


def parse_page(html: str) -> tuple[str, list[dict]]:
    """(lead text, rows in page order). A row carries the headings above its table."""
    tree = LexborHTMLParser(html)
    lead: list[str] = []
    rows: list[dict] = []
    head = {"h2": None, "h3": None, "h4": None}
    seen_h2 = False
    table_idx = -1
    for el in tree.css("h2, h3, h4, p, table"):
        tag = el.tag
        if tag in ("h2", "h3", "h4"):
            text = clean(el.text())
            if tag == "h2":
                seen_h2 = True
                head = {"h2": text, "h3": None, "h4": None}
            elif tag == "h3":
                head["h3"], head["h4"] = text, None
            else:
                head["h4"] = text
            continue
        if tag == "p":
            if not seen_h2:
                t = clean(el.text())
                if len(t) > 40:
                    lead.append(t)
            continue
        vevents = el.css("tr.vevent")
        if not vevents:
            continue
        table_idx += 1
        for row in vevents:
            cells = row.css("td, th")
            if not cells:
                continue
            nums = []
            for c in cells[:2]:
                if "summary" in (c.attributes.get("class") or ""):
                    break
                m = _NUM.match(c.text(strip=True))
                nums.append(float(m.group(1)) if m else None)
            title_node = row.css_first("td.summary")
            title = clean_title(title_node.text()) if title_node else None
            air = None
            for c in cells:
                m = _ISO.search(c.text())
                if m:
                    air = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                    break
            syn = None
            nxt = row.next
            while nxt is not None and getattr(nxt, "tag", None) in (None, "-text"):
                nxt = nxt.next
            if nxt is not None and getattr(nxt, "tag", None) == "tr" and "expand-child" in (nxt.attributes.get("class") or ""):
                d = nxt.css_first("td.description")
                if d is not None:
                    syn = clean(d.text()) or None
            if not title and not syn:
                continue
            if nums and nums[0] is not None and nums[0] != int(nums[0]):
                continue  # 13.5-style rows are recap specials, not episodes of the story
            rows.append({"table_idx": table_idx, **head, "no_overall": nums[0] if nums else None,
                         "no_season": nums[1] if len(nums) > 1 else None, "title": title, "synopsis": syn, "air_date": air})
    return " ".join(lead)[:4000], rows


def cached_page(title: str) -> str | None:
    from kazeyomi import http
    key = WIKI_API + "?" + json.dumps({"action": "parse", "format": "json", "page": title, "prop": "text", "redirects": 1}, sort_keys=True)
    p = http._cache_path("wikipedia", key, "json")
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return (data.get("parse") or {}).get("text", {}).get("*")


def page_title(url: str) -> str:
    return unquote(url.split("/wiki/", 1)[1]).replace("_", " ")


# ----------------------------------------------------------------------------- attribution


def parse_date(s: str | None) -> dt.date | None:
    try:
        return dt.date.fromisoformat(s) if s else None
    except ValueError:
        return None


def windows(main: sqlite3.Connection) -> dict[int, dict]:
    """anime_id -> {start, end, format, episodes, year}; AniList dates where fetched, the main DB's year otherwise."""
    out = {r["anime_id"]: {"start": None, "end": None, "format": r["type"], "episodes": r["episodes"], "year": r["year"]}
           for r in main.execute("SELECT anime_id, type, episodes, year FROM anime")}
    if M.META_DB.exists():
        meta = sqlite3.connect(f"file:{M.META_DB}?mode=ro", uri=True)
        # MAL first, AniList second, so AniList's dates win where both exist
        for aid, key, value in meta.execute("SELECT anime_id, key, value FROM anime_fact WHERE key IN ('start_date','end_date','format') "
                                            "AND (source='anilist' OR key!='format') ORDER BY source DESC"):
            if aid in out:
                if key == "format":
                    out[aid]["format"] = value
                else:
                    out[aid]["start" if key == "start_date" else "end"] = parse_date(value)
    return out


def pick(air: dt.date, cands: list[int], win: dict[int, dict]) -> int | None:
    """The candidate entry whose air window contains the date; TV first, then the latest start."""
    best = None
    for aid in cands:
        w = win[aid]
        start = w["start"]
        if start is None:
            continue
        end = w["end"] or (start + dt.timedelta(days=7 * max(int(w["episodes"] or 1), 1) + 60))
        if start - SLACK <= air <= end + SLACK:
            key = (str(w["format"] or "").upper() in ("TV", "TV_SHORT", "ONA"), start)
            if best is None or key > best[0]:
                best = (key, aid)
    return best[1] if best else None


def attribute(rows: list[dict], cands: list[int], win: dict[int, dict]) -> list[int | None]:
    got = [pick(d, cands, win) if (d := parse_date(r["air_date"])) else None for r in rows]
    by_table: dict[int, Counter] = defaultdict(Counter)
    for r, a in zip(rows, got):
        if a is not None:
            by_table[r["table_idx"]][a] += 1
    undated_only = [c for c in cands if win[c]["start"] is None]
    for i, r in enumerate(rows):
        if got[i] is not None:
            continue
        if r["air_date"] is None and by_table[r["table_idx"]]:
            got[i] = by_table[r["table_idx"]].most_common(1)[0][0]  # an undated row follows its table
        elif len(cands) == 1 and undated_only:
            got[i] = cands[0]  # one candidate and nothing to check the date against
    return got


def norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    main = M.main_ro()
    conn = sqlite3.connect(STORY_DB)
    conn.executescript(SCHEMA)
    win = windows(main)
    split = pl.read_parquet(M.SPLIT)
    fr_of = dict(zip(split["anime_id"], split["franchise"]))
    members: dict[str, list[int]] = defaultdict(list)
    for aid, key in fr_of.items():
        members[key].append(aid)

    linked: dict[str, set[int]] = defaultdict(set)
    for r in main.execute("SELECT DISTINCT anime_id, url FROM episode WHERE source='wikipedia' AND url IS NOT NULL"):
        linked[r["url"]].add(r["anime_id"])

    per_anime: dict[int, list[dict]] = defaultdict(list)
    stats = Counter()
    for url, aids in sorted(linked.items()):
        page = page_title(url)
        html = cached_page(page)
        if html is None:
            stats["pages_not_in_cache"] += 1
            continue
        lead, rows = parse_page(html)
        conn.execute("INSERT OR REPLACE INTO wiki_page VALUES(?,?,?,?)", (page, url, lead, len(rows)))
        conn.executemany("INSERT INTO wiki_row VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                         [(page, i, r["table_idx"], r["h2"], r["h3"], r["h4"], r["no_overall"], r["no_season"], r["title"], r["synopsis"], r["air_date"])
                          for i, r in enumerate(rows)])
        stats["pages"] += 1
        stats["rows"] += len(rows)
        cands = sorted({m for a in aids for m in members.get(fr_of.get(a, ""), [a])} | aids)
        for i, (r, aid) in enumerate(zip(rows, attribute(rows, cands, win))):
            if aid is None:
                stats["rows_unattributed"] += 1
                continue
            label = r["h4"] or r["h3"] or (r["h2"] if r["h2"] and not GENERIC_H.match(r["h2"]) else None)
            if label and (GENERIC_H.match(label) or STOP_H2.match(label)):
                label = None
            per_anime[aid].append({**r, "page": page, "idx": i, "label": label})

    # one copy of each episode per entry (hub page and season page list the same episode), in air order
    n_wiki = 0
    final: dict[int, list[dict]] = {}
    for aid, rows in per_anime.items():
        seen: set = set()
        uniq = []
        for r in sorted(rows, key=lambda r: (0 if r["synopsis"] else 1, r["page"], r["idx"])):
            key = (r["air_date"], norm(r["title"])[:40]) if r["air_date"] or r["title"] else (None, norm(r["synopsis"])[:80])
            if key in seen:
                continue
            seen.add(key)
            uniq.append(r)
        uniq.sort(key=lambda r: (r["air_date"] or "9999", r["page"], r["idx"]))
        final[aid] = uniq
        n_wiki += len(uniq)
    stats["wikipedia_episodes"] = n_wiki

    # MAL: true per-entry numbers
    mal: dict[int, list[dict]] = defaultdict(list)
    for r in main.execute("SELECT anime_id, number, title, synopsis FROM episode WHERE source='mal' ORDER BY anime_id, number"):
        syn = r["synopsis"]
        if syn and re.match(r"^\(?no synopsis", syn.strip(), re.I):
            syn = None
        mal[r["anime_id"]].append({"number": r["number"], "title": r["title"], "synopsis": syn})

    def n_syn(rows: list[dict]) -> int:
        return sum(1 for r in rows if r["synopsis"])

    out_rows = []
    for aid in sorted(set(final) | set(mal)):
        w, m = final.get(aid, []), mal.get(aid, [])
        n_ep = win.get(aid, {}).get("episodes")
        use_wiki = n_syn(w) >= n_syn(m)
        if w and m and n_ep and abs(len(m) - n_ep) <= 1 and abs(len(w) - n_ep) > max(2, 0.2 * n_ep) and n_syn(m) >= 0.8 * n_syn(w):
            use_wiki = False  # MAL has the right count and nearly as much text
        if use_wiki:
            by_num = {int(x["number"]): x for x in m if x["number"] == int(x["number"])} if len(m) == len(w) else {}
            for k, r in enumerate(w, 1):
                syn, source = r["synopsis"], "wikipedia"
                if not syn and k in by_num and by_num[k]["synopsis"]:
                    syn, source = by_num[k]["synopsis"], "mal"
                flag = "count_off" if n_ep and abs(len(w) - n_ep) > max(2, 0.2 * n_ep) else None
                out_rows.append((aid, k, r["title"], syn, source, r["air_date"], r["label"], label_kind(r["label"]), r["page"], flag))
        else:
            for k, r in enumerate(m, 1):
                out_rows.append((aid, k, r["title"], r["synopsis"], "mal", None, None, None, None, None))
    conn.executemany("INSERT OR REPLACE INTO story_episode VALUES(?,?,?,?,?,?,?,?,?,?)", out_rows)
    conn.commit()
    stats["story_episodes"] = len(out_rows)
    stats["anime"] = len({r[0] for r in out_rows})
    return dict(stats)


def report() -> None:
    conn = sqlite3.connect(f"file:{STORY_DB}?mode=ro", uri=True)
    main = M.main_ro()
    eps = {r["anime_id"]: r["episodes"] for r in main.execute("SELECT anime_id, episodes FROM anime")}
    rows = conn.execute("SELECT anime_id, count(*), sum(synopsis IS NOT NULL), sum(label_kind='arc'), count(DISTINCT arc_label) FROM story_episode GROUP BY anime_id").fetchall()
    ok = sum(1 for a, n, s, _, _ in rows if eps.get(a) and 0.8 * eps[a] <= s <= 1.2 * eps[a])
    over = sum(1 for a, n, s, _, _ in rows if eps.get(a) and n > 1.2 * eps[a])
    M.log("anime with episodes: %d; summaries within 80-120%% of the episode count: %d; more than 120%% rows: %d", len(rows), ok, over)
    M.log("anime with named arc headings: %d; with any heading label: %d", sum(1 for r in rows if r[3]), sum(1 for r in rows if r[4]))
    M.log("distinct summaries: %d of %d", *conn.execute("SELECT count(DISTINCT synopsis), count(synopsis) FROM story_episode").fetchone())


if __name__ == "__main__":
    M.log("episode repair: %s", build())
    report()
