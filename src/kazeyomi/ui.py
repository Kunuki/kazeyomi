"""The review UI (`kazeyomi review`): one page (ui.html) over the locked results in results/kazeyomi.sqlite.

Read-only except for the reviewer's marks (results/review_marks.json). No third-party dependencies (stdlib http.server).
Pictures and bios come from the local, git-ignored data/ folder when it is present; without it the page falls back to the
AniList / MAL portrait URL and shows no bio.

Routes:
  GET  /                    the page
  GET  /api/roster          every character: name, picture, dere mix, pronounced traits, loli / shota design, shows
  GET  /api/card/<id>       one character: types, 28 facets with evidence, loli design with evidence, kin, anime
  GET  /api/types           the 16 dere types with definition, counts and strongest exemplars
  GET  /api/marks           the reviewer's marks
  POST /api/mark            {character_id, aspect: personality | loli | note, value: ok | wrong | null | text}
  GET  /img/<image_id>      a local picture, or a redirect to the character's portrait URL
"""
from __future__ import annotations

import gzip
import json
import logging
import mimetypes
import re
import sqlite3
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import config

log = logging.getLogger(__name__)
PAGE = Path(__file__).with_name("ui.html")
LOLI_MODEL = "design F (locked 2026-11-28)"
_local = threading.local()
_cache: dict[str, Any] = {}
_lock = threading.Lock()
_mark_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    """One read-only connection per thread; reopened when the results file is rebuilt."""
    mt = config.RESULTS_DB.stat().st_mtime
    c = getattr(_local, "conn", None)
    if c is None or getattr(_local, "mtime", None) != mt:
        c = sqlite3.connect(f"file:{config.RESULTS_DB}?mode=ro", uri=True, check_same_thread=False)
        c.row_factory = sqlite3.Row
        _local.conn, _local.mtime = c, mt
    return c


def _rows(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    return [dict(r) for r in _conn().execute(sql, params)]


def _meta() -> dict[str, Any]:
    return {r["key"]: json.loads(r["value"]) for r in _rows("SELECT key, value FROM meta")}


GUEST_MIN_SHARED = 2  # an anime outside a show's titles still belongs to its world when >= 2 other cast members are credited in it


def _like(pattern: str, text: str) -> bool:
    """SQL LIKE on lower-cased text: % = any run, _ = one character."""
    rx = "^" + "".join(".*" if ch == "%" else "." if ch == "_" else re.escape(ch) for ch in pattern.lower()) + "$"
    return re.match(rx, text or "", re.S) is not None


def guests_of(patterns: list[str], titles: dict[int, tuple[str, str]], credits: dict[int, set[int]], cast: list[int],
              min_shared: int = GUEST_MIN_SHARED) -> set[int]:
    """The guests among one show's listed cast (see show_guests). titles: anime -> (title, English title), lower-cased."""
    inside = {a for a, (t, te) in titles.items() if any(_like(q, t) or _like(q, te) for q in patterns)}
    support: dict[int, int] = {}
    for c in cast:
        for a in credits.get(c, ()):
            support[a] = support.get(a, 0) + 1
    out = set()
    for c in cast:
        mine = credits.get(c, set())
        world = sum(1 for a in mine if a in inside or support.get(a, 0) - 1 >= min_shared)
        if world < len(mine) - world:
            out.add(c)
    return out


def show_guests() -> dict[int, set[int]]:
    """Characters listed under a show (show_character) that are only guests there, per show id. The results DB lists a
    character under a show when it is credited in any anime whose title matches the show (cameos, crossovers). The show's
    world = the anime whose title or English title matches the show's patterns (pipeline/focus_shows.json, read only), plus
    every other anime in which at least GUEST_MIN_SHARED other members of the show's listed cast are credited (sequels and
    spin-offs under other titles such as Boruto, crossovers of the cast such as Isekai Quartet). A character is a guest when
    fewer of its credited anime belong to the show's world than not; ties stay. Empty without the patterns file."""
    path = config.PROJECT_ROOT / "pipeline" / "focus_shows.json"
    try:
        pats = {x["name"]: [q.lower() for q in x.get("patterns", [])] for x in json.loads(path.read_text())["shows"]}
    except (OSError, ValueError, KeyError):
        return {}
    titles = {r["anime_id"]: ((r["title"] or "").lower(), (r["title_english"] or "").lower()) for r in _rows("SELECT anime_id, title, title_english FROM anime")}
    credits: dict[int, set[int]] = {}
    for r in _rows("SELECT character_id, anime_id FROM character_anime"):
        credits.setdefault(r["character_id"], set()).add(r["anime_id"])
    casts: dict[int, list[int]] = {}
    for r in _rows("SELECT show_id, character_id FROM show_character"):
        casts.setdefault(r["show_id"], []).append(r["character_id"])
    return {r["show_id"]: guests_of(pats[r["name"]], titles, credits, casts.get(r["show_id"], []))
            for r in _rows("SELECT show_id, name FROM show") if pats.get(r["name"])}


def roster() -> dict[str, Any]:
    """Compact rows for every character (cached until the results file changes)."""
    key = config.RESULTS_DB.stat().st_mtime
    with _lock:
        if _cache.get("roster_key") == key:
            return _cache["roster"]
    meta = _meta(); types = meta["dere_types"]; states = meta["loli_states"]; f_ord = {f: i for i, f in enumerate(meta["facets"])}
    dere: dict[int, dict[str, float]] = {}
    for r in _rows("SELECT character_id, type, score FROM dere_score"):
        dere.setdefault(r["character_id"], {})[r["type"]] = r["score"]
    poles: dict[int, list] = {}
    for r in _rows("SELECT character_id, facet, high, low FROM facet_score WHERE high >= 0.5 OR low >= 0.5"):
        lst = poles.setdefault(r["character_id"], [])
        if r["high"] >= 0.5:
            lst.append([r["facet"], 1, round(r["high"], 2)])
        if r["low"] >= 0.5:
            lst.append([r["facet"], 0, round(r["low"], 2)])
    best: dict[int, dict] = {}
    for r in _rows("SELECT ca.character_id, a.anime_id, COALESCE(a.title_english, a.title) AS title, ca.role FROM character_anime ca JOIN anime a USING(anime_id) "
                   "ORDER BY ca.character_id, COALESCE(a.popularity, 0) DESC"):
        best.setdefault(r["character_id"], r)
    worlds: dict[int, list[int]] = {}
    guests = show_guests()  # cameo / crossover credits: not listed under that show (still in the Characters view)
    for r in _rows("SELECT show_id, character_id FROM show_character ORDER BY show_id"):
        if r["character_id"] not in guests.get(r["show_id"], ()):
            worlds.setdefault(r["character_id"], []).append(r["show_id"])
    rows = []
    for r in _rows("SELECT c.character_id, c.name, c.native_name, c.thumb_image_id, c.rank, p.top_type, p.top_score, p.second_type, p.second_score, p.shape, "
                   "p.n_pronounced, l.state, l.p, l.presented, l.pictures, l.fan_share FROM character c JOIN personality p USING(character_id) "
                   "JOIN loli_design l USING(character_id) ORDER BY c.character_id"):
        cid = r["character_id"]; d = dere.get(cid, {}); b = best.get(cid) or {}
        rows.append([cid, r["name"], r["native_name"] or "", r["thumb_image_id"],
                     types.index(r["top_type"]) if r["top_type"] else -1, r["top_score"] or 0,
                     types.index(r["second_type"]) if r["second_type"] else -1, r["second_score"] or 0,
                     [round(d.get(t, 0), 2) for t in types], r["shape"], (r["presented"] or "")[:1],
                     states.index(r["state"]) if r["state"] in states else len(states) - 1, r["p"], r["pictures"],
                     None if r["fan_share"] is None else round(100 * r["fan_share"], 1),
                     sorted(poles.get(cid, []), key=lambda x: (-x[2], f_ord.get(x[0], 99)))[:6], b.get("title"), b.get("anime_id"), worlds.get(cid, []),
                     r["n_pronounced"], r["rank"], 1 if b.get("role") == "MAIN" else 0])
    out = {"fields": ["id", "name", "native", "img", "top", "top_v", "second", "second_v", "dere", "shape", "pres", "ld", "ldp", "pics", "fan", "poles",
                      "title", "anime_id", "worlds", "n_poles", "rank", "main"],
           "dere_types": types, "states": states, "loli_model": {"name": LOLI_MODEL, "about": meta["models"]["loli_design"]},
           "locked_at": meta["locked_at"], "rows": rows,
           "worlds": [{"name": s["name"], "role": s["role"], "n": s["n"] - len(guests.get(s["show_id"], ()))} for s in
                      _rows("SELECT s.show_id, s.name, s.role, count(sc.character_id) AS n FROM show s LEFT JOIN show_character sc USING(show_id) GROUP BY s.show_id ORDER BY s.show_id")]}
    with _lock:
        _cache["roster_key"] = key; _cache["roster"] = out
    return out


def _bio(cid: int) -> str | None:
    """The character's bio from the local main DB, when it is present (it is not part of the repository)."""
    if not config.DB_PATH.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
        r = con.execute("SELECT text FROM character_text WHERE character_id=? AND kind='bio' ORDER BY CASE source WHEN 'anilist' THEN 0 ELSE 1 END LIMIT 1", (cid,)).fetchone()
        con.close()
        return r[0][:1800] if r else None
    except sqlite3.Error:
        return None


def card(cid: int) -> dict[str, Any] | None:
    ch = (_rows("SELECT * FROM character WHERE character_id=?", (cid,)) or [None])[0]
    if not ch:
        return None
    meta = _meta()
    p = _rows("SELECT * FROM personality WHERE character_id=?", (cid,))[0]
    ds = {r["type"]: r for r in _rows("SELECT type, score, pct FROM dere_score WHERE character_id=?", (cid,))}
    fs = {r["facet"]: r for r in _rows("SELECT * FROM facet_score WHERE character_id=?", (cid,))}
    ev: dict[str, dict[str, list]] = {}
    for r in _rows("SELECT facet, pole, source, strength, text FROM evidence WHERE character_id=? ORDER BY facet, pole, ord", (cid,)):
        ev.setdefault(r["facet"], {"high": [], "low": []})[r["pole"]].append({"text": r["text"], "source": r["source"], "s": r["strength"]})
    facets = [{"facet": f, "high": (fs.get(f) or {}).get("high", 0), "low": (fs.get(f) or {}).get("low", 0), "tension": (fs.get(f) or {}).get("tension"),
               "driver": (fs.get(f) or {}).get("driver"), "evidence": ev.get(f, {"high": [], "low": []})} for f in meta["facets"]]
    ld = _rows("SELECT * FROM loli_design WHERE character_id=?", (cid,))[0]
    kin = _rows("SELECT k.other_id AS id, c.name, c.thumb_image_id AS img, p.top_type AS top, p.top_score AS top_v FROM kin k JOIN character c ON c.character_id = k.other_id "
                "JOIN personality p ON p.character_id = k.other_id WHERE k.character_id=? ORDER BY k.ord", (cid,))
    anime = _rows("SELECT a.anime_id AS id, COALESCE(a.title_english, a.title) AS title, a.year, a.type, ca.role FROM character_anime ca JOIN anime a USING(anime_id) "
                  "WHERE ca.character_id=? ORDER BY COALESCE(a.popularity, 0) DESC LIMIT 8", (cid,))
    return {"id": cid, "name": ch["name"], "native": ch["native_name"], "gender": ch["gender"], "age_text": ch["age_text"], "image_url": ch["portrait_url"],
            "images": [r["image_id"] for r in _rows("SELECT image_id FROM image WHERE character_id=? ORDER BY ord", (cid,))],
            "anime": [dict(a, main=a.pop("role") == "MAIN") for a in anime],
            "dere": {t: (ds.get(t) or {}).get("score", 0) for t in meta["dere_types"]}, "dere_pct": {t: r["pct"] for t, r in ds.items() if r["pct"] is not None},
            "shape": p["shape"], "note": p["reviewer_note"], "facets": facets, "age": {"age": ch["age_years"], "stage": ch["school_stage"]},
            "design": dict(ld, name=LOLI_MODEL, about=meta["models"]["loli_design"],
                           evidence=[{"text": r["text"], "context": bool(r["context"])} for r in _rows("SELECT text, context FROM loli_evidence WHERE character_id=? ORDER BY ord", (cid,))]),
            "kin": kin, "bio": _bio(cid)}


def types() -> dict[str, Any]:
    r = roster(); F = r["fields"]; i_dere, i_top, i_img, i_rank = F.index("dere"), F.index("top"), F.index("img"), F.index("rank")
    defs = {d["type"]: d for d in _rows("SELECT * FROM dere_type")}
    out = []
    for j, t in enumerate(r["dere_types"]):
        vals = [(row[i_dere][j], row) for row in r["rows"]]
        ex = sorted((v for v in vals if v[0] > 0 and v[1][i_img]), key=lambda v: (-v[0], v[1][i_rank] or 1e9))[:12]
        out.append({"type": t, "description": (defs.get(t) or {}).get("description"), "groups": json.loads((defs.get(t) or {}).get("pole_groups") or "null"),
                    "n_top": sum(1 for row in r["rows"] if row[i_top] == j), "n_strong": sum(1 for v, _ in vals if v >= 0.5),
                    "exemplars": [{"id": row[0], "name": row[1], "img": row[i_img], "v": v} for v, row in ex]})
    return {"types": out, "n": len(r["rows"])}


def marks() -> dict[str, Any]:
    try:
        return json.loads(config.MARKS_PATH.read_text()) if config.MARKS_PATH.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def mark(body: dict) -> dict[str, Any]:
    """Set or clear one of the reviewer's marks. The result shown when the mark was made is stored with it (top type, or the
    loli call and p), so a mark always says what it judged. Marks are a test set, never training input."""
    cid = int(body.get("character_id")); aspect = body.get("aspect"); value = body.get("value")
    if aspect not in ("personality", "loli", "note"):
        raise ValueError("aspect must be personality, loli or note")
    if aspect != "note" and value not in ("ok", "wrong", None):
        raise ValueError("value must be ok, wrong or null")
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    with _mark_lock:
        data = marks(); m = data.get(str(cid)) or {}
        if aspect == "note":
            txt = str(value or "").strip()[:1000]
            if txt:
                m["note"] = txt
            else:
                m.pop("note", None)
        elif value is None:
            m.pop(aspect, None)
        else:
            entry: dict[str, Any] = {"v": value, "at": now}
            if aspect == "personality":
                p = (_rows("SELECT top_type, top_score FROM personality WHERE character_id=?", (cid,)) or [{}])[0]
                entry.update(top=p.get("top_type"), top_v=p.get("top_score"))
            else:
                x = (_rows("SELECT state, p, presented FROM loli_design WHERE character_id=?", (cid,)) or [{}])[0]
                entry.update(model=LOLI_MODEL, state=x.get("state"), p=x.get("p"), presented=x.get("presented"))
            m[aspect] = entry
        if any(k in m for k in ("personality", "loli", "note")):
            m["at"] = now; data[str(cid)] = m
        else:
            data.pop(str(cid), None)
        config.MARKS_PATH.parent.mkdir(parents=True, exist_ok=True)
        config.MARKS_PATH.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return {"ok": True, "mark": data.get(str(cid)), "n": len(data)}


def image(image_id: int) -> tuple[Path | None, str | None]:
    """(local file, None) when the picture is on disk, else (None, the character's portrait URL)."""
    r = (_rows("SELECT i.local_path, c.portrait_url FROM image i JOIN character c USING(character_id) WHERE i.image_id=?", (image_id,)) or [None])[0]
    if not r:
        return None, None
    if r["local_path"]:
        p = (config.PROJECT_ROOT / r["local_path"]).resolve()
        if p.is_file() and config.IMAGES_DIR.resolve() in p.parents:  # never serve outside data/images
            return p, None
    return None, r["portrait_url"]


class Handler(BaseHTTPRequestHandler):
    server_version = "kazeyomi-review/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        log.debug("%s " + fmt, self.address_string(), *args)

    def _send(self, status: int, body: bytes, ctype: str, cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if len(body) > 8192 and "gzip" in (self.headers.get("Accept-Encoding") or "") and not ctype.startswith("image/"):
            body = gzip.compress(body, 5); self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=86400" if cache else "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        try:
            if urllib.parse.urlsplit(self.path).path.rstrip("/") != "/api/mark":
                return self._json({"error": "unknown api route"}, 404)
            n = int(self.headers.get("Content-Length") or 0)
            return self._json(mark(json.loads(self.rfile.read(n) or b"{}")))
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return self._json({"error": str(e)}, 400)

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._route()
        except BrokenPipeError:
            pass
        except Exception as e:  # keep the server alive, surface the error to the page
            log.exception("review UI: %s", self.path)
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _route(self) -> None:
        parts = [urllib.parse.unquote(p) for p in urllib.parse.urlsplit(self.path).path.strip("/").split("/") if p]
        if not parts:
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if parts[0] == "api":
            if parts[1:] == ["roster"]:
                return self._json(roster())
            if parts[1:] == ["types"]:
                return self._json(types())
            if parts[1:] == ["marks"]:
                return self._json(marks())
            if len(parts) == 3 and parts[1] == "card" and parts[2].isdigit():
                data = card(int(parts[2]))
                return self._json(data) if data else self._json({"error": "no such character"}, 404)
            return self._json({"error": "unknown api route"}, 404)
        if parts[0] == "img" and len(parts) == 2 and parts[1].isdigit():
            path, url = image(int(parts[1]))
            if path:
                return self._send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "image/jpeg", cache=True)
            if url:
                self.send_response(HTTPStatus.FOUND); self.send_header("Location", url); self.send_header("Content-Length", "0"); self.end_headers()
                return None
            return self._send(404, b"no image", "text/plain")
        return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")


def serve(host: str = "127.0.0.1", port: int = 8770, open_browser: bool = True) -> None:
    if not config.RESULTS_DB.exists():
        raise SystemExit(f"results database not found: {config.RESULTS_DB} (build it with `kazeyomi export`)")
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    url = f"http://{host}:{port}/"
    log.info("review UI: %s  (Ctrl-C to stop)", url)
    if open_browser:
        import webbrowser

        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
