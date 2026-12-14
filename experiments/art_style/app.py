"""Checkpoint A review page for the art style pilot. Local only (127.0.0.1).

  GET  /                 the page
  GET  /api/data         review.json (review_data.py)
  GET  /api/marks        the reviewer's marks so far
  POST /api/marks        body = the whole marks document; written to review/checkpoint_a_marks.json
  GET  /api/reveal       tally of the blind comparison per model (the page asks for it only on the reviewer's click)
  GET  /game             the pair game: two shows, "same style / slightly different / very different"
  GET  /api/game         the next pairs to judge, progress, and how the answers line up with the model's distance
  POST /api/game/answer  body = {id, answer, ms}; appended to review/style_pairs.json
  POST /api/game/undo    takes the last answer back
  GET  /thumbs/<file>    frame thumbnails
  GET  /faces/<file>     face crops (colour)

The marks are a reviewer judgement on held-out shows: a test set, never training input.

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/app.py [--port 8773]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "data" / "experiments" / "art_style" / "review"
MARKS = REVIEW / "checkpoint_a_round4_marks.json"
PAGE = Path(__file__).with_name("review_page.html")
GAME_PAGE = Path(__file__).with_name("game_page.html")
PAIRS = REVIEW / "style_pairs.json"
ANSWERS = ("same", "slight", "different", "skip")
KIND_LABEL = {"nearest": "Model: among the 3 nearest", "near": "Model: rank 4 to 20", "middle": "Model: rank 21 to 200", "far": "Model: far apart (random)",
              "group": "Model: same style group"}
LOCK = threading.Lock()
MAX_BYTES = 2 * 1024 * 1024


def answers() -> list[dict]:
    return json.loads(PAIRS.read_text())["answers"] if PAIRS.exists() else []


def write_answers(rows: list[dict]) -> None:
    tmp = PAIRS.with_suffix(".tmp")
    tmp.write_text(json.dumps({"answers": rows}, indent=1))
    tmp.replace(PAIRS)


def answer_groups(rows: list[dict]) -> list[dict]:
    """Style groups as the reviewer's own answers define them: shows linked by "same style" answers, directly or through
    other shows. Numbered in the order they first appeared. Also per group: how many pairs inside it were called very
    different (a sign the chain went too far), and which other groups it was called slightly different from."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first: dict[int, int] = {}
    for k, r in enumerate(rows):
        if r["answer"] == "same":
            a, b = find(r["a"]), find(r["b"])
            parent[b] = a
            first[a] = min(first.get(a, k), first.get(b, k), k)
    members: dict[int, list[int]] = {}
    for x in parent:
        members.setdefault(find(x), []).append(x)
    roots = sorted(members, key=lambda g: first.get(g, 0))
    number = {g: n for n, g in enumerate(roots, 1)}
    out = {g: {"group": number[g], "members": sorted(members[g]), "conflicts": 0, "near": set()} for g in roots}
    for r in rows:
        ga = find(r["a"]) if r["a"] in parent else None
        gb = find(r["b"]) if r["b"] in parent else None
        if ga is None or gb is None:
            continue
        if r["answer"] == "different" and ga == gb:
            out[ga]["conflicts"] += 1
        if r["answer"] == "slight" and ga != gb:
            out[ga]["near"].add(number[gb])
            out[gb]["near"].add(number[ga])
    return [{**g, "near": sorted(g["near"])} for g in out.values()]


def model_groups() -> dict:
    """The model's current style groups (style_clusters.py, best distance), five faces per show, as the reference."""
    review = json.loads((REVIEW / "review.json").read_text())
    variant = review["variants"][0]
    shows = {str(m): {"title": review["shows"][str(m)]["title"], "year": review["shows"][str(m)]["year"], "faces": review["shows"][str(m)]["faces"][:5]}
             for c in variant["clusters"] for m in c["members"]}
    return {"name": variant["name"], "groups": [{"group": c["cluster"], "members": c["members"]} for c in variant["clusters"]], "shows": shows}


def model_feedback(rows: list[dict]) -> dict:
    """Per model group: how many of the reviewer's answers on pairs inside it said same / slightly different / very different."""
    review = json.loads((REVIEW / "review.json").read_text())
    of = {m: c["cluster"] for c in review["variants"][0]["clusters"] for m in c["members"]}
    out: dict[int, dict] = {}
    for r in rows:
        g = of.get(r["a"])
        if g is not None and g == of.get(r["b"]) and r["answer"] in ANSWERS[:3]:
            out.setdefault(g, {a: 0 for a in ANSWERS[:3]})[r["answer"]] += 1
    return out


def game_state() -> dict:
    game = json.loads((REVIEW / "game.json").read_text())
    key = json.loads((REVIEW / "game_key.json").read_text())
    rows = answers()
    done = {r["id"] for r in rows}
    upcoming = [p for p in game["pairs"] if p["id"] not in done][:3]
    groups = answer_groups(rows)
    shows = {str(s): game["shows"][str(s)] for p in upcoming for s in (p["a"], p["b"])}
    shows.update({str(s): {**game["shows"][str(s)], "faces": game["shows"][str(s)]["faces"][:5]} for g in groups for s in g["members"] if str(s) not in shows})
    table = {k: {a: 0 for a in ANSWERS[:3]} for k in KIND_LABEL}
    sims = {a: [] for a in ANSWERS[:3]}
    for r in rows:
        k = key.get(str(r["id"]))
        if k and r["answer"] in sims:
            table[k["kind"]][r["answer"]] += 1
            sims[r["answer"]].append(k["sim"])
    order = None
    if sims["same"] and sims["different"]:  # how often the model puts a "same" pair closer than a "very different" pair
        wins = sum((a > b) + 0.5 * (a == b) for a in sims["same"] for b in sims["different"])
        order = wins / (len(sims["same"]) * len(sims["different"]))
    judged = sum(len(v) for v in sims.values())
    last = None
    if rows:
        k = key.get(str(rows[-1]["id"]))
        last = {"answer": rows[-1]["answer"], "model": KIND_LABEL[k["kind"]].replace("Model: ", ""), "rank": k["rank"]} if k else None
    return {"upcoming": upcoming, "shows": shows, "groups": groups, "model_feedback": model_feedback(rows), "answered": len(rows), "judged": judged, "skipped": len(rows) - judged, "total": len(game["pairs"]),
            "table": [{"kind": KIND_LABEL[k], **v} for k, v in table.items()], "order": order, "last": last}



def reveal() -> dict:
    key = json.loads((REVIEW / "blind_key.json").read_text())
    marks = json.loads(MARKS.read_text()) if MARKS.exists() else {}
    tally: Counter = Counter()
    wrong: Counter = Counter()
    for show, m in (marks.get("pairs") or {}).items():
        sides = key["shows"].get(show)
        if not sides:
            continue
        choice = m.get("choice")
        if choice in ("A", "B"):
            tally[sides[choice]] += 1
        elif choice:
            tally[choice] += 1
        for side in ("A", "B"):
            wrong[sides[side]] += len((m.get("wrong") or {}).get(side) or [])
    return {"judged": sum(tally.values()), "of": len(key["shows"]), "closer": dict(tally), "marked_wrong": dict(wrong), "names": key["names"]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        pass

    def _send(self, code: int, ctype: str, body: bytes, cache: str = "no-store") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, "application/json", json.dumps(obj).encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif path == "/game":
            self._send(200, "text/html; charset=utf-8", GAME_PAGE.read_bytes())
        elif path == "/api/game":
            self._json(game_state())
        elif path == "/api/game/model-groups":
            self._json(model_groups())
        elif path == "/api/data":
            self._send(200, "application/json", (REVIEW / "review.json").read_bytes())
        elif path == "/api/marks":
            self._send(200, "application/json", MARKS.read_bytes() if MARKS.exists() else b"{}")
        elif path == "/api/reveal":
            self._json(reveal())
        elif m := re.fullmatch(r"/thumbs/(\d+_\d+\.jpg)", path):
            f = REVIEW / "thumbs" / m.group(1)
            if f.exists():
                self._send(200, "image/jpeg", f.read_bytes(), "max-age=86400")
            else:
                self._send(404, "text/plain", b"not found")
        elif m := re.fullmatch(r"/faces/(s?\d+_\d+\.jpg)", path):
            f = REVIEW.parent / "faces" / "colour" / m.group(1)
            if not f.exists():
                f = REVIEW.parent / "faces_full" / "colour" / m.group(1)
            if f.exists():
                self._send(200, "image/jpeg", f.read_bytes(), "max-age=86400")
            else:
                self._send(404, "text/plain", b"not found")
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/game/undo":
            with LOCK:
                rows = answers()
                if rows:
                    write_answers(rows[:-1])
            return self._json(game_state())
        if path == "/api/game/answer":
            try:
                doc = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                pair, answer = int(doc["id"]), doc["answer"]
                if answer not in ANSWERS:
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self._json({"ok": False, "error": "The answer could not be read."}, 400)
            deck = {p["id"]: p for p in json.loads((REVIEW / "game.json").read_text())["pairs"]}
            if pair not in deck:
                return self._json({"ok": False, "error": "Unknown pair."}, 400)
            with LOCK:
                rows = [r for r in answers() if r["id"] != pair]
                rows.append({"id": pair, "a": deck[pair]["a"], "b": deck[pair]["b"], "answer": answer, "ms": int(doc.get("ms") or 0),
                             "at": time.strftime("%Y-%m-%d %H:%M:%S")})
                write_answers(rows)
            return self._json(game_state())
        if path != "/api/marks":
            return self._send(404, "text/plain", b"not found")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BYTES:
                raise ValueError
            doc = json.loads(self.rfile.read(n))
            if not isinstance(doc, dict):
                raise ValueError
        except ValueError:
            return self._json({"ok": False, "error": "The marks could not be read."}, 400)
        doc["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tmp = MARKS.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        tmp.replace(MARKS)
        self._json({"ok": True, "saved_at": doc["saved_at"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8773)
    a = ap.parse_args()
    if not (REVIEW / "review.json").exists():
        sys.exit("Run experiments/art_style/review_data.py first.")
    print(f"Checkpoint A review: http://127.0.0.1:{a.port}/   pair game: http://127.0.0.1:{a.port}/game")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
