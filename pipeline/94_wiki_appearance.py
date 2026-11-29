"""Loli model v3 text input (reviewer, 2026-11-25): the "Appearance" section and the infobox of each character's Fandom wiki page.

Reuses the pages found by 93_community_check.py (community/wiki.json: host + page title per character, 1,910 found for the 2,000
most prominent characters). Per character: the section list (cached under data/raw/fandom/ by 93), then the wikitext of the
Appearance section (cleaned like 93) and of section 0 (kept raw: the infobox fields age / height / apparent age are parsed by 95).
Same identified client and rate as 93 (kazeyomi.http, 0.5 requests/s, cached), so a rerun costs nothing.
Output: data/scratch/dere/community/wiki_appearance.json {"<cid>": {"host", "title", "appearance": text|null, "lead_raw": wikitext|null}}
Resumable: characters already in the output are skipped.

usage: uv run python pipeline/94_wiki_appearance.py [--limit N]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

_spec = importlib.util.spec_from_file_location("cc93", Path(__file__).resolve().parent / "93_community_check.py")
cc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cc)  # type: ignore[union-attr]

OUT = C.OUT / "community" / "wiki_appearance.json"
APPEAR = re.compile(r"^\s*(appearance|physical appearance|design)\s*$", re.I)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    wiki = json.loads((C.OUT / "community" / "wiki.json").read_text())
    todo = [(c, v) for c, v in wiki.items() if v.get("host") and v.get("title")]
    if a.limit:
        todo = todo[: a.limit]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    n_new = 0
    for i, (cid, v) in enumerate(todo):
        if cid in out:
            continue
        host, title = v["host"], v["title"]
        secs = (cc.wiki_get(host, {"action": "parse", "page": title, "prop": "sections", "redirects": 1}).get("parse") or {}).get("sections") or []
        sec = next((s for s in secs if APPEAR.match(s.get("line", ""))), None)
        rec = {"host": host, "title": title, "appearance": None, "lead_raw": None}
        if sec:
            wt = ((cc.wiki_get(host, {"action": "parse", "page": title, "prop": "wikitext", "section": sec["index"], "redirects": 1}).get("parse") or {}).get("wikitext") or {}).get("*", "")
            rec["appearance"] = cc.clean_wikitext(wt)[:12000] or None
        lead = ((cc.wiki_get(host, {"action": "parse", "page": title, "prop": "wikitext", "section": 0, "redirects": 1}).get("parse") or {}).get("wikitext") or {}).get("*", "")
        rec["lead_raw"] = lead[:20000] or None
        out[cid] = rec; n_new += 1
        if n_new % 20 == 0:
            OUT.write_text(json.dumps(out, ensure_ascii=False))
            C.log("%d / %d pages; %d with an appearance section", i + 1, len(todo), sum(1 for r in out.values() if r["appearance"]))
    OUT.write_text(json.dumps(out, ensure_ascii=False))
    C.log("done: %d characters, %d with an appearance section, %d with a lead section", len(out),
          sum(1 for r in out.values() if r["appearance"]), sum(1 for r in out.values() if r["lead_raw"]))


if __name__ == "__main__":
    main()
