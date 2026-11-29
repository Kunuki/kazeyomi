"""Loli design, fan-consensus signal: how many of a character's Danbooru posts fans tag loli / shota / child / flat_chest / petite.

Danbooru taggers tag the drawing, not the canon age: Oshino Shinobu (600 years) has 870 of 6,944 posts tagged loli, Historia Reiss 3 of
2,140, Levi 0 shota. That is the "what constitutes a loli design" judgement of a large crowd, independent of our rules, for every
character with a Danbooru tag (6,263 of 10,727). Reviewer, 2026-11-25: focus on whether the design is loli-like, not the type, and do
not lean on hand labels. Used as (a) a signal / target for the design model and (b) a reference; never mixed with the reviewer's labels.
Counts endpoint at 0.5 req/s (Danbooru answers 429 faster). Resumable; order: --cids file first, then by stored post count (>= 20), most first.
Output: data/scratch/dere/loli_v3/danbooru_design_counts.json {cid: {"tag", "_total", "loli", "shota", "child", ...}}

usage: uv run python pipeline/107_danbooru_design_counts.py [--cids file.json] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import config, db, http  # noqa: E402

OUT = C.OUT / "loli_v3" / "danbooru_design_counts.json"
# child / petite / aged_down were tested on the reviewer's labels (2026-11-25) and dropped: "child" leaks from group pictures (Oolong's
# posts with young Goku), AUC 0.39; petite is rare. Characters under 20 posts are skipped: their rates are too noisy to be targets.
# oppai_loli added 2026-11-26: Danbooru tags busty loli designs oppai_loli, not loli (Komaro Michinoku: 621 of 1,072 posts oppai_loli,
# 4 loli), so a loli count alone misses the whole subtype
# rating counts added 2026-11-26 (root-cause analysis): loli / shota are applied almost only to non-general posts, so the share must be
# taken over the character's non-general posts (Konata 388 of 1,278 q+e posts = 30%, but 5.8% of all posts; Nanako Kuroi 1.5%)
TAGS = [None, "loli", "shota", "flat_chest", "oppai_loli", "rating:s", "rating:q", "rating:e"]
MIN_POSTS = 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cids", default=None, help="JSON file whose keys (or list) are character ids to fetch first")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    config.HOST_LIMITS["danbooru.donmai.us"] = config.HostLimit(rate_per_sec=0.5, burst=1)
    corpus = set(C.load_json("char_ids"))
    tags = {r["character_id"]: r["source_id"] for r in db.all_rows("SELECT character_id, source_id FROM character_source WHERE source='danbooru'") if r["character_id"] in corpus}
    # 2026-11-26: 627 corpus characters have a copyright-checked tag in danbooru_assign (confirm / assign / reassign) that was never
    # applied to character_source (Tanya Degurechaff, Artoria Pendragon, Hitori Gotou): without them the model has no fan evidence
    for r in db.all_rows("SELECT character_id, new_tag FROM danbooru_assign WHERE decision IN ('confirm', 'assign', 'reassign') AND new_tag IS NOT NULL"):
        if r["character_id"] in corpus and r["character_id"] not in tags:
            tags[r["character_id"]] = r["new_tag"]
    dc = json.loads(OUT.read_text()) if OUT.exists() else {}
    first: list[int] = []
    if a.cids:
        raw = json.loads(Path(a.cids).read_text()); first = [int(c) for c in (raw if isinstance(raw, list) else raw)]
    posts = {r["character_id"]: r["post_count"] or 0 for r in db.all_rows("SELECT character_id, post_count FROM danbooru_tag WHERE status='found'")}
    # most-posted first: those are the reliable fan-consensus targets for the design model (idea B)
    by_posts = sorted((c for c in tags if posts.get(c, 0) >= MIN_POSTS), key=lambda c: -posts[c])
    order = list(dict.fromkeys([c for c in first + by_posts if c in tags]))
    todo = [c for c in order if str(c) not in dc or any(t not in dc[str(c)] for t in TAGS if t)]
    if a.limit:
        todo = todo[:a.limit]
    n_q = sum(sum(1 for t in TAGS if (t or "_total") not in (dc.get(str(c)) or {})) for c in todo)
    C.log("danbooru design counts: %d characters with a tag, %d cached, %d to fetch, %d queries (~%.1f h)", len(tags), len(dc), len(todo), n_q, n_q * 2 / 3600)
    for i, cid in enumerate(todo):
        tag = tags[cid]; rec: dict = dict(dc.get(str(cid)) or {"tag": tag})
        for t in TAGS:
            if (t or "_total") in rec and rec[t or "_total"] is not None:
                continue
            try:
                r = http.get("https://danbooru.donmai.us/counts/posts.json", source="danbooru", params={"tags": tag if t is None else f"{tag} {t}"})
                rec[t or "_total"] = int(r.json()["counts"]["posts"])
            except Exception:  # noqa: BLE001
                rec[t or "_total"] = None
        dc[str(cid)] = rec
        if i % 20 == 0 or i == len(todo) - 1:
            OUT.write_text(json.dumps(dc)); C.log("danbooru design counts: %d / %d", i + 1, len(todo))
    OUT.write_text(json.dumps(dc))
    C.log("danbooru design counts done: %d characters", len(dc))


if __name__ == "__main__":
    main()
