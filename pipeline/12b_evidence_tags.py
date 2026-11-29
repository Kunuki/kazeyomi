"""Danbooru tag evidence for the facets that the drawings state directly (expression and eye tags). No model: a tag's share of
the character's posts (character_tag.weight, >= 8% of posts) becomes evidence strength min(1, weight / 0.25) x tag factor.
Only tags that depict the trait itself are used (sleepy eyes -> sleepiness, smug/smirk -> smugness, expressionless -> low
expressiveness, ...); design tags such as hair colour are not personality evidence here. Output evidence_tags.parquet in the
image-evidence schema (character_id, facet, pole, source "danbooru_tag", strength, note, ref=tag); 11_evidence_fuse.py weighs it
with --tag-reliability.

usage: uv run python pipeline/12b_evidence_tags.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import db  # noqa: E402

TAGS = {  # tag: (facet, pole, factor)
    "bags_under_eyes": ("sleepiness", "high", 1.0), "sleepy": ("sleepiness", "high", 1.0), "half-closed_eyes": ("sleepiness", "high", 0.5),
    "drooling": ("sleepiness", "high", 0.4), "sleeping": ("sleepiness", "high", 0.4),
    "smug": ("smugness", "high", 1.0), "smirk": ("smugness", "high", 0.6),
    "expressionless": ("expressiveness", "low", 0.8), "jitome": ("expressiveness", "low", 0.5), "empty_eyes": ("expressiveness", "low", 0.4),
    "nervous": ("anxiety", "high", 0.6), "scared": ("anxiety", "high", 0.4),
    "angry": ("temper", "high", 0.5), "anger_vein": ("temper", "high", 0.6),
    "naughty_face": ("lewdness", "high", 0.8), "seductive_smile": ("flirtation", "high", 0.7),
    "evil_smile": ("cruelty", "high", 0.5), "pout": ("temper", "high", 0.3), "embarrassed": ("anxiety", "high", 0.3),
}


def main() -> None:
    cids = C.load_json("char_ids")
    rows = []
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        tq = ",".join("?" * len(TAGS))
        for r in db.all_rows(f"SELECT character_id, tag, weight FROM character_tag WHERE source='danbooru' AND character_id IN ({q}) AND tag IN ({tq})", tuple(chunk) + tuple(TAGS)):
            f, pole, k = TAGS[r["tag"]]
            s = min(1.0, float(r["weight"]) / 0.25) * k
            if s >= 0.2:
                rows.append({"character_id": r["character_id"], "facet": f, "pole": pole, "source": "danbooru_tag", "strength": round(s, 4),
                             "note": f"danbooru tag {r['tag']} on {100 * float(r['weight']):.0f}% of posts", "ref": r["tag"]})
    df = pl.DataFrame(rows) if rows else pl.DataFrame({"character_id": [], "facet": [], "pole": [], "source": [], "strength": [], "note": [], "ref": []})
    df.write_parquet(C.OUT / "evidence_tags.parquet")
    C.log("tag evidence: %d items for %d characters; per facet %s", df.height, df["character_id"].n_unique() if df.height else 0,
          dict(df.group_by("facet").len().iter_rows()) if df.height else {})


if __name__ == "__main__":
    main()
