"""Loli / shota model v3, step 1: the validation split, fixed before anything is fitted (reviewer, 2026-11-25: "make sure to leave
some things out for proper validation").

Unit = franchise, so the same art style, cast sheet and artist never sit on both sides: anime are joined by their AniList relations
(SEQUEL, PREQUEL, PARENT, SIDE_STORY, ALTERNATIVE, SPIN_OFF, SUMMARY, FULL_STORY, COMPILATION; the same cached queries as
80_dates.py, plus relationType CHARACTER left out so cameo crossovers do not merge franchises), and also when their base titles agree
(season / part suffixes removed, 93_community_check.base_title). A character's franchise is the component of its most popular anime.
Connected components of the character-anime graph are not usable: crossovers glue 40% of the corpus into one component.
Held out: (a) every franchise of the reviewer's focus shows (their review set, already excluded from v2's portrait training) and
(b) 20% of the other franchises, chosen by a hash of the franchise key (deterministic, independent of any result).
v3 never trains, calibrates or tunes a threshold on held-out characters; 105_v3_eval.py reports on them only.
Output: data/scratch/dere/loli_v3/split.json {"franchise": {cid: key}, "holdout": [cid], "holdout_copyrights": [danbooru tag],
"focus": [cid], "train": [cid]}

usage: uv run python pipeline/100_v3_split.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

_spec = importlib.util.spec_from_file_location("cc93", Path(__file__).resolve().parent / "93_community_check.py")
cc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cc)  # type: ignore[union-attr]

V3 = C.OUT / "loli_v3"
HOLDOUT_SHARE = 0.20


def held(key: str) -> bool:
    return int(hashlib.sha256(("loli_v3:" + key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < HOLDOUT_SHARE


FRANCHISE_EDGES = {"SEQUEL", "PREQUEL", "PARENT", "SIDE_STORY", "ALTERNATIVE", "SPIN_OFF", "SUMMARY", "FULL_STORY", "COMPILATION"}


def franchises(cids: list[int]) -> dict[int, str]:
    from kazeyomi import db
    from kazeyomi.sources import anilist
    anime: dict[int, tuple] = {}
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT DISTINCT a.anime_id, a.anilist_id, a.year FROM character_anime ca JOIN anime a USING(anime_id) WHERE ca.character_id IN ({q})", tuple(chunk)):
            anime[r["anime_id"]] = (r["anilist_id"], r["year"])
    par: dict = {}

    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x

    def union(a_, b_):
        par[find(a_)] = find(b_)

    by_al = {al: aid for aid, (al, _) in anime.items() if al}
    todo = [(aid, al) for aid, (al, _) in anime.items() if al]
    FIELDS = "id seasonYear startDate { year } format source relations { edges { relationType node { id type format startDate { year } } } }"  # = 80_dates.py
    n_edges = 0
    for i in range(0, len(todo), 25):  # same batches as 80_dates.py, so the requests come from the cache
        chunk = todo[i:i + 25]
        query = "query { " + " ".join(f"m{aid}: Media(id: {al}, type: ANIME) {{ {FIELDS} }}" for aid, al in chunk) + " }"
        try:
            data = anilist._gql(query)
        except Exception:  # noqa: BLE001
            data = {}
        for aid, _ in chunk:
            for e in (((data.get(f"m{aid}") or {}).get("relations") or {}).get("edges") or []):
                node = e.get("node") or {}
                if e.get("relationType") in FRANCHISE_EDGES and node.get("type") == "ANIME" and node.get("id") in by_al:
                    union(("a", aid), ("a", by_al[node["id"]])); n_edges += 1
    titles = {r["anime_id"]: (r["title_english"] or r["title"] or "") for r in db.all_rows("SELECT anime_id, title, title_english FROM anime")}
    for aid in anime:
        bt = cc.base_title(titles.get(aid, "")).lower().strip()
        if bt:
            union(("a", aid), ("t", bt))
    main = {}
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT ca.character_id, ca.anime_id FROM character_anime ca JOIN anime a USING(anime_id) WHERE ca.character_id IN ({q}) "
                             f"ORDER BY ca.character_id, COALESCE(a.popularity, 0) DESC", tuple(chunk)):
            main.setdefault(r["character_id"], r["anime_id"])
    # name a component by its most popular member's base title
    pop = {r["anime_id"]: r["popularity"] or 0 for r in db.all_rows("SELECT anime_id, popularity FROM anime")}
    comp_name: dict = {}
    for aid in sorted(anime, key=lambda a_: -pop.get(a_, 0)):
        comp_name.setdefault(find(("a", aid)), cc.base_title(titles.get(aid, "")).lower().strip() or f"anime {aid}")
    C.log("franchises: %d AniList franchise edges inside the corpus", n_edges)
    global ANIME_FRANCHISE
    ANIME_FRANCHISE = {aid: comp_name[find(("a", aid))] for aid in anime}
    return {c: (comp_name[find(("a", main[c]))] if c in main else f"?{c}") for c in cids}


ANIME_FRANCHISE: dict[int, str] = {}


def main() -> None:
    V3.mkdir(parents=True, exist_ok=True)
    cids = C.load_json("char_ids")
    fr = franchises(cids)
    focus = set(C.focus_characters(include_contrast=True))
    focus_keys = {fr[c] for c in focus if c in fr}
    hold = [c for c in cids if fr[c] in focus_keys or held(fr[c])]
    hs = set(hold)
    # Danbooru copyright tags of every anime in a held-out franchise: training posts of characters outside the corpus (62's fetched
    # posts, loli_v3/fetched_copyright.json) are dropped when they carry one of them
    from kazeyomi import db
    hold_fr = {fr[c] for c in hold}
    cp_tags = set()
    for r in db.all_rows("SELECT anime_id, copyrights FROM danbooru_copyright WHERE copyrights IS NOT NULL"):
        if ANIME_FRANCHISE.get(r["anime_id"]) in hold_fr:
            cp_tags.update(json.loads(r["copyrights"]) or [])
    out = {"franchise": {str(c): fr[c] for c in cids}, "holdout": hold, "holdout_copyrights": sorted(cp_tags), "focus": [c for c in cids if c in focus],
           "train": [c for c in cids if c not in hs], "share": HOLDOUT_SHARE, "focus_franchises": sorted(focus_keys)}
    (V3 / "split.json").write_text(json.dumps(out, ensure_ascii=False))
    n_fr = len(set(fr.values())); n_hfr = len({fr[c] for c in hold})
    C.log("split: %d characters in %d franchises; held out %d characters (%d franchises, %d focus-show franchises), train %d",
          len(cids), n_fr, len(hold), n_hfr, len(focus_keys), len(out["train"]))


if __name__ == "__main__":
    main()
