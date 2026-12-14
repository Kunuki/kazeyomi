"""Art style pillar: the pair game's deck (served by app.py at /game).

The reviewer sees two shows (their faces) and answers: same art style, slightly different, very different. The deck is drawn
so the answers say the most about the distance function:
  nearest    the other show is among the first show's 3 nearest            35 %   is the top of the ranking right?
  near       ranks 4 to 20                                                 25 %   where does "same style" stop?
  middle     ranks 21 to 200                                               15 %
  far        a random show beyond rank 200                                 15 %   calibration: these should be "very different"
  group      two shows of one style group (style_clusters.py)              10 %   are the groups right?
Ranks use the current best distance (whitened grey faces, one show per franchise).

Two pools, never mixed in a pair, half of the deck each:
  train      both shows from training franchises: answers that COULD be used to tune the distance, if the reviewer allows it
  held-out   both shows from validation / test franchises: answers that only ever score a distance
First shows are drawn with more weight on popular shows (square root of the member count), each at most twice per pool.
The page never learns a pair's kind, rank or pool; those stay in game_key.json on the server.

Output: data/experiments/art_style/review/{game.json, game_key.json}
usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/game_data.py [--pairs 800]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import embed as EM  # noqa: E402
import meta_common as M  # noqa: E402
import review_data as RD  # noqa: E402

SEED = 20261211
KINDS = [("nearest", 0.35, (1, 3)), ("near", 0.25, (4, 20)), ("middle", 0.15, (21, 200)), ("far", 0.15, (201, None)), ("group", 0.10, None)]
FACES = 15
VECTORS = "untrained"


def build(n_pairs: int) -> None:
    style = EM.OUT / "style_clusters"
    V = json.loads((style / "variants.json").read_text())
    reps = pl.read_parquet(style / "reps.parquet")
    ids = reps["anime_id"].to_list()
    split = reps["split"].to_numpy()
    S = np.load(style / f"{VECTORS}_shows.npy")
    pop = np.array([V["popularity"][str(s)] for s in ids], dtype=np.float64)
    group_of = {}
    for c in next(v for v in V["variants"] if v["key"] == VECTORS)["clusters"]:
        for m in c["members"]:
            group_of[m] = c["cluster"]
    rng = np.random.default_rng(SEED)
    pairs, seen = [], set()
    for pool, mask in (("train", split == "train"), ("held-out", split != "train")):
        members = np.flatnonzero(mask)
        sim = S[members] @ S[members].T
        np.fill_diagonal(sim, -np.inf)
        order = np.argsort(-sim, axis=1)
        weight = np.sqrt(pop[members] + 1)
        used = np.zeros(len(members), int)
        for kind, share, band in KINDS:
            want, tries = round(n_pairs / 2 * share), 0
            while want and tries < 20000:
                tries += 1
                w = weight * (used < 2)
                a = rng.choice(len(members), p=w / w.sum())
                if kind == "group":
                    g = group_of.get(ids[members[a]])
                    mates = [j for j in range(len(members)) if j != a and g is not None and group_of.get(ids[members[j]]) == g]
                    if not mates:
                        continue
                    b = int(rng.choice(mates))
                else:
                    lo, hi = band
                    b = int(order[a][rng.integers(lo - 1, hi if hi else len(members) - 1)])
                key = tuple(sorted((int(members[a]), int(members[b]))))
                if key in seen:
                    continue
                seen.add(key)
                used[a] += 1
                rank = int(np.flatnonzero(order[a] == b)[0]) + 1
                x, y = (members[a], members[b]) if rng.random() < 0.5 else (members[b], members[a])
                pairs.append({"a": int(ids[x]), "b": int(ids[y]), "pool": pool, "kind": kind, "rank": rank, "sim": float(sim[a, b]),
                              "same_group": group_of.get(ids[members[a]]) is not None and group_of.get(ids[members[a]]) == group_of.get(ids[members[b]])})
                want -= 1
    rng.shuffle(pairs)
    for k, p in enumerate(pairs):
        p["id"] = k

    needed = sorted({s for p in pairs for s in (p["a"], p["b"])})
    faces = RD.pick_faces(pl.read_parquet(EM.OUT / "designer_metric" / "faces.parquet"), needed, FACES)
    meta = sqlite3.connect(f"file:{M.META_DB}?mode=ro", uri=True)
    studio = dict(meta.execute("SELECT anime_id, min(value) FROM anime_fact WHERE key = 'studio_main' GROUP BY anime_id"))
    game = {"pairs": [{"id": p["id"], "a": p["a"], "b": p["b"]} for p in pairs],
            "shows": {str(s): {"title": V["titles"][str(s)], "year": V["years"][str(s)], "studio": studio.get(s), "faces": faces[s]} for s in needed}}
    (RD.OUT / "game.json").write_text(json.dumps(game, ensure_ascii=False))
    (RD.OUT / "game_key.json").write_text(json.dumps({str(p["id"]): {k: p[k] for k in ("pool", "kind", "rank", "sim", "same_group")} for p in pairs}))
    count = {}
    for p in pairs:
        count[(p["pool"], p["kind"])] = count.get((p["pool"], p["kind"]), 0) + 1
    M.log("pair game: %d pairs over %d shows; %s", len(pairs), len(needed), {f"{a} {b}": n for (a, b), n in sorted(count.items())})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=800)
    build(ap.parse_args().pairs)
