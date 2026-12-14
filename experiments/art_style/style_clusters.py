"""Art style pillar, round four: style groups from the learned distance (designer_metric.py).

One show per franchise (the entry with the most faces), so a group is never just a series and its sequels.
Distance between two shows: 1 - cosine of their show vectors.

Groups are NOT a partition into a fixed number of clusters. Style has a long tail: many shows have no close relative among the
shows at hand, and forcing them into the nearest of k clusters is what made earlier clusters look mixed. Here:
  - complete-linkage agglomerative clustering: a group only forms when EVERY pair of its shows is close, so a group cannot
    grow by chaining through in-between shows;
  - the tree is cut at the median merge height; a group needs at least MIN_SIZE shows; the others stay "without a close group".
Chosen by how often two shows of one original creator (different franchises) land in the same group: of the same-creator pairs
that could be told, complete linkage puts 37% of its within-group pairs right, average linkage at a similar size 12-17%,
one k-means-like partition about 1% (chance).
Per group: shows nearest the centre first, tightness (mean similarity inside the group), the years, and every staff member
(character design, chief animation direction, original creator) credited on two or more of its shows.

The same is built for the untrained vectors, as the reference.

Output: data/experiments/art_style/style_clusters/{variants.json, reps.parquet, <key>_shows.npy}
usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/style_clusters.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

import designer_metric as DM  # noqa: E402
import embed as EM  # noqa: E402
import meta_common as M  # noqa: E402

OUT = EM.OUT / "style_clusters"
MIN_SIZE = 3
CUT = 0.5  # the tree is cut at the median merge height
ROLES = ("Character Design", "Chief Animation Director", "Original Creator")
SOURCES = [("untrained", "Whitened grey faces", "show_vectors_untrained.npy",
            "Grey face vectors (DINOv2 + SigLIP 2), decorrelated and scaled so that no direction dominates (PCA whitening, fitted on training franchises). Nothing else is trained."),
           ("designer", "Trained on shared staff", "show_vectors.npy",
            "The same vectors through a projection trained on pairs of shows of different franchises that share a character designer, chief animation director or original creator.")]


def groups(S: np.ndarray) -> tuple[np.ndarray, float]:
    """Labels (-1 = without a close group) and the threshold used."""
    D = np.clip(1 - S @ S.T, 0, 2)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), "complete")
    t = float(np.quantile(Z[:, 2], CUT))
    lab = fcluster(Z, t, "distance")
    size = np.bincount(lab)
    return np.where(size[lab] >= MIN_SIZE, lab, -1), t


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shows = pl.read_parquet(DM.OUT / "shows.parquet")
    rep = shows.sort("faces", descending=True).unique("franchise", keep="first", maintain_order=True).sort("anime_id")
    ix = {s: i for i, s in enumerate(shows["anime_id"])}
    rows = np.array([ix[s] for s in rep["anime_id"]])
    ids = rep["anime_id"].to_list()
    main_db = M.main_ro()
    info = {r["anime_id"]: r for r in main_db.execute("SELECT anime_id, title, title_english, year, popularity FROM anime")}
    year = np.array([info[s]["year"] or 0 for s in ids], dtype=np.float32)
    meta = sqlite3.connect(f"file:{M.META_DB}?mode=ro", uri=True)
    credits: dict[int, set] = {}
    keep = set(ids)
    for a, name, role in meta.execute("SELECT anime_id, name, role FROM anime_staff_anilist"):
        if a in keep and role in ROLES:
            credits.setdefault(a, set()).add((name, role))
    rep.write_parquet(OUT / "reps.parquet")

    all_ids = shows["anime_id"].to_list()
    fr_of = dict(zip(all_ids, shows["franchise"]))
    fr = shows["franchise"].to_numpy()
    test = np.flatnonzero(shows["split"].to_numpy() == "test")
    same = fr[:, None] == fr[None, :]
    np.fill_diagonal(same, False)
    relations = {"creator": DM.relation(all_ids, DM.people_of(all_ids, ("Original Creator",)), fr_of, False),
                 "designer": DM.relation(all_ids, DM.people_of(all_ids, ("Character Design",)), fr_of, False)}
    table = []
    for key, name, file, _ in SOURCES:
        S = np.load(DM.OUT / file)
        row = {"key": key, "model": name}
        for rname, R in relations.items():
            r = DM.retrieval(S, R, fr, test)
            row[rname], row[f"{rname}_n"], row[f"{rname}_chance"] = r["hit10"], r["queries"], r["chance"]
        hits = []
        for i in test:  # another entry of the same franchise among the ten nearest of all shows
            if same[i].any():
                sim = S[i] @ S.T
                sim[i] = -np.inf
                hits.append(bool(same[i][np.argsort(-sim)[:10]].any()))
        row["sequel"], row["sequel_n"] = float(np.mean(hits)), len(hits)
        table.append(row)
        M.log("%-10s test shows: same original creator in the ten nearest %.2f (%d shows), same character designer %.2f (%d), another entry of the franchise %.2f (%d)",
              key, row["creator"], row["creator_n"], row["designer"], row["designer_n"], row["sequel"], row["sequel_n"])

    variants = []
    for key, name, file, desc in SOURCES:
        S = DM.unit(np.load(DM.OUT / file)[rows])
        np.save(OUT / f"{key}_shows.npy", S.astype(np.float32))
        lab, t = groups(S)
        found = []
        for c in sorted(set(lab.tolist()) - {-1}):
            members = np.flatnonzero(lab == c)
            centre = DM.unit(S[members].mean(0, keepdims=True))[0]
            members = members[np.argsort(-(S[members] @ centre))]
            sim = S[members] @ S[members].T
            tight = float(sim[np.triu_indices(len(members), 1)].mean())
            people = Counter(p for i in members for p in credits.get(ids[i], ()))
            shared = [(n, r, k) for (n, r), k in people.most_common() if k >= 2][:6]
            y = year[members][year[members] > 0]
            found.append({"tight": tight, "year_min": int(y.min()), "year_median": float(np.median(y)), "year_max": int(y.max()),
                          "people": shared, "tags": [], "look": [], "members": [int(ids[i]) for i in members]})
        found.sort(key=lambda g: -g["tight"])
        for rank, g in enumerate(found, 1):
            g["cluster"] = rank
        in_groups = int((lab >= 0).sum())
        with_people = sum(1 for g in found if g["people"])
        variants.append({"key": key, "name": name, "desc": desc, "clusters": found,
                         "scores": {"groups": len(found), "shows_in_groups": in_groups, "shows": len(ids), "threshold": t, "groups_with_shared_staff": with_people,
                                    "median_size": float(np.median([len(g["members"]) for g in found])) if found else 0.0,
                                    "mean_tight": float(np.mean([g["tight"] for g in found])) if found else 0.0}})
        M.log("%-10s %d groups hold %d of %d shows (threshold %.3f); median size %d; groups with staff shared by two or more shows: %d", key, len(found),
              in_groups, len(ids), t, int(np.median([len(g["members"]) for g in found])), with_people)
    (OUT / "variants.json").write_text(json.dumps({
        "variants": variants, "eval": json.loads((DM.OUT / "eval.json").read_text()), "table": table,
        "titles": {str(s): (info[s]["title_english"] or info[s]["title"]) for s in ids}, "years": {str(s): info[s]["year"] for s in ids},
        "popularity": {str(s): info[s]["popularity"] or 0 for s in ids}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
