"""Art style pillar, step A3 (pilot): cluster shows by their M4 style vector and make one contact sheet per cluster.

Show vector = mean of the show's screenshot style vectors (unit length). Clusters: spherical k-means (k-means on unit vectors),
k chosen by the user after looking; default 12. Stability = share of show pairs that stay together or apart when the clustering
is repeated on bootstrap samples of the shows (1.0 = identical every time).

Per cluster the sheet shows the shows nearest the centre, each with frames spread over its episodes; the summary lists the
year range, the provider tags that are over-represented in the cluster's frames, and the member shows.

Note: the pilot's training shows were used to fit M4, so their clusters look tighter than held-out shows will.

Output: data/experiments/art_style/m4/clusters/{cluster_NN.jpg, clusters.md, clusters.json}
usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/clusters.py [--k 12]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

import embed as EM  # noqa: E402
import meta_common as M  # noqa: E402

SRC = EM.OUT / "m4"
OUT = SRC / "clusters"
SEED = 20261209
CELL = (256, 144)


def unit_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def kmeans(X: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


def stability(X: np.ndarray, k: int, labels: np.ndarray, rounds: int = 20, seed: int = SEED) -> float:
    rng = np.random.default_rng(seed)
    agree = []
    for r in range(rounds):
        ix = np.unique(rng.integers(0, len(X), len(X)))
        lab = kmeans(X[ix], k, seed + r + 1)
        a = labels[ix][:, None] == labels[ix][None, :]
        b = lab[:, None] == lab[None, :]
        iu = np.triu_indices(len(ix), 1)
        agree.append(float((a[iu] == b[iu]).mean()))
    return float(np.mean(agree))


def main(k: int, name: str = "pilot") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pics = pl.read_parquet(EM.OUT / f"{name}_pictures.parquet").unique("pic_id", keep="first", maintain_order=True)
    ids = pl.read_parquet(SRC / f"{name}_ids.parquet")["pic_id"].to_list()
    Y = unit_rows(np.load(SRC / f"{name}_emb.npy").astype(np.float32))
    df = pl.DataFrame({"pic_id": ids, "row": np.arange(len(ids))}).join(pics, on="pic_id").filter(pl.col("view") == "screenshot")
    main_db = M.main_ro()
    title = {r["anime_id"]: (r["title_english"] or r["title"]) for r in main_db.execute("SELECT anime_id, title, title_english FROM anime")}
    tags = {f"s{i}": json.loads(t or "[]") for i, t in main_db.execute("SELECT id, tags_json FROM fancaps_image WHERE reason IN ('sample','both')")}

    shows = sorted(df["anime_id"].unique().to_list())
    rows_of = {s: df.filter(pl.col("anime_id") == s) for s in shows}
    S = unit_rows(np.stack([Y[rows_of[s]["row"].to_numpy()].mean(0) for s in shows]))
    labels = kmeans(S, k)
    stab = stability(S, k, labels)
    all_tags = Counter(t for s in shows for p in rows_of[s]["pic_id"] for t in tags.get(p, []))
    n_all = sum(len(rows_of[s]) for s in shows)
    summary, lines = [], [f"# Pilot style clusters (M4, k = {k})", "", f"{len(shows)} shows; pair stability over 20 bootstrap repeats: {stab:.2f}", ""]
    order = sorted(range(k), key=lambda c: np.median([rows_of[shows[i]]["year"][0] for i in np.flatnonzero(labels == c)]))
    for rank, c in enumerate(order, 1):
        members = np.flatnonzero(labels == c)
        centre = unit_rows(S[members].mean(0, keepdims=True))[0]
        members = members[np.argsort(-(S[members] @ centre))]
        years = [rows_of[shows[i]]["year"][0] for i in members]
        splits = Counter(rows_of[shows[i]]["split"][0] for i in members)
        ct = Counter(t for i in members for p in rows_of[shows[i]]["pic_id"] for t in tags.get(p, []))
        n_c = sum(len(rows_of[shows[i]]) for i in members)
        lift = sorted(((ct[t] / n_c) / (all_tags[t] / n_all), t) for t in ct if ct[t] >= 0.05 * n_c)[::-1][:8]
        names = [title.get(shows[i], str(shows[i])) for i in members]
        summary.append({"cluster": rank, "shows": len(members), "year_min": int(min(years)), "year_median": float(np.median(years)), "year_max": int(max(years)),
                        "splits": dict(splits), "tags": [(t, round(v, 2)) for v, t in lift], "members": [(int(shows[i]), n) for i, n in zip(members, names)]})
        lines += [f"## Cluster {rank}: {len(members)} shows, {min(years)}–{max(years)} (median {np.median(years):.0f})",
                  f"- held-out shows in it: {splits.get('test', 0) + splits.get('validation', 0)} of {len(members)}",
                  "- over-represented tags: " + ", ".join(f"{t} ×{v:.1f}" for v, t in lift),
                  "- shows (nearest the centre first): " + "; ".join(names), f"- sheet: `cluster_{rank:02d}.jpg`", ""]
        sheet_rows = members[:8]
        sheet = Image.new("RGB", (CELL[0] * 5, (CELL[1] + 18) * len(sheet_rows)), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for r, i in enumerate(sheet_rows):
            g = rows_of[shows[i]]
            step = max(1, len(g) // 5)
            y0 = r * (CELL[1] + 18)
            draw.text((4, y0 + 2), f"{names[r][:70]} ({years[r]})", fill=(230, 230, 230))
            for col, lp in enumerate(g["local_path"].to_list()[step // 2::step][:5]):
                try:
                    im = Image.open(M.ROOT / lp).convert("RGB").resize(CELL)
                    sheet.paste(im, (col * CELL[0], y0 + 18))
                except OSError:
                    pass
        sheet.save(OUT / f"cluster_{rank:02d}.jpg", quality=85)
    (OUT / "clusters.json").write_text(json.dumps({"k": k, "stability": stab, "clusters": summary}, indent=1, ensure_ascii=False))
    (OUT / "clusters.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4]))
    for s in summary:
        print(f"cluster {s['cluster']:2d}: {s['shows']:3d} shows, {s['year_min']}-{s['year_max']} (median {s['year_median']:.0f}); " + ", ".join(t for t, _ in s["tags"][:5]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    main(ap.parse_args().k)
