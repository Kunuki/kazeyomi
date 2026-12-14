"""Art style pillar, step A4 (pilot): how well does each candidate embedding carry style rather than content?

No model is fitted here, so every pilot show is used (the pilot has one show per franchise: every pair of shows is a
cross-franchise pair). Embeddings are standardised per dimension over the set and compared by cosine.

Picture level (screenshots only; a query never meets a picture of its own episode):
  same_show          a frame finds frames of its own show among its 10 nearest (mAP@10). Mixes style with recurring characters.
  char_to_background a frame WITH a face is matched against frames WITHOUT people only (provider tag no_humans). Nothing a
                     character-recogniser could use is in the gallery, so a hit means shared rendering (palette, line,
                     background painting). This is the main "style, not content" number.
  background         frames without people against frames without people.
Show level (mean of a show's screenshot vectors):
  studio / designer / art_director   the 10 nearest shows share the studio / character designer / art director (mAP@10,
                     over shows that have at least one partner; chance level is printed next to it)
  year               Spearman correlation between style distance and the gap in years, and the median gap of the nearest show
  art_to_screens     a show's official-art mean finds its own screenshot mean (recall@1 / @5 among the shows with art), each
                     view centred on its own mean first, because illustrations and frames differ as media.

Output: data/experiments/art_style/pilot_eval.md and pilot_eval.json
usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/evaluate.py [--set pilot]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import embed as EM  # noqa: E402
import meta_common as M  # noqa: E402

OUT = EM.OUT
K = 10
VARIANTS = {  # name -> (model, slice of parts)
    "M1 wd tagger": ("wd", None),
    "M3 dinov2 cls": ("dinov2", (0, 1)),
    "M3 dinov2 patch mean+std": ("dinov2", (1, 3)),
    "M3 dinov2 patch std": ("dinov2", (2, 3)),
    "M3 siglip2 pooled": ("siglip2", (0, 1)),
    "M3 siglip2 patch mean+std": ("siglip2", (1, 3)),
    "M3 siglip2 patch std": ("siglip2", (2, 3)),
}


def unit(X: np.ndarray) -> np.ndarray:
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def map_at_k(S: np.ndarray, relevant: np.ndarray, k: int = K) -> tuple[float, int]:
    """Mean average precision at k over the queries with at least one relevant gallery item. S: scores (queries x gallery) with
    forbidden pairs already at -inf; relevant: bool (queries x gallery)."""
    top = np.argsort(-S, axis=1)[:, :k]
    hit = np.take_along_axis(relevant, top, axis=1)
    has = relevant.any(1)
    prec = np.cumsum(hit, 1) / np.arange(1, hit.shape[1] + 1)
    denom = np.minimum(relevant.sum(1), k).clip(min=1)
    ap = (prec * hit).sum(1) / denom
    return float(ap[has].mean()) if has.any() else float("nan"), int(has.sum())


def picture_task(X: np.ndarray, show: np.ndarray, episode: np.ndarray, q: np.ndarray, g: np.ndarray, block: int = 2000) -> tuple[float, int]:
    qi, gi = np.flatnonzero(q), np.flatnonzero(g)
    aps, n = [], 0
    for s in range(0, len(qi), block):
        b = qi[s:s + block]
        S = X[b] @ X[gi].T
        S[episode[b][:, None] == episode[gi][None, :]] = -np.inf  # never the same episode (also removes the picture itself)
        rel = (show[b][:, None] == show[gi][None, :]) & np.isfinite(S)
        v, k = map_at_k(S, rel)
        if k:
            aps.append(v * k)
            n += k
    return (sum(aps) / n if n else float("nan")), n


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)).astype(np.float64), np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def show_labels(anime_ids: list[int]) -> dict[str, dict[int, set]]:
    """label kind -> anime_id -> set of names, from the groundwork tables (MAL staff first, AniList staff added)."""
    out: dict[str, dict[int, set]] = {"studio": defaultdict(set), "designer": defaultdict(set), "art_director": defaultdict(set)}
    if not M.META_DB.exists():
        return out
    meta = sqlite3.connect(f"file:{M.META_DB}?mode=ro", uri=True)
    ids = set(anime_ids)
    tables = {r[0] for r in meta.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for aid, key, value in meta.execute("SELECT anime_id, key, value FROM anime_fact WHERE key IN ('studio','studio_main')"):
        if aid in ids:
            out["studio"][aid].add(value.lower())
    roles = {"Character Design": "designer", "Art Director": "art_director"}
    for table in ("anime_staff", "anime_staff_anilist"):
        if table not in tables:
            continue
        for aid, name, role in meta.execute(f"SELECT anime_id, name, role FROM {table}"):
            kind = roles.get((role or "").split(" (")[0].strip())
            if kind and aid in ids and name:
                out[kind][aid].add(" ".join(sorted(name.replace(",", " ").lower().split())))  # 'Araki, Tetsurou' = 'Tetsurou Araki'
    return out


def shot_types() -> dict[str, tuple[bool, bool]]:
    """pic_id -> (no people in the frame, at least one face), from the screenshot provider's tags and face count."""
    main = M.main_ro()
    return {f"s{i}": ("no_humans" in (tags or ""), (faces or 0) >= 1)
            for i, tags, faces in main.execute("SELECT id, tags_json, face_count FROM fancaps_image WHERE reason IN ('sample','both')")}


def metrics(ids: list[str], X: np.ndarray, pics: pl.DataFrame, shot: dict, splits: tuple[str, ...] | None = None) -> dict:
    """Every pilot measure for one embedding (rows of X follow ids). `splits` restricts queries and gallery to those splits."""
    if splits:
        pics = pics.filter(pl.col("split").is_in(list(splits)))
    df = pl.DataFrame({"pic_id": ids, "row": np.arange(len(ids))}).join(pics, on="pic_id")
    X = unit(X[df["row"].to_numpy()])
    show, view = df["anime_id"].to_numpy(), df["view"].to_numpy()
    episode = df["episode_id"].fill_null(-1).to_numpy()
    is_shot = view == "screenshot"
    bg = np.array([shot.get(p, (False, False))[0] for p in df["pic_id"]])
    face = np.array([shot.get(p, (False, False))[1] for p in df["pic_id"]])
    r: dict = {"pictures": int(len(df)), "dim": int(X.shape[1])}
    r["same_show"], _ = picture_task(X, show, episode, is_shot, is_shot)
    r["char_to_background"], r["n_char_queries"] = picture_task(X, show, episode, is_shot & face & ~bg, is_shot & bg)
    r["background"], r["n_background"] = picture_task(X, show, episode, is_shot & bg, is_shot & bg)

    shows = np.unique(show[is_shot])
    r["shows"] = int(len(shows))
    Ms = unit(np.stack([X[is_shot & (show == s)].mean(0) for s in shows]))
    S = Ms @ Ms.T
    np.fill_diagonal(S, -np.inf)
    for kind, lab in show_labels(shows.tolist()).items():
        L = [lab.get(int(s), set()) for s in shows]
        rel = np.array([[bool(a & b) and i != j for j, b in enumerate(L)] for i, a in enumerate(L)])
        v, n = map_at_k(S, rel)
        r[kind], r[f"n_{kind}"] = v, n
        r[f"{kind}_chance"] = float(rel[rel.any(1)].mean()) if rel.any() else float("nan")
    year_of = dict(df.select("anime_id", "year").unique().iter_rows())
    year = np.array([year_of[int(s)] for s in shows], dtype=np.float64)
    iu = np.triu_indices(len(shows), 1)
    r["year_spearman"] = spearman(-S[iu], np.abs(year[:, None] - year[None, :])[iu])
    r["nearest_year_gap"] = float(np.median(np.abs(year - year[np.argmax(S, 1)])))

    art = view == "official_art"
    with_art = [s for s in shows if (art & (show == s)).sum() >= 5]
    if len(with_art) >= 10:
        A = np.stack([X[art & (show == s)].mean(0) for s in with_art])
        B = np.stack([X[is_shot & (show == s)].mean(0) for s in with_art])
        rank = np.argsort(-(unit(A) @ unit(B).T), axis=1)
        pos = np.array([int(np.flatnonzero(rank[i] == i)[0]) for i in range(len(with_art))])
        r["art_to_screens_r1"], r["art_to_screens_r5"], r["n_art_shows"] = float((pos == 0).mean()), float((pos < 5).mean()), len(with_art)
    return r


def variant_matrix(variant: str, name: str) -> tuple[list[str], np.ndarray]:
    model, part = VARIANTS[variant]
    ids, X = EM.load_store(model, name)
    if part and len(ids):
        d = X.shape[1] // len(EM.PARTS[model])
        X = X[:, part[0] * d:part[1] * d]
    return ids, X


def evaluate(name: str, splits: tuple[str, ...] | None = None) -> dict:
    pics = pl.read_parquet(OUT / f"{name}_pictures.parquet")
    shot = shot_types()
    results = {}
    for variant in VARIANTS:
        ids, X = variant_matrix(variant, name)
        if len(ids):
            results[variant] = metrics(ids, X, pics, shot, splits)
    return results


def table(results: dict) -> str:
    cols = [("same_show", "same show"), ("char_to_background", "character → background"), ("background", "background"), ("studio", "studio"),
            ("designer", "designer"), ("art_director", "art director"), ("year_spearman", "year ρ"), ("nearest_year_gap", "nearest gap (y)"),
            ("art_to_screens_r5", "art → screens R@5")]
    lines = ["| model | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.3f}" if c in r and r[c] == r[c] else "–" for c, _ in cols) + " |")
    any_r = next(iter(results.values()), {})
    notes = [f"chance: studio {any_r.get('studio_chance', float('nan')):.3f}, designer {any_r.get('designer_chance', float('nan')):.3f}, "
             f"art director {any_r.get('art_director_chance', float('nan')):.3f}",
             f"queries: {any_r.get('n_char_queries')} character frames, {any_r.get('n_background')} background frames; shows with a partner: "
             f"studio {any_r.get('n_studio')}, designer {any_r.get('n_designer')}, art director {any_r.get('n_art_director')}; "
             f"shows with official art {any_r.get('n_art_shows')}"]
    return "\n".join(lines + [""] + notes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="pilot")
    a = ap.parse_args()
    res = evaluate(a.set)
    (OUT / f"{a.set}_eval.json").write_text(json.dumps(res, indent=1))
    md = table(res)
    (OUT / f"{a.set}_eval.md").write_text(md + "\n")
    print(md)
