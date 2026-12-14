"""Art style pillar, round three: a show's style = how its characters are drawn.

Round two still grouped shows by colour. Here the style vector is built from the characters' faces only (faces.py), in grey,
so palette, hair colour, backgrounds and subject matter cannot decide the cluster. A show still gets ONE vector and ONE cluster.

Per face crop (grey, 224 px): the DINOv2 and SigLIP 2 vectors (embed.py --set faces_grey), and measured drawing properties.
Per show: faces of women and of men are averaged apart and then together, so a show's cast mix does not pass for a style
(the sex of a face is read by a probe trained on frames the tagger calls 1girl / 1boy with one face).

Candidates (key: the show vector)
  round2      reference: last round's best (SigLIP 2 on colour close-up frames + measured look of whole frames).
  colour      SigLIP 2 on the colour face crops: faces only, but colour still in.
  grey        DINOv2 + SigLIP 2 on the grey face crops. Nothing trained.
  trained     a linear projection of the grey vectors, trained on the training shows to pull together faces from different
              episodes of one show and push apart faces of other shows: it has to find what separates one show's drawing
              from another's without colour.
  drawing     no neural features: measured properties of how a face is drawn (eye height and width relative to the face,
              how many heads tall, line density, dark line share, number of grey tones, flat and softly shaded area, contrast).
  trained+drawing   both, each scaled to unit length and joined.

Scores (show level; higher is better unless noted)
  designer   held-out show -> shows sharing a character designer or chief animation director (mAP@10)
  staff      the same with art and colour directors added (the round-two measure)
  face       a face of a held-out show -> faces from other episodes of the same show (mAP@10); trained / grey / colour only
  colour (lower)   rank correlation of show similarity with palette similarity (whole-frame colour measurements)
  cast (lower)     rank correlation of show similarity with closeness in the share of female faces
  era        rank correlation of show similarity with closeness in year
  stability  share of show pairs that stay together / apart when the clustering is repeated on resampled shows

Output: data/experiments/art_style/character_style/{variants.json, <key>_shows.npy, faces_scored.parquet, weights.npz}
usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/character_style.py [--k 12]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage, stats  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

import clusters as CL  # noqa: E402
import embed as EM  # noqa: E402
import evaluate as EV  # noqa: E402
import meta_common as M  # noqa: E402
import project as PR  # noqa: E402
import show_style as SS  # noqa: E402

OUT = EM.OUT / "character_style"
FACES = EM.OUT / "faces"
SEED = 20261211
MIN_GROUP = 3
DRAW = ["line density", "dark line share", "grey tones", "flat area", "soft shading", "contrast"]
TRAITS = ["eye height", "eye width", "heads tall"] + DRAW + ["eye height spread"]
DESIGNER_ROLES = ("Character Design", "Chief Animation Director")
STAFF_ROLES = DESIGNER_ROLES + ("Art Director", "Color Design")


unit = SS.unit


# ----------------------------------------------------------------------------- per-face inputs


def store(model: str, name: str, ids: list[str], parts: tuple[int, int]) -> np.ndarray:
    sid, X = EM.load_store(model, name)
    pos = {p: i for i, p in enumerate(sid)}
    d = X.shape[1] // len(EM.PARTS[model])
    return X[[pos[p] for p in ids]][:, parts[0] * d:parts[1] * d].astype(np.float32)


def drawing_of(path: Path) -> np.ndarray:
    try:
        g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)[32:192, 32:192] / 255  # the face itself, not the surroundings
    except OSError:
        return np.full(len(DRAW), np.nan, np.float32)
    mag = np.hypot(ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0)) / 4
    smooth = ndimage.median_filter(g, 3)
    tones = np.bincount((smooth * 31.999).astype(np.int32).ravel(), minlength=32) / smooth.size
    return np.array([(mag > 0.15).mean(), (g < ndimage.uniform_filter(g, 7) - 0.12).mean(), (tones > 0.02).sum(), (mag < 0.02).mean(),
                     ((mag >= 0.02) & (mag < 0.08)).mean(), g.std()], dtype=np.float32)


def drawing_features(faces: pl.DataFrame) -> np.ndarray:
    cache = OUT / "drawing.npy"
    if cache.exists() and len(np.load(cache)) == len(faces):
        return np.load(cache)
    with ThreadPoolExecutor(8) as ex:
        F = np.stack(list(ex.map(drawing_of, [FACES / "grey" / f"{i}.jpg" for i in faces["face_id"]], chunksize=128)))
    np.save(cache, F)
    return F


def female_probability(faces: pl.DataFrame, X: np.ndarray) -> np.ndarray:
    """Probe on the grey face vectors, trained on training-show faces from single-face frames the tagger is sure about."""
    frames, _, names, P = SS.frames_and_tags()
    girl, boy = P[:, names.index("1girl")], P[:, names.index("1boy")]
    frame_score = dict(zip(frames["pic_id"].to_list(), (girl - boy).tolist()))
    per_frame = faces.group_by("pic_id").len()
    single = set(per_frame.filter(pl.col("len") == 1)["pic_id"].to_list())
    s = np.array([frame_score.get(p, 0.0) if p in single else 0.0 for p in faces["pic_id"]])
    fit = (np.abs(s) > 0.6) & (faces["split"].to_numpy() == "train")
    check = (np.abs(s) > 0.6) & (faces["split"].to_numpy() != "train")
    clf = LogisticRegression(C=0.1, max_iter=300).fit(X[fit], s[fit] > 0)
    M.log("female probe: fitted on %d faces; agreement with the tagger on %d held-out faces: %.3f", int(fit.sum()), int(check.sum()),
          float((clf.predict(X[check]) == (s[check] > 0)).mean()))
    return clf.predict_proba(X)[:, 1].astype(np.float32)


# ----------------------------------------------------------------------------- show vectors


def balanced_means(Y: np.ndarray, show: np.ndarray, female: np.ndarray, shows: list[int]) -> np.ndarray:
    out = []
    for s in shows:
        m = show == s
        groups = [Y[m & (female >= 0.5)], Y[m & (female < 0.5)]]
        groups = [unit(g.mean(0, keepdims=True))[0] for g in groups if len(g) >= MIN_GROUP]
        out.append(np.mean(groups, axis=0) if groups else Y[m].mean(0))
    return unit(np.stack(out))


def drawing_shows(faces: pl.DataFrame, D: np.ndarray, show: np.ndarray, shows: list[int], train: np.ndarray) -> np.ndarray:
    eye_h, eye_w = faces["eye_h"].to_numpy().astype(np.float64), faces["eye_w"].to_numpy().astype(np.float64)
    body = faces["body_faces"].to_numpy().astype(np.float64)
    close = (faces["face_h"] / faces["frame_h"]).to_numpy() >= 0.15  # drawing detail is only measured on faces drawn large
    rows = []
    for s in shows:
        m = show == s
        d = D[m & close] if (m & close).sum() >= 5 else D[m]
        e = eye_h[m][~np.isnan(eye_h[m])]
        rows.append(np.concatenate([[np.nanmedian(eye_h[m]) if len(e) else np.nan, np.nanmedian(eye_w[m]) if len(e) else np.nan,
                                     np.nanmedian(body[m]) if (~np.isnan(body[m])).sum() >= 3 else np.nan],
                                    np.nanmedian(d, axis=0), [np.subtract(*np.percentile(e, [75, 25])) if len(e) >= 5 else np.nan]]))
    S = np.stack(rows)
    mu, sd = np.nanmean(S[train], axis=0), np.nanstd(S[train], axis=0) + 1e-6
    return np.nan_to_num(np.clip((S - mu) / sd, -4, 4)), S


# ----------------------------------------------------------------------------- scores


def staff_relation(shows: list[int], roles: tuple[str, ...]) -> np.ndarray:
    meta = sqlite3.connect(f"file:{M.META_DB}?mode=ro", uri=True)
    ix = {s: i for i, s in enumerate(shows)}
    R = np.zeros((len(shows), len(shows)), bool)
    by: dict = defaultdict(set)
    for a, p, role in meta.execute("SELECT anime_id, person_id, role FROM anime_staff_anilist"):
        if a in ix and role in roles:
            by[p].add(ix[a])
    for members in by.values():
        for i, j in itertools.permutations(members, 2):
            R[i, j] = True
    return R


def face_retrieval(Y: np.ndarray, show: np.ndarray, episode: np.ndarray, test: np.ndarray, cap: int = 4000) -> float:
    ix = np.flatnonzero(test)
    q = np.random.default_rng(SEED).choice(ix, min(cap, len(ix)), replace=False)
    sim = Y[q] @ Y[ix].T
    sim[episode[q][:, None] == episode[ix][None, :]] = -np.inf
    order = np.argsort(-sim, axis=1)[:, :10]
    hits = show[ix][order] == show[q][:, None]
    prec = np.cumsum(hits, 1) / np.arange(1, 11)
    return float(np.mean((prec * hits).sum(1) / np.maximum(1, hits.sum(1))))


def score(S: np.ndarray, labels: np.ndarray, k: int, year: np.ndarray, palette: np.ndarray, cast: np.ndarray, rel: dict, held: np.ndarray) -> dict:
    sim = S @ S.T
    np.fill_diagonal(sim, -np.inf)
    iu = np.triu_indices(len(S), 1)
    rho = lambda other: float(stats.spearmanr(sim[iu], other[iu])[0])  # noqa: E731
    out = {"era": rho(-np.abs(year[:, None] - year[None, :])), "colour": rho(palette), "cast": rho(-np.abs(cast[:, None] - cast[None, :])),
           "stability": CL.stability(S, k, labels, seed=SEED)}
    for name, R in rel.items():
        out[name], out[f"n_{name}"] = SS.map_at_10(sim, R, held)
    return out


# ----------------------------------------------------------------------------- main


def main(k: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    faces = pl.read_parquet(FACES / "faces.parquet")
    ids = faces["face_id"].to_list()
    show = faces["anime_id"].to_numpy().astype(np.int64)
    episode = faces["episode_id"].fill_null(-1).to_numpy().astype(np.int64)
    frames = pl.read_parquet(EM.OUT / "show_style" / "frames.parquet")
    shows = sorted(frames["anime_id"].unique().to_list())
    info = {r[0]: r[1:] for r in frames.unique("anime_id").select("anime_id", "split", "year").iter_rows()}
    year = np.array([info[s][1] for s in shows], dtype=np.float32)
    split = np.array([info[s][0] for s in shows])
    held, train_shows = np.flatnonzero(split != "train"), split == "train"
    per_show = np.array([(show == s).sum() for s in shows])
    M.log("faces: %d on %d of %d shows; per show min %d, 5%% %d, median %d", len(faces), int((per_show > 0).sum()), len(shows), per_show.min(),
          int(np.percentile(per_show, 5)), int(np.median(per_show)))
    if (per_show == 0).any():
        raise SystemExit(f"shows without a face: {[s for s, n in zip(shows, per_show) if n == 0]}")

    X_grey = np.hstack([EV.unit(store("dinov2", "faces_grey", ids, (0, 2))), EV.unit(store("siglip2", "faces_grey", ids, (0, 1)))])
    X_colour = EV.unit(store("siglip2", "faces_colour", ids, (0, 1)))
    female = female_probability(faces, X_grey)
    cast = np.array([float((female[show == s] >= 0.5).mean()) for s in shows])

    tr = faces["split"].to_numpy() == "train"
    mu, sd, P = PR.fit_pca(X_grey[tr], min(PR.PCA_DIM, X_grey.shape[1]))
    Z = (((X_grey - mu) / sd) @ P).astype(np.float32)
    Z /= Z[tr].std(0) + 1e-6
    W = PR.train(Z[tr], show[tr], episode[tr], np.zeros(int(tr.sum()), np.int64), False, 128, seed=SEED)
    Y_trained = unit(Z @ W)
    np.savez(OUT / "weights.npz", mu=mu, sd=sd, P=P, W=W)

    D = drawing_features(faces)
    S_draw, raw_traits = drawing_shows(faces, D, show, shows, train_shows)
    S_trained = balanced_means(Y_trained, show, female, shows)
    look = np.load(EM.OUT / "show_style" / "look.npy")
    fshow, fkeep = frames["anime_id"].to_numpy(), ~frames["credit"].to_numpy() & ~np.isnan(look).any(1)
    pal = np.stack([np.median(look[(fshow == s) & fkeep][:, :10], axis=0) for s in shows])
    pal = unit((pal - pal.mean(0)) / (pal.std(0) + 1e-6))
    palette = pal @ pal.T
    rel = {"designer": staff_relation(shows, DESIGNER_ROLES), "staff": staff_relation(shows, STAFF_ROLES)}
    test_faces = faces["split"].to_numpy() != "train"

    candidates = [
        ("round2", "Round two (colour frames)", "Reference: last round's best grouping (colour close-up frames + measured look of whole frames).", np.load(EM.OUT / "show_style" / "faces+look_shows.npy"), None),
        ("colour", "Faces in colour", "Face crops only, colour kept (SigLIP 2). Nothing trained.", balanced_means(unit(X_colour), show, female, shows), unit(X_colour)),
        ("grey", "Faces in grey", "Face crops in grey (DINOv2 + SigLIP 2): no palette, no hair or eye colour. Nothing trained.", balanced_means(unit(X_grey), show, female, shows), unit(X_grey)),
        ("trained", "Faces in grey, trained", "The grey face vectors passed through a projection trained to tell one show's faces from another's across episodes.", S_trained, Y_trained),
        ("drawing", "Measured drawing", "No neural features: eye size, heads tall, line density, dark lines, grey tones, flat and softly shaded area, contrast, measured on the faces.", unit(S_draw), None),
        ("trained+drawing", "Trained + measured drawing", "The trained vector and the measured drawing properties, each scaled to unit length and joined.", unit(np.hstack([S_trained, unit(S_draw)])), None),
    ]
    variants = []
    for key, name, desc, S, Yf in candidates:
        labels = CL.kmeans(S, k, SEED)
        sc = score(S, labels, k, year, palette, cast, rel, held)
        if Yf is not None:
            sc["face"] = face_retrieval(Yf, show, episode, test_faces)
        np.save(OUT / f"{key}_shows.npy", S.astype(np.float32))
        clusters = []
        for rank, c in enumerate(sorted(range(k), key=lambda c: np.median(year[labels == c])), 1):
            members = np.flatnonzero(labels == c)
            centre = unit(S[members].mean(0, keepdims=True))[0]
            members = members[np.argsort(-(S[members] @ centre))]
            z = S_draw[members].mean(0)
            clusters.append({"cluster": rank, "year_min": int(year[members].min()), "year_median": float(np.median(year[members])), "year_max": int(year[members].max()),
                             "tags": [], "look": [(TRAITS[j], float(z[j])) for j in np.argsort(-np.abs(z))[:5]], "members": [int(shows[i]) for i in members]})
        variants.append({"key": key, "name": name, "desc": desc, "scores": sc, "clusters": clusters})
        M.log("%-16s designer %.3f (%d)  staff %.3f (%d)  face %s  colour %.2f  cast %.2f  era %.2f  stability %.2f", key, sc["designer"], sc["n_designer"],
              sc["staff"], sc["n_staff"], f"{sc['face']:.3f}" if "face" in sc else " n/a ", sc["colour"], sc["cast"], sc["era"], sc["stability"])
    faces.with_columns(pl.Series("female", female)).write_parquet(OUT / "faces_scored.parquet")
    main_db = M.main_ro()
    title = {r["anime_id"]: (r["title_english"] or r["title"]) for r in main_db.execute("SELECT anime_id, title, title_english FROM anime")}
    (OUT / "variants.json").write_text(json.dumps({
        "k": k, "variants": variants, "titles": {str(s): title.get(s, str(s)) for s in shows}, "trait_names": TRAITS,
        "traits": {str(s): [None if np.isnan(v) else round(float(v), 4) for v in raw_traits[i]] for i, s in enumerate(shows)},
        "counts": {"faces": len(faces), "frames_with_face": faces["pic_id"].n_unique(), "faces_per_show_median": int(np.median(per_show)), "faces_per_show_min": int(per_show.min())},
    }, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    main(ap.parse_args().k)
