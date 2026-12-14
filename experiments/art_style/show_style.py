"""Art style pillar, step A3 (pilot, second round): show-level style vectors that describe the overall look, and their clusters.

A show gets ONE style vector and ONE cluster; every frame of the show belongs to that cluster. The first round (M4, the mean of
frame vectors trained to recognise the show) grouped shows by specifics: subject matter (mecha, uniforms), black bars at the
sides of 4:3 shows, credit and title cards. The candidates here take those out.

Frames: the pilot's uniform screenshots. Credit / title-card frames (tagger: text_focus, title, copyright_name, logo) are dropped.

Candidates (key: what the show vector is)
  m4          round one, unchanged: mean frame vector of the learned projection.
  clean       the same projection retrained after "what is shown" is taken out of the inputs: every input dimension is
              replaced by its residual after a ridge regression on the tagger's content tags (people, clothes, objects,
              places, framing, black bars: every frequent tag that is not a style tag). The projection can then only use
              what the content tags do not explain. Credit frames are not trained on.
  look        no neural features: 17 measured properties of the drawing per frame (brightness, saturation, palette size,
              line density and darkness, flat areas, soft shading, sharpness, grain), black bars cropped first; the show vector is the
              median and the spread (inter-quartile range) of each over the show's frames.
  faces       like with like: the off-the-shelf SigLIP 2 vector, averaged over the show's character close-ups only. In a
              close-up the content is always "a face", so what differs between shows is how faces are drawn and coloured.
  faces+look  faces and look, each scaled to unit length and joined.

Scores per candidate (all at show level; higher is better unless noted)
  frames in own cluster   share of a show's frames whose own vector is nearest the centre of the show's cluster
  staff                   held-out show -> shows sharing a character designer, art director or colour designer (mAP@10)
  studio                  held-out show -> shows of the same main studio (mAP@10)
  era                     rank correlation of show similarity with closeness in year
  subject (lower)         rank correlation of show similarity with similarity of what the frames show (content-tag profile)
  stability               share of show pairs that stay together / apart when the clustering is repeated on resampled shows

Output: data/experiments/art_style/show_style/{frames.parquet, tags.npy, look.npy, variants.json, <key>_shows.npy}
usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/show_style.py [--k 12]
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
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

import clusters as CL  # noqa: E402
import embed as EM  # noqa: E402
import evaluate as EV  # noqa: E402
import meta_common as M  # noqa: E402
import project as PR  # noqa: E402

OUT = EM.OUT / "show_style"
SEED = 20261210
MIN_TAG_RATE = 0.005
RIDGE = 10.0
STYLE_TAGS = {"retro_artstyle", "anime_coloring", "flat_color", "film_grain", "traditional_media", "monochrome", "greyscale", "sepia", "sketch",
              "blurry", "depth_of_field", "chromatic_aberration", "lens_flare", "style_parody", "parody", "fake_screenshot", "official_style",
              "chibi", "realistic", "pastel_colors", "limited_palette", "high_contrast", "muted_color", "bloom", "bokeh", "lineart", "spot_color",
              "partially_colored", "pale_color", "colorful", "gradient", "halftone", "scanlines", "vhs_artifacts", "jpeg_artifacts", "3d", "toon_(style)"}
STYLE_RE = re.compile(r"_\((style|medium)\)$")
CREDIT_TAGS = {"text_focus": 0.4, "title": 0.5, "copyright_name": 0.5, "logo": 0.5, "english_text": 0.7}
RATING = {"general", "sensitive", "questionable", "explicit"}
LOOK = ["brightness", "contrast", "saturation", "saturation spread", "vivid share", "dark share", "bright share", "palette size", "warm share",
        "colourfulness", "line density", "line strength", "flat share", "soft shading share", "sharpness", "grain", "dark line share"]
STAFF_ROLES = ("Character Design", "Art Director", "Color Design")


# ----------------------------------------------------------------------------- frames and tags


def frames_and_tags() -> tuple[pl.DataFrame, np.ndarray, list[str], np.ndarray]:
    """Pilot screenshots with a credit flag and shot type, the tagger's content-tag logits per frame, and their names."""
    from imgutils.tagging.wd14 import _get_wd14_labels, _get_wd14_weights
    z = _get_wd14_weights("EVA02_Large")
    names = list(_get_wd14_labels("EVA02_Large")[0])
    W, b = np.asarray(z["weights"]).astype(np.float32), np.asarray(z["bias"]).astype(np.float32)
    pics = pl.read_parquet(EM.OUT / "pilot_pictures.parquet").unique("pic_id", keep="first", maintain_order=True).filter(pl.col("view") == "screenshot")
    ids, X = EM.load_store("wd", "pilot")
    pos = {p: i for i, p in enumerate(ids)}
    pics = pics.filter(pl.col("pic_id").is_in(list(pos)))
    logits = X[[pos[p] for p in pics["pic_id"]]].astype(np.float32) @ W + b
    P = 1 / (1 + np.exp(-logits))
    col = {t: names.index(t) for t in list(CREDIT_TAGS) + ["no_humans", "solo", "portrait", "close-up", "upper_body", "scenery"] if t in names}
    credit = np.zeros(len(pics), bool)
    for t, thr in CREDIT_TAGS.items():
        if t in col:
            credit |= P[:, col[t]] > thr
    face = (P[:, col["no_humans"]] < 0.2) & ((P[:, col["portrait"]] > 0.3) | (P[:, col["close-up"]] > 0.3) | (P[:, col["upper_body"]] > 0.4))
    background = (P[:, col["no_humans"]] > 0.6)
    rate = P[~credit].mean(0)
    content = [j for j, t in enumerate(names) if rate[j] >= MIN_TAG_RATE and t not in STYLE_TAGS and t not in RATING and not STYLE_RE.search(t)]
    frames = pics.with_columns(pl.Series("credit", credit), pl.Series("face", face & ~credit), pl.Series("background", background & ~credit))
    M.log("frames: %d screenshots, %d credit / title cards dropped (%.1f%%); content tags: %d of %d", len(frames), int(credit.sum()),
          100 * credit.mean(), len(content), len(names))
    return frames, np.clip(logits[:, content], -8, 8), [names[j] for j in content], P[:, content]


# ----------------------------------------------------------------------------- measured look


def look_of(path: Path) -> np.ndarray:
    try:
        im = Image.open(path)
        im.draft("RGB", (640, 360))
        a = np.asarray(im.convert("RGB").resize((320, 180), Image.BILINEAR), dtype=np.float32) / 255
    except OSError:
        return np.full(len(LOOK), np.nan, np.float32)
    g = a.mean(2)
    cols = np.flatnonzero((g.mean(0) > 0.05) | (g.std(0) > 0.03))
    rows = np.flatnonzero((g.mean(1) > 0.05) | (g.std(1) > 0.03))
    if len(cols) < 80 or len(rows) < 60:  # a black frame
        return np.full(len(LOOK), np.nan, np.float32)
    a = a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    r, gr, b = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * r + 0.587 * gr + 0.114 * b
    mx, mn = a.max(2), a.min(2)
    sat = (mx - mn) / (mx + 1e-6)
    q = (a * 7.999).astype(np.int32)
    hist = np.bincount((q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).ravel(), minlength=512).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    rg, yb = r - gr, 0.5 * (r + gr) - b
    gx, gy = ndimage.sobel(lum, axis=1) / 4, ndimage.sobel(lum, axis=0) / 4
    mag = np.hypot(gx, gy)
    edges = mag > 0.15
    flat = mag < 0.02
    blur = ndimage.uniform_filter(lum, 5)
    vivid = sat > 0.6
    return np.array([
        lum.mean(), lum.std(), sat.mean(), sat.std(), vivid.mean(), (lum < 0.15).mean(), (lum > 0.85).mean(),
        np.exp(-(p * np.log(p)).sum()), ((r > b) & vivid).sum() / max(1, vivid.sum()),
        np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()),
        edges.mean(), mag[edges].mean() if edges.any() else 0.0, flat.mean(), ((mag >= 0.02) & (mag < 0.08)).mean(),
        np.log(ndimage.laplace(lum).var() + 1e-6), np.log((lum - ndimage.uniform_filter(lum, 3))[flat].std() + 1e-5) if flat.any() else np.nan,
        (lum < blur - 0.15).mean(),
    ], dtype=np.float32)


def look_features(frames: pl.DataFrame) -> np.ndarray:
    cache = OUT / "look.npy"
    if cache.exists() and len(np.load(cache)) == len(frames):
        return np.load(cache)
    with ThreadPoolExecutor(8) as ex:
        F = np.stack(list(ex.map(look_of, [M.ROOT / p for p in frames["local_path"]], chunksize=64)))
    np.save(cache, F)
    return F


# ----------------------------------------------------------------------------- vectors


def unit(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def show_means(Y: np.ndarray, show: np.ndarray, keep: np.ndarray, shows: list[int]) -> np.ndarray:
    return unit(np.stack([Y[(show == s) & keep].mean(0) for s in shows]))


def clean_projection(frames: pl.DataFrame, T: np.ndarray) -> tuple[np.ndarray, dict]:
    """Frame vectors of the projection retrained on inputs with the content tags partialled out; and its picture-level test scores."""
    ids, X = PR.inputs("pilot")
    pos = {p: i for i, p in enumerate(ids)}
    X = X[[pos[p] for p in frames["pic_id"]]]
    tr = (frames["split"].to_numpy() == "train") & ~frames["credit"].to_numpy()
    mu, sd, P = PR.fit_pca(X[tr], PR.PCA_DIM)
    Z = (((X - mu) / sd) @ P).astype(np.float32)
    Tz = (T - T[tr].mean(0)) / (T[tr].std(0) + 1e-6)
    B = np.linalg.solve(Tz[tr].T @ Tz[tr] + RIDGE * np.eye(T.shape[1], dtype=np.float32), Tz[tr].T @ (Z[tr] - Z[tr].mean(0)))
    explained = 1 - (Z[tr] - Z[tr].mean(0) - Tz[tr] @ B).var(0).sum() / Z[tr].var(0).sum()
    R = Z - Tz @ B
    R /= R[tr].std(0) + 1e-6
    show = frames["anime_id"].to_numpy().astype(np.int64)
    episode = frames["episode_id"].fill_null(-1).to_numpy().astype(np.int64)
    kind = np.where(frames["background"].to_numpy(), 2, np.where(frames["face"].to_numpy(), 1, 0)).astype(np.int64)
    W = PR.train(R[tr], show[tr], episode[tr], kind[tr], False, 128, seed=SEED)
    Y = unit(R @ W)
    np.savez(OUT / "clean_weights.npz", mu=mu, sd=sd, P=P, B=B, W=W)
    shot = EV.shot_types()
    pics = pl.read_parquet(EM.OUT / "pilot_pictures.parquet")
    keep = ~frames["credit"].to_numpy()
    test = EV.metrics([p for p, k in zip(frames["pic_id"], keep) if k], Y[keep], pics, shot, ("test",))
    M.log("clean: content tags explain %.0f%% of the input variance; test character -> background %.3f, same show %.3f",
          100 * explained, test["char_to_background"], test["same_show"])
    return Y, {"content_explains": float(explained), "char_to_background": test["char_to_background"], "same_show": test["same_show"]}


def look_shows(F: np.ndarray, show: np.ndarray, keep: np.ndarray, shows: list[int], train_shows: np.ndarray) -> np.ndarray:
    rows = []
    for s in shows:
        f = F[(show == s) & keep]
        q25, q50, q75 = np.nanpercentile(f, [25, 50, 75], axis=0)
        rows.append(np.concatenate([q50, q75 - q25]))
    S = np.stack(rows)
    mu, sd = S[train_shows].mean(0), S[train_shows].std(0) + 1e-6
    return np.clip((S - mu) / sd, -4, 4)


# ----------------------------------------------------------------------------- scores


def map_at_10(sim: np.ndarray, rel: np.ndarray, queries: np.ndarray) -> tuple[float, int]:
    aps = []
    for i in queries:
        if not rel[i].any():
            continue
        order = np.argsort(-sim[i])[:10]
        hits = rel[i][order]
        if hits.any():
            aps.append(float((np.cumsum(hits)[hits] / (np.flatnonzero(hits) + 1)).sum() / min(10, rel[i].sum())))
        else:
            aps.append(0.0)
    return (float(np.mean(aps)) if aps else float("nan")), len(aps)


def relations(shows: list[int]) -> dict[str, np.ndarray]:
    meta = sqlite3.connect(f"file:{M.META_DB}?mode=ro", uri=True)
    ix = {s: i for i, s in enumerate(shows)}
    n = len(shows)
    staff = np.zeros((n, n), bool)
    by: dict = defaultdict(set)
    for a, p, role in meta.execute("SELECT anime_id, person_id, role FROM anime_staff_anilist"):
        if a in ix and role in STAFF_ROLES:
            by[(p, role)].add(ix[a])
    for members in by.values():
        for i, j in itertools.permutations(members, 2):
            staff[i, j] = True
    studio = np.zeros((n, n), bool)
    by = defaultdict(set)
    for a, v in meta.execute("SELECT anime_id, value FROM anime_fact WHERE key = 'studio_main'"):
        if a in ix:
            by[v].add(ix[a])
    for members in by.values():
        for i, j in itertools.permutations(members, 2):
            studio[i, j] = True
    return {"staff": staff, "studio": studio}


def score(S: np.ndarray, labels: np.ndarray, k: int, year: np.ndarray, subject: np.ndarray, rel: dict, held: np.ndarray,
          frame_vectors: np.ndarray | None, show_of_frame: np.ndarray | None, shows: list[int]) -> dict:
    sim = S @ S.T
    np.fill_diagonal(sim, -np.inf)
    iu = np.triu_indices(len(S), 1)
    out = {"era": float(stats.spearmanr(sim[iu], -np.abs(year[:, None] - year[None, :])[iu])[0]),
           "subject": float(stats.spearmanr(sim[iu], subject[iu])[0]),
           "stability": CL.stability(S, k, labels, seed=SEED)}
    for name, R in rel.items():
        out[name], out[f"n_{name}"] = map_at_10(sim, R, held)
    if frame_vectors is not None:
        centres = unit(np.stack([S[labels == c].mean(0) for c in range(k)]))
        own = labels[np.searchsorted(shows, show_of_frame)]
        out["frames_in_own_cluster"] = float((np.argmax(frame_vectors @ centres.T, axis=1) == own).mean())
    return out


# ----------------------------------------------------------------------------- main


def main(k: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames, T, tag_names, Ptag = frames_and_tags()
    frames.write_parquet(OUT / "frames.parquet")
    keep = ~frames["credit"].to_numpy()
    show = frames["anime_id"].to_numpy().astype(np.int64)
    shows = sorted(set(show.tolist()))
    first = {s: i for i, s in reversed(list(enumerate(show.tolist())))}
    year = np.array([frames["year"][first[s]] for s in shows], dtype=np.float32)
    split = np.array([frames["split"][first[s]] for s in shows])
    held, train_shows = np.flatnonzero(split != "train"), split == "train"
    profile = np.stack([Ptag[(show == s) & keep].mean(0) for s in shows])
    profile = unit(profile - profile.mean(0))
    subject = profile @ profile.T
    rel = relations(shows)
    main_db = M.main_ro()
    title = {r["anime_id"]: (r["title_english"] or r["title"]) for r in main_db.execute("SELECT anime_id, title, title_english FROM anime")}

    m4_ids = pl.read_parquet(EM.OUT / "m4" / "pilot_ids.parquet")["pic_id"].to_list()
    pos = {p: i for i, p in enumerate(m4_ids)}
    Y_m4 = unit(np.load(EM.OUT / "m4" / "pilot_emb.npy").astype(np.float32)[[pos[p] for p in frames["pic_id"]]])
    Y_clean, clean_info = clean_projection(frames, T)
    F = look_features(frames)
    M.log("look: %d frames measured, %d unreadable or black", len(F), int(np.isnan(F).any(1).sum()))
    keep_look = keep & ~np.isnan(F).any(1)
    S_look = look_shows(F, show, keep_look, shows, train_shows)
    S_clean = show_means(Y_clean, show, keep, shows)
    sid, Xs = EV.variant_matrix("M3 siglip2 pooled", "pilot")
    spos = {p: i for i, p in enumerate(sid)}
    Y_sig = unit(EV.unit(Xs.astype(np.float32))[[spos[p] for p in frames["pic_id"]]])
    face = frames["face"].to_numpy()
    few = [s for s in shows if (face & (show == s)).sum() < 3]
    face_or_all = face | (np.isin(show, few) & keep)  # a show with under three close-ups falls back to all its frames
    S_faces = show_means(Y_sig, show, face_or_all, shows)
    M.log("faces: %d close-ups, median %d per show; %d shows with under three use all frames", int(face.sum()),
          int(np.median([(face & (show == s)).sum() for s in shows])), len(few))

    candidates = [
        ("m4", "Round one (M4)", "Mean frame vector of the first projection; nothing removed.", show_means(Y_m4, show, np.ones(len(show), bool), shows), Y_m4, np.ones(len(show), bool)),
        ("clean", "Content removed", "The projection retrained on inputs with the tagger's content tags (people, clothes, objects, places, framing, black bars) taken out; credit and title frames dropped.", S_clean, Y_clean, keep),
        ("look", "Measured look", "No neural features: 17 measured properties of the drawing (colour, line, shading, grain), median and spread over the show's frames; black bars cropped, credit frames dropped.", unit(S_look), None, None),
        ("faces", "Character close-ups", "Like with like: an off-the-shelf picture vector (SigLIP 2) averaged over the show's character close-ups only, so what differs between shows is how faces are drawn and coloured. Nothing is trained.", S_faces, None, None),
        ("faces+look", "Close-ups + measured look", "The close-up vector and the measured look, each scaled to unit length and joined.", unit(np.hstack([S_faces, unit(S_look)])), None, None),
    ]
    variants = []
    for key, name, desc, S, Yf, kf in candidates:
        labels = CL.kmeans(S, k, SEED)
        sc = score(S, labels, k, year, subject, rel, held, Yf[kf] if Yf is not None else None, show[kf] if Yf is not None else None, shows)
        np.save(OUT / f"{key}_shows.npy", S.astype(np.float32))
        order = sorted(range(k), key=lambda c: np.median(year[labels == c]))
        overall = Ptag[keep].mean(0)
        clusters = []
        for rank, c in enumerate(order, 1):
            members = np.flatnonzero(labels == c)
            centre = unit(S[members].mean(0, keepdims=True))[0]
            members = members[np.argsort(-(S[members] @ centre))]
            mask = np.isin(show, [shows[i] for i in members]) & keep
            lift = Ptag[mask].mean(0) / (overall + 1e-6)
            top = [j for j in np.argsort(-lift) if Ptag[mask].mean(0)[j] >= 0.05][:6]
            look_z = S_look[members].mean(0)[:len(LOOK)]
            traits = [(LOOK[j], float(look_z[j])) for j in np.argsort(-np.abs(look_z))[:5]]
            clusters.append({"cluster": rank, "year_min": int(year[members].min()), "year_median": float(np.median(year[members])), "year_max": int(year[members].max()),
                             "tags": [(tag_names[j], round(float(lift[j]), 2)) for j in top], "look": traits, "members": [int(shows[i]) for i in members]})
        variants.append({"key": key, "name": name, "desc": desc, "scores": sc, "clusters": clusters})
        M.log("%-11s frames in own cluster %s  staff %.3f (%d)  studio %.3f (%d)  era %.2f  subject %.2f  stability %.2f", key,
              f"{sc['frames_in_own_cluster']:.2f}" if "frames_in_own_cluster" in sc else " n/a", sc["staff"], sc["n_staff"], sc["studio"], sc["n_studio"],
              sc["era"], sc["subject"], sc["stability"])
    (OUT / "variants.json").write_text(json.dumps({"k": k, "clean": clean_info, "look_names": LOOK, "variants": variants,
                                                   "titles": {str(s): title.get(s, str(s)) for s in shows}}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    main(ap.parse_args().k)
