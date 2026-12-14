"""Art style pillar, round four: learn the distance between shows from who designed their characters.

Rounds one to three trained on "same show" (or not at all), so nothing told the model which differences between shows are
differences of drawing style. Here the training signal is the real thing: two faces are a positive pair when their shows are
from DIFFERENT franchises but share a character designer, chief animation director, original creator or original character
designer (AniList staff), or are entries of one franchise, or are the same show in different episodes. The model has to find
what stays the same in the drawing of faces when the same hands draw different characters in a different story.

Material: grey face crops (faces.py and faces.py --full) of every anime with uniform screenshots, as DINOv2 (cls + patch mean)
and SigLIP 2 vectors. Model: PCA (fitted on training franchises) then a linear layer or a small MLP to a unit vector of 128;
supervised contrastive loss, temperature 0.1. A show vector is the mean of its faces' vectors, women's and men's faces
averaged apart (probe trained on the pilot faces).

Split: by franchise, as everywhere (anime_split.parquet). Trained on training franchises only; the setting is chosen on the
validation franchises; the test franchises are scored once.

Score: for every held-out show that has a partner (a show of another franchise with the same character designer), are the
partners among its ten nearest shows of other franchises (mAP@10 and recall@10)? Reported for
  untrained      the grey vectors as they are
  same show      the projection trained on same show / different episode only (round three's signal)
  designer       this model

Output: data/experiments/art_style/designer_metric/{weights.npz, shows.parquet, show_vectors.npy, face_vectors.npy, faces.parquet, eval.json}
usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/designer_metric.py
"""
from __future__ import annotations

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
from sklearn.linear_model import LogisticRegression  # noqa: E402

import embed as EM  # noqa: E402
import meta_common as M  # noqa: E402
import project as PR  # noqa: E402

OUT = EM.OUT / "designer_metric"
SEED = 20261211
MIN_FACES = 8
TRAIN_ROLES = ("Character Design", "Chief Animation Director", "Original Creator", "Original Character Design")
DESIGNER = ("Character Design",)
STEPS = 4000
PEOPLE_PER_BATCH, EXTRA_SHOWS, FACES_PER_SHOW = 20, 24, 4
SETTINGS = [{"model": "linear", "dim": 128}, {"model": "mlp", "dim": 128}]


def unit(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


# ----------------------------------------------------------------------------- data


def load_faces() -> tuple[pl.DataFrame, np.ndarray]:
    """All faces (pilot + full) of shows with enough faces, and their grey vectors [DINOv2 cls | DINOv2 patch mean | SigLIP 2]."""
    cols = ["face_id", "pic_id", "anime_id", "episode_id", "split", "year", "face_h", "frame_h"]
    parts, feats = [], []
    for name, folder in (("faces", "faces"), ("facesfull", "faces_full")):
        f = EM.OUT / folder / "faces.parquet"
        if not f.exists():
            continue
        df = pl.read_parquet(f).select(cols).with_columns(pl.lit(folder).alias("folder"))
        blocks = []
        keep = None
        for model, sl in (("dinov2", (0, 2)), ("siglip2", (0, 1))):
            sid, X = EM.load_store(model, f"{name}_grey")
            pos = {p: i for i, p in enumerate(sid)}
            have = np.array([p in pos for p in df["face_id"]])
            keep = have if keep is None else keep & have
            d = X.shape[1] // len(EM.PARTS[model])
            blocks.append((pos, X, sl, d))
        df = df.filter(pl.Series(keep))
        feats.append(np.hstack([X[[pos[p] for p in df["face_id"]]][:, sl[0] * d:sl[1] * d].astype(np.float32) for pos, X, sl, d in blocks]))
        parts.append(df)
    faces, X = pl.concat(parts), np.vstack(feats)
    n = faces.group_by("anime_id").len().filter(pl.col("len") >= MIN_FACES)["anime_id"].to_list()
    ok = faces["anime_id"].is_in(n).to_numpy()
    return faces.filter(pl.Series(ok)), X[ok]


def people_of(shows: list[int], roles: tuple[str, ...]) -> dict[int, set]:
    meta = sqlite3.connect(f"file:{M.META_DB}?mode=ro", uri=True)
    keep = set(shows)
    by: dict[int, set] = defaultdict(set)
    for a, p, role in meta.execute("SELECT anime_id, person_id, role FROM anime_staff_anilist"):
        if a in keep and role in roles:
            by[a].add(p)
    return by


def relation(shows: list[int], people: dict[int, set], franchise: dict[int, str], same_franchise: bool) -> np.ndarray:
    """R[i, j]: shows i and j share a person and are from different franchises (or, with same_franchise, are of one franchise)."""
    ix = {s: i for i, s in enumerate(shows)}
    fr = np.array([franchise[s] for s in shows])
    R = np.zeros((len(shows), len(shows)), bool)
    by: dict = defaultdict(list)
    for s, ps in people.items():
        for p in ps:
            by[p].append(ix[s])
    for members in by.values():
        m = np.array(members)
        R[np.ix_(m, m)] = True
    different = fr[:, None] != fr[None, :]
    R &= different
    if same_franchise:
        R |= ~different
    np.fill_diagonal(R, False)
    return R


# ----------------------------------------------------------------------------- model


def train(Z: np.ndarray, show_ix: np.ndarray, episode: np.ndarray, R: np.ndarray, train_shows: np.ndarray, model: str, dim: int,
          steps: int = STEPS, seed: int = SEED):
    """R: show x show positives (bool) besides same show. Returns a torch module mapping Z rows to vectors."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = Z.shape[1]
    net = torch.nn.Linear(d, dim, bias=False) if model == "linear" else torch.nn.Sequential(
        torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Linear(512, dim))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    faces_of = {s: np.flatnonzero(show_ix == s) for s in train_shows}
    Rt = R[np.ix_(train_shows, train_shows)]
    partners = {train_shows[i]: train_shows[np.flatnonzero(Rt[i])] for i in range(len(train_shows)) if Rt[i].any()}
    anchors = np.array(sorted(partners))
    Zt, Rten = torch.from_numpy(Z), torch.from_numpy(R)
    for step in range(steps):
        picked = []
        if len(anchors):
            for a in rng.choice(anchors, size=min(PEOPLE_PER_BATCH, len(anchors)), replace=False):
                picked += [a, rng.choice(partners[a])]
        picked += list(rng.choice(train_shows, size=EXTRA_SHOWS, replace=False))
        picked = list(dict.fromkeys(picked))
        idx = np.concatenate([rng.choice(faces_of[s], FACES_PER_SHOW, replace=len(faces_of[s]) < FACES_PER_SHOW) for s in picked])
        s_t, e_t = torch.from_numpy(show_ix[idx]), torch.from_numpy(episode[idx])
        e = torch.nn.functional.normalize(net(torch.nn.functional.dropout(Zt[idx], 0.2)), dim=1)
        logits = e @ e.T / 0.1
        same = s_t[:, None] == s_t[None, :]
        pos = Rten[s_t][:, s_t] | (same & (e_t[:, None] != e_t[None, :]))
        valid = ~torch.eye(len(idx), dtype=torch.bool) & (pos | ~same)
        logits = logits.masked_fill(~valid, -1e9)
        logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        has = pos.any(1)
        loss = -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0:
            M.log("    step %d loss %.3f", step, loss.item())
    net.eval()
    return net


def apply(net, Z: np.ndarray) -> np.ndarray:
    import torch
    with torch.no_grad():
        return unit(np.vstack([net(torch.from_numpy(Z[k:k + 8192])).numpy() for k in range(0, len(Z), 8192)]))


def show_vectors(Y: np.ndarray, show_ix: np.ndarray, female: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, Y.shape[1]), np.float32)
    for s in range(n):
        m = show_ix == s
        groups = [Y[m & (female >= 0.5)], Y[m & (female < 0.5)]]
        groups = [unit(g.mean(0, keepdims=True))[0] for g in groups if len(g) >= 3]
        out[s] = np.mean(groups, axis=0) if groups else Y[m].mean(0)
    return unit(out)


# ----------------------------------------------------------------------------- score


def retrieval(S: np.ndarray, rel: np.ndarray, franchise: np.ndarray, queries: np.ndarray, gallery: np.ndarray | None = None) -> dict:
    """mAP@10 and recall@10 of partner shows among the nearest shows of other franchises."""
    aps, recalls, chance = [], [], []
    for i in queries:
        ok = franchise != franchise[i]
        if gallery is not None:
            ok &= gallery
        r = rel[i] & ok
        if not r.any():
            continue
        sim = np.where(ok, S[i] @ S.T, -np.inf)
        top = np.argsort(-sim)[:10]
        hits = r[top]
        aps.append(float((np.cumsum(hits)[hits] / (np.flatnonzero(hits) + 1)).sum() / min(10, r.sum())))
        recalls.append(float(hits.any()))
        chance.append(float(r.sum() / ok.sum()))
    return {"map10": float(np.mean(aps)), "hit10": float(np.mean(recalls)), "queries": len(aps), "chance": float(np.mean(chance))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    faces, X = load_faces()
    split_df = pl.read_parquet(M.SPLIT)
    franchise_of = dict(split_df.select("anime_id", "franchise").iter_rows())
    shows = sorted(faces["anime_id"].unique().to_list())
    ix = {s: i for i, s in enumerate(shows)}
    show_ix = np.array([ix[s] for s in faces["anime_id"]], dtype=np.int64)
    episode = faces["episode_id"].fill_null(-1).to_numpy().astype(np.int64)
    first = {s: i for i, s in reversed(list(enumerate(faces["anime_id"].to_list())))}
    split = np.array([faces["split"][first[s]] for s in shows])
    franchise = np.array([franchise_of[s] for s in shows])
    M.log("faces %d of %d shows (%d franchises); split %s", len(faces), len(shows), len(set(franchise)),
          {k: int((split == k).sum()) for k in ("train", "validation", "test")})

    R_train = relation(shows, people_of(shows, TRAIN_ROLES), franchise_of, same_franchise=True)
    R_design = relation(shows, people_of(shows, DESIGNER), franchise_of, same_franchise=False)
    train_shows = np.flatnonzero(split == "train")
    val, test = np.flatnonzero(split == "validation"), np.flatnonzero(split == "test")
    M.log("training pairs of shows (train franchises): shared people or franchise %d; designer partners: validation %d shows, test %d shows",
          int(R_train[np.ix_(train_shows, train_shows)].sum() // 2), int(R_design[val].any(1).sum()), int(R_design[test].any(1).sum()))

    tr = split[show_ix] == "train"
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    _, _, P = PR.fit_pca(X[tr], PR.PCA_DIM)
    Z = (((X - mu) / sd) @ P).astype(np.float32)
    scale = Z[tr].std(0) + 1e-6
    Z /= scale

    # the sex of a face, from the probe fitted on the pilot faces (character_style.py)
    pilot = pl.read_parquet(EM.OUT / "character_style" / "faces_scored.parquet").select("face_id", "female")
    lab = dict(pilot.iter_rows())
    known = np.array([f in lab for f in faces["face_id"]])
    fit = known & tr
    clf = LogisticRegression(C=0.1, max_iter=300).fit(Z[fit], np.array([lab[f] >= 0.5 for f in faces["face_id"].filter(pl.Series(fit))]))
    female = clf.predict_proba(Z)[:, 1].astype(np.float32)

    def scored(Y: np.ndarray) -> tuple[np.ndarray, dict, dict]:
        S = show_vectors(Y, show_ix, female, len(shows))
        return S, retrieval(S, R_design, franchise, val), retrieval(S, R_design, franchise, test)

    report: dict = {"settings": []}
    S0, v0, t0 = scored(unit(Z))
    M.log("untrained     validation mAP@10 %.3f hit@10 %.2f | test mAP@10 %.3f hit@10 %.2f (%d queries, chance %.4f)", v0["map10"], v0["hit10"],
          t0["map10"], t0["hit10"], t0["queries"], t0["chance"])
    same_net = train(Z, show_ix, episode, np.zeros_like(R_train), train_shows, "linear", 128)
    _, v1, t1 = scored(apply(same_net, Z))
    M.log("same show     validation mAP@10 %.3f hit@10 %.2f | test mAP@10 %.3f hit@10 %.2f", v1["map10"], v1["hit10"], t1["map10"], t1["hit10"])
    best = None
    for st in SETTINGS:
        net = train(Z, show_ix, episode, R_train, train_shows, st["model"], st["dim"])
        Y = apply(net, Z)
        S, v, _ = scored(Y)
        M.log("designer %-6s validation mAP@10 %.3f hit@10 %.2f", st["model"], v["map10"], v["hit10"])
        report["settings"].append({**st, "validation": v})
        if best is None or v["map10"] > best[0]["map10"]:
            best = (v, st, net, Y, S)
    v2, st, net, Y, S = best
    t2 = retrieval(S, R_design, franchise, test)
    t2_unseen = retrieval(S, R_design, franchise, test, gallery=split != "train")
    t0_unseen = retrieval(S0, R_design, franchise, test, gallery=split != "train")
    M.log("designer (%s) test mAP@10 %.3f hit@10 %.2f; partners among held-out shows only: %.3f (untrained %.3f, %d queries)", st["model"],
          t2["map10"], t2["hit10"], t2_unseen["map10"], t0_unseen["map10"], t2_unseen["queries"])
    report.update({"chosen": st, "test": {"untrained": t0, "same show": t1, "designer": t2},
                   "test_held_out_gallery": {"untrained": t0_unseen, "designer": t2_unseen},
                   "validation": {"untrained": v0, "same show": v1, "designer": v2},
                   "counts": {"faces": len(faces), "shows": len(shows), "franchises": len(set(franchise)), "train_shows": len(train_shows)}})
    (OUT / "eval.json").write_text(json.dumps(report, indent=1))

    import torch
    torch.save(net.state_dict(), OUT / "net.pt")
    np.savez(OUT / "weights.npz", mu=mu, sd=sd, P=P, scale=scale)
    np.save(OUT / "show_vectors.npy", S)
    np.save(OUT / "show_vectors_untrained.npy", S0)
    np.save(OUT / "face_vectors.npy", Y.astype(np.float16))
    faces.with_columns(pl.Series("female", female)).write_parquet(OUT / "faces.parquet")
    pl.DataFrame({"anime_id": shows, "split": split.tolist(), "franchise": franchise.tolist(),
                  "faces": np.bincount(show_ix, minlength=len(shows)).tolist()}).write_parquet(OUT / "shows.parquet")


if __name__ == "__main__":
    main()
