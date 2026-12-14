"""Art style pillar, candidate M4: a learned style projection on the frozen embeddings of M1 and M3.

Input per picture: the WD tagger, SigLIP 2 and DINOv2 vectors, standardised and reduced by PCA (fitted on training shows).
Model: one linear layer to a unit-length style vector.
Training signal (training franchises only): two pictures are a positive pair when they come from the same show but from
different episodes. With --cross-type a pair counts only when one picture shows a face and the other shows no people, so the
only thing the pair shares is how the show is drawn, never who is in it.
Loss: supervised contrastive (temperature 0.1), batches of 32 shows x 8 pictures.

The setting (pair rule, output size) is chosen on the validation shows by character -> background retrieval; the test shows are
scored once, next to every baseline on the same shows.

Output: data/experiments/art_style/m4/{weights.npz, pilot_emb.npy, pilot_ids.parquet, m4_eval.json, m4_eval.md}
usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/project.py [--set pilot]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import embed as EM  # noqa: E402
import evaluate as EV  # noqa: E402
import meta_common as M  # noqa: E402

OUT = EM.OUT / "m4"
SEED = 20261209
PCA_DIM = 512
SHOWS_PER_BATCH, PICS_PER_SHOW = 32, 8
STEPS = 1500
SETTINGS = [{"cross_type": ct, "dim": d} for ct in (False, True) for d in (64, 128)]


def inputs(name: str) -> tuple[list[str], np.ndarray]:
    """Pictures present in all three stores, vectors concatenated in a fixed order."""
    stores = {m: EM.load_store(m, name) for m in ("wd", "siglip2", "dinov2")}
    common = set.intersection(*(set(ids) for ids, _ in stores.values()))
    ids = sorted(common)
    parts = []
    for m, (mids, X) in stores.items():
        pos = {p: i for i, p in enumerate(mids)}
        parts.append(X[[pos[p] for p in ids]])
    return ids, np.hstack(parts)


def fit_pca(X: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    _, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False) if len(Z) < 4000 else _svd_cov(Z)
    return mu, sd, Vt[:dim].T.astype(np.float32)


def _svd_cov(Z: np.ndarray):
    C = (Z - Z.mean(0)).T @ (Z - Z.mean(0)) / len(Z)
    w, V = np.linalg.eigh(C)
    order = np.argsort(-w)
    return None, w[order], V[:, order].T


def train(Z: np.ndarray, show: np.ndarray, episode: np.ndarray, kind: np.ndarray, cross_type: bool, dim: int, steps: int = STEPS, seed: int = SEED) -> np.ndarray:
    """Returns the projection matrix W (input dim x dim). kind: 0 other, 1 face, 2 no people."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Zt = torch.from_numpy(Z)
    lin = torch.nn.Linear(Z.shape[1], dim, bias=False)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=1e-2)
    by_show = {s: np.flatnonzero(show == s) for s in np.unique(show)}
    shows = [s for s, ix in by_show.items() if len(ix) >= PICS_PER_SHOW]
    show_t, ep_t, kind_t = torch.from_numpy(show), torch.from_numpy(episode), torch.from_numpy(kind)
    for step in range(steps):
        pick = rng.choice(shows, size=min(SHOWS_PER_BATCH, len(shows)), replace=False)
        idx = torch.from_numpy(np.concatenate([rng.choice(by_show[s], PICS_PER_SHOW, replace=False) for s in pick]))
        x = torch.nn.functional.dropout(Zt[idx], 0.2)
        e = torch.nn.functional.normalize(lin(x), dim=1)
        logits = e @ e.T / 0.1
        same = show_t[idx][:, None] == show_t[idx][None, :]
        not_self = ~torch.eye(len(idx), dtype=torch.bool)
        pos = same & (ep_t[idx][:, None] != ep_t[idx][None, :])
        if cross_type:
            k = kind_t[idx]
            pos &= ((k[:, None] == 1) & (k[None, :] == 2)) | ((k[:, None] == 2) & (k[None, :] == 1))
        # same-show pictures that are not positives (same episode, same shot type) are left out of the denominator too
        valid = not_self & (pos | ~same)
        logits = logits.masked_fill(~valid, -1e9)
        logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        has = pos.any(1)
        if not has.any():
            continue
        loss = -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            M.log("    step %d loss %.3f", step, float(loss))
    return lin.weight.detach().numpy().T.copy()


def main(name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pics = pl.read_parquet(EM.OUT / f"{name}_pictures.parquet")
    shot = EV.shot_types()
    ids, X = inputs(name)
    # a picture of a character who appears in two pilot shows is listed under both: train on its first listing only
    meta = pl.DataFrame({"pic_id": ids}).join(pics.unique("pic_id", keep="first", maintain_order=True), on="pic_id", how="left", maintain_order="left")
    split = meta["split"].to_numpy()
    tr = split == "train"
    mu, sd, P = fit_pca(X[tr], PCA_DIM)
    Z = (((X - mu) / sd) @ P).astype(np.float32)
    Z /= Z[tr].std(0) + 1e-6
    show = meta["anime_id"].to_numpy().astype(np.int64)
    # official art has no episode: give every such picture its own negative id so it pairs with any screenshot of the show
    episode = np.array([e if e is not None else -(i + 1) for i, e in enumerate(meta["episode_id"].to_list())], dtype=np.int64)
    kind = np.array([2 if shot.get(p, (False, False))[0] else (1 if shot.get(p, (False, False))[1] else 0) for p in ids], dtype=np.int64)
    M.log("M4 inputs: %d pictures x %d -> PCA %d; training shows %d, pictures %d", len(ids), X.shape[1], Z.shape[1], len(np.unique(show[tr])), int(tr.sum()))

    runs = []
    for st in SETTINGS:
        M.log("  setting %s", st)
        W = train(Z[tr], show[tr], episode[tr], kind[tr], st["cross_type"], st["dim"])
        val = EV.metrics(ids, Z @ W, pics, shot, ("validation",))
        runs.append({**st, "W": W, "val_char_to_background": val["char_to_background"], "val_same_show": val["same_show"]})
        M.log("  validation: character -> background %.3f, same show %.3f", val["char_to_background"], val["same_show"])
    best = max(runs, key=lambda r: r["val_char_to_background"])
    Y = Z @ best["W"]
    np.savez(OUT / "weights.npz", mu=mu, sd=sd, P=P, scale=Z[tr].std(0), W=best["W"])
    np.save(OUT / f"{name}_emb.npy", Y.astype(np.float16))
    pl.DataFrame({"pic_id": ids}).write_parquet(OUT / f"{name}_ids.parquet")

    report = {"chosen": {k: best[k] for k in ("cross_type", "dim")},
              "settings": [{k: r[k] for k in ("cross_type", "dim", "val_char_to_background", "val_same_show")} for r in runs], "test": {}}
    for variant in EV.VARIANTS:
        vids, VX = EV.variant_matrix(variant, name)
        report["test"][variant] = EV.metrics(vids, VX, pics, shot, ("test",))
    report["test"]["PCA input of M4 (no training)"] = EV.metrics(ids, Z, pics, shot, ("test",))
    report["test"]["M4 learned projection"] = EV.metrics(ids, Y, pics, shot, ("test",))
    (OUT / "m4_eval.json").write_text(json.dumps(report, indent=1))
    md = f"Test shows only ({report['test']['M4 learned projection']['shows']} shows, never trained or tuned on). Chosen setting: {report['chosen']}\n\n" + EV.table(report["test"])
    (OUT / "m4_eval.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="pilot")
    main(ap.parse_args().set)
