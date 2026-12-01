"""Shared pieces of the image -> profile experiment (Stage 1 step A): data, targets, model, metrics.

Data: the profile data set v1 (dataset/README.md): results/dataset_v1/{labels,characters}.parquet and the local picture table
data/dataset/v1/images.parquet; inputs are the stored WD-EVA02 pre-logits of the usable pictures (one character per picture,
identity-checked). Nothing here trains on the test franchises.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "results" / "dataset_v1" / "labels.parquet"
CHARACTERS = ROOT / "results" / "dataset_v1" / "characters.parquet"
IMAGES = ROOT / "data" / "dataset" / "v1" / "images.parquet"
EMB_ROOT = ROOT / "data" / "scratch" / "dere" / "emb"
FEATURE_EMB = ROOT / "data" / "dataset" / "features" / "emb"
LEXICON = ROOT / "pipeline" / "lexicon_curated.json"  # read-only: the locked dere type definitions
OUT = ROOT / "data" / "experiments" / "image_profile"
SEED = 20261201
PRONOUNCED = 0.7  # a pole is pronounced at >= 0.7 (the results' n_pronounced)
DERE_PRONOUNCED = 0.5  # a dere type is pronounced at score >= 0.5 (every group of its definition at least half evidenced)
MIN_POS = 20  # AUCs are reported where the test split has at least this many pronounced characters


# ----------------------------------------------------------------------------- targets


def facet_names(labels: pl.DataFrame) -> list[str]:
    return [c[len("fused_"):-len("_high")] for c in labels.columns if c.startswith("fused_") and c.endswith("_high")]


def dere_types() -> dict[str, dict]:
    lex = json.loads(LEXICON.read_text())["dere_types"]
    return {k: v for k, v in lex.items() if not k.startswith("_")}


def dere_scores(H: np.ndarray, L: np.ndarray, facets: list[str], defs: dict[str, dict]) -> dict[str, np.ndarray]:
    """The locked dere type scores (pipeline/50_review.py dere_scores, vectorised) from pole evidence H (high) and L (low):
    a group is the mean / max / min of its pole terms ('!' = 1 when the pole is absent, 0 when >= 0.9), groups combine by
    geometric mean. Applied to the fused poles it reproduces the results DB exactly; applied to the text-only poles it gives the
    text-only dere scores. (The current definitions use no layer terms; a layer term would fall back to the any-layer pole at
    half weight, as in the locked code, since layer arrays are not part of the data set.)"""
    fpos = {f: i for i, f in enumerate(facets)}
    out = {}
    for name, d in defs.items():
        aggs = d.get("aggs") or ["mean"] * len(d["groups"])
        gs = []
        for gi, grp in enumerate(d["groups"]):
            vals = []
            for t in grp:
                neg = t.startswith("!")
                t = t[1:] if neg else t
                layered = ":" in t
                if layered:
                    t = t.split(":", 1)[1]
                f = t[:-1]
                if f not in fpos:
                    continue
                v = (H if t.endswith("+") else L)[:, fpos[f]].astype(np.float64)
                if layered:
                    v = 0.5 * v
                if neg:
                    v = 1.0 - np.clip((v - 0.5) / 0.4, 0.0, 1.0)
                vals.append(v)
            agg = aggs[gi] if gi < len(aggs) else "mean"
            V = np.stack(vals, 1) if vals else np.zeros((H.shape[0], 1))
            gs.append(V.max(1) if agg == "max" else V.min(1) if agg == "min" else V.mean(1))
        G = np.stack(gs, 1)
        out[name] = np.round(np.prod(G, 1) ** (1.0 / len(gs)), 3)
    return out


def col_safe(name: str) -> str:
    import re

    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


@dataclass
class Targets:
    """Per character (rows aligned with `cids`): Y (n x T) in [0, 1], M (n x T) 1 where the target is known, names (T)."""

    cids: np.ndarray
    Y: np.ndarray
    M: np.ndarray
    names: list[str]
    kinds: list[str]  # pole / dere / loli per target
    display: dict[str, str] = field(default_factory=dict)


def build_targets(labels: pl.DataFrame, which: str) -> Targets:
    """which = 'full' (the locked fused poles and dere scores) or 'text' (text-only poles and the dere scores computed from them);
    both get the locked loli / shota probability as the last target (it has no text-only version)."""
    facets = facet_names(labels)
    pre = "fused" if which == "full" else "text"
    poles = [f"{f}_{p}" for f in facets for p in ("high", "low")]
    P = np.stack([labels[f"{pre}_{f}_{p}"].to_numpy().astype(np.float64) for f in facets for p in ("high", "low")], 1)
    defs = dere_types()
    if which == "full":
        D = np.stack([labels[f"dere_{col_safe(t)}"].to_numpy().astype(np.float64) for t in defs], 1)
    else:
        H = np.stack([labels[f"text_{f}_high"].to_numpy() for f in facets], 1)
        L = np.stack([labels[f"text_{f}_low"].to_numpy() for f in facets], 1)
        sc = dere_scores(H, L, facets, defs)
        D = np.stack([sc[t] for t in defs], 1)
    loli = labels["loli_p"].to_numpy().astype(np.float64)
    Y = np.hstack([P, D, np.nan_to_num(loli, nan=0.0)[:, None]])
    M = np.ones_like(Y)
    M[:, -1] = np.isfinite(loli)
    names = poles + [f"dere_{col_safe(t)}" for t in defs] + ["loli_p"]
    kinds = ["pole"] * len(poles) + ["dere"] * len(defs) + ["loli"]
    return Targets(labels["character_id"].to_numpy(), Y.astype(np.float32), M.astype(np.float32), names, kinds)


def pole_display(labels_facets: list[str]) -> dict[str, str]:
    """facet_high / facet_low -> 'Warm' / 'Cold' (results DB facet table)."""
    import sqlite3

    con = sqlite3.connect(f"file:{ROOT / 'results' / 'kazeyomi.sqlite'}?mode=ro", uri=True)
    out = {}
    for f, lo, hi in con.execute("SELECT facet, low_pole, high_pole FROM facet"):
        out[f"{f}_high"] = hi
        out[f"{f}_low"] = lo
    con.close()
    return out


# ----------------------------------------------------------------------------- pictures


def usable_pictures() -> pl.DataFrame:
    img = pl.read_parquet(IMAGES, columns=["image_id", "character_id", "kind", "source", "rating", "emb_store", "emb_shard", "emb_row",
                                           "usable", "split", "local_path"])
    return img.filter(pl.col("usable") & pl.col("emb_shard").is_not_null()).sort("image_id")


def load_embeddings(pics: pl.DataFrame, emb_root: Path = EMB_ROOT) -> np.ndarray:
    """(n x 1024) float32 WD-EVA02 pre-logits of the given pictures, in row order."""
    X = None
    for (store, shard), g in pics.with_row_index("_i").group_by(["emb_store", "emb_shard"]):
        base = FEATURE_EMB if store == "dataset_features" else emb_root / store  # dataset/features.py writes its own store
        E = np.load(base / f"emb_{int(shard):04d}.npy", mmap_mode="r")
        if X is None:
            X = np.zeros((pics.height, E.shape[1]), dtype=np.float32)
        X[g["_i"].to_numpy()] = np.asarray(E[g["emb_row"].to_numpy()], dtype=np.float32)
    return X if X is not None else np.zeros((0, 1024), dtype=np.float32)


# ----------------------------------------------------------------------------- model


def make_model(d_in: int, d_out: int, hidden: int, dropout: float):
    import torch.nn as nn

    if hidden:
        return nn.Sequential(nn.Dropout(dropout / 2), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out))
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, d_out))


@dataclass
class Fit:
    config: dict
    state: dict
    mu: np.ndarray
    sd: np.ndarray
    names: list[str]
    epochs: int
    history: list[dict]


def train_head(X: np.ndarray, Y: np.ndarray, M: np.ndarray, w: np.ndarray, config: dict, Xv=None, Yv=None, Mv=None, wv=None,
               epochs: int = 40, patience: int = 5, seed: int = SEED, device: str = "cpu", log=None) -> Fit:
    """Multi-task soft-target BCE (masked), each picture weighted by w (1 / pictures of its character, so every character counts
    the same). With a validation set: early stopping on its weighted BCE; without: exactly `epochs` epochs."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = make_model(X.shape[1], Y.shape[1], config["hidden"], config["dropout"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=config.get("lr", 1e-3), weight_decay=config["wd"])
    Xt = torch.from_numpy((X - mu) / sd).float()
    Yt, Mt, wt = torch.from_numpy(Y).float(), torch.from_numpy(M).float(), torch.from_numpy(w / w.mean()).float()
    if Xv is not None:
        Xvt = torch.from_numpy((Xv - mu) / sd).float().to(device)
        Yvt, Mvt, wvt = (torch.from_numpy(a).float().to(device) for a in (Yv, Mv, wv / wv.mean()))
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    best, best_state, best_ep, bad, hist = np.inf, None, 0, 0, []
    bs = config.get("batch", 512)
    for ep in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(X))
        tot = 0.0
        for s in range(0, len(order), bs):
            b = torch.from_numpy(order[s:s + bs])
            xb, yb, mb, wb = Xt[b].to(device), Yt[b].to(device), Mt[b].to(device), wt[b].to(device)
            loss = ((bce(net(xb), yb) * mb).sum(1) * wb).sum() / ((mb.sum(1) * wb).sum() + 1e-9)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(b)
        rec = {"epoch": ep, "train_loss": tot / len(X)}
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                lv = float(((bce(net(Xvt), Yvt) * Mvt).sum(1) * wvt).sum() / ((Mvt.sum(1) * wvt).sum() + 1e-9))
            rec["val_loss"] = lv
            if lv < best - 1e-5:
                best, best_ep, bad = lv, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
        hist.append(rec)
        if log:
            log(rec)
        if Xv is not None and bad >= patience:
            break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        best_ep = hist[-1]["epoch"]
    return Fit(dict(config), best_state, mu.astype(np.float32), sd.astype(np.float32), [], best_ep, hist)


def predict(fit: Fit, X: np.ndarray, batch: int = 8192) -> np.ndarray:
    import torch

    net = make_model(X.shape[1], len(fit.names) or next(reversed(fit.state.values())).shape[0], fit.config["hidden"], fit.config["dropout"])
    net.load_state_dict(fit.state)
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            x = torch.from_numpy((X[s:s + batch] - fit.mu) / fit.sd).float()
            out.append(torch.sigmoid(net(x)).numpy())
    return np.vstack(out) if out else np.zeros((0, len(fit.names)), dtype=np.float32)


def save_fit(fit: Fit, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": fit.config, "state": fit.state, "mu": fit.mu, "sd": fit.sd, "names": fit.names, "epochs": fit.epochs,
                "history": fit.history}, path)


def load_fit(path: Path) -> Fit:
    import torch

    d = torch.load(path, weights_only=False)
    return Fit(d["config"], d["state"], d["mu"], d["sd"], d["names"], d["epochs"], d["history"])


# ----------------------------------------------------------------------------- metrics


def auc(score: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC of score for pos vs neg (boolean masks), ties counted half. NaN without both classes."""
    from scipy.stats import rankdata

    s = np.concatenate([score[pos], score[neg]])
    n1, n0 = int(pos.sum()), int(neg.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def classes(y: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Pronounced vs absent: poles >= 0.7 vs 0; dere types >= 0.5 vs 0."""
    thr = PRONOUNCED if kind == "pole" else DERE_PRONOUNCED
    return y >= thr, y == 0


def bootstrap_auc(score: np.ndarray, pos: np.ndarray, neg: np.ndarray, n: int = 1000, seed: int = SEED) -> tuple[float, float]:
    """95% interval of the AUC over characters (resampled with replacement)."""
    rng = np.random.default_rng(seed)
    idx = np.where(pos | neg)[0]
    vals = []
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True)
        p, q = pos[b], neg[b]
        if p.sum() and q.sum():
            vals.append(auc(score[b], p, q))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def char_mean(pred: np.ndarray, owner: np.ndarray, cids: np.ndarray) -> np.ndarray:
    """Mean prediction per character (rows aligned with cids; NaN where the character has no picture)."""
    pos = {c: i for i, c in enumerate(cids)}
    rows = np.array([pos.get(c, -1) for c in owner], dtype=np.int64)
    keep = rows >= 0  # pictures of other characters are ignored
    S = np.zeros((len(cids), pred.shape[1]))
    n = np.zeros(len(cids))
    np.add.at(S, rows[keep], pred[keep])
    np.add.at(n, rows[keep], 1)
    out = S / np.maximum(n, 1)[:, None]
    out[n == 0] = np.nan
    return out
