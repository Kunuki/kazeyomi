"""Image evidence per facet: calibrated out-of-fold probabilities from image features, trained on the text evidence.

Labels: per facet, the TEXT-ONLY fused value (facet_evidence_textonly.npy from 11_evidence_fuse.py: bios + episodes, no image or tag
evidence, otherwise the models learn their own previous output and reach AUC 0.99) binarised: value >= +thr -> high pole,
value <= -thr -> low pole; characters in between are not used for training (unclear). Features: identity-verified
official-art embeddings (whole image WD-EVA02 by default; --features parts_ccip for the CCIP face/hair/body means).
One logistic model per facet, pole and gender (female / male; unknown gender uses the pooled model), 5-fold
cross-validated so that every character's image strength is an out-of-fold prediction (no leakage from its own bio).
Reliability of the image source for a (facet, pole, gender) = max(0, 2 * (held-out AUC - 0.5)), written to
evidence_reliability.json, and only sources with AUC > --min-auc emit items. Output evidence_image.parquet rows:
(character_id, facet, pole, source, strength, note); strength is the lift 2p-1 above the balanced model's base rate. Characters whose bios are silent get image evidence exactly like
everybody else; that is the point.

usage: uv run python pipeline/12_evidence_image.py [--features wd_whole|parts_ccip] [--thr 0.5] [--min-auc 0.58]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import imgfeat as F  # noqa: E402


def per_image_embeddings(cids: list[int], verified: set[int] | None) -> dict[int, np.ndarray]:
    """{character_id: (n_images x 1024) unit-normalised whole-image embeddings} for the agreement check."""
    idx = F.index("wd_eva02_mps").filter(pl.col("kind") == "official_art")
    if verified is not None:
        idx = idx.filter(pl.col("image_id").is_in(list(verified)))
    cset = set(cids)
    out_dir = C.OUT / "emb" / "wd_eva02_mps"
    shards = {s: np.load(out_dir / f"emb_{s:04d}.npy", mmap_mode="r") for s in idx["shard"].unique().to_list()}
    per: dict[int, list] = {}
    for cid, s, r in idx.select(["character_id", "shard", "row"]).iter_rows():
        if cid in cset:
            per.setdefault(cid, []).append(np.asarray(shards[s][r], dtype=np.float64))
    out = {}
    for cid, es in per.items():
        E = np.stack(es)
        out[cid] = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return out


def features(kind: str, cids: list[int], verified: set[int] | None) -> tuple[np.ndarray, np.ndarray, str]:
    """(X, has_row mask, source name) for the requested feature set, rows aligned with cids."""
    if kind == "wd_whole":
        idx = F.index("wd_eva02_mps").filter(pl.col("kind") == "official_art")
        if verified is not None:
            idx = idx.filter(pl.col("image_id").is_in(list(verified)))
        pos = {c: i for i, c in enumerate(cids)}
        out_dir = C.OUT / "emb" / "wd_eva02_mps"
        shards = {s: np.load(out_dir / f"emb_{s:04d}.npy", mmap_mode="r") for s in idx["shard"].unique().to_list()}
        S = np.zeros((len(cids), 1024)); n = np.zeros(len(cids))
        for cid, s, r in idx.select(["character_id", "shard", "row"]).iter_rows():
            if cid in pos:
                S[pos[cid]] += np.asarray(shards[s][r], dtype=np.float64); n[pos[cid]] += 1
        X = S / np.maximum(n, 1)[:, None]
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        return X, n >= 1, "image_official_whole" + ("_verified" if verified is not None else "")
    if kind == "parts_ccip":
        d = C.OUT / "parts_ccip"
        idx = pl.concat([pl.read_parquet(p) for p in sorted(d.glob("index_*.parquet"))])
        E = np.concatenate([np.load(d / f"emb_{s:04d}.npy").astype(np.float32) for s in sorted(idx["shard"].unique().to_list())])
        idx = pl.concat([idx.filter(pl.col("shard") == s).sort("row") for s in sorted(idx["shard"].unique().to_list())])
        ok = (idx["matched"] == "matched").to_numpy()
        pos = {c: i for i, c in enumerate(cids)}
        owner = np.array([pos.get(c, -1) for c in idx["character_id"].to_list()])
        feats = []
        for pi in range(E.shape[1]):
            S = np.zeros((len(cids), E.shape[2])); n = np.zeros(len(cids))
            m = ok & (owner >= 0) & ~np.isnan(E[:, pi, 0])
            np.add.at(S, owner[m], E[m, pi]); np.add.at(n, owner[m], 1)
            M = S / np.maximum(n, 1)[:, None]
            feats.append(M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9))
        X = np.hstack(feats)
        has = np.array([(owner == i).any() for i in range(len(cids))]) if len(cids) < 20000 else np.ones(len(cids), bool)
        return X, has & (np.abs(X).sum(1) > 0), "image_parts_ccip"
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="wd_whole")
    ap.add_argument("--thr", type=float, default=0.5, help="|fused text value| needed to label a character for training")
    ap.add_argument("--min-auc", type=float, default=0.58)
    ap.add_argument("--labels", default="bio", choices=["bio", "text"], help="training labels: bio-only (dispositional) or bio + episode evidence")
    ap.add_argument("--min-clauses", type=int, default=8, help="a character with at least this many bio clauses ...")
    ap.add_argument("--min-facets", type=int, default=5, help="... and clear evidence on this many facets is 'well described': silence on a pole counts as a soft negative")
    ap.add_argument("--soft-weight", type=float, default=0.5, help="sample weight of the soft negatives")
    ap.add_argument("--min-agree", type=float, default=0.6, help="whole-image models: share of the character's verified images that must individually score p >= 0.5")
    ap.add_argument("--max-share", type=float, default=0.25, help="at most this share of the scored characters (per model and gender) may receive an item: a pole that fires for most of the corpus is a prior, not evidence")
    ap.add_argument("--min-lift", type=float, default=0.3, help="smallest lift above the base rate (2p-1) that becomes an evidence item; p = 0.5 is no evidence")
    ap.add_argument("--no-identity", action="store_true", help="do not restrict whole-image features to identity-verified images")
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    cids = C.load_json("char_ids")
    lab = {"bio": "facet_evidence_bioonly", "text": "facet_evidence_textonly"}[a.labels]
    if not (C.OUT / f"{lab}.npy").exists():
        raise SystemExit(f"{lab}.npy missing: run 11_evidence_fuse.py first (image models must be trained on text labels, never on fused values that already contain image evidence)")
    Fv = C.load_array(lab)
    # well-described characters: the bio has at least --min-clauses clauses and clear evidence on at least --min-facets facets;
    # for such a character silence on a pole is a (soft) negative for the image model, otherwise negatives are only the characters
    # whose text states the opposite pole and the model never sees that, e.g., stoic designs are not anxious designs
    cl = pl.read_parquet(C.OUT / "clauses.parquet")
    n_cl = cl.group_by("character_id").len()
    n_clauses = np.zeros(len(cids))
    cpos = {c: i for i, c in enumerate(cids)}
    for c, n_ in n_cl.iter_rows():
        if c in cpos:
            n_clauses[cpos[c]] = n_
    well = (n_clauses >= a.min_clauses) & ((np.abs(Fv) >= a.thr).sum(1) >= a.min_facets)
    C.log("labels from %s; %d well-described characters (>= %d clauses, >= %d clear facets) serve as soft negatives where silent", lab, int(well.sum()), a.min_clauses, a.min_facets)
    facets = C.load_json("facet_evidence_meta")["facets"]
    struct = C.load_json("char_structured")
    g = np.array([v if v is not None else np.nan for v in struct["gender_female"]], dtype=float)
    verified = None
    ip = C.OUT / "parts_ccip" / "identity.parquet"
    if not a.no_identity and ip.exists():
        verified = set(pl.read_parquet(ip).filter(pl.col("matched") == "matched")["image_id"].to_list())
    X, has, source = features(a.features, cids, verified)
    per_image = per_image_embeddings(cids, verified) if a.features == "wd_whole" else None
    C.log("%s: %d characters with features (%s), %d facets", source, int(has.sum()), "identity-verified images" if verified else "all images", len(facets))
    X_mu, X_sd = X[has].mean(0), X[has].std(0) + 1e-9
    Xs = (X - X_mu) / X_sd
    rows = []
    rel: dict[str, float] = {}
    report = []
    for k, f in enumerate(facets):
        for pole, sign in (("high", 1.0), ("low", -1.0)):
            y_all = (sign * Fv[:, k] >= a.thr).astype(int)  # positives: clear text evidence for this pole
            silent = np.abs(Fv[:, k]) < 0.1
            clear = (np.abs(Fv[:, k]) >= a.thr) | (well & silent)  # training set: clear verdict either way, plus well-described silent characters as negatives
            w_all = np.where(np.abs(Fv[:, k]) >= a.thr, 1.0, a.soft_weight)
            for gname, gmask in (("female", g == 1.0), ("male", g == 0.0), ("pooled", np.ones(len(cids), bool))):
                m_train = has & clear & gmask
                if y_all[m_train].sum() < 40 or (len(y_all[m_train]) - y_all[m_train].sum()) < 40:
                    continue
                idx_tr = np.where(m_train)[0]
                proba = np.full(len(cids), np.nan)
                skf = StratifiedKFold(5, shuffle=True, random_state=0)
                for tr, te in skf.split(idx_tr, y_all[idx_tr]):
                    clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(Xs[idx_tr[tr]], y_all[idx_tr[tr]], sample_weight=w_all[idx_tr[tr]])
                    proba[idx_tr[te]] = clf.predict_proba(Xs[idx_tr[te]])[:, 1]
                auc = roc_auc_score(y_all[idx_tr], proba[idx_tr])
                r = max(0.0, 2 * (auc - 0.5))
                key = f"{source}|{f}|{pole}|{gname}"
                rel[key] = round(float(r), 3)
                report.append((f, pole, gname, int(len(idx_tr)), round(float(auc), 3)))
                if auc < a.min_auc:
                    continue
                # score everybody of this gender who has images (unclear and unlabelled characters included) with the full model
                clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(Xs[idx_tr], y_all[idx_tr], sample_weight=w_all[idx_tr])
                target = has & gmask & ~(m_train)  # out-of-training characters: full-model probability
                p_full = np.full(len(cids), np.nan)
                p_full[target] = clf.predict_proba(Xs[target])[:, 1]
                p_full[idx_tr] = proba[idx_tr]  # trained characters: out-of-fold probability
                # population calibration: the balanced model's probabilities are not calibrated to the scored population (its
                # positives are the characters with clear text evidence), so p >= 0.65 can hold for 80% of all characters and a pole
                # becomes a default. Only the most pronounced --max-share of the scored characters of this gender may emit an item.
                scored = np.where(has & gmask & np.isfinite(p_full))[0]
                if gname == "pooled":
                    scored = np.array([i for i in scored if not (g[i] == 1.0 or g[i] == 0.0)], dtype=int)
                cut = np.quantile(p_full[scored], 1.0 - a.max_share) if len(scored) else np.inf
                for i in np.where(has & gmask)[0]:
                    if gname == "pooled" and (g[i] == 1.0 or g[i] == 0.0):
                        continue  # gendered models take precedence
                    p = p_full[i]
                    if not (np.isfinite(p) and p >= cut):
                        continue
                    # the model is class-balanced, so p = 0.5 is the base rate: no information. Evidence is the lift above it
                    # (2p - 1), and only clear lift is emitted; otherwise half the corpus gets a weak row for every pole and
                    # the image side acts as an intercept that decides characters whose bios are silent.
                    lift = 2.0 * p - 1.0 if np.isfinite(p) else -1.0
                    if lift >= a.min_lift:
                        agree = None
                        if per_image is not None and cids[i] in per_image:
                            Ei = per_image[cids[i]]
                            pi_ = clf.predict_proba((Ei - X_mu) / X_sd)[:, 1]
                            agree = float((pi_ >= 0.5).mean())
                            if agree < a.min_agree:
                                continue  # the pictures disagree: no evidence
                        rows.append({"character_id": cids[i], "facet": f, "pole": pole, "source": f"{source}_{gname}", "strength": round(float(lift), 4),
                                     "note": f"{source.replace('_', ' ')} ({gname} model, AUC {auc:.2f}, p {p:.2f}" + (f", {int(round(100 * agree))}% of {len(per_image[cids[i]])} images agree)" if agree is not None else ")"), "ref": None})
    df = pl.DataFrame(rows) if rows else pl.DataFrame({"character_id": [], "facet": [], "pole": [], "source": [], "strength": [], "note": [], "ref": []})
    out = C.OUT / "evidence_image.parquet"
    if out.exists() and a.features != "wd_whole":  # keep items of other image sources
        old = pl.read_parquet(out).filter(~pl.col("source").str.starts_with(source))
        df = pl.concat([old, df], how="diagonal")
    df.write_parquet(out)
    rel_path = C.OUT / "evidence_reliability.json"
    rel_all = json.loads(rel_path.read_text()) if rel_path.exists() else {}
    # the fuser looks reliability up by item source: aggregate per (source_gender) as the mean over facets/poles with items
    by_src: dict[str, list[float]] = {}
    for key, r in rel.items():
        src, f, pole, gname = key.split("|")
        by_src.setdefault(f"{src}_{gname}", []).append(r)
    rel_all.update({s: round(float(np.mean(v)), 3) for s, v in by_src.items()})
    rel_all.update({k: v for k, v in rel.items()})
    rel_path.write_text(json.dumps(rel_all, indent=1))
    C.log("image evidence: %d items from %d characters; reliability per source %s", df.height, df["character_id"].n_unique() if df.height else 0,
          {s: round(float(np.mean(v)), 3) for s, v in by_src.items()})
    good = sorted([r for r in report if r[4] >= a.min_auc], key=lambda r: -r[4])
    C.log("facet/pole/gender models above AUC %.2f: %d of %d; best: %s", a.min_auc, len(good), len(report), ", ".join(f"{f}-{p}/{gn} {auc}" for f, p, gn, n, auc in good[:12]))
    C.save_json("evidence_image_report", [{"facet": f, "pole": p, "gender": gn, "n_train": n, "auc": auc} for f, p, gn, n, auc in report])


if __name__ == "__main__":
    main()
