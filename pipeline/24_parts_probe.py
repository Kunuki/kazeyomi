"""Part-wise design clusters and probes: do eyes, mouth, hair, face, body predict traits separately, and merged?

Reads the segmented embeddings from 23_parts.py (official art; group pictures dropped by face share / face count),
then per part: (1) per-character mean embedding, (2) k-means "design types" on image-level part embeddings and the
per-character type histogram, (3) ridge probes from each part (and from all parts merged) to the lexical trait
z-scores and to a text experiment's archetype weights. Writes
  parts_clusters_<part>   signal: one card per design type with the descriptors it raises, exemplar characters and
                          exemplar crops (image_id + box, served by the UI's /crop route)
  design_parts            signal: per character its top design types per part and its own best crops
  parts_traits            image_probe: which part predicts which descriptor (R² per descriptor per part)
  <exp>__parts            image_probe: archetype weights predicted from each part and merged (w_face, w_eyes, ...)

usage: uv run python pipeline/24_parts_probe.py [--exp aa_nn_traits_adj_sel_c_k10] [--traits adj_sel] [--k 32]
         [--min-face-share 0.01] [--max-faces 3] [--min-images 2]
"""
from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

tagprobe = import_module("30_tag_probe")
PARTS = ["whole", "face", "eyes", "mouth", "hair", "body"]
IN = C.OUT / "parts"


def load_parts(min_face_share: float, max_faces: int) -> tuple[pl.DataFrame, np.ndarray]:
    idx = pl.concat([pl.read_parquet(p) for p in sorted(IN.glob("index_*.parquet"))])
    E = np.concatenate([np.load(IN / f"emb_{s:04d}.npy").astype(np.float32) for s in sorted(idx["shard"].unique().to_list())])
    idx = pl.concat([idx.filter(pl.col("shard") == s).sort("row") for s in sorted(idx["shard"].unique().to_list())])
    boxes = [json.loads(b) for b in idx["boxes"].to_list()]
    # 23_parts (dinov2): group pictures filtered by face count / face share; 25_parts_ccip: identity-matched faces only
    ok = np.array([
        (b.get("matched") in ("single", "matched")) if "matched" in b else (b.get("n_faces", 0) <= max_faces and b.get("face_share", 0) >= min_face_share)
        for b in boxes
    ])
    for p in PARTS:  # drop part crops from group pictures and tiny faces (the whole image, when present, is kept)
        if p != "whole":
            E[~ok, PARTS.index(p)] = np.nan
    idx = idx.with_columns(pl.Series("ok", ok), pl.Series("face_share", [b.get("face_share", 0.0) for b in boxes]))
    return idx, E


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=None, help="text experiment whose archetype weights to predict")
    ap.add_argument("--traits", default="adj_sel", help="descriptor set for the trait probe (trait_scores_<set>)")
    ap.add_argument("--k", type=int, default=32, help="design types per part")
    ap.add_argument("--min-face-share", type=float, default=0.01)
    ap.add_argument("--max-faces", type=int, default=3)
    ap.add_argument("--min-images", type=int, default=2)
    ap.add_argument("--n-traits", type=int, default=300, help="most variable descriptors to probe")
    ap.add_argument("--encoder", default="dinov2", help="dinov2 (23_parts.py, all parts) | ccip (25_parts_ccip.py, face/hair/body)")
    ap.add_argument("--identity", action="store_true", help="use only images whose face was identity-verified by 25_parts_ccip.py (parts_ccip/identity.parquet)")
    ap.add_argument("--n-crops", type=int, default=4, help="crops per part per character shown in the UI (different images)")
    a = ap.parse_args()
    global PARTS, IN
    if a.encoder == "ccip":
        IN = C.OUT / "parts_ccip"
        PARTS = ["face", "hair", "body"]
    idx, E = load_parts(a.min_face_share, a.max_faces)
    if a.identity:
        ident = pl.read_parquet(C.OUT / "parts_ccip" / "identity.parquet")
        verified = set(ident.filter(pl.col("matched") == "matched")["image_id"].to_list())
        ok_id = np.array([i in verified for i in idx["image_id"].to_list()])
        for p_ in PARTS:
            E[~ok_id, PARTS.index(p_)] = np.nan
        idx = idx.with_columns(pl.Series("ok", idx["ok"].to_numpy() & ok_id))
        C.log("identity filter: %d of %d images verified as the tagged character", int(ok_id.sum()), idx.height)
    suffix = "" if a.encoder == "dinov2" else f"_{a.encoder}"
    enc_name = "dinov2_vits14_224" if a.encoder == "dinov2" else "ccip"
    C.log("%d images, %d usable for parts (face share >= %.2f, <= %d faces); %d characters", idx.height, int(idx["ok"].sum()),
          a.min_face_share, a.max_faces, idx["character_id"].n_unique())
    cids_all = C.load_json("char_ids")
    pos = {c: i for i, c in enumerate(cids_all)}
    owner = np.array([pos.get(c, -1) for c in idx["character_id"].to_list()])
    image_ids = idx["image_id"].to_numpy()
    boxes = [json.loads(b) for b in idx["boxes"].to_list()]

    # ---- per character per part: mean embedding, counts
    means: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    for pi, part in enumerate(PARTS):
        X = E[:, pi]
        have = ~np.isnan(X[:, 0]) & (owner >= 0)
        S = np.zeros((len(cids_all), X.shape[1]), dtype=np.float64)
        n = np.zeros(len(cids_all), dtype=int)
        np.add.at(S, owner[have], X[have])
        np.add.at(n, owner[have], 1)
        M = S / np.maximum(n, 1)[:, None]
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        means[part], counts[part] = M, n
    CROP_PARTS = [p for p in PARTS if p != "whole"]
    rows = np.where(counts["face"] >= a.min_images)[0]  # a part missing for a character is a zero vector (= the mean after standardisation)
    cids = [cids_all[i] for i in rows]
    C.log("characters with >= %d usable face images: %d (missing parts per character: %s)", a.min_images, len(rows),
          {p: int((counts[p][rows] == 0).sum()) for p in CROP_PARTS})

    # ---- design types per part (k-means on image-level embeddings) and per-character histograms
    from sklearn.cluster import MiniBatchKMeans

    labels: dict[str, np.ndarray] = {}
    hists: dict[str, np.ndarray] = {}
    centers: dict[str, np.ndarray] = {}
    for pi, part in enumerate(PARTS):
        X = E[:, pi]
        have = ~np.isnan(X[:, 0])
        km = MiniBatchKMeans(n_clusters=a.k, random_state=0, batch_size=4096, n_init=3).fit(X[have])
        lab = np.full(len(X), -1)
        lab[have] = km.labels_
        labels[part], centers[part] = lab, km.cluster_centers_
        Hc = np.zeros((len(cids_all), a.k))
        m = have & (owner >= 0)
        np.add.at(Hc, (owner[m], lab[m]), 1.0)
        hists[part] = Hc / np.maximum(Hc.sum(1, keepdims=True), 1)
    # trait z-scores for naming the design types and for the trait probe
    Z = C.load_array(f"trait_scores_{a.traits}").astype(np.float64)
    tn = C.load_json(f"trait_names_{a.traits}")
    Zr = np.nan_to_num(Z[rows], nan=0.0)
    for part in PARTS:
        Hc = hists[part][rows]
        cards = []
        for c in range(a.k):
            share = Hc[:, c]
            if share.sum() < 1e-9:
                continue
            # descriptors raised by this design type: share-weighted mean z minus overall mean z
            dz = (share @ Zr) / (share.sum() + 1e-9) - Zr.mean(0)
            top = np.argsort(-dz)[:10]
            members = np.where((labels[part] == c) & (owner >= 0))[0]
            d2 = ((E[members, PARTS.index(part)] - centers[part][c]) ** 2).sum(1)
            best = members[np.argsort(d2)[:14]]
            crops = [{"image_id": int(image_ids[i]), "character_id": int(idx["character_id"][int(i)]), "box": boxes[i].get("hair" if part == "hair" else part) if part != "eyes" else (boxes[i].get("eyes") or [None])[0]}
                     for i in best]
            crops = [cr for cr in crops if part == "whole" or cr["box"]]
            cards.append({"idx": c, "label": f"{part} type {c}", "keywords": [tn[j] for j in top[:8]],
                          "top_units": [[tn[j], round(float(dz[j]), 3)] for j in top], "exemplars": [cids[i] for i in np.argsort(-share)[:20]],
                          "mass": round(float(share.mean()), 4), "crops": crops, "n_images": int((labels[part] == c).sum())})
        C.write_experiment(f"parts_clusters_{part}{suffix}", "signal", {"k": a.k, "part": part, "traits": a.traits, "encoder": enc_name},
                           {"archetypes": cards, "metrics": {"n_images": int((labels[part] >= 0).sum()), "n_characters": len(rows)}, "inputs": {"part": part}}, {})

    # ---- per-character design profile: top types per part, several crops per part from different images, and how
    # consistent the images are (share of images in the modal design type; mean pairwise cosine of the part embeddings)
    prof: dict[int, dict] = {}
    for r_i, i in enumerate(rows):
        d = {"extra": {"parts": {}, "crops": {}, "consistency": {}}}
        imgs = np.where(owner == i)[0]
        for pi, part in enumerate(PARTS):
            h = hists[part][i]
            d["extra"]["parts"][part] = [[int(c), round(float(h[c]), 2)] for c in np.argsort(-h)[:3] if h[c] > 0]
            cand = [j for j in imgs if not np.isnan(E[j, pi, 0])]
            if len(cand) >= 1:
                X = E[cand, pi]
                Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
                if len(cand) >= 2:
                    S = Xn @ Xn.T
                    cos_mean = float((S.sum() - len(cand)) / (len(cand) * (len(cand) - 1)))
                    labs = labels[part][cand]
                    modal = float(np.bincount(labs[labs >= 0]).max() / max(1, (labs >= 0).sum())) if (labs >= 0).any() else None
                else:
                    cos_mean, modal = None, None
                d["extra"]["consistency"][part] = {"n": len(cand), "cos": None if cos_mean is None else round(cos_mean, 3), "modal_share": None if modal is None else round(modal, 2)}
            if cand and part != "whole":
                cand = sorted(cand, key=lambda j: -boxes[j].get("face_share", 0))[: a.n_crops]
                crops_ = []
                for j in cand:
                    b = boxes[j].get("eyes")[0] if part == "eyes" and boxes[j].get("eyes") else boxes[j].get(part)
                    if b:
                        crops_.append({"image_id": int(image_ids[j]), "box": b, "type": int(labels[part][j])})
                if crops_:
                    d["extra"]["crops"][part] = crops_
        d["extra"]["n_images"] = int(counts["face"][i])
        prof[cids[r_i]] = d
    C.write_experiment(f"design_parts{suffix}", "signal", {"k": a.k}, {"archetypes": [], "metrics": {"n_characters": len(rows)}, "inputs": {"parts": PARTS, "encoder": enc_name}}, prof)

    # ---- probes: traits per part. Gender dominates every image representation, so each target is also probed after
    # regressing out the parsed gender (structured feature): "what do the parts predict beyond gender?"
    keep_t = np.argsort(-np.nan_to_num(Z, nan=0).std(0))[: a.n_traits]
    Yt = Zr[:, keep_t]
    struct = C.load_json("char_structured")
    g = np.array([struct["gender_female"][i] if struct["gender_female"][i] is not None else np.nan for i in rows], dtype=float)
    g = np.nan_to_num(g, nan=float(np.nanmean(g)))
    G = np.column_stack([np.ones(len(g)), g])

    def residualise(Y: np.ndarray) -> np.ndarray:
        beta = np.linalg.lstsq(G, Y, rcond=None)[0]
        return Y - G @ beta

    Yt_res = residualise(Yt)
    g_raw = np.array([struct["gender_female"][i] for i in rows], dtype=object)
    mask_f = np.array([v == 1.0 for v in g_raw])
    mask_m = np.array([v == 0.0 for v in g_raw])
    C.log("gender groups: %d female, %d male, %d unknown", int(mask_f.sum()), int(mask_m.sum()), int((~mask_f & ~mask_m).sum()))

    def probe_by_gender(X: np.ndarray, Y: np.ndarray):
        """One independent ridge model per gender; every character is predicted by the model of its own gender (unknown
        gender: pooled model). Returns per-group held-out R² and the own-gender predictions."""
        pred = np.zeros_like(Y)
        r2 = {}
        for key, m in (("f", mask_f), ("m", mask_m)):
            if m.sum() < 150:
                continue
            r2_g, pred_g, _ = tagprobe.probe(X[m], Y[m])
            pred[m] = pred_g
            r2[key] = r2_g
        rest = ~mask_f & ~mask_m
        if rest.any():
            _, pred_all, _ = tagprobe.probe(X, Y)
            pred[rest] = pred_all[rest]
        return r2, pred
    feats = {part: means[part][rows] for part in PARTS}
    feats["merged"] = np.hstack([means[p][rows] for p in CROP_PARTS])
    if "whole" in PARTS:
        feats["merged+whole"] = np.hstack([means[p][rows] for p in PARTS])
    # baseline on the same characters: whole-image WD-EVA02 embedding (the earlier image probe's feature)
    try:
        import imgfeat as F

        wd = F.character_means("wd_eva02_mps", cids_all, min_images=1)["official"]
        wd_pos = {int(r): i for i, r in enumerate(wd[1])}
        feats["wd_whole"] = np.array([wd[0][wd_pos[i]] if i in wd_pos else np.zeros(wd[0].shape[1]) for i in rows])
    except Exception as e:  # noqa: BLE001
        C.log("no WD baseline: %s", e)
    feats_h = {f"hist_{part}": hists[part][rows] for part in CROP_PARTS}
    feats_h["hist_merged"] = np.hstack([hists[p][rows] for p in CROP_PARTS])
    trait_res: dict = {}
    best_part = np.full(len(keep_t), "", dtype=object)
    best_r2 = np.full(len(keep_t), -9.0)
    for name, X in {**feats, **feats_h}.items():
        r2, _, _ = tagprobe.probe(X, Yt)
        r2g, _, _ = tagprobe.probe(X, Yt_res)
        r2s, _ = probe_by_gender(X, Yt)  # independent model per gender
        trait_res[name] = {"r2_mean": round(float(r2.mean()), 4), "r2_mean_beyond_gender": round(float(r2g.mean()), 4),
                           "top": [[tn[keep_t[j]], round(float(r2[j]), 3)] for j in np.argsort(-r2)[:15]],
                           "top_beyond_gender": [[tn[keep_t[j]], round(float(r2g[j]), 3)] for j in np.argsort(-r2g)[:15]]}
        for key, label in (("f", "female"), ("m", "male")):
            if key in r2s:
                trait_res[name][f"r2_mean_{label}"] = round(float(r2s[key].mean()), 4)
                trait_res[name][f"top_{label}"] = [[tn[keep_t[j]], round(float(r2s[key][j]), 3)] for j in np.argsort(-r2s[key])[:15]]
        if "f" in r2s and "m" in r2s:  # gender-specific cues: predictable in one gender, not the other
            d = r2s["f"] - r2s["m"]
            trait_res[name]["female_specific"] = [[tn[keep_t[j]], round(float(r2s["f"][j]), 3), round(float(r2s["m"][j]), 3)] for j in np.argsort(-d)[:10] if r2s["f"][j] > 0.03]
            trait_res[name]["male_specific"] = [[tn[keep_t[j]], round(float(r2s["m"][j]), 3), round(float(r2s["f"][j]), 3)] for j in np.argsort(d)[:10] if r2s["m"][j] > 0.03]
        if not name.startswith("hist") and name not in ("merged", "merged+whole", "whole", "wd_whole"):
            upd = r2g > best_r2
            best_r2[upd], best_part[upd] = r2g[upd], name
        C.log("traits <- %-13s R2 %.4f | beyond gender %.4f | within female %.4f within male %.4f | F: %s | M: %s", name, r2.mean(), r2g.mean(),
              r2s["f"].mean() if "f" in r2s else float("nan"), r2s["m"].mean() if "m" in r2s else float("nan"),
              ", ".join(f"{t} {v:.2f}" for t, v in trait_res[name].get("top_female", [])[:5]), ", ".join(f"{t} {v:.2f}" for t, v in trait_res[name].get("top_male", [])[:5]))
    rng = np.random.default_rng(0)
    r2n, _, _ = tagprobe.probe(feats["merged"], Yt[rng.permutation(len(Yt))], folds=3)
    trait_res["null_merged"] = round(float(r2n.mean()), 4)
    by_part = {p: [[tn[keep_t[j]], round(float(best_r2[j]), 3)] for j in np.argsort(-best_r2) if best_part[j] == p][:12] for p in CROP_PARTS}
    C.write_experiment(f"parts_traits{suffix}", "image_probe", {"traits": a.traits, "n_traits": a.n_traits, "min_images": a.min_images},
                       {"archetypes": [], "metrics": trait_res, "best_part_per_trait": by_part, "inputs": {"encoder": enc_name}}, {})

    # ---- probes: archetype weights per part
    if a.exp:
        ecids, W, meta = tagprobe.load_text_experiment(a.exp)
        epos = {c: i for i, c in enumerate(ecids)}
        Y = np.array([W[epos[c]] if c in epos else W.mean(0) for c in cids])
        res: dict = {}
        per_char = {c: {"w": [round(float(x), 4) for x in Y[i]], "extra": {"n_images": int(counts["face"][rows[i]])}} for i, c in enumerate(cids)}
        Y_res = residualise(Y)
        for name, X in {**feats, **feats_h}.items():
            r2, pred_pooled, _ = tagprobe.probe(X, Y)
            r2g, _, _ = tagprobe.probe(X, Y_res)
            r2s, pred = probe_by_gender(X, Y)  # stored predictions come from the character's own-gender model
            res[name] = {"r2_mean": round(float(r2.mean()), 4), "r2": [round(float(x), 3) for x in r2],
                         "r2_mean_beyond_gender": round(float(r2g.mean()), 4), "r2_beyond_gender": [round(float(x), 3) for x in r2g]}
            for key, label in (("f", "female"), ("m", "male")):
                if key in r2s:
                    res[name][f"r2_mean_{label}"] = round(float(r2s[key].mean()), 4)
                    res[name][f"r2_{label}"] = [round(float(x), 3) for x in r2s[key]]
            if name in PARTS or name == "merged":
                key = "w_" + name
                for i, c in enumerate(cids):
                    p = np.clip(pred[i], 0, None)
                    per_char[c]["extra"][key] = [round(float(x), 4) for x in p / max(p.sum(), 1e-9)]
                    per_char[c]["extra"]["gender_model"] = "female" if mask_f[i] else "male" if mask_m[i] else "pooled"
            C.log("%s <- %-13s R2 %.4f | beyond gender %.4f | within female %.4f within male %.4f | per archetype (F) %s", a.exp, name, r2.mean(), r2g.mean(),
                  r2s["f"].mean() if "f" in r2s else float("nan"), r2s["m"].mean() if "m" in r2s else float("nan"), " ".join(f"{x:.2f}" for x in r2s.get("f", [])))
        r2n, _, _ = tagprobe.probe(feats["merged"], Y[rng.permutation(len(Y))], folds=3)
        res["null_merged"] = round(float(r2n.mean()), 4)
        C.write_experiment(f"{a.exp}__parts{suffix}", "image_probe", {"target": a.exp, "k": a.k, "min_images": a.min_images},
                           {"archetypes": meta["archetypes"], "metrics": res, "inputs": {"encoder": enc_name, "target": a.exp}}, per_char)


if __name__ == "__main__":
    main()
