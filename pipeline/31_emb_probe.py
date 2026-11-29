"""Design A, step 2: predict text archetypes from image EMBEDDINGS per source (official / fan / screenshot).

RidgeCV from the per-character mean image embedding (20_embed_images.py output) to the memberships of a text
experiment; out-of-fold R^2 per archetype per source, plus official+fan concatenated vs each alone (do the two
lines of evidence carry independent information?). Predicted vectors are stored per character so the UI can show
"text" vs "from official art" vs "from fan art" side by side, with the official/fan perception gap.
Visual predictors are named by converting the probe's direction back to WD tag space
(imgutils.tagging.convert_wd14_emb_to_prediction on the archetype-direction embedding).

usage: uv run python pipeline/31_emb_probe.py --exp aa_bio_embed_k8 [--model EVA02_Large] [--min-images 2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import imgfeat as F  # noqa: E402
from textexp import load_ids  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

tagprobe = import_module("30_tag_probe")


def visual_names(model: str, direction: np.ndarray, n: int = 10) -> list[list]:
    """Tags whose probability rises most when moving the mean embedding along `direction` (WD models only)."""
    if model == "ccip":
        return []
    from imgutils.tagging import convert_wd14_emb_to_prediction
    from imgutils.tagging.wd14 import _get_wd14_labels

    model = {"wd_eva02_mps": "EVA02_Large", "wd_vit_mps": "ViT_Large"}.get(model, model)  # embedding set -> tagger name

    names, _, general, _ = _get_wd14_labels(model)
    base = np.zeros_like(direction)
    p_plus = convert_wd14_emb_to_prediction((direction / (np.linalg.norm(direction) + 1e-9)).astype(np.float32), model_name=model, fmt="prediction")
    p_base = convert_wd14_emb_to_prediction(base.astype(np.float32), model_name=model, fmt="prediction")
    delta = np.asarray(p_plus) - np.asarray(p_base)
    gi = np.array(general)
    order = gi[np.argsort(-delta[gi])[:n]]
    return [[names[i], round(float(delta[i]), 4)] for i in order]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="EVA02_Large")
    ap.add_argument("--min-images", type=int, default=2)
    a = ap.parse_args()
    cids, W, meta = tagprobe.load_text_experiment(a.exp)
    k = W.shape[1]
    feats = F.character_means(a.model, cids, a.min_images)
    C.log("%s: image features for %s", a.model, {s: int(len(v[1])) for s, v in feats.items()})

    results: dict = {}
    per_char = {c: {"w": [round(float(x), 4) for x in W[i]], "extra": {}} for i, c in enumerate(cids)}
    predictors: dict[str, list] = {}
    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for src, (M, rows, n_img) in feats.items():
        if len(rows) < 200:
            C.log("%s: only %d characters; skipped", src, len(rows))
            continue
        Y = W[rows]
        r2, pred, coef = tagprobe.probe(M, Y)
        rng = np.random.default_rng(0)
        r2_null, _, _ = tagprobe.probe(M, Y[rng.permutation(len(Y))])
        results[src] = {"n_characters": int(len(rows)), "r2": [round(float(x), 3) for x in r2],
                        "r2_mean": round(float(r2.mean()), 3), "r2_null_mean": round(float(r2_null.mean()), 3)}
        C.log("%s: n=%d  R2 %s mean %.3f (null %.3f)", src, len(rows), np.round(r2, 3).tolist(), r2.mean(), r2_null.mean())
        preds[src] = (pred, rows)
        # name the archetype directions in tag space: direction = M-space ridge coefficient (standardised space -> unscale)
        std = M.std(0) + 1e-9
        # tag names for WD directions are NOT computed: pushing a ridge coefficient direction through the tagger's
        # classifier head yields junk tags (hair_tie_in_mouth, stuffed_penguin ...). Facet-grouped predictors come
        # from 22_visual_features.py instead, where tag probabilities are regressed per image group.
        predictors[src] = [{"archetype": j, "tags": []} for j in range(k)]
        for j in range(k):
            C.log("  %s A%d <- %s", src, j, ", ".join(t for t, _ in predictors[src][j]["tags"][:8]))
        for r_i, i in enumerate(rows):
            p = np.clip(pred[r_i], 0, None)
            per_char[cids[i]]["extra"][f"w_{src}"] = [round(float(x), 4) for x in p / max(p.sum(), 1e-9)]
            per_char[cids[i]]["extra"][f"n_{src}"] = int(n_img[r_i])

    if "official" in feats and "fan" in feats:
        Mo, ro, _ = feats["official"]
        Mf, rf, _ = feats["fan"]
        common_rows = np.intersect1d(ro, rf)
        if len(common_rows) >= 200:
            po = {r: i for i, r in enumerate(ro)}
            pf = {r: i for i, r in enumerate(rf)}
            Xo = Mo[[po[r] for r in common_rows]]
            Xf = Mf[[pf[r] for r in common_rows]]
            Y = W[common_rows]
            r2_o, _, _ = tagprobe.probe(Xo, Y)
            r2_f, _, _ = tagprobe.probe(Xf, Y)
            r2_b, _, _ = tagprobe.probe(np.hstack([Xo, Xf]), Y)
            results["official_vs_fan_same_characters"] = {"n": int(len(common_rows)), "r2_official": round(float(r2_o.mean()), 3),
                                                          "r2_fan": round(float(r2_f.mean()), 3), "r2_both": round(float(r2_b.mean()), 3)}
            C.log("same %d characters: R2 official %.3f fan %.3f both %.3f", len(common_rows), r2_o.mean(), r2_f.mean(), r2_b.mean())
    gaps = []
    for p in per_char.values():
        wo, wf = p["extra"].get("w_official"), p["extra"].get("w_fan")
        if wo and wf:
            wo, wf = np.array(wo), np.array(wf)
            g = 1 - float(wo @ wf / (np.linalg.norm(wo) * np.linalg.norm(wf) + 1e-9))
            p["extra"]["gap_official_fan"] = round(g, 4)
            gaps.append(g)
        wt = np.array(p["w"])
        if wo is not None:
            wo = np.array(wo)
            p["extra"]["gap_text_official"] = round(1 - float(wt @ wo / (np.linalg.norm(wt) * np.linalg.norm(wo) + 1e-9)), 4)
    if gaps:
        results["gap_official_fan_mean"] = round(float(np.mean(gaps)), 4)
    name = f"{a.exp}__{a.model}"
    exp_meta = {"archetypes": meta["archetypes"], "metrics": results, "visual_predictors": predictors,
                "inputs": {"text_experiment": a.exp, "image_model": a.model}}
    C.write_experiment(name, "image_probe", {"text_experiment": a.exp, "model": a.model, "min_images": a.min_images}, exp_meta, per_char)


if __name__ == "__main__":
    main()
