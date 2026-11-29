"""Loli / shota model v3, step 5: the childlike-design image model with uncertainty (ideas B, D, E).

Training set = v2's (63_design_model.load_training: Danbooru solo posts labelled by their post tags + background posts) plus v2's
portrait set (AniList / MAL portraits labelled by stated age, teens included), minus everything of the held-out franchises
(100_v3_split.py): corpus and background posts and portraits of held-out characters, and fetched posts whose Danbooru copyright
tag belongs to a held-out franchise. Safebooru posts (v2's diagnostic loli target) are not used.
Features (E): the standardised WD-EVA02 pre-logits (as v2) plus the tagger's own logits for the design tags (102_v3_tags.tag_head),
which carry what the tagger learnt from millions of posts. Feature set and C are chosen by grouped 5-fold CV on the training
characters only (portrait AUC first: the anime-art domain the model is applied to); the held-out franchises are scored afterwards.
Scoring (D): per character, every image that shows that character alone
    official art and anime screenshots that pass the v3 identity check (101_v3_identity.py) with one face, and
    solo Danbooru posts with one character tag (v2's illustrations),
  chibi / no_humans images dropped (tagger p >= 0.5). Per-image logits are averaged per domain (official / screenshot /
  illustration), then over domains with weight min(n, 4) / 4, so 99 fan illustrations cannot outvote 6 official pictures.
Uncertainty (B): 50 bootstrap draws; each draw refits the heads on a character-level resample of the training set and resamples
each character's images within each domain. Per character: median p and the 10-90% interval; the draws go to 105 so the verdict
rules run once per draw.
Outputs: loli_v3/image.json {cid: {"child": p, "child_lo", "child_hi", "petite"..., "n": {domain: n}, "tags": {tag: mean p}}, "_meta"}
         loli_v3/image_draws.npz (cids, child draws, petite draws)

usage: uv run python pipeline/104_v3_image.py [--draws 50]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import imgfeat as F  # noqa: E402

HERE = Path(__file__).resolve().parent
V3 = C.OUT / "loli_v3"


def _load(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)  # type: ignore[union-attr]
    return m


M63 = _load("m63", "63_design_model.py")
TG = _load("tg102", "102_v3_tags.py")
FEAT_TAGS = ["loli", "shota", "child", "petite", "flat_chest", "small_breasts", "medium_breasts", "large_breasts", "huge_breasts", "mature_female",
             "mature_male", "aged_down", "aged_up", "old_woman", "old_man", "tall", "curvy", "muscular", "randoseru", "kindergarten_uniform", "oppai_loli", "baby"]
DOMAINS = ("official", "screenshot", "illustration")


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


class Featurizer:
    def __init__(self, X: np.ndarray, use_tags: bool):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.use_tags = use_tags
        self.head = TG.tag_head(FEAT_TAGS)
        T = TG.tag_logits(X, self.head)
        self.tmu, self.tsd = T.mean(0), T.std(0) + 1e-9

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        if not self.use_tags:
            return Z
        # the tag block gets the weight of ~32 embedding dimensions, so the regulariser lets the model lean on it
        return np.hstack([Z, 5.0 * (TG.tag_logits(X, self.head) - self.tmu) / self.tsd]).astype(np.float32)


def training_set(split: dict) -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame, np.ndarray]:
    """(train rows, X) and (held-out rows, X): Danbooru posts + background + portraits."""
    lst, X = M63.load_training()
    lst = lst.with_columns(pl.lit(False).alias("teen")) if "teen" not in lst.columns else lst
    hold = set(split["holdout"]); hc = set(split["holdout_copyrights"])
    fcp = json.loads((V3 / "fetched_copyright.json").read_text())
    fp_ = C.OUT / "design_set" / "fetched.parquet"  # posts fetched later store their copyright tags themselves
    if "copyright" in pl.read_parquet(fp_).columns:
        fcp.update({str(pid): cp for pid, cp in pl.read_parquet(fp_).select(["post_id", "copyright"]).iter_rows() if cp})
    wd = F.index("wd_eva02_mps").filter(pl.col("kind") == "official_art")
    pc = pl.concat([pl.read_parquet(p) for p in sorted((C.OUT / "parts_ccip").glob("index_*.parquet"))])
    single = {iid for iid, bx in pc.select(["image_id", "boxes"]).iter_rows() if (json.loads(bx).get("n_faces") or 0) == 1}
    prow, ppos = M63.portrait_rows(wd, single, set())  # every portrait; split below
    shp = {s_: np.load(C.OUT / "emb" / "wd_eva02_mps" / f"emb_{s_:04d}.npy", mmap_mode="r") for s_ in {q for q, _ in ppos}}
    Xp = np.stack([np.asarray(shp[s_][r_], dtype=np.float32) for s_, r_ in ppos])
    lst = pl.concat([lst, pl.DataFrame(prow)], how="diagonal_relaxed"); X = np.vstack([X, Xp])
    origin = lst["origin"].to_list(); cid = lst["character_id"].to_list(); key = lst["key"].to_list()
    is_hold = np.zeros(lst.height, bool); drop = np.zeros(lst.height, bool)
    for i in range(lst.height):
        if origin[i] == "safebooru":
            drop[i] = True
        elif origin[i] == "fetched":
            is_hold[i] = bool(set(fcp.get(key[i].split(":", 1)[1], "").split()) & hc)
        elif cid[i] is not None and cid[i] in hold:
            is_hold[i] = True
    tr = ~drop & ~is_hold; te = ~drop & is_hold
    C.log("training rows %d, held-out rows %d (dropped %d safebooru); held-out by origin %s", tr.sum(), te.sum(), drop.sum(),
          {o: int(n) for o, n in zip(*np.unique(np.array(origin)[te], return_counts=True))})
    return lst.filter(pl.Series(tr)), X[tr], lst.filter(pl.Series(te)), X[te]


def labels(lst: pl.DataFrame, g: str, target: str) -> tuple[np.ndarray, np.ndarray]:
    gender = lst["gender"].to_numpy(); origin = lst["origin"].to_numpy()
    child = lst["child"].fill_null(False).to_numpy(); pet = lst["petite"].fill_null(False).to_numpy(); adult = lst["adult"].fill_null(False).to_numpy()
    pos = (child if target == "child" else pet) & (gender == g)
    neg = (adult | (origin == "background")) & (gender == g) & ~child & ~pet
    sel = np.flatnonzero(pos | neg)
    return sel, pos[sel].astype(int)


def groups_of(lst: pl.DataFrame) -> np.ndarray:
    return np.array([str(c) if c is not None else k for c, k in zip(lst["character_id"].to_list(), lst["key"].to_list())])


def fit_select(lst, X, g, target) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    sel, y = labels(lst, g, target)
    grp = groups_of(lst)[sel]; por = (lst["origin"].to_numpy()[sel] == "portrait")
    best = None
    for use_tags in (False, True):
        fz = Featurizer(X, use_tags); Z = fz(X[sel])
        for Cval in (0.01, 0.03, 0.1):
            oof = np.zeros(len(sel))
            for a_, b_ in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Z, y, grp):
                oof[b_] = LogisticRegression(C=Cval, max_iter=3000, class_weight="balanced").fit(Z[a_], y[a_]).predict_proba(Z[b_])[:, 1]
            auc_all = float(roc_auc_score(y, oof))
            auc_por = float(roc_auc_score(y[por], oof[por])) if por.sum() and len(set(y[por])) == 2 else float("nan")
            C.log("  %s/%s tags=%s C=%g: OOF AUC all %.3f, portraits %.3f", g, target, use_tags, Cval, auc_all, auc_por)
            score = auc_por if not np.isnan(auc_por) else auc_all
            if best is None or score > best["score"]:
                best = {"score": score, "use_tags": use_tags, "C": Cval, "auc_oof": round(auc_all, 3), "auc_oof_portraits": round(auc_por, 3)}
    return best


def scoring_images() -> tuple[np.ndarray, np.ndarray, np.ndarray, list, dict, dict]:
    """The images every character is scored on (D): identity-matched single-face official art and screenshots, solo Danbooru fan
    art and the danbooru_solo store; chibi / no_humans dropped. Returns (IMG embeddings, cid per row, domain per row, image ids,
    by_char {cid: {domain: row indices}}, presentation {cid: v2 presented})."""
    cids = C.load_json("char_ids")
    ident = pl.read_parquet(V3 / "parts_ccip" / "identity.parquet")
    ok = set(ident.filter((pl.col("matched") == "matched") & (pl.col("n_faces") == 1))["image_id"].to_list())
    tags = pl.read_parquet(V3 / "tags.parquet")
    bad = set(tags.filter((pl.col("chibi") >= 0.5) | (pl.col("no_humans") >= 0.5))["image_id"].to_list())
    from kazeyomi import db
    solo_ok = set()
    for r in db.all_rows("SELECT image_id, tags_json FROM image WHERE source='danbooru' AND tags_json IS NOT NULL"):
        tj = json.loads(r["tags_json"])
        if "solo" in set((tj.get("general") or "").split()) and len((tj.get("character") or "").split()) <= 1:
            solo_ok.add(r["image_id"])
    ix = F.index("wd_eva02_mps")
    sel_rows = []
    for iid, cid, kind, s, r in ix.select(["image_id", "character_id", "kind", "shard", "row"]).iter_rows():
        if iid in bad:
            continue
        dom = "official" if kind == "official_art" and iid in ok else "screenshot" if kind == "screenshot" and iid in ok else "illustration" if kind == "fan_art" and iid in solo_ok else None
        if dom:
            sel_rows.append((cid, dom, s, r, iid))
    shards = {s: np.load(C.OUT / "emb" / "wd_eva02_mps" / f"emb_{s:04d}.npy", mmap_mode="r") for s in {x[2] for x in sel_rows}}
    d64 = C.OUT / "emb" / "danbooru_solo"
    seen_ill = {x[4] for x in sel_rows if x[1] == "illustration"}
    extra = []
    for ip_ in sorted(d64.glob("index_*.parquet")):
        ixs = pl.read_parquet(ip_); E_ = np.load(d64 / f"emb_{ixs['shard'][0]:04d}.npy", mmap_mode="r")
        for iid, cid, r_ in ixs.select(["image_id", "character_id", "row"]).iter_rows():
            if iid not in seen_ill and iid not in bad:
                extra.append((cid, E_[r_]))
    IMG = np.vstack([np.asarray(shards[s][r], dtype=np.float32) for _, _, s, r, _ in sel_rows] + [np.asarray(e, dtype=np.float32)[None] for _, e in extra])
    img_cid = np.array([c for c, *_ in sel_rows] + [c for c, _ in extra]); img_dom = np.array([d for _, d, *_ in sel_rows] + ["illustration"] * len(extra))
    C.log("scoring images: %d (%s) for %d characters", len(IMG), {d: int((img_dom == d).sum()) for d in DOMAINS}, len(set(img_cid.tolist())))
    con = C.ensure_exp_db()
    pres = {c: json.loads(pj)["extra"].get("presented") for c, pj in con.execute("SELECT character_id, payload_json FROM result WHERE experiment='loli_profile'")}
    con.close()
    by_char: dict[int, dict[str, np.ndarray]] = {}
    for i, (c, d) in enumerate(zip(img_cid, img_dom)):
        by_char.setdefault(int(c), {}).setdefault(str(d), []).append(i)
    by_char = {c: {d: np.array(v) for d, v in dd.items()} for c, dd in by_char.items()}
    img_iid = [x[4] for x in sel_rows] + [None] * len(extra)
    return IMG, img_cid, img_dom, img_iid, by_char, pres


def aggregate(by_char: dict, L: np.ndarray, c: int, rng=None) -> float:
    """Domain-weighted trimmed mean of per-image logits (10% trimmed from 5 images; weight min(n, 4) / 4 per domain)."""
    num = den = 0.0
    for d, ids in by_char[c].items():
        if rng is not None:
            ids = rng.choice(ids, size=len(ids), replace=True)
        v = np.sort(L[ids]); k = int(0.1 * len(v)) if len(v) >= 5 else 0
        v = v[k:len(v) - k] if k else v
        w = min(len(ids), 4) / 4
        num += w * float(v.mean()); den += w
    return num / den


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    ap = argparse.ArgumentParser(); ap.add_argument("--draws", type=int, default=50); a = ap.parse_args()
    split = json.loads((V3 / "split.json").read_text())
    lst, X, hlst, hX = training_set(split)
    heads = [("female", "child"), ("female", "petite"), ("male", "child")]
    meta: dict = {}
    for g, t in heads:
        meta[f"{g}/{t}"] = fit_select(lst, X, g, t)
        C.log("%s/%s chosen: %s", g, t, meta[f"{g}/{t}"])
    IMG, img_cid, img_dom, img_iid, by_char, pres = scoring_images()
    cids = C.load_json("char_ids")
    tags = pl.read_parquet(V3 / "tags.parquet")
    sel_rows = [(None, None, None, None, i) for i in img_iid if i is not None]
    aggregate_ = lambda L, c, rng=None: aggregate(by_char, L, c, rng)  # noqa: E731
    # ---- bootstrap draws (B): draw 0 = the full-data fit, draws 1.. = resampled training characters + resampled images
    chars = [c for c in cids if c in by_char]
    D = a.draws
    draws = {t: np.full((len(chars), D), np.nan, np.float32) for t in ("child", "petite")}
    held_auc: dict = {}
    grp_all = groups_of(lst)
    rng = np.random.default_rng(0)
    head_sets = {}
    for g, t in heads:
        sel, y = labels(lst, g, t)
        members: dict[str, list[int]] = {}
        for i in sel:
            members.setdefault(grp_all[i], []).append(int(i))
        head_sets[(g, t)] = (sel, y, list(members), members)
    fz_cache = {ut: Featurizer(X, ut) for ut in {m["use_tags"] for m in meta.values()}}
    for k in range(D):
        for g, t in heads:
            m = meta[f"{g}/{t}"]
            sel, y, ug, members = head_sets[(g, t)]
            if k > 0:  # character-level resample: a character's posts and portraits move together
                pos_set = set(sel[y == 1].tolist())
                sel_k = np.array([i for gi in rng.integers(0, len(ug), len(ug)) for i in members[ug[gi]]])
                y_k = np.array([1 if i in pos_set else 0 for i in sel_k])
            else:
                sel_k, y_k = sel, y
            fz = fz_cache[m["use_tags"]]
            clf = LogisticRegression(C=m["C"], max_iter=3000, class_weight="balanced").fit(fz(X[sel_k]), y_k)
            if k == 0:  # held-out franchises: Danbooru-labelled posts and age-labelled portraits never trained on
                hs, hy = labels(hlst, g, t)
                if len(hs) and len(set(hy)) == 2:
                    hp = clf.predict_proba(fz(hX[hs]))[:, 1]; por = hlst["origin"].to_numpy()[hs] == "portrait"
                    held_auc[f"{g}/{t}"] = {"all": round(float(roc_auc_score(hy, hp)), 3), "n": int(len(hs)),
                                            "portraits": round(float(roc_auc_score(hy[por], hp[por])), 3) if por.sum() and len(set(hy[por])) == 2 else None, "n_portraits": int(por.sum())}
            gender_chars = [j for j, c in enumerate(chars) if (pres.get(c) or "female") == g]
            if not gender_chars:
                continue
            L = clf.decision_function(fz(IMG))
            rr = np.random.default_rng(1000 + k) if k > 0 else None
            for j in gender_chars:
                draws[t][j, k] = 1 / (1 + np.exp(-aggregate_(L, chars[j], rr)))
        C.log("bootstrap draw %d / %d", k + 1, D)
    out: dict = {"_meta": {"heads": meta, "held_out_auc": held_auc, "draws": D, "domains": DOMAINS,
                           "note": "child / petite = sigmoid of the domain-weighted trimmed-mean logit; lo / hi = 10 / 90% of the bootstrap draws"}}
    tag_cols = [t for t in ("child", "loli", "shota", "petite", "flat_chest", "mature_female", "mature_male", "large_breasts", "aged_down", "chibi") if t in tags.columns]
    tmean = {int(c): row for c, *row in tags.filter(pl.col("image_id").is_in([x[4] for x in sel_rows])).group_by("character_id").agg([pl.col(t).mean() for t in tag_cols]).iter_rows()}
    for j, c in enumerate(chars):
        rec = {"n": {d: int(len(v)) for d, v in by_char[c].items()}, "gender": pres.get(c) or "female"}
        for t in ("child", "petite"):
            v = draws[t][j]
            if np.isnan(v).all():
                rec[t] = None; continue
            rec[t] = round(float(v[0]), 4); rec[t + "_lo"] = round(float(np.nanpercentile(v, 10)), 4); rec[t + "_hi"] = round(float(np.nanpercentile(v, 90)), 4)
        if c in tmean:
            rec["tags"] = {t: round(float(x), 3) for t, x in zip(tag_cols, tmean[c])}
        out[str(c)] = rec
    (V3 / "image.json").write_text(json.dumps(out))
    np.savez(V3 / "image_draws.npz", cids=np.array(chars), child=draws["child"], petite=draws["petite"])
    C.log("image.json: %d characters; held-out AUC %s", len(chars), held_auc)


if __name__ == "__main__":
    main()
