"""Loli / shota DESIGN detection (is the character drawn as a child-like design?), types left for later. Reviewer, 2026-11-25.

The v2 / v3 profiles mixed design with canon age (child-age floors, "is a child" text cues, parent vetoes); on the reviewer's 90 checked
characters the plain v3 image score (AUC 0.78, 67% right) beat both full systems (v2 58%, v3 53%). Here every system answers only
"is the design loli-like", with an uncertainty that widens when a character has few pictures, and all are compared on the same
held-out references. Systems:
  A       design-only: v3's Danbooru-post-trained image heads (104), per-image logits -> domain-weighted trimmed mean; no age, text,
          vetoes. Threshold 0 (balanced heads = as close to child-tagged posts as to adult / background posts).
  B       fan consensus alone: share of the character's Danbooru posts fans tag loli / shota (107), Beta posterior, threshold tau from a
          two-component mixture on the training split's well-posted characters (no hand labels). Only characters with >= 20 posts.
  AB      A fine-tuned with B: character-level logistic on [A logit, PCA of the image embeddings] with B's fan label as the target,
          training-split characters with >= MIN_TARGET_POSTS posts only; linear, so it scores every image and aggregates like A.
  ABF     AB + other features layered on top: looks text (child_look / small_body / flat_chest nets), height, tagger body tags,
          picture count; stacked on AB's out-of-fold logit, same fan target.
  joint   everything in one fit (the "fine-tune again" step): PCA image features + A logit + the ABF side features.
Uncertainty: se = s_img / sqrt(n images), s_img = the median within-character spread of per-image logits (characters with >= 5
images); p_design = Phi(logit / se). States: loli-like p >= 0.8, not loli-like p <= 0.2, uncertain between; non-humanoid (v3 rule);
no evidence. Verdict for accuracy = p >= 0.5.
References (held-out franchises only, never used for fitting): the reviewer's 90 checked characters (loli_v3/reviewer_design_labels.json),
Gemma's visual reading (198 sampled, designed_child >= 5 vs <= 3), and the fan label on held-out characters with >= 100 posts
(not a fair test for B, which reads it).
Output: loli_v3/design_<system>.json, loli_v3/design_eval.md.

usage: uv run python pipeline/108_design.py [--systems A,B,AB,ABF,joint]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from math import erf, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

V3 = C.OUT / "loli_v3"
MIN_TARGET_POSTS = 100
N_PCA = 64


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


# A2 (2026-11-26): image-head labels from DRAWN tags only. v2 / v3 labelled a post adult when the character's canon age was >= 20 or
# the post had large_breasts / huge_breasts / curvy, child when the canon age was <= 12, and added canon-age-labelled portraits; the
# heads therefore learnt age and "big chest = adult" (Komaro Michinoku, 131 cm oppai loli: 0.8%). Here: no age, no portraits, no
# chest size; loli / shota / oppai_loli count as child-like design (same site, so no source confound).
CHILD_DESIGN = {"child", "aged_down", "randoseru", "kindergarten_uniform", "loli", "shota", "oppai_loli"}
ADULT_DESIGN = {"mature_female", "mature_male", "old_woman", "old_man", "muscular", "muscular_male", "muscular_female", "tall_female", "tall_male"}


def post_tags(lst) -> list[set[str] | None]:
    """General tags per training row: corpus posts from the image table, fetched posts from design_set/fetched.parquet."""
    import polars as pl
    from kazeyomi import db
    corpus = {r["image_id"]: set((json.loads(r["tags_json"]).get("general") or "").split())
              for r in db.all_rows("SELECT image_id, tags_json FROM image WHERE source='danbooru' AND tags_json IS NOT NULL")}
    f = pl.read_parquet(C.OUT / "design_set" / "fetched.parquet")
    fetched = {int(pid): set((g or "").split()) for pid, g in f.select(["post_id", "general"]).iter_rows()}
    out = []
    for key, iid, origin in lst.select(["key", "image_id", "origin"]).iter_rows():
        if origin == "fetched":
            out.append(fetched.get(int(key.split(":", 1)[1])))
        elif origin == "corpus":
            out.append(corpus.get(iid))
        else:
            out.append(None)
    return out


def design_labels(lst, tags: list, g: str) -> tuple[np.ndarray, np.ndarray]:
    gender = lst["gender"].to_numpy(); origin = lst["origin"].to_numpy()
    pos = np.array([bool(t and t & CHILD_DESIGN) for t in tags]) & (gender == g)
    adult = np.array([bool(t and t & ADULT_DESIGN) for t in tags])
    neg = (adult | (origin == "background")) & ~pos & (gender == g) & (origin != "portrait")
    sel = np.flatnonzero(pos | neg)
    return sel, pos[sel].astype(int)


def phi(z: float) -> float:
    return 0.5 * (1 + erf(z / sqrt(2)))


class Data:
    """Everything the systems share: per-image embeddings and A logits, presentation, split, fan counts, side features."""

    def __init__(self) -> None:
        from sklearn.linear_model import LogisticRegression
        M = _load("v3img", "104_v3_image.py")
        self.M = M
        self.split = json.loads((V3 / "split.json").read_text()); self.hold = set(self.split["holdout"])
        self.franchise = {int(k): v for k, v in self.split["franchise"].items()}
        meta = json.loads((V3 / "image.json").read_text())["_meta"]["heads"]
        lst, X, _, _ = M.training_set(self.split)
        self.IMG, self.img_cid, self.img_dom, _, self.by_char, pres = M.scoring_images()
        con = C.ensure_exp_db()
        prof = {c: json.loads(p)["extra"] for c, p in con.execute("SELECT character_id, payload_json FROM result WHERE experiment='loli_profile_v3'")}
        con.close()
        self.pres = {c: (pres.get(c) or "female") for c in set(self.img_cid.tolist()) | set(prof)}
        self.nonhuman = {c for c, e in prof.items() if e.get("state") == "non-humanoid"}
        # A: the draw-0 heads of 104 (same selection), one logit per image under the head of the character's presentation
        self.LA = np.zeros(len(self.IMG), np.float32)
        img_g = np.array([self.pres.get(int(c), "female") for c in self.img_cid])
        for g in ("female", "male"):
            m = meta[f"{g}/child"]; fz = M.Featurizer(X, m["use_tags"])
            sel, y = M.labels(lst, g, "child")
            clf = LogisticRegression(C=m["C"], max_iter=3000, class_weight="balanced").fit(fz(X[sel]), y)
            rows = np.flatnonzero(img_g == g)
            for i in range(0, len(rows), 20000):
                r = rows[i:i + 20000]; self.LA[r] = clf.decision_function(fz(self.IMG[r]))
        C.log("A logits for %d images", len(self.IMG))
        # A2: same features, design-only labels, (use_tags, C) chosen by character-grouped 5-fold AUC on the training split
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedGroupKFold
        ptags = post_tags(lst); grp = M.groups_of(lst)
        self.LA2 = np.zeros(len(self.IMG), np.float32); self.a2_meta = {}
        for g in ("female", "male"):
            sel, y = design_labels(lst, ptags, g); best = None
            for ut in (False, True):
                fz = M.Featurizer(X, ut); Z = fz(X[sel])
                for Cv in (0.01, 0.03, 0.1):
                    oof = np.zeros(len(sel))
                    for a_, b_ in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Z, y, grp[sel]):
                        oof[b_] = LogisticRegression(C=Cv, max_iter=3000, class_weight="balanced").fit(Z[a_], y[a_]).decision_function(Z[b_])
                    auc = float(roc_auc_score(y, oof))
                    if best is None or auc > best[0]:
                        best = (auc, ut, Cv)
            fz = M.Featurizer(X, best[1]); clf = LogisticRegression(C=best[2], max_iter=3000, class_weight="balanced").fit(fz(X[sel]), y)
            rows = np.flatnonzero(img_g == g)
            for i in range(0, len(rows), 20000):
                r = rows[i:i + 20000]; self.LA2[r] = clf.decision_function(fz(self.IMG[r]))
            self.a2_meta[g] = {"oof_auc": round(best[0], 3), "use_tags": best[1], "C": best[2], "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum())}
            C.log("A2 %s head: %s", g, self.a2_meta[g])
        # PCA of the embeddings for the fine-tuned systems (fit on every scoring image; unsupervised, no labels involved)
        from sklearn.decomposition import PCA
        mu, sd = self.IMG.mean(0), self.IMG.std(0) + 1e-6
        rng = np.random.default_rng(0); samp = rng.choice(len(self.IMG), min(40000, len(self.IMG)), replace=False)
        self.pca = PCA(N_PCA, random_state=0).fit((self.IMG[samp] - mu) / sd)
        self.P = np.vstack([self.pca.transform((self.IMG[i:i + 20000] - mu) / sd) for i in range(0, len(self.IMG), 20000)]).astype(np.float32)
        self.chars = sorted(self.by_char)
        self.n_img = {c: int(sum(len(v) for v in self.by_char[c].values())) for c in self.chars}
        # fan counts (B)
        fp = V3 / "danbooru_design_counts.json"
        self.fan = {int(k): v for k, v in (json.loads(fp.read_text()) if fp.exists() else {}).items() if (v.get("_total") or 0) > 0}
        # side features (ABF / joint)
        text = json.loads((V3 / "text.json").read_text()); img = json.loads((V3 / "image.json").read_text())
        st = C.load_json("char_structured"); cids = C.load_json("char_ids")
        hb = {c: v for c, v in zip(cids, st["height_cm"]) if v is not None}
        self.side_names = ["child_look", "small_body", "flat_chest", "height<140", "height140-150", "height>=160", "height known",
                           "tag flat_chest", "tag large_breasts", "tag mature_female", "tag mature_male", "log images"]
        self.side = {}
        for c in set(self.chars) | set(int(k) for k in text):
            t = text.get(str(c)) or {}; nl = t.get("nli") or {}; ib = t.get("infobox") or {}
            net = lambda n: float((nl.get(n) or {}).get("pos", 0) - (nl.get(n) or {}).get("neg", 0))  # noqa: E731
            h = hb.get(c) or ib.get("wiki_height_cm")
            tg = (img.get(str(c)) or {}).get("tags") or {}
            self.side[c] = np.array([net("child_look"), net("small_body"), net("flat_chest"),
                                     float(h is not None and h < 140), float(h is not None and 140 <= h < 150), float(h is not None and h >= 160), float(h is not None),
                                     tg.get("flat_chest", 0.0), tg.get("large_breasts", 0.0), tg.get("mature_female", 0.0), tg.get("mature_male", 0.0),
                                     np.log1p(self.n_img.get(c, 0))], np.float32)

    def agg(self, L: np.ndarray, c: int) -> float:
        return self.M.aggregate(self.by_char, L, c)

    def agg_idx(self, F_: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Domain-weighted trimmed mean of feature rows over an arbitrary image subset (the training-time picture subsets)."""
        by = {}
        for i in idx:
            by.setdefault(str(self.img_dom[i]), []).append(int(i))
        bc = {0: {d: np.array(v) for d, v in by.items()}}
        return np.array([self.M.aggregate(bc, F_[:, j], 0) for j in range(F_.shape[1])], np.float32)

    def agg_cols(self, F_: np.ndarray, c: int) -> np.ndarray:
        return np.array([self.agg(F_[:, j], c) for j in range(F_.shape[1])], np.float32)


def fan_rate(r: dict) -> tuple[int, int]:
    # loli + oppai_loli (Danbooru tags busty loli designs oppai_loli instead of loli), or shota; posts may carry both girl tags, so capped
    return min(int(r["_total"]), max((r.get("loli") or 0) + (r.get("oppai_loli") or 0), r.get("shota") or 0)), int(r["_total"])


def fan_tau(D: Data) -> float:
    """Cut between 'fans do not tag it' and 'fans do': two-component Gaussian mixture on log share, training-split characters with
    >= MIN_TARGET_POSTS posts (no hand labels)."""
    from sklearn.mixture import GaussianMixture
    v = [np.log((k + 0.5) / (n + 1)) for c, r in D.fan.items() if c not in D.hold for k, n in [fan_rate(r)] if n >= MIN_TARGET_POSTS]
    v = np.array(v)[:, None]
    gm = GaussianMixture(2, random_state=0).fit(v)
    grid = np.linspace(v.min(), v.max(), 2000)[:, None]; pr = gm.predict_proba(grid); hi = int(np.argmax(gm.means_.ravel()))
    cut = float(np.exp(grid[np.argmax(pr[:, hi] >= 0.5), 0]))
    C.log("fan tau: %.4f (log-share mixture means %s, %d characters)", cut, np.round(np.exp(gm.means_.ravel()), 4).tolist(), len(v))
    global FAN_GM
    FAN_GM = gm
    return cut


FAN_GM = None


def fan_labels(D: Data, tau: float, train: bool) -> dict[int, int]:
    return {c: int(k / n >= tau) for c, r in D.fan.items() for k, n in [fan_rate(r)]
            if n >= MIN_TARGET_POSTS and (c not in D.hold) == train and c not in D.nonhuman}


def image_system(D: Data, L: np.ndarray, name: str) -> dict:
    """Per-image logits -> per-character p_design with the picture-count uncertainty."""
    spreads = [float(np.std(L[np.concatenate(list(D.by_char[c].values()))])) for c in D.chars if D.n_img[c] >= 5]
    s_img = float(np.median(spreads))
    out = {"_meta": {"system": name, "s_img": round(s_img, 3)}}
    for c in D.chars:
        m = D.agg(L, c); se = s_img / sqrt(D.n_img[c])
        out[c] = {"logit": round(m, 3), "p_design": round(phi(m / se), 4), "score": round(1 / (1 + np.exp(-m)), 4), "n": D.n_img[c], "se": round(se, 3),
                  "lo": round(1 / (1 + np.exp(-(m - 1.28 * se))), 3), "hi": round(1 / (1 + np.exp(-(m + 1.28 * se))), 3)}
    C.log("%s: s_img %.2f logits", name, s_img)
    return out


def sys_A(D: Data) -> dict:
    return image_system(D, D.LA, "A")


def sys_B(D: Data, tau: float) -> dict:
    from scipy.stats import beta
    out = {"_meta": {"system": "B", "tau": tau}}
    for c, r in D.fan.items():
        k, n = fan_rate(r)
        if n < 20:
            continue
        out[c] = {"p_design": round(float(beta.sf(tau, k + 0.5, n - k + 0.5)), 4), "score": round((k + 0.5) / (n + 1), 5), "n": n, "k": k}
    return out


def _fit_char_model(Xc: np.ndarray, y: np.ndarray, groups: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xc); Z = sc.transform(Xc)
    best = None
    for Cv in (0.003, 0.01, 0.03, 0.1, 0.3):
        oof = np.zeros(len(y))
        for a_, b_ in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Z, y, groups):
            oof[b_] = LogisticRegression(C=Cv, max_iter=5000, class_weight="balanced").fit(Z[a_], y[a_]).decision_function(Z[b_])
        auc = float(roc_auc_score(y, oof))
        if best is None or auc > best[0]:
            best = (auc, Cv, oof)
    clf = LogisticRegression(C=best[1], max_iter=5000, class_weight="balanced").fit(Z, y)
    return sc, clf, best


def sys_AB(D: Data, tau: float, with_side: bool = False, name: str = "AB", prior: bool = False, base: str = "LA", augment: int = 0) -> tuple[dict, dict]:
    """augment = R: each training character also enters with R random picture subsets whose sizes follow the corpus distribution of
    picture counts (most characters have 1-5 pictures, the fan-labelled training characters dozens): without it the model drifted to
    'loli' on thin characters (mean layered score 0.53 at 1 picture vs 0.38 at 10+; mothers called loli-like, 2026-11-26)."""
    lab = fan_labels(D, tau, train=True)
    tr = [c for c in lab if c in D.by_char]
    F_img = np.hstack([getattr(D, base)[:, None], D.P])  # per-image features
    rng = np.random.default_rng(0); n_dist = np.array(list(D.n_img.values()))
    rows_c, rows_X, rows_side = [], [], []
    for c in tr:
        allidx = np.concatenate(list(D.by_char[c].values()))
        rows_c.append(c); rows_X.append(D.agg_cols(F_img, c)); rows_side.append(D.side[c])
        for _ in range(augment):
            k = int(rng.choice(n_dist))
            if k >= len(allidx):
                continue
            sub = rng.choice(allidx, size=k, replace=False)
            sd_ = D.side[c].copy(); sd_[-1] = np.log1p(k)  # the picture-count feature follows the subset
            rows_c.append(c); rows_X.append(D.agg_idx(F_img, sub)); rows_side.append(sd_)
    Xc = np.stack(rows_X)
    if with_side:
        Xc = np.hstack([Xc, np.stack(rows_side)])
    y = np.array([lab[c] for c in rows_c]); groups = np.array([D.franchise.get(c, str(c)) for c in rows_c])
    sc, clf, (auc, Cv, oof) = _fit_char_model(Xc, y, groups)
    C.log("%s: %d training characters, %d rows (augment %d; %d fan-loli rows), C=%g, OOF AUC %.3f", name, len(tr), len(rows_c), augment, int(y.sum()), Cv, auc)
    w = clf.coef_[0] / sc.scale_; b = float(clf.intercept_[0] - (sc.mean_ / sc.scale_) @ clf.coef_[0])
    if prior:  # balanced weights fit equal odds; add the training prior's log odds so p is the probability at the real base rate
        b += float(np.log(y.mean() / (1 - y.mean())))
    nI = F_img.shape[1]
    L = F_img @ w[:nI] + b  # linear: the character model applied to each image
    out = image_system(D, L.astype(np.float32), name)
    if with_side:  # side features are per character: shift each character's logit, same se
        for c in D.chars:
            r = out[c]; m = r["logit"] + float(D.side[c] @ w[nI:]); se = out["_meta"]["s_img"] / sqrt(D.n_img[c])
            r.update(logit=round(m, 3), p_design=round(phi(m / se), 4), score=round(1 / (1 + np.exp(-m)), 4))
    out["_meta"].update(C=Cv, oof_auc=round(auc, 3), n_train=len(tr), n_pos=int(sum(lab[c] for c in tr)), augment=augment)
    full = {}
    for i, c in enumerate(rows_c):
        full.setdefault(c, float(oof[i]))
    return out, {"oof": full, "rows": list(zip(rows_c, oof.tolist(), rows_side)), "w_side": (w[nI:].tolist() if with_side else None)}


def sys_ABF(D: Data, tau: float, ab: dict, ab_aux: dict, prior: bool = False, name: str = "ABF") -> dict:
    """Stack the side features on AB's out-of-fold logit (training characters) / AB's logit (everyone else)."""
    lab = fan_labels(D, tau, train=True)
    rows = [(c, o, sd_) for c, o, sd_ in ab_aux["rows"] if c in lab]
    Xc = np.stack([np.concatenate([[o], sd_]) for _, o, sd_ in rows]); y = np.array([lab[c] for c, _, _ in rows])
    groups = np.array([D.franchise.get(c, str(c)) for c, _, _ in rows])
    sc, clf, (auc, Cv, _) = _fit_char_model(Xc, y, groups)
    C.log("ABF: stacked on AB, C=%g, OOF AUC %.3f; weights %s", Cv, auc, dict(zip(["AB"] + D.side_names, np.round(clf.coef_[0], 2).tolist())))
    shift = float(np.log(y.mean() / (1 - y.mean()))) if prior else 0.0
    out = {"_meta": {"system": name, "prior_shift": shift, "C": Cv, "oof_auc": round(auc, 3), "weights": dict(zip(["AB"] + D.side_names, np.round(clf.coef_[0], 3).tolist()))}}
    s_img = ab["_meta"]["s_img"]
    wab = clf.coef_[0][0] / sc.scale_[0]
    for c in D.chars:
        m = float(clf.decision_function(sc.transform(np.concatenate([[ab[c]["logit"]], D.side[c]])[None]))[0]) + shift
        se = abs(wab) * s_img / sqrt(D.n_img[c])  # only the AB part carries the picture-count uncertainty
        out[c] = {"logit": round(m, 3), "p_design": round(phi(m / max(se, 1e-6)), 4), "score": round(1 / (1 + np.exp(-m)), 4), "n": D.n_img[c], "se": round(max(se, 1e-6), 3)}
    return out


def sys_fan_update(D: Data, base: dict, name: str) -> dict:
    """The character's own fan consensus as evidence on top of a model (production system; reviewer 2026-11-26: Komaro Michinoku, 621
    of 1,072 posts tagged oppai_loli, must not be missed). log-likelihood ratio of the character's fan counts (binomial, k of n posts) under
    the 'fans tag it' vs 'fans do not' components of the training mixture (fan_tau), added to the model logit; >= 20 posts only."""
    from scipy.special import logsumexp
    from scipy.stats import binom, norm
    gm = FAN_GM; mu = gm.means_.ravel(); sd = np.sqrt(gm.covariances_.ravel()); hi = int(np.argmax(mu)); lo = 1 - hi
    RGRID = np.exp(np.linspace(np.log(1e-5), np.log(0.95), 400))
    WLOG = [norm.logpdf(np.log(RGRID), mu[j], sd[j]) - logsumexp(norm.logpdf(np.log(RGRID), mu[j], sd[j])) for j in range(2)]
    out = {"_meta": {"system": name, "base": base["_meta"].get("system"), "fan_components": {"lo": [float(np.exp(mu[lo])), float(sd[lo])], "hi": [float(np.exp(mu[hi])), float(sd[hi])]}}}
    for c, r in base.items():
        if c == "_meta":
            continue
        m = r["logit"]; se = r.get("se") or 1.0; llr = 0.0; f = D.fan.get(c)
        if f:
            k, n = fan_rate(f)
            if n >= 20:
                # binomial likelihood of k tagged posts out of n, integrated over each component's (log-normal) rate distribution:
                # 0 of 4,539 posts weighs far more than 0 of 30 (the share alone, as first written, capped the negative side at -3.5)
                lb = binom.logpmf(k, n, RGRID)
                L = [logsumexp(lb + WLOG[j]) for j in (lo, hi)]
                llr = float(np.clip(L[1] - L[0], -8, 8))
        m2 = m + llr
        out[c] = {**r, "logit": round(m2, 3), "fan_llr": round(llr, 2), "p_design": round(phi(m2 / se), 4), "score": round(1 / (1 + np.exp(-m2)), 4)}
    return out


def states(res: dict, D: Data) -> dict[int, str]:
    st = {}
    for c in set(D.chars) | set(D.side):
        r = res.get(c)
        st[c] = "non-humanoid" if c in D.nonhuman else "no evidence" if r is None else \
            "loli-like" if r["p_design"] >= 0.8 else "not loli-like" if r["p_design"] <= 0.2 else "uncertain"
    return st


def evaluate(systems: dict[str, dict], D: Data, tau: float) -> str:
    from sklearn.metrics import roc_auc_score
    con = C.ensure_exp_db()
    for e, nm in (("loli_profile", "v2 (frozen)"), ("loli_profile_v3", "v3")):
        rows = {c: json.loads(p)["extra"] for c, p in con.execute("SELECT character_id, payload_json FROM result WHERE experiment=?", (e,))}
        systems[nm] = {c: {"p_design": float(x["verdict"] in ("loli", "shota")), "score": float(x["childlike"]), "state": x.get("state")} for c, x in rows.items()}
    con.close()
    refs = {"your checks (90 hard cases + 9 design picks)": {int(k): v for k, v in json.loads((V3 / "reviewer_design_labels.json").read_text()).items()}}
    gem = json.loads((C.OUT.parent / "llm" / "loli_reference.json").read_text())
    refs["Gemma visual reading"] = {int(c): int(r["designed_child"]["ev"] >= 5) for c, r in gem.items()
                                    if int(c) in D.hold and (r.get("designed_child") or {}).get("ev") is not None and not 3 < r["designed_child"]["ev"] < 5}
    refs[f"fan label, held-out, >= {MIN_TARGET_POSTS} posts (B reads this)"] = fan_labels(D, tau, train=False)
    out = [f"# Loli design detection: systems compared ({time.strftime('%Y-%m-%d %H:%M')})", "",
           f"Design only (is the character drawn loli / shota-like), no types. Fan threshold tau = {tau:.4f}. All references are held-out franchises.",
           "Columns: AUC of the score; right = share of verdicts (p >= 0.5) that match; right (sure) = the same on characters not uncertain; "
           "uncertain = share in the uncertain band (0.2-0.8); no answer = characters the system cannot score.", ""]
    for rn, ref in refs.items():
        out += [f"## {rn}: {len(ref)} characters, {sum(ref.values())} loli-like", "", "| system | AUC | right | right (sure) | uncertain | no answer |", "|---|---|---|---|---|---|"]
        for sn, res in systems.items():
            cs = [c for c in ref if c in res and c not in D.nonhuman]
            if len(cs) < 5:
                out.append(f"| {sn} | – | – | – | – | {len(ref)} |"); continue
            y = np.array([ref[c] for c in cs]); s = np.array([res[c]["score"] for c in cs]); p = np.array([res[c]["p_design"] for c in cs])
            unc = (p > 0.2) & (p < 0.8) if sn not in ("v2 (frozen)", "v3") else np.array([res[c].get("state") == "uncertain" for c in cs])
            auc = roc_auc_score(y, s) if len(set(y)) == 2 else float("nan")
            right = ((p >= 0.5) == y).mean(); sure = ((p[~unc] >= 0.5) == y[~unc]).mean() if (~unc).any() else float("nan")
            out.append(f"| {sn} | {auc:.3f} | {right:.0%} | {sure:.0%} | {unc.mean():.0%} | {len(ref) - len(cs)} |")
        out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--systems", default="A,A2,B,AB,ABF,joint,cal,A2B"); a = ap.parse_args()
    want = a.systems.split(",")
    D = Data()
    tau = fan_tau(D) if len(D.fan) >= 200 else None
    res: dict[str, dict] = {}
    if "A" in want:
        res["A"] = sys_A(D)
    if "A2" in want:
        res["A2"] = image_system(D, D.LA2, "A2"); res["A2"]["_meta"]["heads"] = D.a2_meta
    if tau is not None:
        if "B" in want:
            res["B"] = sys_B(D, tau)
        if any(s in want for s in ("AB", "ABF")):
            res["AB"], aux = sys_AB(D, tau)
            if "ABF" in want:
                res["ABF"] = sys_ABF(D, tau, res["AB"], aux)
        if "joint" in want:
            res["joint"], _ = sys_AB(D, tau, with_side=True, name="joint")
        if "A2B" in want:  # the B fine-tune and the layered models on top of A2
            res["A2B"], aux2 = sys_AB(D, tau, name="A2B", base="LA2", augment=6)
            res["A2BF"] = sys_ABF(D, tau, res["A2B"], aux2, name="A2BF")
            res["A2BF-cal"] = sys_ABF(D, tau, res["A2B"], aux2, prior=True, name="A2BF-cal")
            # reviewer's picks on the focus shows (2026-11-26): the balanced layered model matched 8 of 9, the base-rate shift 1 of 9
            # (Lucky Star cast, Komaro, Tan are loli-like designs; the teacher is not), so the production system builds on the balanced one
            res["final"] = sys_fan_update(D, res["A2BF"], "final")
        if "cal" in want:  # the same three with the base-rate correction (AB's uncorrected OOF logits feed ABF-cal, as in ABF)
            res["AB-cal"], aux_c = sys_AB(D, tau, name="AB-cal", prior=True)
            res["ABF-cal"] = sys_ABF(D, tau, res["AB"], aux, prior=True, name="ABF-cal")
            res["joint-cal"], _ = sys_AB(D, tau, with_side=True, name="joint-cal", prior=True)
    else:
        C.log("fan counts: only %d characters so far; B-based systems skipped", len(D.fan))
    for sn, r in res.items():
        st = states(r, D)
        for c in r:
            if c != "_meta":
                r[c]["state"] = st[c]
        (V3 / f"design_{sn}.json").write_text(json.dumps({str(k): v for k, v in r.items()}))
        C.log("%s states: %s", sn, {k: sum(1 for v in st.values() if v == k) for k in set(st.values())})
    md = evaluate({k: {c: v for c, v in r.items() if c != "_meta"} for k, r in res.items()}, D, tau if tau is not None else 0.02)
    (V3 / "design_eval.md").write_text(md); print(md)


if __name__ == "__main__":
    main()
