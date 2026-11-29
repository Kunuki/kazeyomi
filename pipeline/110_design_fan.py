"""Loli / shota DESIGN detection, rebuilt on fan consensus (root-cause analysis 2026-11-26; plan approved by the reviewer).

Why: every earlier image model (v2, v3, A, A2) was trained on Danbooru's `child` tag, which fans use for actual small children; the
design tag `loli` sits almost only on non-general posts, which this project never downloads. Pictures alone gave Riko 0.9 but Milim
0.05, Konata 0.12-0.37, Komaro 0.04. The fan-consensus label was also diluted (share of ALL posts, cut at 1.3%) and the fine-tune was
a 64-dimension character-average model. A probe with clear fan labels and a per-image model reached 82% on the reviewer's labels
(best before: 72%), AUC 0.93 on held-out fan labels, 0.97 / 91% against Gemma.

Design only, age-free (no age, stage, roles anywhere). No LLM. One model for all characters. Franchise hold-out as in 100.
  1. labels   per character from its Danbooru counts (107): k = loli + oppai_loli (or shota) posts, n = non-general posts (rating q + e,
              or s + q + e; chosen by which gives the better-separated two-group mixture on the training split) once those counts are
              fetched, else all posts. Two-component mixture on the log share (training split); a character is a CLEAR case when the
              posterior of the 'fans tag it' group given its counts (binomial likelihood, mixture prior) is >= 95% or <= 5%. The middle is
              not trained on.
  2. head F   per-image logistic model: every scoring image of a clear training-franchise character, label = the character's, weight
              1 / images of that character. Candidates (features: embedding / + tagger tags / + A2 child logit; C; MLP; a male head)
              compared by franchise-grouped 5-fold character-level AUC, training split only.
  3. p        one calibrated probability per character: out-of-fold image logits, random picture subsets with the corpus's picture-count
              distribution, logistic calibrator on [m, m / sqrt(k), 1 / sqrt(k)]. States: loli-like p >= 0.8, not p <= 0.2, else uncertain.
  4. + fan    the character's own counts as evidence: the same log-likelihood ratio added to the calibrated logit (>= 20 posts in n).
  4b. elderly a character whose pictures the tagger reads as elderly (old_woman / old_man mean >= 0.2) is not loli-like unless its fan
              evidence is strong; a drawn feature, not canon age.
  5. + side   height, looks text, tagger flat_chest stacked on top; kept only if it improves the grouped out-of-fold AUC.
Test-only references: clear fan labels of held-out franchises, the reviewer's labels, Gemma's visual reading.
Output: loli_v3/design_F.json (pictures), design_Ffan.json (+ fan evidence), design_Fside.json (if kept), loli_v3/design_eval.md.

usage: uv run python pipeline/110_design_fan.py [--mlp]
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

V3 = C.OUT / "loli_v3"
CLEAR_POST = 0.95
RGRID = np.exp(np.linspace(np.log(1e-5), np.log(0.98), 400))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def sig(x):
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------- 1. fan labels
def counts(r: dict, denom: str) -> tuple[int, int] | None:
    """(k tagged posts, n posts in the denominator) for one character, or None when the denominator is not available."""
    k = max((r.get("loli") or 0) + (r.get("oppai_loli") or 0), r.get("shota") or 0)
    if denom == "all":
        n = r.get("_total")
    else:
        parts = [r.get("rating:" + x) for x in ("s", "q", "e")] if denom == "sqe" else [r.get("rating:q"), r.get("rating:e")]
        n = None if any(p is None for p in parts) else sum(parts)
    if not n:
        return None
    return min(int(k), int(n)), int(n)


class FanModel:
    """Two-group mixture of fan shares (training split) and the binomial log-likelihood ratio of a character's counts."""

    def __init__(self, D, denom: str, min_n: int) -> None:
        from scipy.special import logsumexp
        from scipy.stats import norm
        from sklearn.mixture import GaussianMixture
        self.denom = denom
        v = [np.log((k + 0.5) / (n + 1)) for c, r in D.fan.items() if c not in D.hold and c not in D.nonhuman
             for kn in [counts(r, denom)] if kn for k, n in [kn] if n >= min_n]
        v = np.array(v)[:, None]
        gm = GaussianMixture(2, random_state=0).fit(v)
        mu = gm.means_.ravel(); sd = np.sqrt(gm.covariances_.ravel()); self.hi = int(np.argmax(mu)); self.lo = 1 - self.hi
        self.mu, self.sd, self.w = mu, sd, gm.weights_.ravel(); self.n_fit = len(v)
        self.separation = float(abs(mu[0] - mu[1]) / np.sqrt(0.5 * (sd[0] ** 2 + sd[1] ** 2)))  # d': how far apart the two groups are
        self.wlog = [norm.logpdf(np.log(RGRID), mu[j], sd[j]) - logsumexp(norm.logpdf(np.log(RGRID), mu[j], sd[j])) for j in range(2)]
        self.prior = float(self.w[self.hi])

    def llr(self, k: int, n: int) -> float:
        from scipy.special import logsumexp
        from scipy.stats import binom
        lb = binom.logpmf(k, n, RGRID)
        return float(logsumexp(lb + self.wlog[self.hi]) - logsumexp(lb + self.wlog[self.lo]))

    def char_llr(self, r: dict, min_n: int = 20) -> float | None:
        kn = counts(r, self.denom)
        if not kn or kn[1] < min_n:
            return None
        return self.llr(*kn)

    def describe(self) -> str:
        return (f"denominator {self.denom}: groups at {np.exp(self.mu[self.lo]):.4f} / {np.exp(self.mu[self.hi]):.4f} share, "
                f"separation d' {self.separation:.2f}, 'tag it' group weight {self.prior:.2f}, {self.n_fit} characters")


def choose_fan_model(D) -> FanModel:
    have_rating = sum(1 for r in D.fan.values() if r.get("rating:e") is not None and r.get("rating:q") is not None)
    cands = [FanModel(D, "all", 100)]
    if have_rating >= 0.8 * len(D.fan):
        cands += [FanModel(D, "qe", 30), FanModel(D, "sqe", 50)]
    else:
        C.log("rating counts for %d of %d characters: using the all-post share for now", have_rating, len(D.fan))
    for fm in cands:
        C.log("fan model, %s", fm.describe())
    return max(cands, key=lambda f: f.separation)


def clear_labels(D, fm: FanModel) -> dict[int, int]:
    """Clear cases by the posterior of the 'fans tag it' group given the counts (prior = the group's mixture weight): >= CLEAR_POST
    loli-like, <= 1 - CLEAR_POST not. A plain +-3 log-likelihood cut was lopsided (375 positives, 13 negatives): 0 of 300 posts is only
    -1.7 against a wide 'do not tag' group, but with the 24% prior it is a 5% posterior."""
    out = {}
    lp = float(np.log(fm.prior / (1 - fm.prior)))
    for c, r in D.fan.items():
        if c in D.nonhuman:
            continue
        l_ = fm.char_llr(r, min_n=30)
        if l_ is None:
            continue
        post = float(sig(l_ + lp))
        if post >= CLEAR_POST or post <= 1 - CLEAR_POST:
            out[c] = int(post >= CLEAR_POST)
    return out


# ---------------------------------------------------------------- 2. head F
def char_auc(y_img_char, scores, lab) -> float:
    from sklearn.metrics import roc_auc_score
    acc: dict[int, list] = {}
    for c, s in zip(y_img_char, scores):
        acc.setdefault(int(c), []).append(s)
    cs = list(acc)
    return float(roc_auc_score([lab[c] for c in cs], [np.mean(acc[c]) for c in cs]))


def fit_head(D, lab: dict[int, int]) -> dict:
    """Choose the head by franchise-grouped character-level AUC on the training split; return per-image logits for every scoring image
    (full fit) and out-of-fold logits for the training images."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    M = D.M
    tr = [c for c in lab if c not in D.hold and c in D.by_char]
    idx = np.concatenate([np.concatenate(list(D.by_char[c].values())) for c in tr])
    cid = D.img_cid[idx]; y = np.array([lab[int(c)] for c in cid]); grp = np.array([D.franchise.get(int(c), str(c)) for c in cid])
    cnt: dict[int, int] = {}
    for c in cid:
        cnt[int(c)] = cnt.get(int(c), 0) + 1
    w = np.array([1 / cnt[int(c)] for c in cid])
    male = np.array([D.pres.get(int(c), "female") == "male" for c in cid])
    C.log("head F: %d clear training characters (%d loli-like), %d images", len(tr), sum(lab[c] for c in tr), len(idx))
    Xtr = D.IMG[idx]
    fz = {False: M.Featurizer(Xtr, False), True: M.Featurizer(Xtr, True)}
    a2_sd = float(D.LA2[idx].std() + 1e-6)

    def feats(rows: np.ndarray, kind: str) -> np.ndarray:
        Z = fz["tags" in kind](D.IMG[rows])
        if "a2" in kind:
            Z = np.hstack([Z, 5.0 * (D.LA2[rows, None] / a2_sd)]).astype(np.float32)
        return Z

    folds = list(GroupKFold(5).split(idx, y, grp))
    best = None; table = []
    for kind in ("emb", "emb+tags", "emb+tags+a2"):
        Z = feats(idx, kind)
        for Cv in (0.001, 0.003, 0.01):
            oof = np.zeros(len(idx))
            for a_, b_ in folds:
                oof[b_] = LogisticRegression(C=Cv, max_iter=2000, class_weight="balanced").fit(Z[a_], y[a_], sample_weight=w[a_]).decision_function(Z[b_])
            auc = char_auc(cid, oof, lab); auc_m = char_auc(cid[male], oof[male], lab) if male.any() else float("nan"); auc_f = char_auc(cid[~male], oof[~male], lab)
            table.append((kind, Cv, auc, auc_f, auc_m))
            C.log("  %-12s C=%g: grouped OOF AUC %.3f (female %.3f, male %.3f)", kind, Cv, auc, auc_f, auc_m)
            if best is None or auc > best["auc"] + 1e-4:
                best = {"kind": kind, "C": Cv, "auc": auc, "auc_f": auc_f, "auc_m": auc_m, "oof": oof.copy()}
    # MLP candidate (non-linear head) on the best feature kind: run with --mlp. 2026-11-26: grouped OOF AUC 0.927 vs linear 0.963, so it
    # is off by default (12 minutes per run)
    try:
        if "--mlp" not in sys.argv:
            raise RuntimeError("skipped (pass --mlp to test it)")
        from sklearn.neural_network import MLPClassifier
        Z = feats(idx, best["kind"]); oof = np.zeros(len(idx)); rng = np.random.default_rng(0)
        for a_, b_ in folds:
            # balance by resampling (no sample weights in MLPClassifier): equal draws from both classes, characters equally weighted
            pa = w[a_] * np.where(y[a_] == 1, 0.5 / w[a_][y[a_] == 1].sum(), 0.5 / w[a_][y[a_] == 0].sum())
            samp = rng.choice(a_, size=min(30000, 2 * len(a_)), replace=True, p=pa / pa.sum())
            mlp = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2, max_iter=60, early_stopping=True, random_state=0).fit(Z[samp], y[samp])
            pr = np.clip(mlp.predict_proba(Z[b_])[:, 1], 1e-4, 1 - 1e-4); oof[b_] = np.log(pr / (1 - pr))
        auc = char_auc(cid, oof, lab)
        C.log("  MLP(256) on %s: grouped OOF AUC %.3f (linear best %.3f)", best["kind"], auc, best["auc"])
        mlp_auc = auc
    except Exception as e:  # noqa: BLE001
        C.log("  MLP candidate failed: %s", e); mlp_auc = None
    # a male-only head: used for male-presenting characters only if it beats the joint head on them
    Z = feats(idx, best["kind"]); mi = np.flatnonzero(male); male_head = None
    mfolds = list(GroupKFold(5).split(mi, y[mi], grp[mi])) if len(mi) else []
    if len({int(c) for c in cid[mi] if lab[int(c)] == 1}) >= 30 and all(len(set(y[mi[a_]])) == 2 for a_, _ in mfolds):
        oofm = np.zeros(len(mi))
        for a_, b_ in mfolds:
            oofm[b_] = LogisticRegression(C=best["C"], max_iter=2000, class_weight="balanced").fit(Z[mi[a_]], y[mi[a_]], sample_weight=w[mi[a_]]).decision_function(Z[mi[b_]])
        auc_male_only = char_auc(cid[mi], oofm, lab)
        C.log("  male-only head: grouped OOF AUC on male characters %.3f (joint head: %.3f)", auc_male_only, best["auc_m"])
        male_head = {"auc": auc_male_only, "oof": oofm, "rows": mi}
    use_male = bool(male_head and male_head["auc"] > best["auc_m"] + 0.01)
    C.log("head F chosen: %s C=%g, grouped OOF AUC %.3f; male head %s", best["kind"], best["C"], best["auc"], "used" if use_male else "not used")
    clf = LogisticRegression(C=best["C"], max_iter=2000, class_weight="balanced").fit(Z, y, sample_weight=w)
    L = np.concatenate([clf.decision_function(feats(np.arange(i, min(i + 20000, len(D.IMG))), best["kind"])) for i in range(0, len(D.IMG), 20000)]).astype(np.float32)
    oof = best["oof"]
    if use_male:
        clf_m = LogisticRegression(C=best["C"], max_iter=2000, class_weight="balanced").fit(Z[mi], y[mi], sample_weight=w[mi])
        img_male = np.array([D.pres.get(int(c), "female") == "male" for c in D.img_cid])
        rows_m = np.flatnonzero(img_male)
        for i in range(0, len(rows_m), 20000):
            r_ = rows_m[i:i + 20000]; L[r_] = clf_m.decision_function(feats(r_, best["kind"]))
        oof = oof.copy(); oof[mi] = male_head["oof"]
    L_oof = np.full(len(D.IMG), np.nan, np.float32); L_oof[idx] = oof
    return {"L": L, "L_oof": L_oof, "train_chars": tr, "meta": {"kind": best["kind"], "C": best["C"], "oof_auc": round(best["auc"], 3), "oof_auc_female": round(best["auc_f"], 3),
                                                              "oof_auc_male": round(best["auc_m"], 3), "mlp_oof_auc": None if mlp_auc is None else round(mlp_auc, 3),
                                                              "male_head": use_male, "n_train_chars": len(tr), "n_train_images": int(len(idx)), "candidates": [(k, c_, round(a, 3)) for k, c_, a, _, _ in table]}}


# ---------------------------------------------------------------- 3. calibrated probability per character
def calibration_rows(D, head: dict, lab: dict[int, int], reps: int = 6) -> tuple[np.ndarray, np.ndarray, list, np.ndarray]:
    """Out-of-fold aggregates of the training characters under random picture subsets (sizes follow the corpus distribution)."""
    rng = np.random.default_rng(0); n_dist = np.array(list(D.n_img.values()))
    Lo = head["L_oof"][:, None]
    X, y, who, ks = [], [], [], []
    for c in head["train_chars"]:
        allidx = np.concatenate(list(D.by_char[c].values()))
        sets = [allidx] + [rng.choice(allidx, size=k, replace=False) for k in (int(rng.choice(n_dist)) for _ in range(reps)) if k < len(allidx)]
        for s_ in sets:
            m = float(D.agg_idx(Lo, s_)[0]); k = len(s_)
            X.append([m, m / np.sqrt(k), 1 / np.sqrt(k)]); y.append(lab[c]); who.append(c); ks.append(k)
    return np.array(X), np.array(y), who, np.array(ks)


def fit_calibrator(X: np.ndarray, y: np.ndarray, prior: float | None):
    """prior None: balanced classes; else class weights so the positive class carries `prior` of the total weight."""
    from sklearn.linear_model import LogisticRegression
    pi = 0.5 if prior is None else prior
    w = np.where(y == 1, pi / max(y.sum(), 1), (1 - pi) / max((1 - y).sum(), 1))
    return LogisticRegression(C=10.0, max_iter=2000).fit(X, y, sample_weight=w * len(y))


def system_pictures(D, head: dict, cal, name: str) -> dict:
    out = {"_meta": {"system": name, **head["meta"]}}
    Lc = head["L"][:, None]
    for c in D.chars:
        allidx = np.concatenate(list(D.by_char[c].values())); k = len(allidx)
        m = float(D.agg_idx(Lc, allidx)[0])
        z = float(cal.decision_function(np.array([[m, m / np.sqrt(k), 1 / np.sqrt(k)]]))[0])
        out[c] = {"logit": round(z, 3), "raw": round(m, 3), "p_design": round(float(sig(z)), 4), "score": round(float(sig(z)), 4), "n": k}
    return out


def system_fan(D, base: dict, fm: FanModel, name: str, prior_logit: float) -> dict:
    out = {"_meta": {"system": name, "base": base["_meta"]["system"], "fan": fm.describe()}}
    for c in set(D.chars) | set(D.fan):
        r = base.get(c); f = D.fan.get(c)
        l_ = fm.char_llr(f) if f else None
        if r is None and l_ is None:
            continue
        z = (r["logit"] if r else prior_logit) + float(np.clip(l_ or 0.0, -8, 8))
        rec = dict(r) if r else {"n": 0}
        rec.update(logit=round(z, 3), p_design=round(float(sig(z)), 4), score=round(float(sig(z)), 4), fan_llr=None if l_ is None else round(float(np.clip(l_, -8, 8)), 2))
        if f:
            kn = counts(f, fm.denom)
            if kn:
                rec["fan_k"], rec["fan_n"] = kn
        out[c] = rec
    return out


# ---------------------------------------------------------------- 5. side signals
def system_side(D, head: dict, cal, lab: dict[int, int], base: dict, name: str) -> tuple[dict | None, dict]:
    """Height, looks text, tagger flat_chest stacked on the calibrated out-of-fold logit; (system or None, report)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    X, y, who, ks = calibration_rows(D, head, lab)
    z = cal.decision_function(X)
    names = [n for n in D.side_names if n != "log images"]; keep = [D.side_names.index(n) for n in names]
    S = np.stack([D.side[c][keep] for c in who])
    grp = np.array([D.franchise.get(c, str(c)) for c in who])
    oof0 = np.zeros(len(y)); oof1 = np.zeros(len(y))
    for a_, b_ in GroupKFold(5).split(S, y, grp):
        oof0[b_] = z[b_]
        oof1[b_] = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit(np.hstack([z[a_, None], S[a_]]), y[a_]).decision_function(np.hstack([z[b_, None], S[b_]]))
    a0, a1 = float(roc_auc_score(y, oof0)), float(roc_auc_score(y, oof1))
    thin = ks <= 3
    t0, t1 = float(roc_auc_score(y[thin], oof0[thin])), float(roc_auc_score(y[thin], oof1[thin]))
    clf = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit(np.hstack([z[:, None], S]), y)
    rep = {"auc_without": round(a0, 4), "auc_with": round(a1, 4), "auc_thin_without": round(t0, 4), "auc_thin_with": round(t1, 4),
           "weights": dict(zip(["F"] + names, np.round(clf.coef_[0], 3).tolist()))}
    C.log("side signals: grouped OOF AUC %.4f -> %.4f (<= 3 pictures: %.4f -> %.4f); weights %s", a0, a1, t0, t1, rep["weights"])
    if a1 < a0 + 0.003 and t1 < t0 + 0.005:
        C.log("side signals: no measurable gain, dropped")
        return None, rep
    out = {"_meta": {"system": name, **rep}}
    for c in D.chars:
        r = base[c]; zz = float(clf.decision_function(np.concatenate([[r["logit"]], D.side[c][keep]])[None])[0])
        out[c] = {**r, "logit": round(zz, 3), "p_design": round(float(sig(zz)), 4), "score": round(float(sig(zz)), 4)}
    return out, rep


# ---------------------------------------------------------------- 6. evaluation
ELDERLY = 0.2


def elderly_look(D) -> dict[int, float]:
    """Per character: mean over its pictures of the tagger's max(old_woman, old_man) probability. A drawn feature (wrinkles, grey
    hair), not canon age. Reviewer 2026-11-26: Chiyo and Koharu Utatane (small old ladies) came out loli-like; the head reads a small
    body as loli. At >= 0.2: 248 characters, 35 of them called loli / shota, none with strong fan-loli evidence."""
    TG = D.M.TG
    head = TG.tag_head(["old_woman", "old_man"])
    P = np.concatenate([sig(TG.tag_logits(D.IMG[i:i + 20000], head)).max(1) for i in range(0, len(D.IMG), 20000)])
    return {c: float(P[np.concatenate(list(D.by_char[c].values()))].mean()) for c in D.chars}


def add_states(res: dict, D, old: dict[int, float]) -> None:
    for c, r in res.items():
        if c == "_meta":
            continue
        o = old.get(c)
        if o is not None:
            r["elderly"] = round(o, 3)
        # elderly look overrides the design score unless the fans clearly tag the character loli / shota (log-likelihood ratio >= 3)
        if o is not None and o >= ELDERLY and (r.get("fan_llr") or 0) < 3 and c not in D.nonhuman:
            r["p_before_elderly"] = r["p_design"]
            r["p_design"] = round(min(r["p_design"], 0.05), 4); r["score"] = r["p_design"]; r["state"] = "elderly design"
            continue
        r["state"] = "non-humanoid" if c in D.nonhuman else "loli-like" if r["p_design"] >= 0.8 else "not loli-like" if r["p_design"] <= 0.2 else "uncertain"


def evaluate(systems: dict[str, dict], D, lab: dict[int, int], fm: FanModel, main: list[str]) -> str:
    from sklearn.metrics import roc_auc_score
    con = C.ensure_exp_db()
    for e, nm in (("loli_profile", "v2 (frozen)"), ("loli_profile_v3", "v3")):
        rows = {c: json.loads(p)["extra"] for c, p in con.execute("SELECT character_id, payload_json FROM result WHERE experiment=?", (e,))}
        systems[nm] = {c: {"p_design": float(x["verdict"] in ("loli", "shota")), "score": float(x["childlike"])} for c, x in rows.items()}
    con.close()
    for old, nm in (("A2", "A2 (child-tag pictures)"), ("final", "previous final")):
        p = V3 / f"design_{old}.json"
        if p.exists():
            systems[nm] = {int(k): v for k, v in json.loads(p.read_text()).items() if k != "_meta"}
    refs = {"Your checks": {int(k): v for k, v in json.loads((V3 / "reviewer_design_labels.json").read_text()).items()}}
    gem = json.loads((C.OUT.parent / "llm" / "loli_reference.json").read_text())
    refs["Gemma visual reading"] = {int(c): int(r["designed_child"]["ev"] >= 5) for c, r in gem.items()
                                    if int(c) in D.hold and (r.get("designed_child") or {}).get("ev") is not None and not 3 < r["designed_child"]["ev"] < 5}
    refs["Clear fan labels, held-out franchises (systems with fan evidence read these)"] = {c: v for c, v in lab.items() if c in D.hold}
    focus = set(D.split["focus"])

    def row(sn: str, res: dict, ref: dict, cs_all: list[int]) -> str:
        cs = [c for c in cs_all if c in res and c not in D.nonhuman]
        if len(cs) < 5:
            return f"| {sn} | – | – | – | – | {len(cs_all) - len(cs)} |"
        y = np.array([ref[c] for c in cs]); s = np.array([res[c]["score"] for c in cs]); p = np.array([res[c]["p_design"] for c in cs])
        unc = (p > 0.2) & (p < 0.8)
        auc = f"{roc_auc_score(y, s):.3f}" if len(set(y)) == 2 else "–"
        sure = f"{((p[~unc] >= 0.5) == y[~unc]).mean():.0%}" if (~unc).any() else "–"
        return f"| {sn} | {auc} | {((p >= 0.5) == y).mean():.0%} | {sure} | {unc.mean():.0%} | {len(cs_all) - len(cs)} |"

    head = ["| system | AUC | right | right (sure) | uncertain | no answer |", "|---|---|---|---|---|---|"]
    out = [f"# Loli design detection, fan-trained model ({time.strftime('%Y-%m-%d %H:%M')})", "",
           f"Design only, age-free. Fan labels: {fm.describe()}. All references are held-out franchises.",
           "Columns: AUC of the probability; right = verdicts (p >= 0.5) that match; right (sure) = the same outside the uncertain band (0.2-0.8); "
           "no answer = characters the system cannot score (no pictures and no fan counts, or non-humanoid).", ""]
    for rn, ref in refs.items():
        out += [f"## {rn}: {len(ref)} characters, {sum(ref.values())} loli-like", ""] + head
        out += [row(sn, res, ref, list(ref)) for sn, res in systems.items()] + [""]
    ref = refs["Your checks"]
    for sn in main:
        res = systems[sn]
        out += [f"## {sn}: your checks by group", ""] + head
        for gname, f_ in (("1 picture", lambda c: D.n_img.get(c, 0) == 1), ("2-3 pictures", lambda c: 2 <= D.n_img.get(c, 0) <= 3), ("4-9 pictures", lambda c: 4 <= D.n_img.get(c, 0) <= 9),
                          ("10+ pictures", lambda c: D.n_img.get(c, 0) >= 10), ("female-presenting", lambda c: D.pres.get(c) == "female"), ("male-presenting", lambda c: D.pres.get(c) == "male"),
                          ("your review shows", lambda c: c in focus)):
            out.append(row(gname, res, ref, [c for c in ref if f_(c)]))
        out += ["", f"Reliability of {sn} on the held-out clear fan labels and on your checks (share loli-like per probability bin):", "",
                "| p | held-out fan labels | your checks |", "|---|---|---|"]
        fl = refs["Clear fan labels, held-out franchises (systems with fan evidence read these)"]
        for lo_, hi_ in ((0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)):
            cells = []
            for rf in (fl, ref):
                cs = [c for c in rf if c in res and c not in D.nonhuman and lo_ <= res[c]["p_design"] < hi_]
                cells.append(f"{np.mean([rf[c] for c in cs]):.0%} of {len(cs)}" if cs else "–")
            out.append(f"| {lo_:.1f}-{min(hi_, 1):.1f} | {cells[0]} | {cells[1]} |")
        out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    M108 = _load("d108", "108_design.py")
    D = M108.Data()
    fm = choose_fan_model(D)
    C.log("fan model chosen: %s", fm.describe())
    lab = clear_labels(D, fm)
    C.log("clear fan labels: %d characters (%d loli-like); training %d, held-out %d", len(lab), sum(lab.values()),
          sum(1 for c in lab if c not in D.hold), sum(1 for c in lab if c in D.hold))
    head = fit_head(D, lab)
    X, y, who, ks = calibration_rows(D, head, lab)
    cal_bal = fit_calibrator(X, y, None); cal_pri = fit_calibrator(X, y, fm.prior)
    C.log("calibrator (balanced): coef %s, intercept %.2f; (prior %.2f): coef %s, intercept %.2f", np.round(cal_bal.coef_[0], 2).tolist(), cal_bal.intercept_[0],
          fm.prior, np.round(cal_pri.coef_[0], 2).tolist(), cal_pri.intercept_[0])
    res: dict[str, dict] = {}
    res["F pictures"] = system_pictures(D, head, cal_bal, "F")
    res["F pictures (base-rate)"] = system_pictures(D, head, cal_pri, "Fprior")
    res["F + fan evidence"] = system_fan(D, res["F pictures"], fm, "Ffan", 0.0)
    res["F (base-rate) + fan evidence"] = system_fan(D, res["F pictures (base-rate)"], fm, "Fpriorfan", float(np.log(fm.prior / (1 - fm.prior))))
    side, rep = system_side(D, head, cal_bal, lab, res["F pictures"], "Fside")
    if side is not None:
        res["F + side signals"] = side
        res["F + side + fan evidence"] = system_fan(D, side, fm, "Fsidefan", 0.0)
    files = {"F pictures": "F", "F + fan evidence": "Ffan", "F pictures (base-rate)": "Fprior", "F (base-rate) + fan evidence": "Fpriorfan",
             "F + side signals": "Fside", "F + side + fan evidence": "Fsidefan"}
    old = elderly_look(D)
    C.log("elderly look (tagger old_woman / old_man mean >= %.1f): %d characters", ELDERLY, sum(1 for v in old.values() if v >= ELDERLY))
    for sn, r in res.items():
        add_states(r, D, old)
        r["_meta"]["side_report"] = rep
        (V3 / f"design_{files[sn]}.json").write_text(json.dumps({str(k): v for k, v in r.items()}))
        st = [v["state"] for k, v in r.items() if k != "_meta"]
        C.log("%s states: %s", sn, {k: st.count(k) for k in sorted(set(st))})
    md = evaluate({k: {c: v for c, v in r.items() if c != "_meta"} for k, r in res.items()}, D, lab, fm, ["F pictures", "F + fan evidence"])
    (V3 / "design_eval.md").write_text(md); print(md)


if __name__ == "__main__":
    main()
