"""Shared runner for the text-side archetype experiments (NMF, AA, ICA).

A *variant* is an input representation of the top-N characters:
  bow                 TF-IDF bag of lemmas (sparse)                       -> unit space, named by terms
  phrase              spaCy bio-phrase units, all facets (sparse)         -> unit space, named by phrases
  phrase_personality  bio-phrase units from personality facets (sparse)   -> unit space
  bio_embed           bge embedding of the joined bios (dense 768)        -> embedding space, named by nearest terms/phrases/sentences
  sent_mean           mean of per-sentence bge embeddings (dense 768)     -> embedding space

A *method* object implements fit(X, k, seed) -> (W, profiles, transform) where W is n x k memberships (rows sum to 1),
profiles is k x d in the variant's space (for naming and Hungarian matching), transform(X_new) -> W_new with no refit.

Every run computes: bootstrap stability, post-hoc dere-label AUCs, AniList-vs-MAL consistency (fit on joined text,
transform the two single-source texts of characters that have both; mean cosine of the resulting membership vectors),
membership entropy, exemplars, and writes everything to data/scratch/experiments.sqlite for the UI.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

DENSE = {"bio_embed", "sent_mean"}
_LEMMA_KEEP = {"ADJ", "NOUN", "VERB", "ADV"}


# ----------------------------------------------------------------------------- inputs


def load_ids() -> list[int]:
    return C.load_json("char_ids")


def lemmatize_docs(texts: list[str]) -> list[str]:
    """Same lemmatisation as 01_text_features.bag_of_lemmas (deterministic)."""
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    docs = []
    for doc in nlp.pipe(texts, batch_size=64):
        toks, prev = [], None
        for t in doc:
            if t.pos_ in _LEMMA_KEEP and t.is_alpha and not t.is_stop and len(t.lemma_) > 2:
                lem = t.lemma_.lower()
                toks.append(lem)
                if prev is not None and prev[1] == "ADJ" and t.pos_ == "NOUN":
                    toks.append(f"{prev[0]}_{lem}")
                prev = (lem, t.pos_)
            else:
                prev = None
        docs.append(" ".join(toks))
    return docs


def bow_transform(docs: list[str], vocab: list[str], idf: np.ndarray) -> sp.csr_matrix:
    """TF-IDF (sublinear tf, l2) with a fixed vocabulary + idf: how a *new* bio enters the bow space."""
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(vocabulary=vocab, token_pattern=r"\S+", lowercase=False)
    X = cv.transform(docs).astype(np.float64)
    X.data = 1 + np.log(X.data)
    X = X @ sp.diags(idf)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()) + 1e-12
    return sp.diags(1 / norms) @ X


def bow_idf(bow: sp.csr_matrix) -> np.ndarray:
    n = bow.shape[0]
    df = np.asarray((bow > 0).sum(0)).ravel()
    return np.log((1 + n) / (1 + df)) + 1


def load_variant(name: str) -> tuple[np.ndarray | sp.csr_matrix, list[int], list[str] | None]:
    """Returns (X, cids, unit_texts or None for dense embedding variants)."""
    cids = load_ids()
    if name == "bow":
        X = sp.load_npz(C.OUT / "bow.npz").astype(np.float64)
        return X, cids, C.load_json("bow_vocab")
    if name in ("phrase", "phrase_personality"):
        facets = C.PERSONALITY_FACETS if name == "phrase_personality" else None
        X, _, texts, kept = C.trait_matrix(cids, ("bio_phrase",), facets=facets)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()) + 1e-12
        return (sp.diags(1 / norms) @ X).tocsr(), kept, texts
    if name == "bio_embed":
        return C.load_array("char_bio_joined").astype(np.float64), cids, None
    if name == "sent_mean":
        return C.load_array("char_sent_mean").astype(np.float64), cids, None
    if name in ("bio_embed_castdiff", "sent_mean_castdiff"):
        base = C.load_array("char_bio_joined" if name.startswith("bio") else "char_sent_mean").astype(np.float64)
        return cast_diff(base, cids), cids, None
    if name == "traits":
        # lexical trait profile (03_trait_lexicon.py): chars x traits z-scores; unit space named by trait words
        return C.load_array("trait_scores").astype(np.float64), cids, C.load_json("trait_names")
    if name == "evidence_poles":
        # pole evidences side by side (chars x 2*facets, in [0, 1]): a vertex can carry warmth+ and warmth- together
        facets = C.load_json("facet_evidence_meta")["facets"]
        X = np.hstack([C.load_array("facet_evidence_high"), C.load_array("facet_evidence_low")]).astype(np.float64)
        return X, cids, [f + "+" for f in facets] + [f + "-" for f in facets]
    if name == "evidence":
        # fused evidence facets (11_evidence_fuse.py): chars x facets in [-1, 1]; 0 = no evidence, so no centring
        return C.load_array("facet_evidence").astype(np.float64), cids, C.load_json("facet_evidence_meta")["facets"]
    if name.startswith("traits_") and name.endswith("_c"):
        # per-character centred profile: max-pooled similarities grow with bio length, so the row mean is a
        # "bio richness" axis (Spearman 0.53 with sentence count) that otherwise claims two AA vertices
        X, cids, texts = load_variant(name[:-2])
        return row_center(X), cids, texts
    if name.startswith("traits_"):
        # descriptor subsets written by 04 (adj/noun), 05 (adj_sel), 06 (adj_cl / adj_pol polarity-aware),
        # 07 (adj_core / adj_g<i> genre sets): trait_scores_<suffix>.npy + trait_names_<suffix>.json
        suf = name.split("_", 1)[1]
        return C.load_array(f"trait_scores_{suf}").astype(np.float64), cids, C.load_json(f"trait_names_{suf}")
    raise ValueError(name)


def row_center(X: np.ndarray) -> np.ndarray:
    """Subtract each character's mean descriptor score (same operation at transform time; no fitted statistic)."""
    return X - X.mean(1, keepdims=True)


def cast_mates(cids: list[int]) -> dict[int, list[int]]:
    """For each character, the other characters (within the corpus) of the anime they appear in."""
    from kazeyomi import db

    pos = {c: i for i, c in enumerate(cids)}
    by_anime: dict[int, list[int]] = {}
    mine: dict[int, set[int]] = {c: set() for c in cids}
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT DISTINCT character_id, anime_id FROM character_anime WHERE character_id IN ({q})", tuple(chunk)):
            by_anime.setdefault(r["anime_id"], []).append(r["character_id"])
            mine[r["character_id"]].add(r["anime_id"])
    out = {}
    for c in cids:
        mates = {m for a in mine[c] for m in by_anime.get(a, []) if m != c and m in pos}
        out[c] = sorted(mates)
    return out


def cast_diff(E: np.ndarray, cids: list[int], min_mates: int = 2) -> np.ndarray:
    """E minus the mean embedding of the character's cast mates: what sets a character apart from their own show.
    Characters with fewer than `min_mates` mates in the corpus fall back to E minus the global mean."""
    pos = {c: i for i, c in enumerate(cids)}
    mates = cast_mates(cids)
    g = E.mean(0)
    out = np.empty_like(E)
    for i, c in enumerate(cids):
        m = mates[c]
        ref = E[[pos[x] for x in m]].mean(0) if len(m) >= min_mates else g
        out[i] = E[i] - ref
    return out


# ----------------------------------------------------------------------------- methods


class NMFMethod:
    name = "nmf"

    def fit(self, X, k: int, seed: int):
        from sklearn.decomposition import NMF

        m = NMF(n_components=k, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=600, random_state=seed, tol=1e-4)
        W = m.fit_transform(X)
        return C.row_normalize(W), m.components_, (lambda Xn: C.row_normalize(m.transform(Xn)))


class AAMethod:
    """Archetypal analysis: characters are convex mixtures of k extreme 'pure' profiles."""

    name = "aa"

    def __init__(self, pca: int | None = None, n_init: int = 2, max_iter: int = 300):
        self.pca = pca
        self.n_init = n_init
        self.max_iter = max_iter

    def fit(self, X, k: int, seed: int):
        from aa import FastAA

        Xd = X.toarray() if sp.issparse(X) else np.asarray(X)
        proj = None
        if self.pca:
            from sklearn.decomposition import PCA

            proj = PCA(self.pca, random_state=seed).fit(Xd)
            Z = proj.transform(Xd)
        else:
            Z = Xd
        m = FastAA(n_archetypes=k, n_init=self.n_init, max_iter=self.max_iter, random_state=seed)
        W = m.fit_transform(Z)
        arche = m.archetypes_  # k x d(Z)
        profiles = proj.inverse_transform(arche) if proj is not None else arche
        self.last_residual = m.residual(Z, W)
        self.last_loss = m.loss_

        def transform(Xn):
            Xn = Xn.toarray() if sp.issparse(Xn) else np.asarray(Xn)
            Zn = proj.transform(Xn) if proj is not None else Xn
            return C.row_normalize(m.transform(Zn))

        return C.row_normalize(W), profiles, transform


class ICAMethod:
    """PCA-whiten then FastICA; axes are signed, memberships = normalised softplus of the positive side."""

    name = "ica"

    def __init__(self, pca: int = 64):
        self.pca = pca

    def fit(self, X, k: int, seed: int):
        from sklearn.decomposition import PCA, FastICA

        Xd = X.toarray() if sp.issparse(X) else np.asarray(X)
        pca = PCA(min(self.pca, Xd.shape[1], Xd.shape[0] - 1), whiten=True, random_state=seed).fit(Xd)
        Z = pca.transform(Xd)
        ica = FastICA(n_components=k, random_state=seed, max_iter=2000, whiten=False)
        S = ica.fit_transform(Z)
        # fix sign so each source is right-skewed (the "present" side is the heavy tail)
        from scipy.stats import skew

        sign = np.where(skew(S, axis=0) < 0, -1.0, 1.0)
        S = S * sign
        # profiles: mixing vectors mapped back to the input space
        mix = ica.mixing_ * sign  # pca-dims x k
        profiles = (pca.components_.T * np.sqrt(pca.explained_variance_)[None, :] @ mix).T  # k x d

        def memberships(Sn):
            return C.row_normalize(np.log1p(np.exp(np.clip(Sn, -30, 30))))

        def transform(Xn):
            Xn = Xn.toarray() if sp.issparse(Xn) else np.asarray(Xn)
            return memberships(ica.transform(pca.transform(Xn)) * sign)

        return memberships(S), profiles, transform


class AANNMethod(AAMethod):
    """Archetypal analysis for the vertices, but memberships are non-negative codes *without* the sum-to-one constraint:
    NNLS onto the fixed archetypes, or positive Lasso when alpha > 0 (sparser codes = clearer dominant types). A profile
    that resembles no archetype gets a small total activation instead of a 'flat' corner. The archetype fit is cached on
    disk (keyed by data shape/checksum, k, seed) so alpha sweeps do not refit."""

    name = "aa_nn"

    def __init__(self, pca: int | None = None, n_init: int = 2, max_iter: int = 300, alpha: float = 0.0, cache: bool = True):
        super().__init__(pca=pca, n_init=n_init, max_iter=max_iter)
        self.alpha = alpha
        self.cache = cache

    def fit(self, X, k: int, seed: int):
        from scipy.optimize import nnls

        from aa import FastAA

        Xd = X.toarray() if sp.issparse(X) else np.asarray(X)
        proj = None
        if self.pca:
            from sklearn.decomposition import PCA

            proj = PCA(self.pca, random_state=seed).fit(Xd)
            Z = proj.transform(Xd)
        else:
            Z = Xd
        import hashlib

        digest = hashlib.sha1(np.ascontiguousarray(Z[:300], dtype=np.float32).tobytes()).hexdigest()[:12]
        key = f"{Z.shape[0]}x{Z.shape[1]}_{digest}_k{k}_s{seed}_pca{self.pca or 0}"
        cache_path = C.OUT / "aa_cache" / f"{key}.npy"
        if self.cache and cache_path.exists():
            arche = np.load(cache_path)
            loss = float("nan")
        else:
            m = FastAA(n_archetypes=k, n_init=self.n_init, max_iter=self.max_iter, random_state=seed)
            m.fit_transform(Z)
            arche = np.asarray(m.archetypes_)
            loss = m.loss_
            if self.cache and Z.shape[0] > 5000:  # full fits only; bootstrap subsamples are not cached
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, arche)
        profiles = proj.inverse_transform(arche) if proj is not None else arche
        A = np.asarray(arche, dtype=np.float64).T  # d x k
        alpha = self.alpha

        def codes(Zn):
            Zn = np.asarray(Zn, dtype=np.float64)
            if alpha <= 0:
                return np.array([nnls(A, z)[0] for z in Zn])
            from sklearn.linear_model import Lasso

            las = Lasso(alpha=alpha, positive=True, fit_intercept=False, max_iter=5000, tol=1e-5)
            # one Lasso fit per row: X = A (d x k), y = z (d)
            return np.array([las.fit(A, z).coef_.copy() for z in Zn])

        W = codes(Z)
        self.last_residual = np.linalg.norm(Z - W @ arche, axis=1) / (np.linalg.norm(Z, axis=1) + 1e-9)
        self.last_loss = loss
        self.last_activation = W.sum(1)

        def transform(Xn):
            Xn = Xn.toarray() if sp.issparse(Xn) else np.asarray(Xn)
            return codes(proj.transform(Xn) if proj is not None else Xn)

        return W, profiles, transform


METHODS = {"nmf": NMFMethod, "aa": AAMethod, "ica": ICAMethod, "aa_nn": AANNMethod}


# ----------------------------------------------------------------------------- naming (no LLM)


class Namer:
    """Describe a profile vector by nearest vocabulary terms, bio phrases and sentences (embedding space),
    or by its largest coordinates (unit space)."""

    def __init__(self, unit_texts: list[str] | None):
        self.unit_texts = unit_texts
        self._emb = None

    def _load_emb(self):
        if self._emb is None:
            vocab = C.load_json("bow_vocab")
            words = {w for t in vocab for w in t.split("_")}  # content lemmas; proper nouns were excluded upstream
            ph_texts, ph_emb = C.load_json("phrase_texts"), C.load_array("phrase_emb")
            keep = [i for i, t in enumerate(ph_texts) if all(w in words or w.endswith("s") and w[:-1] in words for w in t.replace("&#039;", "'").split())]
            self._emb = {
                "terms": ([t.replace("_", " ") for t in vocab], C.load_array("vocab_emb")),
                "phrases": ([ph_texts[i] for i in keep], ph_emb[keep]),
            }
        return self._emb

    def describe(self, profile: np.ndarray, n: int = 25) -> list[tuple[str, float]]:
        if self.unit_texts is not None:
            idx = np.argsort(-profile)[:n]
            out = [(self.unit_texts[i], float(profile[i])) for i in idx if profile[i] > 0]
            if len(out) < 5:  # a "low everything" corner: say what it is *not* ("¬word" chips) instead of staying blank
                neg = np.argsort(profile)[: n - len(out)]
                out += [("¬" + self.unit_texts[i], float(profile[i])) for i in neg if profile[i] < 0]
            return out
        emb = self._load_emb()
        p = profile / (np.linalg.norm(profile) + 1e-9)
        out: list[tuple[str, float]] = []
        for key, (texts, E) in emb.items():
            s = E @ p
            idx = np.argsort(-s)[: n // 2 if key == "terms" else n - n // 2]
            out += [(texts[i], float(s[i])) for i in idx]
        out.sort(key=lambda t: -t[1])
        return out

    def sentences(self, profile: np.ndarray, n: int = 6) -> list[tuple[int, str, float]]:
        """Nearest bio sentences (character_id, text, cos) to a profile; embedding variants only."""
        if self.unit_texts is not None:
            return []
        S = np.load(C.OUT / "sent_emb.npy", mmap_mode="r")
        meta = pl.read_parquet(C.OUT / "sentences.parquet")
        p = (profile / (np.linalg.norm(profile) + 1e-9)).astype(np.float32)
        best: list[tuple[float, int]] = []
        step = 50000
        for s in range(0, S.shape[0], step):
            sc = np.asarray(S[s : s + step]) @ p
            idx = np.argpartition(-sc, min(n, len(sc) - 1))[:n]
            best += [(float(sc[i]), s + i) for i in idx]
        best.sort(reverse=True)
        cid = meta["character_id"].to_list()
        txt = meta["text"].to_list()
        return [(cid[i], txt[i][:200], round(sc, 3)) for sc, i in best[:n]]


# ----------------------------------------------------------------------------- consistency (AniList vs MAL)


def single_source_inputs(variant: str, cids: list[int]) -> tuple[np.ndarray | sp.csr_matrix, np.ndarray | sp.csr_matrix, np.ndarray]:
    """Inputs built from the AniList-only and MAL-only text of each character, plus a mask of who has both."""
    ids = load_ids()
    pos = {c: i for i, c in enumerate(ids)}
    rows = np.array([pos[c] for c in cids])
    has = C.load_json("char_has")
    both = (np.array(has["anilist"])[rows] == 1) & (np.array(has["mal"])[rows] == 1)
    if variant in ("bio_embed", "sent_mean", "bio_embed_castdiff", "sent_mean_castdiff"):
        A = C.load_array("char_bio_anilist")[rows].astype(np.float64)
        M = C.load_array("char_bio_mal")[rows].astype(np.float64)
        if variant.endswith("_castdiff"):
            A, M = cast_diff(A, cids), cast_diff(M, cids)
        return A, M, both
    if variant == "evidence_poles":
        A = np.hstack([C.load_array("facet_evidence_anilist_high"), C.load_array("facet_evidence_anilist_low")])[rows].astype(np.float64)
        M = np.hstack([C.load_array("facet_evidence_mal_high"), C.load_array("facet_evidence_mal_low")])[rows].astype(np.float64)
        both = both & (np.abs(A).sum(1) > 0) & (np.abs(M).sum(1) > 0)
        return A, M, both
    if variant == "evidence":
        A = C.load_array("facet_evidence_anilist")[rows].astype(np.float64)
        M = C.load_array("facet_evidence_mal")[rows].astype(np.float64)
        both = both & (np.abs(A).sum(1) > 0) & (np.abs(M).sum(1) > 0)  # characters with evidence from both bios
        return A, M, both
    if variant.startswith("traits"):
        centred = variant.endswith("_c")
        base = variant[:-2] if centred else variant
        suf = "" if base == "traits" else "_" + base.split("_", 1)[1]
        A = C.load_array(f"trait_scores{suf}_anilist")[rows].astype(np.float64)
        M = C.load_array(f"trait_scores{suf}_mal")[rows].astype(np.float64)
        both = both & ~np.isnan(A).any(1) & ~np.isnan(M).any(1)
        A[np.isnan(A)] = 0.0
        M[np.isnan(M)] = 0.0
        if centred:
            A, M = row_center(A), row_center(M)
        return A, M, both
    if variant == "bow":
        b = C.bios(cids)
        vocab = C.load_json("bow_vocab")
        idf = bow_idf(sp.load_npz(C.OUT / "bow.npz"))
        a_docs = lemmatize_docs([b.get(c, {}).get("anilist", "") for c in cids])
        m_docs = lemmatize_docs([b.get(c, {}).get("mal", "") for c in cids])
        return bow_transform(a_docs, vocab, idf), bow_transform(m_docs, vocab, idf), both
    return None, None, both  # phrase variants: units were extracted from joined bios; no per-source split


def consistency(transform, variant: str, cids: list[int]) -> dict:
    A, M, both = single_source_inputs(variant, cids)
    if A is None or both.sum() < 50:
        return {"consistency_cos": None, "n_both": int(both.sum())}
    Wa = transform(A[both] if not sp.issparse(A) else A[np.where(both)[0]])
    Wm = transform(M[both] if not sp.issparse(M) else M[np.where(both)[0]])
    cos = np.sum(Wa * Wm, 1) / (np.linalg.norm(Wa, axis=1) * np.linalg.norm(Wm, axis=1) + 1e-9)
    same_top = float(np.mean(Wa.argmax(1) == Wm.argmax(1)))
    return {"consistency_cos": round(float(np.nanmean(cos)), 3), "consistency_same_top": round(same_top, 3), "n_both": int(both.sum())}


# ----------------------------------------------------------------------------- run


def entropy_stats(W: np.ndarray) -> dict:
    act = W.sum(1)
    Wn = W / (act[:, None] + 1e-12)  # shares; identical to W for simplex memberships
    H = -(Wn * np.log(Wn + 1e-12)).sum(1) / np.log(W.shape[1])
    out = {"entropy_mean": round(float(H.mean()), 3), "share_top_gt_0.5": round(float((Wn.max(1) > 0.5).mean()), 3),
           "mass": [round(float(x), 3) for x in Wn.mean(0)]}
    if not np.allclose(act, 1.0, atol=1e-3):  # non-simplex codes: how much fires at all, and how often nothing does
        med = float(np.median(act))
        out.update({"activation_median": round(med, 4), "share_flat_lt_quarter_median": round(float((act < 0.25 * med).mean()), 4),
                    "share_flat_lt_half_median": round(float((act < 0.5 * med).mean()), 4)})
    return out


def exemplar_mask(W: np.ndarray, cids: list[int], max_rank_pos: int = 4000, min_sents: int = 8) -> np.ndarray:
    """W with -1 for characters that are not good human-verification exemplars: outside the first `max_rank_pos`
    characters (cids are in rank order) or with fewer than `min_sents` bio sentences."""
    ok = (np.arange(len(cids)) < max_rank_pos) & (sentence_counts(cids) >= min_sents)
    return np.where(ok[:, None], W, -1.0)


def sentence_counts(cids: list[int]) -> np.ndarray:
    meta = pl.read_parquet(C.OUT / "sentences.parquet").group_by("character_id").len()
    d = dict(zip(meta["character_id"].to_list(), meta["len"].to_list()))
    return np.array([d.get(c, 0) for c in cids])


def run(method_name: str, variant: str, k: int, seed: int = 0, n_boot: int = 8, method_kwargs: dict | None = None,
        name: str | None = None, write: bool = True) -> dict:
    method = METHODS[method_name](**(method_kwargs or {}))
    X, cids, unit_texts = load_variant(variant)
    C.log("%s on %s: X=%s k=%d", method_name, variant, X.shape, k)
    W, profiles, transform = method.fit(X, k, seed)
    residual = getattr(method, "last_residual", None)  # capture before the bootstrap refits overwrite it
    aa_loss = getattr(method, "last_loss", None)
    activation = getattr(method, "last_activation", None)

    def fit_profiles(Xs, kk, sd):
        return method.fit(Xs, kk, sd)[1]

    stab = C.bootstrap_stability(fit_profiles, X, k, n_boot=n_boot, seed=seed) if n_boot > 0 else {"stability_mean": None, "stability_min": None, "n_boot": 0}
    labels = C.dere_labels(cids)
    aucs = C.label_auc(W, labels)
    cons = consistency(transform, variant, cids)
    ent = entropy_stats(W)
    # determinism: transform the first 50 rows twice
    Xs = X[:50]
    det = float(np.abs(transform(Xs) - transform(Xs)).max())
    metrics = {**stab, **cons, **ent, "dere_auc": aucs, "transform_determinism_maxdiff": det, "n": len(cids)}

    namer = Namer(unit_texts)
    top_units = [namer.describe(profiles[j]) for j in range(k)]
    sents = {j: namer.sentences(profiles[j]) for j in range(k)} if unit_texts is None else {}
    ex = C.top_exemplars(exemplar_mask(W, cids), cids)

    exp_name = name or f"{method_name}_{variant}_k{k}"
    params = {"method": method_name, "variant": variant, "k": k, "seed": seed, "method_kwargs": method_kwargs or {},
              "personality_facets": C.PERSONALITY_FACETS if variant == "phrase_personality" else None}
    meta = C.archetype_meta(W, cids, top_units, metrics, inputs={"variant": variant, "shape": list(X.shape)})
    for j, a in enumerate(meta["archetypes"]):
        a["exemplars"] = ex[j]
        if sents:
            a["sentences"] = [{"character_id": c, "text": t, "cos": s} for c, t, s in sents[j]]

    def contrib(i: int):
        j = int(np.argmax(W[i]))
        if unit_texts is not None:
            row = X[i].toarray().ravel() if sp.issparse(X) else X[i]
            c = row * profiles[j]
            idx = np.argsort(-c)[:8]
            return [[unit_texts[t], round(float(c[t]), 4)] for t in idx if c[t] > 0]
        return []

    if residual is not None:
        metrics["aa_relative_loss"] = round(float(aa_loss if aa_loss is not None else np.nan), 4)
    rows = C.payloads(W, cids, contrib_fn=contrib, residual=residual)
    act = activation
    if act is not None:
        med = float(np.median(act))
        for i, cid in enumerate(cids):
            rows[cid].setdefault("extra", {})["activation"] = round(float(act[i]), 4)
            rows[cid]["extra"]["activation_rel"] = round(float(act[i] / (med + 1e-9)), 3)
    if write:
        C.write_experiment(exp_name, "text", params, meta, rows)
    print_summary(exp_name, meta)
    return {"name": exp_name, "metrics": metrics, "meta": meta, "W": W, "cids": cids}


def print_summary(name: str, meta: dict) -> None:
    m = meta["metrics"]
    nm = C.names([c for a in meta["archetypes"] for c in a["exemplars"][:6]])
    print(f"\n== {name}")
    print(f"stability {m['stability_mean']} (min {m['stability_min']})  consistency {m.get('consistency_cos')} "
          f"same-top {m.get('consistency_same_top')}  entropy {m['entropy_mean']}  top>0.5 {m['share_top_gt_0.5']}")
    print("dere AUC:", {k: (v['auc'], f"A{v['best_archetype']}", v['n_pos']) for k, v in m["dere_auc"].items()})
    for a in meta["archetypes"]:
        kw = ", ".join(a["keywords"][:8])
        exs = ", ".join(nm.get(c, str(c)) for c in a["exemplars"][:6])
        print(f"  A{a['idx']} mass={a['mass']:.3f} | {kw}\n      e.g. {exs}")
