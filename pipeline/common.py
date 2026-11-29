"""Shared helpers for the dere-archetype scratch experiments.

Deterministic by construction: no LLM anywhere. Everything here reads the project DB read-only
(except `write_experiment`, which writes to the separate data/scratch/experiments.sqlite) and
caches arrays under data/scratch/dere/. Delete `scratch/dere` and `data/scratch` to remove all traces.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from kazeyomi import config, db

OUT = config.DATA_DIR / "scratch" / "dere"
EXP_DB = config.DATA_DIR / "scratch" / "experiments.sqlite"
TOP_N = 10000

# Taxonomy facets (data/embeddings/taxonomy.json, 2026-10-27 run) whose keywords read as personality /
# temperament / morals rather than clothing, colour, body, props or occupation. This is the single explicit
# human choice in the pipeline; it is recorded in every experiment's params and the unfiltered variant is
# always run next to it.
PERSONALITY_FACETS = [1, 2, 14, 15, 20]
DERE_WORDS = ["tsundere", "yandere", "kuudere", "dandere", "deredere", "himedere", "kamidere", "undere", "mayadere"]


def log(msg: str, *args) -> None:
    print(time.strftime("%H:%M:%S"), msg % args if args else msg, flush=True)


# ----------------------------------------------------------------------------- corpus


FOCUS = Path(__file__).resolve().parent / "focus_shows.json"


def focus_shows(include_contrast: bool = False) -> list[dict]:
    """[{name, patterns, anime_ids, role, expect}] from focus_shows.json (empty when the file is absent). Shows with
    role "contrast" (Naruto, Dragon Ball: expected to score low) are review material only; pipeline steps that key on the
    focus shows (character set, episode passes) leave them out unless include_contrast is set."""
    if not FOCUS.exists():
        return []
    out = []
    for show in json.loads(FOCUS.read_text()).get("shows", []):
        if show.get("role") == "contrast" and not include_contrast:
            continue
        ids: set[int] = set()
        for pat in show["patterns"]:
            ids |= {r["anime_id"] for r in db.all_rows("SELECT anime_id FROM anime WHERE lower(title) LIKE ? OR lower(title_english) LIKE ?", (pat, pat))}
        out.append({"name": show["name"], "patterns": show["patterns"], "anime_ids": sorted(ids), "role": show.get("role", "focus"), "expect": show.get("expect", "mixed")})
    return out


def focus_characters(include_contrast: bool = False) -> list[int]:
    """Characters of the focus shows that have at least one bio, in rank order (unranked last)."""
    ids = sorted({a for s in focus_shows(include_contrast) for a in s["anime_ids"]})
    if not ids:
        return []
    q = ",".join("?" * len(ids))
    rows = db.all_rows(
        f"SELECT DISTINCT c.character_id, c.rank FROM character c JOIN character_anime ca USING(character_id) "
        f"WHERE ca.anime_id IN ({q}) AND EXISTS (SELECT 1 FROM character_text t WHERE t.character_id=c.character_id AND t.kind='bio') "
        f"ORDER BY c.rank IS NULL, c.rank", tuple(ids))
    return [r["character_id"] for r in rows]


def top_characters(n: int = TOP_N, focus: bool = True) -> list[int]:
    """Top-n characters by rank, followed by the focus-show characters (focus_shows.json) that are not in the top n.
    Appending keeps the positions of the top-n block stable, so chunked outputs indexed by position stay valid."""
    rows = db.all_rows("SELECT character_id FROM character WHERE rank IS NOT NULL ORDER BY rank LIMIT ?", (n,))
    out = [r["character_id"] for r in rows]
    if focus:
        seen = set(out)
        out += [c for c in focus_characters() if c not in seen]
    return out


def names(cids: list[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    for chunk in _chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT character_id, canonical_name FROM character WHERE character_id IN ({q})", tuple(chunk)):
            out[r["character_id"]] = r["canonical_name"]
    return out


_MARKUP = [
    (re.compile(r"~!|!~"), " "),  # AniList spoiler markers
    (re.compile(r"\[/?spoiler\]", re.I), " "),  # MAL spoiler markers
    (re.compile(r"<[^>]{1,40}>"), " "),  # html tags
    (re.compile(r"\[/?(b|i|u|url|img|quote|center|size|color)(=[^\]]*)?\]", re.I), " "),  # bbcode
    (re.compile(r"__|\*\*|~~|^#+\s*", re.M), ""),  # markdown emphasis / headings
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),  # markdown links -> text
    (re.compile(r"https?://\S+"), " "),
    (re.compile(r"\(Source:[^)]*\)|\[Written by [^\]]*\]", re.I), " "),
    (re.compile(r"No biography written\.?", re.I), " "),
]


def clean_bio(text: str) -> str:
    """Strip markup only. Every content line is kept (height, affiliation, birthday ... all carry signal)."""
    t = text or ""
    for pat, rep in _MARKUP:
        t = pat.sub(rep, t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def bios(cids: list[int]) -> dict[int, dict[str, str]]:
    """{cid: {"anilist": cleaned text, "mal": cleaned text}} (missing sources omitted)."""
    out: dict[int, dict[str, str]] = {}
    for chunk in _chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(
            f"SELECT character_id, source, text FROM character_text WHERE kind='bio' AND character_id IN ({q})", tuple(chunk)
        ):
            t = clean_bio(r["text"])
            if len(t) >= 10:
                out.setdefault(r["character_id"], {})[r["source"]] = t
    return out


_HEIGHT = re.compile(r"height[^\n:]{0,20}:\s*([0-9]{2,3})(?:[.,]([0-9]))?\s*cm", re.I)
_HEIGHT_FT = re.compile(r"height[^\n:]{0,20}:\s*([4-7])'\s*([0-9]{1,2})?", re.I)


def parse_height_cm(text: str) -> float | None:
    """Height in cm from 'Height: 178 cm' or "Height: 5'10" lines; None if absent. Structured feature."""
    m = _HEIGHT.search(text or "")
    if m:
        v = float(m.group(1)) + (float(m.group(2)) / 10 if m.group(2) else 0.0)
        return v if 60 <= v <= 300 else None
    m = _HEIGHT_FT.search(text or "")
    if m:
        v = int(m.group(1)) * 30.48 + (int(m.group(2)) if m.group(2) else 0) * 2.54
        return round(v, 1)
    return None


def structured(cids: list[int]) -> dict[str, np.ndarray]:
    """Deterministic structured features per character (NaN when unknown): height_cm, gender code, age."""
    rows = {r["character_id"]: r for r in db.all_rows(
        f"SELECT character_id, gender, age FROM character WHERE character_id IN ({','.join('?' * len(cids))})", tuple(cids))}
    b = bios(cids)
    height = np.full(len(cids), np.nan)
    gender = np.full(len(cids), np.nan)
    age = np.full(len(cids), np.nan)
    for i, cid in enumerate(cids):
        texts = b.get(cid, {})
        for t in texts.values():
            h = parse_height_cm(t)
            if h:
                height[i] = h
                break
        r = rows.get(cid)
        if r is not None:
            g = (r["gender"] or "").lower()
            gender[i] = {"female": 1.0, "male": 0.0}.get(g, np.nan)
            m = re.search(r"\d{1,3}", str(r["age"] or ""))
            if m and 0 < int(m.group()) < 200:
                age[i] = float(m.group())
    return {"height_cm": height, "gender_female": gender, "age": age}


# ----------------------------------------------------------------------------- unit matrix


def _taxonomy_unit_facets() -> dict[int, int]:
    """unit_id -> facet_id from taxonomy.json (units left as noise map to -1)."""
    p = config.EMBEDDINGS_DIR / "taxonomy.json"
    if not p.exists():
        return {}
    t = json.loads(p.read_text())
    cat_facet = {c["category_id"]: c["facet_id"] for c in t["categories"]}
    return {int(u): cat_facet.get(topic, -1) for u, topic in t["assignments"].items()}


def trait_matrix(
    cids: list[int],
    unit_types: tuple[str, ...] = ("bio_phrase",),
    facets: list[int] | None = None,
    min_df: int = 3,
    min_units: int = 5,
    tfidf: bool = True,
) -> tuple[sp.csr_matrix, list[int], list[str], list[int]]:
    """Character x unit matrix. Returns (X, unit_ids, unit_texts, kept_cids).

    `facets` restricts units to those assigned to the given taxonomy facets. Rows with fewer than `min_units`
    units are dropped (kept_cids tells which survived). `llm_trait` units are never included.
    """
    unit_types = tuple(u for u in unit_types if u != "llm_trait")
    q_types = ",".join("?" * len(unit_types))
    units = db.all_rows(f"SELECT unit_id, text, df FROM unit WHERE unit_type IN ({q_types}) AND df >= ?", (*unit_types, min_df))
    if facets is not None:
        uf = _taxonomy_unit_facets()
        units = [u for u in units if uf.get(u["unit_id"], -1) in set(facets)]
    uid_index = {u["unit_id"]: i for i, u in enumerate(units)}
    texts = [u["text"] for u in units]
    dfs = np.array([u["df"] for u in units], dtype=np.float64)
    cid_index = {c: i for i, c in enumerate(cids)}
    rows, cols, vals = [], [], []
    for chunk in _chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(
            f"SELECT character_id, unit_id, weight FROM character_unit WHERE character_id IN ({q})", tuple(chunk)
        ):
            j = uid_index.get(r["unit_id"])
            if j is not None:
                rows.append(cid_index[r["character_id"]])
                cols.append(j)
                vals.append(1.0)
    X = sp.csr_matrix((vals, (rows, cols)), shape=(len(cids), len(units)), dtype=np.float64)
    X.data[:] = 1.0
    X.sum_duplicates()
    X.data[:] = 1.0
    keep = np.asarray(X.getnnz(axis=1)).ravel() >= min_units
    X = X[keep]
    kept = [c for c, k in zip(cids, keep) if k]
    if tfidf:
        n_docs = db.scalar("SELECT COUNT(*) FROM character WHERE rank IS NOT NULL") or len(cids)
        idf = np.log((1 + n_docs) / (1 + dfs)) + 1.0
        X = X @ sp.diags(idf)
    return X.tocsr(), [u["unit_id"] for u in units], texts, kept


def unit_vectors(unit_ids: list[int]) -> np.ndarray:
    """bge vectors for the given units from the discover cache (rows of zeros for units missing there)."""
    from kazeyomi.discover import embed

    emb, ids, _ = embed.load()
    pos = {u: i for i, u in enumerate(ids)}
    out = np.zeros((len(unit_ids), emb.shape[1]), dtype=np.float32)
    for k, u in enumerate(unit_ids):
        i = pos.get(u)
        if i is not None:
            out[k] = emb[i]
    return out


# ----------------------------------------------------------------------------- cached features


def save_array(name: str, arr: np.ndarray) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.npy"
    np.save(p, arr)
    return p


def load_array(name: str) -> np.ndarray:
    return np.load(OUT / f"{name}.npy")


def save_json(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(obj))
    return p


def load_json(name: str):
    return json.loads((OUT / f"{name}.json").read_text())


def embedder():
    """The fixed sentence-transformer (same model as discover/embed.py). Normalised outputs."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL)


def encode(model, texts: list[str], batch_size: int = 64) -> np.ndarray:
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


# ----------------------------------------------------------------------------- post-hoc labels (never used for fitting)


def dere_labels(cids: list[int]) -> dict[str, np.ndarray]:
    """Boolean vectors per dere word: Danbooru character tag OR word in a bio. Validation only."""
    idx = {c: i for i, c in enumerate(cids)}
    out = {w: np.zeros(len(cids), dtype=bool) for w in DERE_WORDS}
    for chunk in _chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(
            f"SELECT character_id, tag FROM character_tag WHERE source='danbooru' AND character_id IN ({q}) AND tag IN ({','.join('?' * len(DERE_WORDS))})",
            (*chunk, *DERE_WORDS),
        ):
            out[r["tag"]][idx[r["character_id"]]] = True
        for r in db.all_rows(f"SELECT character_id, text FROM character_text WHERE character_id IN ({q})", tuple(chunk)):
            low = (r["text"] or "").lower()
            for w in DERE_WORDS:
                if re.search(rf"\b{w}\b", low):  # word match ("undere" must not fire on "underestimated")
                    out[w][idx[r["character_id"]]] = True
    return {w: v for w, v in out.items() if v.sum() >= 5}


def label_auc(W: np.ndarray, labels: dict[str, np.ndarray]) -> dict[str, dict]:
    """For each label: the archetype whose weight best separates positives (AUC) and that AUC."""
    from sklearn.metrics import roc_auc_score

    out = {}
    for name, y in labels.items():
        if y.sum() < 5 or y.sum() == len(y):
            continue
        aucs = [roc_auc_score(y, W[:, k]) for k in range(W.shape[1])]
        k = int(np.argmax(aucs))
        out[name] = {"n_pos": int(y.sum()), "best_archetype": k, "auc": round(float(aucs[k]), 3),
                     "all": [round(float(a), 3) for a in aucs]}
    return out


# ----------------------------------------------------------------------------- metrics


def hungarian_match(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float]:
    """Match rows of A to rows of B by cosine similarity; returns (perm, mean matched cosine)."""
    from scipy.optimize import linear_sum_assignment

    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    S = An @ Bn.T
    r, c = linear_sum_assignment(-S)
    return c, float(S[r, c].mean())


def bootstrap_stability(fit_fn, X, k: int, n_boot: int = 10, frac: float = 0.8, seed: int = 0) -> dict:
    """Refit on subsamples and Hungarian-match archetype profiles to the full fit.

    fit_fn(X_sub, k, seed) -> profile matrix (k x d) in a space comparable across fits (unit space or embedding space).
    Returns mean/min matched cosine over bootstraps.
    """
    rng = np.random.default_rng(seed)
    full = fit_fn(X, k, seed)
    scores = []
    n = X.shape[0]
    for b in range(n_boot):
        idx = rng.choice(n, size=int(frac * n), replace=False)
        Xb = X[idx]
        prof = fit_fn(Xb, k, seed + 1 + b)
        _, s = hungarian_match(prof, full)
        scores.append(s)
    return {"stability_mean": round(float(np.mean(scores)), 3), "stability_min": round(float(np.min(scores)), 3), "n_boot": n_boot}


def holdout_r2(X: np.ndarray, Y: np.ndarray, folds: int = 5, alphas=(0.1, 1, 10, 100, 1000), seed: int = 0) -> np.ndarray:
    """Per-target out-of-fold R^2 of RidgeCV from X to Y."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold

    pred = np.zeros_like(Y, dtype=np.float64)
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        m = RidgeCV(alphas=alphas).fit(X[tr], Y[tr])
        pred[te] = m.predict(X[te])
    ss_res = ((Y - pred) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0)) ** 2).sum(0) + 1e-12
    return 1 - ss_res / ss_tot


def row_normalize(W: np.ndarray) -> np.ndarray:
    W = np.clip(W, 0, None)
    return W / (W.sum(1, keepdims=True) + 1e-12)


def top_exemplars(W: np.ndarray, cids: list[int], n: int = 20) -> list[list[int]]:
    """Per archetype, the characters with the highest membership weight."""
    out = []
    for k in range(W.shape[1]):
        order = np.argsort(-W[:, k])[:n]
        out.append([cids[i] for i in order])
    return out


def nearest(W: np.ndarray, cids: list[int], n: int = 8) -> dict[int, list[int]]:
    """Nearest characters in membership space (cosine), excluding self."""
    Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
    out = {}
    step = 2000
    for s in range(0, len(cids), step):
        S = Wn[s : s + step] @ Wn.T
        for i in range(S.shape[0]):
            S[i, s + i] = -1
            idx = np.argpartition(-S[i], n)[:n]
            idx = idx[np.argsort(-S[i, idx])]
            out[cids[s + i]] = [cids[j] for j in idx]
    return out


FAMOUS = [
    "Taiga Aisaka", "Yuno Gasai", "Rei Ayanami", "Yuki Nagato", "Asuna Yuuki", "Kurisu Makise", "Mikasa Ackerman",
    "Hinata Hyuuga", "Shinobu Oshino", "Holo", "Monkey D. Luffy", "Lelouch Lamperouge", "Light Yagami", "Levi",
    "Saber", "Rin Tohsaka", "Kaguya Shinomiya", "Chika Fujiwara", "Zero Two", "Violet Evergarden", "Mai Sakurajima",
    "Megumin", "Aqua", "Hitagi Senjougahara", "Nico Robin", "Kyouko Sakura", "Homura Akemi", "Satoru Gojou",
    "Shouto Todoroki", "Katsuki Bakugou", "Nagisa Furukawa", "Kotomi Ichinose", "Misaka Mikoto", "Erza Scarlet",
]


def famous_ids(cids: list[int]) -> dict[str, int]:
    nm = names(cids)
    inv: dict[str, int] = {}
    for cid, n in nm.items():
        inv.setdefault(n, cid)
    return {n: inv[n] for n in FAMOUS if n in inv}


# ----------------------------------------------------------------------------- experiments DB (what the UI reads)


def ensure_exp_db() -> sqlite3.Connection:
    EXP_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(EXP_DB)
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS experiment(
            name TEXT PRIMARY KEY, kind TEXT NOT NULL, params_json TEXT NOT NULL,
            meta_json TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS result(
            experiment TEXT NOT NULL, character_id INTEGER NOT NULL, payload_json TEXT NOT NULL,
            PRIMARY KEY(experiment, character_id));
        CREATE INDEX IF NOT EXISTS idx_result_cid ON result(character_id);
        """
    )
    return con


def write_experiment(name: str, kind: str, params: dict, meta: dict, rows: dict[int, dict]) -> None:
    """Upsert one experiment and all of its per-character payloads (replacing previous rows)."""
    con = ensure_exp_db()
    with con:
        con.execute("DELETE FROM result WHERE experiment=?", (name,))
        con.execute(
            "INSERT OR REPLACE INTO experiment(name, kind, params_json, meta_json, updated_at) VALUES (?,?,?,?,?)",
            (name, kind, json.dumps(params), json.dumps(meta), time.strftime("%Y-%m-%dT%H:%M:%S")),
        )
        con.executemany(
            "INSERT INTO result(experiment, character_id, payload_json) VALUES (?,?,?)",
            ((name, cid, json.dumps(p)) for cid, p in rows.items()),
        )
    con.close()
    log("wrote experiment %s: %d characters", name, len(rows))


def archetype_meta(W: np.ndarray, cids: list[int], top_units: list[list[tuple[str, float]]], metrics: dict,
                   inputs: dict, labels: list[str] | None = None, flag_flat_vertices: bool = True) -> dict:
    ex = top_exemplars(W, cids)
    arche = []
    for k in range(W.shape[1]):
        arche.append({
            "idx": k,
            "label": labels[k] if labels else f"A{k}",
            "keywords": [t for t, _ in top_units[k][:8]],
            "top_units": [[t, round(float(w), 4)] for t, w in top_units[k][:25]],
            "exemplars": ex[k],
            "mass": round(float(W[:, k].mean()), 4),
        })
    if flag_flat_vertices:
        flag_flat(arche)
    return {"archetypes": arche, "metrics": metrics, "inputs": inputs}


def flag_flat(arche: list[dict], ratio: float = 0.55) -> None:
    """Mark the 'flat profile' vertex: a corner whose strongest coordinate is far below the other vertices'.

    Convex factorisations always need a corner for characters whose profile has no distinct peak (bios that say
    nothing temperament-like); that vertex gets named by whichever weak generic words sit there. Flagging it by
    magnitude (peak < ratio x median peak) lets the UI say "flat" instead of showing a fake trait.
    """
    peaks = [max([w for _, w in a["top_units"] if w > 0], default=0.0) for a in arche]
    med = float(np.median(peaks)) if peaks else 0.0
    for a, pk in zip(arche, peaks):
        a["peak"] = round(float(pk), 3)
        a["flat"] = bool(med > 0 and pk < ratio * med)
        if a["flat"] and not a["label"].endswith("(flat)"):
            a["label"] = f"{a['label']} (flat)"


def payloads(W: np.ndarray, cids: list[int], contrib_fn=None, residual: np.ndarray | None = None) -> dict[int, dict]:
    """Per-character payload: weights, nearest characters, optional top contributing units and residual."""
    near = nearest(W, cids)
    out = {}
    for i, cid in enumerate(cids):
        p = {"w": [round(float(x), 4) for x in W[i]], "nearest": near[cid]}
        if contrib_fn is not None:
            p["top_units"] = contrib_fn(i)
        if residual is not None:
            p["residual"] = round(float(residual[i]), 4)
        out[cid] = p
    return out


def _chunks(seq, n: int = 900):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


# ----------------------------------------------------------------------------- release dating and show context (influence layer)


def release_year(cids: list[int]) -> dict[int, int | None]:
    """Year the character first existed: min over its anime of release_year.parquet (80_dates.py: earliest of the anime's
    own year, its source manga/novel's start year and earlier related anime). Falls back to the anime year when the
    parquet is absent."""
    import polars as pl

    p = OUT / "release_year.parquet"
    rel: dict[int, int] = {}
    if p.exists():
        rel = {a: y for a, y in pl.read_parquet(p).select("anime_id", "release_year").iter_rows() if y is not None}
    out: dict[int, int | None] = {}
    for chunk in _chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT ca.character_id, ca.anime_id, a.year FROM character_anime ca JOIN anime a USING(anime_id) WHERE ca.character_id IN ({q})", tuple(chunk)):
            y = rel.get(r["anime_id"], r["year"])
            if y is None:
                continue
            cur = out.get(r["character_id"])
            out[r["character_id"]] = y if cur is None else min(cur, y)
    return {c: out.get(c) for c in cids}


def main_anime(cids: list[int]) -> dict[int, int | None]:
    """The character's most popular anime (anime_id), the show used for cast and context."""
    best: dict[int, tuple[int, int]] = {}
    for chunk in _chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT ca.character_id, ca.anime_id, COALESCE(a.popularity,0) pop FROM character_anime ca JOIN anime a USING(anime_id) WHERE ca.character_id IN ({q})", tuple(chunk)):
            cur = best.get(r["character_id"])
            if cur is None or r["pop"] > cur[0]:
                best[r["character_id"]] = (r["pop"], r["anime_id"])
    return {c: (best[c][1] if c in best else None) for c in cids}


def anime_context() -> dict[int, dict]:
    """anime_id -> offline-DB record (studios, season, tags, type, episodes, score, status) matched by anilist/mal id.
    Reads data/raw/offline_db/anime-offline-database-minified.json once; {} when absent. Popularity is not in it."""
    p = config.RAW_DIR / "offline_db" / "anime-offline-database-minified.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())["data"]
    by_al: dict[int, dict] = {}
    by_mal: dict[int, dict] = {}
    for a in data:
        for s in a.get("sources", []):
            if "anilist.co/anime/" in s:
                by_al[int(s.rsplit("/", 1)[1])] = a
            elif "myanimelist.net/anime/" in s:
                by_mal[int(s.rsplit("/", 1)[1])] = a
    out: dict[int, dict] = {}
    for r in db.all_rows("SELECT anime_id, anilist_id, mal_id FROM anime"):
        a = by_al.get(r["anilist_id"]) if r["anilist_id"] else None
        if a is None and r["mal_id"]:
            a = by_mal.get(r["mal_id"])
        if a is None:
            continue
        sc = a.get("score") or {}
        out[r["anime_id"]] = {
            "studios": a.get("studios", []), "producers": a.get("producers", []), "tags": a.get("tags", []),
            "type": a.get("type"), "episodes": a.get("episodes"), "status": a.get("status"),
            "season": (a.get("animeSeason") or {}).get("season"), "season_year": (a.get("animeSeason") or {}).get("year"),
            "score": sc.get("arithmeticMean"), "duration_s": (a.get("duration") or {}).get("value"),
            "n_related": len(a.get("relatedAnime", [])),
        }
    return out


NAME_STOP = {"The", "This", "That", "After", "When", "While", "Before", "Later", "Meanwhile", "However", "With", "During", "Then", "Once", "Despite",
             "Although", "Because", "Since", "Where", "There", "Here", "They", "She", "He", "It", "His", "Her", "Their", "One", "Two", "New", "Old", "Man", "Boy", "Girl",
             "King", "Queen", "Princess", "Prince", "Lord", "Master", "Doctor", "Captain", "Team", "Class", "Day", "Night", "Episode", "Season", "Part", "Light"}


def name_tokens(name: str) -> set[str]:
    """Capitalised name parts (>= 3 letters, not a stop word) of a canonical name, the same rule 13_evidence_episodes uses to attribute sentences."""
    out = set()
    for tok in re.split(r"[\s\-]+", (name or "").strip()):
        tok = tok.strip(".,'\"")
        if len(tok) >= 3 and tok[0].isupper() and tok not in NAME_STOP:
            out.add(tok)
    return out


def name_token_index(cids: list[int]) -> tuple[dict[str, set[int]], dict[int, set[int]]]:
    """(name token -> characters carrying it, character -> anime ids) for the cue attribution in 11_evidence_fuse.py."""
    index: dict[str, set[int]] = {}
    for cid, nm in names(cids).items():
        for tok in name_tokens(nm):
            index.setdefault(tok, set()).add(cid)
    anime_of: dict[int, set[int]] = {}
    for chunk in _chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT character_id, anime_id FROM character_anime WHERE character_id IN ({q})", tuple(chunk)):
            anime_of.setdefault(r["character_id"], set()).add(r["anime_id"])
    return index, anime_of


def genders(cids: list[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    for chunk in _chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT character_id, gender FROM character WHERE character_id IN ({q})", tuple(chunk)):
            out[r["character_id"]] = r["gender"] or ""
    return out


# ---- curated cue words (2026-11-11): one matcher for the text pass, the episode pass and the fuser
CUE_PREFIX = re.compile(r"^(air|dim|slow|absent|scatter|simple|self|soft|dirty|hot|cold|hard|kind|good|warm|big|cool|level|light|quick|sharp|thick|short|high|strong|over|easy|happy|free|open|well|ill|straight|sweet|bad|laid|stuck|wise|head|half|under|out|up|down|anti|super|hyper|ultra|ever|day|night|book|home|house|work|war|battle|blood|fun|lady|love|sex|mean|tight|small|fair|foul|cross|two|one)(?=\w{3,}$)")


def cue_regex(words, flags=re.I):
    """Alternation over curated cue words, longest first. A compound the lexicon writes solid also matches with a hyphen
    ("air-headed" for "airheaded", "hot-headed", "easy-going"); a multi-word cue matches across a hyphen or any whitespace
    ("soft spoken" for "soft-spoken"). Spaces are never inserted into solid compounds ("in different" is not "indifferent")."""
    alts = []
    for w in sorted(set(words), key=len, reverse=True):
        parts = [re.escape(p) for p in re.split(r"[\s-]+", w) if p]
        if len(parts) > 1:
            alts.append(r"[\s-]+".join(parts))
        else:
            m = CUE_PREFIX.match(w)
            alts.append((re.escape(w[: m.end()]) + "-?" + re.escape(w[m.end():])) if m else re.escape(w))
    return re.compile(r"(?<!\w)(" + "|".join(alts) + r")(?!\w)", flags)
