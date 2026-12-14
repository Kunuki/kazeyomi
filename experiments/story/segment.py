"""Story pillar, step B2: cut a show's episode sequence into arcs, and score the cuts against arc headings.

Unit: one anime entry's episodes in order (story_episode from episodes.py). Reference arcs: the Wikipedia section headings kept
by the repair (label_kind 'arc', e.g. "Chimera Ant arc"); a reference boundary sits between two episodes whose arc label differs.

Segmenters here (no LLM):
  none      S1  no boundary inside an entry (season = arc)
  every12       a boundary every 12 episodes (a cour): the naive guess for long shows
  change    S2  penalised change-point detection. Each episode is a vector [summary embedding | names it mentions]; a segment costs
                its within-segment scatter, every extra segment costs `penalty`; the best partition is found exactly by dynamic
                programming. With a high enough penalty there is no boundary at all, which is the right answer for episodic
                shows; the lowest penalty at which a show stays in one piece is its "arc strength".
The penalty is the only tuned number: chosen on the training franchises, reported on validation and test franchises.

Scores: boundary precision / recall / F1 with a tolerance of one episode, Pk and WindowDiff (lower is better).

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/story/segment.py            # embeds summaries once, then scores
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import episodes as E  # noqa: E402
import meta_common as M  # noqa: E402

OUT = E.OUT
EMB = OUT / "episode_emb.npy"
EMB_INDEX = OUT / "episode_emb.parquet"
NAME_WEIGHT = 1.0
MIN_LEN = 2  # an arc has at least two episodes
_CAP = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,})\b")
COMMON = {"The", "But", "And", "While", "When", "After", "Later", "Meanwhile", "However", "Then", "With", "His", "Her", "Their", "They",
          "She", "This", "That", "There", "During", "Before", "Despite", "Although", "Japan", "Japanese", "Earth", "God", "King", "Queen",
          "Lord", "Lady", "Captain", "Mr", "Mrs", "Miss", "Dr", "Professor", "January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
          "Saturday", "Sunday", "Christmas", "English", "Part"}


# ----------------------------------------------------------------------------- metrics


def boundaries_from_labels(labels: list) -> list[int]:
    """Positions i (1..n-1) where episode i starts a new segment."""
    return [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]


def boundary_f1(ref: list[int], hyp: list[int], tol: int = 1) -> tuple[float, float, float]:
    """One-to-one matching of boundaries within `tol` episodes."""
    used: set[int] = set()
    tp = 0
    for h in sorted(hyp):
        cand = [r for r in ref if abs(r - h) <= tol and r not in used]
        if cand:
            used.add(min(cand, key=lambda r: abs(r - h)))
            tp += 1
    p = tp / len(hyp) if hyp else (1.0 if not ref else 0.0)
    r = tp / len(ref) if ref else (1.0 if not hyp else 0.0)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _seg_ids(n: int, bounds: list[int]) -> np.ndarray:
    ids = np.zeros(n, dtype=int)
    for b in bounds:
        ids[b:] += 1
    return ids


def pk(ref: list[int], hyp: list[int], n: int, k: int | None = None) -> float:
    r, h = _seg_ids(n, ref), _seg_ids(n, hyp)
    k = k or max(1, int(round(n / (len(ref) + 1) / 2)))
    if n <= k:
        return 0.0
    return float(np.mean([(r[i] == r[i + k]) != (h[i] == h[i + k]) for i in range(n - k)]))


def window_diff(ref: list[int], hyp: list[int], n: int, k: int | None = None) -> float:
    r, h = _seg_ids(n, ref), _seg_ids(n, hyp)
    k = k or max(1, int(round(n / (len(ref) + 1) / 2)))
    if n <= k:
        return 0.0
    return float(np.mean([(r[i + k] - r[i]) != (h[i + k] - h[i]) for i in range(n - k)]))


# ----------------------------------------------------------------------------- change points


def change_points(X: np.ndarray, penalty: float, min_len: int = MIN_LEN) -> list[int]:
    """Exact minimiser of sum over segments of (scatter around the segment mean) + penalty * (segments - 1)."""
    n = len(X)
    if n < 2 * min_len:
        return []
    c1 = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, 0)])
    c2 = np.concatenate([[0.0], np.cumsum((X * X).sum(1))])

    def cost(i: int, j: int) -> float:  # episodes i..j-1
        s = c1[j] - c1[i]
        return float(c2[j] - c2[i] - (s @ s) / (j - i))

    best = np.full(n + 1, np.inf)
    best[0] = -penalty
    prev = np.zeros(n + 1, dtype=int)
    for j in range(min_len, n + 1):
        for i in range(0, j - min_len + 1):
            if i and i < min_len:
                continue
            v = best[i] + cost(i, j) + penalty
            if v < best[j]:
                best[j], prev[j] = v, i
    out, j = [], n
    while j > 0:
        i = prev[j]
        if i > 0:
            out.append(i)
        j = i
    return sorted(out)


def names_in(text: str) -> list[str]:
    """Capitalised words that do not open a sentence: mostly character, place and faction names."""
    return [w for w in _CAP.findall(text or "") if w not in COMMON]


def features(texts: list[str], emb: np.ndarray, name_weight: float = NAME_WEIGHT) -> np.ndarray:
    """[unit embedding | unit name vector], names weighted by how unevenly they are spread over the show (a name in every
    episode says nothing about arcs)."""
    bags = [Counter(names_in(t)) for t in texts]
    df = Counter(w for b in bags for w in b)
    n = len(texts)
    vocab = [w for w, c in df.items() if 2 <= c <= 0.8 * n]
    if not vocab or name_weight == 0:
        return emb
    idx = {w: k for k, w in enumerate(vocab)}
    B = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, b in enumerate(bags):
        for w in b:
            if w in idx:
                B[i, idx[w]] = np.log(n / df[w])
    B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-9
    return np.hstack([emb, name_weight * B])


# ----------------------------------------------------------------------------- data


def load_shows() -> dict[int, pl.DataFrame]:
    conn = sqlite3.connect(f"file:{E.STORY_DB}?mode=ro", uri=True)
    df = pl.read_database("SELECT anime_id, number, title, synopsis, arc_label, label_kind FROM story_episode ORDER BY anime_id, number", conn,
                          schema_overrides={"synopsis": pl.Utf8, "arc_label": pl.Utf8, "label_kind": pl.Utf8, "title": pl.Utf8})
    return {int(k[0]): g for k, g in df.group_by("anime_id", maintain_order=True)}


def embed_all() -> None:
    """bge-base embeddings of every distinct episode text (title + summary), stored once."""
    shows = load_shows()
    texts = sorted({episode_text(t, s) for g in shows.values() for t, s in zip(g["title"], g["synopsis"]) if s})
    have = set(pl.read_parquet(EMB_INDEX)["text"].to_list()) if EMB_INDEX.exists() else set()
    if set(texts) <= have:
        return
    import os

    from kazeyomi import config
    from sentence_transformers import SentenceTransformer
    device = os.environ.get("STORY_DEVICE") or None  # set STORY_DEVICE=cpu while a picture job holds the GPU
    M.log("embedding %d episode texts with %s on %s", len(texts), config.EMBED_MODEL, device or "default device")
    model = SentenceTransformer(config.EMBED_MODEL, device=device)  # the same fixed model as pipeline/common.embedder()
    X = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    np.save(EMB, np.asarray(X, dtype=np.float16))
    pl.DataFrame({"text": texts}).write_parquet(EMB_INDEX)


def episode_text(title: str | None, synopsis: str | None) -> str:
    return f"{title}. {synopsis}" if title else (synopsis or "")


def reference_shows(shows: dict[int, pl.DataFrame], min_arcs: int = 2) -> dict[int, list[int]]:
    """Shows whose episodes all sit under arc headings, with their reference boundaries."""
    out = {}
    for aid, g in shows.items():
        kinds, labels = g["label_kind"].to_list(), g["arc_label"].to_list()
        if len(g) >= 8 and all(k == "arc" for k in kinds) and len(set(labels)) >= min_arcs and g["synopsis"].null_count() <= 0.2 * len(g):
            out[aid] = boundaries_from_labels(labels)
    return out


def score(ref: dict[int, list[int]], hyp: dict[int, list[int]], n: dict[int, int]) -> dict:
    rows = [(*boundary_f1(ref[a], hyp[a]), pk(ref[a], hyp[a], n[a]), window_diff(ref[a], hyp[a], n[a])) for a in ref]
    m = np.mean(rows, axis=0) if rows else np.full(5, np.nan)
    return {"shows": len(rows), "precision": float(m[0]), "recall": float(m[1]), "f1": float(m[2]), "pk": float(m[3]), "window_diff": float(m[4])}


def wikipedia_units(shows: dict[int, pl.DataFrame], split: dict[int, str]) -> dict:
    """key -> (texts, reference boundaries, boundaries between anime entries, split) for shows fully under Wikipedia arc headings."""
    units = {}
    for aid, bounds in reference_shows(shows).items():
        g = shows[aid]
        units[aid] = ([episode_text(t, s) for t, s in zip(g["title"], g["synopsis"])], bounds, [], split.get(aid, "train"))
    return units


def fandom_units(shows: dict[int, pl.DataFrame]) -> dict:
    """The same for the Fandom reference timelines (fandom_reference.py), which may chain several anime entries."""
    import fandom_reference as F
    if not F.REFERENCE.exists():
        return {}
    text = {(aid, n): episode_text(t, s) for aid, g in shows.items() for n, t, s in zip(g["number"], g["title"], g["synopsis"])}
    units = {}
    for (host,), g in pl.read_parquet(F.REFERENCE).sort("host", "position").group_by("host", maintain_order=True):
        texts = [text.get(k, "") for k in zip(g["anime_id"], g["number"])]
        if sum(not t for t in texts) > 0.2 * len(texts) or len(texts) < 8:
            continue
        units[host] = (texts, boundaries_from_labels(g["arc"].to_list()), boundaries_from_labels(g["anime_id"].to_list()), g["split"][0])
    return units


def evaluate(name: str, units: dict, index: dict, emb: np.ndarray, penalty: float | None = None) -> dict:
    feats, n, ref = {}, {}, {}
    for key, (texts, bounds, _, _) in units.items():
        Xe = np.stack([emb[index[t]] if t in index else np.zeros(emb.shape[1], np.float32) for t in texts])
        feats[key], n[key], ref[key] = features(texts, Xe), len(texts), bounds
    by_split: dict[str, list] = defaultdict(list)
    for key, u in units.items():
        by_split[u[3]].append(key)
    M.log("%s reference: %s", name, {k: len(v) for k, v in by_split.items()})
    grid = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    train = by_split["train"]
    cuts = {p: {a: change_points(feats[a], p) for a in units} for p in grid}
    tuned = {p: score({a: ref[a] for a in train}, cuts[p], n)["f1"] for p in grid}
    best = penalty or max(tuned, key=tuned.get)
    M.log("penalty on %d training units: %s -> %.2f", len(train), {k: round(v, 3) for k, v in tuned.items()}, best)
    report = {"penalty": best, "tuning_f1": tuned, "splits": {}}
    for sp, ids in by_split.items():
        r = {a: ref[a] for a in ids}
        mean_len = {a: max(2, round(n[a] / (len(ref[a]) + 1))) for a in ids}
        report["splits"][sp] = {
            "none": score(r, {a: [] for a in ids}, n),
            "season = arc": score(r, {a: units[a][2] for a in ids}, n),
            "every 12 episodes": score(r, {a: list(range(12, n[a], 12)) for a in ids}, n),
            "even cuts, true arc count (oracle)": score(r, {a: list(range(mean_len[a], n[a], mean_len[a])) for a in ids}, n),
            "change points": score(r, {a: cuts[best][a] for a in ids}, n),
        }
    print(f"\n== {name} (penalty {best})")
    for sp, res in report["splits"].items():
        print(f" {sp}")
        for seg, sc in res.items():
            print(f"  {seg:36s} units {sc['shows']:3d}  P {sc['precision']:.2f}  R {sc['recall']:.2f}  F1 {sc['f1']:.2f}  Pk {sc['pk']:.2f}  WD {sc['window_diff']:.2f}")
    return report


def main() -> None:
    embed_all()
    shows = load_shows()
    index = {t: i for i, t in enumerate(pl.read_parquet(EMB_INDEX)["text"].to_list())}
    emb = np.load(EMB).astype(np.float32)
    split = dict(pl.read_parquet(M.SPLIT).select("anime_id", "split").iter_rows())
    report = {"wikipedia headings": evaluate("Wikipedia headings", wikipedia_units(shows, split), index, emb)}
    fandom = fandom_units(shows)
    if fandom:
        report["fandom arcs"] = evaluate("Fandom arcs", fandom, index, emb)
    (OUT / "segment_eval.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
