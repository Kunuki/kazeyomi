"""Per-character review of the current results -> experiment "review" (kind review), shown in the UI's Review tab.

For every character with a text result in the primary experiment the script composes a short discussion *from the stored
outputs* (no LLM, no per-character hand text): the result itself (dominant type, its share of the activation, how much
fires at all), the bio words and the bio clause/sentence behind it, the core-only (genre words removed) reading, what each
image part (face, eyes, mouth, hair, body) and the merged parts predict and whether they agree, how far the joint space
moves the vector, and the post-hoc dere-label check. A deterministic verdict and flags make the list filterable:
  dominant  one type holds >= --dominant-share of the activation
  two-way   the top two types together hold >= --pair-share
  broad     the activation spreads over three or more types (personalities are mixtures; this is a shape, not a grade)
  flat      total activation below --flat-rel x corpus median: no trait indicator fires (expected to be rare)
  weak      fewer than 4 bio sentences
Primary experiments may use simplex weights (aa) or non-negative codes (aa_nn: extra.activation_rel present).
Hand-written reviewer notes for the famous acceptance-test characters come from review_notes.json and are marked as such.
Expected-vs-found checks (is there a bakadere/kuudere/... axis?) use post-hoc word lists and go to the summary only.

usage: uv run python pipeline/50_review.py --exp aa_nn_traits_adj_sel_c_k10 [--alt aa_nn_traits_adj_core_c_k10]
         [--image <exp>__wd_eva02_mps] [--parts <exp>__parts] [--joint joint_...] [--clear-share 0.5] [--flat-rel 0.25]
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TEMPLATE = "a character who is {}"
NEGATION = re.compile(r"\b(not|never|no longer|n't|despite|although|though|rather than|unlike|but|however)\b", re.I)
NOTES = Path(__file__).resolve().parent / "review_notes.json"
PARTS = ["face", "eyes", "mouth", "hair", "body", "merged"]
# post-hoc only: fandom dere concepts as word lists, used to ask "does the fitted space have an axis for this?"
DERE_CHECKS = {
    "bakadere (stupid/clueless)": ["stupid", "dumb", "clueless", "foolish", "idiotic", "dense", "silly", "ignorant", "incompetent"],
    "kuudere (cold/calm)": ["cold", "calm", "aloof", "stoic", "emotionless", "indifferent", "apathetic", "detached", "unemotional"],
    "dandere (shy/quiet)": ["shy", "quiet", "timid", "silent", "withdrawn", "introverted", "reserved", "bashful"],
    "deredere (sweet/loving)": ["loving", "affectionate", "sweet", "cheerful", "kind", "caring", "warm", "friendly"],
    "yandere (obsessive)": ["obsessive", "possessive", "jealous", "murderous", "clingy", "insane", "crazy", "unstable"],
    "tsundere: harsh side": ["harsh", "hostile", "irritable", "aggressive", "rude", "violent", "snappy", "angry"],
    "himedere/kamidere (haughty)": ["arrogant", "haughty", "proud", "prideful", "demanding", "spoiled", "selfish", "superior"],
    "sadodere (teasing/cruel)": ["sadistic", "cruel", "teasing", "mischievous", "manipulative", "smug"],
    "genki (energetic)": ["energetic", "hyperactive", "lively", "upbeat", "enthusiastic", "loud", "playful", "outgoing"],
}


def load_exp(con: sqlite3.Connection, name: str | None) -> tuple[dict, dict[int, dict]] | None:
    if not name:
        return None
    r = con.execute("SELECT meta_json FROM experiment WHERE name=?", (name,)).fetchone()
    if r is None:
        C.log("experiment %s not found (skipped)", name)
        return None
    rows = {cid: json.loads(p) for cid, p in con.execute("SELECT character_id, payload_json FROM result WHERE experiment=?", (name,))}
    return json.loads(r[0]), rows


def short(a: dict) -> str:
    if a.get("flat"):
        return "flat (no temperament words)"
    return "/".join(a.get("keywords", [])[:2]) or a.get("label", f"A{a.get('idx')}")


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def shares(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return w / s if s > 1e-9 else np.zeros_like(w)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="aa_nn_traits_adj_sel_c_k10")
    ap.add_argument("--alt", default=None, help="core-only (genre words removed) fit for comparison")
    ap.add_argument("--alts", default="", help="comma-separated other text spaces whose top types are listed per character")
    ap.add_argument("--image", default=None, help="whole-image probe (<exp>__wd_eva02_mps); default derived from --exp")
    ap.add_argument("--parts", default=None, help="part-wise probe (<exp>__parts); default derived from --exp")
    ap.add_argument("--joint", default=None)
    ap.add_argument("--name", default="review")
    ap.add_argument("--dominant-share", type=float, default=0.5)
    ap.add_argument("--pair-share", type=float, default=0.7)
    ap.add_argument("--flat-rel", type=float, default=0.25)
    ap.add_argument("--traits", default="adj_sel", help="descriptor set used for the expected-vs-found checks")
    a = ap.parse_args()
    con = sqlite3.connect(f"file:{C.EXP_DB}?mode=ro", uri=True)
    prim = load_exp(con, a.exp)
    if prim is None:
        raise SystemExit(f"primary experiment {a.exp} missing")
    meta, rows = prim
    alt = load_exp(con, a.alt)
    alts = {n: load_exp(con, n) for n in a.alts.split(",") if n.strip()}
    alts = {n: v for n, v in alts.items() if v is not None}
    img = load_exp(con, a.image or f"{a.exp}__wd_eva02_mps")
    parts = load_exp(con, a.parts or f"{a.exp}__parts")
    joint = load_exp(con, a.joint)
    design = load_exp(con, "design_parts")
    con.close()
    arche = meta["archetypes"]
    k = len(arche)
    for ar in arche:
        ar["short"] = short(ar)
    flat_idx = [ar["idx"] for ar in arche if ar.get("flat")]
    nonflat = [j for j in range(k) if j not in flat_idx]

    cids = [c for c in C.load_json("char_ids") if c in rows]
    pos = {c: i for i, c in enumerate(cids)}
    W = np.array([rows[c]["w"] for c in cids], dtype=np.float64)
    act_rel = np.array([rows[c].get("extra", {}).get("activation_rel", np.nan) for c in cids], dtype=np.float64)
    has_act = np.isfinite(act_rel).all()
    resid = np.array([rows[c].get("residual", np.nan) for c in cids], dtype=np.float64)
    resid_p90 = float(np.nanpercentile(resid, 90)) if np.isfinite(resid).any() else np.inf
    nm = C.names(cids)
    struct = C.load_json("char_structured")
    all_ids = C.load_json("char_ids")
    spos = {c: i for i, c in enumerate(all_ids)}
    height = {c: struct["height_cm"][spos[c]] for c in cids}
    labels = C.dere_labels(cids)  # post hoc only
    age_data = C.load_json("char_age") if (C.OUT / "char_age.json").exists() else None
    facet_H = facet_L = None
    layer_HL: dict = {}
    if (C.OUT / "facet_evidence.npy").exists():  # fused evidence (preferred): 0 = no evidence, ±1 = strong
        facet_F = C.load_array("facet_evidence")
        facet_H, facet_L = C.load_array("facet_evidence_high"), C.load_array("facet_evidence_low")
        for lay in ("surface", "inner"):
            if (C.OUT / f"facet_evidence_{lay}_high.npy").exists():
                layer_HL[lay] = (C.load_array(f"facet_evidence_{lay}_high"), C.load_array(f"facet_evidence_{lay}_low"))
        facet_names = C.load_json("facet_evidence_meta")["facets"]
        facet_basis = "evidence"
    elif (C.OUT / "facet_scores.npy").exists():
        facet_F = C.load_array("facet_scores")
        facet_names = C.load_json("facet_names")
        facet_basis = "similarity"
    else:
        facet_F, facet_names, facet_basis = None, [], None
    lex_live = Path(__file__).resolve().parent / "lexicon_curated.json"  # the current curated definitions (lexicon_curated_used.json is the copy 09 made at its last run)
    dere_defs = json.loads(lex_live.read_text()).get("dere_types", {}) if lex_live.exists() else (C.load_json("lexicon_curated_used").get("dere_types", {}) if (C.OUT / "lexicon_curated_used.json").exists() else {})
    dere_defs = {k: v for k, v in dere_defs.items() if not k.startswith("_")}
    fpos = {f: i for i, f in enumerate(facet_names)}

    def dere_scores(i_all: int) -> dict:
        """Dere-type scores from the pole evidences: 'warmth+' = evidence for the warm pole, 'warmth-' = evidence for the
        cold pole, both may be high at once (tsundere's tension). Group = mean of its terms; groups combine by geometric
        mean, so every group must be evidenced. Falls back to the signed collapsed value when only similarity scores exist."""
        if facet_F is None:
            return {}
        out = {}
        for name, d in dere_defs.items():
            gs = []
            aggs = d.get("aggs") or ["mean"] * len(d["groups"])  # per group: "mean" = how many of these hold, "max" = any of these
            for gi, grp in enumerate(d["groups"]):
                vals = []
                for t in grp:
                    lay = None
                    neg = t.startswith("!")  # exclusion term: 1 when the pole is absent (<= 0.5), 0 when strongly present (>= 0.9)
                    t = t[1:] if neg else t
                    if ":" in t:
                        lay, t = t.split(":", 1)
                    f = t[:-1]
                    if f not in fpos:
                        continue
                    if facet_H is not None:
                        Hm_, Lm_ = layer_HL.get(lay, (facet_H, facet_L)) if lay else (facet_H, facet_L)
                        v = float(Hm_[i_all, fpos[f]] if t.endswith("+") else Lm_[i_all, fpos[f]])
                        if lay and v == 0.0:  # layer not evidenced: fall back to any-layer evidence at half weight
                            v = 0.5 * float(facet_H[i_all, fpos[f]] if t.endswith("+") else facet_L[i_all, fpos[f]])
                        if neg:
                            v = 1.0 - min(1.0, max(0.0, (v - 0.5) / 0.4))
                        vals.append(v)
                    else:
                        v = float(facet_F[i_all, fpos[f]])
                        vals.append(max(0.0, v if t.endswith("+") else -v))
                agg = aggs[gi] if gi < len(aggs) else "mean"
                gs.append((float(np.max(vals)) if agg == "max" else float(np.min(vals)) if agg == "min" else float(np.mean(vals))) if vals else 0.0)
            out[name] = round(float(np.prod(gs) ** (1 / len(gs))) if gs else 0.0, 3)
        return out
    fam = C.famous_ids(cids)
    fam_by_cid = {v: n for n, v in fam.items()}
    notes = json.loads(NOTES.read_text()) if NOTES.exists() else {}
    reviewer_summary = notes.pop("_summary", None)

    # evidence: the bio clause (06) or sentence closest to each archetype's descriptor centroid
    C.log("embedding archetype descriptors")
    model = C.embedder()
    cents = []
    for ar in arche:
        words = [t for t, w in ar.get("top_units", []) if w > 0 and not t.startswith("¬")][:8] or ar.get("keywords", [])[:8]
        E = C.encode(model, [TEMPLATE.format(w) for w in words], 64)
        c = E.mean(0)
        cents.append(c / (np.linalg.norm(c) + 1e-9))
    Cm = np.stack(cents).astype(np.float32)
    if (C.OUT / "clauses.parquet").exists():
        units = pl.read_parquet(C.OUT / "clauses.parquet")
        S = np.load(C.OUT / "clause_emb.npy", mmap_mode="r")
        unit_kind = "clause"
    else:
        units = pl.read_parquet(C.OUT / "sentences.parquet").with_columns(pl.lit(False).alias("negated"))
        S = np.load(C.OUT / "sent_emb.npy", mmap_mode="r")
        unit_kind = "sentence"
    sims = np.zeros((units.height, k), dtype=np.float32)
    for s in range(0, units.height, 20000):
        sims[s : s + 20000] = np.asarray(S[s : s + 20000], dtype=np.float32) @ Cm.T
    owner = units["character_id"].to_numpy()
    src = units["source"].to_list()
    texts = units["text"].to_list()
    negated = units["negated"].to_numpy()
    best_row: dict[int, np.ndarray] = {}
    n_sent: dict[int, dict[str, int]] = {}
    sent_meta = pl.read_parquet(C.OUT / "sentences.parquet").group_by(["character_id", "source"]).len()
    for cid, s_, n_ in sent_meta.iter_rows():
        n_sent.setdefault(cid, {})[s_] = n_
    order = np.argsort(owner, kind="stable")
    bounds = np.flatnonzero(np.diff(owner[order])) + 1
    for grp in np.split(order, bounds):
        cid = int(owner[grp[0]])
        if cid in pos:
            sims_g = sims[grp].copy()
            sims_g[negated[grp]] -= 0.15  # prefer an affirmative clause as evidence; negated ones are shown with a caution
            best_row[cid] = grp[np.argmax(sims_g, axis=0)]
    C.log("evidence %ss for %d characters", unit_kind, len(best_row))

    gaps = np.array([p["extra"]["gap_text_official"] for p in (img[1].values() if img else []) if "gap_text_official" in p.get("extra", {})])
    gap_med = float(np.median(gaps)) if len(gaps) else None

    def top_nonflat(w: list[float] | np.ndarray, base: np.ndarray | None = None) -> list[int]:
        """Types ranked by how far the prediction exceeds the corpus-mean prediction (ridge argmax alone just returns the
        most common type for almost everyone)."""
        w = np.asarray(w, dtype=float)
        if base is not None:
            w = w - base
        return [int(j) for j in np.argsort(-w) if int(j) in nonflat]

    gender_f = {c: struct["gender_female"][spos[c]] for c in cids}  # 1.0 female, 0.0 male, None unknown

    def mean_pred(exp, key: str) -> dict:
        """Mean prediction per gender group (female / male / all): gender dominates every image prediction, so a part's
        reading is what it raises above the average for a character of the same gender."""
        out: dict = {}
        if not exp:
            return out
        groups = {"f": [], "m": [], "all": []}
        for c, p in exp[1].items():
            if key not in p.get("extra", {}):
                continue
            v = np.asarray(p["extra"][key], dtype=float)
            groups["all"].append(v)
            g = gender_f.get(c)
            if g == 1.0:
                groups["f"].append(v)
            elif g == 0.0:
                groups["m"].append(v)
        return {k: np.mean(v, axis=0) for k, v in groups.items() if v}

    def base_for(bases: dict, cid: int) -> np.ndarray | None:
        g = gender_f.get(cid)
        key = "f" if g == 1.0 else "m" if g == 0.0 else "all"
        return bases.get(key, bases.get("all"))

    part_base = {part: mean_pred(parts, f"w_{part}") for part in PARTS} if parts else {}
    img_base = mean_pred(img, "w_official")

    # dere percentiles: raw scores favour types built on well-covered facets (dominance, competitiveness); the rank of a
    # character's score among all characters is comparable across types
    dere_raw = {cid: dere_scores(spos[cid]) for cid in cids} if dere_defs and facet_F is not None else {}
    dere_pct: dict[int, dict] = {}
    if dere_raw:
        names_d = list(next(iter(dere_raw.values())).keys())
        for name_ in names_d:
            vals = np.array([dere_raw[c][name_] for c in cids])
            nz = vals > 0
            # percentile among the characters that have any evidence for the type (most have none, so a corpus-wide
            # percentile would put every evidenced character above p90)
            ranks = np.zeros(len(cids))
            if nz.sum() > 1:
                sub = np.argsort(np.argsort(vals[nz]))
                ranks[nz] = sub / (nz.sum() - 1)
            for j, c in enumerate(cids):
                dere_pct.setdefault(c, {})[name_] = round(float(ranks[j]), 3) if nz[j] else 0.0
    out: dict[int, dict] = {}
    counts: dict[str, int] = {}
    for i, cid in enumerate(cids):
        w = W[i]
        sh = shares(w)
        order_k = [int(j) for j in np.argsort(-sh)]
        j1, j2, j3 = order_k[:3]
        ns = n_sent.get(cid, {})
        n_total = sum(ns.values())
        flags: list[str] = []
        disc: list[dict] = []
        words = ", ".join(t for t, _ in rows[cid].get("top_units", [])[:5])
        arel = float(act_rel[i]) if has_act else None

        # ---- verdict + result block
        if has_act and arel < a.flat_rel:
            verdict = "flat"
        elif (not has_act) and j1 in flat_idx and sh[j1] >= 0.25:
            verdict = "flat"
        elif sh[j1] >= a.dominant_share:
            verdict = "dominant"
        elif sh[j1] + sh[j2] >= a.pair_share:
            verdict = "two-way"
        else:
            verdict = "broad"
        if n_total < 4:
            flags.append("sparse")
            if verdict != "flat":
                verdict = "weak"
        flags.append(verdict)
        result = {"type": j1, "short": arche[j1]["short"], "share": round(float(sh[j1]), 4), "second": j2, "second_short": arche[j2]["short"],
                  "second_share": round(float(sh[j2]), 4), "activation_rel": None if arel is None else round(arel, 3), "verdict": verdict}

        # ---- text paragraph
        parts_t = []
        if verdict == "flat":
            parts_t.append(f"Hardly any trait indicator fires: total activation is {arel:.2f}× the corpus median." if arel is not None
                           else f"{pct(sh[j1])} of the weight sits in the flat corner: the bio rarely uses temperament words.")
            parts_t.append(f"The faint signal that exists points to {arche[j1 if arel is not None else j2]['short']}.")
        else:
            lead = {"dominant": "Dominated by", "two-way": "A two-way mixture led by", "broad": "A broad mixture led by", "weak": "Led by"}.get(verdict, "Led by")
            parts_t.append(f"{lead} {arche[j1]['short']} ({pct(sh[j1])} of the activation), then {arche[j2]['short']} ({pct(sh[j2])}) and {arche[j3]['short']} ({pct(sh[j3])}).")
            if arel is not None:
                parts_t.append(f"Total activation {arel:.2f}× the corpus median ({'strong' if arel >= 1.5 else 'typical' if arel >= 0.6 else 'faint'} signal).")
            if words:
                parts_t.append(f"Driving words in the bio: {words}.")
        if n_total < 4:
            parts_t.append(f"Only {n_total} bio sentence{'s' if n_total != 1 else ''}: treat the placement as weak.")
        elif n_total:
            parts_t.append(f"Based on {n_total} bio sentences ({', '.join(f'{v} {s}' for s, v in sorted(ns.items()))}).")
        facts = []
        if height.get(cid):
            facts.append(f"height {height[cid]:.0f} cm")
        age_block = None
        if age_data:
            ia = spos[cid]
            ag, st, yr, rk = age_data["age"][ia], age_data["stage"][ia], age_data["year"][ia], age_data["cast_age_rank"][ia]
            roles = {k[5:]: int(age_data[k][ia]) for k in age_data if k.startswith("role_") and age_data[k][ia]}
            stage_names = {0: "kindergarten", 1: "elementary school", 2: "middle school", 3: "high school", 4: "university", 5: "adult"}
            bits = []
            if ag is not None:
                bits.append(f"age {ag:.0f}")
            if st is not None:
                bits.append(stage_names.get(int(st), "") + (f", year {int(yr)}" if yr is not None else ""))
            if rk is not None:
                bits.append(f"older than {pct(rk)} of the cast with known ages")
            if roles:
                bits.append("role words: " + ", ".join(f"{k.replace('_', ' ')}" for k in roles))
            if bits:
                facts.append("; ".join(bits))
            age_block = {"age": ag, "stage": None if st is None else stage_names.get(int(st)), "year": yr, "cast_age_rank": rk, "roles": roles}
        if facts:
            parts_t.append("Structured facts (not traits): " + "; ".join(facts) + ".")
        if np.isfinite(resid[i]) and resid[i] >= resid_p90:
            parts_t.append("Reconstruction residual in the top 10% of the corpus: the types do not capture this profile well (possibly an unusual combination).")
            flags.append("novel")
        disc.append({"h": "Text", "t": " ".join(parts_t)})

        # ---- evidence
        quotes = []
        br = best_row.get(cid)
        if br is not None:
            for j in [j1, j2]:
                if j in flat_idx:
                    continue
                r = int(br[j])
                t = texts[r].strip()
                if len(t) > 220:
                    t = t[:217].rstrip() + "…"
                q = {"archetype": j, "short": arche[j]["short"], "source": src[r], "cos": round(float(sims[r, j]), 3), "text": t}
                if negated[r]:
                    q["caution"] = f"this {unit_kind} is negated; the polarity-aware scores credit its antonyms instead"
                elif NEGATION.search(t):
                    q["caution"] = "contains a contrast word; check the direction"
                quotes.append(q)
        if quotes:
            disc.append({"h": "Evidence", "t": f"Bio {unit_kind} closest to the dominant type" + (" (and the runner-up)" if len(quotes) > 1 else "") + ":", "quotes": quotes})

        # ---- core-only comparison
        extra: dict = {}
        if alt and cid in alt[1]:
            wa = np.asarray(alt[1][cid]["w"], dtype=float)
            sa = shares(wa)
            ja = int(np.argmax(sa))
            at = alt[0]["archetypes"][ja]
            ok = bool(set(arche[j1].get("keywords", [])[:8]) & set(at.get("keywords", [])[:8]))
            disc.append({"h": "Core-only space", "t": f"With the genre-bound words (battle, fantasy, ecchi, school, sports) removed the top type is {short(at)} ({pct(sa[ja])}): "
                                                   f"{'consistent with' if ok else 'a different reading from'} the full lexicon."})
            flags.append("core_agree" if ok else "core_differ")
            extra["w_alt"] = [round(float(x), 4) for x in sa]
            extra["alt_labels"] = [short(x) for x in alt[0]["archetypes"]]

        # ---- other text spaces (same character, different lexicon / unit): listed, not judged
        others = []
        for n_alt, (m_alt, r_alt) in alts.items():
            if cid in r_alt:
                wa = shares(np.asarray(r_alt[cid]["w"], dtype=float))
                oa = [int(j) for j in np.argsort(-wa)[:2]]
                others.append({"space": n_alt, "top": [[short(m_alt["archetypes"][j]), round(float(wa[j]), 3)] for j in oa]})
        if others:
            disc.append({"h": "Other text spaces", "t": "; ".join(f"{o['space'].replace('aa_nn_traits_adj_', '').replace('_c_k', ' k')}: {o['top'][0][0]} ({pct(o['top'][0][1])}), {o['top'][1][0]} ({pct(o['top'][1][1])})" for o in others) + "."})
            extra["others"] = others

        # ---- image parts
        part_block: dict = {}
        if parts and cid in parts[1]:
            ex = parts[1][cid].get("extra", {})
            agree_parts, lines = [], []
            for part in PARTS:
                if f"w_{part}" not in ex:
                    continue
                wp = np.asarray(ex[f"w_{part}"], dtype=float)
                pb = base_for(part_base.get(part, {}), cid)
                tp = top_nonflat(wp, pb)
                rank = (tp.index(j1) + 1) if (j1 in nonflat and j1 in tp[:3]) else None  # where the text's type ranks among the types this part raises
                agree = rank == 1
                lift = float(wp[tp[0]] - pb[tp[0]]) if pb is not None else None
                part_block[part] = {"top": tp[0], "short": arche[tp[0]]["short"], "agree": agree, "rank": rank, "lift": None if lift is None else round(lift, 4), "w": ex[f"w_{part}"]}
                if agree:
                    agree_parts.append(part)
                if part != "merged":
                    lines.append(f"{part} raises {arche[tp[0]]['short']}")
            if part_block:
                merged = part_block.get("merged")
                s = f"Official art split into parts ({ex.get('n_images', '?')} single-character images); each part's reading is the type it raises most above the average prediction for a character of the same gender. " + "; ".join(lines) + "."
                if merged:
                    s += f" All parts merged raise {merged['short']} most" + (f"; the text's type ranks {merged['rank']} there." if merged.get('rank') else "; the text's type is not in its top three.")
                s += f" Parts putting the text's type first: {', '.join(p for p in agree_parts if p != 'merged') or 'none'}."
                disc.append({"h": "Image parts", "t": s})
                flags.append("parts_agree" if (merged or {}).get("agree") else "parts_differ")
            if ex.get("gender_model"):
                extra["gender_model"] = ex["gender_model"]
        if design and cid in design[1]:  # own verified crops, shown whether or not a parts probe exists for this space
            dx = design[1][cid]["extra"]
            extra["design_crops"] = dx.get("crops", {})
            extra["design_types"] = dx.get("parts", {})
            extra["design_consistency"] = dx.get("consistency", {})
        if img and cid in img[1] and "w_official" in img[1][cid].get("extra", {}):
            ex = img[1][cid]["extra"]
            wo = np.asarray(ex["w_official"], dtype=float)
            oo = top_nonflat(wo, base_for(img_base, cid))
            agree = (j1 in nonflat) and (j1 in oo[:2])
            g = ex.get("gap_text_official")
            s = f"Whole official art ({ex.get('n_official', '?')} images) raises {arche[oo[0]]['short']} most above the same-gender average prediction, then {arche[oo[1]]['short']}"
            s += f"; text↔image gap {g:.2f} vs corpus median {gap_med:.2f}." if (g is not None and gap_med is not None) else "."
            s += f" {'Agrees with' if agree else 'Does not confirm'} the text."
            disc.append({"h": "Whole image", "t": s})
            flags.append("image_agree" if agree else "image_differ")
            for key in ("w_official", "w_fan", "n_official", "n_fan", "gap_text_official"):
                if key in ex:
                    extra[key] = ex[key]
        if not part_block and not (img and cid in img[1] and "w_official" in img[1][cid].get("extra", {})):
            disc.append({"h": "Images", "t": "No image prediction yet for this character."})
            flags.append("no_image")

        # ---- joint space
        if joint and cid in joint[1]:
            jp = joint[1][cid]
            wj = np.asarray(jp["w"])
            wt = np.asarray(jp.get("extra", {}).get("w_text_only", jp["w"]))
            cos = float(wj @ wt / (np.linalg.norm(wj) * np.linalg.norm(wt) + 1e-9))
            jar = joint[0]["archetypes"]
            jj = int(np.argmax(wj))
            move = "hardly moves" if cos >= 0.95 else "moves moderately" if cos >= 0.85 else "moves substantially"
            disc.append({"h": "Joint space", "t": f"With the image block added the vector {move} from text-only (cos {cos:.2f}); top type there: {short(jar[jj])}."})

        # ---- post-hoc label check
        hits = [lw for lw, v in labels.items() if v[i]]
        auc = meta.get("metrics", {}).get("dere_auc", {})
        if hits:
            bits = []
            for lw in hits:
                if lw in auc:
                    b = auc[lw]["best_archetype"]
                    bits.append(f"{lw}: this space's best {lw} axis is {arche[b]['short']} (AUC {auc[lw]['auc']:.2f}); this character has {pct(sh[b])} there")
                else:
                    bits.append(lw)
                flags.append(f"label:{lw}")
            disc.append({"h": "Post-hoc check", "t": "Dere label present (Danbooru tag or bio word; validation only). " + "; ".join(bits) + "."})
        if cid in fam_by_cid:
            flags.append("famous")
        note = notes.get(fam_by_cid.get(cid, ""), None) or notes.get(nm.get(cid, ""), None)
        if note:
            flags.append("note")
        for f in flags:
            counts[f] = counts.get(f, 0) + 1
        out[cid] = {
            "w": [round(float(x), 4) for x in sh], "activation": rows[cid].get("extra", {}).get("activation"),
            "top": j1, "top_w": round(float(sh[j1]), 4), "verdict": verdict, "flags": flags,
            "result": result, "parts": part_block, "discussion": disc, "note": note,
            "age": age_block,
            "facets": None if facet_F is None else {f: round(float(facet_F[spos[cid], k]), 3) for k, f in enumerate(facet_names)},
            "facet_poles": None if facet_H is None else {f: [round(float(facet_H[spos[cid], k]), 3), round(float(facet_L[spos[cid], k]), 3)] for k, f in enumerate(facet_names)},
            "tension": None if facet_H is None else {f: round(float(min(facet_H[spos[cid], k], facet_L[spos[cid], k])), 3) for k, f in enumerate(facet_names) if min(facet_H[spos[cid], k], facet_L[spos[cid], k]) >= 0.3},
            "layers": {lay: {f: round(float(Hl[spos[cid], k] - Ll[spos[cid], k]), 3) for k, f in enumerate(facet_names)} for lay, (Hl, Ll) in layer_HL.items()} or None,
            "dere": dere_raw.get(cid, {}),
            "dere_pct": dere_pct.get(cid, {}),
            "top_units": rows[cid].get("top_units", [])[:8], "nearest": rows[cid].get("nearest", []),
            "extra": extra | {"n_sent": ns},
        }

    # ---- expected-vs-found checks on the fitted space (post hoc)
    Z = C.load_array(f"trait_scores_{a.traits}")
    tn = C.load_json(f"trait_names_{a.traits}")
    tpos = {w: j for j, w in enumerate(tn)}
    checks = []
    units0 = [t for t, _ in arche[0].get("top_units", [])[:3]] if arche else []
    facet_vertices = bool(units0) and all((t in fpos) or (t[:-1] in fpos and t[-1] in "+-") for t in units0)
    pole_vertices = bool(units0) and all(t[:-1] in fpos and t[-1] in "+-" for t in units0)
    if facet_vertices and dere_defs:
        # evidence space: does a dere type's facet signature concentrate on one vertex? (pole vertices carry warmth+ and warmth- separately)
        for name_, d in dere_defs.items():
            terms = [t.split(":", 1)[-1] for grp in d["groups"] for t in grp if t.split(":", 1)[-1][:-1] in fpos]
            load = np.zeros(k)
            for ar in arche:
                w = dict(ar.get("top_units", []))
                if pole_vertices:
                    load[ar["idx"]] = sum(w.get(t, 0.0) for t in terms)
                else:
                    load[ar["idx"]] = sum((w.get(t[:-1], 0.0) if t.endswith("+") else -w.get(t[:-1], 0.0)) for t in terms)
            j = int(np.argmax(load))
            pos_load = np.clip(load, 0, None)
            conc = float(pos_load[j] / (pos_load.sum() + 1e-9))
            found = bool(load[j] > 0 and conc >= 0.5)
            checks.append({"concept": name_, "found": found, "archetype": j, "short": arche[j]["short"], "concentration": round(conc, 2),
                           "why": f"signature {' '.join(terms)} loads {load[j]:+.2f} on {arche[j]['short']} ({pct(conc)} of the positive loading)"})
        DERE_CHECKS_USED = {}
    else:
        DERE_CHECKS_USED = DERE_CHECKS
    for concept, wl in DERE_CHECKS_USED.items():
        present = [w for w in wl if w in tpos]
        if not present:
            checks.append({"concept": concept, "found": False, "why": "none of the check words is in the lexicon"})
            continue
        # which archetype profile loads most on these words (profile = top_units weights)
        load = np.zeros(k)
        for ar in arche:
            d = dict(ar.get("top_units", []))
            load[ar["idx"]] = sum(d.get(w, 0.0) for w in present)
        j = int(np.argmax(load))
        conc = float(load[j] / (load.sum() + 1e-9))
        in_top = [w for w in present if w in dict(arche[j].get("top_units", []))]
        found = bool(load[j] > 0 and len(in_top) >= 2 and conc >= 0.5)
        checks.append({"concept": concept, "found": found, "archetype": j, "short": arche[j]["short"], "concentration": round(conc, 2),
                       "words_in_axis": in_top, "why": f"{len(in_top)} of {len(present)} check words sit in {arche[j]['short']} ({pct(conc)} of their loading)"})
    caveats = [
        f"Evidence is the bio {unit_kind} closest to the type; similarity reads the topic, so negated or contrasted {unit_kind}s are marked" + (" and the polarity-aware scores route them to antonyms." if unit_kind == "clause" else "."),
        "Flat means no trait indicator fires (total activation far below the corpus median), not a corner of the model.",
        "Image-part predictions are ridge probes with modest R²; agreement is a weak confirmation, disagreement is not a refutation.",
        "Dere labels and the expected-vs-found word lists are used after the fact only, never as inputs.",
    ]
    # image R² table for the summary page: pooled / beyond gender / within female / within male, per feature set
    image_r2 = {}
    for label, exp_ in (("parts", parts), ("whole", img)):
        if not exp_:
            continue
        for name, m in exp_[0].get("metrics", {}).items():
            if isinstance(m, dict) and "r2_mean" in m:
                image_r2[f"{label}:{name}"] = {k: m.get(k) for k in ("r2_mean", "r2_mean_beyond_gender", "r2_mean_female", "r2_mean_male", "n_characters")}
    exp_meta = {
        "image_r2": image_r2,
        "facet_names": facet_names, "facet_basis": facet_basis,
        "dere_types": dere_defs,
        "archetypes": arche,
        "metrics": {"n": len(out), "flags": counts, "gap_text_official_median": gap_med, "dominant_share": a.dominant_share, "pair_share": a.pair_share, "flat_rel": a.flat_rel,
                    **{kk: v for kk, v in meta.get("metrics", {}).items() if kk in ("stability_mean", "consistency_cos", "dere_auc", "activation_median", "share_flat_lt_quarter_median")}},
        "inputs": {"text": a.exp, "alt": a.alt if alt else None, "alts": list(alts), "image": (a.image or f"{a.exp}__wd_eva02_mps") if img else None,
                   "parts": (a.parts or f"{a.exp}__parts") if parts else None, "joint": a.joint if joint else None, "evidence_units": unit_kind},
        "caveats": caveats, "checks": checks,
        "famous": {n: c for n, c in fam.items()},
        "notes_source": str(NOTES.relative_to(C.config.PROJECT_ROOT)) if NOTES.exists() else None,
        "reviewer_summary": reviewer_summary,
        "verdicts": {"dominant": f"one type ≥ {pct(a.dominant_share)} of the activation", "two-way": f"top two types ≥ {pct(a.pair_share)} together",
                     "broad": "spread over three or more types (a shape, not a grade)",
                     "flat": f"activation < {a.flat_rel:g}× corpus median: nothing fires", "weak": "fewer than 4 bio sentences"},
    }
    C.write_experiment(a.name, "review", {"exp": a.exp, "alt": a.alt, "parts": a.parts, "joint": a.joint, "dominant_share": a.dominant_share, "pair_share": a.pair_share, "flat_rel": a.flat_rel}, exp_meta, out)
    C.log("mixture shapes: %s", {v: counts.get(v, 0) for v in ("dominant", "two-way", "broad", "flat", "weak")})
    for ch in checks:
        C.log("check %-32s %s  %s", ch["concept"], "FOUND " if ch["found"] else "absent", ch.get("why", ""))
    for n, c in fam.items():
        p = out[c]
        C.log("%-22s %-5s %-28s %s", n, p["verdict"], f"{p['result']['short']} {pct(p['result']['share'])}", (p["discussion"][0]["t"][:90]))


if __name__ == "__main__":
    main()
