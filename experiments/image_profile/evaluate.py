"""Read-out of the image -> profile heads on the test franchises only (never used for training or model choice).

Per pole: AUC (pronounced >= 0.7 vs absent = 0, where the test split has >= 20 pronounced characters) and Spearman; per dere
type the same (pronounced = score >= 0.5) and the top-1 / top-3 hit rate of the top type; loli / shota: AUC against the locked
call and against the reviewer's design labels. Full and text-only targets apart; official art vs screenshots; 1 / 4 / all
pictures per character; per picture vs per character. References: the training mean, the training mean per presentation
(female / male), the locked picture heads, and the shuffled-label run. Bootstrap 95% intervals over characters.

Writes data/experiments/image_profile/report.html (self-contained), summary.txt and metrics.json.

usage: uv run python experiments/image_profile/evaluate.py [--boot 1000]
"""
from __future__ import annotations

import argparse
import html
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import ip_common as K  # noqa: E402

SCRATCH = K.ROOT / "data" / "scratch" / "dere"
LOLI_POS = {"loli-like"}
LOLI_NEG = {"not loli-like", "elderly design"}


def log(msg: str, *args) -> None:
    print(time.strftime("%H:%M:%S"), msg % args if args else msg, flush=True)


# ----------------------------------------------------------------------------- metric helpers


def per_target(P: np.ndarray, T: K.Targets, rows: np.ndarray, min_pos: int = K.MIN_POS, loli_state: np.ndarray | None = None,
               boot: int = 0, strata: np.ndarray | None = None) -> dict[str, dict]:
    """{target: {auc, lo, hi, pos, neg, rho, auc_within}} for predictions P (n x T) of the characters at T rows `rows`."""
    out = {}
    Y, M = T.Y[rows], T.M[rows]
    for j, (name, kind) in enumerate(zip(T.names, T.kinds)):
        y, p = Y[:, j], P[:, j]
        if kind == "loli":
            if loli_state is None:
                continue
            pos, neg = np.isin(loli_state, list(LOLI_POS)), np.isin(loli_state, list(LOLI_NEG))
        else:
            pos, neg = K.classes(y, kind)
        ok = np.isfinite(p)
        pos, neg = pos & ok, neg & ok
        rec = {"pos": int(pos.sum()), "neg": int(neg.sum()), "kind": kind}
        known = ok & (M[:, j] > 0)
        rec["rho"] = K.spearman(p[known], y[known]) if known.sum() > 2 else float("nan")
        if pos.sum() >= min_pos and neg.sum() >= min_pos:
            rec["auc"] = K.auc(p, pos, neg)
            if boot:
                rec["lo"], rec["hi"] = K.bootstrap_auc(p, pos, neg, n=boot)
            if strata is not None:  # AUC within each presentation, pooled over the pairs (what the picture says beyond female / male)
                num = den = 0.0
                for g in np.unique(strata):
                    m = strata == g
                    n1, n0 = int((pos & m).sum()), int((neg & m).sum())
                    if n1 and n0:
                        num += K.auc(p[m], (pos & m)[m], (neg & m)[m]) * n1 * n0
                        den += n1 * n0
                rec["auc_within"] = num / den if den else float("nan")
        out[name] = rec
    return out


def polarity(P: np.ndarray, T: K.Targets, rows: np.ndarray, facets: list[str], boot: int = 0, strata: np.ndarray | None = None,
             min_n: int = K.MIN_POS) -> dict[str, dict]:
    """Per facet: AUC of (predicted high - predicted low) for characters with only the high pole pronounced (>= 0.7, low = 0) vs only
    the low pole pronounced. Both groups are documented on the facet, so documentation amount cannot drive it."""
    out = {}
    Y = T.Y[rows]
    for f in facets:
        h, lo_ = T.names.index(f"{f}_high"), T.names.index(f"{f}_low")
        pos = (Y[:, h] >= K.PRONOUNCED) & (Y[:, lo_] == 0)
        neg = (Y[:, lo_] >= K.PRONOUNCED) & (Y[:, h] == 0)
        rec = {"pos": int(pos.sum()), "neg": int(neg.sum()), "kind": "polarity"}
        if pos.sum() >= min_n and neg.sum() >= min_n:
            sc = P[:, h] - P[:, lo_]
            rec["auc"] = K.auc(sc, pos, neg)
            if boot:
                rec["lo"], rec["hi"] = K.bootstrap_auc(sc, pos, neg, n=boot)
            if strata is not None:
                num = den = 0.0
                for gname in np.unique(strata):
                    mm = strata == gname
                    n1, n0 = int((pos & mm).sum()), int((neg & mm).sum())
                    if n1 and n0:
                        num += K.auc(sc[mm], (pos & mm)[mm], (neg & mm)[mm]) * n1 * n0
                        den += n1 * n0
                rec["auc_within"] = num / den if den else float("nan")
        out[f] = rec
    return out


def mean_auc(res: dict, kind: str, names: list[str] | None = None) -> tuple[float, int]:
    v = [r["auc"] for n, r in res.items() if r["kind"] == kind and "auc" in r and (names is None or n in names)]
    return (float(np.mean(v)) if v else float("nan")), len(v)


def top_hits(P: np.ndarray, truth: list[str | None], types: list[str], base: np.ndarray | None = None) -> dict:
    """Top-1 / top-3 hit rate of the true top type among the predicted dere scores (optionally minus a baseline vector)."""
    Q = P - base if base is not None else P
    ok = [i for i, t in enumerate(truth) if t is not None and np.isfinite(Q[i]).all()]
    h1 = h3 = 0
    for i in ok:
        order = [types[j] for j in np.argsort(-Q[i], kind="stable")]
        h1 += order[0] == truth[i]
        h3 += truth[i] in order[:3]
    n = len(ok)
    return {"n": n, "top1": h1 / n if n else float("nan"), "top3": h3 / n if n else float("nan")}


# ----------------------------------------------------------------------------- the read-out


def evaluate(boot: int) -> dict:
    labels = pl.read_parquet(K.LABELS).sort("character_id")
    chars = pl.read_parquet(K.CHARACTERS).sort("character_id")
    pred = pl.read_parquet(K.OUT / "pred_image.parquet")
    ref = pl.read_parquet(K.OUT / "pred_reference.parquet")  # test pictures: shuffled-label runs, documentation heads
    n_perm = len({c.split("_")[1] for c in ref.columns if c.startswith("full_shuffled")})
    sel = json.loads((K.OUT / "selection.json").read_text())
    facets = K.facet_names(labels)
    display = K.pole_display(facets)
    types = list(K.dere_types())
    pres = dict(zip(chars["character_id"].to_list(), chars["presentation"].to_list()))
    split = dict(zip(chars["character_id"].to_list(), chars["split"].to_list()))
    test = pred.filter(pl.col("split") == "test")
    test_cids = np.unique(test["character_id"].to_numpy())
    train_cids = np.unique(pred.filter(pl.col("split") == "train")["character_id"].to_numpy())
    lab = labels.filter(pl.col("character_id").is_in(test_cids.tolist())).sort("character_id")
    loli_state = lab["loli_state"].to_numpy()
    strata = np.array([pres[c] for c in test_cids])
    res: dict = {"n_test_characters": len(test_cids), "n_test_pictures": test.height,
                 "n_test_by_kind": dict(test.group_by("kind").len().iter_rows()), "selection": sel, "display": display}
    out_models: dict = {}
    for which in ("full", "text"):
        T = K.build_targets(labels, which)
        rows = np.searchsorted(T.cids, test_cids)
        cols = [f"{which}_{n}" for n in T.names]
        Pp = test.select(cols).to_numpy()
        owner = test["character_id"].to_numpy()
        P = K.char_mean(Pp, owner, test_cids)
        ro = ref["character_id"].to_numpy()
        S_all = [K.char_mean(ref.select([f"{which}_shuffled{k}_{n}" for n in T.names]).to_numpy(), ro, test_cids) for k in range(n_perm)]
        S = S_all[0]
        Dc = K.char_mean(ref.select(f"{which}_documentation").to_numpy(), ro, test_cids)[:, 0]
        m: dict = {}
        log("%s: per character", which)
        m["model"] = per_target(P, T, rows, loli_state=loli_state, boot=boot, strata=strata)
        # shuffled labels: each permutation, and per target the mean AUC over the permutations
        perms = [per_target(Sk, T, rows, loli_state=loli_state) for Sk in S_all]
        m["shuffled"] = {n: {**perms[0][n], **({"auc": float(np.mean([pk[n]["auc"] for pk in perms]))} if "auc" in perms[0][n] else {})} for n in perms[0]}
        m["shuffled_runs"] = [mean_auc(pk, "pole")[0] for pk in perms]
        m["shuffled_runs_dere"] = [mean_auc(pk, "dere")[0] for pk in perms]
        # documentation: the picture head that reads only how well documented a character is, as the score for every target; and the
        # true share of evidenced poles (text, not a picture method) as the ceiling of that confound
        m["documentation_head"] = per_target(np.tile(Dc[:, None], (1, len(T.names))), T, rows)
        pole_j = [j for j, kd in enumerate(T.kinds) if kd == "pole"]
        true_doc = (T.Y[rows][:, pole_j] > 0).mean(1)
        m["documentation_true"] = per_target(np.tile(true_doc[:, None], (1, len(T.names))), T, rows)
        # polarity: among characters documented on a facet with one pole only, does the picture tell which pole (high - low)?
        m["polarity"] = polarity(P, T, rows, facets, boot=boot, strata=strata)
        # per picture: every test picture carries its character's targets
        prow = np.searchsorted(T.cids, owner)
        pstate = np.array([dict(zip(lab["character_id"].to_list(), loli_state.tolist()))[c] for c in owner])
        m["per_picture"] = per_target(Pp, T, prow, loli_state=pstate)
        # training mean and training mean per presentation (characters of the training franchises)
        trow = np.searchsorted(T.cids, train_cids)
        Mt = np.where(T.M[trow] > 0, T.Y[trow], np.nan)
        mean_all = np.nanmean(Mt, 0)
        m["train_mean"] = per_target(np.tile(mean_all, (len(test_cids), 1)), T, rows, loli_state=loli_state)
        tp = np.array([pres[c] for c in train_cids])
        by_p = {g: np.nanmean(Mt[tp == g], 0) for g in ("female", "male")}
        Pg = np.stack([by_p[g] for g in strata])
        m["presentation_mean"] = per_target(Pg, T, rows, loli_state=loli_state)
        m["polarity_presentation"] = polarity(Pg, T, rows, facets)
        pp = [polarity(Sk, T, rows, facets) for Sk in S_all]
        m["polarity_shuffled"] = {f: {**pp[0][f], **({"auc": float(np.mean([q[f]["auc"] for q in pp]))} if "auc" in pp[0][f] else {})} for f in pp[0]}
        # Brier score (mean squared error on the soft targets) per target kind: model vs training mean
        Yt, Mt_ = T.Y[rows], T.M[rows] > 0
        m["brier"] = {k: {"model": float(np.mean(((P - Yt) ** 2)[:, kk][Mt_[:, kk]])), "train_mean": float(np.mean(((mean_all - Yt) ** 2)[:, kk][Mt_[:, kk]])),
                          "presentation_mean": float(np.mean(((Pg - Yt) ** 2)[:, kk][Mt_[:, kk]]))}
                      for k in ("pole", "dere", "loli") for kk in [np.array([x == k for x in T.kinds])]}
        # official art vs screenshots: characters with both, each aggregated over one kind only
        both = test.group_by("character_id").agg(pl.col("kind").n_unique().alias("k")).filter(pl.col("k") == 2)["character_id"].to_numpy()
        both = np.sort(both)
        rb = np.searchsorted(T.cids, both)
        sb = np.array([dict(zip(test_cids.tolist(), loli_state.tolist()))[c] for c in both])
        kinds_res = {}
        for kind in ("official_art", "screenshot"):
            sub = test.filter(pl.col("kind") == kind)
            Pk = K.char_mean(sub.select(cols).to_numpy(), sub["character_id"].to_numpy(), both) if sub.height else None
            kinds_res[kind] = per_target(Pk, T, rb, min_pos=10, loli_state=sb)
            pk = per_target(sub.select(cols).to_numpy(), T, np.searchsorted(T.cids, sub["character_id"].to_numpy()),
                            loli_state=np.array([dict(zip(lab["character_id"].to_list(), loli_state.tolist()))[c] for c in sub["character_id"].to_list()]))
            kinds_res[kind + "_per_picture"] = pk
        kinds_res["n_characters_with_both"] = len(both)
        m["kinds"] = kinds_res
        # 1 / 4 / all pictures: characters with >= 4 pictures, random subsets (10 draws)
        many = test.group_by("character_id").len().filter(pl.col("len") >= 4)["character_id"].to_numpy()
        many = np.sort(many)
        rm = np.searchsorted(T.cids, many)
        sm = np.array([dict(zip(test_cids.tolist(), loli_state.tolist()))[c] for c in many])
        tm = test.filter(pl.col("character_id").is_in(many.tolist()))
        rng = np.random.default_rng(K.SEED)
        k_res = {}
        for k in (1, 4, None):
            draws = 1 if k is None else 10
            acc: dict[str, list] = {}
            for _ in range(draws):
                sub = tm if k is None else tm.with_columns(pl.Series("_r", rng.random(tm.height))).sort("_r").group_by("character_id", maintain_order=True).head(k)
                Pk = K.char_mean(sub.select(cols).to_numpy(), sub["character_id"].to_numpy(), many)
                for n, r in per_target(Pk, T, rm, loli_state=sm).items():
                    if "auc" in r:
                        acc.setdefault(n, []).append(r["auc"])
            k_res["all" if k is None else str(k)] = {n: {"auc": float(np.mean(v)), "kind": T.kinds[T.names.index(n)]} for n, v in acc.items()}
        k_res["n_characters"] = len(many)
        m["n_pictures"] = k_res
        # dere top type
        di = [j for j, kd in enumerate(T.kinds) if kd == "dere"]
        if which == "full":
            truth = [t if t else None for t in lab["top_type"].to_list()]
        else:
            Dt = T.Y[rows][:, di]
            truth = [types[int(np.argmax(r))] if r.max() > 0 else None for r in Dt]
        tr_pred = K.char_mean(pred.filter(pl.col("split") == "train").select(cols).to_numpy(), pred.filter(pl.col("split") == "train")["character_id"].to_numpy(), train_cids)
        base = np.nanmean(tr_pred[:, di], 0)
        m["top_type"] = {"model": top_hits(P[:, di], truth, types), "model_minus_training_mean": top_hits(P[:, di], truth, types, base),
                         "shuffled": {k: float(np.mean([top_hits(Sk[:, di], truth, types)[k] for Sk in S_all])) for k in ("top1", "top3")},
                         "train_mean": top_hits(np.tile(mean_all[di], (len(test_cids), 1)), truth, types),
                         "presentation_mean": top_hits(Pg[:, di], truth, types),
                         "most_common_type": max(set(t for t in truth if t), key=lambda t: sum(1 for x in truth if x == t))}
        out_models[which] = m
        res[which] = m
        log("%s: mean pole AUC %.3f (%d poles), per picture %.3f; shuffled %.3f", which, *mean_auc(m["model"], "pole"), mean_auc(m["per_picture"], "pole")[0], mean_auc(m["shuffled"], "pole")[0])
    # locked picture heads: the personality image evidence items (12_evidence_image.py) and the picture-only loli score
    ev = pl.read_parquet(SCRATCH / "evidence_image.parquet").group_by("character_id", "facet", "pole").agg(pl.col("strength").max())
    lk = {(c, f, p): s for c, f, p, s in ev.iter_rows()}
    for which in ("full", "text"):
        T = K.build_targets(labels, which)
        rows = np.searchsorted(T.cids, test_cids)
        Pl = np.full((len(test_cids), len(T.names)), np.nan)
        for j, n in enumerate(T.names):
            if T.kinds[j] == "pole":
                f, pole = n.rsplit("_", 1)
                Pl[:, j] = [lk.get((c, f, pole), 0.0) for c in test_cids]
        Pl[:, -1] = lab["loli_picture_only_p"].to_numpy()
        res[which]["locked_heads"] = per_target(Pl, T, rows, loli_state=loli_state)
        res[which]["polarity_locked_heads"] = polarity(Pl, T, rows, facets)
        res[which]["locked_heads_coverage"] = float(np.mean([any((c, f, p) in lk for f in facets for p in ("high", "low")) for c in test_cids]))
    rep = json.loads((SCRATCH / "evidence_image_report.json").read_text())
    res["locked_heads_internal_auc"] = {"n": len(rep), "mean": float(np.mean([r["auc"] for r in rep])), "above_058": sum(r["auc"] >= 0.58 for r in rep)}
    # loli against the reviewer's design labels (test franchises only)
    con = sqlite3.connect(f"file:{K.ROOT / 'results' / 'kazeyomi.sqlite'}?mode=ro", uri=True)
    rv = dict(con.execute("SELECT character_id, loli_like FROM reviewer_design_label").fetchall())
    con.close()
    rv_split = {s: sum(1 for c in rv if split.get(c) == s) for s in ("train", "validation", "test")}
    rv_cids = np.array([c for c in test_cids if c in rv])
    y_rv = np.array([rv[c] for c in rv_cids])
    loli_rv: dict = {"n": len(rv_cids), "positives": int(y_rv.sum()), "labels_by_split": rv_split,
                     "labels_in_test_without_usable_picture": sum(1 for c in rv if split.get(c) == "test" and c not in set(test_cids.tolist()))}
    pos_i = np.searchsorted(test_cids, rv_cids)
    for which in ("full", "text"):
        col = f"{which}_loli_p"
        P = K.char_mean(test.select(col).to_numpy(), test["character_id"].to_numpy(), test_cids)[:, 0]
        loli_rv[f"model_{which}"] = K.auc(P[pos_i], y_rv == 1, y_rv == 0)
        loli_rv[f"model_{which}_ci"] = K.bootstrap_auc(P[pos_i], y_rv == 1, y_rv == 0, n=max(boot, 200))
    for name, colname in (("locked_loli_p", "loli_p"), ("locked_picture_only_p", "loli_picture_only_p")):
        v = lab[colname].to_numpy()[pos_i].astype(float)
        ok = np.isfinite(v)
        loli_rv[name] = K.auc(v[ok], (y_rv == 1)[ok], (y_rv == 0)[ok])
        loli_rv[name + "_n"] = int(ok.sum())
    res["loli_reviewer"] = loli_rv
    return res


# ----------------------------------------------------------------------------- report


def fmt(x, nd=2) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def label_of(name: str, display: dict) -> str:
    if name in display:
        f, pole = name.rsplit("_", 1)
        return f"{display[name]} <span class=k>({f.replace('_', ' ')} {'+' if pole == 'high' else '−'})</span>"
    if name.startswith("dere_"):
        return name[5:].replace("oujidere_ojou", "oujidere / ojou")
    return {"loli_p": "loli / shota design"}.get(name, name)


def verdict(r: dict) -> str:
    lo = r.get("lo", float("nan"))
    if not np.isfinite(lo):
        return "–"
    if lo >= 0.65:
        return "reads"
    if lo > 0.5:
        return "weak"
    return "no"


def plain(name: str, display: dict) -> str:
    return html.unescape(label_of(name, display)).replace("<span class=k>", "").replace("</span>", "")


def ranked_rows(m: dict, display: dict, kinds=("pole",), base_key: str = "presentation_mean") -> list[tuple[str, dict, dict]]:
    rows = [(n, r, m[base_key].get(n, {})) for n, r in m["model"].items() if r["kind"] in kinds and "auc" in r]
    return sorted(rows, key=lambda t: -t[1]["auc"])


def dot_chart(rows, display: dict, title: str, base_label: str, label=None) -> str:
    """Dot-and-interval rows (HTML, so labels stay readable on a phone): the model's AUC with its 95% interval and a reference
    AUC as a hollow mark. Each row has a hover / tap tooltip with the counts."""
    lo_ax, hi_ax = 0.3, 1.0
    label = label or (lambda n: label_of(n, display))

    def x(v):
        return 100 * (min(max(v, lo_ax), hi_ax) - lo_ax) / (hi_ax - lo_ax)

    out = [f'<div class="dots" role="img" aria-label="{html.escape(title)}">',
           f'<div class="dl-legend"><span><i class="m-model"></i>picture model, 95% interval</span><span><i class="m-base"></i>{html.escape(base_label)}</span></div>']
    for n, r, b in rows:
        name = html.unescape(label(n)).replace("<span class=k>", "").replace("</span>", "")
        tip = f"{name}: AUC {fmt(r['auc'])} ({fmt(r.get('lo'))}–{fmt(r.get('hi'))}); {base_label} {fmt(b.get('auc'))}; {r['pos']} vs {r['neg']} characters"
        bx = f'<i class="base" style="left:{x(b["auc"]):.1f}%"></i>' if "auc" in b and np.isfinite(b["auc"]) else ""
        out.append(f'<div class="dl" title="{html.escape(tip)}"><span class="lab">{label(n)}</span><span class="track">'
                   f'<i class="half" style="left:{x(0.5):.1f}%"></i>'
                   f'<i class="ci" style="left:{x(r["lo"]):.1f}%;width:{max(0.4, x(r["hi"]) - x(r["lo"])):.1f}%"></i>{bx}'
                   f'<i class="dot" style="left:{x(r["auc"]):.1f}%"></i></span><span class="val">{fmt(r["auc"])}</span></div>')
    out.append('<div class="dl axis"><span class="lab"></span><span class="track">' + "".join(
        f'<b style="left:{x(v):.1f}%">{v:.1f}</b>' for v in (0.3, 0.5, 0.7, 0.9)) + '</span><span class="val"></span></div></div>')
    return "\n".join(out)


def table(rows: list[list[str]], head: list[str], cls: str = "") -> str:
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


CSS = """
:root{color-scheme:light;--bg:#ffffff;--surface:#f6f6f4;--text:#191919;--muted:#666666;--rule:#e2e2df;--series-1:#257de0;--series-2:#f47230;--warn-bg:#fff6e5;--warn-rule:#f2a600}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#191919;--surface:#222222;--text:#efefef;--muted:#9c9c9c;--rule:#3a3a3a;--series-1:#338ced;--series-2:#e76624;--warn-bg:#2b2416;--warn-rule:#d28e05}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#191919;--surface:#222222;--text:#efefef;--muted:#9c9c9c;--rule:#3a3a3a;--series-1:#338ced;--series-2:#e76624;--warn-bg:#2b2416;--warn-rule:#d28e05}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:20px 16px 60px}h1{font-size:1.5em;margin:.2em 0}h2{font-size:1.2em;margin:1.8em 0 .4em;border-bottom:1px solid var(--rule);padding-bottom:.2em}
p,li{max-width:72ch}.muted,.k{color:var(--muted)}.k{font-size:.85em}code{font-size:.9em}
.warn{background:var(--warn-bg);border-left:4px solid var(--warn-rule);padding:10px 14px;margin:14px 0;border-radius:4px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin:14px 0}
.tile{background:var(--surface);border-radius:8px;padding:12px 14px}.tile .v{font-size:1.7em;font-weight:600;font-variant-numeric:tabular-nums}.tile .t{color:var(--muted);font-size:.85em}
.tw{overflow-x:auto;margin:8px 0}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.9em;min-width:100%}
th,td{padding:4px 8px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:500}
.dots{margin:10px 0 18px}.dl{display:flex;align-items:center;gap:8px;min-height:22px}.dl .lab{flex:0 0 min(46%,15em);font-size:.85em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dl .track{position:relative;flex:1;height:20px}.dl .val{flex:0 0 2.6em;text-align:right;font-size:.85em;font-variant-numeric:tabular-nums}
.dl .track i{position:absolute;top:50%;transform:translate(-50%,-50%)}.dl .half{width:1px;height:20px;background:var(--rule)}
.dl .track .ci{height:2px;background:var(--series-1);opacity:.55;transform:translateY(-50%)}.dl .dot{width:9px;height:9px;border-radius:50%;background:var(--series-1);box-shadow:0 0 0 2px var(--bg)}
.dl .base{width:10px;height:10px;border-radius:50%;border:2px solid var(--series-2);background:var(--bg)}
.dl.axis .track b{position:absolute;transform:translateX(-50%);font-weight:400;font-size:.75em;color:var(--muted)}
.dl-legend{display:flex;flex-wrap:wrap;gap:14px;font-size:.85em;color:var(--muted);margin-bottom:6px}.dl-legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:middle}
.m-model{background:var(--series-1)}.m-base{border:2px solid var(--series-2)}
"""


def pct(h: dict) -> str:
    return f"{100 * h['top1']:.0f}% / {100 * h['top3']:.0f}%"


def report(res: dict) -> tuple[str, str]:
    d = res["display"]
    full, text = res["full"], res["text"]
    g = lambda m, k="pole": mean_auc(m, k)[0]  # noqa: E731
    sel = res["selection"]
    tt, tf = text["top_type"], full["top_type"]
    lr = res["loli_reviewer"]
    loli_full, loli_text = full["model"]["loli_p"], text["model"]["loli_p"]
    n_text_poles = mean_auc(text["model"], "pole")[1]
    n_pol = mean_auc(text["polarity"], "polarity")[1]
    within = float(np.nanmean([r.get("auc_within", np.nan) for r in text["model"].values() if r["kind"] == "pole" and "auc" in r]))
    pol_within = float(np.nanmean([r.get("auc_within", np.nan) for r in text["polarity"].values() if "auc" in r]))
    verdicts = {v: [n for n, r in text["model"].items() if r["kind"] == "pole" and verdict(r) == v] for v in ("reads", "weak", "no")}
    pol_verdicts = {v: [f for f, r in text["polarity"].items() if verdict(r) == v] for v in ("reads", "weak", "no")}
    beats_doc = [n for n, r in text["model"].items() if r["kind"] == "pole" and "lo" in r and r["lo"] > text["documentation_head"][n].get("auc", 1)]
    parts = [f"""<h1>Image → profile: what one picture says about a character</h1>
<p class=muted>Stage 1 step A · heads on stored WD-EVA02 picture embeddings · profile data set v1 · branch <code>experiments</code> · {time.strftime('%Y-%m-%d')}<br>
Test franchises only: {res['n_test_characters']:,} characters, {res['n_test_pictures']:,} pictures ({', '.join(f'{v:,} {k.replace("_", " ")}' for k, v in sorted(res['n_test_by_kind'].items()))}). Never used for training or model choice.</p>
<div class=warn><b>Two circularities.</b> (1) The <b>fused</b> personality already contains picture evidence computed from these same
embeddings (pipeline 12_evidence_image.py), so a picture model trained on it partly reads the pipeline's own picture heads back.
(2) The <b>loli / shota</b> result is mostly a picture model on these same embeddings, so its numbers here are that model reading
itself back. The <b>text-only</b> personality (bios and episode summaries, no picture evidence) is the honest test of whether a
picture predicts personality.</div>
<div class=warn><b>A third caution: documentation.</b> “Pronounced vs absent” also separates well-described characters (long bios,
many episodes, many pronounced poles) from sparsely described ones. The share of a character's poles with any text evidence,
used as the score for every pole, already reaches a mean AUC of {fmt(g(text['documentation_true']))} without reading any trait; a
picture head trained only to guess that share from the picture reaches {fmt(g(text['documentation_head']))}. The <b>polarity</b>
AUC (which pole, among characters documented on the facet) is free of this and is the cleanest number on this page.</div>"""]
    parts.append(f"""<div class=tiles>
<div class=tile><div class=t>text-only: which pole (polarity)</div><div class=v>{fmt(g(text['polarity'], 'polarity'))}</div><div class=t>mean AUC over {n_pol} facets · female / male average {fmt(g(text['polarity_presentation'], 'polarity'))}</div></div>
<div class=tile><div class=t>text-only poles, pronounced vs absent</div><div class=v>{fmt(g(text['model']))}</div><div class=t>mean AUC over {n_text_poles} poles · documentation head {fmt(g(text['documentation_head']))} · per picture {fmt(g(text['per_picture']))}</div></div>
<div class=tile><div class=t>fused poles (circular)</div><div class=v>{fmt(g(full['model']))}</div><div class=t>polarity {fmt(g(full['polarity'], 'polarity'))} · per picture {fmt(g(full['per_picture']))}</div></div>
<div class=tile><div class=t>shuffled labels (5 runs)</div><div class=v>{fmt(g(text['shuffled']))}</div><div class=t>text-only poles, runs {fmt(min(text['shuffled_runs']))}–{fmt(max(text['shuffled_runs']))}; polarity {fmt(g(text['polarity_shuffled'], 'polarity'))}</div></div>
<div class=tile><div class=t>top dere type, text-only</div><div class=v>{pct(tt['model'])}</div><div class=t>top-1 / top-3 ({tt['model']['n']:,} characters); always the most common type: {pct(tt['train_mean'])}</div></div>
<div class=tile><div class=t>loli / shota vs the reviewer's labels</div><div class=v>{fmt(lr['model_full'])}</div><div class=t>AUC on {lr['n']} test characters (locked model {fmt(lr['locked_loli_p'])}); vs the locked call {fmt(loli_full['auc'])} (circular)</div></div>
</div>""")
    parts.append(f"""<h2>Reading</h2><ul>
<li><b>Which pole:</b> among characters whose text names one pole of a facet clearly, the picture picks the right pole with a mean
AUC of {fmt(g(text['polarity'], 'polarity'))} over {n_pol} facets ({len(pol_verdicts['reads'])} read well, {len(pol_verdicts['weak'])} weakly, {len(pol_verdicts['no'])} not at all);
the female / male average alone gets {fmt(g(text['polarity_presentation'], 'polarity'))}, and within female and within male characters the picture still gets {fmt(pol_within)}.</li>
<li><b>Pronounced vs absent</b> (the contrast asked for): mean AUC {fmt(g(text['model']))} on text-only poles ({len(verdicts['reads'])} of {n_text_poles} poles with an interval above 0.65,
{len(verdicts['weak'])} above 0.5, {len(verdicts['no'])} not). Part of this is documentation: a head that only guesses how well described the character is gets
{fmt(g(text['documentation_head']))}; the model's interval clears that reference for {len(beats_doc)} of the {n_text_poles} poles. Within female and within male characters: {fmt(within)}.</li>
<li><b>Fused targets</b> score higher ({fmt(g(full['model']))}, polarity {fmt(g(full['polarity'], 'polarity'))}) partly because they contain the pipeline's own picture evidence.</li>
<li><b>Dere types</b> rank at a mean AUC of {fmt(g(text['model'], 'dere'))} (text-only; documentation head {fmt(g(text['documentation_head'], 'dere'))}), but the picture
does not pick a character's top type better than always guessing the most common one: top-1 / top-3 {pct(tt['model'])} vs {pct(tt['train_mean'])} (text-only),
{pct(tf['model'])} vs {pct(tf['train_mean'])} (fused).</li>
<li><b>Shuffled labels</b> sit at chance: {', '.join(fmt(v, 3) for v in text['shuffled_runs'])} (text-only poles, five permutations), so the numbers are not an artefact of the evaluation.</li>
<li><b>Loli / shota</b> is read almost perfectly against the locked call ({fmt(loli_full['auc'])}) because the call is itself a picture model on these embeddings; against the
reviewer's own labels the picture model gets {fmt(lr['model_full'])} on {lr['n']} test characters, close to the locked model ({fmt(lr['locked_loli_p'])}) and its picture-only part ({fmt(lr['locked_picture_only_p'])}).</li>
</ul>""")

    def ref_row(name, key, top=None, pol_key=None):
        r = [name, fmt(g(text[key])) if key else "–", fmt(g(text[pol_key], "polarity")) if pol_key else "–", fmt(g(text[key], "dere")) if key else "–",
             fmt(g(full[key])) if key else "–", fmt(g(full[pol_key], "polarity")) if pol_key else "–", fmt(g(full[key], "dere")) if key else "–",
             fmt(full[key].get("loli_p", {}).get("auc")) if key else "–"]
        r += [pct(text["top_type"][top]), pct(full["top_type"][top])] if top else ["–", "–"]
        return r
    lh_text = mean_auc(text["locked_heads"], "pole")
    parts.append("<h2>Against the references</h2>" + table([
        ref_row("picture model (per character, all pictures)", "model", "model", "polarity"),
        ref_row("shuffled labels (chance, mean of 5 runs)", "shuffled", "shuffled", "polarity_shuffled"),
        ref_row("training mean", "train_mean", "train_mean"),
        ref_row("training mean per presentation (female / male)", "presentation_mean", "presentation_mean", "polarity_presentation"),
        ref_row("documentation head (picture → how well described)", "documentation_head"),
        ref_row("documentation itself (text; not from a picture)", "documentation_true"),
        ref_row("locked picture heads", "locked_heads", None, "polarity_locked_heads"),
    ], ["", "text poles", "text polarity", "text dere", "fused poles", "fused polarity", "fused dere", "loli (call)", "text top-1 / top-3", "fused top-1 / top-3"]) +
        f"""<p class=k>Mean AUC over the targets with ≥ {K.MIN_POS} pronounced test characters (poles ≥ 0.7, dere ≥ 0.5, vs absent = 0); polarity: per facet, high-only vs low-only
characters (≥ {K.MIN_POS} each), score = predicted high − predicted low. The training mean gives everyone the same prediction (AUC 0.5 by construction; its top type is always the most common one).
Documentation: the share of the character's 56 poles with any evidence; a constant score cannot tell poles apart, so it has no polarity.
Locked picture heads: for personality the image evidence items of pipeline/12_evidence_image.py (out-of-fold over all characters, not by franchise; emitted only for the strongest quarter of characters per pole,
{100 * text['locked_heads_coverage']:.0f}% of test characters have any; 0 elsewhere): {fmt(lh_text[0])} over {lh_text[1]} text-only poles. Their own cross-validated AUCs ({res['locked_heads_internal_auc']['n']} facet / pole / gender heads, bio labels): mean {fmt(res['locked_heads_internal_auc']['mean'])}.
For loli the locked picture-only score of model F (design_Fprior.json). Top type of the picture model: the highest predicted dere score (minus each type's training-character mean instead: text {pct(tt['model_minus_training_mean'])}, fused {pct(tf['model_minus_training_mean'])}).
Brier score on the text-only poles: model {fmt(text['brier']['pole']['model'], 4)}, training mean {fmt(text['brier']['pole']['train_mean'], 4)}, per presentation {fmt(text['brier']['pole']['presentation_mean'], 4)}.</p>""")
    kt, kf = text["kinds"], full["kinds"]
    parts.append("<h2>Official art vs screenshots</h2>" + table([
        [f"per character ({kt['n_characters_with_both']} test characters with both kinds)", fmt(g(kt['official_art'])), fmt(g(kt['screenshot'])), fmt(g(kf['official_art'])), fmt(g(kf['screenshot']))],
        ["per picture (all test pictures of that kind)", fmt(g(kt['official_art_per_picture'])), fmt(g(kt['screenshot_per_picture'])), fmt(g(kf['official_art_per_picture'])), fmt(g(kf['screenshot_per_picture']))],
    ], ["mean pole AUC", "text: official", "text: screenshots", "fused: official", "fused: screenshots"]) +
        f"<p class=k>Per character: the same characters aggregated over their official art only or their screenshots only, poles with ≥ 10 pronounced characters among them "
        f"({mean_auc(kt['official_art'], 'pole')[1]} text-only poles). Few test characters have usable screenshots (the stored screenshot embeddings cover 788 characters, at most 48 each), so this comparison is coarse.</p>")
    nt, nf = text["n_pictures"], full["n_pictures"]
    parts.append("<h2>One, four or all pictures</h2>" + table([
        ["text-only poles", fmt(g(nt['1'])), fmt(g(nt['4'])), fmt(g(nt['all']))],
        ["text-only dere types", fmt(g(nt['1'], 'dere')), fmt(g(nt['4'], 'dere')), fmt(g(nt['all'], 'dere'))],
        ["fused poles", fmt(g(nf['1'])), fmt(g(nf['4'])), fmt(g(nf['all']))],
        ["loli / shota (vs call)", fmt(nf['1'].get('loli_p', {}).get('auc')), fmt(nf['4'].get('loli_p', {}).get('auc')), fmt(nf['all'].get('loli_p', {}).get('auc'))],
    ], ["mean AUC", "1 picture", "4 pictures", "all pictures"]) +
        f"<p class=k>{nt['n_characters']:,} test characters with at least 4 usable pictures; 1 and 4 are random subsets, averaged over 10 draws. "
        f"Per picture over all test characters (each picture scored alone): text-only poles {fmt(g(text['per_picture']))}, fused {fmt(g(full['per_picture']))}.</p>")
    # which pole
    fac_label = lambda f: f"{d[f + '_low']} ↔ {d[f + '_high']}"  # noqa: E731
    pol_rows = sorted([(f, r, text["polarity_presentation"].get(f, {})) for f, r in text["polarity"].items() if "auc" in r], key=lambda t: -t[1]["auc"])
    parts.append("<h2>Which pole: what a picture can tell</h2><p>Per facet, among test characters whose text names one pole clearly and not the other: does the picture "
                 "put them on the right side? Ranked by AUC with a 95% bootstrap interval; the hollow mark is the female / male average alone.</p>")
    parts.append(dot_chart(pol_rows, d, "polarity AUC per facet", "female / male average only", label=fac_label))
    rows = [[fac_label(f), fmt(r["auc"]), f"{fmt(r.get('lo'))}–{fmt(r.get('hi'))}", fmt(r.get("auc_within")), fmt(b.get("auc")), f"{r['pos']} / {r['neg']}", verdict(r),
             fmt(full["polarity"][f].get("auc")), f"{fmt(full['polarity'][f].get('lo'))}–{fmt(full['polarity'][f].get('hi'))}"] for f, r, b in pol_rows]
    skipped_f = [fac_label(f) for f, r in text["polarity"].items() if "auc" not in r]
    parts.append(table(rows, ["facet (text-only)", "AUC", "95%", "within F / M", "F / M avg", "high-only / low-only", "verdict", "fused AUC", "fused 95%"]) +
                 f"<p class=k>Not rated (fewer than {K.MIN_POS} characters on one side): {', '.join(skipped_f) or 'none'}.</p>")
    # pronounced vs absent
    rt = ranked_rows(text, d, base_key="documentation_head")
    parts.append("<h2>What a picture can and cannot predict, pole by pole</h2><p>Text-only poles, pronounced vs absent, ranked by the model's AUC with a 95% bootstrap "
                 "interval over the test characters. The hollow mark is the documentation head (the picture's guess of how well described the character is, no trait). "
                 "Hover or tap a row for the counts.</p>")
    parts.append(dot_chart(rt, d, "AUC per text-only pole", "documentation head (no trait)"))
    rows = []
    for n, r, b in rt:
        fr = full["model"].get(n, {})
        rows.append([label_of(n, d), fmt(r["auc"]), f"{fmt(r.get('lo'))}–{fmt(r.get('hi'))}", fmt(b.get("auc")), fmt(text["presentation_mean"][n].get("auc")), fmt(r.get("auc_within")),
                     fmt(r["rho"]), f"{r['pos']} / {r['neg']}", verdict(r), fmt(fr.get("auc")), f"{fmt(fr.get('lo'))}–{fmt(fr.get('hi'))}"])
    skipped = [plain(n, d) for n, r in text["model"].items() if r["kind"] == "pole" and "auc" not in r]
    parts.append(table(rows, ["pole (text-only)", "AUC", "95%", "documentation head", "F / M avg", "within F / M", "Spearman", "pronounced / absent", "verdict", "fused AUC", "fused 95%"]) +
                 f"<p class=k>verdict: reads = interval above 0.65; weak = above 0.5; no = includes 0.5. Within F / M: the AUC inside female and inside male characters, pooled. "
                 f"Spearman over all test characters (absent, weak and pronounced). Not rated (fewer than {K.MIN_POS} pronounced test characters): {', '.join(skipped) or 'none'}.</p>")
    rows = []
    for n, r, b in ranked_rows(text, d, ("dere",), base_key="documentation_head"):
        fr = full["model"].get(n, {})
        rows.append([label_of(n, d), fmt(r["auc"]), f"{fmt(r.get('lo'))}–{fmt(r.get('hi'))}", fmt(b.get("auc")), fmt(text["presentation_mean"][n].get("auc")), fmt(r["rho"]),
                     f"{r['pos']} / {r['neg']}", verdict(r), fmt(fr.get("auc")), f"{fmt(fr.get('lo'))}–{fmt(fr.get('hi'))}"])
    parts.append("<h2>Dere types</h2>" + table(rows, ["type", "text AUC", "95%", "documentation head", "F / M avg", "Spearman", "pronounced / absent", "verdict", "fused AUC", "fused 95%"]) +
                 f"<p class=k>Text-only dere scores = the locked dere definitions applied to the text-only poles (the same code reproduces the locked scores exactly from the fused poles). "
                 f"Top type (highest predicted score): text-only {pct(tt['model'])} top-1 / top-3 ({tt['model']['n']:,} characters with any text-only dere evidence), fused {pct(tf['model'])} ({tf['model']['n']:,}); "
                 f"always the most common type ({tt['most_common_type']} / {tf['most_common_type']}): {pct(tt['train_mean'])} and {pct(tf['train_mean'])}; per presentation {pct(tt['presentation_mean'])} and {pct(tf['presentation_mean'])}; "
                 f"shuffled labels {pct(tt['shuffled'])} and {pct(tf['shuffled'])}.</p>")
    lshuf, lhead = full["shuffled"]["loli_p"], full["locked_heads"]["loli_p"]
    parts.append("<h2>Loli / shota design</h2>" + table([
        ["picture model (full run)", fmt(loli_full["auc"]), f"{fmt(loli_full.get('lo'))}–{fmt(loli_full.get('hi'))}", fmt(loli_full.get("auc_within")), fmt(loli_full["rho"]), fmt(lr["model_full"]), f"{fmt(lr['model_full_ci'][0])}–{fmt(lr['model_full_ci'][1])}"],
        ["picture model (text run, same loli target)", fmt(loli_text["auc"]), f"{fmt(loli_text.get('lo'))}–{fmt(loli_text.get('hi'))}", fmt(loli_text.get("auc_within")), fmt(loli_text["rho"]), fmt(lr["model_text"]), f"{fmt(lr['model_text_ci'][0])}–{fmt(lr['model_text_ci'][1])}"],
        ["locked picture-only score (model F pictures)", fmt(lhead.get("auc")), "", "", fmt(lhead.get("rho")), fmt(lr["locked_picture_only_p"]), f"n {lr['locked_picture_only_p_n']}"],
        ["locked result p (pictures + fan counts)", "1.00 by definition", "", "", "", fmt(lr["locked_loli_p"]), f"n {lr['locked_loli_p_n']}"],
        ["shuffled labels (mean of 5)", fmt(lshuf.get("auc")), "", "", "", "", ""],
    ], ["", "AUC vs locked call", "95%", "within F / M", "Spearman vs p", "AUC vs reviewer", "95% / n"]) +
        f"<p class=k>Locked call: {loli_full['pos']} loli-like vs {loli_full['neg']} not loli-like or elderly design (uncertain, non-humanoid and no-evidence characters left out). "
        f"Reviewer's design labels: {lr['n']} of the 102 are test characters with a usable picture ({lr['positives']} loli-like); labels by split {lr['labels_by_split']}, "
        f"{lr['labels_in_test_without_usable_picture']} test characters without a usable picture. Test data only. Circular: model F is a picture head on these embeddings.</p>")
    rows = []
    for which in ("text", "full"):
        for r in sel[which]["grid"]:
            chosen = all(sel[which]["chosen"].get(k) == r[k] for k in sel[which]["chosen"])
            rows.append([which + (" ✓" if chosen else ""), "linear" if not r["hidden"] else f"1 hidden layer, {r['hidden']}", fmt(r["dropout"]), f"{r['wd']:g}", f"{r['lr']:g}",
                         str(r["epochs"]), fmt(r["val_mean_auc"], 3)])
    parts.append("<h2>Model choice (validation franchises)</h2>" + table(rows, ["targets", "head", "dropout", "weight decay", "lr", "epochs", "validation mean AUC"]) +
                 f"<p class=k>Input: the stored 1024-d WD-EVA02 pre-logits of each usable picture (one character, identity-checked), standardised. Outputs: 56 poles, 16 dere scores, loli p "
                 f"(soft targets, masked BCE; each picture weighted 1 / pictures of its character). Early stopping on the validation loss; the head with the best validation mean AUC is kept. "
                 f"Pictures: {sel['n_pictures']}. Shuffled-label runs on validation: text {sel['text']['shuffled_val_mean_auc']}, fused {sel['full']['shuffled_val_mean_auc']}.</p>")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Image to profile</title><style>{CSS}</style></head><body><main>{chr(10).join(parts)}</main></body></html>"""
    lines = [f"Image -> profile, Stage 1 step A ({time.strftime('%Y-%m-%d')}); test franchises: {res['n_test_characters']} characters, {res['n_test_pictures']} pictures",
             "CIRCULAR: fused poles contain picture evidence from the same embeddings; loli is a picture model on them. Text-only is the honest test.",
             f"text-only polarity (which pole, {n_pol} facets): {fmt(g(text['polarity'], 'polarity'), 3)}  (F/M average {fmt(g(text['polarity_presentation'], 'polarity'), 3)}, shuffled {fmt(g(text['polarity_shuffled'], 'polarity'), 3)}, within F/M {fmt(pol_within, 3)}); fused {fmt(g(full['polarity'], 'polarity'), 3)}",
             f"pronounced vs absent, mean pole AUC per character: text-only {fmt(g(text['model']), 3)}, fused {fmt(g(full['model']), 3)}; per picture: text {fmt(g(text['per_picture']), 3)}, fused {fmt(g(full['per_picture']), 3)}",
             f"references (text / fused poles): documentation head {fmt(g(text['documentation_head']), 3)} / {fmt(g(full['documentation_head']), 3)}; documentation itself {fmt(g(text['documentation_true']), 3)} / {fmt(g(full['documentation_true']), 3)}; "
             f"presentation mean {fmt(g(text['presentation_mean']), 3)} / {fmt(g(full['presentation_mean']), 3)}; shuffled (5 runs) {fmt(g(text['shuffled']), 3)} [{', '.join(fmt(v, 3) for v in text['shuffled_runs'])}] / {fmt(g(full['shuffled']), 3)}; "
             f"locked picture heads {fmt(g(text['locked_heads']), 3)} / {fmt(g(full['locked_heads']), 3)}; training mean 0.500",
             f"dere mean AUC: text {fmt(g(text['model'], 'dere'), 3)}, fused {fmt(g(full['model'], 'dere'), 3)}; top-1/top-3 text {pct(tt['model'])} (most common {pct(tt['train_mean'])}), "
             f"fused {pct(tf['model'])} (most common {pct(tf['train_mean'])})",
             f"loli AUC vs call {fmt(loli_full['auc'], 3)} ({fmt(loli_full.get('lo'), 3)}-{fmt(loli_full.get('hi'), 3)}); vs reviewer labels {fmt(lr['model_full'], 3)} on {lr['n']} (locked p {fmt(lr['locked_loli_p'], 3)}, "
             f"locked picture-only {fmt(lr['locked_picture_only_p'], 3)})",
             f"official vs screenshots (text poles, {kt['n_characters_with_both']} chars with both): {fmt(g(kt['official_art']), 3)} vs {fmt(g(kt['screenshot']), 3)}",
             f"1 / 4 / all pictures (text poles, {nt['n_characters']} chars): {fmt(g(nt['1']), 3)} / {fmt(g(nt['4']), 3)} / {fmt(g(nt['all']), 3)}",
             "", "text-only poles (pronounced vs absent), best 10:"]
    for n, r, b in rt[:10]:
        lines.append(f"  {plain(n, d):42s} {r['auc']:.3f} ({r['lo']:.3f}-{r['hi']:.3f})  documentation head {fmt(b.get('auc'), 3)}")
    lines.append("text-only poles, worst 10:")
    for n, r, b in rt[-10:]:
        lines.append(f"  {plain(n, d):42s} {r['auc']:.3f} ({r['lo']:.3f}-{r['hi']:.3f})  documentation head {fmt(b.get('auc'), 3)}")
    lines.append("text-only polarity per facet:")
    for f, r, b in pol_rows:
        lines.append(f"  {fac_label(f):42s} {r['auc']:.3f} ({r['lo']:.3f}-{r['hi']:.3f})  F/M avg {fmt(b.get('auc'), 3)}  n {r['pos']}/{r['neg']}")
    return page, "\n".join(lines) + "\n"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for the 95% intervals")
    a = ap.parse_args()
    res = evaluate(a.boot)
    page, summary = report(res)
    (K.OUT / "report.html").write_text(page)
    (K.OUT / "summary.txt").write_text(summary)
    (K.OUT / "metrics.json").write_text(json.dumps(_jsonable({k: v for k, v in res.items() if k != "display"}), indent=1))
    print(summary)
    log("wrote %s", K.OUT / "report.html")


if __name__ == "__main__":
    main()
