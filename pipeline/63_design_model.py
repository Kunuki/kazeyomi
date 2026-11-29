"""Childlike-design model trained on Danbooru post tags (62_design_set.py), applied to every character's official art.

One model per presentation (female: 1girl posts; male: 1boy posts), as the reviewer asked (tag gender bias). Targets:
  child   childlike posts vs adult posts (petite-only posts are left out of this contrast)
  petite  petite / flat_chest posts vs adult posts (female only; the body-only signal)
Logistic regression on the standardised WD-EVA02 pre-logits (1024-d), C chosen by 5-fold AUC; out-of-fold AUC reported per
target and, as the generalisation check, train-on-corpus / test-on-fetched and the reverse. The full model scores every
identity-verified official-art image of every character; per character: mean probability, share of images above 0.5, count.
Targets: child (the whole-aspect measure: ranks real children and the fandom's loli-tagged safe posts above the background), petite
(body only, refinement), and loli / shota = the Safebooru safe set, DIAGNOSTIC ONLY (in-domain AUC 0.97 but Riko 0.11, Goten 0.01,
Gabi 0.00 on official art: it learnt the look of that site's fan art, a source confound, not the design; 60 ignores it).
Output: data/scratch/dere/design_image.json  {"<cid>": {"loli": p, "child": p, "petite": p|null, "agree": share of images with loli p >= 0.5, "n": images}, "_meta": {...}}
60_loli.py reads it as the design input of the loli / shota profile (vetoes and the text / age gating unchanged).
usage: uv run python pipeline/63_design_model.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import imgfeat as F  # noqa: E402

SET = C.OUT / "design_set"


def load_training() -> tuple[pl.DataFrame, np.ndarray]:
    lst = pl.read_parquet(SET / "train_list.parquet")
    # embeddings: the design_set store (keyed by key) and the wd_eva02 store (keyed by image_id) for corpus images embedded earlier
    rows = []
    for p in sorted((C.OUT / "emb" / "design_set").glob("index_*.parquet")):
        rows.append(pl.read_parquet(p))
    own = pl.concat(rows) if rows else pl.DataFrame({"key": [], "shard": [], "row": []})
    own_sh = {s: np.load(C.OUT / "emb" / "design_set" / f"emb_{s:04d}.npy", mmap_mode="r") for s in own["shard"].unique().to_list()}
    own_pos = {k: (s, r) for k, s, r in own.select(["key", "shard", "row"]).iter_rows()}
    wd = F.index("wd_eva02_mps")
    wd_sh = {s: np.load(C.OUT / "emb" / "wd_eva02_mps" / f"emb_{s:04d}.npy", mmap_mode="r") for s in wd["shard"].unique().to_list()}
    wd_pos = {i: (s, r) for i, s, r in wd.select(["image_id", "shard", "row"]).iter_rows()}
    X, keep = [], []
    for k, iid in lst.select(["key", "image_id"]).iter_rows():
        if k in own_pos:
            s, r = own_pos[k]; X.append(np.asarray(own_sh[s][r], dtype=np.float32)); keep.append(True)
        elif iid is not None and iid in wd_pos:
            s, r = wd_pos[iid]; X.append(np.asarray(wd_sh[s][r], dtype=np.float32)); keep.append(True)
        else:
            keep.append(False)
    lst = lst.filter(pl.Series(keep))
    # background negatives (2026-11-12): without them the contrast is "tagged child" vs "tagged adult" and every ordinary teenage
    # design lands on the child side (Pieck 0.73, Viktoriya 0.79). Ordinary solo single-character posts of the corpus that carry
    # neither a child nor an adult tag, already embedded in the wd_eva02 store, join the negatives: child then means "more
    # childlike than the typical post", which is the question
    import json as _json
    from kazeyomi import db
    spec = importlib.util.spec_from_file_location("design_set", Path(__file__).resolve().parent / "62_design_set.py")
    ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)
    listed = set(lst["key"].to_list())
    bg_rows, bg_X = [], []
    per_char: dict[int, int] = {}
    for r in db.all_rows("SELECT image_id, character_id, local_path, tags_json FROM image WHERE source='danbooru' AND tags_json IS NOT NULL AND local_path IS NOT NULL"):
        if r["image_id"] not in wd_pos or f"db:{r['image_id']}" in listed:
            continue
        tj = _json.loads(r["tags_json"]); general = set((tj.get("general") or "").split())
        gender = ds.usable(general, len((tj.get("character") or "").split()))
        if gender is None or general & (ds.CHILD | ds.PETITE | ds.ADULT):
            continue
        if per_char.get(r["character_id"], 0) >= 3:
            continue
        per_char[r["character_id"]] = per_char.get(r["character_id"], 0) + 1
        s_, r_ = wd_pos[r["image_id"]]
        bg_rows.append({"key": f"bg:{r['image_id']}", "image_id": r["image_id"], "character_id": r["character_id"], "path": r["local_path"], "gender": gender, "origin": "background", "child": False, "petite": False, "adult": False})
        bg_X.append(np.asarray(wd_sh[s_][r_], dtype=np.float32))
    if bg_rows:
        lst = pl.concat([lst, pl.DataFrame(bg_rows)], how="diagonal_relaxed")
        X.extend(bg_X)
    return lst, np.stack(X)


def portrait_rows(wd_idx: pl.DataFrame, single: set[int], focus: set[int]) -> tuple[list[dict], list[tuple[int, int]]]:
    """Option 1 (reviewer, 2026-11-13): AniList / MAL portraits (anime screenshots, the domain the tag model had never seen) labelled by
    the stated age, teens included so that a childlike teen is learnt against an ordinary teen, not only a child against an adult:
      childlike  age <= 12; or a teen (13-17 or a middle / high-school stage) whose metadata says childlike (>= 0.5: height, body tags)
      not        age >= 20 with no metadata childlike; or an ordinary teen (metadata 0 and height >= 158 cm or an adult chest)
    Characters of the focus shows are never trained on: they are the reviewer's test set."""
    con = C.ensure_exp_db()
    lp = {cid: json.loads(pj)["extra"] for cid, pj in con.execute("SELECT character_id, payload_json FROM result WHERE experiment='loli_profile'")}
    con.close()
    cids = C.load_json("char_ids"); st = C.load_json("char_structured"); height = dict(zip(cids, st["height_cm"]))
    rows, pos = [], []
    for iid, cid, s_, r_ in wd_idx.filter(pl.col("source").is_in(["anilist", "mal"])).select(["image_id", "character_id", "shard", "row"]).iter_rows():
        if iid not in single or cid in focus or cid not in lp:
            continue
        x = lp[cid]; age = x.get("age"); meta = x.get("childlike_meta") or 0.0; h = height.get(cid); stage = x.get("stage") or ""
        teen = (age is not None and 13 <= age <= 17) or (age is None and stage in ("middle school", "high school"))
        if (age is not None and age <= 12) or (teen and meta >= 0.5):
            lab = "child"
        elif (age is not None and age >= 20 and meta < 0.2) or (teen and meta == 0 and ((h is not None and h >= 158) or x.get("adult_body"))):
            lab = "adult"
        else:
            continue
        rows.append({"key": f"pt:{iid}", "image_id": iid, "character_id": cid, "path": "", "gender": x.get("presented") or "female", "origin": "portrait",
                     "child": lab == "child", "petite": False, "adult": lab == "adult", "teen": bool(teen)})
        pos.append((s_, r_))
    return rows, pos


def main() -> None:
    import argparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold as StratifiedKFold  # folds by character: a character's images never sit on both sides

    ap = argparse.ArgumentParser()
    ap.add_argument("--portraits", action="store_true", help="option 1: add the AniList / MAL portrait set labelled by age (teens included)")
    ap.add_argument("--illustrations", action="store_true", help="option 2: score on the character's solo Danbooru posts too (64_embed_solo.py)")
    ap.add_argument("--out", default="design_image", help="output name (json) under data/scratch/dere")
    a = ap.parse_args()
    lst, X = load_training()
    lst = lst.with_columns(pl.lit(False).alias("teen")) if "teen" not in lst.columns else lst
    focus = set(C.focus_characters(include_contrast=True))
    if a.portraits:
        wd = F.index("wd_eva02_mps").filter(pl.col("kind") == "official_art")
        pc0 = pl.concat([pl.read_parquet(p_) for p_ in sorted((C.OUT / "parts_ccip").glob("index_*.parquet"))])
        single0 = {iid for iid, bx in pc0.select(["image_id", "boxes"]).iter_rows() if (json.loads(bx).get("n_faces") or 0) == 1}
        prow, ppos = portrait_rows(wd, single0, focus)
        shp = {s_: np.load(C.OUT / "emb" / "wd_eva02_mps" / f"emb_{s_:04d}.npy", mmap_mode="r") for s_ in {q for q, _ in ppos}}
        Xp = np.stack([np.asarray(shp[s_][r_], dtype=np.float32) for s_, r_ in ppos])
        lst = pl.concat([lst, pl.DataFrame(prow)], how="diagonal_relaxed"); X = np.vstack([X, Xp])
        C.log("portrait set: %d images (%s); focus-show characters held out: %d", len(prow), {f"{g}/{'child' if c_ else 'adult'}{'/teen' if t_ else ''}": n for g, c_, t_, n in pl.DataFrame(prow).group_by(["gender", "child", "teen"]).len().iter_rows()}, len(focus))
    groups = np.array([str(c_) if c_ is not None else k_ for c_, k_ in zip(lst["character_id"].to_list(), lst["key"].to_list())])
    teen_col = lst["teen"].fill_null(False).to_numpy()
    C.log("training set: %d images with embeddings (%s)", lst.height, {f"{g}/{o}": n for g, o, n in lst.group_by(["gender", "origin"]).len().iter_rows()})
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    spec = importlib.util.spec_from_file_location("ev_image", Path(__file__).resolve().parent / "12_evidence_image.py")
    img = importlib.util.module_from_spec(spec); spec.loader.exec_module(img)
    cids = C.load_json("char_ids")
    ip = C.OUT / "parts_ccip" / "identity.parquet"
    verified = set(pl.read_parquet(ip).filter(pl.col("matched") == "matched")["image_id"].to_list()) if ip.exists() else None
    per = img.per_image_embeddings(cids, verified)  # unit-normalised; re-scale below
    # per_image_embeddings normalises rows; recover raw scale from the store for the model (trained on raw pre-logits)
    idx = F.index("wd_eva02_mps").filter(pl.col("kind") == "official_art")
    if verified is not None:
        idx = idx.filter(pl.col("image_id").is_in(list(verified)))
    sh = {s: np.load(C.OUT / "emb" / "wd_eva02_mps" / f"emb_{s:04d}.npy", mmap_mode="r") for s in idx["shard"].unique().to_list()}
    # one character per image on the scoring side too (reviewer): only images where the face detector found a single face;
    # Bondrewd's three "verified" official pictures were full-cast lineup sheets and scored as the children in them
    pc = pl.concat([pl.read_parquet(p) for p in sorted((C.OUT / "parts_ccip").glob("index_*.parquet"))])
    single = {iid for iid, bx in pc.select(["image_id", "boxes"]).iter_rows() if (json.loads(bx).get("n_faces") or 0) <= 1}
    idx = idx.filter(pl.col("image_id").is_in(list(single)))
    raw: dict[int, list[np.ndarray]] = {}
    for cid, s, r in idx.select(["character_id", "shard", "row"]).iter_rows():
        raw.setdefault(cid, []).append(np.asarray(sh[s][r], dtype=np.float32))
    con = C.ensure_exp_db()
    pres = {cid: json.loads(pj)["extra"].get("presented") for cid, pj in con.execute("SELECT character_id, payload_json FROM result WHERE experiment='loli_profile'")}
    con.close()
    out: dict = {"_meta": {}}
    models: dict[tuple[str, str], LogisticRegression] = {}
    gender_col = lst["gender"].to_numpy(); origin = lst["origin"].to_numpy()
    for g in ("female", "male"):
        for target in (("loli", "child", "petite") if g == "female" else ("loli", "child")):
            if target == "loli":
                # the whole aspect (reviewer, 2026-11-12): the fandom's own loli / shota tag on safe-rated solo posts (Safebooru), which a
                # direct model separates from the background at AUC 0.96 while child + petite reach 0.88 on the same posts
                pos = (origin == "safebooru") & (gender_col == g)
            else:
                pos = lst[target].to_numpy() & (gender_col == g) & (origin != "safebooru")
            neg = (lst["adult"].to_numpy() | (origin == "background")) & (gender_col == g) & ~lst["child"].to_numpy() & ~lst["petite"].to_numpy() & (origin != "safebooru")
            sel = np.flatnonzero(pos | neg); y = pos[sel].astype(int)
            if y.sum() < 40 or (1 - y).sum() < 50:
                C.log("%s/%s: too few labels", g, target); continue
            best = None
            for Cval in (0.01, 0.03, 0.1):
                oof = np.zeros(len(sel))
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(sel, y, groups[sel]):
                    clf = LogisticRegression(C=Cval, max_iter=3000, class_weight="balanced").fit(Xs[sel[tr]], y[tr])
                    oof[te] = clf.predict_proba(Xs[sel[te]])[:, 1]
                auc = float(roc_auc_score(y, oof))
                if best is None or auc > best[0]:
                    best = (auc, Cval, oof)
            auc, Cval, oof = best
            if target == "child":
                o_ = origin[sel]
                for name_, m_ in (("portraits", o_ == "portrait"), ("portrait teens (childlike vs ordinary)", (o_ == "portrait") & teen_col[sel]), ("portrait adults vs children", (o_ == "portrait") & ~teen_col[sel])):
                    if m_.sum() and len(set(y[m_])) == 2:
                        C.log("%s/child out-of-fold on %s: AUC %.3f (%d positives, %d negatives); negatives above 0.5: %.0f%%", g, name_, roc_auc_score(y[m_], oof[m_]), int(y[m_].sum()), int((1 - y[m_]).sum()), 100 * float((oof[m_][y[m_] == 0] >= 0.5).mean()))
            # generalisation: positives of one origin held out entirely (fetched posts are other shows' characters), negatives split
            gen = {}
            o = origin[sel]
            for held in ("fetched", "corpus"):
                te = np.flatnonzero((o == held) | ((y == 0) & (np.arange(len(sel)) % 5 == 0)))
                tr = np.setdiff1d(np.arange(len(sel)), te)
                if len(set(y[te])) == 2 and len(set(y[tr])) == 2 and (y[te] == 1).sum() >= 50:
                    clf = LogisticRegression(C=Cval, max_iter=3000, class_weight="balanced").fit(Xs[sel[tr]], y[tr])
                    gen[f"positives of {held} held out"] = round(float(roc_auc_score(y[te], clf.predict_proba(Xs[sel[te]])[:, 1])), 3)
            clf = LogisticRegression(C=Cval, max_iter=3000, class_weight="balanced").fit(Xs[sel], y)
            models[(g, target)] = clf
            # the whole-aspect check: safe-rated Safebooru posts tagged loli (girls) / shota (boys), never trained on, against the
            # background posts of the same gender
            sb = np.flatnonzero((origin == "safebooru") & (gender_col == g)); bg = np.flatnonzero((origin == "background") & (gender_col == g))
            if len(sb) >= 30 and target != "loli":
                p_sb = clf.predict_proba(Xs[sb])[:, 1]; p_bg = clf.predict_proba(Xs[bg])[:, 1]
                auc_sb = float(roc_auc_score(np.r_[np.ones(len(sb)), np.zeros(len(bg))], np.r_[p_sb, p_bg]))
                gen[f"safebooru {'loli' if g == 'female' else 'shota'} vs background"] = round(auc_sb, 3)
                gen[f"safebooru share p>=0.5"] = round(float((p_sb >= 0.5).mean()), 3)
                C.log("%s/%s: Safebooru %s-tagged safe posts (%d, untrained) vs background: AUC %.3f, %.0f%% above 0.5 (median p %.2f)", g, target, "loli" if g == "female" else "shota", len(sb), auc_sb, 100 * (p_sb >= 0.5).mean(), float(np.median(p_sb)))
            out["_meta"][f"{g}/{target}"] = {"auc_oof": round(auc, 3), "C": Cval, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "cross_origin_auc": gen, "reliability": round(max(0.0, 2 * (auc - 0.5)), 3)}
            C.log("%s/%s: AUC %.3f (C=%g) on %d positives / %d negatives; cross-origin %s", g, target, auc, Cval, y.sum(), (1 - y).sum(), gen)
    # option 2: the character's solo Danbooru posts (illustrations: the training domain), from the wd_eva02 store (fan_art) and 64's store
    illus: dict[int, list[np.ndarray]] = {}
    if a.illustrations:
        from kazeyomi import db as _db
        solo_ok = set()
        for r_ in _db.all_rows("SELECT image_id, tags_json FROM image WHERE source='danbooru' AND tags_json IS NOT NULL"):
            tj = json.loads(r_["tags_json"])
            if "solo" in set((tj.get("general") or "").split()) and len((tj.get("character") or "").split()) <= 1:
                solo_ok.add(r_["image_id"])
        fa = F.index("wd_eva02_mps").filter((pl.col("kind") == "fan_art") & pl.col("image_id").is_in(list(solo_ok)))
        shf = {s_: np.load(C.OUT / "emb" / "wd_eva02_mps" / f"emb_{s_:04d}.npy", mmap_mode="r") for s_ in fa["shard"].unique().to_list()}
        for cid, s_, r_ in fa.select(["character_id", "shard", "row"]).iter_rows():
            illus.setdefault(cid, []).append(np.asarray(shf[s_][r_], dtype=np.float32))
        d64 = C.OUT / "emb" / "danbooru_solo"
        for ip_ in sorted(d64.glob("index_*.parquet")):
            ix = pl.read_parquet(ip_); E_ = np.load(d64 / f"emb_{ix['shard'][0]:04d}.npy", mmap_mode="r")
            for cid, r_ in ix.select(["character_id", "row"]).iter_rows():
                illus.setdefault(cid, []).append(np.asarray(E_[r_], dtype=np.float32))
        C.log("illustrations: %d characters with solo posts (%d images)", len(illus), sum(len(v) for v in illus.values()))
    names = C.names(cids)
    for cid in cids:
        E_off = raw.get(cid) or []; E_ill = illus.get(cid) or []
        # illustrations lead when there are at least 3 (the model's own domain), the official art otherwise
        E = E_ill if len(E_ill) >= 3 else (E_off + E_ill)
        if not E:
            continue
        g = pres.get(cid) or "female"
        Es = (np.stack(E) - mu) / sd
        rec = {"n": len(E), "n_official": len(E_off), "n_illustrations": len(E_ill), "basis": "illustrations" if len(E_ill) >= 3 else "official art"}
        for target in ("loli", "child", "petite"):
            m = models.get((g, target))
            if m is None:
                rec[target] = None; continue
            p = m.predict_proba(Es)[:, 1]
            rec[target] = round(float(p.mean()), 4)
            if target == "child":
                rec["agree"] = round(float((p >= 0.5).mean()), 3)
        rec["gender"] = g
        rec["agree_n"] = int(len(E))
        out[str(cid)] = rec
    out["_meta"]["_build"] = {"portraits": a.portraits, "illustrations": a.illustrations}
    (C.OUT / f"{a.out}.json").write_text(json.dumps(out))
    watch = ["Kagami Hiiragi", "Satone Shichimiya", "Konata Izumi", "Tsukasa Hiiragi", "Minami Iwasaki", "Miyuki Takara", "Faputa", "Nanachi", "Riko", "Reg", "Ouzen", "Bondrewd", "Muten Roushi", "Carla Yeager", "Hinata Hyuuga", "Mikasa Ackerman", "Komaro Michinoku", "Rikka Takanashi", "Milim Nava", "Krista Lenz", "Tanya Degurechaff", "Kuririn", "Erwin Smith", "Shinobu Oshino", "Madoka Kaname", "Goten Son", "Levi", "Noko Shikanoko", "Umaru Doma", "Gabi Braun", "Pieck Finger", "Viktoriya Serebryakov", "Lunch", "Tenten", "Akamaru", "Ranga"]
    inv = {v: k for k, v in names.items()}
    C.log("watch (loli / child / petite / agree / n): %s", {n: (out[str(inv[n])].get("loli"), out[str(inv[n])]["child"], out[str(inv[n])].get("petite"), out[str(inv[n])].get("agree"), out[str(inv[n])]["n"]) for n in watch if n in inv and str(inv[n]) in out})
    C.log("%s.json: %d characters scored", a.out, len(out) - 1)


if __name__ == "__main__":
    main()
