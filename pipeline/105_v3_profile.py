"""Loli / shota model v3, step 6: the profile with uncertainty (B), new text evidence (C), the v3 image model (D, E).

The rules are v2's (60_loli.py, frozen; copied here, the frozen file is untouched), with these changes:
  C  height / age: the wiki infobox fills a missing bio height / age (103_v3_text.py); text evidence about looks = NLI on bio and
     wiki Appearance sentences, PAIRED statements (net = entailment of the child side minus the adult side):
       text_child = max(child_look, 0.8 * small_body) nets, added like v2's petite cue but graded (0.4 * text_child); young_for_age is
       recorded only (its two sides rise together: Spearman 0.72);
       "is a child" >= 0.8 (net) counts as a child cue, "is an adult" >= 0.8 as an adult role; "has large breasts" >= 0.8 is an adult
       chest like the large_breasts tag. v2's regular-expression cues stay (the stronger of the two counts).
  D/E the image term reads the v3 image model (104_v3_image.py: identity-checked official art + screenshots + solo illustrations,
     domain-weighted trimmed mean, tagger features); its reliability is 2 * (portrait OOF AUC on the TRAINING split - 0.5). v2's
     image-count weight uses the domain-weighted image count.
  B  the image term is computed for each of the 50 bootstrap draws and the verdict rules run per draw:
       p_verdict = share of draws in which a type reaches 0.2 (the verdict threshold of v2), childlike_lo / _hi = 10 / 90%;
       state = loli / shota (p_verdict >= 0.5) | adult design | uncertain (0.2 <= p_verdict < 0.5) | no evidence (no image, height,
       age, stage, text or cue: v2 called these non-loli) | non-humanoid (the tagger reads no_humans / animal on the
       character's pictures: mascots, animals, robots).
Validation (reviewer: leave things out): --mask-holdout-wiki drops every wiki input (infobox, Appearance sentences) for the held-out
characters, so 106_v3_eval.py can use their wiki age / height / appearance text as references the model never saw.
Output: experiment loli_profile_v3 (or --exp NAME); fields of v2 plus p_verdict, state, childlike_lo / _hi, text evidence lines.

usage: uv run python pipeline/105_v3_profile.py [--mask-holdout-wiki --exp loli_profile_v3_eval]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import db  # noqa: E402

HERE = Path(__file__).resolve().parent
V3 = C.OUT / "loli_v3"
_s = importlib.util.spec_from_file_location("l60", HERE / "60_loli.py"); L60 = importlib.util.module_from_spec(_s); _s.loader.exec_module(L60)  # type: ignore[union-attr]
clip = L60.clip
RAMP_LO, RAMP_HI = 0.4, 0.8  # v2's settled ramp
MIN_IMAGES = 4


def ramp(p: float) -> float:
    return min(1.0, max(0.0, (p - RAMP_LO) / (RAMP_HI - RAMP_LO)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-holdout-wiki", action="store_true"); ap.add_argument("--exp", default=None)
    a = ap.parse_args()
    exp = a.exp or ("loli_profile_v3_eval" if a.mask_holdout_wiki else "loli_profile_v3")
    cids = C.load_json("char_ids"); pos = {c: i for i, c in enumerate(cids)}
    split = json.loads((V3 / "split.json").read_text()); hold = set(split["holdout"])
    st = C.load_json("char_structured")
    height_bio = np.array([np.nan if v is None else v for v in st["height_cm"]], dtype=float)
    female = np.array([np.nan if v is None else v for v in st["gender_female"]], dtype=float)
    age_bio = np.array([np.nan if v is None else v for v in st["age"]], dtype=float)
    meta = C.load_json("facet_evidence_meta"); facets = meta["facets"]
    H = C.load_array("facet_evidence_high"); Lo = C.load_array("facet_evidence_low")

    def ev(i: int, facet: str, pole: str) -> float:
        return float((H if pole == "high" else Lo)[i, facets.index(facet)]) if facet in facets else 0.0

    con = C.ensure_exp_db()
    age_rows = {r[0]: json.loads(r[1]).get("extra", {}) for r in con.execute("SELECT character_id, payload_json FROM result WHERE experiment='age_profile'")}
    con.close()
    bios = C.bios(cids); names_all = C.names(cids)
    text = json.loads((V3 / "text.json").read_text())
    img = json.loads((V3 / "image.json").read_text()); imeta = img.get("_meta", {})
    dz = np.load(V3 / "image_draws.npz"); drow = {int(c): j for j, c in enumerate(dz["cids"])}
    Dc, Dp = dz["child"], dz["petite"]; ND = Dc.shape[1]
    rel = {k: max(0.0, 2 * ((v.get("auc_oof_portraits") if v.get("auc_oof_portraits") == v.get("auc_oof_portraits") else v.get("auc_oof")) - 0.5)) for k, v in imeta.get("heads", {}).items()}
    # tagger reading over ALL of a character's embedded pictures (also those without a usable face): the non-humanoid check
    tg_all = pl.read_parquet(V3 / "tags.parquet").filter(pl.col("kind") == "official_art").group_by("character_id").agg(
        pl.col("no_humans").mean().alias("no_humans"), pl.col("animal").mean().alias("animal"), pl.len().alias("n")).to_dicts()
    nonhuman = {r["character_id"]: r for r in tg_all}
    PARENT_OF = re.compile(r"\b([A-Z][\w'-]{2,})(?:'s|’s) (?:mother|father|wife|husband|grandmother|grandfather|widow|widower)\b")
    GENERIC_NAME = re.compile(r"\b(no Haha|no Chichi|no Ojii-?san|no Obaa-?san|no Tsuma|no Otto|no Oya|no Sofu|no Sobo|Grandfather|Grandmother|'s Mother|'s Father|'s Wife|'s Husband|Civilian|Soldier|Villager|Narrator)\b", re.I)
    NONHUMAN_OR_ADULT = {"animal": 0.1, "no_humans": 0.1, "old_man": 0.1, "old_woman": 0.1, "mature_female": 0.1, "breasts": 0.3, "large_breasts": 0.1, "medium_breasts": 0.15, "muscular": 0.2, "muscular_female": 0.1, "facial_hair": 0.1, "beard": 0.1}
    DESIGN_TAGS, FACE_TAGS, DESIGN_TAGS_M = L60.DESIGN_TAGS, L60.FACE_TAGS, L60.DESIGN_TAGS_M
    ANCIENT, GOTH = L60.ANCIENT, L60.GOTH
    solo: dict[int, dict[str, float]] = {}; n_solo: dict[int, int] = {}
    design_want = set(DESIGN_TAGS) | set(FACE_TAGS) | set(DESIGN_TAGS_M) | {"breasts", "oppai_loli", "1girl", "1boy"}
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT character_id, tags_json FROM image WHERE source='danbooru' AND tags_json IS NOT NULL AND character_id IN ({q})", tuple(chunk)):
            try:
                g = set((json.loads(r["tags_json"]).get("general") or "").split())
            except json.JSONDecodeError:
                continue
            if "solo" not in g:
                continue
            n_solo[r["character_id"]] = n_solo.get(r["character_id"], 0) + 1
            d = solo.setdefault(r["character_id"], {})
            for t in design_want & g:
                d[t] = d.get(t, 0.0) + 1.0
    for cid, d in solo.items():
        for t in d:
            d[t] = round(d[t] / n_solo[cid], 4)
    tags: dict[int, dict[str, float]] = {}
    want = set(DESIGN_TAGS) | set(FACE_TAGS) | set(ANCIENT) | set(GOTH) | set(L60.FEM_TAGS) | set(L60.MASC_TAGS_OLD) | set(DESIGN_TAGS_M) | {"oppai_loli", "mesugaki", "breasts"} | set(NONHUMAN_OR_ADULT)
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk)); tq = ",".join("?" * len(want))
        for r in db.all_rows(f"SELECT character_id, tag, weight FROM character_tag WHERE source='danbooru' AND character_id IN ({q}) AND tag IN ({tq})", tuple(chunk) + tuple(sorted(want))):
            tags.setdefault(r["character_id"], {})[r["tag"]] = float(r["weight"])

    out: dict[int, dict] = {}
    states: dict[str, int] = {}
    for cid in cids:
        i = pos[cid]; tg = tags.get(cid, {}); ap0 = age_rows.get(cid, {})
        text0 = " ".join(bios.get(cid, {}).values())
        tx = text.get(str(cid)) or {}
        masked = a.mask_holdout_wiki and cid in hold
        ib = {} if masked else (tx.get("infobox") or {})
        nli = tx.get("nli") or {}

        def net(name: str) -> float:  # child side minus adult side, from the sources this run may read
            r = nli.get(name) or {}
            p_, n_ = (r.get("pos_bio", 0.0), r.get("neg_bio", 0.0)) if masked else (r.get("pos", 0.0), r.get("neg", 0.0))
            return float(p_ - n_)

        ev_lines: list[str] = []
        # ---- presentation (v2, unchanged)
        rec = "female" if female[i] == 1.0 else "male" if female[i] == 0.0 else "unknown"
        p_fem = {"female": 1.0, "male": 0.0}.get(rec, 0.5); gender_basis = rec if rec != "unknown" else "default"
        if rec == "unknown":
            nf, nm = len(L60.PRON_F.findall(text0)), len(L60.PRON_M.findall(text0)); sd = solo.get(cid, {}); ns = n_solo.get(cid, 0)
            if nf + nm >= 3 and max(nf, nm) / (nf + nm) >= 0.75:
                p_fem = 1.0 if nf > nm else 0.0; gender_basis = "bio pronouns"
            elif ns >= 3 and max(sd.get("1girl", 0.0), sd.get("1boy", 0.0)) >= 0.7:
                p_fem = 1.0 if sd.get("1girl", 0.0) > sd.get("1boy", 0.0) else 0.0; gender_basis = "danbooru 1girl/1boy"
        if rec != "female":
            fem_t = sum(w * min(1.0, tg.get(t, 0.0) / 0.3) for t, w in L60.FEM_TAGS.items())
            p_fem = clip(p_fem + fem_t + (0.3 if fem_t >= 0.1 and L60.FEM_CUES.search(text0) else 0.0))
        if rec != "male":
            masc_t = sum(w * min(1.0, tg.get(t, 0.0) / 0.3) for t, w in L60.MASC_TAGS.items())
            p_fem = clip(p_fem - masc_t - (0.3 if masc_t >= 0.1 and L60.MASC_CUES.search(text0) else 0.0))
        presented = "female" if p_fem >= 0.5 else "male"; crossing = rec != "unknown" and presented != rec
        dtags = DESIGN_TAGS if presented == "female" else DESIGN_TAGS_M
        ci_pre = img.get(str(cid)) or {}
        n_eff_pre = sum(min(n_, 4) for n_ in (ci_pre.get("n") or {}).values())
        if n_solo.get(cid, 0) >= 3:
            dt = solo.get(cid, {}); src_note = f"of {n_solo[cid]} solo posts"
        elif n_eff_pre >= MIN_IMAGES:
            # v3: with >= 4 identity-checked pictures the image model replaces v2's all-post fallback, whose tags leak from group pictures
            # (Carla Yeager: "child" on 14% of her posts = the pictures with young Eren); body-veto tags are still read below
            dt = {t: 0.5 * v for t, v in tg.items() if t in design_want and DESIGN_TAGS.get(t, DESIGN_TAGS_M.get(t, 0)) < 0}; src_note = "of all posts (adult-side tags only: images replace the rest)"
        else:
            dt = {t: 0.5 * v for t, v in tg.items() if t in design_want}; src_note = "of all posts (few solo pictures, halved)"
        design = sum(w * dt.get(t, 0.0) for t, w in dtags.items())
        for t, w in dtags.items():
            if dt.get(t):
                ev_lines.append(f"tag {t} {100 * dt[t]:.0f}% {src_note} ({'+' if w > 0 else '-'})")
        # ---- height and age: bio first, the wiki infobox fills a gap (C)
        h = height_bio[i]; h_src = "bio"
        if np.isnan(h) and ib.get("wiki_height_cm"):
            h = float(ib["wiki_height_cm"]); h_src = "wiki"
        hpart = 0.0
        if not np.isnan(h):
            hpart = 0.6 if h < 140 else 0.35 if h < 150 else 0.1 if h < 155 else -0.4 if h > 160 else 0.0
            ev_lines.append(f"height {h:.0f} cm ({h_src})")
        childlike0 = clip(1.6 * design + hpart)
        cue_m = L60.CHILD_CUES.search(text0)
        is_child_txt, is_adult_txt = net("is_child") >= 0.8, net("is_child") <= -0.8
        _age_known = ap0.get("age") if ap0.get("age") is not None else (None if np.isnan(age_bio[i]) else float(age_bio[i]))
        if _age_known is not None and _age_known >= 13:  # a stated teen / adult age outranks an NLI "is a child" sentence
            is_child_txt = False
        child_cue = bool(cue_m) or is_child_txt
        if cue_m:
            ev_lines.append(f"bio child cue: '{cue_m.group(0)}'")
        if is_child_txt and not cue_m:
            r_ = nli.get("is_child") or {}
            ev_lines.append(f"text: is a child (NLI {r_.get('pos', 0):.2f}): '{(r_.get('pos_text') or '')[:120]}'")
        face = clip(1.6 * sum(w * dt.get(t, 0.0) for t, w in FACE_TAGS.items()) + hpart)
        age = ap0.get("age") if ap0.get("age") is not None else (None if np.isnan(age_bio[i]) else float(age_bio[i]))
        age_src = "bio"
        if age is None and ib.get("wiki_age_min") is not None and ib["wiki_age_min"] < 100000:
            age = float(ib["wiki_age_min"]); age_src = "wiki"
        stage = ap0.get("stage") or ""; roles = ap0.get("roles") or {}
        student = any(s in stage for s in ("elementary", "middle", "high", "university"))
        own_toks = C.name_tokens(names_all.get(cid, ""))
        parent_of_other = any(m.group(1) not in own_toks for m in PARENT_OF.finditer(text0 or "")) or bool(GENERIC_NAME.search(names_all.get(cid, "") or ""))
        adult_role = ((any(r in roles for r in ("teacher", "mother", "boss", "mentor", "office")) or parent_of_other) and not student) or (is_adult_txt and not student)
        if parent_of_other:
            ev_lines.append("bio: parent / spouse of a named cast member")
        if is_adult_txt:
            ev_lines.append(f"text: is an adult (NLI {(nli.get('is_child') or {}).get('neg', 0):.2f})")
        if age is not None:
            ev_lines.append(f"age {age:g} ({age_src})")
        if stage:
            ev_lines.append(f"stage {stage}")
        ancient = clip(sum(w * min(1.0, tg.get(t, 0.0) / 0.3) for t, w in ANCIENT.items()))
        chest_txt = net("flat_chest") <= -0.8  # "has large breasts" over "is flat-chested"
        adult_chest = dt.get("large_breasts", 0.0) >= 0.2 or dt.get("mature_female", 0.0) >= 0.2 or chest_txt
        adult_body = (not np.isnan(h) and h >= 155) or adult_chest
        if age is not None:
            is_child_age, is_teen, is_adult = age <= 12, 13 <= age <= 17, 18 <= age < 100
        else:
            is_child_age = (stage == "elementary school" and not adult_body) or (not stage and child_cue and not adult_body)
            is_teen = ("middle" in stage or "high" in stage or stage == "student"); is_adult = adult_role
        if child_cue and not is_adult and not adult_body:
            childlike0 = clip(childlike0 + 0.3)
        veto_tags = [t for t, thr in NONHUMAN_OR_ADULT.items() if tg.get(t, 0.0) >= thr]
        nh = nonhuman.get(cid)
        tagger_nh = max(nh["no_humans"], nh["animal"]) if nh and nh["n"] >= 1 else 0.0
        # the tagger on the official pictures decides; Danbooru post tags only confirm it (a girl often drawn with her cat has "animal"
        # on many posts but is human)
        is_nonhuman = tagger_nh >= 0.5 or tg.get("no_humans", 0.0) >= 0.3 or (tagger_nh >= 0.25 and max(tg.get("animal", 0.0), tg.get("no_humans", 0.0)) >= 0.1)
        # one veto set for the image AND the text term (v2's image vetoes): animal / elderly / adult chest or build tags, parent of a named
        # cast member, a stated height of 160 cm or more, non-humanoid
        vetoed = bool(veto_tags) or parent_of_other or is_nonhuman or adult_chest or (not np.isnan(h) and h >= 160)
        pm = L60.PETITE_CUES.search(text0 or "")
        # young_for_age is recorded but not used: its two sides rise together (pos / neg Spearman 0.72, 103's echo check), i.e. it
        # reads "the sentence is about age", not "looks younger"
        # body size alone is not a child design (Levi "is short", a "small chest"): small_body only refines a child reading (child_look,
        # a child height or cue), as v2's petite image model refines its child model
        cl_net, sb_net = net("child_look"), net("small_body")
        support = cl_net >= 0.3 or hpart > 0 or child_cue
        tc = clip(max(cl_net, 0.8 * sb_net if support else 0.0))
        text_adult = clip(max(-cl_net, -0.8 * sb_net))
        txt_lift = max(0.3 if pm else 0.0, 0.4 * clip(cl_net) + (0.2 * clip(sb_net) if support else 0.0))
        if txt_lift > 0 and not child_cue and not vetoed:
            childlike0 = clip(childlike0 + txt_lift)
            if pm:
                ev_lines.append(f"bio petite cue: '{pm.group(0)}'")
            if tc > 0:
                best = max(("child_look", "small_body"), key=lambda n_: (nli.get(n_) or {}).get("pos", 0))
                r_ = nli.get(best) or {}
                ev_lines.append(f"text looks: {best} net {net(best):+.2f} ({r_.get('pos_src')}): '{(r_.get('pos_text') or '')[:140]}'")
        childlike_meta = childlike0
        # ---- image term per bootstrap draw (D/E + B)
        ci = img.get(str(cid)); j = drow.get(cid)
        img_ok = ci is not None and j is not None and not vetoed
        n_eff = sum(min(n_, 4) for n_ in (ci or {}).get("n", {}).values()) if ci else 0
        w_n = min(1.0, n_eff / MIN_IMAGES)
        rc, rp = rel.get(f"{presented}/child", 0.0), rel.get(f"{presented}/petite", 0.0)
        child_floor = (0.8 if age is not None else 0.6) if is_child_age else 0.0
        mat_hi, mat_lo, wit_hi = ev(i, "maturity", "high"), ev(i, "maturity", "low"), ev(i, "wit", "high")
        smug, mis, cru, flirt = ev(i, "smugness", "high"), ev(i, "mischief", "high"), ev(i, "cruelty", "high"), ev(i, "flirtation", "high")
        brat = clip(smug * (0.5 + 0.5 * max(mis, flirt, mat_lo, cru)) + 0.3 * mis + 0.2 * flirt)
        unknown_age = age is None and not stage and not adult_role and not child_cue

        if is_nonhuman:
            childlike0 = 0.0; child_cue = False; is_child_age = False; child_floor = 0.0

        def finish(p_child: float | None, p_pet: float | None) -> tuple[float, dict]:
            cl = childlike0
            if img_ok and p_child is not None and not np.isnan(p_child):
                pp = 0.0 if (p_pet is None or np.isnan(p_pet)) else p_pet
                lift = w_n * max(rc * ramp(p_child), 0.6 * rp * ramp(pp) * ramp(p_child))
                if lift > 0:
                    cl = clip(cl + lift * (1 - cl))
            young = max(cl, 1.0 if is_child_age else 0.0)
            if presented == "female":
                ty = {"true_loli": max(cl, child_floor) * (1.0 if is_child_age else 0.0),
                      "teen_loli": cl * (1.0 if is_teen and not is_child_age else 0.0),
                      "legal_loli": cl * (1.0 if is_adult and not is_teen and not is_child_age else 0.0),
                      "unknown_age_loli": cl * (1.0 if unknown_age else 0.0),
                      "hundred_year": cl * (1.0 if (age is not None and age >= 100) else ancient),
                      "goth_loli": clip(sum(w * min(1.0, tg.get(t, 0.0) / 0.3) for t, w in GOTH.items())) * min(1.0, cl / 0.3),  # v3: gothic dress on a childlike design only (v2 fired on any goth outfit: Lucy Montgomery, 165 cm)
                      "oppai_loli": clip(face * (min(1.0, dt.get("large_breasts", 0.0) / 0.3) + 0.5 * min(1.0, dt.get("breasts", 0.0) / 0.5)) + 2.0 * tg.get("oppai_loli", 0.0))}
                ty["loli_baba"] = clip(ty["hundred_year"] * max(mat_hi, 0.5 * ancient))
                ty["adult_mind"] = clip(cl * (0.0 if is_adult else 1.0) * max(mat_hi, wit_hi) * (1.0 - 0.5 * mat_lo))
                ty["mesugaki"] = clip(young * brat + 2.0 * tg.get("mesugaki", 0.0))
            else:
                ty = {"true_shota": max(cl, child_floor) * (1.0 if is_child_age else 0.0),
                      "teen_shota": cl * (1.0 if is_teen and not is_child_age else 0.0),
                      "legal_shota": cl * (1.0 if is_adult and not is_teen and not is_child_age else 0.0),
                      "unknown_age_shota": cl * (1.0 if unknown_age else 0.0),
                      "hundred_year": cl * (1.0 if (age is not None and age >= 100) else ancient)}
                ty["adult_mind"] = clip(cl * (0.0 if is_adult else 1.0) * max(mat_hi, wit_hi) * (1.0 - 0.5 * mat_lo))
                ty["kusogaki"] = clip(young * brat)
            return cl, ty

        cl0, types = finish(ci.get("child") if ci else None, ci.get("petite") if ci else None)
        cls, hits = [], []
        for k in range(ND):
            ck, tk = finish(float(Dc[j, k]) if j is not None else None, float(Dp[j, k]) if j is not None else None)
            cls.append(ck); hits.append(max(tk.values()) >= 0.2)
        p_verdict = float(np.mean(hits)) if hits else float(max(types.values()) >= 0.2)
        types = {k_: round(v, 3) for k_, v in types.items()}
        top = max(types, key=types.get)
        word = "shota" if presented == "male" else "loli"
        any_evidence = bool(tg) or not np.isnan(h) or age is not None or bool(stage) or child_cue or n_eff > 0 or tc > 0 or text_adult > 0
        if is_nonhuman:
            state = "non-humanoid"
        elif not any_evidence:
            state = "no evidence"
        elif p_verdict >= 0.5:
            state = word
        elif p_verdict >= 0.2:
            state = "uncertain"
        else:
            state = "adult design" if (adult_body or is_adult or text_adult >= 0.5 or (ci and (ci.get("child_hi") or 1) < 0.4)) else "non-" + word
        verdict = word if p_verdict >= 0.5 else "non-" + word
        states[state] = states.get(state, 0) + 1
        if ci:
            ev_lines.append(f"image v3: childlike p{ci.get('child') or 0:.2f} ({ci.get('child_lo') or 0:.2f}-{ci.get('child_hi') or 0:.2f}), images {ci.get('n')}"
                            + ("" if img_ok else " (not applied: veto)"))
        if is_nonhuman:
            ev_lines.append(f"tagger: no_humans {nh['no_humans']:.2f}, animal {nh['animal']:.2f} on {nh['n']} pictures")
        out[cid] = {"extra": {"childlike": round(cl0, 3), "childlike_lo": round(float(np.percentile(cls, 10)), 3) if cls else None,
                              "childlike_hi": round(float(np.percentile(cls, 90)), 3) if cls else None, "childlike_meta": round(childlike_meta, 3),
                              "p_verdict": round(p_verdict, 3), "state": state, "verdict": verdict, "top": top if types[top] >= 0.2 else None,
                              "types": types, "adult_body": bool(adult_body), "face": round(face, 3), "age": age, "age_src": age_src if age is not None else None,
                              "height": None if np.isnan(h) else float(h), "height_src": h_src if not np.isnan(h) else None, "stage": stage or None,
                              "ancient": round(ancient, 3), "text_child": round(tc, 3), "text_adult": round(text_adult, 3), "wiki_masked": masked,
                              "evidence": ev_lines[:14], "presented": presented, "p_fem": round(p_fem, 3), "recorded_gender": rec,
                              "gender_basis": gender_basis, "crossing": crossing, "nonhuman": is_nonhuman}}
    C.write_experiment(exp, "signal", {"version": "v3", "ramp": [RAMP_LO, RAMP_HI], "draws": ND, "mask_holdout_wiki": a.mask_holdout_wiki, "reliability": rel},
                       {"note": "loli / shota v3 (2026-11-25): v2 rules + wiki infobox / NLI looks evidence + v3 image model; verdict per bootstrap draw",
                        "states": states}, out)
    C.log("%s: %d characters; states %s", exp, len(out), dict(sorted(states.items(), key=lambda kv: -kv[1])))
    nm = C.names(list(out))
    watch = ["Konata Izumi", "Kagami Hiiragi", "Tsukasa Hiiragi", "Minami Iwasaki", "Riko", "Reg", "Faputa", "Nanachi", "Tanya Degurechaff", "Milim Nava",
             "Shinobu Oshino", "Krista Lenz", "Levi", "Ouzen", "Muten Roushi", "Akamaru", "Happy", "Rikka Takanashi", "Komaru Michinoku", "Gabi Braun"]
    inv = {v: k for k, v in nm.items()}
    for n in watch:
        if n in inv:
            x = out[inv[n]]["extra"]
            C.log("  %-20s %-12s p %.2f childlike %.2f (%.2f-%.2f) top %s", n, x["state"], x["p_verdict"], x["childlike"], x["childlike_lo"] or 0, x["childlike_hi"] or 0, x["top"])


if __name__ == "__main__":
    main()
