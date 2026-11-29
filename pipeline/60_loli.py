"""Loli profile: how child-like a character is DESIGNED (independent of her stated age) and which loli type the design + age
facts + personality evidence point to. Deterministic rules on stored data, no model.

Design (childlike, 0-1): Danbooru tag shares of the character's posts (child, petite, flat_chest, small_breasts; large_breasts and
mature_female count against) plus body height from the bio (< 140 cm strong, < 150 cm moderate, > 160 cm against).
Age facts: numeric age / school stage from 08_age.py (age_profile) and the bio header; ancient races from tags (vampire, elf,
dragon_girl, demon_girl, ...). Personality: fused facet evidence (maturity, wit, smugness, mischief, cruelty).
Types (each 0-1, several can hold at once):
  true_loli        childlike x age <= 12 (or elementary school)
  teen_loli        childlike x age 13-17 (or middle / high school)
  legal_loli       childlike x age >= 18 (or an adult role with no student stage)
  hundred_year     childlike x age >= 100 or an ancient-race tag
  loli_baba        hundred_year x mature, old-soul evidence (maturity+)
  adult_mind       childlike x (age unknown or < 18) x maturity+ and wit+ evidence
  oppai_loli       child-like face/height x large breasts (or the oppai_loli tag)
  goth_loli        lolita_fashion / gothic_lolita tag share (fashion, any body type)
  mesugaki         childlike x smug, mischievous, bratty evidence (smugness+, mischief+, maturity-, cruelty+)
Presentation, not recorded gender, decides the branch: p_fem starts from the recorded gender and moves with Danbooru tags (trap,
crossdressing, androgynous for boys presented as girls; reverse_trap, tomboy for the opposite) and bio cues ("cross-dressing
boy", "mistaken for a girl", ...). Presented-female characters get the loli types above, presented-male characters the shota
types (true_shota, teen_shota, legal_shota, hundred_year, adult_mind, kusogaki = bratty smug boy); `crossing` marks a character
whose presentation differs from the recorded gender (Tan Otori). Output: experiment `loli_profile` (kind signal).

usage: uv run python pipeline/60_loli.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import db  # noqa: E402

DESIGN_TAGS = {"child": 1.2, "petite": 1.0, "flat_chest": 0.8, "small_breasts": 0.3, "large_breasts": -0.6, "huge_breasts": -0.8, "mature_female": -1.0, "curvy": -0.5}
FACE_TAGS = {"child": 1.2, "petite": 1.0}  # for oppai loli: child-like without the chest terms
ANCIENT = {"vampire": 1.0, "elf": 0.6, "dragon_girl": 0.8, "demon_girl": 0.5, "goddess": 0.6, "ghost": 0.5, "youkai": 0.6, "fox_girl": 0.3, "angel": 0.4, "immortal": 1.0}
GOTH = {"gothic_lolita": 1.0, "lolita_fashion": 0.8}
TYPES = ["true_loli", "teen_loli", "legal_loli", "unknown_age_loli", "hundred_year", "loli_baba", "adult_mind", "oppai_loli", "goth_loli", "mesugaki"]
SHOTA_TYPES = ["true_shota", "teen_shota", "legal_shota", "unknown_age_shota", "hundred_year", "adult_mind", "kusogaki"]
FEM_TAGS = {"trap": 0.9, "crossdressing": 0.6, "androgynous": 0.3}  # a recorded boy drawn and read as a girl
MASC_TAGS = {"reverse_trap": 0.8, "crossdressing": 0.4}  # a recorded girl presented as a boy (a tomboy is still a girl: 2026-11-16 audit P2)
MASC_TAGS_OLD = {"reverse_trap": 0.8, "tomboy": 0.4, "crossdressing": 0.4}
FEM_CUES = re.compile(r"cross-?dress|otokonoko|looks like a girl|mistaken for a girl|feminine appearance|dresses as a girl|\btrap\b|femboy|girly boy", re.I)
MASC_CUES = re.compile(r"mistaken for a boy|looks like a boy|dresses as a boy|passes as a boy|disguised as a boy", re.I)
MASC_CUES_OLD = re.compile(r"mistaken for a boy|looks like a boy|dresses as a boy|passes as a boy|disguised as a boy|tomboy|boyish", re.I)
PRON_F = re.compile(r"\b(she|her|hers|herself)\b", re.I)
PRON_M = re.compile(r"\b(he|him|his|himself)\b", re.I)
DESIGN_TAGS_M = {"child": 1.2, "short_male": 0.8, "petite": 0.8}
# 2026-11-10 (reviewer: Riko, age 12, and Reg had no profile; Moegi none): a known child age or a present-tense child cue in the bio
# is design evidence too; the profile is no longer skipped for characters without body tags or height when age / stage / cue exist
# 2026-11-11 (reviewer: Tsukasa Hiiragi, 157 cm, no body tag, "physique is a little smaller than average"): a small-build phrase in
# the bio is design evidence (+0.3 childlike, like the child cue, no floor); "physique is average" is not matched
PETITE_CUES = re.compile(r"\b(?:physique|build|stature|body|frame|figure) (?:is|being|was) (?:a little |a bit |slightly |rather |quite |very |much )?(?:small|smaller than average|petite|short|childlike|child-like)\b|\bpetite\b|\bsmall(?:er)? (?:build|stature|frame|body)\b|\bshort (?:stature|for (?:her|his) age)\b|\bsmall for (?:her|his) age\b|\blooks? (?:much |a lot |far )?younger than (?:she|he|her|his) (?:is|actually is|real age|age)\b|\bchild-?like (?:appearance|looks|build|body|figure)\b", re.I)
CHILD_CUES = re.compile(r"\b(?:is|being|be|appears? to be|appearing to be|resembl(?:es|ing)|looks? like) an? (?:\w+ ){0,2}(?:little|young|small) (?:boy|girl)\b|\b(?:robot|android|cyborg) (?:boy|girl)\b|\b(?:[5-9]|1[0-2])[- ]years?[- ]old\b|\b(?:elementary|primary|grade) school(?:er| student)\b", re.I)


def clip(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None, help="write the profile as experiment loli_profile_v_<name> (a calibration to compare in the sheet) instead of the main loli_profile")
    ap.add_argument("--ramp", type=float, nargs=2, default=None, metavar=("LO", "HI"), help="image-term ramp: p LO -> no lift, p HI -> full lift (main: 0.4 0.8; strict 2p-1 = 0.5 1.0)")
    ap.add_argument("--no-safeguards", action="store_true", help="no image-count weight, petite may lift alone, generic relative names are not adults")
    ap.add_argument("--old-presentation", action="store_true", help="the presentation rule before the 2026-11-16 audit fix (for the before/after comparison)")
    ap.add_argument("--exp", default=None, help="write to this experiment name instead (comparison runs)")
    ap.add_argument("--design-json", default="design_image_v2", help="design model output to read (63 --out); design_image_v2 = portraits + illustrations")
    a = ap.parse_args()
    cids = C.load_json("char_ids")
    pos = {c: i for i, c in enumerate(cids)}
    st = C.load_json("char_structured")
    height = np.array([np.nan if v is None else v for v in st["height_cm"]], dtype=float)
    female = np.array([np.nan if v is None else v for v in st["gender_female"]], dtype=float)
    age_bio = np.array([np.nan if v is None else v for v in st["age"]], dtype=float)
    meta = C.load_json("facet_evidence_meta")
    facets = meta["facets"]
    H = C.load_array("facet_evidence_high")
    Lo = C.load_array("facet_evidence_low")

    def ev(i: int, facet: str, pole: str) -> float:
        if facet not in facets:
            return 0.0
        k = facets.index(facet)
        return float((H if pole == "high" else Lo)[i, k])

    con = C.ensure_exp_db()
    age_rows = {r[0]: json.loads(r[1]).get("extra", {}) for r in con.execute("SELECT character_id, payload_json FROM result WHERE experiment='age_profile'")}
    con.close()
    bios = C.bios(cids)
    names_all = C.names(cids)
    PARENT_OF = re.compile(r"\b([A-Z][\w'-]{2,})(?:'s|\u2019s) (?:mother|father|wife|husband|grandmother|grandfather|widow|widower)\b")
    # 2026-11-11: childlike-design probe on the official art (61_childlike_probe.py); absent on the first run of a chain
    # 2026-11-12: the design model trained on Danbooru post tags (62/63: solo single-character posts, one model per presentation)
    # is the image input; the metadata-trained probe pair (61) stays as a fallback when design_image.json is absent
    # calibration of the image term (2026-11-12): the reviewer asked to try the softer ramp 0.3-0.7; it flagged 686 characters corpus-wide
    # (74 of 1,273 known adults, 182 of 245 known children recovered), mostly minor characters with one or two pictures and the petite
    # model firing alone. Settled on 0.4-0.8 with the two safeguards below: 36 / 1,273 adults, 170 / 245 children (strict 2p-1 had been
    # 28 / 156). One number to move if the reviewer wants it softer or stricter.
    RAMP_LO, RAMP_HI = tuple(a.ramp) if a.ramp else (0.4, 0.8)
    SAFE = not a.no_safeguards
    MIN_IMAGES = 4 if SAFE else 1  # the lift grows with the number of single-face official images (one picture is half a vote)
    GENERIC_NAME = re.compile(r"\b(no Haha|no Chichi|no Ojii-?san|no Obaa-?san|no Tsuma|no Otto|no Oya|no Sofu|no Sobo|Grandfather|Grandmother|'s Mother|'s Father|'s Wife|'s Husband|Civilian|Soldier|Villager|Narrator)\b", re.I)
    dj = C.OUT / f"{a.design_json}.json"
    cj = C.OUT / "childlike_image_combined.json"
    child_img = json.loads(dj.read_text()) if dj.exists() else json.loads(cj.read_text()) if cj.exists() else {}
    design_model = dj.exists()
    NONHUMAN_OR_ADULT = {"animal": 0.1, "no_humans": 0.1, "old_man": 0.1, "old_woman": 0.1, "mature_female": 0.1, "breasts": 0.3, "large_breasts": 0.1, "medium_breasts": 0.15, "muscular": 0.2, "muscular_female": 0.1, "facial_hair": 0.1, "beard": 0.1}
    n_img_term = 0
    # design tags from the character's SOLO Danbooru posts: in group pictures a tag such as "child" may describe someone else
    solo: dict[int, dict[str, float]] = {}
    n_solo: dict[int, int] = {}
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
    want = set(DESIGN_TAGS) | set(FACE_TAGS) | set(ANCIENT) | set(GOTH) | set(FEM_TAGS) | set(MASC_TAGS_OLD) | set(DESIGN_TAGS_M) | {"oppai_loli", "mesugaki", "breasts"} | set(NONHUMAN_OR_ADULT)
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        tq = ",".join("?" * len(want))
        for r in db.all_rows(f"SELECT character_id, tag, weight FROM character_tag WHERE source='danbooru' AND character_id IN ({q}) AND tag IN ({tq})", tuple(chunk) + tuple(sorted(want))):
            tags.setdefault(r["character_id"], {})[r["tag"]] = float(r["weight"])
    out: dict[int, dict] = {}
    counts = {t: 0 for t in TYPES + SHOTA_TYPES}
    n_child = 0
    n_cross = 0
    for cid in cids:
        i = pos[cid]
        tg = tags.get(cid, {})
        ap0 = age_rows.get(cid, {})
        text0 = " ".join(bios.get(cid, {}).values())
        child_cue = bool(CHILD_CUES.search(text0))
        # 2026-11-10 (reviewer): every character gets a profile; a low expression is classified as non-loli, not left out
        no_evidence = not tg and np.isnan(height[i]) and ap0.get("age") is None and np.isnan(age_bio[i]) and not ap0.get("stage") and not child_cue
        ev_lines = []
        # presentation: recorded gender moved by the tags and bio cues of the opposite presentation
        rec = "female" if female[i] == 1.0 else "male" if female[i] == 0.0 else "unknown"
        text = " ".join(bios.get(cid, {}).values())
        p_fem = {"female": 1.0, "male": 0.0}.get(rec, 0.5)
        gender_basis = rec if rec != "unknown" else "default"
        # 2026-11-16 audit fixes (reviewer approved): (P1) an unknown recorded gender is settled by the bio pronouns (>= 3, >= 75%), else
        # by the solo Danbooru posts' 1girl / 1boy tags (>= 3 posts, >= 70%), before the 0.5 default; (P2) a bio cue ("trap" may be an
        # ambush, a crossdressing gag) only supports design tags of the same direction, it never moves presentation on its own; tomboy /
        # boyish never flip a girl to presented-male
        if rec == "unknown" and not a.old_presentation:
            nf, nm = len(PRON_F.findall(text)), len(PRON_M.findall(text))
            sd = solo.get(cid, {}); ns = n_solo.get(cid, 0)
            if nf + nm >= 3 and max(nf, nm) / (nf + nm) >= 0.75:
                p_fem = 1.0 if nf > nm else 0.0; gender_basis = "bio pronouns"
                ev_lines.append(f"gender unknown: bio pronouns she {nf} / he {nm}")
            elif ns >= 3 and max(sd.get("1girl", 0.0), sd.get("1boy", 0.0)) >= 0.7:
                p_fem = 1.0 if sd.get("1girl", 0.0) > sd.get("1boy", 0.0) else 0.0; gender_basis = "danbooru 1girl/1boy"
                ev_lines.append(f"gender unknown: solo posts 1girl {100 * sd.get('1girl', 0):.0f}% / 1boy {100 * sd.get('1boy', 0):.0f}%")
        mtags, mcues = (MASC_TAGS_OLD, MASC_CUES_OLD) if a.old_presentation else (MASC_TAGS, MASC_CUES)
        if rec != "female":
            fem_t = sum(w * min(1.0, tg.get(t, 0.0) / 0.3) for t, w in FEM_TAGS.items()); cue = FEM_CUES.search(text)
            fem = fem_t + ((0.5 if a.old_presentation else 0.3 if fem_t >= 0.1 else 0.0) if cue else 0.0)
            p_fem = clip(p_fem + fem)
            for t in FEM_TAGS:
                if tg.get(t):
                    ev_lines.append(f"tag {t} {100 * tg[t]:.0f}% of posts (presented as a girl)")
            if cue:
                ev_lines.append(f"bio: '{cue.group(0)}'" + ("" if a.old_presentation or fem_t >= 0.1 else " (no design tag backs it: not used)"))
        if rec != "male":
            masc_t = sum(w * min(1.0, tg.get(t, 0.0) / 0.3) for t, w in mtags.items()); cue = mcues.search(text)
            masc = masc_t + ((0.5 if a.old_presentation else 0.3 if masc_t >= 0.1 else 0.0) if cue else 0.0)
            p_fem = clip(p_fem - masc)
            for t in mtags:
                if tg.get(t):
                    ev_lines.append(f"tag {t} {100 * tg[t]:.0f}% of posts (presented as a boy)")
            if cue:
                ev_lines.append(f"bio: '{cue.group(0)}'" + ("" if a.old_presentation or masc_t >= 0.1 else " (no design tag backs it: not used)"))
        presented = "female" if p_fem >= 0.5 else "male"
        crossing = rec != "unknown" and presented != rec
        if crossing:
            n_cross += 1
        dtags = DESIGN_TAGS if presented == "female" else DESIGN_TAGS_M
        if n_solo.get(cid, 0) >= 3:  # solo posts: the tags describe this character
            dt = solo.get(cid, {})
            src_note = f"of {n_solo[cid]} solo posts"
        else:  # too few solo posts: all-post shares, discounted because group pictures leak other characters' tags
            dt = {t: 0.5 * v for t, v in tg.items() if t in design_want}
            src_note = "of all posts (few solo pictures, halved)"
        design = sum(w * dt.get(t, 0.0) for t, w in dtags.items())
        for t, w in dtags.items():
            if dt.get(t):
                ev_lines.append(f"tag {t} {100 * dt[t]:.0f}% {src_note} ({'+' if w > 0 else '-'})")
        hpart = 0.0
        h = height[i]
        if not np.isnan(h):
            hpart = 0.6 if h < 140 else 0.35 if h < 150 else 0.1 if h < 155 else -0.4 if h > 160 else 0.0
            ev_lines.append(f"height {h:.0f} cm")
        childlike = clip(1.6 * design + hpart)
        if child_cue:
            ev_lines.append(f"bio child cue: '{CHILD_CUES.search(text0).group(0)}'")
        face = clip(1.6 * sum(w * dt.get(t, 0.0) for t, w in FACE_TAGS.items()) + hpart)
        ap = age_rows.get(cid, {})
        age = ap.get("age") if ap.get("age") is not None else (None if np.isnan(age_bio[i]) else float(age_bio[i]))
        stage = ap.get("stage") or ""
        roles = ap.get("roles") or {}
        student = any(s in stage for s in ("elementary", "middle", "high", "university"))
        # "Eren's mother" (Carla Yeager): a family role towards ANOTHER named character makes an adult; the character's own parents do not count
        own_toks = C.name_tokens(names_all.get(cid, ""))
        parent_of_other = any(m.group(1) not in own_toks for m in PARENT_OF.finditer(text0 or "")) or (SAFE and bool(GENERIC_NAME.search(names_all.get(cid, "") or "")))  # "Kenny no Ojii-san", "Mikasa no Haha", "Paradis Civilian": generic relatives and extras are adults
        adult_role = (any(r in roles for r in ("teacher", "mother", "boss", "mentor", "office")) or parent_of_other) and not student
        if parent_of_other:
            ev_lines.append("bio: parent / spouse of a named cast member")
        if age is not None:
            ev_lines.append(f"age {age:g}")
        if stage:
            ev_lines.append(f"stage {stage}")
        ancient = clip(sum(w * min(1.0, tg.get(t, 0.0) / 0.3) for t, w in ANCIENT.items()))
        # a numeric age wins; the school stage only fills in when the age is unknown (stage words are noisier)
        # an "elementary school" stage contradicted by the body (height >= 155 cm or an adult chest in the drawings) is a stage
        # misread (Miyuki Takara, 168 cm, "president for her grade level"), not a child
        adult_body = (not np.isnan(h) and h >= 155) or dt.get("large_breasts", 0.0) >= 0.2 or dt.get("mature_female", 0.0) >= 0.2
        if age is not None:
            is_child_age, is_teen, is_adult = age <= 12, 13 <= age <= 17, 18 <= age < 100
        else:
            is_child_age = (stage == "elementary school" and not adult_body) or (not stage and child_cue and not adult_body)
            is_teen = ("middle" in stage or "high" in stage or stage == "student")
            is_adult = adult_role
        if child_cue and not is_adult and not adult_body:
            childlike = clip(childlike + 0.3)  # the text says child; the drawings may carry no body tag
        pm = PETITE_CUES.search(text0 or "")
        # the bio states the small build itself, so only an adult chest in the drawings or a clearly adult height vetoes it (Tsukasa, 157 cm)
        if pm and not child_cue and not (dt.get("large_breasts", 0.0) >= 0.2 or dt.get("mature_female", 0.0) >= 0.2 or (not np.isnan(h) and h >= 165)):
            childlike = clip(childlike + 0.3)  # the text says small build / looks younger; the drawings may carry no body tag
            ev_lines.append(f"bio petite cue: '{pm.group(0)}'")
        # the metadata-only score is the training label of the image probe (61); the image term is added on top, one-directional
        # like the tags, with the same adult-body veto as the petite cue (Kagami, Satone, Faputa: no body tags, childlike drawings)
        childlike_meta = childlike
        ci = child_img.get(str(cid))
        # vetoes: the drawings say animal / no humans (Ranga, Akamaru), elderly (Muten Roushi), an adult chest or build (Ozen), or a known adult height
        veto_tags = [t for t, thr in NONHUMAN_OR_ADULT.items() if tg.get(t, 0.0) >= thr]
        if ci and veto_tags:
            ev_lines.append(f"image probe not applied: tags {', '.join(veto_tags)}")
        if ci and parent_of_other:
            ev_lines.append("image probe not applied: parent / spouse of a named cast member")
        if ci and not veto_tags and not parent_of_other and not (dt.get("large_breasts", 0.0) >= 0.2 or dt.get("mature_female", 0.0) >= 0.2 or (not np.isnan(h) and h >= 160)):  # a stated height above 160 cm (hpart -0.4) is not overridden by the drawings (Minami Iwasaki, 163 cm)
            if design_model:
                meta_l = child_img.get("_meta", {}).get(f"{presented}/loli") or {}
                meta_c = child_img.get("_meta", {}).get(f"{presented}/child") or {}
                meta_p = child_img.get("_meta", {}).get(f"{presented}/petite") or {}
                p_loli = float(ci.get("loli") or 0.0); p_child = float(ci.get("child") or 0.0); p_pet = float(ci.get("petite") or 0.0)
                # child is the whole-aspect measure (it ranks real children and the fandom's loli-tagged safe posts above the background);
                # petite is body only (0.6). The Safebooru loli-tag model (p_loli) is diagnostic only: in-domain AUC 0.97 but Riko 0.11,
                # Goten 0.01, Gabi 0.00 on official art, i.e. it learnt the look of that site's fan art, not the design (README 2026-11-12)
                # calibration (reviewer, 2026-11-12): the softer ramp, p 0.3 -> 0 up to p 0.7 -> full lift (the strict form was 2p - 1,
                # i.e. 0.5 -> 1.0); RAMP_LO / RAMP_HI below
                ramp = lambda p_: min(1.0, max(0.0, (p_ - RAMP_LO) / (RAMP_HI - RAMP_LO)))  # noqa: E731
                # petite refines a child reading (body only), it does not stand alone (a bear and a Cart Titan had fired on petite alone)
                lift = min(1.0, int(ci["n"]) / MIN_IMAGES) * max(float(meta_c.get("reliability", 0.0)) * ramp(p_child),
                                                                  0.6 * float(meta_p.get("reliability", 0.0)) * ramp(p_pet) * (ramp(p_child) if SAFE else 1.0))
                if lift > 0:
                    childlike = clip(childlike + lift * (1 - childlike))
                    n_img_term += 1
                    ev_lines.append(f"image: childlike design p{p_child:.2f}" + (f", petite p{p_pet:.2f}" if ci.get("petite") is not None else "")
                                    + f" ({presented} model trained on booru post tags, AUC {meta_c.get('auc_oof', 0):.2f}; {int(round(100 * float(ci.get('agree') or 0)))}% of {ci['n']} single-face official images)")
            else:
                pm_ = child_img.get("_meta", {}).get(presented) or {}
                lift = float(pm_.get("reliability", 0.0)) * max(0.0, 2 * float(ci["p"]) - 1)
                if lift > 0:
                    childlike = clip(childlike + lift * (1 - childlike))
                    n_img_term += 1
                    ev_lines.append(f"image: childlike design p{ci['p']:.2f} (whole-image and body-part probes agree; {presented} AUC {pm_.get('auc', 0):.2f}, {ci['n']} images)")
        # a known child is a child whatever the drawing style: floor 0.8 on a numeric age, 0.6 on a school stage or a text cue
        child_floor = (0.8 if age is not None else 0.6) if is_child_age else 0.0
        is_ancient = (age is not None and age >= 100) or ancient >= 0.5
        mat_hi, mat_lo, wit_hi = ev(i, "maturity", "high"), ev(i, "maturity", "low"), ev(i, "wit", "high")
        smug, mis, cru, flirt = ev(i, "smugness", "high"), ev(i, "mischief", "high"), ev(i, "cruelty", "high"), ev(i, "flirtation", "high")
                # 2026-11-11: a teen stage alone no longer makes a brat a loli-profile mesugaki (Kagami, Haruhi, Koshi became "loli: mesugaki"
        # once their school stage was known); the brat personality lives in the dere typology, the loli flavour needs a young design or a child age
        young = max(childlike, 1.0 if is_child_age else 0.0)
        brat = clip(smug * (0.5 + 0.5 * max(mis, flirt, mat_lo, cru)) + 0.3 * mis + 0.2 * flirt)
        if presented == "female":
            types = {
                "true_loli": max(childlike, child_floor) * (1.0 if is_child_age else 0.0),
                "teen_loli": childlike * (1.0 if is_teen and not is_child_age else 0.0),
                "legal_loli": childlike * (1.0 if is_adult and not is_teen and not is_child_age else 0.0),
                # 2026-11-11: a childlike design with no age, stage or adult role at all (Faputa, Nanachi) is still a loli design; the
                # age-gated types stay 0, the expression is carried by this type instead of vanishing
                "unknown_age_loli": childlike * (1.0 if (age is None and not stage and not adult_role and not child_cue) else 0.0),
                "hundred_year": childlike * (1.0 if (age is not None and age >= 100) else ancient),
                "goth_loli": clip(sum(w * min(1.0, tg.get(t, 0.0) / 0.3) for t, w in GOTH.items())),
                "oppai_loli": clip(face * (min(1.0, dt.get("large_breasts", 0.0) / 0.3) + 0.5 * min(1.0, dt.get("breasts", 0.0) / 0.5)) + 2.0 * tg.get("oppai_loli", 0.0)),
            }
            types["loli_baba"] = clip(types["hundred_year"] * max(mat_hi, 0.5 * ancient))
            types["adult_mind"] = clip(childlike * (0.0 if is_adult else 1.0) * max(mat_hi, wit_hi) * (1.0 - 0.5 * mat_lo))
            types["mesugaki"] = clip(young * brat + 2.0 * tg.get("mesugaki", 0.0))
        else:
            types = {
                "true_shota": max(childlike, child_floor) * (1.0 if is_child_age else 0.0),
                "teen_shota": childlike * (1.0 if is_teen and not is_child_age else 0.0),
                "legal_shota": childlike * (1.0 if is_adult and not is_teen and not is_child_age else 0.0),
                "unknown_age_shota": childlike * (1.0 if (age is None and not stage and not adult_role and not child_cue) else 0.0),
                "hundred_year": childlike * (1.0 if (age is not None and age >= 100) else ancient),
            }
            types["adult_mind"] = clip(childlike * (0.0 if is_adult else 1.0) * max(mat_hi, wit_hi) * (1.0 - 0.5 * mat_lo))
            types["kusogaki"] = clip(young * brat)
        types = {k: round(v, 3) for k, v in types.items()}
        top = max(types, key=types.get)
        if no_evidence:
            ev_lines.append("no body tags, height, age, school stage or child cue: profile from the facet evidence alone")
        verdict = ("shota" if presented == "male" else "loli") if types[top] >= 0.2 else "non-" + ("shota" if presented == "male" else "loli")
        if childlike >= 0.5:
            n_child += 1
        for t, v in types.items():
            if v >= 0.3:
                counts[t] += 1
        out[cid] = {"extra": {"childlike": round(childlike, 3), "childlike_meta": round(childlike_meta, 3), "adult_body": bool(adult_body), "face": round(face, 3), "types": types, "top": top if types[top] >= 0.2 else None, "verdict": verdict, "age": age, "stage": stage or None,
                              "ancient": round(ancient, 3), "evidence": ev_lines[:12], "presented": presented, "p_fem": round(p_fem, 3), "recorded_gender": rec, "gender_basis": gender_basis, "crossing": crossing}}
    exp_name = a.exp or (f"loli_profile_v_{a.variant}" if a.variant else "loli_profile")
    C.write_experiment(exp_name, "signal", {"design_tags": DESIGN_TAGS, "ancient": ANCIENT, "goth": GOTH, "ramp": [RAMP_LO, RAMP_HI], "safeguards": SAFE, "presentation": "old" if a.old_presentation else "2026-11-16 fix"},
                       {"types": TYPES, "shota_types": SHOTA_TYPES, "n_childlike_0_5": n_child, "n_crossing": n_cross, "counts_ge_0_3": counts, "variant": a.variant, "ramp": [RAMP_LO, RAMP_HI], "safeguards": SAFE,
                        "note": "every character; verdict non-loli / non-shota when no type reaches 0.2; branch by presentation (p_fem), not recorded gender; types are graded, several can hold"}, out)
    if a.variant:
        C.log("loli/shota profile variant %r (ramp %.2f-%.2f, safeguards %s): %d loli/shota verdicts", a.variant, RAMP_LO, RAMP_HI, SAFE, sum(1 for v in out.values() if v["extra"]["verdict"] in ("loli", "shota")))
        return
    C.log("loli/shota profile: %d characters, %d with childlike >= 0.5, %d presented across their recorded gender, image probe lifted %d (%s); types >= 0.3: %s",
          len(out), n_child, n_cross, n_img_term, "design model (63)" if design_model else "probe pair (61)" if child_img else "no image model yet", counts)
    nm = C.names(list(out))
    cross = [(nm.get(c, c), v["extra"]["recorded_gender"], v["extra"]["p_fem"]) for c, v in out.items() if v["extra"]["crossing"]]
    C.log("  crossing (first 15): %s", cross[:15])
    for t in TYPES + SHOTA_TYPES:
        best = sorted(((c, v) for c, v in out.items() if t in v["extra"]["types"]), key=lambda kv: -kv[1]["extra"]["types"][t])[:6]
        C.log("  %-13s %s", t, ", ".join(f"{nm.get(c, c)} {v['extra']['types'][t]:.2f}" for c, v in best if v["extra"]["types"][t] > 0))


if __name__ == "__main__":
    main()
