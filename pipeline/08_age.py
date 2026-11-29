"""Age and seniority features per character (deterministic, from bios and the character table).

Who is older matters in anime (senpai/kouhai, older/younger sibling, school year), so beyond the age in years the script
extracts: school stage and year, explicit seniority role words (older/elder/big sister or brother, younger/little
sister or brother, senpai, kouhai, senior, junior, eldest, youngest, oldest, mentor, teacher, student), and the
within-cast age rank: for each anime a character appears in, the share of cast-mates with a known age that are younger.
Writes char_age.json (aligned with char_ids.json) and the signal experiment "age_profile" (per character payload with
the parsed facts and the evidence snippets) so the review can show "17, 2nd-year high school, older than 70% of the cast,
older-sister role".

usage: uv run python pipeline/08_age.py
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import db  # noqa: E402

AGE_RE = re.compile(r"\b(?:age[d]?|years? old)\b[^.\n]{0,20}?(\d{1,3})|\b(\d{1,3})\s*(?:years?[- ]old|y/?o)\b", re.I)
AGE_FIELD_RE = re.compile(r"\bage\s*[:：]\s*(\d{1,3})", re.I)
STAGE = [  # (regex, stage ordinal, label)
    (re.compile(r"\b(kindergarten|preschool|nursery)\b", re.I), 0, "kindergarten"),
    (re.compile(r"\b(elementary school|elementary student|elementary schooler|primary school|primary schooler|grade school|grade schooler|\d(?:st|nd|rd|th)[- ]grader)\b", re.I), 1, "elementary school"),
    (re.compile(r"\b(middle school|junior high)\b", re.I), 2, "middle school"),
    (re.compile(r"\b(high school|highschool|senior high)\b", re.I), 3, "high school"),
    (re.compile(r"\b(universit|college|academy student|undergraduate)\w*", re.I), 4, "university"),
    (re.compile(r"\b(student|schoolgirl|schoolboy|first-year|second-year|third-year|freshman|sophomore|transfer student)\b", re.I), 3, "student"),  # school unknown
    # a teacher only when the character IS one ("works as a teacher", "teacher at"), not when the bio mentions "her homeroom teacher"
    (re.compile(r"\b(is|as|was|became|being|serves as|working as)\s+(a|an|the)?\s*(homeroom\s+|new\s+|school\s+|substitute\s+)?(teacher|professor|instructor)\b|\b(teacher|professor|instructor)\s+(at|of|in)\b", re.I), 5, "teacher"),
    (re.compile(r"\b(office worker|salaryman|employee|adult|working adult)\b", re.I), 5, "working adult"),
]
YEAR_RE = re.compile(r"\b(first|second|third|1st|2nd|3rd|freshman|sophomore|junior|senior)[- ]year\b|\b(freshman|sophomore)\b", re.I)
YEAR_MAP = {"first": 1, "1st": 1, "freshman": 1, "second": 2, "2nd": 2, "sophomore": 2, "third": 3, "3rd": 3, "junior": 3, "senior": 3}
ROLES = {
    "older_sibling": re.compile(r"\b(older|elder|big|eldest|oldest)\s+(sister|brother|sibling)\b|\b(onee|onii)[- ]?(san|chan|sama)\b|\b(aneki|aniki)\b", re.I),
    "younger_sibling": re.compile(r"\b(younger|little|youngest|kid)\s+(sister|brother|sibling)\b|\b(imouto|otouto)\b", re.I),
    "senpai": re.compile(r"\b(senpai|sempai|upperclassman|upperclassmen|senior student|his senior|her senior)\b", re.I),
    "kouhai": re.compile(r"\b(kouhai|kohai|underclassman|underclassmen|junior student|his junior|her junior)\b", re.I),
    "mentor": re.compile(r"\b(mentor|master|teacher|sensei|tutor|guardian)\b", re.I),
    "child_role": re.compile(r"\b(child|kid|little girl|little boy|youngest member)\b", re.I),
    "parent_role": re.compile(r"\b(mother|father|parent|mom|dad)\s+of\b", re.I),
}


def parse_age(texts: list[str], field: str | None) -> tuple[float | None, str | None]:
    if field:
        m = re.search(r"\d{1,3}", field)
        if m and 0 < int(m.group()) < 200:
            return float(m.group()), f"age field: {field.strip()[:30]}"
    for t in texts:
        m = AGE_FIELD_RE.search(t)
        if m and 0 < int(m.group(1)) < 200:
            return float(m.group(1)), m.group(0)
    for t in texts:
        for m in AGE_RE.finditer(t):
            v = m.group(1) or m.group(2)
            if v and 0 < int(v) < 200:
                return float(v), t[max(0, m.start() - 30) : m.end() + 10].strip()
    return None, None


def main() -> None:
    cids = C.load_json("char_ids")
    texts = C.bios(cids)
    fields = {}
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT character_id, age FROM character WHERE character_id IN ({q})", tuple(chunk)):
            fields[r["character_id"]] = r["age"]
    out: dict[int, dict] = {}
    age = np.full(len(cids), np.nan)
    stage = np.full(len(cids), np.nan)
    year = np.full(len(cids), np.nan)
    roles = {k: np.zeros(len(cids)) for k in ROLES}
    for i, c in enumerate(cids):
        ts = list((texts.get(c) or {}).values())
        a, ev = parse_age(ts, fields.get(c))
        d: dict = {"age": a, "age_evidence": ev, "roles": {}, "stage": None, "year": None}
        joined = "\n".join(ts)
        best = None
        for rx, ordv, label in STAGE:
            m = rx.search(joined)
            if m and (best is None or (ordv < best[0] and label not in ("teacher", "working adult")) or (best[1] == "student" and ordv <= 4)):
                best = (ordv, label, joined[max(0, m.start() - 25) : m.end() + 15].strip())
        if best:
            stage[i], d["stage"], d["stage_evidence"] = best[0], best[1], best[2]
        m = YEAR_RE.search(joined)
        if m:
            key = (m.group(1) or m.group(2) or "").lower()
            if key in YEAR_MAP:
                year[i], d["year"] = YEAR_MAP[key], YEAR_MAP[key]
        for k, rx in ROLES.items():
            n = len(rx.findall(joined))
            if n:
                roles[k][i] = n
                d["roles"][k] = n
        if a is not None:
            age[i] = a
        out[c] = d
    # within-cast age rank: share of cast-mates (same anime, known age) who are younger
    casts: dict[int, set[int]] = defaultdict(set)
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT character_id, anime_id FROM character_anime WHERE character_id IN ({q})", tuple(chunk)):
            casts[r["anime_id"]].add(r["character_id"])
    pos = {c: i for i, c in enumerate(cids)}
    # 2026-11-11: relations to a named cast-mate carry the stage (classmates share a school stage) or the age (twins): "She is in
    # the same class as Konata" gives Tsukasa Hiiragi the high-school stage her own bio never states. Two passes so a chain
    # (Kagami -> twin Tsukasa -> classmate Konata) resolves; the evidence names the relation and the cast-mate.
    names = C.names(cids)
    co_cast: dict[int, set[int]] = defaultdict(set)
    for members in casts.values():
        for m in members:
            co_cast[m] |= members
    tok_of = {c: {t for t in re.split(r"[\s\-]+", nm) if len(t) >= 3 and t[0].isupper()} for c, nm in names.items()}
    REL = re.compile(r"\b(?:(?:is|was|being) )?(?:in the same (?:class|grade|year|school year) as|classmates? (?:of|with)|(?:twin|fraternal twin|identical twin) (?:sister|brother) of|twin of)\s+(?:her |his )?([A-Z][\w'-]{2,})", re.I)
    REL_POSS = re.compile(r"\b([A-Z][\w'-]{2,})'s (?:classmate|twin (?:sister|brother)|twin)\b")
    n_rel = 0
    for _ in range(2):
        for i, c in enumerate(cids):
            if np.isfinite(stage[i]) and np.isfinite(age[i]):
                continue
            joined = "\n".join((texts.get(c) or {}).values())
            for m in list(REL.finditer(joined)) + list(REL_POSS.finditer(joined)):
                nm = m.group(1)
                mates = [o for o in co_cast.get(c, ()) if o != c and nm in tok_of.get(o, ())]
                if len(mates) != 1:
                    continue
                j = pos.get(mates[0])
                if j is None:
                    continue
                is_twin = "twin" in m.group(0).lower()
                if not np.isfinite(stage[i]) and np.isfinite(stage[j]):
                    stage[i], out[c]["stage"], out[c]["stage_evidence"] = stage[j], out[mates[0]]["stage"], f"{out[mates[0]]['stage']} ({m.group(0).strip()}: {names[mates[0]]})"
                    n_rel += 1
                if is_twin and not np.isfinite(age[i]) and np.isfinite(age[j]):
                    age[i], out[c]["age"] = age[j], float(age[j])
                    out[c]["age_evidence"] = (out[c].get("age_evidence") or []) + [f"twin of {names[mates[0]]}: age {age[j]:g}"] if isinstance(out[c].get("age_evidence"), list) else f"twin of {names[mates[0]]}: age {age[j]:g}"
                    n_rel += 1
    C.log("relations to named cast-mates filled %d stage / age values", n_rel)
    rank = np.full(len(cids), np.nan)
    rank_n = np.zeros(len(cids))
    for members in casts.values():
        known = [(pos[m], age[pos[m]]) for m in members if m in pos and np.isfinite(age[pos[m]])]
        if len(known) < 3:
            continue
        ages = np.array([a for _, a in known])
        for i, a in known:
            younger = float((ages < a).sum() / (len(ages) - 1))
            # average over casts when a character appears in several
            rank[i] = younger if np.isnan(rank[i]) else (rank[i] * rank_n[i] + younger) / (rank_n[i] + 1)
            rank_n[i] += 1
    for i, c in enumerate(cids):
        out[c]["cast_age_rank"] = None if np.isnan(rank[i]) else round(float(rank[i]), 3)
        out[c]["cast_known_ages"] = int(rank_n[i])
    C.save_json("char_age", {"age": [None if np.isnan(x) else x for x in age], "stage": [None if np.isnan(x) else x for x in stage],
                             "year": [None if np.isnan(x) else x for x in year], "cast_age_rank": [None if np.isnan(x) else float(x) for x in rank],
                             **{f"role_{k}": v.tolist() for k, v in roles.items()}})
    n_age = int(np.isfinite(age).sum())
    C.log("age known for %d/%d, stage %d, year %d, cast rank %d; roles: %s", n_age, len(cids), int(np.isfinite(stage).sum()), int(np.isfinite(year).sum()),
          int(np.isfinite(rank).sum()), {k: int((v > 0).sum()) for k, v in roles.items()})
    payload = {c: {"extra": d} for c, d in out.items()}
    meta = {"archetypes": [], "metrics": {"n_age": n_age, "n_stage": int(np.isfinite(stage).sum()), "n_year": int(np.isfinite(year).sum()), "n_cast_rank": int(np.isfinite(rank).sum()),
                                          "roles": {k: int((v > 0).sum()) for k, v in roles.items()}, "age_quantiles": {q: float(np.nanpercentile(age, q)) for q in (10, 25, 50, 75, 90)} if n_age else {}},
            "inputs": {"sources": ["character.age", "bio text"]}}
    C.write_experiment("age_profile", "signal", {}, meta, payload)
    fam = C.famous_ids(cids)
    for n, c in list(fam.items())[:12]:
        d = out[c]
        C.log("%-22s age %-5s stage %-14s year %-4s cast-rank %-5s roles %s", n, d["age"], d["stage"], d["year"], d["cast_age_rank"], d["roles"])


if __name__ == "__main__":
    main()
