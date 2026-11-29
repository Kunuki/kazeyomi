"""The results database: the locked model outputs in one self-contained SQLite file (results/kazeyomi.sqlite).

Locked 2026-11-28 by the reviewer:
  personality   the evidence model frozen 2026-11-11 (28 bipolar facets -> 16 dere types), full-corpus run 2026-11-20
  loli / shota  design model F (pipeline/110_design_fan.py: fan-trained picture head + the character's own fan tag counts;
                age-free), run 2026-11-27

`kazeyomi export` rebuilds the file from what the pipeline published (data/scratch/experiments.sqlite) and the main DB
(data/db/anime.sqlite). Only derived results, short evidence quotes and identifiers go in; bios, images and raw responses
stay in the local, git-ignored data/ folder. Schema: results/README.md.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from . import config

LOCKED_AT = "2026-11-28"
RUNS = {  # pipeline experiment -> what it holds
    "review": "personality: facet poles, dere types, profile shape, nearest characters (pipeline/50_review.py)",
    "evidence_profile": "personality evidence items per facet pole (pipeline/11_evidence_fuse.py)",
    "age_profile": "age and school stage, context only (pipeline/08_age.py)",
    "loli_profile_v3": "presentation (how the character appears, recorded gender) for the loli / shota word (pipeline/105_v3_profile.py)",
    "loli_design_Fpriorfan": "loli / shota design model F with fan evidence (pipeline/110_design_fan.py -> 109_design_publish.py)",
}
DERE_ORDER = ["tsundere", "yandere", "kuudere", "dandere", "deredere", "bakadere", "himedere", "kamidere",
              "sadodere", "undere", "genki", "oujidere/ojou", "ponkotsu", "mesugaki", "tennen", "chuunibyou"]
POLES = {  # facet: (low pole, high pole), display names
    "warmth": ("Cold", "Warm"), "sociability": ("Reserved", "Sociable"), "energy": ("Low-key", "Energetic"), "cheerfulness": ("Gloomy", "Cheerful"),
    "dominance": ("Timid", "Dominant"), "temper": ("Even-tempered", "Hot-tempered"), "expressiveness": ("Stoic", "Expressive"),
    "anxiety": ("Composed", "Anxious"), "mischief": ("Proper", "Mischievous"), "diligence": ("Slack", "Diligent"), "wit": ("Slow", "Sharp"),
    "pride": ("Humble", "Proud"), "competitiveness": ("Easygoing", "Competitive"), "attachment": ("Detached", "Devoted"),
    "flirtation": ("Chaste", "Flirtatious"), "stubbornness": ("Flexible", "Stubborn"), "maturity": ("Childish", "Mature"),
    "eccentricity": ("Conventional", "Eccentric"), "openness_of_feelings": ("Guarded", "Open-hearted"), "cruelty": ("Kind", "Cruel"),
    "loyalty": ("Fickle", "Loyal"), "lewdness": ("Prim", "Lewd"), "otaku": ("Mainstream", "Otaku"), "chuunibyou": ("Grounded", "Delusions of grandeur"),
    "laziness": ("Industrious", "Lazy"), "ponkotsu": ("Competent", "Hapless"), "sleepiness": ("Alert", "Sleepy"), "smugness": ("Modest", "Smug"),
}
SHAPES = {"dominant": "pure", "two-way": "dual", "broad": "mixed", "weak": "sparse", "sparse": "sparse", "flat": "quiet"}
LOLI_STATES = ["loli-like", "uncertain", "not loli-like", "elderly design", "non-humanoid", "no evidence"]
EVIDENCE_PER_POLE = 4  # what the character page shows
IMAGES_PER_CHARACTER = 12
CONTEXT = " (context, not an input)"

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);                -- JSON values
CREATE TABLE dere_type (type TEXT PRIMARY KEY, ord INTEGER NOT NULL, description TEXT, pole_groups TEXT);
CREATE TABLE facet (facet TEXT PRIMARY KEY, ord INTEGER NOT NULL, low_pole TEXT NOT NULL, high_pole TEXT NOT NULL);
CREATE TABLE character (
  character_id INTEGER PRIMARY KEY, name TEXT NOT NULL, native_name TEXT, gender TEXT, age_text TEXT, rank INTEGER,
  anilist_id INTEGER, mal_id INTEGER, portrait_url TEXT, age_years REAL, school_stage TEXT, thumb_image_id INTEGER);
CREATE TABLE anime (anime_id INTEGER PRIMARY KEY, title TEXT NOT NULL, title_english TEXT, year INTEGER, type TEXT, popularity INTEGER,
  anilist_id INTEGER, mal_id INTEGER);
CREATE TABLE character_anime (character_id INTEGER NOT NULL, anime_id INTEGER NOT NULL, role TEXT, PRIMARY KEY (character_id, anime_id)) WITHOUT ROWID;
CREATE TABLE show (show_id INTEGER PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL);   -- the reviewer's shows (pipeline/focus_shows.json)
CREATE TABLE show_character (show_id INTEGER NOT NULL, character_id INTEGER NOT NULL, PRIMARY KEY (show_id, character_id)) WITHOUT ROWID;
CREATE TABLE image (image_id INTEGER PRIMARY KEY, character_id INTEGER NOT NULL, ord INTEGER NOT NULL, source TEXT, local_path TEXT);
CREATE TABLE personality (character_id INTEGER PRIMARY KEY, top_type TEXT, top_score REAL, second_type TEXT, second_score REAL,
  shape TEXT, n_pronounced INTEGER NOT NULL, reviewer_note TEXT);
CREATE TABLE dere_score (character_id INTEGER NOT NULL, type TEXT NOT NULL, score REAL NOT NULL, pct REAL, PRIMARY KEY (character_id, type)) WITHOUT ROWID;
                                                                              -- only types with a score above 0
CREATE TABLE facet_score (character_id INTEGER NOT NULL, facet TEXT NOT NULL, high REAL NOT NULL, low REAL NOT NULL, tension REAL,
  coverage INTEGER, driver TEXT, PRIMARY KEY (character_id, facet)) WITHOUT ROWID;  -- only facets with evidence
CREATE TABLE evidence (character_id INTEGER NOT NULL, facet TEXT NOT NULL, pole TEXT NOT NULL, ord INTEGER NOT NULL, source TEXT,
  strength REAL, text TEXT NOT NULL, PRIMARY KEY (character_id, facet, pole, ord)) WITHOUT ROWID;  -- strongest first, at most 4 per pole
CREATE TABLE kin (character_id INTEGER NOT NULL, ord INTEGER NOT NULL, other_id INTEGER NOT NULL, PRIMARY KEY (character_id, ord)) WITHOUT ROWID;
CREATE TABLE loli_design (character_id INTEGER PRIMARY KEY, state TEXT NOT NULL, call TEXT NOT NULL, p REAL, presented TEXT,
  recorded_gender TEXT, crossing INTEGER, pictures INTEGER, fan_posts INTEGER, fan_tagged INTEGER, fan_share REAL);
CREATE TABLE loli_evidence (character_id INTEGER NOT NULL, ord INTEGER NOT NULL, text TEXT NOT NULL, context INTEGER NOT NULL,
  PRIMARY KEY (character_id, ord)) WITHOUT ROWID;
CREATE TABLE reviewer_mark (character_id INTEGER NOT NULL, aspect TEXT NOT NULL, verdict TEXT NOT NULL, judged TEXT, at TEXT,
  PRIMARY KEY (character_id, aspect)) WITHOUT ROWID;                           -- results/review_marks.json at export time
CREATE TABLE reviewer_note (character_id INTEGER PRIMARY KEY, note TEXT NOT NULL);
CREATE TABLE reviewer_design_label (character_id INTEGER PRIMARY KEY, loli_like INTEGER NOT NULL);  -- the reviewer's loli test labels
CREATE INDEX idx_ca_anime ON character_anime(anime_id);
CREATE INDEX idx_show_character ON show_character(character_id);
CREATE INDEX idx_image_character ON image(character_id, ord);
"""


def _payloads(con: sqlite3.Connection, name: str) -> dict[int, dict]:
    return {cid: json.loads(p) for cid, p in con.execute("SELECT character_id, payload_json FROM result WHERE experiment=?", (name,))}


def _focus_shows(db: sqlite3.Connection) -> list[dict[str, Any]]:
    """The reviewer's shows: every anime whose title matches one of the show's patterns (seasons, films and specials count)."""
    spec = json.loads((config.PROJECT_ROOT / "pipeline" / "focus_shows.json").read_text()).get("shows", [])
    out = []
    for show in spec:
        ids = {r[0] for pat in show.get("patterns", []) for r in
               db.execute("SELECT anime_id FROM anime WHERE lower(title) LIKE ? OR lower(title_english) LIKE ?", (pat, pat))}
        if ids:
            q = ",".join("?" * len(ids))
            cids = [r[0] for r in db.execute(f"SELECT DISTINCT character_id FROM character_anime WHERE anime_id IN ({q})", tuple(ids))]
            out.append({"name": show["name"], "role": show.get("role") or "focus", "cids": cids})
    return out


def _design_numbers(evidence: list[str]) -> dict[str, Any]:
    pics = next((int(m.group(1)) for e in evidence if e.startswith("design ") and (m := re.search(r"(\d+) pictures", e))), None)
    fan = next((e for e in evidence if e.startswith("fan tags:")), "")
    m = re.search(r"fan tags: (\d+) of (\d+) posts", fan)
    return {"pictures": pics, "fan_tagged": int(m.group(1)) if m else None, "fan_posts": int(m.group(2)) if m else None,
            "fan_share": round(int(m.group(1)) / int(m.group(2)), 4) if m and int(m.group(2)) else None}


def export(out: Path = config.RESULTS_DB, pipeline_db: Path = config.PIPELINE_DB, main_db: Path = config.DB_PATH) -> Path:
    exp = sqlite3.connect(f"file:{pipeline_db}?mode=ro", uri=True)
    db = sqlite3.connect(f"file:{main_db}?mode=ro", uri=True)
    runs = {n: u for n, u in exp.execute(f"SELECT name, updated_at FROM experiment WHERE name IN ({','.join('?' * len(RUNS))})", tuple(RUNS))}
    missing = sorted(set(RUNS) - set(runs))
    if missing:
        raise SystemExit(f"the pipeline has not published: {', '.join(missing)}")
    review, evp, age, pres, loli = (_payloads(exp, n) for n in ("review", "evidence_profile", "age_profile", "loli_profile_v3", "loli_design_Fpriorfan"))
    meta_review = json.loads(exp.execute("SELECT meta_json FROM experiment WHERE name='review'").fetchone()[0] or "{}")
    meta_loli = json.loads(exp.execute("SELECT meta_json FROM experiment WHERE name='loli_design_Fpriorfan'").fetchone()[0] or "{}")
    cids = sorted(review)

    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    r = sqlite3.connect(tmp)
    r.executescript(SCHEMA)
    ins = lambda t, rows: r.executemany(f"INSERT INTO {t} VALUES ({','.join('?' * len(rows[0]))})", rows) if rows else None  # noqa: E731

    dt = meta_review.get("dere_types") or {}
    ins("dere_type", [(t, i, (dt.get(t) or {}).get("description"), json.dumps((dt.get(t) or {}).get("groups"))) for i, t in enumerate(DERE_ORDER)])
    facets = meta_review.get("facet_names") or list(POLES)
    ins("facet", [(f, i, *POLES.get(f, ("low", "high"))) for i, f in enumerate(facets)])

    # characters, their anime, the reviewer's shows, images
    chunks = [cids[i:i + 900] for i in range(0, len(cids), 900)]
    ch, src, ca, imgs = {}, {}, [], {}
    for c in chunks:
        q = ",".join("?" * len(c))
        for row in db.execute(f"SELECT character_id, canonical_name, native_name, gender, age, rank, image_url FROM character WHERE character_id IN ({q})", c):
            ch[row[0]] = row
        for cid, s, sid in db.execute(f"SELECT character_id, source, source_id FROM character_source WHERE source IN ('anilist', 'mal') AND character_id IN ({q}) "
                                      "ORDER BY CASE match_method WHEN 'origin' THEN 0 ELSE 1 END", c):
            src.setdefault((cid, s), int(sid) if str(sid).isdigit() else None)
        ca += db.execute(f"SELECT character_id, anime_id, CASE WHEN SUM(role = 'MAIN') > 0 THEN 'MAIN' ELSE MAX(role) END FROM character_anime "
                         f"WHERE character_id IN ({q}) GROUP BY character_id, anime_id", c).fetchall()
        for cid, iid, s, lp in db.execute(
                f"SELECT character_id, image_id, source, local_path FROM image WHERE character_id IN ({q}) AND local_path IS NOT NULL "
                "ORDER BY CASE kind WHEN 'official_art' THEN 0 ELSE 1 END, CASE source WHEN 'anilist' THEN 0 WHEN 'mal' THEN 1 ELSE 2 END, score DESC, image_id", c):
            lst = imgs.setdefault(cid, [])
            if len(lst) < IMAGES_PER_CHARACTER:
                lst.append((iid, s, lp))
    rows = []
    for cid in cids:
        n = ch.get(cid) or (cid, str(cid), None, None, None, None, None)
        a = (age.get(cid) or {}).get("extra") or {}
        rows.append((cid, n[1], n[2], n[3], n[4], n[5], src.get((cid, "anilist")), src.get((cid, "mal")), n[6], a.get("age"), a.get("stage"),
                     (imgs.get(cid) or [(None,)])[0][0]))
    ins("character", rows)
    ins("image", [(iid, cid, k, s, lp) for cid, lst in imgs.items() for k, (iid, s, lp) in enumerate(lst)])
    ins("character_anime", ca)
    aids = sorted({x[1] for x in ca})
    arows = []
    for i in range(0, len(aids), 900):
        a = aids[i:i + 900]
        arows += db.execute(f"SELECT anime_id, title, title_english, year, type, popularity, anilist_id, mal_id FROM anime WHERE anime_id IN ({','.join('?' * len(a))})", a).fetchall()
    ins("anime", arows)
    have = set(cids)
    shows = _focus_shows(db)
    ins("show", [(i, s["name"], s["role"]) for i, s in enumerate(shows)])
    ins("show_character", [(i, c) for i, s in enumerate(shows) for c in s["cids"] if c in have])

    # personality
    prow, drow, frow, erow, krow = [], [], [], [], []
    for cid in cids:
        p = review[cid]; d = p.get("dere") or {}; pct = p.get("dere_pct") or {}
        rk = sorted((t for t in DERE_ORDER if (d.get(t) or 0) > 0), key=lambda t: -d[t])
        fp = p.get("facet_poles") or {}
        n_pr = sum((hi or 0) >= 0.7 for hi, _ in fp.values()) + sum((lo or 0) >= 0.7 for _, lo in fp.values())
        shape = (p.get("result") or {}).get("verdict") or p.get("verdict")
        prow.append((cid, rk[0] if rk else None, round(d[rk[0]], 4) if rk else None, rk[1] if len(rk) > 1 else None,
                     round(d[rk[1]], 4) if len(rk) > 1 else None, SHAPES.get(shape, shape), n_pr, p.get("note")))
        drow += [(cid, t, round(d[t], 4), pct.get(t)) for t in DERE_ORDER if (d.get(t) or 0) > 0]
        ef = ((evp.get(cid) or {}).get("extra") or {}).get("facets") or {}
        for f in facets:
            hi, lo = fp.get(f) or [0, 0]
            e = ef.get(f) or {}
            if not (hi or lo or e.get("coverage")):
                continue
            frow.append((cid, f, round(hi or 0, 4), round(lo or 0, 4), (p.get("tension") or {}).get(f, e.get("tension")), e.get("coverage"), e.get("driver")))
            seen: dict[str, list] = {"high": [], "low": []}
            for it in sorted(e.get("items") or [], key=lambda x: -(x.get("s") or 0)):
                pole, txt = it.get("pole"), (it.get("text") or "").strip()
                if pole in seen and txt and len(seen[pole]) < EVIDENCE_PER_POLE and txt not in seen[pole]:
                    seen[pole].append(txt)
                    erow.append((cid, f, pole, len(seen[pole]) - 1, it.get("source"), round(it.get("s") or 0, 3), txt[:400]))
        krow += [(cid, k, o) for k, o in enumerate((p.get("nearest") or [])[:8])]
    ins("personality", prow); ins("dere_score", drow); ins("facet_score", frow); ins("evidence", erow); ins("kin", krow)

    # loli / shota design (model F); the word follows how the character appears
    lrow, lev = [], []
    for cid in cids:
        x = (loli.get(cid) or {}).get("extra") or {}
        v = (pres.get(cid) or {}).get("extra") or {}
        state = x.get("state") or "no evidence"
        presented = x.get("presented") or v.get("presented")
        call = ("shota" if presented == "male" else "loli") if state == "loli-like" else state
        ev = x.get("evidence") or []
        n = _design_numbers(ev)
        lrow.append((cid, state, call, x.get("p_verdict"), presented, v.get("recorded_gender"), int(bool(v.get("crossing"))),
                     n["pictures"], n["fan_posts"], n["fan_tagged"], n["fan_share"]))
        lev += [(cid, k, e.removesuffix(CONTEXT).replace("design Fpriorfan:", "design model:"), int(e.endswith(CONTEXT))) for k, e in enumerate(ev)]
    ins("loli_design", lrow); ins("loli_evidence", lev)

    # the reviewer's marks and loli test labels
    marks = json.loads(config.MARKS_PATH.read_text()) if config.MARKS_PATH.exists() else {}
    mrow, nrow = [], []
    for cid, m in marks.items():
        for aspect in ("personality", "loli"):
            if m.get(aspect):
                judged = {k: v for k, v in m[aspect].items() if k not in ("v", "at")}
                mrow.append((int(cid), aspect, m[aspect]["v"], json.dumps(judged), m[aspect].get("at")))
        if m.get("note"):
            nrow.append((int(cid), m["note"]))
    ins("reviewer_mark", mrow); ins("reviewer_note", nrow)
    lab = config.DATA_DIR / "scratch" / "dere" / "loli_v3" / "reviewer_design_labels.json"
    labels = json.loads(lab.read_text()) if lab.exists() else {}
    ins("reviewer_design_label", [(int(c), int(v)) for c, v in labels.items()])

    meta = {
        "locked_at": LOCKED_AT, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "models": {
            "personality": "evidence model frozen 2026-11-11: 28 bipolar facets from bios, episode summaries, images and fan tags (NLI, no LLM), "
                           "fused per pole with a standard of proof; 16 dere types as combinations of facet poles",
            "loli_design": "design model F (2026-11-27): per-image head trained on clear fan-consensus labels + the character's own Danbooru "
                           "loli / oppai_loli / shota counts as evidence; age-free. Called at p >= 0.8, uncertain 0.2-0.8",
        },
        "runs": {n: {"updated_at": runs[n], "what": RUNS[n]} for n in RUNS},
        "loli_states": LOLI_STATES, "loli_thresholds": {"called": 0.8, "uncertain_from": 0.2},
        "loli_fan_model": meta_loli.get("fan") or meta_loli.get("note"),
        "dere_types": DERE_ORDER, "facets": facets,
        "counts": {"characters": len(cids), "with_evidence": len(evp), "shows": len(shows), "reviewer_marks": len(marks), "reviewer_design_labels": len(labels)},
    }
    ins("meta", [(k, json.dumps(v, ensure_ascii=False)) for k, v in meta.items()])
    r.commit()
    r.execute("VACUUM")
    r.close()
    os.replace(tmp, out)
    return out
