"""Publish the design systems of 108 as experiments for the review sheet (al browse, Review -> loli design).

Reviewer, 2026-11-26: compare A (pictures only), the layered model (ABF) and the shifted layered model (ABF-cal) on the focus shows.
Each becomes experiment loli_design_<A|ABF|ABF-cal> with the profile fields the sheet reads: verdict (loli / shota by presentation when
p_design >= 0.5, else non-loli / non-shota), state, p_verdict, childlike (= design score), childlike_lo / _hi, types {"loli-like design"},
evidence lines (pictures, score, and context: fan tags, height, tagger flat_chest, the best looks sentence; context lines are marked
when the system does not read them).

usage: uv run python pipeline/109_design_publish.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

V3 = C.OUT / "loli_v3"
# 2026-11-26: the age-free systems (A2 heads trained on drawn tags only, oppai loli included; fan targets loli + oppai_loli)
# 2026-11-26 (evening): the fan-trained head F of 110_design_fan.py replaces the child-tag pictures; the earlier final stays for comparison
SYSTEMS = {"Fprior": "pictures only, head trained on clear fan-consensus labels (base-rate calibrated)",
           "Fpriorfan": "pictures (fan-trained) + the character's own fan counts as evidence",
           "final": "previous final: child-tag pictures, layered, + fan tag share"}
FAN_INPUT = {"final", "Fpriorfan"}
SIDE_INPUT = {"final", "A2BF"}
# 2026-11-27 (112, boys fix): systems that read only the tag of the gender a character appears as (shota for boys, loli + oppai_loli
# for girls); their fan line shows that count. 112 sets it; empty here, so 110's systems are published as before.
GENDER_TAG: set[str] = set()


def main() -> None:
    con = C.ensure_exp_db()
    prof = {c: json.loads(p)["extra"] for c, p in con.execute("SELECT character_id, payload_json FROM result WHERE experiment='loli_profile_v3'")}
    con.close()
    fan = json.loads((V3 / "danbooru_design_counts.json").read_text())
    text = json.loads((V3 / "text.json").read_text()); img = json.loads((V3 / "image.json").read_text())
    st = C.load_json("char_structured"); cids = C.load_json("char_ids")
    hb = {c: v for c, v in zip(cids, st["height_cm"]) if v is not None}
    for sn, desc in SYSTEMS.items():
        res = json.loads((V3 / f"design_{sn}.json").read_text()); meta = res.pop("_meta", {})
        reads_side = sn in SIDE_INPUT
        rows = {}
        for c in cids:
            e = prof.get(c) or {}; presented = e.get("presented") or "female"; word = "shota" if presented == "male" else "loli"
            r = res.get(str(c))
            state = "non-humanoid" if e.get("state") == "non-humanoid" else (r or {}).get("state") or "no evidence"
            p = (r or {}).get("p_design") if r else None
            # shown as loli / shota only in the loli-like state (p >= 0.8); 0.2-0.8 is shown as uncertain (reviewer 2026-11-26: Chiyo at
            # 0.77 read as "marked loli")
            yes = p is not None and state == "loli-like"
            ev = []
            if r and r.get("state") == "elderly design":
                ev.append(f"elderly look: tagger old_woman / old_man {r.get('elderly', 0):.2f} on the pictures (design score before: {100 * r.get('p_before_elderly', 0):.0f}%)")
            if r and r.get("fan_llr"):
                ev.append(f"fan consensus moved the logit by {r['fan_llr']:+.1f}")
            if r:
                rng = f" ({100 * r['lo']:.0f}–{100 * r['hi']:.0f}%)" if r.get("lo") is not None else ""
                ev.append(f"design {sn}: score {100 * r['score']:.0f}%{rng}, p {100 * p:.0f}%, {r.get('n', 0)} pictures")
            f = fan.get(str(c))
            if f and f.get("_total"):
                if sn in GENDER_TAG and r and r.get("fan_n"):
                    # the count the system read: gender-matched tag (both where look and recorded gender differ), its denominator,
                    # all or solo posts (112 stores it per character)
                    ev.append(f"fan tags: {r['fan_k']} of {r['fan_n']} posts {r.get('fan_tag', '')} ({100 * r['fan_k'] / r['fan_n']:.1f}%)")
                    f = None
                elif sn in GENDER_TAG:
                    tag = "shota" if presented == "male" else "loli / oppai_loli"
                    k = min(f["_total"], (f.get("shota") or 0) if presented == "male" else (f.get("loli") or 0) + (f.get("oppai_loli") or 0))
                else:
                    tag = "loli / oppai_loli / shota"
                    k = min(f["_total"], max((f.get("loli") or 0) + (f.get("oppai_loli") or 0), f.get("shota") or 0))
                if f:
                    ev.append(f"fan tags: {k} of {f['_total']} posts {tag} ({100 * k / f['_total']:.1f}%)" + ("" if sn in FAN_INPUT else " (context, not an input)"))
            ib = (text.get(str(c)) or {}).get("infobox") or {}
            h = hb.get(c) or ib.get("wiki_height_cm")
            note = "" if reads_side else " (context, not an input)"
            if h:
                ev.append(f"height {h:.0f} cm{note}")
            tg = (img.get(str(c)) or {}).get("tags") or {}
            if tg.get("flat_chest") is not None:
                ev.append(f"tagger: flat_chest {tg['flat_chest']:.2f}, large_breasts {tg.get('large_breasts', 0):.2f}{note}")
            nl = ((text.get(str(c)) or {}).get("nli") or {})
            best = max(("child_look", "small_body"), key=lambda n: (nl.get(n) or {}).get("pos", 0))
            if (nl.get(best) or {}).get("pos", 0) >= 0.5:
                ev.append(f"text {best} ({nl[best].get('pos_src')}): '{(nl[best].get('pos_text') or '')[:120]}'{note}")
            rows[c] = {"extra": {"verdict": word if yes else "non-" + word, "state": state, "p_verdict": p,
                                 "childlike": (r or {}).get("score"), "childlike_lo": (r or {}).get("lo"), "childlike_hi": (r or {}).get("hi"),
                                 "top": "loli-like design" if yes else None, "types": {"loli-like design": round(p, 3)} if yes else {},
                                 "presented": presented, "age": e.get("age"), "stage": e.get("stage"), "evidence": ev}}
        C.write_experiment(f"loli_design_{sn}", "signal", {"system": sn}, {"note": desc, **{k: v for k, v in meta.items() if k != "weights"}}, rows)


if __name__ == "__main__":
    main()
