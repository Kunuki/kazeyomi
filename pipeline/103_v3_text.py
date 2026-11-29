"""Loli / shota model v3, step 4 (idea C): text evidence about how a character LOOKS, from the bios and the fan wiki.

Sources (reviewer, 2026-11-25): AniList + MAL bios and the Fandom "Appearance" section (94_wiki_appearance.py); episode summaries
are not used (of 121k attributed sentences only 99 describe looks, mostly transformations and flashbacks).
  1. infobox: Age / Height fields of the wiki page's lead section (wiki_age_min / wiki_age_max / wiki_height_cm).
  2. NLI (frozen cross-encoder/nli-deberta-v3-large, as the personality model; entailment only) of every Appearance sentence and
     of every bio sentence with a looks / age cue word against PAIRED statements, both sides always tested (the LLM low-pole lesson:
     a wording that only moves with its opposite is caught by the pair correlation printed at the end):
        child_look      looks like a child              | looks like an adult
        is_child        is a child                      | is an adult
        small_body      is small and petite             | is tall
        young_for_age   looks younger than their age    | looks older than their age
        flat_chest      is flat-chested                 | has large breasts
     Per character and statement: the best sentence (max entailment), its source (bio / wiki) and text.
NLI scores are cached per (sentence, statement) in loli_v3/text_nli_cache.parquet, so a rerun after the wiki fetch grows only scores
the new sentences. Output: loli_v3/text.json {cid: {"infobox": {...}, "nli": {stmt: {"pos": p, "neg": p, "pos_src", "pos_text", ...}}}}

usage: uv run python pipeline/103_v3_text.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

V3 = C.OUT / "loli_v3"
CACHE = V3 / "text_nli_cache.parquet"
STATEMENTS = {
    "child_look": ("This character looks like a child.", "This character looks like an adult."),
    "is_child": ("This character is a child.", "This character is an adult."),
    "small_body": ("This character is small and petite.", "This character is tall."),
    "young_for_age": ("This character looks younger than their real age.", "This character looks older than their real age."),
    "flat_chest": ("This character is flat-chested.", "This character has large breasts."),
}
LOOK_CUE = re.compile(r"\b(look|looks|looking|appear|appears|appearance|body|build|physique|figure|frame|stature|height|tall|short|small|"
                      r"tiny|little|petite|child|childlike|child-like|kid|young|younger|youthful|older|mature|adult|grown|age|aged|years? old|"
                      r"chest|breasts?|bust|curv\w*|slender|cute|loli|shota|baby|toddler|cm\b)\b", re.I)
# a sentence about behaviour ("childlike personality", "acts like a child") is not evidence about looks unless it also names the body
BEHAVIOUR = re.compile(r"\b(personality|behaviou?r|behaves?|acts?|acting|attitude|mentality|mind|minded|temper\w*|immature|naive|manner|mannerisms?|demeanou?r|childish)\b", re.I)
LOOK_WORD = re.compile(r"\b(look\w*|appear\w*|body|build|physique|figure|frame|stature|height|tall|short|small|tiny|petite|face|chest|breasts?|cm)\b", re.I)
CHILD_SIDE = {("child_look", "pos"), ("is_child", "pos"), ("small_body", "pos")}
# a sentence about another time of life ("when she was young", "since childhood", "grew up") describes the past, not the character as
# shown; held-out check 2026-11-25: Kuzuha "since she was young", Tomo "when she was young ... acted like a boy" became child cues
PAST = re.compile(r"\b(when (?:he|she|they|i) (?:was|were)|since (?:he|she|they) (?:was|were)|as an? (?:child|kid|little \w+|young \w+)|"
                  r"childhood|in (?:his|her|their) youth|years? (?:ago|earlier|later|prior)|used to|flashbacks?|grew up|growing up|"
                  r"back then|at (?:the|an) (?:early )?age of|in the past|formerly|origins?)\b", re.I)
YOUNGER_SELF = re.compile(r"^(?:Child|Kid|Young|Younger) [A-Z]|\b(?:child|kid|young|younger) (?:version|self|form|days)\b")  # "Child Yuuichi tended to wear"
# "is a child" needs a child word: "a young healer", "a young kunoichi" are young adults or teens to the NLI model as well
CHILD_WORD = re.compile(r"\b(child|children|kids?|boy|girl|toddler|infant|baby|little|elementary|grade[- ]school\w*|years?[- ]old|loli|shota)\b", re.I)
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


def sentences(text: str) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or re.match(r"^[\w ()/'-]{1,30}:\s", line):  # "Height: 150 cm" metadata lines: read by v2's structured parser
            continue
        out.extend(s.strip() for s in SENT.split(line) if 12 <= len(s.strip()) <= 600)
    return out


def _num(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"(?<![\d.])(\d{1,4}(?:\.\d+)?)(?![\d.])", s)]


def infobox(raw: str | None) -> dict:
    if not raw:
        return {}
    t = re.sub(r"<[^>]+>", " ", raw); t = re.sub(r"\{\{(?:nihongo|tooltip|ruby)\|[^{}]*\}\}", " ", t, flags=re.I)
    out: dict = {}
    for key, val in re.findall(r"\|\s*([A-Za-z ]{2,20}?)\s*=\s*([^|\n]*)", t):
        k = key.strip().lower()
        if (k.startswith("age") or k == "apparent age") and "age_raw" not in out:  # "age", "age part i", "ages"
            v_ = re.sub(r"(?<=\d),(?=\d{3}\b)", "", re.sub(r"\[\[[^\]]*\]\]|\([^)]*\)", " ", val))  # "2,000+" is 2000  # "16-18, 31 (in [[Konata's Thirties]])": links and asides are not ages
            ages = [x for x in _num(v_) if 0 < x < 100000]
            if ages:
                out["age_raw"] = val.strip()[:80]; out["wiki_age_min"] = min(ages); out["wiki_age_max"] = max(ages)
        elif k.startswith("height") and "wiki_height_cm" not in out:  # "height", "height part ii"
            v = val.replace(",", ".")
            m = re.search(r"(\d{2,3}(?:\.\d)?)\s*cm", v)
            if m:
                out["wiki_height_cm"] = float(m.group(1))
            else:
                m = re.search(r"(\d)\s*['′]\s*(\d{1,2})", v) or re.search(r"(\d)\s*ft\.?\s*(\d{1,2})", v)
                if m:
                    out["wiki_height_cm"] = round(30.48 * int(m.group(1)) + 2.54 * int(m.group(2)), 1)
                else:
                    m = re.search(r"\b([12]\.\d{1,2})\s*m\b", v)
                    if m:
                        out["wiki_height_cm"] = round(100 * float(m.group(1)), 1)
            if "wiki_height_cm" in out:
                out["height_raw"] = val.strip()[:80]
                if not 40 <= out["wiki_height_cm"] <= 260:  # giants, kaiju and parse slips are not body evidence
                    out.pop("wiki_height_cm")
    return out


def key(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:20]


def main() -> None:
    V3.mkdir(parents=True, exist_ok=True)
    cids = C.load_json("char_ids")
    bios = C.bios(cids)
    wa_path = C.OUT / "community" / "wiki_appearance.json"
    wiki = json.loads(wa_path.read_text()) if wa_path.exists() else {}
    docs: dict[int, list[tuple[str, str]]] = {}
    for c in cids:
        ss = [("wiki", s) for s in sentences((wiki.get(str(c)) or {}).get("appearance") or "")]
        seen = {s for _, s in ss}
        for src, txt in (bios.get(c) or {}).items():
            for s in sentences(txt):
                if s not in seen and LOOK_CUE.search(s):
                    ss.append(("bio", s)); seen.add(s)
        docs[c] = ss
    uniq = sorted({s for ss in docs.values() for _, s in ss})
    hyps = [(name, side, h) for name, pair in STATEMENTS.items() for side, h in zip(("pos", "neg"), pair)]
    cache = pl.read_parquet(CACHE) if CACHE.exists() else pl.DataFrame({"k": [], "stmt": [], "side": [], "p": []}, schema={"k": pl.Utf8, "stmt": pl.Utf8, "side": pl.Utf8, "p": pl.Float32})
    have = {(k, s, d) for k, s, d in cache.select(["k", "stmt", "side"]).iter_rows()}
    todo = [(s, name, side, h) for s in uniq for name, side, h in hyps if (key(s), name, side) not in have]
    C.log("text v3: %d characters, %d with wiki appearance text, %d distinct sentences; %d NLI pairs to score (%d cached)",
          len(cids), sum(1 for c in cids if (wiki.get(str(c)) or {}).get("appearance")), len(uniq), len(todo), cache.height)
    if todo:
        import torch
        from sentence_transformers import CrossEncoder
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        nli = CrossEncoder("cross-encoder/nli-deberta-v3-large", device=dev, max_length=192)
        step = 4096
        for i in range(0, len(todo), step):
            part = todo[i:i + step]
            probs = np.asarray(nli.predict([(s, h) for s, _, _, h in part], batch_size=32, apply_softmax=True, show_progress_bar=False), dtype=np.float32)
            new = pl.DataFrame({"k": [key(s) for s, _, _, _ in part], "stmt": [n for _, n, _, _ in part], "side": [d for _, _, d, _ in part], "p": probs[:, 1]},
                               schema={"k": pl.Utf8, "stmt": pl.Utf8, "side": pl.Utf8, "p": pl.Float32})
            cache = pl.concat([cache, new]); cache.write_parquet(CACHE)
            C.log("text v3 NLI %d / %d pairs", min(i + step, len(todo)), len(todo))
    P = {(k, s, d): p for k, s, d, p in cache.iter_rows()}
    out = {}
    pair_vals: dict[str, list[tuple[float, float]]] = {n: [] for n in STATEMENTS}
    for c in cids:
        rec = {"infobox": infobox((wiki.get(str(c)) or {}).get("lead_raw")), "nli": {}, "n_wiki": sum(1 for s, _ in docs[c] if s == "wiki"), "n_bio": sum(1 for s, _ in docs[c] if s == "bio")}
        for name in STATEMENTS:
            r = {}
            for side in ("pos", "neg"):
                usable = [(src, s) for src, s in docs[c] if not ((name, side) in CHILD_SIDE and (
                    (BEHAVIOUR.search(s) and not LOOK_WORD.search(s)) or PAST.search(s) or YOUNGER_SELF.search(s) or (name == "is_child" and not CHILD_WORD.search(s))
                    # a bio sentence must be about the body to count as looks evidence: "the younger sister of Hisashi", "die young",
                    # "after a little quick battle" read as child_look 0.6-0.97 to the NLI model (held-out check 2026-11-25)
                    or (name in ("child_look", "small_body") and src == "bio" and not LOOK_WORD.search(s))))]
                best = max(((P.get((key(s), name, side), 0.0), src, s) for src, s in usable), default=(0.0, None, None))
                r[side] = round(float(best[0]), 4); r[side + "_src"] = best[1]; r[side + "_text"] = best[2][:300] if best[2] else None
                # bio-only maximum: the validation run hides the wiki from held-out characters (105 --mask-holdout-wiki)
                r[side + "_bio"] = round(float(max((P.get((key(s), name, side), 0.0) for src, s in usable if src == "bio"), default=0.0)), 4)
            rec["nli"][name] = r
            if docs[c]:
                pair_vals[name].append((r["pos"], r["neg"]))
        out[str(c)] = rec
    (V3 / "text.json").write_text(json.dumps(out, ensure_ascii=False))
    # echo check: the two sides of a statement should not rise together
    for name, v in pair_vals.items():
        a_ = np.array(v)
        if len(a_) > 10:
            from scipy.stats import spearmanr
            C.log("  %-14s pos>=0.5: %5d  neg>=0.5: %5d  pos/neg Spearman %.2f", name, int((a_[:, 0] >= 0.5).sum()), int((a_[:, 1] >= 0.5).sum()), spearmanr(a_[:, 0], a_[:, 1]).statistic)
    C.log("text.json: %d characters; infobox age %d, height %d", len(out), sum(1 for r in out.values() if "wiki_age_min" in r["infobox"]), sum(1 for r in out.values() if "wiki_height_cm" in r["infobox"]))


if __name__ == "__main__":
    main()
