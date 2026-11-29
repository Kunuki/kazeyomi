"""Fuse evidence items into facet values (noisy-OR per pole), with coverage and the driving source.

Sources (each optional; a missing source simply contributes no items):
  evidence_text.parquet   (10_evidence_text.py)  strength high = p_entail, low = p_contra, per clause
  evidence_image.parquet  (12_evidence_image.py)  strength high / low = calibrated probability from image features
Per character and facet:
  high = 1 - prod(1 - r_src * s_i) over items for the high pole (noisy-OR: one strong item is enough, silence adds nothing)
  low  = same for the low pole;   value = high - low;   coverage = number of items with strength >= --min-strength
Standard of proof (2026-11-10; the reviewer confirmed its effects, Piccolo / Erwin kamidere, Milim tennen; the plain noisy-OR is
kept in facet_evidence_plain_high/low.npy as a diagnostic): text and episode items below --min-strength contribute only their single best value (weak
hints do not add up to a strong claim), and a pole supported by exactly one strong, non-cue item is discounted by a factor that
falls from 1 at --proof-rows[0] tested rows to --proof-floor at --proof-rows[1] (one entailing clause among 5,000 tested rows
is weaker evidence than one among 300: Piccolo had 18 pronounced poles from 4,500 rows, 14 of them single mentions). Items
whose cue is a type name (tsundere, ponkotsu, ...) are exempt. The same recap sentence under several episode numbers
(franchise entries sharing a synopsis) is one item, not several supports.
Reliability r_src per source is read from evidence_reliability.json when present (default 1.0 for text, as given by the
image model's held-out AUC otherwise). Writes facet_evidence.npy (chars x facets), facet_evidence_meta.json and the signal
experiment "evidence_profile" whose per-character payload lists the fused values and the top items per facet (quotes,
probabilities, source), so the UI can show the evidence and switch sources off.

usage: uv run python pipeline/11_evidence_fuse.py [--min-strength 0.5] [--items 3]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

LEX = Path(__file__).resolve().parent / "lexicon_curated.json"


SURFACE = re.compile(r"\b(appears?|appearing|seems?|seemingly|comes? across|acts?|acting|pretends?|pretending|outwardly|on the surface|at first glance|at first|facade|fa\u00e7ade|mask(?:s|ing)?|poses? as|puts? on|looks? like|gives? the impression|is seen as|seen as|is perceived|perceived as|is known as|is regarded|regarded as|initially|mistaken for|misunderstood|comes? off as|come across as|exterior|demeanou?r|reputation|thought to be|on the outside|outward)\b", re.I)
TYPE_WORDS = re.compile(r"\b(tsundere|yandere|kuudere|dandere|deredere|bakadere|himedere|kamidere|sadodere|undere|mesugaki|ponkotsu|genki|ojou-?sama|oujidere|chuunibyou)\b", re.I)
HEDGE = re.compile(r"\b(may|might|can|could) (seem|appear|look|come across)|\bseemingly\b|\bat first glance\b|\bon the surface\b", re.I)
INNER = re.compile(r"\b(deep down|in reality|in truth|truly|actually|really|secretly|inwardly|at heart|underneath|beneath|genuinely|inside|in fact|turns? out|is revealed|reveals?|true self|true nature|real self|softer side|soft spot|deep inside|in private|when alone|behind (?:this|that|the|her|his)|hides?|hiding|conceals?)\b", re.I)
CONTRAST = re.compile(r"\b(despite|although|though|but|however|while|yet|whereas|even if|in spite of)\b", re.I)


def layer_of(text: str) -> str:
    """surface | inner | unspecified, from lexical cues. 'Despite X, Y' and 'X but Y': X is the surface, Y the inner layer."""
    t = text or ""
    m = CONTRAST.search(t)
    if m:
        head, tail = t[: m.start()], t[m.end():]
        # the trait words of this clause may sit on either side; decide by where the cues are
        if SURFACE.search(head) or INNER.search(tail):
            return "contrast"  # caller resolves with the matched descriptor position (see below)
    if INNER.search(t) and not SURFACE.search(t):
        return "inner"
    if SURFACE.search(t) and not INNER.search(t):
        return "surface"
    if SURFACE.search(t) and INNER.search(t):
        return "contrast"
    return "unspecified"


def noisy_or(strengths: list[float]) -> float:
    p = 1.0
    for s in strengths:
        p *= 1.0 - max(0.0, min(1.0, s))
    return 1.0 - p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-strength", type=float, default=0.5)
    ap.add_argument("--tag-reliability", type=float, default=0.5, help="reliability of Danbooru expression-tag evidence (12b_evidence_tags.py)")
    ap.add_argument("--cue-floor", type=float, default=0.8, help="evidence strength floor for an un-negated clause containing a curated word of the pole")
    ap.add_argument("--hedge-discount", type=float, default=0.5, help="factor on a hedged / conceded surface-layer claim in the fused value (1 = off)")
    ap.add_argument("--items", type=int, default=3, help="evidence items kept per facet and pole in the UI payload")
    ap.add_argument("--proof-rows", type=float, nargs=2, default=[1000.0, 5000.0], help="rows tested per character at which the single-mention discount starts and bottoms out (log scale)")
    ap.add_argument("--proof-floor", type=float, default=0.5, help="discount on a pole supported by one non-cue item at >= proof-rows[1] tested rows (1 = off)")
    ap.add_argument("--no-weak-max", action="store_true", help="let sub-threshold items accumulate in the noisy-OR as before (default: only the best weak item counts)")
    a = ap.parse_args()
    rows_by_cid: dict[int, int] = defaultdict(int)  # text + episode rows tested per character (the search volume behind a single mention)

    def proof_weight(rows: int) -> float:
        lo_, hi_ = a.proof_rows
        if a.proof_floor >= 1 or rows <= lo_:
            return 1.0
        x = (np.log(max(rows, 1.0)) - np.log(lo_)) / (np.log(hi_) - np.log(lo_))
        return float(max(a.proof_floor, 1.0 - (1.0 - a.proof_floor) * min(1.0, x)))
    lex = json.loads(LEX.read_text())
    facets = list(lex["facets"])
    fpos = {f: i for i, f in enumerate(facets)}
    cids = C.load_json("char_ids")
    pos = {c: i for i, c in enumerate(cids)}
    rel_path = C.OUT / "evidence_reliability.json"
    rel = json.loads(rel_path.read_text()) if rel_path.exists() else {}
    # items[(cid, facet)] -> list of dicts {source, pole, s, ref...}
    items: dict[tuple[int, str], list[dict]] = defaultdict(list)
    n_src = {}
    # ---- cue attribution (2026-11-10): a cue word floors a pole for this character only when the nearest cast name BEFORE the
    # word is this character's own (or no cast name precedes it: pronoun sentences keep the floor). Sentences name several
    # characters: "When Noko teases Torako about being a delinquent" had floored temper+ for Noko; "she is a massive fan of
    # Hikaru" keeps Chiharu's attachment+ (the other name follows the cue). Same rule for every character and both passes.
    cue_re = {f: {pole: C.cue_regex(lex["facets"][f][pole]) for pole in ("high", "low")} for f in facets}  # hyphen-tolerant ("air-headed")
    tok_index, anime_of = C.name_token_index(cids)
    CAP = re.compile(r"(?<![\w'])([A-Z][\w'-]{2,})(?![\w'])")
    cue_stats = {"kept": 0, "other": 0, "ambiguous": 0, "modifier": 0, "pretence": 0, "no_name": 0, "neg_cue": 0}
    # ---- 2026-11-11 (round 4): a cue word only floors the pole when it describes the character
    # (1) it must not modify another noun: "emotional attachment" (Mikasa), "a class of lazy kids" (Lee), "mischievous lies",
    #     "normal food"; a following function word, pronoun, person/trait noun or adverb keeps the floor ("lazy and", "shy girl",
    #     "cold demeanour", "quiet teenage boy"), a following name keeps it only when it is the character's own
    # (2) no pretence verb in front of it: "make himself appear to his students as a slacker" (Kakashi), "poses as", "disguised as"
    # (3) in an episode recap the character's own name (not a possessive) must precede the cue word: of 860 recap cue clauses with
    #     the name in front the reader agreed in 35 and the rest were "capable of shapeshifting", "a humble omelette"; without the
    #     name in front the clause is about somebody else more often than not
    # (4) a cue phrase that carries its own negator ("lack of self-confidence", "no self-confidence") keeps the floor in a clause
    #     the splitter flagged as negated: the negation is the cue
    NEXT_OK = set("""a an the this that these those its their my your our his her hers him he she they them it i you we us me one
        about around toward towards with when to in at for by of on but and or yet as than who which whom whose despite though although
        because since while if even especially very quite rather somewhat too enough most more less so nor from into onto over under after
        before until unless whenever where whereas like unlike during through without within upon among against per via then there here
        also still only just not never always often sometimes usually ever once again much many little young old teenage teenaged small
        big tall short cute pretty beautiful handsome blonde blond dark pale strong brave elegant popular new fellow""".split())
    PERSON_OK = set("""person girl boy woman man lady guy kid child student individual type soul teenager youth gentleman gal dude chap
        character protagonist heroine hero leader member captain friend boyfriend girlfriend sister brother mother father daughter son
        princess prince queen king lord master servant maid butler teacher senpai kouhai classmate schoolgirl schoolboy""".split())
    TRAIT_OK = set("""nature personality demeanor demeanour attitude side streak behavior behaviour disposition temperament
        character way ways tendencies tendency exterior facade front personalities traits trait appearance look looks air aura vibe mood
        moods outlook mindset mind heart expression expressions smile voice tone glare stare eyes gaze grin laugh laughter face comments
        remarks jokes words speech language humor humour sense antics act acts habit habits manner manners""".split())
    VERB_S = {"gloats", "gropes", "idolises", "idolizes", "ogles", "peeps", "smirks", "worships"}
    PRETEND = re.compile(r"\b(pretend(?:s|ed|ing)? to be|pretend(?:s|ed|ing)? (?:that )?(?:he|she|they) (?:is|are|was|were)|pos(?:e|es|ed|ing) as|disguis(?:e|es|ed|ing)|feign(?:s|ed|ing)?|fak(?:e|es|ed|ing)|masquerad(?:e|es|ed|ing)|ma(?:ke|kes|de|king) (?:himself|herself|themselves) (?:appear|look|seem)|put(?:s|ting)? on (?:an? |the )?(?:act|facade|front|mask)|facade of|in the guise of|under the guise of|play(?:s|ed|ing)? the (?:role|part) of)\b", re.I)
    NEG_IN_CUE = re.compile(r"\b(lack|lacks|lacking|no|not|never|without|low)\b", re.I)
    # a cue inside a predicate or appositive noun phrase describes the subject: "Tsunade, an avid and extremely unlucky gambler",
    # "he is a quiet teenage boy", "becomes an obsessive fool" (determiner after a copula / comma, then up to four coordinated words)
    PRED_NP = re.compile(r"(?:\b(?:is|was|are|were|being|been|be|become|becomes|became|remains|remained|seems|seemed|appears|appeared|as|like|named|called|considered|described as|known as)|,|\(|;|—|–)\s+(?:an?|the|one|another|such an?|quite an?|rather an?)\s+(?:(?:[\w'-]+|,)\s+){0,4}(?:and\s+|but\s+|yet\s+)?(?:[\w'-]+ly\s+)?$", re.I)
    # a clause whose cue words name BOTH poles of the facet ("a chuunibyou term ... a normal relationship") is ambiguous: the
    # NLI is the judge and no pole is floored, unless one word is a cue for both poles by definition ("tsundere" for warmth)
    both_re = {f: re.compile(r"(?<!\w)(" + "|".join(re.escape(w) for w in sorted(set(lex["facets"][f]["high"]) & set(lex["facets"][f]["low"]), key=len, reverse=True)) + r")(?!\w)", re.I)
               for f in facets if set(lex["facets"][f]["high"]) & set(lex["facets"][f]["low"])}
    who_cache: dict[tuple[int, str], bool | None] = {}

    def whose(cid: int, tok: str) -> bool | None:
        """True = this character's name part, False = a co-cast member's, None = nobody / ambiguous (shared surname)."""
        k = (cid, tok)
        if k not in who_cache:
            holders = tok_index.get(tok.strip(".,'\"")) or set()
            own_an = anime_of.get(cid, set())
            is_own = cid in holders
            is_other = any(o != cid and (anime_of.get(o, set()) & own_an) for o in holders)
            who_cache[k] = True if is_own and not is_other else False if is_other and not is_own else None
        return who_cache[k]

    gender_of = C.genders(cids)
    PRON_F, PRON_M = re.compile(r"\b(she|her|hers|herself)\b", re.I), re.compile(r"\b(he|him|his|himself)\b", re.I)

    def modifies_other(cid: int, text: str, m) -> bool:
        """The cue adjective modifies a following noun that is not the character ("lazy kids", "emotional attachment")."""
        w = m.group(1)
        if " " in w or "-" in w or w.lower().endswith("ing") or w.lower() in VERB_S:
            return False  # phrases and verbs take their own objects ("teasing Makoto", "attached to the town")
        nm = re.match(r"[ \t]+([A-Za-z][A-Za-z'\u2019-]*)", text[m.end():])
        if not nm:
            return False
        if PRED_NP.search(text[max(0, m.start() - 70): m.start()]):
            return False  # "Tsunade, an avid and extremely unlucky gambler": the noun phrase is the subject's predicate
        nxt = nm.group(1); low = nxt.lower()
        if low in NEXT_OK or low in PERSON_OK or low in TRAIT_OK or low.endswith("ly"):
            return False
        if nxt[0].isupper():
            return whose(cid, nxt) is not True  # "Clumsy Haruhiko", "Princess Euphemia": the cue labels them
        return True

    def cue_owned(cid: int, facet: str, pole: str, text: str, bio: bool) -> tuple[bool, str]:
        """(floor applies, reason). The nearest cast name before the cue word is this character's (or, in a bio, none precedes it;
        a possessive name "Benimaru's" is not a candidate), the word does not modify another noun, no pretence verb precedes it.
        In a bio a pronoun of the character's own gender after another name hands the clause back ("Unlike Yano, he's kind");
        recaps follow the nearest antecedent and need the name itself."""
        hits = list(cue_re[facet][pole].finditer(text or ""))
        if not hits:
            return False, "other"  # the row was a cue hit when scored, but the word has since left the lexicon: no floor
        g = (gender_of.get(cid) or "").lower()
        if bio:
            # a type name in a bio labels the bio's subject ("Yuno is obsessively in love with Yukiteru (Yandere)"), unless the
            # nearest pronoun before it is of another gender ("how he acted during his Chuunibyou days" in Kuzuha's bio)
            for m in hits:
                if TYPE_WORDS.fullmatch(m.group(1)):
                    last = [(mm.start(), "female" if PRON_F.fullmatch(mm.group(0)) else "male") for mm in re.finditer(r"\b(she|her|hers|herself|he|him|his|himself)\b", text[: m.start()], re.I)]
                    if not last or not g or last[-1][1] == g:
                        return True, "kept"
        own_pron = [p_ for p_, g_ in ((PRON_F, "female"), (PRON_M, "male")) if not g or g == g_] if bio else []
        reasons = []
        for m in hits:
            h = m.start()
            if PRETEND.search(text[max(0, h - 60): h]):
                reasons.append("pretence"); continue
            if modifies_other(cid, text, m):
                reasons.append("modifier"); continue
            prev, at = None, -1
            for mm in CAP.finditer(text, 0, h):
                if re.match(r"['\u2019]s\b", text[mm.end(): mm.end() + 3]):
                    continue  # possessive: "Goku's chest wound" does not make Goku the subject
                w = whose(cid, mm.group(1))
                if w is not None:
                    prev, at = w, mm.start()
            if prev is False and any(p_.search(text, at, h) for p_ in own_pron):
                prev = True
            if prev is True or (prev is None and bio):
                return True, "kept"
            reasons.append("other" if prev is False else "no_name")
        return False, reasons[0] if reasons else "other"

    def cue_negator(facet: str, pole: str, text: str) -> bool:
        """A matched cue phrase that contains its own negator ("lack of self-confidence")."""
        return any(NEG_IN_CUE.search(m.group(1)) for m in cue_re[facet][pole].finditer(text or ""))
    tp = C.OUT / "evidence_text.parquet"
    if tp.exists():
        df = pl.read_parquet(tp)
        has_pole = "pole" in df.columns
        # the cue floor must not override a clause the NLI confidently reads as the OPPOSITE pole: "an outstanding student ...
        # but clumsy" contains the ponkotsu cue "clumsy" while the model entails "capable" at 0.95 for the whole clause
        opp: dict[tuple, float] = {}
        if has_pole and "cue" in df.columns:
            sub = df.filter(pl.col("cue") != "").select("character_id", "facet", "clause_row")
            if sub.height:
                hit = df.join(sub.unique(), on=["character_id", "facet", "clause_row"], how="inner")
                for q in hit.iter_rows(named=True):
                    opp[(q["character_id"], q["facet"], q["clause_row"], q["pole"])] = float(q["p_entail"])
        for r in df.iter_rows(named=True):
            key = (r["character_id"], r["facet"])
            src = f"text_{r['source']}"
            if has_pole:  # pole-wise hypotheses: entailment only
                s_item = float(r["p_entail"])
                cue_tag = None
                neg_cue = bool(r.get("negated", False)) and r.get("cue") in (r["pole"], "both") and cue_negator(r["facet"], r["pole"], r["text"])
                if neg_cue:
                    cue_stats["neg_cue"] += 1
                if r.get("cue") in (r["pole"], "both") and (not r.get("negated", False) or neg_cue):
                    other = opp.get((r["character_id"], r["facet"], r["clause_row"], "low" if r["pole"] == "high" else "high"), 0.0)
                    ambiguous = r.get("cue") == "both" and not (r["facet"] in both_re and both_re[r["facet"]].search(r["text"] or ""))
                    if ambiguous:
                        cue_tag = "ambiguous"; cue_stats["ambiguous"] += 1
                    elif other < 0.5 or TYPE_WORDS.search(r["text"] or ""):  # the clause names a curated word of this pole ("closet pervert") and the model does not read it as the opposite; a type name ("hence being a tsundere") asserts both poles by definition
                        ok, why = cue_owned(r["character_id"], r["facet"], r["pole"], r["text"], bio=True)
                        if ok:
                            s_item = max(s_item, a.cue_floor); cue_tag = "type" if TYPE_WORDS.search(r["text"] or "") else True; cue_stats["kept"] += 1
                        else:
                            cue_tag = why; cue_stats[why] += 1
                if s_item >= 0.05:
                    lay = layer_of(r["text"])
                    if lay == "contrast":
                        # "despite/but": the part before the contrast is the surface, the part after the inner layer; the pole that
                        # the clause entails is assigned to the side whose cue matches, surface when undecidable
                        m = CONTRAST.search(r["text"])
                        if m:
                            head, tail = r["text"][: m.start()], r["text"][m.end():]
                            lay = "inner" if (INNER.search(tail) or (not SURFACE.search(head) and len(tail) > len(head))) else "surface"
                        else:  # both cue types without a contrast word: the later cue wins
                            si, ii = SURFACE.search(r["text"]), INNER.search(r["text"])
                            lay = "inner" if (ii and (not si or ii.start() > si.start())) else "surface"
                    if lay == "surface" and a.hedge_discount < 1 and (CONTRAST.search(r["text"]) or HEDGE.search(r["text"])):
                        # "although she may seem ordinary ...": the sentence itself says the appearance misleads; the surface layer keeps
                        # the reading, the fused value takes it at a discount (Noko Shikanoko read as eccentricity- from exactly this)
                        s_item *= a.hedge_discount
                    items[key].append({"source": src, "pole": r["pole"], "s": s_item, "text": r["text"][:220], "ref": r["clause_row"], "layer": lay, **({"cue": cue_tag} if cue_tag else {})})
            else:  # legacy single-hypothesis rows
                if r["p_entail"] >= 0.05:
                    items[key].append({"source": src, "pole": "high", "s": float(r["p_entail"]), "text": r["text"][:220], "ref": r["clause_row"]})
                if r["p_contra"] >= 0.05:
                    items[key].append({"source": src, "pole": "low", "s": float(r["p_contra"]), "text": r["text"][:220], "ref": r["clause_row"]})
        n_src["text"] = df.height
        for cid_, n_ in df.group_by("character_id").len().iter_rows():
            rows_by_cid[cid_] += int(n_)
    ep = C.OUT / "evidence_episodes.parquet"
    ep_items: dict[tuple[int, str], list[dict]] = defaultdict(list)  # kept separately for the early/late arc
    if ep.exists():
        df = pl.read_parquet(ep)
        opp_ep: dict[tuple, float] = {}
        if "cue" in df.columns:
            sub = df.filter(pl.col("cue") != "").select("character_id", "facet", "text")
            if sub.height:
                hit = df.join(sub.unique(), on=["character_id", "facet", "text"], how="inner")
                for q in hit.iter_rows(named=True):
                    opp_ep[(q["character_id"], q["facet"], q["text"], q["pole"])] = float(q["p_entail"])
        for r in df.iter_rows(named=True):
            key = (r["character_id"], r["facet"])
            p = r["p_entail"]
            cue_tag = None
            if r.get("cue") == r["pole"] and opp_ep.get((r["character_id"], r["facet"], r["text"], "low" if r["pole"] == "high" else "high"), 0.0) < 0.5:
                ok, why = cue_owned(r["character_id"], r["facet"], r["pole"], r["text"], bio=False)
                if ok:
                    p = max(float(p), a.cue_floor); cue_tag = "type" if TYPE_WORDS.search(r["text"] or "") else True; cue_stats["kept"] += 1
                else:
                    cue_tag = why; cue_stats[why] += 1
            if p >= 0.05:
                it = {"source": r["source"], "pole": r["pole"], "s": float(p), "text": f"ep {r['episode']:g}: {r['text'][:200]}", "ref": r["anime_id"], "pos": r["pos"], "key": r["text"][:120].lower(), **({"cue": cue_tag} if cue_tag else {})}
                items[key].append(it)
                ep_items[key].append(it)
        n_src["episodes"] = df.height
        for cid_, n_ in df.group_by("character_id").len().iter_rows():
            rows_by_cid[cid_] += int(n_)
    C.log(f"cue attribution: {cue_stats['kept']} cue floors kept; dropped: {cue_stats['other']} a co-cast name precedes the cue word, {cue_stats['modifier']} the word modifies another noun, "
          f"{cue_stats['pretence']} pretence verb in front, {cue_stats['no_name']} recap without the character's name in front; {cue_stats['ambiguous']} clauses with cue words of both poles left to the NLI; "
          f"{cue_stats['neg_cue']} negated clauses kept because the negator is part of the cue")
    ip = C.OUT / "evidence_image.parquet"
    if ip.exists():
        df = pl.read_parquet(ip)
        for r in df.iter_rows(named=True):
            key = (r["character_id"], r["facet"])
            items[key].append({"source": r["source"], "pole": r["pole"], "s": float(r["strength"]), "text": r.get("note", ""), "ref": r.get("ref")})
        n_src["image"] = df.height
    tp = C.OUT / "evidence_tags.parquet"  # 12b_evidence_tags.py: expression / eye tags of the character's Danbooru posts
    if tp.exists():
        df = pl.read_parquet(tp)
        for r in df.iter_rows(named=True):
            key = (r["character_id"], r["facet"])
            items[key].append({"source": r["source"], "pole": r["pole"], "s": float(r["strength"]), "text": r.get("note", ""), "ref": r.get("ref")})
        n_src["tags"] = df.height
    # the same sentence can arrive from two sources (a MAL synopsis copied from Wikipedia, the same bio on both sites):
    # keep one item per (pole, text) with the highest strength so the noisy-OR does not count it twice
    for key, its in items.items():
        best: dict[tuple, dict] = {}
        for it in its:
            k2 = (it["pole"], it.get("key") or (it.get("text") or "")[:120].lower(), "" if it.get("text") else it["source"])
            if k2 not in best or it["s"] > best[k2]["s"]:
                best[k2] = it
        items[key] = list(best.values())
    for key, its in ep_items.items():
        best = {}
        for it in its:
            k2 = (it["pole"], it.get("key") or (it.get("text") or "")[:120].lower())
            if k2 not in best or it["s"] > best[k2]["s"]:
                best[k2] = it
        ep_items[key] = list(best.values())
    C.log("fusing %d (character, facet) cells from %s (duplicates across sources merged)", len(items), n_src)
    F = np.zeros((len(cids), len(facets)), dtype=np.float32)
    H = np.zeros_like(F)
    L = np.zeros_like(F)
    Ht = np.zeros_like(F)  # text + episode sources only: labels for the image models (12_evidence_image.py) must not contain image evidence
    Lt = np.zeros_like(F)
    Hb = np.zeros_like(F)  # bio sources only (dispositional descriptions; episode sentences are situational)
    Lb = np.zeros_like(F)
    LAYERS = {lay: (np.zeros_like(F), np.zeros_like(F)) for lay in ("surface", "inner")}
    cov = np.zeros_like(F, dtype=np.int32)
    HP = np.zeros_like(F)  # plain noisy-OR without the standard of proof: diagnostic only (what each pole would have been)
    LP = np.zeros_like(F)
    payload: dict[int, dict] = {}
    src_counts: dict[str, int] = defaultdict(int)
    is_text = lambda it: it["source"].startswith(("text", "episode"))  # noqa: E731
    proof_stats = {"single_mention": 0, "weak_hints": 0, "cells": 0}

    def fuse(lst: list[dict], disc: float, robust: bool = False) -> tuple[float, int, bool]:
        """Noisy-OR over the items. robust=True (the model) adds the standard of proof: text/episode items at or above --min-strength count
        fully, except that a lone non-type-name item is taken at `disc`; weaker text items contribute only their best value.
        Returns (value, number of supporting text items, whether the discount was applied)."""
        strong_t = [it for it in lst if is_text(it) and it["s"] >= a.min_strength]
        if not robust:
            return noisy_or([it["w"] for it in lst]), len(strong_t), False
        ws = [it["w"] for it in lst if not is_text(it)]
        weak_t = [it for it in lst if is_text(it) and it["s"] < a.min_strength]
        applied = len(strong_t) == 1 and strong_t[0].get("cue") != "type" and disc < 1  # a type name ("a tsundere") asserts the pole by definition; a plain cue word is a search hit like any other
        ws += [it["w"] * (disc if applied else 1.0) for it in strong_t]
        if weak_t:
            ws += [max(it["w"] for it in weak_t)] if not a.no_weak_max else [it["w"] for it in weak_t]
        return noisy_or(ws), len(strong_t), applied

    for (cid, f), its in items.items():
        i, k = pos.get(cid), fpos.get(f)
        if i is None or k is None:
            continue
        for it in its:
            default = 0.6 if it["source"].startswith("episode_") else a.tag_reliability if it["source"] == "danbooru_tag" else 1.0  # episode sentences are action text; provisional until validated
            it["r"] = float(rel.get(it["source"], rel.get(it["source"].split("_")[0], default)))
            it["w"] = it["r"] * it["s"]
        hi = [it for it in its if it["pole"] == "high"]
        lo = [it for it in its if it["pole"] == "low"]
        disc = proof_weight(rows_by_cid.get(cid, 0))
        # the personality model carries the standard of proof (reviewer 2026-11-10: Piccolo kamidere, Erwin kamidere, Milim tennen
        # came from it and are right); the plain noisy-OR is kept beside it as a diagnostic
        HP[i, k], sup_h, _ = fuse(hi, disc)
        LP[i, k], sup_l, _ = fuse(lo, disc)
        H[i, k], _, disc_h = fuse(hi, disc, robust=True)
        L[i, k], _, disc_l = fuse(lo, disc, robust=True)
        for old_v, new_v, applied in ((HP[i, k], H[i, k], disc_h), (LP[i, k], L[i, k], disc_l)):
            if old_v >= 0.7 > new_v:
                proof_stats["single_mention" if applied else "weak_hints"] += 1
        proof_stats["cells"] += 1
        Ht[i, k] = fuse([it for it in hi if is_text(it)], disc, robust=True)[0]
        Lt[i, k] = fuse([it for it in lo if is_text(it)], disc, robust=True)[0]
        Hb[i, k] = fuse([it for it in hi if it["source"].startswith("text")], disc, robust=True)[0]
        Lb[i, k] = fuse([it for it in lo if it["source"].startswith("text")], disc, robust=True)[0]
        for lay, (Hl, Ll) in LAYERS.items():
            Hl[i, k] = fuse([it for it in hi if it.get("layer") == lay], disc, robust=True)[0]
            Ll[i, k] = fuse([it for it in lo if it.get("layer") == lay], disc, robust=True)[0]
        F[i, k] = H[i, k] - L[i, k]
        strong = [it for it in its if it["s"] >= a.min_strength]
        cov[i, k] = len(strong)
        for it in strong:
            src_counts[it["source"]] += 1
        top_hi = sorted(hi, key=lambda it: -it["w"])[: a.items]
        top_lo = sorted(lo, key=lambda it: -it["w"])[: a.items]
        arc = None
        eps_ = ep_items.get((cid, f), [])
        if len(eps_) >= 3:  # after cross-source dedupe; early and late thirds must both be represented
            early = [it for it in eps_ if it["pos"] <= 0.34]
            late = [it for it in eps_ if it["pos"] >= 0.66]
            if early and late:
                v_e = noisy_or([it["r"] * it["s"] for it in early if it["pole"] == "high"]) - noisy_or([it["r"] * it["s"] for it in early if it["pole"] == "low"])
                v_l = noisy_or([it["r"] * it["s"] for it in late if it["pole"] == "high"]) - noisy_or([it["r"] * it["s"] for it in late if it["pole"] == "low"])
                arc = {"early": round(v_e, 3), "late": round(v_l, 3), "shift": round(v_l - v_e, 3)}
        d = payload.setdefault(cid, {"extra": {"facets": {}}})
        d["extra"]["facets"][f] = {
            "arc": arc, "tension": round(float(min(H[i, k], L[i, k])), 3),  # both poles evidenced (tsundere-style duality)
            "value": round(float(F[i, k]), 3), "high": round(float(H[i, k]), 3), "low": round(float(L[i, k]), 3), "coverage": int(cov[i, k]),
            "support": [sup_h, sup_l], **({"plain": [round(float(HP[i, k]), 3), round(float(LP[i, k]), 3)]} if (abs(HP[i, k] - H[i, k]) > 0.005 or abs(LP[i, k] - L[i, k]) > 0.005) else {}),
            **({"proof_discount": {"factor": round(disc, 2), "poles": [p_ for p_, ap_ in (("high", disc_h), ("low", disc_l)) if ap_]}} if (disc_h or disc_l) else {}),
            "driver": (max(its, key=lambda it: it["w"])["source"] if its else None),
            "layers": {lay: [round(float(LAYERS[lay][0][i, k]), 3), round(float(LAYERS[lay][1][i, k]), 3)] for lay in LAYERS if LAYERS[lay][0][i, k] > 0 or LAYERS[lay][1][i, k] > 0},
            "items": [{"pole": it["pole"], "source": it["source"], "s": round(it["s"], 3), "r": round(it["r"], 2), "text": it["text"], **({"layer": it["layer"]} if it.get("layer") and it["layer"] != "unspecified" else {}), **({"pos": it["pos"]} if "pos" in it else {}), **({"cue": it["cue"]} if it.get("cue") else {})} for it in top_hi + top_lo],
        }
    for cid, d in payload.items():
        d["extra"]["n_facets_with_evidence"] = int(sum(1 for v in d["extra"]["facets"].values() if v["coverage"] > 0))
        d["extra"]["rows_tested"] = int(rows_by_cid.get(cid, 0))
        d["extra"]["proof_weight"] = round(proof_weight(rows_by_cid.get(cid, 0)), 3)
    C.log("standard of proof: of %d cells, %d leave the pronounced range as single mentions in long texts, %d because weak hints do not add up (rows %s, floor %.2f)",
          proof_stats["cells"], proof_stats["single_mention"], proof_stats["weak_hints"], a.proof_rows, a.proof_floor)
    C.save_array("facet_evidence", F)
    C.save_array("facet_evidence_high", H)
    C.save_array("facet_evidence_low", L)
    C.save_array("facet_evidence_plain_high", HP)  # diagnostic: without the standard of proof
    C.save_array("facet_evidence_plain_low", LP)
    C.save_array("facet_evidence_textonly", Ht - Lt)  # bio + episode evidence only
    C.save_array("facet_evidence_bioonly", Hb - Lb)  # bio evidence only: training labels for the image models
    for lay, (Hl, Ll) in LAYERS.items():
        C.save_array(f"facet_evidence_{lay}_high", Hl)
        C.save_array(f"facet_evidence_{lay}_low", Ll)
    n_lay = {lay: int(((LAYERS[lay][0] > 0) | (LAYERS[lay][1] > 0)).sum()) for lay in LAYERS}
    C.log("layered evidence cells: %s (of %d with any evidence)", n_lay, int(((H > 0) | (L > 0)).sum()))
    # text-only, single-source facet values (AniList bio only / MAL bio only) for the consistency check of fits on evidence
    for src_name in ("anilist", "mal"):
        Fs = np.zeros_like(F)
        for (cid, f), its in items.items():
            i, k = pos.get(cid), fpos.get(f)
            if i is None or k is None:
                continue
            sub = [it for it in its if it["source"] == f"text_{src_name}"]
            disc = proof_weight(rows_by_cid.get(cid, 0))
            Fs[i, k] = fuse([it for it in sub if it["pole"] == "high"], disc, robust=True)[0] - fuse([it for it in sub if it["pole"] == "low"], disc, robust=True)[0]
        C.save_array(f"facet_evidence_{src_name}", Fs)
        Hs, Ls = np.zeros_like(F), np.zeros_like(F)
        for (cid, f), its in items.items():
            i, k = pos.get(cid), fpos.get(f)
            if i is None or k is None:
                continue
            sub = [it for it in its if it["source"] == f"text_{src_name}"]
            disc = proof_weight(rows_by_cid.get(cid, 0))
            Hs[i, k] = fuse([it for it in sub if it["pole"] == "high"], disc, robust=True)[0]
            Ls[i, k] = fuse([it for it in sub if it["pole"] == "low"], disc, robust=True)[0]
        C.save_array(f"facet_evidence_{src_name}_high", Hs)
        C.save_array(f"facet_evidence_{src_name}_low", Ls)
    C.save_json("facet_evidence_meta", {"facets": facets, "min_strength": a.min_strength, "sources": dict(src_counts), "reliability": rel})
    covered = (cov > 0).mean(0)
    meta = {"archetypes": [], "metrics": {"n_characters": len(payload), "facets_covered_share": {f: round(float(covered[k]), 3) for k, f in enumerate(facets)},
                                          "value_sd": {f: round(float(F[:, k].std()), 3) for k, f in enumerate(facets)}, "sources": dict(src_counts), "reliability": rel},
            "inputs": {"text": tp.exists(), "episodes": ep.exists(), "image": ip.exists(), "fusion": "noisy-OR per pole with the standard of proof (weak hints: best only; lone non-cue mention discounted by text volume), value = high - low; arc = late third - early third of the show"}, "facet_names": facets}
    C.write_experiment("evidence_profile", "signal", {"min_strength": a.min_strength}, meta, payload)
    C.log("coverage share per facet: %s", {f: round(float(covered[k]), 2) for k, f in enumerate(facets)})
    fam = C.famous_ids(cids)
    for n, c in list(fam.items())[:14]:
        i = pos[c]
        o = np.argsort(-np.abs(F[i]))[:4]
        C.log("%-22s %s", n, "  ".join(f"{facets[k]}{'+' if F[i, k] > 0 else '-'}{abs(F[i, k]):.2f}(n{cov[i, k]})" for k in o))


if __name__ == "__main__":
    main()
