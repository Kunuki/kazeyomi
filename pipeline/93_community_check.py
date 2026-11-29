"""Community check (reviewer, 2026-11-13: "compare the results with how people talk about characters in forums and similar").

Two fan sources the personality model never read, for the characters of the focus shows (the review sheet):
  wiki     the "Personality" section of the character's page on the show's Fandom wiki (MediaWiki API, identified client, one host at
           a time, 0.5 requests/s, cached under data/raw/fandom/). Read deterministically: dere type names attributed to the character
           (no other cast name before the word in its sentence) and the curated cue words of every facet pole (common.cue_regex; a
           sentence with a negator before the word is skipped).
  danbooru how fans tag the character's pictures: post counts of "<character tag> <tag>" for the type and trait tags that exist on
           Danbooru (tsundere, yandere, mesugaki, chuunibyou, kuudere; smug, shy, sleepy, clumsy, expressionless, crazy), against the
           character's total; a share >= 3% with >= 5 posts counts as the community reading.
Forums proper (Reddit, MAL forums) need accounts or block scripted clients; TV Tropes and Anime-Planet block scripted requests (README).
Nothing here changes the frozen model; the flags go to the Review tab with the internal audit (92).
Flags: C1 community type missed (named by the wiki or tagged by fans, not in our top three)
       C2 community pole contradicted (the wiki's cue words say one pole, we have the opposite pronounced >= 0.7)
       C3 fan tag contradicted (fans tag shy / smug / sleepy / clumsy / expressionless, we have the opposite pole pronounced)
Agreement rates are written too, so the flags can be read against how often the sources agree.
--scope corpus (reviewer, 2026-11-20, after the full-corpus run: "go through our results and see if it matches the characters
according to fan discussions"): the same check over the --n most prominent characters of the corpus (prominence picks whom fans
write about; it is never scored), grouped by their best-known franchise; the franchise's wiki is found by trying slugs of its
titles (siteinfo, cached in community/hosts.json). Outputs community_check_corpus.json (the focus file stays as it is).
usage: uv run python pipeline/93_community_check.py [--fetch] [--analyse] [--scope focus|corpus] [--n 2000]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import config, db, http  # noqa: E402

OUT = C.OUT / "community"
LEX = Path(__file__).resolve().parent / "lexicon_curated.json"
WIKI_CANDIDATES = {
    "Chuunibyou demo Koi ga Shitai!": ["chuunibyou", "chuunibyou-demo-koi-ga-shitai", "love-chunibyo-other-delusions"],
    "Dragon Ball": ["dragonball"], "Lucky Star": ["luckystar", "lucky-star"], "Made in Abyss": ["madeinabyss", "made-in-abyss"],
    "Naruto": ["naruto"], "Redo of Healer": ["redo-of-healer", "kaifuku-jutsushi-no-yarinaoshi"],
    "Seitokai ni mo Ana wa Aru!": [],  # no wiki; "seitokai" is Seitokai Yakuindomo's "Shikanoko Nokonoko Koshitantan": ["shikanoko-nokonoko-koshitantan", "shikanoko", "my-deer-friend-nokotan"],
    "Shingeki no Kyojin": ["attackontitan"], "Tensei shitara Slime Datta Ken": ["tensura", "tensei-shitara-slime-datta-ken"], "Youjo Senki": ["youjo-senki", "saga-of-tanya-the-evil"],
}
DANB_TYPES = {"tsundere": "tsundere", "yandere": "yandere", "mesugaki": "mesugaki", "chuunibyou": "chuunibyou", "kuudere": "kuudere"}
DANB_TRAITS = {"smug": ("smugness", "high"), "shy": ("sociability", "low"), "sleepy": ("sleepiness", "high"), "clumsy": ("ponkotsu", "high"), "expressionless": ("expressiveness", "low"), "crazy": ("eccentricity", "high")}
TYPE_RE = re.compile(r"\b(tsundere|yandere|kuudere|dandere|deredere|bakadere|himedere|kamidere|sadodere|undere|mesugaki|ponkotsu|ojou-?sama|oujidere|chuunibyou|tennen)\b", re.I)
TYPE_MAP = {"ojou-sama": "oujidere/ojou", "ojousama": "oujidere/ojou", "oujidere": "oujidere/ojou"}
ARC = re.compile(r"\b(initially|at first|as a child|in (?:his|her|their) youth|became|becomes|become|started to|begins? to|began to|grew|no longer|used to|later|eventually|after (?:the|his|her|their))\b", re.I)  # arc change: the sentence is about another stage
NEG = re.compile(r"\b(not|never|no longer|hardly|isn't|wasn't|doesn't|didn't|lack(?:s|ing)?|without|anything but)\b[^.]{0,30}$", re.I)


def wiki_get(host: str, params: dict) -> dict:
    try:
        r = http.get(f"https://{host}.fandom.com/api.php", source="fandom", params={**params, "format": "json"})
        return r.json() if r.status == 200 and r.text else {}
    except Exception:  # noqa: BLE001  (a wiki that does not exist answers 404 / 410)
        return {}


def clean_wikitext(t: str) -> str:
    t = re.sub(r"<ref[^>]*?/>|<ref[^>]*>.*?</ref>", " ", t, flags=re.S)
    for _ in range(3):
        t = re.sub(r"\{\{[^{}]*\}\}", " ", t)
    t = re.sub(r"\[\[(?:File|Image):[^\]]*\]\]", " ", t)
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", t)
    t = re.sub(r"'{2,}", "", t); t = re.sub(r"<[^>]+>", " ", t); t = re.sub(r"^=+.*?=+\s*$", " ", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip()


SEASON = re.compile(r"\s*(?:\([^)]*\)|\b(?:the\s+)?(?:final\s+)?season\s*\d*\b|\b\d+(?:st|nd|rd|th)\s+season\b|\bpart\s*\d+\b|\b\d+$|\bshippuu?den\b|\bbrotherhood\b|\bkai\b).*$", re.I)
STOP = {"the", "and", "season", "wiki", "anime", "tv", "wa", "no", "ga", "ni", "wo", "to"}


def base_title(t: str) -> str:
    head = t.split(":")[0]
    return SEASON.sub("", head if len(head.strip()) > 3 else t).strip()


def title_words(t: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", base_title(t).lower()) if w]


def host_candidates(titles: list[str]) -> list[str]:
    """Fandom sub-domain guesses, most specific first: the base title, its head before punctuation ("Re:ZERO -Starting..." -> rezero),
    the raw title ("Mob Psycho 100"), the first two words, then single distinctive words."""
    out, singles = [], []
    for t in titles:
        words = title_words(t or "")
        if not words:
            continue
        head = re.findall(r"[a-z0-9]+", re.split(r"\s[-!(~]|[!?(]", (t or "").lower())[0])
        raw = re.findall(r"[a-z0-9]+", (t or "").lower().split(":")[0] if len((t or "").split(":")[0]) > 3 else (t or "").lower())
        for c in ("".join(words), "-".join(words), "".join(head), "".join(raw), "-".join(raw), "".join(words[:2])):
            if c and len(c) >= 4 and c not in out:
                out.append(c)
        singles += [w for w in words if len(w) >= 4 and w not in STOP]
    for w in singles:
        if w not in out:
            out.append(w)
    return out[:9]


def corpus_sample(n: int) -> list[dict]:
    """The n most prominent characters (corpus order) grouped by their best-known franchise: [{name, cands, cids}]."""
    cids = C.load_json("char_ids")[:n]
    groups: dict[str, dict] = {}
    for ch in [cids[i:i + 900] for i in range(0, len(cids), 900)]:
        q = ",".join("?" * len(ch)); seen = set()
        for r in db.all_rows(f"SELECT ca.character_id, a.title, a.title_english FROM character_anime ca JOIN anime a USING(anime_id) WHERE ca.character_id IN ({q}) "
                             f"ORDER BY ca.character_id, COALESCE(a.popularity, 0) DESC", tuple(ch)):
            if r["character_id"] in seen:
                continue
            seen.add(r["character_id"])
            cands = host_candidates([r["title_english"], r["title"]])
            key = cands[0] if cands else "?"
            g = groups.setdefault(key, {"name": base_title(r["title_english"] or r["title"] or ""), "cands": cands, "cids": [],
                                        "variants": [sorted({w for w in title_words(t) if len(w) >= 3} - STOP) for t in (r["title_english"], r["title"]) if t]})
            g["cids"].append(r["character_id"])
    rank = {c: i for i, c in enumerate(cids)}
    for g in groups.values():
        g["cids"].sort(key=lambda c: rank[c])
    return sorted(groups.values(), key=lambda g: rank[g["cids"][0]])


def find_host(g: dict, hosts: dict) -> str | None:
    """The franchise's Fandom wiki: the first title slug whose wiki answers and whose site name shares a word with a title."""
    if g["name"] in hosts:
        return hosts[g["name"]]
    host = None
    for h in g["cands"]:
        si = ((wiki_get(h, {"action": "query", "meta": "siteinfo"}).get("query") or {}).get("general") or {})
        site = set(re.findall(r"[a-z0-9]{3,}", (si.get("sitename") or "").lower()))
        hit = lambda v: {w for w in v if w in site or any(x.startswith(w) for x in site if len(w) >= 5)}  # noqa: E731  ("Narutopedia")
        flat = re.sub(r"[^a-z0-9]", "", (si.get("sitename") or "").lower())
        if si and (any(v and len(hit(v)) >= min(2, len(v)) for v in g["variants"])  # e.g. "tokyo" alone is not Tokyo Ghoul's wiki
                   or (len(h) >= 6 and h.replace("-", "") in flat)):  # "Re:Zero Wiki" for rezero, "Evangelion Wiki" for evangelion
            host = h
            break
    hosts[g["name"]] = host
    (OUT / "hosts.json").write_text(json.dumps(hosts, ensure_ascii=False, indent=0))
    return host


def fetch_wiki_chars(host: str, cids: list[int], names: dict, wiki: dict, wiki_path: Path) -> None:
    for cid in cids:
        if str(cid) in wiki:
            continue
        nm = names.get(cid, "")
        hit = wiki_get(host, {"action": "opensearch", "search": nm, "limit": 3})
        titles = hit[1] if isinstance(hit, list) and len(hit) > 1 else []
        if not titles and len(nm.split()) == 2:  # "Ackerman Levi" order on some wikis
            hit = wiki_get(host, {"action": "opensearch", "search": " ".join(reversed(nm.split())), "limit": 3})
            titles = hit[1] if isinstance(hit, list) and len(hit) > 1 else []
        rec = {"host": host, "title": None, "personality": None}
        if titles:
            title = titles[0]
            secs = (wiki_get(host, {"action": "parse", "page": title, "prop": "sections", "redirects": 1}).get("parse") or {}).get("sections") or []
            sec = next((s for s in secs if re.match(r"personality", s.get("line", ""), re.I)), None)
            rec["title"] = title
            if sec:
                wt = ((wiki_get(host, {"action": "parse", "page": title, "prop": "wikitext", "section": sec["index"], "redirects": 1}).get("parse") or {}).get("wikitext") or {}).get("*", "")
                rec["personality"] = clean_wikitext(wt)[:12000]
        wiki[str(cid)] = rec
        wiki_path.write_text(json.dumps(wiki, ensure_ascii=False))


def fetch_corpus(part: str, n: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    groups = corpus_sample(n)
    all_cids = [c for g in groups for c in g["cids"]]
    C.log("corpus scope: %d characters in %d franchises", len(all_cids), len(groups))
    if part in ("both", "wiki"):
        wiki_path = OUT / "wiki.json"
        wiki = json.loads(wiki_path.read_text()) if wiki_path.exists() else {}
        hosts = json.loads((OUT / "hosts.json").read_text()) if (OUT / "hosts.json").exists() else {}
        names = C.names(all_cids)
        for i, g in enumerate(groups):
            if all(str(c) in wiki for c in g["cids"]):
                continue
            host = find_host(g, hosts)
            if not host:
                for c in g["cids"]:
                    wiki[str(c)] = {"host": None, "title": None, "personality": None}
                wiki_path.write_text(json.dumps(wiki, ensure_ascii=False))
                continue
            fetch_wiki_chars(host, g["cids"], names, wiki, wiki_path)
            C.log("wiki %d/%d %s (%s): %d characters; total %d looked up, %d with a personality section", i + 1, len(groups), g["name"], host, len(g["cids"]),
                  len(wiki), sum(1 for v in wiki.values() if v.get("personality")))
    if part in ("both", "danbooru"):
        fetch_danbooru(all_cids)


def fetch(part: str = "both", per_show: int = 60) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if part == "danbooru":
        return fetch_danbooru()
    shows = C.focus_shows(include_contrast=True)
    wiki_path = OUT / "wiki.json"
    wiki = json.loads(wiki_path.read_text()) if wiki_path.exists() else {}
    names = C.names(C.focus_characters(include_contrast=True))
    for sh in shows:
        cands = WIKI_CANDIDATES.get(sh["name"], [])
        host = next((h for h in cands if wiki_get(h, {"action": "query", "meta": "siteinfo"}).get("query")), None)
        cast = C.focus_characters(include_contrast=True)
        q = " OR ".join("lower(a.title) LIKE ? OR lower(a.title_english) LIKE ?" for _ in sh["patterns"])
        cids = [r["character_id"] for r in db.all_rows(f"SELECT DISTINCT ca.character_id FROM character_anime ca JOIN anime a USING(anime_id) WHERE {q}", tuple(x for p_ in sh["patterns"] for x in (p_, p_)))]
        rank = {c: i for i, c in enumerate(C.load_json("char_ids"))}
        cids = sorted((c for c in cids if c in set(cast)), key=lambda c: rank.get(c, 10 ** 6))[:per_show]  # the most prominent first (0.5 requests/s per wiki)
        C.log("%s: wiki %s, %d characters", sh["name"], host or "NOT FOUND", len(cids))
        if not host:
            continue
        fetch_wiki_chars(host, cids, names, wiki, wiki_path)
    C.log("wiki: %d characters looked up, %d with a personality section", len(wiki), sum(1 for v in wiki.values() if v.get("personality")))
    if part == "wiki":
        return
    fetch_danbooru()


def fetch_danbooru(cast: list[int] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dpath = OUT / "danbooru_counts.json"
    dc = json.loads(dpath.read_text()) if dpath.exists() else {}
    cast = cast or C.focus_characters(include_contrast=True)
    # counts.json is an expensive endpoint: Danbooru answered 429 at the default 2/s during the corpus fetch, so this check runs at 0.5/s
    config.HOST_LIMITS["danbooru.donmai.us"] = config.HostLimit(rate_per_sec=0.5, burst=1)
    q = ",".join("?" * len(cast))
    tags = {r["character_id"]: r["source_id"] for r in db.all_rows(f"SELECT character_id, source_id FROM character_source WHERE source='danbooru' AND character_id IN ({q})", tuple(cast))}
    todo = [(c, t) for c, t in tags.items() if str(c) not in dc]
    for i, (cid, tag) in enumerate(todo):
        rec = {"tag": tag}
        for t in [None] + list(DANB_TYPES) + list(DANB_TRAITS):
            r = http.get("https://danbooru.donmai.us/counts/posts.json", source="danbooru", params={"tags": tag if t is None else f"{tag} {t}"})
            try:
                rec[t or "_total"] = int(r.json()["counts"]["posts"])
            except Exception:  # noqa: BLE001
                rec[t or "_total"] = None
        dc[str(cid)] = rec
        if i % 20 == 0:
            dpath.write_text(json.dumps(dc)); C.log("danbooru counts: %d / %d to fetch (%d cached in all)", i, len(todo), len(dc))
    dpath.write_text(json.dumps(dc))
    C.log("danbooru counts: %d characters", len(dc))


def analyse(scope: str = "focus", n: int = 2000) -> None:
    lex = json.loads(LEX.read_text()); F = lex["facets"]
    cue = {(f, p): C.cue_regex(F[f][p]) for f in F for p in ("high", "low")}
    wiki = json.loads((OUT / "wiki.json").read_text()) if (OUT / "wiki.json").exists() else {}
    dc = json.loads((OUT / "danbooru_counts.json").read_text()) if (OUT / "danbooru_counts.json").exists() else {}
    focus = set(C.focus_characters(include_contrast=True))
    cast = sorted(focus) if scope == "focus" else [c for g in corpus_sample(n) for c in g["cids"]]
    con = C.ensure_exp_db()
    rev = {cid: json.loads(pj) for cid, pj in con.execute("SELECT character_id, payload_json FROM result WHERE experiment='review'")}
    con.close()
    names = C.names(cast); tok_index, anime_of = C.name_token_index(cast)
    import statistics
    base = {t: statistics.median([(v.get(t) or 0) / v["_total"] for v in dc.values() if (v.get("_total") or 0) >= 20] or [0]) for t in list(DANB_TYPES) + list(DANB_TRAITS)}
    flags, stats, mentions = [], Counter(), []
    by_type: dict[str, Counter] = {t: Counter() for t in list(DANB_TYPES.values()) + ["tsundere", "yandere", "kuudere", "dandere", "deredere", "bakadere", "himedere", "kamidere",
                                                                                       "sadodere", "undere", "genki", "oujidere/ojou", "ponkotsu", "tennen", "chuunibyou"]}
    per_char = {}
    for cid in cast:
        p = rev.get(cid) or {}; dere = p.get("dere") or {}; fp = p.get("facet_poles") or {}
        ranked = sorted(dere, key=lambda k: -dere[k]); top3 = [k for k in ranked[:3] if dere[k] > 0]
        own = C.name_tokens(names.get(cid, ""))
        comm_types, comm_poles, src, wiki_pole = Counter(), {}, {}, {}
        wr = wiki.get(str(cid)) or {}
        title_toks = set(re.findall(r"[A-Za-z][\w'-]{2,}", (wr.get("title") or "")))
        w = wr.get("personality") if own & title_toks else None  # the search hit must carry one of the character's name parts
        if w:
            stats["wiki_with_section"] += 1
            for sent in re.split(r"(?<=[.!?])\s+", w):
                for m in TYPE_RE.finditer(sent):
                    caps = [x for x in re.findall(r"\b[A-Z][\w'-]{2,}\b", sent[: m.start()]) if x in tok_index and x not in own]
                    if caps and not any(x in own for x in re.findall(r"\b[A-Z][\w'-]{2,}\b", sent[: m.start()])):
                        continue
                    t = TYPE_MAP.get(m.group(1).lower(), m.group(1).lower()); comm_types[t] += 1; src[t] = ("wiki", sent[:260])
                # pole evidence: the sentence is about the character (a name part or a leading pronoun, no other cast member named
                # before the cue), not about another stage of their arc; a pole counts when >= 2 sentences carry it and the
                # opposite pole has at most half as many
                if ARC.search(sent) or not (any(x in own for x in re.findall(r"\b[A-Z][\w'-]{2,}\b", sent)) or re.match(r"\s*(He|She|They|His|Her|Their)\b", sent)):
                    continue
                for (f, pole), rx in cue.items():
                    for m in rx.finditer(sent):
                        before = sent[: m.start()]
                        if NEG.search(before[-40:]) or any(x in tok_index and x not in own for x in re.findall(r"\b[A-Z][\w'-]{2,}\b", before)):
                            continue
                        wiki_pole.setdefault((f, pole), []).append(sent[:260]); break
        for (f, pole), sents in wiki_pole.items():
            opp = len(wiki_pole.get((f, "low" if pole == "high" else "high"), []))
            if len(sents) >= 2 and opp * 2 <= len(sents):
                comm_poles[(f, pole)] = " / ".join(sents[:2])
        d = dc.get(str(cid)) or {}
        tot = d.get("_total") or 0
        if tot >= 20:
            stats["danbooru_with_posts"] += 1
            for t, typ in DANB_TYPES.items():
                n = d.get(t) or 0
                if n >= 5 and n / tot >= 0.03:
                    comm_types[typ] += 1; src.setdefault(typ, ("danbooru", f"{n} of {tot} posts tagged {t} ({100 * n / tot:.0f}%)"))
            for t, (f, pole) in DANB_TRAITS.items():
                n = d.get(t) or 0
                if n >= 5 and n / tot >= max(0.03, 3 * base[t]):
                    comm_poles.setdefault((f, pole), f"fans tag {n} of {tot} posts '{t}' ({100 * n / tot:.0f}%)")
        if not comm_types and not comm_poles:
            continue
        per_char[cid] = {"types": dict(comm_types), "poles": [f"{f}{'+' if p_ == 'high' else '-'}" for f, p_ in comm_poles]}
        for t in comm_types:
            if t not in dere:
                continue
            stats["type_mentions"] += 1; by_type[t]["n"] += 1; by_type[t][src[t][0]] += 1
            if t in top3:
                stats["type_agree"] += 1; by_type[t]["top3"] += 1
                by_type[t]["top1"] += t == (ranked[0] if dere.get(ranked[0], 0) > 0 else None)
            else:
                s_, q_ = src[t]
                flags.append({"character_id": cid, "name": names.get(cid, str(cid)), "check": "C1 community type missed", "severity": "high" if dere.get(t, 0) < 0.2 else "medium", "focus": cid in focus,
                              "detail": f"{'the fan wiki calls the character' if s_ == 'wiki' else 'fans tag the character'} {t}; model {t} {dere.get(t, 0):.2f}, top {', '.join(f'{k} {dere[k]:.2f}' for k in top3)}", "quote": q_, "source": s_})
        for (f, pole), q_ in comm_poles.items():
            hi, lo = (fp.get(f) or [0, 0])
            mine, other = (hi, lo) if pole == "high" else (lo, hi)
            stats["pole_mentions"] += 1
            mentions.append({"character_id": cid, "pole": f"{f}{'+' if pole == 'high' else '-'}", "ours": round(mine or 0, 3), "opposite": round(other or 0, 3),
                             "source": "danbooru" if q_.startswith("fans tag") else "wiki", "quote": q_[:300],
                             "verdict": "agree" if (mine or 0) >= 0.5 else "contradicted" if (other or 0) >= 0.7 else "lean" if (mine or 0) >= 0.3 and (mine or 0) > (other or 0) else "silent"})
            if (mine or 0) >= 0.5:
                stats["pole_agree"] += 1
            elif (other or 0) >= 0.7:
                fan = q_.startswith("fans tag")
                flags.append({"character_id": cid, "name": names.get(cid, str(cid)), "check": "C3 fan tag contradicted" if fan else "C2 community pole contradicted", "severity": "medium", "focus": cid in focus,
                              "detail": f"{'fans' if fan else 'the fan wiki'} say {f}{'+' if pole == 'high' else '-'}; we have the opposite pole {other:.2f} (ours {mine or 0:.2f})", "quote": q_, "source": "danbooru" if fan else "wiki"})
            else:
                stats["pole_silent"] += 1
                stats["pole_lean"] += (mine or 0) >= 0.3 and (mine or 0) > (other or 0)  # below "pronounced" but the same direction
    rates = {"type_agreement": round(stats["type_agree"] / max(1, stats["type_mentions"]), 3), "pole_agreement": round(stats["pole_agree"] / max(1, stats["pole_mentions"]), 3),
             "pole_silent": round(stats["pole_silent"] / max(1, stats["pole_mentions"]), 3),
             "pole_lean": round(stats["pole_lean"] / max(1, stats["pole_mentions"]), 3), "pole_contradicted": round(sum(1 for f in flags if f["check"][:2] in ("C2", "C3")) / max(1, stats["pole_mentions"]), 3),
             "by_type": {t: dict(v) for t, v in by_type.items() if v}, "n_characters_checked": len(cast), "n_characters_with_fan_reading": len(per_char), **{f"n_{k}": v for k, v in stats.items()}, "danbooru_base": base}
    (OUT / ("community_check.json" if scope == "focus" else "community_check_corpus.json")).write_text(json.dumps({"rates": rates, "flags": flags, "per_character": {str(k): v for k, v in per_char.items()}, "mentions": mentions}, ensure_ascii=False))
    C.log("community check: %s; %d flags (%s)", rates, len(flags), Counter(f["check"] for f in flags))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", choices=["both", "wiki", "danbooru"], nargs="?", const="both", default=None); ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--per-show", type=int, default=60)
    ap.add_argument("--scope", choices=["focus", "corpus"], default="focus"); ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    if a.fetch:
        fetch_corpus(a.fetch, a.n) if a.scope == "corpus" else fetch(a.fetch, a.per_show)
    if a.analyse or not a.fetch:
        analyse(a.scope, a.n)


if __name__ == "__main__":
    main()
