"""Anime-first assignment of Danbooru character tags.

Why: `danbooru.find_tag` matches names globally, so an alias like "Joker" (Doflamingo) lands on
joker_(persona_5), and the romaji wildcard path cannot tell erza_scarlet from erza_knightwalker.
Here the anime is pinned down first and names are matched only inside it, the same scoping the MAL
resolver uses:

  1. copyright tag per anime: majority vote over `tag_string_copyright` in the cached posts of
     characters already matched by native name (zero requests); fallback: tags.json name search.
  2. character tags of that copyright: related_tag.json (category=character, at most 500),
     one cached request per copyright.
  3. per character: rapidfuzz token-set similarity between name variants and candidate tag bases,
     accepted only with a clear margin over the runner-up.

`run()` writes decisions to `danbooru_assign` (dry run); `apply()` updates `danbooru_tag`,
drops the data of rejected matches and fetches tag profiles for new assignments.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from collections import Counter, defaultdict

from rapidfuzz import fuzz

from .. import config, db, http
from ..resolve import names
from . import danbooru

log = logging.getLogger(__name__)

ACCEPT = 90  # best score needed to assign
REVIEW = 75  # best score needed to list for human review
MARGIN = 8  # best must beat the runner-up by this much
COPYRIGHT_SHARE = 0.25  # secondary copyright tags with at least this vote share are included
_STOP_COPYRIGHT = {"original", "commission", "real_life", "voiceroid", "nijisanji", "hololive", "virtual_youtuber"}
_QUAL = re.compile(r"_\([^)]*\)$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS danbooru_copyright (
    anime_id   INTEGER PRIMARY KEY REFERENCES anime(anime_id),
    copyrights TEXT,            -- JSON list of copyright tags
    method     TEXT,            -- votes | search | none
    votes      INTEGER
);
CREATE TABLE IF NOT EXISTS danbooru_assign (
    character_id    INTEGER PRIMARY KEY REFERENCES character(character_id),
    old_status      TEXT,
    old_tag         TEXT,
    new_tag         TEXT,
    score           REAL,
    second          REAL,
    copyright       TEXT,
    decision        TEXT NOT NULL,   -- confirm | assign | reassign | reject | review | none | no_copyright
    candidates_json TEXT,
    applied         INTEGER NOT NULL DEFAULT 0,
    created_at      INTEGER
);
"""


def _ensure() -> None:
    with db.tx() as conn:
        conn.executescript(SCHEMA)


def tag_base(tag: str) -> str:
    """'monkey_d._luffy' -> 'd luffy monkey' (qualifier stripped, normalised, order-independent)."""
    return " ".join(sorted(names.normalize(_QUAL.sub("", tag).replace("_", " ")).split()))


def _cached_posts(tag: str) -> list[dict]:
    url = f"{config.DANBOORU_URL}/posts.json"
    params = {"tags": f"{tag} rating:g", "limit": danbooru.POSTS_SAMPLE}
    path = http._cache_path(danbooru.SOURCE, url + "?" + json.dumps(params, sort_keys=True), "json")
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text() or "[]")
    except json.JSONDecodeError:
        return []


# ---------------------------------------------------------------- step 1: copyright per anime


_POSTS_CP_CACHE: dict[str, list[tuple[str, float]]] = {}


def _posts_copyrights(tag: str) -> list[tuple[str, float]]:
    """Copyright tags in a character tag's cached posts, with their share (>= 0.3), most common first."""
    if tag in _POSTS_CP_CACHE:
        return _POSTS_CP_CACHE[tag]
    _POSTS_CP_CACHE[tag] = _compute_posts_copyrights(tag)
    return _POSTS_CP_CACHE[tag]


def _compute_posts_copyrights(tag: str) -> list[tuple[str, float]]:
    posts = _cached_posts(tag)
    if len(posts) < 10:
        return []
    c: Counter = Counter()
    for p in posts:
        for ct in (p.get("tag_string_copyright") or "").split():
            if ct not in _STOP_COPYRIGHT:
                c[ct] += 1
    return [(ct, n / len(posts)) for ct, n in c.most_common(4) if n / len(posts) >= 0.3]


def title_match(copyright: str, titles: list[str]) -> bool:
    b = tag_base(copyright)
    return bool(b) and any(fuzz.token_set_ratio(b, tag_base(t)) >= 80 for t in titles)


def _title_strings(anime: dict) -> list[str]:
    out = [anime["title"], anime.get("title_english")]
    try:
        out += json.loads(anime.get("synonyms") or "[]")[:6]
    except json.JSONDecodeError:
        pass
    seen, uniq = set(), []
    for t in out:
        if t and not names.is_cjk(t) and names.normalize(t) and names.normalize(t) not in seen:
            seen.add(names.normalize(t))
            uniq.append(t)
    return uniq[:6]


def _vote_copyrights(anime_ids: set[int], titles_of: dict[int, list[str]]) -> dict[int, tuple[list[str], bool, int]]:
    """Copyright tags per anime: one vote per already-matched character (not per post, so a single wrong
    match cannot outvote the rest). Romaji matches only vote when their copyright matches the anime title.
    -> anime_id: (copyrights, strong, n_voters)."""
    rows = db.all_rows(
        "SELECT ca.anime_id, d.tag, d.method FROM character_anime ca JOIN danbooru_tag d USING(character_id) WHERE d.status='found'"
    )
    by_anime: dict[int, dict[str, str]] = defaultdict(dict)
    for r in rows:
        if r["anime_id"] in anime_ids:
            by_anime[r["anime_id"]][r["tag"]] = r["method"]
    cp_cache: dict[str, list[tuple[str, float]]] = {}
    out: dict[int, tuple[list[str], bool, int]] = {}
    for aid, tags in by_anime.items():
        votes: Counter = Counter()
        n = 0
        for t, method in tags.items():
            if t not in cp_cache:
                cp_cache[t] = _posts_copyrights(t)
            cps = cp_cache[t]
            if not cps:
                continue
            if method != "native" and not any(title_match(cp, titles_of[aid]) for cp, _ in cps):
                continue
            n += 1
            for cp, _ in cps:
                votes[cp] += 1
        if not n:
            continue
        top = votes.most_common(3)
        top_cp, top_v = top[0]
        if top_v / n < 0.25:
            continue
        strong = title_match(top_cp, titles_of[aid]) or (top_v >= 2 and top_v / n >= 0.5)
        chosen = [top_cp]
        for cp, v in top[1:2]:  # franchise + sub-series share posts; anything else needs its own evidence
            if (v >= 2 and v / n >= 0.5) or title_match(cp, titles_of[aid]):
                chosen.append(cp)
        out[aid] = (chosen, strong, n)
    return out


def _search_copyright(anime: dict) -> list[str]:
    for t in _title_strings(anime):
        q = "_".join(names.normalize(t).split())[:40]
        if len(q) < 3:
            continue
        res = danbooru._get_json(
            "tags.json", {"search[name_matches]": f"{q}*", "search[category]": 3, "search[order]": "count", "limit": 3}
        )
        for r in res if isinstance(res, list) else []:
            if r.get("post_count", 0) >= 20 and fuzz.token_set_ratio(tag_base(r["name"]), tag_base(t)) >= 90:
                return [r["name"]]
    return []


def all_titles() -> dict[int, list[str]]:
    return {r["anime_id"]: _title_strings(dict(r)) for r in db.all_rows("SELECT anime_id, title, title_english, synonyms FROM anime")}


def copyrights_for(anime_ids: set[int], titles_of: dict[int, list[str]]) -> dict[int, tuple[list[str], bool]]:
    """-> anime_id: (copyright tags, strong). Strong = title-verified or agreed by >= 2 matched characters."""
    _ensure()
    known = {
        r["anime_id"]: (json.loads(r["copyrights"] or "[]"), r["method"] in ("votes", "search"))
        for r in db.all_rows("SELECT anime_id, copyrights, method FROM danbooru_copyright")
    }
    todo = {a for a in anime_ids if a not in known}
    voted = _vote_copyrights(todo, titles_of)
    anime_rows = {r["anime_id"]: dict(r) for r in db.all_rows("SELECT anime_id, title, title_english, synonyms FROM anime")}
    # Network calls happen outside any transaction: other jobs (MAL fetch) share this SQLite file.
    results: list[tuple[int, list[str], str, int]] = []
    for aid in sorted(todo):
        cps, strong, n = voted.get(aid, ([], False, 0))
        if cps and strong:
            method = "votes"
        else:
            found = _search_copyright(anime_rows[aid])
            if found:
                cps, method = found, "search"
            elif cps:
                method = "votes_weak"
            else:
                method = "none"
        results.append((aid, json.dumps(cps), method, n))
        known[aid] = (cps, method in ("votes", "search"))
    with db.tx() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO danbooru_copyright(anime_id, copyrights, method, votes) VALUES(?,?,?,?)",
            results,
        )
    m = Counter(r[2] for r in results)  # noqa: E501
    log.info("copyrights for %d new anime: %s", len(results), dict(m))
    return {a: known.get(a, ([], False)) for a in anime_ids}


# ---------------------------------------------------------------- step 2: characters of a copyright


def characters_of(copyright: str) -> list[tuple[str, int, float, float]]:
    d = danbooru._get_json("related_tag.json", {"query": copyright, "category": "character", "limit": 500})
    rel = d.get("related_tags", []) if isinstance(d, dict) else []
    return [
        (r["tag"]["name"], r["tag"]["post_count"], float(r.get("frequency") or 0.0), float(r.get("overlap_coefficient") or 0.0))
        for r in rel
        if not r["tag"]["name"].endswith("_(cosplay)") and r["tag"].get("post_count", 0) >= danbooru.MIN_POSTS
    ]


# ---------------------------------------------------------------- step 3: scoring


_ROM = [("oh", "o"), ("l", "r"), ("si", "shi"), ("tu", "tsu"), ("ti", "chi"), ("hu", "fu"), ("zi", "ji"), ("dzu", "zu"), ("-", "")]


def _rom(tok: str) -> str:
    """Fold common romanization variants so 'tohno' == 'tono', 'yosida' == 'yoshida'."""
    for a, b in _ROM:
        tok = tok.replace(a, b)
    return tok


def _tok_score(base_tokens: list[str], name_tokens: list[str]) -> tuple[float, float]:
    """Every tag token must find its own close token in the name (one-to-one, greedy best-first).
    -> (score, weakest token match)."""
    if not base_tokens or not name_tokens:
        return 0.0, 0.0
    bt, nt = [_rom(t) for t in base_tokens], [_rom(t) for t in name_tokens]
    pairs = sorted(((fuzz.ratio(b, a), i, j) for i, b in enumerate(bt) for j, a in enumerate(nt)), reverse=True)
    used_b: set[int] = set()
    used_a: set[int] = set()
    per = [0.0] * len(bt)
    for r, i, j in pairs:
        if i in used_b or j in used_a:
            continue
        per[i] = r
        used_b.add(i)
        used_a.add(j)
    score = min(sum(per) / len(per), min(per) + 10)  # one bad token ("shinoa" vs "shinya") caps the score
    coverage = len(bt) / len(nt)
    if ("no" in nt and "no" not in bt) or (len(nt) >= 3 and coverage <= 0.5):
        score -= 15  # "biwa" for "Biwa no Chichi" (Biwa's father), "kujou karen" for "Karen no Mama Kujou": relatives
    elif len(bt) != len(nt):
        score -= 5  # "sanji" vs "sanji vinsmoke": probably the same person, but not certainly
    return max(score, 0.0), min(per)


MIN_TOK = 95  # near-exact per token: separates siblings (hakuyuu / hakuryuu) that fuzzy ratios cannot


def _is_abbrev(q: str, text: str) -> bool:
    """'kancolle' ~ 'kantai collection', 'psg' ~ 'panty stocking garterbelt': letters appear in order."""
    it = iter(text.replace(" ", ""))
    return all(ch in it for ch in q.replace(" ", ""))


def qualifier_consistent(tag: str, contexts: list[str]) -> bool:
    """A tag qualifier like midori_(my-otome) must name one of the character's copyrights / titles."""
    m = _QUAL_GROUP.search(tag)
    if not m or m.group(1) in _GENERIC_QUAL or not contexts:
        return True
    q = names.normalize(m.group(1).replace("_", " "))
    for c in contexts:
        cn = names.normalize(c.replace("_", " "))
        if fuzz.partial_ratio(q, cn) >= 80 or fuzz.token_set_ratio(q, cn) >= 80 or _is_abbrev(q, cn):
            return True
    return False


_QUAL_GROUP = re.compile(r"_\(([^)]*)\)$")
_GENERIC_QUAL = {"character", "series", "cosplay", "anime", "manga", "game"}
_ALIAS_STOP = {"the"}
ALIAS_CAP = 92  # a full multi-word alias ("Arthur Pencilgon") can assign; anything weaker only reaches review
ALIAS_WEAK_CAP = 85


MIN_OVERLAP = 0.5  # share of the candidate's posts inside the anime's copyright; crossovers score near 0


def score_candidates(canonical: str, aliases: list[str], cands: list[tuple], contexts: tuple[str, ...] = ()) -> list[dict]:
    """cands: (tag, post_count, frequency, overlap). Name similarity per token; aliases capped at 92."""
    canon_toks = names.token_key(canonical).split()
    alias_toks = []
    for v in names.variants(canonical, aliases):
        toks = [t for t in v.split() if t not in _ALIAS_STOP]
        if toks and toks != canon_toks:
            alias_toks.append(toks)
    out = []
    for cand in cands:
        tag, pc = cand[0], cand[1]
        freq = cand[2] if len(cand) > 2 else 0.0
        overlap = cand[3] if len(cand) > 3 else 1.0
        base_toks = tag_base(tag).split()
        if not base_toks:
            continue
        score, min_tok = _tok_score(base_toks, canon_toks)
        for at in alias_toks:  # aliases are often nicknames or titles ("The King"); they never make a perfect match
            s_a, m_a = _tok_score(base_toks, at)
            # single words and partial aliases (Louis James Moriarty vs james_moriarty) can only reach review
            cap = ALIAS_CAP if len(at) >= 2 and len(at) == len(base_toks) else ALIAS_WEAK_CAP
            if min(s_a, cap) > score:
                score, min_tok = min(s_a, cap), m_a
        if contexts and not qualifier_consistent(tag, list(contexts)):
            score = min(score, ALIAS_WEAK_CAP)  # another series' character offered through a crossover
        out.append({"tag": tag, "post_count": pc, "frequency": freq, "overlap": round(overlap, 3), "score": round(max(score, 0), 1),
                    "min_tok": round(min_tok, 1), "base": " ".join(base_toks)})
    out.sort(key=lambda c: (-c["score"], -c["post_count"]))
    return out


def decide(scored: list[dict], strong_copyright: bool = True) -> tuple[str, dict | None, float]:
    """-> (assign | review | none, best candidate, runner-up score)."""
    if not scored:
        return "none", None, 0.0
    best = scored[0]
    second = next((c for c in scored[1:] if c["base"] != best["base"]), None)
    second_score = second["score"] if second else 0.0
    if best["score"] >= ACCEPT and best["min_tok"] >= MIN_TOK and best["score"] - second_score >= MARGIN:
        ok = strong_copyright and best.get("overlap", 1.0) >= MIN_OVERLAP  # crossover guests fail the overlap test
        return ("assign" if ok else "review"), best, second_score
    if best["score"] >= REVIEW:
        return "review", best, second_score
    return "none", best, second_score


# ---------------------------------------------------------------- driver


MAX_ANIME = 20  # "Narrator"-type characters linked to hundreds of anime are skipped


def verify_wildcard(canonical: str, aliases: list[str], titles: list[str], strong_cps: set[str]) -> tuple[dict, float, list[dict]] | None:
    """Second pass for 'ambiguous' rows: re-score the original wildcard candidates (cached tags.json) and verify
    the name-matching ones by their own copyright (related_tag.json). -> (best, runner-up score, scored) or None."""
    raw: dict[str, tuple] = {}
    for q in danbooru._romaji_candidates(canonical, [a for a in aliases if not names.is_cjk(a)]):
        res = danbooru._get_json(
            "tags.json", {"search[name_matches]": f"{q}*", "search[category]": 4, "search[order]": "count", "limit": 5}
        )
        for t in res if isinstance(res, list) else []:
            if t.get("post_count", 0) >= danbooru.MIN_POSTS:
                raw.setdefault(t["name"], (t["name"], t["post_count"], 0.0, 1.0))
    scored = [c for c in score_candidates(canonical, aliases, list(raw.values())) if c["score"] >= ACCEPT and c["min_tok"] >= MIN_TOK][:3]
    verified = []
    for c in scored:
        d = danbooru._get_json("related_tag.json", {"query": c["tag"], "category": "copyright", "limit": 5})
        rel = d.get("related_tags", []) if isinstance(d, dict) else []
        own = [(x["tag"]["name"], float(x.get("frequency") or 0.0)) for x in rel]
        if any(f >= 0.5 and (cp in strong_cps or title_match(cp, titles)) for cp, f in own):
            c["overlap"] = 1.0
            c["copyright"] = next(cp for cp, f in own if f >= 0.5)
            verified.append(c)
    if len({c["base"] for c in verified}) == 1:
        return verified[0], (scored[1]["score"] if len(scored) > 1 and scored[1] is not verified[0] else 0.0), scored
    return None


def run(limit: int | None = None, statuses: tuple[str, ...] = ("ambiguous", "not_found", "romaji", "native")) -> Counter:
    """Dry run: decisions for ambiguous / not_found characters and verification of romaji / native matches."""
    _ensure()
    where = []
    if "ambiguous" in statuses:
        where.append("d.status='ambiguous'")
    if "not_found" in statuses:
        where.append("d.status='not_found'")
    if "romaji" in statuses:
        where.append("(d.status='found' AND d.method='romaji')")
    if "native" in statuses:
        where.append("(d.status='found' AND d.method='native')")
    chars = db.all_rows(
        "SELECT c.character_id, c.canonical_name, c.rank, d.status, d.method, d.tag FROM character c JOIN danbooru_tag d USING(character_id) "
        f"WHERE ({' OR '.join(where)}) AND c.rank IS NOT NULL ORDER BY c.rank" + (f" LIMIT {int(limit)}" if limit else "")
    )
    cids = [r["character_id"] for r in chars]
    anime_of: dict[int, set[int]] = defaultdict(set)
    for r in db.all_rows("SELECT character_id, anime_id FROM character_anime"):
        anime_of[r["character_id"]].add(r["anime_id"])
    aliases_of: dict[int, list[str]] = defaultdict(list)
    for r in db.all_rows("SELECT character_id, alias FROM character_alias"):
        aliases_of[r["character_id"]].append(r["alias"])
    titles_of = all_titles()
    active = [c for c in cids if len(anime_of[c]) <= MAX_ANIME]
    needed = set().union(*(anime_of[c] for c in active)) if active else set()
    log.info("assign: %d characters (%d skipped as crossover/narrator) across %d anime", len(chars), len(cids) - len(active), len(needed))
    cps = copyrights_for(needed, titles_of)
    all_cps = sorted({cp for c in active for a in anime_of[c] for cp in cps[a][0]})
    log.info("fetching character lists for %d copyright tags", len(all_cps))
    cache: dict[str, list[tuple[str, int, float]]] = {}
    for i, cp in enumerate(all_cps, 1):
        cache[cp] = characters_of(cp)
        if i % 200 == 0:
            log.info("character lists %d/%d", i, len(all_cps))
    stats: Counter = Counter()
    out_rows = []
    for i, r in enumerate(chars, 1):
        cid = r["character_id"]
        old_status = r["method"] if r["status"] == "found" else r["status"]
        anime_ids = anime_of[cid]
        copyrights = sorted({cp for a in anime_ids for cp in cps.get(a, ([], False))[0]}) if len(anime_ids) <= MAX_ANIME else []
        strong_cps = {cp for a in anime_ids for cp in cps.get(a, ([], False))[0] if cps[a][1]} if copyrights else set()
        strong = bool(strong_cps)
        titles = [t for a in anime_ids for t in titles_of.get(a, [])]
        is_found = old_status in ("romaji", "native")
        own_cps = _posts_copyrights(r["tag"]) if is_found and r["tag"] else []
        # A match confirms itself only against title-verified / multiply-agreed copyrights, never its own vote.
        own_ok = any(cp in strong_cps or title_match(cp, titles) for cp, _ in own_cps)
        own_elsewhere = bool(own_cps) and own_cps[0][1] >= 0.5 and not own_ok  # its posts clearly belong to another series
        scored: list[dict] = []
        best, second = None, 0.0
        if len(anime_ids) > MAX_ANIME:
            decision = "skip"
        elif own_ok:
            decision, best = "confirm", {"tag": r["tag"], "score": 100.0}
        elif not copyrights:
            decision = "suspect" if own_elsewhere else "no_copyright"
        else:
            cands: dict[str, tuple] = {}
            for cp in copyrights:
                for t in cache[cp]:
                    if t[0] not in cands or t[3] > cands[t[0]][3]:
                        cands[t[0]] = t
            scored = score_candidates(r["canonical_name"], aliases_of[cid], list(cands.values()), tuple(copyrights) + tuple(titles[:4]))
            decision, best, second = decide(scored, strong)
            if old_status == "ambiguous" and decision != "assign":
                v = verify_wildcard(r["canonical_name"], aliases_of[cid], titles, strong_cps)
                if v:
                    decision, best, second, scored = "assign", v[0], v[1], v[2]
            if is_found:
                if decision == "assign":
                    decision = "confirm" if best["tag"] == r["tag"] else "reassign"
                elif own_elsewhere:
                    decision = "reject" if strong else "suspect"  # delete only when we also know the real series
                elif own_cps:
                    decision = "review"
                else:
                    decision = "unknown"  # too few cached posts to judge
        stats[(old_status, decision)] += 1
        out_rows.append((cid, old_status, r["tag"], best["tag"] if best else None, best["score"] if best else None, second,
                         ",".join(copyrights), decision, json.dumps(scored[:6]), int(time.time())))
        if i % 1000 == 0:
            log.info("assign %d/%d", i, len(chars))
    with db.tx() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO danbooru_assign(character_id, old_status, old_tag, new_tag, score, second, copyright, decision, candidates_json, applied, created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,0,?)",
            out_rows,
        )
    log.info("assign done: %s", dict(stats))
    return stats


def report(sample: int = 25, seed: int = 0) -> str:
    """Decision matrix plus a random sample of assignments for spot-checking."""
    rows = db.all_rows("SELECT old_status, decision, count(*) n FROM danbooru_assign GROUP BY 1, 2 ORDER BY 1, 2")
    lines = ["old_status\tdecision\tn"] + [f"{r['old_status']}\t{r['decision']}\t{r['n']}" for r in rows]
    ex = db.all_rows(
        "SELECT a.character_id, c.canonical_name, a.old_status, a.old_tag, a.new_tag, a.score, a.second, a.decision, a.copyright "
        "FROM danbooru_assign a JOIN character c USING(character_id) WHERE a.decision IN ('assign','reassign','review','reject','suspect')"
    )
    random.Random(seed).shuffle(ex)
    lines.append("")
    lines.append("decision\tname\told_status\told_tag\tnew_tag\tscore\tsecond\tcopyright")
    for r in ex[:sample]:
        lines.append(f"{r['decision']}\t{r['canonical_name']}\t{r['old_status']}\t{r['old_tag']}\t{r['new_tag']}\t{r['score']}\t{r['second']}\t{r['copyright']}")
    return "\n".join(lines)


def apply(images: bool = True, workers: int = 4) -> Counter:
    """Apply assign/reassign/reject decisions; fetch tag profiles (and images for the top ranks) for new tags."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    rows = db.all_rows(
        "SELECT a.*, c.rank FROM danbooru_assign a JOIN character c USING(character_id) "
        "WHERE a.applied=0 AND a.decision IN ('assign','reassign','reject') ORDER BY c.rank"
    )
    stats: Counter = Counter()
    to_fetch: list[tuple[int, str, int]] = []
    with db.tx() as conn:
        for r in rows:
            cid = r["character_id"]
            if r["decision"] in ("reassign", "reject"):
                conn.execute("DELETE FROM character_tag WHERE character_id=? AND source='danbooru'", (cid,))
                conn.execute("DELETE FROM image WHERE character_id=? AND source='danbooru'", (cid,))
                conn.execute("DELETE FROM character_source WHERE character_id=? AND source='danbooru'", (cid,))
                for f in (config.IMAGES_DIR / str(cid)).glob("danbooru_*"):  # pictures of the wrong character
                    f.unlink()
                    stats["files_removed"] += 1
            if r["decision"] == "reject":
                conn.execute("UPDATE danbooru_tag SET status='rejected' WHERE character_id=?", (cid,))
            else:
                pc = next((c["post_count"] for c in json.loads(r["candidates_json"] or "[]") if c["tag"] == r["new_tag"]), 0)
                conn.execute(
                    "UPDATE danbooru_tag SET tag=?, post_count=?, method='anime', status='found' WHERE character_id=?",
                    (r["new_tag"], pc, cid),
                )
                to_fetch.append((cid, r["new_tag"], r["rank"]))
            conn.execute("UPDATE danbooru_assign SET applied=1 WHERE character_id=?", (cid,))
            stats[r["decision"]] += 1
    log.info("applied %s; fetching %d tag profiles", dict(stats), len(to_fetch))

    def work(item):
        cid, tag, rank = item
        try:
            return danbooru.fetch_character(cid, images=images and rank <= config.IMAGE_TOP_N, tag=tag, method="anime")
        except Exception as e:  # noqa: BLE001
            log.warning("profile %s failed: %s", cid, e)
            return "error"

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(work, it) for it in to_fetch]):
            stats["profile_" + fut.result()] += 1
            done += 1
            if done % 200 == 0:
                log.info("profiles %d/%d", done, len(to_fetch))
    from .. import store

    store.recompute_ranks()
    log.info("apply done: %s", dict(stats))
    return stats
