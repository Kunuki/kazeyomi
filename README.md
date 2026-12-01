# KazeYomi

The personality and the loli / shota design of 10,727 anime characters, read from evidence: bios, episode summaries,
official art and how fans tag the pictures. No LLM anywhere in the models. Both models were reviewed and **locked on
2026-11-28**.

- **Personality**: 28 bipolar temperament facets (warm / cold, proud / humble, sleepy / alert, ...), each pole with the
  sentences or pictures that support it, combined into 16 dere types (tsundere, kuudere, dandere, genki, tennen, ...).
  Personalities are mixtures: a character can be mostly tennen with deredere and genki beside it.
- **Loli / shota design**: is the character *drawn* with a childlike design? Age plays no part (adult and oppai lolis
  count); the word follows how the character appears. Probability with three bands: called at ≥ 80%, uncertain
  20–80%, not below.

## The results

`results/kazeyomi.sqlite` (47 MB) holds everything: characters and their anime, dere type scores, facet poles with up to
four evidence quotes per pole, nearest characters, the loli / shota call with its probability and evidence lines, and the
reviewer's marks. Schema and example queries: [`results/README.md`](results/README.md).

| | |
|---|---|
| characters | 10,727 in 4,869 anime; 10,543 with a dere type |
| profile shape | pure 4,924 · dual 2,151 · mixed 2,281 · sparse 1,371 |
| loli / shota design | loli 1,154 · shota 379 · uncertain 1,955 · not loli-like 6,442 · elderly design 242 · non-humanoid 309 · no evidence 246 |

```sql
-- the strongest tsundere among the characters called loli
SELECT c.name, d.score, l.p FROM dere_score d JOIN character c USING(character_id) JOIN loli_design l USING(character_id)
WHERE d.type = 'tsundere' AND l.call = 'loli' ORDER BY d.score DESC LIMIT 10;
```

Validation (held-out franchises, details in [`pipeline/README.md`](pipeline/README.md)): loli / shota design AUC 0.902 on
the reviewer's checks (79% right, 90% where the model is sure); personality agrees with fan wikis on 45% of the traits
they describe clearly, is silent on 46%, opposite on 5%.

## Browse and review

    uv sync --all-extras
    uv run kazeyomi review            # http://127.0.0.1:8770

- **Review**: pick a show; one row per character with both results and a ✓ / ✗ for each. Marks go to
  `results/review_marks.json` (a test set, never training input).
- **Characters**: every character, filtered by show, type, profile shape, presentation, loli / shota call.
- **Types**: the 16 dere types with their definition and strongest examples.
- A character page shows the radar of dere types, every facet with its evidence, the loli / shota call with its evidence,
  and the nearest characters. Keys: 1 / 2 personality right / wrong, 3 / 4 loli right / wrong, ← → next, Esc back.

Pictures and bios come from the local `data/` folder when it is there; otherwise the page shows the AniList / MAL
portrait and no bio.

## Repository

| path | what |
|---|---|
| `results/` | the locked results database, its schema, the reviewer's marks; `dataset_v1/`: the profile data set's label tables |
| `dataset/` | `kazeyomi dataset`: the profile data set v1 built from the locked results (data card `dataset/README.md`) |
| `pipeline/` | the locked model code (numbered steps, hash-guarded by `pipeline/lock.py`) and its runbook |
| `src/kazeyomi/` | data acquisition (`sources/`, `resolve/`), the main DB layer, `kazeyomi export`, the review UI |
| `docs/personality_lexicon.md` | the 28 facets and their descriptors |
| `tests/` | `uv run pytest` |
| `data/` | local only, git-ignored: raw responses (25 GB), main DB (2 GB), images (217 GB), pipeline working data |

## Rebuilding from scratch

1. **Collect** (slow, resumable, polite: every host has a rate limit in `src/kazeyomi/config.py`). Set
   `KAZEYOMI_CONTACT` (an email or URL) so the User-Agent identifies you.

       uv run kazeyomi seed                       # anime-offline-database -> anime table
       ./fetch_all.sh                             # AniList casts, MAL, Danbooru tag profiles (in order)
       uv run kazeyomi fetch danbooru-assign --apply   # re-match Danbooru tags anime-first
       uv run kazeyomi fetch mal-pictures         # MAL character galleries (official art)
       uv run kazeyomi fetch danbooru-official    # Danbooru posts tagged official_art
       uv run kazeyomi fetch portraits            # the AniList / MAL portrait per character
       uv run kazeyomi fetch episodes             # episode summaries (Wikipedia / MAL)
       uv run kazeyomi jobs                       # progress of every fetch job

2. **Run the locked pipeline**: `bash pipeline/run_personality.sh`, then `bash pipeline/run_loli.sh` (days on a laptop;
   see the runbook).
3. **Export**: `uv run kazeyomi export` rebuilds `results/kazeyomi.sqlite`.

## Sources

| source | status | notes |
|---|---|---|
| anime-offline-database | working | 34,985 anime with AniList / MAL ids |
| AniList GraphQL | working | casts per anime (5 anime × 25 characters per request); rate limit degraded to 30 requests/min |
| MyAnimeList | working (HTML) | Jikan was down, so cast and character pages are parsed directly, ~1 request/s |
| Danbooru | working | tag profiles and official art; anonymous API at ~0.5–2 requests/s (bursts above get 429). Name-only tag matches were wrong for ~23% of Japanese names, so `danbooru-assign` re-matches anime-first and checks each match against its posts' copyright |
| Wikipedia / MAL | working | episode summaries |
| Fandom wikis | working | Personality and Appearance sections (fan reference and looks text), 0.5 requests/s |
| fancaps (Hugging Face `deepghs/fancaps_full`) | working, gated | anime screenshots; accept the dataset terms, then `uv run hf auth login` |
| Anime-Planet, TV Tropes | blocked (403) | no browser spoofing; pages saved by hand go to `data/raw/anime_planet/manual/` and `data/raw/tvtropes/manual/` |

Danbooru sample images are fan art (style noise); every image row carries `kind` (`official_art`, `fan_art`,
`screenshot`, ...) and the models read official art.
