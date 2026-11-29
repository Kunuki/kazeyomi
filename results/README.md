# Results database

`kazeyomi.sqlite`: the locked results of the personality model and the loli / shota design model F (locked 2026-11-28),
for 10,727 characters. Built by `uv run kazeyomi export` from the pipeline's published runs; the `meta` table records
which runs (and when) went in. Open it with any SQLite tool, or browse it with `uv run kazeyomi review`.

`review_marks.json` holds the reviewer's ✓ / ✗ marks from the review UI. Each mark stores what it judged (the top type,
or the loli / shota call and probability). The export copies it into `reviewer_mark` / `reviewer_note`. Marks and
`reviewer_design_label` are test data: never use them for fitting.

## Tables

| table | one row per | columns |
|---|---|---|
| `meta` | key | `value` (JSON): `locked_at`, `models`, `runs` (pipeline run dates), `loli_states`, `loli_thresholds`, `dere_types`, `facets`, `counts` |
| `character` | character | `name`, `native_name`, `gender` (recorded), `age_text` (as the source states it), `rank` (popularity order), `anilist_id`, `mal_id`, `portrait_url`, `age_years`, `school_stage`, `thumb_image_id` |
| `anime` | anime | `title`, `title_english`, `year`, `type`, `popularity`, `anilist_id`, `mal_id` |
| `character_anime` | character × anime | `role` (MAIN / SUPPORTING / BACKGROUND) |
| `show`, `show_character` | the reviewer's shows | `name`, `role` (focus / contrast) |
| `image` | picture (≤ 12 per character) | `ord`, `source`, `local_path` (under the local `data/images/`; not in the repository) |
| `dere_type` | dere type (16) | `ord`, `description` (how it is scored), `pole_groups` (JSON: the facet poles it combines) |
| `facet` | facet (28) | `ord`, `low_pole`, `high_pole` (display names) |
| `personality` | character | `top_type`, `top_score`, `second_type`, `second_score`, `shape` (pure / dual / mixed / sparse / quiet), `n_pronounced` (poles ≥ 0.7), `reviewer_note` |
| `dere_score` | character × type with a score > 0 | `score` (0–1), `pct` (percentile among characters with this type) |
| `facet_score` | character × facet with evidence | `high`, `low` (pole evidence 0–1, both can be high: a contrast), `tension`, `coverage` (evidence items), `driver` (source that decided it) |
| `evidence` | quote | `facet`, `pole` (high / low), `ord` (strongest first, ≤ 4 per pole), `source` (text_anilist, text_mal, episode_…, image, tags), `strength`, `text` |
| `kin` | character × rank | `other_id`: the 8 characters with the closest personality profile |
| `loli_design` | character | `state` (loli-like / uncertain / not loli-like / elderly design / non-humanoid / no evidence), `call` (loli or shota when loli-like, else the state), `p`, `presented` (how the character appears), `recorded_gender`, `crossing` (look and recorded gender differ), `pictures`, `fan_posts`, `fan_tagged`, `fan_share` (Danbooru posts tagged loli / oppai_loli / shota) |
| `loli_evidence` | line | `ord`, `text`, `context` (1 = shown for context only; the model does not read it) |
| `reviewer_mark` | character × aspect | `aspect` (personality / loli), `verdict` (ok / wrong), `judged` (JSON: what was shown), `at` |
| `reviewer_note` | character | `note` |
| `reviewer_design_label` | character | `loli_like` (0 / 1): the reviewer's loli design test labels used in validation |

Facets and dere types without evidence are left out of `facet_score` / `dere_score` (read them as 0).

## Queries

```sql
-- one character's profile
SELECT d.type, round(d.score, 2) FROM dere_score d JOIN character c USING(character_id)
WHERE c.name = 'Konata Izumi' ORDER BY d.score DESC;

-- why: the evidence behind a pole
SELECT e.facet, e.pole, e.source, e.text FROM evidence e JOIN character c USING(character_id)
WHERE c.name = 'Kagami Hiiragi' AND e.facet = 'warmth';

-- a show's cast with both results
SELECT c.name, p.top_type, l.call, round(l.p, 2) FROM show s JOIN show_character USING(show_id)
JOIN character c USING(character_id) JOIN personality p USING(character_id) JOIN loli_design l USING(character_id)
WHERE s.name = 'Made in Abyss' ORDER BY c.rank;
```
