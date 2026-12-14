# KazeYomi

Personality (28 facets → 16 dere types) and loli / shota design of ~10.7k anime characters, read from evidence (bios,
episode summaries, official art, fan tags), no LLM. Both models locked 2026-11-28. Art style and story pillars are in
progress on branch `experiments`. GitHub: `Kunuki/kazeyomi` (to be made public for job applications: the top-level
README is written like a short paper and centres on the personality model; keep it that way).
Overview and logs: Obsidian `KazeYomi/Project Overview.md` (`~/Documents/Obsidian Vault/KazeYomi/`).

## Run / test

- Setup `uv sync --all-extras`; CLI `uv run kazeyomi --help`; tests `uv run pytest`.
- Review UI: `uv run kazeyomi review` (port 8770) over `results/kazeyomi.sqlite`: Review (my shows, both results per
  character, ✓ / ✗ marks → `results/review_marks.json`), Characters, Types. Restart the server after Python changes; if a
  UI change "isn't visible", ask for a hard reload first. New review needs go into these views, not new tabs.
- Results DB: `uv run kazeyomi export` rebuilds it from `data/scratch/experiments.sqlite` + the main DB (schema in
  `results/README.md`; keep it under 50 MB, it is tracked).
- Locked model code: `pipeline/` (numbered steps, runbook `pipeline/README.md`, `run_personality.sh`, `run_loli.sh`).
  Long runs: `nohup caffeinate -i -s bash pipeline/run_*.sh > data/logs/... &`; the laptop sleeps on lid close, so lid
  open and AC power. Fetch jobs are resumable. Danbooru anonymous API: ~0.5–2 req/s (429 bursts above that).
- Set `KAZEYOMI_CONTACT` in the shell for fetches (User-Agent contact); never write it into a file.
- Profile data set v1: `uv run kazeyomi dataset` (~15 s, read-only on every input) → `results/dataset_v1/{characters,labels,
  splits}.parquet` (tracked) + `data/dataset/v1/` (picture table, contact sheet; local). Data card `dataset/README.md`. Rules:
  one character per picture (one face + tags agree + one linked character), identity-checked, ≤ 150 screenshots per
  character, split by franchise (test = loli v3 held-out + every focus / contrast show franchise; never train or tune on it).
  Use the text-only poles (`text_*`) as the honest target for picture models: the fused poles and the loli result already
  contain picture evidence from the same embeddings.
- Unapproved experiments (picture ↔ profile, `experiments/`) live on branch `experiments`; never merged without my OK.
  Untagged MAL / AniList pictures: the WD-EVA02 tagger's `solo` probability (from the stored embedding) stands in for tags.
  Extra checks for more pictures: `dataset/features.py` (background, resumable; output `data/dataset/features/`, never
  `data/scratch/dere/`; identity uses the locked references).
- Image → profile reader (`experiments/image_profile/`): one combined model (`reader.py`, weights in `weights/`, retrain with
  `train_reader.py`). The only input is one picture (anything computed from that picture is fine; no externally sourced tags);
  targets are the locked fused results; scored on one random picture per held-out character. Upload page:
  `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/image_profile/app.py` (port 8772). Generator monitor:
  `experiments/profile_image/monitor.py` (port 8771). The generator read-out still uses the Stage 1 text-only head
  (`data/experiments/image_profile/models/text.pt`); keep it. Earlier reader experiments: `archive/image_profile_experiments_2026-12/`.
  Run one GPU job at a time on the Mac (16 GB; pause the generator with its STOP file).
- Profile → image pilot (`experiments/profile_image/`): limits fixed by the plan: only general-rated solo pictures
  (Danbooru rating general, MAL / AniList portraits, general-rated screenshots), no fan art, no sensitive-rated pictures; the
  lewdness and flirtation facets are not in the conditioning (26 facets); the loli / shota result is not a generation control
  or input. It draws characters, it is not a tool for sexualised pictures.
- When importing `pipeline/` modules, run with `PYTHONDONTWRITEBYTECODE=1` (no `__pycache__` in the locked folder).
- Art style and story pillars (plan 2026-12-09, unapproved, branch `experiments`; outputs under `data/experiments/`). Run each
  with `PYTHONDONTWRITEBYTECODE=1 uv run python <file>`:
  - Groundwork `experiments/anime_meta/`: `split.py` (anime → franchise → split, same test franchises as data set v1;
    `anime_split.parquet`), `mal_staff.py` (staff, studio, air dates from cached MAL pages), `anilist_media.py` (synopsis,
    ranked tags, staff, relations, recommendation edges; about 30 anime per minute, resumable) → `anime_meta/meta.sqlite`.
    AniList recommendation edges are for evaluation only, never a target.
  - Art style `experiments/art_style/`: `pictures.py --pilot` (uniform screenshot frames + official art, one show per
    franchise), `embed.py --model wd|dinov2|siglip2 --set pilot`, `evaluate.py` → `art_style/pilot_eval.md`.
    Show-level style candidates: `show_style.py` (one vector and one cluster per show; credit / title frames dropped;
    candidates m4, clean, look, faces, faces+look → `art_style/show_style/`).
    Character drawing (round three, current): `faces.py` (face crops in colour and grey, eye and body measurements →
    `art_style/faces/`), `embed.py --model dinov2|siglip2 --set faces_grey` (+ `siglip2 --set faces_colour`), then
    `character_style.py` (show vector from grey faces, women and men averaged apart; candidates round2, colour, grey,
    trained, drawing, trained+drawing → `art_style/character_style/`).
    Round four (current): `faces.py --full` (faces of every other anime with screenshots → `art_style/faces_full/`),
    `embed.py --model dinov2|siglip2 --set facesfull_grey`, `designer_metric.py` (show vectors from all grey faces, PCA
    whitened; also the staff-trained projection, which did not help), `style_clusters.py` (one show per franchise, tight
    complete-linkage groups, shows without a close group left out → `art_style/style_clusters/`).
    Checkpoint A review page: `review_data.py`, then `app.py` (port 8773); my marks land in
    `data/experiments/art_style/review/checkpoint_a_round4_marks.json` (test set only).
    Pair game (same server, `/game`): `game_data.py` builds an 800-pair deck (near, mid, far and same-group pairs under the
    current distance; half from training franchises, half held-out, never mixed); my answers (same / slightly different /
    very different) land in `review/style_pairs.json`. Held-out answers only ever score a distance; training-franchise
    answers may tune it only if I say so.
  - Story `experiments/story/`: `episodes.py` (repaired episode lists with arc headings → `story/story.sqlite`; use this,
    not the main DB's `episode` table, whose Wikipedia rows are attached per page), `fandom_arcs.py` + `fandom_reference.py` (Fandom arc ranges → reference arcs on our episode lists), `segment.py` (arc segmenters and scores;
    `STORY_DEVICE=cpu` while a picture job holds the GPU).

## Data (all under `data/`, git-ignored; `archive/` is git-ignored too)

- `data/db/anime.sqlite` main DB; `data/raw/` response cache; `data/images/` (~217 GB, `image.kind` = official_art /
  fan_art / screenshot / ...; fan art is style noise); `data/scratch/dere/` pipeline working data (loli: `loli_v3/`);
  `data/scratch/experiments.sqlite` every published run; `data/scratch/llm/` answers of the archived LLM system.
- `archive/`: everything not approved (experiments, quality layers, the character design score dropped on 2026-12-01 as
  not feasible (`archive/design_measure_2026-12-01/`), LLM system, lab UI with the Changes tab, lab
  notebook `archive/scratch_dere/README.md` with every experiment and number). Moved, not deleted.
- Reviewer labels (test set only, never training input): `results/review_marks.json`,
  `data/scratch/dere/loli_v3/reviewer_design_labels.json` (also in the results DB).

## Definitions

- Art style (reviewer, 2026-12-11): what matters most is how the characters are drawn; colour, backgrounds and subject
  matter must not decide a show's style cluster. A show has one style: all its frames belong to its cluster.
  Check for a style distance: does it bring together shows of different franchises by the same ORIGINAL CREATOR (works);
  the anime's character designer is not a usable style label (designers adapt to the source).

- Personality = 28 bipolar temperament facets with evidence from bios, episodes, images, fan tags; noisy-OR fusion with a
  standard of proof; dere types are combinations of facet poles. Personalities are mixtures (no sparsity forcing).
- Loli / shota = childlike DESIGN, not child age (adult and oppai lolis count); the design estimate uses no age at all.
  Subtypes (true / teen / legal / oppai) come later from age, bio and body cues. Called at p ≥ 0.8, uncertain 0.2–0.8.
- Loli vs shota follows how a character appears (presentation): its fan tag (`loli` + `oppai_loli` or `shota`) counts and
  its word is displayed. Where look and recorded gender differ, both tags count; the word follows the look.

## Hard rules

- The repository holds only models that were checked and approved by me. Anything else goes to `archive/`.
- Locked models (2026-11-28): personality and loli / shota design model F. `pipeline/lock.py` hash-guards them; never edit
  locked files or relock without my explicit decision. A new version is built next to the locked one, compared
  before / after on the same characters, and replaces it only once I accept.
- LLMs (changed 2026-12-09): a local, free LLM (Ollama; no cloud APIs) may be used for prediction where it is shown to be
  more accurate than the non-LLM method on the same held-out items. It needs that comparison first; every LLM claim cites
  a verbatim quote that is checked. The locked character models stay LLM-free.
- One model for all characters: changes are corpus-wide; per-character actions are data corrections only.
- Keep every bio detail (height, affiliation, ...); parse it into features, don't strip it.
- Validation: franchise-grouped held-out split fixed before fitting; never train or tune on it; my labels are a test set.
- Quality is never popularity.
- For open modelling questions: brainstorm candidate measures first, plan after my comments.
- Anything I am asked to review comes as an HTML page with saved verdicts (standalone page, own port), not as file paths.
- Blocked sources (Anime-Planet, TV Tropes: 403): no browser spoofing; manual-ingest folders only.

## Remote server

Not used for this project. Only light HTTP fetch jobs would fit (2 vCPU / 2.5 GB); no NLI, image or LLM work. Ask
before moving anything there.
