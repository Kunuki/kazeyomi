# The locked pipeline

The code that produced the results in `results/kazeyomi.sqlite`. **Locked 2026-11-28** by the reviewer: the personality
model and the loli / shota design model F. `lock.py` hash-guards every script and data file here; both run scripts check
it first. Change nothing without the reviewer's explicit decision (then `lock.py --relock --reason "..."`).

The scripts keep the step numbers they had during development, so they match the project log and decisions. They were
moved here unchanged apart from the package rename (`animelatent` → `kazeyomi`) and the paths in their usage lines.
Some still carry options for comparison runs (for example `109` also publishes two comparison systems, `110 --mlp`);
the run scripts use exactly the options of the locked runs.

No LLM anywhere: text evidence is natural-language inference with a frozen cross-encoder, pictures go through fixed
anime image encoders, everything else is counting and small fitted models.

## Inputs

The main database `data/db/anime.sqlite` and the images under `data/images/`, built with the `kazeyomi fetch ...`
commands (see the top-level README). Working data goes to `data/scratch/dere/` and every published run to
`data/scratch/experiments.sqlite`; `kazeyomi export` turns those into the results database. All of `data/` is local and
git-ignored.

## Personality (`run_personality.sh`)

28 bipolar temperament facets (`lexicon_curated.json`, documented in `docs/personality_lexicon.md`), each pole with its
own evidence; 16 dere types are combinations of facet poles. Personalities are mixtures: nothing forces one type.

| step | script | what it does |
|---|---|---|
| image features | `20_embed_images.py`, `23_parts.py`, `25_parts_ccip.py` | WD-EVA02 embeddings of official art; face / eyes / mouth / hair / body crops, each picture identity-checked against the character (CCIP) |
| text features | `01_text_features.py`, `06_polarity.py`, `08_age.py`, `09_curated_lexicon.py` | sentences and embeddings of the bios, clause polarity (negation, antonyms), age and school stage, lexicon scores |
| text evidence | `10_evidence_text.py` | per facet pole: does a bio clause entail the descriptor (one hypothesis per descriptor, two must agree) |
| episode evidence | `13_evidence_episodes.py` | the same on episode summaries, attributed by name |
| tag evidence | `12b_evidence_tags.py` | expression and eye tags fans put on the character's pictures |
| fusion | `11_evidence_fuse.py` | noisy-OR per pole (silence adds nothing, absence in a bio is not absence of the trait), with coverage and the driving source |
| image evidence | `12_evidence_image.py` | calibrated image heads trained on text-only labels (never on fused values), then fused again |
| mixture + probes | `textexp.py` (NMF), `31_emb_probe.py`, `24_parts_probe.py` | the archetype mixture behind the profile shape (pure / dual / mixed) |
| review | `50_review.py` | dere type scores from the poles (`dere_scores`), corpus percentiles, nearest characters, profile shape |

`07_refresh_texts.py` is a maintenance tool: after a bio correction in the DB it refreshes the text tables of a few
characters without a full rerun.

## Loli / shota design, model F (`run_loli.sh`)

Loli / shota = a childlike **design**, not child age: adult and oppai lolis count, and the estimate uses no age at all
(age only picks the subtype, later). The word follows how the character appears (presentation); where look and recorded
gender differ, both fan tags count.

| step | script | what it does |
|---|---|---|
| picture data | `62_design_set.py`, `64_embed_solo.py`, `63_design_model.py` | Danbooru post sets and embeddings; the picture-scoring helpers |
| presentation | `60_loli.py` | how each character appears (girl / boy), from recorded gender, bio pronouns and design tags |
| profile inputs | `93_community_check.py`, `94_wiki_appearance.py`, `100`–`105_v3_*.py` | fan-wiki Appearance sections, the franchise-grouped held-out split (fixed before fitting), identity check of new pictures, tagger tags, looks text, the image model, the profile (non-humanoid state, presentation) |
| fan consensus | `107_danbooru_design_counts.py` | per character: how many non-general Danbooru posts fans tag `loli` / `oppai_loli` / `shota` |
| model F | `108_design.py`, `110_design_fan.py` | clear fan-consensus labels (two-group mixture, posterior ≥ 95% / ≤ 5%) train a per-image head; calibrated probability over the character's pictures; the character's own fan counts enter as evidence; elderly-look guard |
| publish | `109_design_publish.py` | experiment `loli_design_Fpriorfan`: state, probability, evidence lines |

States: **loli / shota** at p ≥ 0.8, **uncertain** 0.2–0.8, **not loli-like** below, plus **elderly design**,
**non-humanoid** and **no evidence**.

## Validation

Held-out franchises only (`100_v3_split.py`, fixed before anything was fitted); the reviewer's labels are a test set,
never training data.

| loli / shota model F | AUC | right | right where sure | uncertain |
|---|---|---|---|---|
| reviewer's checks (102 characters, 46 loli-like) | 0.902 | 79% | 90% | 21% |
| visual reading by a local vision model, reference only (116) | 0.969 | 90% | 98% | 19% |
| earlier systems on the reviewer's checks: v2 0.646, v3 0.692, child-tag pictures 0.739 | | | | |

Weak spots: boys (AUC 0.82 vs girls 0.93 on pictures alone: fans tag shota rarely and posts lend tags across
characters), creature-like designs, characters without a Danbooru tag, single-picture characters.

Personality, compared with fan sources the model never read (2,000 characters, 737 traits the fan wikis describe
clearly): the same pole for 45%, silent 46%, the opposite 5%.

Reviewer's review of the locked results (2026-11-28, `results/review_marks.json`): personality 29 right of 29 judged,
loli / shota design 25 right and 5 wrong of 30.
