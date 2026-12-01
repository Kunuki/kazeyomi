# Image → profile, Stage 1 step A (experiment, not approved)

Small heads on the stored WD-EVA02 picture embeddings that predict a character's profile from one picture: the 56 facet
poles, the 16 dere type scores and the loli / shota design probability. Plan: Stage 1 step A (no backbone training). Data:
the profile data set v1 (`dataset/README.md`). Branch `experiments`; not merged until the reviewer accepts it.

    uv run python experiments/image_profile/train.py       # ~2 min: model choice on validation, final heads, reference runs
    uv run python experiments/image_profile/evaluate.py    # ~1 min: read-out on the test franchises -> report.html
    uv run python experiments/image_profile/predict.py PICTURE [...]   # read any picture (one character)
    uv run python experiments/image_profile/predict.py --image-id 58893  # a data set picture, from its stored embedding

Outputs (local, git-ignored) under `data/experiments/image_profile/`: `report.html` (self-contained, light and dark),
`summary.txt`, `metrics.json`, `selection.json`, `pred_image.parquet` (both models on every usable picture; `in_training`
marks the training split), `pred_reference.parquet` (test pictures: shuffled-label runs, documentation heads), `models/`.

## Read first: what the numbers can and cannot mean

1. **The fused personality contains picture evidence from these same embeddings** (`pipeline/12_evidence_image.py`). A picture
   model trained on it partly reads the pipeline's own picture heads back.
2. **The loli / shota result is mostly a picture model on these embeddings** (model F). Its numbers here are that model reading
   itself back.
3. **Documentation.** "Pronounced vs absent" also separates well-described characters (many pronounced poles) from sparsely
   described ones: the share of a character's poles with any evidence, used as the score for every pole, reaches a mean AUC of
   0.83 without reading a trait. The **polarity** AUC (which pole, among characters documented on the facet with one pole only)
   is free of this.

The **text-only** targets (bios and episode summaries, no picture evidence) are the honest test.

## Setup

- Input: the stored 1024-d WD-EVA02 pre-logits of each usable picture (one character per picture, identity-checked), standardised.
  52,482 pictures: train 35,352, validation 3,805, test 13,325 (2,897 test characters).
- Targets: `full` = the locked fused poles, dere scores and loli p; `text` = the text-only poles, the dere scores computed from
  them with the locked definitions (the same code reproduces the locked dere scores exactly from the fused poles), and the same
  loli p. Soft targets, masked BCE; every picture weighted 1 / pictures of its character.
- Model choice on the validation franchises among linear heads and one hidden layer (512 / 1024, dropout, weight decay, learning
  rate), early stopping on the validation loss. Chosen: one hidden layer of 512 (full) and 1024 (text), dropout 0.5.
- Per character: the mean of its pictures' predictions.
- References: training mean; training mean per presentation (female / male); a documentation head (the same head trained only to
  guess the share of a character's poles with evidence); the locked picture heads (personality image evidence items of
  `12_evidence_image.py`, out-of-fold over all characters; the picture-only loli score of model F); five shuffled-label runs
  (labels permuted across the training characters).
- AUC: pronounced (pole ≥ 0.7, dere ≥ 0.5) vs absent (0), on targets with ≥ 20 pronounced test characters; polarity: high-only vs
  low-only characters per facet (≥ 20 each), score = predicted high − predicted low; 95% intervals from 1,000 bootstrap
  resamples of the test characters.

## Results (test franchises, 2026-12-01)

| | text-only | fused (circular) |
|---|---|---|
| polarity, mean over facets (which pole) | **0.70** (23 facets; female / male average 0.54; within F / M 0.69) | 0.73 |
| pronounced vs absent, mean over poles, per character | 0.67 (52 poles) | 0.69 |
| same, per picture | 0.64 | 0.66 |
| documentation head (no trait) | 0.62 | 0.61 |
| shuffled labels (5 runs) | 0.50–0.53 (polarity 0.50) | 0.51 |
| locked picture heads | 0.53 (polarity 0.60) | 0.58 (polarity 0.65) |
| dere types, mean AUC | 0.74 (14 types) | 0.77 (15) |
| top dere type, top-1 / top-3 | 28% / 54% (always the most common: 27% / 52%) | 27% / 48% (24% / 38%) |
| 1 / 4 / all pictures (1,495 characters with ≥ 4) | 0.62 / 0.64 / 0.64 | |
| official art vs screenshots (117 characters with both) | 0.61 vs 0.58 | |

Loli / shota design: AUC 0.99 against the locked call (circular); 0.88 (0.81–0.94) against the reviewer's design labels on the
94 of 102 labelled characters that have a usable picture (all 102 are in the test franchises), next to the locked result's 0.90
and its picture-only part's 0.88.

Best text-only polarities: Kind ↔ Cruel 0.79, Reserved ↔ Sociable 0.78, Gloomy ↔ Cheerful 0.78, Modest ↔ Smug 0.78, Cold ↔ Warm
0.77. Weakest: Fickle ↔ Loyal 0.57, Conventional ↔ Eccentric 0.58, Slack ↔ Diligent 0.60, Detached ↔ Devoted 0.61.

**Reading.** A single picture carries a real but modest signal about temperament: it tells warm from cold, sociable from
reserved, cheerful from gloomy and kind from cruel at AUC 0.75–0.79, mostly beyond what the female / male look explains. It says
little about loyalty, diligence, eccentricity or devotion, and it does not pick a character's top dere type better than the base
rate. More pictures help a little (1 → 4), official art reads slightly better than screenshots.
