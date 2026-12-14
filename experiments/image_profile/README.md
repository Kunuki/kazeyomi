# Image → profile reader

One picture of an anime character in, the estimated profile out: 16 dere types, 28 personality traits (56 poles), the loli scale.
The only input is the picture.

| File | What it is |
|---|---|
| `reader.py` | the model: opens any picture file, runs the WD-EVA02 tagger and the trained head, returns the three groups |
| `weights/reader.safetensors` | the trained weights (4.5 MB) |
| `weights/reader.json` | model card: output names, scores, reliability per output, spread of the outputs over held-out pictures |
| `app.py` | upload page (local): `PYTHONDONTWRITEBYTECODE=1 uv run python experiments/image_profile/app.py` → http://127.0.0.1:8772/; the switch at the top right shows the dere types and loli scale in plain English |
| `train_reader.py` | trains the model again from the data set and rewrites `weights/` (about a minute, CPU; same weights every run) |
| `ip_common.py` | shared helpers for training (targets, embeddings, head training, AUC); also used by the generator's read-out |

Command line: `uv run python experiments/image_profile/reader.py picture.png`.

## Model

Tagger embedding of the picture (white background, padded to a square, 448 px; 1024 values) → standardise → linear 1024 → GELU →
linear 73 → sigmoid. Targets are the locked fused results of the picture's character; every solo, identity-checked picture is a
training example and every character counts the same. 71,762 training pictures of 6,562 characters; split by franchise.

Held-out franchises (2,861 characters), one random picture per character; 0.50 = guessing:

| | |
|---|---|
| Which pole of a trait | 0.70 |
| Trait pronounced vs absent | 0.67 |
| Dere type pronounced vs absent | 0.74 |
| Type with the highest score is the top type | 27% (always the most common type: 24%) |
| Type that stands out most is the top type | 20% (among the first three: 42%) |
| Loli scale vs hand labels | 0.87 |

Expressive, look-coded traits read well (deredere, genki, Otaku, Sociable, tsundere, Cruel, Reserved, Cheerful: 0.75–0.88);
conduct and ability traits are near guessing (Sharp, Competent, Loyal, Diligent, Proper, Dominant: 0.52–0.61). `reader.json` has
the value per output; the page marks each row.

## What was tried and did not beat this (December 2026)

Other targets (documented-only, signed), tagger tag scores as input, face crop, whole + face, staged estimation, separate models
per group, a learned multi-head cropper, fine-tuning the tagger's last blocks, CLIP alone and with the tagger: all 0.68–0.71 on
which-pole AUC. The limit is what one picture carries. Scripts and result files of these runs are in the local archive
(`archive/image_profile_experiments_2026-12/`, not in git).
