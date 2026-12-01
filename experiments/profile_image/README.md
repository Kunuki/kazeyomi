# Profile → image, Stage 2 pilot (experiment, not approved)

A pixel-space diffusion model trained **from scratch** on this Mac that draws a 64 × 64 face-and-hair crop of a character from a
personality profile. The pilot answers one question: does the profile steer the picture at all? Branch `experiments`; not merged
until the reviewer accepts it.

## Limits of this experiment (the plan's, unchanged)

- Only **general-rated solo pictures**: usable pictures of the data set (one character, identity-checked) that are Danbooru
  official art rated general, MAL / AniList portraits, or screenshots rated general. **No fan art**, no sensitive-rated pictures.
- The **lewdness and flirtation facets are left out of the conditioning** (26 of the 28 facets).
- The **loli / shota result is not a generation control** and not an input.
- The model draws characters; it is not a tool for sexualised pictures.

## Data

`crops.py` extracts every eligible picture once into `data/experiments/profile_image/crops/` (uint8 shards + meta); a rerun adds
only new pictures, so pictures added to the data set later (dataset/features.py) join the training at the next checkpoint.
Crop: the stored face box (detector box widened 8%) → a square of 2.2 × its longer side, centred 0.12 × side below the face
centre (hair above, some shoulder), shrunk and shifted to stay inside the picture (no padding), Lanczos to 64 px; random
horizontal flip is the only augmentation. Contact sheet of the widening factors: `data/experiments/profile_image/crop_factor_sheet.jpg`.
Training reads the train split only; the validation split gives a fixed-noise validation loss; the test franchises are never
trained on (their profiles are sampling inputs only).

## Model

- U-Net, 39.9 M parameters, plain PyTorch, no pre-trained weights: base 128 channels, ×(1, 2, 2, 2) at 64 / 32 / 16 / 8 px, two
  residual blocks per level, self-attention at 16 and 8 px, dropout 0.1 (`model.py`).
- **Rectified flow**: x_t = (1 − t)·x₀ + t·ε, the network predicts v = ε − x₀, t from a logit-normal distribution, Heun sampler
  (40 steps). Chosen as the simplest current objective that trains robustly at small scale: one loss, no noise schedule to tune,
  few sampling steps, classifier-free guidance unchanged.
- AdamW (lr 2e-4, 2,000 warm-up steps, then constant), gradient clipping 1.0, EMA of the weights (0.9995); sheets use the EMA.
- **Conditioning**: the character's 26 signed facet values (the locked **fused** result, high pole − low pole: the profile the
  reviewer means), presentation (female / male) and picture kind (official art / screenshot) as nuisance controls, so personality
  is not confounded with them. One global vector → MLP → added to the time embedding → every residual block reads it as a scale
  and shift of its normalised activations (adaptive group norm). The profile is dropped (zeros plus a "no profile" flag) for 12%
  of the examples and the nuisance controls for 5%, so classifier-free guidance can amplify the profile alone (the unconditional
  pass keeps presentation and kind).
- **Chance reference**: a second, identical model in the same process whose profiles are permuted across the training characters
  (presentation and kind kept). It trains one step for every three main steps and stops at a fixed step count; the read-out
  compares the two at equal steps (`train.py --shuffled-every`, `--shuffled-max-steps`).

## Run

    uv run python experiments/profile_image/crops.py                 # extract crops (again after the data set grows)
    nohup caffeinate -i -s uv run python -u experiments/profile_image/train.py --run run \
        > data/logs/profile_image_train.log 2>&1 &                    # resumable; --hours caps the total wall time
    touch data/experiments/profile_image/run/STOP                    # stop safely (saves a checkpoint, then exits)
    uv run python experiments/profile_image/sample.py --run run      # sheets: test characters, single-pole pairs, guidance 1-5
    uv run python experiments/profile_image/readout.py --run run     # steering, Frechet distance, copying (main vs shuffled)

Outputs under `data/experiments/profile_image/<run>/`: `ckpt.pt` (latest, resumable), `config.json`, `samples/` (monitoring
sheets), `ema/` (EMA snapshots at each sheet, float16), `sheets_*` (sample.py), `readout_step*` (readout.py).

## Read-out (readout.py)

1. The Stage 1 text-only reader on real 64 px crops (upscaled to 448 px) vs on the full pictures: how much it loses at this
   resolution bounds what steering can show.
2. Steering: single-pole pairs (all facets 0, one at +1 vs −1, same noise) and held-out characters' profiles, read by that
   reader; per facet, main against shuffled.
3. Fréchet distance in WD-EVA02 space to held-out real crops, with the real-vs-real split-half distance as the floor.
4. Copying: the nearest training crop (embedding cosine) for a sample of outputs, side by side.

Caveat: reader and generator share training data, so the sample sheets for the reviewer to look at are part of the read-out.
