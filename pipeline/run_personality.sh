#!/bin/bash
# The locked personality pipeline, in the order of the full-corpus run that produced the results (2026-11-16 to 11-20).
# Long (the NLI passes take days on a laptop): run under caffeinate with the lid open and on AC power, e.g.
#   nohup caffeinate -i -s bash pipeline/run_personality.sh > data/logs/personality.log 2>&1 &
# Every step is resumable or cheap to repeat. Outputs: data/scratch/dere/ and data/scratch/experiments.sqlite.
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=3 OMP_NUM_THREADS=3
set -e
uv run python pipeline/lock.py

# 1. image features (once; resumable): WD-EVA02 embeddings of official art, identity-checked part crops
uv run python -u pipeline/20_embed_images.py --model wd_eva02_mps --workers 2 --official 24 --fan 0 --screens 0
uv run python -u pipeline/23_parts.py --per-char 6
uv run python -u pipeline/25_parts_ccip.py

# 2. text features (once): sentences and embeddings, clause polarity, age / seniority, curated lexicon scores
uv run python -u pipeline/01_text_features.py
uv run python -u pipeline/06_polarity.py
uv run python -u pipeline/08_age.py
uv run python -u pipeline/09_curated_lexicon.py

# 3. evidence per facet pole: bios and episode summaries (NLI), fan tags, fusion, image evidence, fusion again
uv run python -u pipeline/10_evidence_text.py
uv run python -u pipeline/13_evidence_episodes.py --focus-first
uv run python -u pipeline/12b_evidence_tags.py
uv run python -u pipeline/11_evidence_fuse.py
uv run python -u pipeline/12_evidence_image.py --features wd_whole
uv run python -u pipeline/12_evidence_image.py --features parts_ccip
uv run python -u pipeline/11_evidence_fuse.py

# 4. archetype mixture (profile shape), image probes, then the review: dere types, kin, shape
uv run python -u - <<'PY'
import sys; sys.path.insert(0, 'pipeline')
import textexp as T
for k in (6, 8):
    T.run("nmf", "evidence_poles", k, n_boot=5)
PY
uv run python -u pipeline/31_emb_probe.py --exp nmf_evidence_poles_k6 --model wd_eva02_mps
uv run python -u pipeline/24_parts_probe.py --exp nmf_evidence_poles_k6 --traits cur --k 32 --min-images 2 --identity
uv run python -u pipeline/50_review.py --exp nmf_evidence_poles_k6 --alt aa_nn_evidence_k6 --alts nmf_evidence_poles_k8,aa_nn_traits_cur_c_k8 --traits cur
echo PERSONALITY_DONE $(date)
