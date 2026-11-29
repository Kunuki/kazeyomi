#!/bin/bash
# The locked loli / shota design pipeline (model F), in the order of the runs that produced the results (2026-11-11 to 11-27).
# Needs the personality pipeline's image and text features (steps 1-2 of run_personality.sh) and 08_age.py.
# The Danbooru and Fandom fetches are slow on purpose (about 0.5-2 requests per second) and resumable:
#   nohup caffeinate -i -s bash pipeline/run_loli.sh > data/logs/loli.log 2>&1 &
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=3 OMP_NUM_THREADS=3
set -e
uv run python pipeline/lock.py

# 1. Danbooru post sets and image embeddings for the picture heads (once)
uv run python -u pipeline/62_design_set.py --fetch
uv run python -u pipeline/62_design_set.py --select
uv run python -u pipeline/62_design_set.py --embed
uv run python -u pipeline/64_embed_solo.py
uv run python -u pipeline/63_design_model.py
uv run python -u pipeline/63_design_model.py --portraits --illustrations --out design_image_v2

# 2. presentation (how a character appears; the loli / shota word follows it) and the profile inputs
uv run python -u pipeline/60_loli.py
uv run python -u pipeline/93_community_check.py --fetch wiki --scope corpus --n 20000
uv run python -u pipeline/94_wiki_appearance.py
uv run python -u pipeline/100_v3_split.py
uv run python -u pipeline/101_v3_identity.py
uv run python -u pipeline/102_v3_tags.py
uv run python -u pipeline/103_v3_text.py
uv run python -u pipeline/104_v3_image.py --draws 50
uv run python -u pipeline/105_v3_profile.py

# 3. fan consensus counts, design model F (fan-trained picture head + the character's own fan counts), publish
uv run python -u pipeline/107_danbooru_design_counts.py
uv run python -u pipeline/110_design_fan.py
uv run python -u pipeline/109_design_publish.py
echo LOLI_DONE $(date)
