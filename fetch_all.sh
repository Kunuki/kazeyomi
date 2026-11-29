#!/usr/bin/env bash
# The long-running acquisition stages, in order and resumable (the other fetchers are listed in README.md). Logs under data/logs/.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p data/logs
run() { echo "== $(date '+%F %T') $*"; uv run kazeyomi "$@" 2>&1 | tee -a "data/logs/$1_$2.log" | grep -E "INFO|WARN|ERR" | tail -n 3; }
run seed
run fetch anilist-stats
run fetch anilist                     # casts per anime until TARGET_CHARACTERS
run fetch mal                         # MAL via HTML
run report resolution
run fetch danbooru
run report coverage
echo "== done $(date '+%F %T')"
