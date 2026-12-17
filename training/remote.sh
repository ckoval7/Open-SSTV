#!/usr/bin/env bash
# Run a training-tool command on the generation box with fresh code.
#   training/remote.sh python -m training.datagen.shard /data/shard --count 1000
# Syncs this worktree (code only) first; data is synced separately.
set -euo pipefail
HOST="${SSTV_REMOTE:?set SSTV_REMOTE to the generation host (an ssh name)}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
rsync -az --exclude .venv --exclude .git --exclude '__pycache__' --exclude '.*_cache' \
  --exclude meme_sources --exclude onair_compare --exclude '*.png' "$HERE/" "$HOST:sstv-ml/Open-SSTV-ml/"
[ $# -eq 0 ] && exit 0
cmd="$*"
cmd="${cmd/#python /../.venv/bin/python }"
ssh "$HOST" "cd ~/sstv-ml/Open-SSTV-ml && export OPEN_SSTV_DATA=~/sstv-ml/data \
  HF_CORPUS=~/sstv-ml/hf-channel-sim/corpus OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 && $cmd"
