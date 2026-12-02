#!/bin/bash
#SBATCH -J sb_setup
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -o logs/setup_%j.out
#SBATCH -e logs/setup_%j.err

set -euo pipefail
umask 077
cd /speed-scratch/o_iseri/smart-buildings
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
mkdir -p logs data/raw reports/rollout_cache reports/rollouts

if [ ! -d data/raw/smart_buildings ]; then
  python3 -m zipfile -e data/raw/neurips-2026-smart-buildings.zip data/raw/
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.12 --allow-existing
uv sync

SCRATCH_CACHE="${SLURM_TMPDIR:-/tmp}/sb_setup_${SLURM_JOB_ID}"
mkdir -p "$SCRATCH_CACHE/numba" "$SCRATCH_CACHE/matplotlib"
trap 'rm -rf "$SCRATCH_CACHE"' EXIT
export NUMBA_CACHE_DIR="$SCRATCH_CACHE/numba"
export MPLCONFIGDIR="$SCRATCH_CACHE/matplotlib"

uv run python -c "
import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path('data/raw').resolve()))
sys.path.insert(0, str(pathlib.Path('data/raw/kaggle_evaluation').resolve()))
import matplotlib; matplotlib.use('Agg')
from smart_buildings import evaluate
from kaggle_evaluation import smart_buildings_inference_server
from sb_ctrl.cv import build_folds_dataframe
df = build_folds_dataframe()
print('SPEED SETUP PASS: rows=', len(df))
"
