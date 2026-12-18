#!/bin/bash
#SBATCH -J sb_g_4a1
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -o logs/v4_4a1_gather_%j.out
#SBATCH -e logs/v4_4a1_gather_%j.err

set -euo pipefail
umask 077
cd /speed-scratch/o_iseri/smart-buildings
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"

SUITE="${1:-tier1_8}"
RUNGS="${2:?Missing comma-separated rung list}"
CACHE_DIR="${3:-reports/v4_stage4a/waterfall_cache}"
OUT_ROOT="${4:-reports/v4_stage4a}"

TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_g4a1_${SLURM_JOB_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

.venv/bin/python scripts/v4_stage4a/summarize_waterfall.py \
  --suite "$SUITE" \
  --rungs "$RUNGS" \
  --cache-dir "$CACHE_DIR" \
  --out-root "$OUT_ROOT"
