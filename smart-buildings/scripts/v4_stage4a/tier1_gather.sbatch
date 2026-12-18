#!/bin/bash
#SBATCH -J sb_g_4a0
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -o logs/v4_4a0_gather_%j.out
#SBATCH -e logs/v4_4a0_gather_%j.err

set -euo pipefail
umask 077
cd /speed-scratch/o_iseri/smart-buildings
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"

SUITE="${1:-tier1_8}"
TASKS_DIR="${2:-reports/v4_stage4a/tier1_tasks}"
OUT_ROOT="${3:-reports/v4_stage4a}"

TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_g4a0_${SLURM_JOB_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

.venv/bin/python scripts/v4_stage4a/summarize_tier1.py \
  --suite "$SUITE" \
  --tasks-dir "$TASKS_DIR" \
  --out-root "$OUT_ROOT"
