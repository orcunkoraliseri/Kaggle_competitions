#!/bin/bash
#SBATCH -J sb_4a0_t1
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -o logs/v4_4a0_%A_%a.out
#SBATCH -e logs/v4_4a0_%A_%a.err

set -euo pipefail
umask 077
cd /speed-scratch/o_iseri/smart-buildings
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"

SUITE="${1:-tier1_8}"
STEPS="${2:-8640}"
OUT_DIR="${3:-reports/v4_stage4a/tier1_tasks}"

TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_4a0_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

.venv/bin/python scripts/v4_stage4a/run_tier1_parity.py \
  --suite "$SUITE" \
  --task-index "$SLURM_ARRAY_TASK_ID" \
  --steps "$STEPS" \
  --out-dir "$OUT_DIR"
