#!/bin/bash
#SBATCH -J sb_v5hld
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -o logs/v5_holdout_%A_%a.out
#SBATCH -e logs/v5_holdout_%A_%a.err

set -euo pipefail
umask 077
cd /speed-scratch/o_iseri/smart-buildings
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

MANIFEST="${1:?Usage: sbatch --array=0-N eval_v5_holdout_array.sbatch <manifest_json> [steps]}"
STEPS="${2:-8640}"

TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_v5hld_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

.venv/bin/python scripts/v5/run_v5_holdout_task.py \
  --manifest "$MANIFEST" \
  --task-index "$SLURM_ARRAY_TASK_ID" \
  --steps "$STEPS"
