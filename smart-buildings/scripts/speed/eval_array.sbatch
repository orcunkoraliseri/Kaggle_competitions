#!/bin/bash
#SBATCH -J sb_eval
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -o logs/eval_%A_%a.out
#SBATCH -e logs/eval_%A_%a.err

set -euo pipefail
umask 077
cd /speed-scratch/o_iseri/smart-buildings
export PATH="$HOME/.local/bin:$PATH"

POLICY="${1:?Usage: sbatch --array=0-14 eval_array.sbatch <policy> <split> <run_id> [kwargs_json]}"
SPLIT="${2:?missing split}"
RUN_ID="${3:?missing run_id}"
KWARGS_JSON="${4-}"
if [[ -z "$KWARGS_JSON" ]]; then
  KWARGS_JSON='{}'
fi

TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

.venv/bin/python scripts/run_eval.py \
  --policy "$POLICY" \
  --split "$SPLIT" \
  --run-id "$RUN_ID" \
  --policy-kwargs-json "$KWARGS_JSON" \
  --task-index "$SLURM_ARRAY_TASK_ID"
