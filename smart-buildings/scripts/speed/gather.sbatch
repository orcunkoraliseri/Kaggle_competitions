#!/bin/bash
#SBATCH -J sb_gather
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -o logs/gather_%j.out
#SBATCH -e logs/gather_%j.err

set -euo pipefail
umask 077
cd /speed-scratch/o_iseri/smart-buildings
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

POLICY="${1:?Usage: sbatch gather.sbatch <policy> <split> <run_id> [decision] [notes] [kwargs_json]}"
SPLIT="${2:?missing split}"
RUN_ID="${3:?missing run_id}"
DECISION="${4:-EVALUATED}"
NOTES="${5:-}"
KWARGS_JSON="${6-}"
if [[ -z "$KWARGS_JSON" ]]; then
  KWARGS_JSON='{}'
fi

TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_gather_${SLURM_JOB_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"

.venv/bin/python scripts/run_eval.py \
  --policy "$POLICY" \
  --split "$SPLIT" \
  --run-id "$RUN_ID" \
  --policy-kwargs-json "$KWARGS_JSON" \
  --gather \
  --decision "$DECISION" \
  --notes "$NOTES"
