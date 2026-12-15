#!/bin/bash
set -euo pipefail
umask 077

cd /speed-scratch/o_iseri/smart-buildings
mkdir -p logs

SWEEP_ID="${1:?Usage: bash scripts/speed/submit_sweep.sh <sweep_id> [max_concurrent=28] [after_job_id]}"
MAX_CONC="${2:-28}"
AFTER_JOB="${3:-}"
STEPS="${4:-8640}"

SWEEP_DIR="reports/sweeps/${SWEEP_ID}"
MANIFEST="${SWEEP_DIR}/manifest.json"
COUNT_FILE="${SWEEP_DIR}/task_count.txt"

if [[ ! -f "$MANIFEST" ]] || [[ ! -f "$COUNT_FILE" ]]; then
  echo "ERROR: Missing $MANIFEST or $COUNT_FILE" >&2
  exit 2
fi

N_TOTAL="$(tr -d '[:space:]' < "$COUNT_FILE")"
if ! [[ "$N_TOTAL" =~ ^[0-9]+$ ]] || [[ "$N_TOTAL" -lt 1 ]] || [[ "$N_TOTAL" -gt 10000 ]]; then
  echo "ERROR: Invalid task count in $COUNT_FILE: '$N_TOTAL'" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/speed/_cpu_cap.sh
source "${SCRIPT_DIR}/_cpu_cap.sh"

USED_CPUS="$(compute_peak_used_cpus)"
CAP="$(compute_safe_array_cap "$N_TOTAL" "$MAX_CONC" 1 "$USED_CPUS")"
LAST_IDX=$((N_TOTAL - 1))

ARR_ARGS=(
  --parsable
  --job-name="sb_${SWEEP_ID}"
  --array="0-${LAST_IDX}%${CAP}"
)
if [[ -n "$AFTER_JOB" ]]; then
  ARR_ARGS+=(--dependency="afterany:${AFTER_JOB}")
fi

ARR_JOB_ID="$(sbatch "${ARR_ARGS[@]}" \
  scripts/speed/eval_sweep_array.sbatch "$MANIFEST" "$STEPS")"

GATHER_JOB_ID="$(sbatch --parsable \
  --job-name="sb_g_${SWEEP_ID}" \
  --dependency="afterany:${ARR_JOB_ID}" \
  scripts/speed/gather_sweep.sbatch "$MANIFEST")"

echo "SUBMITTED sweep_id=$SWEEP_ID n_total=$N_TOTAL cap=$CAP (peak_used_cpus=$USED_CPUS/32, reserve_gather=1) arr_job=$ARR_JOB_ID gather_job=$GATHER_JOB_ID"
