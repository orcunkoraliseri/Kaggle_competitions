#!/bin/bash
set -euo pipefail
umask 077

cd /speed-scratch/o_iseri/smart-buildings
mkdir -p logs

POLICY="${1:?Usage: bash scripts/speed/submit_eval.sh <policy> <split> <run_id> [kwargs_json] [decision] [notes] [max_concurrent]}"
SPLIT="${2:?missing split}"
RUN_ID="${3:?missing run_id}"
KWARGS_JSON="${4-}"
if [[ -z "$KWARGS_JSON" ]]; then
  KWARGS_JSON='{}'
fi
DECISION="${5:-EVALUATED}"
NOTES="${6:-}"
MAX_CONC="${7:-15}"

case "$SPLIT" in
  tune_fast) N_SCEN=6 ;;
  tune)      N_SCEN=15 ;;
  conf)      N_SCEN=15 ;;
  full30)    N_SCEN=30 ;;
  train_proc) N_SCEN=8 ;;
  v2_stress)  N_SCEN=6 ;;
  audit)     N_SCEN=18 ;;
  *)
    echo "Unsupported split: $SPLIT" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/speed/_cpu_cap.sh
source "${SCRIPT_DIR}/_cpu_cap.sh"

USED_CPUS="$(compute_peak_used_cpus)"
CAP="$(compute_safe_array_cap "$N_SCEN" "$MAX_CONC" 1 "$USED_CPUS")"

LAST_IDX=$((N_SCEN - 1))
ARR_JOB_ID="$(sbatch --parsable \
  --job-name="sb_${RUN_ID}" \
  --array="0-${LAST_IDX}%${CAP}" \
  scripts/speed/eval_array.sbatch "$POLICY" "$SPLIT" "$RUN_ID" "$KWARGS_JSON")"

GATHER_JOB_ID="$(sbatch --parsable \
  --job-name="sb_g_${RUN_ID}" \
  --dependency="afterok:${ARR_JOB_ID}" \
  scripts/speed/gather.sbatch "$POLICY" "$SPLIT" "$RUN_ID" "$DECISION" "$NOTES" "$KWARGS_JSON")"

echo "SUBMITTED run_id=$RUN_ID split=$SPLIT cap=$CAP (peak_used_cpus=$USED_CPUS/32, reserve_gather=1) arr_job=$ARR_JOB_ID gather_job=$GATHER_JOB_ID"
