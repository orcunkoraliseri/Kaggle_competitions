#!/bin/bash
set -euo pipefail
umask 077

cd /speed-scratch/o_iseri/smart-buildings
mkdir -p logs reports/v4_stage4a/tier1_tasks

SUITE="${1:-tier1_8}"
MAX_CONC="${2:-8}"
STEPS="${3:-8640}"

case "$SUITE" in
  tune_fast_6) N_TOTAL=6 ;;
  tier1_8)     N_TOTAL=8 ;;
  dev_29)      N_TOTAL=29 ;;
  *)
    echo "ERROR: Invalid suite '$SUITE' (conf/audit forbidden)." >&2
    exit 2
    ;;
esac

source "scripts/speed/_cpu_cap.sh"
USED_CPUS="$(compute_peak_used_cpus)"
CAP="$(compute_safe_array_cap "$N_TOTAL" "$MAX_CONC" 1 "$USED_CPUS")"
LAST_IDX=$((N_TOTAL - 1))

ARR_JOB_ID="$(sbatch --parsable \
  --job-name="sb_4a0_${SUITE}" \
  --array="0-${LAST_IDX}%${CAP}" \
  scripts/v4_stage4a/tier1_array.sbatch "$SUITE" "$STEPS")"

GATHER_JOB_ID="$(sbatch --parsable \
  --job-name="sb_g_4a0" \
  --dependency="afterany:${ARR_JOB_ID}" \
  scripts/v4_stage4a/tier1_gather.sbatch "$SUITE")"

echo "SUBMITTED suite=$SUITE n_total=$N_TOTAL cap=$CAP (peak_used_cpus=$USED_CPUS/32, reserve_gather=1) arr_job=$ARR_JOB_ID gather_job=$GATHER_JOB_ID"
