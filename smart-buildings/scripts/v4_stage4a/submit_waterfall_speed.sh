#!/bin/bash
set -euo pipefail
umask 077

cd /speed-scratch/o_iseri/smart-buildings
mkdir -p logs reports/v4_stage4a/waterfall_cache

SUITE="${1:-tier1_8}"
RUNGS="${2:-L0_V3,L1a_Hygiene_TankDrain,L1_StartLate_Full,L1b_OmniDep,L1b_CausalDep,L2a_HighTdis_200Pa,L2b_Occupied_AHU_PWM,L3_Econ_ASHP_Arbitrage,L3_NoPWM_LOO,L4_SoftL1_MicroShed,L5_Clairvoyance}"
MAX_CONC="${3:-28}"
STEPS="${4:-8640}"

case "$SUITE" in
  tune_fast_6) N_SCEN=6 ;;
  tier1_8)     N_SCEN=8 ;;
  dev_29)      N_SCEN=29 ;;
  *)
    echo "ERROR: Invalid suite '$SUITE' (conf/audit forbidden)." >&2
    exit 2
    ;;
esac

IFS=',' read -r -a RUNG_ARR <<< "$RUNGS"
N_RUNGS="${#RUNG_ARR[@]}"
N_TOTAL=$((N_RUNGS * N_SCEN))

source "scripts/speed/_cpu_cap.sh"
USED_CPUS="$(compute_peak_used_cpus)"
CAP="$(compute_safe_array_cap "$N_TOTAL" "$MAX_CONC" 1 "$USED_CPUS")"
LAST_IDX=$((N_TOTAL - 1))

ARR_JOB_ID="$(sbatch --parsable \
  --job-name="sb_4a1_${SUITE}" \
  --array="0-${LAST_IDX}%${CAP}" \
  scripts/v4_stage4a/waterfall_array.sbatch "$SUITE" "$RUNGS" "$STEPS")"

GATHER_JOB_ID="$(sbatch --parsable \
  --job-name="sb_g_4a1" \
  --dependency="afterany:${ARR_JOB_ID}" \
  scripts/v4_stage4a/waterfall_gather.sbatch "$SUITE" "$RUNGS")"

echo "SUBMITTED 4A.1 suite=$SUITE rungs=$N_RUNGS scens=$N_SCEN n_total=$N_TOTAL cap=$CAP (peak_used_cpus=$USED_CPUS/32, reserve_gather=1) arr_job=$ARR_JOB_ID gather_job=$GATHER_JOB_ID"
