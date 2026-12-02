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

if ! SQ_OUT="$(squeue -u "$USER" -t R,PD -h -o "%C")"; then
  echo "ERROR: squeue query failed; refusing to submit." >&2
  exit 1
fi

USED_CPUS=0
for c in $SQ_OUT; do
  if [[ "$c" =~ ^[0-9]+$ ]]; then
    USED_CPUS=$((USED_CPUS + c))
  fi
done

AVAIL=$((32 - USED_CPUS))
if [[ "$AVAIL" -lt 1 ]]; then
  echo "ERROR: $USED_CPUS CPUs running/pending across account (cap 32). Refusing to submit." >&2
  exit 1
else
  CAP="$MAX_CONC"
  if [[ "$N_SCEN" -lt "$CAP" ]]; then CAP="$N_SCEN"; fi
  if [[ "$AVAIL" -lt "$CAP" ]]; then CAP="$AVAIL"; fi
  if [[ "$CAP" -lt 1 ]]; then CAP=1; fi
fi

LAST_IDX=$((N_SCEN - 1))
ARR_JOB_ID="$(sbatch --parsable \
  --job-name="sb_${RUN_ID}" \
  --array="0-${LAST_IDX}%${CAP}" \
  scripts/speed/eval_array.sbatch "$POLICY" "$SPLIT" "$RUN_ID" "$KWARGS_JSON")"

GATHER_JOB_ID="$(sbatch --parsable \
  --job-name="sb_g_${RUN_ID}" \
  --dependency="afterok:${ARR_JOB_ID}" \
  scripts/speed/gather.sbatch "$POLICY" "$SPLIT" "$RUN_ID" "$DECISION" "$NOTES" "$KWARGS_JSON")"

echo "SUBMITTED run_id=$RUN_ID split=$SPLIT cap=$CAP (used_cpus=$USED_CPUS/32) arr_job=$ARR_JOB_ID gather_job=$GATHER_JOB_ID"
