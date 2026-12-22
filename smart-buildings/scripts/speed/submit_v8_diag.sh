#!/bin/bash
# Runs ON a Speed login node. Only squeue/sbatch/mkdir: no compute here.
# Usage: submit_v8_diag.sh [max_concurrent] [ignore_ids]
#   ignore_ids  comma-separated WAITING job IDs to leave out of the 32-CPU count,
#               only after checking that they cannot run beside this array (their
#               dependency failed, or they start only when a counted job ends).
#               Running jobs are always counted.
set -euo pipefail
umask 077

cd /speed-scratch/o_iseri/smart-buildings
mkdir -p logs

MAX_CONC="${1:-28}"
IGNORE_IDS="${2:-}"
if [[ -n "$IGNORE_IDS" ]] && ! [[ "$IGNORE_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "ERROR: ignore_ids must look like 123,456" >&2
  exit 2
fi
RUN_DIR="reports/v8_diag"
MANIFEST="${RUN_DIR}/manifest.json"
COUNT_FILE="${RUN_DIR}/task_count.txt"

for f in "$MANIFEST" "$COUNT_FILE" .venv/bin/python data/raw/smart_buildings/evaluate.py; do
  if [[ ! -e "$f" ]]; then
    echo "ERROR: missing $PWD/$f" >&2
    exit 2
  fi
done
N_TOTAL="$(tr -d '[:space:]' < "$COUNT_FILE")"
if ! [[ "$N_TOTAL" =~ ^[0-9]+$ ]] || [[ "$N_TOTAL" -lt 1 ]] || [[ "$N_TOTAL" -gt 200 ]]; then
  echo "ERROR: invalid task count '$N_TOTAL' in $COUNT_FILE" >&2
  exit 2
fi
if [[ -n "$(squeue -h -u "$USER" -n sb_v8diag -t R,PD)" ]]; then
  echo "ERROR: a V8 diagnostic array is already queued or running. Not submitting twice." >&2
  exit 3
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/speed/_cpu_cap.sh
source "${SCRIPT_DIR}/_cpu_cap.sh"
show_jobs() {
  echo "Jobs on this account now:"
  squeue -u "$USER" -t R,PD -o "%.16i %.20j %.3t %.5C %.12M %.12L %R"
}

META="$(squeue -u "$USER" -t R,PD -h -o "%i|%t|%C")"
RUNNING="$(printf '%s\n' "$META" | awk -F'|' '$2 == "R" {n += $3} END {print n + 0}')"
USED_CPUS="$(printf '%s\n' "$META" | awk -F'|' -v ids="$IGNORE_IDS" '
  BEGIN { n = split(ids, a, ","); for (i = 1; i <= n; i++) skip[a[i]] = 1 }
  { base = $1; sub(/_.*/, "", base); if (!($2 == "PD" && (base in skip))) print }
' | parse_squeue_peak_cpus)"
if [[ "$RUNNING" -gt "$USED_CPUS" ]]; then USED_CPUS="$RUNNING"; fi
if ! CAP="$(compute_safe_array_cap "$N_TOTAL" "$MAX_CONC" 1 "$USED_CPUS")"; then
  show_jobs
  exit 1
fi

ARR_JOB_ID="$(sbatch --parsable --job-name=sb_v8diag \
  --array="0-$((N_TOTAL - 1))%${CAP}" \
  scripts/speed/eval_v8_diag_array.sbatch "$MANIFEST")"
GATHER_JOB_ID="$(sbatch --parsable --dependency="afterany:${ARR_JOB_ID}" \
  scripts/speed/gather_v8_diag.sbatch "$MANIFEST")"

echo "SUBMITTED ignored_waiting=${IGNORE_IDS:-none} n_total=$N_TOTAL cap=$CAP (counted_cpus=$USED_CPUS/32, running=$RUNNING) arr_job=$ARR_JOB_ID gather_job=$GATHER_JOB_ID"
