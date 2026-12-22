#!/bin/bash
# Runs ON the laptop.
# Usage: v8_diag_from_laptop.sh submit [ignore_ids] | status | pull
# ignore_ids: see submit_v8_diag.sh.
set -euo pipefail

HOST="${SPEED_HOST:-o_iseri@speed.encs.concordia.ca}"
DEST=/speed-scratch/o_iseri/smart-buildings
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

case "${1:-}" in
  submit)
    # -R keeps the paths. No --delete: nothing on the cluster is ever removed.
    rsync -azR --exclude '__pycache__' --exclude '*.pyc' \
      src/sb_ctrl src/sb_ctrl_v7 \
      scripts/v4_stage4a/__init__.py scripts/v4_stage4a/scenarios.py \
      scripts/v5/__init__.py scripts/v5/e1_public_ref \
      scripts/v8 \
      scripts/speed/_cpu_cap.sh scripts/speed/submit_v8_diag.sh \
      scripts/speed/eval_v8_diag_array.sbatch scripts/speed/gather_v8_diag.sbatch \
      reports/folds.csv reports/v8_diag/manifest.json reports/v8_diag/task_count.txt \
      reports/v8_diag/local_mac \
      data/generated/v8_balanced30 \
      "$HOST:$DEST/"
    ssh "$HOST" "bash $DEST/scripts/speed/submit_v8_diag.sh 28 ${2:-}"
    ;;
  status)
    ssh "$HOST" "squeue -u o_iseri -t R,PD -o '%.16i %.20j %.3t %.5C %.12M %.12L %R'"
    ;;
  pull)
    # Summary first, then the per-episode records (a few KB each).
    rsync -az "$HOST:$DEST/reports/v8_diag/summary.json" "$HOST:$DEST/reports/v8_diag/summary.md" reports/v8_diag/
    rsync -az "$HOST:$DEST/reports/v8_diag/cache" reports/v8_diag/
    head -20 reports/v8_diag/summary.md
    ;;
  *)
    echo "Usage: $0 submit|status|pull" >&2
    exit 2
    ;;
esac
