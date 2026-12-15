#!/bin/bash
#SBATCH -J sb_preflight
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -o logs/preflight_%j.out
#SBATCH -e logs/preflight_%j.err

set -euo pipefail
umask 077
cd /speed-scratch/o_iseri/smart-buildings
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

MANIFEST="${1:?Usage: sbatch preflight_sweep.sbatch <manifest_json>}"

TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_pre_${SLURM_JOB_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"

.venv/bin/python scripts/test_speed_sweep_harness.py
.venv/bin/python -c "
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path('src').resolve()))
from sb_ctrl.experiment import compute_sb_ctrl_hash

h = compute_sb_ctrl_hash()
assert h == '2992711848bcfa11', f'Hash mismatch: {h}'
print('LOCKED V2 HASH INTACT:', h)

m = json.loads(pathlib.Path('${MANIFEST}').read_text(encoding='utf-8'))
missing = [s['scenario_dir'] for s in m['scenarios'] if not pathlib.Path(s['scenario_dir']).exists()]
assert not missing, f'Missing scenario_dir(s): {missing}'
print('SCENARIOS PRESENT:', len(m['scenarios']), 'TASKS:', m['n_total'])
"
.venv/bin/python scripts/run_sweep_task.py --manifest "${MANIFEST}" --task-index 0 --steps 10
