#!/bin/bash
#SBATCH -J sb_v10stage
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH --constraint=speed1
#SBATCH -o logs/v10_stage_%A_%a.out
#SBATCH -e logs/v10_stage_%A_%a.err
# Usage: sbatch --array=0-N%28 eval_v10_stage_array.sbatch <manifest> <out_dir> [--open-holdout]

set -euo pipefail
umask 077
cd /speed-scratch/o_iseri/smart-buildings
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export OPENBLAS_CORETYPE=SkylakeX

MANIFEST="${1:?manifest}"
OUT_DIR="${2:?out dir}"
TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_v10stage_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"

.venv/bin/python scripts/v10/run_v10_stage_task.py \
  --manifest "$MANIFEST" --task-index "$SLURM_ARRAY_TASK_ID" --out-dir "$OUT_DIR" "${@:3}"
