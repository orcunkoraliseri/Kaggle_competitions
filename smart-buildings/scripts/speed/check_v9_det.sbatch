#!/bin/bash
#SBATCH -J sb_v9det
#SBATCH -p ps
#SBATCH -t 01:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH --constraint=speed1
#SBATCH -o logs/v9_det_%j.out
#SBATCH -e logs/v9_det_%j.err
# Usage: sbatch [--exclude=...] check_v9_det.sbatch <out_dir> <tag>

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

OUT_DIR="${1:?out dir}"
TAG="${2:?tag}"
TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_v9det_${SLURM_JOB_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"

.venv/bin/python scripts/v9/check_v9_determinism.py --out-dir "$OUT_DIR" --tag "$TAG"
