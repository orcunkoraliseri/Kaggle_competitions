#!/bin/bash
#SBATCH -J sb_v9gw
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 3
#SBATCH --mem=8G
#SBATCH --constraint=speed1
#SBATCH -o logs/v9_gw_%j.out
#SBATCH -e logs/v9_gw_%j.err
# Usage: sbatch scripts/speed/verify_v9_gateway.sbatch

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

TASK_CACHE="${SLURM_TMPDIR:-/tmp}/sb_v9gw_${SLURM_JOB_ID}"
mkdir -p "$TASK_CACHE/numba" "$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
export NUMBA_CACHE_DIR="$TASK_CACHE/numba"
export MPLCONFIGDIR="$TASK_CACHE/matplotlib"

.venv/bin/python scripts/v9/verify_v9_gateway_parity.py --steps 8640
