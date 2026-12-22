#!/bin/bash
#SBATCH -J sb_g_v8diag
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -o logs/gather_v8_diag_%j.out
#SBATCH -e logs/gather_v8_diag_%j.err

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

MANIFEST="${1:?Usage: sbatch gather_v8_diag.sbatch <manifest_json>}"
.venv/bin/python scripts/v8/summarize_v8_diag.py --manifest "$MANIFEST"
