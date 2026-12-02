#!/bin/bash
#SBATCH -J climx_phase4
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -o /speed-scratch/o_iseri/climx/logs/%x_%j.out
#SBATCH -e /speed-scratch/o_iseri/climx/logs/%x_%j.err

set -euo pipefail
umask 077

export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}

WORKDIR=/speed-scratch/o_iseri/climx
export PYTHONPATH="$WORKDIR/src:${PYTHONPATH:-}"
SCRATCH_CACHE="${SLURM_TMPDIR:-$WORKDIR/tmp}/climx_phase4_${SLURM_JOB_ID}"
mkdir -p "$SCRATCH_CACHE/numba" "$SCRATCH_CACHE/mpl"
export NUMBA_CACHE_DIR="$SCRATCH_CACHE/numba"
export MPLCONFIGDIR="$SCRATCH_CACHE/mpl"
trap 'rm -rf "$SCRATCH_CACHE"' EXIT

cd "$WORKDIR"
"$WORKDIR/.venv/bin/python" -u scripts/run_full_phase4_blend.py "$@"
