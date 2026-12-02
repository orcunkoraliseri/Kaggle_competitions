#!/bin/bash
#SBATCH -J climx_setup
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -o /speed-scratch/o_iseri/climx/logs/%x_%j.out
#SBATCH -e /speed-scratch/o_iseri/climx/logs/%x_%j.err

set -euo pipefail
umask 077

export HDF5_USE_FILE_LOCKING=FALSE
export PATH="$HOME/.local/bin:$PATH"

WORKDIR=/speed-scratch/o_iseri/climx
mkdir -p "$WORKDIR/logs" "$WORKDIR/vendor" "$WORKDIR/data" "$WORKDIR/reports" "$WORKDIR/submissions"
cd "$WORKDIR"

SCRATCH_CACHE="${SLURM_TMPDIR:-$WORKDIR/tmp}/climx_setup_${SLURM_JOB_ID}"
mkdir -p "$SCRATCH_CACHE/uv" "$SCRATCH_CACHE/pip" "$SCRATCH_CACHE/mpl"
export UV_CACHE_DIR="$SCRATCH_CACHE/uv"
export PIP_CACHE_DIR="$SCRATCH_CACHE/pip"
export MPLCONFIGDIR="$SCRATCH_CACHE/mpl"
trap 'rm -rf "$SCRATCH_CACHE"' EXIT

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d "$WORKDIR/vendor/ClimX/.git" ]; then
  git clone https://github.com/IPL-UV/ClimX.git "$WORKDIR/vendor/ClimX"
fi
git -C "$WORKDIR/vendor/ClimX" checkout -q 142de0941414cf4b113dd44d2187b46aa53b5ae2
echo "ClimX commit: $(git -C "$WORKDIR/vendor/ClimX" rev-parse HEAD)"

uv venv --python 3.11 --allow-existing
uv sync

# Install PyTorch (CUDA wheel for A100 GPUs on Speed)
uv pip install torch --index-url https://download.pytorch.org/whl/cu124

"$WORKDIR/.venv/bin/python" -c "
import xclim, xarray, netCDF4, numba, pyarrow, huggingface_hub, torch
print('python:', __import__('sys').version.split()[0])
print('xclim:', xclim.__version__)
print('xarray:', xarray.__version__)
print('torch:', torch.__version__)
"
echo "CLIMX SETUP DONE"
