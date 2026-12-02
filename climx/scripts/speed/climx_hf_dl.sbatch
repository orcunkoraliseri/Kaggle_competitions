#!/bin/bash
#SBATCH -J climx_hf_dl
#SBATCH -p ps
#SBATCH -t 7-00:00:00
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -o /speed-scratch/o_iseri/climx/logs/%x_%j.out
#SBATCH -e /speed-scratch/o_iseri/climx/logs/%x_%j.err

set -euo pipefail
umask 077

export HDF5_USE_FILE_LOCKING=FALSE
WORKDIR=/speed-scratch/o_iseri/climx
cd "$WORKDIR"

SCRATCH_CACHE="${SLURM_TMPDIR:-$WORKDIR/tmp}/climx_dl_${SLURM_JOB_ID}"
mkdir -p "$SCRATCH_CACHE" "$WORKDIR/data" "$WORKDIR/reports"
export HF_HUB_CACHE="$SCRATCH_CACHE/hf_cache"
trap 'rm -rf "$SCRATCH_CACHE"' EXIT

"$WORKDIR/.venv/bin/python" -u - <<'PY'
import json
from pathlib import Path
import xarray as xr
from huggingface_hub import snapshot_download

data_dir = Path("/speed-scratch/o_iseri/climx/data")
snapshot_download(
    repo_id="isp-uv-es/ClimX",
    repo_type="dataset",
    local_dir=str(data_dir),
    allow_patterns=["full/**"],
    max_workers=4,
)

full_dir = data_dir / "full"
expected = [
    "NorESM2-MM_r1i1p1f1_with_forcing_forcings_all.nc",
    "NorESM2-MM_r1i1p1f1_with_forcing_hist_train_1850_1931.nc",
    "NorESM2-MM_r1i1p1f1_with_forcing_hist_train_1932_2014.nc",
    "NorESM2-MM_r1i1p1f1_with_forcing_test_forcings_ssp245.nc",
    "NorESM2-MM_r1i1p1f1_with_forcing_train_ssp126.nc",
    "NorESM2-MM_r1i1p1f1_with_forcing_train_ssp370.nc",
    "NorESM2-MM_r1i1p1f1_with_forcing_train_ssp585.nc",
]

manifest = {"files": {}, "total_bytes": 0}
for fname in expected:
    p = full_dir / fname
    if not p.exists():
        raise FileNotFoundError(f"Missing expected full dataset file: {p}")
    sz = p.stat().st_size
    with xr.open_dataset(p, engine="netcdf4", chunks={"time": 365}) as ds:
        dims = {k: int(v) for k, v in ds.sizes.items()}
        vars_list = sorted(list(ds.data_vars))
    manifest["files"][fname] = {
        "bytes": sz,
        "gb": round(sz / 1e9, 3),
        "dims": dims,
        "data_vars": vars_list,
    }
    manifest["total_bytes"] += sz
    print(f"Verified {fname}: {sz/1e9:.3f} GB dims={dims}")

manifest["total_gb"] = round(manifest["total_bytes"] / 1e9, 3)
out = Path("/speed-scratch/o_iseri/climx/reports/full_data_manifest.json")
out.write_text(json.dumps(manifest, indent=2))
print(f"Wrote {out}, total={manifest['total_gb']} GB")
PY
echo "CLIMX HF DOWNLOAD DONE"
