"""Build per-variable float32 memmap caches, monthly stats, thresholds, forcings, and GT indices on Speed."""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import xarray as xr
import xclim

from climx_emu.indices import (
    OFFICIAL_15,
    build_time_metadata,
    compute_indices_fast_chunked,
)
from climx_emu.io import (
    ALL_FORCING_VARS,
    KG_M2_S_TO_MM_DAY,
    TARGET_VARS,
    load_climx_datasets,
)


def _save_per_var_memmaps(ds: xr.Dataset, cache_dir: Path, sc: str, chunk_days: int = 3650) -> tuple[int, int, int]:
    """Stream NetCDF daily targets into per-variable contiguous (T, nlat, nlon) float32 .npy files."""
    T = int(ds.sizes["time"])
    nlat = int(ds.sizes["lat"])
    nlon = int(ds.sizes["lon"])
    shape = (T, nlat, nlon)

    paths = {v: cache_dir / f"daily_{sc}_{v}.npy" for v in TARGET_VARS}
    if all(p.exists() for p in paths.values()):
        return shape

    mmaps = {
        v: np.lib.format.open_memmap(paths[v], mode="w+", dtype=np.float32, shape=shape)
        for v in TARGET_VARS
    }
    for t0 in range(0, T, chunk_days):
        t1 = min(T, t0 + chunk_days)
        sub = ds[list(TARGET_VARS)].isel(time=slice(t0, t1)).load()
        for v in TARGET_VARS:
            vals = sub[v].transpose("time", "lat", "lon").values.astype(np.float32, copy=False)
            if v in ("pr", "huss", "sfcWind"):
                vals = np.maximum(vals, 0.0)
            mmaps[v][t0:t1] = vals
            mmaps[v].flush()
        del sub
        print(f"  wrote {sc}: days {t0}..{t1}/{T}")
    for mm in mmaps.values():
        del mm
    return shape


def _compute_monthly_stats(
    cache_dir: Path,
    sc: str,
    times: np.ndarray,
    shape: tuple[int, int, int],
) -> None:
    """Precompute compact per-(year, month, lat, lon) stats for fast full-grid Family A/B fitting."""
    out_path = cache_dir / f"monthly_stats_{sc}.npz"
    if out_path.exists():
        return

    _, nlat, nlon = shape
    years_d = np.array([int(t.year) for t in times], dtype=np.int32)
    months_d = np.array([int(t.month) for t in times], dtype=np.int32)
    unique_years = np.unique(years_d)
    n_years = len(unique_years)

    stats: dict[str, np.ndarray] = {"years": unique_years}
    cont_vars = ("tas", "tasmax", "tasmin", "huss", "psl", "sfcWind")

    for v in cont_vars:
        mm = np.load(cache_dir / f"daily_{sc}_{v}.npy", mmap_mode="r")
        mu = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
        ls = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
        for yi, yr in enumerate(unique_years):
            ymask = years_d == yr
            blk_y = np.asarray(mm[ymask], dtype=np.float32)
            if v == "huss":
                blk_y = np.log10(np.maximum(blk_y, 1e-8))
            m_y = months_d[ymask]
            for m_idx in range(12):
                sub = blk_y[m_y == (m_idx + 1)]
                mu[yi, m_idx] = sub.mean(axis=0)
                ls[yi, m_idx] = np.log(np.maximum(sub.std(axis=0), 1e-4))
        stats[f"{v}_mean"] = mu
        stats[f"{v}_logstd"] = ls
        del mm

    mm_pr = np.load(cache_dir / f"daily_{sc}_pr.npy", mmap_mode="r")
    pwet = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
    iwet = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
    for yi, yr in enumerate(unique_years):
        ymask = years_d == yr
        blk_y = np.asarray(mm_pr[ymask], dtype=np.float32) * np.float32(KG_M2_S_TO_MM_DAY)
        m_y = months_d[ymask]
        for m_idx in range(12):
            sub = blk_y[m_y == (m_idx + 1)]
            wet = sub >= 1.0
            pwet[yi, m_idx] = wet.mean(axis=0)
            w_sum = np.where(wet, sub, 0.0).sum(axis=0)
            w_cnt = wet.sum(axis=0)
            imean = np.where(w_cnt > 0, w_sum / np.maximum(w_cnt, 1), 1.0)
            iwet[yi, m_idx] = np.log(np.maximum(imean, 0.5))
    stats["pr_pwet"] = pwet
    stats["pr_logiwet"] = iwet
    del mm_pr

    np.savez(out_path, **stats)
    print(f"  wrote {out_path.name}")


def main() -> None:
    t_start = time.perf_counter()
    root = Path("/speed-scratch/o_iseri/climx")
    data_root = root / "data"
    cache_dir = data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    du = shutil.disk_usage(root)
    print(f"Scratch free space: {du.free / 1e9:.1f} GB / {du.total / 1e9:.1f} GB")
    if du.free < 300e9:
        raise RuntimeError(f"Insufficient free scratch space ({du.free/1e9:.1f} GB < 300 GB)")

    ds_all = load_climx_datasets(data_root, variant="full", load_targets=False, load_forcings=False)

    # 1. Historical 1961-1990 percentile thresholds (one variable at a time to bound RAM)
    thresh_path = cache_dir / "thresholds_1961_1990.npz"
    if not thresh_path.exists():
        print("Computing 1961-1990 percentile thresholds sequentially on full grid...")
        sub_hist = ds_all.hist.sel(time=slice("1961-01-01", "1990-12-31"))
        tx90_da = xclim.core.calendar.percentile_doy(
            sub_hist["tasmax"].load(), window=5, per=90.0
        ).squeeze("percentiles", drop=True)
        doys = tx90_da["dayofyear"].values.astype(np.int32)
        tx90p = tx90_da.transpose("dayofyear", "lat", "lon").values.astype(np.float64)
        del tx90_da
        gc.collect()

        tn10_da = xclim.core.calendar.percentile_doy(
            sub_hist["tasmin"].load(), window=5, per=10.0
        ).squeeze("percentiles", drop=True)
        tn10p = tn10_da.transpose("dayofyear", "lat", "lon").values.astype(np.float64)
        del tn10_da
        gc.collect()

        pr_mm = sub_hist["pr"].load() * KG_M2_S_TO_MM_DAY
        pr_mm.attrs["units"] = "mm/day"
        pr95_da = xclim.core.calendar.percentile_doy(
            pr_mm, window=5, per=95.0
        ).squeeze("percentiles", drop=True)
        pr95p_mm = pr95_da.transpose("dayofyear", "lat", "lon").values.astype(np.float64)
        del pr_mm, pr95_da
        gc.collect()

        thresholds = {"dayofyear": doys, "tx90p": tx90p, "tn10p": tn10p, "pr95p_mm": pr95p_mm}
        np.savez(thresh_path, **thresholds)
    else:
        thresholds = dict(np.load(thresh_path))
    print(f"Thresholds ready: {thresh_path}")

    # 2. Forcings (hist + ssp126, ssp370, ssp585, ssp245)
    forc_path = cache_dir / "forcings_full.npz"
    if not forc_path.exists():
        print("Saving forcing variables...")
        forc_dict: dict[str, np.ndarray] = {
            "lat": ds_all.test_ssp245_forcings["lat"].values.astype(np.float64),
            "lon": ds_all.test_ssp245_forcings["lon"].values.astype(np.float64),
        }
        scen_map = {
            "hist": ds_all.hist,
            "ssp126": ds_all.train_ssps["ssp126"],
            "ssp370": ds_all.train_ssps["ssp370"],
            "ssp585": ds_all.train_ssps["ssp585"],
            "ssp245": ds_all.test_ssp245_forcings,
        }
        for sc, ds_sc in scen_map.items():
            forc_dict[f"{sc}_years"] = np.array([t.year for t in ds_sc["time_year"].values], dtype=np.int32)
            forc_dict[f"{sc}_month_years"] = np.array([t.year for t in ds_sc["time_month"].values], dtype=np.int32)
            forc_dict[f"{sc}_month_months"] = np.array([t.month for t in ds_sc["time_month"].values], dtype=np.int32)
            for v in ALL_FORCING_VARS:
                forc_dict[f"{sc}_{v}"] = ds_sc[v].load().values.astype(np.float32)
        np.savez(forc_path, **forc_dict)
    print(f"Forcings ready: {forc_path}")

    # 3. Per-variable float32 memmap caches, monthly stats, and chunked GT ETCCDI indices
    meta_info: dict[str, dict] = {"target_vars": list(TARGET_VARS), "indices": list(OFFICIAL_15)}
    daily_scen = {
        "hist": ds_all.hist,
        "ssp126": ds_all.train_ssps["ssp126"],
        "ssp370": ds_all.train_ssps["ssp370"],
        "ssp585": ds_all.train_ssps["ssp585"],
    }
    for sc, ds_sc in daily_scen.items():
        shape = _save_per_var_memmaps(ds_sc, cache_dir, sc)
        times = ds_sc["time"].values
        tmeta = build_time_metadata(times, thresholds["dayofyear"])
        np.savez(cache_dir / f"time_meta_{sc}.npz", **tmeta)

        _compute_monthly_stats(cache_dir, sc, times, shape)

        gt_path = cache_dir / f"gt_indices_{sc}.npz"
        if not gt_path.exists():
            print(f"Computing GT indices (chunked 20-yr blocks) for {sc}...")
            daily_mm = {
                v: np.load(cache_dir / f"daily_{sc}_{v}.npy", mmap_mode="r")
                for v in ("tas", "tasmax", "tasmin", "pr")
            }
            gt_idx = compute_indices_fast_chunked(daily_mm, times, thresholds, years_per_chunk=20)
            np.savez(gt_path, **gt_idx)
            del daily_mm

        meta_info[sc] = {"shape": list(shape), "n_years": int(len(tmeta["unique_years"]))}

    tmeta_245 = build_time_metadata(ds_all.test_ssp245_forcings["time"].values, thresholds["dayofyear"])
    np.savez(cache_dir / "time_meta_ssp245.npz", **tmeta_245)
    meta_info["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    (cache_dir / "cache_manifest.json").write_text(json.dumps(meta_info, indent=2))
    print(f"CACHE BUILD COMPLETE in {meta_info['elapsed_sec']}s")


if __name__ == "__main__":
    main()
