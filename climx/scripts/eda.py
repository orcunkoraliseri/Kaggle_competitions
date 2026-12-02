"""Reproducible Phase 0 EDA on ClimX lite dataset and official xclim ETCCDI indices."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "ClimX"
sys.path.insert(0, str(VENDOR))

from src.utils.hugging_face_utils import open_climx_virtual_datasets  # noqa: E402
from src import indices_xclim as I  # noqa: E402
from src.utils.indices_utils import format_indices  # noqa: E402


TARGET_VARS = ["huss", "pr", "psl", "sfcWind", "tas", "tasmax", "tasmin"]
GHG_VARS = ["CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AEROSOL_VARS = ["BC_AX", "BC_N", "SO2", "SO4_PR", "OM_NI"]
OFFICIAL_15 = [
    "TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI",
    "GSL", "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII",
]


def _inspect_nc(path: Path) -> dict:
    with xr.open_dataset(path, engine="netcdf4") as ds:
        times = ds["time"].values if "time" in ds.coords else []
        info = {
            "dims": {k: int(v) for k, v in ds.sizes.items()},
            "time_start": str(times[0]) if len(times) else None,
            "time_end": str(times[-1]) if len(times) else None,
            "calendar": ds["time"].encoding.get("calendar") or type(times[0]).__name__ if len(times) else None,
            "lat_min": float(ds["lat"].min()) if "lat" in ds.coords else None,
            "lat_max": float(ds["lat"].max()) if "lat" in ds.coords else None,
            "lon_min": float(ds["lon"].min()) if "lon" in ds.coords else None,
            "lon_max": float(ds["lon"].max()) if "lon" in ds.coords else None,
            "lat_vals": [float(x) for x in ds["lat"].values] if "lat" in ds.coords else None,
            "lon_vals": [float(x) for x in ds["lon"].values] if "lon" in ds.coords else None,
        }
        # Find any missing day in noleap calendar
        if len(times) > 1 and hasattr(times[0], "year"):
            years = np.array([t.year for t in times])
            months = np.array([t.month for t in times])
            days = np.array([t.day for t in times])
            first_y, last_y = int(years[0]), int(years[-1])
            expected_noleap = (last_y - first_y + 1) * 365
            missing_dates = []
            if len(times) != expected_noleap:
                present = set(zip(years.tolist(), months.tolist(), days.tolist()))
                mdays = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
                for y in range(first_y, last_y + 1):
                    for m in range(1, 13):
                        for d in range(1, mdays[m - 1] + 1):
                            if (y, m, d) not in present:
                                missing_dates.append(f"{y:04d}-{m:02d}-{d:02d}")
            info["missing_noleap_dates"] = missing_dates[:20]
            info["missing_noleap_count"] = len(missing_dates)
        return info


def main() -> None:
    data_root = ROOT / "data" / "raw"
    lite_dir = data_root / "lite"
    out_json = ROOT / "reports" / "eda_summary.json"
    out_txt = ROOT / "reports" / "eda_summary.txt"

    file_audit = {}
    for p in sorted(lite_dir.glob("*.nc")):
        file_audit[p.name] = _inspect_nc(p)

    ds_hist_1 = xr.open_dataset(
        lite_dir / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_hist_train_1850_1931.nc",
        engine="netcdf4",
    ).load()
    ds_hist_2 = xr.open_dataset(
        lite_dir / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_hist_train_1932_2014.nc",
        engine="netcdf4",
    ).load()
    # Concatenate daily target vars cleanly along time (avoiding time x time_month broadcast!)
    ds_hist = xr.concat([ds_hist_1[TARGET_VARS], ds_hist_2[TARGET_VARS]], dim="time")

    ssp_files = {
        "ssp126": "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_ssp126.nc",
        "ssp370": "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_ssp370.nc",
        "ssp585": "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_ssp585.nc",
    }
    ds_train_by_sc = {}
    for sc, fn in ssp_files.items():
        ds_sc = xr.open_dataset(lite_dir / fn, engine="netcdf4").load()
        if "forcing_scenario" in ds_sc.dims:
            ds_sc = ds_sc.isel(forcing_scenario=0, drop=True)
        ds_train_by_sc[sc] = ds_sc[TARGET_VARS]
    ds_train = xr.concat(list(ds_train_by_sc.values()), dim="forcing_scenario").assign_coords(
        forcing_scenario=list(ds_train_by_sc.keys())
    )
    ds_test = xr.open_dataset(
        lite_dir / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_test_forcings_ssp245.nc",
        engine="netcdf4",
    ).load()

    # Check target variables stats & physical invariants
    target_stats = {}
    for split_name, ds in [("hist", ds_hist), ("train_ssps", ds_train)]:
        sdict = {}
        for v in TARGET_VARS:
            arr = ds[v].values
            sdict[v] = {
                "min": float(np.nanmin(arr)),
                "p01": float(np.nanpercentile(arr, 1)),
                "mean": float(np.nanmean(arr)),
                "p99": float(np.nanpercentile(arr, 99)),
                "max": float(np.nanmax(arr)),
                "nan_count": int(np.isnan(arr).sum()),
                "units": str(ds[v].attrs.get("units", "")),
            }
        tas = ds["tas"].values
        tasmax = ds["tasmax"].values
        tasmin = ds["tasmin"].values
        pr = ds["pr"].values
        sdict["_invariants"] = {
            "tas_lt_tasmin_frac": float(np.mean(tas < tasmin - 1e-5)),
            "tas_gt_tasmax_frac": float(np.mean(tas > tasmax + 1e-5)),
            "tasmax_lt_tasmin_frac": float(np.mean(tasmax < tasmin - 1e-5)),
            "pr_lt_0_count": int(np.sum(pr < 0)),
            "pr_eq_0_frac": float(np.mean(pr == 0)),
        }
        target_stats[split_name] = sdict

    # Forcing trajectories across SSPs (2015, 2050, 2100)
    ds_fall = xr.open_dataset(
        lite_dir / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_forcings_all.nc"
    ).compute()
    scenarios = [str(s) for s in ds_fall["forcing_scenario"].values]
    years_proj = np.array([t.year for t in ds_fall["time_year"].values])
    forcing_traj = {"scenarios": scenarios, "ghg": {}, "aerosol_global_mean": {}}
    for v in GHG_VARS:
        forcing_traj["ghg"][v] = {}
        for i, sc in enumerate(scenarios):
            vals = ds_fall[v].isel(forcing_scenario=i).values
            forcing_traj["ghg"][v][sc] = {
                "2015": float(vals[years_proj == 2015][0]),
                "2050": float(vals[years_proj == 2050][0]),
                "2100": float(vals[years_proj == 2100][0]),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

    lats = ds_fall["lat"].values
    cosw = np.cos(np.deg2rad(lats))
    cosw = cosw / cosw.sum()
    months_proj = np.array([t.year for t in ds_fall["time_month"].values])
    for v in AEROSOL_VARS:
        forcing_traj["aerosol_global_mean"][v] = {}
        for i, sc in enumerate(scenarios):
            arr = ds_fall[v].isel(forcing_scenario=i).values  # (time_month, lat, lon)
            gm = np.average(arr.mean(axis=2), axis=1, weights=cosw)
            forcing_traj["aerosol_global_mean"][v][sc] = {
                "2015": float(gm[months_proj == 2015].mean()),
                "2050": float(gm[months_proj == 2050].mean()),
                "2100": float(gm[months_proj == 2100].mean()),
            }

    # Compute official 15 indices per scenario on lite grid
    ds_hist_clean = ds_hist.isel(forcing_scenario=0, drop=True) if "forcing_scenario" in ds_hist.dims else ds_hist
    idx_by_scen = {}
    for sc, ds_sc in ds_train_by_sc.items():
        raw_idx = {}
        for name in OFFICIAL_15:
            fn = I.SELECTED_INDICES[name]
            if name in ("WSDI", "CSDI", "R95p"):
                raw_idx[name] = fn(ds_sc, historical_data_path=ds_hist_clean)
            else:
                raw_idx[name] = fn(ds_sc)
        fmt_idx = format_indices(raw_idx, model_type=f"eda_{sc}", DATA_VERSION="lite", save_indices=False)
        idx_by_scen[sc] = fmt_idx

    # Signal-to-noise across scenarios: forced signal variance vs interannual residual variance
    snr_stats = {}
    for name in OFFICIAL_15:
        arrs = np.stack([idx_by_scen[sc][name].values.astype(np.float64) for sc in idx_by_scen], axis=0)  # (3, 86, 12, 18)
        # Check cross-scenario mean vs per-scenario trend (10-yr rolling smooth as proxy for forced signal)
        mean_across_sc = np.nanmean(arrs, axis=0)  # (86, 12, 18)
        # Year-to-year first-diff variance / 2 estimates internal noise variance
        diff = np.diff(arrs, axis=1)
        noise_var = 0.5 * np.nanvar(diff, axis=1).mean(axis=0)  # (12, 18)
        total_var = np.nanvar(arrs, axis=1).mean(axis=0)  # (12, 18)
        # Oracle forced ceiling R^2 ≈ 1 - noise_var / total_var (clipped at 0)
        valid = total_var > 1e-6
        r2_ceil = np.where(valid, np.clip(1.0 - noise_var / np.maximum(total_var, 1e-12), -1.0, 1.0), np.nan)
        nnse_ceil = r2_ceil / (2.0 - r2_ceil)
        # Also compute 10-year smooth cross-SSP spread vs SSP mean
        snr_stats[name] = {
            "mean": float(np.nanmean(arrs)),
            "std_spatial_temporal": float(np.nanstd(arrs)),
            "median_cell_total_var": float(np.nanmedian(total_var[valid])) if np.any(valid) else 0.0,
            "median_cell_noise_var": float(np.nanmedian(noise_var[valid])) if np.any(valid) else 0.0,
            "approx_forced_r2_ceiling_mean": float(np.nanmean(r2_ceil)),
            "approx_forced_nnse_ceiling_mean": float(np.nanmean(nnse_ceil)),
            "mean_ssp126_2081_2100": float(np.nanmean(idx_by_scen["ssp126"][name].values[-20:])),
            "mean_ssp370_2081_2100": float(np.nanmean(idx_by_scen["ssp370"][name].values[-20:])),
            "mean_ssp585_2081_2100": float(np.nanmean(idx_by_scen["ssp585"][name].values[-20:])),
        }

    summary = {
        "file_audit": file_audit,
        "target_stats": target_stats,
        "forcing_trajectories": forcing_traj,
        "index_snr_lite": snr_stats,
        "test_forcings_vars": sorted(list(ds_test.data_vars)),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "=== CLIMX LITE EDA SUMMARY ===",
        f"Test forcing vars: {summary['test_forcings_vars']}",
        "",
        "--- Missing noleap dates ---",
    ]
    for fn, fa in file_audit.items():
        lines.append(f"  {fn}: dims={fa['dims']}, span={fa['time_start']}..{fa['time_end']}, missing={fa.get('missing_noleap_dates')}")
    lines.append("")
    lines.append("--- GHG 2015 -> 2100 ---")
    for v, scd in forcing_traj["ghg"].items():
        row = ", ".join(f"{sc}: {d['2015']:.2f}->{d['2100']:.2f}" for sc, d in scd.items())
        lines.append(f"  {v}: {row}")
    lines.append("")
    lines.append("--- Index Lite SNR & 2081-2100 Mean ---")
    for name, st in snr_stats.items():
        lines.append(
            f"  {name:6s}: mean={st['mean']:8.2f}, approx_ceil_nNSE={st['approx_forced_nnse_ceiling_mean']:+.3f}, "
            f"late21C(126/370/585)={st['mean_ssp126_2081_2100']:.2f}/{st['mean_ssp370_2081_2100']:.2f}/{st['mean_ssp585_2081_2100']:.2f}"
        )
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
