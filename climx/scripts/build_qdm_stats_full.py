"""Compute smooth 365-day hist climatology, QDM monthly stats, and full aerosol audit on Speed 192x288 cache."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np

from climx_emu.io import TARGET_VARS
from climx_emu.models.family_a_qdm import (
    compute_qdm_monthly_stats,
    compute_smooth_doy_climatology,
)


def main() -> None:
    t0 = time.perf_counter()
    root = Path("/speed-scratch/o_iseri/climx")
    cache_dir = root / "data" / "cache"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full aerosol audit from forcings_full.npz
    forc = np.load(cache_dir / "forcings_full.npz")
    audit = {}
    for sc in ("hist", "ssp126", "ssp245", "ssp370", "ssp585"):
        audit[sc] = {}
        for v in ("SO2", "BC_AX", "OM_NI"):
            arr = forc[f"{sc}_{v}"]
            audit[sc][v] = {
                "min": float(np.min(arr)),
                "p10": float(np.percentile(arr, 10)),
                "median": float(np.median(arr)),
                "p90": float(np.percentile(arr, 90)),
                "max": float(np.max(arr)),
                "frac_neg": float(np.mean(arr < 0)),
            }
    (reports_dir / "full_aerosol_audit.json").write_text(json.dumps(audit, indent=2))
    print("Wrote full_aerosol_audit.json")

    # 2. Smooth 365-day historical DOY climatology (1950-2014)
    doy_clim_path = cache_dir / "doy_clim_hist.npz"
    tmeta_hist = np.load(cache_dir / "time_meta_hist.npz")
    hist_years_u = tmeta_hist["unique_years"]
    ys_h = tmeta_hist["year_starts"]
    ye_h = tmeta_hist["year_ends"]
    T_hist = int(ye_h[-1])
    years_hist = np.empty(T_hist, dtype=np.int32)
    doys_hist = np.empty(T_hist, dtype=np.int32)
    for yi, yr in enumerate(hist_years_u):
        s, e = int(ys_h[yi]), int(ye_h[yi])
        years_hist[s:e] = int(yr)
        doys_hist[s:e] = tmeta_hist["doy_idx"][s:e] + 1

    if not doy_clim_path.exists():
        print("Computing smooth 365-day DOY climatology on 192x288 hist (1950-2014)...")
        daily_hist_mm = {
            v: np.load(cache_dir / f"daily_hist_{v}.npy", mmap_mode="r")
            for v in TARGET_VARS
        }
        doy_clim = compute_smooth_doy_climatology(
            daily_hist_mm, years_hist, doys_hist, base_min_year=1950, smooth_window=15
        )
        np.savez(doy_clim_path, **doy_clim)
        del daily_hist_mm
    else:
        doy_clim = dict(np.load(doy_clim_path))
    print(f"DOY climatology ready: {doy_clim_path}")

    # 3. Compute DOY-deseasonalized QDM monthly stats per scenario
    # Reconstruct months_d cleanly from time_meta noleap lengths
    mdays = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32)
    doy_to_month = np.empty(366, dtype=np.int32)
    cur = 1
    for m_i, ml in enumerate(mdays, start=1):
        doy_to_month[cur : cur + ml] = m_i
        cur += ml

    for sc in ("hist", "ssp126", "ssp370", "ssp585"):
        out_p = cache_dir / f"qdm_stats_{sc}.npz"
        if out_p.exists():
            print(f"Skipping existing {out_p.name}")
            continue
        print(f"Computing QDM monthly stats for {sc} (192x288)...")
        tm = np.load(cache_dir / f"time_meta_{sc}.npz")
        uy = tm["unique_years"]
        ys = tm["year_starts"]
        ye = tm["year_ends"]
        T_sc = int(ye[-1])
        years_d = np.empty(T_sc, dtype=np.int32)
        for yi, yr in enumerate(uy):
            years_d[int(ys[yi]) : int(ye[yi])] = int(yr)
        doys_d = tm["doy_idx"].astype(np.int32) + 1
        months_d = doy_to_month[doys_d]

        daily_mm = {
            v: np.load(cache_dir / f"daily_{sc}_{v}.npy", mmap_mode="r")
            for v in TARGET_VARS
        }
        stats = compute_qdm_monthly_stats(daily_mm, years_d, months_d, doys_d, uy, doy_clim)
        np.savez(out_p, **stats)
        del daily_mm
        print(f"  wrote {out_p.name}")

    print(f"QDM STATS BUILD COMPLETE in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
