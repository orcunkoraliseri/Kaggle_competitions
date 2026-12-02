"""Shared Speed full-grid (192x288) cache loader for Family A, Family B, and Family C."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from climx_emu.io import TARGET_VARS, compute_radiative_forcing_series

_NPY_HEADER_CACHE: dict[str, tuple[tuple[int, ...], np.dtype, int, int, int]] = {}


def read_npy_time_slice(path: Path | str, t0: int, t1: int) -> np.ndarray:
    """
    Read rows [t0, t1) from an uncompressed C-order .npy file using seek + fromfile
    (zero Linux mmap page-cache pinning into Slurm cgroup MaxRSS).
    """
    key = str(path)
    meta = _NPY_HEADER_CACHE.get(key)
    with open(key, "rb") as f:
        if meta is None:
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                shape, fortran, dtype = np.lib.format._read_array_header(f, version)
            if fortran:
                raise ValueError(f"Fortran-order .npy not supported for slice seek: {key}")
            data_offset = int(f.tell())
            row_elems = int(np.prod(shape[1:]))
            row_bytes = row_elems * int(np.dtype(dtype).itemsize)
            meta = (tuple(shape), np.dtype(dtype), data_offset, row_elems, row_bytes)
            _NPY_HEADER_CACHE[key] = meta
        shape, dtype, data_offset, row_elems, row_bytes = meta
        n_rows = int(t1) - int(t0)
        f.seek(data_offset + int(t0) * row_bytes)
        arr = np.fromfile(f, dtype=dtype, count=n_rows * row_elems)
    return np.asarray(arr.reshape((n_rows, *shape[1:])), dtype=np.float32)


def build_noleap_doy_and_month(tmeta: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct (years_d, months_d, doys_d) from time_meta_{sc}.npz."""
    uy = tmeta["unique_years"]
    ys = tmeta["year_starts"]
    ye = tmeta["year_ends"]
    T_sc = int(ye[-1])
    years_d = np.empty(T_sc, dtype=np.int32)
    for yi, yr in enumerate(uy):
        years_d[int(ys[yi]) : int(ye[yi])] = int(yr)
    doys_d = tmeta["doy_idx"].astype(np.int32) + 1

    mdays = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32)
    doy_to_month = np.empty(366, dtype=np.int32)
    cur = 1
    for m_i, ml in enumerate(mdays, start=1):
        doy_to_month[cur : cur + ml] = m_i
        cur += ml
    months_d = doy_to_month[doys_d]
    return years_d, months_d, doys_d


def load_full_cache(
    cache_dir: Path,
    load_qdm_stats: bool = True,
    daily_sources_as_paths: bool = False,
) -> dict:
    """Load thresholds, doy_clim, forcings (with 1850-2014 inertia), qdm_stats, gt_indices, and daily sources."""
    thresholds = dict(np.load(cache_dir / "thresholds_1961_1990.npz"))
    doy_clim = dict(np.load(cache_dir / "doy_clim_hist.npz"))
    forc = np.load(cache_dir / "forcings_full.npz")
    lats = forc["lat"].astype(np.float64)
    lons = forc["lon"].astype(np.float64)

    # Prepend hist GHGs to every SSP before computing 2-box thermal inertia
    h_ghg = {
        v: forc[f"hist_{v}"].astype(np.float64).ravel()
        for v in ("CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC", "CF2CL2_LBC")
    }
    n_hist = len(forc["hist_years"])
    rf_hist = compute_radiative_forcing_series(
        h_ghg["CO2_LBC"], h_ghg["CH4_LBC"], h_ghg["N2O_LBC"], h_ghg["CFC11eq_LBC"], h_ghg["CF2CL2_LBC"],
        co2_ref=float(h_ghg["CO2_LBC"][0]),
        ch4_ref=float(h_ghg["CH4_LBC"][0]),
        n2o_ref=float(h_ghg["N2O_LBC"][0]),
    )

    bundles: dict[str, dict] = {}
    time_metas: dict[str, dict] = {}
    gt_indices: dict[str, dict] = {}
    daily_sources: dict[str, dict[str, np.ndarray]] = {}

    for sc in ("hist", "ssp126", "ssp370", "ssp585", "ssp245"):
        tmeta = dict(np.load(cache_dir / f"time_meta_{sc}.npz"))
        time_metas[sc] = tmeta
        years_d, months_d, doys_d = build_noleap_doy_and_month(tmeta)
        rf_years = forc[f"{sc}_years"].astype(np.int32)

        if sc == "hist":
            rf = rf_hist
        else:
            sc_ghg = {v: forc[f"{sc}_{v}"].astype(np.float64).ravel() for v in h_ghg}
            rf_all = compute_radiative_forcing_series(
                np.concatenate([h_ghg["CO2_LBC"], sc_ghg["CO2_LBC"]]),
                np.concatenate([h_ghg["CH4_LBC"], sc_ghg["CH4_LBC"]]),
                np.concatenate([h_ghg["N2O_LBC"], sc_ghg["N2O_LBC"]]),
                np.concatenate([h_ghg["CFC11eq_LBC"], sc_ghg["CFC11eq_LBC"]]),
                np.concatenate([h_ghg["CF2CL2_LBC"], sc_ghg["CF2CL2_LBC"]]),
                co2_ref=float(h_ghg["CO2_LBC"][0]),
                ch4_ref=float(h_ghg["CH4_LBC"][0]),
                n2o_ref=float(h_ghg["N2O_LBC"][0]),
            )
            rf = {k: v[n_hist:] for k, v in rf_all.items()}

        b = {
            "name": sc,
            "years": years_d,
            "months": months_d,
            "doys": doys_d,
            "rf": rf,
            "rf_years": rf_years,
        }
        if sc != "ssp245":
            if load_qdm_stats:
                b["qdm_stats"] = dict(np.load(cache_dir / f"qdm_stats_{sc}.npz"))
            gt_indices[sc] = dict(np.load(cache_dir / f"gt_indices_{sc}.npz"))
            if daily_sources_as_paths:
                daily_sources[sc] = {
                    v: cache_dir / f"daily_{sc}_{v}.npy"
                    for v in TARGET_VARS
                }
            else:
                daily_sources[sc] = {
                    v: np.load(cache_dir / f"daily_{sc}_{v}.npy", mmap_mode="r")
                    for v in TARGET_VARS
                }
        bundles[sc] = b

    return {
        "lats": lats,
        "lons": lons,
        "thresholds": thresholds,
        "doy_clim": doy_clim,
        "bundles": bundles,
        "time_metas": time_metas,
        "gt_indices": gt_indices,
        "daily_sources": daily_sources,
    }
