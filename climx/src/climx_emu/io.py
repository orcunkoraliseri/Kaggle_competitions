"""Fast, leak-free ClimX data loading, forcing feature engineering, and physical invariants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Sequence

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import xarray as xr

TARGET_VARS: tuple[str, ...] = ("huss", "pr", "psl", "sfcWind", "tas", "tasmax", "tasmin")
GHG_VARS: tuple[str, ...] = ("CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC")
AEROSOL_VARS: tuple[str, ...] = ("BC_AX", "BC_N", "SO2", "SO4_PR", "OM_NI")
ALL_FORCING_VARS: tuple[str, ...] = GHG_VARS + AEROSOL_VARS

KG_M2_S_TO_MM_DAY: float = 86400.0
KELVIN_ZERO_C: float = 273.15


@dataclass(frozen=True)
class ClimXSplitData:
    """Loaded NetCDF datasets avoiding open_mfdataset time x time_month broadcasting."""

    hist: xr.Dataset
    train_ssps: dict[str, xr.Dataset]
    test_ssp245_forcings: xr.Dataset
    forcings_all: xr.Dataset | None


def _file_prefix(variant: str) -> str:
    if variant == "lite":
        return "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16"
    if variant == "full":
        return "NorESM2-MM_r1i1p1f1_with_forcing"
    raise ValueError(f"Unknown variant {variant!r}; expected 'lite' or 'full'.")


def _assert_grid_order(ds: xr.Dataset) -> None:
    lats = ds["lat"].values
    lons = ds["lon"].values
    if not (np.all(np.diff(lats) > 0) and lats[0] >= -90.0 and lats[-1] <= 90.0):
        raise ValueError(f"Expected strictly ascending lat in [-90, 90], got {lats[:3]}..{lats[-3:]}")
    if not (np.all(np.diff(lons) > 0) and lons[0] >= 0.0 and lons[-1] < 360.0):
        raise ValueError(f"Expected strictly ascending lon in [0, 360), got {lons[:3]}..{lons[-3:]}")


def load_climx_datasets(
    data_root: str | Path,
    variant: str = "lite",
    *,
    load_targets: bool = True,
    load_forcings: bool = True,
) -> ClimXSplitData:
    """
    Open ClimX NetCDF files cleanly without xarray open_mfdataset broadcasting bugs.

    `data_root` is the folder containing `lite/` and/or `full/`.
    """
    root = Path(data_root)
    d = root / variant
    if not d.exists():
        raise FileNotFoundError(f"Missing ClimX directory: {d}")

    prefix = _file_prefix(variant)
    h1_p = d / f"{prefix}_hist_train_1850_1931.nc"
    h2_p = d / f"{prefix}_hist_train_1932_2014.nc"
    t245_p = d / f"{prefix}_test_forcings_ssp245.nc"
    fall_p = d / f"{prefix}_forcings_all.nc"

    chunks = None if load_targets else {"time": 365}

    with xr.open_dataset(h1_p, engine="netcdf4", chunks=chunks) as h1, xr.open_dataset(
        h2_p, engine="netcdf4", chunks=chunks
    ) as h2:
        _assert_grid_order(h1)
        _assert_grid_order(h2)
        ds_h1_t = h1[list(TARGET_VARS)]
        ds_h2_t = h2[list(TARGET_VARS)]
        if "forcing_scenario" in ds_h1_t.dims:
            ds_h1_t = ds_h1_t.isel(forcing_scenario=0, drop=True)
        if "forcing_scenario" in ds_h2_t.dims:
            ds_h2_t = ds_h2_t.isel(forcing_scenario=0, drop=True)
        hist_targets = xr.concat([ds_h1_t, ds_h2_t], dim="time")
        if load_targets:
            hist_targets = hist_targets.load()

        # Attach historical forcings cleanly using time_year and time_month from h2 (full 1850-2014)
        hist_forcing_vars = [v for v in ALL_FORCING_VARS if v in h2]
        hist_forcings = h2[hist_forcing_vars]
        if "forcing_scenario" in hist_forcings.dims:
            hist_forcings = hist_forcings.isel(forcing_scenario=0, drop=True)
        if load_targets:
            hist_forcings = hist_forcings.load()
        ds_hist = xr.merge([hist_targets, hist_forcings], compat="no_conflicts")

    train_ssps: dict[str, xr.Dataset] = {}
    for sc in ("ssp126", "ssp370", "ssp585"):
        p = d / f"{prefix}_train_{sc}.nc"
        ds_sc = xr.open_dataset(p, engine="netcdf4", chunks=chunks)
        _assert_grid_order(ds_sc)
        if "forcing_scenario" in ds_sc.dims:
            ds_sc = ds_sc.isel(forcing_scenario=0, drop=True)
        if load_targets:
            ds_sc = ds_sc.load()
        train_ssps[sc] = ds_sc

    ds_test = xr.open_dataset(t245_p, engine="netcdf4")
    _assert_grid_order(ds_test)
    if "forcing_scenario" in ds_test.dims:
        ds_test = ds_test.isel(forcing_scenario=0, drop=True)
    if load_forcings:
        ds_test = ds_test.load()

    ds_fall = None
    if load_forcings and fall_p.exists():
        ds_fall = xr.open_dataset(fall_p, engine="netcdf4").load()

    return ClimXSplitData(
        hist=ds_hist,
        train_ssps=train_ssps,
        test_ssp245_forcings=ds_test,
        forcings_all=ds_fall,
    )


def compute_radiative_forcing_series(
    co2: np.ndarray,
    ch4: np.ndarray,
    n2o: np.ndarray,
    cfc11eq: np.ndarray,
    cf2cl2: np.ndarray,
    *,
    co2_ref: float = 0.00028431694954633713,
    ch4_ref: float = 8.082489557637018e-07,
    n2o_ref: float = 2.7302115768179647e-07,
) -> dict[str, np.ndarray]:
    """
    Compute standard IPCC AR5/AR6 analytical GHG radiative forcing proxies (W/m^2)
    plus two-box thermal inertia filtered responses (tau_fast=4 yr, tau_slow=60 yr).
    Inputs are native ClimX mole fractions (e.g. CO2 ~4e-4, CH4 ~1.8e-6, N2O ~3.3e-7).
    """
    co2 = np.asarray(co2, dtype=np.float64)
    ch4_ppb = np.asarray(ch4, dtype=np.float64) * 1e9
    n2o_ppb = np.asarray(n2o, dtype=np.float64) * 1e9
    ch4_ref_ppb = ch4_ref * 1e9
    n2o_ref_ppb = n2o_ref * 1e9
    cfc11_ppt = np.asarray(cfc11eq, dtype=np.float64) * 1e12
    cf2cl2_ppt = np.asarray(cf2cl2, dtype=np.float64) * 1e12

    f_co2 = 5.35 * np.log(np.maximum(co2, 1e-9) / co2_ref)
    f_ch4 = 0.036 * (np.sqrt(np.maximum(ch4_ppb, 0.0)) - np.sqrt(ch4_ref_ppb))
    f_n2o = 0.12 * (np.sqrt(np.maximum(n2o_ppb, 0.0)) - np.sqrt(n2o_ref_ppb))
    f_halo = 0.00026 * (cfc11_ppt - cfc11_ppt[0]) + 0.00032 * (cf2cl2_ppt - cf2cl2_ppt[0])
    f_total = f_co2 + f_ch4 + f_n2o + f_halo

    def _exp_filter(x: np.ndarray, tau: float) -> np.ndarray:
        alpha = 1.0 - np.exp(-1.0 / tau)
        out = np.empty_like(x, dtype=np.float64)
        state = float(x[0])
        for i in range(len(x)):
            state = (1.0 - alpha) * state + alpha * float(x[i])
            out[i] = state
        return out

    f_fast = _exp_filter(f_total, 4.0)
    f_slow = _exp_filter(f_total, 60.0)
    df_dt = np.gradient(f_total)
    return {
        "f_co2": f_co2,
        "f_ch4": f_ch4,
        "f_n2o": f_n2o,
        "f_halo": f_halo,
        "f_total": f_total,
        "f_fast_4yr": f_fast,
        "f_slow_60yr": f_slow,
        "df_dt": df_dt,
    }


def extract_annual_forcing_table(
    ds_scenario: xr.Dataset,
    ds_hist: xr.Dataset | None = None,
) -> dict[str, np.ndarray]:
    """
    Extract annual GHG + global/hemispheric/local aerosol forcing arrays for a scenario.
    If `ds_hist` is supplied and `ds_scenario` starts at 2015, prepends historical
    years (1850-2014) before computing thermal inertia filters, then slices back to `ds_scenario`.
    """
    lats = ds_scenario["lat"].values.astype(np.float64)
    cosw = np.cos(np.deg2rad(lats))
    cosw_norm = cosw / cosw.sum()

    def _extract_raw(ds: xr.Dataset) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        years = np.array([t.year for t in ds["time_year"].values], dtype=np.int32)
        out: dict[str, np.ndarray] = {}
        for v in GHG_VARS:
            out[v] = ds[v].values.astype(np.float64).ravel()

        # Monthly spatial aerosols -> annual (year, lat, lon) and global/NH/SH means
        m_years = np.array([t.year for t in ds["time_month"].values], dtype=np.int32)
        nh_mask = lats >= 0.0
        sh_mask = lats < 0.0
        w_nh = cosw * nh_mask
        w_nh = w_nh / np.maximum(w_nh.sum(), 1e-12)
        w_sh = cosw * sh_mask
        w_sh = w_sh / np.maximum(w_sh.sum(), 1e-12)

        for v in AEROSOL_VARS:
            arr_m = ds[v].values.astype(np.float64)  # (n_month, nlat, nlon)
            # Signed log10(1 + x / 1e10) stabilizes wide dynamic range of emissions
            arr_y = np.empty((len(years), arr_m.shape[1], arr_m.shape[2]), dtype=np.float64)
            for idx, yr in enumerate(years):
                arr_y[idx] = arr_m[m_years == yr].mean(axis=0)
            out[f"{v}_spatial"] = arr_y
            zonal = arr_y.mean(axis=2)
            out[f"{v}_gm"] = np.average(zonal, axis=1, weights=cosw_norm)
            out[f"{v}_nh"] = np.average(zonal, axis=1, weights=w_nh)
            out[f"{v}_sh"] = np.average(zonal, axis=1, weights=w_sh)
        return years, out

    sc_years, sc_raw = _extract_raw(ds_scenario)
    if int(sc_years[0]) >= 2015 and ds_hist is None:
        raise ValueError(
            f"Scenario starting at {int(sc_years[0])} requires ds_hist to preserve 1850-2014 thermal inertia."
        )
    if ds_hist is not None and int(sc_years[0]) == 2015:
        h_years, h_raw = _extract_raw(ds_hist)
        n_hist = len(h_years)
        co2_all = np.concatenate([h_raw["CO2_LBC"], sc_raw["CO2_LBC"]])
        ch4_all = np.concatenate([h_raw["CH4_LBC"], sc_raw["CH4_LBC"]])
        n2o_all = np.concatenate([h_raw["N2O_LBC"], sc_raw["N2O_LBC"]])
        c11_all = np.concatenate([h_raw["CFC11eq_LBC"], sc_raw["CFC11eq_LBC"]])
        c12_all = np.concatenate([h_raw["CF2CL2_LBC"], sc_raw["CF2CL2_LBC"]])
        rf_all = compute_radiative_forcing_series(
            co2_all, ch4_all, n2o_all, c11_all, c12_all,
            co2_ref=float(co2_all[0]),
            ch4_ref=float(ch4_all[0]),
            n2o_ref=float(n2o_all[0]),
        )
        rf = {k: v[n_hist:] for k, v in rf_all.items()}
    else:
        rf = compute_radiative_forcing_series(
            sc_raw["CO2_LBC"],
            sc_raw["CH4_LBC"],
            sc_raw["N2O_LBC"],
            sc_raw["CFC11eq_LBC"],
            sc_raw["CF2CL2_LBC"],
        )

    result: dict[str, np.ndarray] = {"years": sc_years}
    result.update(sc_raw)
    result.update(rf)
    return result


def enforce_physical_invariants(daily: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Enforce physical bounds on the 7 daily climate fields in-place/copy:
      - pr >= 0, huss >= 0, sfcWind >= 0
      - tasmin <= tas <= tasmax
      - finite check across all 7 variables
    """
    out = {k: np.asarray(v, dtype=np.float32).copy() for k, v in daily.items()}
    for v in TARGET_VARS:
        if v not in out:
            raise KeyError(f"Missing required daily target variable: {v!r}")
        if not np.isfinite(out[v]).all():
            raise ValueError(f"Non-finite values detected in daily field {v!r}")

    out["pr"] = np.maximum(out["pr"], 0.0)
    out["huss"] = np.maximum(out["huss"], 0.0)
    out["sfcWind"] = np.maximum(out["sfcWind"], 0.0)
    out["psl"] = np.maximum(out["psl"], 10000.0)

    tmin = np.minimum(out["tasmin"], out["tasmax"])
    tmax = np.maximum(out["tasmin"], out["tasmax"])
    out["tasmin"] = tmin
    out["tasmax"] = tmax
    out["tas"] = np.clip(out["tas"], tmin, tmax)
    return out
