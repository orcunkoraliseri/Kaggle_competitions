"""Official xclim wrapper + Numba-accelerated exact-parity ETCCDI index computation."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Mapping

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numba as nb
import numpy as np
import xarray as xr
import xclim

from climx_emu.io import KG_M2_S_TO_MM_DAY

OFFICIAL_15: tuple[str, ...] = (
    "TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI",
    "GSL", "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII",
)


def _vendor_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "vendor" / "ClimX"


def compute_historical_thresholds(
    ds_hist: xr.Dataset,
    base_period: tuple[str, str] = ("1961-01-01", "1990-12-31"),
) -> dict[str, np.ndarray]:
    """
    Compute exact xclim 5-day-window DOY percentile thresholds from 1961-1990:
      - tx90p: 90th percentile of tasmax (K)
      - tn10p: 10th percentile of tasmin (K)
      - pr95p_mm: 95th percentile of pr * 86400 (mm/day)
    Returns arrays indexed by (dayofyear - 1) with shape (n_doy, nlat, nlon).
    """
    if "forcing_scenario" in ds_hist.dims:
        ds_hist = ds_hist.isel(forcing_scenario=0, drop=True)

    sub = ds_hist.sel(time=slice(base_period[0], base_period[1]))
    tx90 = xclim.core.calendar.percentile_doy(sub["tasmax"], window=5, per=90.0).squeeze("percentiles", drop=True)
    tn10 = xclim.core.calendar.percentile_doy(sub["tasmin"], window=5, per=10.0).squeeze("percentiles", drop=True)
    pr_mm = sub["pr"] * KG_M2_S_TO_MM_DAY
    pr_mm.attrs["units"] = "mm/day"
    pr95 = xclim.core.calendar.percentile_doy(pr_mm, window=5, per=95.0).squeeze("percentiles", drop=True)

    return {
        "dayofyear": tx90["dayofyear"].values.astype(np.int32),
        "tx90p": tx90.transpose("dayofyear", "lat", "lon").values.astype(np.float64),
        "tn10p": tn10.transpose("dayofyear", "lat", "lon").values.astype(np.float64),
        "pr95p_mm": pr95.transpose("dayofyear", "lat", "lon").values.astype(np.float64),
    }


def compute_indices_official(
    ds_daily: xr.Dataset,
    ds_hist: xr.Dataset,
) -> dict[str, np.ndarray]:
    """Run exact vendor/ClimX/src/indices_xclim.py + format_indices."""
    vdir = str(_vendor_dir())
    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    from src import indices_xclim as I  # noqa: E402
    from src.utils.indices_utils import format_indices  # noqa: E402

    if "forcing_scenario" in ds_daily.dims:
        ds_daily = ds_daily.isel(forcing_scenario=0, drop=True)
    if "forcing_scenario" in ds_hist.dims:
        ds_hist = ds_hist.isel(forcing_scenario=0, drop=True)

    raw = {}
    for name in OFFICIAL_15:
        fn = I.SELECTED_INDICES[name]
        if name in ("WSDI", "CSDI", "R95p"):
            raw[name] = fn(ds_daily, historical_data_path=ds_hist)
        else:
            raw[name] = fn(ds_daily)

    fmt = format_indices(raw, model_type="eval", DATA_VERSION="lite", save_indices=False)
    out: dict[str, np.ndarray] = {}
    for name in OFFICIAL_15:
        da = fmt[name].transpose("time", "lat", "lon")
        out[name] = da.values.astype(np.float64)
    return out


@nb.njit(parallel=True, cache=True)
def _compute_indices_numba(
    tas: np.ndarray,
    tasmax: np.ndarray,
    tasmin: np.ndarray,
    pr_mm: np.ndarray,
    year_starts: np.ndarray,
    year_ends: np.ndarray,
    doy_idx: np.ndarray,
    july1_offset: np.ndarray,
    tx90p: np.ndarray,
    tn10p: np.ndarray,
    pr95p_mm: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    T, nlat, nlon = tas.shape
    n_years = year_starts.shape[0]
    npix = nlat * nlon

    TXx = np.empty((n_years, nlat, nlon), dtype=np.float64)
    TNn = np.empty((n_years, nlat, nlon), dtype=np.float64)
    SU = np.empty((n_years, nlat, nlon), dtype=np.float64)
    TR = np.empty((n_years, nlat, nlon), dtype=np.float64)
    FD = np.empty((n_years, nlat, nlon), dtype=np.float64)
    ID = np.empty((n_years, nlat, nlon), dtype=np.float64)
    WSDI = np.empty((n_years, nlat, nlon), dtype=np.float64)
    CSDI = np.empty((n_years, nlat, nlon), dtype=np.float64)
    GSL = np.empty((n_years, nlat, nlon), dtype=np.float64)
    Rx5day = np.empty((n_years, nlat, nlon), dtype=np.float64)
    CDD = np.empty((n_years, nlat, nlon), dtype=np.float64)
    CWD = np.empty((n_years, nlat, nlon), dtype=np.float64)
    R95p = np.empty((n_years, nlat, nlon), dtype=np.float64)
    R10mm = np.empty((n_years, nlat, nlon), dtype=np.float64)
    SDII = np.empty((n_years, nlat, nlon), dtype=np.float64)

    for p in nb.prange(npix):
        ilat = p // nlon
        ilon = p % nlon

        # Track annual Rx5day directly (max over valid months in each year == max over t>=4 in year)
        for y in range(n_years):
            s = year_starts[y]
            e = year_ends[y]
            n_days = e - s

            txx_y = -1e30
            tnn_y = 1e30
            su_y = 0
            tr_y = 0
            fd_y = 0
            id_y = 0
            r10_y = 0
            r95_y = 0.0
            sdii_sum = 0.0
            sdii_cnt = 0
            rx5_y = 0.0

            cdd_max = 0
            cdd_cur = 0
            cwd_max = 0
            cwd_cur = 0

            wsdi_sum = 0
            wsdi_run = 0
            csdi_sum = 0
            csdi_run = 0

            # GSL: window=6, mid_date=07-01
            mid_off = july1_offset[y]
            gsl_start = -1
            gsl_run_true = 0
            # First run before mid_date + window - 1 (last allowed start is mid_off - 1)
            limit_start_end = min(n_days, mid_off + 5)
            for k in range(limit_start_end):
                t = s + k
                if tas[t, ilat, ilon] >= 278.15:
                    gsl_run_true += 1
                    if gsl_run_true == 6:
                        gsl_start = k - 5
                        break
                else:
                    gsl_run_true = 0

            gsl_len = 0
            if gsl_start >= 0:
                search_from = mid_off if mid_off > gsl_start else gsl_start
                gsl_end = -1
                gsl_run_false = 0
                for k in range(search_from, n_days):
                    t = s + k
                    if tas[t, ilat, ilon] < 278.15:
                        gsl_run_false += 1
                        if gsl_run_false == 6:
                            gsl_end = k - 5
                            break
                    else:
                        gsl_run_false = 0
                if gsl_end >= 0:
                    gsl_len = gsl_end - gsl_start
                else:
                    gsl_len = n_days - gsl_start

            for k in range(n_days):
                t = s + k
                tx = tasmax[t, ilat, ilon]
                tn = tasmin[t, ilat, ilon]
                pr_v = pr_mm[t, ilat, ilon]
                d = doy_idx[t]

                tx_f32 = np.float32(tx)
                tn_f32 = np.float32(tn)
                if tx > txx_y:
                    txx_y = tx
                if tn < tnn_y:
                    tnn_y = tn
                if tx_f32 > np.float32(298.15):
                    su_y += 1
                if tn_f32 > np.float32(293.15):
                    tr_y += 1
                if tn_f32 < np.float32(273.15):
                    fd_y += 1
                if tx_f32 < np.float32(273.15):
                    id_y += 1

                if pr_v >= 10.0:
                    r10_y += 1
                if pr_v >= 1.0:
                    sdii_sum += pr_v
                    sdii_cnt += 1
                    cwd_cur += 1
                    if cwd_cur > cwd_max:
                        cwd_max = cwd_cur
                    cdd_cur = 0
                else:
                    cdd_cur += 1
                    if cdd_cur > cdd_max:
                        cdd_max = cdd_cur
                    cwd_cur = 0

                if pr_v > pr95p_mm[d, ilat, ilon]:
                    r95_y += pr_v

                if tx > tx90p[d, ilat, ilon]:
                    wsdi_run += 1
                else:
                    if wsdi_run >= 6:
                        wsdi_sum += wsdi_run
                    wsdi_run = 0

                if tn < tn10p[d, ilat, ilon]:
                    csdi_run += 1
                else:
                    if csdi_run >= 6:
                        csdi_sum += csdi_run
                    csdi_run = 0

                # Continuous 5-day rolling sum (direct 5-term sum avoids sliding float32 drift)
                if t >= 4:
                    r5 = (
                        np.float32(pr_mm[t - 4, ilat, ilon])
                        + np.float32(pr_mm[t - 3, ilat, ilon])
                        + np.float32(pr_mm[t - 2, ilat, ilon])
                        + np.float32(pr_mm[t - 1, ilat, ilon])
                        + np.float32(pr_mm[t, ilat, ilon])
                    )
                    if float(r5) > rx5_y:
                        rx5_y = float(r5)

            if wsdi_run >= 6:
                wsdi_sum += wsdi_run
            if csdi_run >= 6:
                csdi_sum += csdi_run

            TXx[y, ilat, ilon] = txx_y
            TNn[y, ilat, ilon] = tnn_y
            SU[y, ilat, ilon] = float(su_y)
            TR[y, ilat, ilon] = float(tr_y)
            FD[y, ilat, ilon] = float(fd_y)
            ID[y, ilat, ilon] = float(id_y)
            WSDI[y, ilat, ilon] = float(wsdi_sum)
            CSDI[y, ilat, ilon] = float(csdi_sum)
            GSL[y, ilat, ilon] = float(gsl_len)
            Rx5day[y, ilat, ilon] = rx5_y
            CDD[y, ilat, ilon] = float(cdd_max)
            CWD[y, ilat, ilon] = float(cwd_max)
            R95p[y, ilat, ilon] = r95_y
            R10mm[y, ilat, ilon] = float(r10_y)
            SDII[y, ilat, ilon] = sdii_sum / float(sdii_cnt) if sdii_cnt > 0 else 0.0

    return TXx, TNn, SU, TR, FD, ID, WSDI, CSDI, GSL, Rx5day, CDD, CWD, R95p, R10mm, SDII


def build_time_metadata(times: np.ndarray, thresh_dayofyear: np.ndarray) -> dict[str, np.ndarray]:
    """Precompute year boundaries, DOY lookup indices, and July-1 offsets for Numba kernel."""
    years = np.array([int(t.year) for t in times], dtype=np.int32)
    months = np.array([int(t.month) for t in times], dtype=np.int32)
    days = np.array([int(t.day) for t in times], dtype=np.int32)

    # Compute 1-based dayofyear in noleap calendar (1..365)
    mdays = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32)
    cum_days = np.cumsum(mdays)
    doys = cum_days[months - 1] + days

    doy_map = {int(d): i for i, d in enumerate(thresh_dayofyear)}
    doy_idx = np.array([doy_map[int(d)] for d in doys], dtype=np.int32)

    unique_years = np.unique(years)
    year_starts = np.empty(len(unique_years), dtype=np.int32)
    year_ends = np.empty(len(unique_years), dtype=np.int32)
    july1_offset = np.empty(len(unique_years), dtype=np.int32)
    for i, yr in enumerate(unique_years):
        idxs = np.where(years == yr)[0]
        s = int(idxs[0])
        e = int(idxs[-1]) + 1
        year_starts[i] = s
        year_ends[i] = e
        j1 = np.where((years[s:e] == yr) & (months[s:e] == 7) & (days[s:e] == 1))[0]
        july1_offset[i] = int(j1[0]) if len(j1) > 0 else 181

    month_id = (years - unique_years[0]) * 12 + (months - 1)
    return {
        "unique_years": unique_years,
        "year_starts": year_starts,
        "year_ends": year_ends,
        "month_id": month_id.astype(np.int32),
        "n_months": np.array([int(month_id.max()) + 1], dtype=np.int32),
        "doy_idx": doy_idx,
        "july1_offset": july1_offset,
    }


def compute_indices_fast(
    daily: Mapping[str, np.ndarray],
    time_meta: Mapping[str, np.ndarray],
    thresholds: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Fast Numba-accelerated computation of all 15 ClimX ETCCDI indices from daily fields.
    Inputs `tas`, `tasmax`, `tasmin` in Kelvin, `pr` in kg m-2 s-1, shape (T, nlat, nlon).
    """
    tas = np.ascontiguousarray(daily["tas"], dtype=np.float32)
    tasmax = np.ascontiguousarray(daily["tasmax"], dtype=np.float32)
    tasmin = np.ascontiguousarray(daily["tasmin"], dtype=np.float32)
    pr_mm = np.ascontiguousarray(daily["pr"], dtype=np.float32) * np.float32(KG_M2_S_TO_MM_DAY)

    res = _compute_indices_numba(
        tas,
        tasmax,
        tasmin,
        pr_mm,
        time_meta["year_starts"],
        time_meta["year_ends"],
        time_meta["doy_idx"],
        time_meta["july1_offset"],
        np.ascontiguousarray(thresholds["tx90p"], dtype=np.float64),
        np.ascontiguousarray(thresholds["tn10p"], dtype=np.float64),
        np.ascontiguousarray(thresholds["pr95p_mm"], dtype=np.float64),
    )
    return dict(zip(OFFICIAL_15, res))


def compute_indices_fast_chunked(
    daily: Mapping[str, np.ndarray],
    times: np.ndarray,
    thresholds: Mapping[str, np.ndarray],
    *,
    years_per_chunk: int = 20,
) -> dict[str, np.ndarray]:
    """
    Compute all 15 ETCCDI indices in bounded-memory year chunks (e.g., 20 years),
    prepending 4 days before each chunk so Rx5day 5-day rolling sums match full-series
    computation bit-for-bit across year boundaries.
    """
    tmeta_all = build_time_metadata(times, thresholds["dayofyear"])
    n_years = len(tmeta_all["unique_years"])
    ys = tmeta_all["year_starts"]
    ye = tmeta_all["year_ends"]

    out_chunks: dict[str, list[np.ndarray]] = {k: [] for k in OFFICIAL_15}
    for y0 in range(0, n_years, years_per_chunk):
        y1 = min(n_years, y0 + years_per_chunk)
        t_start = int(ys[y0])
        t_end = int(ye[y1 - 1])
        lead = min(4, t_start)
        s_idx = t_start - lead

        sub_daily = {
            v: np.ascontiguousarray(daily[v][s_idx:t_end])
            for v in ("tas", "tasmax", "tasmin", "pr")
        }
        sub_times = times[s_idx:t_end]
        sub_meta = build_time_metadata(sub_times, thresholds["dayofyear"])

        # If leading 4 days belong to previous year, exclude that partial year from output
        n_chunk_years = y1 - y0
        res = compute_indices_fast(sub_daily, sub_meta, thresholds)
        for k in OFFICIAL_15:
            out_chunks[k].append(res[k][-n_chunk_years:])

    return {k: np.concatenate(out_chunks[k], axis=0) for k in OFFICIAL_15}

