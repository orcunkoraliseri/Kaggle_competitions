"""Family A v1: Pure-GHG 2-box pattern scaling + DOY-deseasonalized 5-quantile QDM + spell-preserving precip."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Mapping

import numba as nb
import numpy as np

from climx_emu.cache_io import read_npy_time_slice
from climx_emu.io import (
    KG_M2_S_TO_MM_DAY,
    TARGET_VARS,
    enforce_physical_invariants,
)


def _malloc_trim() -> None:
    """Release free glibc heap arenas back to the Linux kernel (safe no-op elsewhere)."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def _load_daily_slice(src: object, t0: int, t1: int) -> np.ndarray:
    if isinstance(src, (str, Path)):
        return read_npy_time_slice(src, t0, t1)
    return np.asarray(src[t0:t1], dtype=np.float32)  # type: ignore[index]

QDM_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)
CONT_QDM_VARS = ("tas", "tasmax", "tasmin")
CONT_LS_VARS = ("huss", "psl", "sfcWind")


def compute_smooth_doy_climatology(
    daily_hist: Mapping[str, np.ndarray],
    years_hist: np.ndarray,
    doys_hist: np.ndarray,
    *,
    base_min_year: int = 1950,
    smooth_window: int = 15,
) -> dict[str, np.ndarray]:
    """
    Compute 365-day historical DOY climatology (shape (365, nlat, nlon)) for
    continuous variables by streaming year-by-year (low RAM on 192x288 memmaps),
    smoothed circularly with `smooth_window`-day boxcar.
    """
    unique_years = np.unique(years_hist)
    sel_years = [int(y) for y in unique_years if int(y) >= base_min_year]
    if not sel_years:
        sel_years = [int(y) for y in unique_years]

    half = smooth_window // 2
    _, nlat, nlon = daily_hist["tas"].shape
    out: dict[str, np.ndarray] = {}

    for v in CONT_QDM_VARS + CONT_LS_VARS:
        doy_sum = np.zeros((365, nlat, nlon), dtype=np.float64)
        doy_cnt = np.zeros(365, dtype=np.int64)
        mm_v = daily_hist[v]
        for yr in sel_years:
            idxs = np.where(years_hist == yr)[0]
            s, e = int(idxs[0]), int(idxs[-1]) + 1
            blk = np.asarray(mm_v[s:e], dtype=np.float32)
            if v == "huss":
                blk = np.log10(np.maximum(blk, 1e-8))
            d_sub = doys_hist[s:e] - 1
            for k in range(len(d_sub)):
                doy_sum[int(d_sub[k])] += blk[k]
                doy_cnt[int(d_sub[k])] += 1

        gmean = doy_sum.sum(axis=0) / max(int(doy_cnt.sum()), 1)
        raw = np.empty((365, nlat, nlon), dtype=np.float32)
        for d in range(365):
            raw[d] = (doy_sum[d] / doy_cnt[d]).astype(np.float32) if doy_cnt[d] > 0 else gmean.astype(np.float32)

        if smooth_window > 1:
            padded = np.concatenate([raw[-half:], raw, raw[:half]], axis=0)
            csum = np.cumsum(padded, axis=0, dtype=np.float64)
            csum = np.concatenate([np.zeros((1, nlat, nlon), dtype=np.float64), csum], axis=0)
            sm = (csum[smooth_window:] - csum[:-smooth_window]) / float(smooth_window)
            out[v] = sm.astype(np.float32)
        else:
            out[v] = raw
    return out


def compute_qdm_monthly_stats(
    daily_sc: Mapping[str, np.ndarray],
    years_d: np.ndarray,
    months_d: np.ndarray,
    doys_d: np.ndarray,
    rf_years: np.ndarray,
    doy_clim: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Compute DOY-deseasonalized monthly 5-quantiles for (tas, tasmax, tasmin),
    deseasonalized monthly mean/log-std for (huss, psl, sfcWind), and
    monthly log(mean_pr) & log(p95_pr) for precipitation, streaming year-by-year.
    """
    n_years = len(rf_years)
    _, nlat, nlon = doy_clim["tas"].shape
    stats: dict[str, np.ndarray] = {"years": np.asarray(rf_years, dtype=np.int32)}

    yr_slices = []
    for yr in rf_years:
        idxs = np.where(years_d == yr)[0]
        yr_slices.append((int(idxs[0]), int(idxs[-1]) + 1))

    for v in CONT_QDM_VARS:
        mm_v = daily_sc[v]
        clim_v = doy_clim[v]
        q_out = np.empty((n_years, 12, 5, nlat, nlon), dtype=np.float32)
        for yi, (s, e) in enumerate(yr_slices):
            blk = np.asarray(mm_v[s:e], dtype=np.float32) - clim_v[doys_d[s:e] - 1]
            m_y = months_d[s:e]
            for m_idx in range(12):
                sub = blk[m_y == (m_idx + 1)]
                q_out[yi, m_idx] = np.quantile(sub, QDM_LEVELS, axis=0).astype(np.float32)
        stats[f"{v}_q5"] = q_out

    for v in CONT_LS_VARS:
        mm_v = daily_sc[v]
        clim_v = doy_clim[v]
        mu = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
        ls = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
        for yi, (s, e) in enumerate(yr_slices):
            blk = np.asarray(mm_v[s:e], dtype=np.float32)
            if v == "huss":
                blk = np.log10(np.maximum(blk, 1e-8))
            blk = blk - clim_v[doys_d[s:e] - 1]
            m_y = months_d[s:e]
            for m_idx in range(12):
                sub = blk[m_y == (m_idx + 1)]
                mu[yi, m_idx] = sub.mean(axis=0)
                ls[yi, m_idx] = np.log(np.maximum(sub.std(axis=0), 1e-4))
        stats[f"{v}_mean"] = mu
        stats[f"{v}_logstd"] = ls

    mm_pr = daily_sc["pr"]
    lmean = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
    lp95 = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
    for yi, (s, e) in enumerate(yr_slices):
        blk = np.asarray(mm_pr[s:e], dtype=np.float32) * np.float32(KG_M2_S_TO_MM_DAY)
        m_y = months_d[s:e]
        for m_idx in range(12):
            sub = blk[m_y == (m_idx + 1)]
            lmean[yi, m_idx] = np.log(np.maximum(sub.mean(axis=0), 1e-3))
            lp95[yi, m_idx] = np.log(np.maximum(np.quantile(sub, 0.95, axis=0), 1e-3))
    stats["pr_logmean"] = lmean
    stats["pr_logp95"] = lp95
    return stats


@nb.njit(parallel=True, cache=True)
def _qdm_map_month_numba(
    anom: np.ndarray,
    q_pool: np.ndarray,
    q_tgt: np.ndarray,
) -> np.ndarray:
    """
    Piecewise-linear 5-quantile Quantile Delta Mapping on deseasonalized daily anomalies:
      anom: (n_days, nlat, nlon)
      q_pool, q_tgt: (5, nlat, nlon) sorted along axis 0
    Preserves exact daily rank order and tail shifts without inflating extrapolation outside [q05, q95].
    """
    n_d, nlat, nlon = anom.shape
    out = np.empty_like(anom)
    npix = nlat * nlon
    for p in nb.prange(npix):
        ilat = p // nlon
        ilon = p % nlon
        p0 = float(q_pool[0, ilat, ilon])
        p1 = float(q_pool[1, ilat, ilon])
        p2 = float(q_pool[2, ilat, ilon])
        p3 = float(q_pool[3, ilat, ilon])
        p4 = float(q_pool[4, ilat, ilon])

        t0 = float(q_tgt[0, ilat, ilon])
        t1 = float(q_tgt[1, ilat, ilon])
        t2 = float(q_tgt[2, ilat, ilon])
        t3 = float(q_tgt[3, ilat, ilon])
        t4 = float(q_tgt[4, ilat, ilon])

        for d in range(n_d):
            x = float(anom[d, ilat, ilon])
            if x <= p0:
                # Below q05: preserve additive shift + mild bounded tail stretch
                s_lo = (t1 - t0) / max(p1 - p0, 1e-3)
                if s_lo < 0.7:
                    s_lo = 0.7
                elif s_lo > 1.4:
                    s_lo = 1.4
                y = t0 + s_lo * (x - p0)
            elif x <= p1:
                w = (x - p0) / max(p1 - p0, 1e-4)
                y = t0 + w * (t1 - t0)
            elif x <= p2:
                w = (x - p1) / max(p2 - p1, 1e-4)
                y = t1 + w * (t2 - t1)
            elif x <= p3:
                w = (x - p2) / max(p3 - p2, 1e-4)
                y = t2 + w * (t3 - t2)
            elif x <= p4:
                w = (x - p3) / max(p4 - p3, 1e-4)
                y = t3 + w * (t4 - t3)
            else:
                s_hi = (t4 - t3) / max(p4 - p3, 1e-3)
                if s_hi < 0.7:
                    s_hi = 0.7
                elif s_hi > 1.4:
                    s_hi = 1.4
                y = t4 + s_hi * (x - p4)
            out[d, ilat, ilon] = np.float32(y)
    return out


@nb.njit(parallel=True, cache=True)
def _precip_spell_preserving_numba(
    blk: np.ndarray,
    ratio_mean: np.ndarray,
    ratio_p95: np.ndarray,
    tail_mode: int,
) -> np.ndarray:
    """
    Spell-preserving multiplicative / 2-regime tail scaling on monthly precipitation (mm/day):
      tail_mode == 0 (P1): pure multiplicative scaling by ratio_mean.
      tail_mode == 1 (P2): smooth blend from ratio_mean (below p80) to ratio_p95 (heavy tail).
    Never artificially injects or deletes wet days.
    """
    n_d, nlat, nlon = blk.shape
    out = np.empty_like(blk)
    npix = nlat * nlon
    for p in nb.prange(npix):
        ilat = p // nlon
        ilon = p % nlon
        rm = float(ratio_mean[ilat, ilon])
        rp = float(ratio_p95[ilat, ilon])
        if tail_mode == 0:
            for d in range(n_d):
                out[d, ilat, ilon] = blk[d, ilat, ilon] * np.float32(rm)
        else:
            # Find 80th percentile threshold of the month's daily precip
            col = blk[:, ilat, ilon]
            q80 = float(np.percentile(col, 80.0))
            q98 = float(np.percentile(col, 98.0))
            denom = max(q98 - q80, 1.0)
            for d in range(n_d):
                v = float(col[d])
                if v <= q80 or q80 <= 0.0:
                    out[d, ilat, ilon] = np.float32(v * rm)
                else:
                    alpha = (v - q80) / denom
                    if alpha > 1.0:
                        alpha = 1.0
                    scale = rm + alpha * (rp - rm)
                    out[d, ilat, ilon] = np.float32(v * scale)
    return out


@nb.njit(inline="always")
def _qdm_scalar(
    x: float,
    p0: float, p1: float, p2: float, p3: float, p4: float,
    t0: float, t1: float, t2: float, t3: float, t4: float,
) -> np.float32:
    if x <= p0:
        d = p1 - p0
        if d < 1e-3:
            d = 1e-3
        s_lo = (t1 - t0) / d
        if s_lo < 0.7:
            s_lo = 0.7
        elif s_lo > 1.4:
            s_lo = 1.4
        y = t0 + s_lo * (x - p0)
    elif x <= p1:
        d = p1 - p0
        if d < 1e-4:
            d = 1e-4
        y = t0 + ((x - p0) / d) * (t1 - t0)
    elif x <= p2:
        d = p2 - p1
        if d < 1e-4:
            d = 1e-4
        y = t1 + ((x - p1) / d) * (t2 - t1)
    elif x <= p3:
        d = p3 - p2
        if d < 1e-4:
            d = 1e-4
        y = t2 + ((x - p2) / d) * (t3 - t2)
    elif x <= p4:
        d = p4 - p3
        if d < 1e-4:
            d = 1e-4
        y = t3 + ((x - p3) / d) * (t4 - t3)
    else:
        d = p4 - p3
        if d < 1e-3:
            d = 1e-3
        s_hi = (t4 - t3) / d
        if s_hi < 0.7:
            s_hi = 0.7
        elif s_hi > 1.4:
            s_hi = 1.4
        y = t4 + s_hi * (x - p4)
    return np.float32(y)


@nb.njit(parallel=True, cache=True)
def _synthesize_pidx_batch_numba(
    anom_tas_p: np.ndarray,    # (npix, n_tmpl) float32
    anom_tmax_p: np.ndarray,   # (npix, n_tmpl) float32
    anom_tmin_p: np.ndarray,   # (npix, n_tmpl) float32
    pr_base_p: np.ndarray,     # (npix, n_tmpl) float32 mm/day
    last_tas_p: np.ndarray,    # (npix,) float32
    last_tmax_p: np.ndarray,   # (npix,) float32
    last_tmin_p: np.ndarray,   # (npix,) float32
    clim_tas_p: np.ndarray,    # (npix, 365) float32
    clim_tmax_p: np.ndarray,   # (npix, 365) float32
    clim_tmin_p: np.ndarray,   # (npix, 365) float32
    pq_tas: np.ndarray,        # (12, 5, H, W)
    pq_tmax: np.ndarray,       # (12, 5, H, W)
    pq_tmin: np.ndarray,       # (12, 5, H, W)
    p_pr_mean: np.ndarray,     # (12, H, W)
    p_pr_p95: np.ndarray,      # (12, H, W)
    tgt_tas: np.ndarray,       # (n_years, 12, 5, H, W) float32
    tgt_tmax: np.ndarray,      # (n_years, 12, 5, H, W) float32
    tgt_tmin: np.ndarray,      # (n_years, 12, 5, H, W) float32
    tgt_pr_mean: np.ndarray,   # (n_years, 12, H, W) float32
    tgt_pr_p95: np.ndarray,    # (n_years, 12, H, W) float32
    pair_mi: np.ndarray,       # (K,) int32
    pair_yi: np.ndarray,       # (K,) int32
    yr_nd: np.ndarray,         # (n_years,) int32
    yr_month: np.ndarray,      # (n_years, max_nd) int32
    yr_doy0: np.ndarray,       # (n_years, max_nd) int32
    yr_doy_idx: np.ndarray,    # (n_years, max_nd) int32
    yr_july1: np.ndarray,      # (n_years,) int32
    tx90p_p: np.ndarray,       # (npix, 365) float64
    tn10p_p: np.ndarray,       # (npix, 365) float64
    pr95p_p: np.ndarray,       # (npix, 365) float64
    tail_mode: int,
    same_cal: int,
    reals_out: np.ndarray,     # (15, M, n_years, H, W) float32
    pr_head4: np.ndarray,      # (M, n_years, 4, H, W) float32
    pr_tail4: np.ndarray,      # (M, n_years, 4, H, W) float32
) -> tuple[int, int, int]:
    """L1-cache-local pixel-parallel QDM + precip + invariants + 15 ETCCDI indices."""
    npix, n_tmpl = anom_tas_p.shape
    _, _, H, W = tgt_pr_mean.shape
    K = pair_mi.shape[0]
    kg_factor = np.float32(KG_M2_S_TO_MM_DAY)
    nonfinite_cnt = 0
    temp_viol_cnt = 0
    neg_pr_cnt = 0

    for p in nb.prange(npix):
        ilat = p // W
        ilon = p % W

        pq_t0 = np.empty((12, 5), dtype=np.float64)
        pq_tx = np.empty((12, 5), dtype=np.float64)
        pq_tn = np.empty((12, 5), dtype=np.float64)
        ppm = np.empty(12, dtype=np.float64)
        ppp = np.empty(12, dtype=np.float64)
        for m in range(12):
            ppm[m] = float(p_pr_mean[m, ilat, ilon])
            if ppm[m] < 1e-3:
                ppm[m] = 1e-3
            ppp[m] = float(p_pr_p95[m, ilat, ilon])
            if ppp[m] < 1e-3:
                ppp[m] = 1e-3
            for q in range(5):
                pq_t0[m, q] = float(pq_tas[m, q, ilat, ilon])
                pq_tx[m, q] = float(pq_tmax[m, q, ilat, ilon])
                pq_tn[m, q] = float(pq_tmin[m, q, ilat, ilon])

        tas_buf = np.empty(366, dtype=np.float32)
        pr_buf = np.empty(366, dtype=np.float32)
        pr_col = np.empty(32, dtype=np.float64)
        q80_m = np.empty(12, dtype=np.float64)
        denom_m = np.empty(12, dtype=np.float64)
        rm_m = np.empty(12, dtype=np.float64)
        rp_m = np.empty(12, dtype=np.float64)
        tq_t0 = np.empty((12, 5), dtype=np.float64)
        tq_tx = np.empty((12, 5), dtype=np.float64)
        tq_tn = np.empty((12, 5), dtype=np.float64)

        at_row = anom_tas_p[p]
        ax_row = anom_tmax_p[p]
        an_row = anom_tmin_p[p]
        pr_row = pr_base_p[p]
        ct_row = clim_tas_p[p]
        cx_row = clim_tmax_p[p]
        cn_row = clim_tmin_p[p]
        tx90_row = tx90p_p[p]
        tn10_row = tn10p_p[p]
        pr95_row = pr95p_p[p]
        ltas = last_tas_p[p]
        ltmax = last_tmax_p[p]
        ltmin = last_tmin_p[p]
        cal_cached = 0

        for kp in range(K):
            mi = pair_mi[kp]
            yi = pair_yi[kp]
            nd = yr_nd[yi]

            for m in range(12):
                for q in range(5):
                    tq_t0[m, q] = float(tgt_tas[yi, m, q, ilat, ilon])
                    tq_tx[m, q] = float(tgt_tmax[yi, m, q, ilat, ilon])
                    tq_tn[m, q] = float(tgt_tmin[yi, m, q, ilat, ilon])
                rm = float(tgt_pr_mean[yi, m, ilat, ilon]) / ppm[m]
                if rm < 0.6:
                    rm = 0.6
                elif rm > 1.8:
                    rm = 1.8
                rm_m[m] = rm
                rp = float(tgt_pr_p95[yi, m, ilat, ilon]) / ppp[m]
                if rp < 0.6:
                    rp = 0.6
                elif rp > 2.0:
                    rp = 2.0
                rp_m[m] = rp

            if tail_mode == 1 and (same_cal == 0 or cal_cached == 0):
                for m in range(12):
                    cnt = 0
                    for d in range(nd):
                        if yr_month[yi, d] == m:
                            pr_col[cnt] = float(pr_row[d if d < n_tmpl else n_tmpl - 1])
                            cnt += 1
                    if cnt > 0:
                        for ii in range(1, cnt):
                            key = pr_col[ii]
                            jj = ii - 1
                            while jj >= 0 and pr_col[jj] > key:
                                pr_col[jj + 1] = pr_col[jj]
                                jj -= 1
                            pr_col[jj + 1] = key
                        pos80 = 0.80 * (cnt - 1)
                        i0 = int(pos80)
                        i1 = i0 + 1 if i0 + 1 < cnt else i0
                        q80 = pr_col[i0] + (pos80 - i0) * (pr_col[i1] - pr_col[i0])
                        pos98 = 0.98 * (cnt - 1)
                        j0 = int(pos98)
                        j1 = j0 + 1 if j0 + 1 < cnt else j0
                        q98 = pr_col[j0] + (pos98 - j0) * (pr_col[j1] - pr_col[j0])
                        q80_m[m] = q80
                        dm = q98 - q80
                        denom_m[m] = dm if dm >= 1.0 else 1.0
                    else:
                        q80_m[m] = 0.0
                        denom_m[m] = 1.0
                if same_cal == 1:
                    cal_cached = 1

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

            for k in range(nd):
                m = yr_month[yi, k]
                d0 = yr_doy0[yi, k]

                if k < n_tmpl:
                    at = float(at_row[k])
                    ax = float(ax_row[k])
                    an = float(an_row[k])
                    pr_in = float(pr_row[k])
                else:
                    at = float(ltas - ct_row[d0])
                    ax = float(ltmax - cx_row[d0])
                    an = float(ltmin - cn_row[d0])
                    pr_in = float(pr_row[n_tmpl - 1])

                vtas = np.float32(
                    _qdm_scalar(
                        at,
                        pq_t0[m, 0], pq_t0[m, 1], pq_t0[m, 2], pq_t0[m, 3], pq_t0[m, 4],
                        tq_t0[m, 0], tq_t0[m, 1], tq_t0[m, 2], tq_t0[m, 3], tq_t0[m, 4],
                    ) + ct_row[d0]
                )

                vtmax = np.float32(
                    _qdm_scalar(
                        ax,
                        pq_tx[m, 0], pq_tx[m, 1], pq_tx[m, 2], pq_tx[m, 3], pq_tx[m, 4],
                        tq_tx[m, 0], tq_tx[m, 1], tq_tx[m, 2], tq_tx[m, 3], tq_tx[m, 4],
                    ) + cx_row[d0]
                )

                vtmin = np.float32(
                    _qdm_scalar(
                        an,
                        pq_tn[m, 0], pq_tn[m, 1], pq_tn[m, 2], pq_tn[m, 3], pq_tn[m, 4],
                        tq_tn[m, 0], tq_tn[m, 1], tq_tn[m, 2], tq_tn[m, 3], tq_tn[m, 4],
                    ) + cn_row[d0]
                )

                rm = rm_m[m]
                if tail_mode == 0:
                    pr_out = np.float32(pr_in * rm)
                else:
                    q80 = q80_m[m]
                    if pr_in <= q80 or q80 <= 0.0:
                        pr_out = np.float32(pr_in * rm)
                    else:
                        alpha = (pr_in - q80) / denom_m[m]
                        if alpha > 1.0:
                            alpha = 1.0
                        pr_out = np.float32(pr_in * (rm + alpha * (rp_m[m] - rm)))

                pr_kg = pr_out / kg_factor
                if not np.isfinite(vtas):
                    nonfinite_cnt += 1
                if not np.isfinite(vtmax):
                    nonfinite_cnt += 1
                if not np.isfinite(vtmin):
                    nonfinite_cnt += 1
                if not np.isfinite(pr_kg):
                    nonfinite_cnt += 1

                if pr_kg < np.float32(0.0):
                    pr_kg = np.float32(0.0)
                pr_v32 = pr_kg * kg_factor

                if vtmin > vtmax:
                    tmp = vtmin
                    vtmin = vtmax
                    vtmax = tmp
                if vtas < vtmin:
                    vtas = vtmin
                elif vtas > vtmax:
                    vtas = vtmax

                if vtmin > vtas or vtas > vtmax:
                    temp_viol_cnt += 1
                if pr_kg < np.float32(0.0):
                    neg_pr_cnt += 1

                tas_buf[k] = vtas
                pr_buf[k] = pr_v32

                if k < 4:
                    pr_head4[mi, yi, k, ilat, ilon] = pr_v32
                if k >= nd - 4:
                    pr_tail4[mi, yi, k - (nd - 4), ilat, ilon] = pr_v32

                tx = float(vtmax)
                tn = float(vtmin)
                pr_v = float(pr_v32)
                di = yr_doy_idx[yi, k]

                if tx > txx_y:
                    txx_y = tx
                if tn < tnn_y:
                    tnn_y = tn
                if vtmax > np.float32(298.15):
                    su_y += 1
                if vtmin > np.float32(293.15):
                    tr_y += 1
                if vtmin < np.float32(273.15):
                    fd_y += 1
                if vtmax < np.float32(273.15):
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

                if pr_v > pr95_row[di]:
                    r95_y += pr_v

                if tx > tx90_row[di]:
                    wsdi_run += 1
                else:
                    if wsdi_run >= 6:
                        wsdi_sum += wsdi_run
                    wsdi_run = 0

                if tn < tn10_row[di]:
                    csdi_run += 1
                else:
                    if csdi_run >= 6:
                        csdi_sum += csdi_run
                    csdi_run = 0

                if k >= 4:
                    r5 = (((pr_buf[k - 4] + pr_buf[k - 3]) + pr_buf[k - 2]) + pr_buf[k - 1]) + pr_buf[k]
                    if float(r5) > rx5_y:
                        rx5_y = float(r5)

            if wsdi_run >= 6:
                wsdi_sum += wsdi_run
            if csdi_run >= 6:
                csdi_sum += csdi_run

            mid_off = yr_july1[yi]
            gsl_start = -1
            gsl_run_true = 0
            limit_start_end = nd if nd < mid_off + 5 else mid_off + 5
            for k in range(limit_start_end):
                if float(tas_buf[k]) >= 278.15:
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
                for k in range(search_from, nd):
                    if float(tas_buf[k]) < 278.15:
                        gsl_run_false += 1
                        if gsl_run_false == 6:
                            gsl_end = k - 5
                            break
                    else:
                        gsl_run_false = 0
                if gsl_end >= 0:
                    gsl_len = gsl_end - gsl_start
                else:
                    gsl_len = nd - gsl_start

            reals_out[0, mi, yi, ilat, ilon] = np.float32(txx_y)
            reals_out[1, mi, yi, ilat, ilon] = np.float32(tnn_y)
            reals_out[2, mi, yi, ilat, ilon] = np.float32(su_y)
            reals_out[3, mi, yi, ilat, ilon] = np.float32(tr_y)
            reals_out[4, mi, yi, ilat, ilon] = np.float32(fd_y)
            reals_out[5, mi, yi, ilat, ilon] = np.float32(id_y)
            reals_out[6, mi, yi, ilat, ilon] = np.float32(wsdi_sum)
            reals_out[7, mi, yi, ilat, ilon] = np.float32(csdi_sum)
            reals_out[8, mi, yi, ilat, ilon] = np.float32(gsl_len)
            reals_out[9, mi, yi, ilat, ilon] = np.float32(rx5_y)
            reals_out[10, mi, yi, ilat, ilon] = np.float32(cdd_max)
            reals_out[11, mi, yi, ilat, ilon] = np.float32(cwd_max)
            reals_out[12, mi, yi, ilat, ilon] = np.float32(r95_y)
            reals_out[13, mi, yi, ilat, ilon] = np.float32(r10_y)
            reals_out[14, mi, yi, ilat, ilon] = np.float32(sdii_sum / float(sdii_cnt) if sdii_cnt > 0 else 0.0)

    return nonfinite_cnt, temp_viol_cnt, neg_pr_cnt


@nb.njit(parallel=True, cache=True)
def _fix_cross_year_rx5day_numba(
    rx5_arr: np.ndarray,   # (M, n_years, H, W) float32
    pr_tail4: np.ndarray,  # (M, n_years, 4, H, W) float32
    pr_head4: np.ndarray,  # (M, n_years, 4, H, W) float32
) -> None:
    """In-place cross-year 5-day precipitation rolling max update without intermediate concatenated buffer."""
    M, n_years, H, W = rx5_arr.shape
    npix = H * W
    for p in nb.prange(npix):
        ilat = p // W
        ilon = p % W
        for mi in range(M):
            for yi in range(1, n_years):
                best = rx5_arr[mi, yi, ilat, ilon]
                t0 = pr_tail4[mi, yi - 1, 0, ilat, ilon]
                t1 = pr_tail4[mi, yi - 1, 1, ilat, ilon]
                t2 = pr_tail4[mi, yi - 1, 2, ilat, ilon]
                t3 = pr_tail4[mi, yi - 1, 3, ilat, ilon]
                h0 = pr_head4[mi, yi, 0, ilat, ilon]
                h1 = pr_head4[mi, yi, 1, ilat, ilon]
                h2 = pr_head4[mi, yi, 2, ilat, ilon]
                h3 = pr_head4[mi, yi, 3, ilat, ilon]
                r0 = (((t0 + t1) + t2) + t3) + h0
                r1 = (((t1 + t2) + t3) + h0) + h1
                r2 = (((t2 + t3) + h0) + h1) + h2
                r3 = (((t3 + h0) + h1) + h2) + h3
                if r0 > best:
                    best = r0
                if r1 > best:
                    best = r1
                if r2 > best:
                    best = r2
                if r3 > best:
                    best = r3
                rx5_arr[mi, yi, ilat, ilon] = best


def _enforce_q5_monotonicity_inplace(q5: np.ndarray) -> np.ndarray:
    """Ensure q5 (..., 5, nlat, nlon) is non-decreasing along quantile axis -3 in place."""
    step = np.float32(1e-4)
    for qi in range(1, 5):
        np.maximum(q5[..., qi, :, :], q5[..., qi - 1, :, :] + step, out=q5[..., qi, :, :])
    return q5


def _enforce_q5_monotonicity(q5: np.ndarray) -> np.ndarray:
    """Ensure q5 (..., 5, nlat, nlon) is non-decreasing along quantile axis -3."""
    return _enforce_q5_monotonicity_inplace(q5.copy())


class FamilyAQDMEmulator:
    """
    DOY-deseasonalized 5-quantile QDM + spell-preserving precipitation emulator
    driven cleanly by GHG radiative forcing (no corrupted SSP aerosols).
    """

    def __init__(
        self,
        ridge_alpha: float = 10.0,
        precip_mode: str = "P2",
        pool_mode: str = "all_train",
        pool_min_year: int = 1950,
        use_df_dt: bool = False,
        temp_kernel_sigma: float = 0.8,
        forcing_mode: str = "ghg4",
        sampling_mode: str = "iid",
        keep_ls_pool: bool = True,
    ) -> None:
        if forcing_mode not in {"ghg4", "ghg2", "ghg2_quad"}:
            raise ValueError(f"Unsupported forcing_mode: {forcing_mode}")
        if sampling_mode not in {"iid", "stratified"}:
            raise ValueError(f"Unsupported sampling_mode: {sampling_mode}")
        self.ridge_alpha = float(ridge_alpha)
        self.precip_mode = precip_mode
        self.pool_mode = pool_mode
        self.pool_min_year = int(pool_min_year)
        self.use_df_dt = bool(use_df_dt)
        self.temp_kernel_sigma = float(temp_kernel_sigma)
        self.forcing_mode = forcing_mode
        self.sampling_mode = sampling_mode
        self.keep_ls_pool = bool(keep_ls_pool)

        self.doy_clim: dict[str, np.ndarray] = {}
        self.coef_q5: dict[str, np.ndarray] = {}  # (12, 5, F, nlat, nlon)
        self.coef_mean: dict[str, np.ndarray] = {}  # (12, F, nlat, nlon)
        self.coef_logstd: dict[str, np.ndarray] = {}
        self.coef_pr_lmean: np.ndarray | None = None
        self.coef_pr_lp95: np.ndarray | None = None

        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None

        self.pool_refs: list[dict] = []
        self.pool_f_fast: np.ndarray | None = None
        self.pool_q5: dict[str, np.ndarray] = {}
        self.pool_mu: dict[str, np.ndarray] = {}
        self.pool_sd: dict[str, np.ndarray] = {}
        self.pool_pr_mean: np.ndarray | None = None
        self.pool_pr_p95: np.ndarray | None = None

    def _build_year_features(self, rf: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.forcing_mode == "ghg2":
            cols = [rf["f_fast_4yr"], rf["f_slow_60yr"]]
        elif self.forcing_mode == "ghg2_quad":
            f_fast = np.asarray(rf["f_fast_4yr"], dtype=np.float64)
            cols = [f_fast, rf["f_slow_60yr"], f_fast ** 2]
        else:
            cols = [rf["f_fast_4yr"], rf["f_slow_60yr"], rf["f_ch4"], rf["f_n2o"]]
        if self.use_df_dt:
            cols.append(rf["df_dt"])
        return np.column_stack(cols).astype(np.float64)

    def _fit_ridge(self, X_std: np.ndarray, Y: np.ndarray) -> np.ndarray:
        n_feat = X_std.shape[1]
        A = np.column_stack([np.ones(X_std.shape[0], dtype=np.float64), X_std])
        reg = self.ridge_alpha * np.eye(n_feat + 1, dtype=np.float64)
        reg[0, 0] = 0.0
        W = np.linalg.solve(A.T @ A + reg, A.T @ Y.reshape(Y.shape[0], -1))
        return W.reshape(n_feat + 1, Y.shape[1], Y.shape[2])

    @staticmethod
    def _predict_ridge(X_std: np.ndarray, W: np.ndarray) -> np.ndarray:
        A = np.column_stack([np.ones(X_std.shape[0], dtype=np.float64), X_std])
        nlat, nlon = W.shape[1], W.shape[2]
        return (A @ W.reshape(W.shape[0], nlat * nlon)).reshape(X_std.shape[0], nlat, nlon).astype(np.float32)

    def fit(
        self,
        train_scenarios: list[dict],
        doy_clim: dict[str, np.ndarray] | None = None,
    ) -> "FamilyAQDMEmulator":
        """
        Fit strictly on `train_scenarios` (hist + 2 training SSPs in LOSO).
        If `doy_clim` is None, computes smoothed DOY climatology strictly from the `"hist"` scenario.
        """
        if doy_clim is None:
            hist_sc = [s for s in train_scenarios if s["name"] == "hist"][0]
            self.doy_clim = compute_smooth_doy_climatology(
                hist_sc["daily"], hist_sc["years"], hist_sc["doys"], base_min_year=self.pool_min_year
            )
        else:
            self.doy_clim = {k: np.asarray(v, dtype=np.float32) for k, v in doy_clim.items()}

        raw_feats = [self._build_year_features(sc["rf"]) for sc in train_scenarios]
        F_all = np.vstack(raw_feats)
        self.feat_mean = F_all.mean(axis=0)
        self.feat_std = np.maximum(F_all.std(axis=0), 1e-8)
        X_list = [(f - self.feat_mean) / self.feat_std for f in raw_feats]
        X_all = np.vstack(X_list)

        stats_list = [
            sc["qdm_stats"]
            if "qdm_stats" in sc
            else compute_qdm_monthly_stats(
                sc["daily"], sc["years"], sc["months"], sc["doys"], sc["rf_years"], self.doy_clim
            )
            for sc in train_scenarios
        ]

        _, nlat, nlon = self.doy_clim["tas"].shape
        n_fp1 = X_all.shape[1] + 1
        for v in CONT_QDM_VARS:
            self.coef_q5[v] = np.empty((12, 5, n_fp1, nlat, nlon), dtype=np.float64)
        for v in CONT_LS_VARS:
            self.coef_mean[v] = np.empty((12, n_fp1, nlat, nlon), dtype=np.float64)
            self.coef_logstd[v] = np.empty((12, n_fp1, nlat, nlon), dtype=np.float64)
        self.coef_pr_lmean = np.empty((12, n_fp1, nlat, nlon), dtype=np.float64)
        self.coef_pr_lp95 = np.empty((12, n_fp1, nlat, nlon), dtype=np.float64)

        for m_idx in range(12):
            for v in CONT_QDM_VARS:
                for qi in range(5):
                    Yq = np.concatenate([st[f"{v}_q5"][:, m_idx, qi] for st in stats_list], axis=0).astype(np.float64)
                    self.coef_q5[v][m_idx, qi] = self._fit_ridge(X_all, Yq)
            for v in CONT_LS_VARS:
                Ym = np.concatenate([st[f"{v}_mean"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
                Ys = np.concatenate([st[f"{v}_logstd"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
                self.coef_mean[v][m_idx] = self._fit_ridge(X_all, Ym)
                self.coef_logstd[v][m_idx] = self._fit_ridge(X_all, Ys)
            Ypm = np.concatenate([st["pr_logmean"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
            Ypp = np.concatenate([st["pr_logp95"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
            self.coef_pr_lmean[m_idx] = self._fit_ridge(X_all, Ypm)
            self.coef_pr_lp95[m_idx] = self._fit_ridge(X_all, Ypp)

        # Build fold-local weather pool pointers
        self.pool_refs = []
        pool_ff_list = []
        pool_q5_list: dict[str, list[np.ndarray]] = {v: [] for v in CONT_QDM_VARS}
        pool_mu_list: dict[str, list[np.ndarray]] = {v: [] for v in CONT_LS_VARS}
        pool_sd_list: dict[str, list[np.ndarray]] = {v: [] for v in CONT_LS_VARS}
        pool_pm_list = []
        pool_pp_list = []

        for si, sc in enumerate(train_scenarios):
            if self.pool_mode == "hist_only" and sc["name"] != "hist":
                continue
            rf_years = np.asarray(sc["rf_years"])
            keep_mask = rf_years >= self.pool_min_year
            if not np.any(keep_mask):
                continue
            X_sc = X_list[si][keep_mask]
            dist_sc = self.predict_distributional_params(X_sc, include_ls=self.keep_ls_pool)
            kept_years = rf_years[keep_mask]
            kept_f_fast = np.asarray(sc["rf"]["f_fast_4yr"])[keep_mask]
            years_d = sc["years"]
            months_d = sc["months"]
            doys_d = sc["doys"]

            for sub_i, yr in enumerate(kept_years):
                idxs = np.where(years_d == yr)[0]
                if len(idxs) < 364:
                    continue
                t0 = int(idxs[0])
                t1 = int(idxs[-1]) + 1
                self.pool_refs.append(
                    {
                        "sc": sc["name"],
                        "t0": t0,
                        "t1": t1,
                        "months": months_d[t0:t1],
                        "doys": doys_d[t0:t1],
                    }
                )
                pool_ff_list.append(float(kept_f_fast[sub_i]))
                for v in CONT_QDM_VARS:
                    pool_q5_list[v].append(dist_sc[f"{v}_q5"][sub_i])
                if self.keep_ls_pool:
                    for v in CONT_LS_VARS:
                        pool_mu_list[v].append(dist_sc[f"{v}_mean"][sub_i])
                        pool_sd_list[v].append(dist_sc[f"{v}_sd"][sub_i])
                pool_pm_list.append(dist_sc["pr_mean"][sub_i])
                pool_pp_list.append(dist_sc["pr_p95"][sub_i])
            del dist_sc

        self.pool_f_fast = np.asarray(pool_ff_list, dtype=np.float64)
        for v in CONT_QDM_VARS:
            self.pool_q5[v] = np.stack(pool_q5_list[v], axis=0)
        if self.keep_ls_pool:
            for v in CONT_LS_VARS:
                self.pool_mu[v] = np.stack(pool_mu_list[v], axis=0)
                self.pool_sd[v] = np.stack(pool_sd_list[v], axis=0)
        self.pool_pr_mean = np.stack(pool_pm_list, axis=0)
        self.pool_pr_p95 = np.stack(pool_pp_list, axis=0)
        del stats_list, raw_feats, F_all, X_list, X_all, pool_q5_list, pool_mu_list, pool_sd_list, pool_pm_list, pool_pp_list
        _malloc_trim()
        return self

    def predict_distributional_params(self, X_std: np.ndarray, *, include_ls: bool = True) -> dict[str, np.ndarray]:
        """Predict forced monthly distributional parameters directly into float32 arrays (low RAM)."""
        n_rows = X_std.shape[0]
        _, nlat, nlon = self.doy_clim["tas"].shape
        out: dict[str, np.ndarray] = {}
        for v in CONT_QDM_VARS:
            q5 = np.empty((n_rows, 12, 5, nlat, nlon), dtype=np.float32)
            for m in range(12):
                for qi in range(5):
                    q5[:, m, qi] = self._predict_ridge(X_std, self.coef_q5[v][m, qi])
            out[f"{v}_q5"] = _enforce_q5_monotonicity_inplace(q5)
        if include_ls:
            for v in CONT_LS_VARS:
                mu = np.empty((n_rows, 12, nlat, nlon), dtype=np.float32)
                sd = np.empty((n_rows, 12, nlat, nlon), dtype=np.float32)
                for m in range(12):
                    mu[:, m] = self._predict_ridge(X_std, self.coef_mean[v][m])
                    sd[:, m] = np.exp(self._predict_ridge(X_std, self.coef_logstd[v][m]), dtype=np.float32)
                out[f"{v}_mean"] = mu
                out[f"{v}_sd"] = sd
        assert self.coef_pr_lmean is not None and self.coef_pr_lp95 is not None
        pm = np.empty((n_rows, 12, nlat, nlon), dtype=np.float32)
        pp = np.empty((n_rows, 12, nlat, nlon), dtype=np.float32)
        for m in range(12):
            pm[:, m] = np.exp(self._predict_ridge(X_std, self.coef_pr_lmean[m]), dtype=np.float32)
            pp[:, m] = np.exp(self._predict_ridge(X_std, self.coef_pr_lp95[m]), dtype=np.float32)
        out["pr_mean"] = pm
        out["pr_p95"] = pp
        return out

    def predict_for_forcing(self, rf: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        assert self.feat_mean is not None and self.feat_std is not None
        X_std = (self._build_year_features(rf) - self.feat_mean) / self.feat_std
        return self.predict_distributional_params(X_std)

    def _pool_weights_for_year(self, rf_tgt: Mapping[str, np.ndarray], yi: int) -> np.ndarray:
        assert self.pool_f_fast is not None
        n_pool = len(self.pool_refs)
        if self.pool_mode == "temp_weighted":
            f_tgt = np.asarray(rf_tgt["f_fast_4yr"], dtype=np.float64)
            sig2 = 2.0 * (self.temp_kernel_sigma ** 2)
            diff2 = (self.pool_f_fast - f_tgt[yi]) ** 2
            w = np.exp(-diff2 / sig2)
            w /= w.sum()
            return w
        return np.full(n_pool, 1.0 / n_pool, dtype=np.float64)

    def sample_pool_matrix(
        self,
        rf_tgt: Mapping[str, np.ndarray],
        n_years: int,
        M: int,
        seed: int,
    ) -> np.ndarray:
        """Sample an (M, n_years) matrix of weather-pool indices using iid or stratified inverse-CDF sampling."""
        rng = np.random.default_rng(seed)
        n_pool = len(self.pool_refs)
        mat = np.empty((M, n_years), dtype=np.int64)
        for yi in range(n_years):
            w = self._pool_weights_for_year(rf_tgt, yi)
            if self.sampling_mode == "stratified":
                cdf = np.cumsum(w)
                cdf[-1] = 1.0
                u = (np.arange(M, dtype=np.float64) + rng.random(M)) / float(M)
                rng.shuffle(u)
                picks = np.searchsorted(cdf, u, side="right")
                mat[:, yi] = np.clip(picks, 0, n_pool - 1)
            else:
                mat[:, yi] = rng.choice(n_pool, size=M, p=w)
        return mat

    def _resolve_chosen_pool(
        self,
        rf_tgt: Mapping[str, np.ndarray],
        n_years: int,
        seed: int,
        chosen_pool: np.ndarray | None,
    ) -> np.ndarray:
        assert self.pool_f_fast is not None and self.pool_pr_mean is not None and self.pool_pr_p95 is not None
        rng = np.random.default_rng(seed)
        n_pool = len(self.pool_refs)
        if chosen_pool is None:
            if self.pool_mode == "temp_weighted":
                out = np.empty(n_years, dtype=np.int64)
                for yi in range(n_years):
                    w = self._pool_weights_for_year(rf_tgt, yi)
                    out[yi] = int(rng.choice(n_pool, p=w))
                return out
            return rng.integers(0, n_pool, size=n_years)
        arr = np.asarray(chosen_pool, dtype=np.int64)
        if arr.shape != (n_years,):
            raise ValueError(f"chosen_pool shape {arr.shape} != ({n_years},)")
        return arr

    def _synthesize_single_year(
        self,
        yi: int,
        pidx: int,
        dist_tgt: Mapping[str, np.ndarray],
        m_yr: np.ndarray,
        d_yr: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        tail_mode: int,
    ) -> dict[str, np.ndarray]:
        """Synthesize one target year `(nd, nlat, nlon)` across all 7 TARGET_VARS and enforce physical invariants."""
        pref = self.pool_refs[pidx]
        sc_name = pref["sc"]
        t0, t1 = pref["t0"], pref["t1"]
        nd = len(m_yr)
        _, nlat, nlon = self.doy_clim["tas"].shape
        yr_out = {v: np.empty((nd, nlat, nlon), dtype=np.float32) for v in TARGET_VARS}

        # 1. DOY-deseasonalized 5-quantile QDM for tas, tasmax, tasmin
        for v in CONT_QDM_VARS:
            raw_tmpl = _load_daily_slice(daily_sources[sc_name][v], t0, t1)
            tmpl_d = pref["doys"]
            if raw_tmpl.shape[0] < nd:
                raw_tmpl = np.concatenate([raw_tmpl, raw_tmpl[-1:]], axis=0)
                tmpl_d = np.concatenate([tmpl_d, d_yr[-1:]], axis=0)
            else:
                raw_tmpl = raw_tmpl[:nd]
                tmpl_d = tmpl_d[:nd]

            anom = raw_tmpl - self.doy_clim[v][tmpl_d - 1]
            pred_anom = np.empty_like(anom, dtype=np.float32)
            for m_idx in range(12):
                mm = m_yr == (m_idx + 1)
                if np.any(mm):
                    pred_anom[mm] = _qdm_map_month_numba(
                        anom[mm],
                        self.pool_q5[v][pidx, m_idx],
                        dist_tgt[f"{v}_q5"][yi, m_idx],
                    )
            yr_out[v][:] = pred_anom + self.doy_clim[v][d_yr - 1]

        # 2. DOY-deseasonalized location-scale for huss, psl, sfcWind
        for v in CONT_LS_VARS:
            raw_tmpl = _load_daily_slice(daily_sources[sc_name][v], t0, t1)
            tmpl_d = pref["doys"]
            if raw_tmpl.shape[0] < nd:
                raw_tmpl = np.concatenate([raw_tmpl, raw_tmpl[-1:]], axis=0)
                tmpl_d = np.concatenate([tmpl_d, d_yr[-1:]], axis=0)
            else:
                raw_tmpl = raw_tmpl[:nd]
                tmpl_d = tmpl_d[:nd]
            if v == "huss":
                raw_tmpl = np.log10(np.maximum(raw_tmpl, 1e-8))

            anom = raw_tmpl - self.doy_clim[v][tmpl_d - 1]
            pred_anom = np.empty_like(anom, dtype=np.float32)
            for m_idx in range(12):
                mm = m_yr == (m_idx + 1)
                if np.any(mm):
                    sd_p = np.maximum(self.pool_sd[v][pidx, m_idx], 1e-4)
                    sd_scale = np.clip(dist_tgt[f"{v}_sd"][yi, m_idx] / sd_p, 0.5, 2.0)
                    z = (anom[mm] - self.pool_mu[v][pidx, m_idx]) / sd_p
                    pred_anom[mm] = dist_tgt[f"{v}_mean"][yi, m_idx] + (sd_p * sd_scale) * z
            val = pred_anom + self.doy_clim[v][d_yr - 1]
            if v == "huss":
                val = np.power(10.0, np.clip(val, -8.0, -1.0))
            yr_out[v][:] = val.astype(np.float32)

        # 3. Spell-preserving multiplicative / tail precipitation scaling
        pr_tmpl = _load_daily_slice(daily_sources[sc_name]["pr"], t0, t1) * np.float32(KG_M2_S_TO_MM_DAY)
        if pr_tmpl.shape[0] < nd:
            pr_tmpl = np.concatenate([pr_tmpl, pr_tmpl[-1:]], axis=0)
        else:
            pr_tmpl = pr_tmpl[:nd]

        pr_out = np.empty_like(pr_tmpl, dtype=np.float32)
        for m_idx in range(12):
            mm = m_yr == (m_idx + 1)
            if np.any(mm):
                rm = np.clip(
                    dist_tgt["pr_mean"][yi, m_idx] / np.maximum(self.pool_pr_mean[pidx, m_idx], 1e-3),
                    0.6,
                    1.8,
                )
                rp = np.clip(
                    dist_tgt["pr_p95"][yi, m_idx] / np.maximum(self.pool_pr_p95[pidx, m_idx], 1e-3),
                    0.6,
                    2.0,
                )
                pr_out[mm] = _precip_spell_preserving_numba(pr_tmpl[mm], rm, rp, tail_mode)
        yr_out["pr"][:] = pr_out / np.float32(KG_M2_S_TO_MM_DAY)

        return enforce_physical_invariants(yr_out)

    def synthesize_daily_realization(
        self,
        dist_tgt: Mapping[str, np.ndarray],
        rf_tgt: Mapping[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        seed: int,
        chosen_pool: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Reusable QDM daily-field synthesis engine for Family A, Family B, Family C, or legal daily blends.
        """
        n_years = len(rf_years)
        T = len(years_d)
        _, nlat, nlon = self.doy_clim["tas"].shape
        pool_picks = self._resolve_chosen_pool(rf_tgt, n_years, seed, chosen_pool)
        tail_mode = 1 if self.precip_mode == "P2" else 0
        out = {v: np.empty((T, nlat, nlon), dtype=np.float32) for v in TARGET_VARS}

        for yi, yr in enumerate(rf_years):
            y_idx = np.where(years_d == yr)[0]
            yr_daily = self._synthesize_single_year(
                yi,
                int(pool_picks[yi]),
                dist_tgt,
                months_d[y_idx],
                doys_d[y_idx],
                daily_sources,
                tail_mode,
            )
            for v in TARGET_VARS:
                out[v][y_idx] = yr_daily[v]
        return out

    def synthesize_and_compute_indices(
        self,
        dist_tgt: Mapping[str, np.ndarray],
        rf_tgt: Mapping[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        time_meta: Mapping[str, np.ndarray],
        thresholds: Mapping[str, np.ndarray],
        seed: int,
        chosen_pool: np.ndarray | None = None,
        inv_audit: dict[str, int] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Memory-bounded year-by-year daily synthesis + exact 15 ETCCDI index calculation (~0.6 GB peak
        instead of ~55.5 GB full 86-yr daily allocation). Preserves bit-for-bit Rx5day 4-day overlap.
        """
        from climx_emu.indices import OFFICIAL_15, compute_indices_fast

        n_years = len(rf_years)
        _, nlat, nlon = self.doy_clim["tas"].shape
        pool_picks = self._resolve_chosen_pool(rf_tgt, n_years, seed, chosen_pool)
        tail_mode = 1 if self.precip_mode == "P2" else 0
        out_idx = {k: np.empty((n_years, nlat, nlon), dtype=np.float64) for k in OFFICIAL_15}

        idx_vars = ("tas", "tasmax", "tasmin", "pr")
        prev4: dict[str, np.ndarray] | None = None
        prev4_doy: np.ndarray | None = None

        for yi, yr in enumerate(rf_years):
            y_idx = np.where(years_d == yr)[0]
            nd = len(y_idx)
            yr_daily = self._synthesize_single_year(
                yi,
                int(pool_picks[yi]),
                dist_tgt,
                months_d[y_idx],
                doys_d[y_idx],
                daily_sources,
                tail_mode,
            )
            if inv_audit is not None:
                for v_arr in yr_daily.values():
                    inv_audit["nonfinite_count"] += int(np.sum(~np.isfinite(v_arr)))
                inv_audit["temp_order_violations"] += int(
                    np.sum((yr_daily["tasmin"] > yr_daily["tas"]) | (yr_daily["tas"] > yr_daily["tasmax"]))
                )
                inv_audit["neg_pr_count"] += int(np.sum(yr_daily["pr"] < 0.0))
                inv_audit["neg_huss_count"] += int(np.sum(yr_daily["huss"] < 0.0))
                inv_audit["neg_sfcWind_count"] += int(np.sum(yr_daily["sfcWind"] < 0.0))

            cur_doy = time_meta["doy_idx"][y_idx]
            if prev4 is None:
                sub_daily = {v: yr_daily[v] for v in idx_vars}
                sub_meta = {
                    "year_starts": np.array([0], dtype=np.int32),
                    "year_ends": np.array([nd], dtype=np.int32),
                    "doy_idx": cur_doy,
                    "july1_offset": time_meta["july1_offset"][yi : yi + 1],
                }
            else:
                assert prev4_doy is not None
                sub_daily = {v: np.concatenate([prev4[v], yr_daily[v]], axis=0) for v in idx_vars}
                sub_meta = {
                    "year_starts": np.array([4], dtype=np.int32),
                    "year_ends": np.array([4 + nd], dtype=np.int32),
                    "doy_idx": np.concatenate([prev4_doy, cur_doy]),
                    "july1_offset": time_meta["july1_offset"][yi : yi + 1],
                }

            yr_res = compute_indices_fast(sub_daily, sub_meta, thresholds)
            for k in OFFICIAL_15:
                out_idx[k][yi] = yr_res[k][0]

            prev4 = {v: yr_daily[v][-4:].copy() for v in idx_vars}
            prev4_doy = cur_doy[-4:].copy()
            del yr_daily, sub_daily, yr_res

        return out_idx

    def synthesize_batch_indices(
        self,
        dist_tgt: Mapping[str, np.ndarray],
        pool_mat: np.ndarray,
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, object]],
        time_meta: Mapping[str, np.ndarray],
        thresholds: Mapping[str, np.ndarray],
        inv_audit: dict[str, int] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Pool-grouped fused Numba batch synthesis over (M, n_years):
          - Reads each unique pool year AT MOST ONCE across all M realizations (zero mmap page-cache bloat).
          - Runs one pixel-parallel fused Numba kernel per unique pool year (eliminates >99% Python/Numba barriers & temp arrays).
          - In-place 4-day cross-year Rx5day rolling sum correction without extra 11-14 GB concat buffer.
        """
        from climx_emu.indices import OFFICIAL_15

        assert self.pool_pr_mean is not None and self.pool_pr_p95 is not None
        pool_mat = np.asarray(pool_mat, dtype=np.int64)
        M, n_years = pool_mat.shape
        if n_years != len(rf_years):
            raise ValueError(f"pool_mat width {n_years} != len(rf_years) {len(rf_years)}")

        _, nlat, nlon = self.doy_clim["tas"].shape
        tail_mode = 1 if self.precip_mode == "P2" else 0
        reals_raw = np.empty((len(OFFICIAL_15), M, n_years, nlat, nlon), dtype=np.float32)
        pr_head4 = np.empty((M, n_years, 4, nlat, nlon), dtype=np.float32)
        pr_tail4 = np.empty((M, n_years, 4, nlat, nlon), dtype=np.float32)

        y_indices = [np.where(years_d == yr)[0] for yr in rf_years]
        max_nd = max(len(idx) for idx in y_indices)
        if max_nd > 366:
            raise ValueError(f"Year length {max_nd} exceeds fused kernel buffer 366")
        yr_nd = np.array([len(idx) for idx in y_indices], dtype=np.int32)
        yr_month = np.zeros((n_years, max_nd), dtype=np.int32)
        yr_doy0 = np.zeros((n_years, max_nd), dtype=np.int32)
        yr_doy_idx = np.zeros((n_years, max_nd), dtype=np.int32)
        doy_idx_all = time_meta["doy_idx"]
        for yi, idx in enumerate(y_indices):
            nd = len(idx)
            yr_month[yi, :nd] = months_d[idx] - 1
            yr_doy0[yi, :nd] = doys_d[idx] - 1
            yr_doy_idx[yi, :nd] = doy_idx_all[idx]
        yr_july1 = np.asarray(time_meta["july1_offset"], dtype=np.int32)

        clim_tas_orig = np.ascontiguousarray(self.doy_clim["tas"], dtype=np.float32)
        clim_tmax_orig = np.ascontiguousarray(self.doy_clim["tasmax"], dtype=np.float32)
        clim_tmin_orig = np.ascontiguousarray(self.doy_clim["tasmin"], dtype=np.float32)

        npix = nlat * nlon
        clim_tas_p = np.ascontiguousarray(clim_tas_orig.reshape(365, npix).T, dtype=np.float32)
        clim_tmax_p = np.ascontiguousarray(clim_tmax_orig.reshape(365, npix).T, dtype=np.float32)
        clim_tmin_p = np.ascontiguousarray(clim_tmin_orig.reshape(365, npix).T, dtype=np.float32)

        tgt_tas = np.ascontiguousarray(dist_tgt["tas_q5"], dtype=np.float32)
        tgt_tmax = np.ascontiguousarray(dist_tgt["tasmax_q5"], dtype=np.float32)
        tgt_tmin = np.ascontiguousarray(dist_tgt["tasmin_q5"], dtype=np.float32)
        tgt_pm = np.ascontiguousarray(dist_tgt["pr_mean"], dtype=np.float32)
        tgt_pp = np.ascontiguousarray(dist_tgt["pr_p95"], dtype=np.float32)

        tx90p_p = np.ascontiguousarray(thresholds["tx90p"].reshape(-1, npix).T, dtype=np.float64)
        tn10p_p = np.ascontiguousarray(thresholds["tn10p"].reshape(-1, npix).T, dtype=np.float64)
        pr95p_p = np.ascontiguousarray(thresholds["pr95p_mm"].reshape(-1, npix).T, dtype=np.float64)
        same_cal = 1 if (np.all(yr_nd == yr_nd[0]) and np.all(yr_month == yr_month[:1])) else 0

        for pidx in range(len(self.pool_refs)):
            pairs = np.argwhere(pool_mat == pidx)
            if len(pairs) == 0:
                continue
            pref = self.pool_refs[pidx]
            sc_name = pref["sc"]
            t0, t1 = pref["t0"], pref["t1"]
            n_tmpl = t1 - t0
            td0 = pref["doys"][:n_tmpl] - 1

            last_tas_p = np.ascontiguousarray(_load_daily_slice(daily_sources[sc_name]["tas"], t1 - 1, t1)[0].reshape(-1), dtype=np.float32)
            last_tmax_p = np.ascontiguousarray(_load_daily_slice(daily_sources[sc_name]["tasmax"], t1 - 1, t1)[0].reshape(-1), dtype=np.float32)
            last_tmin_p = np.ascontiguousarray(_load_daily_slice(daily_sources[sc_name]["tasmin"], t1 - 1, t1)[0].reshape(-1), dtype=np.float32)

            anom_tas_p = np.ascontiguousarray((_load_daily_slice(daily_sources[sc_name]["tas"], t0, t1) - clim_tas_orig[td0]).reshape(n_tmpl, npix).T, dtype=np.float32)
            anom_tmax_p = np.ascontiguousarray((_load_daily_slice(daily_sources[sc_name]["tasmax"], t0, t1) - clim_tmax_orig[td0]).reshape(n_tmpl, npix).T, dtype=np.float32)
            anom_tmin_p = np.ascontiguousarray((_load_daily_slice(daily_sources[sc_name]["tasmin"], t0, t1) - clim_tmin_orig[td0]).reshape(n_tmpl, npix).T, dtype=np.float32)
            pr_base_p = np.ascontiguousarray((_load_daily_slice(daily_sources[sc_name]["pr"], t0, t1) * np.float32(KG_M2_S_TO_MM_DAY)).reshape(n_tmpl, npix).T, dtype=np.float32)

            pair_mi = np.ascontiguousarray(pairs[:, 0], dtype=np.int32)
            pair_yi = np.ascontiguousarray(pairs[:, 1], dtype=np.int32)
            nf_cnt, tv_cnt, np_cnt = _synthesize_pidx_batch_numba(
                anom_tas_p, anom_tmax_p, anom_tmin_p, pr_base_p,
                last_tas_p, last_tmax_p, last_tmin_p,
                clim_tas_p, clim_tmax_p, clim_tmin_p,
                self.pool_q5["tas"][pidx], self.pool_q5["tasmax"][pidx], self.pool_q5["tasmin"][pidx],
                self.pool_pr_mean[pidx], self.pool_pr_p95[pidx],
                tgt_tas, tgt_tmax, tgt_tmin, tgt_pm, tgt_pp,
                pair_mi, pair_yi, yr_nd, yr_month, yr_doy0, yr_doy_idx, yr_july1,
                tx90p_p, tn10p_p, pr95p_p, tail_mode, same_cal,
                reals_raw, pr_head4, pr_tail4,
            )
            if inv_audit is not None:
                inv_audit["nonfinite_count"] += int(nf_cnt)
                inv_audit["temp_order_violations"] += int(tv_cnt)
                inv_audit["neg_pr_count"] += int(np_cnt)
            if nf_cnt > 0:
                raise ValueError("Non-finite values detected in batch daily synthesis")
            del anom_tas_p, anom_tmax_p, anom_tmin_p, pr_base_p, last_tas_p, last_tmax_p, last_tmin_p

        del clim_tas_p, clim_tmax_p, clim_tmin_p, tx90p_p, tn10p_p, pr95p_p
        if n_years > 1:
            _fix_cross_year_rx5day_numba(reals_raw[9], pr_tail4, pr_head4)
        del pr_head4, pr_tail4
        _malloc_trim()
        return {k: reals_raw[i] for i, k in enumerate(OFFICIAL_15)}

    def generate_realization(
        self,
        rf: dict[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        seed: int,
        chosen_pool: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        dist_tgt = self.predict_for_forcing(rf)
        return self.synthesize_daily_realization(
            dist_tgt, rf, rf_years, years_d, months_d, doys_d, daily_sources, seed, chosen_pool=chosen_pool
        )
