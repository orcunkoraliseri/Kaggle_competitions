"""Phase 3B fixed causal feature engine v2b (strips seasonal confounding from promo uplift).

Builds on causal_v0 + features_v2:
  - Keeps Exp 2 (POOLED_DOW_COLS) and Exp 6 (DOM_LIFT_COLS) verbatim.
  - Fixes Exp 3 (PROMO_RESP_V2B_COLS) by computing trailing-365d promo uplift and
    regularized log-promo slope on MONTH-DEMEANED log1p(sales) (strictly <= t0),
    eliminating the back-to-school seasonal confounding discovered on SCHOOL AND
    OFFICE SUPPLIES (where raw 365d promo uplift inflated to +1.72).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from store_sales.features import (
    PanelCache,
    _group_mean,
    _nanmean_safe,
    build_origin_frame,
)
from store_sales.features_v2 import (
    PanelCacheV2Meta,
    _add_dom_lift_features,
    _add_pooled_dow_features,
)
from store_sales.io import HORIZON, N_FAMILIES, N_SERIES, N_STORES


def _add_promo_response_v2b(
    cache: PanelCache,
    meta: PanelCacheV2Meta,
    i0: int,
    df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Month-demeaned trailing-365d causal promo uplift/slope (<= t0) + <= t0+16 promo shape."""
    log_hist = cache.log_sales_open_mat[: i0 + 1]         # strictly <= t0
    promo_hist = cache.promo_mat[: i0 + 1]                # strictly <= t0
    promo_avail = cache.promo_mat[: i0 + HORIZON + 1]     # strictly <= t0 + 16
    log_promo_avail = np.log1p(np.maximum(promo_avail, 0.0)).astype(np.float32)
    n_rows = HORIZON * N_SERIES

    lo = max(0, i0 - 364)
    z_sub = log_hist[lo : i0 + 1]
    p_sub = promo_hist[lo : i0 + 1]
    lp_sub = np.log1p(np.maximum(p_sub, 0.0)).astype(np.float32)
    ym_sub = meta.ym_id[lo : i0 + 1]

    # Demean BOTH z and log_promo within each calendar month inside trailing 365d <= t0!
    z_dm = np.full_like(z_sub, np.nan, dtype=np.float32)
    lp_dm = np.zeros_like(lp_sub, dtype=np.float32)
    for ym in np.unique(ym_sub):
        m = (ym_sub == ym)
        zm = _nanmean_safe(z_sub[m], axis=0)
        z_dm[m] = (z_sub[m] - zm[None, :]).astype(np.float32)
        lpm = lp_sub[m].mean(axis=0, dtype=np.float64).astype(np.float32)
        lp_dm[m] = (lp_sub[m] - lpm[None, :]).astype(np.float32)

    valid = ~np.isnan(z_dm)
    z_clean = np.where(valid, z_dm, 0.0).astype(np.float64)
    lp_clean = np.where(valid, lp_dm, 0.0).astype(np.float64)

    m_pos = valid & (p_sub > 0.0)
    m_zero = valid & (p_sub == 0.0)
    n_pos = m_pos.sum(axis=0).astype(np.float64)
    n_zero = m_zero.sum(axis=0).astype(np.float64)
    n_tot = np.maximum(n_pos + n_zero, 1.0)

    mean_pos = np.where(n_pos > 0, (z_clean * m_pos).sum(axis=0) / np.maximum(n_pos, 1.0), np.nan)
    mean_zero = np.where(n_zero > 0, (z_clean * m_zero).sum(axis=0) / np.maximum(n_zero, 1.0), np.nan)
    raw_uplift = np.where((n_pos >= 1) & (n_zero >= 1), mean_pos - mean_zero, np.nan).astype(np.float32)
    raw_uplift = np.clip(raw_uplift, -1.5, 1.5).astype(np.float32)

    fam_uplift = _group_mean(raw_uplift, cache.series_fam_idx, N_FAMILIES)
    fam_uplift = np.where(np.isnan(fam_uplift), 0.0, fam_uplift).astype(np.float32)
    eff_n = np.minimum(n_pos, n_zero).astype(np.float32)
    eb_w = eff_n / (eff_n + 15.0)
    ser_uplift_shrunk = np.where(
        np.isfinite(raw_uplift),
        eb_w * raw_uplift + (1.0 - eb_w) * fam_uplift,
        fam_uplift,
    ).astype(np.float32)

    # Regularized within-month slope cov(z_dm, lp_dm) / (var(lp_dm) + 0.5)
    cov_z_lp = (z_clean * lp_clean).sum(axis=0) / n_tot
    var_lp = (lp_clean * lp_clean).sum(axis=0) / n_tot
    raw_slope = np.where(var_lp > 1e-4, cov_z_lp / (var_lp + 0.50), np.nan).astype(np.float32)
    raw_slope = np.clip(raw_slope, -1.0, 1.0).astype(np.float32)
    fam_slope = _group_mean(raw_slope, cache.series_fam_idx, N_FAMILIES)
    fam_slope = np.where(np.isnan(fam_slope), 0.0, fam_slope).astype(np.float32)
    slope_w = (n_pos / (n_pos + 20.0)).astype(np.float32)
    ser_slope_shrunk = np.where(
        np.isfinite(raw_slope),
        slope_w * raw_slope + (1.0 - slope_w) * fam_slope,
        fam_slope,
    ).astype(np.float32)

    promo_pos_rate_365d = (n_pos / n_tot).astype(np.float32)

    # Within-window promo shape (STRICTLY <= i0 + HORIZON!)
    promo_prev1 = log_promo_avail[i0 : i0 + HORIZON].copy()
    promo_next1 = np.full((HORIZON, N_SERIES), np.nan, dtype=np.float32)
    promo_next1[:-1] = log_promo_avail[i0 + 2 : i0 + HORIZON + 1]  # h=16 stays NaN!

    promo_cur = log_promo_avail[i0 + 1 : i0 + HORIZON + 1]
    promo_diff_prev1 = (promo_cur - promo_prev1).astype(np.float32)
    promo_diff_next1 = (promo_cur - promo_next1).astype(np.float32)

    run_len = np.zeros((HORIZON, N_SERIES), dtype=np.float32)
    p_tail = (promo_avail[max(0, i0 + 1 - 30) : i0 + HORIZON + 1] > 0.0)
    offset_h = p_tail.shape[0] - HORIZON
    cur_run = np.zeros(N_SERIES, dtype=np.float32)
    for t in range(p_tail.shape[0]):
        cur_run = np.where(p_tail[t], np.minimum(cur_run + 1.0, 30.0), 0.0)
        if t >= offset_h:
            run_len[t - offset_h] = cur_run

    raw_h = promo_avail[i0 + 1 : i0 + HORIZON + 1].reshape(HORIZON, N_STORES, N_FAMILIES)
    st_sum_h = raw_h.sum(axis=2, keepdims=True)
    promo_share_store = np.where(st_sum_h > 0.0, raw_h / np.maximum(st_sum_h, 1e-6), 0.0).reshape(n_rows).astype(np.float32)

    uplift_tiled = np.tile(ser_uplift_shrunk, HORIZON)
    slope_tiled = np.tile(ser_slope_shrunk, HORIZON)
    fam_uplift_tiled = np.tile(fam_uplift, HORIZON)

    is_promo_d = df["is_promo"].to_numpy(dtype=np.float32)
    promo_diff_28 = df["promo_diff_origin28"].to_numpy(dtype=np.float32)
    log_promo_d = df["log_promo"].to_numpy(dtype=np.float32)
    promo_r28 = df["promo_roll28_mean"].to_numpy(dtype=np.float32)

    return {
        "promo_uplift_dm_shrunk": uplift_tiled,
        "promo_uplift_dm_fam": fam_uplift_tiled,
        "promo_slope_dm_shrunk": slope_tiled,
        "promo_pos_rate_365d": np.tile(promo_pos_rate_365d, HORIZON),
        "promo_expected_lift_dm_d": (uplift_tiled * is_promo_d).astype(np.float32),
        "promo_slope_lift_dm_d": (slope_tiled * promo_diff_28).astype(np.float32),
        "promo_prev1d": promo_prev1.reshape(n_rows),
        "promo_next1d": promo_next1.reshape(n_rows),
        "promo_diff_prev1d": promo_diff_prev1.reshape(n_rows),
        "promo_diff_next1d": promo_diff_next1.reshape(n_rows),
        "promo_run_len": run_len.reshape(n_rows),
        "promo_share_store_d": promo_share_store,
        "promo_rel_roll28": (log_promo_d - promo_r28).astype(np.float32),
    }


def build_origin_frame_v2b(
    cache: PanelCache,
    origin_date: pd.Timestamp | str,
    include_target: bool = False,
    meta: PanelCacheV2Meta | None = None,
    add_pooled_dow: bool = True,
    add_promo_response: bool = True,
    add_dom_lift: bool = True,
) -> pd.DataFrame:
    """Build strictly causal 28,512-row frame extending causal_v0 with v2b feature blocks."""
    base_df = build_origin_frame(cache, origin_date, include_target=include_target)
    if not (add_pooled_dow or add_promo_response or add_dom_lift):
        return base_df

    if meta is None:
        meta = PanelCacheV2Meta(cache)
    i0 = cache.date_to_idx[pd.Timestamp(origin_date)]

    extra_cols: dict[str, np.ndarray] = {}
    if add_pooled_dow:
        extra_cols.update(_add_pooled_dow_features(cache, meta, i0, base_df))
    if add_promo_response:
        extra_cols.update(_add_promo_response_v2b(cache, meta, i0, base_df))
    if add_dom_lift:
        extra_cols.update(_add_dom_lift_features(cache, meta, i0))

    return pd.concat([base_df, pd.DataFrame(extra_cols, index=base_df.index)], axis=1)
