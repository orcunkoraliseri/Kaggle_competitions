"""Phase 3B enhanced strictly causal feature engine (causal_v1/v2/v3).

Wraps causal_v0 (features.build_origin_frame) without altering it, adding three
independently toggleable, vectorized, strictly causal feature blocks from
SECOND_OPINION_REVIEW.md:
  1. add_pooled_dow     (Exp 2): 13w/26w series, store, family, store_type x family,
                                 and cluster x family weekday profiles & levels,
                                 hierarchical trends, series share of store, and
                                 shrunk 13w weekday residual baseline.
  2. add_promo_response (Exp 3): trailing-365d EB-shrunk causal promo uplift &
                                 log-promo slope per series/family (<= t0), plus
                                 strictly <= t0+16 within-window promo shape
                                 (prev1d, next1d=NaN at h=16, run length, store share).
  3. add_dom_lift       (Exp 6): trailing-365d month-demeaned causal month-end /
                                 payday x (series, family, store, type x family) lifts.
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
from store_sales.io import HORIZON, N_FAMILIES, N_SERIES, N_STORES


def _compute_dom_buckets(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dom_bucket[T], days_to_month_end[T], ym_id[T]) deterministically from calendar dates."""
    dom = dates.day.to_numpy(dtype=np.int32)
    dim = dates.days_in_month.to_numpy(dtype=np.int32)
    d_to_me = (dim - dom).astype(np.int32)
    ym_id = (dates.year.to_numpy(dtype=np.int32) * 12 + dates.month.to_numpy(dtype=np.int32)).astype(np.int32)

    b = np.full(len(dates), 7, dtype=np.int32)
    b[dom == 14] = 6
    b[dom == 17] = 6
    b[dom == 16] = 5
    b[dom == 15] = 4
    b[dom == 2] = 3
    b[dom == 1] = 2
    b[d_to_me == 1] = 1
    b[d_to_me == 0] = 0
    return b, d_to_me.astype(np.float32), ym_id


class PanelCacheV2Meta:
    """Deterministic calendar & group-index helpers attached alongside PanelCache."""

    def __init__(self, cache: PanelCache) -> None:
        self.dom_bucket, self.days_to_month_end, self.ym_id = _compute_dom_buckets(cache.dates)
        self.dow_vec = cache.cal_features["dow"].astype(np.int32)
        self.n_types = int(cache.series_type_idx.max()) + 1
        self.type_fam_ids = (cache.series_type_idx * N_FAMILIES + cache.series_fam_idx).astype(np.int32)
        self.n_type_fam = self.n_types * N_FAMILIES

        # Map clusters cleanly to 0..n_clusters-1
        uniq_c = sorted(np.unique(cache.series_cluster).tolist())
        c_map = {c: i for i, c in enumerate(uniq_c)}
        c_idx = np.array([c_map[int(c)] for c in cache.series_cluster], dtype=np.int32)
        self.cluster_fam_ids = (c_idx * N_FAMILIES + cache.series_fam_idx).astype(np.int32)
        self.n_cluster_fam = len(uniq_c) * N_FAMILIES


def _add_pooled_dow_features(
    cache: PanelCache,
    meta: PanelCacheV2Meta,
    i0: int,
    df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Exp 2: 13w/26w pooled weekday profiles, hierarchical levels/trends, and share of store."""
    log_hist = cache.log_sales_open_mat[: i0 + 1]  # strictly <= t0
    raw_hist = cache.raw_sales_mat[: i0 + 1]       # strictly <= t0
    open_hist = cache.store_open_mat[: i0 + 1]     # strictly <= t0
    dow_hist = meta.dow_vec[: i0 + 1]
    n_rows = HORIZON * N_SERIES

    # 13w (91d) and 26w (182d) windows strictly <= i0
    lo91 = max(0, i0 - 90)
    lo182 = max(0, i0 - 181)
    win91 = log_hist[lo91 : i0 + 1]
    dow91 = dow_hist[lo91 : i0 + 1]
    win182 = log_hist[lo182 : i0 + 1]
    dow182 = dow_hist[lo182 : i0 + 1]

    mean_91d = _nanmean_safe(win91, axis=0)
    mean_182d = _nanmean_safe(win182, axis=0)

    # Per-weekday profiles (7, 1782)
    ser_prof_13w = np.full((7, N_SERIES), np.nan, dtype=np.float32)
    ser_cnt_13w = np.zeros((7, N_SERIES), dtype=np.float32)
    ser_prof_26w = np.full((7, N_SERIES), np.nan, dtype=np.float32)
    store_prof_13w = np.full((7, N_SERIES), np.nan, dtype=np.float32)
    store_prof_26w = np.full((7, N_SERIES), np.nan, dtype=np.float32)
    fam_prof_13w = np.full((7, N_SERIES), np.nan, dtype=np.float32)
    fam_prof_26w = np.full((7, N_SERIES), np.nan, dtype=np.float32)
    tf_prof_26w = np.full((7, N_SERIES), np.nan, dtype=np.float32)
    cf_prof_26w = np.full((7, N_SERIES), np.nan, dtype=np.float32)

    for w in range(7):
        sub91 = win91[dow91 == w]
        sub182 = win182[dow182 == w]
        if len(sub91) > 0:
            cnt91 = np.sum(~np.isnan(sub91), axis=0).astype(np.float32)
            ser_cnt_13w[w] = cnt91
            p13 = (_nanmean_safe(sub91, axis=0) - mean_91d).astype(np.float32)
            ser_prof_13w[w] = p13
            store_prof_13w[w] = _group_mean(p13, cache.series_store_idx, N_STORES)
            fam_prof_13w[w] = _group_mean(p13, cache.series_fam_idx, N_FAMILIES)
        if len(sub182) > 0:
            p26 = (_nanmean_safe(sub182, axis=0) - mean_182d).astype(np.float32)
            ser_prof_26w[w] = p26
            store_prof_26w[w] = _group_mean(p26, cache.series_store_idx, N_STORES)
            fam_prof_26w[w] = _group_mean(p26, cache.series_fam_idx, N_FAMILIES)
            tf_prof_26w[w] = _group_mean(p26, meta.type_fam_ids, meta.n_type_fam)
            cf_prof_26w[w] = _group_mean(p26, meta.cluster_fam_ids, meta.n_cluster_fam)

    # EB-shrunk series weekday profile: shrink 13w toward type x fam 26w -> fam 26w -> 0.0
    prior_prof = np.where(
        ~np.isnan(tf_prof_26w),
        tf_prof_26w,
        np.where(~np.isnan(fam_prof_26w), fam_prof_26w, 0.0),
    ).astype(np.float32)
    alpha13 = ser_cnt_13w / (ser_cnt_13w + 5.0)
    ser_prof_shrunk = np.where(
        ~np.isnan(ser_prof_13w),
        alpha13 * ser_prof_13w + (1.0 - alpha13) * prior_prof,
        prior_prof,
    ).astype(np.float32)

    # Index weekday profiles for the 16 horizon days
    h_dows = meta.dow_vec[i0 + 1 : i0 + HORIZON + 1]  # (16,)
    out: dict[str, np.ndarray] = {
        "mean_182d": np.tile(mean_182d, HORIZON),
        "ser_dow_prof_13w": ser_prof_13w[h_dows].reshape(n_rows),
        "ser_dow_prof_26w": ser_prof_26w[h_dows].reshape(n_rows),
        "ser_dow_prof_shrunk": ser_prof_shrunk[h_dows].reshape(n_rows),
        "store_dow_prof_13w": store_prof_13w[h_dows].reshape(n_rows),
        "store_dow_prof_26w": store_prof_26w[h_dows].reshape(n_rows),
        "fam_dow_prof_13w": fam_prof_13w[h_dows].reshape(n_rows),
        "fam_dow_prof_26w": fam_prof_26w[h_dows].reshape(n_rows),
        "type_fam_dow_prof_26w": tf_prof_26w[h_dows].reshape(n_rows),
        "cluster_fam_dow_prof_26w": cf_prof_26w[h_dows].reshape(n_rows),
    }

    # Causal shrunk weekday level prediction (also usable as residual baseline b2_13w)
    level_91_dow = (np.tile(mean_91d, HORIZON) + out["ser_dow_prof_shrunk"]).astype(np.float32)
    sdw4 = df["same_dow_wmean_4w"].to_numpy(dtype=np.float32)
    m28_full = df["mean_28d"].to_numpy(dtype=np.float32)
    base_fb = np.where(np.isfinite(level_91_dow), level_91_dow, np.where(np.isfinite(m28_full), m28_full, 0.0))
    shrunk_dow_level = np.where(
        np.isfinite(sdw4) & np.isfinite(level_91_dow),
        0.5 * sdw4 + 0.5 * level_91_dow,
        base_fb,
    ).astype(np.float32)
    out["shrunk_dow_level_13w"] = shrunk_dow_level

    # Hierarchical recent levels & trends (<= t0)
    m7 = _nanmean_safe(log_hist[i0 - 6 : i0 + 1], axis=0)
    m28 = _nanmean_safe(log_hist[i0 - 27 : i0 + 1], axis=0)
    m91 = mean_91d

    st_7 = _group_mean(m7, cache.series_store_idx, N_STORES)
    st_28 = _group_mean(m28, cache.series_store_idx, N_STORES)
    st_91 = _group_mean(m91, cache.series_store_idx, N_STORES)
    fam_7 = _group_mean(m7, cache.series_fam_idx, N_FAMILIES)
    fam_28 = _group_mean(m28, cache.series_fam_idx, N_FAMILIES)
    fam_91 = _group_mean(m91, cache.series_fam_idx, N_FAMILIES)
    sf_7 = _group_mean(m7, cache.state_fam_ids, cache.n_state_fam)
    sf_28 = _group_mean(m28, cache.state_fam_ids, cache.n_state_fam)
    tf_28 = _group_mean(m28, meta.type_fam_ids, meta.n_type_fam)
    tf_7 = _group_mean(m7, meta.type_fam_ids, meta.n_type_fam)

    # Raw sales share of store over trailing 28 open days
    raw28 = raw_hist[i0 - 27 : i0 + 1]
    open28_rep = np.repeat(open_hist[i0 - 27 : i0 + 1], N_FAMILIES, axis=1)
    raw28_open = np.where(open28_rep, np.maximum(np.nan_to_num(raw28, nan=0.0), 0.0), 0.0)
    ser_sum28 = raw28_open.sum(axis=0).astype(np.float64)  # (1782,)
    store_sum28 = np.repeat(ser_sum28.reshape(N_STORES, N_FAMILIES).sum(axis=1), N_FAMILIES)
    share_store_28d = np.where(store_sum28 > 0.0, ser_sum28 / np.maximum(store_sum28, 1e-6), 0.0).astype(np.float32)

    hier_origin = {
        "store_mean_7d": st_7,
        "store_mean_28d": st_28,
        "store_mean_91d": st_91,
        "store_trend_7_28": (st_7 - st_28).astype(np.float32),
        "store_trend_28_91": (st_28 - st_91).astype(np.float32),
        "fam_mean_7d": fam_7,
        "fam_mean_28d": fam_28,
        "fam_mean_91d": fam_91,
        "fam_trend_7_28": (fam_7 - fam_28).astype(np.float32),
        "fam_trend_28_91": (fam_28 - fam_91).astype(np.float32),
        "state_fam_mean_7d": sf_7,
        "state_fam_mean_28d": sf_28,
        "state_fam_trend_7_28": (sf_7 - sf_28).astype(np.float32),
        "type_fam_mean_28d": tf_28,
        "type_fam_trend_7_28": (tf_7 - tf_28).astype(np.float32),
        "series_diff_store_28d": (m28 - st_28).astype(np.float32),
        "series_diff_fam_28d": (m28 - fam_28).astype(np.float32),
        "series_share_store_28d": share_store_28d,
    }
    for k, arr in hier_origin.items():
        out[k] = np.tile(arr, HORIZON)
    return out


def _add_promo_response_features(
    cache: PanelCache,
    i0: int,
    df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Exp 3: Strictly causal promo response (<= t0) & within-window promo shape (<= t0 + 16)."""
    log_hist = cache.log_sales_open_mat[: i0 + 1]         # strictly <= t0
    promo_hist = cache.promo_mat[: i0 + 1]                # strictly <= t0
    promo_avail = cache.promo_mat[: i0 + HORIZON + 1]     # strictly <= t0 + 16
    log_promo_avail = np.log1p(np.maximum(promo_avail, 0.0)).astype(np.float32)
    n_rows = HORIZON * N_SERIES

    # Trailing 365d causal promo uplift & continuous log-promo slope (strictly <= t0)
    lo = max(0, i0 - 364)
    z_sub = log_hist[lo : i0 + 1]
    p_sub = promo_hist[lo : i0 + 1]
    lp_sub = np.log1p(np.maximum(p_sub, 0.0)).astype(np.float32)

    valid = ~np.isnan(z_sub)
    z_clean = np.where(valid, z_sub, 0.0).astype(np.float64)
    lp_clean = np.where(valid, lp_sub, 0.0).astype(np.float64)

    m_pos = valid & (p_sub > 0.0)
    m_zero = valid & (p_sub == 0.0)
    n_pos = m_pos.sum(axis=0).astype(np.float64)
    n_zero = m_zero.sum(axis=0).astype(np.float64)
    n_tot = np.maximum(n_pos + n_zero, 1.0)

    mean_pos = np.where(n_pos > 0, (z_clean * m_pos).sum(axis=0) / np.maximum(n_pos, 1.0), np.nan)
    mean_zero = np.where(n_zero > 0, (z_clean * m_zero).sum(axis=0) / np.maximum(n_zero, 1.0), np.nan)
    raw_uplift = np.where((n_pos >= 1) & (n_zero >= 1), mean_pos - mean_zero, np.nan).astype(np.float32)

    fam_uplift = _group_mean(raw_uplift, cache.series_fam_idx, N_FAMILIES)
    fam_uplift = np.where(np.isnan(fam_uplift), 0.0, fam_uplift).astype(np.float32)
    eff_n = np.minimum(n_pos, n_zero).astype(np.float32)
    eb_w = eff_n / (eff_n + 10.0)
    ser_uplift_shrunk = np.where(
        np.isfinite(raw_uplift),
        eb_w * raw_uplift + (1.0 - eb_w) * fam_uplift,
        fam_uplift,
    ).astype(np.float32)

    # Regularized OLS slope cov(z, log1p(promo)) / (var(log1p(promo)) + 0.25) over trailing 365d <= t0
    z_mean = (z_clean.sum(axis=0) / n_tot)[None, :]
    lp_mean = (lp_clean.sum(axis=0) / n_tot)[None, :]
    dz = np.where(valid, z_clean - z_mean, 0.0)
    dlp = np.where(valid, lp_clean - lp_mean, 0.0)
    cov_z_lp = (dz * dlp).sum(axis=0) / n_tot
    var_lp = (dlp * dlp).sum(axis=0) / n_tot
    raw_slope = np.where(var_lp > 1e-4, cov_z_lp / (var_lp + 0.25), np.nan).astype(np.float32)
    fam_slope = _group_mean(raw_slope, cache.series_fam_idx, N_FAMILIES)
    fam_slope = np.where(np.isnan(fam_slope), 0.0, fam_slope).astype(np.float32)
    slope_w = (n_pos / (n_pos + 15.0)).astype(np.float32)
    ser_slope_shrunk = np.where(
        np.isfinite(raw_slope),
        slope_w * raw_slope + (1.0 - slope_w) * fam_slope,
        fam_slope,
    ).astype(np.float32)

    promo_pos_rate_365d = (n_pos / n_tot).astype(np.float32)

    # Within-window promo shape (STRICTLY <= i0 + HORIZON!)
    promo_prev1 = log_promo_avail[i0 : i0 + HORIZON].copy()  # indices i0..i0+15 (always <= t0+15)
    promo_next1 = np.full((HORIZON, N_SERIES), np.nan, dtype=np.float32)
    promo_next1[:-1] = log_promo_avail[i0 + 2 : i0 + HORIZON + 1]  # h=1..15 read i0+2..i0+16; h=16 stays NaN!

    promo_cur = log_promo_avail[i0 + 1 : i0 + HORIZON + 1]
    promo_diff_prev1 = (promo_cur - promo_prev1).astype(np.float32)
    promo_diff_next1 = (promo_cur - promo_next1).astype(np.float32)

    # Causal consecutive promo run length ending at each horizon day (capped at 30)
    # Scan backwards at most 30 days strictly within promo_avail[: i0 + HORIZON + 1]
    run_len = np.zeros((HORIZON, N_SERIES), dtype=np.float32)
    p_tail = (promo_avail[max(0, i0 + 1 - 30) : i0 + HORIZON + 1] > 0.0)
    offset_h = p_tail.shape[0] - HORIZON
    cur_run = np.zeros(N_SERIES, dtype=np.float32)
    for t in range(p_tail.shape[0]):
        cur_run = np.where(p_tail[t], np.minimum(cur_run + 1.0, 30.0), 0.0)
        if t >= offset_h:
            run_len[t - offset_h] = cur_run

    # Series share of store raw promo count on day d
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
        "promo_uplift_shrunk": uplift_tiled,
        "promo_uplift_fam": fam_uplift_tiled,
        "promo_slope_shrunk": slope_tiled,
        "promo_pos_rate_365d": np.tile(promo_pos_rate_365d, HORIZON),
        "promo_expected_lift_d": (uplift_tiled * is_promo_d).astype(np.float32),
        "promo_slope_lift_d": (slope_tiled * promo_diff_28).astype(np.float32),
        "promo_prev1d": promo_prev1.reshape(n_rows),
        "promo_next1d": promo_next1.reshape(n_rows),
        "promo_diff_prev1d": promo_diff_prev1.reshape(n_rows),
        "promo_diff_next1d": promo_diff_next1.reshape(n_rows),
        "promo_run_len": run_len.reshape(n_rows),
        "promo_share_store_d": promo_share_store,
        "promo_rel_roll28": (log_promo_d - promo_r28).astype(np.float32),
    }


def _add_dom_lift_features(
    cache: PanelCache,
    meta: PanelCacheV2Meta,
    i0: int,
) -> dict[str, np.ndarray]:
    """Exp 6: Trailing-365d month-demeaned causal payday & month-end x family/store lifts (<= t0)."""
    log_hist = cache.log_sales_open_mat[: i0 + 1]  # strictly <= t0
    lo = max(0, i0 - 364)
    z_sub = log_hist[lo : i0 + 1]  # (W, 1782)
    ym_sub = meta.ym_id[lo : i0 + 1]
    b_sub = meta.dom_bucket[lo : i0 + 1]
    n_rows = HORIZON * N_SERIES

    # Demean each series within each calendar month inside trailing 365d <= t0
    z_dm = np.full_like(z_sub, np.nan, dtype=np.float32)
    for ym in np.unique(ym_sub):
        m = (ym_sub == ym)
        m_mean = _nanmean_safe(z_sub[m], axis=0)
        z_dm[m] = (z_sub[m] - m_mean[None, :]).astype(np.float32)

    n_buckets = 8
    ser_b = np.full((n_buckets, N_SERIES), np.nan, dtype=np.float32)
    cnt_b = np.zeros((n_buckets, N_SERIES), dtype=np.float32)
    fam_b = np.full((n_buckets, N_SERIES), np.nan, dtype=np.float32)
    store_b = np.full((n_buckets, N_SERIES), np.nan, dtype=np.float32)
    tf_b = np.full((n_buckets, N_SERIES), np.nan, dtype=np.float32)

    for bk in range(n_buckets):
        sub = z_dm[b_sub == bk]
        if len(sub) > 0:
            cnt_b[bk] = np.sum(~np.isnan(sub), axis=0).astype(np.float32)
            sb = _nanmean_safe(sub, axis=0)
            ser_b[bk] = sb
            fam_b[bk] = _group_mean(sb, cache.series_fam_idx, N_FAMILIES)
            store_b[bk] = _group_mean(sb, cache.series_store_idx, N_STORES)
            tf_b[bk] = _group_mean(sb, meta.type_fam_ids, meta.n_type_fam)

    prior_b = np.where(~np.isnan(fam_b), fam_b, 0.0).astype(np.float32)
    eb_w = cnt_b / (cnt_b + 8.0)
    ser_b_shrunk = np.where(~np.isnan(ser_b), eb_w * ser_b + (1.0 - eb_w) * prior_b, prior_b).astype(np.float32)

    h_buckets = meta.dom_bucket[i0 + 1 : i0 + HORIZON + 1]  # (16,)
    h_d2me = meta.days_to_month_end[i0 + 1 : i0 + HORIZON + 1]  # (16,)

    return {
        "days_to_month_end": np.repeat(h_d2me, N_SERIES).astype(np.float32),
        "dom_bucket": np.repeat(h_buckets, N_SERIES).astype(np.float32),
        "dom_lift_fam": fam_b[h_buckets].reshape(n_rows),
        "dom_lift_store": store_b[h_buckets].reshape(n_rows),
        "dom_lift_type_fam": tf_b[h_buckets].reshape(n_rows),
        "dom_lift_ser_shrunk": ser_b_shrunk[h_buckets].reshape(n_rows),
    }


def build_origin_frame_v2(
    cache: PanelCache,
    origin_date: pd.Timestamp | str,
    include_target: bool = False,
    meta: PanelCacheV2Meta | None = None,
    add_pooled_dow: bool = True,
    add_promo_response: bool = True,
    add_dom_lift: bool = True,
) -> pd.DataFrame:
    """Build strictly causal 28,512-row frame extending causal_v0 with Phase 3B feature blocks."""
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
        extra_cols.update(_add_promo_response_features(cache, i0, base_df))
    if add_dom_lift:
        extra_cols.update(_add_dom_lift_features(cache, meta, i0))

    extra_df = pd.DataFrame(extra_cols, index=base_df.index)
    return pd.concat([base_df, extra_df], axis=1)


def build_training_panel_v2(
    cache: PanelCache,
    eval_origin_date: pd.Timestamp | str,
    train_start: str = "2015-07-01",
    stride: int = 7,
    drop_closed_targets: bool = True,
    meta: PanelCacheV2Meta | None = None,
    add_pooled_dow: bool = True,
    add_promo_response: bool = True,
    add_dom_lift: bool = True,
) -> pd.DataFrame:
    """Build strictly causal v2 origin-anchored training panel (all targets <= eval_origin_date)."""
    if meta is None:
        meta = PanelCacheV2Meta(cache)
    eval_t0 = pd.Timestamp(eval_origin_date)
    start_dt = pd.Timestamp(train_start)
    last_train_t0 = eval_t0 - pd.Timedelta(days=HORIZON)

    origins = []
    cur = last_train_t0
    while cur >= start_dt:
        origins.append(cur)
        cur -= pd.Timedelta(days=stride)
    origins.reverse()

    frames = []
    for t0_tr in origins:
        df_o = build_origin_frame_v2(
            cache,
            t0_tr,
            include_target=True,
            meta=meta,
            add_pooled_dow=add_pooled_dow,
            add_promo_response=add_promo_response,
            add_dom_lift=add_dom_lift,
        )
        if drop_closed_targets:
            df_o = df_o[df_o["target_store_open"]]
        df_o = df_o[df_o["true_log"].notna()]
        frames.append(df_o)

    panel = pd.concat(frames, ignore_index=True)
    assert pd.to_datetime(panel["date"]).max() <= eval_t0, "LEAKAGE: training target exceeded eval_origin_date!"
    return panel
