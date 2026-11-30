"""Strictly causal, origin-anchored multi-horizon feature engine for Store Sales."""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
import pandas as pd

from store_sales.io import HORIZON, N_FAMILIES, N_SERIES, N_STORES

HOL_FEATURE_NAMES = [
    "hol_is_nat",
    "hol_is_reg",
    "hol_is_loc",
    "hol_is_transfer",
    "hol_is_additional",
    "hol_is_bridge",
    "hol_is_event",
    "hol_is_work_day",
    "hol_is_transferred_from",
    "hol_is_effective",
    "hol_n_events",
    "hol_eff_prev1d",
    "hol_eff_next1d",
    "hol_days_to_next_eff",
    "hol_days_since_last_eff",
]

CAT_FEATURES_GBDT = ["store_nbr", "family_idx", "city_idx", "state_idx", "type_idx", "cluster", "dow"]
CAT_FEATURES_CATBOOST = ["store_nbr", "family_idx", "dow", "h"]


@dataclass
class PanelCache:
    """Compact 2D daily calendar x series panel for ultra-fast causal feature extraction."""

    dates: pd.DatetimeIndex
    date_to_idx: dict[pd.Timestamp, int]
    stores: np.ndarray  # (54,) 1..54
    families: list[str]  # (33,) sorted
    store_to_idx: dict[int, int]
    fam_to_idx: dict[str, int]
    raw_sales_mat: np.ndarray  # (T, 1782) float32, NaN on missing dates & test
    store_open_mat: np.ndarray  # (T, 54) bool
    log_sales_open_mat: np.ndarray  # (T, 1782) float32, NaN where store closed or missing
    promo_mat: np.ndarray  # (T, 1782) float32, 0.0 on missing Dec 25 (no NaNs)
    tx_log_mat: np.ndarray  # (T, 54) float32, NaN where missing
    oil_ffill: np.ndarray  # (T,) float32, 2013-01-01 = NaN (strict causal ffill)
    hol_feats: np.ndarray  # (T, 54, 15) float32
    id_mat: np.ndarray  # (T, 1782) int64
    series_store_nbr: np.ndarray  # (1782,) int32
    series_store_idx: np.ndarray  # (1782,) int32
    series_fam_idx: np.ndarray  # (1782,) int32
    series_city_idx: np.ndarray  # (1782,) int32
    series_state_idx: np.ndarray  # (1782,) int32
    series_type_idx: np.ndarray  # (1782,) int32
    series_cluster: np.ndarray  # (1782,) int32
    state_fam_ids: np.ndarray  # (1782,) int32
    n_state_fam: int
    cal_features: dict[str, np.ndarray]  # precomputed deterministic date vectors of length T

    def clone(self) -> "PanelCache":
        """Deep copy mutable time-series arrays for canary leakage testing."""
        return PanelCache(
            dates=self.dates,
            date_to_idx=self.date_to_idx,
            stores=self.stores,
            families=self.families,
            store_to_idx=self.store_to_idx,
            fam_to_idx=self.fam_to_idx,
            raw_sales_mat=self.raw_sales_mat.copy(),
            store_open_mat=self.store_open_mat.copy(),
            log_sales_open_mat=self.log_sales_open_mat.copy(),
            promo_mat=self.promo_mat.copy(),
            tx_log_mat=self.tx_log_mat.copy(),
            oil_ffill=self.oil_ffill.copy(),
            hol_feats=self.hol_feats.copy(),
            id_mat=self.id_mat,
            series_store_nbr=self.series_store_nbr,
            series_store_idx=self.series_store_idx,
            series_fam_idx=self.series_fam_idx,
            series_city_idx=self.series_city_idx,
            series_state_idx=self.series_state_idx,
            series_type_idx=self.series_type_idx,
            series_cluster=self.series_cluster,
            state_fam_ids=self.state_fam_ids,
            n_state_fam=self.n_state_fam,
            cal_features=self.cal_features,
        )


def _nanmean_safe(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(arr, axis=axis).astype(np.float32)


def _nanstd_safe(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(arr, axis=axis).astype(np.float32)


def _nanmedian_safe(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(arr, axis=axis).astype(np.float32)


def _nanmax_safe(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(arr, axis=axis).astype(np.float32)


def _build_holiday_tensor(
    dates: pd.DatetimeIndex,
    stores_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
    store_to_idx: dict[int, int],
) -> np.ndarray:
    """Resolve holidays_events.csv to unique (date, store_nbr) orthogonal flags + proximity."""
    n_days = len(dates)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    feats = np.zeros((n_days, N_STORES, len(HOL_FEATURE_NAMES)), dtype=np.float32)

    city_to_stores: dict[str, list[int]] = {}
    state_to_stores: dict[str, list[int]] = {}
    for _, sr in stores_df.iterrows():
        s_idx = store_to_idx[int(sr["store_nbr"])]
        city_to_stores.setdefault(str(sr["city"]), []).append(s_idx)
        state_to_stores.setdefault(str(sr["state"]), []).append(s_idx)
    all_s_idx = list(range(N_STORES))

    for _, hr in holidays_df.iterrows():
        dt = hr["date"]
        if dt not in date_to_idx:
            continue
        di = date_to_idx[dt]
        loc = str(hr["locale"])
        lname = str(hr["locale_name"])
        if loc == "National":
            targets = all_s_idx
            loc_col = 0
        elif loc == "Regional":
            targets = state_to_stores.get(lname, [])
            loc_col = 1
        else:
            targets = city_to_stores.get(lname, [])
            loc_col = 2
        if not targets:
            continue

        htype = str(hr["type"])
        trans = bool(hr["transferred"])

        feats[di, targets, loc_col] = 1.0
        feats[di, targets, 10] += 1.0  # hol_n_events

        if trans:
            feats[di, targets, 8] = 1.0  # hol_is_transferred_from
        else:
            if htype == "Transfer":
                feats[di, targets, 3] = 1.0
            elif htype == "Additional":
                feats[di, targets, 4] = 1.0
            elif htype == "Bridge":
                feats[di, targets, 5] = 1.0
            elif htype == "Event":
                feats[di, targets, 6] = 1.0
            elif htype == "Work Day":
                feats[di, targets, 7] = 1.0

            if htype in ("Holiday", "Transfer", "Bridge"):
                feats[di, targets, 9] = 1.0  # hol_is_effective

    eff = feats[:, :, 9] > 0.5  # (T, 54)
    # Previous / next day effective holiday
    feats[1:, :, 11] = eff[:-1, :].astype(np.float32)
    feats[:-1, :, 12] = eff[1:, :].astype(np.float32)

    # Clipped [0, 30] days to next / since last effective holiday per store
    # Also scan pre/post holidays slightly outside window? holidays_events has 2012..2017-12-26!
    ext_dates = pd.date_range(dates[0] - pd.Timedelta(days=31), dates[-1] + pd.Timedelta(days=31), freq="D")
    ext_map = {d: i for i, d in enumerate(ext_dates)}
    ext_eff = np.zeros((len(ext_dates), N_STORES), dtype=bool)
    for _, hr in holidays_df.iterrows():
        dt = hr["date"]
        if dt in ext_map and (not bool(hr["transferred"])) and str(hr["type"]) in ("Holiday", "Transfer", "Bridge"):
            loc = str(hr["locale"])
            lname = str(hr["locale_name"])
            if loc == "National":
                targets = all_s_idx
            elif loc == "Regional":
                targets = state_to_stores.get(lname, [])
            else:
                targets = city_to_stores.get(lname, [])
            if targets:
                ext_eff[ext_map[dt], targets] = True

    offset = 31
    for s in range(N_STORES):
        hol_idxs = np.where(ext_eff[:, s])[0]
        if len(hol_idxs) == 0:
            feats[:, s, 13] = 30.0
            feats[:, s, 14] = 30.0
            continue
        query_idxs = np.arange(offset, offset + n_days)
        pos_next = np.searchsorted(hol_idxs, query_idxs, side="left")
        next_d = np.where(pos_next < len(hol_idxs), hol_idxs[np.minimum(pos_next, len(hol_idxs) - 1)] - query_idxs, 30)
        pos_prev = np.searchsorted(hol_idxs, query_idxs, side="right") - 1
        prev_d = np.where(pos_prev >= 0, query_idxs - hol_idxs[np.maximum(pos_prev, 0)], 30)
        feats[:, s, 13] = np.clip(next_d, 0, 30).astype(np.float32)
        feats[:, s, 14] = np.clip(prev_d, 0, 30).astype(np.float32)

    return feats


def _build_calendar_features(dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Deterministic calendar vectors for every date in dates."""
    dow = dates.day_of_week.to_numpy(dtype=np.int32)
    dom = dates.day.to_numpy(dtype=np.int32)
    month = dates.month.to_numpy(dtype=np.int32)
    doy = dates.day_of_year.to_numpy(dtype=np.int32)
    is_me = dates.is_month_end.astype(np.float32)
    days_in_m = dates.days_in_month.to_numpy(dtype=np.int32)

    # Days since last public-sector payday (15th or prev month-end) & days to next payday (15th or current month-end)
    days_since_pay = np.where(dom >= 15, dom - 15, dom).astype(np.float32)
    days_to_pay = np.where(dom <= 15, 15 - dom, days_in_m - dom).astype(np.float32)

    cal: dict[str, np.ndarray] = {
        "dow": dow,
        "is_weekend": (dow >= 5).astype(np.float32),
        "dom": dom.astype(np.float32),
        "is_month_end": is_me,
        "is_dom_1": (dom == 1).astype(np.float32),
        "is_dom_2": (dom == 2).astype(np.float32),
        "is_payday_15": (dom == 15).astype(np.float32),
        "days_since_payday": days_since_pay,
        "days_to_payday": days_to_pay,
        "month": month.astype(np.float32),
        "doy": doy.astype(np.float32),
    }
    angle = 2.0 * math.pi * doy.astype(np.float64) / 365.25
    for k in range(1, 5):
        cal[f"sin_{k}"] = np.sin(k * angle).astype(np.float32)
        cal[f"cos_{k}"] = np.cos(k * angle).astype(np.float32)
    return cal


def build_panel_cache(raw: dict[str, pd.DataFrame]) -> PanelCache:
    """Construct compact 2D calendar x series PanelCache from loaded raw tables."""
    train = raw["train"]
    test = raw["test"]
    stores_df = raw["stores"].sort_values("store_nbr").reset_index(drop=True)
    oil_df = raw["oil"]
    holidays_df = raw["holidays"]
    tx_df = raw["transactions"]

    dates = pd.date_range("2013-01-01", "2017-08-31", freq="D")
    date_to_idx = {d: i for i, d in enumerate(dates)}
    n_days = len(dates)

    stores = stores_df["store_nbr"].to_numpy(dtype=np.int32)
    store_to_idx = {int(s): i for i, s in enumerate(stores)}
    families = sorted(train["family"].unique().tolist())
    fam_to_idx = {f: i for i, f in enumerate(families)}

    raw_sales_mat = np.full((n_days, N_SERIES), np.nan, dtype=np.float32)
    promo_mat = np.zeros((n_days, N_SERIES), dtype=np.float32)  # Missing Dec 25 = 0.0 promo
    id_mat = np.full((n_days, N_SERIES), -1, dtype=np.int64)

    tr_di = train["date"].map(date_to_idx).to_numpy()
    tr_si = train["store_nbr"].map(store_to_idx).to_numpy()
    tr_fi = train["family"].map(fam_to_idx).to_numpy()
    tr_ser = tr_si * N_FAMILIES + tr_fi
    raw_sales_mat[tr_di, tr_ser] = train["sales"].to_numpy(dtype=np.float32)
    promo_mat[tr_di, tr_ser] = train["onpromotion"].to_numpy(dtype=np.float32)
    id_mat[tr_di, tr_ser] = train["id"].to_numpy(dtype=np.int64)

    te_di = test["date"].map(date_to_idx).to_numpy()
    te_si = test["store_nbr"].map(store_to_idx).to_numpy()
    te_fi = test["family"].map(fam_to_idx).to_numpy()
    te_ser = te_si * N_FAMILIES + te_fi
    promo_mat[te_di, te_ser] = test["onpromotion"].to_numpy(dtype=np.float32)
    id_mat[te_di, te_ser] = test["id"].to_numpy(dtype=np.int64)
    assert not np.isnan(promo_mat).any(), "NaN found in promo_mat after Dec 25 zero-fill"

    # Store open mask per (date, store_nbr): strictly > 0 total store sales on observed dates
    sales_3d = raw_sales_mat.reshape(n_days, N_STORES, N_FAMILIES)
    observed_day = ~np.all(np.isnan(sales_3d), axis=2)  # (T, 54)
    store_day_sum = np.nansum(sales_3d, axis=2)
    store_open_mat = observed_day & (store_day_sum > 0.0)

    store_open_rep = np.repeat(store_open_mat, N_FAMILIES, axis=1)
    log_sales_open_mat = np.where(store_open_rep, np.log1p(np.maximum(raw_sales_mat, 0.0)), np.nan).astype(np.float32)

    # Transactions (ends 2017-08-15)
    tx_log_mat = np.full((n_days, N_STORES), np.nan, dtype=np.float32)
    tx_di = tx_df["date"].map(date_to_idx).to_numpy()
    tx_si = tx_df["store_nbr"].map(store_to_idx).to_numpy()
    tx_log_mat[tx_di, tx_si] = np.log1p(tx_df["transactions"].to_numpy(dtype=np.float32))

    # Strict causal oil forward-fill (2013-01-01 stays NaN, zero backfill)
    oil_cal = pd.DataFrame({"date": dates}).merge(oil_df, on="date", how="left")
    oil_ffill = oil_cal["dcoilwtico"].ffill().to_numpy(dtype=np.float32)

    hol_feats = _build_holiday_tensor(dates, stores_df, holidays_df, store_to_idx)

    # Static metadata arrays per series (1,782)
    cities = {c: i for i, c in enumerate(sorted(stores_df["city"].unique().tolist()))}
    states = {s: i for i, s in enumerate(sorted(stores_df["state"].unique().tolist()))}
    types = {t: i for i, t in enumerate(sorted(stores_df["type"].unique().tolist()))}

    store_city = stores_df["city"].map(cities).to_numpy(dtype=np.int32)
    store_state = stores_df["state"].map(states).to_numpy(dtype=np.int32)
    store_type = stores_df["type"].map(types).to_numpy(dtype=np.int32)
    store_cluster = stores_df["cluster"].to_numpy(dtype=np.int32)

    series_store_idx = np.repeat(np.arange(N_STORES, dtype=np.int32), N_FAMILIES)
    series_fam_idx = np.tile(np.arange(N_FAMILIES, dtype=np.int32), N_STORES)
    series_store_nbr = stores[series_store_idx].astype(np.int32)
    series_city_idx = store_city[series_store_idx]
    series_state_idx = store_state[series_store_idx]
    series_type_idx = store_type[series_store_idx]
    series_cluster = store_cluster[series_store_idx]
    state_fam_ids = series_state_idx * N_FAMILIES + series_fam_idx
    n_state_fam = len(states) * N_FAMILIES

    return PanelCache(
        dates=dates,
        date_to_idx=date_to_idx,
        stores=stores,
        families=families,
        store_to_idx=store_to_idx,
        fam_to_idx=fam_to_idx,
        raw_sales_mat=raw_sales_mat,
        store_open_mat=store_open_mat,
        log_sales_open_mat=log_sales_open_mat,
        promo_mat=promo_mat,
        tx_log_mat=tx_log_mat,
        oil_ffill=oil_ffill,
        hol_feats=hol_feats,
        id_mat=id_mat,
        series_store_nbr=series_store_nbr,
        series_store_idx=series_store_idx,
        series_fam_idx=series_fam_idx,
        series_city_idx=series_city_idx,
        series_state_idx=series_state_idx,
        series_type_idx=series_type_idx,
        series_cluster=series_cluster,
        state_fam_ids=state_fam_ids,
        n_state_fam=n_state_fam,
        cal_features=_build_calendar_features(dates),
    )


def recompute_derived_cache_fields(cache: PanelCache) -> None:
    """Recompute store_open_mat and log_sales_open_mat after mutating raw_sales_mat (for canary tests)."""
    n_days = len(cache.dates)
    sales_3d = cache.raw_sales_mat.reshape(n_days, N_STORES, N_FAMILIES)
    observed_day = ~np.all(np.isnan(sales_3d), axis=2)
    store_day_sum = np.nansum(sales_3d, axis=2)
    cache.store_open_mat = observed_day & (store_day_sum > 0.0)
    store_open_rep = np.repeat(cache.store_open_mat, N_FAMILIES, axis=1)
    cache.log_sales_open_mat = np.where(
        store_open_rep, np.log1p(np.maximum(cache.raw_sales_mat, 0.0)), np.nan
    ).astype(np.float32)


def get_unopened_stores_at_origin(cache: PanelCache, origin_date: pd.Timestamp | str) -> set[int]:
    """Return set of store_nbrs with zero cumulative sales on d <= origin_date."""
    i0 = cache.date_to_idx[pd.Timestamp(origin_date)]
    any_open = cache.store_open_mat[: i0 + 1].any(axis=0)
    return set(cache.stores[~any_open].astype(int).tolist())


def _group_mean(values: np.ndarray, group_ids: np.ndarray, n_groups: int) -> np.ndarray:
    """Compute nan-ignoring group mean mapped back to length len(values)."""
    valid = ~np.isnan(values)
    sums = np.bincount(group_ids[valid], weights=values[valid], minlength=n_groups)
    cnts = np.bincount(group_ids[valid], minlength=n_groups)
    means = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    return means[group_ids].astype(np.float32)


def _compute_ewma(mat: np.ndarray, alpha: float) -> np.ndarray:
    """Causal EWMA over rows of mat ignoring NaNs."""
    state = np.full(mat.shape[1], np.nan, dtype=np.float32)
    for t in range(mat.shape[0]):
        row = mat[t]
        obs = ~np.isnan(row)
        init = obs & np.isnan(state)
        upd = obs & (~np.isnan(state))
        state[init] = row[init]
        state[upd] = alpha * row[upd] + (1.0 - alpha) * state[upd]
    return state


def build_origin_frame(
    cache: PanelCache,
    origin_date: pd.Timestamp | str,
    include_target: bool = False,
) -> pd.DataFrame:
    """Build strictly causal 28,512-row feature frame for h=1..16 after origin_date."""
    t0_dt = pd.Timestamp(origin_date)
    i0 = cache.date_to_idx[t0_dt]
    assert i0 >= 395, f"Origin {origin_date} too early for YoY history (idx={i0})"

    # STRICT CAUSAL SLICES (the ONLY history slices allowed!)
    log_hist = cache.log_sales_open_mat[: i0 + 1]  # <= t0
    raw_hist = cache.raw_sales_mat[: i0 + 1]  # <= t0
    open_hist = cache.store_open_mat[: i0 + 1]  # <= t0
    tx_hist = cache.tx_log_mat[: i0 + 1]  # <= t0
    promo_avail = cache.promo_mat[: i0 + HORIZON + 1]  # <= t0 + 16
    oil_avail = cache.oil_ffill[: i0 + HORIZON + 1]  # <= t0 + 16

    # --- 1. Origin-level stats (1,782,) ---
    last_1d = log_hist[i0].astype(np.float32)
    mean_7d = _nanmean_safe(log_hist[i0 - 6 : i0 + 1])
    mean_14d = _nanmean_safe(log_hist[i0 - 13 : i0 + 1])
    mean_28d = _nanmean_safe(log_hist[i0 - 27 : i0 + 1])
    mean_56d = _nanmean_safe(log_hist[i0 - 55 : i0 + 1])
    mean_91d = _nanmean_safe(log_hist[i0 - 90 : i0 + 1])
    std_14d = _nanstd_safe(log_hist[i0 - 13 : i0 + 1])
    std_28d = _nanstd_safe(log_hist[i0 - 27 : i0 + 1])
    median_28d = _nanmedian_safe(log_hist[i0 - 27 : i0 + 1])

    ewma_010 = _compute_ewma(log_hist[max(0, i0 - 180) : i0 + 1], 0.10)
    ewma_025 = _compute_ewma(log_hist[max(0, i0 - 180) : i0 + 1], 0.25)
    trend_7_28 = (mean_7d - mean_28d).astype(np.float32)
    trend_14_56 = (mean_14d - mean_56d).astype(np.float32)
    open_days_28d = np.repeat(open_hist[i0 - 27 : i0 + 1].sum(axis=0).astype(np.float32), N_FAMILIES)

    # Zero-state indicators from raw_hist
    def _zero_rate(win: int) -> np.ndarray:
        sub = raw_hist[max(0, i0 - win + 1) : i0 + 1]
        is_zero = np.where(np.isnan(sub), np.nan, (sub == 0.0).astype(np.float32))
        return _nanmean_safe(is_zero)

    zero_rate_14d = _zero_rate(14)
    zero_rate_28d = _zero_rate(28)
    zero_rate_90d = _zero_rate(90)
    zero_rate_180d = _zero_rate(180)

    # Days since last nonzero (look back up to 365 days)
    sub_nz = raw_hist[max(0, i0 - 364) : i0 + 1] > 0.0  # (W, 1782)
    rev_nz = sub_nz[::-1]
    any_nz_365 = rev_nz.any(axis=0)
    first_pos_back = np.argmax(rev_nz, axis=0).astype(np.float32)
    days_since_nz = np.where(any_nz_365, first_pos_back, 365.0).astype(np.float32)
    ever_nonzero = (_nanmax_safe(raw_hist, axis=0) > 0.0).astype(np.float32)
    max_log_90d = np.log1p(np.maximum(_nanmax_safe(raw_hist[max(0, i0 - 89) : i0 + 1], axis=0), 0.0)).astype(np.float32)

    # Origin promo stats (<= i0) & known h=1..16 window promo summary
    log_promo_avail = np.log1p(np.maximum(promo_avail, 0.0)).astype(np.float32)
    origin_28d_promo_mean = log_promo_avail[i0 - 27 : i0 + 1].mean(axis=0).astype(np.float32)
    window_promo_mean_h1_16 = log_promo_avail[i0 + 1 : i0 + HORIZON + 1].mean(axis=0).astype(np.float32)

    # Origin lagged transactions (54,) -> repeat to (1782,)
    tx_mean_7d_s = _nanmean_safe(tx_hist[i0 - 6 : i0 + 1])
    tx_mean_28d_s = _nanmean_safe(tx_hist[i0 - 27 : i0 + 1])
    tx_ratio_s = np.where(tx_mean_28d_s > 0.0, tx_mean_7d_s / np.maximum(tx_mean_28d_s, 1e-6), np.nan).astype(np.float32)
    tx_mean_7d = np.repeat(tx_mean_7d_s, N_FAMILIES)
    tx_mean_28d = np.repeat(tx_mean_28d_s, N_FAMILIES)
    tx_ratio_7_28 = np.repeat(tx_ratio_s, N_FAMILIES)

    # YoY origin 28d baseline (1 year prior to t0)
    yoy_origin_28d_mean = _nanmean_safe(log_hist[i0 - 364 - 27 : i0 - 364 + 1])

    # Precompute causal rolling promo & oil over promo_avail / oil_avail (<= i0 + 16)
    n_avail = len(promo_avail)
    promo_csum = np.vstack([np.zeros((1, N_SERIES), dtype=np.float32), np.cumsum(log_promo_avail, axis=0, dtype=np.float64)]).astype(np.float64)

    def _causal_roll_mean_promo(idx: int, w: int) -> np.ndarray:
        lo = max(0, idx - w + 1)
        return ((promo_csum[idx + 1] - promo_csum[lo]) / float(idx + 1 - lo)).astype(np.float32)

    # --- 2. Build 16 horizon slices (16 x 1,782 = 28,512 rows) ---
    n_rows = HORIZON * N_SERIES
    cols: dict[str, np.ndarray] = {}

    # Identifiers & static
    cols["id"] = cache.id_mat[i0 + 1 : i0 + HORIZON + 1].reshape(n_rows)
    cols["date"] = np.repeat(cache.dates[i0 + 1 : i0 + HORIZON + 1].to_numpy(), N_SERIES)
    cols["store_nbr"] = np.tile(cache.series_store_nbr, HORIZON)
    cols["family_idx"] = np.tile(cache.series_fam_idx, HORIZON)
    cols["city_idx"] = np.tile(cache.series_city_idx, HORIZON)
    cols["state_idx"] = np.tile(cache.series_state_idx, HORIZON)
    cols["type_idx"] = np.tile(cache.series_type_idx, HORIZON)
    cols["cluster"] = np.tile(cache.series_cluster, HORIZON)

    h_vec = np.repeat(np.arange(1, HORIZON + 1, dtype=np.float32), N_SERIES)
    cols["h"] = h_vec
    cols["same_dow_occ1_age"] = (7.0 * np.ceil(h_vec / 7.0)).astype(np.float32)

    # Calendar (from cache.cal_features[i0+1 : i0+17])
    for cname, cvec in cache.cal_features.items():
        cols[cname] = np.repeat(cvec[i0 + 1 : i0 + HORIZON + 1], N_SERIES)

    # Broadcast origin-level arrays across 16 horizons
    origin_map = {
        "last_1d": last_1d,
        "mean_7d": mean_7d,
        "mean_14d": mean_14d,
        "mean_28d": mean_28d,
        "mean_56d": mean_56d,
        "mean_91d": mean_91d,
        "std_14d": std_14d,
        "std_28d": std_28d,
        "median_28d": median_28d,
        "ewma_010": ewma_010,
        "ewma_025": ewma_025,
        "trend_7_28": trend_7_28,
        "trend_14_56": trend_14_56,
        "open_days_28d": open_days_28d,
        "zero_rate_14d": zero_rate_14d,
        "zero_rate_28d": zero_rate_28d,
        "zero_rate_90d": zero_rate_90d,
        "zero_rate_180d": zero_rate_180d,
        "days_since_nz": days_since_nz,
        "ever_nonzero": ever_nonzero,
        "max_log_90d": max_log_90d,
        "origin_28d_promo_mean": origin_28d_promo_mean,
        "window_promo_mean_h1_16": window_promo_mean_h1_16,
        "tx_mean_7d": tx_mean_7d,
        "tx_mean_28d": tx_mean_28d,
        "tx_ratio_7_28": tx_ratio_7_28,
    }
    for k, arr in origin_map.items():
        cols[k] = np.tile(arr, HORIZON)

    # Horizon-decay linear interaction terms (MINOR-1)
    cols["h_x_last1_diff28"] = (h_vec * (cols["last_1d"] - cols["mean_28d"])).astype(np.float32)
    cols["log1p_h_x_trend7_28"] = (np.log1p(h_vec) * cols["trend_7_28"]).astype(np.float32)

    # Horizon-dependent arrays (16, 1782)
    sd_1 = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    sd_2 = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    sd_3 = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    sd_4 = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    tx_sd4 = np.empty((HORIZON, N_SERIES), dtype=np.float32)

    lag_364 = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    yoy_w15 = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    has_yoy = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    yoy_lift_hier = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    yoy_lift_sf = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    yoy_lift_fam = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    lag364_sf_mean = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    lag364_fam_mean = np.empty((HORIZON, N_SERIES), dtype=np.float32)

    promo_raw = promo_avail[i0 + 1 : i0 + HORIZON + 1]
    promo_log = log_promo_avail[i0 + 1 : i0 + HORIZON + 1]
    promo_r7 = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    promo_r14 = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    promo_r28 = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    promo_lag7 = log_promo_avail[i0 + 1 - 7 : i0 + HORIZON + 1 - 7]
    store_tot_promo = np.empty((HORIZON, N_SERIES), dtype=np.float32)
    fam_tot_promo = np.empty((HORIZON, N_SERIES), dtype=np.float32)

    oil_d = oil_avail[i0 + 1 : i0 + HORIZON + 1]
    oil_r7 = np.empty(HORIZON, dtype=np.float32)
    oil_r28 = np.empty(HORIZON, dtype=np.float32)
    oil_diff28 = np.empty(HORIZON, dtype=np.float32)

    hol_block = np.empty((HORIZON, N_SERIES, len(HOL_FEATURE_NAMES)), dtype=np.float32)

    for hi in range(HORIZON):
        h = hi + 1
        idx_d = i0 + h
        # 4 most recent occurrences of target DOW strictly <= i0
        k1 = idx_d - 7 * ((h + 6) // 7)
        sd_1[hi] = log_hist[k1]
        sd_2[hi] = log_hist[k1 - 7]
        sd_3[hi] = log_hist[k1 - 14]
        sd_4[hi] = log_hist[k1 - 21]

        tx_4 = _nanmean_safe(tx_hist[[k1, k1 - 7, k1 - 14, k1 - 21]], axis=0)
        tx_sd4[hi] = np.repeat(tx_4, N_FAMILIES)

        # Open-store-masked YoY seasonal lift (d - 364 +- 7 <= t0 - 341)
        l364 = log_hist[idx_d - 364]
        w15 = _nanmean_safe(log_hist[idx_d - 364 - 7 : idx_d - 364 + 8], axis=0)
        lag_364[hi] = l364
        yoy_w15[hi] = w15
        has_yoy[hi] = (~np.isnan(w15)).astype(np.float32)

        ser_lift = (w15 - yoy_origin_28d_mean).astype(np.float32)
        sf_lift = _group_mean(ser_lift, cache.state_fam_ids, cache.n_state_fam)
        f_lift = _group_mean(ser_lift, cache.series_fam_idx, N_FAMILIES)
        yoy_lift_sf[hi] = sf_lift
        yoy_lift_fam[hi] = f_lift
        # Hierarchical fallback: series -> State x Family -> Family -> 0.0
        hlift = np.where(~np.isnan(ser_lift), ser_lift, np.where(~np.isnan(sf_lift), sf_lift, np.where(~np.isnan(f_lift), f_lift, 0.0)))
        yoy_lift_hier[hi] = hlift.astype(np.float32)

        lag364_sf_mean[hi] = _group_mean(l364, cache.state_fam_ids, cache.n_state_fam)
        lag364_fam_mean[hi] = _group_mean(l364, cache.series_fam_idx, N_FAMILIES)

        # Known future promo causal rolling stats up to idx_d
        promo_r7[hi] = _causal_roll_mean_promo(idx_d, 7)
        promo_r14[hi] = _causal_roll_mean_promo(idx_d, 14)
        promo_r28[hi] = _causal_roll_mean_promo(idx_d, 28)
        p_2d = promo_avail[idx_d].reshape(N_STORES, N_FAMILIES)
        s_tot = np.log1p(p_2d.sum(axis=1)).astype(np.float32)
        f_tot = np.log1p(p_2d.sum(axis=0)).astype(np.float32)
        store_tot_promo[hi] = np.repeat(s_tot, N_FAMILIES)
        fam_tot_promo[hi] = np.tile(f_tot, N_STORES)

        # Causal oil <= idx_d
        oil_r7[hi] = _nanmean_safe(oil_avail[idx_d - 6 : idx_d + 1])
        oil_r28[hi] = _nanmean_safe(oil_avail[idx_d - 27 : idx_d + 1])
        oil_diff28[hi] = np.float32(oil_avail[idx_d] - oil_avail[idx_d - 28])

        # Holidays (16, 54, 15) -> (16, 1782, 15)
        hol_block[hi] = np.repeat(cache.hol_feats[idx_d], N_FAMILIES, axis=0)

    # Aggregate same-DOW 4w stats
    sd_stack = np.stack([sd_1, sd_2, sd_3, sd_4], axis=0)  # (4, 16, 1782)
    sd_mean_4w = _nanmean_safe(sd_stack, axis=0)
    sd_std_4w = _nanstd_safe(sd_stack, axis=0)
    wts = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32)[:, None, None]
    valid_sd = ~np.isnan(sd_stack)
    w_sum = np.where(valid_sd, wts, 0.0).sum(axis=0)
    sd_wmean_4w = np.where(w_sum > 0, np.nansum(np.where(valid_sd, sd_stack * wts, 0.0), axis=0) / np.maximum(w_sum, 1e-6), np.nan).astype(np.float32)

    cols["same_dow_occ1"] = sd_1.reshape(n_rows)
    cols["same_dow_occ2"] = sd_2.reshape(n_rows)
    cols["same_dow_occ3"] = sd_3.reshape(n_rows)
    cols["same_dow_occ4"] = sd_4.reshape(n_rows)
    cols["same_dow_mean_4w"] = sd_mean_4w.reshape(n_rows)
    cols["same_dow_wmean_4w"] = sd_wmean_4w.reshape(n_rows)
    cols["same_dow_std_4w"] = sd_std_4w.reshape(n_rows)
    cols["same_dow_diff_28d"] = (sd_mean_4w.reshape(n_rows) - cols["mean_28d"]).astype(np.float32)
    cols["tx_same_dow_4w"] = tx_sd4.reshape(n_rows)

    cols["lag_364"] = lag_364.reshape(n_rows)
    cols["yoy_win15_mean"] = yoy_w15.reshape(n_rows)
    cols["has_series_yoy"] = has_yoy.reshape(n_rows)
    cols["yoy_lift_sf"] = yoy_lift_sf.reshape(n_rows)
    cols["yoy_lift_fam"] = yoy_lift_fam.reshape(n_rows)
    cols["yoy_lift_hier"] = yoy_lift_hier.reshape(n_rows)
    cols["lag_364_sf_mean"] = lag364_sf_mean.reshape(n_rows)
    cols["lag_364_fam_mean"] = lag364_fam_mean.reshape(n_rows)

    cols["onpromotion"] = promo_raw.reshape(n_rows)
    cols["log_promo"] = promo_log.reshape(n_rows)
    cols["is_promo"] = (promo_raw.reshape(n_rows) > 0.0).astype(np.float32)
    cols["promo_roll7_mean"] = promo_r7.reshape(n_rows)
    cols["promo_roll14_mean"] = promo_r14.reshape(n_rows)
    cols["promo_roll28_mean"] = promo_r28.reshape(n_rows)
    cols["promo_diff_origin28"] = (cols["log_promo"] - cols["origin_28d_promo_mean"]).astype(np.float32)
    cols["promo_lag_7"] = promo_lag7.reshape(n_rows)
    cols["store_total_log_promo_d"] = store_tot_promo.reshape(n_rows)
    cols["family_total_log_promo_d"] = fam_tot_promo.reshape(n_rows)

    cols["oil_ffill"] = np.repeat(oil_d, N_SERIES).astype(np.float32)
    cols["oil_roll7"] = np.repeat(oil_r7, N_SERIES).astype(np.float32)
    cols["oil_roll28"] = np.repeat(oil_r28, N_SERIES).astype(np.float32)
    cols["oil_diff_28d"] = np.repeat(oil_diff28, N_SERIES).astype(np.float32)

    hol_flat = hol_block.reshape(n_rows, len(HOL_FEATURE_NAMES))
    for j, hname in enumerate(HOL_FEATURE_NAMES):
        cols[hname] = hol_flat[:, j]

    if include_target:
        raw_y = cache.raw_sales_mat[i0 + 1 : i0 + HORIZON + 1].reshape(n_rows)
        cols["sales"] = raw_y
        cols["true_log"] = np.log1p(np.maximum(raw_y, 0.0)).astype(np.float32)
        cols["target_store_open"] = np.repeat(cache.store_open_mat[i0 + 1 : i0 + HORIZON + 1], N_FAMILIES, axis=1).reshape(n_rows)

    return pd.DataFrame(cols)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered model feature columns (excluding identifiers and targets)."""
    exclude = {"id", "date", "sales", "true_log", "target_store_open"}
    return [c for c in df.columns if c not in exclude]


def build_training_panel(
    cache: PanelCache,
    eval_origin_date: pd.Timestamp | str,
    train_start: str = "2015-07-01",
    stride: int = 7,
    drop_closed_targets: bool = True,
) -> pd.DataFrame:
    """Build strictly causal origin-anchored training panel with all targets <= eval_origin_date."""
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
        df_o = build_origin_frame(cache, t0_tr, include_target=True)
        if drop_closed_targets:
            df_o = df_o[df_o["target_store_open"]]
        # Drop any missing calendar targets (Dec 25) just in case
        df_o = df_o[df_o["true_log"].notna()]
        frames.append(df_o)

    panel = pd.concat(frames, ignore_index=True)
    assert pd.to_datetime(panel["date"]).max() <= eval_t0, "LEAKAGE: training target exceeded eval_origin_date!"
    return panel
