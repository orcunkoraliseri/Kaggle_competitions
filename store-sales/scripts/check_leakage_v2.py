"""3-part causal leakage canary test for Phase 3B features_v2 (Exp 2 + Exp 3 + Exp 6)."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd

from store_sales.features import (
    build_panel_cache,
    get_feature_columns,
    recompute_derived_cache_fields,
)
from store_sales.features_v2 import (
    PanelCacheV2Meta,
    build_origin_frame_v2,
    build_training_panel_v2,
)
from store_sales.io import HORIZON, load_raw_data


def _assert_frames_bit_identical(df_a: pd.DataFrame, df_b: pd.DataFrame, label: str) -> None:
    cols = get_feature_columns(df_a)
    assert cols == get_feature_columns(df_b), f"{label}: column mismatch"
    assert len(df_a) == len(df_b), f"{label}: row count mismatch ({len(df_a)} vs {len(df_b)})"
    for c in cols:
        a = df_a[c].to_numpy()
        b = df_b[c].to_numpy()
        if np.issubdtype(a.dtype, np.floating):
            eq = np.array_equal(a, b, equal_nan=True)
        else:
            eq = np.array_equal(a, b)
        if not eq:
            max_diff = np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))
            raise AssertionError(f"LEAKAGE DETECTED in {label} column '{c}' (max_diff={max_diff})")


def run_canary_v2() -> None:
    t0_wall = time.perf_counter()
    raw = load_raw_data()
    cache = build_panel_cache(raw)
    meta = PanelCacheV2Meta(cache)

    eval_origin = "2017-03-15"  # conf_02 (has plenty of future data after t0+16!)
    i0 = cache.date_to_idx[pd.Timestamp(eval_origin)]

    t_b = time.perf_counter()
    x_eval_clean = build_origin_frame_v2(cache, eval_origin, include_target=False, meta=meta)
    dt_frame = time.perf_counter() - t_b
    feat_cols = get_feature_columns(x_eval_clean)
    print(f"[v2] Built 28,512-row frame with {len(feat_cols)} features in {dt_frame*1000:.1f} ms")

    # Verify h=16 promo_next1d is strictly 100% NaN
    h16_next = x_eval_clean.loc[x_eval_clean["h"] == 16, "promo_next1d"]
    assert h16_next.isna().all(), "LEAKAGE RISK: promo_next1d must be NaN at h=16!"

    # PART 1: Mutate sales/tx > t0 AND promo/oil > t0 + 16 -> X_eval(t0) must be bit-identical
    c1 = cache.clone()
    rng = np.random.default_rng(12345)
    c1.raw_sales_mat[i0 + 1 :] = rng.uniform(0.0, 50000.0, size=c1.raw_sales_mat[i0 + 1 :].shape).astype(np.float32)
    recompute_derived_cache_fields(c1)
    c1.tx_log_mat[i0 + 1 :] = rng.uniform(0.0, 12.0, size=c1.tx_log_mat[i0 + 1 :].shape).astype(np.float32)
    c1.promo_mat[i0 + HORIZON + 1 :] = rng.uniform(0.0, 500.0, size=c1.promo_mat[i0 + HORIZON + 1 :].shape).astype(np.float32)
    c1.oil_ffill[i0 + HORIZON + 1 :] = rng.uniform(10.0, 200.0, size=c1.oil_ffill[i0 + HORIZON + 1 :].shape).astype(np.float32)

    x_eval_mut = build_origin_frame_v2(c1, eval_origin, include_target=False, meta=meta)
    _assert_frames_bit_identical(x_eval_clean, x_eval_mut, "PART-1 X_eval(t0)")
    print("[PASS] PART 1: X_eval(t0) bit-identical under sales/tx > t0 and promo/oil > t0+16 mutation")

    # PART 2: Mutate ALL 4 tables > t0 -> X_train(t0) & y_train(t0) must be bit-identical
    c2 = cache.clone()
    c2.raw_sales_mat[i0 + 1 :] = rng.uniform(0.0, 50000.0, size=c2.raw_sales_mat[i0 + 1 :].shape).astype(np.float32)
    recompute_derived_cache_fields(c2)
    c2.tx_log_mat[i0 + 1 :] = rng.uniform(0.0, 12.0, size=c2.tx_log_mat[i0 + 1 :].shape).astype(np.float32)
    c2.promo_mat[i0 + 1 :] = rng.uniform(0.0, 500.0, size=c2.promo_mat[i0 + 1 :].shape).astype(np.float32)
    c2.oil_ffill[i0 + 1 :] = rng.uniform(10.0, 200.0, size=c2.oil_ffill[i0 + 1 :].shape).astype(np.float32)

    # Use a compact stride=28 span for fast exact panel verification
    tr_clean = build_training_panel_v2(cache, eval_origin, train_start="2016-10-01", stride=28, meta=meta)
    tr_mut = build_training_panel_v2(c2, eval_origin, train_start="2016-10-01", stride=28, meta=meta)
    _assert_frames_bit_identical(tr_clean, tr_mut, "PART-2 X_train(t0)")
    assert np.array_equal(tr_clean["true_log"].to_numpy(), tr_mut["true_log"].to_numpy(), equal_nan=True)
    print("[PASS] PART 2: X_train(t0) & y_train(t0) bit-identical under all-table mutation > t0")

    # PART 3: Sampled t0_train slice bit-identical under sales/tx > t0_train and promo/oil > t0_train + 16
    t0_tr_sample = "2016-12-20"  # crosses Dec 25 inside h=1..16 AND month-end!
    i0_tr = cache.date_to_idx[pd.Timestamp(t0_tr_sample)]
    sl_clean = build_origin_frame_v2(cache, t0_tr_sample, include_target=False, meta=meta)

    c3 = cache.clone()
    c3.raw_sales_mat[i0_tr + 1 :] = rng.uniform(0.0, 50000.0, size=c3.raw_sales_mat[i0_tr + 1 :].shape).astype(np.float32)
    recompute_derived_cache_fields(c3)
    c3.tx_log_mat[i0_tr + 1 :] = rng.uniform(0.0, 12.0, size=c3.tx_log_mat[i0_tr + 1 :].shape).astype(np.float32)
    c3.promo_mat[i0_tr + HORIZON + 1 :] = rng.uniform(0.0, 500.0, size=c3.promo_mat[i0_tr + HORIZON + 1 :].shape).astype(np.float32)
    c3.oil_ffill[i0_tr + HORIZON + 1 :] = rng.uniform(10.0, 200.0, size=c3.oil_ffill[i0_tr + HORIZON + 1 :].shape).astype(np.float32)

    sl_mut = build_origin_frame_v2(c3, t0_tr_sample, include_target=False, meta=meta)
    _assert_frames_bit_identical(sl_clean, sl_mut, "PART-3 t0_train slice")
    print("[PASS] PART 3: Sampled t0_train slice (crossing Dec 25) bit-identical under future mutation")

    # Sanity check test origin 2017-08-15 builds with finite core columns
    te_v2 = build_origin_frame_v2(cache, "2017-08-15", include_target=False, meta=meta)
    assert len(te_v2) == 28512
    assert np.isfinite(te_v2["shrunk_dow_level_13w"]).all()
    assert np.isfinite(te_v2["promo_uplift_shrunk"]).all()
    assert np.isfinite(te_v2["dom_lift_ser_shrunk"]).all()
    print(f"[PASS] ALL V2 LEAKAGE CANARY TESTS PASSED ({len(feat_cols)} features, total {time.perf_counter()-t0_wall:.1f}s)")


if __name__ == "__main__":
    run_canary_v2()
