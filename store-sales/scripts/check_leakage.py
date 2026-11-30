"""3-part canary leakage test verifying strict causality of features.py."""

from __future__ import annotations

import numpy as np
import pandas as pd

from store_sales.features import (
    build_origin_frame,
    build_panel_cache,
    build_training_panel,
    get_feature_columns,
    recompute_derived_cache_fields,
)
from store_sales.features_v2 import PanelCacheV2Meta
from store_sales.features_v2b import build_origin_frame_v2b
from store_sales.io import HORIZON, load_raw_data


def _assert_frames_bit_identical(df_a: pd.DataFrame, df_b: pd.DataFrame, feat_cols: list[str], label: str) -> None:
    assert len(df_a) == len(df_b), f"{label}: row count mismatch {len(df_a)} vs {len(df_b)}"
    for col in feat_cols:
        a = df_a[col].to_numpy()
        b = df_b[col].to_numpy()
        if not np.array_equal(a, b, equal_nan=True):
            diff_idx = np.where(~((a == b) | (np.isnan(a) & np.isnan(b))))[0]
            raise AssertionError(f"{label}: leakage detected in feature '{col}' at {len(diff_idx)} rows (first={diff_idx[:5]})")


def check_origin_canary(cache, origin_str: str) -> None:
    """Execute 3-part canary leakage test on one origin."""
    rng = np.random.default_rng(12345)
    t0 = pd.Timestamp(origin_str)
    i0 = cache.date_to_idx[t0]

    # Reference outputs
    eval_ref = build_origin_frame(cache, origin_str, include_target=False)
    feat_cols = get_feature_columns(eval_ref)
    # Check zero NaNs in onpromotion features
    promo_cols = [c for c in feat_cols if "promo" in c]
    for pc in promo_cols:
        assert not eval_ref[pc].isna().any(), f"{origin_str}: NaN in promo column {pc}"

    # Part 1: Mutate sales & tx for date > t0, AND onpromotion & oil for date > t0 + 16d -> X_eval(t0) must be bit-identical
    c1 = cache.clone()
    if i0 + 1 < len(c1.dates):
        mask_s = ~np.isnan(c1.raw_sales_mat[i0 + 1 :])
        c1.raw_sales_mat[i0 + 1 :][mask_s] = rng.uniform(0.0, 99999.0, size=int(mask_s.sum())).astype(np.float32)
        c1.tx_log_mat[i0 + 1 :] = rng.uniform(0.0, 10.0, size=c1.tx_log_mat[i0 + 1 :].shape).astype(np.float32)
        recompute_derived_cache_fields(c1)
    if i0 + 17 < len(c1.dates):
        c1.promo_mat[i0 + 17 :] = rng.uniform(0.0, 500.0, size=c1.promo_mat[i0 + 17 :].shape).astype(np.float32)
        c1.oil_ffill[i0 + 17 :] = rng.uniform(10.0, 200.0, size=c1.oil_ffill[i0 + 17 :].shape).astype(np.float32)
    eval_mut = build_origin_frame(c1, origin_str, include_target=False)
    _assert_frames_bit_identical(eval_ref, eval_mut, feat_cols, f"Part1 X_eval({origin_str})")

    # Part 2: Mutate ALL 4 tables (sales, tx, onpromotion, oil) for date > t0 -> X_train(t0) & y_train(t0) bit-identical
    train_ref = build_training_panel(cache, origin_str, train_start="2015-07-01", stride=28)
    c2 = cache.clone()
    if i0 + 1 < len(c2.dates):
        mask_s = ~np.isnan(c2.raw_sales_mat[i0 + 1 :])
        c2.raw_sales_mat[i0 + 1 :][mask_s] = rng.uniform(0.0, 99999.0, size=int(mask_s.sum())).astype(np.float32)
        c2.tx_log_mat[i0 + 1 :] = rng.uniform(0.0, 10.0, size=c2.tx_log_mat[i0 + 1 :].shape).astype(np.float32)
        c2.promo_mat[i0 + 1 :] = rng.uniform(0.0, 500.0, size=c2.promo_mat[i0 + 1 :].shape).astype(np.float32)
        c2.oil_ffill[i0 + 1 :] = rng.uniform(10.0, 200.0, size=c2.oil_ffill[i0 + 1 :].shape).astype(np.float32)
        recompute_derived_cache_fields(c2)
    train_mut = build_training_panel(c2, origin_str, train_start="2015-07-01", stride=28)
    _assert_frames_bit_identical(train_ref, train_mut, feat_cols + ["true_log"], f"Part2 X_train({origin_str})")

    # Part 3: Sampled t0_train inside X_train(t0) bit-identical when sales/tx mutated > t0_train AND promo/oil > t0_train + 16
    t0_sample = (t0 - pd.Timedelta(days=44)).strftime("%Y-%m-%d")
    i_sub = cache.date_to_idx[pd.Timestamp(t0_sample)]
    sub_ref = build_origin_frame(cache, t0_sample, include_target=True)
    c3 = cache.clone()
    mask_s3 = ~np.isnan(c3.raw_sales_mat[i_sub + 1 :])
    c3.raw_sales_mat[i_sub + 1 :][mask_s3] = rng.uniform(0.0, 99999.0, size=int(mask_s3.sum())).astype(np.float32)
    c3.tx_log_mat[i_sub + 1 :] = rng.uniform(0.0, 10.0, size=c3.tx_log_mat[i_sub + 1 :].shape).astype(np.float32)
    c3.promo_mat[i_sub + 17 :] = rng.uniform(0.0, 500.0, size=c3.promo_mat[i_sub + 17 :].shape).astype(np.float32)
    c3.oil_ffill[i_sub + 17 :] = rng.uniform(10.0, 200.0, size=c3.oil_ffill[i_sub + 17 :].shape).astype(np.float32)
    recompute_derived_cache_fields(c3)
    sub_mut = build_origin_frame(c3, t0_sample, include_target=False)
    _assert_frames_bit_identical(sub_ref, sub_mut, feat_cols, f"Part3 sampled t0_train({t0_sample})")
    print(f"  [PASS] 3-part causal_v0 canary verified for origin={origin_str} ({len(feat_cols)} features)")


def check_origin_canary_v2b(cache, origin_str: str) -> None:
    """Execute 3-part canary leakage test on the 149-feature v2b pipeline."""
    rng = np.random.default_rng(67890)
    t0 = pd.Timestamp(origin_str)
    i0 = cache.date_to_idx[t0]
    meta_ref = PanelCacheV2Meta(cache)

    eval_ref = build_origin_frame_v2b(cache, origin_str, include_target=False, meta=meta_ref)
    feat_cols = get_feature_columns(eval_ref)
    assert eval_ref.loc[eval_ref["h"] == 16, "promo_next1d"].isna().all(), f"{origin_str}: promo_next1d non-NaN at h=16"
    assert eval_ref.loc[eval_ref["h"] == 16, "promo_diff_next1d"].isna().all(), f"{origin_str}: promo_diff_next1d non-NaN at h=16"

    # Part 1: Mutate sales & tx > t0, AND promo & oil > t0 + 16d -> X_eval_v2b(t0) bit-identical
    c1 = cache.clone()
    if i0 + 1 < len(c1.dates):
        mask_s = ~np.isnan(c1.raw_sales_mat[i0 + 1 :])
        c1.raw_sales_mat[i0 + 1 :][mask_s] = rng.uniform(0.0, 99999.0, size=int(mask_s.sum())).astype(np.float32)
        c1.tx_log_mat[i0 + 1 :] = rng.uniform(0.0, 10.0, size=c1.tx_log_mat[i0 + 1 :].shape).astype(np.float32)
        recompute_derived_cache_fields(c1)
    if i0 + HORIZON + 1 < len(c1.dates):
        c1.promo_mat[i0 + HORIZON + 1 :] = rng.uniform(0.0, 500.0, size=c1.promo_mat[i0 + HORIZON + 1 :].shape).astype(np.float32)
        c1.oil_ffill[i0 + HORIZON + 1 :] = rng.uniform(10.0, 200.0, size=c1.oil_ffill[i0 + HORIZON + 1 :].shape).astype(np.float32)
    eval_mut = build_origin_frame_v2b(c1, origin_str, include_target=False, meta=PanelCacheV2Meta(c1))
    _assert_frames_bit_identical(eval_ref, eval_mut, feat_cols, f"Part1 v2b X_eval({origin_str})")

    # Part 2: Mutate ALL 4 tables > t0 -> v2b training panel X + true_log + target_store_open bit-identical
    tr_origins = []
    cur = t0 - pd.Timedelta(days=HORIZON)
    while cur >= pd.Timestamp("2015-07-01"):
        tr_origins.append(cur.strftime("%Y-%m-%d"))
        cur -= pd.Timedelta(days=56)
    tr_origins.reverse()
    train_ref = pd.concat([build_origin_frame_v2b(cache, o, include_target=True, meta=meta_ref) for o in tr_origins], ignore_index=True)
    assert pd.to_datetime(train_ref["date"]).max() <= t0

    c2 = cache.clone()
    if i0 + 1 < len(c2.dates):
        mask_s = ~np.isnan(c2.raw_sales_mat[i0 + 1 :])
        c2.raw_sales_mat[i0 + 1 :][mask_s] = rng.uniform(0.0, 99999.0, size=int(mask_s.sum())).astype(np.float32)
        c2.tx_log_mat[i0 + 1 :] = rng.uniform(0.0, 10.0, size=c2.tx_log_mat[i0 + 1 :].shape).astype(np.float32)
        c2.promo_mat[i0 + 1 :] = rng.uniform(0.0, 500.0, size=c2.promo_mat[i0 + 1 :].shape).astype(np.float32)
        c2.oil_ffill[i0 + 1 :] = rng.uniform(10.0, 200.0, size=c2.oil_ffill[i0 + 1 :].shape).astype(np.float32)
        recompute_derived_cache_fields(c2)
    meta2 = PanelCacheV2Meta(c2)
    train_mut = pd.concat([build_origin_frame_v2b(c2, o, include_target=True, meta=meta2) for o in tr_origins], ignore_index=True)
    _assert_frames_bit_identical(train_ref, train_mut, feat_cols + ["true_log", "target_store_open"], f"Part2 v2b X_train({origin_str})")
    print(f"  [PASS] 2-part v2b canary verified for origin={origin_str} ({len(feat_cols)} features)")


def main() -> None:
    raw = load_raw_data()
    cache = build_panel_cache(raw)
    # Test conf_01, conf_04, and test origin (2017-08-15); also check v2b (149 feats)
    for origin in ["2016-08-15", "2017-07-30", "2017-08-15"]:
        check_origin_canary(cache, origin)
        check_origin_canary_v2b(cache, origin)
    print("\nALL LEAKAGE CANARY TESTS PASSED")


if __name__ == "__main__":
    main()
