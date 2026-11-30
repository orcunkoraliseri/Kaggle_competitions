"""Phase 3A baselines: exact lag-16 persistence and causal 4-week same-DOW mean."""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pandas as pd

from store_sales.cv import build_eval_masks, load_folds
from store_sales.experiment import log_experiment, save_prediction_archive, summarize_oof
from store_sales.features import build_origin_frame, build_panel_cache, get_unopened_stores_at_origin
from store_sales.io import HORIZON, N_SERIES, load_raw_data


def run_baseline_lag16(cache, folds: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    oof_parts = []
    for _, frow in folds.iterrows():
        t0_dt = pd.Timestamp(frow["origin_date"])
        i0 = cache.date_to_idx[t0_dt]
        unopened = get_unopened_stores_at_origin(cache, t0_dt)

        frame = build_origin_frame(cache, t0_dt, include_target=True)
        # Strict lag-16 persistence: for d = t0 + h, uses d - 16 <= t0
        lag16_sales = cache.raw_sales_mat[i0 + 1 - 16 : i0 + HORIZON + 1 - 16].reshape(-1)
        pred_log = np.log1p(np.maximum(np.nan_to_num(lag16_sales, nan=0.0), 0.0)).astype(np.float32)
        if unopened:
            pred_log[frame["store_nbr"].isin(unopened).to_numpy()] = 0.0

        masks = build_eval_masks(frame, frow["fold_id"], unopened)
        oof_parts.append(pd.DataFrame({
            "fold_id": frow["fold_id"],
            "tier": frow["tier"],
            "id": frame["id"].to_numpy(dtype=np.int64),
            "date": frame["date"].to_numpy(),
            "store_nbr": frame["store_nbr"].to_numpy(dtype=np.int16),
            "family": [cache.families[i] for i in frame["family_idx"].to_numpy()],
            "pred_log": pred_log,
            "true_log": frame["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))

    # Test (origin 2017-08-15)
    i0_test = cache.date_to_idx[pd.Timestamp("2017-08-15")]
    test_lag16 = cache.raw_sales_mat[i0_test + 1 - 16 : i0_test + HORIZON + 1 - 16].reshape(-1)
    test_pred_log = np.log1p(np.maximum(np.nan_to_num(test_lag16, nan=0.0), 0.0)).astype(np.float32)
    return pd.concat(oof_parts, ignore_index=True), test_pred_log


def run_baseline_dow4_causal(cache, folds: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    oof_parts = []
    for _, frow in folds.iterrows():
        t0_dt = pd.Timestamp(frow["origin_date"])
        unopened = get_unopened_stores_at_origin(cache, t0_dt)
        frame = build_origin_frame(cache, t0_dt, include_target=True)

        p = frame["same_dow_mean_4w"].to_numpy(dtype=np.float32)
        fb = frame["mean_28d"].to_numpy(dtype=np.float32)
        p = np.where(np.isnan(p), fb, p)
        p = np.nan_to_num(p, nan=0.0).clip(min=0.0)
        if unopened:
            p[frame["store_nbr"].isin(unopened).to_numpy()] = 0.0

        masks = build_eval_masks(frame, frow["fold_id"], unopened)
        oof_parts.append(pd.DataFrame({
            "fold_id": frow["fold_id"],
            "tier": frow["tier"],
            "id": frame["id"].to_numpy(dtype=np.int64),
            "date": frame["date"].to_numpy(),
            "store_nbr": frame["store_nbr"].to_numpy(dtype=np.int16),
            "family": [cache.families[i] for i in frame["family_idx"].to_numpy()],
            "pred_log": p.astype(np.float32),
            "true_log": frame["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))

    test_frame = build_origin_frame(cache, "2017-08-15", include_target=False)
    tp = test_frame["same_dow_mean_4w"].to_numpy(dtype=np.float32)
    tp = np.where(np.isnan(tp), test_frame["mean_28d"].to_numpy(dtype=np.float32), tp)
    tp = np.nan_to_num(tp, nan=0.0).clip(min=0.0).astype(np.float32)
    return pd.concat(oof_parts, ignore_index=True), tp


def main() -> None:
    raw = load_raw_data()
    cache = build_panel_cache(raw)
    folds = load_folds(tiers=["tune", "conf"])
    test_ids = build_origin_frame(cache, "2017-08-15", include_target=False)["id"].to_numpy(dtype=np.int64)

    # 1. Causal 4-week same-DOW baseline (reference)
    tracemalloc.start()
    t0 = time.perf_counter()
    oof_dow4, test_dow4 = run_baseline_dow4_causal(cache, folds)
    dt_dow4 = time.perf_counter() - t0
    _, peak_dow4 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sum_dow4 = summarize_oof(oof_dow4, ref_oof_df=oof_dow4)
    save_prediction_archive("baseline_dow4_causal", oof_dow4, test_ids, test_dow4, [0], {"model": "dow4_causal"})
    log_experiment({
        "run_id": "baseline_dow4_causal",
        "model_family": "baseline",
        "feature_set": "same_dow_4w_open_masked",
        "train_window": "origin_28d",
        "seeds": "0",
        **sum_dow4,
        "runtime_sec": round(dt_dow4, 2),
        "peak_ram_mb": round(peak_dow4 / (1024 ** 2), 1),
        "decision": "REFERENCE",
        "notes": "Causal 4w same-DOW open-store-masked log1p mean",
    })
    print("baseline_dow4_causal:", sum_dow4)

    # 2. Lag-16 persistence
    tracemalloc.start()
    t0 = time.perf_counter()
    oof_l16, test_l16 = run_baseline_lag16(cache, folds, raw["test"])
    dt_l16 = time.perf_counter() - t0
    _, peak_l16 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sum_l16 = summarize_oof(oof_l16, ref_oof_df=oof_dow4)
    save_prediction_archive("baseline_lag16", oof_l16, test_ids, test_l16, [0], {"model": "lag16"})
    log_experiment({
        "run_id": "baseline_lag16",
        "model_family": "baseline",
        "feature_set": "lag16",
        "train_window": "origin_16d",
        "seeds": "0",
        **sum_l16,
        "runtime_sec": round(dt_l16, 2),
        "peak_ram_mb": round(peak_l16 / (1024 ** 2), 1),
        "decision": "BASELINE",
        "notes": "Exact lag-16 persistence",
    })
    print("baseline_lag16:", sum_l16)


if __name__ == "__main__":
    main()
