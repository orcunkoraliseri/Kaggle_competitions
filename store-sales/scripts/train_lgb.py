"""Branch B: LightGBM direct multi-horizon model with tune-calibrated n_estimators."""

from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from store_sales.cv import build_eval_masks, load_folds
from store_sales.experiment import (
    get_peak_ram_mb,
    load_prediction_archive,
    log_experiment,
    save_prediction_archive,
    summarize_oof,
)
from store_sales.features import (
    CAT_FEATURES_GBDT,
    build_origin_frame,
    build_panel_cache,
    build_training_panel,
    get_feature_columns,
    get_unopened_stores_at_origin,
)
from store_sales.io import SUBMISSIONS_DIR, compute_rmse_log, load_raw_data, write_submission_from_log_preds

LGB_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_jobs": -1,
    "verbose": -1,
}


def calibrate_n_estimators_on_tune(cache, tune_folds: pd.DataFrame, train_start: str = "2015-07-01", stride: int = 7) -> int:
    """Calibrate fixed n_estimators strictly using inner causal holdouts inside tune_01..03."""
    best_iters = []
    for _, frow in tune_folds.iterrows():
        t0 = pd.Timestamp(frow["origin_date"])
        t0_inner = (t0 - pd.Timedelta(days=16)).strftime("%Y-%m-%d")
        panel_tr = build_training_panel(cache, t0_inner, train_start=train_start, stride=stride, drop_closed_targets=True)
        val_in = build_origin_frame(cache, t0_inner, include_target=True)
        val_in = val_in[val_in["target_store_open"] & val_in["true_log"].notna()]
        feat_cols = get_feature_columns(val_in)

        model = lgb.LGBMRegressor(**LGB_PARAMS, n_estimators=3000, random_state=42)
        model.fit(
            panel_tr[feat_cols],
            panel_tr["true_log"].to_numpy(dtype=np.float32),
            eval_set=[(val_in[feat_cols], val_in["true_log"].to_numpy(dtype=np.float32))],
            categorical_feature=CAT_FEATURES_GBDT,
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        best_iters.append(int(model.best_iteration_))
        print(f"  [LGB calibrate] {frow['fold_id']} inner_origin={t0_inner} -> best_iter={model.best_iteration_}")

    fixed_n = int(round(float(np.mean(best_iters)) * 1.05))
    fixed_n = max(300, min(fixed_n, 2500))
    print(f"  [LGB calibrate] Fixed n_estimators={fixed_n} (from inner iters={best_iters})")
    return fixed_n


def fit_predict_origin_lgb(
    cache,
    origin_date: str,
    n_estimators: int,
    seeds: list[int],
    train_start: str = "2015-07-01",
    stride: int = 7,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Train LightGBM on all origins <= origin_date - 16d and predict origin_date + 1..16."""
    unopened = get_unopened_stores_at_origin(cache, origin_date)
    train_df = build_training_panel(cache, origin_date, train_start=train_start, stride=stride, drop_closed_targets=True)
    eval_df = build_origin_frame(cache, origin_date, include_target=(origin_date != "2017-08-15"))
    feat_cols = get_feature_columns(eval_df)

    X_tr = train_df[feat_cols]
    y_tr = train_df["true_log"].to_numpy(dtype=np.float32)
    X_ev = eval_df[feat_cols]

    preds = np.zeros(len(eval_df), dtype=np.float64)
    for sd in seeds:
        model = lgb.LGBMRegressor(**LGB_PARAMS, n_estimators=n_estimators, random_state=sd)
        model.fit(X_tr, y_tr, categorical_feature=CAT_FEATURES_GBDT)
        preds += np.clip(model.predict(X_ev), 0.0, None)
    preds = (preds / len(seeds)).astype(np.float32)
    if unopened:
        preds[eval_df["store_nbr"].isin(unopened).to_numpy()] = 0.0
    return eval_df, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="Time-box probe on tune_03 seed 42 only")
    parser.add_argument("--n-estimators", type=int, default=0)
    args = parser.parse_args()

    raw = load_raw_data()
    cache = build_panel_cache(raw)
    tune_folds = load_folds(tiers=["tune"])

    if args.probe:
        t0_p = time.perf_counter()
        n_est = args.n_estimators if args.n_estimators > 0 else calibrate_n_estimators_on_tune(cache, tune_folds)
        t1 = time.perf_counter()
        ev_df, pred_log = fit_predict_origin_lgb(cache, "2017-07-14", n_est, [42])
        dt = time.perf_counter() - t1
        peak_mb = get_peak_ram_mb()
        masks = build_eval_masks(ev_df, "tune_03", get_unopened_stores_at_origin(cache, "2017-07-14"))
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_log[masks["clean_mask"]])
        print(f"[LGB PROBE] tune_03 seed=42 n_est={n_est} RMSLE={sc:.5f} fit_time={dt:.2f}s total={time.perf_counter()-t0_p:.2f}s peak_ram={peak_mb:.1f}MB")
        return

    ref_oof, _, _, _ = load_prediction_archive("baseline_dow4_causal")
    all_folds = load_folds(tiers=["tune", "conf"])

    t0 = time.perf_counter()
    n_est = args.n_estimators if args.n_estimators > 0 else calibrate_n_estimators_on_tune(cache, tune_folds)

    oof_parts = []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        seeds = [int(s) for s in str(frow["seeds"]).split(",")]
        t_f = time.perf_counter()
        ev_df, pred_log = fit_predict_origin_lgb(cache, origin, n_est, seeds)
        unopened = get_unopened_stores_at_origin(cache, origin)
        masks = build_eval_masks(ev_df, str(frow["fold_id"]), unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_log[masks["clean_mask"]])
        print(f"  [LGB] {frow['fold_id']} ({origin}, seeds={seeds}) -> clean_RMSLE={sc:.5f} ({time.perf_counter()-t_f:.1f}s)")
        oof_parts.append(pd.DataFrame({
            "fold_id": str(frow["fold_id"]),
            "tier": str(frow["tier"]),
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "pred_log": pred_log,
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))

    test_df_feat, test_pred_log = fit_predict_origin_lgb(cache, "2017-08-15", n_est, [101, 202, 303])
    dt = time.perf_counter() - t0
    peak_mb = get_peak_ram_mb()

    oof_df = pd.concat(oof_parts, ignore_index=True)
    summary = summarize_oof(oof_df, ref_oof_df=ref_oof)
    save_prediction_archive(
        "lgb_v0",
        oof_df,
        test_df_feat["id"].to_numpy(dtype=np.int64),
        test_pred_log,
        [101, 202, 303],
        {"model": "lgb_direct", "n_estimators": n_est, "params": LGB_PARAMS, "train_start": "2015-07-01", "stride": 7},
    )
    log_experiment({
        "run_id": "lgb_v0",
        "model_family": "lgb_direct",
        "feature_set": "causal_v0",
        "train_window": "2015-07-01..t0 (stride=7)",
        "seeds": "42 (tune) / 101,202,303 (conf,test)",
        **summary,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": "KEEP_FAMILY_B",
        "notes": f"n_estimators={n_est} calibrated on tune inner holdouts",
    })
    print("lgb_v0 summary:", summary)

    # Emit and verify smoke_baseline.csv aligned to sample_submission.id
    smoke_path = SUBMISSIONS_DIR / "smoke_baseline.csv"
    write_submission_from_log_preds(
        test_df_feat["id"].to_numpy(dtype=np.int64),
        test_pred_log,
        smoke_path,
        ref_train_df=raw["train"],
    )


if __name__ == "__main__":
    main()
