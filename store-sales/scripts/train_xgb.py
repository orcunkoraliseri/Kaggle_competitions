"""Branch D: XGBoost hist depth-wise model with tune-calibrated n_estimators."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import xgboost as xgb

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
from store_sales.io import compute_rmse_log, load_raw_data

CAT_CATEGORIES = {
    "store_nbr": list(range(1, 55)),
    "family_idx": list(range(33)),
    "city_idx": list(range(22)),
    "state_idx": list(range(16)),
    "type_idx": list(range(5)),
    "cluster": list(range(1, 18)),
    "dow": list(range(7)),
}


def prepare_xgb_matrix(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Copy feature columns and cast categoricals to fixed global CategoricalDtypes."""
    out = df[feat_cols].copy()
    for c in CAT_FEATURES_GBDT:
        dtype = pd.CategoricalDtype(categories=CAT_CATEGORIES[c], ordered=False)
        out[c] = out[c].astype(np.int32).astype(dtype)
    return out


def get_xgb_params(device: str = "cuda") -> dict:
    return {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": device,
        "enable_categorical": True,
        "max_depth": 7,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 50,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "max_bin": 256,
        "n_jobs": -1,
    }


def calibrate_n_estimators_on_tune(
    cache,
    tune_folds: pd.DataFrame,
    device: str = "cuda",
    train_start: str = "2015-07-01",
    stride: int = 7,
) -> tuple[int, str]:
    best_iters = []
    used_device = device
    for _, frow in tune_folds.iterrows():
        t0 = pd.Timestamp(frow["origin_date"])
        t0_inner = (t0 - pd.Timedelta(days=16)).strftime("%Y-%m-%d")
        panel_tr = build_training_panel(cache, t0_inner, train_start=train_start, stride=stride, drop_closed_targets=True)
        val_in = build_origin_frame(cache, t0_inner, include_target=True)
        val_in = val_in[val_in["target_store_open"] & val_in["true_log"].notna()]
        feat_cols = get_feature_columns(val_in)

        X_tr = prepare_xgb_matrix(panel_tr, feat_cols)
        y_tr = panel_tr["true_log"].to_numpy(dtype=np.float32)
        X_val = prepare_xgb_matrix(val_in, feat_cols)
        y_val = val_in["true_log"].to_numpy(dtype=np.float32)

        try:
            model = xgb.XGBRegressor(**get_xgb_params(used_device), n_estimators=3000, early_stopping_rounds=100, random_state=42)
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        except Exception as exc:
            if used_device == "cuda":
                print(f"  [XGB warn] CUDA failed ({exc}); falling back to CPU")
                used_device = "cpu"
                model = xgb.XGBRegressor(**get_xgb_params("cpu"), n_estimators=3000, early_stopping_rounds=100, random_state=42)
                model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            else:
                raise
        best_iters.append(int(model.best_iteration) + 1)
        print(f"  [XGB calibrate] {frow['fold_id']} inner_origin={t0_inner} device={used_device} -> best_iter={model.best_iteration + 1}")

    fixed_n = int(round(float(np.mean(best_iters)) * 1.05))
    fixed_n = max(300, min(fixed_n, 2500))
    print(f"  [XGB calibrate] Fixed n_estimators={fixed_n} (device={used_device}, from={best_iters})")
    return fixed_n, used_device


def fit_predict_origin_xgb(
    cache,
    origin_date: str,
    n_estimators: int,
    seeds: list[int],
    device: str = "cuda",
    train_start: str = "2015-07-01",
    stride: int = 7,
) -> tuple[pd.DataFrame, np.ndarray]:
    unopened = get_unopened_stores_at_origin(cache, origin_date)
    train_df = build_training_panel(cache, origin_date, train_start=train_start, stride=stride, drop_closed_targets=True)
    eval_df = build_origin_frame(cache, origin_date, include_target=(origin_date != "2017-08-15"))
    feat_cols = get_feature_columns(eval_df)

    X_tr = prepare_xgb_matrix(train_df, feat_cols)
    y_tr = train_df["true_log"].to_numpy(dtype=np.float32)
    X_ev = prepare_xgb_matrix(eval_df, feat_cols)

    preds = np.zeros(len(eval_df), dtype=np.float64)
    for sd in seeds:
        model = xgb.XGBRegressor(**get_xgb_params(device), n_estimators=n_estimators, random_state=sd)
        model.fit(X_tr, y_tr, verbose=False)
        preds += np.clip(model.predict(X_ev), 0.0, None)
    preds = (preds / len(seeds)).astype(np.float32)
    if unopened:
        preds[eval_df["store_nbr"].isin(unopened).to_numpy()] = 0.0
    return eval_df, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    raw = load_raw_data()
    cache = build_panel_cache(raw)
    tune_folds = load_folds(tiers=["tune"])

    if args.probe:
        t0_p = time.perf_counter()
        n_est, dev = (args.n_estimators, args.device) if args.n_estimators > 0 else calibrate_n_estimators_on_tune(cache, tune_folds, device=args.device)
        t1 = time.perf_counter()
        ev_df, pred_log = fit_predict_origin_xgb(cache, "2017-07-14", n_est, [42], device=dev)
        dt = time.perf_counter() - t1
        peak_mb = get_peak_ram_mb()
        masks = build_eval_masks(ev_df, "tune_03", get_unopened_stores_at_origin(cache, "2017-07-14"))
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_log[masks["clean_mask"]])
        print(f"[XGB PROBE] tune_03 seed=42 device={dev} n_est={n_est} RMSLE={sc:.5f} fit_time={dt:.2f}s total={time.perf_counter()-t0_p:.2f}s peak_ram={peak_mb:.1f}MB")
        return

    ref_oof, _, _, _ = load_prediction_archive("baseline_dow4_causal")
    all_folds = load_folds(tiers=["tune", "conf"])

    t0 = time.perf_counter()
    n_est, dev = (args.n_estimators, args.device) if args.n_estimators > 0 else calibrate_n_estimators_on_tune(cache, tune_folds, device=args.device)

    oof_parts = []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        seeds = [int(s) for s in str(frow["seeds"]).split(",")]
        t_f = time.perf_counter()
        ev_df, pred_log = fit_predict_origin_xgb(cache, origin, n_est, seeds, device=dev)
        unopened = get_unopened_stores_at_origin(cache, origin)
        masks = build_eval_masks(ev_df, str(frow["fold_id"]), unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_log[masks["clean_mask"]])
        print(f"  [XGB] {frow['fold_id']} ({origin}, seeds={seeds}) -> clean_RMSLE={sc:.5f} ({time.perf_counter()-t_f:.1f}s)")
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

    test_df_feat, test_pred_log = fit_predict_origin_xgb(cache, "2017-08-15", n_est, [101, 202, 303], device=dev)
    dt = time.perf_counter() - t0
    peak_mb = get_peak_ram_mb()

    oof_df = pd.concat(oof_parts, ignore_index=True)
    summary = summarize_oof(oof_df, ref_oof_df=ref_oof)
    save_prediction_archive(
        "xgb_v0",
        oof_df,
        test_df_feat["id"].to_numpy(dtype=np.int64),
        test_pred_log,
        [101, 202, 303],
        {"model": "xgb_direct", "n_estimators": n_est, "device": dev, "params": get_xgb_params(dev), "train_start": "2015-07-01", "stride": 7},
    )
    log_experiment({
        "run_id": "xgb_v0",
        "model_family": "xgb_direct",
        "feature_set": "causal_v0",
        "train_window": "2015-07-01..t0 (stride=7)",
        "seeds": "42 (tune) / 101,202,303 (conf,test)",
        **summary,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": "KEEP_FAMILY_D",
        "notes": f"n_estimators={n_est} ({dev}) calibrated on tune inner holdouts",
    })
    print("xgb_v0 summary:", summary)


if __name__ == "__main__":
    main()
