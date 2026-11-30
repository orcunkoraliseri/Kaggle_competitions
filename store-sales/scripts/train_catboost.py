"""Branch C: CatBoost oblivious-tree model with allow_writing_files=False."""

from __future__ import annotations

import argparse
import time

from catboost import CatBoostRegressor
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
    CAT_FEATURES_CATBOOST,
    build_origin_frame,
    build_panel_cache,
    build_training_panel,
    get_feature_columns,
    get_unopened_stores_at_origin,
)
from store_sales.io import compute_rmse_log, load_raw_data


def prepare_cb_frame(df: pd.DataFrame, feat_cols: list[str], use_cats: bool = True) -> pd.DataFrame:
    out = df[feat_cols].copy()
    if use_cats:
        for c in CAT_FEATURES_CATBOOST:
            out[c] = out[c].astype(np.int32)
    return out


def get_cb_params(task_type: str = "GPU", use_cats: bool = True) -> dict:
    params = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "depth": 7,
        "learning_rate": 0.06,
        "l2_leaf_reg": 5.0,
        "task_type": task_type,
        "allow_writing_files": False,
        "verbose": 0,
    }
    if use_cats:
        params["cat_features"] = CAT_FEATURES_CATBOOST
    return params


def calibrate_iterations_on_tune(
    cache,
    tune_folds: pd.DataFrame,
    task_type: str = "GPU",
    use_cats: bool = True,
    train_start: str = "2015-07-01",
    stride: int = 7,
) -> tuple[int, str, bool]:
    best_iters = []
    cur_task = task_type
    cur_cats = use_cats
    for _, frow in tune_folds.iterrows():
        t0 = pd.Timestamp(frow["origin_date"])
        t0_inner = (t0 - pd.Timedelta(days=16)).strftime("%Y-%m-%d")
        panel_tr = build_training_panel(cache, t0_inner, train_start=train_start, stride=stride, drop_closed_targets=True)
        val_in = build_origin_frame(cache, t0_inner, include_target=True)
        val_in = val_in[val_in["target_store_open"] & val_in["true_log"].notna()]
        feat_cols = get_feature_columns(val_in)

        X_tr = prepare_cb_frame(panel_tr, feat_cols, use_cats=cur_cats)
        y_tr = panel_tr["true_log"].to_numpy(dtype=np.float32)
        X_val = prepare_cb_frame(val_in, feat_cols, use_cats=cur_cats)
        y_val = val_in["true_log"].to_numpy(dtype=np.float32)

        try:
            model = CatBoostRegressor(**get_cb_params(cur_task, cur_cats), iterations=3000, random_seed=42)
            model.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=100)
        except Exception as exc:
            if cur_cats:
                print(f"  [CB warn] GPU+cats failed ({exc}); retrying GPU numeric-only")
                cur_cats = False
                X_tr = prepare_cb_frame(panel_tr, feat_cols, use_cats=False)
                X_val = prepare_cb_frame(val_in, feat_cols, use_cats=False)
                model = CatBoostRegressor(**get_cb_params(cur_task, False), iterations=3000, random_seed=42)
                model.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=100)
            else:
                raise
        bi = int(model.get_best_iteration()) + 1
        best_iters.append(bi)
        print(f"  [CB calibrate] {frow['fold_id']} inner={t0_inner} task={cur_task} cats={cur_cats} -> best_iter={bi}")

    fixed_n = int(round(float(np.mean(best_iters)) * 1.05))
    fixed_n = max(400, min(fixed_n, 2500))
    print(f"  [CB calibrate] Fixed iterations={fixed_n} (task={cur_task}, cats={cur_cats}, from={best_iters})")
    return fixed_n, cur_task, cur_cats


def fit_predict_origin_cb(
    cache,
    origin_date: str,
    iterations: int,
    seeds: list[int],
    task_type: str = "GPU",
    use_cats: bool = True,
    train_start: str = "2015-07-01",
    stride: int = 7,
) -> tuple[pd.DataFrame, np.ndarray]:
    unopened = get_unopened_stores_at_origin(cache, origin_date)
    train_df = build_training_panel(cache, origin_date, train_start=train_start, stride=stride, drop_closed_targets=True)
    eval_df = build_origin_frame(cache, origin_date, include_target=(origin_date != "2017-08-15"))
    feat_cols = get_feature_columns(eval_df)

    X_tr = prepare_cb_frame(train_df, feat_cols, use_cats=use_cats)
    y_tr = train_df["true_log"].to_numpy(dtype=np.float32)
    X_ev = prepare_cb_frame(eval_df, feat_cols, use_cats=use_cats)

    preds = np.zeros(len(eval_df), dtype=np.float64)
    for sd in seeds:
        model = CatBoostRegressor(**get_cb_params(task_type, use_cats), iterations=iterations, random_seed=sd)
        model.fit(X_tr, y_tr)
        preds += np.clip(model.predict(X_ev), 0.0, None)
    preds = (preds / len(seeds)).astype(np.float32)
    if unopened:
        preds[eval_df["store_nbr"].isin(unopened).to_numpy()] = 0.0
    return eval_df, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--iterations", type=int, default=0)
    parser.add_argument("--no-cats", action="store_true")
    args = parser.parse_args()

    raw = load_raw_data()
    cache = build_panel_cache(raw)
    tune_folds = load_folds(tiers=["tune"])
    use_cats = not args.no_cats

    if args.probe:
        t0_p = time.perf_counter()
        iters, task, used_cats = (args.iterations, "GPU", use_cats) if args.iterations > 0 else calibrate_iterations_on_tune(cache, tune_folds, use_cats=use_cats)
        t1 = time.perf_counter()
        ev_df, pred_log = fit_predict_origin_cb(cache, "2017-07-14", iters, [42], task_type=task, use_cats=used_cats)
        dt = time.perf_counter() - t1
        peak_mb = get_peak_ram_mb()
        masks = build_eval_masks(ev_df, "tune_03", get_unopened_stores_at_origin(cache, "2017-07-14"))
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_log[masks["clean_mask"]])
        print(f"[CB PROBE] tune_03 seed=42 task={task} cats={used_cats} iters={iters} RMSLE={sc:.5f} fit_time={dt:.2f}s total={time.perf_counter()-t0_p:.2f}s peak_ram={peak_mb:.1f}MB")
        return

    ref_oof, _, _, _ = load_prediction_archive("baseline_dow4_causal")
    all_folds = load_folds(tiers=["tune", "conf"])

    t0 = time.perf_counter()
    iters, task, used_cats = (args.iterations, "GPU", use_cats) if args.iterations > 0 else calibrate_iterations_on_tune(cache, tune_folds, use_cats=use_cats)

    oof_parts = []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        seeds = [int(s) for s in str(frow["seeds"]).split(",")]
        t_f = time.perf_counter()
        ev_df, pred_log = fit_predict_origin_cb(cache, origin, iters, seeds, task_type=task, use_cats=used_cats)
        unopened = get_unopened_stores_at_origin(cache, origin)
        masks = build_eval_masks(ev_df, str(frow["fold_id"]), unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_log[masks["clean_mask"]])
        print(f"  [CB] {frow['fold_id']} ({origin}, seeds={seeds}) -> clean_RMSLE={sc:.5f} ({time.perf_counter()-t_f:.1f}s)")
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

    test_df_feat, test_pred_log = fit_predict_origin_cb(cache, "2017-08-15", iters, [101, 202, 303], task_type=task, use_cats=used_cats)
    dt = time.perf_counter() - t0
    peak_mb = get_peak_ram_mb()

    oof_df = pd.concat(oof_parts, ignore_index=True)
    summary = summarize_oof(oof_df, ref_oof_df=ref_oof)
    save_prediction_archive(
        "catboost_v0",
        oof_df,
        test_df_feat["id"].to_numpy(dtype=np.int64),
        test_pred_log,
        [101, 202, 303],
        {"model": "catboost_direct", "iterations": iters, "task_type": task, "use_cats": used_cats, "train_start": "2015-07-01", "stride": 7},
    )
    log_experiment({
        "run_id": "catboost_v0",
        "model_family": "catboost_direct",
        "feature_set": "causal_v0",
        "train_window": "2015-07-01..t0 (stride=7)",
        "seeds": "42 (tune) / 101,202,303 (conf,test)",
        **summary,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": "KEEP_FAMILY_C",
        "notes": f"iterations={iters} ({task}, cats={used_cats}) calibrated on tune inner holdouts",
    })
    print("catboost_v0 summary:", summary)


if __name__ == "__main__":
    main()
