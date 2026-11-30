"""Branch A: 33 family-specific causal Ridge models with active-only scaling <= t0."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from store_sales.cv import build_eval_masks, load_folds
from store_sales.experiment import (
    get_peak_ram_mb,
    load_prediction_archive,
    log_experiment,
    save_prediction_archive,
    summarize_oof,
)
from store_sales.features import (
    build_origin_frame,
    build_panel_cache,
    build_training_panel,
    get_feature_columns,
    get_unopened_stores_at_origin,
)
from store_sales.io import N_FAMILIES, compute_rmse_log, load_raw_data

EXCLUDE_NUMERIC_FOR_RIDGE = {
    "store_nbr",
    "family_idx",
    "city_idx",
    "state_idx",
    "type_idx",
    "cluster",
    "dow",
    "h",
    "month",
    "doy",
    "dom",
}


def fit_predict_origin_ridge_multi_alpha(
    cache,
    origin_date: str,
    alphas: list[float],
    train_start: str = "2015-07-01",
    stride: int = 7,
) -> tuple[pd.DataFrame, dict[float, np.ndarray]]:
    """Build origin features once and fit 33 per-family Ridge models across alphas."""
    unopened = get_unopened_stores_at_origin(cache, origin_date)
    train_df = build_training_panel(cache, origin_date, train_start=train_start, stride=stride, drop_closed_targets=True)
    eval_df = build_origin_frame(cache, origin_date, include_target=(origin_date != "2017-08-15"))

    all_feat_cols = get_feature_columns(eval_df)
    num_cols = [c for c in all_feat_cols if c not in EXCLUDE_NUMERIC_FOR_RIDGE]
    cat_cols = ["store_nbr", "dow", "h"]

    preds_by_alpha = {a: np.zeros(len(eval_df), dtype=np.float32) for a in alphas}

    tr_fam_idx = train_df["family_idx"].to_numpy()
    ev_fam_idx = eval_df["family_idx"].to_numpy()

    for fam_idx in range(N_FAMILIES):
        tr_mask = tr_fam_idx == fam_idx
        ev_mask = ev_fam_idx == fam_idx
        if not tr_mask.any():
            continue

        tr_fam = train_df.loc[tr_mask]
        ev_fam = eval_df.loc[ev_mask]
        y_tr = tr_fam["true_log"].to_numpy(dtype=np.float64)

        if float(np.std(y_tr)) < 1e-8:
            mean_y = float(np.mean(y_tr))
            for a in alphas:
                preds_by_alpha[a][ev_mask] = mean_y
            continue

        X_num_tr = tr_fam[num_cols].to_numpy(dtype=np.float32)
        X_num_ev = ev_fam[num_cols].to_numpy(dtype=np.float32)
        valid_cols = ~np.all(np.isnan(X_num_tr), axis=0)
        X_num_tr = X_num_tr[:, valid_cols]
        X_num_ev = X_num_ev[:, valid_cols]

        imp = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_num_tr_s = scaler.fit_transform(imp.fit_transform(X_num_tr))
        X_num_ev_s = scaler.transform(imp.transform(X_num_ev))

        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        X_cat_tr = ohe.fit_transform(tr_fam[cat_cols].to_numpy(dtype=np.int32))
        X_cat_ev = ohe.transform(ev_fam[cat_cols].to_numpy(dtype=np.int32))

        X_tr = np.hstack([X_num_tr_s, X_cat_tr]).astype(np.float64)
        X_ev = np.hstack([X_num_ev_s, X_cat_ev]).astype(np.float64)

        for a in alphas:
            model = Ridge(alpha=a, solver="cholesky")
            model.fit(X_tr, y_tr)
            preds_by_alpha[a][ev_mask] = np.clip(model.predict(X_ev), 0.0, None).astype(np.float32)

    if unopened:
        unopened_mask = eval_df["store_nbr"].isin(unopened).to_numpy()
        for a in alphas:
            preds_by_alpha[a][unopened_mask] = 0.0

    return eval_df, preds_by_alpha


def select_alpha_on_tune(cache, tune_folds: pd.DataFrame) -> float:
    alphas = [10.0, 100.0, 1000.0]
    scores_by_alpha: dict[float, list[float]] = {a: [] for a in alphas}
    for _, frow in tune_folds.iterrows():
        origin = str(frow["origin_date"])
        ev_df, preds_dict = fit_predict_origin_ridge_multi_alpha(cache, origin, alphas)
        unopened = get_unopened_stores_at_origin(cache, origin)
        masks = build_eval_masks(ev_df, str(frow["fold_id"]), unopened)
        y_true = ev_df.loc[masks["clean_mask"], "true_log"]
        for a in alphas:
            scores_by_alpha[a].append(compute_rmse_log(y_true, preds_dict[a][masks["clean_mask"]]))

    best_alpha = 100.0
    best_score = float("inf")
    for a in alphas:
        mean_sc = float(np.mean(scores_by_alpha[a]))
        print(f"  [Ridge tune] alpha={a:6.1f} -> tune_rmsle={mean_sc:.5f} ({[round(s, 5) for s in scores_by_alpha[a]]})")
        if mean_sc < best_score:
            best_score = mean_sc
            best_alpha = a
    print(f"  [Ridge tune] Selected alpha={best_alpha}")
    return best_alpha


def main() -> None:
    raw = load_raw_data()
    cache = build_panel_cache(raw)
    tune_folds = load_folds(tiers=["tune"])
    all_folds = load_folds(tiers=["tune", "conf"])
    ref_oof, _, _, _ = load_prediction_archive("baseline_dow4_causal")

    t0 = time.perf_counter()
    alpha = select_alpha_on_tune(cache, tune_folds)

    oof_parts = []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        t_f = time.perf_counter()
        ev_df, preds_dict = fit_predict_origin_ridge_multi_alpha(cache, origin, [alpha])
        pred_log = preds_dict[alpha]
        unopened = get_unopened_stores_at_origin(cache, origin)
        masks = build_eval_masks(ev_df, str(frow["fold_id"]), unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_log[masks["clean_mask"]])
        print(f"  [Ridge] {frow['fold_id']} ({origin}) -> clean_RMSLE={sc:.5f} ({time.perf_counter()-t_f:.1f}s)")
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

    test_ev_df, test_preds_dict = fit_predict_origin_ridge_multi_alpha(cache, "2017-08-15", [alpha])
    test_pred_log = test_preds_dict[alpha]
    dt = time.perf_counter() - t0

    oof_df = pd.concat(oof_parts, ignore_index=True)
    summary = summarize_oof(oof_df, ref_oof_df=ref_oof)
    save_prediction_archive(
        "ridge_v0",
        oof_df,
        test_ev_df["id"].to_numpy(dtype=np.int64),
        test_pred_log,
        [0],
        {"model": "per_family_ridge", "alpha": alpha, "train_start": "2015-07-01", "stride": 7},
    )
    log_experiment({
        "run_id": "ridge_v0",
        "model_family": "ridge_hybrid",
        "feature_set": "linear_per_family_v0",
        "train_window": "2015-07-01..t0 (stride=7)",
        "seeds": "0",
        **summary,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": get_peak_ram_mb(),
        "decision": "KEEP_FAMILY_A",
        "notes": f"33 per-family Ridge models, alpha={alpha} selected on tune",
    })
    print("ridge_v0 summary:", summary)


if __name__ == "__main__":
    main()
