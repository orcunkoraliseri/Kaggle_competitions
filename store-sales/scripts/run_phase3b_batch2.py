"""Phase 3B Batch 2: Controlled 5-seed ablations for features_v2 (Exp 2, 3, 6),
horizon-bucketed GBDTs (Exp 7b), and finishing pass (Exp 8).

Caches full v2 origin frames (149 features) once per t0_train in RAM and subsets
feature blocks cleanly so all ablations share exact bit-identical frames with
zero redundant feature rebuilding.
"""

from __future__ import annotations

import argparse
import gc
import time

import lightgbm as lgb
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
    PanelCache,
    build_panel_cache,
    get_feature_columns,
    get_unopened_stores_at_origin,
)
from store_sales.features_v2 import PanelCacheV2Meta, build_origin_frame_v2
from store_sales.io import HORIZON, PREDS_DIR, REPORTS_DIR, compute_rmse_log, load_raw_data

SEEDS_5 = [101, 202, 303, 404, 505]
CAT_CATEGORIES = {
    "store_nbr": list(range(1, 55)),
    "family_idx": list(range(33)),
    "city_idx": list(range(22)),
    "state_idx": list(range(16)),
    "type_idx": list(range(5)),
    "cluster": list(range(1, 18)),
    "dow": list(range(7)),
}

POOLED_DOW_COLS = [
    "mean_182d",
    "ser_dow_prof_13w",
    "ser_dow_prof_26w",
    "ser_dow_prof_shrunk",
    "store_dow_prof_13w",
    "store_dow_prof_26w",
    "fam_dow_prof_13w",
    "fam_dow_prof_26w",
    "type_fam_dow_prof_26w",
    "cluster_fam_dow_prof_26w",
    "shrunk_dow_level_13w",
    "store_mean_7d",
    "store_mean_28d",
    "store_mean_91d",
    "store_trend_7_28",
    "store_trend_28_91",
    "fam_mean_7d",
    "fam_mean_28d",
    "fam_mean_91d",
    "fam_trend_7_28",
    "fam_trend_28_91",
    "state_fam_mean_7d",
    "state_fam_mean_28d",
    "state_fam_trend_7_28",
    "type_fam_mean_28d",
    "type_fam_trend_7_28",
    "series_diff_store_28d",
    "series_diff_fam_28d",
    "series_share_store_28d",
]

PROMO_RESP_COLS = [
    "promo_uplift_shrunk",
    "promo_uplift_fam",
    "promo_slope_shrunk",
    "promo_pos_rate_365d",
    "promo_expected_lift_d",
    "promo_slope_lift_d",
    "promo_prev1d",
    "promo_next1d",
    "promo_diff_prev1d",
    "promo_diff_next1d",
    "promo_run_len",
    "promo_share_store_d",
    "promo_rel_roll28",
]

DOM_LIFT_COLS = [
    "days_to_month_end",
    "dom_bucket",
    "dom_lift_fam",
    "dom_lift_store",
    "dom_lift_type_fam",
    "dom_lift_ser_shrunk",
]

OIL_COLS = {"oil_ffill", "oil_roll7", "oil_roll28", "oil_diff_28d"}
TIME_PROXY_COLS = OIL_COLS | {"month", "doy", "sin_2", "cos_2", "sin_3", "cos_3", "sin_4", "cos_4"}


class OriginFrameStoreV2:
    """In-memory cache of strictly causal build_origin_frame_v2(cache, t0) slices."""

    def __init__(self, cache: PanelCache) -> None:
        self.cache = cache
        self.meta = PanelCacheV2Meta(cache)
        self._train_frames: dict[str, pd.DataFrame] = {}
        self._eval_frames: dict[str, pd.DataFrame] = {}

    def get_train_origin(self, t0_str: str) -> pd.DataFrame:
        if t0_str not in self._train_frames:
            df_o = build_origin_frame_v2(
                self.cache, t0_str, include_target=True, meta=self.meta,
                add_pooled_dow=True, add_promo_response=True, add_dom_lift=True,
            )
            df_o = df_o[df_o["target_store_open"] & df_o["true_log"].notna()].reset_index(drop=True)
            self._train_frames[t0_str] = df_o
        return self._train_frames[t0_str]

    def get_eval_origin(self, t0_str: str) -> pd.DataFrame:
        if t0_str not in self._eval_frames:
            self._eval_frames[t0_str] = build_origin_frame_v2(
                self.cache, t0_str, include_target=(t0_str != "2017-08-15"), meta=self.meta,
                add_pooled_dow=True, add_promo_response=True, add_dom_lift=True,
            )
        return self._eval_frames[t0_str]

    def build_panel(
        self,
        eval_origin_date: str,
        train_start: str = "2015-07-01",
        rel_window_days: int | None = None,
        stride: int = 7,
    ) -> pd.DataFrame:
        eval_t0 = pd.Timestamp(eval_origin_date)
        if rel_window_days is not None:
            start_dt = max(pd.Timestamp("2014-06-01"), eval_t0 - pd.Timedelta(days=rel_window_days))
        else:
            start_dt = pd.Timestamp(train_start)
        last_train_t0 = eval_t0 - pd.Timedelta(days=HORIZON)
        origins = []
        cur = last_train_t0
        while cur >= start_dt:
            origins.append(cur.strftime("%Y-%m-%d"))
            cur -= pd.Timedelta(days=stride)
        origins.reverse()
        panel = pd.concat([self.get_train_origin(o) for o in origins], ignore_index=True)
        assert pd.to_datetime(panel["date"]).max() <= eval_t0, "LEAKAGE detected in v2 panel!"
        return panel


def prepare_xgb_df(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    out = df[feat_cols].copy()
    for c in CAT_FEATURES_GBDT:
        if c in out.columns:
            dtype = pd.CategoricalDtype(categories=CAT_CATEGORIES[c], ordered=False)
            out[c] = out[c].astype(np.int32).astype(dtype)
    return out


def compute_baseline_v2(df: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "raw":
        return np.zeros(len(df), dtype=np.float32)
    m28 = df["mean_28d"].to_numpy(dtype=np.float32)
    m91 = df["mean_91d"].to_numpy(dtype=np.float32)
    b_m28 = np.where(np.isfinite(m28), m28, np.where(np.isfinite(m91), m91, 0.0)).astype(np.float32)
    if mode == "mean28":
        return b_m28
    if mode == "shrunk_13w":
        s13 = df["shrunk_dow_level_13w"].to_numpy(dtype=np.float32)
        return np.where(np.isfinite(s13), s13, b_m28).astype(np.float32)
    raise ValueError(f"Unknown baseline_mode={mode}")


def compute_weights(panel_df: pd.DataFrame, eval_origin_date: str, half_life_days: float | None) -> np.ndarray | None:
    if half_life_days is None or half_life_days <= 0:
        return None
    eval_t0 = pd.Timestamp(eval_origin_date)
    age = np.maximum((eval_t0 - pd.to_datetime(panel_df["date"])).dt.days.to_numpy(dtype=np.float64), 0.0)
    return np.power(0.5, age / float(half_life_days)).astype(np.float32)


def get_xgb_params(device: str = "cuda", lr: float = 0.05, max_depth: int = 7, min_child_weight: int = 50, colsample: float = 0.75, reg_lambda: float = 5.0) -> dict:
    return {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": device,
        "enable_categorical": True,
        "max_depth": max_depth,
        "learning_rate": lr,
        "subsample": 0.8,
        "colsample_bytree": colsample,
        "min_child_weight": min_child_weight,
        "reg_alpha": 1.0,
        "reg_lambda": reg_lambda,
        "max_bin": 256,
        "n_jobs": -1,
    }


def get_lgb_params(lr: float = 0.05, num_leaves: int = 63, min_child_samples: int = 50, colsample: float = 0.75, reg_lambda: float = 5.0) -> dict:
    return {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "min_child_samples": min_child_samples,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": colsample,
        "reg_alpha": 1.0,
        "reg_lambda": reg_lambda,
        "n_jobs": -1,
        "verbose": -1,
    }


def calibrate_n_est(
    store: OriginFrameStoreV2,
    tune_folds: pd.DataFrame,
    model_type: str,
    feat_cols: list[str],
    baseline_mode: str,
    half_life_days: float | None,
    rel_window_days: int | None,
    lr: float = 0.05,
    max_depth: int = 7,
    num_leaves: int = 63,
    min_child: int = 50,
    colsample: float = 0.75,
    reg_lambda: float = 5.0,
    h_bucket: tuple[int, int] | None = None,
    device: str = "cuda",
) -> int:
    best_iters = []
    max_trees = 5000 if lr <= 0.03 else 3000
    cat_cols_used = [c for c in CAT_FEATURES_GBDT if c in feat_cols]

    for _, frow in tune_folds.iterrows():
        t0 = pd.Timestamp(frow["origin_date"])
        t0_inner = (t0 - pd.Timedelta(days=16)).strftime("%Y-%m-%d")
        panel_tr = store.build_panel(t0_inner, rel_window_days=rel_window_days)
        val_in = store.get_eval_origin(t0_inner)
        val_in = val_in[val_in["target_store_open"] & val_in["true_log"].notna()].reset_index(drop=True)

        if h_bucket is not None:
            lo_h, hi_h = h_bucket
            panel_tr = panel_tr[(panel_tr["h"] >= lo_h) & (panel_tr["h"] <= hi_h)].reset_index(drop=True)
            val_in = val_in[(val_in["h"] >= lo_h) & (val_in["h"] <= hi_h)].reset_index(drop=True)

        y_tr = panel_tr["true_log"].to_numpy(dtype=np.float32) - compute_baseline_v2(panel_tr, baseline_mode)
        y_va = val_in["true_log"].to_numpy(dtype=np.float32) - compute_baseline_v2(val_in, baseline_mode)
        w_tr = compute_weights(panel_tr, t0_inner, half_life_days)

        if model_type == "xgb":
            X_tr = prepare_xgb_df(panel_tr, feat_cols)
            X_va = prepare_xgb_df(val_in, feat_cols)
            model = xgb.XGBRegressor(
                **get_xgb_params(device, lr=lr, max_depth=max_depth, min_child_weight=min_child, colsample=colsample, reg_lambda=reg_lambda),
                n_estimators=max_trees,
                early_stopping_rounds=120,
                random_state=42,
            )
            model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)], verbose=False)
            bi = int(model.best_iteration) + 1
        else:
            model = lgb.LGBMRegressor(
                **get_lgb_params(lr=lr, num_leaves=num_leaves, min_child_samples=min_child, colsample=colsample, reg_lambda=reg_lambda),
                n_estimators=max_trees,
                random_state=42,
            )
            model.fit(
                panel_tr[feat_cols],
                y_tr,
                sample_weight=w_tr,
                eval_set=[(val_in[feat_cols], y_va)],
                categorical_feature=cat_cols_used,
                callbacks=[lgb.early_stopping(120, verbose=False)],
            )
            bi = int(model.best_iteration_)
        best_iters.append(bi)
        print(f"    [cal {model_type} hb={h_bucket}] {frow['fold_id']} -> best_iter={bi}", flush=True)
        del panel_tr, val_in
        gc.collect()

    fixed_n = int(round(float(np.mean(best_iters)) * 1.05))
    fixed_n = max(250, min(fixed_n, max_trees))
    print(f"    [cal {model_type} hb={h_bucket}] Fixed n_est={fixed_n} (from {best_iters})", flush=True)
    return fixed_n


def fit_predict_origin(
    store: OriginFrameStoreV2,
    origin_date: str,
    model_type: str,
    feat_cols: list[str],
    n_est_map: dict[tuple[int, int] | None, int],
    seeds: list[int],
    baseline_mode: str,
    half_life_days: float | None,
    rel_window_days: int | None,
    lr: float = 0.05,
    max_depth: int = 7,
    num_leaves: int = 63,
    min_child: int = 50,
    colsample: float = 0.75,
    reg_lambda: float = 5.0,
    device: str = "cuda",
) -> tuple[pd.DataFrame, np.ndarray]:
    unopened = get_unopened_stores_at_origin(store.cache, origin_date)
    train_df = store.build_panel(origin_date, rel_window_days=rel_window_days)
    eval_df = store.get_eval_origin(origin_date)
    b_ev = compute_baseline_v2(eval_df, baseline_mode)
    cat_cols_used = [c for c in CAT_FEATURES_GBDT if c in feat_cols]

    final_pred = np.zeros(len(eval_df), dtype=np.float64)

    for h_bucket, n_est in n_est_map.items():
        if h_bucket is None:
            tr_sub = train_df
            ev_idx = np.arange(len(eval_df))
            ev_sub = eval_df
        else:
            lo_h, hi_h = h_bucket
            tr_sub = train_df[(train_df["h"] >= lo_h) & (train_df["h"] <= hi_h)].reset_index(drop=True)
            ev_mask = ((eval_df["h"] >= lo_h) & (eval_df["h"] <= hi_h)).to_numpy()
            ev_idx = np.where(ev_mask)[0]
            ev_sub = eval_df.iloc[ev_idx].reset_index(drop=True)

        y_tr = tr_sub["true_log"].to_numpy(dtype=np.float32) - compute_baseline_v2(tr_sub, baseline_mode)
        w_tr = compute_weights(tr_sub, origin_date, half_life_days)
        b_sub = b_ev[ev_idx]

        if model_type == "xgb":
            X_tr = prepare_xgb_df(tr_sub, feat_cols)
            X_ev = prepare_xgb_df(ev_sub, feat_cols)
        else:
            X_tr = tr_sub[feat_cols]
            X_ev = ev_sub[feat_cols]

        bucket_pred = np.zeros(len(ev_sub), dtype=np.float64)
        for sd in seeds:
            if model_type == "xgb":
                model = xgb.XGBRegressor(
                    **get_xgb_params(device, lr=lr, max_depth=max_depth, min_child_weight=min_child, colsample=colsample, reg_lambda=reg_lambda),
                    n_estimators=n_est,
                    random_state=sd,
                )
                model.fit(X_tr, y_tr, sample_weight=w_tr, verbose=False)
                raw_p = model.predict(X_ev)
            else:
                model = lgb.LGBMRegressor(
                    **get_lgb_params(lr=lr, num_leaves=num_leaves, min_child_samples=min_child, colsample=colsample, reg_lambda=reg_lambda),
                    n_estimators=n_est,
                    random_state=sd,
                )
                model.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=cat_cols_used)
                raw_p = model.predict(X_ev)
            bucket_pred += np.clip(b_sub + raw_p, 0.0, None)
        final_pred[ev_idx] = bucket_pred / len(seeds)

    pred_log = final_pred.astype(np.float32)
    if unopened:
        pred_log[eval_df["store_nbr"].isin(unopened).to_numpy()] = 0.0
    del train_df
    gc.collect()
    return eval_df, pred_log


def run_spec(
    store: OriginFrameStoreV2,
    all_folds: pd.DataFrame,
    tune_folds: pd.DataFrame,
    ref_oof: pd.DataFrame,
    gate: float,
    run_id: str,
    model_type: str,
    feat_cols: list[str],
    feature_label: str,
    baseline_mode: str,
    half_life_days: float | None = None,
    rel_window_days: int | None = None,
    buckets: list[tuple[int, int] | None] = [None],
    lr: float = 0.05,
    max_depth: int = 7,
    num_leaves: int = 63,
    min_child: int = 50,
    colsample: float = 0.75,
    reg_lambda: float = 5.0,
    device: str = "cuda",
    skip_existing: bool = False,
    log_path: str = "",
) -> None:
    if skip_existing and (PREDS_DIR / f"{run_id}.npz").exists():
        print(f"[SKIP EXISTING] {run_id}", flush=True)
        return

    print(f"\n=== RUNNING {run_id} ({model_type}, feats={len(feat_cols)}, base={baseline_mode}, hl={half_life_days}, buckets={buckets}, lr={lr}) ===", flush=True)
    t0 = time.perf_counter()
    n_est_map = {}
    for hb in buckets:
        n_est_map[hb] = calibrate_n_est(
            store, tune_folds, model_type, feat_cols, baseline_mode, half_life_days, rel_window_days,
            lr=lr, max_depth=max_depth, num_leaves=num_leaves, min_child=min_child,
            colsample=colsample, reg_lambda=reg_lambda, h_bucket=hb, device=device,
        )

    oof_parts = []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        seeds = [42] if str(frow["tier"]) == "tune" else SEEDS_5
        t_f = time.perf_counter()
        ev_df, pred_log = fit_predict_origin(
            store, origin, model_type, feat_cols, n_est_map, seeds, baseline_mode, half_life_days, rel_window_days,
            lr=lr, max_depth=max_depth, num_leaves=num_leaves, min_child=min_child,
            colsample=colsample, reg_lambda=reg_lambda, device=device,
        )
        unopened = get_unopened_stores_at_origin(store.cache, origin)
        masks = build_eval_masks(ev_df, fid, unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_log[masks["clean_mask"]])
        print(f"  [{run_id}] {fid} ({origin}, n_seeds={len(seeds)}) -> clean={sc:.5f} ({time.perf_counter()-t_f:.1f}s)", flush=True)
        oof_parts.append(pd.DataFrame({
            "fold_id": fid,
            "tier": str(frow["tier"]),
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [store.cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "pred_log": pred_log,
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))

    test_ev, test_pred_log = fit_predict_origin(
        store, "2017-08-15", model_type, feat_cols, n_est_map, SEEDS_5, baseline_mode, half_life_days, rel_window_days,
        lr=lr, max_depth=max_depth, num_leaves=num_leaves, min_child=min_child,
        colsample=colsample, reg_lambda=reg_lambda, device=device,
    )
    dt = time.perf_counter() - t0
    peak_mb = get_peak_ram_mb()

    oof_df = pd.concat(oof_parts, ignore_index=True)
    summary = summarize_oof(oof_df, ref_oof_df=ref_oof)
    ref_sum = summarize_oof(ref_oof)
    delta = float(summary["delta_vs_ref"])
    wins = int(summary["conf_wins_of_4"])
    d_c1 = float(summary["conf_01_aug16"]) - float(ref_sum["conf_01_aug16"])
    d_c4 = float(summary["conf_04_aug17"]) - float(ref_sum["conf_04_aug17"])
    passed = (delta <= -gate) and (wins >= 3) and (d_c1 <= 0.0015) and (d_c4 <= 0.0015)
    decision = "KEEP_GATED" if passed else ("DIVERSITY_CANDIDATE" if delta <= 0.0015 else "REJECT")

    save_prediction_archive(
        run_id,
        oof_df,
        test_ev["id"].to_numpy(dtype=np.int64),
        test_pred_log,
        SEEDS_5,
        {
            "model": f"{model_type}_{baseline_mode}",
            "feature_label": feature_label,
            "n_features": len(feat_cols),
            "n_est_map": {str(k): v for k, v in n_est_map.items()},
            "half_life_days": half_life_days,
            "rel_window_days": rel_window_days,
            "lr": lr,
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "min_child": min_child,
            "colsample": colsample,
            "reg_lambda": reg_lambda,
            "seeds": SEEDS_5,
        },
    )
    win_lab = f"last {rel_window_days}d..t0" if rel_window_days else "2015-07-01..t0"
    if half_life_days:
        win_lab += f" (hl={int(half_life_days)}d)"
    log_kwargs = {"log_path": REPORTS_DIR / log_path} if log_path else {}
    log_experiment({
        "run_id": run_id,
        "model_family": f"{model_type}_{baseline_mode}" + ("_hb" if len(buckets) > 1 else ""),
        "feature_set": feature_label,
        "train_window": win_lab,
        "seeds": "42 (tune) / 101..505 (conf,test)",
        **summary,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": decision,
        "notes": f"n_est={list(n_est_map.values())}, lr={lr}, d_5s={delta:+.5f}, d_c1={d_c1:+.5f}, d_c4={d_c4:+.5f}",
    }, **log_kwargs)
    print(f"  => {run_id} DONE: conf_clean={summary['conf_clean_rmsle']:.5f} (d={delta:+.5f}, w={wins}/4, 2017={summary['conf_2017_rmsle']:.5f}) -> {decision}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gate", type=float, default=0.0008)
    parser.add_argument("--half-life", type=float, default=0.0, help="Recency half-life in days (0=off)")
    parser.add_argument("--drop-oil", action="store_true")
    parser.add_argument("--drop-time-proxy", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--log-file", type=str, default="", help="Optional separate CSV name under reports/")
    args = parser.parse_args()

    raw = load_raw_data()
    cache = build_panel_cache(raw)
    store = OriginFrameStoreV2(cache)
    tune_folds = load_folds(tiers=["tune"])
    all_folds = load_folds(tiers=["tune", "conf"])
    ref_oof, _, _, _ = load_prediction_archive("xgb_v0_5seed")

    sample_ev = store.get_eval_origin("2017-07-14")
    all_v2_cols = get_feature_columns(sample_ev)
    extra_set = set(POOLED_DOW_COLS) | set(PROMO_RESP_COLS) | set(DOM_LIFT_COLS)
    v0_cols = [c for c in all_v2_cols if c not in extra_set]

    drop_set: set[str] = set()
    if args.drop_time_proxy:
        drop_set = TIME_PROXY_COLS
    elif args.drop_oil:
        drop_set = OIL_COLS

    def _filt(cols: list[str]) -> list[str]:
        return [c for c in cols if c not in drop_set]

    f_dow = _filt(v0_cols + POOLED_DOW_COLS)
    f_promo = _filt(v0_cols + PROMO_RESP_COLS)
    f_dom = _filt(v0_cols + DOM_LIFT_COLS)
    f_all = _filt(v0_cols + POOLED_DOW_COLS + PROMO_RESP_COLS + DOM_LIFT_COLS)
    hl = args.half_life if args.half_life > 0 else None
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    specs = [
        # LightGBM v2 ablations (ideal for local 20-CPU execution in parallel with Speed A100!)
        ("lgb_v2_all_res13w", "lgb", f_all, "v2_all", "shrunk_13w", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("lgb_v2_all_raw", "lgb", f_all, "v2_all", "raw", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("lgb_v2_dow", "lgb", f_dow, "v2_pooled_dow", "raw", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("lgb_v2_promo", "lgb", f_promo, "v2_promo_resp", "raw", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("lgb_v2_dom", "lgb", f_dom, "v2_dom_lift", "raw", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("lgb_v2_fin_res13w", "lgb", f_all, "v2_all", "shrunk_13w", hl, None, [None], 0.025, 7, 79, 60, 0.70, 8.0),
        # XGBoost CUDA v2 ablations (Speed A100)
        ("xgb_v2_all_res13w", "xgb", f_all, "v2_all", "shrunk_13w", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2_all_raw", "xgb", f_all, "v2_all", "raw", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2_dow", "xgb", f_dow, "v2_pooled_dow", "raw", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2_promo", "xgb", f_promo, "v2_promo_resp", "raw", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2_dom", "xgb", f_dom, "v2_dom_lift", "raw", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2_all_res28", "xgb", f_all, "v2_all", "mean28", hl, None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        # Exp 7b: Horizon-bucketed residual XGB (h=1..7, 8..14, 15..16)
        ("xgb_v2_hbucket_res13w", "xgb", f_all, "v2_all", "shrunk_13w", hl, None, [(1, 7), (8, 14), (15, 16)], 0.05, 7, 63, 50, 0.75, 5.0),
        # Exp 8: Finishing pass (lower lr=0.025, deeper regularization) on v2_all
        ("xgb_v2_fin_res13w", "xgb", f_all, "v2_all", "shrunk_13w", hl, None, [None], 0.025, 7, 63, 60, 0.70, 8.0),
    ]

    for sp in specs:
        rid = sp[0]
        if only_set is not None and rid not in only_set:
            continue
        run_spec(
            store, all_folds, tune_folds, ref_oof, args.gate,
            run_id=sp[0], model_type=sp[1], feat_cols=sp[2], feature_label=sp[3],
            baseline_mode=sp[4], half_life_days=sp[5], rel_window_days=sp[6],
            buckets=sp[7], lr=sp[8], max_depth=sp[9], num_leaves=sp[10],
            min_child=sp[11], colsample=sp[12], reg_lambda=sp[13],
            device=args.device, skip_existing=args.skip_existing, log_path=args.log_file,
        )


if __name__ == "__main__":
    main()
