"""Phase 3B Batch 1: Null seed calibration, dense-origin diagnostic, and causal_v0 ablations.

Runs strictly on cached causal_v0 frames (zero redundant rebuilds, bit-identical to uncached):
  - Step 0: xgb_v0_null (seeds 404,505,606) + xgb_v0_5seed (seeds 101..505) + noise-gate report
  - Diag  : dense-origin horizon vs date fixed-effects diagnostic (2017-06-30..2017-07-30)
  - Exp 1 : residual targets (xgb_res_mean28, xgb_res_sd4w, lgb_res_mean28)
  - Exp 4 : recency weighting & relative window & earthquake weight=0
  - Exp 5 : drop absolute-time proxies (xgb_no_oil, xgb_no_time_proxy)

All confirmation runs use 5 seeds [101, 202, 303, 404, 505] (disjoint from locked audit [701, 702, 703]).
"""

from __future__ import annotations

import argparse
import gc
import time
from typing import Callable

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
    build_origin_frame,
    build_panel_cache,
    get_feature_columns,
    get_unopened_stores_at_origin,
)
from store_sales.io import HORIZON, PREDS_DIR, REPORTS_DIR, compute_rmse_log, load_raw_data

SEEDS_5 = [101, 202, 303, 404, 505]
SEEDS_NULL = [404, 505, 606]
SEEDS_6 = [101, 202, 303, 404, 505, 606]

CAT_CATEGORIES = {
    "store_nbr": list(range(1, 55)),
    "family_idx": list(range(33)),
    "city_idx": list(range(22)),
    "state_idx": list(range(16)),
    "type_idx": list(range(5)),
    "cluster": list(range(1, 18)),
    "dow": list(range(7)),
}

OIL_COLS = {"oil_ffill", "oil_roll7", "oil_roll28", "oil_diff_28d"}
TIME_PROXY_COLS = OIL_COLS | {"month", "doy", "sin_2", "cos_2", "sin_3", "cos_3", "sin_4", "cos_4"}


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


def get_lgb_params() -> dict:
    return {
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


class OriginFrameStore:
    """In-memory cache of strictly causal build_origin_frame(cache, t0) slices.

    Because build_origin_frame(cache, t0) depends ONLY on data <= t0 (sales/tx) and
    <= t0 + 16 (promo/oil), reusing already-built training origins across folds and
    ablations is bit-identical to rebuilding from scratch.
    """

    def __init__(self, cache: PanelCache) -> None:
        self.cache = cache
        self._train_frames: dict[str, pd.DataFrame] = {}
        self._eval_frames: dict[str, pd.DataFrame] = {}

    def get_train_origin(self, t0_str: str) -> pd.DataFrame:
        if t0_str not in self._train_frames:
            df_o = build_origin_frame(self.cache, t0_str, include_target=True)
            df_o = df_o[df_o["target_store_open"] & df_o["true_log"].notna()].reset_index(drop=True)
            self._train_frames[t0_str] = df_o
        return self._train_frames[t0_str]

    def get_eval_origin(self, t0_str: str) -> pd.DataFrame:
        if t0_str not in self._eval_frames:
            self._eval_frames[t0_str] = build_origin_frame(
                self.cache, t0_str, include_target=(t0_str != "2017-08-15")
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
        assert pd.to_datetime(panel["date"]).max() <= eval_t0, "LEAKAGE detected in cached panel!"
        return panel


def prepare_xgb_df(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    out = df[feat_cols].copy()
    for c in CAT_FEATURES_GBDT:
        if c in out.columns:
            dtype = pd.CategoricalDtype(categories=CAT_CATEGORIES[c], ordered=False)
            out[c] = out[c].astype(np.int32).astype(dtype)
    return out


def compute_baseline(df: pd.DataFrame, mode: str) -> np.ndarray:
    """Strictly causal per-row baseline b <= t0 for residual target training."""
    if mode == "raw":
        return np.zeros(len(df), dtype=np.float32)
    m28 = df["mean_28d"].to_numpy(dtype=np.float32)
    m91 = df["mean_91d"].to_numpy(dtype=np.float32)
    b_m28 = np.where(np.isfinite(m28), m28, np.where(np.isfinite(m91), m91, 0.0)).astype(np.float32)
    if mode == "mean28":
        return b_m28
    if mode == "sd4w_shrunk":
        sdw = df["same_dow_wmean_4w"].to_numpy(dtype=np.float32)
        b_sd = np.where(np.isfinite(sdw), 0.5 * sdw + 0.5 * b_m28, b_m28).astype(np.float32)
        return b_sd
    raise ValueError(f"Unknown baseline mode: {mode}")


def compute_sample_weights(
    panel_df: pd.DataFrame,
    eval_origin_date: str,
    half_life_days: float | None = None,
    eq_weight: float = 1.0,
) -> np.ndarray | None:
    if half_life_days is None and eq_weight == 1.0:
        return None
    dates = pd.to_datetime(panel_df["date"])
    w = np.ones(len(panel_df), dtype=np.float32)
    if half_life_days is not None:
        eval_t0 = pd.Timestamp(eval_origin_date)
        age = np.maximum((eval_t0 - dates).dt.days.to_numpy(dtype=np.float64), 0.0)
        w *= np.power(0.5, age / float(half_life_days)).astype(np.float32)
    if eq_weight != 1.0:
        in_eq = ((dates >= pd.Timestamp("2016-04-16")) & (dates <= pd.Timestamp("2016-05-15"))).to_numpy()
        w = np.where(in_eq, w * np.float32(eq_weight), w).astype(np.float32)
    return w


def calibrate_n_est(
    store: OriginFrameStore,
    tune_folds: pd.DataFrame,
    model_type: str,
    feat_cols: list[str],
    baseline_mode: str = "raw",
    rel_window_days: int | None = None,
    half_life_days: float | None = None,
    eq_weight: float = 1.0,
    device: str = "cuda",
) -> int:
    """Calibrate fixed n_estimators strictly on inner t0-16d holdouts inside tune_01..03."""
    best_iters = []
    cat_cols_used = [c for c in CAT_FEATURES_GBDT if c in feat_cols]
    for _, frow in tune_folds.iterrows():
        t0 = pd.Timestamp(frow["origin_date"])
        t0_inner = (t0 - pd.Timedelta(days=16)).strftime("%Y-%m-%d")
        panel_tr = store.build_panel(t0_inner, rel_window_days=rel_window_days)
        val_in = store.get_eval_origin(t0_inner)
        val_in = val_in[val_in["target_store_open"] & val_in["true_log"].notna()].reset_index(drop=True)

        b_tr = compute_baseline(panel_tr, baseline_mode)
        b_va = compute_baseline(val_in, baseline_mode)
        y_tr = panel_tr["true_log"].to_numpy(dtype=np.float32) - b_tr
        y_va = val_in["true_log"].to_numpy(dtype=np.float32) - b_va
        w_tr = compute_sample_weights(panel_tr, t0_inner, half_life_days=half_life_days, eq_weight=eq_weight)

        if model_type == "xgb":
            X_tr = prepare_xgb_df(panel_tr, feat_cols)
            X_va = prepare_xgb_df(val_in, feat_cols)
            model = xgb.XGBRegressor(**get_xgb_params(device), n_estimators=3000, early_stopping_rounds=100, random_state=42)
            model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)], verbose=False)
            bi = int(model.best_iteration) + 1
        elif model_type == "lgb":
            model = lgb.LGBMRegressor(**get_lgb_params(), n_estimators=3000, random_state=42)
            model.fit(
                panel_tr[feat_cols],
                y_tr,
                sample_weight=w_tr,
                eval_set=[(val_in[feat_cols], y_va)],
                categorical_feature=cat_cols_used,
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            bi = int(model.best_iteration_)
        else:
            raise ValueError(model_type)
        best_iters.append(bi)
        print(f"    [calibrate {model_type}] {frow['fold_id']} inner={t0_inner} -> best_iter={bi}", flush=True)
        del panel_tr, val_in
        gc.collect()

    fixed_n = int(round(float(np.mean(best_iters)) * 1.05))
    fixed_n = max(300, min(fixed_n, 2500))
    print(f"    [calibrate {model_type}] Fixed n_estimators={fixed_n} (from {best_iters})", flush=True)
    return fixed_n


def fit_predict_origin_per_seed(
    store: OriginFrameStore,
    origin_date: str,
    model_type: str,
    feat_cols: list[str],
    n_estimators: int,
    seeds: list[int],
    baseline_mode: str = "raw",
    rel_window_days: int | None = None,
    half_life_days: float | None = None,
    eq_weight: float = 1.0,
    device: str = "cuda",
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Train across seeds on cached panel and return per-seed clipped log1p predictions."""
    unopened = get_unopened_stores_at_origin(store.cache, origin_date)
    train_df = store.build_panel(origin_date, rel_window_days=rel_window_days)
    eval_df = store.get_eval_origin(origin_date)

    b_tr = compute_baseline(train_df, baseline_mode)
    b_ev = compute_baseline(eval_df, baseline_mode)
    y_tr = train_df["true_log"].to_numpy(dtype=np.float32) - b_tr
    w_tr = compute_sample_weights(train_df, origin_date, half_life_days=half_life_days, eq_weight=eq_weight)

    cat_cols_used = [c for c in CAT_FEATURES_GBDT if c in feat_cols]
    unopened_mask = eval_df["store_nbr"].isin(unopened).to_numpy() if unopened else None

    if model_type == "xgb":
        X_tr = prepare_xgb_df(train_df, feat_cols)
        X_ev = prepare_xgb_df(eval_df, feat_cols)
    else:
        X_tr = train_df[feat_cols]
        X_ev = eval_df[feat_cols]

    seed_preds: dict[int, np.ndarray] = {}
    for sd in seeds:
        if model_type == "xgb":
            model = xgb.XGBRegressor(**get_xgb_params(device), n_estimators=n_estimators, random_state=sd)
            model.fit(X_tr, y_tr, sample_weight=w_tr, verbose=False)
            raw_pred = model.predict(X_ev)
        else:
            model = lgb.LGBMRegressor(**get_lgb_params(), n_estimators=n_estimators, random_state=sd)
            model.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=cat_cols_used)
            raw_pred = model.predict(X_ev)
        # Clip AFTER adding baseline back (critical for negative residuals!)
        pred_log = np.clip(b_ev + raw_pred, 0.0, None).astype(np.float32)
        if unopened_mask is not None:
            pred_log[unopened_mask] = 0.0
        seed_preds[sd] = pred_log

    del train_df, X_tr
    gc.collect()
    return eval_df, seed_preds


def pack_oof_df(cache: PanelCache, parts: list[tuple[pd.Series, pd.DataFrame, np.ndarray]]) -> pd.DataFrame:
    rows = []
    for frow, ev_df, pred_log in parts:
        unopened = get_unopened_stores_at_origin(cache, str(frow["origin_date"]))
        masks = build_eval_masks(ev_df, str(frow["fold_id"]), unopened)
        rows.append(pd.DataFrame({
            "fold_id": str(frow["fold_id"]),
            "tier": str(frow["tier"]),
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "pred_log": pred_log.astype(np.float32),
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))
    return pd.concat(rows, ignore_index=True)


def run_step0_null_and_5seed(
    store: OriginFrameStore,
    all_folds: pd.DataFrame,
    feat_cols: list[str],
    device: str = "cuda",
    skip_existing: bool = False,
) -> tuple[pd.DataFrame, float]:
    """Run 6 seeds [101..606] for xgb_v0, calibrate sigma_null, and save xgb_v0_null + xgb_v0_5seed."""
    p_null = PREDS_DIR / "xgb_v0_null.npz"
    p_5s = PREDS_DIR / "xgb_v0_5seed.npz"
    ref_v0_oof, _, _, _ = load_prediction_archive("xgb_v0")

    if skip_existing and p_null.exists() and p_5s.exists():
        print("[STEP 0] Reusing existing xgb_v0_null & xgb_v0_5seed archives.", flush=True)
        oof_null, _, _, _ = load_prediction_archive("xgb_v0_null")
        oof_5s, _, _, _ = load_prediction_archive("xgb_v0_5seed")
        diffs = []
        for fid in ["conf_01", "conf_02", "conf_03", "conf_04"]:
            s_a = ref_v0_oof[(ref_v0_oof["fold_id"] == fid) & ref_v0_oof["clean_mask"]]
            s_b = oof_null[(oof_null["fold_id"] == fid) & oof_null["clean_mask"]]
            diffs.append(compute_rmse_log(s_b["true_log"], s_b["pred_log"]) - compute_rmse_log(s_a["true_log"], s_a["pred_log"]))
        sigma_null = float(np.std(diffs, ddof=1) / np.sqrt(4.0))
        gate = max(0.0008, 2.0 * max(abs(float(np.mean(diffs))), sigma_null))
        print(f"[STEP 0] Cached null mean_diff={np.mean(diffs):+.5f}, per-fold={np.round(diffs, 5).tolist()}, gate={gate:.5f}", flush=True)
        return oof_5s, gate

    print("\n=== STEP 0: NULL SEED CALIBRATION (xgb_v0_null + xgb_v0_5seed) ===", flush=True)
    t0 = time.perf_counter()
    n_est = 976  # Exact xgb_v0 calibrated n_estimators

    parts_null = []
    parts_5s = []
    parts_123 = []
    per_seed_fold_scores: dict[int, dict[str, float]] = {sd: {} for sd in SEEDS_6}

    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        tier = str(frow["tier"])
        seeds_to_run = [42] if tier == "tune" else SEEDS_6
        t_f = time.perf_counter()
        ev_df, sp = fit_predict_origin_per_seed(
            store, origin, "xgb", feat_cols, n_est, seeds_to_run, baseline_mode="raw", device=device
        )
        unopened = get_unopened_stores_at_origin(store.cache, origin)
        masks = build_eval_masks(ev_df, fid, unopened)
        if tier == "tune":
            p_tune = sp[42]
            parts_null.append((frow, ev_df, p_tune))
            parts_5s.append((frow, ev_df, p_tune))
            parts_123.append((frow, ev_df, p_tune))
            sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], p_tune[masks["clean_mask"]])
            print(f"  [Step0] {fid} tune seed=42 -> {sc:.5f} ({time.perf_counter()-t_f:.1f}s)", flush=True)
        else:
            for sd in SEEDS_6:
                per_seed_fold_scores[sd][fid] = compute_rmse_log(
                    ev_df.loc[masks["clean_mask"], "true_log"], sp[sd][masks["clean_mask"]]
                )
            p_123 = np.mean([sp[s] for s in [101, 202, 303]], axis=0).astype(np.float32)
            p_null = np.mean([sp[s] for s in SEEDS_NULL], axis=0).astype(np.float32)
            p_5s = np.mean([sp[s] for s in SEEDS_5], axis=0).astype(np.float32)
            parts_123.append((frow, ev_df, p_123))
            parts_null.append((frow, ev_df, p_null))
            parts_5s.append((frow, ev_df, p_5s))
            sc_123 = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], p_123[masks["clean_mask"]])
            sc_null = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], p_null[masks["clean_mask"]])
            sc_5s = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], p_5s[masks["clean_mask"]])
            print(f"  [Step0] {fid} 3s[101..303]={sc_123:.5f} null[404..606]={sc_null:.5f} 5s[101..505]={sc_5s:.5f} ({time.perf_counter()-t_f:.1f}s)", flush=True)

    # Test predictions (6 seeds)
    test_ev, sp_test = fit_predict_origin_per_seed(
        store, "2017-08-15", "xgb", feat_cols, n_est, SEEDS_6, baseline_mode="raw", device=device
    )
    test_ids = test_ev["id"].to_numpy(dtype=np.int64)
    test_null = np.mean([sp_test[s] for s in SEEDS_NULL], axis=0).astype(np.float32)
    test_5s = np.mean([sp_test[s] for s in SEEDS_5], axis=0).astype(np.float32)
    dt = time.perf_counter() - t0
    peak_mb = get_peak_ram_mb()

    oof_123 = pack_oof_df(store.cache, parts_123)
    oof_null = pack_oof_df(store.cache, parts_null)
    oof_5s = pack_oof_df(store.cache, parts_5s)

    # Noise statistics across 6 individual seeds & 3-seed null vs 3-seed xgb_v0
    seed_means = {sd: float(np.mean(list(per_seed_fold_scores[sd].values()))) for sd in SEEDS_6}
    per_fold_stds = {
        fid: float(np.std([per_seed_fold_scores[sd][fid] for sd in SEEDS_6], ddof=1))
        for fid in ["conf_01", "conf_02", "conf_03", "conf_04"]
    }
    single_seed_mean_sigma = float(np.std(list(seed_means.values()), ddof=1))
    # Empirical diff between independent 3-seed banks [101,202,303] vs [404,505,606]
    sum_123 = summarize_oof(oof_123, ref_oof_df=ref_v0_oof)
    sum_null = summarize_oof(oof_null, ref_oof_df=ref_v0_oof)
    sum_5s = summarize_oof(oof_5s, ref_oof_df=ref_v0_oof)

    # Theoretical 5-seed diff sigma from single-seed variance: sqrt(2/5) * single_seed_mean_sigma
    sigma_diff_3s = float(np.sqrt(2.0 / 3.0) * single_seed_mean_sigma)
    sigma_diff_5s = float(np.sqrt(2.0 / 5.0) * single_seed_mean_sigma)
    null_abs_diff = abs(float(sum_null["delta_vs_ref"]))
    gate = max(0.0008, 2.0 * max(sigma_diff_5s, null_abs_diff))

    save_prediction_archive(
        "xgb_v0_null",
        oof_null,
        test_ids,
        test_null,
        SEEDS_NULL,
        {"model": "xgb_direct", "n_estimators": n_est, "device": device, "seeds": SEEDS_NULL, "purpose": "null_noise_calibration"},
    )
    log_experiment({
        "run_id": "xgb_v0_null",
        "model_family": "xgb_direct",
        "feature_set": "causal_v0",
        "train_window": "2015-07-01..t0 (stride=7)",
        "seeds": "42 (tune) / 404,505,606 (conf,test)",
        **sum_null,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": "NULL_CALIBRATION",
        "notes": f"Null repeat vs xgb_v0: delta={sum_null['delta_vs_ref']:+.5f}, 1s_mean_sigma={single_seed_mean_sigma:.5f}, 5s_diff_sigma={sigma_diff_5s:.5f}, gate={gate:.5f}",
    })

    save_prediction_archive(
        "xgb_v0_5seed",
        oof_5s,
        test_ids,
        test_5s,
        SEEDS_5,
        {"model": "xgb_direct", "n_estimators": n_est, "device": device, "seeds": SEEDS_5, "purpose": "phase3b_5seed_anchor"},
    )
    log_experiment({
        "run_id": "xgb_v0_5seed",
        "model_family": "xgb_direct",
        "feature_set": "causal_v0",
        "train_window": "2015-07-01..t0 (stride=7)",
        "seeds": "42 (tune) / 101..505 (conf,test)",
        **sum_5s,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": "ANCHOR_5SEED",
        "notes": f"5-seed anchor (delta vs 3s xgb_v0={sum_5s['delta_vs_ref']:+.5f}; recheck 3s[101..303] diff={sum_123['delta_vs_ref']:+.5f})",
    })

    report_lines = [
        "=== STEP 0: NULL NOISE CALIBRATION REPORT ===",
        f"Logged xgb_v0 [101,202,303] vs re-run [101,202,303] delta: {sum_123['delta_vs_ref']:+.5f}",
        f"Null repeat xgb_v0_null [404,505,606] conf_clean: {sum_null['conf_clean_rmsle']:.5f} (delta vs xgb_v0: {sum_null['delta_vs_ref']:+.5f}, wins={sum_null['conf_wins_of_4']}/4)",
        f"5-seed anchor xgb_v0_5seed [101..505] conf_clean: {sum_5s['conf_clean_rmsle']:.5f}, conf_2017: {sum_5s['conf_2017_rmsle']:.5f} (delta vs 3s xgb_v0: {sum_5s['delta_vs_ref']:+.5f})",
        f"Single-seed conf_clean means (6 seeds): { {k: round(v, 5) for k, v in seed_means.items()} }",
        f"Average single-seed conf_clean: {np.mean(list(seed_means.values())):.5f} (5-seed avg gain: {sum_5s['conf_clean_rmsle'] - np.mean(list(seed_means.values())):+.5f})",
        f"Single-seed per-fold stds: { {k: round(v, 5) for k, v in per_fold_stds.items()} }",
        f"Single-seed 4-fold-mean sigma: {single_seed_mean_sigma:.5f}",
        f"Implied 3-seed diff sigma: {sigma_diff_3s:.5f} | 5-seed diff sigma: {sigma_diff_5s:.5f}",
        f"Calibrated Phase 3B promotion gate: >= {gate:.5f} (paired 5-seed conf_clean, >=3/4 conf wins, neither conf_01/04 worsens > 0.0015)",
    ]
    report_txt = "\n".join(report_lines)
    (REPORTS_DIR / "null_noise_calibration.txt").write_text(report_txt + "\n", encoding="utf-8")
    print(report_txt, flush=True)
    return oof_5s, gate


def run_dense_origin_diagnostic(store: OriginFrameStore, feat_cols: list[str], device: str = "cuda") -> None:
    """Fit 1 causal XGB model at cutoff 2017-06-30, predict 31 daily origins 2017-06-30..2017-07-30."""
    print("\n=== DENSE-ORIGIN HORIZON VS DATE DIAGNOSTIC (2017-06-30..2017-07-30) ===", flush=True)
    t0 = time.perf_counter()
    cutoff = "2017-06-30"
    train_df = store.build_panel(cutoff)
    X_tr = prepare_xgb_df(train_df, feat_cols)
    y_tr = train_df["true_log"].to_numpy(dtype=np.float32)

    model = xgb.XGBRegressor(**get_xgb_params(device), n_estimators=976, random_state=101)
    model.fit(X_tr, y_tr, verbose=False)
    del train_df, X_tr
    gc.collect()

    records = []
    origins = pd.date_range("2017-06-30", "2017-07-30", freq="D")
    for orig_dt in origins:
        o_str = orig_dt.strftime("%Y-%m-%d")
        ev_df = build_origin_frame(store.cache, o_str, include_target=True)
        X_ev = prepare_xgb_df(ev_df, feat_cols)
        pred_log = np.clip(model.predict(X_ev), 0.0, None).astype(np.float32)
        ev_df["pred_log"] = pred_log
        ev_df = ev_df[ev_df["target_store_open"] & ev_df["true_log"].notna()]
        for (h_val, dt_val), grp in ev_df.groupby(["h", "date"]):
            err = compute_rmse_log(grp["true_log"], grp["pred_log"])
            bias = float(np.mean(grp["pred_log"] - grp["true_log"]))
            d_ts = pd.Timestamp(dt_val)
            records.append({
                "origin": o_str,
                "date": d_ts.strftime("%Y-%m-%d"),
                "h": int(h_val),
                "dom": int(d_ts.day),
                "is_month_end": int(d_ts.is_month_end),
                "is_payday_zone": int(d_ts.day in (30, 31, 1, 2, 15, 16)),
                "rmse": err,
                "bias": bias,
            })

    diag_df = pd.DataFrame(records)
    # Regress rmse on horizon dummies (ref h=1) + date fixed effects (OLS via numpy lstsq)
    h_vals = sorted(diag_df["h"].unique())
    d_vals = sorted(diag_df["date"].unique())
    X_design = np.zeros((len(diag_df), 1 + (len(h_vals) - 1) + (len(d_vals) - 1)), dtype=np.float64)
    X_design[:, 0] = 1.0
    for i, hv in enumerate(h_vals[1:]):
        X_design[:, 1 + i] = (diag_df["h"].to_numpy() == hv).astype(np.float64)
    offset_d = 1 + (len(h_vals) - 1)
    for j, dv in enumerate(d_vals[1:]):
        X_design[:, offset_d + j] = (diag_df["date"].to_numpy() == dv).astype(np.float64)
    beta, _, _, _ = np.linalg.lstsq(X_design, diag_df["rmse"].to_numpy(dtype=np.float64), rcond=None)
    h_effects = {1: 0.0}
    for i, hv in enumerate(h_vals[1:]):
        h_effects[hv] = float(beta[1 + i])

    raw_h_means = diag_df.groupby("h")["rmse"].mean().to_dict()
    date_means = diag_df.groupby(["date", "dom", "is_payday_zone"])[["rmse", "bias"]].mean().reset_index().sort_values("rmse", ascending=False)
    payday_mean = float(diag_df.loc[diag_df["is_payday_zone"] == 1, "rmse"].mean())
    non_payday_mean = float(diag_df.loc[diag_df["is_payday_zone"] == 0, "rmse"].mean())

    lines = [
        f"=== DENSE-ORIGIN DIAGNOSTIC (cutoff={cutoff}, 31 origins x 16h = {len(diag_df)} origin-date cells, {time.perf_counter()-t0:.1f}s) ===",
        "Horizon effects (controlling for date fixed effects, relative to h=1):",
        "  " + ", ".join(f"h{h:02d}:{h_effects[h]:+.4f}" for h in h_vals),
        "Raw mean RMSE by horizon:",
        "  " + ", ".join(f"h{h:02d}:{raw_h_means[h]:.4f}" for h in h_vals),
        f"Payday/month-end zone (dom in 30,31,1,2,15,16) mean RMSE: {payday_mean:.5f} vs other dates: {non_payday_mean:.5f} (diff={payday_mean - non_payday_mean:+.5f})",
        "Top 10 hardest dates (averaged across all horizons appearing on that date):",
    ]
    for _, r in date_means.head(10).iterrows():
        lines.append(f"  {r['date']} (dom={int(r['dom']):02d}, payday_zone={int(r['is_payday_zone'])}) rmse={r['rmse']:.5f} bias={r['bias']:+.5f}")

    txt = "\n".join(lines)
    (REPORTS_DIR / "dense_origin_diag.txt").write_text(txt + "\n", encoding="utf-8")
    diag_df.to_csv(REPORTS_DIR / "dense_origin_diag.csv", index=False)
    print(txt, flush=True)


def run_ablation(
    store: OriginFrameStore,
    all_folds: pd.DataFrame,
    tune_folds: pd.DataFrame,
    ref_5s_oof: pd.DataFrame,
    gate: float,
    run_id: str,
    model_type: str,
    feat_cols: list[str],
    feature_set_label: str,
    train_window_label: str,
    baseline_mode: str = "raw",
    rel_window_days: int | None = None,
    half_life_days: float | None = None,
    eq_weight: float = 1.0,
    device: str = "cuda",
    skip_existing: bool = False,
) -> dict:
    """Run one controlled 5-seed Phase 3B ablation, archive .npz, and log idempotently."""
    out_p = PREDS_DIR / f"{run_id}.npz"
    if skip_existing and out_p.exists():
        print(f"[SKIP EXISTING] {run_id}", flush=True)
        oof_df, _, _, _ = load_prediction_archive(run_id)
        return summarize_oof(oof_df, ref_oof_df=ref_5s_oof)

    print(f"\n=== RUNNING {run_id} ({model_type}, base={baseline_mode}, n_feats={len(feat_cols)}, rel_win={rel_window_days}, hl={half_life_days}, eq_w={eq_weight}) ===", flush=True)
    t0 = time.perf_counter()
    n_est = calibrate_n_est(
        store,
        tune_folds,
        model_type=model_type,
        feat_cols=feat_cols,
        baseline_mode=baseline_mode,
        rel_window_days=rel_window_days,
        half_life_days=half_life_days,
        eq_weight=eq_weight,
        device=device,
    )

    parts = []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        tier = str(frow["tier"])
        seeds = [42] if tier == "tune" else SEEDS_5
        t_f = time.perf_counter()
        ev_df, sp = fit_predict_origin_per_seed(
            store,
            origin,
            model_type=model_type,
            feat_cols=feat_cols,
            n_estimators=n_est,
            seeds=seeds,
            baseline_mode=baseline_mode,
            rel_window_days=rel_window_days,
            half_life_days=half_life_days,
            eq_weight=eq_weight,
            device=device,
        )
        pred_log = np.mean([sp[s] for s in seeds], axis=0).astype(np.float32)
        unopened = get_unopened_stores_at_origin(store.cache, origin)
        masks = build_eval_masks(ev_df, fid, unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_log[masks["clean_mask"]])
        print(f"  [{run_id}] {fid} ({origin}, n_seeds={len(seeds)}) -> clean={sc:.5f} ({time.perf_counter()-t_f:.1f}s)", flush=True)
        parts.append((frow, ev_df, pred_log))

    test_ev, sp_test = fit_predict_origin_per_seed(
        store,
        "2017-08-15",
        model_type=model_type,
        feat_cols=feat_cols,
        n_estimators=n_est,
        seeds=SEEDS_5,
        baseline_mode=baseline_mode,
        rel_window_days=rel_window_days,
        half_life_days=half_life_days,
        eq_weight=eq_weight,
        device=device,
    )
    test_pred_log = np.mean([sp_test[s] for s in SEEDS_5], axis=0).astype(np.float32)
    dt = time.perf_counter() - t0
    peak_mb = get_peak_ram_mb()

    oof_df = pack_oof_df(store.cache, parts)
    summary = summarize_oof(oof_df, ref_oof_df=ref_5s_oof)

    # Check noise-calibrated gate vs xgb_v0_5seed
    ref_sum = summarize_oof(ref_5s_oof)
    delta = float(summary["delta_vs_ref"])
    wins = int(summary["conf_wins_of_4"])
    d_c1 = float(summary["conf_01_aug16"]) - float(ref_sum["conf_01_aug16"])
    d_c4 = float(summary["conf_04_aug17"]) - float(ref_sum["conf_04_aug17"])
    passed_gate = (delta <= -gate) and (wins >= 3) and (d_c1 <= 0.0015) and (d_c4 <= 0.0015)
    decision = "KEEP_GATED" if passed_gate else ("DIVERSITY_CANDIDATE" if delta <= 0.0015 else "REJECT")

    save_prediction_archive(
        run_id,
        oof_df,
        test_ev["id"].to_numpy(dtype=np.int64),
        test_pred_log,
        SEEDS_5,
        {
            "model": f"{model_type}_{baseline_mode}",
            "n_estimators": n_est,
            "baseline_mode": baseline_mode,
            "rel_window_days": rel_window_days,
            "half_life_days": half_life_days,
            "eq_weight": eq_weight,
            "n_features": len(feat_cols),
            "seeds": SEEDS_5,
        },
    )
    log_experiment({
        "run_id": run_id,
        "model_family": f"{model_type}_{baseline_mode}",
        "feature_set": feature_set_label,
        "train_window": train_window_label,
        "seeds": "42 (tune) / 101..505 (conf,test)",
        **summary,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": decision,
        "notes": f"n_est={n_est}, delta_vs_5s={delta:+.5f}, d_c1={d_c1:+.5f}, d_c4={d_c4:+.5f}, gate={gate:.5f}",
    })
    print(f"  => {run_id} DONE: conf_clean={summary['conf_clean_rmsle']:.5f} (delta={delta:+.5f}, wins={wins}/4, conf_2017={summary['conf_2017_rmsle']:.5f}) -> {decision}", flush=True)
    return summary


def write_batch1_summary(cache: PanelCache, run_ids: list[str], gate: float) -> None:
    """Compare all Batch 1 runs on conf_clean, conf_2017, pred_diff_std, nested LOO blend gain, and SCHOOL test trajectory."""
    ref_oof, ref_tids, ref_tpred, _ = load_prediction_archive("xgb_v0_5seed")
    ref_conf = ref_oof[(ref_oof["tier"] == "conf") & ref_oof["clean_mask"]].reset_index(drop=True)
    ref_fids = ref_conf["fold_id"].to_numpy()
    y_true = ref_conf["true_log"].to_numpy(dtype=np.float64)
    p_ref = ref_conf["pred_log"].to_numpy(dtype=np.float64)

    test_ev = build_origin_frame(cache, "2017-08-15", include_target=False)
    sch_idx = cache.fam_to_idx["SCHOOL AND OFFICE SUPPLIES"]
    sch_mask_test = (test_ev["family_idx"].to_numpy() == sch_idx)

    lines = [
        f"=== PHASE 3B BATCH 1 SUMMARY (Anchor: xgb_v0_5seed, Gate: >= {gate:.5f}) ===",
        f"{'run_id':<22} {'conf_cln':>8} {'d_5s':>8} {'w/4':>4} {'conf2017':>8} {'c01':>7} {'c04':>7} {'pdiff_sd':>8} {'loo_2b':>8} {'sch_t_sum':>10}",
    ]

    for rid in ["xgb_v0_5seed"] + run_ids:
        if not (PREDS_DIR / f"{rid}.npz").exists():
            continue
        oof, tids, tpred, _ = load_prediction_archive(rid)
        s = summarize_oof(oof, ref_oof_df=ref_oof)
        conf = oof[(oof["tier"] == "conf") & oof["clean_mask"]].reset_index(drop=True)
        p_cur = conf["pred_log"].to_numpy(dtype=np.float64)
        pdiff = float(np.std(p_cur - p_ref))

        # Nested leave-one-fold-out 2-model blend with xgb_v0_5seed
        if rid == "xgb_v0_5seed":
            loo_gain = 0.0
        else:
            loo_scores = []
            ref_scores = []
            for held in ["conf_01", "conf_02", "conf_03", "conf_04"]:
                tr_m = ref_fids != held
                va_m = ref_fids == held
                best_w, best_sc = 0.0, 1e9
                for w in np.linspace(0.0, 1.0, 41):
                    bl = (1.0 - w) * p_ref[tr_m] + w * p_cur[tr_m]
                    sc = float(np.sqrt(np.mean((bl - y_true[tr_m]) ** 2)))
                    if sc < best_sc:
                        best_sc, best_w = sc, w
                bl_va = (1.0 - best_w) * p_ref[va_m] + best_w * p_cur[va_m]
                loo_scores.append(float(np.sqrt(np.mean((bl_va - y_true[va_m]) ** 2))))
                ref_scores.append(float(np.sqrt(np.mean((p_ref[va_m] - y_true[va_m]) ** 2))))
            loo_gain = float(np.mean(loo_scores) - np.mean(ref_scores))

        # SCHOOL AND OFFICE SUPPLIES test 16-day total predicted unit sales
        sch_sales_sum = float(np.expm1(tpred[sch_mask_test]).sum())
        lines.append(
            f"{rid:<22} {s['conf_clean_rmsle']:8.5f} {s['delta_vs_ref']:+8.5f} {int(s['conf_wins_of_4']):4d} "
            f"{s['conf_2017_rmsle']:8.5f} {s['conf_01_aug16']:7.5f} {s['conf_04_aug17']:7.5f} "
            f"{pdiff:8.4f} {loo_gain:+8.5f} {sch_sales_sum:10.1f}"
        )

    txt = "\n".join(lines)
    (REPORTS_DIR / "phase3b_batch1_summary.txt").write_text(txt + "\n", encoding="utf-8")
    print("\n" + txt, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--only", type=str, default="", help="Comma-separated run_ids to execute")
    args = parser.parse_args()

    raw = load_raw_data()
    cache = build_panel_cache(raw)
    store = OriginFrameStore(cache)

    tune_folds = load_folds(tiers=["tune"])
    all_folds = load_folds(tiers=["tune", "conf"])
    sample_ev = store.get_eval_origin("2017-07-14")
    all_feats = get_feature_columns(sample_ev)
    feats_no_oil = [c for c in all_feats if c not in OIL_COLS]
    feats_no_time = [c for c in all_feats if c not in TIME_PROXY_COLS]

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    # Step 0 always runs (or reloads cached) to establish anchor & noise gate
    ref_5s_oof, gate = run_step0_null_and_5seed(
        store, all_folds, all_feats, device=args.device, skip_existing=args.skip_existing
    )

    # Dense-origin diagnostic
    if only_set is None or "dense_diag" in only_set:
        if not (args.skip_existing and (REPORTS_DIR / "dense_origin_diag.txt").exists()):
            run_dense_origin_diagnostic(store, all_feats, device=args.device)

    specs = [
        # Exp 1: Residual targets
        ("xgb_res_mean28", "xgb", all_feats, "causal_v0", "2015-07-01..t0 (stride=7)", "mean28", None, None, 1.0),
        ("xgb_res_sd4w", "xgb", all_feats, "causal_v0", "2015-07-01..t0 (stride=7)", "sd4w_shrunk", None, None, 1.0),
        ("lgb_res_mean28", "lgb", all_feats, "causal_v0", "2015-07-01..t0 (stride=7)", "mean28", None, None, 1.0),
        # Exp 4: Recency weighting, relative window, earthquake weight=0
        ("xgb_recency_hl365", "xgb", all_feats, "causal_v0", "2015-07-01..t0 (hl=365d)", "raw", None, 365.0, 1.0),
        ("xgb_recency_hl180", "xgb", all_feats, "causal_v0", "2015-07-01..t0 (hl=180d)", "raw", None, 180.0, 1.0),
        ("xgb_relwin_400d", "xgb", all_feats, "causal_v0", "last 400d..t0 (stride=7)", "raw", 400, None, 1.0),
        ("xgb_eq_w0", "xgb", all_feats, "causal_v0", "2015-07-01..t0 (eq_w=0)", "raw", None, None, 0.0),
        # Exp 5: Drop absolute-time proxies
        ("xgb_no_oil", "xgb", feats_no_oil, "causal_v0_no_oil", "2015-07-01..t0 (stride=7)", "raw", None, None, 1.0),
        ("xgb_no_time_proxy", "xgb", feats_no_time, "causal_v0_no_time", "2015-07-01..t0 (stride=7)", "raw", None, None, 1.0),
    ]

    for (rid, mtype, fcols, flab, wlab, bmode, rwin, hl, eqw) in specs:
        if only_set is not None and rid not in only_set:
            continue
        run_ablation(
            store=store,
            all_folds=all_folds,
            tune_folds=tune_folds,
            ref_5s_oof=ref_5s_oof,
            gate=gate,
            run_id=rid,
            model_type=mtype,
            feat_cols=fcols,
            feature_set_label=flab,
            train_window_label=wlab,
            baseline_mode=bmode,
            rel_window_days=rwin,
            half_life_days=hl,
            eq_weight=eqw,
            device=args.device,
            skip_existing=args.skip_existing,
        )

    write_batch1_summary(cache, [s[0] for s in specs], gate)


if __name__ == "__main__":
    main()
