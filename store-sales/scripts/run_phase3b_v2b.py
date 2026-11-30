"""Phase 3B Batch 2B (Speed A100): Clean v2b XGBoost + LightGBM models combining verified winners.

Uses features_v2b (pooled 13w/26w weekday profiles + month-demeaned causal promo response +
causal month-end/payday lifts) with cached origin frames, 5 seeds [101..505], and separate
process-safe logging.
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
from store_sales.features_v2 import PanelCacheV2Meta
from store_sales.features_v2b import build_origin_frame_v2b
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
    "mean_182d", "ser_dow_prof_13w", "ser_dow_prof_26w", "ser_dow_prof_shrunk",
    "store_dow_prof_13w", "store_dow_prof_26w", "fam_dow_prof_13w", "fam_dow_prof_26w",
    "type_fam_dow_prof_26w", "cluster_fam_dow_prof_26w", "shrunk_dow_level_13w",
    "store_mean_7d", "store_mean_28d", "store_mean_91d", "store_trend_7_28", "store_trend_28_91",
    "fam_mean_7d", "fam_mean_28d", "fam_mean_91d", "fam_trend_7_28", "fam_trend_28_91",
    "state_fam_mean_7d", "state_fam_mean_28d", "state_fam_trend_7_28",
    "type_fam_mean_28d", "type_fam_trend_7_28",
    "series_diff_store_28d", "series_diff_fam_28d", "series_share_store_28d",
]

PROMO_V2B_COLS = [
    "promo_uplift_dm_shrunk", "promo_uplift_dm_fam", "promo_slope_dm_shrunk",
    "promo_pos_rate_365d", "promo_expected_lift_dm_d", "promo_slope_lift_dm_d",
    "promo_prev1d", "promo_next1d", "promo_diff_prev1d", "promo_diff_next1d",
    "promo_run_len", "promo_share_store_d", "promo_rel_roll28",
]

DOM_LIFT_COLS = [
    "days_to_month_end", "dom_bucket",
    "dom_lift_fam", "dom_lift_store", "dom_lift_type_fam", "dom_lift_ser_shrunk",
]

OIL_COLS = {"oil_ffill", "oil_roll7", "oil_roll28", "oil_diff_28d"}
TIME_PROXY_COLS = OIL_COLS | {"month", "doy", "sin_2", "cos_2", "sin_3", "cos_3", "sin_4", "cos_4"}


class OriginFrameStoreV2B:
    def __init__(self, cache: PanelCache) -> None:
        self.cache = cache
        self.meta = PanelCacheV2Meta(cache)
        self._tr: dict[str, pd.DataFrame] = {}
        self._ev: dict[str, pd.DataFrame] = {}

    def get_tr(self, t0: str) -> pd.DataFrame:
        if t0 not in self._tr:
            df = build_origin_frame_v2b(self.cache, t0, include_target=True, meta=self.meta)
            df = df[df["target_store_open"] & df["true_log"].notna()].reset_index(drop=True)
            self._tr[t0] = df
        return self._tr[t0]

    def get_ev(self, t0: str) -> pd.DataFrame:
        if t0 not in self._ev:
            self._ev[t0] = build_origin_frame_v2b(self.cache, t0, include_target=(t0 != "2017-08-15"), meta=self.meta)
        return self._ev[t0]

    def build_panel(self, eval_origin: str, train_start: str = "2015-07-01", stride: int = 7) -> pd.DataFrame:
        eval_t0 = pd.Timestamp(eval_origin)
        start_dt = pd.Timestamp(train_start)
        cur = eval_t0 - pd.Timedelta(days=HORIZON)
        origins = []
        while cur >= start_dt:
            origins.append(cur.strftime("%Y-%m-%d"))
            cur -= pd.Timedelta(days=stride)
        origins.reverse()
        panel = pd.concat([self.get_tr(o) for o in origins], ignore_index=True)
        assert pd.to_datetime(panel["date"]).max() <= eval_t0
        return panel


def prepare_xgb_df(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    out = df[feat_cols].copy()
    for c in CAT_FEATURES_GBDT:
        if c in out.columns:
            dtype = pd.CategoricalDtype(categories=CAT_CATEGORIES[c], ordered=False)
            out[c] = out[c].astype(np.int32).astype(dtype)
    return out


def compute_baseline(df: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "raw":
        return np.zeros(len(df), dtype=np.float32)
    m28 = df["mean_28d"].to_numpy(dtype=np.float32)
    m91 = df["mean_91d"].to_numpy(dtype=np.float32)
    b_m28 = np.where(np.isfinite(m28), m28, np.where(np.isfinite(m91), m91, 0.0)).astype(np.float32)
    if mode == "sd4w_shrunk":
        sdw = df["same_dow_wmean_4w"].to_numpy(dtype=np.float32)
        return np.where(np.isfinite(sdw), 0.5 * sdw + 0.5 * b_m28, b_m28).astype(np.float32)
    if mode == "shrunk_13w":
        s13 = df["shrunk_dow_level_13w"].to_numpy(dtype=np.float32)
        return np.where(np.isfinite(s13), s13, b_m28).astype(np.float32)
    raise ValueError(mode)


def compute_weights(panel_df: pd.DataFrame, eval_origin: str, half_life: float | None) -> np.ndarray | None:
    if half_life is None or half_life <= 0:
        return None
    eval_t0 = pd.Timestamp(eval_origin)
    age = np.maximum((eval_t0 - pd.to_datetime(panel_df["date"])).dt.days.to_numpy(dtype=np.float64), 0.0)
    return np.power(0.5, age / float(half_life)).astype(np.float32)


def get_xgb_params(device: str, lr: float, max_depth: int, min_child: int, colsample: float, reg_lambda: float) -> dict:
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
        "min_child_weight": min_child,
        "reg_alpha": 1.0,
        "reg_lambda": reg_lambda,
        "max_bin": 256,
        "n_jobs": -1,
    }


def get_lgb_params(lr: float, num_leaves: int, min_child: int, colsample: float, reg_lambda: float) -> dict:
    return {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "min_child_samples": min_child,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": colsample,
        "reg_alpha": 1.0,
        "reg_lambda": reg_lambda,
        "n_jobs": -1,
        "verbose": -1,
    }


def run_one(
    store: OriginFrameStoreV2B,
    all_folds: pd.DataFrame,
    tune_folds: pd.DataFrame,
    ref_oof: pd.DataFrame,
    run_id: str,
    mtype: str,
    feat_cols: list[str],
    flabel: str,
    bmode: str,
    hl: float | None,
    buckets: list[tuple[int, int] | None],
    lr: float,
    max_depth: int,
    num_leaves: int,
    min_child: int,
    colsample: float,
    reg_lambda: float,
    device: str,
    gate: float,
    log_file: str,
    skip_existing: bool,
) -> None:
    if skip_existing and (PREDS_DIR / f"{run_id}.npz").exists():
        print(f"[SKIP EXISTING] {run_id}", flush=True)
        return

    print(f"\n=== RUNNING {run_id} ({mtype}, feats={len(feat_cols)}, base={bmode}, hl={hl}, buckets={buckets}, lr={lr}) ===", flush=True)
    t0 = time.perf_counter()
    cat_cols = [c for c in CAT_FEATURES_GBDT if c in feat_cols]
    max_trees = 5000 if lr <= 0.03 else 3000

    n_est_map = {}
    for hb in buckets:
        best_iters = []
        for _, frow in tune_folds.iterrows():
            t0_in = (pd.Timestamp(frow["origin_date"]) - pd.Timedelta(days=16)).strftime("%Y-%m-%d")
            tr = store.build_panel(t0_in)
            va = store.get_ev(t0_in)
            va = va[va["target_store_open"] & va["true_log"].notna()].reset_index(drop=True)
            if hb is not None:
                tr = tr[(tr["h"] >= hb[0]) & (tr["h"] <= hb[1])].reset_index(drop=True)
                va = va[(va["h"] >= hb[0]) & (va["h"] <= hb[1])].reset_index(drop=True)
            y_tr = tr["true_log"].to_numpy(dtype=np.float32) - compute_baseline(tr, bmode)
            y_va = va["true_log"].to_numpy(dtype=np.float32) - compute_baseline(va, bmode)
            w_tr = compute_weights(tr, t0_in, hl)
            if mtype == "xgb":
                m = xgb.XGBRegressor(**get_xgb_params(device, lr, max_depth, min_child, colsample, reg_lambda), n_estimators=max_trees, early_stopping_rounds=120, random_state=42)
                m.fit(prepare_xgb_df(tr, feat_cols), y_tr, sample_weight=w_tr, eval_set=[(prepare_xgb_df(va, feat_cols), y_va)], verbose=False)
                bi = int(m.best_iteration) + 1
            else:
                m = lgb.LGBMRegressor(**get_lgb_params(lr, num_leaves, min_child, colsample, reg_lambda), n_estimators=max_trees, random_state=42)
                m.fit(tr[feat_cols], y_tr, sample_weight=w_tr, eval_set=[(va[feat_cols], y_va)], categorical_feature=cat_cols, callbacks=[lgb.early_stopping(120, verbose=False)])
                bi = int(m.best_iteration_)
            best_iters.append(bi)
            del tr, va
            gc.collect()
        fixed_n = max(250, min(int(round(float(np.mean(best_iters)) * 1.05)), max_trees))
        n_est_map[hb] = fixed_n
        print(f"    [cal {mtype} hb={hb}] fixed n_est={fixed_n} (from {best_iters})", flush=True)

    def _fit_pred(origin: str, seeds: list[int]) -> tuple[pd.DataFrame, np.ndarray]:
        unopened = get_unopened_stores_at_origin(store.cache, origin)
        tr_all = store.build_panel(origin)
        ev_all = store.get_ev(origin)
        b_ev = compute_baseline(ev_all, bmode)
        pred_out = np.zeros(len(ev_all), dtype=np.float64)
        for hb, n_est in n_est_map.items():
            if hb is None:
                tr_s, ev_s, ev_idx = tr_all, ev_all, np.arange(len(ev_all))
            else:
                tr_s = tr_all[(tr_all["h"] >= hb[0]) & (tr_all["h"] <= hb[1])].reset_index(drop=True)
                ev_idx = np.where(((ev_all["h"] >= hb[0]) & (ev_all["h"] <= hb[1])).to_numpy())[0]
                ev_s = ev_all.iloc[ev_idx].reset_index(drop=True)
            y_tr = tr_s["true_log"].to_numpy(dtype=np.float32) - compute_baseline(tr_s, bmode)
            w_tr = compute_weights(tr_s, origin, hl)
            b_sub = b_ev[ev_idx]
            X_tr = prepare_xgb_df(tr_s, feat_cols) if mtype == "xgb" else tr_s[feat_cols]
            X_ev = prepare_xgb_df(ev_s, feat_cols) if mtype == "xgb" else ev_s[feat_cols]
            acc = np.zeros(len(ev_s), dtype=np.float64)
            for sd in seeds:
                if mtype == "xgb":
                    m = xgb.XGBRegressor(**get_xgb_params(device, lr, max_depth, min_child, colsample, reg_lambda), n_estimators=n_est, random_state=sd)
                    m.fit(X_tr, y_tr, sample_weight=w_tr, verbose=False)
                    rp = m.predict(X_ev)
                else:
                    m = lgb.LGBMRegressor(**get_lgb_params(lr, num_leaves, min_child, colsample, reg_lambda), n_estimators=n_est, random_state=sd)
                    m.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=cat_cols)
                    rp = m.predict(X_ev)
                acc += np.clip(b_sub + rp, 0.0, None)
            pred_out[ev_idx] = acc / len(seeds)
        plog = pred_out.astype(np.float32)
        if unopened:
            plog[ev_all["store_nbr"].isin(unopened).to_numpy()] = 0.0
        del tr_all
        gc.collect()
        return ev_all, plog

    oof_parts = []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        seeds = [42] if str(frow["tier"]) == "tune" else SEEDS_5
        tf = time.perf_counter()
        ev_df, plog = _fit_pred(origin, seeds)
        unopened = get_unopened_stores_at_origin(store.cache, origin)
        masks = build_eval_masks(ev_df, fid, unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], plog[masks["clean_mask"]])
        print(f"  [{run_id}] {fid} ({origin}, n_seeds={len(seeds)}) -> clean={sc:.5f} ({time.perf_counter()-tf:.1f}s)", flush=True)
        oof_parts.append(pd.DataFrame({
            "fold_id": fid, "tier": str(frow["tier"]),
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [store.cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "pred_log": plog,
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))

    test_ev, test_plog = _fit_pred("2017-08-15", SEEDS_5)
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
        run_id, oof_df, test_ev["id"].to_numpy(dtype=np.int64), test_plog, SEEDS_5,
        {"model": f"{mtype}_{bmode}", "feature_set": flabel, "n_features": len(feat_cols), "n_est_map": {str(k): v for k, v in n_est_map.items()}, "half_life": hl, "lr": lr, "seeds": SEEDS_5},
    )
    log_experiment({
        "run_id": run_id,
        "model_family": f"{mtype}_{bmode}" + ("_hb" if len(buckets) > 1 else ""),
        "feature_set": flabel,
        "train_window": f"2015-07-01..t0 (hl={int(hl)}d)" if hl else "2015-07-01..t0 (stride=7)",
        "seeds": "42 (tune) / 101..505 (conf,test)",
        **summary,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": decision,
        "notes": f"n_est={list(n_est_map.values())}, lr={lr}, d_5s={delta:+.5f}, d_c1={d_c1:+.5f}, d_c4={d_c4:+.5f}",
    }, log_path=REPORTS_DIR / log_file)
    print(f"  => {run_id} DONE: conf_clean={summary['conf_clean_rmsle']:.5f} (d={delta:+.5f}, w={wins}/4, 2017={summary['conf_2017_rmsle']:.5f}) -> {decision}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--gate", type=float, default=0.0008)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--log-file", type=str, default="experiment_log_v2b.csv")
    args = parser.parse_args()

    raw = load_raw_data()
    cache = build_panel_cache(raw)
    store = OriginFrameStoreV2B(cache)
    tune_folds = load_folds(tiers=["tune"])
    all_folds = load_folds(tiers=["tune", "conf"])
    ref_oof, _, _, _ = load_prediction_archive("xgb_v0_5seed")

    sample_ev = store.get_ev("2017-07-14")
    all_cols = get_feature_columns(sample_ev)
    extra = set(POOLED_DOW_COLS) | set(PROMO_V2B_COLS) | set(DOM_LIFT_COLS)
    v0_cols = [c for c in all_cols if c not in extra]

    f_dow = v0_cols + POOLED_DOW_COLS
    f_v2b_all = v0_cols + POOLED_DOW_COLS + PROMO_V2B_COLS + DOM_LIFT_COLS
    f_v2b_notime = [c for c in f_v2b_all if c not in TIME_PROXY_COLS]
    # Clean pruned v2c: keeps verified winners (POOLED_DOW + month-demeaned PROMO_V2B),
    # drops rejected DOM_LIFT (0/4 wins) and drops absolute TIME_PROXY_COLS!
    f_v2c_notime = [c for c in (v0_cols + POOLED_DOW_COLS + PROMO_V2B_COLS) if c not in TIME_PROXY_COLS]
    f_v2c_keep_time = v0_cols + POOLED_DOW_COLS + PROMO_V2B_COLS
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    specs = [
        ("xgb_v2_dow", "xgb", f_dow, "v2_pooled_dow", "raw", None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2b_all_raw", "xgb", f_v2b_all, "v2b_all", "raw", None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2b_all_hl180", "xgb", f_v2b_all, "v2b_all", "raw", 180.0, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2b_res_sd4w", "xgb", f_v2b_all, "v2b_all", "sd4w_shrunk", None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2b_notime_hl180", "xgb", f_v2b_notime, "v2b_notime", "raw", 180.0, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2b_hbucket", "xgb", f_v2b_all, "v2b_all", "raw", 180.0, [(1, 7), (8, 14), (15, 16)], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2b_fin_hl180", "xgb", f_v2b_all, "v2b_all", "raw", 180.0, [None], 0.025, 7, 63, 60, 0.70, 8.0),
        # Clean pruned v2c (no dom_lift, no time proxies) — GPU & CPU finishing suite
        ("xgb_v2c_notime_hl180", "xgb", f_v2c_notime, "v2c_notime", "raw", 180.0, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2c_notime_res13w", "xgb", f_v2c_notime, "v2c_notime", "shrunk_13w", 180.0, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("xgb_v2c_notime_fin_hl180", "xgb", f_v2c_notime, "v2c_notime", "raw", 180.0, [None], 0.025, 7, 63, 60, 0.70, 8.0),
        ("xgb_v2c_notime_fin_raw", "xgb", f_v2c_notime, "v2c_notime", "raw", None, [None], 0.025, 7, 63, 60, 0.70, 8.0),
        ("xgb_v2c_notime_fin_res", "xgb", f_v2c_notime, "v2c_notime", "shrunk_13w", 180.0, [None], 0.025, 7, 63, 60, 0.70, 8.0),
        ("lgb_v2c_notime_hl180", "lgb", f_v2c_notime, "v2c_notime", "raw", 180.0, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("lgb_v2c_notime_res13w", "lgb", f_v2c_notime, "v2c_notime", "shrunk_13w", 180.0, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("lgb_v2c_notime_fin_hl180", "lgb", f_v2c_notime, "v2c_notime", "raw", 180.0, [None], 0.025, 7, 79, 60, 0.70, 8.0),
        ("lgb_v2c_notime_fin_res", "lgb", f_v2c_notime, "v2c_notime", "shrunk_13w", 180.0, [None], 0.025, 7, 79, 60, 0.70, 8.0),
        ("lgb_v2b_fin_hl180", "lgb", f_v2b_all, "v2b_all", "raw", 180.0, [None], 0.025, 7, 79, 60, 0.70, 8.0),
        ("lgb_v2b_res_sd4w", "lgb", f_v2b_all, "v2b_all", "sd4w_shrunk", None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
        ("lgb_v2c_keep_time_res", "lgb", f_v2c_keep_time, "v2c_keep_time", "shrunk_13w", None, [None], 0.05, 7, 63, 50, 0.75, 5.0),
    ]

    for sp in specs:
        if only_set is not None and sp[0] not in only_set:
            continue
        run_one(
            store, all_folds, tune_folds, ref_oof,
            run_id=sp[0], mtype=sp[1], feat_cols=sp[2], flabel=sp[3],
            bmode=sp[4], hl=sp[5], buckets=sp[6], lr=sp[7], max_depth=sp[8],
            num_leaves=sp[9], min_child=sp[10], colsample=sp[11], reg_lambda=sp[12],
            device=args.device, gate=args.gate, log_file=args.log_file, skip_existing=args.skip_existing,
        )


if __name__ == "__main__":
    main()
