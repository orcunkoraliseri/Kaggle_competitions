"""Exp 7a: Tweedie LightGBM on raw sales with strictly causal volume-bucket log calibration.

Trains directly on raw sales >= 0 under objective='tweedie' (variance power calibrated
on tune_01..03 over {1.2, 1.35, 1.5}). Because log1p(E[y]) > E[log1p(y)] on low-count
series, applies a strictly causal inner-holdout (t0 - 16d) volume-bucket affine
calibration in log1p space (zero peeking across folds) and archives both raw-log and
calibrated predictions.
"""

from __future__ import annotations

import argparse
import gc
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
from store_sales.features import CAT_FEATURES_GBDT, build_panel_cache, get_feature_columns, get_unopened_stores_at_origin
from store_sales.features_v2 import PanelCacheV2Meta, build_origin_frame_v2
from store_sales.io import HORIZON, PREDS_DIR, REPORTS_DIR, compute_rmse_log, load_raw_data

SEEDS_5 = [101, 202, 303, 404, 505]


def get_tweedie_params(power: float, lr: float = 0.05) -> dict:
    return {
        "objective": "tweedie",
        "tweedie_variance_power": power,
        "metric": "tweedie",
        "learning_rate": lr,
        "num_leaves": 63,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "verbose": -1,
    }


def fit_bucket_calibrator(raw_log_pred: np.ndarray, true_log: np.ndarray, n_buckets: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-volume-bucket additive log shift (shrunk) strictly on causal inner holdout."""
    qs = np.linspace(0.0, 1.0, n_buckets + 1)
    edges = np.quantile(raw_log_pred, qs)
    edges[0] = -1.0
    edges[-1] = 1e6
    edges = np.unique(edges)
    n_b = len(edges) - 1
    shifts = np.zeros(n_b, dtype=np.float32)
    b_idx = np.clip(np.searchsorted(edges, raw_log_pred, side="right") - 1, 0, n_b - 1)
    for b in range(n_b):
        m = b_idx == b
        cnt = int(m.sum())
        if cnt > 0:
            raw_shift = float(np.mean(true_log[m] - raw_log_pred[m]))
            # Empirical Bayes shrinkage toward 0 for stability
            shifts[b] = np.float32(raw_shift * (cnt / (cnt + 200.0)))
    return edges.astype(np.float32), shifts


def apply_bucket_calibrator(raw_log_pred: np.ndarray, edges: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    n_b = len(shifts)
    b_idx = np.clip(np.searchsorted(edges, raw_log_pred, side="right") - 1, 0, n_b - 1)
    return np.clip(raw_log_pred + shifts[b_idx], 0.0, None).astype(np.float32)


class FrameCacheV2:
    def __init__(self, cache) -> None:
        self.cache = cache
        self.meta = PanelCacheV2Meta(cache)
        self._tr: dict[str, pd.DataFrame] = {}
        self._ev: dict[str, pd.DataFrame] = {}

    def get_tr(self, t0: str) -> pd.DataFrame:
        if t0 not in self._tr:
            df = build_origin_frame_v2(self.cache, t0, include_target=True, meta=self.meta)
            df = df[df["target_store_open"] & df["true_log"].notna()].reset_index(drop=True)
            self._tr[t0] = df
        return self._tr[t0]

    def get_ev(self, t0: str) -> pd.DataFrame:
        if t0 not in self._ev:
            self._ev[t0] = build_origin_frame_v2(self.cache, t0, include_target=(t0 != "2017-08-15"), meta=self.meta)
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


def select_power_and_iters_on_tune(fc: FrameCacheV2, tune_folds: pd.DataFrame, feat_cols: list[str], powers: list[float]) -> tuple[float, int]:
    """Select Tweedie variance power & fixed n_estimators strictly on tune_01..03 inner holdouts."""
    cat_cols = [c for c in CAT_FEATURES_GBDT if c in feat_cols]
    best_power = powers[0]
    best_score = 1e9
    best_n_est = 900

    for pw in powers:
        fold_scores = []
        fold_iters = []
        for _, frow in tune_folds.iterrows():
            t0 = pd.Timestamp(frow["origin_date"])
            t0_in = (t0 - pd.Timedelta(days=16)).strftime("%Y-%m-%d")
            tr_in = fc.build_panel(t0_in)
            va_in = fc.get_ev(t0_in)
            va_in = va_in[va_in["target_store_open"] & va_in["true_log"].notna()].reset_index(drop=True)

            y_tr = np.maximum(tr_in["sales"].to_numpy(dtype=np.float32), 0.0)
            y_va = np.maximum(va_in["sales"].to_numpy(dtype=np.float32), 0.0)
            model = lgb.LGBMRegressor(**get_tweedie_params(pw), n_estimators=2500, random_state=42)
            model.fit(
                tr_in[feat_cols],
                y_tr,
                eval_set=[(va_in[feat_cols], y_va)],
                categorical_feature=cat_cols,
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            p_va_log = np.log1p(np.clip(model.predict(va_in[feat_cols]), 0.0, None)).astype(np.float32)
            # Check inner calibrated RMSLE on outer tune origin using inner holdout calibrator
            edges, shifts = fit_bucket_calibrator(p_va_log, va_in["true_log"].to_numpy(dtype=np.float32))

            ev_outer = fc.get_ev(str(frow["origin_date"]))
            p_out_raw = np.log1p(np.clip(model.predict(ev_outer[feat_cols]), 0.0, None)).astype(np.float32)
            p_out_cal = apply_bucket_calibrator(p_out_raw, edges, shifts)
            unopened = get_unopened_stores_at_origin(fc.cache, str(frow["origin_date"]))
            if unopened:
                p_out_cal[ev_outer["store_nbr"].isin(unopened).to_numpy()] = 0.0
            masks = build_eval_masks(ev_outer, str(frow["fold_id"]), unopened)
            sc = compute_rmse_log(ev_outer.loc[masks["clean_mask"], "true_log"], p_out_cal[masks["clean_mask"]])
            fold_scores.append(sc)
            fold_iters.append(int(model.best_iteration_))
            del tr_in, va_in
            gc.collect()

        mean_sc = float(np.mean(fold_scores))
        n_est = max(300, min(int(round(float(np.mean(fold_iters)) * 1.05)), 2200))
        print(f"  [Tweedie tune] power={pw:.2f} -> cal_tune_rmsle={mean_sc:.5f}, n_est={n_est} (iters={fold_iters})", flush=True)
        if mean_sc < best_score:
            best_score, best_power, best_n_est = mean_sc, pw, n_est

    print(f"  [Tweedie selected] power={best_power:.2f}, n_est={best_n_est}", flush=True)
    return best_power, best_n_est


def fit_predict_origin_tweedie(
    fc: FrameCacheV2,
    origin_date: str,
    feat_cols: list[str],
    power: float,
    n_est: int,
    seeds: list[int],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Train 5-seed Tweedie LGB + strictly causal inner-origin calibrator."""
    cat_cols = [c for c in CAT_FEATURES_GBDT if c in feat_cols]
    unopened = get_unopened_stores_at_origin(fc.cache, origin_date)

    # Strictly causal inner calibrator fit on (t0 - 32d) -> evaluated on (t0 - 16d) (all targets <= t0!)
    t0_in = (pd.Timestamp(origin_date) - pd.Timedelta(days=16)).strftime("%Y-%m-%d")
    tr_in = fc.build_panel(t0_in)
    va_in = fc.get_ev(t0_in)
    va_in = va_in[va_in["target_store_open"] & va_in["true_log"].notna()].reset_index(drop=True)
    m_cal = lgb.LGBMRegressor(**get_tweedie_params(power), n_estimators=n_est, random_state=42)
    m_cal.fit(tr_in[feat_cols], np.maximum(tr_in["sales"].to_numpy(dtype=np.float32), 0.0), categorical_feature=cat_cols)
    p_in_log = np.log1p(np.clip(m_cal.predict(va_in[feat_cols]), 0.0, None)).astype(np.float32)
    edges, shifts = fit_bucket_calibrator(p_in_log, va_in["true_log"].to_numpy(dtype=np.float32))
    del tr_in, va_in, m_cal
    gc.collect()

    # Main multi-seed Tweedie fit up to origin_date
    tr_df = fc.build_panel(origin_date)
    ev_df = fc.get_ev(origin_date)
    X_tr = tr_df[feat_cols]
    y_tr = np.maximum(tr_df["sales"].to_numpy(dtype=np.float32), 0.0)
    X_ev = ev_df[feat_cols]

    raw_log_sum = np.zeros(len(ev_df), dtype=np.float64)
    for sd in seeds:
        m = lgb.LGBMRegressor(**get_tweedie_params(power), n_estimators=n_est, random_state=sd)
        m.fit(X_tr, y_tr, categorical_feature=cat_cols)
        raw_log_sum += np.log1p(np.clip(m.predict(X_ev), 0.0, None))
    raw_log = (raw_log_sum / len(seeds)).astype(np.float32)
    cal_log = apply_bucket_calibrator(raw_log, edges, shifts)

    if unopened:
        u_mask = ev_df["store_nbr"].isin(unopened).to_numpy()
        raw_log[u_mask] = 0.0
        cal_log[u_mask] = 0.0

    del tr_df
    gc.collect()
    return ev_df, raw_log, cal_log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--powers", type=str, default="1.2,1.35,1.5")
    args = parser.parse_args()

    t0 = time.perf_counter()
    raw = load_raw_data()
    cache = build_panel_cache(raw)
    fc = FrameCacheV2(cache)
    tune_folds = load_folds(tiers=["tune"])
    all_folds = load_folds(tiers=["tune", "conf"])

    sample_ev = fc.get_ev("2017-07-14")
    feat_cols = get_feature_columns(sample_ev)
    powers = [float(x) for x in args.powers.split(",")]
    power, n_est = select_power_and_iters_on_tune(fc, tune_folds, feat_cols, powers)

    parts_raw, parts_cal = [], []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        seeds = [42] if str(frow["tier"]) == "tune" else SEEDS_5
        t_f = time.perf_counter()
        ev_df, raw_log, cal_log = fit_predict_origin_tweedie(fc, origin, feat_cols, power, n_est, seeds)
        unopened = get_unopened_stores_at_origin(cache, origin)
        masks = build_eval_masks(ev_df, fid, unopened)
        sc_r = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], raw_log[masks["clean_mask"]])
        sc_c = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], cal_log[masks["clean_mask"]])
        print(f"  [Tweedie] {fid} ({origin}) -> raw={sc_r:.5f}, cal={sc_c:.5f} ({time.perf_counter()-t_f:.1f}s)", flush=True)
        base_cols = {
            "fold_id": fid,
            "tier": str(frow["tier"]),
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }
        parts_raw.append(pd.DataFrame({**base_cols, "pred_log": raw_log}))
        parts_cal.append(pd.DataFrame({**base_cols, "pred_log": cal_log}))

    test_ev, test_raw_log, test_cal_log = fit_predict_origin_tweedie(fc, "2017-08-15", feat_cols, power, n_est, SEEDS_5)
    dt = time.perf_counter() - t0
    peak_mb = get_peak_ram_mb()

    ref_id = "xgb_v0_5seed" if (PREDS_DIR / "xgb_v0_5seed.npz").exists() else "xgb_v0"
    ref_oof, _, _, _ = load_prediction_archive(ref_id)

    for rid, parts, tpred, note in [
        ("tweedie_lgb_raw", parts_raw, test_raw_log, f"Tweedie raw log1p(E[y]), p={power}, n_est={n_est}"),
        ("tweedie_lgb_cal", parts_cal, test_cal_log, f"Tweedie + causal inner-holdout bucket cal, p={power}, n_est={n_est}"),
    ]:
        oof_df = pd.concat(parts, ignore_index=True)
        summary = summarize_oof(oof_df, ref_oof_df=ref_oof)
        save_prediction_archive(
            rid, oof_df, test_ev["id"].to_numpy(dtype=np.int64), tpred, SEEDS_5,
            {"model": rid, "power": power, "n_estimators": n_est, "n_features": len(feat_cols), "seeds": SEEDS_5},
        )
        log_experiment({
            "run_id": rid,
            "model_family": "tweedie_lgb",
            "feature_set": "v2_all",
            "train_window": "2015-07-01..t0 (stride=7)",
            "seeds": "42 (tune) / 101..505 (conf,test)",
            **summary,
            "runtime_sec": round(dt, 2),
            "peak_ram_mb": peak_mb,
            "decision": "DIVERSITY_CANDIDATE",
            "notes": f"{note} (ref={ref_id})",
        }, log_path=REPORTS_DIR / "experiment_log_tweedie.csv")
        print(f"  => {rid}: conf_clean={summary['conf_clean_rmsle']:.5f} (delta={summary['delta_vs_ref']:+.5f}, 2017={summary['conf_2017_rmsle']:.5f})", flush=True)


if __name__ == "__main__":
    main()
