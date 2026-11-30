"""Branch A (Upgraded): 33 family-specific causal Ridge models on features_v2b + recency."""

from __future__ import annotations

import argparse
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
from store_sales.features import build_panel_cache, get_feature_columns, get_unopened_stores_at_origin
from store_sales.features_v2 import PanelCacheV2Meta
from store_sales.features_v2b import build_origin_frame_v2b
from store_sales.io import HORIZON, N_FAMILIES, REPORTS_DIR, compute_rmse_log, load_raw_data

EXCLUDE_NUMERIC = {
    "store_nbr", "family_idx", "city_idx", "state_idx", "type_idx", "cluster",
    "dow", "h", "month", "doy", "dom", "dom_bucket",
    "oil_ffill", "oil_roll7", "oil_roll28", "oil_diff_28d",
    "sin_2", "cos_2", "sin_3", "cos_3", "sin_4", "cos_4",
}


class FrameCacheV2B:
    def __init__(self, cache) -> None:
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


def fit_predict_origin_ridge_v2b(
    fc: FrameCacheV2B,
    origin_date: str,
    alphas: list[float],
    half_life: float | None = 180.0,
) -> tuple[pd.DataFrame, dict[float, np.ndarray]]:
    unopened = get_unopened_stores_at_origin(fc.cache, origin_date)
    train_df = fc.build_panel(origin_date)
    eval_df = fc.get_ev(origin_date)

    all_cols = get_feature_columns(eval_df)
    num_cols = [c for c in all_cols if c not in EXCLUDE_NUMERIC]
    cat_cols = ["store_nbr", "dow", "h"]

    w_all = None
    if half_life is not None and half_life > 0:
        age = np.maximum((pd.Timestamp(origin_date) - pd.to_datetime(train_df["date"])).dt.days.to_numpy(dtype=np.float64), 0.0)
        w_all = np.power(0.5, age / float(half_life)).astype(np.float64)

    preds_by_alpha = {a: np.zeros(len(eval_df), dtype=np.float32) for a in alphas}
    tr_fam = train_df["family_idx"].to_numpy()
    ev_fam = eval_df["family_idx"].to_numpy()

    for fi in range(N_FAMILIES):
        tm = tr_fam == fi
        em = ev_fam == fi
        if not tm.any():
            continue
        tr_f = train_df.loc[tm]
        ev_f = eval_df.loc[em]
        y_tr = tr_f["true_log"].to_numpy(dtype=np.float64)
        w_tr = w_all[tm] if w_all is not None else None

        if float(np.std(y_tr)) < 1e-8:
            m_y = float(np.mean(y_tr))
            for a in alphas:
                preds_by_alpha[a][em] = m_y
            continue

        X_num_tr = tr_f[num_cols].to_numpy(dtype=np.float32)
        X_num_ev = ev_f[num_cols].to_numpy(dtype=np.float32)
        valid = ~np.all(np.isnan(X_num_tr), axis=0)
        X_num_tr = X_num_tr[:, valid]
        X_num_ev = X_num_ev[:, valid]

        imp = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(imp.fit_transform(X_num_tr))
        X_ev_s = scaler.transform(imp.transform(X_num_ev))

        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        X_tr_c = ohe.fit_transform(tr_f[cat_cols].to_numpy(dtype=np.int32))
        X_ev_c = ohe.transform(ev_f[cat_cols].to_numpy(dtype=np.int32))

        X_tr = np.hstack([X_tr_s, X_tr_c]).astype(np.float64)
        X_ev = np.hstack([X_ev_s, X_ev_c]).astype(np.float64)

        for a in alphas:
            m = Ridge(alpha=a, solver="lsqr", max_iter=1000)
            m.fit(X_tr, y_tr, sample_weight=w_tr)
            preds_by_alpha[a][em] = np.clip(m.predict(X_ev), 0.0, None).astype(np.float32)

    if unopened:
        um = eval_df["store_nbr"].isin(unopened).to_numpy()
        for a in alphas:
            preds_by_alpha[a][um] = 0.0
    return eval_df, preds_by_alpha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--half-life", type=float, default=180.0)
    parser.add_argument("--run-id", type=str, default="ridge_v2b_hl180")
    args = parser.parse_args()

    t0 = time.perf_counter()
    raw = load_raw_data()
    cache = build_panel_cache(raw)
    fc = FrameCacheV2B(cache)
    tune_folds = load_folds(tiers=["tune"])
    all_folds = load_folds(tiers=["tune", "conf"])
    ref_oof, _, _, _ = load_prediction_archive("xgb_v0_5seed")

    alphas = [300.0, 1000.0, 3000.0, 10000.0]
    hl = args.half_life if args.half_life > 0 else None

    # Select alpha strictly on tune_01..03
    scores_by_a = {a: [] for a in alphas}
    tune_cache = {}
    for _, frow in tune_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        ev_df, pa = fit_predict_origin_ridge_v2b(fc, origin, alphas, half_life=hl)
        tune_cache[fid] = (ev_df, pa)
        masks = build_eval_masks(ev_df, fid, get_unopened_stores_at_origin(cache, origin))
        for a in alphas:
            scores_by_a[a].append(compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pa[a][masks["clean_mask"]]))
    best_a = min(alphas, key=lambda a: float(np.mean(scores_by_a[a])))
    print(f"[ridge_v2b] tune scores={ {a: round(float(np.mean(scores_by_a[a])), 5) for a in alphas} } -> selected alpha={best_a}", flush=True)

    oof_parts = []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        if fid in tune_cache:
            ev_df, pa = tune_cache[fid]
            plog = pa[best_a]
        else:
            ev_df, pa = fit_predict_origin_ridge_v2b(fc, origin, [best_a], half_life=hl)
            plog = pa[best_a]
        masks = build_eval_masks(ev_df, fid, get_unopened_stores_at_origin(cache, origin))
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], plog[masks["clean_mask"]])
        print(f"  [{args.run_id}] {fid} ({origin}) -> clean={sc:.5f}", flush=True)
        oof_parts.append(pd.DataFrame({
            "fold_id": fid, "tier": str(frow["tier"]),
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "pred_log": plog,
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))

    test_ev, test_pa = fit_predict_origin_ridge_v2b(fc, "2017-08-15", [best_a], half_life=hl)
    test_plog = test_pa[best_a]
    dt = time.perf_counter() - t0
    peak_mb = get_peak_ram_mb()

    oof_df = pd.concat(oof_parts, ignore_index=True)
    summary = summarize_oof(oof_df, ref_oof_df=ref_oof)
    save_prediction_archive(
        args.run_id, oof_df, test_ev["id"].to_numpy(dtype=np.int64), test_plog, [42],
        {"model": "ridge_v2b", "alpha": best_a, "half_life": hl},
    )
    log_experiment({
        "run_id": args.run_id,
        "model_family": "ridge_v2b",
        "feature_set": "v2b_notime",
        "train_window": f"2015-07-01..t0 (hl={int(hl)}d)" if hl else "2015-07-01..t0 (stride=7)",
        "seeds": "deterministic",
        **summary,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": "DIVERSITY_CANDIDATE",
        "notes": f"33 family-specific Ridge v2b_notime, alpha={best_a}, hl={hl}",
    }, log_path=REPORTS_DIR / "experiment_log_v2c_local.csv")
    print(f"=> {args.run_id} DONE: conf_clean={summary['conf_clean_rmsle']:.5f}, conf_2017={summary['conf_2017_rmsle']:.5f} ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
