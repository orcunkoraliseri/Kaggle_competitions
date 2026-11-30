"""Phase 5 Untouched Audit Tier Replication (audit_01..03, fresh seeds [701, 702, 703]).

Strict Phase 5 Guarantees:
  - Evaluates ONLY the untouched audit tier (audit_01=2016-07-30, audit_02=2017-01-15, audit_03=2017-06-20).
  - Uses ONLY fresh untouched seeds [701, 702, 703] (plus deterministic alpha=10000.0 for Ridge).
  - Applies exact frozen Phase 4 weights from reports/phase4_ensemble_summary.json (zero refitting!).
  - Evaluates Phase 3A baseline xgb_v0 AND every frozen Phase 4 ensemble member with exact
    tune-calibrated n_estimators / epochs / alpha / feature definitions.
  - Saves separate archives under reports/pre_submission_audit/audit_preds/*.npz and writes
    reports/pre_submission_audit/audit_results.json and audit_report.txt.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CATBOOST_ALLOW_WRITING_FILES", "FALSE")

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from store_sales.cv import build_eval_masks, load_folds
from store_sales.experiment import get_peak_ram_mb, load_prediction_archive
from store_sales.features import (
    CAT_FEATURES_GBDT,
    PanelCache,
    build_origin_frame,
    build_panel_cache,
    get_feature_columns,
    get_unopened_stores_at_origin,
)
from store_sales.features_v2 import PanelCacheV2Meta
from store_sales.features_v2b import build_origin_frame_v2b
from store_sales.io import HORIZON, N_SERIES, REPORTS_DIR, compute_rmse_log, load_raw_data
from train_ridge_v2b import fit_predict_origin_ridge_v2b
from train_wavenet_nn import (
    NeuralPanelPrecomp,
    bank_to_device,
    build_training_bank,
    flatten_h_series_preds,
    run_neural_leakage_canary,
    train_one_wavenet,
)

AUDIT_SEEDS = [701, 702, 703]
AUDIT_DIR = REPORTS_DIR / "pre_submission_audit"
AUDIT_PREDS_DIR = AUDIT_DIR / "audit_preds"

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


class AuditOriginStore:
    """Strictly causal origin-frame store restricted to train dates <= audit origin."""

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
            self._ev[t0] = build_origin_frame_v2b(self.cache, t0, include_target=True, meta=self.meta)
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
        assert pd.to_datetime(panel["date"]).max() <= eval_t0, "LEAKAGE detected in audit training panel!"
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
    raise ValueError(f"Unsupported baseline mode: {mode}")


def compute_weights(panel_df: pd.DataFrame, eval_origin: str, half_life: float | None) -> np.ndarray | None:
    if half_life is None or half_life <= 0:
        return None
    eval_t0 = pd.Timestamp(eval_origin)
    age = np.maximum((eval_t0 - pd.to_datetime(panel_df["date"])).dt.days.to_numpy(dtype=np.float64), 0.0)
    return np.power(0.5, age / float(half_life)).astype(np.float32)


def save_audit_archive(run_id: str, oof_df: pd.DataFrame, seeds: list[int], config: dict) -> Path:
    AUDIT_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = AUDIT_PREDS_DIR / f"{run_id}.npz"
    np.savez_compressed(
        out_path,
        oof_fold_ids=oof_df["fold_id"].to_numpy(dtype=str),
        oof_tiers=oof_df["tier"].to_numpy(dtype=str),
        oof_ids=oof_df["id"].to_numpy(dtype=np.int64),
        oof_dates=pd.to_datetime(oof_df["date"]).dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
        oof_store_nbr=oof_df["store_nbr"].to_numpy(dtype=np.int16),
        oof_family=oof_df["family"].to_numpy(dtype=str),
        oof_pred_log=np.clip(oof_df["pred_log"].to_numpy(dtype=np.float32), 0.0, None),
        oof_true_log=oof_df["true_log"].to_numpy(dtype=np.float32),
        oof_clean_mask=oof_df["clean_mask"].to_numpy(dtype=bool),
        oof_active_clean_mask=oof_df["active_clean_mask"].to_numpy(dtype=bool),
        seeds=np.asarray(seeds, dtype=np.int32),
        config_json=np.array(json.dumps(config)),
    )
    return out_path


def load_audit_archive(run_id: str) -> tuple[pd.DataFrame, list[int], dict]:
    p = AUDIT_PREDS_DIR / f"{run_id}.npz"
    with np.load(p, allow_pickle=False) as d:
        df = pd.DataFrame({
            "fold_id": d["oof_fold_ids"],
            "tier": d["oof_tiers"],
            "id": d["oof_ids"],
            "date": d["oof_dates"],
            "store_nbr": d["oof_store_nbr"],
            "family": d["oof_family"],
            "pred_log": d["oof_pred_log"],
            "true_log": d["oof_true_log"],
            "clean_mask": d["oof_clean_mask"],
            "active_clean_mask": d["oof_active_clean_mask"],
        })
        seeds = [int(x) for x in d["seeds"].tolist()]
        cfg = json.loads(str(d["config_json"].item()))
    return df, seeds, cfg


def eval_gbdt_audit(
    store: AuditOriginStore,
    audit_folds: pd.DataFrame,
    run_id: str,
    mtype: str,
    feat_cols: list[str],
    bmode: str,
    hl: float | None,
    n_est: int,
    params: dict,
    skip_existing: bool,
) -> pd.DataFrame:
    out_p = AUDIT_PREDS_DIR / f"{run_id}.npz"
    if skip_existing and out_p.exists():
        print(f"[SKIP EXISTING AUDIT] {run_id}", flush=True)
        df, _, _ = load_audit_archive(run_id)
        return df

    print(f"\n=== AUDIT {run_id} ({mtype}, feats={len(feat_cols)}, base={bmode}, hl={hl}, n_est={n_est}, seeds={AUDIT_SEEDS}) ===", flush=True)
    t0 = time.perf_counter()
    cat_cols = [c for c in CAT_FEATURES_GBDT if c in feat_cols]
    parts = []

    for _, frow in audit_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        tf = time.perf_counter()
        unopened = get_unopened_stores_at_origin(store.cache, origin)
        tr_df = store.build_panel(origin)
        ev_df = store.get_ev(origin)

        y_tr = tr_df["true_log"].to_numpy(dtype=np.float32) - compute_baseline(tr_df, bmode)
        w_tr = compute_weights(tr_df, origin, hl)
        b_ev = compute_baseline(ev_df, bmode)

        X_tr = prepare_xgb_df(tr_df, feat_cols) if mtype == "xgb" else tr_df[feat_cols]
        X_ev = prepare_xgb_df(ev_df, feat_cols) if mtype == "xgb" else ev_df[feat_cols]

        acc = np.zeros(len(ev_df), dtype=np.float64)
        for sd in AUDIT_SEEDS:
            if mtype == "xgb":
                m = xgb.XGBRegressor(**params, n_estimators=n_est, random_state=sd)
                m.fit(X_tr, y_tr, sample_weight=w_tr, verbose=False)
                rp = m.predict(X_ev)
            else:
                m = lgb.LGBMRegressor(**params, n_estimators=n_est, random_state=sd)
                m.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=cat_cols)
                rp = m.predict(X_ev)
            acc += np.clip(b_ev + rp, 0.0, None)

        plog = (acc / len(AUDIT_SEEDS)).astype(np.float32)
        if unopened:
            plog[ev_df["store_nbr"].isin(unopened).to_numpy()] = 0.0

        masks = build_eval_masks(ev_df, fid, unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], plog[masks["clean_mask"]])
        print(f"  [{run_id}] {fid} ({origin}) -> clean={sc:.5f} ({time.perf_counter()-tf:.1f}s)", flush=True)

        parts.append(pd.DataFrame({
            "fold_id": fid,
            "tier": "audit",
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [store.cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "pred_log": plog,
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))
        del tr_df, X_tr
        gc.collect()

    oof_df = pd.concat(parts, ignore_index=True)
    save_audit_archive(
        run_id,
        oof_df,
        AUDIT_SEEDS,
        {
            "run_id": run_id,
            "model_type": mtype,
            "n_features": len(feat_cols),
            "baseline_mode": bmode,
            "half_life": hl,
            "n_estimators": n_est,
            "seeds": AUDIT_SEEDS,
            "runtime_sec": round(time.perf_counter() - t0, 2),
        },
    )
    return oof_df


def eval_ridge_audit(
    store: AuditOriginStore,
    audit_folds: pd.DataFrame,
    run_id: str,
    alpha: float,
    half_life: float,
    skip_existing: bool,
) -> pd.DataFrame:
    out_p = AUDIT_PREDS_DIR / f"{run_id}.npz"
    if skip_existing and out_p.exists():
        print(f"[SKIP EXISTING AUDIT] {run_id}", flush=True)
        df, _, _ = load_audit_archive(run_id)
        return df

    print(f"\n=== AUDIT {run_id} (ridge_v2b, alpha={alpha}, hl={half_life}, deterministic) ===", flush=True)
    t0 = time.perf_counter()
    parts = []
    for _, frow in audit_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        tf = time.perf_counter()
        ev_df, pa = fit_predict_origin_ridge_v2b(store, origin, [alpha], half_life=half_life)
        plog = pa[alpha].astype(np.float32)
        unopened = get_unopened_stores_at_origin(store.cache, origin)
        masks = build_eval_masks(ev_df, fid, unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], plog[masks["clean_mask"]])
        print(f"  [{run_id}] {fid} ({origin}) -> clean={sc:.5f} ({time.perf_counter()-tf:.1f}s)", flush=True)
        parts.append(pd.DataFrame({
            "fold_id": fid,
            "tier": "audit",
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [store.cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "pred_log": plog,
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))
    oof_df = pd.concat(parts, ignore_index=True)
    save_audit_archive(
        run_id,
        oof_df,
        AUDIT_SEEDS,
        {"run_id": run_id, "model_type": "ridge_v2b", "alpha": alpha, "half_life": half_life, "deterministic": True, "runtime_sec": round(time.perf_counter() - t0, 2)},
    )
    return oof_df


def eval_wavenet_audit(
    cache: PanelCache,
    audit_folds: pd.DataFrame,
    run_id: str,
    epochs: int,
    origin_stride: int,
    batch_size: int,
    lr: float,
    skip_existing: bool,
) -> pd.DataFrame:
    out_p = AUDIT_PREDS_DIR / f"{run_id}.npz"
    if skip_existing and out_p.exists():
        print(f"[SKIP EXISTING AUDIT] {run_id}", flush=True)
        df, _, _ = load_audit_archive(run_id)
        return df

    torch_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== AUDIT {run_id} (WaveNet-lite, device={torch_dev}, epochs={epochs}, seeds={AUDIT_SEEDS}) ===", flush=True)
    t0 = time.perf_counter()
    run_neural_leakage_canary(cache)
    pre = NeuralPanelPrecomp(cache)
    parts = []

    for _, frow in audit_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        tf = time.perf_counter()
        i0 = cache.date_to_idx[pd.Timestamp(origin)]
        bank_np = build_training_bank(pre, origin, origin_stride=origin_stride)
        bank_g = bank_to_device(bank_np, torch_dev)
        del bank_np

        preds_acc = np.zeros((N_SERIES, HORIZON), dtype=np.float64)
        for sd in AUDIT_SEEDS:
            p_sh, _ = train_one_wavenet(pre, bank_g, i0, seed=sd, epochs=epochs, batch_size=batch_size, lr=lr, device=torch_dev)
            preds_acc += p_sh
        pred_flat = flatten_h_series_preds((preds_acc / len(AUDIT_SEEDS)).astype(np.float32))
        del bank_g
        if torch_dev.type == "cuda":
            torch.cuda.empty_cache()

        ev_df = build_origin_frame(cache, origin, include_target=True)
        unopened = get_unopened_stores_at_origin(cache, origin)
        if unopened:
            pred_flat[ev_df["store_nbr"].isin(unopened).to_numpy()] = 0.0
        masks = build_eval_masks(ev_df, fid, unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_flat[masks["clean_mask"]])
        print(f"  [{run_id}] {fid} ({origin}) -> clean={sc:.5f} ({time.perf_counter()-tf:.1f}s)", flush=True)

        parts.append(pd.DataFrame({
            "fold_id": fid,
            "tier": "audit",
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "pred_log": pred_flat,
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))

    oof_df = pd.concat(parts, ignore_index=True)
    save_audit_archive(
        run_id,
        oof_df,
        AUDIT_SEEDS,
        {"run_id": run_id, "model_type": "torch_wavenet_1dcnn", "epochs": epochs, "origin_stride": origin_stride, "batch_size": batch_size, "lr": lr, "seeds": AUDIT_SEEDS, "runtime_sec": round(time.perf_counter() - t0, 2)},
    )
    return oof_df


def summarize_audit_df(df: pd.DataFrame, ref_df: pd.DataFrame | None = None) -> dict:
    folds = ["audit_01", "audit_02", "audit_03"]
    clean_sc, act_sc, raw_sc = {}, {}, {}
    for fid in folds:
        sub = df[df["fold_id"] == fid]
        clean_sc[fid] = compute_rmse_log(sub.loc[sub["clean_mask"], "true_log"], sub.loc[sub["clean_mask"], "pred_log"])
        act_sc[fid] = compute_rmse_log(sub.loc[sub["active_clean_mask"], "true_log"], sub.loc[sub["active_clean_mask"], "pred_log"])
        raw_sc[fid] = compute_rmse_log(sub["true_log"], sub["pred_log"])

    clean_mean = float(np.mean([clean_sc[f] for f in folds]))
    act_mean = float(np.mean([act_sc[f] for f in folds]))
    raw_mean = float(np.mean([raw_sc[f] for f in folds]))

    # Store 52 is unopened on audit_01 and audit_02, active on audit_03
    s52_a3 = df[(df["fold_id"] == "audit_03") & (df["store_nbr"] == 52)]
    s52_rmsle = compute_rmse_log(s52_a3["true_log"], s52_a3["pred_log"])

    sch = df[(df["family"] == "SCHOOL AND OFFICE SUPPLIES") & df["clean_mask"]]
    sch_rmsle = compute_rmse_log(sch["true_log"], sch["pred_log"])
    sch_bias = float(np.mean(sch["pred_log"].astype(float) - sch["true_log"].astype(float)))
    sch_folds = {}
    for fid in folds:
        sf = sch[sch["fold_id"] == fid]
        sch_folds[fid] = {
            "rmsle": round(compute_rmse_log(sf["true_log"], sf["pred_log"]), 5),
            "bias": round(float(np.mean(sf["pred_log"].astype(float) - sf["true_log"].astype(float))), 5),
        }

    out = {
        "audit_clean_rmsle": round(clean_mean, 5),
        "audit_active_clean_rmsle": round(act_mean, 5),
        "audit_raw_rmsle": round(raw_mean, 5),
        "audit_01": round(clean_sc["audit_01"], 5),
        "audit_02": round(clean_sc["audit_02"], 5),
        "audit_03": round(clean_sc["audit_03"], 5),
        "store52_audit03_rmsle": round(s52_rmsle, 5),
        "school_clean_rmsle": round(sch_rmsle, 5),
        "school_clean_bias": round(sch_bias, 5),
        "school_per_fold": sch_folds,
    }
    if ref_df is not None:
        ref_clean = {}
        for fid in folds:
            rsub = ref_df[ref_df["fold_id"] == fid]
            ref_clean[fid] = compute_rmse_log(rsub.loc[rsub["clean_mask"], "true_log"], rsub.loc[rsub["clean_mask"], "pred_log"])
        ref_mean = float(np.mean([ref_clean[f] for f in folds]))
        out["delta_vs_xgb_v0"] = round(clean_mean - ref_mean, 5)
        out["wins_of_3_vs_xgb_v0"] = int(sum(clean_sc[f] < ref_clean[f] for f in folds))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    # Safety assertions: Phase 4 lock & PRE_SUBMISSION_EVAL_PROMPT.md must already exist!
    ens_path = REPORTS_DIR / "phase4_ensemble_summary.json"
    eval_prompt_path = REPORTS_DIR.parent / "PRE_SUBMISSION_EVAL_PROMPT.md"
    assert ens_path.exists(), f"Missing frozen Phase 4 ensemble config: {ens_path}"
    assert eval_prompt_path.exists(), f"Missing {eval_prompt_path}: write PRE_SUBMISSION_EVAL_PROMPT.md BEFORE touching audit_01..03!"

    ens_cfg = json.loads(ens_path.read_text(encoding="utf-8"))
    frozen_weights: dict[str, float] = {k: float(v) for k, v in ens_cfg["weights"].items()}
    hedge_weights: dict[str, float] = {k: float(v) for k, v in ens_cfg["hedge_school_weights"].items()}
    hedge_alpha = float(ens_cfg["hedge_school_blend_alpha"])

    # Read exact tune-calibrated configs from Phase 3A/3B .npz archives
    req_ids = ["xgb_v0"] + list(frozen_weights.keys())
    cfgs = {}
    for rid in req_ids:
        _, _, _, c = load_prediction_archive(rid)
        cfgs[rid] = c

    assert int(cfgs["xgb_v0"]["n_estimators"]) == 976
    assert int(cfgs["xgb_v2b_all_hl180"]["n_est_map"]["None"]) == 1085
    assert int(cfgs["xgb_v2c_notime_fin_raw"]["n_est_map"]["None"]) == 2671
    assert int(cfgs["lgb_v2b_fin_hl180"]["n_est_map"]["None"]) == 1800
    assert int(cfgs["xgb_res_sd4w"]["n_estimators"]) == 880
    assert float(cfgs["ridge_v2b_hl180"]["alpha"]) == 10000.0
    assert int(cfgs["wavenet_1dcnn"]["epochs"]) == 12

    t0 = time.perf_counter()
    raw = load_raw_data()
    cache = build_panel_cache(raw)
    store = AuditOriginStore(cache)
    audit_folds = load_folds(tiers=["audit"])
    assert len(audit_folds) == 3, f"Expected 3 audit folds, got {len(audit_folds)}"

    sample_ev = store.get_ev("2016-07-30")
    all_cols = get_feature_columns(sample_ev)
    extra = set(POOLED_DOW_COLS) | set(PROMO_V2B_COLS) | set(DOM_LIFT_COLS)
    v0_cols = [c for c in all_cols if c not in extra]
    f_v2b_all = v0_cols + POOLED_DOW_COLS + PROMO_V2B_COLS + DOM_LIFT_COLS
    f_v2c_notime = [c for c in (v0_cols + POOLED_DOW_COLS + PROMO_V2B_COLS) if c not in TIME_PROXY_COLS]
    assert len(v0_cols) == 101 and len(f_v2b_all) == 149 and len(f_v2c_notime) == 131

    xgb_v0_params = {
        "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist",
        "device": args.device, "enable_categorical": True, "max_depth": 7,
        "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
        "min_child_weight": 50, "reg_alpha": 1.0, "reg_lambda": 5.0, "max_bin": 256, "n_jobs": -1,
    }
    xgb_v2b_params = {**xgb_v0_params, "colsample_bytree": 0.75}
    xgb_fin_params = {**xgb_v0_params, "learning_rate": 0.025, "min_child_weight": 60, "colsample_bytree": 0.70, "reg_lambda": 8.0}
    lgb_fin_params = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.025, "num_leaves": 79,
        "min_child_samples": 60, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.70,
        "reg_alpha": 1.0, "reg_lambda": 8.0, "n_jobs": -1, "verbose": -1,
    }

    audit_dfs: dict[str, pd.DataFrame] = {}
    audit_dfs["xgb_v0"] = eval_gbdt_audit(store, audit_folds, "xgb_v0", "xgb", v0_cols, "raw", None, 976, xgb_v0_params, args.skip_existing)
    audit_dfs["xgb_v2b_all_hl180"] = eval_gbdt_audit(store, audit_folds, "xgb_v2b_all_hl180", "xgb", f_v2b_all, "raw", 180.0, 1085, xgb_v2b_params, args.skip_existing)
    audit_dfs["xgb_v2c_notime_fin_raw"] = eval_gbdt_audit(store, audit_folds, "xgb_v2c_notime_fin_raw", "xgb", f_v2c_notime, "raw", None, 2671, xgb_fin_params, args.skip_existing)
    audit_dfs["xgb_res_sd4w"] = eval_gbdt_audit(store, audit_folds, "xgb_res_sd4w", "xgb", v0_cols, "sd4w_shrunk", None, 880, xgb_v0_params, args.skip_existing)
    audit_dfs["lgb_v2b_fin_hl180"] = eval_gbdt_audit(store, audit_folds, "lgb_v2b_fin_hl180", "lgb", f_v2b_all, "raw", 180.0, 1800, lgb_fin_params, args.skip_existing)
    audit_dfs["ridge_v2b_hl180"] = eval_ridge_audit(store, audit_folds, "ridge_v2b_hl180", alpha=10000.0, half_life=180.0, skip_existing=args.skip_existing)
    del store
    gc.collect()
    audit_dfs["wavenet_1dcnn"] = eval_wavenet_audit(cache, audit_folds, "wavenet_1dcnn", epochs=12, origin_stride=2, batch_size=4096, lr=0.002, skip_existing=args.skip_existing)

    # Strict alignment verification across all 7 audit outputs
    ref_df = audit_dfs["xgb_v0"]
    for rid, df in audit_dfs.items():
        assert np.array_equal(df["id"].to_numpy(), ref_df["id"].to_numpy()), f"Audit ID mismatch in {rid}"
        assert np.array_equal(df["fold_id"].to_numpy(), ref_df["fold_id"].to_numpy()), f"Audit fold_id mismatch in {rid}"

    # Apply EXACT frozen Phase 4 weights (zero refitting on audit!)
    sub_a_pred = np.zeros(len(ref_df), dtype=np.float64)
    for m, w in frozen_weights.items():
        sub_a_pred += w * audit_dfs[m]["pred_log"].to_numpy(dtype=np.float64)
    sub_a_pred = np.clip(sub_a_pred, 0.0, None)

    hedge_pred = np.zeros(len(ref_df), dtype=np.float64)
    for m, hw in hedge_weights.items():
        hedge_pred += hw * audit_dfs[m]["pred_log"].to_numpy(dtype=np.float64)
    sch_mask = (ref_df["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()
    sub_b_pred = sub_a_pred.copy()
    sub_b_pred[sch_mask] = np.clip((1.0 - hedge_alpha) * sub_a_pred[sch_mask] + hedge_alpha * hedge_pred[sch_mask], 0.0, None)

    sub_a_df = ref_df.copy()
    sub_a_df["pred_log"] = sub_a_pred.astype(np.float32)
    sub_b_df = ref_df.copy()
    sub_b_df["pred_log"] = sub_b_pred.astype(np.float32)

    save_audit_archive("submission_a_primary_audit", sub_a_df, AUDIT_SEEDS, {"frozen_weights": frozen_weights, "seeds": AUDIT_SEEDS})
    save_audit_archive("submission_b_hedge_audit", sub_b_df, AUDIT_SEEDS, {"frozen_weights": frozen_weights, "hedge_weights": hedge_weights, "hedge_alpha": hedge_alpha, "seeds": AUDIT_SEEDS})

    # Summarize all members + Sub A + Sub B
    models_summary = {rid: summarize_audit_df(df, ref_df=ref_df) for rid, df in audit_dfs.items()}
    sub_a_summary = summarize_audit_df(sub_a_df, ref_df=ref_df)
    sub_b_summary = summarize_audit_df(sub_b_df, ref_df=ref_df)

    # Compute clean audit error audit for Sub A (top 8 families & horizon h=1..16)
    clean_a = sub_a_df[sub_a_df["clean_mask"]].copy()
    fold_orig = {str(r["fold_id"]): str(r["origin_date"]) for _, r in audit_folds.iterrows()}
    clean_a["h"] = (pd.to_datetime(clean_a["date"]) - pd.to_datetime(clean_a["fold_id"].map(fold_orig))).dt.days
    clean_a["err"] = clean_a["pred_log"].astype(float) - clean_a["true_log"].astype(float)
    clean_a["sq_err"] = clean_a["err"] ** 2
    tot_sq = float(clean_a["sq_err"].sum())

    fam_audit = clean_a.groupby("family").agg(
        sq_share=("sq_err", lambda s: round(float(s.sum()) / tot_sq, 4)),
        rmsle=("sq_err", lambda s: round(float(np.sqrt(s.mean())), 4)),
        bias=("err", lambda s: round(float(s.mean()), 4)),
    ).sort_values("sq_share", ascending=False)

    h_audit = {
        int(hv): round(float(np.sqrt(g["sq_err"].mean())), 5)
        for hv, g in clean_a.groupby("h")
    }

    # Check catboost_info hygiene
    cb_dirs = list(REPORTS_DIR.parent.rglob("catboost_info"))
    assert len(cb_dirs) == 0, f"Found catboost_info: {cb_dirs}"

    results = {
        "audit_seeds": AUDIT_SEEDS,
        "audit_folds": audit_folds[["fold_id", "origin_date", "val_start", "val_end", "n_clean_rows", "n_active_clean_rows"]].to_dict(orient="records"),
        "frozen_weights": frozen_weights,
        "hedge_school_weights": hedge_weights,
        "hedge_school_blend_alpha": hedge_alpha,
        "models": models_summary,
        "submission_a_primary": sub_a_summary,
        "submission_b_hedge": sub_b_summary,
        "sub_a_top8_families": fam_audit.head(8).to_dict(orient="index"),
        "sub_a_horizon_rmsle": h_audit,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "peak_ram_mb": get_peak_ram_mb(),
    }

    lines = [
        "=== PHASE 5 UNTOUCHED AUDIT TIER RESULTS (audit_01..03, fresh seeds [701, 702, 703]) ===",
        f"Runtime: {results['runtime_sec']:.1f}s | Peak RAM: {results['peak_ram_mb']:.1f} MB",
        f"{'model_id':<24} {'aud_cln':>8} {'d_v0':>8} {'w/3':>4} {'act_cln':>8} {'aud_01':>8} {'aud_02':>8} {'aud_03':>8} {'s52_a3':>8} {'sch_rm':>7}",
    ]
    order = ["xgb_v0", "xgb_v2b_all_hl180", "xgb_v2c_notime_fin_raw", "lgb_v2b_fin_hl180", "xgb_res_sd4w", "ridge_v2b_hl180", "wavenet_1dcnn"]
    for rid in order:
        s = models_summary[rid]
        lines.append(
            f"{rid:<24} {s['audit_clean_rmsle']:8.5f} {s['delta_vs_xgb_v0']:+8.5f} {s['wins_of_3_vs_xgb_v0']:4d} "
            f"{s['audit_active_clean_rmsle']:8.5f} {s['audit_01']:8.5f} {s['audit_02']:8.5f} {s['audit_03']:8.5f} "
            f"{s['store52_audit03_rmsle']:8.5f} {s['school_clean_rmsle']:7.4f}"
        )
    for label, s in [("SUB_A_PRIMARY", sub_a_summary), ("SUB_B_SCHOOL_HEDGE", sub_b_summary)]:
        lines.append("-" * 104)
        lines.append(
            f"{label:<24} {s['audit_clean_rmsle']:8.5f} {s['delta_vs_xgb_v0']:+8.5f} {s['wins_of_3_vs_xgb_v0']:4d} "
            f"{s['audit_active_clean_rmsle']:8.5f} {s['audit_01']:8.5f} {s['audit_02']:8.5f} {s['audit_03']:8.5f} "
            f"{s['store52_audit03_rmsle']:8.5f} {s['school_clean_rmsle']:7.4f}"
        )
    lines.append("\n=== SUBMISSION A TOP 8 ERROR FAMILIES (AUDIT CLEAN) ===")
    for fam, r in fam_audit.head(8).iterrows():
        lines.append(f"  {fam:<28} share={r['sq_share']:.4f} rmsle={r['rmsle']:.4f} bias={r['bias']:+.4f}")
    lines.append("\n=== SUBMISSION A HORIZON RMSLE (AUDIT CLEAN) ===")
    lines.append("  " + ", ".join(f"h{k:02d}:{v:.4f}" for k, v in h_audit.items()))

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    (AUDIT_DIR / "audit_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (AUDIT_DIR / "audit_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
