"""Phase 2 (two-step feature ablation) and Phase 3 (streamlined diverse model core + light tuning)."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import asdict
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import ElasticNetCV, Lasso, LassoCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from house_prices import FOLDS_PATH, REPORTS_DIR
from house_prices.cv import (
    CONFIRM_SEEDS,
    ID_2550,
    TUNE_SEED,
    build_or_load_folds,
    drop_outliers_from_train_idx,
    evaluate_repeats,
    get_outlier_mask,
    iter_folds,
    paired_comparison,
    run_cv_repeats,
    score_oof,
)
from house_prices.features import (
    FeatureConfig,
    TreeBlockFTransformer,
    build_linear_frames,
    build_tree_frames,
    make_linear_preprocessor,
)
from house_prices.io import (
    append_experiment_log,
    load_preds,
    load_raw_data,
    save_preds,
)

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

SELECTED_FEATURES_PATH = REPORTS_DIR / "selected_features.json"


def _fmt_repeats(arr: np.ndarray) -> str:
    return ",".join(f"{x:.6f}" for x in arr)


def _make_lasso_fp(col_spec: dict[str, list[str]], alpha: float = 0.0005):
    def fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
        pipe = Pipeline(
            [
                ("prep", make_linear_preprocessor(col_spec)),
                ("model", Lasso(alpha=alpha, max_iter=30000)),
            ]
        )
        pipe.fit(Xtr, ytr)
        return pipe.predict(Xva), pipe.predict(Xte)

    return fp


def _make_xgb_fp(params: dict[str, Any], use_block_f: bool = False):
    def fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
        if use_block_f:
            bf = TreeBlockFTransformer(random_state=seed * 100 + fold_idx)
            Xtr_f = bf.fit_transform(Xtr, ytr)
            Xva_f = bf.transform(Xva)
            Xte_f = bf.transform(Xte)
        else:
            Xtr_f, Xva_f, Xte_f = Xtr, Xva, Xte
        model = xgb.XGBRegressor(
            enable_categorical=True,
            tree_method="hist",
            random_state=seed * 100 + fold_idx,
            n_jobs=-1,
            **params,
        )
        model.fit(Xtr_f, ytr)
        return model.predict(Xva_f), model.predict(Xte_f)

    return fp


def _make_lgbm_fp(params: dict[str, Any], use_block_f: bool = False):
    def fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
        if use_block_f:
            bf = TreeBlockFTransformer(random_state=seed * 100 + fold_idx)
            Xtr_f = bf.fit_transform(Xtr, ytr)
            Xva_f = bf.transform(Xva)
            Xte_f = bf.transform(Xte)
        else:
            Xtr_f, Xva_f, Xte_f = Xtr, Xva, Xte
        model = lgb.LGBMRegressor(
            random_state=seed * 100 + fold_idx,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
        model.fit(Xtr_f, ytr)
        return model.predict(Xva_f), model.predict(Xte_f)

    return fp


def _log_run(
    phase: str,
    run_name: str,
    model_family: str,
    feature_set: str,
    metrics: dict[str, Any],
    pred2550_usd: float,
    comp: dict[str, Any] | None = None,
    decision: str = "",
    notes: str = "",
    seed_group: str = "confirm_100_104",
) -> None:
    append_experiment_log(
        {
            "phase": phase,
            "run_name": run_name,
            "model_family": model_family,
            "feature_set": feature_set,
            "seed_group": seed_group,
            "cv_clean_mean": f"{metrics['cv_clean_mean']:.6f}",
            "cv_clean_std": f"{metrics['cv_clean_std']:.6f}",
            "cv_clean_repeats": _fmt_repeats(metrics["cv_clean_repeats"]),
            "cv_full_mean": f"{metrics['cv_full_mean']:.6f}",
            "err1299_mean": f"{metrics['err1299_mean']:.4f}",
            "err524_mean": f"{metrics['err524_mean']:.4f}",
            "pred2550_usd": f"{pred2550_usd:.0f}",
            "delta_vs_ref": f"{comp['mean_delta']:+.6f}" if comp is not None else "",
            "wins_vs_ref": f"{comp['wins']}/{comp['total']}" if comp is not None else "",
            "decision": decision,
            "notes": notes,
        }
    )


def run_phase2(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    folds_df: pd.DataFrame,
    y_log1p: np.ndarray,
    train_ids: np.ndarray,
    outlier_mask: np.ndarray,
    i2550: int,
) -> dict[str, Any]:
    """Phase 2: Two-step paired ablation (Step 2A Core + 2 toggles, Step 2B Tree Block F)."""
    t0 = time.perf_counter()
    print("\n================ PHASE 2: TWO-STEP FEATURE ABLATION ================")

    # Load Phase 1 baselines for exact paired comparisons on confirmation seeds 100..104
    base_lasso_metrics = evaluate_repeats(y_log1p, load_preds("baseline_lasso")["oof_repeats"], train_ids)
    base_xgb_metrics = evaluate_repeats(y_log1p, load_preds("baseline_xgb")["oof_repeats"], train_ids)
    base_lgb_metrics = evaluate_repeats(y_log1p, load_preds("baseline_lgbm")["oof_repeats"], train_ids)

    xgb_base_params = dict(
        n_estimators=500, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0
    )
    lgb_base_params = dict(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=10,
        min_child_samples=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=2.0,
    )

    # --- Step 2A: Core Trap-Fixed Engineered Set vs Base ---
    core_cfg = FeatureConfig(core_mode="full", lotfrontage_mode="global", cond_multihot=False)
    totals_cfg = FeatureConfig(core_mode="totals_only", lotfrontage_mode="global", cond_multihot=False)
    X_lin_core_tr, X_lin_core_te, lin_core_spec = build_linear_frames(train_raw, test_raw, core_cfg)
    X_tree_core_tr, X_tree_core_te, _ = build_tree_frames(train_raw, test_raw, core_cfg)
    X_tree_tot_tr, X_tree_tot_te, _ = build_tree_frames(train_raw, test_raw, totals_cfg)
    print(
        f"[Step 2A] Core shapes -> linear: cont={len(lin_core_spec['cont_cols'])}, "
        f"bin={len(lin_core_spec['binary_cols'])}, cat={len(lin_core_spec['cat_cols'])}, "
        f"logged={len(lin_core_spec['logged_cols'])} | tree_full: {X_tree_core_tr.shape}, tree_totals: {X_tree_tot_tr.shape}"
    )

    oof_lin_core, te_lin_core = run_cv_repeats(
        _make_lasso_fp(lin_core_spec), X_lin_core_tr, y_log1p, X_lin_core_te, folds_df, outlier_mask
    )
    m_lin_core = evaluate_repeats(y_log1p, oof_lin_core, train_ids)
    c_lin_core = paired_comparison(base_lasso_metrics["cv_clean_repeats"], m_lin_core["cv_clean_repeats"])
    _log_run(
        "Phase 2A",
        "ablate_2A_core_lasso",
        "Lasso",
        "core_full_lf_global",
        m_lin_core,
        float(np.expm1(te_lin_core.mean(axis=0)[i2550])),
        c_lin_core,
        decision="KEEP" if c_lin_core["passed"] else "DROP",
        notes="Core engineered set vs Phase 1 base",
    )
    print(
        f"  [2A Lasso Core] cv_clean={m_lin_core['cv_clean_mean']:.5f} "
        f"(delta={c_lin_core['mean_delta']*1e4:+.1f}e-4, wins={c_lin_core['wins']}/5) -> "
        f"{'KEEP' if c_lin_core['passed'] else 'DROP'}"
    )

    # For trees, test totals_only (totals + GLQ + lifecycle + flags, without redundant ratios/scores)
    oof_xgb_tot, te_xgb_tot = run_cv_repeats(
        _make_xgb_fp(xgb_base_params), X_tree_tot_tr, y_log1p, X_tree_tot_te, folds_df, outlier_mask
    )
    m_xgb_tot = evaluate_repeats(y_log1p, oof_xgb_tot, train_ids)
    c_xgb_tot = paired_comparison(base_xgb_metrics["cv_clean_repeats"], m_xgb_tot["cv_clean_repeats"])
    _log_run(
        "Phase 2A",
        "ablate_2A_totals_xgb",
        "XGBoost",
        "core_totals_lf_global",
        m_xgb_tot,
        float(np.expm1(te_xgb_tot.mean(axis=0)[i2550])),
        c_xgb_tot,
        decision="KEEP" if c_xgb_tot["passed"] else "DROP",
        notes="Totals + GLQ + lifecycle + flags vs Phase 1 base",
    )
    print(
        f"  [2A XGB  Totals] cv_clean={m_xgb_tot['cv_clean_mean']:.5f} "
        f"(delta={c_xgb_tot['mean_delta']*1e4:+.1f}e-4, wins={c_xgb_tot['wins']}/5) -> "
        f"{'KEEP' if c_xgb_tot['passed'] else 'DROP'}"
    )

    oof_lgb_tot, te_lgb_tot = run_cv_repeats(
        _make_lgbm_fp(lgb_base_params), X_tree_tot_tr, y_log1p, X_tree_tot_te, folds_df, outlier_mask
    )
    m_lgb_tot = evaluate_repeats(y_log1p, oof_lgb_tot, train_ids)
    c_lgb_tot = paired_comparison(base_lgb_metrics["cv_clean_repeats"], m_lgb_tot["cv_clean_repeats"])
    _log_run(
        "Phase 2A",
        "ablate_2A_totals_lgbm",
        "LightGBM",
        "core_totals_lf_global",
        m_lgb_tot,
        float(np.expm1(te_lgb_tot.mean(axis=0)[i2550])),
        c_lgb_tot,
        decision="KEEP" if c_lgb_tot["passed"] else "DROP",
        notes="Totals + GLQ + lifecycle + flags vs Phase 1 base",
    )
    print(
        f"  [2A LGBM Totals] cv_clean={m_lgb_tot['cv_clean_mean']:.5f} "
        f"(delta={c_lgb_tot['mean_delta']*1e4:+.1f}e-4, wins={c_lgb_tot['wins']}/5) -> "
        f"{'KEEP' if c_lgb_tot['passed'] else 'DROP'}"
    )

    # Lock core_mode per branch strictly by paired bar
    lin_core_mode = "full" if c_lin_core["passed"] else "none"
    tree_core_mode = "totals_only" if (c_xgb_tot["passed"] or c_lgb_tot["passed"]) else "none"
    lin_ref_scores = m_lin_core["cv_clean_repeats"] if lin_core_mode == "full" else base_lasso_metrics["cv_clean_repeats"]
    xgb_ref_scores = m_xgb_tot["cv_clean_repeats"] if tree_core_mode == "totals_only" else base_xgb_metrics["cv_clean_repeats"]
    lgb_ref_scores = m_lgb_tot["cv_clean_repeats"] if tree_core_mode == "totals_only" else base_lgb_metrics["cv_clean_repeats"]

    # --- Toggle (i): LotFrontage global median + flag vs dropped ---
    lf_drop_cfg_lin = FeatureConfig(core_mode=lin_core_mode, lotfrontage_mode="drop", cond_multihot=False)
    X_lin_lfd_tr, X_lin_lfd_te, lin_lfd_spec = build_linear_frames(train_raw, test_raw, lf_drop_cfg_lin)
    oof_lin_lfd, te_lin_lfd = run_cv_repeats(
        _make_lasso_fp(lin_lfd_spec), X_lin_lfd_tr, y_log1p, X_lin_lfd_te, folds_df, outlier_mask
    )
    m_lin_lfd = evaluate_repeats(y_log1p, oof_lin_lfd, train_ids)
    c_lin_keep_lf = paired_comparison(m_lin_lfd["cv_clean_repeats"], lin_ref_scores)
    c_lin_drop_lf = paired_comparison(lin_ref_scores, m_lin_lfd["cv_clean_repeats"])
    lin_lf_mode = "global" if c_lin_keep_lf["passed"] else "drop"
    _log_run(
        "Phase 2A",
        "ablate_2A_toggle_lotfrontage_lasso",
        "Lasso",
        f"core_{lin_core_mode}_lf_drop",
        m_lin_lfd,
        float(np.expm1(te_lin_lfd.mean(axis=0)[i2550])),
        c_lin_drop_lf,
        decision=f"LF={lin_lf_mode}",
        notes=f"drop vs global delta={c_lin_drop_lf['mean_delta']*1e4:+.1f}e-4; keep_lf passed={c_lin_keep_lf['passed']}",
    )
    print(
        f"  [Toggle i Lasso LotFrontage] drop={m_lin_lfd['cv_clean_mean']:.5f} vs global={lin_ref_scores.mean():.5f} "
        f"(drop-global={c_lin_drop_lf['mean_delta']*1e4:+.1f}e-4, wins={c_lin_drop_lf['wins']}/5) -> LF={lin_lf_mode}"
    )

    lf_drop_cfg_tree = FeatureConfig(core_mode=tree_core_mode, lotfrontage_mode="drop", cond_multihot=False)
    X_tree_lfd_tr, X_tree_lfd_te, _ = build_tree_frames(train_raw, test_raw, lf_drop_cfg_tree)
    oof_xgb_lfd, te_xgb_lfd = run_cv_repeats(
        _make_xgb_fp(xgb_base_params), X_tree_lfd_tr, y_log1p, X_tree_lfd_te, folds_df, outlier_mask
    )
    m_xgb_lfd = evaluate_repeats(y_log1p, oof_xgb_lfd, train_ids)
    c_xgb_keep_lf = paired_comparison(m_xgb_lfd["cv_clean_repeats"], xgb_ref_scores)
    c_xgb_drop_lf = paired_comparison(xgb_ref_scores, m_xgb_lfd["cv_clean_repeats"])
    tree_lf_mode = "global" if c_xgb_keep_lf["passed"] else "drop"
    _log_run(
        "Phase 2A",
        "ablate_2A_toggle_lotfrontage_xgb",
        "XGBoost",
        f"core_{tree_core_mode}_lf_drop",
        m_xgb_lfd,
        float(np.expm1(te_xgb_lfd.mean(axis=0)[i2550])),
        c_xgb_drop_lf,
        decision=f"LF={tree_lf_mode}",
        notes=f"drop vs global delta={c_xgb_drop_lf['mean_delta']*1e4:+.1f}e-4; keep_lf passed={c_xgb_keep_lf['passed']}",
    )
    print(
        f"  [Toggle i XGB   LotFrontage] drop={m_xgb_lfd['cv_clean_mean']:.5f} vs global={xgb_ref_scores.mean():.5f} "
        f"(drop-global={c_xgb_drop_lf['mean_delta']*1e4:+.1f}e-4, wins={c_xgb_drop_lf['wins']}/5) -> LF={tree_lf_mode}"
    )

    if lin_lf_mode == "drop":
        lin_ref_scores = m_lin_lfd["cv_clean_repeats"]
    if tree_lf_mode == "drop":
        xgb_ref_scores = m_xgb_lfd["cv_clean_repeats"]
        oof_lgb_lfd, _ = run_cv_repeats(
            _make_lgbm_fp(lgb_base_params), X_tree_lfd_tr, y_log1p, X_tree_lfd_te, folds_df, outlier_mask
        )
        lgb_ref_scores = evaluate_repeats(y_log1p, oof_lgb_lfd, train_ids)["cv_clean_repeats"]

    # --- Toggle (ii): Condition1/2 union multi-hot (NearArtery, NearRail, NearPositive) ---
    cond_cfg_lin = FeatureConfig(core_mode=lin_core_mode, lotfrontage_mode=lin_lf_mode, cond_multihot=True)
    X_lin_cm_tr, X_lin_cm_te, lin_cm_spec = build_linear_frames(train_raw, test_raw, cond_cfg_lin)
    oof_lin_cm, te_lin_cm = run_cv_repeats(
        _make_lasso_fp(lin_cm_spec), X_lin_cm_tr, y_log1p, X_lin_cm_te, folds_df, outlier_mask
    )
    m_lin_cm = evaluate_repeats(y_log1p, oof_lin_cm, train_ids)
    c_lin_cm = paired_comparison(lin_ref_scores, m_lin_cm["cv_clean_repeats"])
    lin_cond_mh = bool(c_lin_cm["passed"])
    _log_run(
        "Phase 2A",
        "ablate_2A_toggle_cond_multihot_lasso",
        "Lasso",
        f"core_{lin_core_mode}_lf_{lin_lf_mode}_cond_mh",
        m_lin_cm,
        float(np.expm1(te_lin_cm.mean(axis=0)[i2550])),
        c_lin_cm,
        decision="KEEP" if lin_cond_mh else "DROP",
        notes="Condition1/2 union multi-hot flags",
    )
    print(
        f"  [Toggle ii Lasso CondMultiHot] cv_clean={m_lin_cm['cv_clean_mean']:.5f} "
        f"(delta={c_lin_cm['mean_delta']*1e4:+.1f}e-4, wins={c_lin_cm['wins']}/5) -> "
        f"{'KEEP' if lin_cond_mh else 'DROP'}"
    )

    cond_cfg_tree = FeatureConfig(core_mode=tree_core_mode, lotfrontage_mode=tree_lf_mode, cond_multihot=True)
    X_tree_cm_tr, X_tree_cm_te, _ = build_tree_frames(train_raw, test_raw, cond_cfg_tree)
    oof_xgb_cm, te_xgb_cm = run_cv_repeats(
        _make_xgb_fp(xgb_base_params), X_tree_cm_tr, y_log1p, X_tree_cm_te, folds_df, outlier_mask
    )
    m_xgb_cm = evaluate_repeats(y_log1p, oof_xgb_cm, train_ids)
    c_xgb_cm = paired_comparison(xgb_ref_scores, m_xgb_cm["cv_clean_repeats"])
    tree_cond_mh = bool(c_xgb_cm["passed"])
    _log_run(
        "Phase 2A",
        "ablate_2A_toggle_cond_multihot_xgb",
        "XGBoost",
        f"core_{tree_core_mode}_lf_{tree_lf_mode}_cond_mh",
        m_xgb_cm,
        float(np.expm1(te_xgb_cm.mean(axis=0)[i2550])),
        c_xgb_cm,
        decision="KEEP" if tree_cond_mh else "DROP",
        notes="Condition1/2 union multi-hot flags",
    )
    print(
        f"  [Toggle ii XGB   CondMultiHot] cv_clean={m_xgb_cm['cv_clean_mean']:.5f} "
        f"(delta={c_xgb_cm['mean_delta']*1e4:+.1f}e-4, wins={c_xgb_cm['wins']}/5) -> "
        f"{'KEEP' if tree_cond_mh else 'DROP'}"
    )

    if tree_cond_mh:
        xgb_ref_scores = m_xgb_cm["cv_clean_repeats"]
        oof_lgb_cm, _ = run_cv_repeats(
            _make_lgbm_fp(lgb_base_params), X_tree_cm_tr, y_log1p, X_tree_cm_te, folds_df, outlier_mask
        )
        lgb_ref_scores = evaluate_repeats(y_log1p, oof_lgb_cm, train_ids)["cv_clean_repeats"]

    # --- Step 2B: Optional Tree-Only Block F ---
    tree_pre_f_cfg = FeatureConfig(
        core_mode=tree_core_mode,
        lotfrontage_mode=tree_lf_mode,
        cond_multihot=tree_cond_mh,
        tree_block_f=False,
    )
    X_tree_2b_tr, X_tree_2b_te, _ = build_tree_frames(train_raw, test_raw, tree_pre_f_cfg)

    oof_xgb_f, te_xgb_f = run_cv_repeats(
        _make_xgb_fp(xgb_base_params, use_block_f=True),
        X_tree_2b_tr,
        y_log1p,
        X_tree_2b_te,
        folds_df,
        outlier_mask,
    )
    m_xgb_f = evaluate_repeats(y_log1p, oof_xgb_f, train_ids)
    c_xgb_f = paired_comparison(xgb_ref_scores, m_xgb_f["cv_clean_repeats"])
    _log_run(
        "Phase 2B",
        "ablate_2B_tree_block_f_xgb",
        "XGBoost",
        "tree_locked_plus_block_f",
        m_xgb_f,
        float(np.expm1(te_xgb_f.mean(axis=0)[i2550])),
        c_xgb_f,
        decision="KEEP" if c_xgb_f["passed"] else "DROP",
        notes="Fold-fit Nbhd ratios + cross-fitted TargetEncoder(Neighborhood, MSSubClass)",
    )
    print(
        f"  [2B XGB  Block F] cv_clean={m_xgb_f['cv_clean_mean']:.5f} "
        f"(delta={c_xgb_f['mean_delta']*1e4:+.1f}e-4, wins={c_xgb_f['wins']}/5) -> "
        f"{'KEEP' if c_xgb_f['passed'] else 'DROP'}"
    )

    oof_lgb_f, te_lgb_f = run_cv_repeats(
        _make_lgbm_fp(lgb_base_params, use_block_f=True),
        X_tree_2b_tr,
        y_log1p,
        X_tree_2b_te,
        folds_df,
        outlier_mask,
    )
    m_lgb_f = evaluate_repeats(y_log1p, oof_lgb_f, train_ids)
    c_lgb_f = paired_comparison(lgb_ref_scores, m_lgb_f["cv_clean_repeats"])
    _log_run(
        "Phase 2B",
        "ablate_2B_tree_block_f_lgbm",
        "LightGBM",
        "tree_locked_plus_block_f",
        m_lgb_f,
        float(np.expm1(te_lgb_f.mean(axis=0)[i2550])),
        c_lgb_f,
        decision="KEEP" if c_lgb_f["passed"] else "DROP",
        notes="Fold-fit Nbhd ratios + cross-fitted TargetEncoder(Neighborhood, MSSubClass)",
    )
    print(
        f"  [2B LGBM Block F] cv_clean={m_lgb_f['cv_clean_mean']:.5f} "
        f"(delta={c_lgb_f['mean_delta']*1e4:+.1f}e-4, wins={c_lgb_f['wins']}/5) -> "
        f"{'KEEP' if c_lgb_f['passed'] else 'DROP'}"
    )

    linear_cfg = FeatureConfig(
        core_mode=lin_core_mode,
        lotfrontage_mode=lin_lf_mode,
        cond_multihot=lin_cond_mh,
        tree_block_f=False,
    )
    xgb_cfg = FeatureConfig(
        core_mode=tree_core_mode,
        lotfrontage_mode=tree_lf_mode,
        cond_multihot=tree_cond_mh,
        tree_block_f=bool(c_xgb_f["passed"]),
    )
    lgb_cfg = FeatureConfig(
        core_mode=tree_core_mode,
        lotfrontage_mode=tree_lf_mode,
        cond_multihot=tree_cond_mh,
        tree_block_f=bool(c_lgb_f["passed"]),
    )

    selected = {
        "linear_cfg": asdict(linear_cfg),
        "xgb_cfg": asdict(xgb_cfg),
        "lgb_cfg": asdict(lgb_cfg),
    }
    SELECTED_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SELECTED_FEATURES_PATH.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(f"[Phase 2 complete in {time.perf_counter()-t0:.1f}s] Locked configs saved to {SELECTED_FEATURES_PATH}")
    print(json.dumps(selected, indent=2))
    return selected


def _tune_5fold_seed42(
    fit_predict_fold_fn: Any,
    X_train: pd.DataFrame,
    y_log1p: np.ndarray,
    folds_df: pd.DataFrame,
    outlier_mask: np.ndarray,
    train_ids: np.ndarray,
) -> float:
    """Fast 5-fold tuning CV derived strictly from frozen tuning seed 42 (fold_s42 // 2)."""
    fold5 = folds_df[f"fold_s{TUNE_SEED}"].to_numpy(dtype=int) // 2
    oof = np.zeros(len(X_train), dtype=np.float64)
    for k in range(5):
        va_idx = np.where(fold5 == k)[0]
        tr_idx = drop_outliers_from_train_idx(np.where(fold5 != k)[0], outlier_mask, drop2=True)
        oof[va_idx] = fit_predict_fold_fn(X_train.iloc[tr_idx], y_log1p[tr_idx], X_train.iloc[va_idx], k)
    return score_oof(y_log1p, oof, train_ids)["cv_clean"]


def run_phase3(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    folds_df: pd.DataFrame,
    y_log1p: np.ndarray,
    train_ids: np.ndarray,
    outlier_mask: np.ndarray,
    i2550: int,
    resume: bool = False,
) -> None:
    """Phase 3: Diagnostic keep_all GBDT + streamlined diverse model core & light tuning."""
    t0 = time.perf_counter()
    print("\n================ PHASE 3: STREAMLINED MODEL CORE & TUNING ================", flush=True)

    selected = json.loads(SELECTED_FEATURES_PATH.read_text(encoding="utf-8"))
    lin_cfg = FeatureConfig(**selected["linear_cfg"])
    xgb_cfg = FeatureConfig(**selected["xgb_cfg"])
    lgb_cfg = FeatureConfig(**selected["lgb_cfg"])

    X_lin_tr, X_lin_te, col_spec = build_linear_frames(train_raw, test_raw, lin_cfg)
    X_xgb_tr, X_xgb_te, _ = build_tree_frames(train_raw, test_raw, xgb_cfg)
    X_lgb_tr, X_lgb_te, _ = build_tree_frames(train_raw, test_raw, lgb_cfg)

    from house_prices import PREDS_DIR

    # 1. Linear: LassoCV (path search strictly inside each training fold)
    if resume and (PREDS_DIR / "linear_lasso.npz").exists():
        d_las = load_preds("linear_lasso")
        m_lasso = evaluate_repeats(y_log1p, d_las["oof_repeats"], train_ids)
        print(f"[linear_lasso] loaded existing cv_clean={m_lasso['cv_clean_mean']:.5f}", flush=True)
    else:
        t1 = time.perf_counter()
        lasso_alphas = np.logspace(-3.8, -2.0, 35)

        def lassocv_fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
            pipe = Pipeline(
                [
                    ("prep", make_linear_preprocessor(col_spec)),
                    ("model", LassoCV(alphas=lasso_alphas, cv=5, max_iter=15000, n_jobs=-1, random_state=seed)),
                ]
            )
            pipe.fit(Xtr, ytr)
            return pipe.predict(Xva), pipe.predict(Xte)

        oof_lasso, te_lasso = run_cv_repeats(lassocv_fp, X_lin_tr, y_log1p, X_lin_te, folds_df, outlier_mask)
        m_lasso = evaluate_repeats(y_log1p, oof_lasso, train_ids)
        p2550_lasso = float(np.expm1(te_lasso.mean(axis=0)[i2550]))
        save_preds("linear_lasso", oof_lasso, te_lasso, CONFIRM_SEEDS, {"model": "LassoCV", "cfg": asdict(lin_cfg)})
        _log_run(
            "Phase 3",
            "linear_lasso",
            "LassoCV",
            "locked_linear",
            m_lasso,
            p2550_lasso,
            decision="candidate",
            notes=f"5-fold inner alpha path, drop2, {time.perf_counter()-t1:.1f}s",
        )
        print(
            f"[linear_lasso] cv_clean={m_lasso['cv_clean_mean']:.5f} +/- {m_lasso['cv_clean_std']:.5f} | "
            f"cv_full={m_lasso['cv_full_mean']:.5f} | Id2550=${p2550_lasso:,.0f} ({time.perf_counter()-t1:.1f}s)",
            flush=True,
        )

    # 2. Linear: ElasticNetCV (parallelized over sensible alpha/l1_ratio path)
    if resume and (PREDS_DIR / "linear_enet.npz").exists():
        d_en = load_preds("linear_enet")
        m_enet = evaluate_repeats(y_log1p, d_en["oof_repeats"], train_ids)
        print(f"[linear_enet]  loaded existing cv_clean={m_enet['cv_clean_mean']:.5f}", flush=True)
    else:
        t2 = time.perf_counter()
        enet_alphas = np.logspace(-3.7, -2.0, 25)
        enet_l1 = [0.2, 0.5, 0.8, 0.95, 1.0]

        def enetcv_fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
            pipe = Pipeline(
                [
                    ("prep", make_linear_preprocessor(col_spec)),
                    (
                        "model",
                        ElasticNetCV(
                            l1_ratio=enet_l1,
                            alphas=enet_alphas,
                            cv=5,
                            max_iter=12000,
                            n_jobs=-1,
                            random_state=seed,
                        ),
                    ),
                ]
            )
            pipe.fit(Xtr, ytr)
            return pipe.predict(Xva), pipe.predict(Xte)

        oof_enet, te_enet = run_cv_repeats(enetcv_fp, X_lin_tr, y_log1p, X_lin_te, folds_df, outlier_mask)
        m_enet = evaluate_repeats(y_log1p, oof_enet, train_ids)
        p2550_enet = float(np.expm1(te_enet.mean(axis=0)[i2550]))
        save_preds("linear_enet", oof_enet, te_enet, CONFIRM_SEEDS, {"model": "ElasticNetCV", "cfg": asdict(lin_cfg)})
        _log_run(
            "Phase 3",
            "linear_enet",
            "ElasticNetCV",
            "locked_linear",
            m_enet,
            p2550_enet,
            decision="candidate",
            notes=f"5-fold inner (l1_ratio, alpha) path, drop2, {time.perf_counter()-t2:.1f}s",
        )
        print(
            f"[linear_enet]  cv_clean={m_enet['cv_clean_mean']:.5f} +/- {m_enet['cv_clean_std']:.5f} | "
            f"cv_full={m_enet['cv_full_mean']:.5f} | Id2550=${p2550_enet:,.0f} ({time.perf_counter()-t2:.1f}s)",
            flush=True,
        )

    # 3. Kernel: SVR(kernel="rbf") compact 3x3x2 grid on tuning seed 42 (10-fold, drop2)
    t3 = time.perf_counter()
    splits_s42 = iter_folds(folds_df, TUNE_SEED)
    # Precompute fold-fit transformed matrices for seed 42 once to make 18-point grid blazing fast
    s42_mats = []
    for tr_idx, va_idx in splits_s42:
        tr_fit = drop_outliers_from_train_idx(tr_idx, outlier_mask, drop2=True)
        prep = make_linear_preprocessor(col_spec)
        Xtr_m = prep.fit_transform(X_lin_tr.iloc[tr_fit])
        Xva_m = prep.transform(X_lin_tr.iloc[va_idx])
        s42_mats.append((Xtr_m, y_log1p[tr_fit], Xva_m, va_idx))

    best_svr_score = float("inf")
    best_svr_params: dict[str, Any] = {}
    for C in [3.0, 10.0, 30.0]:
        for gamma in [1e-4, 3e-4, 1e-3]:
            for eps in [0.005, 0.015]:
                oof42 = np.zeros(len(X_lin_tr), dtype=np.float64)
                for Xtr_m, ytr_m, Xva_m, va_idx in s42_mats:
                    m = SVR(kernel="rbf", C=C, gamma=gamma, epsilon=eps)
                    m.fit(Xtr_m, ytr_m)
                    oof42[va_idx] = m.predict(Xva_m)
                sc42 = score_oof(y_log1p, oof42, train_ids)["cv_clean"]
                if sc42 < best_svr_score:
                    best_svr_score = sc42
                    best_svr_params = {"C": C, "gamma": gamma, "epsilon": eps}

    print(
        f"  [SVR seed-42 3x3x2 grid] best={best_svr_params} -> seed42 cv_clean={best_svr_score:.5f} "
        f"({time.perf_counter()-t3:.1f}s)"
    )

    t3b = time.perf_counter()

    def svr_fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
        pipe = Pipeline(
            [
                ("prep", make_linear_preprocessor(col_spec)),
                ("model", SVR(kernel="rbf", **best_svr_params)),
            ]
        )
        pipe.fit(Xtr, ytr)
        return pipe.predict(Xva), pipe.predict(Xte)

    oof_svr, te_svr = run_cv_repeats(svr_fp, X_lin_tr, y_log1p, X_lin_te, folds_df, outlier_mask)
    m_svr = evaluate_repeats(y_log1p, oof_svr, train_ids)
    p2550_svr = float(np.expm1(te_svr.mean(axis=0)[i2550]))
    save_preds(
        "svr_rbf",
        oof_svr,
        te_svr,
        CONFIRM_SEEDS,
        {"model": "SVR", "params": best_svr_params, "seed42_cv_clean": best_svr_score, "cfg": asdict(lin_cfg)},
    )
    _log_run(
        "Phase 3",
        "svr_rbf",
        "SVR",
        "locked_linear",
        m_svr,
        p2550_svr,
        decision="candidate",
        notes=f"grid-tuned seed42: {best_svr_params}, {time.perf_counter()-t3b:.1f}s",
    )
    print(
        f"[svr_rbf]      cv_clean={m_svr['cv_clean_mean']:.5f} +/- {m_svr['cv_clean_std']:.5f} | "
        f"cv_full={m_svr['cv_full_mean']:.5f} | Id2550=${p2550_svr:,.0f} ({time.perf_counter()-t3b:.1f}s)"
    )

    # 4. Primary GBDT A: XGBoost (25-trial Optuna on 5-fold seed 42 -> confirm seeds 100..104)
    t4 = time.perf_counter()

    def xgb_obj(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 4),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.04, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 800, 3200, step=200),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.25, 0.75),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            "subsample": 0.75,
            "min_child_weight": 2,
            "reg_alpha": 0.05,
        }

        def fold_fn(Xtr, ytr, Xva, k: int):
            if xgb_cfg.tree_block_f:
                bf = TreeBlockFTransformer(random_state=4200 + k)
                Xtr_f = bf.fit_transform(Xtr, ytr)
                Xva_f = bf.transform(Xva)
            else:
                Xtr_f, Xva_f = Xtr, Xva
            m = xgb.XGBRegressor(
                enable_categorical=True, tree_method="hist", random_state=4200 + k, n_jobs=-1, **params
            )
            m.fit(Xtr_f, ytr)
            return m.predict(Xva_f)

        return _tune_5fold_seed42(fold_fn, X_xgb_tr, y_log1p, folds_df, outlier_mask, train_ids)

    xgb_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    xgb_study.enqueue_trial(
        {
            "max_depth": 3,
            "learning_rate": 0.015,
            "n_estimators": 2400,
            "colsample_bytree": 0.40,
            "reg_lambda": 1.5,
        }
    )
    xgb_study.optimize(xgb_obj, n_trials=25)
    best_xgb_params = {
        **xgb_study.best_params,
        "subsample": 0.75,
        "min_child_weight": 2,
        "reg_alpha": 0.05,
    }
    print(
        f"  [XGB Optuna 25t seed42] best={xgb_study.best_params} -> 5f seed42={xgb_study.best_value:.5f} "
        f"({time.perf_counter()-t4:.1f}s)"
    )

    t4b = time.perf_counter()
    oof_xgb, te_xgb = run_cv_repeats(
        _make_xgb_fp(best_xgb_params, use_block_f=xgb_cfg.tree_block_f),
        X_xgb_tr,
        y_log1p,
        X_xgb_te,
        folds_df,
        outlier_mask,
    )
    m_xgb = evaluate_repeats(y_log1p, oof_xgb, train_ids)
    p2550_xgb = float(np.expm1(te_xgb.mean(axis=0)[i2550]))
    save_preds(
        "xgb_tuned",
        oof_xgb,
        te_xgb,
        CONFIRM_SEEDS,
        {"model": "XGBRegressor", "params": best_xgb_params, "seed42_5f": xgb_study.best_value, "cfg": asdict(xgb_cfg)},
    )
    _log_run(
        "Phase 3",
        "xgb_tuned",
        "XGBoost",
        "locked_xgb",
        m_xgb,
        p2550_xgb,
        decision="candidate",
        notes=f"25t Optuna seed42: {xgb_study.best_params}, {time.perf_counter()-t4b:.1f}s",
    )
    print(
        f"[xgb_tuned]    cv_clean={m_xgb['cv_clean_mean']:.5f} +/- {m_xgb['cv_clean_std']:.5f} | "
        f"cv_full={m_xgb['cv_full_mean']:.5f} | Id2550=${p2550_xgb:,.0f} ({time.perf_counter()-t4b:.1f}s)"
    )

    # Diagnostic keep_all XGBoost (for Id 2550 diagnostic reference ONLY)
    t4c = time.perf_counter()
    oof_xgb_ka, te_xgb_ka = run_cv_repeats(
        _make_xgb_fp(best_xgb_params, use_block_f=xgb_cfg.tree_block_f),
        X_xgb_tr,
        y_log1p,
        X_xgb_te,
        folds_df,
        outlier_mask,
        drop2=False,
    )
    m_xgb_ka = evaluate_repeats(y_log1p, oof_xgb_ka, train_ids)
    p2550_xgb_ka = float(np.expm1(te_xgb_ka.mean(axis=0)[i2550]))
    save_preds(
        "diag_xgb_keep_all",
        oof_xgb_ka,
        te_xgb_ka,
        CONFIRM_SEEDS,
        {"model": "XGBRegressor_keep_all", "params": best_xgb_params},
    )
    _log_run(
        "Phase 3",
        "diag_xgb_keep_all",
        "XGBoost",
        "locked_xgb",
        m_xgb_ka,
        p2550_xgb_ka,
        decision="diagnostic_only",
        notes=f"keep_all diagnostic reference for Id 2550, {time.perf_counter()-t4c:.1f}s",
    )
    print(
        f"[diag_xgb_ka]  cv_clean={m_xgb_ka['cv_clean_mean']:.5f} | cv_full={m_xgb_ka['cv_full_mean']:.5f} | "
        f"err1299={m_xgb_ka['err1299_mean']:+.3f} | err524={m_xgb_ka['err524_mean']:+.3f} | "
        f"Id2550=${p2550_xgb_ka:,.0f} ({time.perf_counter()-t4c:.1f}s)"
    )

    # 5. Primary GBDT B: LightGBM (25-trial Optuna on 5-fold seed 42 -> confirm seeds 100..104)
    t5 = time.perf_counter()

    def lgb_obj(trial: optuna.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 6, 15),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.04, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 800, 3200, step=200),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.25, 0.75),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            "min_child_samples": 12,
            "subsample": 0.75,
            "subsample_freq": 1,
            "reg_alpha": 0.05,
        }

        def fold_fn(Xtr, ytr, Xva, k: int):
            if lgb_cfg.tree_block_f:
                bf = TreeBlockFTransformer(random_state=4200 + k)
                Xtr_f = bf.fit_transform(Xtr, ytr)
                Xva_f = bf.transform(Xva)
            else:
                Xtr_f, Xva_f = Xtr, Xva
            m = lgb.LGBMRegressor(random_state=4200 + k, n_jobs=-1, verbose=-1, **params)
            m.fit(Xtr_f, ytr)
            return m.predict(Xva_f)

        return _tune_5fold_seed42(fold_fn, X_lgb_tr, y_log1p, folds_df, outlier_mask, train_ids)

    lgb_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    lgb_study.enqueue_trial(
        {
            "num_leaves": 8,
            "learning_rate": 0.015,
            "n_estimators": 2400,
            "colsample_bytree": 0.35,
            "reg_lambda": 1.5,
        }
    )
    lgb_study.optimize(lgb_obj, n_trials=25)
    best_lgb_params = {
        **lgb_study.best_params,
        "min_child_samples": 12,
        "subsample": 0.75,
        "subsample_freq": 1,
        "reg_alpha": 0.05,
    }
    print(
        f"  [LGBM Optuna 25t seed42] best={lgb_study.best_params} -> 5f seed42={lgb_study.best_value:.5f} "
        f"({time.perf_counter()-t5:.1f}s)"
    )

    t5b = time.perf_counter()
    oof_lgb, te_lgb = run_cv_repeats(
        _make_lgbm_fp(best_lgb_params, use_block_f=lgb_cfg.tree_block_f),
        X_lgb_tr,
        y_log1p,
        X_lgb_te,
        folds_df,
        outlier_mask,
    )
    m_lgb = evaluate_repeats(y_log1p, oof_lgb, train_ids)
    p2550_lgb = float(np.expm1(te_lgb.mean(axis=0)[i2550]))
    save_preds(
        "lgbm_tuned",
        oof_lgb,
        te_lgb,
        CONFIRM_SEEDS,
        {"model": "LGBMRegressor", "params": best_lgb_params, "seed42_5f": lgb_study.best_value, "cfg": asdict(lgb_cfg)},
    )
    _log_run(
        "Phase 3",
        "lgbm_tuned",
        "LightGBM",
        "locked_lgbm",
        m_lgb,
        p2550_lgb,
        decision="candidate",
        notes=f"25t Optuna seed42: {lgb_study.best_params}, {time.perf_counter()-t5b:.1f}s",
    )
    print(
        f"[lgbm_tuned]   cv_clean={m_lgb['cv_clean_mean']:.5f} +/- {m_lgb['cv_clean_std']:.5f} | "
        f"cv_full={m_lgb['cv_full_mean']:.5f} | Id2550=${p2550_lgb:,.0f} ({time.perf_counter()-t5b:.1f}s)"
    )

    # Diagnostic keep_all LightGBM (for Id 2550 diagnostic reference ONLY)
    t5c = time.perf_counter()
    oof_lgb_ka, te_lgb_ka = run_cv_repeats(
        _make_lgbm_fp(best_lgb_params, use_block_f=lgb_cfg.tree_block_f),
        X_lgb_tr,
        y_log1p,
        X_lgb_te,
        folds_df,
        outlier_mask,
        drop2=False,
    )
    m_lgb_ka = evaluate_repeats(y_log1p, oof_lgb_ka, train_ids)
    p2550_lgb_ka = float(np.expm1(te_lgb_ka.mean(axis=0)[i2550]))
    save_preds(
        "diag_lgbm_keep_all",
        oof_lgb_ka,
        te_lgb_ka,
        CONFIRM_SEEDS,
        {"model": "LGBMRegressor_keep_all", "params": best_lgb_params},
    )
    _log_run(
        "Phase 3",
        "diag_lgbm_keep_all",
        "LightGBM",
        "locked_lgbm",
        m_lgb_ka,
        p2550_lgb_ka,
        decision="diagnostic_only",
        notes=f"keep_all diagnostic reference for Id 2550, {time.perf_counter()-t5c:.1f}s",
    )
    print(
        f"[diag_lgb_ka]  cv_clean={m_lgb_ka['cv_clean_mean']:.5f} | cv_full={m_lgb_ka['cv_full_mean']:.5f} | "
        f"err1299={m_lgb_ka['err1299_mean']:+.3f} | err524={m_lgb_ka['err524_mean']:+.3f} | "
        f"Id2550=${p2550_lgb_ka:,.0f} ({time.perf_counter()-t5c:.1f}s)"
    )

    # 6. Optional Time-Boxed CatBoost (one_hot_max_size=10, max_ctr_complexity=1; strict <= 120s per 10-fold run)
    try:
        from catboost import CatBoostRegressor

        cb_cfg = xgb_cfg if m_xgb["cv_clean_mean"] <= m_lgb["cv_clean_mean"] else lgb_cfg
        X_cb_tr, X_cb_te, cb_cats = build_tree_frames(train_raw, test_raw, cb_cfg)
        for c in cb_cats:
            X_cb_tr[c] = X_cb_tr[c].astype(str)
            X_cb_te[c] = X_cb_te[c].astype(str)

        cb_params = dict(
            iterations=2000,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=3.0,
            one_hot_max_size=10,
            max_ctr_complexity=1,
            verbose=0,
            thread_count=-1,
        )

        def cb_fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
            if cb_cfg.tree_block_f:
                bf = TreeBlockFTransformer(random_state=seed * 100 + fold_idx)
                Xtr_f = bf.fit_transform(Xtr, ytr)
                Xva_f = bf.transform(Xva)
                Xte_f = bf.transform(Xte)
            else:
                Xtr_f, Xva_f, Xte_f = Xtr, Xva, Xte
            m = CatBoostRegressor(random_seed=seed * 100 + fold_idx, **cb_params)
            m.fit(Xtr_f, ytr, cat_features=cb_cats)
            return m.predict(Xva_f), m.predict(Xte_f)

        t6 = time.perf_counter()
        oof_cb42, _ = run_cv_repeats(cb_fp, X_cb_tr, y_log1p, X_cb_te, folds_df, outlier_mask, seeds=(TUNE_SEED,))
        dt_cb42 = time.perf_counter() - t6
        sc_cb42 = score_oof(y_log1p, oof_cb42[0], train_ids)["cv_clean"]
        print(f"  [CatBoost probe 10f seed42] cv_clean={sc_cb42:.5f} in {dt_cb42:.1f}s (time box <=120s)")

        if dt_cb42 <= 120.0:
            t6b = time.perf_counter()
            oof_cb, te_cb = run_cv_repeats(cb_fp, X_cb_tr, y_log1p, X_cb_te, folds_df, outlier_mask)
            m_cb = evaluate_repeats(y_log1p, oof_cb, train_ids)
            p2550_cb = float(np.expm1(te_cb.mean(axis=0)[i2550]))
            save_preds(
                "catboost_fast",
                oof_cb,
                te_cb,
                CONFIRM_SEEDS,
                {"model": "CatBoostRegressor", "params": cb_params, "cfg": asdict(cb_cfg)},
            )
            _log_run(
                "Phase 3",
                "catboost_fast",
                "CatBoost",
                "locked_tree",
                m_cb,
                p2550_cb,
                decision="candidate",
                notes=f"one_hot_max_size=10, max_ctr_complexity=1, {time.perf_counter()-t6b:.1f}s",
            )
            print(
                f"[catboost_fast] cv_clean={m_cb['cv_clean_mean']:.5f} +/- {m_cb['cv_clean_std']:.5f} | "
                f"cv_full={m_cb['cv_full_mean']:.5f} | Id2550=${p2550_cb:,.0f} ({time.perf_counter()-t6b:.1f}s)"
            )
        else:
            print(f"  [CatBoost skipped] 10-fold probe took {dt_cb42:.1f}s > 120s time box.")
    except ImportError:
        print("  [CatBoost not installed; skipping optional candidate]")

    print(f"[Phase 3 complete in {time.perf_counter()-t0:.1f}s]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 ablations and/or Phase 3 model core.")
    parser.add_argument("--phase", choices=["2", "3", "all"], default="all")
    parser.add_argument("--resume", action="store_true", help="Skip Phase 3 models already saved in reports/preds/")
    args = parser.parse_args()

    train_raw, test_raw, _ = load_raw_data()
    folds_df = build_or_load_folds(train_raw, folds_path=FOLDS_PATH, overwrite=False)
    y_log1p = np.log1p(train_raw["SalePrice"].to_numpy(dtype=np.float64))
    train_ids = train_raw["Id"].to_numpy(dtype=int)
    test_ids = test_raw["Id"].to_numpy(dtype=int)
    outlier_mask = get_outlier_mask(train_raw)
    i2550 = int(np.where(test_ids == ID_2550)[0][0])

    if args.phase in ("2", "all"):
        run_phase2(train_raw, test_raw, folds_df, y_log1p, train_ids, outlier_mask, i2550)
    if args.phase in ("3", "all"):
        run_phase3(train_raw, test_raw, folds_df, y_log1p, train_ids, outlier_mask, i2550, resume=args.resume)


if __name__ == "__main__":
    main()
