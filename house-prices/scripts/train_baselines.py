"""Phase 0 verification + Phase 1 clean trap-fixed baselines and verified baseline submission."""

from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline

from house_prices import FOLDS_PATH, SUBMISSIONS_DIR
from house_prices.cv import (
    CONFIRM_SEEDS,
    ID_2550,
    build_or_load_folds,
    evaluate_repeats,
    get_outlier_mask,
    get_twin_mask,
    run_cv_repeats,
)
from house_prices.features import (
    FeatureConfig,
    build_linear_frames,
    build_tree_frames,
    make_linear_preprocessor,
)
from house_prices.io import (
    append_experiment_log,
    load_raw_data,
    save_preds,
    write_and_verify_submission,
)

warnings.filterwarnings("ignore", category=UserWarning)


def main() -> None:
    t0 = time.perf_counter()
    train_raw, test_raw, _ = load_raw_data()
    y_log1p = np.log1p(train_raw["SalePrice"].to_numpy(dtype=np.float64))
    train_ids = train_raw["Id"].to_numpy(dtype=int)
    test_ids = test_raw["Id"].to_numpy(dtype=int)
    i2550 = int(np.where(test_ids == ID_2550)[0][0])

    # Phase 0: Frozen CV splits & twin/outlier assertions
    folds_df = build_or_load_folds(train_raw, folds_path=FOLDS_PATH, overwrite=False)
    outlier_mask = get_outlier_mask(train_raw)
    tr_twin_ids = sorted(train_raw.loc[get_twin_mask(train_raw), "Id"].tolist())
    te_twin_ids = sorted(test_raw.loc[get_twin_mask(test_raw), "Id"].tolist())
    assert tr_twin_ids == [524, 1299], f"Unexpected train twin IDs: {tr_twin_ids}"
    assert te_twin_ids == [2550], f"Unexpected test twin IDs: {te_twin_ids}"
    print(f"[Phase 0 OK] Frozen folds ready at {FOLDS_PATH} ({len(folds_df)} rows, cols={list(folds_df.columns)})")
    print(f"[Phase 0 OK] Twin mask exact match: train={tr_twin_ids}, test={te_twin_ids}")

    # Phase 1: Clean trap-fixed base (no engineered totals/ratios/scores yet)
    base_cfg = FeatureConfig(core_mode="none", lotfrontage_mode="global", cond_multihot=False)
    X_lin_tr, X_lin_te, col_spec = build_linear_frames(train_raw, test_raw, base_cfg)
    X_tree_tr, X_tree_te, tree_cats = build_tree_frames(train_raw, test_raw, base_cfg)
    print(
        f"[Phase 1 Data] Linear base: cont={len(col_spec['cont_cols'])}, bin={len(col_spec['binary_cols'])}, "
        f"cat={len(col_spec['cat_cols'])}, logged={len(col_spec['logged_cols'])} | "
        f"Tree base: shape={X_tree_tr.shape}, cats={len(tree_cats)}"
    )

    # 1. Baseline Lasso (drop2)
    def lasso_fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
        pipe = Pipeline(
            [
                ("prep", make_linear_preprocessor(col_spec)),
                ("model", Lasso(alpha=0.0005, max_iter=30000)),
            ]
        )
        pipe.fit(Xtr, ytr)
        return pipe.predict(Xva), pipe.predict(Xte)

    t1 = time.perf_counter()
    oof_lasso, te_lasso = run_cv_repeats(
        lasso_fp, X_lin_tr, y_log1p, X_lin_te, folds_df, outlier_mask, seeds=CONFIRM_SEEDS, drop2=True
    )
    m_lasso = evaluate_repeats(y_log1p, oof_lasso, train_ids)
    pred2550_lasso = float(np.expm1(te_lasso.mean(axis=0)[i2550]))
    save_preds("baseline_lasso", oof_lasso, te_lasso, CONFIRM_SEEDS, {"phase": "1", "feature_set": "base"})
    append_experiment_log(
        {
            "phase": "Phase 1",
            "run_name": "baseline_lasso",
            "model_family": "Lasso",
            "feature_set": "base_trap_fixed",
            "seed_group": "confirm_100_104",
            "cv_clean_mean": f"{m_lasso['cv_clean_mean']:.6f}",
            "cv_clean_std": f"{m_lasso['cv_clean_std']:.6f}",
            "cv_clean_repeats": ",".join(f"{x:.6f}" for x in m_lasso["cv_clean_repeats"]),
            "cv_full_mean": f"{m_lasso['cv_full_mean']:.6f}",
            "err1299_mean": f"{m_lasso['err1299_mean']:.4f}",
            "err524_mean": f"{m_lasso['err524_mean']:.4f}",
            "pred2550_usd": f"{pred2550_lasso:.0f}",
            "decision": "baseline_ref",
            "notes": f"alpha=0.0005, drop2, {time.perf_counter()-t1:.1f}s",
        }
    )
    print(
        f"[baseline_lasso] cv_clean={m_lasso['cv_clean_mean']:.5f} +/- {m_lasso['cv_clean_std']:.5f} | "
        f"cv_full={m_lasso['cv_full_mean']:.5f} | err1299={m_lasso['err1299_mean']:+.3f} | "
        f"err524={m_lasso['err524_mean']:+.3f} | Id2550=${pred2550_lasso:,.0f} ({time.perf_counter()-t1:.1f}s)"
    )

    # 2. Baseline XGBoost (drop2)
    def xgb_fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
        model = xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            enable_categorical=True,
            tree_method="hist",
            random_state=seed * 100 + fold_idx,
            n_jobs=-1,
        )
        model.fit(Xtr, ytr)
        return model.predict(Xva), model.predict(Xte)

    t2 = time.perf_counter()
    oof_xgb, te_xgb = run_cv_repeats(
        xgb_fp, X_tree_tr, y_log1p, X_tree_te, folds_df, outlier_mask, seeds=CONFIRM_SEEDS, drop2=True
    )
    m_xgb = evaluate_repeats(y_log1p, oof_xgb, train_ids)
    pred2550_xgb = float(np.expm1(te_xgb.mean(axis=0)[i2550]))
    save_preds("baseline_xgb", oof_xgb, te_xgb, CONFIRM_SEEDS, {"phase": "1", "feature_set": "base"})
    append_experiment_log(
        {
            "phase": "Phase 1",
            "run_name": "baseline_xgb",
            "model_family": "XGBoost",
            "feature_set": "base_trap_fixed",
            "seed_group": "confirm_100_104",
            "cv_clean_mean": f"{m_xgb['cv_clean_mean']:.6f}",
            "cv_clean_std": f"{m_xgb['cv_clean_std']:.6f}",
            "cv_clean_repeats": ",".join(f"{x:.6f}" for x in m_xgb["cv_clean_repeats"]),
            "cv_full_mean": f"{m_xgb['cv_full_mean']:.6f}",
            "err1299_mean": f"{m_xgb['err1299_mean']:.4f}",
            "err524_mean": f"{m_xgb['err524_mean']:.4f}",
            "pred2550_usd": f"{pred2550_xgb:.0f}",
            "decision": "baseline_ref",
            "notes": f"shallow depth=3, drop2, {time.perf_counter()-t2:.1f}s",
        }
    )
    print(
        f"[baseline_xgb]   cv_clean={m_xgb['cv_clean_mean']:.5f} +/- {m_xgb['cv_clean_std']:.5f} | "
        f"cv_full={m_xgb['cv_full_mean']:.5f} | err1299={m_xgb['err1299_mean']:+.3f} | "
        f"err524={m_xgb['err524_mean']:+.3f} | Id2550=${pred2550_xgb:,.0f} ({time.perf_counter()-t2:.1f}s)"
    )

    # 3. Baseline LightGBM (drop2)
    def lgbm_fp(Xtr, ytr, Xva, Xte, seed: int, fold_idx: int):
        model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=10,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            random_state=seed * 100 + fold_idx,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(Xtr, ytr)
        return model.predict(Xva), model.predict(Xte)

    t3 = time.perf_counter()
    oof_lgb, te_lgb = run_cv_repeats(
        lgbm_fp, X_tree_tr, y_log1p, X_tree_te, folds_df, outlier_mask, seeds=CONFIRM_SEEDS, drop2=True
    )
    m_lgb = evaluate_repeats(y_log1p, oof_lgb, train_ids)
    pred2550_lgb = float(np.expm1(te_lgb.mean(axis=0)[i2550]))
    save_preds("baseline_lgbm", oof_lgb, te_lgb, CONFIRM_SEEDS, {"phase": "1", "feature_set": "base"})
    append_experiment_log(
        {
            "phase": "Phase 1",
            "run_name": "baseline_lgbm",
            "model_family": "LightGBM",
            "feature_set": "base_trap_fixed",
            "seed_group": "confirm_100_104",
            "cv_clean_mean": f"{m_lgb['cv_clean_mean']:.6f}",
            "cv_clean_std": f"{m_lgb['cv_clean_std']:.6f}",
            "cv_clean_repeats": ",".join(f"{x:.6f}" for x in m_lgb["cv_clean_repeats"]),
            "cv_full_mean": f"{m_lgb['cv_full_mean']:.6f}",
            "err1299_mean": f"{m_lgb['err1299_mean']:.4f}",
            "err524_mean": f"{m_lgb['err524_mean']:.4f}",
            "pred2550_usd": f"{pred2550_lgb:.0f}",
            "decision": "baseline_ref",
            "notes": f"leaves=10, drop2, {time.perf_counter()-t3:.1f}s",
        }
    )
    print(
        f"[baseline_lgbm]  cv_clean={m_lgb['cv_clean_mean']:.5f} +/- {m_lgb['cv_clean_std']:.5f} | "
        f"cv_full={m_lgb['cv_full_mean']:.5f} | err1299={m_lgb['err1299_mean']:+.3f} | "
        f"err524={m_lgb['err524_mean']:+.3f} | Id2550=${pred2550_lgb:,.0f} ({time.perf_counter()-t3:.1f}s)"
    )

    # Write & verify Phase 1 baseline submission
    sub_diag = write_and_verify_submission(
        test_ids=test_ids,
        log1p_preds=te_lasso.mean(axis=0),
        out_path=SUBMISSIONS_DIR / "baseline_lasso.csv",
        train_log1p_y=y_log1p,
    )
    print(
        f"[Submission OK] {sub_diag['path']} | log1p mean={sub_diag['log1p_mean']:.4f} "
        f"(train={sub_diag['train_log1p_mean']:.4f}), std={sub_diag['log1p_std']:.4f} "
        f"(train={sub_diag['train_log1p_std']:.4f}), p01={sub_diag['log1p_p01']:.3f}, "
        f"med={sub_diag['log1p_median']:.3f}, p99={sub_diag['log1p_p99']:.3f}"
    )
    print(f"[Top 5 test preds] {[(i, round(p)) for i, p in sub_diag['top5']]}")
    print(f"[Phase 0+1 complete in {time.perf_counter()-t0:.1f}s]")


if __name__ == "__main__":
    main()
