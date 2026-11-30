# Pre-Submission Independent Evaluator Prompt

You are an independent, adversarial reviewer auditing a completed Kaggle **House Prices: Advanced Regression Techniques** pipeline before final submission.

Project directory: `C:\Users\o_iseri\Desktop\kaggle\house-prices`

Write your full review to:
`C:\Users\o_iseri\Desktop\kaggle\house-prices\PRE_SUBMISSION_REVIEW.md`

Every finding, concern, or sign-off must be backed by direct code inspection or programmatic verification against the raw CSVs, saved predictions, and submission files. Do not accept claimed numbers at face value; re-verify them.

---

## Files to Inspect

- Plan & prior audit:
  - `IMPLEMENTATION_PLAN.md`
  - `IMP_REVIEW.md`
- Pipeline source code:
  - `src/house_prices/io.py`
  - `src/house_prices/cv.py`
  - `src/house_prices/features.py`
  - `scripts/train_baselines.py`
  - `scripts/run_experiments.py`
  - `scripts/build_ensemble.py`
- Logged results & saved artifacts:
  - `reports/folds.csv`
  - `reports/selected_features.json`
  - `reports/experiment_log.csv`
  - `reports/id2550_decision.md`
  - `reports/preds/*.npz`
- Final candidate submissions:
  - `submissions/final_blend_twin.csv`
  - `submissions/final_blend_midpoint.csv`
- Raw competition data:
  - `data/raw/train.csv`
  - `data/raw/test.csv`
  - `data/raw/sample_submission.csv`

---

## Required Audit Checks

1. **Leakage, CV Hygiene & Selection Bias**
   - Verify every preprocessing step, imputation, encoding, scaling, and model fit runs strictly inside each training fold with zero leakage across folds and zero test-set leakage.
   - Confirm `drop2` (excluding train `Id 1299` and `Id 524`) is applied inside training folds only and never distorts evaluation splits.
   - Audit hyperparameter tuning (`LassoCV`/`ElasticNetCV`, SVR grid, Optuna for XGB/LGBM) and feature selection (`reports/selected_features.json`) for selection bias—specifically check whether tuning and final reporting share the same confirmation seeds (`confirm_100_104`) and estimate whether reported `cv_clean = 0.10501` is meaningfully optimistic.

2. **Fidelity to `IMP_REVIEW.md` and `IMPLEMENTATION_PLAN.md`**
   - Check that each adopted fix from `IMP_REVIEW.md` is actually implemented without subtle bugs:
     - `YearRemodAdd` 1950 floor handling
     - Non-monotonic ordinals switched to one-hot
     - Top-grade (`GLQ`) finished basement area feature
     - Replacement of Yeo-Johnson + RobustScaler
     - `GarageYrBlt` missing-value and typo (`2207` in test) handling
     - `LotFrontage` drop and `core_mode` split (`full` for linear/SVR vs `totals_only` for GBDTs)
   - Flag any discrepancy between what the plan/logs claim and what `features.py` actually computes.

3. **Mathematical & Artifact Consistency**
   - Programmatically verify `reports/preds/*.npz` shapes, `log1p`/`expm1` transforms, and recompute `cv_clean` and `cv_full` directly from saved OOF arrays to confirm `reports/experiment_log.csv`.
   - Verify `final_blend_drop2.npz` equals the exact equal-weight log-space average of `linear_enet`, `svr_rbf`, and `xgb_tuned`.
   - Verify `submissions/final_blend_twin.csv` and `submissions/final_blend_midpoint.csv` match `sample_submission.csv` IDs in order, contain zero NaN/inf/non-positive values, match `final_blend_drop2.npz` on all 1,458 non-2550 rows to floating-point precision, and differ **only** on `Id 2550`.

4. **Test-Set Edge Cases & Extrapolation Risk**
   - Compare test prediction distributions (mean, std, quantiles, min/max) against `train.csv` `SalePrice`.
   - Inspect the top 15 and bottom 15 predicted test rows, plus the 15 test rows with the largest prediction disagreement across `linear_enet`, `svr_rbf`, and `xgb_tuned`.
   - Check known Ames test traps (`Id 2550`, `GarageYrBlt = 2207`, missing `MSZoning`, missing `TotalBsmtSF`/`BsmtFullBath`/`GarageCars`/`GarageArea`/`KitchenQual`/`SaleType`/`Functional`, rare/unseen categories, very large or very small `GrLivArea`).
   - Specifically inspect whether `svr_rbf` (which predicts ~$1.06M on `Id 2550`) or `linear_enet` extrapolates dangerously on any other high-end or unusual test houses.

5. **Ensemble & Model-Pruning Audit**
   - Independently verify the OOF residual correlation matrix and paired repeat comparisons behind pruning `lgbm_tuned` and rejecting NNLS weights in favor of equal weights (`1/3` each for `linear_enet`, `svr_rbf`, `xgb_tuned`).
   - Check whether any simple, low-variance alternative (e.g., adding a modest weight for `lgbm_tuned` or `linear_lasso`, log-space vs rank/power checks, or seed-averaging `xgb_tuned`) meaningfully improves or stabilizes OOF/test predictions without overfitting.

6. **`Id 2550` Decision Stress-Test**
   - Audit `reports/id2550_decision.md` and recompute the twin prediction (`$171,930`) and log-midpoint (`$370,096`) from raw train twins and blend output.
   - Assess whether using the two final Kaggle submissions for `final_blend_twin.csv` vs `final_blend_midpoint.csv` is still the strongest decision under RMSLE loss, or if the midpoint / twin calculation has any flaw.

7. **Pre-Submission Upside vs Risk**
   - State clearly whether anything else is worth running before submitting (for example, running CatBoost on our HPC cluster compute node, fixing a test-row anomaly, or tuning another diverse model family), ranked by expected private-LB RMSLE gain vs overfitting risk.

---

## Required Output Structure (`PRE_SUBMISSION_REVIEW.md`)

1. **Verdict**: `GO`, `CONDITIONAL GO`, or `NO-GO` for submitting `final_blend_twin.csv` and `final_blend_midpoint.csv`.
2. **Blocking Bugs (Fix Before Submitting)**: Exact file paths, line numbers, measured impact, and concrete fix. (State explicitly if none found.)
3. **Material Risks & High-Value Checks**: Ranked items with measured evidence (especially test-row anomalies, selection bias, and SVR/linear extrapolation).
4. **Verified Checks**: Concise pass/fail summary of every check above with recomputed numbers.
5. **Final Submission Recommendation**: Which two CSVs to submit (and any single pre-submission tweak worth making first).

Keep the summary concise and evidence-backed; save any verification scripts you run and cite their paths.
