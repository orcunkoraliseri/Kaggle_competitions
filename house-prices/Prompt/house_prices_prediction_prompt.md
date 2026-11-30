# House Prices — Competition-Specific Prediction & Maintenance Prompt

**Status:** **SUBMITTED** (2026-11-28) — `submissions/final_blend_twin.csv` (Slot A) and `submissions/final_blend_market.csv` (Slot B) have been submitted to Kaggle.

Use this prompt to spin up a focused post-submission / maintenance session for **House Prices: Advanced Regression Techniques** in `C:\Users\o_iseri\Desktop\kaggle\house-prices\`.

````text
You are working on the Kaggle **House Prices - Advanced Regression Techniques** (`house-prices-advanced-regression-techniques`) prediction pipeline in:
`C:\Users\o_iseri\Desktop\kaggle\house-prices\`

**Current Milestone:** Both final submissions (`submissions/final_blend_twin.csv` and `submissions/final_blend_market.csv`) are **SUBMITTED** on Kaggle (archived together with copy-ready Kaggle descriptions in `submissions/final_submission_package.zip`). Treat those submitted files and frozen CV artifacts as the baseline record—do not overwrite or invalidate them unless an improved candidate strictly clears all validation gates below.

Before editing or reporting any metric, inspect the project files directly and verify every number against saved artifacts. Use `.venv\Scripts\python.exe` (via `uv`) for all Python runs.

---

## Ground-Truth Architecture & Locked Modeling Choices

1. **Problem & Data Contract**
   - `1,460` train rows / `1,459` test rows (`Id 1461..2919`), `79` raw predictors, target `z = np.log1p(SalePrice)` evaluated on **RMSLE** (`RMSE` in `log1p` space, inverted with `np.expm1`).
   - Best-of-two rolling leaderboard calculated across `100%` of test rows (`submissions/` must match `data/raw/sample_submission.csv` ID order, finite strictly positive `SalePrice`).
   - Load CSVs strictly via `src/house_prices/io.py` (`keep_default_na=False, na_values=["NA", ""]`) so literal `"None"` in `MasVnrType` (`864` train / `878` test) is preserved.

2. **Frozen CV, Outlier Policy & Leakage Rules**
   - Frozen 10-fold stratified splits live in `reports/folds.csv` (`src/house_prices/cv.py`): tuning seed `42`, confirmation seeds `100..104` (`5x10`), and untouched audit seeds `200..204` (`scripts/audit/pre_submission/a3_reproduce_fresh_seeds.py`).
   - Apply `drop2` (`Id 1299` and `Id 524`: `Edwards`, `Partial`, `GrLivArea > 4500`, `SalePrice < $200k`) strictly inside training folds only.
   - Select on **`cv_clean`** (`1,458` regular rows); keep all `1,460` rows in validation; accept changes only on paired confirmation improvement (`Δ cv_clean <= -1e-4` and `>= 4/5` repeat wins) without peeking at test data or fitting label-dependent steps outside training folds.

3. **Verified Trap Fixes & Branch-Specific Features (`src/house_prices/features.py`)**
   - Deterministic trap fixes: `GarageYrBlt` typo `2207 -> 2007` (`test Id 2593`) + missing filled with `YearBuilt` (dropped from linear/SVR branch); `YearRemodAdd` `1950` floor handling (`RemodFloor`, `YearRemodEff`); `Exterior2nd` label canonicalization; unseen `MSSubClass 150 -> 160` (`test Id 2819`); drop `Utilities` & `LotFrontage`; structural `"None"`/`0` + partial-NA edge rules.
   - **Linear/SVR branch (`core_mode="full"`):** `11` monotone ordinals numeric (`ExterQual`, `KitchenQual`, `HeatingQC`, `BsmtQual`, `FireplaceQu`, `GarageFinish`, `BsmtExposure`, `Functional`, `PavedDrive`, `CentralAir`, `PoolQC`), `9` non-monotone ordinals + nominals one-hot encoded (`OneHotEncoder(min_frequency=3, handle_unknown="ignore")`), `np.log1p` on the `21` active area/monetary whitelist columns, and `StandardScaler` on continuous features inside each fold's sklearn `Pipeline`.
   - **Tree branch (`core_mode="totals_only"`):** `TotalSF`, `TotalBath`, `TotalPorchSF`, `BsmtGLQ_SF`, lifecycle features, presence flags, and native categoricals (exclude ratios/scores and Block F target encoding, both rejected on paired CV).

4. **Production 3-Family Ensemble & Verified Scores (`scripts/run_experiments.py`, `scripts/build_ensemble.py`)**
   - Equal-weight (`1/3` each) log-space blend of `5x10` (`50`-model bag per family) `drop2` models:
     - `linear_enet` (`ElasticNetCV`, `cv_clean = 0.10926`)
     - `svr_rbf` (`C=30.0, gamma=0.0003, epsilon=0.015`, `cv_clean = 0.10872`)
     - `xgb_tuned` (`max_depth=3, lr=0.010762, n_estimators=2200, colsample_bytree=0.2507, reg_lambda=0.5606`, `cv_clean = 0.10986`)
   - Pruned models (do not re-add without new evidence): `linear_lasso` (`r = 1.0000` with `linear_enet`), `lgbm_tuned` (`r = 0.9739` with `xgb_tuned`, degrades blend at weights `0.05..0.25`), and nested NNLS (`0.10525`, `0/5` vs equal weight).
   - Verified ensemble CV: **`0.10501 +/- 0.00047`** (`cv_clean`), **`0.10508`** (`cv_full` with fold-safe twin rule), **`0.10508 +/- 0.00033`** on fresh seeds `200..204` (net selection bias `+1–2e-4`).

5. **Submitted Two-Slot `Id 2550` Portfolio (`reports/id2550_decision.md`, `submissions/final_submission_package.zip`)**
   - Test `Id 2550` (`Edwards`, `Partial`, `GrLivArea = 5095`, `OverallQual = 10`, Oct 2007 sale) matches train twins `Id 524` (`$184,750`) and `Id 1299` (`$160,000`).
   - **Slot A — `submissions/final_blend_twin.csv` (SUBMITTED):** equal-weight blend on `1,458` rows + twin mean **`$171,930`** on `Id 2550`.
   - **Slot B — `submissions/final_blend_market.csv` (SUBMITTED):** equal-weight blend on `1,458` rows + `xgb_tuned` (`drop2`) **`$549,537`** on `Id 2550` (optimal complement under best-of-two scoring).
   - **Archive & Descriptions:** `submissions/final_submission_package/` + `submissions/final_submission_package.zip` (`DESCRIPTION.md` holds Kaggle upload notes and descriptions).
   - **Single-sub fallback — `submissions/final_blend_midpoint.csv`:** `$370,096` on `Id 2550` (kept locally only; not needed under best-of-two).

---

## Operating Rules for Post-Submission Work

1. **Protect Submitted Baseline & Reproducibility:**
   - Do not modify `submissions/final_blend_twin.csv`, `submissions/final_blend_market.csv`, `submissions/final_submission_package.zip`, `reports/folds.csv`, or existing `reports/preds/*.npz` unless promoting a strictly validated replacement.
   - Run `.venv\Scripts\python.exe scripts\build_ensemble.py` and `.venv\Scripts\python.exe scripts\audit\pre_submission\a1_verify_artifacts.py` plus CSV parity checks after any pipeline edit.
2. **If Extending Models (e.g., CatBoost Experiment):**
   - Keep `src/house_prices/cv.py`, `reports/folds.csv`, and existing `reports/preds/*.npz` intact unless running an explicit new experiment entry.
   - If running on Speed HPC (`speed-submit*`), **STRICT ZERO COMPUTE on login nodes**—run all Python/training/archive work inside `sbatch -t 7-00:00:00` jobs (`allow_writing_files=False` or `train_dir` for CatBoost).
   - Accept a new candidate into the blend ONLY if it beats `0.10501` paired across confirmation seeds `100..104` (`>= 4/5`) **and** holds up on fresh seeds `200..204` (`PRE_SUBMISSION_REVIEW.md` bar).
3. **Output Standard:**
   - Log every run cleanly to `reports/experiment_log.csv` (`idempotent`), verify every claimed metric from `.npz`/CSV artifacts on disk, and preserve existing comments/documentation outside your change scope.
````
