# House Prices — End-to-End Implementation Plan (v2)

**Project Root:** `C:\Users\o_iseri\Desktop\kaggle\house-prices\`  
**Revision Note:** v2 — Revised after Second-Opinion Audit (`IMP_REVIEW.md`, 2026-11-28)  
**Companion Brief:** `COMPETITION_BRIEF.md` (all data facts, ordinal tables, and anomalies verified via `scripts/eda.py`)  
**Evaluation Metric:** RMSLE (`RMSE` on `log1p(SalePrice)`, inverted via `np.expm1`)

---

## 1. Guiding Principles & Success Criteria

1. **Metric Alignment:** Train all models on `z = np.log1p(SalePrice)` using squared error (or Huber loss scaled to `delta ≈ 0.10–0.20` in log units if ever tested), blend in `log1p` space, and invert predictions with `np.expm1(z_hat)`. Never apply a raw-space smearing bias correction.
2. **Leakage Hygiene:** Fold-fit all **label-dependent** steps strictly inside each training fold: y-based outlier filtering (`drop2`), optional tree-only target encoding with inner cross-fitting (`sklearn.preprocessing.TargetEncoder`), hyperparameters, and blend weights. Fit `StandardScaler` and `OneHotEncoder(min_frequency=3, handle_unknown="ignore")` cleanly inside sklearn `Pipeline` per training fold; do not spend engineering effort building custom fold-fit wrappers for unsupervised imputers (e.g., `LotFrontage` regression) or skewness transformers.
3. **Primary Selection Metric & Error Decomposition:** Keep all `1,460` rows in validation folds—never delete validation rows. Make **`cv_clean`** (`1,458` non-outlier rows, excluding `Id 1299` & `Id 524`) the **single selection metric** for features, hyperparameters, and blends. Log `cv_full`, `err1299`, and `err524` separately.
   - **LB Decomposition:** `LB MSE ≈ (1,458 · normal_MSE + err2550²) / 1,459`. Test `Id 2550` alone swings full-test RMSLE by up to `±0.0066` (about 5–10× all feature engineering combined), so handle it via an explicit pre-registered policy rather than `cv_full` selection.
4. **Paired Ablation Discipline:** Evaluate every feature, preprocessing, or model change via **paired `cv_clean` deltas** on identical frozen **disjoint confirmation folds** (`5×10` Repeated Stratified K-Fold, seeds `100..104`, strictly disjoint from tuning seed `42`). Accept a change ONLY if paired mean `Δ cv_clean ≤ -1e-4` AND it wins `≥ 4/5` repeats; otherwise keep the simpler design. Never compare unpaired scores across different seeds.
5. **Compute Footprint:** With `1,460` rows and `79` features, the streamlined pipeline runs locally in minutes via `uv`. (If ever offloaded to Speed HPC, run strictly inside `sbatch -t 7-00:00:00` jobs—never on login nodes.)

### Target CV Milestones (`cv_clean`, `drop2` training, confirmation seeds `100..104`)
Measured untuned audit baselines for reference: `Lasso` `0.1110`, `XGBoost` `0.1122`, trap-fixed `Lasso` `0.1092`, base 3-model equal blend `0.1069`.
- **Phase 1 (Clean Baselines + Trap Fixes):** `Lasso` (`~0.110–0.112`) and `XGBoost`/`LightGBM` (`~0.112–0.114`) end-to-end verified pipeline + baseline submission.
- **Phase 2 (Trap-Fixed Engineered Features):** Core engineered feature set beating Phase 1 `Lasso` base (`≤ 0.1095`).
- **Phase 3 (Streamlined Diverse Core + Light Tuning):** Tuned `Lasso`/`ElasticNet` (`≤ 0.1090`), `SVR` (`≤ 0.1095`), and primary `GBDT` (`≤ 0.1115`) on disjoint confirmation seeds.
- **Phase 4 (Equal-Weight Blend + `Id 2550` Policy):** 3–4 model equal-weight blend strictly beating every individual model on `cv_clean` (`≤ 0.1065`, targeting `~0.104–0.106` with trap-fixed features) + written `Id 2550` decision record.

---

## 2. Target Repository Layout (Streamlined: 3 Modules + 3 Scripts)

```text
C:\Users\o_iseri\Desktop\kaggle\house-prices\
├── COMPETITION_BRIEF.md
├── IMPLEMENTATION_PLAN.md          # v2 (this plan)
├── IMP_REVIEW.md                   # independent second-opinion audit
├── pyproject.toml                  # uv-managed: numpy, pandas, scipy, scikit-learn, lightgbm, xgboost (+ optional optuna, catboost)
├── data/
│   └── raw/                        # immutable competition CSVs + data_description.txt
├── src/
│   └── house_prices/
│       ├── __init__.py
│       ├── io.py                   # literal-"None"-safe loader, inline data assertions, submission writer & log-space checker
│       ├── features.py             # deterministic cleaning, trap fixes, domain features, linear/tree matrix builders
│       └── cv.py                   # frozen folds.csv (tuning seed 42 + confirm seeds 100..104), cv_clean/cv_full scoring, paired deltas, drop2 & Id 2550 helpers
├── scripts/
│   ├── eda.py                      # completed reproducible EDA
│   ├── audit/                      # archived second-opinion verification scripts
│   │   ├── audit_data.py
│   │   ├── audit_models.py
│   │   ├── combo_check.py
│   │   └── blend_check.py
│   ├── train_baselines.py          # Phase 1 baseline + dry-run submission
│   ├── run_experiments.py          # Phase 2 two-step ablation + Phase 3 core model suite & light tuning
│   └── build_ensemble.py           # Phase 4 correlation pruning, equal blend + nested-NNLS check, audit, Id 2550 submissions A & B
├── reports/
│   ├── eda_summary.json
│   ├── eda_summary.txt
│   ├── folds.csv                   # frozen CV splits (seed 42 + seeds 100..104)
│   ├── experiment_log.csv          # append-only ledger of every CV run
│   ├── id2550_decision.md          # pre-registered Id 2550 policy & diagnostic summary
│   └── preds/                      # saved OOF + test log1p predictions per model
└── submissions/
    └── *.csv                       # verified submission files
```

---

## 3. Phased Execution Plan

### Phase 0 — Environment, Safe I/O & Frozen CV Splits
- **Environment (`pyproject.toml`):** Initialize with `uv` pinning `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, and `xgboost` (plus optional `optuna`, `catboost` for Phase 3–4; no separate `pytest` suite needed).
- **Safe Loader & Integrity Assertions (`src/house_prices/io.py`):**
  - Read CSVs with `keep_default_na=False, na_values=["NA", ""]` so literal `"None"` in `MasVnrType` (`864` train / `878` test rows) is preserved as a valid category instead of silently becoming `NaN`.
  - Include inline data-integrity assertions verifying `MasVnrType == "None"` counts (`864` / `878`), zero `NaN`s across all train and test columns after deterministic cleaning (covering all 15 test-only missing columns), and unseen `MSSubClass == 150` remapped cleanly to `"160"`.
  - Include `write_and_verify_submission(test_ids, log1p_preds, out_path)` verifying shape `(1459, 2)`, exact columns `["Id", "SalePrice"]`, exact `Id` alignment (`1461..2919`), zero `NaN`/`Inf`, and strictly positive prices, plus non-blocking log-space distribution alerts.
- **Frozen CV (`src/house_prices/cv.py`):**
  - Generate and save `reports/folds.csv` with 10-fold Stratified K-Fold (10 quantile bins on `log1p(SalePrice)`) for **tuning seed `42`** plus **disjoint confirmation seeds `100..104`** (`5×10`). Never include seed `42` in final confirmation averages.

### Phase 1 — Deterministic Cleaning, Trap Fixes & End-to-End Baselines
- **Deterministic Cleaning & Bug Fixes (`src/house_prices/features.py`):**
  Apply deterministic rules directly (do not waste CV ablations on CV-blind test-only imputers):
  - `GarageYrBlt`: fix `2207 → 2007` (`test Id 2593`), fill missing values with `YearBuilt` in all branches, keep `HasGarage = (GarageArea > 0)`, drop raw `GarageYrBlt` from the linear/kernel branch (`79%` identical to `YearBuilt`), never fill with `0`, and drop `GarageAgeGap`.
  - `YearRemodAdd` 1950 database floor: add `RemodFloor = ((YearRemodAdd == 1950) & (YearBuilt < 1950)).astype(int)` (`166` train / `173` test floor artefacts), compute `YearRemodEff = np.where(RemodFloor == 1, YearBuilt, np.maximum(YearRemodAdd, YearBuilt))`, and derive `YearsSinceRemod` and `IsRemodeled` from `YearRemodEff`.
  - `Exterior2nd` canonicalization (`Brk Cmn → BrkComm`, `CmentBd → CemntBd`, `Wd Shng → WdShing`) applied BEFORE both `HasDualExterior` and one-hot encoding.
  - `MSSubClass`: map unseen test code `150` (`Id 2819`) → `160` before casting `MSSubClass`, `MoSold_c`, and `YrSold_c` to strings.
  - Drop near-constant `Utilities` (`99.93%` train / `100%` non-NA test `AllPub`); impute `Functional` NA → `"Typ"`.
  - Structural `NA` → `"None"` for the 14 absent-feature categoricals (`PoolQC`, `MiscFeature`, `Alley`, `Fence`, `FireplaceQu`, `GarageType`, `GarageFinish`, `GarageQual`, `GarageCond`, `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinType2`) and `0` for absent-feature numerics (`BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `BsmtFullBath`, `BsmtHalfBath`, `MasVnrArea`, `GarageCars`, `GarageArea`).
  - Partial-NA edge rules: `TotalBsmtSF > 0` with `BsmtQual`/`BsmtCond`/`BsmtExposure`/`BsmtFinType2 == "None"` → `"TA"`/`"TA"`/`"No"`/`"Unf"`; `GarageType != "None"` with missing `GarageCars`/`GarageArea` (`test Id 2577`) → `2.0` / `400.0` (`Detchd` training medians, documented rule) and missing `GarageFinish`/`GarageQual`/`GarageCond` → `"Unf"`/`"TA"`/`"TA"`; `PoolArea > 0` & `PoolQC == "None"` → `"Gd"`; `MiscVal > 0` & `MiscFeature == "None"` → `"Othr"`.
  - Remaining genuine single-row NAs: `MasVnrType` → `"None"`, `MSZoning` → `Neighborhood` mode, `Electrical`/`KitchenQual`/`Exterior1st`/`Exterior2nd`/`SaleType` → training mode.
  - `LotFrontage`: global training median + `LotFrontage_isna` indicator (checked against dropping in Phase 2).
- **Linear/Kernel Encoding & Scaling (replaces Block G):**
  - Selective ordinal encoding ONLY for empirically monotone columns (`ExterQual`, `KitchenQual`, `HeatingQC`, `BsmtQual`, `FireplaceQu`, `GarageFinish`, `BsmtExposure`, `Functional`, `PavedDrive`, `CentralAir`, `PoolQC`); keep `OverallCond` numeric (conditional slope `+0.060` given quality, age, and size).
  - One-hot encode the 9 non-monotone columns (`Fence`, `LotShape`, `LandSlope`, `ExterCond`, `BsmtCond`, `GarageQual`, `GarageCond`, `BsmtFinType1`, `BsmtFinType2`) together with all nominals using `OneHotEncoder(min_frequency=3, handle_unknown="ignore")` inside the training pipeline.
  - Keep near-empty sparse columns (`PoolArea`, `PoolQC`, `MiscVal`, `MiscFeature`, `3SsnPorch`, `LowQualFinSF`, `Street`, `Condition2`, `RoofMatl`, `Heating`)—dropping them measurably hurts CV.
  - Apply explicit `np.log1p(x.clip(lower=0))` ONLY to the 22 non-negative area/monetary whitelist columns (`LotArea`, `LotFrontage`, `MasVnrArea`, `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `1stFlrSF`, `2ndFlrSF`, `LowQualFinSF`, `GrLivArea`, `GarageArea`, `WoodDeckSF`, `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, `ScreenPorch`, `PoolArea`, `MiscVal`, `TotalSF`, `TotalPorchSF`, `BsmtGLQ_SF`) followed by `StandardScaler` on continuous features only. Leave binary flags, one-hot columns, counts, ordinals, and years unscaled/unlogged as designed.
- **Baselines (`scripts/train_baselines.py`):**
  - Run `Lasso` and shallow `XGBoost` (or `LightGBM`) under `drop2` on frozen CV, log `cv_clean`, `cv_full`, `err1299`, and `err524` to `reports/experiment_log.csv`, and generate verified `submissions/baseline_lasso.csv`.

### Phase 2 — Two-Step Feature Ablation (`scripts/run_experiments.py`)
Collapse v1's 7 feature blocks into **two** clean paired-CV ablations on disjoint confirmation seeds (`100..104`; bar `Δ cv_clean ≤ -1e-4` and `≥ 4/5` wins):
1. **Step 2A — Core Trap-Fixed Engineered Set (vs. clean base):**
   - **Totals + GLQ grade:** `TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF`, `TotalBath`, `TotalPorchSF`, and **`BsmtGLQ_SF`** (finished basement area of `GLQ` grade across `BsmtFinType1/2`; replaces uninformative `TotalFinSF`).
   - **Ratios:** `FinishedBsmtRatio`, `SecondFlrRatio`, `LotCoverage = 1stFlrSF / LotArea`, `AvgRoomSF = GrLivArea / TotRmsAbvGrd`, `BathPerBedroom`, `GarageSFPerCar`, `LotFrontageToSqrtArea`, `HasDualExterior`.
   - **Floor-fixed lifecycle:** `RemodFloor`, `AgeAtSale`, `YearsSinceRemod`, `IsRemodeled`.
   - **Quality × Scale & Scores:** `Qual_x_LogTotalSF = OverallQual * log1p(TotalSF)`, `Qual_x_LogGrLivArea`, `OverallGrade = OverallQual * OverallCond`, `ExterScore`, `BsmtScore`, `GarageScore`, `TotalQualSum` (computed from internal ordinal helpers while keeping the 9 non-monotone columns one-hot in the linear branch).
   - **Presence flags:** `Has2ndFlr`, `HasBsmt`, `HasGarage`, `HasFireplace`, `HasMasVnr`, `HasWoodDeck`, `HasOpenPorch`, `HasPool`.
   - **Two compact single-toggle checks on top of Core:** (i) `LotFrontage` global median + `LotFrontage_isna` vs. dropped; (ii) optional `Condition1/2` union multi-hot (`NearArtery`, `NearRail`, `NearPositive`). Keep each only if it clears the paired confirmation bar.
2. **Step 2B — Optional Tree-Only Block F:**
   - Never include in the linear/kernel branch. Test once for GBDTs only: neighborhood-relative size/quality ratios + fold-nested cross-fitted `sklearn.preprocessing.TargetEncoder(target_type="continuous")` on `Neighborhood` and `MSSubClass`. Keep only if it clears the paired bar on GBDT `cv_clean`.

- **Explicitly Deleted from v1:** Skewness power transformation + zero-IQR robust scaling (deleted Block G), Block D extras (`EffectiveAge`, `MoSold_sin`/`MoSold_cos`, `IsNewBuild`, `GarageAgeGap`), duplicate sale flags (`IsNormalSale`, `IsPartialSale`), `LotFrontage` ridge/neighborhood regression, linear-branch target encoding, blanket test-range feature clipping, and CV ablations for test-only imputers.

### Phase 3 — Outlier Policy (`drop2`) & Minimal Diverse Model Core
- **Outlier Treatment (`drop2`):** Exclude `Id 1299` and `Id 524` (`GrLivArea > 4,500` & `SalePrice < $200k`) from **training folds only** while scoring all `1,460` validation rows. Delete the v1 multi-arm outlier ablation. Fit `keep_all` GBDT once solely as a diagnostic reference for `Id 2550`.
- **Streamlined Core Model Suite (3–4 models; save OOF & test `log1p` arrays in `reports/preds/`):**
  - **Linear:** `LassoCV` / `ElasticNetCV` path search over regularization `alpha` (drop redundant `Ridge` and slow `HuberRegressor`).
  - **Kernel:** `SVR(kernel="rbf")` tuned over a compact `3×3×2` grid on `(C, gamma, epsilon)` (drop overlapping `KernelRidge`).
  - **Primary GBDT:** Tune `XGBRegressor` (`max_depth` 3–4, `enable_categorical=True`) and `LGBMRegressor` (`num_leaves` 6–15) with compact `≤ 30`-trial Optuna searches over 4–5 parameters on 5-fold tuning seed `42`, then confirm on disjoint seeds `100..104`. Keep the stronger primary GBDT; retain the second GBDT only if OOF residual correlation `r < 0.97` AND adding it improves the blend on paired confirmation CV. (If any Huber GBDT is ever tested, set `alpha`/`huber_slope` to `0.10–0.20` in log units—never library defaults `0.9`/`1.0`.)
  - **Optional Time-Boxed Candidates:** `CatBoostRegressor` ONLY with `one_hot_max_size=10, max_ctr_complexity=1` (strict time box `≤ 2 min` per 10-fold run), and optional `TabPFN` if available—keep only if improving paired confirmation blend `cv_clean`. Skip `MLP`/`ResNet` and `RandomForest`/`ExtraTrees`.

### Phase 4 — Blending, Residual Audit & Pre-Registered `Id 2550` Decision (`scripts/build_ensemble.py`)
- **Diversity Pruning:** Compute pairwise OOF residual correlation on the `1,458` clean rows; prune near-duplicate models with `r > 0.97–0.98`.
- **Blending Strategy:** Default to **equal weights** (or simple fractions) across the 3–4 diverse families (`Lasso/ElasticNet + SVR + GBDT [+ optional CatBoost]`) in `log1p` space. Run **nested-CV NNLS once** as a diagnostic sanity check; adopt non-equal weights only if nested NNLS beats equal weights by `≥ 1e-4` on `≥ 4/5` confirmation repeats. Skip Ridge stacking/meta-learners. Never apply quantile stretching, multipliers, or raw smearing.
- **Pre-Registered `Id 2550` Policy (`reports/id2550_decision.md`):**
  - Test `Id 2550` matches the exact Edwards giant partial-sale profile (`Neighborhood == "Edwards" & SaleCondition == "Partial" & GrLivArea > 4000`, matching `1299`, `524`, and `2550` only; `keep_all` GBDTs also place `2550` near `~$220k–240k`). Document the `n = 2` caveat transparently.
  - Define the **twin rule** prediction on matching rows as the mean `log1p(SalePrice)` of matching training-fold rows (`~$172k` on full train).
  - Pre-register the two final submission slots prior to reading LB scores (never iterate on the LB for this single row):
    - **Submission A (`submissions/final_blend_twin.csv`):** `drop2` equal-weight blend for normal rows + twin rule (`~$172k`) on matching rows.
    - **Submission B (`submissions/final_blend_midpoint.csv`):** `drop2` equal-weight blend for normal rows + log-midpoint hedge `0.5 * (z_blend + z_twin)` (`~$356k`, bounding worst-case full-test RMSLE cost to `~0.0017` vs. `~0.0066`).
- **Residual & Edge-Case Audit:** Inspect top 15 largest OOF errors on clean rows and test predictions on flagged extreme/edge rows (`Id 2550`, `2593`, `2577`, `2127`, `2189`, `1829`, `2072`, `2607`, `2504`, `1786`, `2711`, `2819`) without blanket auto-clipping.

### Phase 5 — Log-Space Sanity Checks & Lean Submission Cadence
- **Pre-Submission Gate (Hard Assertions):**
  - Exact shape `(1459, 2)`, columns `["Id", "SalePrice"]`, `Id` identical to `sample_submission.csv`, zero `NaN`/`Inf`, all `SalePrice > 0`.
- **Log-Space Distribution Alerts (Diagnostic Only — Never Stretch Predictions):**
  - Log predicted `log1p` mean, `log1p` std (expect slight shrinkage near `0.394` vs. train `0.399`), `p01`/`median`/`p99`, and top-5 test predictions (no arbitrary raw-price upper cutoff gate).
- **Submission Cadence (respecting 10/day limit):**
  1. Submit `submissions/baseline_lasso.csv` early to verify end-to-end Kaggle formatting and scoring.
  2. Submit `submissions/final_blend_twin.csv` (Submission A).
  3. Submit `submissions/final_blend_midpoint.csv` (Submission B).
  4. Select Submissions **A** and **B** as the two final competition submissions.

---

## 4. Guardrails Against Known Dataset Failure Modes

| Failure Mode (Observed in EDA / Audit) | Concrete Guardrail in Code |
| :--- | :--- |
| `MasVnrType` literal `"None"` read as `NaN` | `keep_default_na=False, na_values=["NA", ""]` + inline assertion in `io.py` |
| 15 columns missing ONLY in `test.csv` & partial-NA rows (`Id 2577`, `2127`, etc.) | Deterministic subgroup/mode rules + zero-`NaN` assertion after cleaning |
| Unseen test category `MSSubClass == 150` (`Id 2819`) | Map `150 → 160` deterministically + `OneHotEncoder(handle_unknown="ignore")` |
| `GarageYrBlt = 2207` (`Id 2593`) & missing fill trap | Fix `2207 → 2007`, fill NA with `YearBuilt`, drop raw `GarageYrBlt` in linear branch, never fill `0` |
| `YearRemodAdd == 1950` database floor on pre-1950 homes | Add `RemodFloor` flag and reset effective remodel year to `YearBuilt` on floor rows |
| Zero-inflated skew / zero-IQR scaling blowup | Fixed 22-column `log1p` area whitelist + `StandardScaler` on continuous features only |
| Non-monotone ordinal encodings (`Fence`, `LotShape`, `BsmtFinType1/2`, etc.) | Selective ordinals for monotone columns only; one-hot the 9 non-monotone columns in linear branch |
| `Exterior2nd` spelling mismatch vs. `Exterior1st` | Canonicalize before both `HasDualExterior` and one-hot encoding |
| Huber loss default delta too huge in `log1p` units | Set `alpha`/`huber_slope` to `0.10–0.20` if any Huber GBDT is ever used |
| Tuning/confirmation CV fold overlap | Tune strictly on seed `42`; confirm & ablate strictly on disjoint seeds `100..104` |
| `Id 2550` giant Edwards partial-sale leverage point | Pre-registered `Id 2550` policy (`twin_rule` vs. `log_midpoint` across Submissions A & B); blending alone does not resolve it |
