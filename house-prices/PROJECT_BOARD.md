# House Prices — One-Page Project Board

**Competition:** Kaggle *House Prices — Advanced Regression Techniques*  
**Dataset:** 1,460 training homes / 1,459 test homes (79 features)  
**Metric:** RMSLE (RMSE on `log1p(SalePrice)`, inverted via `expm1`)  
**Status:** Plan finalized ([IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)), ready to build

---

## 1. Aim of the Project
Predict residential sale prices in Ames, Iowa with minimal percentage error across all price tiers using a leak-free, reproducible pipeline built for small-data generalization rather than leaderboard overfitting.

---

## 2. How We Solve It
- **Strict Validation Discipline:** Select every feature and model change using paired `5×10` stratified CV on the 1,458 regular homes (`cv_clean`). Tune on seed `42`; confirm on disjoint seeds `100–104` (keep a change only if mean improvement is at least `1e-4` and it wins in at least 4 of 5 repeats).
- **Data Integrity & Domain Fixes:** Load CSVs with `keep_default_na=False` so literal `"None"` is preserved; fix the `2207` garage-year typo; account for the `1950` remodel-year floor; standardize exterior labels; map unseen `MSSubClass 150 → 160`.
- **Targeted Feature Engineering:** Apply `log1p` + `StandardScaler` to 22 skewed area/value columns (keeping sparse features intact), one-hot encode 9 non-monotone ratings for linear/kernel models, and add validated ratios, quality × size interactions, and top-grade finished basement area (`BsmtGLQ_SF`).
- **Outlier & Test-Twin Policy:** Drop the two extreme partial-sale training outliers (`Id 1299`, `Id 524`) from training folds only. Handle their test-set twin (`Id 2550`) explicitly across our two allowed final submissions: one using the twin-price rule (`~$172k`) and one using a log-midpoint hedge (`~$356k`).
- **Diverse 3-Family Blend:** Combine regularized linear (`Lasso` / `ElasticNet`), kernel (`SVR` RBF), and gradient-boosted trees (`XGBoost` / `LightGBM`) with simple equal weights (already `0.1069` untuned `cv_clean`), checked once against nested NNLS.

---

## 3. Execution Steps

```mermaid
flowchart LR
    P0["Phase 0: Setup & Frozen CV"] --> P1["Phase 1: Clean Baselines"]
    P1 --> P2["Phase 2: Feature Ablations"]
    P2 --> P3["Phase 3: Model Tuning"]
    P3 --> P4["Phase 4: 3-Family Blend"]
    P4 --> P5["Phase 5: 2 Final Submissions"]
```

1. **Phase 0 — Setup & Frozen Splits:** Create `pyproject.toml`, strict data loader (`io.py`), and frozen stratified fold assignments (`cv.py` → `reports/folds.csv`) with automated data assertions.
2. **Phase 1 — Baselines:** Train untuned linear, kernel, and tree baselines on `drop2` folds to set the reference `cv_clean` scores.
3. **Phase 2 — Feature Engineering & Ablation:** Implement the curated feature blocks (`features.py`) and run paired confirmation ablations on seeds `100–104`, keeping only validated gains.
4. **Phase 3 — Model Tuning:** Tune `Lasso`/`ElasticNet`, `SVR(RBF)`, and primary `GBDT` (`XGBoost`/`LightGBM`) on seed `42`, then verify generalization on seeds `100–104`.
5. **Phase 4 — Ensembling & Diagnostics:** Build the equal-weight 3-family blend, run a single nested-NNLS sanity check, and inspect out-of-fold residuals.
6. **Phase 5 — Submission Packaging:** Generate and validate both final submission CSVs (twin rule vs. log-midpoint hedge for `Id 2550`), checking exact ID alignment, row counts, positive prices, and distribution sanity.

---

## 4. Expected Outputs
- **Reproducible Codebase:** `pyproject.toml`, core package (`src/house_prices/{io,features,cv}.py`), and pipeline scripts (`scripts/{train_baselines,run_experiments,build_ensemble}.py`).
- **Validation & Audit Artifacts:** Frozen folds (`reports/folds.csv`), full experiment log (`reports/experiment_log.csv`), out-of-fold & test predictions (`reports/preds/`), and the written `Id 2550` policy (`reports/id2550_decision.md`).
- **Final Kaggle Deliverables:** Two verified, upload-ready files in `submissions/` — Submission A (twin-rule price for `Id 2550`) and Submission B (log-midpoint hedge for `Id 2550`).
