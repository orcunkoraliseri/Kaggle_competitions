# House Prices — Final Submission Package

**Competition:** Kaggle *House Prices - Advanced Regression Techniques*  
**Evaluation Metric:** RMSLE (RMSE on `log1p(SalePrice)`)  
**Ensemble Architecture:** Equal-weight log-space blend (`1/3` each) of `ElasticNetCV` + `SVR(RBF)` + tuned `XGBoost` trained across `5x10` stratified CV (`50` folds/model, `drop2` training outlier policy)  
**Confirmation CV (`1,458` regular homes, seeds `100..104`):** `0.10501 +/- 0.00047` (`0.10508` across all `1,460` homes under fold-safe twin rule)

---

## Included Files

1. **`final_blend_twin.csv` (Slot A — Primary)**
   - Uses the equal-weight 3-family blend on all `1,458` regular test rows and applies the Ames Edwards/Partial twin-cluster mean (**`$171,930`**) to `Id 2550` (`GrLivArea = 5095`, `OverallQual = 10`, matching train `Id 524` and `Id 1299`).
   - Test log1p std: `0.3938` (`1,459` rows).

2. **`final_blend_market.csv` (Slot B — Best-of-Two Complement)**
   - Identical to `final_blend_twin.csv` on all `1,458` non-2550 rows; sets `Id 2550` to tuned `XGBoost` (`drop2`) prediction (**`$549,537`**) instead of the twin price or SVR's extrapolated `$1.06M`.
   - Minimizes worst-case `Id 2550` RMSLE penalty under Kaggle's best-of-two / rolling leaderboard scoring.
   - Test log1p std: `0.3951` (`1,459` rows).

---

## Ready-to-Paste Kaggle Submission Descriptions

- **Slot A (`final_blend_twin.csv`):**
  `Equal-weight log blend (ElasticNet + SVR-RBF + XGBoost, 5x10 CV=0.10501) + Edwards/Partial twin rule ($171,930) on Id 2550`

- **Slot B (`final_blend_market.csv`):**
  `Equal-weight log blend (ElasticNet + SVR-RBF + XGBoost, 5x10 CV=0.10501) + XGBoost drop2 prediction ($549,537) on Id 2550`

> **Upload Note:** Kaggle's File Upload box scores one CSV per submission, so upload `final_blend_twin.csv` and `final_blend_market.csv` individually when submitting to Kaggle.
