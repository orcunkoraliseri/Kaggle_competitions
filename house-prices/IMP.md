# Second-Opinion Evaluation Prompt — House Prices Implementation Plan (`IMP`)

Copy and paste the prompt inside the block below into a fresh agent or model session to get an independent, critical second opinion on `IMPLEMENTATION_PLAN.md` before writing modeling code.

````text
You are acting as an independent, skeptical Kaggle Grandmaster and senior tabular ML reviewer providing a **second opinion** on our implementation plan for the Kaggle competition "House Prices - Advanced Regression Techniques" (`house-prices-advanced-regression-techniques`, RMSLE metric).

Your job is NOT to rubber-stamp the plan. Assume the plan contains subtle modeling flaws, feature-definition bugs, leakage risks, over-engineering, or missed high-leverage improvements until you verify otherwise against the actual workspace files and data.

Follow these rules strictly:
- Do NOT implement the pipeline, edit `IMPLEMENTATION_PLAN.md`, or train final models yet. This turn is a **read-only technical audit and advisory review** (you may run quick read-only Python/shell checks on `data/raw/` via `uv run` if you want to verify a hypothesis against the raw CSVs).
- Base every critique on concrete evidence from the actual files below—do not give generic textbook advice without tying it directly to our plan or observed dataset facts.
- If anything is ever run on the Speed HPC cluster (`speed-submit*`), NEVER run Python or compute on login nodes.

### Files to Inspect First
1. `C:\Users\o_iseri\Desktop\kaggle\house-prices\IMPLEMENTATION_PLAN.md` (the plan under review)
2. `C:\Users\o_iseri\Desktop\kaggle\house-prices\COMPETITION_BRIEF.md` (competition brief & EDA findings)
3. `C:\Users\o_iseri\Desktop\kaggle\house-prices\reports\eda_summary.txt` (and relevant sections of `reports\eda_summary.json`)
4. `C:\Users\o_iseri\Desktop\kaggle\house-prices\data\raw\data_description.txt` (verify any subtle schema/domain assumptions directly)

### Audit Dimensions (Evaluate Every One Explicitly)

1. **Cross-Validation & Anti-Leakage Rigor (`n = 1,460`):**
   - Critique the frozen 10-fold and 5×10 Repeated Stratified K-Fold design (10 quantile bins on `log1p(SalePrice)`).
   - Check every planned fold-fit step (`LotFrontage` ridge/median imputation, `MSZoning` group imputation, neighborhood relative stats, smoothed target encoding, Yeo-Johnson/Box-Cox, scaling, outlier filtering) for hidden leakage or subtle variance traps.
   - Evaluate dual `cv_full` vs. `cv_clean` reporting: can optimizing on `cv_clean` mislead model or blend selection?

2. **Outliers, Leverage & Test `Id 2550` Risk:**
   - Inspect the plan's handling of train `Id 1299` & `Id 524` (`GrLivArea > 4,600 SF`, `Edwards`, `Partial`, low sale price) alongside the fact that `test.csv` contains an exact counterpart (`Id 2550`: `GrLivArea=5,095`, `TotalBsmtSF=5,095`, `Edwards`, `Partial`, `YrSold=2007 < YearBuilt=2008`, `MiscVal=17,000`).
   - Are there other high-leverage/anomalous rows (in `train` or `test`) or better mitigation strategies (e.g., winsorization/clipping of extreme area inputs, robust losses, interaction indicators, specific checks on `Id 2550`, `Id 2577`, `Id 2127`, `Id 2593`) that the plan missed?

3. **Feature Engineering & Preprocessing Correctness (Check for Hidden Bugs!):**
   - Audit EVERY proposed engineered feature in Phase 2 against the actual raw CSV distributions (`train.csv` and `test.csv`). Look specifically for:
     - Temporal/censoring traps (e.g., check `YearRemodAdd` floor behavior on pre-1950 homes, `GarageYrBlt` missing encoding in linear vs. tree models, negative ages).
     - Skew-transform traps (e.g., applying Yeo-Johnson / Box-Cox blindly to heavily zero-inflated features like `PoolArea`, `3SsnPorch`, `MiscVal`, `BsmtFinSF2`).
     - Encoding traps (e.g., ordinal vs. one-hot for non-monotonic or paired columns like `Condition1`/`Condition2`, `Exterior1st`/`Exterior2nd`, `BsmtFinType1`/`2` weighted by SF, `Fence`, `OverallCond`, `MSSubClass` including unseen test code `150`).
   - Identify high-ROI Ames residential features the plan **missed**, and flag planned features likely to add noise or multicollinearity on `n = 1,460`.

4. **Model Diversity, Tuning & Ensembling (`n = 1,460` Overfit Risk):**
   - Critique the planned model zoo (`Ridge`, `ElasticNet`, `Lasso`, `HuberRegressor`, `SVR`, `KernelRidge`, `CatBoost`, `LightGBM`, `XGBoost`) and Optuna 50–80 trial budget per model: where is the risk of CV overfitting, redundancy, or wasted effort?
   - Advise on the sharpest minimal-but-diverse model core (and whether modern tabular options like `TabPFN`, MLP/ResNet, or `RandomForest`/`ExtraTrees` add real value here or should be skipped).
   - Critique the nested-CV blending/stacking design and any post-processing ideas (or warn against harmful post-processing).

5. **Engineering Scope & Complexity Check:**
   - Given this is a small-N Getting Started tabular problem (`1,460` rows, warmup before medal competitions), identify what in `IMPLEMENTATION_PLAN.md` is well-scoped vs. over-engineered, and recommend concrete cuts that speed up iteration without sacrificing rigor.

### Deliverable
Save your full review to `C:\Users\o_iseri\Desktop\kaggle\house-prices\IMP_REVIEW.md` organized into:
1. **Overall Verdict & Top 5 Highest-Impact Recommendations** (ranked by expected CV/LB gain and risk reduction)
2. **Must-Fix Bugs, Data Traps & Leakage Risks** (before coding Phase 1)
3. **Feature Engineering & Preprocessing Critique** (Add / Modify / Drop)
4. **Validation, Outlier (`Id 2550`) & Model/Ensemble Recommendations**
5. **Scope & Simplicity Cuts** (concrete edits to streamline `IMPLEMENTATION_PLAN.md`)

End with a short executive summary in chat pointing to `IMP_REVIEW.md`.
````
