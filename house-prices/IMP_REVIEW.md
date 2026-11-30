# IMP_REVIEW — Second-Opinion Audit of `IMPLEMENTATION_PLAN.md`

**Reviewed:** `IMPLEMENTATION_PLAN.md` (with `COMPETITION_BRIEF.md`, `reports/eda_summary.*`, `data/raw/*`)
**Date:** 2026-11-28 · **Type:** read-only technical audit (no pipeline code written, plan not edited)

### How the evidence was produced
Every claim below is either read directly from the raw CSVs or measured with quick, **untuned** models run through `uv` (scripts kept outside the project in a temporary scratchpad).
- **CV:** 10-fold `StratifiedKFold` on 10 quantile bins of `log1p(SalePrice)`, seed 42. Repeated runs use seeds 42–46 (5×10).
- **`drop2`:** `Id 1299`/`524` are removed from the training folds only, and every validation row is still scored.
- **Paired Δ:** the mean over the 5 repeats of (variant − base) `cv_clean` on identical folds. "wins k/5" counts the repeats where the variant was better. **Negative Δ means better.**
- **Base linear design:** cleaned raw features, `TotalSF`, `TotalBath`, `TotalPorchSF`, ages and presence flags, ordinal encoding for monotone quality columns, one-hot for the rest, `log1p` on area columns and `StandardScaler`.
- **Caveat:** absolute numbers are not tuned and are not leaderboard (LB) predictions. Treat the deltas and orderings as the evidence.

---

## 1. Overall Verdict & Top 5 Highest-Impact Recommendations

**Verdict: the core is sound; the risk is in the wrong place; the scope is roughly 2× what n = 1,460 can use.**

The fundamentals are right:
- `log1p` target, no smearing, blending in log space.
- The literal `"None"`-safe loader.
- Separating structural NA from genuine missing values.
- Removing outliers from training folds only.
- Mixing linear, kernel and GBDT models.

Two of the plan's feature blocks give the largest measured feature gains: Block C ratios and Block E quality × size.

Three problems remain:
1. **The plan treats `Id 2550` as a guardrail footnote, but it is the largest single lever in the whole competition.** It is worth about **±0.0066 RMSLE on the full test set** (about ±0.013 if only half the test set is scored). That is more than blending (−0.004) and about 5–10× all feature engineering combined (−0.0006 to −0.0013).
2. **Block G (Yeo-Johnson + `RobustScaler`) makes the models measurably worse**, and it hides several traps.
3. **About half the engineering effort buys nothing measurable**: fold-fitting unsupervised steps, `LotFrontage` regression, test-only imputers, Block F, target encoding (TE) for linear models, Optuna on 9 models, and a stacked meta-learner.

| # | Recommendation | Measured impact / risk reduction |
|---|---|---|
| **1** | **Make `Id 2550` an explicit, pre-registered decision** (§4.3). Use a twin rule (≈ $172k) or a log-midpoint hedge (≈ $356k) instead of letting blend weights decide implicitly. Today the blend predicts **$737k**; linear models predict $790k–880k. | A log gap of 1.46 between the candidates ⇒ **±0.0066 RMSLE** (full test). The hedge caps the loss at about **0.0017**. |
| **2** | **Blend 3–4 diverse models with equal weights** (Lasso + SVR + one GBDT); skip the nested stacker. | Best single model 0.1110 → equal blend **0.1069** `cv_clean` (−0.004). Nested NNLS 0.1073 is no better. |
| **3** | **Replace Block G** with `log1p` on an explicit whitelist of area columns + `StandardScaler`. Define `GarageYrBlt` NA = `YearBuilt`. | Block G: **+4.5e-4, 0/5 wins**. With `GarageYrBlt` filled with 0: **+6.1e-4**. |
| **4** | **Fix the feature definitions**: 1950 remodel floor, one-hot for non-monotone "ordinals", add `BsmtGLQ_SF`, drop the Block D extras and sale flags, simplify `LotFrontage`. | Trap-fixed feature set vs. plan as written: **−3.1e-4 Ridge (4/5), −6.8e-4 Lasso (5/5)**. |
| **5** | **Select features, hyperparameters and blends with paired `cv_clean` deltas; never use `cv_full`.** Report the two outlier rows' errors as a separate component. | `cv_full − cv_clean` = **0.013** comes from 2 rows, versus feature effects of ≤ 0.001. The two metrics disagree on feature choice (§4.2). |

---

## 2. Must-Fix Bugs, Data Traps & Leakage Risks (before coding Phase 1)

### 2.1 Bugs and traps

**B1. `GarageYrBlt` NA encoding is unspecified and the likely fill is harmful.**
- Plan Phase 1 says "`HasGarage=0` flag for `GarageYrBlt`", and the brief suggests "impute `0` (for trees)".
- With a 0 fill, the skew becomes −3.91, so the column enters Block G's |skew| > 0.75 filter.
- Yeo-Johnson then fits **λ = 2.34** and puts the 81 no-garage rows at **z = −4.1**.
- `GarageAgeGap = 0 − YearBuilt ≈ −1,960` for those rows.
- Measured: Block G + 0-fill = **+6.1e-4** (vs. +4.7e-4 for Block G alone).
- **Fix:**
  - Fill NA with `YearBuilt` in all branches and keep `HasGarage`.
  - Drop raw `GarageYrBlt` from the linear branch: it equals `YearBuilt` in **79%** of rows (r = 0.83).
  - Drop `GarageAgeGap`; the Block D extras hurt anyway (§3).

**B2. `YearRemodAdd` has a 1950 floor that the plan's lifecycle features misread.**
- The minimum value is exactly 1950: 178 train / 183 test rows have `YearRemodAdd == 1950`.
- **166 train / 173 test** of those were built before 1950. This is a database floor, not a 1950 remodel. It also contradicts `data_description.txt`, which says "same as construction date if no remodeling".
- The plan's `IsRemodeled = YearRemodAdd > YearBuilt` flags 696 train rows, of which **166 (24%) are floor artefacts**. `YearsSinceRemod` is censored for them.
- The two groups differ in price: median log price is 11.66 for floor rows vs. 11.79 for pre-1950 homes genuinely remodeled after 1950.
- **Fix:** add `RemodFloor = (YearRemodAdd == 1950) & (YearBuilt < 1950)`. For those rows, set the effective remodel year to `YearBuilt` (so `IsRemodeled = 0`).
- Measured cost of *not* fixing: **+1.2e-4 Ridge (0/5)**, +0.3e-4 Lasso.

**B3. Block G mishandles the zero-inflated columns.**
- |skew| > 0.75 catches 21 train columns, including counts (`KitchenAbvGr` 4.48, `BsmtHalfBath` 4.10) and `MSSubClass` if it is still numeric (1.41). It also catches every ordinal column whose encoding happens to be skewed.
- Yeo-Johnson on the zero-inflated areas produces extreme leverage points:
  - `PoolArea` λ = −32.9: non-zero rows at **|z| = 14.4**.
  - `3SsnPorch` |z| = 7.7, `LowQualFinSF` 7.4, `MiscVal` 5.2.
- `RobustScaler` has IQR = 0 for the 8 columns that are ≥ 75% zeros (`PoolArea`, `3SsnPorch`, `LowQualFinSF`, `MiscVal`, `ScreenPorch`, `BsmtFinSF2`, `EnclosedPorch`, `BsmtHalfBath`). sklearn then uses **scale = 1, so these columns are never scaled**. `log1p(MiscVal)` reaches 9.65 while everything else is about unit scale, so the ridge penalty is applied inconsistently.
- `PowerTransformer` already standardizes by default, so adding `RobustScaler` scales twice.
- Box-Cox (mentioned in the plan) cannot accept zeros at all.
- Computing skew per fold can change *which* columns are transformed from fold to fold.
- Measured: **+4.7e-4 Ridge, +4.4e-4 Lasso, 0/5 wins each.**
- **Fix:**
  - Use a fixed whitelist of area-type columns with `log1p` + `StandardScaler`. Never transform counts, ordinals, flags or years.
  - Keep the presence flags so the linear models can separate "has it / doesn't" from the size slope.
  - Keep the sparse columns under this scaling: dropping them *hurt* (−0.8e-4 / −2.7e-4 in favor of keeping, 4/5).

**B4. Several "ordinals" are not monotone in price.** Median `log1p(SalePrice)` per level (n in parentheses):

| Column | Observed order (median log price) | Problem |
|---|---|---|
| `Fence` | none 12.06 > GdPrv 12.03 > GdWo 11.84 ≈ MnPrv 11.83 > MnWw 11.78 | NA = 0 as the lowest rank is backwards |
| `LotShape` | IR2 12.31 > IR3 12.22 > IR1 12.15 > **Reg 11.89** | Reverses the regularity order |
| `LandSlope` | Mod 12.14 ≈ Sev 12.13 > **Gtl 11.99** | Reverses the order |
| `ExterCond` | TA 12.03 > Gd 11.93 | Not monotone |
| `GarageQual` / `GarageCond` | Ex (n = 3 / 2) 11.76 / 11.73 < TA 12.04; Gd cond 11.90 < TA | Not monotone, tiny levels |
| `BsmtFinType1` | Unf 11.99 > ALQ 11.91 > Rec/BLQ/LwQ ≈ 11.84–11.86; GLQ 12.27 | U-shaped |
| `OverallCond` | 5 is the highest (12.13), because new homes are rated 5 (median `YearBuilt` 1998) | The marginal plot is misleading. Conditional slope is **+0.060 per level** given quality, age and size, so a numeric encoding is fine *when age is in the model* |

- **Fix (linear branch):**
  - One-hot `Fence`, `LotShape`, `LandSlope`, `ExterCond`, `BsmtCond`, `GarageQual`, `GarageCond`, `BsmtFinType1`, `BsmtFinType2`.
  - Keep ordinal for `ExterQual`, `KitchenQual`, `BsmtQual`, `HeatingQC`, `FireplaceQu`, `GarageFinish`, `BsmtExposure`, `Functional`, `PavedDrive`.
  - Trees don't care either way.
- Measured cost of all-ordinal encoding: **+1.8e-4 Ridge (0/5)**, +0.5e-4 Lasso.

**B5. Kaggle's Huber objectives default to a delta that is huge in log units.**
- LightGBM `huber` uses `alpha` as δ (default **0.9**). XGBoost `reg:pseudohubererror` uses `huber_slope` (default **1.0**). CatBoost needs an explicit `Huber:delta=`.
- Typical residuals in log price are about **0.11**, so these defaults behave like plain squared error for every row except the two outliers.
- If any robust-loss GBDT is kept, set δ to about 0.1–0.2.
- sklearn `HuberRegressor` (ε = 1.35 times its estimated scale) is unaffected.

**B6. Target-encoding nesting has a second, subtler requirement.**
- Fitting TE inside the training fold is not enough. The *training rows'* own encodings must also be cross-fitted, or the model learns from target-leaked values it never sees at validation time.
- `sklearn.preprocessing.TargetEncoder.fit_transform` does this cross-fitting internally.
- Measured with correct nesting, `Neighborhood` TE in the linear models: −0.6e-4 Ridge (5/5), **+2.1e-4 Lasso (0/5)**. It is redundant with the one-hot, and the ridge penalty already provides the smoothing. Drop TE from the linear branch.

**B7. CV cannot see the test-only imputations, so don't try to "verify them via CV".**
- 15 columns are missing only in test. `MSZoning` has zero NAs in train. `Id 2577`, `2127`, `2121`, `2189` and `2593` have no train counterparts.
- The brief's "test both in CV" for `Id 2577` is impossible, and Block A's ablation can only measure `LotFrontage` (plus train `Id 333`/`949`).
- Impact bound: a 0.1 log error on one row moves RMSLE by about d²/(2·n·RMSE) ≈ **3e-5**.
- **Fix:** deterministic rules plus assertions, then move on.
  - `2577` → `Detchd` training median (2 cars / 400 SF), or treat it as no garage. Record the choice either way.
  - `2593` → `2007`.
  - `MSSubClass 150` (test `Id 2819`, `Twnhs`/`1.5Fin`) → map to `160` before encoding.

**B8. Tuning and confirmation reuse the same folds.**
- Optuna tunes on seed-42 10-fold and then "confirms" on 5×10 with seeds 42–46, so one fifth of the confirmation is the tuning folds.
- **Fix:** confirm on disjoint seeds (e.g. 43–47 or 100–104).

**B9. The Phase 5 gate will fire on the plan's own model.**
- SVR trained `drop2` predicts **$878k** for `Id 2550`, above the plan's $850k bound.
- The "std closely matches train" check invites prediction-stretching hacks. The measured log-space sd of the blend's predictions is 0.394 vs. 0.399 in train, which is expected shrinkage.
- **Fix:** run distribution checks in log space and treat them as alerts, not automatic fixes.

**B10. The milestones mix metrics and are already beaten by untuned models.**
- Phase 1's target is `cv_full`; Phases 2–4 target `cv_clean`.
- Untuned results already beat every milestone:
  - Ridge `cv_full` 0.1254 (Phase 1 target 0.125–0.135).
  - Lasso `cv_clean` 0.1105 (Phase 2 target 0.112–0.118).
  - XGB 0.1122 (Phase 3 target 0.115–0.122).
  - 3-model equal blend **0.1069** (Phase 4 target 0.108–0.114).
- **Fix:** restate all milestones in `cv_clean` relative to these measured baselines.

**B11. Exterior canonicalization: the plan is correct; keep it before *every* use.**
- Raw `Exterior1st != Exterior2nd` flags 215 train rows as dual-exterior; after canonicalization only **137** are. Without it, 78 rows are false positives.
- Run the mapping before the one-hot encoding as well as before `HasDualExterior`.

### 2.2 Leakage audit: which steps actually need fold-fitting

| Step | Uses labels? | Must be fold-fit? | Note |
|---|---|---|---|
| `LotFrontage` ridge/median imputer | No | No (fitting on train+test X is legitimate) | Simpler variants scored better (§3) |
| `MSZoning` group imputer | No | Moot: 0 train NAs | Invisible to CV |
| Neighborhood-relative stats | No | No | Exactly redundant for linear models (§3) |
| Yeo-Johnson / Box-Cox, scalers | No | No | Fold-fit vs. global `StandardScaler`: **identical `cv_clean` (0.11241 vs 0.11241)** |
| Smoothed target encoding | **Yes** | **Yes**, plus inner cross-fitting (B6) | Not worth it for linear models |
| Outlier drop (`Id` list or `GrLivArea` + price rule) | **Yes** | Training fold only (the plan does this) | Always score both rows |
| Cook's-distance downweighting | **Yes** | **Recompute per training fold** | The EDA Cook's D used all 1,460 labels |
| Hyperparameters, feature selection, blend weights | **Yes** | **Yes** | Measured NNLS optimism: in-sample 0.1068 vs. nested 0.1073 |

**Bottom line:** fold-fit only the label-dependent steps. Wrapping unsupervised steps in a pipeline is harmless, but don't spend engineering effort making them fold-safe.

---

## 3. Feature Engineering & Preprocessing Critique (Add / Modify / Drop)

Paired Δ on `cv_clean`, 5×10, `drop2` training. Negative means better.

| Block / feature | Verdict | Evidence |
|---|---|---|
| **A** `LotFrontage` ridge/median by `Neighborhood` | **Modify → global median + `_isna` flag, or drop** | Global median + flag: −0.6e-4 / −0.8e-4 (5/5) vs. neighborhood median. Dropping it: −1.3e-4 Ridge (5/5). Corr with log price 0.36 vs. 0.40 for `log LotArea`. 52% of `CulDSac` rows are NA, so the flag mostly re-encodes `LotConfig`. |
| **A** `MSZoning` and partial-NA imputers | **Keep as deterministic rules, no ablation** | CV-blind (B7) |
| **B** `TotalSF`, `TotalBath`, `TotalPorchSF` | **Keep** | Part of the base design |
| **B** `TotalFinSF` | **Modify → add `BsmtGLQ_SF`** (finished area of GLQ grade only) | Corr of `log1p(area)` with log price: **GLQ +0.454**, ALQ −0.05, BLQ −0.13, Rec −0.13, LwQ −0.08. `TotalFinSF` lumps opposite signals together. Removing `BsmtGLQ_SF`: **+2.3e-4 / +1.6e-4 (0/5)**. |
| **C** ratios (`AvgRoomSF`, `LotCoverage`, `SecondFlrRatio`, …) | **Keep (highest-value block)** | **−4.6e-4 Ridge / −9.7e-4 Lasso (5/5)** |
| **D** `AgeAtSale`, `YearsSinceRemod`, `IsRemodeled` | **Keep, with the floor fix (B2)** | — |
| **D** `EffectiveAge`, `MoSold` sin/cos, `IsNewBuild`, `GarageAgeGap` | **Drop** | Group: **+1.9e-4 / +1.8e-4 (0/5)**. `EffectiveAge` is an exact linear combination of the two ages. Month signal is tiny (corr −0.057 / +0.024). |
| **E** `Qual × log(TotalSF)`, `Qual × log(GrLivArea)` | **Keep** | **−3.9e-4 / −4.3e-4 (5/5)** |
| **E** `OverallGrade` + score sums | **Keep, low priority** | −1.0e-4 / −2.5e-4 (5/5). This contradicts my prior concern: `OverallGrade` has weak marginal corr (0.61 vs. 0.82 for `OverallQual`) yet still adds a little given `Qual` and `Cond`. |
| **E** presence flags (`Has2ndFlr`, `HasBsmt`, `HasGarage`, `HasMasVnr`, porch/deck, `HasFireplace`) | **Keep** | They model the jump at zero for `log1p` areas |
| **E** `IsNormalSale`, `IsPartialSale` | **Drop** | Exact duplicates of the `SaleCondition` one-hot: +0.5e-4 Ridge (0/5), 0.0 Lasso. `SaleType=New` ⇒ `Partial` in 122 of 122 rows. |
| **F** neighborhood-relative size and quality | **Drop for linear; at most one tree-only ablation** | In log space they are *exactly* inside the span of [log feature, `Neighborhood` one-hot] (projection residual ≈ 1e-14) |
| **F** smoothed TE (`Neighborhood`, `MSSubClass`) | **Drop for linear**; CatBoost does it natively; optional for LGBM/XGB | B6 |
| **G** Yeo-Johnson on \|skew\| > 0.75 + `RobustScaler` | **Replace** | B3 |
| Non-monotone ordinals | **Modify → one-hot** (linear branch) | B4 |
| `Condition1/2`, `Exterior1st/2nd` pairs | **Modify → union multi-hot** (e.g. `NearArtery` = Artery/Feedr, `NearRail` = RR*, `NearPositive` = Pos*) | `Condition2` ≠ Norm in only 15 rows per split; one-hot pruning removes most of it. *Not measured: low priority.* |
| Clipping test features to the train range | **Don't use as a blanket rule** | **+1.1e-4 (0/5)** on normal rows, and it only moves Ridge's `2550` prediction from $801k to $676k |
| Giant-`LotArea` train rows (7 rows above the test max of 56,600) | **No action** | `log1p` tames them; blend out-of-fold (OOF) errors range from −0.20 to +0.09, except `1299` |

**Combined:** the trap-fixed set (B + C + E + presence flags + `BsmtGLQ_SF` + floor fix + selective one-hot + whitelist log/std + simple `LotFrontage` + sparse columns kept) gives Ridge **0.11119** and Lasso **0.10915** `cv_clean`. The plan's full set as written gives 0.11150 and 0.10983.

---

## 4. Validation, Outlier (`Id 2550`) & Model/Ensemble Recommendations

### 4.1 CV design
- Ten-fold with 10 stratification bins is fine. Keep the frozen `folds.csv`.
- **The noise floor is larger than most effects.** The sd of `cv_clean` across repeats is **0.00046** (Ridge) and **0.00062** (Lasso), while most feature effects are 1–5e-4.
- Paired deltas, however, are very stable (many 5/5 wins at the 1e-4 level).
- **Decision rule:** accept a change only if the paired mean Δ ≤ −1e-4 **and** it wins ≥ 4/5 repeats; otherwise keep the simpler option.
- **Never compare unpaired scores from different seeds.**

### 4.2 `cv_full` vs. `cv_clean`: why optimizing either one alone misleads
- `cv_full − cv_clean ≈ 0.013` for Ridge (0.1247 vs. 0.1118), driven by two rows with log errors of about +1.3 to +1.7.
- **The two metrics pull feature choices in opposite directions:**

  | Linear design | `cv_clean` | `cv_full` |
  |---|---|---|
  | Base | 0.1118 | 0.1247 |
  | Plan as written | better (−3e-4) | **+0.0043 worse** |
  | Trap-fixed | better (−6e-4) | +0.0020 worse |

  Ratios and quality × size interactions extrapolate harder on the giant houses.
- They also disagree on outlier treatment. LightGBM trained with all rows (`keep_all`) scores **0.1192 `cv_full`** but 0.1156 `cv_clean`. Trained `drop2`, it scores 0.1220 `cv_full` but **0.1131 `cv_clean`**.
- **Recommendation:**
  - Select features, hyperparameters and blend weights on **`cv_clean`**.
  - Report `err1299` / `err524` as a separate component.
  - Handle the giant-house regime with **one explicit decision** (§4.3).
  - Delete the plan's Phase 4 requirement to beat every model on *both* metrics.

### 4.3 Outlier treatment and the `Id 2550` decision

**Training treatment: use `drop2` and delete the three-arm ablation.**
- Dropping the two rows from training improves `cv_clean` for almost every family: Ridge −2.5e-3, Lasso −2.7e-3, LightGBM −2.5e-3, XGB −1.5e-3, KernelRidge −2.0e-3, SVR −0.3e-3.
- `HuberRegressor` is unchanged (0.1142 vs. 0.1141) and remains about 3e-4 worse than Lasso, so the "robust_loss" arm adds nothing.

**Why `2550` is almost certainly another twin.**
- Its profile matches `1299`/`524`: Edwards, `New`/`Partial`, `OverallQual` 10, built 2007–08, sold before or at completion, over 4,500 SF, lot of 39–64k SF.
- In train, the only partial sales over 3,000 SF are `524` ($184,750) and `1299` ($160,000), both Edwards, plus `799` (NridgHt, 3,140 SF, $485k).
- Excluding the two outliers, no other Edwards sale tops $320k or 2,201 SF.
- It also extrapolates beyond everything in train after `drop2`:

  | Feature | `Id 2550` | Train max (after `drop2`) |
  |---|---|---|
  | `TotalBsmtSF` | 5,095 | 3,206 |
  | `GrLivArea` | 5,095 | 4,476 |
  | `BsmtFinSF1` | 4,010 | 2,188 |
  | `TotRmsAbvGrd` | 15 | 14 |
  | `MiscVal` | 17,000 | 15,500 |

- **External context (your call under the brief's no-label-leakage rule):** De Cock's dataset documentation (`jse.amstat.org/v19n3/decock/DataDocumentation.txt`) says *"There are 5 observations that an instructor may wish to remove from the data set"* and recommends *"removing any houses with more than 4000 square feet."* It describes three of the five as partial sales that are true outliers, with prices that likely don't reflect market value, and the other two as very large houses priced appropriately.
  - Train holds four of those five houses: `1299` and `524` (Partial), plus `692` (Normal) and `1183` (Abnorml), both priced normally.
  - The fifth, `2550`, is a partial sale, so it is almost certainly the third outlier.
  - The documentation gives no prices, and the train-only evidence points the same way on its own.

**What each model predicts for `2550` (untuned, fit on all of train):**

| Model | `keep_all` | `drop2` | `drop2` + clip to train range |
|---|---|---|---|
| Ridge | $624k | **$801k** | $676k |
| Lasso / ElasticNet | $603k / $605k | $794k / $795k | $669k |
| `HuberRegressor` | $707k | $734k | — |
| SVR (RBF) | $824k | **$878k** | $728k |
| KernelRidge (poly) | $656k | $810k | — |
| LightGBM | **$241k** | $575k | — |
| XGBoost | **$223k** | $567k | — |
| ExtraTrees | — | $581k | — |
| Blend Lasso + SVR + LGBM | — | **$737k** | — |
| **Twin rule** (mean log price of the training twins) | **$172k** | | |

Trees trained with all rows put `2550` in the same leaf region as its twins (about $220k–240k), a data-driven confirmation of the twin rule.

**What a wrong call costs.** The log gap between the blend ($737k) and the twin rule ($172k) is **1.456**. Taking a base RMSLE of about 0.107:

| Choice | Cost if wrong (full test, 1,459 rows) | Cost if wrong (scored half, ≈ 730 rows) |
|---|---|---|
| Pick one end (blend or twin) | **+0.0066** | **+0.013** |
| Log-midpoint (≈ $356k) | **+0.0017** | **+0.0033** |

**Policy (decide before looking at the LB):**
1. Train all main models `drop2`; this is best for the 1,457 normal test rows.
2. Apply the **twin rule** to rows matching `Neighborhood == "Edwards" & SaleCondition == "Partial" & GrLivArea > 4000`. Exactly `1299`, `524` and `2550` match. Predict the mean log price of the matching *training-fold* rows.
   - In CV this takes the blend's `cv_full` from 0.1196 to 0.1073 (residuals ±0.14).
   - **Caveat:** this is n = 2, and the rule was designed after seeing those rows. It shows the twins agree with each other, not that the rule generalizes.
3. Use the two final-submission slots as **A = twin rule** and **B = log-midpoint hedge**. Do not iterate on the LB beyond this single, pre-registered binary choice.
4. Do not rely on clipping, winsorization or robust losses to "fix" `2550`. They move it only a little ($801k → $676k) and cost +1.1e-4 on normal rows.

### 4.4 Other leverage rows (checked; low priority)
- **Distressed low-price sales** (`31`, `633`, `496`, `463`, `969`, `917`) are the next-largest OOF errors (+0.53 to +0.82). The plan is right to **keep them**, since the same sale conditions appear in test.
- **Partial sales overpredicted:** `1325` and `589` (+0.66 / +0.57). There is no actionable pattern.
- **Giant lots** (`250`, `314`, `336`, `452`, `707`, `1397`): OOF errors are within ±0.2. No action needed.
- **Test rows modestly beyond the train range** (audit them in Phase 4; don't auto-clip):

  | `Id` | Out-of-range values |
  |---|---|
  | `2189` | `1stFlrSF` 3,820 |
  | `1829` | `GarageCars` 5 |
  | `2072` | `GarageArea` 1,488 |
  | `2607` | `WoodDeckSF` 1,424 |
  | `2504` | `EnclosedPorch` 1,012, plus a pool |
  | `1786` | `LowQualFinSF` 1,064 |
  | `2711` | `PoolArea` 800, `Fireplaces` 4 |
  | `1620`, `1862`, `1863`, `1864` | `FullBath` 4 |

  The blend's top predictions after `2550` are all ≤ $520k.

### 4.5 Model zoo: the sharpest minimal-but-diverse core

`drop2` training, seed-42 10-fold:

| Model | `cv_clean` | Notes |
|---|---|---|
| Lasso (α = 4e-4) | **0.1110** | Keep |
| SVR (RBF, C = 10, γ = 3e-4) | **0.1110** | Keep; correlation with Lasso 0.94 |
| XGBoost (depth 3) | 0.1122 | Keep one GBDT; correlation with LGBM **0.963** |
| Ridge | 0.1124 | Drop; correlation with Lasso **0.984** |
| ElasticNet | 0.1110 | Drop; ≈ identical to Lasso |
| LightGBM (8 leaves) | 0.1131 | Interchangeable with XGB |
| `HuberRegressor` | 0.1141 | Drop: redundant under `drop2`, and slowest of the linear models (82 s per 22 fits) |
| KernelRidge (poly) | 0.1144 | Drop: worse than and overlapping with SVR |
| ExtraTrees | 0.1308 | Drop: adding it *hurts* the blend (0.1073 → 0.1082) |
| CatBoost | **not measured** | Didn't finish 22 fits in more than 30 minutes in this untuned configuration (2,500 iterations, 22 categorical features) on this machine |

- **Diversity is linear vs. trees.** Residual correlations between the linear and GBDT families are **0.85–0.87**; within a family they are 0.94–0.98.
- The plan's pruning threshold of r > 0.995 would prune nothing. Use about **0.97–0.98**.
- **Recommended core:** Lasso (or ElasticNet) + SVR + one GBDT. Add CatBoost only if a time-boxed run beats XGB/LGBM on paired `cv_clean`.
- **TabPFN:** an optional, time-boxed Phase-4 diversity candidate. Keep it only if it earns blend weight; it adds a torch and model-weights dependency.
- **MLP/ResNet:** skip at n = 1,460.
- **RF/ExtraTrees:** skip (measured above).

### 4.6 Tuning
- **Linear models:** `RidgeCV` / `LassoCV` / `ElasticNetCV`. A closed-form or path search over α is enough; Optuna is unnecessary.
- **SVR:** a 3×3×2 grid over C, γ and ε.
- **GBDTs:** at most about 30 Optuna trials over 4–5 parameters, **on 5-fold during search and confirmed on disjoint seeds** (B8). Or keep known-good shallow configs.
- **Budget check:** the plan's 9 models × 50–80 trials × 10 folds is about **4,500–7,200 fits**. CatBoost alone would be ≥ 500 fits at more than a minute each on this machine. The expected gain over sensible defaults is about 1–3e-4, which is inside selection noise.

### 4.7 Blending and post-processing

| Blend (`drop2`, `cv_clean`) | Score |
|---|---|
| Equal weights: Lasso + SVR + XGB | **0.10692** |
| Equal weights: Lasso + SVR + LGBM + XGB | 0.10699 |
| Equal weights: Lasso + SVR + LGBM | 0.10726 |
| Equal weights: Lasso + LGBM | 0.10764 |
| Equal weights: Lasso + SVR | 0.10921 |
| NNLS, in-sample (0.31 Lasso / 0.28 SVR / 0.31 XGB / 0.10 LGBM) | 0.10682 |
| NNLS, nested | 0.10734 |

- **Recommendation:** equal weights (or simplex weights rounded to simple fractions) over 3–4 models.
  - Skip the Ridge meta-learner and the stacking layer.
  - Run the nested-NNLS check **once** as a sanity test, not as a selection loop.
- **Post-processing: don't.**
  - No quantile "stretching" or multiplying low/high predictions by constants (a common public-kernel trick that overfits the LB).
  - No smearing, and no per-row overrides other than the single pre-registered `2550` policy.
  - Keep blending in log space (the plan is right).

---

## 5. Scope & Simplicity Cuts (concrete edits to `IMPLEMENTATION_PLAN.md`)

1. **§1.2 Zero Leakage:** rewrite as "fold-fit only label-dependent steps (TE, residual/Cook's-D weights, y-based outlier rules, hyperparameters, blend weights). Unsupervised imputers and transforms may be fit on train+test X."
2. **§1.3 Dual CV:** make `cv_clean` the single selection metric and log `err1299`/`err524` as a separate component. Remove "`cv_full` = honest leaderboard proxy" and replace it with the decomposition: LB MSE ≈ (1,458 · normal-row MSE + `2550` squared error) / 1,459.
3. **§1.4 Ablation Discipline:** replace "keep if it improves" with the paired rule (Δ ≤ −1e-4 and ≥ 4/5 wins).
4. **Milestones:** restate in `cv_clean` using the measured untuned baselines (Lasso 0.1110 → fixed features 0.1092 → equal blend 0.1069) and set goals relative to them.
5. **Phase 0:** keep the safe loader, `folds.csv` and the submission verifier. Replace the pytest suite with inline assertions in `io.py`.
6. **Phase 1:** specify `GarageYrBlt` NA = `YearBuilt` (B1) and the 1950 remodel floor (B2). Use the B4 encoding. Use Lasso and XGB (or LGBM) as baselines.
7. **Phase 2:** collapse the 7 blocks into **two** ablation steps:
   - (i) core = B + C + E + fixed D + `BsmtGLQ_SF` + presence flags, measured against the base;
   - (ii) optional tree-only Block F.

   Delete:
   - Block G;
   - the Block D extras;
   - the sale flags;
   - `LotFrontage` regression;
   - linear-branch TE;
   - per-row test imputers as "ablations" (make them deterministic rules).
8. **Phase 3:**
   - Delete the three-arm outlier ablation and use `drop2` plus the §4.3 policy.
   - Cut the zoo to Lasso/ElasticNet + SVR + one GBDT, with CatBoost optional and time-boxed.
   - Drop Ridge, Huber, KernelRidge and the second GBDT.
   - Use CV-path estimators and small grids instead of 50–80 Optuna trials per model.
   - Set Huber δ correctly if a robust GBDT survives (B5).
9. **Phase 4:**
   - Use an equal-weight blend with a one-time nested-NNLS sanity check.
   - Set the residual-correlation pruning threshold to about 0.97–0.98.
   - Add a `2550` decision record.
10. **Phase 5:** run gates in log space as alerts. Submission plan:
    1. Baseline.
    2. Final blend + twin rule (A).
    3. Final blend + log-midpoint (B).
    4. Select A and B as the two final submissions.
11. **§4 Guardrail table:** change the last row from "explicit `Id 2550` audit + blending Huber & GBDT" to "**pre-registered `2550` policy (twin rule vs. midpoint); blending does not resolve it**". Add rows for B1–B5.
12. **Layout (optional):** merge `cleaning.py` and `features.py`, and fold `ensemble.py` into `build_ensemble.py`. At this size, 3 modules + 3 scripts is enough.

**Net effect:** roughly half the code paths and an order of magnitude fewer model fits. The two decisions that actually move the score, the `2550` policy and a diverse equal-weight blend, become explicit and auditable.

---

### Caveats / not verified
- All numbers come from untuned quick-check models. Tuned scores will be lower, though the ablation signs should hold.
- CatBoost and TabPFN were not measured.
- The CV value of the twin rule rests on n = 2 and should not be read as generalization evidence.
- The cost estimates for `2550` assume RMSLE ≈ 0.107 on the other rows, and the "≈ 730 rows" column assumes half the test set is scored, which I have not confirmed.
