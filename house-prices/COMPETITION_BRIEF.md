# House Prices - Advanced Regression Techniques — Competition Knowledge Brief

**Competition:** [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (`house-prices-advanced-regression-techniques`)  
**Dataset Origin:** Ames, Iowa residential property sales (2006–2010), compiled by Dean De Cock (Truman State University).  
**Workspace:** `C:\Users\o_iseri\Desktop\kaggle\house-prices\`  
**Evidence Sources:** Raw files in `data/raw/` and reproducible EDA outputs from `scripts/eda.py` (`reports/eda_summary.json`, `reports/eda_summary.txt`).

---

## 1. Raw File Inventory & Submission Contract

### Verified Raw Files (`data/raw/`)

| File | Size (bytes) | Line Count | Columns | Key Notes |
| :--- | ---: | ---: | ---: | :--- |
| `train.csv` | 460,676 | 1,461 | 81 | 1,460 rows (`Id` 1–1460), 79 predictors + `Id` + `SalePrice` |
| `test.csv` | 451,405 | 1,460 | 80 | 1,459 rows (`Id` 1461–2919), exact same 79 predictors + `Id` |
| `data_description.txt` | 13,370 | 523 | — | Official schema and category codebook |
| `sample_submission.csv` | 31,939 | 1,460 | 2 | 1,459 prediction rows (`Id` 1461–2919) |

### Integrity & Submission Verification
- **Shapes:** `train` = `(1460, 81)`, `test` = `(1459, 80)`. Only column difference is `SalePrice` (in `train` only).
- **ID Integrity:** Zero duplicate IDs in `train` or `test`; zero train/test ID overlap (`1..1460` vs. `1461..2919`).
- **Submission Contract (`sample_submission.csv`):**
  - Exact columns: `Id` (`int64`), `SalePrice` (`float64`).
  - Exact row count: `1,459`, IDs `1461..2919` in identical order to `test.csv` (`exact_id_match_with_test = True`).
  - Zero missing values; all predictions strictly positive (sample range: `$135,751.32` to `$281,643.98`, mean `$179,183.92`, median `$179,208.67`).

---

## 2. Competition Rules & Evaluation Metric

### Rules Summary
- **Category & Leaderboard:** Getting Started / Playground prediction competition with a rolling leaderboard (no hard end date; awards Knowledge rather than Kaggle Competition medals or ranking points).
- **Submission Limits:** Maximum **10 submissions per day**; up to **2 final submissions** selectable.
- **Team Size:** Maximum **10 members**; one Kaggle account per person; no private sharing outside teams.
- **External Data:** Allowed only if publicly available and equally accessible to everyone at no cost (note: do **not** leak labels from the full public Ames dataset—keep modeling honest for transferable tabular skill).

### Exact Evaluation Metric & Loss Function
- **Kaggle Metric:** Root-Mean-Squared-Error (RMSE) between the logarithm of the predicted value and the logarithm of the observed sales price (**RMSLE**):
  $$\text{RMSLE}(y, \hat{y}) = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\log(1 + \hat{y}_i) - \log(1 + y_i)\right)^2}$$
- **`log(y)` vs. `log1p(y)` Equivalence:** Across all 1,460 training prices (`$34,900`–`$755,000`), $\max_i |\log(1 + y_i) - \log(y_i)| = 2.865 \times 10^{-5}$.
- **Optimal Training Formulation:**
  1. Transform target via $z_i = \log(1 + \text{SalePrice}_i)$ (`np.log1p`).
  2. Train regression models directly with **squared error (MSE / RMSE)** loss on $z_i$ (or robust Huber loss on $z_i$ to resist leverage outliers).
  3. Invert predictions with $\hat{y}_i = \max(0, \exp(\hat{z}_i) - 1)$ (`np.expm1`), and clip any pathological values safely inside plausible positive bounds.
  4. **Bias Check:** Under squared-error minimization in log space, $\hat{z}_i = \mathbb{E}[\log(1+y)\mid x_i]$ is already the Bayes-optimal point estimator for RMSLE—do **not** apply a $+\frac{1}{2}\sigma^2$ smearing correction (that optimizes raw RMSE, which *hurts* RMSLE).

---

## 3. Full Feature Taxonomy & Ordinal Mappings (All 79 Predictors)

### Schema & Spelling Discrepancies (`data_description.txt` vs. CSV)
Catching these before writing encoders avoids silent `NaN` bugs:
- **Header renames:** `data_description.txt` calls `BedroomAbvGr` → `Bedroom` and `KitchenAbvGr` → `Kitchen`.
- **Category spelling mismatches in CSVs vs. `data_description.txt`:**
  - `MSZoning`: CSV has `"C (all)"` (description lists `"C"`); `"A"`, `"I"`, `"RP"` never occur.
  - `Neighborhood`: CSV has `"NAmes"` (description lists `"Names"`).
  - `BldgType`: CSV has `"2fmCon"`, `"Duplex"`, `"Twnhs"` (description lists `"2FmCon"`, `"Duplx"`, `"TwnhsI"`).
  - `Exterior2nd`: CSV has `"Brk Cmn"`, `"CmentBd"`, `"Wd Shng"` (while `Exterior1st` uses `"BrkComm"`, `"CemntBd"`, `"WdShing"`!). **Canonicalize `Exterior2nd` to match `Exterior1st` before comparing or combining exterior materials.**
- **Documented codes absent from both `train` and `test`:** `Utilities` (`ELO`, `NoSewr`), `Condition2` (`RRNe`), `Exterior1st` (`Other`, `PreCast`), `Exterior2nd` (`PreCast`), `MasVnrType` (`CBlock`), `ExterQual` (`Po`), `BsmtQual` (`Po`), `BsmtCond` (`Ex`), `KitchenQual` (`Po`), `Functional` (`Sal`), `PoolQC` (`TA`), `MiscFeature` (`Elev`), `SaleType` (`VWD`).

### Complete 5-Class Taxonomy (79 Predictors)

| Class | Count | Columns |
| :--- | ---: | :--- |
| **1. Continuous numeric** | 2 | `LotFrontage` (linear ft; float due to NAs), `MiscVal` (USD value) |
| **2. Discrete count, year, or area numeric** | 29 | **Areas (17, integer SF):** `LotArea`, `MasVnrArea`, `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `1stFlrSF`, `2ndFlrSF`, `LowQualFinSF`, `GrLivArea`, `GarageArea`, `WoodDeckSF`, `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, `ScreenPorch`, `PoolArea`<br>**Counts (9):** `BsmtFullBath`, `BsmtHalfBath`, `FullBath`, `HalfBath`, `BedroomAbvGr`, `KitchenAbvGr`, `TotRmsAbvGrd`, `Fireplaces`, `GarageCars`<br>**Years (3):** `YearBuilt`, `YearRemodAdd`, `GarageYrBlt` |
| **3. Numeric codes representing categoricals** | 3 | `MSSubClass` (dwelling type code `20`–`190`; cast to string), `MoSold` (`1`–`12`; seasonal/cyclical), `YrSold` (`2006`–`2010`; market-year regime + age arithmetic) |
| **4. True ordinal categoricals** | 22 | **Integer-coded (2):** `OverallQual` (`1`–`10`), `OverallCond` (`1`–`10`)<br>**String-coded (20):** `LotShape`, `Utilities`, `LandSlope`, `ExterQual`, `ExterCond`, `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinType2`, `HeatingQC`, `KitchenQual`, `Functional`, `FireplaceQu`, `GarageFinish`, `GarageQual`, `GarageCond`, `PavedDrive`, `PoolQC`, `Fence` |
| **5. Nominal categoricals** | 23 | `MSZoning`, `Street` *(binary)*, `Alley`, `LandContour`, `LotConfig`, `Neighborhood`, `Condition1`, `Condition2`, `BldgType`, `HouseStyle`, `RoofStyle`, `RoofMatl`, `Exterior1st`, `Exterior2nd`, `MasVnrType`, `Foundation`, `Heating`, `CentralAir` *(binary)*, `Electrical` *(ordered except `Mix`)*, `GarageType`, `MiscFeature`, `SaleType`, `SaleCondition` |

*Note:* The 17 area features in Class 2 are physically continuous square-foot measurements stored as integers in Ames assessor records. Total = `2 + 29 + 3 + 22 + 23 = 79` predictors.

### Exact Ordinal Mappings Table (Extracted from `data_description.txt`)

| Feature | Exact Rank Order (Lowest → Highest) | Structural `NA` = `0`? | Notes |
| :--- | :--- | :---: | :--- |
| `OverallQual` | `1 < 2 < 3 < 4 < 5 < 6 < 7 < 8 < 9 < 10` | No | Already integer (`1`=Very Poor … `10`=Very Excellent) |
| `OverallCond` | `1 < 2 < 3 < 4 < 5 < 6 < 7 < 8 < 9 < 10` | No | Already integer (observed max is `9` in both splits) |
| `LotShape` | `IR3 (1) < IR2 (2) < IR1 (3) < Reg (4)` | No | Regularity of lot geometry |
| `Utilities` | `ELO (1) < NoSeWa (2) < NoSewr (3) < AllPub (4)` | No | Near-constant (`99.93%` `AllPub` in train; drop candidate) |
| `LandSlope` | `Sev (1) < Mod (2) < Gtl (3)` | No | Severity of lot slope |
| `ExterQual` | `Po (1) < Fa (2) < TA (3) < Gd (4) < Ex (5)` | No | `Po` absent in train & test |
| `ExterCond` | `Po (1) < Fa (2) < TA (3) < Gd (4) < Ex (5)` | No | All 5 levels observed |
| `BsmtQual` | `NA (0) < Po (1) < Fa (2) < TA (3) < Gd (4) < Ex (5)` | Yes | Basement ceiling height (`Po` absent) |
| `BsmtCond` | `NA (0) < Po (1) < Fa (2) < TA (3) < Gd (4) < Ex (5)` | Yes | Basement condition (`Ex` absent) |
| `BsmtExposure` | `NA (0) < No (1) < Mn (2) < Av (3) < Gd (4)` | Yes | Walkout / garden-level daylight exposure |
| `BsmtFinType1` | `NA (0) < Unf (1) < LwQ (2) < Rec (3) < BLQ (4) < ALQ (5) < GLQ (6)` | Yes | Primary basement finish rating |
| `BsmtFinType2` | `NA (0) < Unf (1) < LwQ (2) < Rec (3) < BLQ (4) < ALQ (5) < GLQ (6)` | Yes | Secondary basement finish rating |
| `HeatingQC` | `Po (1) < Fa (2) < TA (3) < Gd (4) < Ex (5)` | No | Heating quality & condition |
| `KitchenQual` | `Po (1) < Fa (2) < TA (3) < Gd (4) < Ex (5)` | No | `Po` absent; 1 missing in `test` (`Id 1556`) |
| `Functional` | `Sal (1) < Sev (2) < Maj2 (3) < Maj1 (4) < Mod (5) < Min2 (6) < Min1 (7) < Typ (8)` | No | `Sal` absent; 2 missing in `test` (`Id 2217, 2474`) |
| `FireplaceQu` | `NA (0) < Po (1) < Fa (2) < TA (3) < Gd (4) < Ex (5)` | Yes | Fireplace quality |
| `GarageFinish` | `NA (0) < Unf (1) < RFn (2) < Fin (3)` | Yes | Garage interior finish |
| `GarageQual` | `NA (0) < Po (1) < Fa (2) < TA (3) < Gd (4) < Ex (5)` | Yes | Garage quality (`Ex` in train only) |
| `GarageCond` | `NA (0) < Po (1) < Fa (2) < TA (3) < Gd (4) < Ex (5)` | Yes | Garage condition |
| `PavedDrive` | `N (1) < P (2) < Y (3)` | No | Driveway paving (`Dirt/Gravel < Partial < Paved`) |
| `PoolQC` | `NA (0) < Fa (1) < TA (2) < Gd (3) < Ex (4)` | Yes | `Po` not defined; `TA` absent; `Fa` in train only |
| `Fence` | `NA (0) < MnWw (1) < GdWo (2) < MnPrv (3) < GdPrv (4)` | Yes | Partially ordered (Wood vs. Privacy); test one-hot too |

---

## 4. Missingness Audit & `NA`-Handling Rules

### Critical Loader Trap: Literal `"None"` vs. `"NA"` in `MasVnrType`
In raw CSV text, `MasVnrType` uses literal `"None"` to mean "no masonry veneer" (**864 rows in train, 878 rows in test**) and literal `"NA"` for genuinely missing values (**8 rows in train, 16 rows in test**). Default `pandas.read_csv()` silently coerces `"None"` to `NaN`, destroying this distinction! **Always load CSVs with `keep_default_na=False, na_values=["NA", ""]`.**

### Structural `NA` ("Feature Absent") vs. Genuine Missing Data

| Column | Train `NA` (Struct / True) | Test `NA` (Struct / True) | Missing Split Scope | Recommended Handling Rule |
| :--- | ---: | ---: | :--- | :--- |
| `PoolQC` | 1,453 (1,453 / 0) | 1,456 (1,453 / **3**) | Both | `NA` → `"None"` (`0`) when `PoolArea==0`; for test `Id 2421, 2504, 2600` (`PoolArea>0`), impute via `OverallQual`-conditioned mode (e.g., `Gd`/`Fa`) |
| `MiscFeature` | 1,406 (1,406 / 0) | 1,408 (1,407 / **1**) | Both | `NA` → `"None"` when `MiscVal==0`; test `Id 2550` has `MiscVal=17000` (impute `"Gar2"`/`"Othr"` or flag) |
| `Alley` | 1,369 (1,369 / 0) | 1,352 (1,352 / 0) | Both | Structural `NA` → `"None"` (no alley access) |
| `Fence` | 1,179 (1,179 / 0) | 1,169 (1,169 / 0) | Both | Structural `NA` → `"None"` (`0`) |
| `FireplaceQu` | 690 (690 / 0) | 730 (730 / 0) | Both | Structural `NA` → `"None"` (`0`); 100% consistent with `Fireplaces==0` |
| `LotFrontage` | 259 (0 / **259**) | 227 (0 / **227**) | Both | **Genuine missing (17.7% train, 15.6% test).** Impute inside CV folds via `Neighborhood` median or ridge regression on `sqrt(LotArea) + LotConfig + Neighborhood` + add `LotFrontage_isna` indicator |
| `GarageType` | 81 (81 / 0) | 76 (76 / 0) | Both | Structural `NA` → `"None"` (no garage) |
| `GarageFinish`, `GarageQual`, `GarageCond` | 81 (81 / 0) | 78 (76 / **2**) | Both | Structural `NA` → `"None"` (`0`) when `GarageType==NA`; impute mode for test `Id 2127` (`Detchd`, 360 SF, 1 car) and inspect `Id 2577` (has `GarageType="Detchd"` only, all other garage fields `NA` → likely no garage or impute `Detchd` medians/modes—verify via CV) |
| `GarageYrBlt` | 81 (81 / 0) | 78 (76 / **2**) | Both | Structural `NA` when no garage: create `HasGarage` flag and impute `0` (for trees) or `YearBuilt` (for age-gap/linear models); fix test `Id 2593` (`2207 → 2007`) |
| `BsmtQual` | 37 (37 / 0) | 44 (42 / **2**) | Both | Structural `NA` → `"None"` (`0`) when `TotalBsmtSF==0`; genuine missing in test `Id 2218, 2219` (have basement SF `173, 356` → impute mode/condition-matched `TA`/`Fa`) |
| `BsmtCond` | 37 (37 / 0) | 45 (42 / **3**) | Both | Structural `NA` → `"None"` (`0`) when `TotalBsmtSF==0`; genuine missing in test `Id 2041, 2186, 2525` → impute `"TA"` |
| `BsmtExposure` | 38 (37 / **1**) | 44 (42 / **2**) | Both | Structural `NA` → `"None"` (`0`) when `TotalBsmtSF==0`; genuine missing in train `Id 949` and test `Id 1488, 2349` → impute `"No"` |
| `BsmtFinType1` | 37 (37 / 0) | 42 (42 / 0) | Both | Structural `NA` → `"None"` (`0`) |
| `BsmtFinType2` | 38 (37 / **1**) | 42 (42 / 0) | Both | Structural `NA` → `"None"` (`0`) when `TotalBsmtSF==0`; genuine missing in train `Id 333` (`BsmtFinSF2=479`) → impute `"Unf"`/`"Rec"` |
| `MasVnrType` | 8 (0 / **8**) | 16 (0 / **16**) | Both | Genuine missing (distinct from 864/878 `"None"` rows); test `Id 2611` has `MasVnrArea=198` → impute mode `"BrkFace"`, others `"None"` |
| `MasVnrArea` | 8 (0 / **8**) | 15 (0 / **15**) | Both | Genuine missing; impute `0.0` (consistent with `"None"` veneer mode) |
| `Electrical` | 1 (0 / **1**) | 0 | **Train only** | `Id 1380` (built 2006, `Timber`) → impute `"SBrkr"` (91.4% mode) |
| `MSZoning` | 0 | 4 (0 / **4**) | **Test only** | `Id 1916, 2217, 2251` (`IDOTRR`) and `Id 2905` (`Mitchel`) → impute mode grouped by `Neighborhood` + `MSSubClass` (`RM`/`C (all)` for `IDOTRR`, `RL` for `Mitchel`) |
| `BsmtFullBath`, `BsmtHalfBath` | 0 | 2 (2 / 0) | **Test only** | Structural numeric `NA` (`Id 2121, 2189` have no basement) → `0` |
| `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF` | 0 | 1 (1 / 0) | **Test only** | Structural numeric `NA` (`Id 2121` has no basement) → `0.0` |
| `Functional` | 0 | 2 (0 / **2**) | **Test only** | `Id 2217, 2474` → impute `"Typ"` (explicitly instructed by `data_description.txt`: *"Assume typical unless deductions are warranted"*) |
| `Utilities` | 0 | 2 (0 / **2**) | **Test only** | `Id 1916, 1946` → impute `"AllPub"` (99.93% mode; or drop column) |
| `Exterior1st`, `Exterior2nd` | 0 | 1 (0 / **1**) | **Test only** | Both missing on `Id 2152` → impute mode (`"VinylSd"` or neighborhood/era mode) |
| `KitchenQual` | 0 | 1 (0 / **1**) | **Test only** | `Id 1556` → impute `"TA"` (or `OverallQual`-matched mode) |
| `SaleType` | 0 | 1 (0 / **1**) | **Test only** | `Id 2490` → impute `"WD"` (86.8% mode) |
| `GarageCars`, `GarageArea` | 0 | 1 (0 / **1**) | **Test only** | `Id 2577` (`GarageType="Detchd"`, all other garage cols `NA`) → impute `0` or `Detchd` median (test both in CV; also flag row consistency) |

**Pipeline Safety Warning:** **15 columns have missing values ONLY in `test.csv`** (`BsmtFinSF1`, `BsmtFinSF2`, `BsmtFullBath`, `BsmtHalfBath`, `BsmtUnfSF`, `Exterior1st`, `Exterior2nd`, `Functional`, `GarageArea`, `GarageCars`, `KitchenQual`, `MSZoning`, `SaleType`, `TotalBsmtSF`, `Utilities`). Every preprocessing pipeline must impute **all** columns (not just columns with NAs in `train.csv`), otherwise test inference will crash or emit `NaN` predictions.

---

## 5. Target Distribution, Outliers & Confirmed Data Quirks

### Target Distribution (`SalePrice`, $n = 1,460$)
- **Raw `SalePrice`:** min `$34,900`, p01 `$61,816`, p25 `$129,975`, median `$163,000`, mean `$180,921.20`, std `$79,442.50`, p75 `$214,000`, p99 `$442,567`, max `$755,000`. Strongly right-skewed (**skewness = `1.8829`**, **excess kurtosis = `6.5363`**).
- **`log1p(SalePrice)`:** min `10.4603`, median `12.0015`, mean `12.0241`, std `0.3994`, max `13.5345`. Near-Gaussian (**skewness = `0.1213`**, **excess kurtosis = `0.8095`**).

### Confirmed Outliers & High-Leverage Points (with Critical Test Discovery)
1. **Two Extreme Partial-Sale Outliers in `train.csv` (`GrLivArea > 4,000 SF` with low price):**
   - **`Id 1299`:** `GrLivArea=5,642`, `TotalBsmtSF=6,110`, `OverallQual=10`, `Neighborhood=Edwards`, `SaleCondition=Partial`, **`SalePrice=$160,000`** (`std_resid = -9.91`, `Cook's D = 0.2977`).
   - **`Id 524`:** `GrLivArea=4,676`, `TotalBsmtSF=3,138`, `OverallQual=10`, `Neighborhood=Edwards`, `SaleCondition=Partial`, **`SalePrice=$184,750`** (`std_resid = -7.33`, `Cook's D = 0.0925`).
   - Contrast with the other two `> 4,000 SF` training homes—`Id 692` (`4,316 SF`, `NoRidge`, `Normal`, `$755,000`) and `Id 1183` (`4,476 SF`, `NoRidge`, `Abnorml`, `$745,000`)—which follow the expected size–price trend.
2. **CRITICAL TEST COUNTERPART (`Id 2550` in `test.csv`):**
   - `test.csv` contains **one** house with `GrLivArea > 4,000 SF`: **`Id 2550`** (`GrLivArea=5,095`, `TotalBsmtSF=5,095`, `OverallQual=10`, `YearBuilt=2008`, `YearRemodAdd=2009`, `YrSold=2007`, `Neighborhood=Edwards`, `SaleCondition=Partial`, `MiscVal=$17,000`).
   - **Modeling Implication:** `Id 1299` and `Id 524` severely distort linear/ridge slopes on the remaining 99.86% of houses, so removing or strongly downweighting them **inside training folds only** (never from validation folds!) is standard and usually boosts both CV and LB—**however**, because `Id 2550` is their exact Edwards partial-sale twin in `test.csv`, keep an eye on Huber/robust regression models and verify how `Id 2550` is predicted rather than extrapolating wildly above `$1M`.
3. **Secondary Low-Price Distressed Residuals:** `Id 31` (`$40,000`, `std_resid=-5.91`, `Normal`), `Id 633` (`$82,500`, `std_resid=-5.41`, `Family`), `Id 411` (`$60,000`, `std_resid=-5.03`, `Abnorml`), `Id 496` (`$34,900`, `std_resid=-4.99`, `Abnorml`), `Id 813` (`$55,993`, `std_resid=-4.85`, `Alloca`), `Id 969` (`$37,900`, `std_resid=-4.06`, `Abnorml`). Do **not** drop these—`Abnorml`/`Family`/`Alloca` distressed sales also appear in `test.csv` (`SaleCondition` matches closely across splits).

### Confirmed Data Quirks, Anomalies & Categorical/Numeric Risks
- **Impossible / Temporal Anomalies:**
  - `GarageYrBlt = 2207` on test `Id 2593` (`YearBuilt=2006`, `YrSold=2007`) → obvious typo for **`2007`**.
  - `YearRemodAdd < YearBuilt`: 1 test row (`Id 1877`: built `2002`, remod `2001`). Clamp `YearRemodAdd = max(YearRemodAdd, YearBuilt)` or clamp `YearsSinceRemod >= 0`.
  - `YrSold < YearBuilt` / `YrSold < YearRemodAdd`: train `Id 524` (`remod 2008, sold 2007`); test `Id 2296` (`remod 2008, sold 2007`) and `Id 2550` (`built 2008, remod 2009, sold 2007`) — all `Partial` sales of under-construction homes. Clamp age features at `0` rather than letting negatives distort linear models.
  - `GarageYrBlt < YearBuilt`: 9 rows in train, 9 rows in test (e.g., older detached garage retained or assessor entry noise).
- **Exact Accounting Identities Verified (0 Mismatches in Both Splits):**
  - `TotalBsmtSF == BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF` holds for **100%** of non-NA rows in train & test.
  - `GrLivArea == 1stFlrSF + 2ndFlrSF + LowQualFinSF` holds for **100%** of rows in train & test.
- **Cross-Field Inconsistencies:**
  - `MasVnrArea > 0` with `MasVnrType == "None"` or `NA`: 5 train (`Id 625, 774, 1231, 1301, 1335`), 3 test (`Id 1670, 2453, 2611`). Also `MasVnrArea == 0` with non-`None` type: 2 train (`Id 689, 1242`), 1 test (`Id 2320`).
  - `PoolArea > 0` with `PoolQC == NA`: 3 test rows (`Id 2421, 2504, 2600`).
  - `KitchenAbvGr == 0` (1 train `Id 955`, 2 test `Id 2588, 2860`), `BedroomAbvGr == 0` (6 train, 2 test), `FullBath == 0` (9 train, 3 test — all have basement full baths!).
  - `MiscFeature != NA` with `MiscVal == 0`: 2 train (`Id 874, 1201`), 1 test (`Id 2432`).
- **Unseen Test Category:** `MSSubClass == "150"` (1-1/2 story PUD) appears **1 time in `test.csv` and 0 times in `train.csv`**. Ensure one-hot / target / ordinal encoders gracefully handle unseen levels (e.g., `handle_unknown="ignore"` or map `150` near `120`/`160` PUD classes via `BldgType`/`HouseStyle`).
- **Near-Zero-Variance Categoricals ($\ge 95\%$ dominant level in train):** `Utilities` (`99.93%` `AllPub`, **100% of non-NA test is `AllPub`** → prime drop candidate), `Street` (`99.59%`), `PoolQC` (`99.52%`), `Condition2` (`98.97%`), `RoofMatl` (`98.22%`), `Heating` (`97.81%`), `MiscFeature` (`96.30%`).
- **Zero-Inflated & Heavy-Skew Numerics (13 columns $\ge 50\%$ zeros in train):** `PoolArea` (`99.52%` zeros, skew `14.83`), `3SsnPorch` (`98.36%`, skew `10.30`), `LowQualFinSF` (`98.22%`, skew `9.01`), `MiscVal` (`96.44%`, skew `24.48`), `BsmtHalfBath` (`94.38%`), `ScreenPorch` (`92.05%`), `BsmtFinSF2` (`88.56%`), `EnclosedPorch` (`85.75%`), `HalfBath` (`62.53%`), `MasVnrArea` (`59.30%`), `BsmtFullBath` (`58.63%`), `2ndFlrSF` (`56.78%`), `WoodDeckSF` (`52.12%`). Plus non-zero heavy skew in `LotArea` (train skew `12.21`, max `215,245 SF` vs. test max `56,600 SF`) and `LotFrontage` (train skew `2.16`, max `313 ft` vs. test max `200 ft`).

---

## 6. Associations, Collinearity & Train/Test Shift

### Strongest Predictors of `log1p(SalePrice)` (Top 12)
1. `OverallQual`: Pearson `+0.8172`, Spearman `+0.8098`
2. `GrLivArea`: Pearson `+0.7009`, Spearman `+0.7313`
3. `GarageCars`: Pearson `+0.6806`, Spearman `+0.6907`
4. `ExterQual_ord`: Pearson `+0.6788`, Spearman `+0.6840`
5. `KitchenQual_ord`: Pearson `+0.6679`, Spearman `+0.6728`
6. `GarageArea`: Pearson `+0.6509`, Spearman `+0.6494`
7. `BsmtQual_ord`: Pearson `+0.6158`, Spearman `+0.6780`
8. `TotalBsmtSF`: Pearson `+0.6121`, Spearman `+0.6027`
9. `GarageFinish_ord`: Pearson `+0.6049`, Spearman `+0.6340`
10. `1stFlrSF`: Pearson `+0.5970`, Spearman `+0.5754`
11. `FullBath`: Pearson `+0.5948`, Spearman `+0.6360`
12. `YearBuilt`: Pearson `+0.5866`, Spearman `+0.6527`

*(Note: `LotArea` jumps from Pearson `+0.2573` to Spearman `+0.4565`, and `OpenPorchSF` jumps from `+0.3211` to `+0.4776` — strong evidence that `log1p`/Box-Cox transforms unlock major linear signal!)*

### High Collinearity Pairs ($|r| > 0.8$)
- **Raw numerics:** `GarageCars ↔ GarageArea` (`+0.8825`), `YearBuilt ↔ GarageYrBlt` (`+0.8257`), `GrLivArea ↔ TotRmsAbvGrd` (`+0.8255`), `TotalBsmtSF ↔ 1stFlrSF` (`+0.8195`).
- **Including ordinals:** `GarageQual_ord ↔ GarageCond_ord` (`+0.9592`), `PoolArea ↔ PoolQC_ord` (`+0.8999`), `Fireplaces ↔ FireplaceQu_ord` (`+0.8632`).
- **Implication:** Prefer L2/ElasticNet regularization over unregularized OLS, and keep engineered ratios/totals clean (drop exact linear redundancies like `TotalBsmtSF` vs. sum of components only when testing linear stability, or let Ridge/ElasticNet shrink them).

### Train vs. Test Distribution Shift Check
- **Adversarial Validation (5-fold CV, excluding `Id`):**
  - Regularized Logistic Regression ROC-AUC = **`0.5124`**
  - Random Forest ROC-AUC = **`0.5096`**
- **Temporal Split Check (`YrSold`):** Virtually identical across 2006–2010 (`train`: `{2006:314, 2007:329, 2008:304, 2009:338, 2010:175}` vs. `test`: `{2006:305, 2007:363, 2008:318, 2009:309, 2010:164}`, $\chi^2\ p=0.438$).
- **Univariate Shift Tests:** **0** of 36 numeric columns have KS $p < 0.05$; only 4 of 46 categorical columns have marginal $\chi^2\ p \in [0.035, 0.048]$ (`MoSold`, `PavedDrive`, `HouseStyle`, `LandSlope`), entirely consistent with chance under multiple testing (Bonferroni threshold `0.0011`).
- **Verdict:** Train and test are a clean **i.i.d. random split** (`~50/50`) of the Ames housing pool. Standard CV will track Leaderboard RMSLE very reliably once fold hygiene and outlier validation are respected.

---

## 7. Recommended Validation, Modeling Stack & Feature Engineering Plan

### Cross-Validation Scheme
- **Primary CV:** **10-fold Stratified K-Fold** (or 5×10 Repeated Stratified K-Fold for low-variance model selection) stratified on 10–15 quantile bins of `log1p(SalePrice)`.
- **Strict Anti-Leakage Rules:**
  - Fit ALL imputers (including neighborhood-grouped `LotFrontage`), scalers, Box-Cox/Yeo-Johnson transforms, target encodings, and rare-category mergers **inside each training fold only**.
  - If removing extreme outliers (`Id 1299`, `Id 524`), remove them **only from `X_train_fold`**, and report CV RMSLE both on the **full unmodified validation folds** (honest estimate including extreme errors) and on the **non-outlier subset** (stable model-ranking signal).

### Baseline & Diverse Model Stack
Because $n = 1,460$ is small with strong additive log-linear structure plus localized nonlinear interactions, **regularized linear/kernel models routinely match or beat GBDTs alone, and blending both families is decisive**:
1. **Regularized Linear / Kernel Family (on `log1p(SalePrice)`):**
   - `Ridge` / `Lasso` / `ElasticNet` (with `RobustScaler` + Yeo-Johnson/Box-Cox on skewed numerics + ordinal + one-hot encodings).
   - `HuberRegressor` (naturally robust to `Id 1299`/`524` and low-price `Abnorml` residuals).
   - `SVR(kernel="rbf")` or `KernelRidge(kernel="polynomial"/"rbf")`.
2. **Gradient-Boosted Trees Family:**
   - `CatBoostRegressor` (strongest out-of-the-box on small tabular data with high-cardinality nominals like `Neighborhood` and `MSSubClass`).
   - `LightGBM` (heavily regularized: `min_child_samples` 15–30, `colsample_bytree` 0.5–0.7, `learning_rate` 0.01–0.03, `num_leaves` 8–20).
   - `XGBoost` (shallow depth 3–4, `colsample_bytree` 0.5, L1/L2 penalties).
3. **Ensembling:** Out-of-fold constrained Ridge / Non-Negative Least Squares (NNLS) blend on `log1p` predictions across at least 3 distinct model families (linear + kernel + GBDT).

### High-Value Domain Feature Engineering (Residential Building Science)
- **Total Space & Envelope Aggregates:**
  - `TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF` (often the single strongest engineered predictor!)
  - `TotalFinSF = BsmtFinSF1 + BsmtFinSF2 + 1stFlrSF + 2ndFlrSF`
  - `TotalPorchSF = WoodDeckSF + OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch`
  - `TotalBath = FullBath + 0.5 * HalfBath + BsmtFullBath + 0.5 * BsmtHalfBath`
- **Building Geometry, Layout & Density Ratios:**
  - `FinishedBsmtRatio = (BsmtFinSF1 + BsmtFinSF2) / max(1, TotalBsmtSF)`
  - `SecondFlrRatio = 2ndFlrSF / GrLivArea`, `LotCoverage = 1stFlrSF / LotArea`
  - `AvgRoomSF = GrLivArea / TotRmsAbvGrd`, `BathPerBedroom = TotalBath / (BedroomAbvGr + 1)`
  - `GarageSFPerCar = GarageArea / max(1, GarageCars)`
  - `LotFrontageToSqrtArea = LotFrontage / sqrt(LotArea)` (captures corner/cul-de-sac vs. deep narrow lots)
- **Building Lifecycle, Vintage & Retrofit Signals:**
  - `AgeAtSale = max(0, YrSold - YearBuilt)`, `YearsSinceRemod = max(0, YrSold - YearRemodAdd)`
  - `IsRemodeled = int(YearRemodAdd > YearBuilt)`, `IsNewBuild = int(YearBuilt >= YrSold - 1)`
  - `EffectiveAge = 0.5 * AgeAtSale + 0.5 * YearsSinceRemod`
  - `GarageBuiltAfterHouse = GarageYrBlt - YearBuilt` (after fixing `2207 → 2007`)
  - Cyclical seasonality: `sin(2π·MoSold/12)`, `cos(2π·MoSold/12)`
- **Quality × Scale Interactions & Presence Flags:**
  - `OverallGrade = OverallQual * OverallCond`, `Qual_x_TotalSF = OverallQual * log1p(TotalSF)`, `Qual_x_GrLivArea = OverallQual * log1p(GrLivArea)`
  - Composite quality sums: `ExterScore = ExterQual_ord + ExterCond_ord`, `BsmtScore = BsmtQual_ord + BsmtCond_ord + BsmtExposure_ord`, `GarageScore = GarageQual_ord + GarageCond_ord + GarageFinish_ord`
  - Binary presence indicators for zero-inflated amenities: `HasBsmt`, `Has2ndFlr`, `HasGarage`, `HasFireplace`, `HasPool`, `HasMasVnr`, `HasPorch`, `IsNormalSale`, `IsPartialSale`, `HasDualExterior = int(Exterior1st != Exterior2nd_canonical)`.
- **Neighborhood-Relative Context (Leak-Free):**
  - Relative home size vs. neighborhood median (`GrLivArea / Nbhd_median_GrLivArea`, `TotalSF / Nbhd_median_TotalSF`) and relative quality (`OverallQual - Nbhd_mean_OverallQual`), plus fold-safe smoothed out-of-fold target encoding of `Neighborhood` and `MSSubClass`.
- **Linear-Model Conditioning:**
  - Apply `np.log1p` (or fold-fit Yeo-Johnson) to skewed positive numerics (`|skew| > 0.75`), canonicalize `Exterior2nd` spelling codes, and drop near-constant `Utilities`.
