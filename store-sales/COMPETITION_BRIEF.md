# Competition Brief — Store Sales: Time Series Forecasting

**Competition:** [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) (`store-sales-time-series-forecasting`)  
**Workspace:** `C:\Users\o_iseri\Desktop\kaggle\store-sales\`  
**Evidence Base:** Reproducible EDA via [`scripts/eda.py`](scripts/eda.py) -> [`reports/eda_summary.json`](reports/eda_summary.json) & [`reports/eda_summary.txt`](reports/eda_summary.txt)

---

## 1. Charter, Metric & Submission Contract

- **Task:** 16-day panel forecast (`2017-08-16` through `2017-08-31`) of unit/weight `sales` across **54 stores × 33 product families** (`1,782` series × `16` days = `28,512` test rows).
- **Evaluation Metric:** Root Mean Squared Logarithmic Error (**RMSLE**):
  $$\text{RMSLE} = \sqrt{\frac{1}{N}\sum_{i=1}^N \left(\log(1 + \max(\hat{y}_i, 0)) - \log(1 + y_i)\right)^2}$$
  Training directly on `z = log1p(sales)` under MSE/RMSE (and inverting via `expm1`, clipped at `>= 0`) aligns model optimization with the exact competition metric.
- **Leaderboard & Rules:** Ongoing Kaggle *Getting Started* rolling leaderboard (entire test set scored on Public LB), **5 submissions/day**, up to **2 final submissions** selected.
- **Submission Contract (`sample_submission.csv`):**
  - Exact shape: `28,512` rows, columns `["id", "sales"]`.
  - Exact `id` alignment: `3,000,888..3,029,399`, `sample_submission["id"].equals(test["id"]) == True`.
  - Must contain finite, non-negative values (`sales >= 0.0`).
- **Compute Environment:**
  - Local workstation: Windows, 20 logical CPUs, 63.5 GB RAM, NVIDIA RTX A400 (4 GB VRAM); Python `3.11.18` managed via `uv` (`.venv/`).
  - Speed HPC cluster (`speed-submit*`): `sbatch -t 7-00:00:00` compute nodes only; **strict zero compute on login nodes**.

---

## 2. Table Schemas, Join Keys & Test-Time Availability Matrix

First-pass `keep_default_na=False` audit confirmed zero unexpected `"NA"`, `"NaN"`, `"null"`, or `"None"` strings across all 7 CSVs; the only empty values are `43` blank `dcoilwtico` cells in `oil.csv`.

| File | Size (B) | Rows | Columns | Date Span | Test-Time Availability & Leakage Rule |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `train.csv` | 121,800,373 | 3,000,888 | `id, date, store_nbr, family, sales, onpromotion` | `2013-01-01..2017-08-15` (1,684 dates) | Historical `sales` strictly `<= t0` (origin); `lag >= h` (`1..16`). |
| `test.csv` | 1,022,269 | 28,512 | `id, date, store_nbr, family, onpromotion` | `2017-08-16..2017-08-31` (16 dates) | `onpromotion` known across full 16-day forecast horizon. |
| `sample_submission.csv` | 342,153 | 28,512 | `id, sales` | — | Output contract (`sales` all `0.0`). |
| `stores.csv` | 1,387 | 54 | `store_nbr, city, state, type, cluster` | — | Static metadata; 100% key match (`54` stores, `22` cities, `16` states, types A:9/B:8/C:15/D:18/E:4, clusters 1..17). |
| `oil.csv` | 20,580 | 1,218 | `date, dcoilwtico` | `2013-01-01..2017-08-31` | Known across test horizon (`2017-08-16..31` present on weekdays), but must be imputed **causally** (forward-fill only; no future peeking). |
| `holidays_events.csv` | 22,309 | 350 | `date, type, locale, locale_name, description, transferred` | `2012-03-02..2017-12-26` (312 dates) | Known calendar across full horizon; `31` multi-event dates; 0 unmatched Local cities or Regional states. |
| `transactions.csv` | 1,552,637 | 83,488 | `date, store_nbr, transactions` | `2013-01-01..2017-08-15` (1,682 dates) | **Ends with `train.csv` (`overlaps_test = False`).** Lagged/historical features `<= t0` only; NEVER contemporaneous. |

---

## 3. Confirmed Data Quirks & Domain Findings

### 3.1 Panel Structure, Closures & Zero-Sales Series
- **Key Integrity & Missing Dates:** `0` duplicate `(date, store_nbr, family)` keys in train or test. Every observed date in `train.csv` has exactly `1,782` (`54 × 33`) rows. Exactly **4 calendar dates** are absent from `train.csv`: `2013-12-25`, `2014-12-25`, `2015-12-25`, and `2016-12-25`.
- **New Year's Day Closures:** Almost every store has `sales == 0` on Jan 1 (`mean_log_sales`: `0.1028` in 2014, `0.0603` in 2015, `0.0721` in 2016, `0.0669` in 2017). Only Store 25 recorded positive sales on `2013-01-01`.
- **Late-Opening Stores (8 stores opened after `2013-01-02`):**
  - Store 36 (`2013-05-09`), Store 53 (`2014-05-29`), Store 20 (`2015-02-13`), Store 29 (`2015-03-20`), Store 21 (`2015-07-24`), Store 42 (`2015-08-21`), Store 22 (`2015-10-09`), Store 52 (`2017-04-20`).
- **Temporary Multi-Day Store Closures (`>= 2` consecutive post-opening zero days):**
  - Store 30: `2013-07-08..2013-07-30` (23d)
  - Store 24: `2014-04-14..2014-07-23` (101d)
  - Store 14: `2014-08-04..2014-09-10` (38d)
  - Store 12: `2015-03-30..2015-05-28` (60d)
  - Store 17: `2016-03-22..2016-03-23` (2d)
  - Store 18: `2016-08-15..2016-12-02` (110d — **overlaps August 2016**)
  - Store 25: `2016-08-22..2016-10-26` (66d — **overlaps late August 2016**)
  - Store 43: `2016-11-14..2016-11-17` (4d)
- **All-Zero `(store_nbr, family)` Series (out of `1,782` pairs):**
  - Full train (`2013-01-01..2017-08-15`): `53` pairs (`3` have `onpromotion > 0` in `test.csv`).
  - Year 2017 (`2017-01-01..08-15`): `67` pairs (`14` with `test onpromotion > 0`).
  - Last 180d (`2017-02-17..08-15`): `70` pairs (`15` with `test onpromotion > 0`).
  - Last 90d (`2017-05-18..08-15`): `84` pairs (`18` with `test onpromotion > 0`).
  - Last 30d (`2017-07-17..08-15`): `111` pairs (`25` with `test onpromotion > 0`).
  - Last 16d (`2017-07-31..08-15`): `129` pairs (`25` with `test onpromotion > 0`).
  - *Implication:* Do not naively clamp recent-zero pairs to 0 when `onpromotion > 0` in test.

### 3.2 Target Distribution, Family Structure & Regime Shifts
- **Sales Distribution:** `min = 0.0` (`0` negatives). Overall zero rate `31.295%` (`log_sales_mean = 2.92637`, `std = 2.69512`, `max = 124,717.0` on `2016-05-02` Store 2 `GROCERY I`), dropping to `15.089%` in 2017 (`log_sales_mean = 3.57609`, `std = 2.55049`, median `27.51`, `max = 38,422.625`).
- **Count vs Weight Families:** 24 of 33 families have `100%` integer non-zero sales (`BOOKS`, `BABY CARE`, `BEVERAGES`, `CLEANING`, `DAIRY`, etc.), while 9 families include fractional weights (lowest integer fraction: `MEATS` `0.0075`, `POULTRY` `0.0075`, `PRODUCE` `0.2338`, `DELI` `0.3097`, `PREPARED FOODS` `0.4250`, `SEAFOOD` `0.4408`).
- **2013–2015 Regime Steps vs 2016–2017 Stability:** Aggregate monthly `mean(log1p(sales))` stepped up sharply across 2014–mid-2015 (e.g., `2013-01`: `2.0140`, `2014-08`: `2.2737`, `2015-05`: `2.7438` -> `2015-06`: `3.2136`), then stabilized across 2016 (`3.3151..3.6550`) and 2017 (`3.4461..3.6470`, August `1..15` `2017-08`: `3.6291`).

### 3.3 Exogenous Signals (`onpromotion`, `oil`, `holidays_events`, `transactions`)
- **`onpromotion`:** Zero throughout `2013` (first non-zero `2014-04-01`). Mean promotions per row expanded from `0.7078` (2014) -> `1.6762` (2015) -> `5.4035` (2016) -> `6.7974` (2017). Test window (`2017-08-16..31`) averages `6.9654` vs `5.9248` in the final 16 train days (`+17.6%`, led by `GROCERY I` `48.07 -> 56.91`, `BEVERAGES` `19.06 -> 25.90`, `PRODUCE` `28.70 -> 35.13`). Within-series demeaned correlation between `log1p(onpromotion)` and `log1p(sales)` in 2016–2017 is `+0.2494`.
- **`oil.csv`:** Covers `2013-01-01..2017-08-31` (`1,218` rows; `486` absent weekend/non-trading dates + `43` blank weekday entries = `529` missing calendar days; max consecutive gap `4` days). Note `2013-01-01` is blank (`None`) and `2013-01-02` is `93.14`; causal forward-fill handles every other date cleanly. In August 2017, oil trends gently downward from `49.19` (`08-01`) and `47.57` (`08-15`) to `45.96..47.26` (`08-30..08-31`).
- **`holidays_events.csv`:**
  - `350` rows over `312` unique dates (`31` dates with `>1` event — never do a naive many-to-one merge on `date` without aggregating).
  - `transferred == True` (`12` rows) means the holiday was moved to a `type == "Transfer"` date. In 2015–2017 (vs causal 4-week same-DOW mean), `Additional` (`+0.2562`) and `Transfer` (`+0.1634`) lift sales, whereas `Holiday (transferred=False)` (`-0.1359`), `Holiday (transferred=True)` (`-0.7387`), `Bridge` (`-0.1256`), and `Work Day` (`-0.2372`) show distinct effects.
  - **Test Window (`2017-08-16..31`):** Only **one** event: `2017-08-24` (`Holiday`, `Local`, `Ambato`, `Fundacion de Ambato`, `transferred=False`). Immediately preceding train history includes `2017-08-10` (`transferred=True`), `2017-08-11` (`Transfer`, National), and `2017-08-15` (`Local`, `Riobamba`).
- **`transactions.csv`:** Ends `2017-08-15`. Missing for `118` store-days with `sales > 0`. Strongly correlated with daily store-level `mean(log1p(sales))` (`r = 0.9103` in 2016–2017), making lagged/origin store traffic a useful feature (and auxiliary target) without test-time availability.

### 3.4 Temporal Dynamics, Shocks & Diagnostic Naive Baseline
- **Day-of-Week (2016–2017):** Strong weekend surge (Sat `3.7018`, Sun `3.6060` vs Thu trough `3.3551`), **except `LIQUOR,WINE,BEER`**, which peaks Saturday (`4.7397`) and drops sharply Sunday (`2.9607`).
- **Public-Sector Paydays (15th & Month-End):** In 2016–2017, month-end (`3.5190` vs `3.4775` non-month-end) and mid-month (`dom 15`: `3.4834`, `dom 16`: `3.5096` vs `dom 14`: `3.4297`) show clear lift, followed by a day-1 dip (`3.2680`) and day-2 rebound (`3.6101`). Note test ends on `2017-08-31` (month-end payday).
- **2016-04-16 Earthquake Shock:** Relative to pre-quake baseline (`2016-03-15..04-14`, `mean_log = 3.3945`), sales surged on `04-16` (`+0.2350`) through early May (`04-30`: `+0.3991`, `05-07`: `+0.4087`), led by `SCHOOL AND OFFICE SUPPLIES` (`+0.6766`), `MAGAZINES` (`+0.4452`), `PERSONAL CARE` (`+0.3163`), and `GROCERY I` (`+0.2953`), while Store 25 dropped (`-0.2671`).
- **August `SCHOOL AND OFFICE SUPPLIES` Surge:** Sierra back-to-school pushes August sales sharply above June–July: `+0.4927` (2015), `+0.5861` (2016), and `+0.9147` (`2017-08-01..15` mean `1.5141` vs Jun–Jul `0.5994`).
- **Diagnostic Naive Benchmark (`2017-07-31..2017-08-15`, 28,512 rows):**
  - Exact lag-16 persistence: **`0.69667`** RMSLE
  - Causal 4-week same-DOW `log1p` mean: **`0.53977`** RMSLE
  - **`SCHOOL AND OFFICE SUPPLIES` alone accounts for `38.53%` of total squared error** (`family RMSLE = 1.9248`) on the causal 4-week DOW baseline, followed by `LINGERIE` (`5.56%`, `0.7311`) and `GROCERY II` (`4.54%`, `0.6606`).

---

## 4. Key Implications for Phase 1 Architecture & Validation

1. **Multi-Origin 16-Day Rolling Temporal CV:** Match the exact `h = 1..16` test structure across disjoint tuning, paired-confirmation, and untouched final-audit rolling origins (including recent 2017 origins and August-aligned 2016 origins, while handling Store 18/25 closures in Aug 2016 cleanly).
2. **Training Window & Regime Weighting:** Pre-mid-2015 data reflects unstocked families and lower assortment density; evaluate 2016–2017 or late-2015–2017 training windows vs full-history with recency/regime indicators and explicit Store opening/closure masking (especially `2016-04-16..05-15` earthquake shock and `01-01` closures).
3. **High-ROI Modeling & Feature Priorities:**
   - Model directly in `log1p(sales)` space (`RMSE` objective) with diverse families (e.g., Ridge/ElasticNet hybrid trend+Fourier+calendar + GBDT residual, direct/global LightGBM/CatBoost/XGBoost, and a PyTorch sequence/tabular forecaster).
   - Prioritize causal multi-horizon lag/EWMA/same-DOW stats (`lag >= 16` or horizon-indexed `h`), `onpromotion` level/rolling/lead-lag features (known in test!), proper holiday-type/locale/transferred resolution (`dates_with_gt1_event` aggregation), payday/month-end/DOW×family interactions (`LIQUOR,WINE,BEER` Sunday rule; `SCHOOL AND OFFICE SUPPLIES` August ramp), and lagged store traffic (`transactions`).
