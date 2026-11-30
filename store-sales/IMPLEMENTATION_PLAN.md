# Implementation Plan — Store Sales: Time Series Forecasting

**Competition:** Kaggle *Store Sales — Time Series Forecasting* (`store-sales-time-series-forecasting`)  
**Workspace:** `C:\Users\o_iseri\Desktop\kaggle\store-sales\`  
**Metric:** RMSLE = RMSE on `z = log1p(sales)` with predictions clipped at `>= 0` (`expm1(z_hat).clip(min=0)`)  
**Horizon:** 16 days (`2017-08-16` to `2017-08-31`) across `54` stores × `33` families (`28,512` test rows)  
**Verified Evidence Base:** [`COMPETITION_BRIEF.md`](COMPETITION_BRIEF.md), [`reports/eda_summary.json`](reports/eda_summary.json), [`reports/eda_summary.txt`](reports/eda_summary.txt)

---

## 1. Project Layout & Module Contracts

```text
store-sales/
├── data/raw/                     # 7 official CSVs (read-only)
├── src/store_sales/
│   ├── __init__.py
│   ├── io.py                     # Explicit typed loader, compute_rmsle, verify_submission
│   ├── cv.py                     # Frozen 10-origin 16-day CV & build_eval_mask()
│   ├── features.py               # Causal origin-anchored multi-horizon feature engine + canary test
│   └── experiment.py             # Idempotent experiment_log.csv writer & .npz prediction saver
├── scripts/
│   ├── eda.py                    # Phase 0 EDA (done)
│   ├── make_folds.py             # Materializes & verifies reports/folds.csv
│   ├── train_baselines.py        # Seasonal naive + lag-16 + causal 4w-DOW baselines
│   ├── train_ridge_hybrid.py     # Branch A: Ridge trend/Fourier/promo/calendar (+ residual option)
│   ├── train_lgb.py              # Branch B: LightGBM direct multi-horizon model
│   ├── train_catboost.py         # Branch C: CatBoost oblivious-tree model (allow_writing_files=False)
│   ├── train_xgb.py              # Branch D: XGBoost hist depth-wise model
│   ├── train_nn.py               # Branch E: PyTorch multi-horizon sequence/tabular model
│   ├── build_ensemble.py         # Phase 4 OOF blend, residual correlation audit & submissions
│   └── audit/                    # Phase 5 independent adversarial audit scripts
├── reports/
│   ├── eda_summary.{json,txt}    # Phase 0 EDA outputs
│   ├── folds.csv                 # Frozen 10-origin fold definitions
│   ├── experiment_log.csv        # Idempotent run ledger
│   ├── preds/                    # Saved OOF + test .npz archives per run_id
│   ├── submission_decision.md    # Phase 4 portfolio rationale
│   └── pre_submission_audit/     # Phase 5 audit outputs
├── submissions/                  # Verified CSVs & final_submission_package.zip
└── Prompt/
```

### Module Contracts
1. **`src/store_sales/io.py`**:
   - Typed CSV loader with explicit `keep_default_na=False` validation before numeric conversion: only `oil.csv` (`dcoilwtico`) may contain empty strings `""` (parsed as `NaN`); all other 6 CSVs must have zero empty/NA tokens. Dates parsed strictly with `format="%Y-%m-%d"`.
   - `compute_rmsle(y_true, y_pred)`: computes `sqrt(mean((log1p(clip(y_pred, 0, inf)) - log1p(y_true)) ** 2))`.
   - `verify_submission(sub_df_or_path, sample_sub_path)`: asserts exact shape `(28512, 2)`, exact columns `["id", "sales"]`, exact `id` equality with `sample_submission.csv` (`3,000,888..3,029,399`), finite non-negative `sales` (`>= 0.0`, no NaN/Inf), and prints quantile/mean/zero-rate sanity stats vs recent train (`2017-07-31..2017-08-15`).
2. **`src/store_sales/cv.py`**:
   - Generates frozen [`reports/folds.csv`](reports/folds.csv) containing the 10 origins across 3 disjoint tiers.
   - Automated assertions: every origin has `val_end - val_start == 15 days` (16 calendar days, `h = 1..16`), `val_start == origin_date + 1 day`, **zero date overlap across all 10 origins**, and exact `28,512` rows per origin in `train.csv`.
   - `build_eval_masks()` produces `raw_mask` (all `28,512` rows), `clean_mask` (boolean mask excluding documented unforeseeable multi-day renovation closures during `2016-08`), and `active_clean_mask` (also excluding unopened stores at `t0`, i.e., Store 52 prior to `2017-04-20`).
3. **`src/store_sales/features.py`**:
   - Strictly causal, origin-anchored (`t0`) multi-horizon feature engine supporting branch views (`linear_hybrid`, `gbdt_direct`, `neural_seq`).
   - Built-in **3-part canary leakage assertion**:
     1. `X_eval(t0)` is bit-identical when `sales`/`transactions` are mutated for `date > t0` AND `onpromotion`/`oil` are mutated for `date > t0 + 16d`.
     2. `X_train(t0)` and `y_train(t0)` are bit-identical when all 4 tables (`sales`, `transactions`, `onpromotion`, `oil`) are mutated for `date > t0`.
     3. A sampled `t0_train` slice of `X_train(t0)` is bit-identical when `sales`/`transactions` are mutated for `date > t0_train` AND `onpromotion`/`oil` are mutated for `date > t0_train + 16d`.
4. **`src/store_sales/experiment.py`**:
   - Idempotent upsert into `reports/experiment_log.csv` keyed by `run_id` with schema:
     `run_id, timestamp, model_family, feature_set, train_window, seeds, tune_rmsle, conf_clean_rmsle, conf_active_clean_rmsle, conf_raw_rmsle, conf_01_aug16, conf_02_mar17, conf_03_jun17, conf_04_aug17, store52_rmsle, conf_std, delta_vs_ref, conf_wins_of_4, runtime_sec, peak_ram_mb, decision, notes`.
   - Saves `reports/preds/<run_id>.npz` containing `oof_fold_ids`, `oof_ids`, `oof_dates`, `oof_store_nbr`, `oof_family`, `oof_pred_log`, `oof_true_log`, `oof_clean_mask`, `oof_active_clean_mask`, `test_ids`, `test_pred_log`, `seeds`, and `config_json`.

---

## 2. Frozen 10-Origin 16-Day Rolling Temporal CV & Three Disjoint Tiers

Every origin spans exactly **16 calendar days** (`h = 1..16`) with `origin_date (t0) = val_start - 1 day`, and **all 10 validation windows are pairwise date-disjoint**.

| Tier | Fold ID | Origin `t0` | Validation Window (`h = 1..16`) | Clean Rows / Raw Rows | Domain & Calendar Regime Covered |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Tune** `[42]` | `tune_01` | `2017-02-15` | `2017-02-16 .. 2017-03-03` | 28,512 / 28,512 | Exact `16..end` + month-end `02-28`, Carnival holiday, Mar 1 dip; Store 52 unopened (`t0` causally 0). |
| **Tune** `[42]` | `tune_02` | `2017-05-15` | `2017-05-16 .. 2017-05-31` | 28,512 / 28,512 | Exact `16..31` payday match, National Transfer (`05-24`/`05-26`), all 54 stores active. |
| **Tune** `[42]` | `tune_03` | `2017-07-14` | `2017-07-15 .. 2017-07-30` | 28,512 / 28,512 | Mid-month payday `07-15`, Local holidays (`07-24`/`07-25`), pre-August ramp, all 54 stores active. |
| **Conf** `[101, 202, 303]` | `conf_01` | `2016-08-15` | `2016-08-16 .. 2016-08-31` | 27,654 / 28,512 | Exact 1-year calendar twin of test: Sierra school peak, `08-24` Local Ambato, `08-31` month-end. `clean_mask` excludes Store 18 (`16d × 33 = 528`) & Store 25 (`08-22..31`: `10d × 33 = 330`) = `858` closed rows. |
| **Conf** `[101, 202, 303]` | `conf_02` | `2017-03-15` | `2017-03-16 .. 2017-03-31` | 28,512 / 28,512 | Exact `16..31` payday match, zero closures, Store 52 consistently unopened. |
| **Conf** `[101, 202, 303]` | `conf_03` | `2017-06-04` | `2017-06-05 .. 2017-06-20` | 28,512 / 28,512 | Mid-month payday `06-15/16`, all 54 stores active, zero closures. |
| **Conf** `[101, 202, 303]` | `conf_04` | `2017-07-30` | `2017-07-31 .. 2017-08-15` | 28,512 / 28,512 | Most recent 16d in train: Aug 1–15 Sierra school ramp, `08-10`/`08-11` Transfer, `08-15` payday + Riobamba, all 54 stores active. |
| **Audit** `[701, 702, 703]` | `audit_01` | `2016-07-30` | `2016-07-31 .. 2016-08-15` | 28,479 / 28,512 | **LOCKED until Phase 5.** Aug 2016 school ramp + `08-10`/`08-12` Transfer + `08-15` payday. `clean_mask` excludes Store 18 closure day `2016-08-15` (`1d × 33 = 33` rows). |
| **Audit** `[701, 702, 703]` | `audit_02` | `2017-01-15` | `2017-01-16 .. 2017-01-31` | 28,512 / 28,512 | **LOCKED until Phase 5.** Exact `16..31` payday match, winter baseline, zero closures. |
| **Audit** `[701, 702, 703]` | `audit_03` | `2017-06-20` | `2017-06-21 .. 2017-07-06` | 28,512 / 28,512 | **LOCKED until Phase 5.** Month-end `06-30` + Jul 1 dip, all 54 stores active. |

### Pre-Registered Promotion & Pruning Rules
- **Single-Model Iteration Gate:** A feature block, training window, or hyperparameter change is **kept** in a model branch only if across `conf_01..04`:
  1. Mean `conf_clean_rmsle` improves by `>= 0.0005` (single-seed screen) or `>= 0.0003` (3-seed `[101, 202, 303]` confirmation),
  2. It wins on `>= 3 of 4` confirmation origins, AND
  3. Neither `conf_01` (August calendar twin) nor `conf_04` (most recent August) degrades by `> 0.0015`.
- **Ensemble & Diversity Gate:** Candidate models must demonstrate genuine diversity via `log1p` OOF residual correlations across `conf_01..04`, and each member must strictly improve **nested leave-one-origin-out** confirmation RMSLE over the remaining portfolio; redundant siblings that tie or hurt are pruned.
- **Strict Tier Separation:** `audit_01..03` and seed bank `[701, 702, 703]` are never evaluated during Phase 3 or Phase 4 feature/hyperparameter/weight selection.

---

## 3. Data Integrity, Closure Masking, Zero-Sales & Shock Policies

1. **Full Calendar Reindexing Before Any Lags:**
   - Reindex the daily panel onto complete `pd.date_range("2013-01-01", max_date, freq="D")` (inserting explicit rows for missing Christmas days `2013-12-25`, `2014-12-25`, `2015-12-25`, `2016-12-25`) **before** any `.shift(k)` or `.rolling(...)`. Set `onpromotion = 0` on inserted missing Christmas rows immediately after reindexing (`assert onpromotion.isna().sum() == 0`) while keeping `sales` / `log_sales = NaN`. Thus `lag_7`, `lag_14`, and `lag_364` are exact calendar offsets with uncorrupted promo windows in `audit_02`.
   - Explicitly distinguish `lag_364` (`52 weeks`, preserving exact day-of-week) from `lag_365` (calendar day offset, noting leap day `2016-02-29` shifts day-of-month by 1 day across `2016-03..2017-02`).
2. **Causal Store Opening & Temporary Closure Masking (`<= t0` only):**
   - **Unopened stores at origin `t0`:** If `sum(sales for d <= t0) == 0` for a `store_nbr` (e.g., Store 52 prior to `2017-04-20`), all horizon predictions for that store at origin `t0` are deterministically `0.0`. Track `active_clean_rmsle` (excluding unopened Store 52 rows on `conf_01`/`conf_02`) and Store 52 RMSLE (`conf_03`/`conf_04`) alongside `conf_clean_rmsle`.
   - **Active store closures (`d <= t0`):** Any historical date `d <= t0` with `store_total_sales(d) == 0` (pre-opening zeros, `01-01` closures per-store preserving Store 25 Jan 1 sales, or renovation spans such as Store 18 `2016-08-15..2016-12-02` and Store 25 `2016-08-22..2016-10-26`) has its `log_sales` masked to `NaN` inside lag/rolling/EWMA/YoY feature computations (`min_periods=1`) and is excluded from training loss targets (while keeping `raw` validation intact and `clean_mask` documented above).
3. **Zero-Sales `(store_nbr, family)` Policy & Late Family Activations:**
   - Note late-activating families (e.g., `BOOKS` stable `2016-10`, `BABY CARE` stable `2015-08`). Provide causal zero-history indicators at `t0` (`zero_rate_14d/28d/90d/180d_at_t0`, `days_since_last_nonzero_at_t0`, `ever_nonzero_at_t0`, `max_log_sales_90d_at_t0`).
   - Do **not** blindly force-zero recent 90d all-zero series because `18/84` (90d) and `15/70` (180d) have `onpromotion > 0` in `test.csv`. Never accept zero-clamping rules on `conf_01` alone; require non-degradation specifically on `conf_03 + conf_04` (where `BOOKS` and Store 52 are live).
4. **April 2016 Earthquake Shock (`2016-04-16 .. 2016-05-15`):**
   - Run an explicit Phase 3B ablation on `conf_01..04` comparing: (i) unmodified targets/features, (ii) sample weight `0.25` on earthquake training targets, and (iii) excluded/winsorized earthquake dates on BOTH training targets and `56d`/`91d` origin rolling features (`conf_01` / `audit_01` proximity). Avoid keeping `is_earthquake_window` if it only shifts 2016 trees without improving `conf_01` and `conf_04`.
5. **`holidays_events.csv` Aggregation & Transfer Resolution:**
   - Resolve to unique `(date, store_nbr)` rows (eliminating the `31` multi-event dates including `2016-11-12` Ambato Holiday + National Work Day and `2017-06-25` 3-way) by matching `National` -> all stores, `Regional` -> `stores.state`, `Local` -> `stores.city`.
   - Aggregate to orthogonal binary flags/counts (`is_nat_hol`, `is_reg_hol`, `is_loc_hol`, `is_transfer`, `is_additional`, `is_bridge`, `is_event`, `is_work_day`, `is_transferred_from`, `is_effective_holiday`, `n_events_on_day`), plus `±1d` effective holiday lead/lag flags and per-store `days_to_next_effective_holiday` / `days_since_last_effective_holiday` clipped to `[0, 30]`.
6. **Causal `oil.csv` & Strictly Lagged `transactions.csv`:**
   - `oil.csv`: reindex to full daily calendar, leave `2013-01-01` as `NaN` (**no backfill**), apply strict `ffill()`, and compute causal 7d/28d rolling mean and 28d change.
   - `transactions.csv`: ends `2017-08-15`. Compute only origin-anchored (`<= t0`) store `log1p(transactions)` stats (`last_7d_mean`, `last_28d_mean`, `ratio_7d_28d`, `same_dow_last_4w_mean`), keeping missing active store-days as `NaN` (`min_periods=1`; centered `ratio_7d_28d = 1.0` fill in Ridge/NN).

---

## 4. Branch-Specific Feature Engineering & Multi-Horizon Training

### 4.1 Origin-Anchored Direct Multi-Horizon Panel (`h = 1..16`)
For any evaluation or test origin `t0`, historical training origins `t0_train` are sampled at a regular stride (default **`stride = 7`** days; `float32` + integer categoricals) across `[train_start, t0 - 16 days]` so that **every training target `t0_train + h <= t0`**, guaranteeing zero overlap with the evaluation window. Default **`train_start = 2015-07-01`** (post-assortment stabilization, ensuring `conf_01` and `audit_01` both contain full `2015-08` August targets), with `2013-01-01..t0` retained solely to supply YoY `lag_364` history; training-window length (`2015-07-01..t0` vs `last 365d` vs `2016-01-01..t0` vs exponential recency weighting) is an explicit Phase 3B ablation.

### 4.2 Six Causal Feature Blocks (All Computed Strictly `<= t0_anchor` Except Known Future `onpromotion`/Calendar/Holidays/Oil)
1. **Horizon & Calendar:** `h (1..16)`, `dow (0..6)`, `is_weekend`, `dom (1..31)`, `is_month_end`, `is_dom_1`, `is_dom_2`, `is_payday_15`, `days_since_payday`, `days_to_payday`, `month`, `day_of_year`, annual Fourier pairs `sin/cos(2*pi*k*doy/365.25)` for `k=1..4`, plus `same_dow_occ1_age = 7 * ceil(h / 7)` (capturing the 7->14->21d jump at `h=15..16`).
2. **Origin-Anchored Target Level, Trend & Zero-State (`<= t0_anchor`, closed-store days = `NaN`, `min_periods=1`):** `last_1d`, causal `mean`/`std`/`median` over `7d, 14d, 28d, 56d, 91d`, `ewma(alpha=0.1, 0.25)`, trend slopes (`7d - 28d`, `14d - 56d`), `open_days_in_last_28d`, `zero_rate` over `14d, 28d, 90d, 180d`, `days_since_last_nonzero`, `ever_nonzero`.
3. **Horizon-Safe Same-DOW Origin Lags (`<= t0_anchor`):** The 1st, 2nd, 3rd, and 4th most recent occurrences of target `dow` strictly `<= t0_anchor` (which guarantees `lag >= h` because `d - t0_anchor = h`), their unweighted & recency-weighted mean, std, and `same_dow_4w_mean - origin_28d_mean` (causal series-level DOW effect).
4. **Open-Store-Masked YoY Seasonal Lift (`<= t0_anchor - 340d`):** Series `lag_364`, series open-day mean over `d - 364 ± 7d`, `has_series_yoy`, **plus `State×Family` and `Family` YoY seasonal lift** (`mean_open(d - 364 ± 7d) - mean_open(t0_anchor - 364 - 28d .. t0_anchor - 364)`), and hierarchical fallback `yoy_lift_hier` (`series -> State×Family -> Family -> 0.0`), cleanly capturing Sierra August `SCHOOL AND OFFICE SUPPLIES` surges even for stores closed in Aug 2016 (Stores 18, 25) or opened in 2017 (Store 52).
5. **Known Future `onpromotion` (`d <= t0_anchor + 16`):** `onpromotion`, `log1p(onpromotion)`, `is_promo`, causal rolling `7d/14d/28d` promo mean up to `d`, `log1p(promo_d) - origin_28d_promo_mean`, `window_promo_mean_h1_16` (known over `t0_anchor+1..t0_anchor+16`), store-total & family-total `log1p(onpromotion)` on date `d`, and `promo_lag_7`.
6. **Resolved Holidays, Causal Oil, Lagged Transactions & Store Metadata:** per-`(date, store_nbr)` orthogonal holiday flags & `[0, 30]` proximity, causal `oil` level/7d/28d stats, origin-anchored `transactions` stats (`<= t0_anchor`), and static `stores.csv` (`store_nbr`, `city`, `state`, `type`, `cluster`, `family`).

### 4.3 Five Genuinely Diverse Model Families
- **Branch A (`ridge_hybrid`):** **33 family-specific regularized linear models (`Ridge` on `log1p(sales)`)** fit strictly on active open rows `<= t0` with causal `SimpleImputer(median)` + `StandardScaler` (`<= t0` only), `store_nbr` + `dow` + `h` fixed effects, horizon-decay interactions (`h * (last_1d - origin_28d_mean)`, `log1p(h) * (origin_7d_mean - origin_28d_mean)`), `yoy_lift_hier`, and `log1p(onpromotion)`. Runs standalone for Phase 4 `log1p` blending (zero in-sample residual leakage); any future residual-boosting variant must use strictly walk-forward OOF Ridge residuals.
- **Branch B (`lgb_direct`):** Leaf-wise LightGBM (`objective="regression"` on `log1p(sales)`) trained on the origin-anchored multi-horizon table (`gbdt_direct`) with fixed `n_estimators` calibrated strictly on `tune_01..03` (zero early-stopping leakage on `conf_01..04`).
- **Branch C (`catboost_direct`):** Symmetric oblivious trees (`loss_function="RMSE"`, `allow_writing_files=False`, no root scratch dirs) with trimmed `cat_features = ["store_nbr", "family_idx", "dow", "h"]` (redundant static store columns kept as integer numerics), benchmarked on GPU (`tune_03`) vs Speed HPC `sbatch`.
- **Branch D (`xgb_direct`):** Depth-wise histogram XGBoost (`objective="reg:squarederror"`, `tree_method="hist"`, `device="cuda"` / CPU fallback) with fixed `tune`-calibrated `n_estimators`.
- **Branch E (`torch_seq2seq`):** PyTorch multi-horizon neural forecaster on RTX A400 GPU (entity embeddings + causal 60-day history encoder + 16-day future exogenous head), subject to a strict **30-minute Phase 3B time-box** with an orthogonal `MLPRegressor`/`ExtraTrees` fallback if VRAM or speed blocks parity.

---

## 5. Operational Guardrails, Compute Budget & Phase 3–6 Execution

- **Single-Origin Time-Box First:** Every new script/model runs first on **`tune_03`, seed `42`** to log runtime, peak RAM, and feature-build speed before running `conf_01..04 × [101, 202, 303]`.
- **Compute Routing:** Run fast baselines, Ridge, LightGBM, XGBoost, and RTX A400 PyTorch locally (20 CPUs, 63.5 GB RAM); offload heavy multi-seed Optuna or CatBoost sweeps to Speed HPC via `sbatch -t 7-00:00:00` (strict zero compute on login nodes).
- **Phase 3 Smoke Submission:** Immediately after `io.py`, `cv.py`, and initial baseline + `lgb_v0` pass canary tests, generate and verify `submissions/smoke_baseline.csv` via `verify_submission()`.
- **Phase 4 Ensembling & Diagnostics:** Blend diverse families in `log1p` space (simplex/non-negative weights checked against equal weights on nested LOO-origin CV across `conf_01..04`); inspect top errors by `family`, `store_nbr`, horizon `h`, and Aug 31 payday; design **Submission A** (primary diverse ensemble) and **Submission B** (orthogonal recent-window/linear-blended hedge) in `reports/submission_decision.md`.
- **Phase 5 Independent Pre-Submission Audit:** Unlock `audit_01..03` and seeds `[701, 702, 703]` only after creating `PRE_SUBMISSION_EVAL_PROMPT.md` -> `PRE_SUBMISSION_REVIEW.md` + `scripts/audit/` and reaching `GO`.
- **Phase 6 Lock:** Package `submissions/final_submission_package.zip` + `DESCRIPTION.md`, mark `PROJECT_BOARD.md` **SUBMITTED**, and save `Prompt/store_sales_prediction_prompt.md`.

---

## 6. Post-Phase-3A Plan Revision (Adopting `SECOND_OPINION_REVIEW.md`)

Verified findings from [`SECOND_OPINION_REVIEW.md`](SECOND_OPINION_REVIEW.md) and Kaggle rule confirmation (**Public LB scores 100% of test; no separate private LB**) update Phases 3B–5 as follows:

1. **Noise-Calibrated Promotion Gate & 5-Seed Standard:**
   - Single-seed per-fold noise is `σ ≈ 0.0010` (`3-seed diff σ ≈ 0.0004`), making the initial `0.0003` threshold below noise.
   - **Step 0 Prerequisite:** Run `xgb_v0_null` (`seeds=[404, 505, 606]`, disjoint from locked audit `[701, 702, 703]`) and establish a **5-seed anchor** `xgb_v0_5seed` (`seeds=[101, 202, 303, 404, 505]`). Reset the Phase 3B promotion threshold to **`max(0.0008, 2 * σ_null)`** on paired 5-seed `conf_clean_rmsle`, alongside reporting **`conf_2017_rmsle`** (mean of `conf_02..04`) to guard against `conf_01`-only artifacts.
   - Replace `residual_corr < 0.90` with **`pred_diff_std >= 0.10`** (vs best GBDT) and **nested leave-one-origin-out blend gain `>= max(0.0005, 2 * σ_null)`**, since `89.4%` of MSE lies in integer count families with a `>= 44%` irreducible Poisson noise floor.
   - Add a causal **dense-origin diagnostic** (`2017-06-30..2017-07-30`, 1 fit + 31 origins) to separate horizon decay from month-end date effects (`h15/16 = Aug 30..31` in test).
2. **Ranked Phase 3B Experiment Roadmap (Realistic Ceiling: `0.378–0.382` Conf Mean):**
   - **Exp 1 (Residual Target):** Train XGBoost and LightGBM on `z - b` (`b = mean_28d` and shrunk causal weekday baseline), adding `b` back before non-negative clipping. Retain raw-target GBDT as a separate ensemble member.
   - **Exp 2 (Pooled Low-Count Weekday Profiles & Hierarchical Aggregates):** 13w/26w causal series weekday profiles (`mean_by_dow - mean`), store-, family-, and `store_type × family` 13w/26w profiles & levels, store/family total trends, and series share of store.
   - **Exp 3 (Causal Promo Response & Within-Window Promo Shape):** Empirical-Bayes-shrunk per-series & per-family trailing 365d promo uplift (`<= t0`), within-window `promo_{d-1}`, strictly bounded `promo_{d+1}` (`NaN` at `h=16`), causal promo run length, and series share of store promo on day `d`.
   - **Exp 4 (Relative-Window Recency Weighting):** Target-age exponential decay (`half_life = 180d / 365d`), relative window (`last 400d`), and one cheap April 2016 earthquake target-weight=0 check (never accepted on `conf_01` alone).
   - **Exp 5 (Drop Absolute-Time Proxies):** Test dropping `oil_*`, `doy`, `month`, and `Fourier k >= 2` to prevent memorizing 2015/2016 school-season shapes.
   - **Exp 6 (Causal Month-End / Payday × Family Lift):** Trailing 12m causal per-family and store×family lift on `dom in {30, 31, 1, 2, 15, 16}`, verified on `conf` and dense-origin diagnostics.
   - **Exp 7 (Genuine Model Diversity):** (a) **Tweedie LightGBM** (`power in {1.2, 1.35, 1.5}` on raw `sales` with nested LOO volume-bucket log calibration), (b) **Horizon-bucketed residual GBDTs** (`h=1..7 / 8..14 / 15..16`), and (c) **Branch E PyTorch WaveNet-lite dilated 1D-CNN** (direct 16-day multi-output over last 112d residualized history + 16d future promo/calendar + entity embeddings, trained on Speed A100 over 5 seeds; entity-embedding residual MLP fallback).
   - **Exp 8 (Finishing Pass):** Lower `lr = 0.025` with proportionally more trees, 5+ seeds, and light regularization refinement on the final feature set.
3. **Explicitly Dropped Low-ROI Items:** `stride=1..3` densification, weekday-aligned training origins, `holiday×family` interactions (test has 1 local holiday = 66 rows), `lag_728`, exact lags `16/21/28/35`, CatBoost rescue work, large Optuna sweeps, integer rounding, zero-thresholding, and global bias/scale correction.
4. **Submission Portfolio (`A` vs `B`):**
   - **Submission A:** Best gated nested-LOO ensemble (5+ seeds per diverse member).
   - **Submission B:** Targeted hedge on the largest unvalidated test shift (**`SCHOOL AND OFFICE SUPPLIES` 2017 Sierra campaign**, where Aug 1–15 jumped `13×` YoY alongside a `~150/day` promo campaign continuing through Aug 31) and/or recency-weighted variant, finalized before Phase 5 unlocks `audit_01..03`.
