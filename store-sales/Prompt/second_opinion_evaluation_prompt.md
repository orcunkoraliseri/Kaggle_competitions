# Second-Opinion Evaluation Prompt — Store Sales Plan & Phase 3A Checkpoint

Copy everything inside the fenced block below and paste it into another LLM or external reviewer for an independent critique of our validation plan, Phase 3A results, and Phase 3B–6 roadmap. It is self-contained for chat-only reviewers and also includes exact workspace paths if the reviewer has filesystem access.

````markdown
You are an independent **Kaggle Grandmaster and Senior Time-Series Forecasting Architect** asked to give a **blunt, skeptical second opinion** on our plan and mid-project progress for Kaggle **Store Sales — Time Series Forecasting** (`store-sales-time-series-forecasting`).

Do not be polite or rubber-stamp our choices. Actively look for hidden validation flaws, missed domain signals, modeling bottlenecks, overfitting traps, and higher-ROI alternatives before we spend our main Phase 3B compute budget.

*(If you have filesystem access, the workspace is `C:\Users\o_iseri\Desktop\kaggle\store-sales\`; key artifacts are `COMPETITION_BRIEF.md`, `IMPLEMENTATION_PLAN.md`, `IMP_REVIEW.md`, `src/store_sales/features.py`, `src/store_sales/cv.py`, `reports/folds.csv`, `reports/experiment_log.csv`, and `reports/phase3a_diagnostics.txt`. If you do not have filesystem access, everything below is verified directly from those saved artifacts.)*

---

## 1. Competition & Verified Data Facts

- **Task:** 16-day panel forecast (`2017-08-16` to `2017-08-31`) across **54 stores × 33 product families** (`1,782` series × `16` days = `28,512` test rows).
- **Metric:** **RMSLE** (`RMSE` on `z = log1p(sales)`, predictions clipped `>= 0`). We train directly on `log1p(sales)` with squared error.
- **Rules:** Ongoing rolling leaderboard, 5 submissions/day, up to 2 final submissions selected.
- **Data Quirks Verified in EDA:**
  - `train.csv`: `3,000,888` rows (`2013-01-01`..`2017-08-15`, `1,684` dates). Exactly 4 calendar dates are missing (`2013..2016-12-25`). We reindex onto a full daily calendar before any shifts/rollings (`sales = NaN`, `onpromotion = 0` on inserted Dec 25 rows).
  - Regime shift: monthly `mean(log1p(sales))` jumped between `2015-05` (`2.7438`) and `2015-06` (`3.2136`), then stabilized across `2016` (`3.3151..3.6550`) and `2017` (`3.4461..3.6470`; `2017-08-01..15` = `3.6291`). Overall 2017 zero rate is `15.089%` (`31.295%` full train).
  - Late-opening stores: 8 stores opened after `2013-01-02`, notably **Store 52** (`2017-04-20`, ~4 months before test, so 100% missing series-level YoY in test).
  - Multi-day store renovation closures: Store 18 (`2016-08-15..2016-12-02`, 110d) and Store 25 (`2016-08-22..2016-10-26`, 66d) overlap August 2016 (affecting both our Aug 2016 CV fold and `lag_364` features for `test`).
  - Late-activating / zero-heavy series: `BOOKS` launched `2016-10-08`. Out of `1,782` series, `84` were all-zero in the last 90 train days (`18` of those have `onpromotion > 0` in `test.csv`).
  - `onpromotion`: known across the full 16-day test window; test mean is `6.9654` vs `5.9248` in the last 16 train days (`+17.6%`, led by `GROCERY I`, `BEVERAGES`, `PRODUCE`). Within-series demeaned corr with `log1p(sales)` in 2016–2017 is `+0.2494`.
  - `oil.csv`: covers `test` on weekdays; imputed via strict causal `ffill()` (no backfill).
  - `holidays_events.csv`: 350 rows across 312 dates (31 multi-event dates); resolved per `(date, store_nbr)` into orthogonal flags (`National`, `Regional`, `Local`, `Transfer`, `Additional`, `Bridge`, `Event`, `Work Day`, `transferred_from`, effective holiday ±1d, and `[0, 30]` proximity). Test contains only one event: `2017-08-24` (`Local`, `Ambato`, stores `23` and `50`).
  - `transactions.csv`: ends `2017-08-15` (not available in test); strong store-level correlation (`r = 0.9103` with daily store mean `log1p(sales)`), used strictly lagged `<= t0`.
  - April 2016 earthquake shock (`2016-04-16..2016-05-15`): large surge across groceries, school/office supplies, personal care (`Store 2 GROCERY I` peaked at `124,717` on `2016-05-02`).
  - Seasonality & paydays: strong weekend peak (except `LIQUOR,WINE,BEER` crashing Sunday), 15th & month-end public-sector paydays (test ends `2017-08-31`), and sharp August Sierra back-to-school surge in `SCHOOL AND OFFICE SUPPLIES` (`+0.9147` log jump in `2017-08-01..15` vs Jun–Jul).
  - Count vs weight families: 24/33 families have 100% integer non-zero sales; 9/33 (`MEATS`, `POULTRY`, `PRODUCE`, `DELI`, etc.) are fractional.

---

## 2. Frozen Validation & Governance Design

We use a **10-origin, 16-day rolling temporal CV** (`val_start = t0 + 1d`, `h = 1..16`, zero date overlap across all 10 windows) split into **3 disjoint tiers**:

- **Tune tier (seed `[42]`)** — used for `n_estimators` calibration (via inner `t0 - 16d` causal holdouts), Ridge alpha selection, and upcoming Optuna HPO:
  - `tune_01`: `t0 = 2017-02-15` (val `02-16..03-03`, Carnival, month-end, Store 52 unopened)
  - `tune_02`: `t0 = 2017-05-15` (val `05-16..05-31`, `16..31` payday match, National Transfer)
  - `tune_03`: `t0 = 2017-07-14` (val `07-15..07-30`, mid-month payday, pre-Aug ramp)
- **Confirmation tier (3 seeds `[101, 202, 303]`)** — paired decision gate for all feature/model/ensemble changes:
  - `conf_01`: `t0 = 2016-08-15` (val `2016-08-16..08-31`, exact 1-yr calendar twin of test; `clean_mask` excludes `858` renovation-closure rows for Stores 18 & 25; Store 52 unopened -> `27,654` clean / `27,126` active-clean rows)
  - `conf_02`: `t0 = 2017-03-15` (val `03-16..03-31`, `16..31` payday match; Store 52 unopened -> `28,512` clean / `27,984` active-clean)
  - `conf_03`: `t0 = 2017-06-04` (val `06-05..06-20`, mid-month payday; all 54 stores active)
  - `conf_04`: `t0 = 2017-07-30` (val `07-31..08-15`, most recent 16d in train, Aug Sierra ramp; all 54 stores active)
- **Audit tier (3 fresh seeds `[701, 702, 703]`, LOCKED until Phase 5):**
  - `audit_01` (`2016-07-30`), `audit_02` (`2017-01-15`), `audit_03` (`2017-06-20`). Never evaluated yet.
- **Pre-registered promotion gate:** Keep a change only if mean `conf_clean_rmsle` improves by `>= 0.0005` (1-seed) or `>= 0.0003` (3-seed), wins `>= 3/4` confirmation folds, and neither `conf_01` nor `conf_04` worsens by `> 0.0015`. We also track `conf_active_clean_rmsle` (excluding unopened Store 52) and `store52_rmsle`.
- **Leakage verification:** A 3-part automated canary test passed bit-identically (mutating `sales`/`transactions` for `> t0` and `onpromotion`/`oil` for `> t0 + 16d`, plus verifying `X_train` invariance to `> t0` and sampled `t0_train` slices).

---

## 3. Current Feature Engine & Training Setup (`causal_v0`, 101 Features)

- **Origin-anchored direct multi-horizon panel:** For any evaluation origin `t0`, training origins `t0_train` are sampled at **`stride = 7` days** over `[train_start="2015-07-01", t0 - 16d]` (`~109` origins ≈ `3.1M` rows for test; closed target store-days dropped from training loss).
- **6 causal feature blocks (101 features total):**
  1. *Horizon & calendar:* `h (1..16)`, `same_dow_occ1_age = 7 * ceil(h/7)`, `dow`, `is_weekend`, `dom`, `is_month_end`, `is_dom_1`, `is_dom_2`, `is_payday_15`, `days_since_payday`, `days_to_payday`, `month`, `doy`, annual Fourier `k=1..4`.
  2. *Origin target level/trend/zero-state (`<= t0`, closed store-days masked to `NaN`, `min_periods=1`):* `last_1d`, causal `mean` (`7d, 14d, 28d, 56d, 91d`), `std` (`14d, 28d`), `median_28d`, `ewma(0.10, 0.25)`, `trend_7_28`, `trend_14_56`, `open_days_28d`, `zero_rate` (`14d, 28d, 90d, 180d`), `days_since_nz`, `ever_nonzero`, `max_log_90d`, plus `h * (last_1d - mean_28d)` and `log1p(h) * trend_7_28`.
  3. *Same-DOW origin lags (`<= t0`):* 1st..4th most recent same-DOW values (`<= t0`), unweighted & recency-weighted mean, std, and `same_dow_4w_mean - mean_28d`.
  4. *Open-masked YoY seasonal lift (`<= t0 - 340d`):* series `lag_364`, `mean_open(d - 364 ± 7d)`, `has_series_yoy`, `State×Family` and `Family` YoY seasonal lifts (`d - 364 ± 7d` minus `t0 - 364 - 28d..t0 - 364`), and hierarchical fallback `yoy_lift_hier` (`series -> State×Family -> Family -> 0.0`).
  5. *Known future `onpromotion` (`<= t0 + 16`):* `onpromotion`, `log1p(onpromotion)`, `is_promo`, causal `7d/14d/28d` rolling promo mean up to `d`, `log1p(promo_d) - origin_28d_promo_mean`, `window_promo_mean_h1_16`, store-total and family-total `log1p(onpromotion)` on date `d`, `promo_lag_7`.
  6. *Holidays, oil, lagged transactions & store metadata:* 15 orthogonal per-`(date, store_nbr)` holiday features, causal `oil` (`ffill`, 7d/28d mean, 28d diff), origin `transactions` (`7d`, `28d`, `ratio_7_28`, `same_dow_4w`), and static `store_nbr, family_idx, city_idx, state_idx, type_idx, cluster`.
- **Unopened stores at `t0`:** Deterministically predicted `0.0` (e.g., Store 52 prior to `2017-04-20`).

---

## 4. Verified Phase 3A Results & Diagnostics (Done)

All 6 runs below ran with zero leakage, fixed tune-calibrated tree counts (`inner t0 - 16d` early stopping × `1.05`), and verified `.npz` archives + end-to-end smoke submission (`submissions/smoke_baseline.csv` from `lgb_v0`: `28,512` rows, exact `id` alignment, `mean=442.97`, `log_mean=3.62865` vs recent 16d train `3.62736`, **`zero_rate=0.00723`** vs 2017 train `15.089%`).

| Run ID | Model Spec | Tune RMSLE | Conf Clean | Conf Active | Conf Raw | `conf_01` (Aug16) | `conf_02` (Mar17) | `conf_03` (Jun17) | `conf_04` (Aug17) | Store 52 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_lag16` | Exact lag-16 persistence | 0.67419 | 0.65258 | 0.65561 | 0.72049 | 0.63051 | 0.66065 | 0.62248 | 0.69667 | 0.59626 |
| `baseline_dow4_causal` | Causal 4w same-DOW mean (REF) | 0.49421 | 0.48075 | 0.48301 | 0.57251 | 0.46384 | 0.48280 | 0.43660 | 0.53977 | 0.39362 |
| `ridge_v0` | 33 family-specific Ridge (`alpha=1000`, OHE `store/dow/h`) | 0.44907 | 0.40135 | 0.40326 | 0.49734 | 0.38751 | 0.41589 | 0.40313 | 0.39886 | 0.36123 |
| `catboost_v0` | CatBoost GPU (`--no-cats`, `depth=7`, `lr=0.06`, `l2=5`, `iters=1346`) | 0.43243 | 0.38988 | 0.39174 | 0.48706 | 0.38214 | 0.39641 | 0.38466 | 0.39632 | 0.35092 |
| `lgb_v0` | LightGBM (`lr=0.05`, `leaves=63`, `min_child=50`, `n_est=1188`) | 0.43080 | 0.38623 | 0.38807 | 0.48321 | 0.37885 | 0.39424 | 0.38278 | 0.38907 | 0.34189 |
| `xgb_v0` | XGBoost CUDA `hist` (`enable_cat`, `depth=7`, `lr=0.05`, `n_est=976`) | 0.43099 | **0.38501** | **0.38684** | 0.48456 | **0.37705** | **0.39255** | **0.38256** | **0.38787** | **0.33979** |
| *Equal 4-way blend* | *Simple mean of `ridge + lgb + xgb + catboost` in `log1p`* | — | *0.38527* | — | — | *0.37608* | *0.39441* | *0.38291* | *0.38768* | — |

### Key Phase 3A Diagnostics (`conf_01..04` clean)
- **Very High Tree Residual Correlation:** `lgb–xgb = 0.9943`, `lgb–catboost = 0.9837`, `xgb–catboost = 0.9814`, while `ridge` vs GBDTs = `0.9412..0.9430`.
- **CatBoost GPU trade-off:** Enabling native `cat_features = [store_nbr, family_idx, dow, h]` on A100 GPU took `8×` longer (`332s` vs `41s` probe fit) and scored slightly *worse* (`0.38957` vs `0.38946` on `tune_03`), so `catboost_v0` ran numeric-only (`--no-cats`) and currently trails `xgb_v0` by `+0.00487`.
- **Top Error Families (`xgb_v0`):** `LINGERIE` (`7.85%` of total squared error, RMSLE `0.6200`), `SCHOOL AND OFFICE SUPPLIES` (`7.74%`, `0.6155`), `GROCERY II` (`6.46%`, `0.5621`), `CELEBRATION` (`5.91%`, `0.5378`), `HARDWARE` (`5.82%`, `0.5336`).
- **Horizon Error Profile (`xgb_v0`):** `h01 = 0.3845`, drops to trough `h06 = 0.3659`, stays `~0.37–0.39` through `h14`, then **spikes sharply at `h15 = 0.4124` and `h16 = 0.4181`**.
- **Top Error Stores (`xgb_v0`):** Stores `36 (0.4564)`, `34 (0.4537)`, `32 (0.4510)`, `13 (0.4410)`, `26 (0.4409)`.

---

## 5. Planned Next Steps (Phases 3B–6) — What We Want You to Critique

We have access to both a local workstation (20 CPUs, 63.5 GB RAM, RTX A400 4 GB) and an HPC cluster with NVIDIA A100 GPUs (`sbatch`). Our tentative plan from here is:

1. **Phase 3B — Controlled Feature & Training Ablations** (1 change per logged run against `xgb_v0 = 0.38501`):
   - Training window & recency weighting (`2015-07-01` vs `2016-01-01` vs `last 365d` vs exponential time decay + April 2016 earthquake target/feature down-weighting or masking).
   - Feature expansions targeting `h15..h16` and top error families (`LINGERIE`, `SCHOOL AND OFFICE SUPPLIES`, `GROCERY II`, `CELEBRATION`, `HARDWARE`): multi-year YoY (`lag_728`), causal target/promo interactions, holiday×family interactions, intermittency stats, `same_dow` fallback at `h15..16`.
2. **Phase 3B — HPO & Architecture Diversity:**
   - Optuna HPO on `tune_01..03` for LightGBM, XGBoost CUDA, and CatBoost (`--no-cats` or engineered categorical encodings), then evaluate promoted configs on `conf_01..04`.
   - **Branch E (`torch_seq2seq`):** PyTorch multi-horizon sequence model (e.g., causal Conv1D/GRU/Transformer over 56–112d daily panel history + known 16d future exogenous -> 16d output) on A100 GPU to break the `0.98–0.994` GBDT residual correlation.
3. **Phase 4 — Ensembling & Portfolio:** Nested leave-one-origin-out simplex weights in `log1p`, residual-correlation pruning, post-processing audit, and dual submissions (Submission A = primary diverse ensemble, Submission B = orthogonal recent-window/linear-hedged ensemble).
4. **Phase 5–6 — Independent Audit & Packaging:** Unlock `audit_01..03` + fresh seeds `[701, 702, 703]`, verify zero leakage/overfitting, and lock the final submission package.

---

## 6. Questions We Need Your Honest Second Opinion On

Please structure your review tightly around these 6 sections:

1. **Overall Verdict (`ON TRACK` / `ADJUST PLAN` / `MAJOR RETHINK`) & Realism Check:**
   - How competitive is `0.3850` RMSLE on this exact dataset/CV setup, and what is a realistic target ceiling after Phase 3B–4 without leakage?
2. **Validation, Leakage & Experimental Design Blind Spots (Top 3–5 Risks):**
   - Critique our 10-origin CV split, `clean_mask` vs `active_clean_rmsle`, `train_start = 2015-07-01`, `stride = 7` origin sampling, `inner t0 - 16d` `n_estimators` calibration, and promotion thresholds. Are we accidentally biasing decisions toward or away from `2017-08-16..31`?
3. **Root-Cause Diagnosis of Our Three Phase 3A Bottlenecks:**
   - Why is `lgb–xgb` residual correlation `0.9943` (and equal blend worse than `xgb_v0`), and how do we actually fix it?
   - Why do `h15` (`0.4124`) and `h16` (`0.4181`) spike so sharply, and why is `h01` (`0.3845`) worse than `h06` (`0.3659`)?
   - Why are `LINGERIE`, `SCHOOL AND OFFICE SUPPLIES`, `GROCERY II`, `CELEBRATION`, and `HARDWARE` dominating squared error, and does `smoke_baseline.csv` having `0.72%` zeros vs `15.1%` train zeros signal an opportunity or just expected MSE-in-log behavior?
4. **Highest-ROI Phase 3B Changes (Rank Your Top 8 Experiments):**
   - Be concrete! Specifically weigh in on:
     - **Target formulation:** raw `log1p(sales)` vs residualizing over a causal baseline (`mean_28d` / `same_dow_4w` / walk-forward Ridge/Linear trend) or detrending?
     - **Model granularity:** single global panel model vs **per-family (33 models)** vs **per-horizon / horizon-bucketed** (`h=1..7, 8..14, 15..16`) vs `stride=1` / denser training origins (`stride=1..3` on recent 2016–2017 data)?
     - **Missing features:** cross-sectional/hierarchical encodings (store/family/cluster recent means & ratios), future `onpromotion` leads/lags *within* `h=1..16` (e.g., promo tomorrow/yesterday/run-length/store-share), payday/month-end × family interactions, rolling same-DOW promo-adjusted sales, lagged `sales` at exact `lag_16, 21, 28, 35, 364`?
     - **Training window, recency decay & earthquake handling:** what exact window/weighting would you test first?
     - **CatBoost recovery:** how to fix CatBoost (`0.3899` vs XGB `0.3850`) without the `8×` native-cat GPU slowdown (e.g., causal OOF target encoding, lower-card encodings, or CPU/GPU tweaks)?
5. **Breaking Tree Correlation (Branch E Neural & True Non-Tree Diversity):**
   - What specific PyTorch architecture (e.g., DLinear / N-HiTS / PatchTST / GRU-Seq2Seq / Entity-Embedded Residual MLP / WaveNet-TCN) has the best chance of being BOTH accurate (`< 0.395`) and genuinely orthogonal (`corr < 0.90`) on 1,782 daily retail series? Or is a different non-GBDT family (e.g., per-series/hierarchical Ridge/ElasticNet/Spline/L1-regularized hybrid, Poisson/Tweedie GBDT, or LightGBM DART / linear-tree) higher ROI?
6. **What to Drop / Avoid + Phase 4–5 Ensemble & Post-Processing Advice:**
   - Which ideas in our Phase 3B–4 plan are likely low-ROI time sinks or overfitting traps?
   - For Phase 4, what ensembling, calibration, or post-processing checks (e.g., small-value zero-thresholding, integer rounding on the 24 count families, multi-window ensembling) are worth testing vs skipping, and how should we construct **Submission A vs Submission B**?
````
