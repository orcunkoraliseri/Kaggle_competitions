# Independent Adversarial Plan Review (`IMP_REVIEW.md`)

**Target:** [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md)  
**Evidence Base:** [`COMPETITION_BRIEF.md`](COMPETITION_BRIEF.md), [`reports/eda_summary.json`](reports/eda_summary.json), and direct read-only verification against `data/raw/*.csv` and `.venv\Scripts\python.exe`.  
**Verdict:** **CONDITIONAL HOLD — 4 BLOCKERs and 6 MAJORs must be patched in [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) before writing `src/store_sales/*.py`.**

---

## Executive Summary of Verified Findings

The core validation architecture (10 pairwise date-disjoint 16-day rolling origins, `t0 = val_start - 1d`, `h = 1..16`, `log1p` MSE optimization, causal `oil` forward-fill, and store-closure masking) is sound: all 10 fold spans, exact `28,512` row counts, zero pairwise date overlaps, `2016-02-29` leap-year behavior (`lag_364` preserves DOW while `lag_365` shifts DOW), and Store 18/25 closure row counts (`858` in `conf_01`, `33` in `audit_01`) check out cleanly against `data/raw/*.csv`.

However, adversarial checks uncovered **4 BLOCKERs**, **6 MAJORs**, and **6 MINORs**:
- **Critical blind spot:** Under default `train_start = 2015-09-01`, **`conf_01` has zero `Aug 16–31` training targets** and **`audit_01` has zero August training targets altogether**, crippling August seasonality estimation on the two primary August confirmation/audit folds and confounding the `last 365d` vs `2015-09-01` ablation.
- **Incomplete leakage canary:** Mutating only `sales` and `transactions` for `date > t0` does not catch future peeking in `onpromotion` (`> t0 + 16`) or `oil` (`> t0 + 16` / `bfill`), nor `t0_train` target leakage.
- **Unimputed Dec 25 `onpromotion` after calendar reindexing:** Inserting `NaN` rows for the 4 missing Christmas dates (`2013..2016-12-25`) without zero-filling `onpromotion` corrupts `promo_lag_7` and 28-day rolling promo means across `audit_02` (`t0 = 2017-01-15`).
- **Unspecified Ridge residual OOF mechanics & scaling:** In-sample Ridge residuals over `[train_start, t0]` leak target variance into GBDT, while unscaled/unfiltered `linear_hybrid` hits collinearity and all-zero series (`127/1,782` in `conf_01`, `57/1,782` in `test`).

---

## 1. BLOCKERs (Must Fix Before Coding `src/`)

### [BLOCKER-1] `train_start = 2015-09-01` Starves `conf_01` and `audit_01` of August Training Targets & Confounds Window Ablations
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §4.1 (line 115).
- **Verified evidence:**
  - Because every training target must satisfy `t0_train + h <= t0` (`t0_train <= t0 - 16d`), default `train_start = 2015-09-01` gives:
    - **`conf_01`** (`t0 = 2016-08-15`): training targets span `2015-09-02 .. 2016-08-15` (**0 days** in `Aug 16–31`).
    - **`audit_01`** (`t0 = 2016-07-30`): training targets span `2015-09-02 .. 2016-07-30` (**0 days** in August altogether).
  - Verified in `train.csv`, `SCHOOL AND OFFICE SUPPLIES` (`38.53%` of baseline squared error in `eda_summary.json`) jumps sharply in late August (`2015`: Aug 1–15 `0.7127` -> Aug 16–31 `1.1032`; `2016`: Aug 1–15 `0.8660` -> Aug 16–31 `1.3183`; `2017`: Aug 1–15 `1.5141`). Any model relying on `month`, `doy`, or annual Fourier terms must extrapolate blindly on `audit_01` and `conf_01` (`Aug 16–31`).
  - Furthermore, the Phase 3 ablation (`2015-09-01..t0` vs `last 365d` vs `2016-01-01..t0`) is asymmetric on `conf_01`: `last 365d` (`2015-08-16..2016-08-15`) **includes** `2015-08-16..31`, while `2015-09-01` and `2016-01-01` exclude it.
- **Required fix:**
  1. Shift default `train_start` from `2015-09-01` to **`2015-07-01`** (verified in `eda_summary.json`: the structural assortment step occurred between `2015-05` (`2.7438`) and `2015-06` (`3.2136`), and `2015-07` (`3.2211`) / `2015-08` (`3.3324`) are already in the stabilized regime). This gives both `audit_01` and `conf_01` a full prior August (`2015-08`) in training targets.
  2. When ablating `2016-01-01..t0` in Phase 3, flag that `conf_01` and `audit_01` rely purely on YoY features for August lift under that window.

### [BLOCKER-2] Canary Leakage Test Only Mutates `sales` & `transactions`, Missing `onpromotion` (`> t0 + 16`), `oil`, and `t0_train` Leakage
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §1.3 (line 54), §3.6 (line 107), §4.2.5 (line 122).
- **Verified evidence:**
  - `train.csv` contains `onpromotion` up to `2017-08-15` and `oil.csv` contains prices up to `2017-08-31`. On every CV fold (`t0 <= 2017-07-30`), future rows exist beyond `t0 + 16`.
  - A canary check that only mutates `sales` and `transactions` on `date > t0` will **pass** even if:
    - `onpromotion` features use `center=True` rolling, `lead_1..k` beyond `t0_anchor + 16` (which silently turns `NaN` on `test` `2017-08-31`!), or global `mean`/`std`;
    - `oil.csv` uses `bfill()` or rolling beyond `d`;
    - Any feature inside `X_train` peeks past `t0` (e.g., series-level mean/target encoding across `[train_start, t0]` computed using `date > t0` during CV).
- **Required fix:**
  - Mandate a **3-part canary assertion** in `src/store_sales/features.py`:
    1. `X_eval(t0)` is bit-identical when `sales` and `transactions` are mutated for `date > t0` **AND** `onpromotion` and `oil` are mutated for `date > t0 + 16 days`.
    2. `X_train(t0)` (all `t0_train <= t0 - 16`) is bit-identical when `sales`, `transactions`, `onpromotion`, and `oil` are mutated for `date > t0`.
    3. For a sampled `t0_train`, its rows in `X_train(t0)` are bit-identical when `sales`/`transactions` are mutated for `date > t0_train` and `onpromotion`/`oil` are mutated for `date > t0_train + 16 days`.

### [BLOCKER-3] Reindexing Missing Dec 25 Dates Leaves `onpromotion = NaN`, Corrupting `audit_02` Rolling Promo Features
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §3.1 (lines 92–93) & §4.2.5 (line 122).
- **Verified evidence:**
  - `train.csv` has zero rows on `2013-12-25`, `2014-12-25`, `2015-12-25`, and `2016-12-25`.
  - Reindexing to a complete daily `date_range` inserts `NaN` rows for those 4 dates. While §3.1 handles `log_sales = NaN`, it never specifies filling `onpromotion` on those inserted rows.
  - Because **`audit_02`** (`t0 = 2017-01-15`, val `2017-01-16..2017-01-31`) has `2016-12-25` inside its 28-day origin window (`2016-12-19..2017-01-15`), leaving `onpromotion = NaN` on `2016-12-25` either produces `NaN` in `rolling(28).mean()` / `origin_28d_promo_mean` / `promo_lag_7` (`2017-01-01`), or shrinks the denominator from `28` to `27` (biasing `log1p(promo_d) - origin_28d_promo_mean`).
- **Required fix:**
  - Explicitly set `onpromotion = 0` on inserted missing calendar dates (`*-12-25`) immediately after daily reindexing (store closed -> 0 promotions), assert `onpromotion.isna().sum() == 0`, while keeping `sales` / `log_sales = NaN`.

### [BLOCKER-4] Ridge Residual Boosting & Feature Scaling Lack Causal OOF & Zero-Variance Guards
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §4.3 Branch A (`ridge_hybrid`, line 126).
- **Verified evidence:**
  - Directly verified counts of all-zero `(store_nbr, family)` series from `2015-09-01..t0`: `127/1,782` (`conf_01`), `92/1,782` (`tune_01`, `conf_02`, `audit_02`), `58/1,782` (`tune_02`, `conf_03`, `audit_03`), `57/1,782` (`tune_03`, `conf_04`, `test`).
  - `linear_hybrid` mixes unscaled magnitudes (`oil` ~45–100, `doy` 1–366, `log1p(onpromotion)` 0–6.6, binary flags 0/1) with collinear feature groups (`dow`/`is_weekend`, `dom`/`is_month_end`/`is_payday_15`, `month`/`doy`/Fourier, `7d/14d/28d/56d/91d` means) and `NaN` YoY/tx entries.
  - Worse, using Branch A as a *"trend+calendar base for residual boosting"* via an in-sample Ridge fit over `[train_start, t0]` leaks target values into the GBDT residual target (`z - z_hat_insample`), shrinking residual variance on training rows relative to out-of-sample `h = 1..16` evaluation rows.
- **Required fix:**
  1. Fit `SimpleImputer(median)` + `StandardScaler` **strictly on active training rows `<= t0`** inside each origin (and exclude/zero-clamp unopened stores before fitting).
  2. If residual boosting (`GBDT` on `z - ridge_pred`) is tested, generate `ridge_pred` for training origins `t0_train` **strictly walk-forward / out-of-fold** (`Ridge` fit only on `<= t0_train` before predicting `t0_train + 1..16`); otherwise keep `ridge_hybrid` as a standalone linear model blended in `log1p` space during Phase 4 (cleaner, faster, zero residual-leakage risk).

---

## 2. MAJORs (High-Impact Validation, Domain & Engineering Risks)

### [MAJOR-1] Unopened `Store 52` (`528` Trivial Zeros) Deflates `conf_01`/`conf_02` RMSLE Relative to `test` & Leaves Store 52 Thinly Trained
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §2 (lines 67–78), §3.2 (line 96), §4.2.4 (line 121).
- **Verified evidence:**
  - `Store 52` opened `2017-04-20` (`0` sales and `0` `onpromotion` prior to `2017-04-20`).
  - In `tune_01`, `conf_01`, `conf_02`, `audit_01`, and `audit_02`, Store 52 contributes `528` (`16 × 33`) deterministic `0.0` predictions with **exact zero error** inside `clean_mask` (`1.91%` of `27,654` clean rows in `conf_01`; `1.85%` of `28,512` in `conf_02`), artificially lowering RMSLE by ~`1%` compared to `conf_03`, `conf_04`, and `test` where Store 52 is open (`~20k–35k` sales/day).
  - In `stride=7` training from `2015-09-01`, Store 52 is open in only **`4/90` origins (`conf_03`)**, **`12/98` (`conf_04`)**, and **`14/100` (`test`)**, and has **`0` open days in `2016-07..09`** (so **100% `NaN` series-level `lag_364` / YoY** in `test`).
- **Fix:**
  - Report `active_clean_rmsle` (excluding Store 52 pre-opening rows in `conf_01`/`conf_02`) alongside `conf_clean_rmsle`, and explicitly track **Store 52 RMSLE** on `tune_02, tune_03, conf_03, conf_04` as a guardrail.
  - Ensure Store 52 falls back cleanly to `State×Family` and `Family` YoY lift + `type='A'` / `cluster` embeddings when series-level YoY is `NaN`.

### [MAJOR-2] `BOOKS` (`2016-10-08` Launch) Creates an Asymmetric Zero-Clamp Trap Between `conf_01` and `conf_04`/`test`
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §3.3 (lines 98–100).
- **Verified evidence:**
  - Verified in `train.csv`: `BOOKS` has `0` positive rows before `2016-10-08`, `84` positive days in `2016-10..12`, and `203` in `2017` (`26/54` stores positive; `conf_04` `mean_log = 0.00689`; `test.csv` has `0` rows with `BOOKS onpromotion > 0`).
  - In `conf_01` (`t0 = 2016-08-15`), `ever_nonzero_at_t0 == 0` for all 54 `BOOKS` series, so a hard clamp `ever_nonzero_at_t0 == 0 & window_promo_sum == 0` scores free zero error on `conf_01` while risking false zero-clamps on active-store late/sparse series (e.g., `Store 52` `BOOKS`) in `conf_03`, `conf_04`, and `test`.
- **Fix:**
  - Never test or accept a family-level hard zero-clamp based on `conf_01` aggregate gain; require non-degradation specifically on `conf_03` + `conf_04` (where `BOOKS` and `Store 52` are live).

### [MAJOR-3] `2016-04-16..2016-05-15` Earthquake Shock Contaminates `conf_01` & `audit_01` Origin Rolling Features (`56d`/`91d`), Not Just Targets
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §3.4 (line 102) & §4.2.2 (line 119).
- **Verified evidence:**
  - The 30-day earthquake shock ends just **`76` days before `audit_01` (`t0 = 2016-07-30`)** and **`92` days before `conf_01` (`t0 = 2016-08-15`)**, representing **`15.3%`** (`30/196d`) and **`14.2%`** (`30/212d`) of `2016` training days respectively.
  - §3.4 only discusses down-weighting/excluding earthquake **training targets**. However, `origin_91d_mean`/`std` and `origin_56d_mean` for `audit_01` (`t0 = 2016-07-30` -> `91d` starts `2016-05-01`, right at the earthquake peak!) and for late `t0_train` origins of `conf_01` directly ingest those outlier spikes (`Store 2 GROCERY I = 124,717` on `2016-05-02`).
  - Also, `is_earthquake_window` / `days_since_earthquake` is **always 0 / constant in `test` (`2017-08`)** and `conf_02..04`.
- **Fix:**
  - When ablating earthquake handling on `conf_01..04`, compare target weighting (`0.25` / `0.0`) **together with** winsorizing/masking `2016-04-16..2016-05-15` inside origin-level lag/rolling feature computation, and avoid keeping `is_earthquake_window` if it only shifts `2016` training trees without helping `conf_01` & `conf_04`.

### [MAJOR-4] `holidays_events.csv` Multi-Event Resolution Needs Multi-Label Precedence (`2016-11-12` `Holiday + Work Day`, `2017-06-25`, `2017-01-01`) & Boundary Clipping
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §3.5 (lines 103–105).
- **Verified evidence:**
  - Verified `14` multi-event dates in `2015-09-01..2017-08-31`:
    - **`2016-11-12`** combines `Holiday (Local, Ambato)` AND `Work Day (National, Ecuador)` on the same stores (`23`, `50`).
    - **`2017-04-14`** combines `Holiday (Local, Libertad)` AND `Holiday (National, Viernes Santo)`.
    - **`2017-06-25`** (`audit_03`) has 3 simultaneous Regional/Local holidays (`Imbabura`, `Latacunga`, `Machala`); **`2017-07-03`** (`audit_03`) has 2 (`El Carmen`, `Santo Domingo`).
  - Verified `test` (`2017-08-16..31`) contains only **`2017-08-24` (`Holiday Local Ambato`, affecting only stores `23` and `50`)**; the next holiday in `holidays_events.csv` is `2017-09-28`/`29` (`Local Ibarra`) and `2017-10-09` (`National`).
- **Fix:**
  - Resolve `(date, store_nbr)` to **orthogonal binary flags/counts** (`is_nat_hol`, `is_reg_hol`, `is_loc_hol`, `is_transfer`, `is_additional`, `is_bridge`, `is_event`, `is_work_day`, `is_transferred_from`) rather than collapsing to one categorical label.
  - Explicitly clip `days_to_next_effective_holiday` and `days_since_last_effective_holiday` at `[0, 30]` (and check per-store effective holidays, not National-only).

### [MAJOR-5] CatBoost Native-Categorical CPU Runtime (~61s / 200 Trees) & Missing `torch` (`4 GB` VRAM) Pose Schedule & OOM Risks
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §4.1 (line 115), §4.3 (lines 128–130), §5 (line 137) & `pyproject.toml`.
- **Verified benchmark on this exact workstation (`.venv\Scripts\python.exe`, 20 CPUs, 63.5 GB RAM, RTX A400 4094 MiB VRAM):**
  - `torch`: **NOT installed** (`No module named 'torch'`).
  - `Global Ridge` (`1.4M × 50` float32): **`0.33s`**.
  - `LightGBM` 200 trees (`1.4M × 50`): **`3.27s`**.
  - `XGBoost CUDA` (`tree_method="hist"`, `device="cuda"`, `2.8M × 55`): **`14.52s`**.
  - `CatBoost CPU` 200 trees + **8 integer `cat_features`** (`1.4M × 38`): **`60.77s`** (`~18.5×` slower than LightGBM!). At `2,000` trees on `stride=7` (`2.3–2.85M` rows) × `4` conf folds × `3` seeds = `12` fits, local CatBoost CPU would take **~3–5 hours per config**.
  - Moving `train_start` to `2015-07-01` at `stride=7` produces **`~109` origins = `~3.11M` rows (`~0.75 GB` @ 60 float32 cols)** for `test`, while `stride=4` hits **`~190` origins = `~5.42M` rows (`~1.30 GB` raw float32 before copies/GPU upload)** — dangerously close to the **4 GB VRAM** limit on RTX A400 for `XGBoost CUDA` and `PyTorch`.
- **Fix:**
  1. Keep **`stride=7` (`float32` + categorical `int32`/`category`)** as the production default; only test `stride=4` on `LightGBM` first.
  2. For **CatBoost**, drop redundant static `cat_features` (`city`, `state`, `type`, `cluster` are 1-to-1 functions of `store_nbr`!) and keep only `["store_nbr", "family", "dow", "h"]` (or `["store_nbr", "family"]`), AND benchmark `task_type="GPU"` on `tune_03` vs HPC `sbatch -t 7-00:00:00` before launching 12-fit confirmation matrices.
  3. Pre-register **Branch E (`torch_seq2seq`)** with a strict **30-minute Phase 3 time-box** (plus 1 install attempt): if RTX A400 4 GB VRAM or tuning speed blocks parity with `lgb_v0`, immediately pivot to the orthogonal `ExtraTrees` / `MLPRegressor` / `Huber+ElasticNet` fallback instead of stalling Phase 3.

### [MAJOR-6] Store 18 & 25 Aug 2016 Closures Wipe Out `lag_364` / YoY Series Features in `test` (`2017-08-16..31`) & Thin Reopening Windows
- **Where in plan:** `IMPLEMENTATION_PLAN.md` §3.2 (line 97) & §4.2.4 (line 121).
- **Verified evidence:**
  - Store 18 was closed **`2016-08-15..2016-12-02` (110d)**; Store 25 was closed **`2016-08-22..2016-10-26` (66d)**.
  - For **`test` (`2017-08-16..2017-08-31`)**, `d - 364` falls in **`2016-08-17..2016-09-01`**:
    - **Store 18** has `100% NaN` for `lag_364` across all `h = 1..16`, and `NaN` for `mean_open(d - 364 ± 7d)` for `h >= 6` (`2017-08-21..31`).
    - **Store 25** has `NaN` for `lag_364` for `h >= 6` (`2017-08-22..31`).
  - Furthermore, right after reopening (`Store 18` `2016-12-03`, `Store 25` `2016-10-27`, `Store 52` `2017-04-20`), open-masked `28d`/`56d`/`91d` and `same_dow_4w` features only have `0–3` valid days.
- **Fix:**
  - Set `min_periods=1` on all open-store-masked rolling/DOW windows, add `open_days_in_last_28d` + `has_series_yoy` flags, and hierarchically fill missing series YoY lift (`series -> State×Family -> Family`) for linear/neural branches.

---

## 3. MINORs (Hygiene, Feature Precision & Logging)

1. **[MINOR-1] Horizon-Decay Missing in `Branch A` (`ridge_hybrid`)**: A global linear `Ridge` applies the same coefficient to `last_1d` at `h=1` (1 day old) and `h=16` (16 days old). Add `h * (last_1d - origin_28d_mean)` and `log1p(h) * (origin_7d_mean - origin_28d_mean)` (or fit separate/bucketed Ridge models for `h=1..7` vs `h=8..16`).
2. **[MINOR-2] Discontinuous `same_dow_occ1` Age Across `h = 1..16`**: As defined in §4.2.3, the most recent occurrence of `target_dow <= t0_anchor` has age **`7` days** for `h=1..7`, **`14` days** for `h=8..14`, and **`21` days** for `h=15..16`. Explicitly include `same_dow_occ1_age = 7 * ceil(h / 7)` so models account for the 3-week jump at `h=15..16`.
3. **[MINOR-3] Store 25 New Year's Day Exception (`2014..2017-01-01`)**: Verified in `train.csv`, Store 25 was open every Jan 1 (`2017-01-01`: `sales = 12,082.5` while 52 stores had `0.0`). Rely strictly on per-`(date, store_nbr)` `store_total_sales(d) == 0` masking (§3.2) and never apply a blanket `01-01` closure rule across all stores.
4. **[MINOR-4] `transactions.csv` `112` Post-`2015-09` Active Missing Store-Days (`2016-01-01..04`, `2016-09-27`)**: Keep as `NaN` with `min_periods=1` in GBDTs, and fill centered ratios (`ratio_7d_28d = 1.0`) for Ridge/NN when `NaN`.
5. **[MINOR-5] Redundant Static Categoricals**: `city`, `state`, `type`, `cluster` are deterministic 1-to-1 mappings of `store_nbr`. Keep them as integer/target-grouped features for GBDTs, not high-cardinality CatBoost combinatorial `cat_features`.
6. **[MINOR-6] `experiment_log.csv` Schema**: Add `runtime_sec` and `peak_ram_mb` columns to the §1.4 schema so §5's `tune_03` time-box tracking is persisted automatically.

---

## 4. Recommended Pre-Phase-2 Checklist (Exact Diff Targets for `IMPLEMENTATION_PLAN.md`)

1. Change default `train_start` from `2015-09-01` -> **`2015-07-01`** (§4.1).
2. Expand `features.py` canary test to mutate **`onpromotion` and `oil` on `date > t0 + 16`** and verify **`X_train(t0)` invariance to `date > t0`** (§1.3).
3. Add explicit **`onpromotion = 0` fill** on reindexed missing `*-12-25` rows (§3.1).
4. Clarify `Branch A` Ridge scaling (`<= t0` only) and either walk-forward OOF residuals or standalone linear blending (§4.3).
5. Add `active_clean_rmsle` (excluding unopened Store 52) + Store 52 per-store tracking (§2 / §1.4).
6. Add `min_periods=1`, hierarchical `State×Family` YoY fallback, `same_dow_occ1_age`, and independent holiday flags (`2016-11-12` Ambato+WorkDay) (§3.5, §4.2).
7. Trim CatBoost `cat_features` (`store_nbr, family, dow, h`), cap `stride=7` default, and set a 30-min gate on `torch` (§4.3, §5).


---

## 5. Resolution Sign-Off

**Gate Status:** **PASS — CLEARED FOR PHASE 3**  
All 4 BLOCKERs, 6 MAJORs, and 6 MINORs accepted and resolved in [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md):
- **BLOCKER-1:** Default `train_start` moved to `2015-07-01` (giving `conf_01` and `audit_01` full `2015-08` targets).
- **BLOCKER-2:** `features.py` canary leakage test expanded to full 3-part invariance (`X_eval(t0)` vs `sales/tx > t0` and `onpromotion/oil > t0+16d`; `X_train(t0)` vs all 4 tables `> t0`; sampled `t0_train` slice vs `> t0_train` and `> t0_train+16d`).
- **BLOCKER-3:** Reindexed missing Dec 25 rows explicitly set `onpromotion = 0` (`assert onpromotion.isna().sum() == 0`) while keeping `sales = NaN`.
- **BLOCKER-4:** Branch A (`ridge_hybrid`) uses 33 family-specific `Ridge` models with `<= t0` active-only `SimpleImputer(median)` + `StandardScaler` as a standalone Phase 4 blend member (zero in-sample residual leakage).
- **MAJOR-1..6 & MINOR-1..6:** Added `active_clean_rmsle`, `store52_rmsle`, `runtime_sec`, and `peak_ram_mb`; gated zero-clamps on `conf_03 + conf_04`; scheduled earthquake target+feature ablation for Phase 3B; switched holidays to orthogonal per-`(date, store_nbr)` flags + `[0, 30]` proximity; trimmed CatBoost `cat_features` to `["store_nbr", "family_idx", "dow", "h"]` with `stride=7` default and fixed `tune`-calibrated `n_estimators`; added `min_periods=1`, `open_days_in_last_28d`, `has_series_yoy`, `same_dow_occ1_age`, and hierarchical `yoy_lift_hier` fallback.
