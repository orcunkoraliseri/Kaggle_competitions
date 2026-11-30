# External Second-Opinion Evaluation — Store Sales Final Audit (`EXTERNAL_EVAL_REVIEW.md`)

**Date:** 2026-11-29
**Evaluator:** Independent external auditor (fresh session, no shared context with the internal audit)
**Brief:** [`IMP/EXTERNAL_LLM_EVALUATOR_PROMPT.md`](EXTERNAL_LLM_EVALUATOR_PROMPT.md)
**Workspace:** `C:\Users\o_iseri\Desktop\kaggle\store-sales\`
**Mode:** Read-only. The only file written inside `store-sales\` is this review. I hashed all 89 files under `reports/`, `submissions/` and `data/raw/` with SHA-256 before and after the checks, and all 89 hashes match. I ran `verify_artifacts.py` through a wrapper that sent its three report writes to a scratch folder, so the existing `reports/pre_submission_audit/verify_artifacts*` files were not overwritten. No `catboost_info/` directory was created.

---

## 1. Verdict & Executive Summary

### Verdict: **GO**

Both submission CSVs are leak-free, reproduce bit-for-bit from the frozen prediction archives, match the schema exactly, and are packaged correctly. There are **no Critical defects**.

- **One Major item (M1).** It is a test-distribution *risk*, not a pipeline defect. It affects both slots equally, and no cross-validation fold could have detected it.
- **Six Minor items (m1–m6).** These are fragility caveats and text fixes. None of them changes either CSV.

| Axis | What I checked independently | Key observed result | Status |
| :--- | :--- | :--- | :---: |
| **1. Temporal leakage** | Ran `check_leakage.py` and `verify_artifacts.py`. Wrote my own 149-feature v2b canary covering the eval frame and the training panel (X + y) at the test, conf_04 and audit_01 origins. Scanned all 43 archives. Read the feature code. | All canaries are bit-identical. **0/43** archives contain audit rows, `audit_*` fold IDs, seeds 701–703, or dates inside the audit windows. `promo_next1d` and `promo_diff_next1d` are 100% `NaN` at h=16. **Caveat:** the inner hold-outs used to calibrate tree counts and epochs overlap audit_02 by 1 day and audit_03 by 8 days. | **PASS** (m1) |
| **2. Untouched audit & selection bias** | Recomputed all audit metrics from the 9 audit archives. Compared conf vs audit gains for every member. Ran leave-one-out fragility tests and scored P1 on the audit folds. | Sub A scores `0.37677` (`-0.00674` vs `xgb_v0`, 3/3 folds). It beats every member and P1 (`0.37902`). WaveNet flips from worst member on conf (`+0.00910`) to second best on audit (`-0.00212`). Sub B is worse than Sub A on all 3 audit folds. | **PASS** (m2, m3) |
| **3. Arithmetic & log fidelity** | Reran SLSQP and solved the closed-form KKT optimum. Recomputed nested LOO. Rebuilt both CSVs in float32 and float64. Checked the 43-row experiment log and the audit JSON. | Weights match the SLSQP rerun exactly (`0.000e+00` diff) and the true optimum to within `9.3e-6`. Nested LOO matches to 8 decimals. The float32 rebuild of both CSVs matches with `0.000e+00` diff. Only 2 log cells differ, each by ≤`7.2e-6` (rounding). | **PASS** |
| **4. Zip, schema & slot decision** | Compared the zip entries byte-for-byte and ran a CRC test. Checked both CSVs against `sample_submission.csv`. Analysed school-supplies sales and promos for 2013–2017. | The zip is 690,463 bytes and all 3 entries are byte-identical to disk. Both CSVs have 28,512 × 2 rows, IDs match exactly, with 0 NaN, Inf or negative values. A and B differ only on the 864 `SCHOOL AND OFFICE SUPPLIES` rows. If the truth matched either submission exactly, the other would lose at most `0.0008` RMSLE. | **PASS** — keep A = Slot 1, B = Slot 2 |
| **5. Edge cases & hygiene** | Ambato holiday, month-end payday, stores 18/25/52, `BOOKS`, dormant and never-sold series that carry promos, the Aug-16 promo spike, a `catboost_info` scan, and a doc-vs-artifact cross-check. | Ambato, payday, the three stores and BOOKS all behave sensibly. Promo-flagged dormant rows are an over-prediction risk (**M1**: `+0.0045` RMSLE if 18 rows sell zero). 0 `catboost_info` directories in `store-sales\`. 5 text inconsistencies. | **PASS** (M1 risk, m4–m6) |

---

## 2. Independent Checks Executed & Exact Observed Numbers

All Python ran under `store-sales\.venv\Scripts\python.exe`:

- Python 3.11.18, numpy 2.4.6, pandas 3.1.1, scipy 1.17.1, xgboost 3.2.0, lightgbm 4.7.0.
- `torch` is not installed, so WaveNet could only be reviewed statically.

My own check scripts are outside the workspace, in `C:\Users\o_iseri\AppData\Local\Temp\claude\463abfaf3229d0d8\4db049cc-69c8-429f-b249-16dda1dc8ce8\scratchpad\ext_eval\`:

- `ext_check_part1.py`, `ext_check_part2.py`, `ext_check_part3.py`
- `v2b_canary.py`, `memo_numbers.py`, `promo_semantics.py`, `promo_exposure.py`, `final_misc.py`
- `run_verify_redirected.py`

That folder is session scratch space and may be cleared.

### 2.1 Axis 1 — Temporal leakage & causal boundary

**Scripts executed**
- `scripts/check_leakage.py` printed `[PASS] 3-part canary` at origins `2016-08-15`, `2017-07-30` and `2017-08-15` (101 features), then `ALL LEAKAGE CANARY TESTS PASSED`. Exit code 0.
- `scripts/audit/verify_artifacts.py` (run through the redirect wrapper) printed all five `[PASS]` lines. Its edge-case values match the saved `verify_artifacts.txt` exactly:
  - Sub A/B `max_abs_diff = 0.005892`
  - SCHOOL totals `38406.0` / `47349.3`
  - non-school A/B diff `0.0`

**My own v2b canary** (`build_origin_frame_v2b`, 149 features), run at origins `2017-08-15` (test), `2017-07-30` (conf_04) and `2016-07-30` (audit_01):
- **Eval frame.** I randomised sales and transactions after t0, and promos and oil after t0+16. **0 feature columns changed.**
- **Training panel.** I built 12 training origins at 56-day spacing ending at t0−16, including the `true_log` and `target_store_open` columns. I then randomised all four tables after t0. **0 columns changed**, and the latest training target date equals t0 exactly.
- **Day-ahead promo features.** `promo_next1d` and `promo_diff_next1d` are 100% `NaN` at h=16 and have 0 `NaN` at h<16 (`features_v2b.py` L102–103; `features_v2.py` L274–275).
- **Calendar.** The panel calendar runs daily from 2013-01-01 to 2017-08-31 with no gaps. The Dec-25 rows (2013–2016) are present with all-`NaN` sales, so position-based weekly lags stay aligned.
- **Oil.** `oil_ffill` contains exactly 1 `NaN` (2013-01-01), which means it is forward-filled only and never back-filled (`features.py` L309–310).

**Static review (confirmed)**
- **`features.py`.**
  - L415–420: sales, transactions and store-open history are sliced `[: i0+1]`; promos and oil are sliced `[: i0+17]`.
  - L586–588: the YoY windows end at `i0−341`.
  - L696 and L715: `last_train_t0 = eval_t0 − 16d`, with an assert that the latest training target is ≤ `eval_t0`.
- **Month-demeaning.** It uses only the trailing 365 days ≤ t0, in both `features_v2.py` L323–374 (`_add_dom_lift_features`) and `features_v2b._add_promo_response_v2b`.
- **`train_wavenet_nn.py`.**
  - L163–214: history window is `[i0−111, i0]`, future window is `[i0+1, i0+16]`, and the YoY base is `mean_28d[i0−364]`.
  - L358–377: training-bank origins are ≤ t0−16.
  - `run_audit_tier.py` L364 calls the neural canary before training.
- **`cv.py` L43–50.** The store masks agree with the raw data:
  - Store 18 has a 110-day zero-sales closure from 2016-08-15 to 2016-12-02.
  - Store 25 is zero from 2016-08-22 to 2016-10-26 (66 days).
  - Store 52's first sale is 2017-04-20.
  - This gives 27,654 clean rows in `conf_01` and 28,479 in `audit_01`.

**Archive tier scan (43 `reports/preds/*.npz` files)**
- 0 rows with tier `audit`, 0 `audit_*` fold IDs, 0 seeds in {701, 702, 703}, and 0 OOF dates inside any audit window.
- The only tiers present are {`conf`, `tune`}.
- Seed sets: 34 archives use [101..505], 3 use [101,202,303], 1 uses [404,505,606], 2 use [42], and 3 use [0] (deterministic models).

### 2.2 Axis 2 — Untouched audit generalization & selection bias

**Audit archive integrity**
- There are 9 files in `audit_preds/*.npz`. Each has 85,536 rows, tier `audit` only, folds `audit_01..03`, seeds `[701, 702, 703]`, and the same ID order.
- The embedded configs match the asserts in `run_audit_tier.py` L492–498 and the Phase 3 archive configs:
  - tree counts `n_estimators` 976 / 1085 / 2671 / 1800 / 880
  - Ridge `alpha = 10000`, `hl = 180`
  - WaveNet `epochs = 12`, stride 2, batch size 4096, lr 0.002
- The Sub A and Sub B audit archives embed exactly the frozen Phase 4 weights. Rebuilding both blends from the member archives gives a max log difference of `4.77e-07` (float32 storage).
- `run_audit_tier.py` L549–557 applies the frozen weights with no refitting.
- `audit_results.json` matches my recompute to within `4.90e-06` (it is rounded to 5 decimals).

**Conf vs audit gains (clean RMSLE, deltas vs `xgb_v0`, all recomputed)**

| Model | conf | Δconf | conf wins / 4 | audit | Δaudit | audit wins / 3 | audit_01 | SCHOOL (audit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `xgb_v0` | `0.38501` | — | — | `0.38351` | — | — | `0.39748` | `0.4652` |
| `xgb_v2b_all_hl180` | `0.38347` | `-0.00153` | 4 | `0.38144` | `-0.00207` | 2 | `0.39796` | `0.4714` |
| `xgb_v2c_notime_fin_raw` | `0.38374` | `-0.00126` | 3 | `0.37935` | `-0.00417` | 3 | `0.39699` | `0.4710` |
| `lgb_v2b_fin_hl180` | `0.38410` | `-0.00090` | 3 | `0.38063` | `-0.00288` | 3 | `0.39704` | `0.4639` |
| `xgb_res_sd4w` | `0.38513` | `+0.00012` | 3 | `0.38360` | `+0.00009` | 1 | `0.39789` | `0.4703` |
| `ridge_v2b_hl180` | `0.39270` | `+0.00769` | 0 | `0.38914` | `+0.00563` | 0 | `0.40354` | `0.4736` |
| `wavenet_1dcnn` | `0.39410` | `+0.00910` | 0 | `0.38139` | `-0.00212` | 2 | `0.39886` | `0.4865` |
| **`SUB_A_PRIMARY`** | `0.38243` (LOO) | `-0.00258` | 4 | **`0.37677`** | **`-0.00674`** | **3** | `0.39091` | `0.4504` |
| **`SUB_B_SCHOOL_HEDGE`** | `0.38183` (retro) | `-0.00318` | 4 | **`0.37700`** | **`-0.00651`** | **3** | `0.39127` | `0.4566` |

*"Wins" here are counted against `xgb_v0`. `PROJECT_BOARD.md` counts wins against the 5-seed anchor `xgb_v0_5seed`, so some of its counts differ.*

**Generalization.**
- Sub A improves on every audit fold: `-0.00657`, `-0.00920` and `-0.00445`.
- P1 (the three-XGBoost portfolio with its own full-conf `l2=0.01` weights 0.3393 / 0.3274 / 0.3333) scores **`0.37902`** on audit, with folds `0.39484`, `0.37619`, `0.36603`.
- P1 had the better conf LOO score (`0.38231` vs P4's `0.38243`), so the audit result supports choosing the diverse P4 anyway.

**Fragility (informational only, and not a reason to reselect anything after the audit).** I dropped one member at a time from P4 and renormalised the frozen weights:

| P4 without | Audit RMSLE | Change |
| :--- | :---: | :---: |
| `wavenet_1dcnn` | `0.37846` | `+0.00169` |
| `xgb_v2c_notime_fin_raw` | `0.37701` | worse |
| `ridge_v2b_hl180` | `0.37688` | worse |
| `xgb_res_sd4w` | `0.37658` | slightly better |
| `lgb_v2b_fin_hl180` | `0.37650` | slightly better |
| `xgb_v2b_all_hl180` | `0.37633` | `-0.00044` (better) |

Equal weights score `0.37646` on audit and `0.382386` on conf. Both are at least as good as the fitted weights (`0.37677` audit, `0.382427` conf LOO).

**Sub B on audit.**
- Sub B is worse than Sub A on all 3 audit folds: `+0.00036`, `+0.00009`, `+0.00023`.
- It is also worse on SCHOOL rows in all 3 folds:

| Fold | Sub A SCHOOL | Sub B SCHOOL |
| :--- | :---: | :---: |
| audit_01 | `0.4986` | `0.5076` |
| audit_02 | `0.4249` | `0.4274` |
| audit_03 | `0.4236` | `0.4303` |

### 2.3 Axis 3 — Bit-exact arithmetic & log fidelity

**Conf matrix.**
- There are 113,190 clean conf rows (27,654 + 3 × 28,512), with identical row IDs across all 6 members.
- `true_log` agrees across archives to within `9.54e-07`: 3,230 rows in 17 archives built on another machine differ by one float32 rounding step. This has no effect on any metric.

**Weights at `l2 = 0.01`.**
- The saved weights match my SLSQP rerun exactly (`0.000e+00`).
- They match the closed-form KKT optimum (all weights positive) to within `9.315e-06`.
- Building Sub A from the KKT weights instead would move individual sales by at most `0.0149`.
- With no regularisation (`l2 = 0`), LightGBM would get a weight of `-0.105`. So `l2 = 0.01` mainly pulls the weights toward equal.

**Nested LOO** (recomputed values equal the saved ones to 8 decimals):

| Score | Value |
| :--- | :---: |
| conf_01 | `0.37363725` |
| conf_02 | `0.39131840` |
| conf_03 | `0.37858545` |
| conf_04 | `0.38616557` |
| Mean (conf_clean) | **`0.38242667`** |
| conf_2017 | `0.38535647` |

**Portfolio variants (all reproduced):**

| Portfolio | Nested LOO |
| :--- | :---: |
| P1 (3 × XGB) | `0.38231` (conf_2017 `0.38482`) |
| P4 + `tweedie_lgb_cal` | `0.38250` |
| P4 + `catboost_v0` | `0.38258` |
| P4 + `lgb_v2b_res_sd4w` | `0.38256` |
| P4 with `xgb_v2b_res_sd4w` swapped in | `0.38263` |
| Equal weights | `0.382386` |

**Post-processing checks (all reproduced):**

| Pooled nested-LOO variant | RMSLE |
| :--- | :---: |
| clip ≥ 0 only | `0.38255` |
| round the 24 integer-count families | `0.38962` |
| zero-threshold 0.05 | `0.38255` |
| zero-threshold 0.10 | `0.38260` |
| zero-threshold 0.15 | `0.38275` |

**Rebuilding the CSVs from `reports/preds/*.npz`.**
- The float32 path (as in `build_ensemble.py` L262) matches both CSVs with max diff **`0.000e+00`**.
- The float64 path differs by `0.005892` in sales, which is `4.766e-07` in log space.

**`submission_decision.md` diagnostics.** All of these reproduce exactly:
- Store 52: conf_03 `0.35492`, conf_04 `0.31863`, combined `0.33727`
- Store 8: `0.30530`
- Day 31: `0.42014`, vs `0.38062` on other days
- conf_01 Ambato holiday: `0.33394`, vs `0.32617` on other days
- By horizon, h13–16: `0.38096`, `0.38998`, `0.40662`, `0.41591`

**`experiment_log.csv`.**
- 43 rows match the 43 archives, with none missing and none extra.
- Recomputing every metric column, only 2 cells differ by more than 5-decimal rounding:
  - `lgb_v0.conf_2017_rmsle`: logged `0.3887`, recomputed `0.388693`
  - `baseline_lag16.conf_2017_rmsle`: logged `0.6633`, recomputed `0.663293`

### 2.4 Axis 4 — Final zip, schema & Kaggle slot evidence

**Zip package.**
- `final_submission_package.zip` is 690,463 bytes, SHA-256 `f62e00ae53022919250924238b459494429d0e88a24a0fa811990e899ed5cb4e`. `testzip()` reports no errors.
- All three entries are byte-identical to the files on disk:

| Entry | Bytes | CRC |
| :--- | :---: | :---: |
| `submission_a_primary.csv` | 787,615 | `5155f2f2` |
| `submission_b_hedge.csv` | 787,633 | `24c61f17` |
| `DESCRIPTION.md` | 5,025 | `aa5eda6a` |

**Schema of both CSVs.**
- Header is `id,sales`; shape is `(28512, 2)`; dtypes are int64 and float64.
- IDs equal `sample_submission.csv` in the same order (3000888..3029399), with 0 duplicates.
- 0 NaN, Inf or negative values; 9 exact zeros; max `14108.4996`.
- Mean sales: `439.7588` (A) and `440.0724` (B). Line endings are CRLF, which Kaggle accepts.

**A vs B.**
- The 27,648 non-school rows are identical (max diff `0.0`).
- On the 864 SCHOOL rows the 16-day totals are `38,406.0` (A) and `47,349.3` (B); the hedge models alone would give `50,931.3`.
- Per row, B is above A on only 38.7% of SCHOOL rows (mean Δlog `+0.033`, range `-0.244` to `+0.693`). The higher total comes from the large-volume stores.
- If the truth matched one submission exactly, the other would lose about **`+0.0008` RMSLE**.
- Each member's SCHOOL test total:

| Member | SCHOOL 16-day total |
| :--- | :---: |
| `xgb_v2b_all_hl180` | 34,243.4 |
| `xgb_v2c_notime_fin_raw` | 31,969.3 |
| `lgb_v2b_fin_hl180` | 33,151.4 |
| `xgb_res_sd4w` | 49,865.0 |
| `ridge_v2b_hl180` | 54,345.6 |
| `wavenet_1dcnn` | 44,216.3 |

**`SCHOOL AND OFFICE SUPPLIES` history** (units summed over all 54 stores, from `train.csv`):

| Year | Jul 16–31 | Aug 1–15 | Aug 16–31 | Sep 1–15 | Aug 2nd half / 1st half |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2014 | 928 | 0 | 0 | 16,507 | — |
| 2015 | 847 | 4,501 | 11,647 | 14,058 | **2.59×** |
| 2016 | 931 | 4,102 | 13,112 | 21,684 | **3.20×** |
| 2017 | 7,667 | **50,169** | (test) | — | — |

**How 2017 differs.**
- The 2017 surge begins around Jul 28; the first sizeable promos appear on Jul 27.
- Aug 1–15 sales are 12× those of 2016. Pichincha accounts for 42,922 units and Tungurahua for 6,240.
- Within 2017, Aug 1–7 sold 25,479 units and Aug 8–14 sold 22,160. That is a 13% week-over-week decline, while daily promos rose from about 101 to about 150.

**Test promos.**
- There are 2,937 SCHOOL promos in the test window.
- That averages 183.6 per day including the 734 promos on 08-16, or **146.9 per day without that day**, compared with 127.5 per day in Aug 1–15.

**Scenarios for Aug 16–31.**
- If the −13%/week decline continues, the total is about 39.6k.
- If sales stay flat at the second week's rate of 3,166 per day, the total is about 50.7k.
- If 2017 followed the 2015–16 shape (2.6–3.2× the first half), the total would be far higher.
- Sub A (38.4k) matches the decline scenario. Sub B (47.3k) sits between decline and flat.
- On every test day except 08-16, both submissions are below the Aug 1–15 average for the same weekday.

**Retroactive hedge sweep on conf** (Sub A LOO blended with the hedge on SCHOOL rows):

| α | conf_clean |
| :---: | :---: |
| 0 | `0.38243` |
| 0.25 | `0.38217` |
| 0.5 | `0.38197` |
| 0.75 | `0.38183` |
| 1.0 | `0.38174` |

At α=0.75, SCHOOL-only error moves as follows:

| Fold | Without hedge | With hedge (α=0.75) |
| :--- | :---: | :---: |
| conf_01 (Aug 2016, 2nd half) | `0.5482` | `0.5179` (better) |
| conf_02 | `0.7258` | `0.7371` (worse) |
| conf_03 | `0.4380` | `0.4436` (worse) |
| conf_04 (Aug 2017, 1st half) | `0.7279` | `0.6937` (better) |

### 2.5 Axis 5 — Edge cases & workspace hygiene

**Holidays.** The test window has exactly one holiday: 2017-08-24, the local holiday *Fundacion de Ambato*, which applies to stores 23 and 50.

**Ambato effect.** I compared stores 23/50 against all other stores, using mean log1p sales on the holiday vs the same weekday ±7 days:
- Historical effect: 2013 `+0.143`, 2014 `-0.009`, 2015 `+0.062`, 2016 `+0.053` (mean about `+0.062`).
- Sub A predicts `+0.122` for 2017 (`+0.071` at Ambato, `-0.051` elsewhere).
- The direction is right and the size is about twice the historical mean. It affects only 66 rows, so the impact is negligible.

**Month-end payday.**
- Across 25 months (2015-07 to 2017-07), the last day of the month averages `+0.049` (median `+0.037`) over the same weekday 7 days earlier.
- Sub A predicts `+0.053` for 08-31 vs 08-24, and `+0.013` vs 08-17.
- The mean log on 08-31 is `3.5260`, so there is no collapse at h=16; the lowest test day is 08-24 at `3.4733`.

**Stores 18, 25 and 52.** No store had a zero-sales day between 2017-06-01 and 2017-08-15.

| Store | Last 16 days of train (mean / log mean) | Sub A (mean / log mean) |
| :---: | :---: | :---: |
| 18 | 307.60 / 3.5123 | 290.21 / 3.4982 |
| 25 | 293.41 / 3.4287 | 248.05 / 3.2963 |
| 52 | 692.21 / 4.2559 | 660.13 / 4.1999 |

**BOOKS.**
- The last chain-wide BOOKS sale was on 2017-08-13. Since 2017-07-01 there were 54 units in total, on 46 non-zero store-days.
- Sub A predicts a mean of 0.0276 units (log mean 0.02679, max 0.208).
- Even if every BOOKS row sells zero, the added MSE is at most `4.7e-05`, which is negligible.

**Series with zero sales over the last 90 days** (2017-05-18 to 2017-08-15).
- There are 84 such store-family pairs, covering 1,344 test rows.
- Rows without a promo get a mean prediction of `0.0415` (log `0.0387`).
- **18 rows do carry a promo, and all 18 are on 2017-08-16.** 14 are LAWN AND GARDEN (16 promos each) and 4 are SCHOOL (14 promos each). Sub A predicts a mean of **`9.53`** for them (log `2.29`, max `19.90`).

**Series that have never sold** (zero sales from 2013-01-01 to 2017-08-15).
- There are 53 such pairs, covering 848 test rows.
- **3 of these rows carry a promo:** LAWN AND GARDEN at stores 14, 30 and 54 on 08-16, with 16 promos each. Sub A predicts **7.08–7.32** units for them.

**Day-1 promo spike.**
- The test has 30,539 promos on 08-16, against 16,524 and 16,117 on the previous two Wednesdays. That is **1.76×** the average of the prior four Wednesdays.
- By family, 08-16 promos are far above that family's average for 08-17 to 08-31:
  - LAWN AND GARDEN **30.9×** (every store has 12–16 promos; the family's maximum ever in train is 15)
  - PRODUCE 9.9×
  - LINGERIE 5.1×
  - SCHOOL 5.0×
- Sub A's mean log on 08-16 is `3.7553`, which is `+0.224` above the average of the four preceding actual Wednesdays (`3.5311`).
- 64 test rows have a member disagreement (std of log predictions) above 0.5: 42 SCHOOL, 20 LAWN AND GARDEN and 2 LINGERIE.
- The six biggest disagreements are all on 08-16. WaveNet predicts about 2.0 in log space, while the tree models predict about 4.3–5.3.

**`catboost_info`.**
- There are 0 such directories under `store-sales\`, both before and after my checks.
- One already exists at `C:\Users\o_iseri\Desktop\kaggle\house-prices\catboost_info`, last modified 2026-11-28 11:03. It belongs to a sibling project outside this workspace and was not created during this evaluation.

**Docs vs artifacts.**
- Every metric number of the form `0.3xxxx` in `PROJECT_BOARD.md` (36 distinct), `PROJECT_BOARD.html` (11) and `DESCRIPTION.md` (19) traces to a saved log, report or JSON, or to my recomputation.
- In `PRE_SUBMISSION_REVIEW.md`, 4 numbers aren't stored verbatim in any saved artifact. Three are truncated forms of LOO values I recomputed (e.g. `0.37363`); the fourth is the `lgb_v0` log value (`0.38870`).
- The text-level inconsistencies are listed under m5.

---

## 3. Newly Discovered Gaps, Mismatches, or Risks

### Critical

**None found.**

### Major

**M1 — The meaning of `onpromotion` appears to differ between train and test, so dormant series that carry test promos are likely over-predicted. This affects both slots.**

**What train shows.**
- Only 17 of 611,329 train rows with `onpromotion > 0` have `sales == 0` (0.003%, never more than 0.005% in any year from 2014 to 2017). In train, a promo effectively means the item sold.
- I looked for every case where a series in an open store had zero sales for 90 days and then received a promo (origins 2015-01 to 2017-07). There were 669 such rows across 132 series, and **every one of them had sales**. In the most recent fold, conf_04, all 28 such promo rows sold.

**What the models learned.** In test, Sub A predicts a mean log of **2.29–2.51** for promo rows on near-dead series, against **0.04–0.05** for their rows without a promo.

**What test shows.**
- 3 never-sold series and 15 more series that sold nothing for 90 days all carry promos on 2017-08-16 — something that never happens in train.
- My inference, which the data cannot confirm, is that test promos are recorded whether or not the items sell. Day 1 is also a chain-wide promo spike (1.76× overall, 30.9× for LAWN AND GARDEN).

**Exposure** (Sub A; Sub B is slightly higher):

| Rows | If they sell zero | If they sell at the series' no-promo level |
| :--- | :---: | :---: |
| 18 fully dormant promo rows | `+0.0045` RMSLE | `+0.0040` |
| 84 promo rows on series that were zero ≥90% of the last 90 days (70 SCHOOL, 14 LAWN AND GARDEN; 30 on 08-16) | `+0.025` (upper bound) | `+0.015` (upper bound) |

The 84-row figures are upper bounds, because some of those SCHOOL series may genuinely sell during the campaign.

**Why it wasn't caught.**
- Every CV fold uses train-side promo data, so this situation never appears in validation.
- It is not a code bug.
- No post-audit fix could be validated on the folds. See §4 for an optional way to measure it.

### Minor

**m1 — The "untouched" audit windows were slightly touched by tree-count and epoch calibration.**

| Inner hold-out | Window | Overlap with audit |
| :--- | :--- | :--- |
| tune_01 | 2017-01-31 to 02-15 | audit_02 on **1 day** (2017-01-31) |
| tune_03 | 2017-06-29 to 07-14 | audit_03 on **8 days** (2017-06-29 to 07-06) |

- Early stopping on these windows sets the number of trees for every tree model, including the `xgb_v0` baseline (`train_xgb.py` L69–80, `run_phase3b_batch1.py` L195, `run_phase3b_v2b.py` L213). It also sets WaveNet's epoch count (`train_wavenet_nn.py` L540–553).
- Each model gets one number, averaged over 3 hold-outs and applied to the baseline as well. So the relative audit deltas are probably barely affected.
- Still, audit_03 was not literally untouched, and the documents should say so.
- Ridge's alpha was chosen on the outer tune windows, which do not overlap the audit.

**m2 — The audit gain depends heavily on one high-variance member, and the fitted weights add nothing.**
- WaveNet is the worst member on conf (`+0.00910` vs `xgb_v0`, 0/4 wins, `conf_02 = 0.41020`) but the second-best on audit (`-0.00212`).
- Removing WaveNet costs the most on audit (`+0.00169`).
- The best single model on conf, `xgb_v2b_all_hl180`, is the weakest tree model on audit; it loses to `xgb_v0` on audit_01, and P4 scores better without it (`0.37633`).
- Equal weights are at least as good as the fitted weights on both tiers. With no regularisation, the optimum gives LightGBM a negative weight.
- **Implication:** treat the `-0.0067` audit gain as fold-dependent. The conf gain of `-0.0026` is the more conservative expectation.
- Do **not** reweight now. Doing so after seeing the audit would be selection bias.

**m3 — Sub B's conf score of `0.38183` is not a clean out-of-sample number, and the untouched audit does not confirm it.**
- The hedge members and α were set by hand through CLI arguments. `SESSION_HANDOFF.md` L47 and L66 record that they were chosen with the SCHOOL test total in mind (a target of "~49–51k") and Ridge's small conf_04 SCHOOL bias.
- `build_ensemble.py` never computes `0.38183` and no saved report stores it. I reproduced it as Sub A's LOO prediction blended with the α=0.75 hedge.
- On the untouched audit, Sub B loses to Sub A on 3/3 folds and on SCHOOL in 3/3 folds.
- In mitigation, none of the audit windows contains a back-to-school surge, while conf_04, which sits inside the 2017 surge, favours the hedge.
- So Sub B is still a legitimate regime hedge, but `0.38183` and "zero hand-tuned multipliers" overstate the evidence behind it.

**m4 — `verify_artifacts.py` is not read-only, and two of its PASS labels claim more than the code checks.**
- Running it overwrites three files in `reports/pre_submission_audit/` (L177–179).
- Step 4 is labelled "bit-exact", but it compares against a float64 rebuild with a `1e-2` tolerance (L130). The match is exact only on the float32 path, which I confirmed at `0.0`.
- Step 5 prints `[PASS]` without checking anything (L173).
- Its `ambato_other_mean_log_a` value (`3.7497`, computed over all other days) is the wrong comparison. Read naively, it suggests the holiday lowers sales, whereas the same-weekday comparison shows `+0.071`.
- `check_leakage.py` only covers the 101-feature v0 set. No script in the repo runs a canary on the v2b training panel; I ran one in this review and it passed.

**m5 — Text inconsistencies. None of them affects either CSV.**
1. **Status says SUBMITTED too early.** `PROJECT_BOARD.md` L7, `PROJECT_BOARD.html` L366 and L502, and `Prompt/store_sales_prediction_prompt.md` L3 all say **SUBMITTED**, but the evaluation brief describes the package as not yet uploaded.
2. **Wrong Ridge feature-set label.** `PROJECT_BOARD.md` L52 and `SESSION_HANDOFF.md` L38 describe `ridge_v2b_hl180` as using the `v2b_all` features. The code (`train_ridge_v2b.py` L27–32 excludes oil, month, day-of-year and Fourier k≥2; L207) and the log both say `v2b_notime`.
3. **`DESCRIPTION.md` (which is inside the zip):**
   - It calls `xgb_v2c_notime_fin_raw` the "Best Single", which is only true on audit; on conf the best single model is `xgb_v2b_all_hl180`.
   - It lists single-model conf scores under a "Conf Nested LOO Clean" heading.
   - It quotes "`183.6` test promos/day", which is 146.9/day without the 734-promo day 1.
   - It says "zero hand-tuned multipliers" (see m3).
4. **Incomplete rounding note.** `PRE_SUBMISSION_REVIEW.md` Axis 2 lists only `lgb_v0` as having a `1e-5` rounding mismatch. `baseline_lag16.conf_2017_rmsle` has the same issue.
5. **Diagnostics not stored anywhere.** The 8 diagnostic numbers in §3 of `submission_decision.md` exist in no saved artifact. They all reproduce exactly, so this is only a traceability gap.

**m6 — Day-1 (2017-08-16) predictions jump on the promo spike.**
- This has the same root as M1. The 1.76× chain-wide promo spike lifts Sub A's day-1 mean log by `+0.224` over recent Wednesdays.
- In 2016, train days with a 1.6–2.5× promo spike show lifts of only `-0.051` to `+0.160`.
- This is also where the members disagree most.
- It affects A and B identically; informational only.

**Nits.**
- Ridge's chosen `alpha = 10000` is the top of its search grid `[300, 1000, 3000, 10000]`, so the true optimum may lie beyond it.
- 3,230 OOF `true_log` values differ by one float32 rounding step between archives built on different machines; no metric is affected.
- Both CSVs use CRLF line endings.

---

## 4. Recommendation on Kaggle Slot 1 & Slot 2

**Slot 1 — `submissions/submission_a_primary.csv`: KEEP.**
- It has the strongest support:
  - an honest nested-LOO gain on conf (`0.38243`, 4/4 folds vs `xgb_v0`)
  - the best untouched-audit score of all candidates fixed before the audit (`0.37677`, better than every single member, than Sub B, and than P1 at `0.37902`)
  - exact reproducibility and clean packaging.

**Slot 2 — `submissions/submission_b_hedge.csv`: KEEP, but as a hedge for the school-supplies regime, not as a validated improvement.**
- It changes only the 864 SCHOOL rows, 3.0% of the test.
- Several pieces of evidence make "the surge holds" more plausible than Sub A's implied 23% drop:
  - In 2015 and 2016, Aug 16–31 sold 2.6–3.2× as much as Aug 1–15.
  - Test promos are higher than in Aug 1–15 (146.9/day vs 127.5/day, excluding day 1).
  - The fold inside the 2017 surge (conf_04) favours the hedge.
- Its small audit loss (`+0.00023`) comes from windows that contain no surge.
- The stakes are small. If the truth matched either submission exactly, the other would lose only about `0.0008` RMSLE.
- Neither submission covers the upside where the 2015–16 seasonal ramp repeats.

**Slot mechanics.** `COMPETITION_BRIEF.md` L15 says the whole test set is scored on the public leaderboard. If that is right, both true scores will be visible immediately after upload, and choosing between the slots carries no hidden-split risk.

**Optional, outside the frozen package (your call).**
- To measure M1 directly, you could spend one daily submission on a copy of Sub A in which only the 18 fully dormant 08-16 promo rows (or just the 3 never-sold rows) are reset to that series' no-promo prediction.
- The stakes are about ±0.004 RMSLE.
- This would be a change informed by the leaderboard after the audit. It should replace a frozen slot only if the leaderboard difference is unambiguous.
- Do not change weights, members or features based on the audit fragility numbers in §2.2; that would introduce post-audit selection bias.
