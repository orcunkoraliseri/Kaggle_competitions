# Pre-Submission Adversarial Audit Report — Store Sales (`PRE_SUBMISSION_REVIEW.md`)

**Date:** 2026-11-29  
**Auditor Role:** Independent Adversarial Pre-Submission Auditor  
**Workspace:** `C:\Users\o_iseri\Desktop\kaggle\store-sales\`  
**Audited Deliverables:**
- Primary Candidate: [`submissions/submission_a_primary.csv`](submissions/submission_a_primary.csv)
- Hedge Candidate: [`submissions/submission_b_hedge.csv`](submissions/submission_b_hedge.csv)
- Frozen Phase 4 Config: [`reports/phase4_ensemble_summary.json`](reports/phase4_ensemble_summary.json), [`reports/phase4_ensemble_report.txt`](reports/phase4_ensemble_report.txt), [`reports/submission_decision.md`](reports/submission_decision.md)
- Phase 5 Audit Artifacts: [`scripts/audit/verify_artifacts.py`](scripts/audit/verify_artifacts.py), [`scripts/audit/run_audit_tier.py`](scripts/audit/run_audit_tier.py), [`reports/pre_submission_audit/audit_results.json`](reports/pre_submission_audit/audit_results.json), [`reports/pre_submission_audit/audit_report.txt`](reports/pre_submission_audit/audit_report.txt)

---

## Executive Evidence Summary

| Audit Axis | Independent Verification Scope | Key Quantitative Result | Status |
| :--- | :--- | :--- | :---: |
| **1. Temporal Leakage & Audit Replication** | Disjoint 10-fold CV, 43 Phase 3/4 `.npz` tier check, live 3-part causal canaries (`v0` + `v2b`), untouched `audit_01..03` fresh seeds `[701, 702, 703]` | 0 audit rows/seeds in Phase 3/4; canaries bit-identical; Sub A `audit_clean = 0.37677` (`-0.00674` vs `xgb_v0`, `3/3` wins) | **PASS** |
| **2. Code-to-Plan & Log Fidelity** | 43 `experiment_log.csv` rows vs 43 `.npz` archives, `config_json` vs training scripts, `RMSLE` definition | 43/43 1-to-1 match; exact hyperparameter/n_est/alpha/epoch parity (`lgb_v0` `conf_2017` `1e-5` rounding only) | **PASS** |
| **3. Bit-Exact Arithmetic Repro** | Recomputed SLSQP (`l2=0.01`), nested LOO, Sub A/B CSVs, and `audit_preds/*.npz` blends | SLSQP weights diff `0.000e+00`; Sub A/B `float32` sales diff `0.000e+00` (`float64` diff `0.00589`) | **PASS** |
| **4. Schema, Contract & Hygiene** | Schema/ID alignment vs `sample_submission.csv`, NaN/Inf/bounds, quantiles, `catboost_info` scan, 7 raw CSVs | `(28512, 2)`, IDs `3000888..3029399`, `0` NaN/Inf/neg, `0` `catboost_info` dirs, 7/7 raw CSVs intact | **PASS** |
| **5. Edge Cases, Diversity & Portfolio** | Aug 24 Ambato, Aug 31 payday, Stores 18/25/52, `BOOKS`, 90d-zero pairs, `SCHOOL`, 4-family spread, pruning & post-proc | Non-`SCHOOL` diff `0.0`; `BOOKS` `log_mean=0.02679`; `90d` zero `promo>0` reacts (`9.53` vs `0.04`); pruning & no-rounding verified | **PASS** |
| **6. Final Lock vs Risk** | Post-Phase-4/5 modification risk vs zero blocking defects | Zero blocking defects; lock frozen deliverables as-is to avoid post-audit selection bias | **GO** |

---

## Axis 1: Temporal Leakage, Horizon Alignment & Untouched Fresh-Seed Replication

### 1.1 Disjoint CV & Strict Tier Separation
- Independently verified [`reports/folds.csv`](reports/folds.csv): all 10 folds (`tune_01..03`, `conf_01..04`, `audit_01..03`) satisfy `val_start = origin_date + 1d`, `val_end - val_start = 15d` (exact 16-day horizon), **zero date overlap** across all 10 windows, `n_raw_rows = 28,512` per fold, and exact `n_clean_rows` (`27,654` on `conf_01`, `28,479` on `audit_01`, `28,512` elsewhere).
- Inspected all 43 Phase 3/4 prediction archives in `reports/preds/*.npz`: confirmed **0 `audit` tier rows** and **0 `[701, 702, 703]` seeds** across every archive.

### 1.2 Feature Causality & Live Canary Audit
- Inspected [`src/store_sales/features.py`](src/store_sales/features.py), [`src/store_sales/features_v2.py`](src/store_sales/features_v2.py), [`src/store_sales/features_v2b.py`](src/store_sales/features_v2b.py), and [`scripts/train_wavenet_nn.py`](scripts/train_wavenet_nn.py):
  - `promo_next1d` and `promo_diff_next1d` (`features_v2b.py` L101–107): explicitly initialized to `NaN` and populated only for `h=1..15` (`i0 + 2 .. i0 + 16`), leaving `h=16` 100% `NaN`.
  - `yoy_lift_hier`, `yoy_lift_sf`, `yoy_lift_fam` (`features.py` L587–600; `train_wavenet_nn.py` L207–214): slice `log_hist[idx_d - 364 - 7 : idx_d - 364 + 8]`, bounded strictly `<= i0 - 341 < i0`.
  - `dom_lift_*` (`features_v2.py` L329–374): demeaned per calendar month within trailing `365d` of `log_hist[: i0 + 1]` (`<= t0`).
  - `transactions` (`features.py` L418, L465–470, L583–584): `tx_hist = cache.tx_log_mat[: i0 + 1]` strictly `<= t0` (`transactions.csv` ends `2017-08-15`).
  - `oil_ffill` (`features.py` L309–310, L420, L616–618): strict causal `.ffill()` (`2013-01-01` stays `NaN`, zero backfill), sliced `<= i0 + 16` (`oil.csv` spans `2013-01-01..2017-08-31`).
  - `holidays_events.csv` (`2012-03-02..2017-12-26`): deterministic calendar mapping to `(date, store_nbr)`.
  - Training panels (`features.py` L696, `run_phase3b_v2b.py` L98, `run_audit_tier.py` L123, `train_wavenet_nn.py` L372): `last_train_t0 = eval_t0 - 16d`, asserting `max(target_date) <= eval_t0`.
- Executed live causal leakage canaries:
  - [`scripts/audit/verify_artifacts.py`](scripts/audit/verify_artifacts.py): `causal_v0` (101 features) and `v2b` (149 features) bit-identical under future mutation.
  - [`scripts/check_leakage.py`](scripts/check_leakage.py): 3-part canary (`X_eval(t0)`, `X_train(t0)+y_train(t0)`, and sampled `t0_train`) passed on `2016-08-15`, `2017-07-30`, and `2017-08-15`.
  - Independent 3-part `v2b` canary (`149` features on `2017-03-15` & `2017-02-27`, verifying `promo_next1d` & `promo_diff_next1d` `NaN` at `h=16`): **PASS**.
  - *Verification caveat:* `train_wavenet_nn.run_neural_leakage_canary` could not be executed locally because `torch` is not installed in `.venv` (WaveNet and `run_audit_tier.py` ran on the CUDA/PyTorch environment); static audit of `NeuralPanelPrecomp.extract_origin_tensors` confirms strict `<= i0` (sales/tx/base) and `<= i0 + 16` (promo/cal/holidays) slicing, and `run_audit_tier.py` L364 executes `run_neural_leakage_canary(cache)` before audit training.

### 1.3 Untouched Audit Tier Replication (`audit_01..03`, Fresh Seeds `[701, 702, 703]`)
- Verified all 9 archives in `reports/pre_submission_audit/audit_preds/*.npz`:
  - Strictly `tier == "audit"` (`85,536` rows across `audit_01=2016-07-30`, `audit_02=2017-01-15`, `audit_03=2017-06-20`).
  - Strictly fresh seeds `[701, 702, 703]` (with deterministic `ridge_v2b_hl180` using tune-selected `alpha=10000.0`).
  - Exact tune-calibrated iteration/epoch counts (`xgb_v0=976`, `xgb_v2b_all_hl180=1085`, `xgb_v2c_notime_fin_raw=2671`, `lgb_v2b_fin_hl180=1800`, `xgb_res_sd4w=880`, `wavenet_1dcnn=12`) and exact frozen Phase 4 weights applied with **zero refitting**.

| Model / Portfolio | `conf_clean` (Phase 3/4) | `audit_clean` (Phase 5) | `d_v0` (Audit) | `w/3` | `audit_active_clean` | `audit_raw` | `audit_01` | `audit_02` | `audit_03` | `s52_a3` | `sch_audit` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `xgb_v0` (Baseline) | `0.38501` | `0.38351` | `+0.00000` | `0/3` | `0.38596` | `0.39117` | `0.39748` | `0.38344` | `0.36962` | `0.35350` | `0.46524` |
| `xgb_v2b_all_hl180` | `0.38347` | `0.38144` | `-0.00207` | `2/3` | `0.38387` | `0.38877` | `0.39796` | `0.37808` | `0.36827` | `0.35691` | `0.47136` |
| `xgb_v2c_notime_fin_raw` | `0.38374` | `0.37935` | `-0.00417` | `3/3` | `0.38177` | `0.38684` | `0.39699` | `0.37544` | `0.36562` | `0.35164` | `0.47103` |
| `lgb_v2b_fin_hl180` | `0.38410` | `0.38063` | `-0.00288` | `3/3` | `0.38306` | `0.38773` | `0.39704` | `0.37707` | `0.36779` | `0.35462` | `0.46386` |
| `xgb_res_sd4w` | `0.38513` | `0.38360` | `+0.00009` | `1/3` | `0.38605` | `0.39130` | `0.39789` | `0.38330` | `0.36962` | `0.34407` | `0.47025` |
| `ridge_v2b_hl180` | `0.39270` | `0.38914` | `+0.00563` | `0/3` | `0.39162` | `0.39651` | `0.40354` | `0.38913` | `0.37475` | `0.36328` | `0.47355` |
| `wavenet_1dcnn` | `0.39410` | `0.38139` | `-0.00212` | `2/3` | `0.38382` | `0.38909` | `0.39886` | `0.37731` | `0.36801` | `0.34198` | `0.48649` |
| **`SUB_A_PRIMARY`** | **`0.38243`** | **`0.37677`** | **`-0.00674`** | **`3/3`** | **`0.37917`** | **`0.38436`** | **`0.39091`** | **`0.37424`** | **`0.36517`** | **`0.34717`** | **`0.45037`** |
| **`SUB_B_SCHOOL_HEDGE`** | `0.38183`* | **`0.37700`** | **`-0.00651`** | **`3/3`** | **`0.37940`** | **`0.38458`** | **`0.39127`** | **`0.37433`** | **`0.36540`** | **`0.34695`** | `0.45660` |

*\*`SUB_B_SCHOOL_HEDGE` `conf_clean` (`0.38183`) is the retroactive nested-LOO evaluation on `conf_01..04`.*

- **Zero overfit collapse or sign flip:** `SUB_A_PRIMARY` improves over `xgb_v0` by `-0.00674` on untouched `audit` (exceeding its `-0.00258` gain over `xgb_v0` on `conf`), wins `3/3` audit folds, beats the best single audit model (`xgb_v2c_notime_fin_raw`, `0.37935`) by `-0.00258`, and reduces `SCHOOL` error on audit (`0.45037` vs `0.46524`) and Store 52 error (`0.34717` vs `0.35350`). Notably, `wavenet_1dcnn` (`0.38139`, `-0.00212`) and `xgb_v2c_notime_fin_raw` (`0.37935`, `-0.00417`) generalize strongly out-of-sample, validating both the 4-family ensemble selection (`P4` over `P1`) and time-proxy pruning (`v2c_notime`).

---

## Axis 2: Strict Code-to-Plan & Log Fidelity

- **1-to-1 Log & Archive Match:** [`reports/experiment_log.csv`](reports/experiment_log.csv) contains `43` runs matching all `43` `.npz` archives in `reports/preds/` with zero missing or orphaned runs.
- **Metric Recomputation:** Recomputing `summarize_oof` across all 43 archives yielded zero discrepancies (`> 1e-5`) except benign `1e-5` rounding differences on `lgb_v0` (`conf_2017_rmsle = 0.38870` in `experiment_log.csv` vs `0.38869` recomputed) and `baseline_lag16` (`conf_2017_rmsle = 0.6633` vs `0.663293` recomputed). *(Also see independent external second-opinion confirmation in [`IMP/EXTERNAL_EVAL_REVIEW.md`](IMP/EXTERNAL_EVAL_REVIEW.md), Verdict: `GO`, noting the `1d`/`8d` inner-holdout early-stopping overlap with `audit_02`/`audit_03` and the Day-1 dormant-series promo test-distribution risk `M1`.)*
- **Config Parity:** Verified `config_json` in all 6 frozen ensemble `.npz` archives and `xgb_v0.npz` matches [`scripts/train_xgb.py`](scripts/train_xgb.py), [`scripts/run_phase3b_batch1.py`](scripts/run_phase3b_batch1.py), [`scripts/run_phase3b_v2b.py`](scripts/run_phase3b_v2b.py), [`scripts/train_ridge_v2b.py`](scripts/train_ridge_v2b.py), [`scripts/train_wavenet_nn.py`](scripts/train_wavenet_nn.py), and [`scripts/audit/run_audit_tier.py`](scripts/audit/run_audit_tier.py):
  - `xgb_v0`: `101` feats, `n_estimators=976`, `lr=0.05`, `colsample=0.8`.
  - `xgb_v2b_all_hl180`: `149` feats (`v2b_all`), `n_estimators=1085`, `hl=180.0`, `lr=0.05`, `colsample=0.75`.
  - `xgb_v2c_notime_fin_raw`: `131` feats (`v2c_notime`), `n_estimators=2671`, `hl=None`, `lr=0.025`, `min_child=60`, `colsample=0.70`, `reg_lambda=8.0`.
  - `lgb_v2b_fin_hl180`: `149` feats (`v2b_all`), `n_estimators=1800`, `hl=180.0`, `lr=0.025`, `num_leaves=79`, `min_child=60`, `colsample=0.70`, `reg_lambda=8.0`.
  - `xgb_res_sd4w`: `101` feats (`causal_v0`), `baseline_mode=sd4w_shrunk`, `n_estimators=880`, `lr=0.05`.
  - `ridge_v2b_hl180`: `v2b_notime` (33 per-family Ridge), `alpha=10000.0`, `hl=180.0`.
  - `wavenet_1dcnn`: `hist_len=112`, `epochs=12`, `origin_stride=2`, `batch_size=4096`, `lr=0.002`.
- **Metric Definition:** Verified `compute_rmse_log` in [`src/store_sales/io.py`](src/store_sales/io.py) computes `sqrt(mean((clip(pred_log, 0, inf) - true_log)^2))` consistently across training, Phase 4 ensembling, and Phase 5 auditing.

---

## Axis 3: Bit-Exact Arithmetic Reproducibility

- **Phase 4 SLSQP & Nested LOO:** Independently re-ran `SLSQP` (`l2_reg = 0.01`) on `conf_01..04`:
  - Full-conf weight difference vs [`reports/phase4_ensemble_summary.json`](reports/phase4_ensemble_summary.json): **`0.000e+00`**.
  - Nested LOO fold scores matched to `1e-8`: `conf_01 = 0.37363725`, `conf_02 = 0.39131840`, `conf_03 = 0.37858545`, `conf_04 = 0.38616557` (`conf_clean = 0.38242667`, `conf_2017 = 0.38535647`).
- **Submission CSV Reproducibility:** Recomputed `submission_a_primary.csv` and `submission_b_hedge.csv` directly from the 6 `reports/preds/*.npz` archives and `phase4_ensemble_summary.json`:
  - Casting the blended log predictions to `float32` (matching [`scripts/build_ensemble.py`](scripts/build_ensemble.py) L262 & L290): **`max_abs_diff = 0.00000000e+00`** in sales space for both Sub A and Sub B.
  - Keeping the blend in `float64` (as in `verify_artifacts.py`): `max_abs_diff = 0.00589171` in sales (`4.766e-7` in `log1p` space at max sales `14,108.50`), confirming the `0.005892` value in [`reports/pre_submission_audit/verify_artifacts.txt`](reports/pre_submission_audit/verify_artifacts.txt) is strictly `float32` vs `float64` rounding.
- **Audit Archive Reproducibility:** Recomputed `submission_a_primary_audit` and `submission_b_hedge_audit` from the 6 member `audit_preds/*.npz` archives (`max_abs_diff < 1e-6` in `log1p` space), and verified all metrics in `audit_results.json` / `audit_report.txt` match `audit_preds/*.npz` within `< 1e-5`.

---

## Axis 4: Submission Contract, Schema & Workspace Hygiene

- **Schema & Alignment (verified against `data/raw/sample_submission.csv`):**
  - `submissions/submission_a_primary.csv`: shape `(28512, 2)`, header `["id", "sales"]`, exact `id` match (`3000888..3029399`), `0` NaN/Inf/negative values (`min = 0.0`), `mean = 439.7588`, `std = 1177.1744`, `log_mean = 3.61910`, `log_std = 2.46227`, `q50 = 28.1758`, `q90 = 1147.9903`, `q99 = 6231.7733`, `max = 14108.4996`, `zero_rate = 0.00032` (`9` exact zeros).
  - `submissions/submission_b_hedge.csv`: shape `(28512, 2)`, header `["id", "sales"]`, exact `id` match (`3000888..3029399`), `0` NaN/Inf/negative values (`min = 0.0`), `mean = 440.0724`, `std = 1177.1392`, `log_mean = 3.62009`, `log_std = 2.46367`, `q50 = 28.3434`, `q90 = 1147.9903`, `q99 = 6231.7733`, `max = 14108.4996`, `zero_rate = 0.00032` (`9` exact zeros).
  - Recent 16-day train reference (`2017-07-31..2017-08-15`): `mean = 467.1429`, `log_mean = 3.62736`, `zero_rate = 0.14576`. The `0.00032` submission zero rate is expected under squared-error optimization in `log1p` space (point estimates `E[log1p(y)] > 0` for intermittent series).
- **Workspace & Raw Data Hygiene:** `0` `catboost_info/` directories anywhere under `store-sales/`; all 7 raw CSVs loaded cleanly with expected bounds (`train` `3,000,888` rows `2013-01-01..2017-08-15`; `test` `28,512` rows `2017-08-16..2017-08-31`; `oil` `1,218` rows `2013-01-01..2017-08-31`; `holidays_events` `350` rows `2012-03-02..2017-12-26`; `transactions` `83,488` rows `2013-01-01..2017-08-15`).

---

## Axis 5: Test-Set Edge Cases, Diversity & Portfolio Optimality

- **Local Holiday (`2017-08-24`, Ambato, Stores `23, 50`):** Sub A predicts `mean_log = 3.7095` (`mean_sales = 361.80`) vs `3.6383` (`350.46`) on non-holiday Thursdays (`08-17`, `08-31`) at those stores, and vs `3.4642` at all other stores on `08-24`.
- **Month-End Payday (`2017-08-31`, `h=16`, Thu):** Sub A predicts `mean_log = 3.5260` (`mean_sales = 381.42`) vs `3.4934` (`360.17`) on non-month-end Thursdays (`08-17`, `08-24`), reflecting payday lift without `h=16` collapse.
- **Closure & New-Store Regimes:**
  - Store `18`: recent 16d train `307.60` (`log_mean 3.5123`) -> Sub A `290.21` (`log_mean 3.4982`).
  - Store `25`: recent 16d train `293.41` (`log_mean 3.4287`) -> Sub A `248.05` (`log_mean 3.2963`).
  - Store `52`: recent 16d train `692.21` (`log_mean 4.2559`) -> Sub A `660.13` (`log_mean 4.1999`), consistent with strong `audit_03` accuracy (`0.34717`).
- **`BOOKS` & Recent-Zero Series:**
  - `BOOKS`: recent 16d train `mean_sales = 0.0104` (`log_mean = 0.00689`) -> Sub A `mean_sales = 0.0276` (`log_mean = 0.02679`, `max = 0.2080`).
  - Trailing-90d all-zero pairs (`84` pairs = `1,344` test rows; `18` rows with `onpromotion > 0`): Sub A predicts `mean = 0.0415` when `onpromotion == 0` and `mean = 9.5316` (`max = 19.9004`) when `onpromotion > 0`, confirming promotional activation is preserved.
- **`SCHOOL AND OFFICE SUPPLIES` (`864` rows, Sub A vs Sub B):**
  - Sub B is **bit-identical** to Sub A on all other `32` families (`27,648` rows, `max_abs_diff = 0.0`).
  - Trailing train (`2017-08-01..15`) totaled `50,169.0` units (`3,344.6/day`, `127.5 promos/day`); test promotions average `183.6/day` (`734` on `08-16`). Sub A (`38,406.0` total, `2,400.4/day`) hedges partial reversion; Sub B (`47,349.3` total, `2,959.3/day`) hedges campaign continuation via `0.25*SubA + 0.75*(0.50*ridge_v2b_hl180 + 0.50*xgb_res_sd4w)` with zero hand-tuned multipliers.
- **Diversity, Pruning & Post-Processing:**
  - Verified pairwise `pred_diff_std` matrix (`0.1260` between `ridge_v2b_hl180` and `wavenet_1dcnn`; `0.1028–0.1148` across Ridge/WaveNet vs GBDTs; `0.0706–0.0725` for residual `xgb_res_sd4w` vs raw GBDTs).
  - Independently verified nested-LOO pruning of `tweedie_lgb_cal` (`0.38250`), `catboost_v0` (`0.38258`), and `lgb_v2b_res_sd4w` (`0.38256`) vs `P4` (`0.38243`).
  - Independently verified zero ad-hoc post-processing: integer rounding on the 24 count families degrades pooled nested-LOO RMSE (`0.38962` vs `0.38255`), and zero-thresholding ties/degrades (`tau=0.05` `0.38255`, `0.10` `0.38260`, `0.15` `0.38275`).

---

## Axis 6: Remaining High-ROI Actions vs Overfitting Risk + Final Verdict

- **No Further Tuning Warranted:** Both `conf` nested LOO and untouched `audit_01..03` fresh-seed evaluations confirm strong, consistent gains over `xgb_v0` (`-0.00674` on audit, `3/3` wins) and over every individual family. Modifying weights, features, or post-processing after unlocking `audit_01..03` would introduce post-audit selection bias with no justified upside.
- **Non-Blocking Observations:**
  1. `lgb_v0` `conf_2017_rmsle` is `0.38870` in `experiment_log.csv` vs `0.38869` recomputed (`1e-5` rounding artifact; `lgb_v0` is not in the final ensemble).
  2. `verify_artifacts.py` compares `float64` recomputed blends against `float32`-cast CSV outputs (`0.005892` max sales diff); exact `float32` recomputation gives `0.0` diff.
  3. WaveNet's `run_neural_leakage_canary` requires PyTorch (absent from local `.venv`) and was verified statically plus via `run_audit_tier.py`'s runtime assertion.

### **Verdict: GO**

Both [`submissions/submission_a_primary.csv`](submissions/submission_a_primary.csv) and [`submissions/submission_b_hedge.csv`](submissions/submission_b_hedge.csv) pass all technical, causal, arithmetic, schema, and untouched-audit generalization gates with zero blocking defects and are cleared for Phase 6 final packaging and Kaggle submission.
