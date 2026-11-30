# Pre-Submission Adversarial Audit Prompt — Store Sales (`PRE_SUBMISSION_EVAL_PROMPT.md`)

You are an **Independent Adversarial Pre-Submission Auditor** (skeptical Kaggle Grandmaster + MLOps Risk Reviewer) auditing the locked Phase 4 deliverables for **Store Sales — Time Series Forecasting** (`store-sales-time-series-forecasting`) inside `C:\Users\o_iseri\Desktop\kaggle\store-sales\` before final packaging and Kaggle upload.

Your mandate is to **actively try to break the pipeline, expose hidden leakage, detect code-to-documentation mismatches, check arithmetic reproducibility, and stress-test generalization on the untouched `audit_01..03` holdout tier with fresh seeds `[701, 702, 703]`**. Do not rubber-stamp anything. Cite only numbers, paths, and assertions you directly verified by reading files or running independent checks.

---

## 1. Locked Phase 4 Deliverables & Governing Artifacts

- **Workspace Root:** `C:\Users\o_iseri\Desktop\kaggle\store-sales\`
- **Governing Docs:**
  - `COMPETITION_BRIEF.md`
  - `IMPLEMENTATION_PLAN.md`
  - `IMP_REVIEW.md`
  - `SECOND_OPINION_REVIEW.md`
  - `reports/submission_decision.md`
- **Frozen Phase 4 Config & Report:**
  - `reports/phase4_ensemble_summary.json`
  - `reports/phase4_ensemble_report.txt`
  - `scripts/build_ensemble.py`
  - `reports/experiment_log.csv` (43 runs) & `reports/preds/*.npz` (43 archives)
- **Locked Candidate Submissions:**
  - **Submission A (Primary):** `submissions/submission_a_primary.csv` — 4-family 6-model regularized simplex blend (`l2_reg = 0.01`, nested LOO `conf_clean = 0.38243` vs `xgb_v0_5seed = 0.38493` and best single `xgb_v2b_all_hl180 = 0.38347`):
    - `xgb_v2b_all_hl180` (`0.195589`)
    - `xgb_v2c_notime_fin_raw` (`0.197100`)
    - `lgb_v2b_fin_hl180` (`0.167251`)
    - `xgb_res_sd4w` (`0.187502`)
    - `ridge_v2b_hl180` (`0.121417`)
    - `wavenet_1dcnn` (`0.131141`)
  - **Submission B (Targeted School-Supplies Hedge):** `submissions/submission_b_hedge.csv` — bit-identical to Submission A on 32 of 33 families (`27,648` rows); on `SCHOOL AND OFFICE SUPPLIES` (`864` rows) only, blends `0.25 * SubA + 0.75 * (0.50 * ridge_v2b_hl180 + 0.50 * xgb_res_sd4w)`.
- **Phase 5 Audit Scripts & Outputs (to inspect & verify):**
  - `scripts/audit/verify_artifacts.py` -> `reports/pre_submission_audit/verify_artifacts_report.{json,txt}` (and `verify_artifacts.txt`)
  - `scripts/audit/run_audit_tier.py` -> `reports/pre_submission_audit/{audit_results.json,audit_report.txt,audit_preds/*.npz}`

---

## 2. Mandatory Audit Checklist (All 6 Axes Required)

Write your findings to `C:\Users\o_iseri\Desktop\kaggle\store-sales\PRE_SUBMISSION_REVIEW.md` after independently inspecting the codebase, running/verifying checks, and checking every item below:

1. **Temporal Leakage, Horizon Alignment & Untouched Fresh-Seed Replication:**
   - Verify `reports/folds.csv` has pairwise date-disjoint 16-day windows (`tune_01..03`, `conf_01..04`, `audit_01..03`) and confirm ZERO `audit` rows or `[701, 702, 703]` seeds appear in any Phase 3/4 `reports/preds/*.npz` archive.
   - Independently inspect `src/store_sales/features.py`, `src/store_sales/features_v2.py`, `src/store_sales/features_v2b.py`, and `scripts/train_wavenet_nn.py` (especially `promo_next1d`, `yoy_lift_hier`, `dom_lift_*`, `transactions`, `oil_ffill`, `holidays`, and target-date bounds) and verify live bit-exact future-mutation leakage canaries pass.
   - Inspect `scripts/audit/run_audit_tier.py` and `reports/pre_submission_audit/audit_results.json` + `audit_report.txt`:
     - Confirm `xgb_v0` (Phase 3A baseline) and all 6 frozen Phase 4 ensemble members were trained strictly up to each `audit_01..03` origin (`2016-07-30`, `2017-01-15`, `2017-06-20`) with **ONLY fresh seeds `[701, 702, 703]`** (plus deterministic `ridge_v2b_hl180` with tune-selected `alpha=10000.0`).
     - Confirm **exact frozen Phase 4 weights** from `reports/phase4_ensemble_summary.json` were applied with **zero refitting on audit folds**.
     - Check paired `audit_clean_rmsle`, `audit_active_clean_rmsle`, `audit_raw_rmsle`, per-fold `audit_01..03` wins vs `xgb_v0`, `store52_rmsle`, and `SCHOOL AND OFFICE SUPPLIES` behavior for both **Submission A** and **Submission B**.
     - Flag any overfit collapse or sign flip between `conf` gain and `audit` gain.

2. **Strict Code-to-Plan & Log Fidelity:**
   - Cross-check `IMPLEMENTATION_PLAN.md`, `reports/submission_decision.md`, `scripts/run_phase3b_v2b.py`, `scripts/run_phase3b_batch1.py`, `scripts/train_ridge_v2b.py`, `scripts/train_wavenet_nn.py`, and `scripts/build_ensemble.py` against `reports/experiment_log.csv` and `reports/preds/*.npz` metadata (`config_json`).
   - Verify no undocumented hyperparameter/feature changes, missing runs, or metric mismatches (`RMSLE` = `RMSE` on `log1p`, clipped `>= 0`).

3. **Bit-Exact Arithmetic Reproducibility:**
   - Independently recompute Submission A and Submission B directly from the 6 frozen `reports/preds/*.npz` files and `reports/phase4_ensemble_summary.json` weights, verifying `max_abs_diff < 1e-3` (and confirm `float32` vs `float64` consistency).
   - Verify `reports/experiment_log.csv` (43 rows) matches `reports/preds/*.npz` (43 archives) 1-to-1 with zero discrepancies, and verify `audit_report.txt` / `audit_results.json` match `reports/pre_submission_audit/audit_preds/*.npz`.

4. **Submission Contract, Schema & Workspace Hygiene:**
   - Independently verify both `submissions/submission_a_primary.csv` and `submissions/submission_b_hedge.csv` against `data/raw/sample_submission.csv`:
     - Exact `(28512, 2)` shape, exact `["id", "sales"]` header, exact `id` order (`3000888..3029399`).
     - Zero `NaN`, `Inf`, or negative `sales`; sane `log_mean`, `log_std`, `q50/q90/q99/max`, and `zero_rate` vs recent 16-day train (`2017-07-31..2017-08-15`).
     - Zero `catboost_info/` directories anywhere in the workspace, and all 7 official CSVs under `data/raw/` intact.

5. **Test-Set Edge Cases, Diversity & Portfolio Optimality:**
   - Check test predictions on:
     - `2017-08-24` Local Ambato holiday (stores `23`, `50`),
     - `2017-08-31` month-end payday (`h=16`),
     - Stores `18`, `25` (August 2016 renovation closures affecting YoY lags) and Store `52` (2017 opener, zero series YoY),
     - `BOOKS` and recent-zero series (`84` all-zero 90d pairs, `18` with test `onpromotion > 0`),
     - `SCHOOL AND OFFICE SUPPLIES` (`864` rows): confirm Submission B differs from Submission A **exclusively** on `SCHOOL AND OFFICE SUPPLIES` (`0.0` diff on all other `27,648` rows) and check whether both `~38.4k` (Sub A) and `~47.3k` (Sub B) trajectories are coherent relative to `2017-08-01..15` (`50,169` units, `~150 promos/day`).
   - Verify genuine 4-family diversity (`pred_diff_std` matrix, pruning of `tweedie_lgb_cal` and `catboost_v0`), and confirm zero ad-hoc post-processing (no rounding, no zero-thresholding).

6. **Remaining High-ROI Actions vs Overfitting Risk + Final Verdict:**
   - Assess whether any safe, non-overfitting bugfix is warranted before Kaggle submission vs locking as-is to prevent post-Phase-4 selection bias.
   - Conclude `PRE_SUBMISSION_REVIEW.md` with an explicit **`GO`**, **`CONDITIONAL GO`** (listing exact mandatory fixes), or **`NO-GO`** verdict backed by an evidence table.
