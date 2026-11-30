# Store Sales — Canonical Prediction & Maintenance Prompt (`store_sales_prediction_prompt.md`)

Use this prompt at **SUBMITTED** (`Public LB = 0.39301` via `submissions/ready_to_submit.zip`, `2026-11-29`) status to reproduce, verify, or maintain the frozen Kaggle *Store Sales — Time Series Forecasting* (`store-sales-time-series-forecasting`) inference pipeline without re-introducing temporal leakage, post-audit selection bias, or workspace drift. Note: `ready_to_submit.zip` contains both CSVs (Kaggle scores one CSV per zip); upload `submissions/ready_to_submit/submission_b_hedge.csv` standalone if testing Slot 2 separately.

---

## 1. Frozen Task Scope & Data Contract

- **Workspace:** `C:\Users\o_iseri\Desktop\kaggle\store-sales\`
- **Python Environment:** `C:\Users\o_iseri\Desktop\kaggle\store-sales\.venv\Scripts\python.exe` (CPU inference/verification locally; PyTorch WaveNet training requires GPU/PyTorch env such as `/speed-scratch/o_iseri/store_sales/.venv/bin/python` submitted strictly via `sbatch --time=7-00:00:00` — zero compute on Speed login nodes).
- **Raw Data (`data/raw/`):** `train.csv` (`3,000,888` rows, `2013-01-01..2017-08-15`), `test.csv` (`28,512` rows, `2017-08-16..2017-08-31`), `stores.csv` (`54` stores), `oil.csv` (`1,218` rows, `2013-01-01..2017-08-31`), `holidays_events.csv` (`350` rows), `transactions.csv` (`83,488` rows, ends `2017-08-15`), `sample_submission.csv` (`28,512` rows, IDs `3000888..3029399`).
- **CSV Parsing Rule:** Always load `holidays_events.csv` (and raw CSVs via `src/store_sales/io.py`) with `keep_default_na=False` so literal `"NA"` values in CSV fields are not coerced to missing.
- **Target & Metric:** Train on `y = log1p(sales)`, invert with `sales = np.maximum(0.0, np.expm1(pred_log))`, evaluate RMSLE (`sqrt(mean((clip(pred_log, 0, inf) - true_log)^2))`). Zero integer rounding or zero-thresholding (`count_round` degraded nested LOO `0.38962` vs `0.38255`).

---

## 2. Frozen 10-Origin 3-Tier CV & Verified Benchmarks

- **Fold Definition (`reports/folds.csv`, `src/store_sales/cv.py`):** 10 disjoint 16-day horizons (`train_start = 2015-07-01`, `stride = 7` days, strict `max(train_target_date) <= eval_origin_date`):
  - `tune_01..03` (seed `[42]`): hyperparameter & epoch calibration.
  - `conf_01..04` (5 seeds `[101, 202, 303, 404, 505]`): confirmation & Phase 4 regularized `SLSQP` (`l2_reg = 0.01`) weight fitting.
  - `audit_01..03` (fresh seeds `[701, 702, 703]`): strict one-shot audit gate (`reports/pre_submission_audit/audit_results.json`; note `tune_01`/`tune_03` early-stopping inner hold-outs overlap `audit_02` by `1d` and `audit_03` by `8d`, applied equally to baseline & candidates).
- **Verified Scores (`PRE_SUBMISSION_REVIEW.md` = `GO`, `IMP/EXTERNAL_EVAL_REVIEW.md` = `GO`):**
  - `xgb_v0` baseline: `conf_clean = 0.38501`, `audit_clean = 0.38351` (`0/3` audit wins).
  - Best single model (`xgb_v2b_all_hl180` on conf, `xgb_v2c_notime_fin_raw` on audit): `conf_clean = 0.38347` / `0.38374`, `audit_clean = 0.38144` / `0.37935`.
  - **Submission A (`submissions/submission_a_primary.csv`):** `conf_clean` nested LOO = **`0.38243`** (`conf_2017 = 0.38536`, `4/4` wins vs `xgb_v0`); untouched `audit_clean` = **`0.37677`** (`-0.00674` vs `xgb_v0`, `3/3` wins: `audit_01=0.39091`, `audit_02=0.37424`, `audit_03=0.36517`).
  - **Submission B (`submissions/submission_b_hedge.csv`):** Identical to Sub A on all `27,648` non-school rows (`0.0` diff); blends `0.25*SubA + 0.75*(0.50*ridge_v2b_hl180 + 0.50*xgb_res_sd4w)` in `log1p` space solely for `SCHOOL AND OFFICE SUPPLIES` (`864` rows, `47,349.3` vs `38,406.0` units); untouched `audit_clean` = **`0.37700`** (`-0.00651` vs `xgb_v0`, `3/3` wins).

---

## 3. Frozen 4-Family Ensemble Weights (`reports/phase4_ensemble_summary.json`)

| Member ID | Script / Archive | Features & Config | Frozen Weight |
| :--- | :--- | :--- | :---: |
| `xgb_v2c_notime_fin_raw` | `scripts/run_phase3b_v2b.py` (`reports/preds/xgb_v2c_notime_fin_raw.npz`) | XGB `v2c_notime` (`131` feats), `raw`, `lr=0.025`, `n_est=2671`, `min_child=60`, `colsample=0.70`, `reg_lambda=8.0` | `0.197100` |
| `xgb_v2b_all_hl180` | `scripts/run_phase3b_v2b.py` (`reports/preds/xgb_v2b_all_hl180.npz`) | XGB `v2b_all` (`149` feats), `hl=180`, `lr=0.05`, `n_est=1085`, `colsample=0.75` | `0.195589` |
| `xgb_res_sd4w` | `scripts/run_phase3b_batch1.py` (`reports/preds/xgb_res_sd4w.npz`) | XGB `causal_v0` (`101` feats), `sd4w_shrunk` residual, `lr=0.05`, `n_est=880` | `0.187502` |
| `lgb_v2b_fin_hl180` | `scripts/run_phase3b_v2b.py` (`reports/preds/lgb_v2b_fin_hl180.npz`) | LightGBM `v2b_all` (`149` feats), `hl=180`, `lr=0.025`, `num_leaves=79`, `min_child=60`, `colsample=0.70`, `n_est=1800` | `0.167251` |
| `wavenet_1dcnn` | `scripts/train_wavenet_nn.py` (`reports/preds/wavenet_1dcnn.npz`) | PyTorch WaveNet 1D-CNN, `hist_len=112`, `epochs=12`, `stride=2`, `batch=4096`, `lr=0.002` | `0.131141` |
| `ridge_v2b_hl180` | `scripts/train_ridge_v2b.py` (`reports/preds/ridge_v2b_hl180.npz`) | Per-family Ridge (`33` models) on `v2b_notime`, `alpha=10000.0`, `hl=180` | `0.121417` |

---

## 4. Reproduction & Verification Commands

Run from `C:\Users\o_iseri\Desktop\kaggle\store-sales\`:

1. **Rebuild frozen Phase 4 ensemble & dual submissions from locked `.npz` archives:**
   ```powershell
   .venv\Scripts\python.exe scripts/build_ensemble.py `
     --force-members xgb_v2b_all_hl180,xgb_v2c_notime_fin_raw,lgb_v2b_fin_hl180,xgb_res_sd4w,ridge_v2b_hl180,wavenet_1dcnn `
     --l2-reg 0.01 `
     --hedge-school-weights ridge_v2b_hl180:0.5,xgb_res_sd4w:0.5 `
     --hedge-alpha 0.75 `
     --emit-submissions
   ```
2. **Run end-to-end artifact, leakage canary, schema & hygiene verification (read-only by default; pass `--write-report` only if updating saved audit logs):**
   ```powershell
   .venv\Scripts\python.exe scripts/audit/verify_artifacts.py
   .venv\Scripts\python.exe scripts/check_leakage.py
   ```
3. **Packaged Deliverable:** `submissions/final_submission_package.zip` (containing `submission_a_primary.csv`, `submission_b_hedge.csv`, and `DESCRIPTION.md`).

---

## 5. Strict Post-Submission Guardrails

1. **Do NOT modify frozen ensemble weights, members, or submissions** based on `audit_01..03` outputs (`audit` was unlocked solely as a final generalization gate). Note documented risk in `IMP/EXTERNAL_EVAL_REVIEW.md` (`M1`: 18 dormant-series test promos on `2017-08-16` could cost ~`+0.0045` RMSLE equally on both slots if zero sales occur).
2. **Preserve causal boundaries** (`sales`/`transactions` strictly `<= origin_date`, `oil` strict forward-fill, `promo_next1d` `NaN` at `h=16`, `max(train_target_date) <= eval_origin_date`).
3. **Workspace hygiene:** Never run CatBoost without `train_dir=tempfile.gettempdir()` (`0` `catboost_info/` directories permitted). Never run compute/Python/decompression on Speed HPC login nodes (`speed-submit*`).
