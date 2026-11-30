# Store Sales — Project Board

**Competition:** Kaggle *Store Sales — Time Series Forecasting* (`store-sales-time-series-forecasting`)  
**Metric:** RMSLE (`RMSE` on `log1p(sales)`, predictions clipped `>= 0`)  
**Horizon:** 16 days (`2017-08-16` to `2017-08-31`) · `54` stores × `33` families = `28,512` test rows  
**Selection Rule:** Rolling Getting Started leaderboard (100% of test scored on Public LB; no private split) · max 5 submissions/day · up to 2 final selections  
**Current Phase:** Phases 0–6 **DONE** → **SUBMITTED (`Public LB = 0.39301`, `2026-11-29`)** ([`PRE_SUBMISSION_REVIEW.md`](PRE_SUBMISSION_REVIEW.md) **GO** · [`IMP/EXTERNAL_EVAL_REVIEW.md`](IMP/EXTERNAL_EVAL_REVIEW.md) **GO** · [`submissions/ready_to_submit.zip`](submissions/ready_to_submit.zip) submitted)

---

## Gated Lifecycle Status

| Phase | Gate | Status | Key Artifact(s) |
| :---: | :--- | :--- | :--- |
| **0** | Charter, Data Verification & EDA | **DONE** | [`COMPETITION_BRIEF.md`](COMPETITION_BRIEF.md), [`scripts/eda.py`](scripts/eda.py), [`reports/eda_summary.json`](reports/eda_summary.json), [`reports/eda_summary.txt`](reports/eda_summary.txt) |
| **1** | Architecture & Validation Plan | **DONE** | [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) |
| **2** | Adversarial Plan Review Gate | **DONE** | [`IMP_REVIEW.md`](IMP_REVIEW.md) (4 BLOCKERs + 6 MAJORs + 6 MINORs resolved) |
| **3A** | Core Pipeline & Initial 4-Family Stack | **DONE** | `src/store_sales/{io,cv,features,experiment}.py`, `reports/folds.csv`, `reports/phase3a_diagnostics.txt`, `submissions/smoke_baseline.csv` |
| **3B** | Revised Feature Ablations, Tweedie & WaveNet 1D-CNN | **DONE** | [`SECOND_OPINION_REVIEW.md`](SECOND_OPINION_REVIEW.md), `src/store_sales/features_v2b.py` (canary PASS, 149 feats), `reports/experiment_log.csv` (43 runs), `reports/preds/*.npz` (43 files), `reports/null_noise_calibration.txt`, `reports/dense_origin_diag.txt` |
| **4** | Ensembling & School-Supplies Hedge Portfolio | **DONE** | [`scripts/build_ensemble.py`](scripts/build_ensemble.py), [`reports/phase4_ensemble_summary.json`](reports/phase4_ensemble_summary.json), [`submissions/submission_a_primary.csv`](submissions/submission_a_primary.csv), [`submissions/submission_b_hedge.csv`](submissions/submission_b_hedge.csv), [`reports/submission_decision.md`](reports/submission_decision.md) |
| **5** | Independent Pre-Submission Audit | **DONE (GO)** | [`PRE_SUBMISSION_EVAL_PROMPT.md`](PRE_SUBMISSION_EVAL_PROMPT.md), [`scripts/audit/verify_artifacts.py`](scripts/audit/verify_artifacts.py), [`scripts/audit/run_audit_tier.py`](scripts/audit/run_audit_tier.py), [`reports/pre_submission_audit/audit_results.json`](reports/pre_submission_audit/audit_results.json), [`PRE_SUBMISSION_REVIEW.md`](PRE_SUBMISSION_REVIEW.md) |
| **6** | Packaging & Post-Submission Lock | **DONE** | [`submissions/DESCRIPTION.md`](submissions/DESCRIPTION.md), [`submissions/final_submission_package.zip`](submissions/final_submission_package.zip), [`PROJECT_BOARD.html`](PROJECT_BOARD.html), [`Prompt/store_sales_prediction_prompt.md`](Prompt/store_sales_prediction_prompt.md) |

---

## Architecture Summary (Finalized Post-Phase 2 & Second-Opinion Integration)

- **10-Origin 3-Tier Frozen CV (`reports/folds.csv`):** All windows strictly 16 days (`h = 1..16`), zero date overlap, default `train_start = 2015-07-01`, `stride = 7`:
  - **Tune (`[42]`):** `tune_01` (`2017-02-16..03-03`), `tune_02` (`2017-05-16..05-31`), `tune_03` (`2017-07-15..07-30`)
  - **Confirmation (`[101, 202, 303, 404, 505]` for Phase 3B):** `conf_01` (`2016-08-16..08-31`, 27,654 clean / 28,512 raw), `conf_02` (`2017-03-16..03-31`), `conf_03` (`2017-06-05..06-20`), `conf_04` (`2017-07-31..08-15`)
  - **Untouched Audit (`[701, 702, 703]`, LOCKED until Phase 5):** `audit_01` (`2016-07-31..08-15`, 28,479 clean / 28,512 raw), `audit_02` (`2017-01-16..01-31`), `audit_03` (`2017-06-21..07-06`). *(Note: `tune_01`/`tune_03` inner early-stopping hold-outs used for tree counts and WaveNet epochs overlap `audit_02` by `1d` and `audit_03` by `8d`, applied identically to baseline and candidates.)*
- **Calibrated Promotion Gate (Step 0 Null Calibration):** 5-seed anchor `xgb_v0_5seed = 0.38493` (`conf_2017 = 0.38760`); single-seed `σ = 0.00023`, 5-seed diff `σ = 0.00015`; calibrated gate = **`>= 0.00080`** (`>= 3/4` conf wins, neither `conf_01` nor `conf_04` regresses `> 0.0015`).

---

## Verified Phase 3A & 3B Model Leaderboard (`conf_clean` RMSLE, 43 Total Runs)

| Run ID | Family / Config | Conf Clean | Conf 2017 | Delta vs Anchor | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `xgb_v2b_all_hl180` | XGB `v2b_all`, `hl=180d`, 5s | **`0.38347`** | **`0.38573`** | **`-0.00146`** | **KEEP_GATED (Best Single)** |
| `xgb_v2c_notime_fin_raw` | XGB `v2c_notime`, raw, `lr=0.025`, 5s | `0.38374` | `0.38615` | `-0.00119` | KEEP_GATED (`4/4` wins) |
| `xgb_v2c_notime_hl180` | XGB `v2c_notime`, `hl=180d`, 5s | `0.38378` | `0.38638` | `-0.00115` | KEEP_GATED |
| `xgb_v2b_fin_hl180` | XGB `v2b_all`, `hl=180d`, `lr=0.025`, 5s | `0.38389` | `0.38637` | `-0.00105` | KEEP_GATED (`4/4` wins) |
| `xgb_v2b_notime_hl180` | XGB `v2b_notime`, `hl=180d`, 5s | `0.38389` | `0.38638` | `-0.00104` | KEEP_GATED |
| `xgb_v2c_notime_fin_hl180` | XGB `v2c_notime`, `hl=180d`, `lr=0.025`, 5s | `0.38391` | `0.38650` | `-0.00102` | KEEP_GATED |
| `lgb_v2b_fin_hl180` | LGB `v2b_all`, `hl=180d`, `lr=0.025`, 5s | `0.38410` | `0.38695` | `-0.00083` | DIVERSITY (Best LightGBM) |
| `lgb_v2c_notime_fin_hl180` | LGB `v2c_notime`, `hl=180d`, `lr=0.025`, 5s | `0.38425` | `0.38714` | `-0.00068` | DIVERSITY |
| `xgb_v0_5seed` | XGB v0, 5s (Phase 3B Anchor) | `0.38493` | `0.38760` | `0.00000` | ANCHOR_5SEED |
| `xgb_v0` | XGB v0, 3s (Phase 3A Baseline) | `0.38501` | `0.38766` | — | KEEP_FAMILY_D |
| `xgb_v2b_res_sd4w` | XGB `v2b_all`, `sd4w_shrunk` residual, 5s | `0.38502` | `0.38757` | `+0.00008` | DIVERSITY (`pdiff=0.058`) |
| `xgb_res_sd4w` | XGB v0, `sd4w_shrunk` residual, 5s | `0.38513` | `0.38797` | `+0.00019` | DIVERSITY (`pdiff=0.071`) |
| `ridge_v2b_hl180` | 33 family Ridge `v2b_notime`, `hl=180d` | `0.39270` | `0.39724` | `+0.00776` | DIVERSITY (`pdiff=0.105`) |
| `wavenet_1dcnn` | PyTorch 112d dilated 1D-CNN, 5s | `0.39410` | `0.39659` | `+0.00917` | KEEP_FAMILY_E (`pdiff=0.115`) |
| `tweedie_lgb_cal` | LGB Tweedie `p=1.35` + causal cal, 5s | `0.39614` | `0.40052` | `+0.01121` | DIVERSITY (`pdiff=0.093`) |

- **Frozen Phase 4 Ensemble (`P4`, Regularized Simplex `l2_reg = 0.01`):**
  - 4-family 6-model diverse stack: `xgb_v2c_notime_fin_raw` (`0.197100`), `xgb_v2b_all_hl180` (`0.195589`), `xgb_res_sd4w` (`0.187502`), `lgb_v2b_fin_hl180` (`0.167251`), `wavenet_1dcnn` (`0.131141`), `ridge_v2b_hl180` (`0.121417`).
  - **Submission A (`submission_a_primary.csv`):** `conf` nested LOO = `0.38243` (`conf_2017 = 0.38536`, `3/4` wins vs best single, `4/4` wins vs `xgb_v0`). Untouched fresh-seed `[701, 702, 703]` `audit_01..03` clean RMSLE = **`0.37677`** (`-0.00674` vs `xgb_v0` `0.38351`, `3/3` fold wins: `0.39091`, `0.37424`, `0.36517`; beats best single audit `xgb_v2c_notime_fin_raw` `0.37935`).
- **School-Supplies Hedge (`submission_b_hedge.csv`):**
  - Identical to Submission A on `27,648` non-school rows (`0.0` diff); applies `0.25 * SubA + 0.75 * (0.50 * ridge_v2b_hl180 + 0.50 * xgb_res_sd4w)` solely on `SCHOOL AND OFFICE SUPPLIES` (`864` rows, `47,349.3` vs `38,406.0` test units). Untouched `audit_01..03` clean RMSLE = **`0.37700`** (`-0.00651` vs `xgb_v0`, `3/3` wins).
- **Phase 5 & 6 Final Status:** [`verify_artifacts.py`](scripts/audit/verify_artifacts.py) PASS, [`PRE_SUBMISSION_REVIEW.md`](PRE_SUBMISSION_REVIEW.md) **GO**, [`IMP/EXTERNAL_EVAL_REVIEW.md`](IMP/EXTERNAL_EVAL_REVIEW.md) **GO** (noting Day-1 dormant-series promo risk and fragility/overlap caveats), and [`submissions/ready_to_submit.zip`](submissions/ready_to_submit.zip) submitted to Kaggle on `2026-11-29` (**Public LB = `0.39301`**; upload [`submissions/ready_to_submit/submission_b_hedge.csv`](submissions/ready_to_submit/submission_b_hedge.csv) standalone if scoring Slot 2 separately).
