# Store Sales — Session Handoff (Phases 4, 5, and 6)

**Date:** 2026-11-29  
**Project Root (Local):** `C:\Users\o_iseri\Desktop\kaggle\store-sales`  
**Local Python Venv:** `C:\Users\o_iseri\Desktop\kaggle\store-sales\.venv\Scripts\python.exe`  
**Speed HPC Workspace:** `/speed-scratch/o_iseri/store_sales` (venv: `/speed-scratch/o_iseri/store_sales/.venv`, has `torch 2.6.0+cu124`, `xgboost`, `lightgbm`, `scikit-learn`)  
**Governing Charter:** `C:\Users\o_iseri\Desktop\kaggle\store-sales\Prompt\store_sales_manager_prompt.md` + `C:\Users\o_iseri\Desktop\kaggle\store-sales\SECOND_OPINION_REVIEW.md`  
**Previous Conversation:** `b9691cc1-970d-45bc-a18b-e424bab5666c`

---

## 1. Exact State on Disk (100% Clean, Zero Background Tasks Running)

- **Phases 0, 1, 2 (`IMP_REVIEW.md` PASS), 3A, and 3B are ALL COMPLETE.**
- **Master Experiment Log:** `reports/experiment_log.csv` has **43 unique runs**, matching **43 prediction archives** in `reports/preds/*.npz` (`missing_npz = []`, `extra_npz = []`).
- **Final local run (`lgb_v2b_res_sd4w`) finished cleanly** (`conf_clean=0.38681`, `REJECT`) and is merged into `reports/experiment_log.csv`.
- **Speed HPC:** Zero Store Sales jobs running. **NEVER touch other projects' jobs on Speed** (e.g. unrelated jobs visible in `squeue`).
- **Pre-built scripts ready to use:**
  - `scripts/build_ensemble.py` (supports `--force-members`, `--l2-reg`, `--hedge-school-weights`, `--hedge-alpha`, `--emit-submissions`).
  - `scripts/audit/verify_artifacts.py` (written, NOT yet run — run in Phase 5 after Phase 4 emits submissions).
  - `src/store_sales/features_v2b.py` (149 causal features with month-demeaned promo uplift/slope; passed leakage canary).

---

## 2. Verified Key Results from Phase 3B

- **Step 0 Null Noise Calibration (`reports/null_noise_calibration.txt`):**
  - Phase 3A baseline `xgb_v0` (3 seeds `[101,202,303]`): `conf_clean = 0.38501`, `conf_2017 = 0.38766`.
  - 5-seed Phase 3B anchor `xgb_v0_5seed` (`[101..505]`): `conf_clean = 0.38493`, `conf_2017 = 0.38760`.
  - Single-seed `σ = 0.00023`, 5-seed diff `σ = 0.00015` → calibrated promotion gate = `>= 0.00080`.
- **Top Individual Models (`reports/experiment_log.csv`):**
  - `xgb_v2b_all_hl180` (XGB `v2b_all`, `hl=180d`, 5s): **`0.38347`** (`-0.00146`, `4/4` wins, `conf_2017=0.38573`) — **best single model**.
  - `xgb_v2c_notime_fin_raw` (XGB `v2c_notime`, no recency, `lr=0.025`, 5s): `0.38374` (`-0.00119`, `4/4` wins, `conf_2017=0.38615`).
  - `xgb_v2c_notime_hl180`: `0.38378`. `xgb_v2b_fin_hl180`: `0.38389`. `xgb_v2b_notime_hl180`: `0.38389`. `xgb_v2c_notime_fin_hl180`: `0.38391`.
  - `lgb_v2b_fin_hl180` (LGB `v2b_all`, `hl=180d`, `lr=0.025`, 5s): **`0.38410`** (`-0.00083`, best LightGBM; `-0.00213` vs `lgb_v0`).
  - `lgb_v2c_notime_fin_hl180`: `0.38425`.
  - `xgb_v2b_res_sd4w`: `0.38502` (`pdiff=0.058`). `xgb_res_sd4w`: `0.38513` (`pdiff=0.071`, strongest single blend partner).
  - `ridge_v2b_hl180` (33 family Ridge `v2b_notime`, `alpha=10000`, `hl=180d`): `0.39270` (`-0.00865` vs `ridge_v0`, `pdiff=0.105`, smallest Aug 17 `SCHOOL` bias `-0.0906`).
  - `wavenet_1dcnn` (PyTorch 112d dilated 1D-CNN, 5s): `0.39410` (`pdiff=0.115`, `tune=0.42465`).
  - `tweedie_lgb_cal` (LGB Tweedie `p=1.35`, causal inner-holdout bucket cal, 5s): `0.39614` (`pdiff=0.093`).
- **Preview Nested LOO Portfolios (`scripts/build_ensemble.py`):**
  - `P1` (3-model XGB: `xgb_v2b_all_hl180,xgb_res_sd4w,xgb_v2c_notime_fin_raw`, `l2=0.01`): `LOO = 0.38231`, `conf_2017 = 0.38482` (`[0.37478, 0.38891, 0.37903, 0.38651]`).
  - `P4` (4-family 6-model diverse stack: `xgb_v2b_all_hl180,xgb_v2c_notime_fin_raw,lgb_v2b_fin_hl180,xgb_res_sd4w,ridge_v2b_hl180,wavenet_1dcnn`, `l2=0.01`): `LOO = 0.38243` (wins `3/4` folds: `conf_01=0.37364`, `conf_03=0.37859`, `conf_04=0.38617`; trails only on `conf_02=0.39132` from WaveNet's `0.41020` fold).
- **`SCHOOL AND OFFICE SUPPLIES` Test Risk & Hedge (Submission B):**
  - Actual `2017-08-01..15` run rate = `3,344.6 units/day` (`~53,514 / 16d`) with `~150 promos/day` continuing through `2017-08-31` (`734` on `08-16`).
  - Primary 4-family ensemble predicts `~40–42k` (partial reversion).
  - Purely model-derived hedge `0.5 * ridge_v2b_hl180 + 0.5 * xgb_res_sd4w` predicts `~52.1k` with zero hand-tuned multipliers; blending `--hedge-alpha 0.75` on `SCHOOL AND OFFICE SUPPLIES` keeps all other 32 families identical to Submission A while hedging the #1 unvalidated test regime.

---

## 3. Hard Guardrails (NEVER VIOLATE)

1. **Untouched Audit Isolation:** NEVER evaluate `audit_01..03` (`2016-07-30`, `2017-01-15`, `2017-06-20`) or fresh seeds `[701, 702, 703]` until **BOTH** (a) Phase 4 weights & submission CSVs are frozen AND (b) `PRE_SUBMISSION_EVAL_PROMPT.md` exists on disk.
2. **Zero CatBoost Temp Dir:** Never allow `catboost_info/` to be created anywhere (`allow_writing_files=False`, `CATBOOST_ALLOW_WRITING_FILES=FALSE`).
3. **Speed HPC Login Nodes (`speed-submit`, `speed-submit1`, `speed-submit2`) = STRICT ZERO COMPUTE:** NEVER run python, simulations, `tar -xzf`, blocking `srun`, or heavy `ls`/`find` on login nodes. ONLY `sbatch --time=7-00:00:00`, `squeue`, `sacct`, `scancel`, `scontrol`, `scp`, tiny `ls`, and single-file reads.
4. **Windows PowerShell:** Use `; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }` (no `&&`); convert `.sbatch` files CRLF→LF cleanly before `scp` (read bytes into a variable before writing so files aren't truncated).
5. **Kaggle Rolling Leaderboard:** Public LB scores 100% of test rows (no separate private LB); still enforce strict no-LB-peeking governance.

---

## 4. Exact Remaining Plan (Execute Autonomously to Completion)

### Phase 4 — Final Ensembling, Error Audit & Locked Dual Submissions
1. Check quickly via `scripts/build_ensemble.py` whether any refinement of the 4-family portfolio (e.g. comparing `P4` with `xgb_v2b_res_sd4w` vs `xgb_res_sd4w`, or checking `tweedie_lgb_cal` / `lgb_v2b_res_sd4w` impact — keep strict nested LOO discipline, no overfitting to 4 folds) improves `P4`, and freeze the final primary 4-family ensemble members and `l2=0.01` weights.
   - Note: Prefer a genuine multi-family ensemble (`P4` or refined 4-family stack spanning XGB + LGB + Ridge + WaveNet 1D-CNN, which wins `3/4` folds including both August folds `conf_01` & `conf_04` and `conf_03`, and check exact audit runtime feasibility — all 6 members run quickly on Speed A100 + CPU!).
2. Run `scripts/build_ensemble.py` with `--emit-submissions`, `--force-members <frozen>`, `--l2-reg 0.01`, `--hedge-school-weights ridge_v2b_hl180:0.5,xgb_res_sd4w:0.5`, `--hedge-alpha 0.75` (verify Submission B `SCHOOL` 16d total lands around `~49–51k`). Confirm it emits:
   - `submissions/submission_a_primary.csv`
   - `submissions/submission_b_hedge.csv`
   - `reports/phase4_ensemble_report.txt`
   - `reports/phase4_ensemble_summary.json`
3. Write `reports/submission_decision.md` documenting:
   - Full Phase 3B–4 ablation evidence & pred-diff diversity matrix.
   - Nested LOO confirmation scores (all 4 folds + `conf_2017` + Store 52 + active-series + horizon/family error audit).
   - Frozen ensemble weights & zero-post-processing verification (clip `>= 0` only, no integer rounding or zero-thresholding).
   - `SCHOOL AND OFFICE SUPPLIES` campaign analysis & Submission A vs B rationale.

### Phase 5 — Independent Pre-Submission Audit (UNLOCK `audit_01..03` + Fresh Seeds `[701, 702, 703]`)
1. **FIRST**, write `C:\Users\o_iseri\Desktop\kaggle\store-sales\PRE_SUBMISSION_EVAL_PROMPT.md` (before touching `audit_01..03`!).
2. Run `scripts/audit/verify_artifacts.py` locally and save output to `reports/pre_submission_audit/verify_artifacts.txt` (verifies tier separation, live leakage canaries, bit-exact submission arithmetic reproduction from `reports/preds/*.npz`, schema/NaN/neg/Store52/closed-store checks, zero `catboost_info/`).
3. Write `scripts/audit/run_audit_tier.py` and submit via `sbatch --time=7-00:00:00` on Speed A100 (`/speed-scratch/o_iseri/store_sales`) — sync any updated local files (`features_v2b.py`, `phase4_ensemble_summary.json`, `run_audit_tier.py`) via `scp` first:
   - Evaluates **Phase 3A baseline `xgb_v0`** AND **every frozen Phase 4 ensemble member** strictly on untouched `audit_01..03` (`2016-07-30`, `2017-01-15`, `2017-06-20`) using **ONLY untouched fresh seeds `[701, 702, 703]`**.
   - Applies the **EXACT frozen Phase 4 weights** (zero refitting on audit folds!) and computes paired deltas vs `xgb_v0` on `audit_01..03` for both **Submission A** (primary ensemble) and **Submission B** (school-supplies hedge), plus per-member audit scores, Store 52 RMSLE, and family breakdown.
   - Saves outputs to `reports/pre_submission_audit/` (`audit_results.json`, `audit_report.txt`, `audit_preds/*.npz`) and syncs back locally via `scp`.
4. Invoke an **independent adversarial reviewer subagent** (`invoke_subagent`, TypeName `self`, Role `Independent Pre-Submission Auditor`) with `PRE_SUBMISSION_EVAL_PROMPT.md` so it independently inspects all audit scripts, verification outputs, fresh-seed audit results, and both submission CSVs, writing `PRE_SUBMISSION_REVIEW.md` and issuing a **`GO` / `CONDITIONAL GO` / `NO-GO`** verdict. If `CONDITIONAL GO`, fix every issue, re-run verification, and confirm `GO`.

### Phase 6 — Final Packaging, Board Update & Post-Submission Lock
1. Write `submissions/DESCRIPTION.md` (concise Kaggle submission description covering pipeline, confirmation LOO + untouched fresh-seed audit scores, and Submission A vs B rationale).
2. Package `submissions/submission_a_primary.csv`, `submissions/submission_b_hedge.csv`, and `submissions/DESCRIPTION.md` into `submissions/final_submission_package.zip` and verify zip contents + SHA256 checksums.
3. Update both `PROJECT_BOARD.md` and `PROJECT_BOARD.html` (check existing `PROJECT_BOARD.html` styling/layout in `store-sales/` or `house-prices/PROJECT_BOARD.html`) with all final verified numbers, Phase 3B–6 milestones, untouched audit results, and status **SUBMITTED**.
4. Write `Prompt/store_sales_prediction_prompt.md` locking the verified end-to-end summary, exact artifact paths, submitted CSVs, and post-submission guardrails.
