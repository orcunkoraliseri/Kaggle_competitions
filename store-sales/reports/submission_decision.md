# Phase 4 Submission Portfolio & Ensembling Decision Memo

**Date:** 2026-11-29  
**Competition:** Kaggle *Store Sales — Time Series Forecasting* (`store-sales-time-series-forecasting`)  
**Governing Script:** `scripts/build_ensemble.py`  
**Frozen Config & Report:** [`reports/phase4_ensemble_summary.json`](phase4_ensemble_summary.json), [`reports/phase4_ensemble_report.txt`](phase4_ensemble_report.txt)  
**Candidate Submissions (Locked Prior to Phase 5):**  
- **Submission A (Primary):** [`submissions/submission_a_primary.csv`](../submissions/submission_a_primary.csv)  
- **Submission B (Hedge):** [`submissions/submission_b_hedge.csv`](../submissions/submission_b_hedge.csv)

---

## 1. Phase 3B Ablation Synthesis & Calibrated Promotion Gate

Following [`SECOND_OPINION_REVIEW.md`](../SECOND_OPINION_REVIEW.md), Step 0 calibrated seed variance via an independent 3-seed null run (`xgb_v0_null`, seeds `[404, 505, 606]`, `conf_clean = 0.38520`, delta `+0.00019` vs `xgb_v0`) and established a 5-seed anchor (`xgb_v0_5seed`, seeds `[101..505]`, `conf_clean = 0.38493`, `conf_2017 = 0.38760`):
- **Measured noise floor (`reports/null_noise_calibration.txt`):** single-seed 4-fold mean `σ = 0.00023`; 5-seed difference `σ = 0.00015`; calibrated Phase 3B promotion gate set at **`>= 0.00080`** paired `conf_clean_rmsle` gain with `>= 3/4` confirmation fold wins and no `conf_01` or `conf_04` regression `> 0.0015`.
- **What passed the calibrated gate (`KEEP_GATED`):**
  1. **Pooled 13w/26w weekday profiles + month-demeaned causal promo response + `hl=180d` exponential recency weighting (`features_v2b.py`):** **`xgb_v2b_all_hl180`** achieved **`0.38347`** (`-0.00146` vs anchor, `4/4` wins, `conf_2017 = 0.38573`, `store52 = 0.33702`) — best single model across all 43 runs.
  2. **Pruned `v2c_notime` (dropping `dom_lift` + dropping `oil_*`/`month`/`doy`/Fourier `k>=2`) + finishing pass (`lr=0.025`, `min_child=60`, `colsample=0.70`, `reg_lambda=8.0`):** `xgb_v2c_notime_fin_raw` scored **`0.38374`** (`-0.00119`, `4/4` wins, `conf_2017 = 0.38615`), while `xgb_v2c_notime_hl180` (`0.38378`), `xgb_v2b_fin_hl180` (`0.38389`, `4/4` wins), `xgb_v2b_notime_hl180` (`0.38389`), and `xgb_v2c_notime_fin_hl180` (`0.38391`) all passed the `>= 0.00080` gate.
  3. **Upgraded LightGBM (`lgb_v2b_fin_hl180`):** **`0.38410`** (`-0.00083` vs XGB anchor, `-0.00213` vs `lgb_v0`), plus `lgb_v2c_notime_fin_hl180` (`0.38425`).
- **What delivered genuine diversity (despite higher standalone RMSLE):**
  - **`xgb_res_sd4w`** (`0.38513`, shrunk 4w same-DOW residual target): `pred_diff_std = 0.0707` vs `xgb_v2b_all_hl180` — largest GBDT blend partner (`-0.00086` nested LOO gain in 2-model blend).
  - **`ridge_v2b_hl180`** (`0.39270`, `-0.00865` vs `ridge_v0`): `pred_diff_std = 0.1054` and smallest `conf_04` `SCHOOL AND OFFICE SUPPLIES` bias (`-0.0906`).
  - **`wavenet_1dcnn`** (`0.39410`, PyTorch 112d dilated 1D-CNN with daily stride-2 origin augmentation, 5 seeds): `pred_diff_std = 0.1148` vs `xgb_v2b_all_hl180` and `0.1260` vs `ridge_v2b_hl180`.
  - **`tweedie_lgb_cal`** (`0.39614`, `p=1.35`): `pred_diff_std = 0.0931`, tested in Phase 4 nested LOO and pruned (received `0.0000` unregularized weight and hurt regularized nested LOO `0.38250` vs `0.38243`).
- **What was rejected cleanly:** `res_mean28` / `res13w` residual targets (`0.38600..0.38799`), horizon-bucketed `xgb_v2b_hbucket` (`0.38834`), `lgb_v2b_res_sd4w` (`0.38681`), `lgb_v2_dom` (`0.38679`), and `catboost_v0` (`0.38988`, received `0.0000` unregularized weight and degraded regularized nested LOO `0.38258` vs `0.38243`).

---

## 2. Frozen Primary Ensemble Selection (Nested LOO Discipline)

Weights are fit strictly in `log1p(sales)` space via regularized simplex optimization (`min sum(r^2)/N + l2_reg * sum((w - 1/K)^2)` with `w >= 0, sum(w) = 1`, `l2_reg = 0.01`), evaluated strictly via **nested leave-one-origin-out (LOO)** across `conf_01..04` (each fold scored using weights fit only on the other 3 folds):

| Candidate Portfolio | `l2_reg` | Nested LOO `conf_clean` | `conf_2017` | `conf_01` | `conf_02` | `conf_03` | `conf_04` | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Best Single (`xgb_v2b_all_hl180`) | — | `0.38347` | `0.38573` | `0.37672` | `0.39014` | `0.38067` | `0.38637` | Baseline single |
| `P1` (3-XGB greedy LOO) | `0.01` | `0.38231` | `0.38482` | `0.37478` | `0.38891` | `0.37903` | `0.38651` | Narrow single-family |
| **`P4` (4-Family 6-Model Stack)** | **`0.01`** | **`0.38243`** | `0.38536` | **`0.37364`** | `0.39132` | **`0.37859`** | **`0.38617`** | **FROZEN (Submission A)** |
| `P4` + `tweedie_lgb_cal` | `0.01` | `0.38250` | `0.38545` | `0.37364` | `0.39150` | `0.37861` | `0.38626` | Pruned (hurts LOO) |
| `P4` + `catboost_v0` | `0.01` | `0.38258` | `0.38550` | `0.37381` | `0.39131` | `0.37865` | `0.38655` | Pruned (hurts LOO) |
| `P4` + `lgb_v2b_res_sd4w` | `0.01` | `0.38256` | `0.38551` | `0.37373` | `0.39137` | `0.37861` | `0.38654` | Pruned (hurts LOO) |
| `P4` (`xgb_res_sd4w` → `xgb_v2b_res_sd4w`) | `0.01` | `0.38263` | `0.38550` | `0.37400` | `0.39157` | `0.37858` | `0.38636` | Rejected |

**Why `P4` (`l2=0.01`) is frozen over `P1`:**
- `P4` spans **4 genuinely distinct model families** (depth-wise raw/notime XGBoost + residual-target XGBoost + leaf-wise LightGBM + 33-family Ridge + PyTorch WaveNet-lite 1D-CNN), guarding against single-family regime failure on unseen test dates.
- `P4` beats `P1` on **`3/4` confirmation folds** (`conf_01` `-0.00114`, `conf_03` `-0.00044`, `conf_04` `-0.00034`), winning both August calendar folds (`conf_01` exact 1-year twin of test and `conf_04` most recent window), while trailing only on `conf_02` (`2017-03`) due to WaveNet/Ridge error there.
- Compared against `xgb_v0_5seed` (`0.38493`), `P4` gains **`-0.00251`** overall (`4/4` wins), achieves `conf_active_clean_rmsle = 0.38425` (`-0.00252`), `conf_raw_rmsle = 0.48760`, and `store52_rmsle = 0.33727` (`-0.00231` vs anchor).

### Frozen Submission A Weights & Pairwise Diversity (`conf_clean`)

| Member `run_id` | Family / Target / Window | Full-Conf Weight | Nested LOO Weight Range (`conf_01..04`) | `pred_diff_std` vs `xgb_v2b_all_hl180` |
| :--- | :--- | :---: | :---: | :---: |
| `xgb_v2b_all_hl180` | XGB `v2b_all`, raw, `hl=180d`, 5s | **`0.195589`** | `0.1759 .. 0.2147` | `0.0000` |
| `xgb_v2c_notime_fin_raw` | XGB `v2c_notime`, raw, `lr=0.025`, 5s | **`0.197100`** | `0.1777 .. 0.2107` | `0.0468` |
| `lgb_v2b_fin_hl180` | LGB `v2b_all`, raw, `hl=180d`, `lr=0.025`, 5s | **`0.167251`** | `0.1603 .. 0.1731` | `0.0323` |
| `xgb_res_sd4w` | XGB `causal_v0`, `sd4w_shrunk` residual, 5s | **`0.187502`** | `0.1663 .. 0.2012` | `0.0707` |
| `ridge_v2b_hl180` | 33-family Ridge `v2b_notime`, `hl=180d` | **`0.121417`** | `0.0904 .. 0.1541` | `0.1054` |
| `wavenet_1dcnn` | PyTorch WaveNet-lite 1D-CNN, 112d seq, 5s | **`0.131141`** | `0.1076 .. 0.1657` | `0.1148` |

Max pairwise `pred_diff_std` is `0.1260` (`ridge_v2b_hl180` vs `wavenet_1dcnn`); inter-model log-prediction std on `test` averages `0.0466` (`p95 = 0.1039`, `max = 1.1458`).

---

## 3. Nested LOO Error Audit & Zero-Post-Processing Verification

1. **Top Error Families (Nested LOO `conf_clean`):**
   - `SCHOOL AND OFFICE SUPPLIES`: `8.03%` squared-error share, RMSLE `0.6228`, bias `-0.0434` (seasonal onset mismatch).
   - `LINGERIE` (`7.96%`, `0.6199`), `GROCERY II` (`6.52%`, `0.5611`), `CELEBRATION` (`5.96%`, `0.5366`), `HARDWARE` (`5.87%`, `0.5324`), `LIQUOR,WINE,BEER` (`5.35%`, `0.5085`), `AUTOMOTIVE` (`5.17%`, `0.4997`), `HOME AND KITCHEN I` (`5.10%`, `0.4963`) — predominantly low-count Poisson/overdispersed noise (`89.4%` of MSE sits in integer count families).
2. **Horizon & Calendar Effects:**
   - Horizon RMSE stays `0.3635–0.3870` across `h = 1..13`, rising to `0.38998` (`h=14`), `0.40662` (`h=15`), and `0.41591` (`h=16`).
   - Month-end day `31` (`conf_01` + `conf_02`) has RMSE `0.42014` (`bias = -0.00175`) vs `0.38062` on non-31 dates. Causal dense-origin regression (`reports/dense_origin_diag.txt`) confirms pure horizon decay is mild (`h16` vs `h01` = `+0.0181` after controlling for date fixed effects).
   - `conf_01` Ambato local holiday (`2016-08-24`, stores `23, 50`): RMSE `0.33394` (`bias = +0.03313`) vs `0.32617` on other `conf_01` days at those stores.
3. **Stores & Store 52:**
   - Highest-error stores: `36` (`0.46536`), `32` (`0.44581`), `34` (`0.44481`), `19` (`0.44265`), `13` (`0.44114`). Lowest-error: `52` (`0.23848` overall; `0.00000` on `conf_01..02` unopened, `0.35492` on `conf_03`, `0.31863` on `conf_04` = `0.33727` active), `3` (`0.29372`), `8` (`0.30530`).
4. **Zero-Post-Processing Check (Strictly Nested LOO OOF):**
   - Pooled `conf_clean` RMSE with `clip >= 0` only: **`0.38255`**.
   - Rounding the 24 integer-count families to nearest integer: **`0.38962`** (`+0.00707` worse — rejected).
   - Zero-thresholding (`pred_log < tau -> 0`): `tau=0.05` ties (`0.38255`), `tau=0.10` (`0.38260`), `tau=0.15` (`0.38275`) hurt.
   - **Policy:** Keep **zero ad-hoc post-processing** beyond `np.clip(pred_log, 0.0, None)` and deterministic `0.0` for unopened stores at `t0`.

---

## 4. `SCHOOL AND OFFICE SUPPLIES` Campaign Risk & Dual Portfolio (Submission A vs B)

- **The Unvalidated Test Regime Shift:** In `2017-08-01..15`, actual `SCHOOL AND OFFICE SUPPLIES` sales totaled **`50,169.0` units** (`3,344.6 units/day`, `~53,514 / 16d`) vs only `13,112.0` in `2016-08-16..31` (and `3,779` in `2016-08-01..15`). The surge tracks an active `~150 promos/day` campaign continuing through `2017-08-31` (peaking at `734` promos on `2017-08-16`).
- **Submission A (`submission_a_primary.csv`):** Pure `P4` ensemble across all `28,512` rows (`test mean = 439.7588`, `log_mean = 3.61910` vs recent 16d train `3.62736`, `9` exact zeros). For `SCHOOL AND OFFICE SUPPLIES`, Submission A predicts **`38,406.0` units** (`2,400.4/day`), hedging partial reversion toward historical seasonality.
- **Submission B (`submission_b_hedge.csv`):** Identical to Submission A on **all 32 other families (`27,648` rows, max diff = `0.0`)**. On the `864` `SCHOOL AND OFFICE SUPPLIES` rows only, it blends Submission A (`0.25`) with a purely model-derived hedge (`0.75 * (0.50 * ridge_v2b_hl180 + 0.50 * xgb_res_sd4w)` — zero hand-tuned multipliers), predicting **`47,349.3` units** (`2,959.3/day`). Evaluated retroactively on `conf_01..04`, this `SCHOOL`-only hedge improves `conf_clean` to **`0.38183`** (`conf_01 = 0.37233`, `conf_04 = 0.38425`, `conf_2017 = 0.38500`).
- **Portfolio Rationale:** Because Kaggle permits **2 final selections** (with Public LB scoring 100% of test rows, no private split), pairing **Submission A** (principled 4-family LOO optimum) with **Submission B** (campaign-continuation hedge on the single largest unvalidated regime risk) provides maximum coverage without sacrificing accuracy on the other `97%` of the test panel.
