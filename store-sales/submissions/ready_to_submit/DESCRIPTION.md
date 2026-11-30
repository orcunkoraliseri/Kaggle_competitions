# Store Sales — Time Series Forecasting: Final Submission Package

**Competition:** [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)  
**Test Window:** `2017-08-16` to `2017-08-31` (`16` days × `54` stores × `33` families = `28,512` rows, IDs `3000888..3029399`)  
**Metric:** Root Mean Squared Logarithmic Error (RMSLE) on non-negative `sales`  
**Pre-Submission Audit Verdict:** `GO` ([`PRE_SUBMISSION_REVIEW.md`](../PRE_SUBMISSION_REVIEW.md) & [`IMP/EXTERNAL_EVAL_REVIEW.md`](../IMP/EXTERNAL_EVAL_REVIEW.md))

---

## Included Files

1. **`submission_a_primary.csv`** *(Recommended Primary Slot)* — `28,512` rows (`id,sales`), `mean=439.7588`, `zero_rate=0.00032` (`9` zeros), `max=14108.4996`
2. **`submission_b_hedge.csv`** *(Recommended Second Slot — August Back-to-School Hedge)* — `28,512` rows (`id,sales`), `mean=440.0724`, bit-identical to Submission A on `27,648` non-school rows (`0.0` diff) and hedged exclusively on `SCHOOL AND OFFICE SUPPLIES` (`864` rows)
3. **`DESCRIPTION.md`** — Ensemble architecture, validation results, and ready-to-paste Kaggle submission descriptions

---

## Frozen 4-Family Ensemble Architecture (`P4`, Regularized Simplex `l2_reg = 0.01`)

All feature engineering and horizon targets follow strict causal slicing (`sales` & `transactions` `<= origin_date`; deterministic `holidays`, `onpromotion`, and causal forward-filled `oil` `<= origin_date + h`). Non-stationarity is handled via exponential recency weighting (`hl = 180` days), structural time-proxy removal (`v2c_notime`), zero-based seasonal baselines (`sd4w_shrunk`), linear regularization (`Ridge`), and sequence modeling (`WaveNet 1D-CNN`). Integer rounding and zero-thresholding were both rejected on nested LOO validation (`0.38962` vs `0.38255`).

| Member ID | Family | Feature Set & Setup | Frozen Weight |
| :--- | :--- | :--- | :---: |
| `xgb_v2c_notime_fin_raw` | XGBoost | `v2c_notime` (`131` feats), `raw`, `lr=0.025`, `n_est=2671` | `0.197100` |
| `xgb_v2b_all_hl180` | XGBoost | `v2b_all` (`149` feats), `hl=180`, `lr=0.05`, `n_est=1085` | `0.195589` |
| `xgb_res_sd4w` | XGBoost (Residual) | `causal_v0` (`101` feats), `sd4w_shrunk` baseline, `n_est=880` | `0.187502` |
| `lgb_v2b_fin_hl180` | LightGBM | `v2b_all` (`149` feats), `hl=180`, `num_leaves=79`, `n_est=1800` | `0.167251` |
| `wavenet_1dcnn` | PyTorch 1D-CNN | Multi-channel dilated causal CNN (`112d` hist, `12` epochs) | `0.131141` |
| `ridge_v2b_hl180` | Linear (Ridge) | `v2b_notime` (`33` per-family Ridge, `alpha=10000`, `hl=180`) | `0.121417` |

**Submission B (`SCHOOL AND OFFICE SUPPLIES` Hedge Only):**  
Blends `0.25 * SubA + 0.75 * (0.50 * ridge_v2b_hl180 + 0.50 * xgb_res_sd4w)` in `log1p` space exclusively for `SCHOOL AND OFFICE SUPPLIES` (`864` rows), using a manually selected `0.50/0.50` partner mix and `alpha=0.75` blend (zero arbitrary post-hoc scalar multipliers), raising the 16-day `SCHOOL` forecast total from `38,406.0` (Sub A) to `47,349.3` (Sub B) as a regime hedge for late-August Ecuador Sierra campaign continuation (`146.9` test promos/day ex-Day-1, `183.6/day` incl. Day-1 `734`-promo spike).

---

## Verified Cross-Validation & Audit Summary

| Portfolio / Benchmark | Conf Clean (LOO / 5-Seed Single) | Audit Clean (`audit_01..03`, seeds `[701, 702, 703]`) | Delta vs `xgb_v0` (Audit) | Audit Fold Wins |
| :--- | :---: | :---: | :---: | :---: |
| `xgb_v0` (Baseline) | `0.38501` *(3-seed)* | `0.38351` | `+0.00000` | `0 / 3` |
| `xgb_v2b_all_hl180` *(Best Conf Single)* | **`0.38347`** | `0.38144` | `-0.00207` | `2 / 3` |
| `xgb_v2c_notime_fin_raw` *(Best Audit Single)* | `0.38374` | `0.37935` | `-0.00417` | `3 / 3` |
| **`submission_a_primary.csv`** | **`0.38243`** *(nested LOO)* | **`0.37677`** | **`-0.00674`** | **`3 / 3`** |
| **`submission_b_hedge.csv`** | `0.38183` *(retroactive LOO)* | **`0.37700`** | **`-0.00651`** | **`3 / 3`** |

*Audit caveat: `tune_01`/`tune_03` early-stopping inner hold-outs overlap `audit_02` by `1d` and `audit_03` by `8d`, applied identically to baseline and candidates. Note external audit risk (`M1`): 18 dormant-series `promo>0` rows on Day 1 (`2017-08-16`) affect both slots equally.*

Per-fold clean RMSLE on `audit_01..03`:
- **`SUB_A_PRIMARY`:** `audit_01 = 0.39091`, `audit_02 = 0.37424`, `audit_03 = 0.36517` (`store52_audit03 = 0.34717`, `school_clean = 0.45037`)
- **`SUB_B_SCHOOL_HEDGE`:** `audit_01 = 0.39127`, `audit_02 = 0.37433`, `audit_03 = 0.36540` (`store52_audit03 = 0.34695`, `school_clean = 0.45660`)

---

## Kaggle Ready-to-Paste Submission Descriptions

### Kaggle Slot 1 (`submission_a_primary.csv`)
> **Title:** `P4 4-Family Ensemble (XGB raw/res + LGB + Ridge + WaveNet 1D-CNN, L2=0.01)`  
> **Notes:** Frozen 4-family direct 16-day multi-horizon ensemble (`SLSQP` simplex weights with `l2_reg=0.01`, `clip >= 0` in log1p space, zero ad-hoc post-processing). Conf nested LOO clean RMSLE `0.38243` (`conf_2017 = 0.38536`); untouched fresh-seed `audit_01..03` clean RMSLE `0.37677` (`-0.00674` vs baseline `0.38351`, `3/3` fold wins).

### Kaggle Slot 2 (`submission_b_hedge.csv`)
> **Title:** `P4 Ensemble + August SCHOOL Hedge (alpha=0.75 Ridge/Res-SD4W)`  
> **Notes:** Identical to `submission_a_primary.csv` on `32/33` product families (`27,648` rows, `0.0` diff); applies `0.25*SubA + 0.75*(0.5*ridge_v2b_hl180 + 0.5*xgb_res_sd4w)` solely on `SCHOOL AND OFFICE SUPPLIES` (`864` rows) to hedge late-August Ecuador Sierra back-to-school campaign continuation (`47.3k` vs `38.4k` units). Untouched `audit_01..03` clean RMSLE `0.37700` (`3/3` fold wins).
