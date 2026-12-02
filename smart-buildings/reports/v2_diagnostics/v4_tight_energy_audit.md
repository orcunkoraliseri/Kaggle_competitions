# Phase 2A — `supervisory_v4_tight` Step-Level Energy-Bucket Audit (`tune_fast`, 8,640 steps)

- **Mean MAE:** `0.009219` (`max_identity_err = 2.38e-08`)
- **Mean Actuation:** AHU ON `44.0%`, HWS ON `29.4%`, mean `T_hw = 325.5 K`, max damper `< 0.30` on `6.6%` of all steps

## Mutually Exclusive Bucket Breakdown

| Bucket | Steps (%) | MAE Contrib | Share of Total MAE (%) | Fan (W) | AC (W) | Gas (W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unocc_idle_boiler_loss` | 8.28% | 0.000138 | **1.50%** | 0 | 0 | 584 |
| `unocc_precond` | 3.89% | 0.002202 | **23.88%** | 143 | 458 | 8544 |
| `unocc_freeze_guard` | 4.53% | 0.000484 | **5.25%** | 32 | 0 | 2198 |
| `holiday_pre_detect` | 0.25% | 0.000127 | **1.37%** | 15 | 130 | 402 |
| `warm_standby_holiday` | 1.55% | 0.000190 | **2.06%** | 26 | 287 | 459 |
| `warm_standby_post_depart` | 0.23% | 0.000023 | **0.25%** | 4 | 31 | 62 |
| `unocc_off_zero` | 45.17% | 0.000000 | **0.00%** | 0 | 0 | 0 |
| `occ_low_load_ahu` | 33.94% | 0.005033 | **54.59%** | 732 | 5704 | 15338 |
| `occ_high_load_ahu` | 2.15% | 0.001023 | **11.10%** | 92 | 710 | 2425 |
| `occ_coast_off` | 0.00% | 0.000000 | **0.00%** | 0 | 0 | 0 |

**Combined `unocc + occ_low_load_ahu` targetable MAE share:** **`88.90%`**
