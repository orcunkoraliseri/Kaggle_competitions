# Sweep Summary: `v3_stage3b_v2`

- **Anchor parity:** `{'checked_scenarios': 29, 'max_abs_mae_diff': 0.0}`
- **Complete configs:** `10/10`

| Config | Status | `J_rel%` | `J_abs%` | `tune15%` | `hotCE%` | `new>5K` | `max_dWK` | `wins29` | `pol_ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v7b_00_v2_anchor` | `PASS` | +0.00% | +0.00% | +0.00% | +0.00% | 0 | +0.00 | 0/29 | 2.75 |
| `v7b_05_L1_lock1step` | `REJECT:NEW_GT5K,WORSTK_TAIL` | -1.36% | -0.82% | -2.01% | -0.15% | 0 | +0.57 | 27/29 | 2.67 |
| `v7b_02_L1_obs_only` | `REJECT:NEW_GT5K,WORSTK_TAIL` | -0.99% | -0.52% | -1.64% | -0.08% | 0 | +0.97 | 22/29 | 2.72 |
| `v7b_08_L1obs_L2eod_L4_L5` | `REJECT:REGIME_REGRESS,NEW_GT5K,WORSTK_TAIL` | -0.92% | -0.24% | -1.59% | -0.41% | 0 | +0.97 | 21/29 | 2.80 |
| `v7b_06_L2_eod_only` | `REJECT:NEW_GT5K` | -0.02% | -0.05% | +0.03% | -0.05% | 0 | +0.12 | 19/29 | 2.53 |
| `v7b_07_L4_L5` | `REJECT:REGIME_REGRESS` | +0.02% | +0.22% | -0.13% | -0.28% | 0 | +0.24 | 18/29 | 2.68 |
| `v7b_01_L5_fixed` | `REJECT:REGIME_REGRESS` | +0.03% | +0.22% | -0.14% | -0.24% | 0 | +0.24 | 19/29 | 2.25 |
| `v7b_04_L1_both` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +5.92% | +6.70% | +4.68% | +3.96% | 2 | +3.83 | 7/29 | 2.63 |
| `v7b_09_full_v7b` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +5.95% | +6.96% | +4.77% | +3.63% | 2 | +3.78 | 9/29 | 2.64 |
| `v7b_03_L1_wake_only` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +7.23% | +7.38% | +6.83% | +4.06% | 2 | +4.30 | 5/29 | 2.66 |
