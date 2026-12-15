# Sweep Summary: `v3_stage3b_loi`

- **Anchor parity:** `{'checked_scenarios': 29, 'max_abs_mae_diff': 0.0}`
- **Complete configs:** `11/11`

| Config | Status | `J_rel%` | `J_abs%` | `tune15%` | `hotCE%` | `new>5K` | `max_dWK` | `wins29` | `pol_ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v7_04_L4_only` | `PASS` | -0.05% | -0.05% | +0.02% | -0.04% | 0 | +0.13 | 17/29 | 2.32 |
| `v7_00_v2_anchor` | `PASS` | +0.00% | +0.00% | +0.00% | +0.00% | 0 | +0.00 | 0/29 | 2.57 |
| `v7_05_L5_only` | `REJECT:NEW_GT5K` | -0.37% | -0.37% | -0.45% | -0.24% | 0 | +0.24 | 26/29 | 2.44 |
| `v7_03_L3_only` | `REJECT:HOT_CE_REGRESS` | +0.01% | +0.00% | +0.01% | +0.00% | 0 | +0.00 | 4/29 | 2.63 |
| `v7_02_L2_only` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,WORSTK_TAIL` | +4.30% | +4.03% | +2.32% | +1.87% | 0 | +1.28 | 0/29 | 2.20 |
| `v7_01_L1_only` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +6.97% | +9.07% | +3.85% | +5.20% | 0 | +1.22 | 9/29 | 2.21 |
| `v7_09_all_L1_L5` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +8.32% | +9.79% | +5.67% | +6.68% | 0 | +1.35 | 3/29 | 3.00 |
| `v7_10_all_L1_L5_tight` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +8.35% | +9.79% | +5.69% | +6.70% | 0 | +1.36 | 3/29 | 2.82 |
| `v7_07_L1_L2_L3` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +8.50% | +9.97% | +5.93% | +6.85% | 0 | +1.35 | 3/29 | 2.71 |
| `v7_06_L1_L2` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +8.50% | +9.97% | +5.93% | +6.85% | 0 | +1.35 | 3/29 | 2.60 |
| `v7_08_L1_L2_L3_L4` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +8.62% | +10.11% | +5.97% | +6.83% | 0 | +1.35 | 3/29 | 2.95 |
