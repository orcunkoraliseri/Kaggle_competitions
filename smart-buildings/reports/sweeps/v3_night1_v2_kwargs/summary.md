# Sweep Summary: `v3_night1_v2_kwargs`

- **Anchor parity:** `{'checked_scenarios': 29, 'max_abs_mae_diff': 0.0}`
- **Complete configs:** `21/21`

| Config | Status | `J_rel%` | `J_abs%` | `tune15%` | `hotCE%` | `new>5K` | `max_dWK` | `wins29` | `pol_ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c11_ksig_085` | `PASS` | -0.04% | -0.07% | -0.05% | -0.00% | 0 | +0.00 | 16/29 | 2.14 |
| `c10_ksig_045` | `PASS` | -0.02% | -0.03% | +0.01% | -0.00% | 0 | +0.12 | 9/29 | 2.30 |
| `c00_v2_anchor` | `PASS` | +0.00% | +0.00% | +0.00% | +0.00% | 0 | +0.00 | 0/29 | 2.29 |
| `c17_hstep_12` | `PASS` | +0.00% | +0.00% | +0.00% | +0.00% | 0 | +0.00 | 0/29 | 2.22 |
| `c01_elec_085` | `PASS` | +0.05% | +0.01% | +0.07% | -0.01% | 0 | +0.22 | 8/29 | 1.85 |
| `c15_plock_000` | `REJECT:REGIME_REGRESS,NEW_GT5K,WORSTK_TAIL` | -0.27% | -0.25% | -0.29% | -0.12% | 0 | +1.13 | 24/29 | 2.28 |
| `c20_pulse_negctrl` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS` | -0.11% | -0.27% | +0.12% | +0.07% | 0 | +0.10 | 18/29 | 3.77 |
| `c13_pexp_240` | `REJECT:NEW_GT5K` | -0.06% | -0.11% | +0.03% | -0.05% | 0 | +0.49 | 16/29 | 2.22 |
| `c18_admm_3` | `REJECT:NEW_GT5K` | -0.04% | -0.03% | -0.08% | -0.01% | 0 | +0.50 | 20/29 | 2.48 |
| `c03_gas_080` | `REJECT:HOT_CE_REGRESS,NEW_GT5K` | -0.01% | -0.01% | -0.01% | +0.01% | 0 | +0.22 | 12/29 | 2.33 |
| `c04_gas_100` | `REJECT:HOT_CE_REGRESS,NEW_GT5K` | +0.01% | -0.01% | +0.03% | +0.02% | 0 | +0.19 | 11/29 | 2.26 |
| `c08_mfloor_008` | `REJECT:REGIME_REGRESS` | +0.03% | -0.02% | +0.26% | -0.33% | 0 | +0.21 | 12/29 | 2.33 |
| `c06_rec_100` | `REJECT:NEW_GT5K,WORSTK_TAIL` | +0.04% | +0.04% | -0.05% | -0.12% | 0 | +1.16 | 16/29 | 2.19 |
| `c05_rec_080` | `REJECT:NEW_GT5K,WORSTK_TAIL` | +0.04% | +0.05% | -0.05% | -0.12% | 0 | +1.16 | 16/29 | 2.30 |
| `c12_pexp_140` | `REJECT:HOT_CE_REGRESS,NEW_GT5K` | +0.08% | +0.15% | -0.01% | +0.06% | 0 | +0.27 | 10/29 | 2.26 |
| `c02_elec_100` | `REJECT:REGIME_REGRESS` | +0.15% | +0.03% | +0.24% | -0.00% | 0 | +0.46 | 8/29 | 1.95 |
| `c07_mfloor_004` | `REJECT:REGIME_REGRESS,NEW_GT5K` | +0.30% | +0.10% | +0.94% | -0.65% | 0 | +0.20 | 12/29 | 2.30 |
| `c14_pslack_070` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS` | +0.35% | +0.52% | -0.10% | +0.20% | 0 | +0.39 | 10/29 | 2.19 |
| `c09_mfloor_018` | `REJECT:REGIME_REGRESS,HOT_CE_REGRESS,NEW_GT5K,WORSTK_TAIL` | +0.43% | +0.24% | +0.44% | +0.58% | 1 | +2.95 | 7/29 | 2.22 |
| `c19_all_weights_100` | `REJECT:REGIME_REGRESS,NEW_GT5K,WORSTK_TAIL` | +0.51% | +0.62% | +0.58% | -0.28% | 1 | +3.49 | 7/29 | 2.26 |
| `c16_pbuf_lock_000` | `REJECT:REGIME_REGRESS,NEW_GT5K,WORSTK_TAIL` | +1.05% | +0.51% | +1.38% | -0.37% | 3 | +4.09 | 6/29 | 2.18 |
