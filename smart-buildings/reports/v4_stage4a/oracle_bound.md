# Stage 4A.1 Real-`sbsim` Physical Waterfall Oracle Bound (`tier1_8`)

## 1. Cumulative Waterfall Summary (Paired vs `L0_V3`)

| Rung | Mean MAE | Paired Δ vs `L0_V3` | Wins | Worst Scen Δ | Max `>5K` | Max `wK` | Mean `O_off` | `pol_ms` | ASHP `>180kW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0_V3` | 0.008689 | +0.00% | 0/8 | +0.00% | 0.13% | 5.97 K | 0.0% | 2.82 ms | 814 |
| `L1a_Hygiene_TankDrain` | 0.012374 | +26.04% | 6/8 | +190.45% | 8.35% | 13.81 K | 0.4% | 3.43 ms | 0 |
| `L1_StartLate_Full` | 0.012111 | +25.15% | 0/8 | +160.54% | 6.81% | 13.78 K | 0.4% | 3.88 ms | 0 |
| `L1b_OmniDep` | 0.011542 | +18.55% | 2/8 | +144.34% | 6.87% | 13.79 K | 3.5% | 3.89 ms | 0 |
| `L1b_CausalDep` | 0.012196 | +26.29% | 0/8 | +161.21% | 6.78% | 13.74 K | 0.4% | 3.71 ms | 0 |
| `L2a_HighTdis_200Pa` | 0.012096 | +25.07% | 0/8 | +160.13% | 6.84% | 13.70 K | 0.4% | 3.77 ms | 0 |
| `L2b_Occupied_AHU_PWM` | 0.012095 | +25.00% | 0/8 | +160.13% | 6.84% | 13.70 K | 0.4% | 3.82 ms | 0 |
| `L3_Econ_ASHP_Arbitrage` | 0.012206 | +27.46% | 0/8 | +162.14% | 6.78% | 13.79 K | 2.2% | 3.80 ms | 0 |
| `L3_NoPWM_LOO` | 0.012204 | +27.42% | 0/8 | +162.14% | 6.78% | 13.79 K | 2.7% | 3.70 ms | 0 |
| `L4_SoftL1_MicroShed` | 0.012241 | +27.74% | 0/8 | +162.94% | 6.81% | 13.81 K | 2.3% | 3.86 ms | 0 |
| `L5_Clairvoyance` | 0.011538 | +19.80% | 2/8 | +146.20% | 6.81% | 13.70 K | 5.1% | 3.31 ms | 0 |

## 2. Pre-Registered Kill Gate Verdicts

| Gate | Candidate vs Baseline | Incremental Δ | Wins | Worst Δ | New `>5K` | Verdict |
|---|---|---:|---:|---:|---:|---|
| `L1_StartLate_vs_L1a` | `L1_StartLate_Full` vs `L1a_Hygiene_TankDrain` | +1.63% | 2/8 | +6.78% | 0 | **`KILL`** |
| `L1b_CausalDep_vs_L1` | `L1b_CausalDep` vs `L1_StartLate_Full` | +1.04% | 0/8 | +3.42% | 0 | **`KILL`** |
| `L2b_PWM_vs_L2a` | `L2b_Occupied_AHU_PWM` vs `L2a_HighTdis_200Pa` | -0.06% | 2/8 | +0.17% | 0 | **`KILL`** |
| `L4_SoftL1_vs_L3` | `L4_SoftL1_MicroShed` vs `L3_Econ_ASHP_Arbitrage` | +0.20% | 3/8 | +1.59% | 0 | **`KILL`** |
| `L3_EconASHP_vs_L2b` | `L3_Econ_ASHP_Arbitrage` vs `L2b_Occupied_AHU_PWM` | +2.14% (cool-AM: +5.18%) | 0/8 | +9.49% | 0 | **`KILL`** |

## 3. `L2 × L3` Sub-Additivity / Shapley Interaction Check

- `L2b` alone vs `L2a`: `-0.06%`
- `L3_NoPWM_LOO` alone vs `L2a`: `+2.04%`
- `L2b + L3` combined vs `L2a`: `+2.08%`
- Interaction (`combined - sum`): `+0.10%`

## 4. Per-Scenario MAE Matrix (`%` vs `L0_V3`)

| Scenario | `L0_V3` MAE | `L1a_Hygiene_TankDrain` | `L1_StartLate_Full` | `L1b_OmniDep` | `L1b_CausalDep` | `L2a_HighTdis_200Pa` | `L2b_Occupied_AHU_PWM` | `L3_Econ_ASHP_Arbitrage` | `L3_NoPWM_LOO` | `L4_SoftL1_MicroShed` | `L5_Clairvoyance` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `building_train_2/fairbanks_2` | 0.010498 | -0.09% ! | +6.69% | +3.45% ! | +8.41% | +6.64% | +6.64% | +6.64% | +6.64% | +8.34% | +0.75% ! |
| `building_train_2/phoenix_6` | 0.007084 | -0.21% | +3.36% | +1.76% | +3.36% | +3.36% | +3.36% | +3.36% | +3.36% | +3.19% | +1.45% |
| `building_train_5/denver_3` | 0.003608 | -0.07% | +3.16% | -3.42% | +6.69% | +3.16% | +3.33% | +13.14% | +12.71% | +12.76% | +7.85% |
| `building_train_5/singapore_4` | 0.005305 | -0.16% | +0.74% | +0.14% | +1.40% | +0.74% | +0.74% | +0.74% | +0.74% | +0.24% | +0.36% |
| `building_train_8/atlanta_1` | 0.004203 | -0.40% | +5.27% | -2.51% | +6.07% | +5.26% | +5.26% | +6.19% | +6.33% | +6.72% | -3.24% |
| `building_train_8/fairbanks_8` | 0.020837 | -0.32% | +5.33% | +2.18% | +6.18% | +5.07% ! | +5.07% ! | +5.07% ! | +5.07% ! | +5.09% | -0.08% |
| `v2_stress/v2_ashp_atlanta` | 0.002711 | +19.08% | +16.10% | +2.46% | +16.99% | +16.21% | +15.48% | +22.43% | +22.36% | +22.66% | +5.08% |
| `v2_stress/v2_ashp_fairbanks` | 0.015269 | +190.45% ! | +160.54% ! | +144.34% ! | +161.21% ! | +160.13% ! | +160.13% ! | +162.14% ! | +162.14% ! | +162.94% ! | +146.20% ! |
