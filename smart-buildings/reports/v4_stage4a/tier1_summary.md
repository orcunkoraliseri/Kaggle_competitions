# Stage 4A.0 Tier-1 Exact Parity & V3 Census (`tier1_8`)

- **Gate Status:** `PASS` (8/8)
- **Max `|Δr_t|`:** `1.700e-08` (limit `< 1e-6`)
- **Max `|NMBE_elec|`:** `0.000000%` (limit `< 0.05%`)
- **Max `|NMBE_gas|`:** `0.000000%` (limit `< 0.05%`)

## 1. Tier-1 Exact Parity Table

| Scenario | Plant | Steps | V3 MAE | `NMBE_e` | `NMBE_g` | `CV_e` | `CV_g` | `max|Δr|` | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `building_train_2/fairbanks_2` | Boiler | 8640 | 0.010498 | -0.00000% | -0.00000% | 0.00000% | 0.00001% | 1.35e-08 | PASS |
| `building_train_2/phoenix_6` | Boiler | 8640 | 0.007084 | -0.00000% | -0.00000% | 0.00000% | 0.00001% | 3.30e-09 | PASS |
| `building_train_5/denver_3` | Boiler | 8640 | 0.003608 | +0.00000% | +0.00000% | 0.00000% | 0.00001% | 5.34e-09 | PASS |
| `building_train_5/singapore_4` | Boiler | 8640 | 0.005305 | -0.00000% | -0.00000% | 0.00000% | 0.00000% | 3.25e-09 | PASS |
| `building_train_8/atlanta_1` | Boiler | 8640 | 0.004203 | -0.00000% | -0.00000% | 0.00000% | 0.00001% | 7.14e-09 | PASS |
| `building_train_8/fairbanks_8` | Boiler | 8640 | 0.020837 | +0.00000% | +0.00000% | 0.00001% | 0.00001% | 1.70e-08 | PASS |
| `v2_stress/v2_ashp_atlanta` | ASHP | 8640 | 0.002711 | +0.00000% | +0.00000% | 0.00001% | 0.00000% | 3.09e-09 | PASS |
| `v2_stress/v2_ashp_fairbanks` | ASHP | 8640 | 0.015269 | +0.00000% | +0.00000% | 0.00000% | 0.00000% | 8.12e-09 | PASS |

## 2. V3 Diagnostic Census (Regret Decomposition & Plant Waste)

| Scenario | Comfort | Occ E | `U_pre` | Day0 | Holiday | `18:55` | Tail | `O_off` | `T_dis<305K` | `C_kink` | `19:00` Tank MJ | ASHP `>180kW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `building_train_2/fairbanks_2` | 6.0% | 63.2% | 29.3% | 0.00% | 0.00% | 0.00% | 1.47% | 0.1% | 41.2% | 14.9% | 1269 | 0 (0kW) |
| `building_train_2/phoenix_6` | 0.8% | 85.8% | 12.3% | 0.00% | 0.00% | 0.00% | 1.09% | 0.0% | 0.0% | 0.0% | 1113 | 0 (0kW) |
| `building_train_5/denver_3` | 7.9% | 81.8% | 10.1% | 0.00% | 0.00% | 0.00% | 0.16% | 2.8% | 44.0% | 9.7% | 780 | 0 (0kW) |
| `building_train_5/singapore_4` | 0.4% | 92.6% | 5.5% | 0.00% | 0.00% | 0.00% | 1.52% | 0.0% | 0.0% | 0.0% | 826 | 0 (0kW) |
| `building_train_8/atlanta_1` | 2.3% | 61.8% | 32.4% | 0.00% | 0.00% | 0.00% | 3.60% | 0.2% | 51.5% | 6.5% | 804 | 0 (0kW) |
| `building_train_8/fairbanks_8` | 1.6% | 64.6% | 32.4% | 0.00% | 0.00% | 0.00% | 1.38% | 0.0% | 31.0% | 3.7% | 1638 | 0 (0kW) |
| `v2_stress/v2_ashp_atlanta` | 2.5% | 69.4% | 24.7% | 0.00% | 0.00% | 0.00% | 3.30% | 0.2% | 52.3% | 6.9% | 0 | 59 (344kW) |
| `v2_stress/v2_ashp_fairbanks` | 1.0% | 74.9% | 22.6% | 0.00% | 0.00% | 0.00% | 1.55% | 0.0% | 32.1% | 4.0% | 0 | 755 (722kW) |

## 3. Omniscient Empty-Zone / Empty-AHU While Building Occupied

| Scenario | `06–09` Z-Empty / AHU-Empty-ON | `09–13` Z-Empty / AHU-Empty-ON | `13–19` Z-Empty / AHU-Empty-ON | `v_rh` OFF Leaks (MJ) | `U_off` Precharge (MJ) |
|---|---|---|---|---:|---:|
| `building_train_2/fairbanks_2` | 39.2% / 2.9% | 4.3% / 0.0% | 45.3% / 1.5% | 0.0 | 2834.0 |
| `building_train_2/phoenix_6` | 39.2% / 2.9% | 4.3% / 0.0% | 45.3% / 1.5% | 0.0 | 13.7 |
| `building_train_5/denver_3` | 38.5% / 1.7% | 3.8% / 0.0% | 42.4% / 0.8% | 0.0 | 1931.8 |
| `building_train_5/singapore_4` | 38.4% / 1.7% | 3.9% / 0.0% | 42.4% / 0.9% | 0.0 | 35.1 |
| `building_train_8/atlanta_1` | 39.6% / 1.7% | 2.9% / 0.0% | 43.9% / 0.8% | 0.0 | 1944.9 |
| `building_train_8/fairbanks_8` | 39.6% / 1.7% | 2.9% / 0.0% | 43.9% / 0.8% | 0.0 | 2807.7 |
| `v2_stress/v2_ashp_atlanta` | 39.6% / 1.7% | 2.9% / 0.0% | 43.9% / 0.8% | 0.0 | 0.0 |
| `v2_stress/v2_ashp_fairbanks` | 39.6% / 1.7% | 2.9% / 0.0% | 43.9% / 0.8% | 0.0 | 0.0 |
