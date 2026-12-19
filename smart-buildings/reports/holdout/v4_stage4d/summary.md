# Stage 4D One-Shot Holdout Summary: `v4_stage4d`

- **Decision:** `NO_V4_SUBMISSION` -> Slot A = `None`
- **Final 2-Slot Portfolio:** `['Locked_V3_59971136', 'Locked_V2_59272988']`
- **Locked V4 Hash:** `d5418871dc2730fc` | **V3 Ref Hash:** `238f96383688d7e3` | **V2 Hash:** `2992711848bcfa11`
- **Complete Tasks:** `66/66`

| Candidate | Role | Status | `conf-15` MAE (`%`, wins) | `audit-18` MAE (`%`, wins) | Pooled-33 (`%`, wins) | Max `>5K` | Max `wK` (`dWK`) | `pol_ms` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `P_V4_Clean_Full` | `primary` | `FAIL` | 0.007859 (-0.66%, 15/15) | 0.006172 (-0.73%, 16/18) | 0.006939 (-0.69%, 31/33) | 0.101% | 5.62 K (+1.70 K) | 2.66 |
| `F_V4_PurePhysics` | `fallback` | `FAIL` | 0.007864 (-0.59%, 9/15) | 0.006167 (-0.82%, 12/18) | 0.006938 (-0.70%, 21/33) | 0.101% | 5.63 K (+1.28 K) | 2.60 |

- `P_V4_Clean_Full` failed_gates=`['g4_zero_gt5k_all33', 'g5_cliff_aware_peak_excursion']` cliff_violations=`['building_train_1/fairbanks_1 (5.620K > 5.000K, V3=4.560K)']` worst_wk=`building_train_1/fairbanks_1` worst_dwk=`building_audit_2/minneapolis_3` stations=`{'atlanta': -1.1762, 'denver': -2.2722, 'fairbanks': -2.4158, 'minneapolis': -1.3249, 'phoenix': -1.7483, 'singapore': -0.3509}`
- `F_V4_PurePhysics` failed_gates=`['g3_pooled33_improve_and_wins', 'g4_zero_gt5k_all33', 'g5_cliff_aware_peak_excursion']` cliff_violations=`['building_train_1/fairbanks_1 (5.630K > 5.000K, V3=4.560K)']` worst_wk=`building_train_1/fairbanks_1` worst_dwk=`building_audit_6/atlanta_7` stations=`{'atlanta': -0.9456, 'denver': -2.1471, 'fairbanks': -2.136, 'minneapolis': -1.1207, 'phoenix': -1.3232, 'singapore': 0.0668}`
