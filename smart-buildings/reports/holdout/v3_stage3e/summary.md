# Stage 3E One-Shot Holdout Summary: `v3_stage3e`

- **Decision:** `NO_V7_SUBMISSION` -> Slot A = `None`
- **Final 2-Slot Portfolio:** `['Locked_V2_59272988', 'Locked_V1_59216721']`
- **Locked V3 Hash:** `238f96383688d7e3` | **Locked V2 Hash:** `2992711848bcfa11`
- **Complete Tasks:** `66/66`

| Candidate | Role | Status | `conf-15` MAE (`%`, wins) | `audit-18` MAE (`%`, wins) | Pooled-33 (`%`) | Max `>5K` | Max `dWK` | `pol_ms` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `P_d08_g100_L5s2_253` | `primary` | `FAIL` | 0.007911 (-1.74%, 14/15) | 0.006218 (-1.82%, 16/18) | -1.78% (30/33) | 0.000% | +0.675 K | 2.54 |
| `F_d01_v7c07_replica` | `fallback` | `FAIL` | 0.007924 (-1.58%, 15/15) | 0.006221 (-1.77%, 18/18) | -1.67% (33/33) | 0.000% | +0.675 K | 2.34 |

- `P_d08_g100_L5s2_253` failed_gates=`['g5_worst_k_delta_le_050k']` worst_dwk=`building_audit_3/fairbanks_3` stations=`{'atlanta': -3.4492, 'denver': -2.6371, 'fairbanks': -3.8044, 'minneapolis': -2.9921, 'phoenix': -4.2549, 'singapore': -4.5289}`
- `F_d01_v7c07_replica` failed_gates=`['g5_worst_k_delta_le_050k']` worst_dwk=`building_audit_3/fairbanks_3` stations=`{'atlanta': -3.1546, 'denver': -2.7368, 'fairbanks': -3.113, 'minneapolis': -2.6992, 'phoenix': -4.1273, 'singapore': -4.188}`
