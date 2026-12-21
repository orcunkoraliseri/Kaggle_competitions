# Stage 5B One-Shot Dual-Holdout Summary: `v5_stage5b`

- **Decision:** `NO_V5_SUBMISSION` -> Slot A = `None`
- **Final 2-Slot Portfolio:** `['Locked_V3_59971136', 'Locked_V2_59272988']`
- **Hashes:** `V5=ef36608fea4efe6a` | `V4=d5418871dc2730fc` | `V3=238f96383688d7e3` | `V2=2992711848bcfa11`
- **Complete Tasks:** `81/81`

## 1. Primary Unseen Bank: `fresh_v5-24` (`k = 1`, Gates `F1a–F1d`)
- **Status:** **`PASS`** | Failed: `[]`
- **MAE:** V5a `0.013475` vs V3 `0.013655` (`-1.32%`, `21/24` wins)
- **Tail (`>5K`):** V5a total `512` vs V3 `576` | tail_violations=`[]` | new_5k=`[]`
- **Peak (`wK`):** max `8.47 K` (`building_fresh_5/minn_nov19_m6k`), max dWK `+1.14 K` (`building_fresh_2/den_feb05`), peak_violations=`[]` | `pol_ms=2.34`

## 2. Longitudinal Bank: `conf-15 + audit-18` (4th touch, Gates `G1–G6`)
- **Status:** **`FAIL`** | Failed: `['G4_zero_gt5k_all33', 'G5_cliff_aware_peak_excursion']`
- **`conf-15`:** `0.007855` (`-0.70%`, `15/15` wins)
- **`audit-18`:** `0.006172` (`-0.74%`, `16/18` wins)
- **`pooled-33`:** `0.006937` (`-0.72%`, `31/33` wins)
- **Safety & Latency:** max `>5K` `0.236%`, max `wK` `5.73 K` (`building_train_1/fairbanks_1`), max `dWK` `+1.70 K` (`building_audit_2/minneapolis_3`), cliff_violations=`['building_train_1/fairbanks_1 (5.730K > 5.000K, V3=4.560K)']`, `pol_ms=2.00`
- **Stations:** `{'atlanta': -1.1762, 'denver': -2.2684, 'fairbanks': -2.4326, 'minneapolis': -1.3379, 'phoenix': -1.7626, 'singapore': -0.3483}`
