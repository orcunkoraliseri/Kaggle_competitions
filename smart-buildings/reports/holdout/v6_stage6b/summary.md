# Stage 6B One-Shot Dual-Holdout Summary: `v6_stage6b`

- **Decision:** `NO_V6_SUBMISSION` -> Slot A = `None`
- **Final 2-Slot Portfolio:** `['Locked_V3_59971136', 'Locked_V2_59272988']`
- **Candidate Evaluated:** `V6b_PerAhuLead` (`V6=074d6bede30ca821`)
- **Frozen Hashes:** `V5=ef36608fea4efe6a` | `V4=d5418871dc2730fc` | `V3=238f96383688d7e3` | `V2=2992711848bcfa11`
- **Complete Tasks:** `81/81`

## 1. Primary Unseen Bank: `fresh_v6-24` (`k = 1`, Gates `F1a–F1d`)
- **Status:** **`FAIL`** | Failed: `['F1b_fresh24_tail_and_zero_new_5k', 'F1c_fresh24_peak_excursion']`
- **MAE:** V6b_PerAhuLead `0.013814` vs V3 `0.014699` (`-6.02%`, `24/24` wins)
- **Tail (`>5K`):** V6b_PerAhuLead total `35` vs V3 `52` | tail_violations=`['building_fresh_v6_5/fbx_jan10 (V6=35 > V3=0)']` | new_5k=`['building_fresh_v6_5/fbx_jan10 (V3=4.357K/0 -> V6=8.031K/35)']`
- **Peak (`wK`):** max `8.03 K` (`building_fresh_v6_5/fbx_jan10`), max dWK `+3.67 K` (`building_fresh_v6_5/fbx_jan10`), peak_violations=`['building_fresh_v6_5/fbx_jan10 (V6=8.031K > 4.857K, V3=4.357K)']` | `pol_ms=3.51`

## 2. Longitudinal Bank: `conf-15 + audit-18` (5th touch, Gates `G1–G6`)
- **Status:** **`FAIL`** | Failed: `['G4_zero_gt5k_all33', 'G5_cliff_aware_peak_excursion']`
- **`conf-15`:** `0.007542` (`-4.66%`, `15/15` wins)
- **`audit-18`:** `0.005884` (`-5.38%`, `18/18` wins)
- **`pooled-33`:** `0.006637` (`-5.01%`, `33/33` wins)
- **Safety & Latency:** max `>5K` `0.506%`, max `wK` `7.05 K` (`building_train_1/fairbanks_1`), max `dWK` `+2.49 K` (`building_train_1/fairbanks_1`), cliff_violations=`['building_train_1/fairbanks_1 (7.051K > 5.000K, V3=4.560K)']`, `pol_ms=2.82`
- **Stations:** `{'atlanta': -5.3804, 'denver': -10.7713, 'fairbanks': -7.4913, 'minneapolis': -4.7049, 'phoenix': -6.9439, 'singapore': -2.1919}`
