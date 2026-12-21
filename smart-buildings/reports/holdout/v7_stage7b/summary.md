# Stage 7B One-Shot Dual-Holdout Summary: `v7_stage7b`

- **Decision:** `PROMOTE_V7_SLOT_A_RULE_B` -> Slot A = `V7a_StablePerAhu` (Tail-Safe = `False`)
- **Final 2-Slot Portfolio:** `['V7a_StablePerAhu', 'Locked_V3_59971136']`
- **Rule A (`F1a–F1d` + `G1–G6`):** **`FAIL`**
- **Rule B (Pre-Holdout Amendment A3 Kaggle Entry):** **`PASS`** (failed=`[]`)
- **Candidate Evaluated:** `V7a_StablePerAhu` (`V7=ec3490f849fe6378`)
- **Frozen Hashes:** `V6=074d6bede30ca821` | `V5=ef36608fea4efe6a` | `V4=d5418871dc2730fc` | `V3=238f96383688d7e3` | `V2=2992711848bcfa11`
- **Complete Tasks:** `81/81`

## 1. Primary Unseen Bank: `fresh_v7-24` (`k = 1`, Gates `F1a–F1d`)
- **Status:** **`PASS`** | Failed: `[]`
- **MAE:** V7a_StablePerAhu `0.011374` vs V3 `0.011965` (`-4.93%`, `24/24` wins, worst `-1.58%` on `building_fresh_v7_2/sgp_apr12_humid`)
- **Tail (`>5K`):** V7a_StablePerAhu total `0` vs V3 `64` | tail_violations=`[]` | new_5k=`[]`
- **Peak (`wK`):** max `2.83 K` (`building_fresh_v7_6/fbx_oct19_m10k`), max dWK `+0.08 K` (`building_fresh_v7_3/fbx_apr06_m14k`), peak_violations=`[]` | `pol_ms=4.35`
- **By Building:** `{'building_fresh_v7_1': -7.0115, 'building_fresh_v7_2': -4.4047, 'building_fresh_v7_3': -3.8349, 'building_fresh_v7_4': -4.5936, 'building_fresh_v7_5': -5.0163, 'building_fresh_v7_6': -6.9859}`
- **By Weather:** `{'atl_jan01_mix': -9.4305, 'atl_oct10_swing': -9.9299, 'den_mar08_m8k': -3.4712, 'den_sep08_swing': -10.7633, 'fbx_apr06_m14k': -3.4215, 'fbx_oct06_snap': -4.6687, 'fbx_oct19_m10k': -6.315, 'minn_mar13_m12k': -2.3534, 'phx_jun01_hot': -2.606, 'phx_jun01_p5k': -2.109, 'sgp_apr12_humid': -1.5832, 'sgp_jan01_humid': -4.6838}`

## 2. Longitudinal Bank: `conf-15 + audit-18` (6th touch, Gates `G1–G6`)
- **Status:** **`FAIL`** | Failed: `['G5_cliff_aware_peak_excursion']`
- **`conf-15`:** `0.007534` (`-4.77%`, `15/15` wins)
- **`audit-18`:** `0.005936` (`-4.54%`, `18/18` wins)
- **`pooled-33`:** `0.006662` (`-4.66%`, `33/33` wins, worst `-0.93%` on `building_audit_2/minneapolis_3`)
- **Safety & Latency:** max `>5K` `0.000%` (total `0` vs V3 `0`), max `wK` `3.79 K` (`building_train_7/atlanta_8`), max `dWK` `+2.98 K` (`building_train_7/singapore_6`), cliff_violations=`['building_train_7/atlanta_8 (3.788K > 3.500K, V3=1.051K)']`, `pol_ms=2.66`
- **Stations:** `{'atlanta': -5.1542, 'denver': -10.2438, 'fairbanks': -7.764, 'minneapolis': -4.674, 'phoenix': -7.1116, 'singapore': -1.9009}`

## 3. Pre-Holdout Amendment A3 — Rule B & Diagnostics (57 Episodes)
- **Rule B Status:** **`PASS`** | Gates: `{'B1_core_perf_and_latency': True, 'B2_total_gt5k_57_le_cap': True, 'B3_worst_episode_delta_le_0p5pct': True, 'B4_max_occ_peak_le_10k': True, 'B5_zero_persistent_osc_57': True}`
- **57-Ep `>5K` Total:** V7 `0` vs cap `64` (V3 total `64`)
- **57-Ep Worst Episode Delta:** `-0.93%` (`building_audit_2/minneapolis_3`)
- **57-Ep Max Peak Excursion:** `3.79 K` (`building_train_7/atlanta_8`)
- **57-Ep Oscillation & Freeze Diagnostics:** internal persistent osc `0`, controller-independent occupied P4 events `0` (max swing `1.15 K`), coldest empty zone `-24.25 C`
