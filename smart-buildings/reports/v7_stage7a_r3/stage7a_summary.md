# Stage 7A (`dev-29 + NoFP-6`) Schur-Stable V7 Summary

- **`V7_HASH`:** `ec3490f849fe6378` (frozen `V2=2992711848bcfa11`, `V3=238f96383688d7e3`, `V4=d5418871dc2730fc`, `V5=ef36608fea4efe6a`, `V6=074d6bede30ca821`)
- **Selected Stage 7A DEV Winner:** `V7a_StablePerAhu`

## 1. Aggregate Table (vs Locked Stage 4C `V3_Anchor`)

| Config | `tune_15` (`N=15`) | `train_proc_8` (`N=8`) | `v2_stress_6` (`N=6`) | `dev_29_all` (`N=29`) | `nofp_6` (`N=6`) | `pol_ms` |
|---|---|---|---|---|---|---:|
| `V3_Anchor` | `0.005896` (`+0.00%`, 0/15) | `0.023745` (`+0.00%`, 0/8) | `0.016214` (`+0.00%`, 0/6) | `0.012954` (`+0.00%`, 0/29) | `0.008671` (`+0.00%`, 0/6, max wK `6.87K`) | `2.49` |
| `V6b_PerAhuLead_R3` | `0.005611` (`-4.83%`, 15/15) | `0.022364` (`-5.82%`, 8/8) | `0.015579` (`-3.92%`, 6/6) | `0.012295` (`-5.09%`, 29/29) | `0.008227` (`-5.12%`, 6/6, max wK `4.71K`) | `3.56` |
| **`V7a_StablePerAhu`** | `0.005612` (`-4.80%`, 15/15) | `0.022453` (`-5.44%`, 8/8) | `0.015638` (`-3.55%`, 6/6) | `0.012332` (`-4.80%`, 29/29) | `0.008289` (`-4.40%`, 6/6, max wK `3.22K`) | `3.45` |

## 2. Tightened Stage 7A Kill Gates (`D1–D7`)

### `V7a_StablePerAhu` — **`PASS`**
- **`D1`:** `{'pass': True, 'b2_gt5k': 0, 'b2_wk': 3.60028076171875, 'b2_mae': 0.021466086122371348}`
- **`D2`:** `{'pass': True, 'bad_gt5k': [], 'new_5k': [], 'osc_events': [], 'nofp_max_wk': 3.221405029296875, 'cold_heavy_wk': 1.079742431640625}`
- **`D3`:** `{'pass': True, 'tune_delta_pct': -4.804952103877922, 'tune_wins': 15, 'dev29_delta_pct': -4.804133317315883, 'dev29_wins': 29, 'nofp_delta_pct': -4.399637841806214, 'nofp_wins': 6}`
- **`D4`:** `{'pass': True, 'ashp_deltas_pct': {'v2_stress/v2_ashp_atlanta': -13.490321026764983, 'v2_stress/v2_ashp_fairbanks': -7.842568977970845}}`
- **`D5`:** `{'pass': True, 'mean_pol_ms': 3.4477330787715474}`
- **`D6`:** `{'pass': True, 'hashes_ok': True}`
- **`D7`:** `{'pass': True, 'warm_ashp_regress': []}`

## 3. Per-Scenario Breakdown (`dev_29 + nofp_6`)

| Scenario | V3 MAE | V6b Δ% (wK) | V7a_StablePerAhu Δ% (>5K, wK, unw) |
|---|---:|---:|---|
| `building_train_2/atlanta_3` | `0.00283` | `-5.77%` (`0.19K`) | `-6.29%` (0, `0.14K`, `0.11K`) |
| `building_train_2/denver_8` | `0.00378` | `-7.54%` (`1.94K`) | `-7.54%` (0, `3.36K`, `3.36K`) |
| `building_train_2/fairbanks_2` | `0.01050` | `-6.41%` (`4.59K`) | `-6.12%` (0, `2.76K`, `3.35K`) |
| `building_train_2/phoenix_6` | `0.00708` | `-2.55%` (`0.23K`) | `-2.64%` (0, `0.09K`, `0.00K`) |
| `building_train_2/singapore_1` | `0.00465` | `-2.92%` (`0.15K`) | `-2.80%` (0, `0.14K`, `0.00K`) |
| `building_train_5/atlanta_6` | `0.00410` | `-3.73%` (`0.09K`) | `-3.57%` (0, `0.09K`, `0.03K`) |
| `building_train_5/denver_3` | `0.00361` | `-8.74%` (`0.57K`) | `-8.61%` (0, `0.43K`, `0.81K`) |
| `building_train_5/fairbanks_5` | `0.00148` | `-18.00%` (`0.17K`) | `-18.52%` (0, `0.16K`, `0.38K`) |
| `building_train_5/phoenix_1` | `0.00219` | `-13.44%` (`0.37K`) | `-13.34%` (0, `0.46K`, `0.80K`) |
| `building_train_5/singapore_4` | `0.00530` | `-2.04%` (`0.54K`) | `-1.93%` (0, `0.23K`, `0.00K`) |
| `building_train_8/atlanta_1` | `0.00420` | `-6.33%` (`0.20K`) | `-6.59%` (0, `0.13K`, `0.45K`) |
| `building_train_8/denver_6` | `0.00312` | `-5.43%` (`0.04K`) | `-6.07%` (0, `0.07K`, `0.05K`) |
| `building_train_8/fairbanks_8` | `0.02084` | `-3.58%` (`1.50K`) | `-3.33%` (0, `2.22K`, `2.22K`) |
| `building_train_8/phoenix_4` | `0.00945` | `-3.78%` (`0.09K`) | `-3.99%` (0, `0.09K`, `0.00K`) |
| `building_train_8/singapore_7` | `0.00528` | `-3.01%` (`0.05K`) | `-3.06%` (0, `0.05K`, `0.00K`) |
| `proc_curtain/fairbanks_cold` | `0.03522` | `-7.20%` (`3.98K`) | `-5.00%` (0, `0.73K`, `1.63K`) |
| `proc_heavy/fairbanks_cold` | `0.01329` | `-3.96%` (`0.32K`) | `-3.41%` (0, `0.33K`, `1.68K`) |
| `proc_heavy/fairbanks_m15k` | `0.02878` | `-2.42%` (`3.45K`) | `-2.84%` (0, `1.80K`, `3.04K`) |
| `proc_shift/b2_fairbanks_m15k` | `0.02379` | `-10.31%` (`8.46K`) | `-9.76%` (0, `3.60K`, `3.60K`) |
| `proc_shift/b5_fairbanks_m15k` | `0.00672` | `-8.13%` (`0.34K`) | `-8.08%` (0, `0.37K`, `0.84K`) |
| `proc_shift/b8_fairbanks_m18k` | `0.04722` | `-7.43%` (`4.28K`) | `-7.81%` (0, `1.75K`, `3.66K`) |
| `proc_shift/b8_phoenix_p8k` | `0.01509` | `-1.02%` (`0.18K`) | `-1.25%` (0, `0.09K`, `0.00K`) |
| `proc_tight/fairbanks_cold` | `0.01986` | `-3.20%` (`0.45K`) | `-2.88%` (0, `0.18K`, `0.31K`) |
| `v2_stress/v2_ashp_atlanta` | `0.00271` | `-13.38%` (`0.10K`) | `-13.49%` (0, `0.07K`, `0.28K`) |
| `v2_stress/v2_ashp_fairbanks` | `0.01527` | `-8.18%` (`1.80K`) | `-7.84%` (0, `1.08K`, `2.21K`) |
| `v2_stress/v2_cold_heavy_m15k` | `0.03433` | `-1.56%` (`4.32K`) | `-1.45%` (0, `1.08K`, `2.03K`) |
| `v2_stress/v2_hot_riyadh_p10k` | `0.01667` | `-0.67%` (`0.09K`) | `-0.90%` (0, `0.15K`, `0.00K`) |
| `v2_stress/v2_light_steel_minn` | `0.02516` | `-4.98%` (`2.35K`) | `-3.77%` (0, `1.77K`, `2.28K`) |
| `v2_stress/v2_shift_sched_0820` | `0.00313` | `-9.45%` (`0.12K`) | `-9.43%` (0, `0.10K`, `0.10K`) |
| `nofp/building_train_2/fairbanks_2` | `0.01055` | `-6.74%` (`4.71K`) | `-5.08%` (0, `3.22K`, `3.53K`) |
| `nofp/building_train_2/phoenix_6` | `0.00708` | `-2.45%` (`0.90K`) | `-2.43%` (0, `0.12K`, `0.00K`) |
| `nofp/building_train_5/denver_3` | `0.00370` | `-9.60%` (`3.79K`) | `-8.89%` (0, `1.00K`, `3.74K`) |
| `nofp/building_train_5/singapore_4` | `0.00534` | `-2.69%` (`0.10K`) | `-2.29%` (0, `0.40K`, `0.00K`) |
| `nofp/building_train_8/atlanta_1` | `0.00438` | `-9.11%` (`4.10K`) | `-9.43%` (0, `1.12K`, `1.20K`) |
| `nofp/building_train_8/fairbanks_8` | `0.02098` | `-4.20%` (`2.90K`) | `-3.42%` (0, `1.42K`, `2.41K`) |
