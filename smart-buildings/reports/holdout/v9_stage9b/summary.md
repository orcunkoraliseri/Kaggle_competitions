# V9 Stage 9B summary

**Verdict: FAIL**, `V9_HASH = 472ff455d94cce8a`

| Gate | Result |
|---|---|
| B1_benefit | PASS |
| B2_no_harm | PASS |
| B3_tail | FAIL |
| B5_clean_run | MISSING EVIDENCE |

| Set | n | V7 | V9 | Change | Wins | Worst | >5 K V7/V9 | Peak V7/V9 | Max wrong K | Giveback % |
|---|---|---|---|---|---|---|---|---|---|---|
| fresh24 | 24 | 0.010624 | 0.010452 | -1.62% | 22 | +0.00% `building_fresh_v8_6/singapore_0813` | 308/307 | 13.68/13.68 K | 2.80 K | 10.3% |
| one_person | 12 | 0.008486 | 0.008226 | -3.06% | 12 | -0.45% `building_fresh_v8_1/fairbanks_0108` | 0/0 | 4.24/4.24 K | 2.80 K | 10.9% |
| two_person | 12 | 0.012761 | 0.012677 | -0.66% | 10 | +0.00% `building_fresh_v8_6/singapore_0813` | 308/307 | 13.68/13.68 K | 1.22 K | 8.3% |

**Mandatory overnight swings disclosure (20-min swings > 1.5 K, all hours):** V7 = `1590`, V9 = `1680` (`+5.66%`), working-hours worse = `0`, largest swing V7/V9 = `3.56/4.34 K`.

```json
{
 "sensor_failures": {},
 "cpu_models": [
  "Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz"
 ],
 "swallowed_sensor_errors_total": 0,
 "sensor_failures_total": 0,
 "speed": {
  "wall_s_v7": 74549.8,
  "wall_s_v9": 79129.2,
  "wall_ratio": 1.0614,
  "wall_pass_1p10": true,
  "policy_ms_mean_v7": 5.242,
  "policy_ms_mean_v9": 7.776,
  "policy_ms_ratio": 1.483,
  "slowest_cluster_ms": 12.166,
  "ms_10_pass": null,
  "above_10ms": {
   "building_fresh_v8_3/minneapolis_1008": {
    "cluster_ms": 10.346637803336813,
    "retimed_ms": null
   },
   "building_fresh_v8_3/phoenix_0319": {
    "cluster_ms": 10.22151171824522,
    "retimed_ms": null
   },
   "building_fresh_v8_5/atlanta_1119": {
    "cluster_ms": 11.615712415678663,
    "retimed_ms": null
   },
   "building_fresh_v8_5/fairbanks_0820": {
    "cluster_ms": 11.358553726825415,
    "retimed_ms": null
   },
   "building_fresh_v8_5/minneapolis_0423": {
    "cluster_ms": 12.16607873745185,
    "retimed_ms": null
   },
   "building_fresh_v8_5/phoenix_1015": {
    "cluster_ms": 11.178905380020971,
    "retimed_ms": null
   }
  }
 },
 "swings_disclosure": {
  "largest_k_v7": 3.559173583984375,
  "largest_k_v9": 4.337371826171875,
  "working_hours_worse_than_v7": [],
  "night_and_day_room_steps_over_1p5k": {
   "V7a": 1590,
   "V9": 1680
  },
  "night_and_day_change_pct": 5.66
 },
 "gateway": {
  "status": "PASS",
  "scenario_id": "building_train_8/atlanta_1",
  "steps": 8641,
  "abs_diff": 5.2291577318230864e-11,
  "abs_diff_sub_vs_gw": 0.0,
  "abs_diff_sub_vs_direct": 5.2291577318230864e-11,
  "policy": "v13_bounded_release_mpc",
  "v9_hash": "472ff455d94cce8a",
  "submission_script": "/nfs/speed-scratch/o_iseri/smart-buildings/submissions/sub_v9_slotA_bounded_release_mpc.py",
  "submission_ipynb": "/nfs/speed-scratch/o_iseri/smart-buildings/kaggle_push_v9/slotA/sub_v9_slotA_bounded_release_mpc.ipynb",
  "notebook_check": {
   "ipynb_sha256": "4ab227cdcd392bb7",
   "py_sha256": "0abbc42f19d85e9e",
   "cells": 3,
   "notice_and_license_verified": true
  },
  "fresh_policy_instantiations": 1,
  "action_hash": "b32d05e1ea7323d12cc91f1f8161a81d26525a71d558cc0a1cfa791621bbaa50",
  "action_hash_exact_match": true,
  "direct_reward": -0.0038694180025275297,
  "gateway_reward": -0.003869418054819107,
  "standalone_reward": -0.003869418054819107,
  "policy_ms_per_step": 5.436,
  "gateway_wall_s": 789.54,
  "standalone_wall_s": 790.99,
  "sensor_failures": 0,
  "swallowed_sensor_errors": 0,
  "node": "speed-21",
  "platform": "Linux-x86_64"
 }
}
```
