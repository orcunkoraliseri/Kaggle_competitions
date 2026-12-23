# V9 Stage 9A summary

**Verdict: PASS**, `V9_HASH = 472ff455d94cce8a`

| Gate | Result |
|---|---|
| 9A1_same_code | PASS |
| 9A2_benefit | PASS |
| 9A3_no_harm | PASS |
| 9A4_tail | PASS |
| 9A5_cost_of_mistakes | PASS |
| 9A6_clean_run | PASS |

| Set | n | V7 | V9 | Change | Wins | Worst | >5 K V7/V9 | Peak V7/V9 | Max wrong K | Giveback % |
|---|---|---|---|---|---|---|---|---|---|---|
| balanced30 | 30 | 0.005604 | 0.005505 | -1.76% | 24 | +0.00% `c2/building_train_5/atlanta_6` | 0/0 | 3.36/3.45 K | 2.86 K | 13.6% |
| nofp6 | 6 | 0.008289 | 0.008238 | -0.62% | 4 | +0.00% `nofp/building_train_5/singapore_4` | 0/0 | 3.22/3.22 K | 0.00 K | 0.5% |
| stress14 | 14 | 0.019532 | 0.019439 | -0.48% | 12 | +0.00% `proc_shift/b8_phoenix_p8k` | 0/0 | 3.60/3.63 K | 3.08 K | 19.7% |
| one_person | 15 | 0.005596 | 0.005448 | -2.64% | 15 | -0.18% `c1/building_train_2/singapore_1` | 0/0 | 3.26/2.83 K | 2.86 K | 17.4% |
| two_person | 15 | 0.005612 | 0.005563 | -0.88% | 9 | +0.00% `c2/building_train_5/atlanta_6` | 0/0 | 3.36/3.45 K | 0.35 K | 0.0% |
| in_range36 | 36 | 0.006052 | 0.005961 | -1.50% | 28 | +0.00% `c2/building_train_5/atlanta_6` | 0/0 | 3.36/3.45 K | 2.86 K | 12.5% |
| all50 | 50 | 0.009826 | 0.009735 | -0.93% | 40 | +0.00% `c2/building_train_5/atlanta_6` | 0/0 | 3.60/3.63 K | 3.08 K | 14.7% |

**Mandatory overnight swings disclosure (20-min swings > 1.5 K, all hours):** V7 = `1029`, V9 = `1246` (`+21.09%`), working-hours worse = `0`, largest swing V7/V9 = `4.80/4.80 K`.

```json
{
 "sensor_failures": {},
 "same_code_diffs": {
  "c1/building_train_5/singapore_4": 0.0,
  "c2/building_train_5/singapore_4": 0.0,
  "c1/building_train_8/phoenix_4": 0.0,
  "c1/building_train_8/fairbanks_8": 0.0,
  "v2_stress/v2_light_steel_minn": 0.0
 },
 "cpu_models": [
  "Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz"
 ],
 "paired_node_mismatches": [],
 "swallowed_sensor_errors_total": 0,
 "sensor_failures_total": 0,
 "worst_wrong_top5": [
  [
   "v2_stress/v2_light_steel_minn",
   3.08,
   1,
   1.213
  ],
  [
   "c1/building_train_8/phoenix_4",
   2.86,
   2,
   0.115
  ],
  [
   "proc_heavy/fairbanks_m15k",
   2.79,
   1,
   0.075
  ],
  [
   "c1/building_train_8/fairbanks_8",
   2.25,
   1,
   0.061
  ],
  [
   "c1/building_train_2/singapore_1",
   2.11,
   4,
   0.165
  ]
 ],
 "speed": {
  "wall_s_v7": 60047.1,
  "wall_s_v9": 60608.8,
  "wall_ratio": 1.0094,
  "wall_pass_1p10": true,
  "policy_ms_mean_v7": 5.168,
  "policy_ms_mean_v9": 7.492,
  "policy_ms_ratio": 1.45,
  "slowest_cluster_ms": 11.252,
  "ms_10_pass": null,
  "above_10ms": {
   "c2/building_train_5/denver_3": {
    "cluster_ms": 10.38852352721733,
    "retimed_ms": null
   },
   "c2/building_train_5/phoenix_1": {
    "cluster_ms": 10.216519918557658,
    "retimed_ms": null
   },
   "c1/building_train_2/atlanta_3": {
    "cluster_ms": 10.099788706146583,
    "retimed_ms": null
   },
   "c1/building_train_2/fairbanks_2": {
    "cluster_ms": 10.581608140974248,
    "retimed_ms": null
   },
   "c1/building_train_2/phoenix_6": {
    "cluster_ms": 10.125642334302634,
    "retimed_ms": null
   },
   "c2/building_train_2/atlanta_3": {
    "cluster_ms": 10.612839458338353,
    "retimed_ms": null
   },
   "c2/building_train_2/denver_8": {
    "cluster_ms": 10.607193809422217,
    "retimed_ms": null
   },
   "c2/building_train_2/fairbanks_2": {
    "cluster_ms": 10.471109884316252,
    "retimed_ms": null
   },
   "c2/building_train_2/phoenix_6": {
    "cluster_ms": 10.180451333413927,
    "retimed_ms": null
   },
   "proc_shift/b2_fairbanks_m15k": {
    "cluster_ms": 10.971457357475257,
    "retimed_ms": null
   },
   "nofp/building_train_2/fairbanks_2": {
    "cluster_ms": 10.605372855409062,
    "retimed_ms": null
   },
   "nofp/building_train_2/phoenix_6": {
    "cluster_ms": 11.252050853730637,
    "retimed_ms": null
   }
  }
 },
 "swings_disclosure": {
  "largest_k_v7": 4.80352783203125,
  "largest_k_v9": 4.80352783203125,
  "working_hours_worse_than_v7": [],
  "night_and_day_room_steps_over_1p5k": {
   "V7a": 1029,
   "V9": 1246
  },
  "night_and_day_change_pct": 21.09
 },
 "watch_spike_share": {
  "c1/building_train_8/fairbanks_8": 0.05673753676416792,
  "c2/building_train_8/fairbanks_8": 0.0527572107415184
 }
}
```
