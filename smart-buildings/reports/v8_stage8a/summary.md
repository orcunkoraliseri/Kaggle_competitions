# V8 Stage 8A summary

**Verdict: FAIL**, `V8_HASH = d86d73ab834ead80`

| Gate | Result |
|---|---|
| equivalence | FAIL |
| A1 | PASS |
| A2 | PASS |
| A3 | FAIL |
| A4 | FAIL |
| A5 | MISSING EVIDENCE |

| Set | n | V7 | V8 | Change | Wins | Worst | >5 K V7/V8 | Peak V7/V8 | Wrong rel. |
|---|---|---|---|---|---|---|---|---|---|
| balanced30 | 30 | 0.005604 | 0.005490 | -2.04% | 28 | +1.63% `c2/building_train_5/singapore_4` | 0/0 | 3.36/3.45 K | 1.106% |
| nofp6 | 6 | 0.008289 | 0.008214 | -0.91% | 6 | -0.61% `nofp/building_train_2/fairbanks_2` | 0/0 | 3.22/3.22 K | 0.200% |
| stress14 | 14 | 0.019532 | 0.019385 | -0.75% | 12 | +0.43% `proc_heavy/fairbanks_m15k` | 0/4 | 3.60/5.18 K | 1.295% |
| one_person | 15 | 0.005596 | 0.005441 | -2.77% | 15 | -0.58% `c1/building_train_2/singapore_1` | 0/0 | 3.26/3.26 K | 0.206% |
| two_person | 15 | 0.005612 | 0.005539 | -1.31% | 13 | +1.63% `c2/building_train_5/singapore_4` | 0/0 | 3.36/3.45 K | 1.106% |

```json
{
 "sensor_failures": {},
 "prototype_max_diff": 1.4238376523415495e-05,
 "wrong_release_top5": [
  [
   "v2_stress/v2_light_steel_minn",
   0.012952843553936451
  ],
  [
   "proc_curtain/fairbanks_cold",
   0.011904761904761904
  ],
  [
   "c2/building_train_5/singapore_4",
   0.011055073633245914
  ],
  [
   "proc_heavy/fairbanks_m15k",
   0.006216108980293612
  ],
  [
   "c2/building_train_2/singapore_1",
   0.003990555684879119
  ]
 ],
 "afternoon_comfort_share_pct": 0.45670255604234367,
 "swings": {
  "pass": true,
  "largest_k_v7": 4.80352783203125,
  "largest_k_v8": 4.80352783203125,
  "working_hours_worse_than_v7": [],
  "more_than_1k_above_v7": [],
  "night_and_day_room_steps_over_1p5k": {
   "V7a": 1029,
   "V8": 1268
  }
 },
 "speed": {
  "pass": null,
  "slowest_cluster_ms": 38.25780925333135,
  "above_limit": {
   "c1/building_train_5/atlanta_6": {
    "cluster_ms": 14.55612979918644,
    "retimed_ms": null
   },
   "c1/building_train_5/denver_3": {
    "cluster_ms": 26.772840528886903,
    "retimed_ms": null
   },
   "c1/building_train_5/fairbanks_5": {
    "cluster_ms": 17.181961485659013,
    "retimed_ms": null
   },
   "c2/building_train_5/atlanta_6": {
    "cluster_ms": 18.827303814059295,
    "retimed_ms": null
   },
   "c2/building_train_5/denver_3": {
    "cluster_ms": 15.489586038758581,
    "retimed_ms": null
   },
   "c2/building_train_5/fairbanks_5": {
    "cluster_ms": 18.301356682005228,
    "retimed_ms": null
   },
   "c2/building_train_5/phoenix_1": {
    "cluster_ms": 14.816808921656316,
    "retimed_ms": null
   },
   "c2/building_train_5/singapore_4": {
    "cluster_ms": 14.788129851634341,
    "retimed_ms": null
   },
   "c1/building_train_2/atlanta_3": {
    "cluster_ms": 23.755532324907513,
    "retimed_ms": null
   },
   "c1/building_train_2/denver_8": {
    "cluster_ms": 19.13248504190253,
    "retimed_ms": null
   },
   "c1/building_train_2/fairbanks_2": {
    "cluster_ms": 20.58538552789994,
    "retimed_ms": null
   },
   "c1/building_train_2/phoenix_6": {
    "cluster_ms": 16.106585664069655,
    "retimed_ms": null
   },
   "c1/building_train_2/singapore_1": {
    "cluster_ms": 19.633583880312035,
    "retimed_ms": null
   },
   "c2/building_train_2/atlanta_3": {
    "cluster_ms": 13.595530859567116,
    "retimed_ms": null
   },
   "c2/building_train_2/fairbanks_2": {
    "cluster_ms": 16.94138803416502,
    "retimed_ms": null
   },
   "c2/building_train_2/phoenix_6": {
    "cluster_ms": 20.70190499979179,
    "retimed_ms": null
   },
   "c2/building_train_2/singapore_1": {
    "cluster_ms": 20.783596294926678,
    "retimed_ms": null
   },
   "nofp/building_train_5/denver_3": {
    "cluster_ms": 18.81684635622218,
    "retimed_ms": null
   },
   "nofp/building_train_5/singapore_4": {
    "cluster_ms": 18.07325846981527,
    "retimed_ms": null
   },
   "nofp/building_train_2/fairbanks_2": {
    "cluster_ms": 21.27813869252956,
    "retimed_ms": null
   },
   "nofp/building_train_2/phoenix_6": {
    "cluster_ms": 38.25780925333135,
    "retimed_ms": null
   },
   "proc_shift/b5_fairbanks_m15k": {
    "cluster_ms": 15.254166814965073,
    "retimed_ms": null
   },
   "proc_shift/b2_fairbanks_m15k": {
    "cluster_ms": 23.027455332690064,
    "retimed_ms": null
   },
   "proc_heavy/fairbanks_cold": {
    "cluster_ms": 12.69636599963296,
    "retimed_ms": null
   },
   "proc_heavy/fairbanks_m15k": {
    "cluster_ms": 10.659241447919394,
    "retimed_ms": null
   },
   "v2_stress/v2_cold_heavy_m15k": {
    "cluster_ms": 11.287628794148244,
    "retimed_ms": null
   }
  }
 },
 "mac_vs_linux_diff": {
  "c1/building_train_8/fairbanks_8": 0.0,
  "v2_stress/v2_cold_heavy_m15k": 0.0,
  "nofp/building_train_8/atlanta_1": 0.0
 },
 "watch_spike_share": {
  "c1/building_train_8/fairbanks_8": 0.05849343732166635,
  "c2/building_train_8/fairbanks_8": 0.05273510885180683
 }
}
```
