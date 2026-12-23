# V8 diagnostic on balanced-30

**Verdict: OWNER_DECISION**, candidate: V8_DetWait

| Rule | Result | Detail |
|---|---|---|
| 1 right notebook settings | True | 150 runs checked |
| 2 benefit of the detector | True | -1.99% pooled, 28/30 wins |
| 3 afternoon comfort lost | True | 0.45% of the pooled score |
| 4 one person is visible | False | lowest ratio 11.3, 0 below 5; spikes 2.2% of all readings, above 5% in 2 scenarios |
| 5 night cooling (keep or drop) | False | 0.20% gain in 22 scenarios, worst +1.83% (c1/building_train_5/phoenix_1) |

## Every arm against V7 (minus means better)

| Arm | All 30 | 1 person | 2 people | Wins | Worst scenario |
|---|---:|---:|---:|---:|---|
| Notebook_Real | -1.72% | -2.54% | -0.89% | 27/30 | +3.60% c2/building_train_5/phoenix_1 |
| V7_Detector | -1.99% | -2.66% | -1.32% | 28/30 | +1.36% c2/building_train_5/singapore_4 |
| V8_DetFlush | -2.08% | -2.83% | -1.33% | 29/30 | +1.36% c2/building_train_5/singapore_4 |
| V8_DetWait | -2.04% | -2.77% | -1.32% | 28/30 | +1.36% c2/building_train_5/singapore_4 |
| V8_Full | -2.13% | -2.94% | -1.33% | 29/30 | +1.36% c2/building_train_5/singapore_4 |

## Stage 8A gates already visible here (information only)

| Arm | A1 | A2 | A3 | A4 part | Wrong releases, max | Swing, max | ms/step |
|---|---|---|---|---|---:|---:|---:|
| Notebook_Real | True | True | True | True | 0.54% | 4.26 K | 7.9 |
| V7_Detector | True | True | True | True | 1.00% | 4.46 K | 15.6 |
| V8_DetFlush | True | True | True | True | 1.00% | 4.70 K | 14.2 |
| V8_DetWait | True | True | True | True | 1.00% | 4.46 K | 20.7 |
| V8_Full | True | True | True | True | 1.00% | 4.70 K | 20.5 |

V7 itself: largest swing 4.60 K.
Mac against this machine: 8 episodes, largest score difference 1.9e-10.

## Change against V7 in each scenario

| Scenario | V7 score | Notebook_Real | V7_Detector | V8_DetFlush | V8_DetWait | V8_Full |
|---|---:|---:|---:|---:|---:|---:|
| c2/building_train_2/atlanta_3 | 0.002656 | -2.94% | -3.41% | -4.08% | -3.41% | -4.08% |
| c1/building_train_2/atlanta_3 | 0.002589 | -6.44% | -6.87% | -7.74% | -6.87% | -7.74% |
| c2/building_train_2/denver_8 | 0.003499 | -0.77% | -1.52% | -1.43% | -1.52% | -1.43% |
| c1/building_train_2/denver_8 | 0.003510 | -2.15% | -3.05% | -2.79% | -3.05% | -2.79% |
| c2/building_train_2/fairbanks_2 | 0.009855 | -0.19% | -0.81% | -0.75% | -0.81% | -0.75% |
| c1/building_train_2/fairbanks_2 | 0.009921 | -1.43% | -1.80% | -1.76% | -1.80% | -1.76% |
| c2/building_train_2/phoenix_6 | 0.006897 | -1.44% | -1.03% | -1.08% | -1.03% | -1.08% |
| c1/building_train_2/phoenix_6 | 0.006797 | -2.70% | -2.79% | -2.95% | -2.79% | -2.95% |
| c2/building_train_2/singapore_1 | 0.004522 | -0.78% | +0.44% | -0.11% | +0.44% | -0.13% |
| c1/building_train_2/singapore_1 | 0.004436 | -2.18% | -0.61% | -1.93% | -0.61% | -1.93% |
| c2/building_train_5/atlanta_6 | 0.003955 | -1.47% | -1.12% | -0.13% | -1.12% | -0.13% |
| c1/building_train_5/atlanta_6 | 0.003858 | -3.71% | -2.61% | -2.56% | -2.61% | -2.56% |
| c2/building_train_5/denver_3 | 0.003298 | -0.06% | -2.10% | -0.47% | -2.10% | -0.47% |
| c1/building_train_5/denver_3 | 0.003372 | -2.05% | -4.26% | -3.56% | -4.26% | -3.56% |
| c2/building_train_5/fairbanks_5 | 0.001208 | -2.80% | -4.62% | -6.04% | -4.62% | -6.04% |
| c1/building_train_5/fairbanks_5 | 0.001162 | -8.36% | -10.09% | -10.64% | -10.09% | -10.64% |
| c2/building_train_5/phoenix_1 | 0.001900 | +3.60% | -1.85% | -0.16% | -1.85% | -0.16% |
| c1/building_train_5/phoenix_1 | 0.001934 | +0.11% | -4.38% | -2.63% | -4.38% | -2.63% |
| c2/building_train_5/singapore_4 | 0.005202 | -0.82% | +1.36% | +1.36% | +1.36% | +1.36% |
| c1/building_train_5/singapore_4 | 0.005100 | -1.63% | -0.77% | -1.30% | -0.77% | -1.30% |
| c2/building_train_8/atlanta_1 | 0.003926 | -0.94% | -1.60% | -1.60% | -1.60% | -1.60% |
| c1/building_train_8/atlanta_1 | 0.003996 | -2.63% | -3.56% | -3.56% | -3.56% | -3.56% |
| c2/building_train_8/denver_6 | 0.002930 | -4.12% | -5.53% | -8.13% | -5.53% | -8.13% |
| c1/building_train_8/denver_6 | 0.002854 | -4.43% | -4.58% | -7.69% | -4.58% | -7.69% |
| c2/building_train_8/fairbanks_8 | 0.020144 | -1.03% | -0.75% | -0.75% | -0.75% | -0.75% |
| c1/building_train_8/fairbanks_8 | 0.020343 | -1.86% | -1.63% | -1.63% | -1.63% | -1.63% |
| c2/building_train_8/phoenix_4 | 0.009076 | -1.14% | -2.93% | -2.94% | -2.93% | -2.94% |
| c1/building_train_8/phoenix_4 | 0.009017 | -2.84% | -3.32% | -3.25% | -3.94% | -3.94% |
| c2/building_train_8/singapore_7 | 0.005116 | +0.82% | -1.25% | -1.27% | -1.25% | -1.27% |
| c1/building_train_8/singapore_7 | 0.005044 | -4.24% | -3.29% | -3.31% | -3.88% | -3.91% |
