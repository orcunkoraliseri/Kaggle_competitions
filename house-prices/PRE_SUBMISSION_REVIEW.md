# PRE_SUBMISSION_REVIEW — Independent Audit Before Final Kaggle Submission

**Date:** 2026-11-28 · **Scope:** `PRE_SUBMISSION_EVAL_PROMPT.md` checks 1–7 · **Mode:** read-only for all project code, ledgers and submissions.

**Evidence.** Every number below was recomputed by the scripts in `scripts/audit/pre_submission/`. Their full output is saved in `reports/pre_submission_audit/*.log`.

| Script | What it verifies | Runtime |
|---|---|---|
| `a1_verify_artifacts.py` | `folds.csv`, every `preds/*.npz`, recomputed `experiment_log.csv`, blend identity, both CSVs, `Id 2550` arithmetic | 3 s |
| `a2_verify_features.py` | `features.py` against every fix adopted from `IMP_REVIEW.md`, test trap rows, unseen categories, static leakage scan | 5 s |
| `a3_reproduce_fresh_seeds.py` | (A) re-runs enet/SVR/XGB/LGBM from the current code; (B) re-scores everything on **fresh seeds 200–204** that no decision ever touched | 9 min |
| `a3c_nested_tuning.py` | Fully nested re-tuning of SVR (grid) and XGB (Optuna) inside each outer fold of seed 100 | 34 min |
| `a4_test_edge_cases.py` | Test distributions, top/bottom/disagreement rows, extrapolation, known traps (writes `a4_test_rows.csv`) | 10 s |
| `a5_ensemble_checks.py` | Residual correlations, pruning, weight surface, nested NNLS, bagging, replication on fresh seeds | 5 s |
| `a6_id2550_decision.py` | Twin and midpoint recomputation; decision analysis under two scoring rules | 5 s |

No external `SalePrice` labels for the test set were consulted.

---

## 1. Verdict

**CONDITIONAL GO.**

- **`final_blend_twin.csv`: GO as is.** The pipeline is leak-free, reproduces bit-for-bit, and every logged number recomputes exactly. Selection bias is about +1–2e-4.
- **`final_blend_midpoint.csv`: valid file, but probably the wrong second slot.** If the final ranking uses the **better of your two selected submissions** (Kaggle's standard final-selection rule; I could not confirm it for this specific competition), the log-midpoint is a single-submission hedge and is dominated as a *second* slot. A market-value slot B halves the worst-case penalty (§3, R1). If only one submission's score will ever count, keep the midpoint.

## 2. Blocking Bugs (Fix Before Submitting)

**None found.** Evidence:
- Both CSVs pass every hard check.
- All 11 prediction archives are consistent with `experiment_log.csv` to within 1e-6.
- Re-running the four models from the current code reproduces the saved OOF and test arrays with **max |diff| = 0.0**.

Non-blocking hygiene notes (none of them affects the submissions):

| Where | Issue | Impact |
|---|---|---|
| `scripts/run_experiments.py:956-962` | The CatBoost "≤120 s time box" is checked only *after* the whole 10-fold probe has finished. Each fit took about 85 s (`catboost_info/time_left.tsv`), so the probe burned about 14 min and was then skipped silently: its score is not logged. CatBoost also writes `catboost_info/` into the project root (`allow_writing_files=False` or `train_dir` would avoid that). | None on the submissions |
| `scripts/build_ensemble.py:390-403` | The edge-row notes mislabel `1829` ("extreme lot") and `2072` ("partial-NA"). The real reasons are `GarageCars = 5` and `GarageArea = 1,488`. | Cosmetic |
| `IMPLEMENTATION_PLAN.md` Phase 1 | The plan says to leave "counts, ordinals, and years unscaled". The code standardizes every non-binary numeric column (`features.py:390-392, 413`). **The code is right**: unscaled years would wreck the RBF-SVR and the penalties. Fix the plan's wording, not the code. | None |
| `reports/experiment_log.csv` 10:31 → 10:39 | The first Phase-2 run tested trees with `core_mode=full` (DROP). The code was then changed to add `totals_only` and re-run on the same confirmation seeds, a forking path. It **replicates on fresh seeds**: `totals_only` beats `full` by −11.6e-4 (4/5) with Phase-2 params and by −12.6e-4 (5/5) with the tuned XGB. | None |

## 3. Material Risks & High-Value Checks (ranked by expected effect)

**R1. The `Id 2550` slot-B choice is the only lever left above about 1e-4.** (`a6_id2550_decision.log`)
- **Slot A (twin) is well supported.** `2550` sold New/Partial in **Oct 2007, the same month as twin `524`**, and is a 2008 build sold before completion. The two `keep_all` GBDTs independently put it at **$254k / $289k**.
- **The twin estimate is robust.** Mean log price gives $171,930; $/GrLivArea scaling gives $170,546; $/TotalSF scaling gives $182,824.
- **The midpoint's anchor is fragile.**
  - $370,096 is the log-midpoint between the twin and the blend's $796,667. That blend value is driven by SVR ($1,058,023) and ElasticNet ($869,638) extrapolating past the training range on 11 continuous features.
  - Dropping SVR from the anchor would move the midpoint to $344,755; anchoring it on XGB would move it to $307,379. The hedge reflects how far the models extrapolate, not anything about the house.
- **Under best-of-two scoring, slot A already covers the twin regime, so slot B only matters if `2550` sold at a market price.** Full-test RMSLE penalty for the pair (twin, B), n = 1,459:

  | Slot B | Worst case, truth in [twin, blend] | Worst case, truth in [twin, SVR $1.06M] | Expected, P(twin) = 0.5 / 0.85 / 0.95 |
  |---|---|---|---|
  | **Midpoint $370,096 (current)** | **+18.7e-4** | +35.1e-4 | 4.46 / 1.41 / 0.54 e-4 |
  | XGB `drop2` prediction $549,537 | +10.6e-4 | **+13.6e-4** | **0.81 / 0.32 / 0.18 e-4** |
  | Minimax pair, (twin + 2·blend)/3 = $477,862 | **+8.1e-4** | +20.1e-4 | 1.53 / 0.54 / 0.25 e-4 |
  | Blend $796,667 | +18.7e-4 | +18.7e-4 | 1.96 / 0.66 / 0.29 e-4 |

  The "market" regime in the expected-penalty column is my assumption: log-uniform $450k–$800k ± 0.15. The minimax row does not depend on any prior.
- **The midpoint wins only if the true price is about $250k–$370k.** That outcome matches neither twin and nobody has proposed it.
- **If only half the test set is scored,** these penalties roughly double.

**R2. Selection bias in `cv_clean = 0.10501` is small, about +1–2e-4.**
- **Linear models:** ElasticNetCV/LassoCV choose α inside each training fold, so they carry zero tuning bias.
- **Fresh seeds 200–204 (no decision ever used them):** the blend scores **0.10508 ± 0.00033** vs 0.10501, so split-level optimism is **+0.6e-4**. Per model it ranges from −0.2e-4 (XGB) to +1.0e-4 (SVR).
- **Nested re-tuning on seed 100:** the blend scores 0.10597 nested vs 0.10588 saved, so data-level tuning optimism is **+0.9e-4**.
  - SVR alone: +5.8e-4. The grid is unstable: C = 10 in 2 of 10 folds and γ = 1e-4 in 1.
  - XGB alone: −2.4e-4, i.e. noise.
- **Honest estimate:** about **0.1051–0.1052**, well inside the 0.00047 spread across repeats.
- **There is also an opposite bias.** Each test prediction is a **50-model bag** (5 seeds × 10 folds). The OOF score of the 5-repeat bag is **0.10456**, which is 4.5e-4 better than the per-repeat average that gets reported.

**R3. Linear/SVR extrapolation elsewhere in test: low risk, no action.** (`a4_test_edge_cases.log`)
- Apart from `2550`, 26 test rows exceed the training range on at least one continuous feature. Each exceeds it by at most 2.55 SD (`AvgRoomSF`, `FullBath = 4`, `Fireplaces = 4`, `GarageCars = 5`), and their predictions are ordinary.
- **The largest non-2550 disagreements** (enet / SVR / XGB):

  | Id | House | Predictions | Blend |
  |---|---|---|---|
  | `2574` | Crawfor, Qual 8, 2,726 SF, 279 SF basement | $379k / $393k / $280k | $347k |
  | `2600` | Mitchel, Qual 3, 4-car garage, pool with NA PoolQC | $187k / $190k / $138k | $170k |
  | `2823` | Edwards, 3,672 SF, Normal sale | $346k / $366k / $296k | $335k |
  | `2189` | Edwards, 3,820 SF, no basement | $319k / $294k / $265k | $292k |

- **These disagreements are not a warning sign of extrapolation.** On training OOF rows where `enet − xgb > 0.15` (n = 12), ElasticNet is unbiased (+0.02) and **XGB is biased low (−0.155)**. The blend's RMSE there is 0.210 vs 0.254 for XGB.
- **The high end is not over-predicted.** On the 28 clean training rows above $400k, every model under-predicts on average: enet −0.12, SVR −0.08, XGB −0.09.
- **Worst plausible miss:** a 0.2–0.4 log error on any one of these rows costs ≤ 1e-4 RMSLE. That is not worth a hand fix.

**R4. SVR and XGB hyperparameters sit on their search-space edges.**
- SVR: C = 30 (the top value) in 8 of 10 nested folds, and ε = 0.015 (the top value) in 10 of 10.
- XGB: `colsample_bytree` landed between 0.251 and 0.296 in every fold, against a lower bound of 0.25.
- The learning-rate × tree-count landscape is flat: learning rate ranged 0.010–0.023 and trees 800–3,200 across folds.
- Widening these bounds might buy ≤ 1e-4 in the blend, at the cost of another selection pass on the same 1,458 rows. Not worth doing pre-submission.

## 4. Verified Checks

| # | Check | Result | Recomputed evidence |
|---|---|---|---|
| 1a | Preprocessing fit inside folds, no test leakage | **PASS** | Scaler and one-hot encoder live in a per-fold `Pipeline` (`features.py:409-428`; `run_experiments.py:59-68, 532-540, 572-590, 646-654`). Only label-free train statistics are used, from train only (`features.py:153-172`). `SalePrice` is never read by `features.py`. Tree categories come from train only, and test has no unseen levels. Reproduction is bit-exact (max \|Δ\| = 0). |
| 1b | `drop2` applied to training folds only | **PASS** | Applied in `cv.py:101-109, 217-218`, and likewise in Optuna (`run_experiments.py:489-494`), the SVR grid (`:618`) and NNLS (`build_ensemble.py:74`). `1299`/`524` are in a validation fold for every seed: s100 folds 2/8 … s104 folds 1/0. All 1,460 rows are scored; the clean-row assert expects 1,458. |
| 1c | Tuning vs. reporting seeds; selection bias | **PASS (small bias)** | Tuning used seed 42, which shares no partition with seeds 100–104 (max fold overlap 26/146 rows). Feature and blend choices were made on 100–104, the reporting seeds. Fresh-seed optimism +0.6e-4; nested optimism +0.9e-4 (§3 R2). |
| 2a | `YearRemodAdd` 1950 floor | **PASS** | `RemodFloor` = 166 train / 173 test. Floor rows have effective remodel year = `YearBuilt` and `IsRemodeled = 0`. `IsRemodeled` counts are 530 (train) vs 696 under the raw rule. |
| 2b | Non-monotone ordinals → one-hot | **PASS** | All 9 are one-hot in the linear branch with their `_ord` columns absent; the 11 monotone ones are numeric. Note: `ExterScore`/`BsmtScore`/`GarageScore` reuse the non-monotone codes (plan-sanctioned). `FireplaceQu` (None 11.81 > Po 11.79) and `Functional` are slightly non-monotone at the low end; immaterial. |
| 2c | `BsmtGLQ_SF` | **PASS** | Equals the manual Type1 + Type2 GLQ area; 14 train / 20 test rows have GLQ in Type2. corr(log1p, log y) = 0.454. Logged in the linear branch, present in trees. |
| 2d | Yeo-Johnson + RobustScaler replaced | **PASS** | No PowerTransformer/RobustScaler/Box-Cox anywhere. 21 whitelist columns are `log1p`'d (`LotFrontage` is dropped). `StandardScaler` covers 60 continuous columns; 12 binaries pass through and stay {0, 1} in test. |
| 2e | `GarageYrBlt` | **PASS** | `2593`: 2207 → 2007. 81 train / 78 test NAs filled with `YearBuilt`. Dropped from the linear branch, kept for trees (all values within 1800–2010). `GarageAgeGap` absent. |
| 2f | `LotFrontage` drop + `core_mode` split | **PASS** | The `LotFrontage` columns are absent in both branches. Linear = `full`; trees = `totals_only` (no ratios/scores). npz metadata matches `selected_features.json`. Replicates on fresh seeds: `totals_only` beats `full` by −11.6e-4; LF drop for Lasso −0.57e-4 (5/5). |
| 3a | npz shapes and log scale | **PASS** | 11 archives, all (5, 1460) and (5, 1459), seeds 100–104, means consistent, finite. All values lie in [10.49, 13.94], i.e. log1p scale. |
| 3b | `cv_clean`/`cv_full` recomputed against the log | **PASS** | All 11 runs match per repeat to < 1.5e-6. Blend: **0.105014 / 0.118835**, err1299 +1.670, err524 +1.323, `2550` = $796,667. |
| 3c | Blend = equal log-space mean | **PASS** | max \|Δ\| = 0.0 for both OOF and test, per repeat. Log-space differs from price-space by up to 0.037 on test, and price-space is 0.6e-4 worse. |
| 3d | Submissions | **PASS** | Both CSVs: `[Id, SalePrice]`, 1,459 rows, Id order = `sample_submission.csv`, no NaN/inf/≤ 0. Max \|log Δ\| vs. blend on the 1,458 non-2550 rows = **0.0**. The two files **differ only at Id 2550** ($171,930.22 vs $370,096.46). CSV round-trip is exact. |
| 4 | Test distributions and traps | **PASS** | Log mean/std: test blend **12.014/0.396** vs train 12.024/0.399 (OOF 0.380 → expected shrinkage). p1 $65k / p99 $448k vs train $62k / $443k. Top non-2550 prediction is $579k (`1975`, NridgHt, Qual 10), against a train max of $755k. Bottom is $43k (`1823`, C(all) IDOTRR), against a train min of $35k. All 24 trap and out-of-range rows were inspected, and the NA rules applied as specified (`a2` log). Their 3-model log spread is ≤ 0.12 except `2421` (0.13), `2217` (0.15), `2189` (0.19), `2504` (0.20) and `2600` (0.32), all with sane blends of $66k–$292k. |
| 5a | Residual correlations and pruning | **PASS** | Recomputed matrix matches the decision record. xgb/lgbm r = 0.9739 (per-repeat 0.966); enet/lasso r = 1.000. Adding lgbm at equal weight costs +5.0e-4 (0/5). Splitting the GBDT slot with lgbm at weight 0.05–0.20 costs +0.3 to +2.6e-4 (≤ 1/5 wins). On fresh seeds: +6.7e-4 (0/5). Pruning is correct. |
| 5b | Equal weights vs NNLS | **PASS** | Nested NNLS 0.10525 (+2.4e-4, 0/5), weights (0.29, 0.35, 0.36). The in-sample best simplex point is only 0.12e-4 better and does not transfer to fresh seeds (−0.1e-4, 3/5). Median-of-3 is +2.6e-4. Price-space averaging is +0.6e-4 (0/5). |
| 5c | XGB seed-averaging | **No-op** | Test predictions are already 50-model bags. The standard error of the 5-repeat mean is about 0.0011 log, so extra seeds cannot move the score measurably. |
| 6 | `Id 2550` arithmetic | **PASS**, policy flagged | z_twin = 12.054850 → **$171,930**; z_mid = 12.821522 → **$370,096**. Fold-safe twin CV error ±0.144. Penalties +0.00738 / +0.00187 reproduce. Flaw: the midpoint is single-submission logic (§3 R1). |

## 5. Pre-Submission Upside vs Risk (ranked)

| Rank | Action | Expected private-LB gain | Overfit / other risk | Do it? |
|---|---|---|---|---|
| 1 | **Replace slot B's `2550` value with a market estimate** ($549,537 = the `xgb_tuned` `drop2` prediction; $477,862 minimax is equivalent) | Worst case −8 to −21e-4; expected −0.4 to −3.6e-4 (best-of-two scoring) | None: a pre-registered single-row choice with no LB feedback. Loses only if 2550's price is about $250k–$370k. | **Yes, if best-of-two applies** |
| 2 | CatBoost (one-hot cap 10, CTR complexity 1) as a sbatch job on a Speed compute node, 5 × 10 folds | 0 to ~3e-4 in the blend, only if r < ~0.95 with XGB and its own `cv_clean` is ≤ ~0.110. LightGBM (r = 0.966) hurt at every weight. | Another selection pass on seeds 100–104; about 70 min of one node (≈ 85 s/fit locally) | Optional; not before submitting |
| 3 | Widen SVR C/ε and XGB `colsample` bounds | ≤ 1e-4 | More selection on the same 1,458 rows | No |
| 4 | Hand-fix test anomalies (`2574`, `2600`, `2189`, `2823`) | ≈ 0 (≤ 1e-4 even for a 0.4 log miss) | Ad-hoc overrides without evidence | No |
| 5 | XGB seed-averaging | ≈ 0 (already 50-model bags) | — | No |

## 6. Final Submission Recommendation

1. **Slot A:** submit **`submissions/final_blend_twin.csv`** unchanged.
2. **Slot B:**
   - **If the better of your two selected submissions is scored (standard Kaggle final selection):** submit a market-value variant instead of the midpoint. Take `final_blend_drop2` test means for all rows, set Id 2550 to `expm1(xgb_tuned.test_mean[2550])` = **$549,537**, and write it with `write_and_verify_submission()` as e.g. `submissions/final_blend_market.csv`. This audit did not create that file. This is the single pre-submission tweak worth making.
   - **If only one score will ever count** (no best-of-two), submit **`submissions/final_blend_midpoint.csv`** as is. It remains the right single-submission hedge.
3. **No other changes.** Don't add LightGBM, don't change the weights, don't re-tune, and don't hand-override any other row.
