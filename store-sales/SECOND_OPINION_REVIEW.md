# Second-Opinion Review: Store Sales Plan & Phase 3A Checkpoint

**Reviewer stance:** skeptical, evidence-first. Every claim below was checked against `reports/preds/*.npz`, `data/raw/*.csv`, or a new probe run on 2026-11-28. Nothing was written to `reports/` or `experiment_log.csv`.
**Scope:** prompt sections 1–6 (`Prompt/second_opinion_evaluation_prompt.md`).

---

## 0. New evidence produced for this review

### 0.1 LightGBM probe (`lgb_v0` params, `n_est=1188`, conf_01..04, single seeds)

| Variant | Training origins | 4-fold mean | conf_01 | conf_02 | conf_03 | conf_04 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| A (current), seed 101 | `t0-16, t0-23, …` (2 weekdays before `t0`) | 0.38704 | 0.37981 | 0.39450 | 0.38380 | 0.39004 |
| A (current), seed 202 | same | 0.38823 | 0.38114 | 0.39682 | 0.38370 | 0.39127 |
| B weekday-aligned, seed 101 | `t0-21, t0-28, …` (same weekday as `t0`) | 0.38958 | 0.38305 | 0.39719 | 0.38203 | 0.39603 |
| B weekday-aligned, seed 202 | same | 0.38959 | 0.38088 | 0.39825 | 0.38342 | 0.39579 |
| C `stride=3`, seed 101 | `t0-16, t0-19, …` (all weekdays, 2.3× rows) | 0.38752 | 0.38003 | 0.39600 | 0.38282 | 0.39123 |
| *`lgb_v0` (3-seed avg, logged)* | *A* | *0.38623* | *0.37885* | *0.39424* | *0.38278* | *0.38907* |

What the probe shows:
- **I tested my own hypothesis and it was wrong.** With `stride=7` anchored at `t0-16`, every training origin falls two weekdays before the evaluation origin. For the test set, the training origins are all Sundays and the evaluation origin is a Tuesday. Aligning the weekdays made results **worse by +0.0019 and won only 1 of 4 folds**. Most of the loss is on conf_04 (+0.0053), because alignment drops the 5 most recent days of targets. **Recent targets matter more than weekday alignment.**
- **Denser origins give nothing.** `stride=3` matches current A (−0.0001 vs A's two-seed mean) and costs 2× the time. Remove "stride=1..3" from the plan.
- **Seed noise is larger than your promotion gate.** The same config with seed 101 vs seed 202 differs by **0.0012** on the 4-fold mean, and by up to **0.0023** on a single fold (conf_02). See §2, R1.
- **Averaging seeds is itself a gain.** `lgb_v0` with 3 seeds scores 0.38623, against 0.38764 for the average single seed, about −0.0014. Run final models with 5+ seeds, and never compare a 1-seed run against a 3-seed run.

### 0.2 OOF decomposition (`xgb_v0`, conf clean, 113,190 rows)

| Diagnostic | Value |
| :--- | :--- |
| Share of MSE from each series' mean error over the 16-day window (level/trend error) | **16.9%**; the other **83%** is day-to-day error within a series |
| Squared-error share of the 24 integer ("count") families | **89.4%** (RMSE 0.427; the 9 weight-measured families have RMSE 0.240) |
| Poisson noise floor on count-family rows, using the *oracle* 16-day rate | RMSE **0.282**, which is **44% of XGB's MSE** on those rows. Real data is overdispersed, so the true floor is higher. |
| Series averaging ~1–20 units/day (window-mean `log1p` in (0.5, 3]) | 32% of rows, **66% of squared error**, RMSE 0.50–0.60 |
| Rows where the true value is zero | 15.2% of rows, 20.3% of squared error, mean prediction 0.246 in log space |
| Series that are zero for the whole window (structural zeros) | 7.9% of rows, **0.28%** of squared error, mean prediction 0.032 (already solved) |
| Std of prediction difference vs `xgb_v0` | `lgb` 0.041, `catboost` 0.075, `ridge` 0.136 |
| Best two-model blend (in-sample weight) | xgb + 0.15·ridge = 0.38446 (−0.00055) |
| Four-model blend with nested leave-one-fold-out simplex weights | **0.38487 (−0.00014)**, weights about 0.7 xgb, the rest spread |

---

## 1. Overall verdict: **ADJUST PLAN**

The core work is solid. It is causal, the leakage check passed, the 16-day folds are honest, and the archives make blending cheap. I found no leakage in `features.py`.

The plan's compute budget points the wrong way:
- **Wasted effort:** HPO, stride densification, holiday×family features, CatBoost rescue, and a neural branch aimed at residual correlation below 0.90.
- **Under-funded:** most of the error sits in **low-count noise** and in **one test-specific regime shift** (SCHOOL AND OFFICE SUPPLIES 2017). The promotion gate cannot reliably tell 0.0003 changes apart.

**Realism check**
- **Fold spread dwarfs any tuning gain.** Folds range 0.377–0.393. The 0.016 spread comes from which 16-day window you happen to evaluate, and is about 3–5× larger than the total gain Phase 3B can deliver.
- **The ceiling is low.** Roughly 83% of MSE is within-series daily variation, and a large part of that is count noise you cannot remove (§0.2).
- **Realistic target after 3B + 4, with no leakage:** conf mean **0.378–0.382**, i.e. −0.003 to −0.007 from 0.3850. A claimed gain above 0.01 on conf should be treated as a bug until proven otherwise.
- **Don't calibrate against the LB.** It is one 16-day window. This one has a school-supplies regime shift and month-end at h15–16, so a good model could still score anywhere in roughly 0.38–0.40. I could not verify current leaderboard levels. Before relying on the Sub A/B logic, check whether the public LB is computed on 100% of test. If it is, the "2 final picks" decision is moot.

---

## 2. Validation, leakage and experiment-design blind spots

**R1 — The promotion gate sits below the noise floor. (Highest risk.)**
- **Measured noise:** single-seed per-fold σ ≈ 0.0010. That gives σ ≈ 0.0003 for a 3-seed, 4-fold mean, and σ ≈ 0.0004 for the difference between two such runs.
- **What the gate catches:** your 3-seed threshold of 0.0003 is about 0.7σ. Even with the 3/4-wins rule, roughly 1 in 6–8 changes that do nothing will be promoted.
- **Consequence:** over 20+ ablations, several false keeps pile up, and the same conf folds "confirm" all of them.
- **Fixes:**
  - Run a null now: `xgb_v0` again with a second seed bank, logged as `xgb_v0_null`.
  - Set the gate to `max(0.0008, 2·σ_null)` on paired per-fold deltas.
  - Screen ablations with 5 seeds, or with `subsample=colsample=1.0`, which removes most of the seed variance.
  - Accept *stacks* of related changes rather than one 0.0003 change at a time.

**R2 — 4 folds × 16 days = 64 dates, so per-horizon statistics are 4 dates each.**
- The probe shows per-horizon errors barely change across model variants and seeds (conf_02 h16 is 0.477–0.484 in all five runs). They are properties of the *date*, not of the horizon.
- **Fix — a dense-origin diagnostic:** fit one model at cutoff `T`, then predict from every daily origin `T..T+30` using real history up to each origin. Every date then appears at many horizons, so you can regress error on `h` plus date fixed effects. It is causal and costs 1 fit plus about 30 frame builds.

**R3 — conf_01 counts for 25% of every decision but is structurally unlike test.**
- It has half the training data of test (1.58M vs ~3.1M rows), with the earthquake inside its last 4 months of history.
- Store 52 gives 528 free zeros, Stores 18/25 are masked, BOOKS doesn't exist yet, and the 2016 school season was small.
- Anything touching training window, earthquake, recency, zero handling or school supplies will move conf_01 for reasons that don't apply to test.
- An absolute `train_start` makes window ablations incomparable across folds: `2016-01-01` leaves conf_01 with about 7 months and test with about 19.
- **Fix:** define windows *relative to `t0`* (last N days) and report a "2017-only" mean (conf_02..04) next to the gate.

**R4 — No fold can validate the largest test-specific shift: SCHOOL AND OFFICE SUPPLIES in 2017.**
- **2017 is a different season.** Sierra/Amazon sales for Aug 1–15 were **49,766 in 2017 vs 3,779 in 2016 (13×)**. The season started about 4 weeks earlier than 2016.
- **The shift coincides with promotions.** The onset matches a promotion campaign: `onpromotion` went from 0 to about 150/day starting 2017-07-27. The campaign continues through test at about 150/day, with 734 on 08-16.
- **Last year's shape points the other way.** 2016 kept rising until about Sep 10, then crashed, and `lag_364`, the YoY lifts and `doy` all encode that 2016 shape.
- **Error history:** conf_04 bias was **−0.164** (onset under-predicted; RMSLE 0.72). conf_01 bias was +0.086.
- **What the model does now:** `xgb_v0` predicts roughly 1.8k–3.9k/day for test, about level with the latest 2.5k–3.7k/day. That is a reasonable hedge.
- **Stakes:** this one family is 1/33 of rows. **Each +0.1 of its RMSLE (from 0.62) adds about +0.005 to the overall score**, which equals the whole realistic Phase 3B gain.
- **Treat it as a judgment call, not a CV question.** Freeze an explicit policy for this family and use Submission B to hedge it (§6).

**R5 — The other items you asked about are fine as they are.**
- `clean_mask` / `active_clean`: Store 52's zeros shift every model equally and don't bias comparisons.
- Inner `t0-16` `n_estimators` calibration: the loss is flat near the optimum at lr 0.05, so this is low risk.
- `train_start=2015-07-01`: fine.
- Weekday alignment and `stride=7`: tested in §0.1, fine.

---

## 3. Root causes of the three Phase 3A "bottlenecks"

**3a. lgb–xgb residual correlation 0.9943, and an equal blend worse than xgb**
- **Not a bug.** A residual is irreducible noise, which every model shares, plus model-specific error. With 89% of MSE in count families and at least 44% of that being sampling noise, *any* reasonable model will correlate above 0.9 with XGB.
- **Residual correlation is the wrong diversity metric.** Use the std of prediction differences, and leave-one-fold-out blend gain.
- **Why the equal blend lost:** it gave 50% weight to ridge and catboost, which are 0.016 and 0.005 worse. Proper nested weights recover only −0.00014.
- **What this means:** blending the current members is worth ≤0.0005. Diversity has to come from **different information or a different target/loss**, not a different GBDT library on the same table.
- **Why "corr < 0.90 at < 0.395" is unrealistic:** XGB's MSE is 0.148. Reaching corr < 0.90 would need shared noise variance ≤ 0.137 *and* large independent model errors. Use **"pred-diff std ≥ 0.10 and leave-one-fold-out blend gain ≥ 2σ_null"** as the Branch E target instead.

**3b. The h15/h16 spike, and h01 > h06**
- **The spike is mostly two month-end dates.**
  - conf_02 h16 (2017-03-31, a Friday at quarter-end) = **0.481**.
  - conf_01 h15 (2016-08-30) has bias **+0.125**: the model over-predicted, and that day's mean `log1p` was the lowest of the fortnight.
  - conf_03 and conf_04 show only a mild rise at h15/16 (0.396–0.408).
  - Two of four conf folds deliberately put day 30/31 at h15/16, so horizon decay and month-end modelling are confounded.
- **h01 vs h06 is date noise.** Per-date RMSE ranges 0.35–0.48, and weekday-aligned training did not fix h01 (§0.1).
- **What matters for test:** test h15/16 is Aug 30–31, so month-end handling is relevant. Attack it with causal per-family day-of-month lift features (§4 #6), judged on the dense-origin diagnostic, not on 8 data points.

**3c. The top-error families and the 0.72% zero rate**
- **LINGERIE, GROCERY II, CELEBRATION and HARDWARE are low-count noise.** Their RMSLE is steady across folds (LINGERIE 0.607–0.647) with small bias, so the error is mostly irreducible. Building family-specific features for them is low ROI.
- **The lever for low-count series is pooling.** Estimate weekday profiles and levels from longer windows and from store/family aggregates, so they are less noisy than 4 single same-weekday counts.
- **SCHOOL AND OFFICE SUPPLIES is the exception.** Its biases are large and flip sign (+0.086, −0.141, +0.125, −0.164), which is a seasonal-timing error (R4).
- **The 0.72% zero rate is expected, not an opportunity.** Under squared error in log space, the optimal prediction for an intermittent series is E[log1p y] > 0, never exactly 0. Structural zeros are already near-perfect (0.28% of squared error). The 20% of error on zero-truth rows comes from *random* zeros in active series, and thresholding cannot fix that.

---

## 4. Highest-ROI Phase 3B experiments (ranked)

**Step 0 (prerequisite):** run the null and re-set the gate (R1). Do not log any ablation decision before it.

| # | Experiment | Why | Expected Δ conf |
| :---: | :--- | :--- | :---: |
| 1 | **Residual target:** `z − b`, with `b` = (a) `mean_28d`, or (b) shrunk weekday level `0.5·same_dow_wmean_4w + 0.5·(mean_91d + dow_profile_13w)`, with fallback to 0 when missing. Add `b` back at predict time. | Trees spend most of their splits rebuilding series level. Residual targets are standard for direct multi-horizon retail models, and give a genuinely different ensemble member. | −0.001 to −0.003 |
| 2 | **Pooled weekday profile and level for low-count series:** 13- and 26-week series weekday profile (`mean_by_dow − mean`), the same at store, family and store-type×family level, store/family total trends, and series share of store. | Attacks the 66% of squared error in 1–20 units/day series, where 4 single-day same-weekday lags are mostly noise. | −0.001 to −0.003 |
| 3 | **Causal promo response:** per-series and per-family uplift (`mean z | promo>0` minus `mean z | promo=0` over the last 365 days ≤ t0). Within-window `promo_{d−1}`, `promo_{d+1}`, promo run length, series share of the store's promo on day d. | Test promo intensity is +17.6%, and the current features don't tell the model *how much* each series responds. | −0.0005 to −0.002 |
| 4 | **Recency weighting:** exponential weight by target age, half-life 180 / 365 / 730 days, using windows relative to `t0`. | The probe shows the most recent 5 days of targets are worth about 0.002. Recency is under-weighted. | 0 to −0.002 |
| 5 | **Remove absolute-time proxies:** drop `oil_*`, then `doy`/`month`/Fourier k≥2. | With 2 Augusts in training, these let trees memorize the 2015/2016 shapes, including the school-season timing that 2017 broke. Oil carries no 16-day signal. Lowers test risk even if CV doesn't move. | ±0.001 |
| 6 | **Month-end / payday × family lift**, computed causally (family and store×family mean z on dom∈{30,31,1,2,15,16} minus that month's mean, over the last 12 months). | Test h15/16 = Aug 30–31, and it fixes the conf_01/conf_02 month-end misses. | 0 to −0.001 |
| 7 | **Horizon-bucketed GBDTs** (h 1–7 / 8–14 / 15–16) as a separate member. | Small gain at best, but cheap diversity from the same feature table. | 0 to −0.001 (blend) |
| 8 | **Finishing pass on the final feature set:** lr 0.02–0.03 with proportionally more trees, 5 seeds, and a *small* HPO (num_leaves, min_child, feature_fraction, lambda). | Reliable but small. Do it last, since HPO on 3 single-seed tune folds just chases noise. | −0.0005 to −0.001 |

**Your specific questions:**
- **Target formulation:** residualize (#1). Keep raw-target `xgb_v0` as a separate member.
- **Model granularity:** stay global. Per-family models with 33 fits are only worth trying as a diversity member. For horizon buckets, see #7. For stride, the probe already settled it: no.
- **Exact lags 16/21/28/35 and `lag_728`:** skip both. The lags duplicate the same-weekday features, and 2015 belongs to a different regime and school-season shape.
- **Earthquake:** at most one cheap run (target weight 0 for 2016-04-16..05-15). Only conf_01 is materially affected; for test it is 15 months old. Don't let a conf_01-only gain carry it.
- **CatBoost:** don't rescue it. It is 0.005 behind and its pred-diff std is only 0.075. Keep it only if its nested leave-one-fold-out weight exceeds 0.1. The series-level target encoding native categoricals would supply is already in the features (`mean_28d` etc.).

---

## 5. Breaking tree correlation (Branch E)

1. **Cheapest real diversity (hours):**
   - A residual-target GBDT (§4 #1).
   - A **Tweedie (power ~1.2–1.5) LightGBM on raw sales**, with a leave-one-fold-out log-space calibration by volume bucket. Tweedie's `log1p(E[y]) ≠ E[log1p y]` gap on low counts is exactly what makes its errors different. Expect it to be worse on its own (0.39–0.40) but to get nonzero blend weight.
2. **The best neural bet (1–2 days of A100 time, not a 30-minute time-box):**
   - **Inputs:** the last 112 days of `log1p` sales (minus `mean_28d`), the 16-day future promo and calendar, and entity embeddings for store, family and cluster.
   - **Network:** a direct multi-output network, a small dilated 1D-CNN (WaveNet-lite) encoder plus an MLP head.
   - **Output:** 16 residual values.
   - **Training:** sample origins on the fly from every day (augmentation is free for an NN), average 5 seeds.
   - This is the design family that did well in the original Favorita competition (same retailer, same test dates).
   - **Skip:** DLinear (too weak), PatchTST/Transformers (overkill for 1,782 short series), and N-HiTS (handles exogenous inputs poorly).
   - **Realistic result:** 0.39–0.40 alone, pred-diff std vs XGB of 0.10–0.15, leave-one-fold-out blend gain −0.002 to −0.004.
   - **Fallback** if the sequence model stalls: an **entity-embedding MLP on the existing origin table** with the residual target.
3. **Skip:** LightGBM DART (slow, little gain). `linear_tree` mostly duplicates what residualizing achieves.

---

## 6. What to drop, Phase 4 advice, Submission A vs B

**Drop or avoid**
- **Stride 1–3 densification and weekday-aligned origins:** tested, no gain.
- **Holiday×family interactions:** the test window has *one* local holiday (Ambato, 2 stores × 1 day = 66 of 28,512 rows). CV gains here cannot reach test.
- **`lag_728` and exact lags 16/21/28/35:** both skipped per §4.
- **CatBoost native-categorical work:** not worth rescuing (§4).
- **Large Optuna sweeps:** HPO on 3 single-seed tune folds just chases noise; keep only the small finishing pass (§4 #8).
- **Branch E target "corr < 0.90":** use the pred-diff / blend-gain target from §3a instead.
- **Integer rounding:** strictly harmful in log space. For example, 1.4 → 1 moves log1p from 0.875 to 0.693, and the log-space optimum is not an integer.
- **Zero-thresholding:** structural zeros are already 0.28% of squared error. At most, hard-zero series that were zero for 56+ days with no promo in the window and an open store; expect a gain of about 0.
- **Global bias or scale correction:** fold biases have opposite signs (conf_04 over-predicts at h11–14, conf_02 under-predicts). Test it with leave-one-fold-out, but expect to skip it.

**Phase 4 ensembling**
- Use nested leave-one-fold-out simplex weights (as planned) with **≤ 3–4 members**, picked for different target, loss or information rather than different library.
- Admit a member only if its leave-one-fold-out gain is ≥ 2σ_null.
- **Seed-average every member (5+ seeds).** That alone was worth about 0.0014 for LightGBM.

**Submission A vs B**
- **A:** the best stack under the nested leave-one-fold-out gate. Default school-supplies handling: whatever the gated model does, which currently holds the recent level.
- **B:** a *targeted hedge on the largest unvalidated risk*, not a weaker linear blend. Same stack as A, with **only the SCHOOL AND OFFICE SUPPLIES trajectory changed**. Choose the alternative by explicit reasoning about the 2017 campaign: promotions continue at ~150/day through Aug 31, while the 2016 shape points to a peak followed by a crash.
  - Optional second axis for B: the recency-weighted model variant (#4) instead of the full-window one.
- Decide A and B before Phase 5. Then open the audit tier once, for both.

---

*Evidence scripts (session scratchpad, not part of the pipeline): `oof_diag.py`, `probe_origin_dow.py`, `noise_floor.py`, `school_check.py`, `data_checks.py`.*
