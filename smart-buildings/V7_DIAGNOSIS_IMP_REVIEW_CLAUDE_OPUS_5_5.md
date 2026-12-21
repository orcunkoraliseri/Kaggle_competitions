# V7 Diagnosis & Pre-Design IMP Review — Claude Opus 5.5

- **Reviewer:** Claude Opus 5.5, repo-aware CLI agent, read-only audit.
- **Date:** 2026-12-20, written at the 18:00 UTC decision point. Hard stop is 2026-12-22 23:59 UTC.
- **Inputs read:**
  - `reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`
  - Small peeks at the three `reports/v7_diag/*.json` files
  - `src/sb_ctrl_v6/{observer_v6.py, lead_tuner_v6.py, plant_solver_v6.py}`
  - `reports/v6_preregistration.md` (gate table and line 8)
  - `reports/holdout/v6_stage6b/summary.md`
  - `src/sb_ctrl/policies/switched_mpc.py:237-320`
- **Outside the whitelist (disclosed):** I also grepped three things.
  - The counter definitions in `scripts/v7/diagnose_v6_cold_morning_dev.py`. This is a DEV script.
  - The weather-window *names* in `scripts/v6/build_fresh_v6_holdout.py`. This is the recipe only, with no trajectories and no results.
  - The pump pressure range in the training `config.gin` files.
- **What I did not do:** I opened no holdout trajectories, ran no simulator rollouts, and launched no jobs.
- **Only compute run:** a 6-state linear eigenvalue check, given in Appendix A.

---

## 0. Plain-Language Summary

- The diagnosis is mostly right. The three problems are real, and the proposed fixes point the right way.
- The main stability fix is weaker than claimed. A floor on the learned room "speed" does not by itself stop the oscillation.
- The math also shows a second way to oscillate, which the report missed: the model thinks the room reacts *faster* than it really does.
- The biggest single lever is slowing the observer's cold-weather correction rate from 0.85 to 0.50.
- The evidence behind the fixes is thin:
  - only 3 or 4 cold cases;
  - shortened runs;
  - one machine;
  - the test code was never saved to disk.
- **Verdict:** fix the plan first (about 4–5 hours of edits), then run V7 under hard stop rules.

---

## 1. Verdict: `REVISE_V7_DESIGN_FIRST`, then GO under the stop-loss in §5

**Why not `GO` as drafted**

1. **P1's safety claim is false as stated.** The draft says lowering γ to 0.50 is "mathematically guaranteeing stability even at 0.65·gain0". That only holds if the room's true gain is at most 0.995·gain0. That is below the pure-air reference of 3890/3618 = 1.075, and below the 1.244 that `V6a` itself learned on `room_4`. Details in §2.1.
2. **The report's own linear model has a lower stability boundary it never mentions.** With γ = 0.85 the loop is stable only for K = g_true/ĝ in **[0.705, 1.341]**, a band just 1.9× wide. The proposed gain box [0.65, 2.20]·gain0 is 3.4× wide, so no setting of the bounds alone can make it safe.
3. **P1 as specified was never tested.** A1 tested only the floor and ceiling change plus the freeze on mode changes. The normalized step size, the ±4% clip and the outlier freeze are new and have no DEV evidence.
4. **A2 and A3 cannot be audited or reproduced.** The ablations ran as in-memory subclasses, and no code for them exists on disk (`grep -ril latch scripts/` finds no V7 ablation code).
5. **The "26 → 0" result is on days 0–5 only.** The `b2_fairbanks_m15k` A3 run used 1,440 steps, so its known day-15 Monday failure (5.22 K at the 6-hour lead cap) was never simulated.
   - The claim of the "first controller in our project to hit 0 >5K" compares a 5-day run with 30-day runs.
6. **V7 breaks an earlier written promise.** `reports/v6_preregistration.md:8` commits to "Zero Waivers, Zero Post-Holdout Edits, **Zero V7**".
   - The owner can amend this.
   - The amendment must still be written down with a timestamp, or V7 will read as a forking path after a failed test.

**Why not `ABORT`**

- The upside is large and well supported: V6b beat V3 on 57 of 57 unseen scenarios by 5–6%.
- The failure mode is narrow and its mechanism is understood.
- A V7 cycle is about one day of wall time.
- Whether V7 passes or fails, the work becomes publishable pre-registered evidence for the paper.

**Rough chance V7 passes Stage 7B:** about 40%. This is my judgment, not a measurement. The tail gates need 57 of 57 scenarios with no regression against V3, and V4, V5 and V6 each failed one.

### Mandatory edits before writing `src/sb_ctrl_v7/` (about 4–5 hours)

| # | Edit | Why | Cost |
|---|---|---|---|
| **M1** | Save the A1–A4 subclasses to disk as a DEV script. Re-run A3 on the 3 cold cases and require it to reproduce `v7_dev_ablations.json` exactly. The V7 port must then match the same numbers. | Today the evidence cannot be reproduced, and a porting mistake would go unnoticed. | 45 min |
| **M2** | Rewrite P1 around the two-sided stability band (spec in §3.1):<br>• γ_cold = 0.50<br>• gain box with floor plan [0.70, 1.60]·g0<br>• step size normalized in temperature units (ε_T = 1 K)<br>• ±3% clip per step<br>• freeze adaptation when \|err\| > 1.5 K and on mode changes<br>• enforce the same bounds in the regime-switch path (`observer_v6.py:416-421`) | Bounds alone cannot make the loop stable. γ is the lever that actually widens the stable band. | 1 h |
| **M3** | Make the P2 latch hold the **building-level** entry condition (`lead_tuner_v6.py:298-299`), not only the per-AHU one. Apply it in the cold/mild regime only. | With a per-AHU-only latch, the whole building still drops out of preheat once every AHU's lead falls below `wait`. | 30 min |
| **M4** | In P3, replace the hard `t_out < 268.15 K` gate with a continuous `cold_sev`. Apply the physics floor whenever the effective gap exceeds 8 K. | The time to rewarm the slab depends on the slab deficit, not on outdoor temperature. A cold snap at −3 °C after a mild week is currently unprotected. | 20 min |
| **M5** | Run every cold DEV scenario at the full 8,640 steps in Stage 7A. | The A3 runs were cut to 5–9 days. | in 7A |
| **M6** | Add replica-robustness and margin gates to Stage 7A (D2′ and D7 in §4.3). | V6 R3 passed D2 on GCE with 0 >5K, while the same code on macOS gave 9 >5K and 8.60 K. That pass was luck. | in 7A |
| **M7** | Pre-register three things:<br>• a tail-first rule for picking the winner<br>• a rule-based recipe for `fresh_v7-24`<br>• the deviation from the V6 pre-registration | Protects the paper's credibility. | 45 min |
| **M8** | Correct the overclaims listed in §5.2 before they reach the paper. | Control-theory reviewers will flag them. | 20 min |

---

## 2. Forensic Audit of the Three Root Causes

### 2.1 Root Cause 1: the Period-4 oscillation

**Reproduced exactly.** I rebuilt the 6-state loop (Appendix A). It has a deadbeat disturbance observer with 1-step delay and gain γ, a nowcast that uses `u(t-1)`, a deadbeat inverse, and a = â = 0.88 with b = K·b̂. It reproduces every number in the report:

| γ | K_crit (report) | K_crit (mine) | Eigenvalue at the boundary | Period | \|λ\| at K=2.4 / 4.0 |
|---:|---:|---:|---|---:|---|
| 0.85 | 1.341 | **1.341** | −0.184 ± 0.983j | 3.58 | 1.894 / 2.721 |
| 0.50 | 1.530 | **1.530** | −0.072 ± 0.997j | 3.83 | 1.587 / 2.297 |
| 0.35 | 1.664 | **1.664** | −0.034 ± 0.999j | 3.91 | 1.438 / 2.090 |

**The mechanism matches the trace.** In `p4_osc_results.json`, V6b `room_4` from s = 4628 to s = 4630:

- g/g0 is 0.35.
- Coil power goes 15.4 → 0 → 40.9 kW.
- Airflow conductance goes 503 → 76 → 1314 W/K.
- Air temperature goes 292.6 → 295.7 → 294.1 → 290.2 K.

So the loop is linearly unstable, and the swing stays bounded only because the coil saturates. This is a fair "limit cycle".

**Error 1: the lower boundary is missing.** The same loop also goes unstable when ĝ is **too high**, meaning K is small. At the lower boundary the eigenvalue sits at −1, which is a true period-2 oscillation. At K → 0 the controller's internal loop has a pole at **−(a + γ)**, which is unstable whenever a + γ > 1.

Stable band for K = g_true/ĝ:

| a (air pole) | γ = 0.85 | γ = 0.65 | γ = 0.50 | γ = 0.35 |
|---:|---|---|---|---|
| 0.88 (report) | [0.705, 1.341] ×1.9 | [0.596, 1.433] ×2.4 | [0.488, 1.529] ×3.1 | [0.344, 1.664] ×4.8 |
| 0.75 | [0.646, 1.405] ×2.2 | [0.509, 1.523] ×3.0 | [0.369, 1.648] ×4.5 | [0.175, 1.830] ×10 |
| 0.60 | [0.557, 1.506] ×2.7 | [0.372, 1.661] ×4.5 | [0.176, 1.835] ×10 | [0.01, 2.10] — |

What this means in practice:

- γ is the dominant robustness lever. Going from 0.85 to 0.50 makes the band 1.6× wider at a = 0.88, and almost 4× wider at a = 0.6.
- The upper K boundary alone (the only one the report analyses) improves just 14%.
- The ceiling matters too. Take the proposed floor-plan ceiling of 2.2·g0 and a typical true gain of 0.80·g0. If ĝ ever reaches the ceiling, K = 0.36, which is below 0.488 even with γ = 0.50 (at a = 0.88).

**Error 2: a floor cannot guarantee stability.** If ĝ sits at the floor, stability needs g_true/g0 < floor × K_crit. Under the report's own model (a = 0.88):

| floor | γ = 0.85 | γ = 0.65 | γ = 0.50 | γ = 0.35 |
|---:|---:|---:|---:|---:|
| 0.45 (NoFP) | 0.603 | 0.645 | 0.689 | 0.749 |
| 0.65 | 0.872 | 0.931 | 0.995 | 1.082 |
| 0.70 | 0.939 | 1.003 | 1.071 | 1.165 |

Reference values for g_true/g0:

- Pure air: 1.075.
- `room_4` under V6a: ends at 0.797, with a maximum of 1.244.
- NoFP `room_8`: 1.712, with a maximum of 1.827.

So in NoFP no reachable floor helps. A floor of 1.28·g0 would be needed, which is impossible. NoFP stability has to come from γ and from stopping the drift.

**Error 3: a = 0.88 does not match the observer's own model.** In the code the air pole is 1/(1 + ĝ(G + c + nb)).

- g0·c0 = 300 × 12.45 / 3890 = **0.96 per step** (`observer_v6.py:225-227, 407-408`).
- For `room_4` while heating, ĝc ≈ 0.79 and ĝG ≈ 0.34, which gives **a ≈ 0.46**. At minimum flow with ĝ on the floor, a ≈ 0.73.
- Across a = 0.45 to 0.88, K_crit at γ = 0.85 ranges from 1.31 to 1.64.

The qualitative story holds. The single figure "1.341" does not. For the paper, give the thresholds as a function of a.

**A floor hit is not enough to cause the oscillation.** V6a also hit the 0.35 floor in `room_4` (min g/g0 = 0.35, max 1.244) without oscillating. The trigger is floor contact *during a large transient*.

- The `v2_cold_heavy` event started at **08:05**, right at occupancy start.
- On mode-change steps V6 freezes `load` but still adapts `gain` (`observer_v6.py:729-769`). The gain therefore absorbs the occupancy-step error.
- A1's freeze on mode changes targets exactly this. Keep it.

**The step-size claim is confirmed, but the bug is narrower than "unnormalized LMS".**

- The update has the correct NLMS shape: ∂pred/∂ĝ = drive/(1 + ĝGt), and the code's `(1+ĝGt)·drive/(drive² + 400²)` equals φ/(φ² + ε²) with ε = 400/(1 + ĝGt).
- The only defect is that ε is a fixed number of watts.
- The peak step per 5 minutes:

| Area | Current code (400 W) | With 25·A |
|---:|---:|---:|
| 120 m² | 29–55% of g0 | 3.8–7.4% of g0 |
| 300 m² | 72–138% of g0 | 3.8–7.4% of g0 |

**Cross-platform behaviour is not proven to be "chaotic", and the 1e-15 figure is unverified.**

- A plausible path:
  - The BLAS matrix-vector product (`nb_mat @ temps`) and an `argmin` over about 360 grid candidates create near-ties.
  - Over thousands of steps the trajectories decorrelate.
  - The rare collapse then happened in one realization.
- **The consequence:** R3 passed D2 partly by luck. P1 cannot make Linux, macOS and Kaggle bit-identical, because Kaggle's numpy and BLAS may differ from GCE's. P1 can only make the outcome insensitive to these differences. Test that directly with replicas (D7).

### 2.2 Root Cause 2: Mid-Preheat Chatter

- **Confirmed.** `engaged[k]` is recomputed on every call from *air* temperature (`lead_tuner_v6.py:278-336`). There is no hysteresis.
- **Missed: the building-level gate.** The whole preheat branch runs only `if wait <= max_k ahu_leads[k]` (`lead_tuner_v6.py:298-299`).
  - As air warms, every AHU's lead shrinks.
  - The building drops back to idle before any per-AHU latch inside the branch can act.
  - With the V6a base and `t_out_ema_24h >= 283.15 K`, the per-AHU gate is off, so only this global gate applies.
- **Possible 4th failure mode: "ramp procrastination".**
  - The ramp target re-anchors to the current air temperature every step (`lead_tuner_v6.py:310-316`).
  - `dispatch_ahu` keeps an OFF option whenever `cost_off ≤ cost[best]` (`plant_solver_v6.py:401-439`).
  - Early in a long lead, the one-step target is only gap/steps_left above the air, so OFF can win.
  - The air then drifts down, the ramp re-anchors lower, and heating is pushed toward the end of the window, where the coil saturates.
  - The diagnostic's `off_pre` counter counts any OFF step in the window with gap > 1 K. It therefore mixes chatter with this economic OFF.
  - *Check:* re-run the diagnostic counters on A3. If `off_pre` stays above about 20 steps per cold scenario, add "latched and gap > 1 K ⇒ no OFF option".

### 2.3 Root Cause 3: Cold Start, the 1.30× Step and Monday Starvation

- **Confirmed in code:**
  - `cold_lead_base_h = 0.0` and `cold_lead_h_per_k = 0.08` (`lead_tuner_v6.py:32-35`)
  - a flat ×1.30 increase (`:168, :183`)
  - an `sc` floor of 0.50 (`:175, :188`)
- **Cold snap after a mild week (asked in Q2):**
  - The scale decays ×0.92 (or ×0.90 with slack) on each checked morning. The weekday `sc` reaches the 0.50 floor after about 7–8 mild mornings, roughly 2 weeks.
  - At the floor, the raw lead is 0.04 h per K.
  - A3's physics floor rescues this only when `t_out < 268.15 K` **and** `gap_eff > 8 K`.
  - **Unprotected case:** outdoor −5 °C to +2 °C with a 10–15 K slab deficit after a weekend gives a 0.4–0.6 h lead for a heavy building. Shoulder windows like `fbx_nov25` and `minn_nov25` are this shape. M4 closes the gap.
  - A cheaper alternative is to raise the cold-regime `sc` floor from 0.50 to 1.0. Mild mornings are already clipped to `min_h = 0.5 h`, so this costs almost nothing there.
- **`t_mass_now` is not a slab sensor.** It is a 3.2-hour moving average of air temperature (`mass_rate = 0.026` per step; `observer_v6.py:715, 786`). In the paper, call it "3-hour air memory", not "slab-aware".
- **Over-tuning risk:**
  - A3 adds about 7 constants (0.09, 0.11, 268.15, 8 K, 8 h, 0.30, 1.3–2.2), fit on 3 Fairbanks scenarios using shortened horizons.
  - V3's frozen and holdout-validated **soak multiplier**, `1 + clip((off_h − 20)/36, 0, 0.95)` (`switched_mpc.py:315`), is a cleaner and already-proven way to handle post-weekend Mondays than the `sc[1] ≥ sc[0]` coupling. Optional.
- **The 8-hour cap was never tested** on the case that motivated it: the `b2_m15k` day-15 Monday falls outside A3's 5-day window.

### 2.4 Specific Checks Requested in Q2

- **AHU switched OFF during occupied hours (the V4 pattern): no evidence in V6 on DEV.**
  - `engaged_off_occ` is **exactly 147 per AHU in all 12 traces**: 1,327–1,331 for 9 AHUs, 441 for 3 and 588 for 4. It is identical for V6a and V6b and across scenarios, so it follows the schedule (end-of-shift skip and empty-building release), not the cost test.
  - Analysis: closing a miss costs (1/ĝ + tie) ≈ 25·A W per K per zone at ĝ = g0, against a comfort weight of 30,000 W/K. Running wins unless A > ~1,100 m² (floor plan, nominal), or A > ~340 m² (NoFP at the 0.25 floor).
  - The fixed cost of running (reheating minimum airflow in every zone on the AHU, *my estimate* ~0.5–1.5 kW per zone in Arctic air) can let OFF win when only one zone is a few tenths of a K low. That is V4's "1 cold room, 9 warm rooms" pattern.
  - But the comfort cost grows by 30 kW per K, so this self-corrects at a miss of about 0.3–0.5 K. It is not a >5 K mechanism unless ĝ has collapsed, which raises the cost of running 3–4×. P1 closes that path.
- **Boiler warm-up lag: not implicated.**
  - `occ_gt5k_low_hw_steps = occ_gt35k_low_hw_steps = 0` in all 12 traces.
  - The 9-bar boost trigger depends on demand, and colder water raises the pressure required (`plant_solver_v6.py:523-526`). The boost therefore fires on its own when it matters.
  - All training configs use a 20-bar range.
  - A3's longer lead makes this even less relevant.
- **Warm-weather and ASHP regressions:**
  - The γ change applies to the cold regime only; the warm regime already uses 0.50.
  - The **gain box does not depend on regime** (`observer_v6.py:758-769`), so warm and ASHP behaviour will shift.
  - Only `atlanta_1` (5 days) was ever run: A4 gave +0.27% MAE.
  - Run the full `dev_29`, `tune_15` and ASHP set, and gate per-scenario peak drift.
- **Cross-platform behaviour:** see §2.1. P1 reduces the sensitivity but cannot remove it, so it has to be tested with replicas.

### 2.5 Failure Modes the Report Missed

1. **A period-2 oscillation when ĝ is too high** (§2.1). The gain ceiling has to be set with this in mind.
2. **Ramp procrastination**, i.e. economic OFF steps inside the preheat window (§2.2).
3. **The regime-switch path** (`observer_v6.py:416-421`) re-applies the old [0.25, 5.0] ratio clip and the NoFP coupling clip [0.35, 4.0]. V7's bounds must be enforced there too.
4. **The building-level preheat gate** defeats a per-AHU-only latch (§2.2).

---

## 3. Spec-Level Critique

### 3.1 P1: Recommended Settings

| Item | Recommendation | Reason |
|---|---|---|
| (a) γ_cold | **0.50**. No 2-step damper. | Widens the stable band ×1.6–3.8, matches the warm default already in use, and is a single number to verify. A damper only acts once a swing has started (V6b swung about ±3.5 K inside one cycle), can be falsely triggered by noise, and is untested. *Cost:* slower load tracking in the cold, which 7A measures through V7c. |
| (b) Step normalization | Write ε in **kelvin**: Δĝ = μ·e·φ/(φ² + ε²), with φ = drive/(1+ĝGt) and ε = ε_T/ĝ, ε_T = 1.0 K. In the existing code form: `drive_ref = 1.0·(1+ĝGt)/ĝ`, which is ≈ 25·A W at nominal. | The relative step is bounded by μ·\|e\|/(2ε_T) = 3.2% at \|e\| = 1.5 K, independent of area, airflow or NoFP area errors. "25·A" is the same at nominal but breaks when the area estimate is wrong. |
| (c) Per-step clip | **±3%** | A backstop, since (b) with the dead-zone already bounds the step at about 3.2%. |
| (d) Floor-plan box | **[0.70, 1.60]·g0** | At a = 0.88 and γ = 0.50 this is linearly stable for g_true/g0 in [0.78, 1.07]. That covers the observed 0.80 steady state and the pure-air 1.075. At a = 0.6 it covers [0.28, 1.28]. The ceiling of 1.60 is above V6a's observed maximum of 1.244, so it rarely binds. |
| (d) NoFP box | Keep **[0.45, 3.50]·g0** | Errors in the area estimate force a wide box. Safety here comes from γ and from stopping the drift. Per your dossier the evaluator ships floor plans, so NoFP is a DEV-gate path. Do not over-invest in it. |
| (e) NoFP coupling | `coupling = c0 / clip(slow_EMA(ratio), 0.50, 4.0)`, with an EMA of about 1 day | Stops a transient dip in ĝ from doubling slab coupling in the same step. No design can promise "never". |
| Freeze adaptation | \|err\| > 1.5 K, steps where `changed` is true, and the regime-switch step | Large errors during transients come from unmodelled slab dynamics, not from capacitance error. Updating on them causes parameter drift. |

### 3.2 P2 and P3

- **P2:**
  - Latch at both the building level and the AHU level.
  - Cold/mild regime only. There is no evidence of warm-regime chatter, and 2 of the 6 stations are hot.
  - Release when occupancy starts, or when `wait > max_h + 0.5`.
  - Add the "no OFF while latched and gap > 1 K" rule only if the A3 counter check in §2.2 shows that economic OFF steps remain.
- **P3:**
  - Keep A3's tested form, but make `cold_sev = clip((273.15 − t_out)/30, 0, 1)` continuous.
  - Apply the physics floor whenever `gap_eff > 8 K`.
  - Or raise the cold `sc` floor to 1.0.
  - Do not add new constants. Every extra constant is fit on the same 3 Fairbanks cases.

### 3.3 The Candidate Matrix (3 candidates; each differs from another in one factor)

| Candidate | Base | P1 γ_cold | P2 + P3 | Question it answers |
|---|---|---:|---|---|
| **V7a** | V6b (per-AHU lead and FlowTret fixed point) | 0.50 | yes | Does the per-AHU lead still help once the bugs are fixed? |
| **V7b** | V6a (shared lead) | 0.50 | yes | The simplest and fastest option, with no history of the Period-4 oscillation. |
| **V7c** | V6b | 0.85 | yes | The closest relative of the tested A3 stack. It isolates the γ change. |

- **Selection rule, pre-registered:** among the candidates that pass every D gate, pick the one with the lowest *maximum peak deviation* across the cold and NoFP replica suite.
  - If the top two are within 0.2 K, use the lower `dev_29` MAE as the tie-break.
  - The Stage 7B gates are dominated by the tail, and F1a's +2% MAE margin is easily met. MAE should not decide the winner.
- **My prior:** V7b, because it has the fewest moving parts. Let D7 decide.

---

## 4. Statistical Hygiene, `fresh_v7-24` and Gates

### 4.1 Integrity

- **Deviation from pre-registration.** `v6_preregistration.md:8` says "Zero V7". Record the owner's amendment, with a UTC timestamp and the reason, in `v7_preregistration.md`, and disclose it in the paper.
- **`longitudinal-33` is now a validation set, not a holdout.** This would be its 6th use.
  - `building_train_1/fairbanks_1` failed V4 (5.62 K), V5 (5.73 K) and V6 (7.05 K), while V3 reached 4.56 K.
  - Each of those designs was shaped by knowing about that failure.
  - Keep G1–G6 as safety gates. Give **evidential weight only to `fresh_v7-24`**.

### 4.2 The `fresh_v7-24` Recipe

- Copy the slot structure of `fresh_v6`:
  - 6 buildings: 2 medium concrete, 2 curtain wall, 1 heavy masonry, 1 light steel;
  - 4 windows each;
  - **12 cold, 6 swing, 6 hot/tropical**, with each building getting 2 cold, 1 swing and 1 hot window;
  - include the shifted m6k, m8k and p5k variants.
- Use seeds 30101 and up. Pick 2023 windows by a **fixed rule** (for example, the same station and month at fixed day offsets), disjoint from v5, v6 and DEV.
- **Do not** add extra Arctic windows because V6 failed on `fbx_jan10`. That would:
  - make the test harder in a way chosen after seeing a result;
  - break comparability with `fresh_v5` and `fresh_v6`;
  - leave the expected leaderboard score unchanged.
- The bank is already 50% cold. Put adversarial cases into the DEV stress suite (D7) instead:
  - a cold snap after a mild week;
  - a 60-hour Arctic weekend;
  - a January Arctic window.

### 4.3 Gates

- **Stage 7B, F1a–F1d and G1–G6:** keep them **100% identical**. That keeps them comparable across versions and avoids any look of relaxing a gate after failing it.
- **Stage 7A, tightened:**
  - **D1′:** `b2_fairbanks_m15k` at the **full 8,640 steps** has 10 or fewer steps above 5 K (V6b had 28), and MAE ≤ 0.023500.
  - **D2′ (margin):** on every DEV and `nofp_6` scenario where V3's peak deviation is below 5 K, require V7 peak ≤ **min(4.5 K, max(3.5 K, V3 + 0.5 K))**. This is the holdout's F1c/G5 peak rule plus a 0.5 K cushion below the 5 K cliff.
  - **D7 (replicas):** 6 cold DEV scenarios plus `nofp_6`, each run 3 ways: native GCE, plus 2 seeds with ±1e-6 K observation jitter. Add one native macOS run of the 6 NoFP cases. Pass only if:
    - every replica has **0** steps above 5 K;
    - the peak-deviation spread across replicas is 0.75 K or less;
    - there are **0 oscillation events**, defined as 3 or more consecutive sign-alternating innovations with \|err\| > 1 K in one zone.
  - **D8 (gain health):** no zone spends more than 2% of occupied steps on a gain bound. Log the 1st, 50th and 99th percentiles of ĝ/g0, split by floor plan vs NoFP.
  - Keep D3–D6 unchanged.

---

## 5. Stop-Loss and the Paper Track

### 5.1 Hard Abort Triggers (UTC)

| Deadline | Must be done | If missed |
|---|---|---|
| Dec 21 02:00 | M1–M8 done. Pre-registration and the `fresh_v7-24` SHA-256 frozen. A3 reproduced exactly from the saved code. | ABORT |
| Dec 21 12:00 | `src/sb_ctrl_v7` built and its tests pass. The V7 port reproduces the A3 numbers. Stage 7A round 1 launched. | ABORT |
| Dec 22 04:00 | Stage 7A finished. **At most one** round-2 change: a single factor, chosen only from the pre-declared knobs (γ ∈ {0.50, 0.65}, floor-plan floor ∈ {0.70, 0.75}, `sc` floor ∈ {0.5, 1.0}). | ABORT |
| Dec 22 12:00 | Stage 7B finished (one run, no re-runs, no edits afterwards). | ABORT and lock {V3, V2} |
| Dec 22 20:00 | If 7B passed: Kaggle notebook run and scored. | Lock {V3, V2} |

### 5.2 Paper Synergy

- **Reframe "Theorem 1" as a proposition with stated assumptions.** Call it a two-sided robust stability band for a deadbeat controller with a delayed disturbance observer.
  - State the assumptions: first-order air node, constant disturbance, fixed ĝ.
  - Plot the band against a and γ, using the table in §2.1.
  - Position it as an instance of known robust-adaptive-control effects: parameter drift and bursting under unmodelled dynamics. Possible references are Rohrs et al. 1985, Anderson 1985 and Ioannou & Sun 1996. *Check the bibliographic details before citing them.*
  - Present the fixes as the standard remedies: projection, normalization, dead-zone. This framing is stronger than a novelty claim.
- **Correct these overclaims:**
  - "Nyquist limit cycle": Nyquist means period 2, and this oscillation has a period of about 3.6–3.9. Call it a "delay-induced oscillatory instability bounded by actuator saturation". The *lower* boundary is the true Nyquist-frequency mode.
  - "Chaotic": unproven.
  - "Mathematically guaranteeing": false, see §2.1.
  - "First controller to hit 0 >5K": the comparison runs are not the same length.
- **The unifying story, which works whether V7 passes or fails:** mean-metric wins (57 of 57) hid rare closed-loop tail failures.
  - V4 and V5: tail inversion caused by a more accurate model.
  - V6: drift in the adaptive estimate, plus stateless scheduling chatter.
  - Pre-registered per-scenario tail gates and replica tests caught them.
- **The cross-platform divergence** of a single DEV scenario (0 vs 9 steps above 5 K) is a strong, cheap reproducibility lesson.

---

## 6. Top 3 Risks for Stage 7B, with a Check Before Stage 7A

| # | Risk | Why it is likely | Check before 7A |
|---|---|---|---|
| 1 | **A residual cold-morning tail breaks G4 or G5 on `b1/fairbanks_1`, or F1b or F1c on a fresh Arctic building.** | V3 itself sits at 4.56 K, only 0.44 K below the cliff. V4, V5 and V6 all failed there. A3's evidence uses shortened horizons and the day-15 Monday was never run. | Full-horizon cold suite with the D2′ margin gate (≤ 4.5 K), plus a DEV stress case: a 60-hour Arctic weekend before a Monday, and a cold snap after a mild week. |
| 2 | **The oscillation returns** in a room with a high true gain, in a light building, or on Kaggle's numpy/BLAS. Either side of the band can trigger it. | Bounds cannot guarantee stability (§2.1). Platform divergence has already happened once. | D7 replicas plus the oscillation-event counter, D8 gain-health logs, and one macOS run. |
| 3 | **Porting or interaction error.** V7 ≠ the tested A1–A3. P1 adds 4 untested elements, and P1+P2+P3 have never run together on `v2_cold_heavy` or at full horizon. | The ablation code was never saved, and a longer latched preheat is exactly the high-drive, one-sided-error regime that drives ĝ down. | M1: the V7 port must reproduce the A3 numbers exactly before 7A. Then run the full stack on `v2_cold_heavy_m15k` and on NoFP `fairbanks_2` at full horizon. |

A runner-up risk is a regression in warm weather or ASHP, because the gain box applies in every regime. Check it with the full `dev_29`, `tune_15` and ASHP runs, requiring no scenario's peak to rise by more than 0.3 K against V6b.

---

## Appendix A — Verification Script (6-State Loop)

```python
import numpy as np
def A_mat(a, b, ah, bh, gam):
    # z = [x_t, x_{t-1}, x_{t-2}, u_{t-1}, u_{t-2}, L_{t-1}];  y_t = x_{t-1}
    x0, x1, x2, u1, u2, L1 = np.eye(6)
    pred = ah*x2 + bh*(u2 + L1); e = x1 - pred           # delayed innovation
    Lt = L1 + gam*e/bh                                   # load += gam*err*stiff, stiff = 1/bh
    tnow = ah*x1 + bh*(u1 + Lt)                          # nowcast via applied[-1]
    ut = -(ah/bh)*tnow - Lt                              # deadbeat inverse (plant_solver_v6.py:282)
    return np.vstack([a*x0 + b*ut, x0, x1, ut, u1, Lt])
rho = lambda M: max(abs(np.linalg.eigvals(M)))
# K = b/bh = g_true/g_hat. Stable iff rho(A_mat(a, K*bh, a, bh, gam)) < 1.
# a=0.88: gam=0.85 -> K in (0.705, 1.341); gam=0.50 -> (0.488, 1.529).
# K->0 limit: internal pole at -(a+gam).
```

## Appendix B — DEV MAE Changes vs `V6b_Base` (from `v7_dev_ablations.json`)

| Scenario (steps) | A1 | A2 | A3 | A4 |
|---|---:|---:|---:|---:|
| `b2_fairbanks_m15k` (1,440) | −0.07% | +0.12% | +0.26% | +1.55% |
| `building_train_2/fairbanks_2` (1,440) | −0.03% | −0.25% | −0.41% | +0.46% |
| `b8_fairbanks_m18k` (2,600) | +0.07% | +0.03% | −0.17% | +1.38% |
| `v2_cold_heavy_m15k` (4,660) | −0.28% | — | — | +0.70% |
| `atlanta_1` (1,440) | — | — | — | +0.27% |

All of these MAE changes are within about ±0.4%, apart from A4. Treat the MAE direction as noise. The real signal is the drop in peak deviation, which is large: 8.46 → 3.03 K, 4.59 → 2.03 K and 4.28 → 0.19 K.
