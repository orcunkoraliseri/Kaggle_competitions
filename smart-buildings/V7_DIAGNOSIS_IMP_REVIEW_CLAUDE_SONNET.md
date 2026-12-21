# V7 Diagnosis & Pre-Design IMP Review (Claude Sonnet, repo-aware, read-only)

Scope: read-only audit. Read only the files the prompt allows. Zero holdout contact, no heavy compute.
The one thing I ran was a 6x6 eigenvalue script, pure math, no data: [observer_loop_eig.py](file:///Users/orcunkoraliseri/.gemini/antigravity/brain/a3f0662b-e696-44f6-bc0e-acc39226cea6/scratch/observer_loop_eig.py).

---

## 1. Verdict: `REVISE_V7_DESIGN_FIRST` (then GO)

The diagnosis is mostly right. The design has five flaws that I would expect to cost you Stage 7B if they ship. Fixing them is about 3-4 h of edits, not a restart.

Estimated chance that V7 passes all 10 zero-waiver Stage 7B gates: about 35% (range 20-50%).
- V6 failed 2 of 57 scenarios. Even if the fixes halve the per-scenario breach rate, a 57-scenario zero-tolerance conjunction passes only about 40% of the time.
- Main-LB prizes are Top 8 only (`#1 = 0.00814`). `~0.0094` would be about Top 30% and wins no prize.
- V7's value is therefore (a) a bragging-rights LB move and (b) closed-loop evidence for the paper. Time-box it hard, and treat the DEV evidence as a paper result even if 7B fails.

Mandatory edits before writing `src/sb_ctrl_v7/`:

| # | Edit | Why (section) |
|---|---|---|
| M1 | Replace the one-sided `g_lo` fix with a **two-sided stability corridor** design. Cap the FP gain ceiling near `1.2*gain0`. Lower `cold_disturbance_rate` to `0.35`. | §2.1, §3.1 |
| M2 | The P2 latch must also cover the **outer gate** `wait <= global_lead` (`lead_tuner_v6.py:299`), not only the per-AHU `engaged[k]`. | §2.3 |
| M3 | Make P3 smooth. Remove the hard `268.15 K` / `8 K` thresholds. Add an `sc` floor tied to outdoor temperature so a cold snap after a mild week is covered. | §2.2, §3.2 |
| M4 | Add a **hard occupied-hours rule** that an AHU cannot run `run=0` while any zone is below `c_lo + 0.3 K`, plus a 3-step minimum-on time. | §2.4 |
| M5 | Validate on **untouched DEV cold scenarios** (not the 3 used to design A3) and on the full 8,640 steps. Add a 1e-9 perturbation determinism test. Add a warm / ASHP / NoFP regression set. | §2.7, §4 |

---

## 2. Forensic audit

### 2.1 Root Cause 1: the eigen-analysis reproduces, but the stable region is two-sided

I rebuilt your 6-state loop: `x_t, x_{t-1}, x_{t-2}, u_{t-1}, u_{t-2}, L_{t-1}`. It uses the delayed reading `r_t = x_{t-1}`, the innovation, `L += gamma*err/b_hat`, the nowcast, and the deadbeat inverse. I get exactly your numbers:
- `K_crit` = 1.340 / 1.529 / 1.663 for `gamma_d` = 0.85 / 0.50 / 0.35.
- `|lambda_max|` = 1.894 / 2.721 (0.85), 1.587 / 2.297 (0.50), 1.438 / 2.090 (0.35) at `K` = 2.4 / 4.0.

The report only gives the **upper** edge. The loop is also unstable when the model gain is **too high** (`K` small). That is a Period-2 flip-flop with `lambda = -1`:

| `gamma_d` | stable `K = g_true/g_hat` | i.e. `g_hat/g_true` |
|---:|---|---|
| 0.85 | [0.705, 1.340] | [0.746, 1.42] |
| 0.65 | [0.597, 1.432] | [0.70, 1.67] |
| 0.50 | [0.488, 1.529] | [0.654, 2.05] |
| 0.35 | [0.344, 1.663] | [0.601, 2.91] |
| 0.20 | [0.144, 1.858] | [0.54, 6.9] |

Consequences for P1:
- The proposed ceilings (`2.2*gain0` with FP, `3.5*gain0` without) are unsafe. With FP, true `g/g0` is about 0.8, so `K = 0.36 < 0.488`: unstable at `gamma_d = 0.5`.
- In NoFP, true `g/g0 = 1.714`, so `g_hat = 3.5*gain0` gives `K = 0.49`: unstable at 0.85, marginal at 0.5.
- Bounding only the floor is half the fix.

**The "unphysical floor" argument is inverted.** `materials.py:25` fixes air capacitance at `3618 J/(m²K)`. Air is the **minimum** capacitance, so it caps the gain from **above**: `g_true <= 3890/3618 = 1.075*gain0` when the area is exact (FP). Extra lumped mass only lowers the gain.
- The physics therefore justifies a **ceiling of about 1.1-1.25 `gain0`** with FP. It does not justify a floor.
- The `0.65` floor is empirical (observed `0.81` on `room_4`), not physical. Say so in the paper.
- A high floor is the safe side, because `K < 1` is sluggish. A high ceiling is not safe.

**The LMS crash is misattribution, not a units bug.** In the pure parametric case the update is a contraction. With `err ~ a*(g_true - g_hat)*drive` and `mu = 0.043*(1+gG)`, the effective step is about 4-10%, so a one-step crash cannot come from gain error alone. A 50-130% drop needs `err` saturated at `±3 K` from a **disturbance** (mode switch, weather, load step) that `load` has not yet absorbed. The `gain` and `load` updates share the same innovation (lines 740 and 760), so they are not jointly identifiable.
- `drive_ref = 25*A` is cosmetic. The freeze rules do the work: `changed`, `|err| > 2 K`, and the relative clip.
- Better still: update `gain` only on the **post-`load` residual** (`err - gamma*err`), or give it a 10x slower time scale.

**Impact check on the gates.**
- RC1 produced at most 9 `>5K` steps, only in NoFP, and 0 in FP (`v2_cold_heavy` peaked at 4.32 K).
- The holdout failures had 35 steps (`fbx_jan10`, 8.03 K) and about 44 steps (`fairbanks_1`, 0.506%, 7.05 K).
- That pattern (counts, peaks) matches RC3, the Day 0-5 cold-start cluster on `b2` (26 of 28 steps), not a limit cycle.
- RC1 is a real latent hazard, and it explains the cross-platform cliff. **RC3 is what most likely failed 6B.** Spend the time budget accordingly.
- Direct evidence is missing because holdout traces are off-limits. Say "inferred" in the paper.

### 2.2 Root Cause 3 and the cold-snap-after-mild-week case

**P3 does not protect the cold-snap case.**
- `t_mass_now` is a 38-step EMA of the **air reading** (`observer_v6.py:715`, `mass_rate = 0.026`). It is not slab temperature.
- After a mild week, air is about 290 K and the EMA is about 290 K. At the snap, `gap_eff` is at most about 8 K, so the `phys_floor_h` branch does not fire.
- Lead then falls back to `(base + 0.08*gap)*sc*f_fc` with `sc` possibly decayed to `0.50` (lines 170-175, 0.92 per mild day).
- Result: a lead of well under 1 h for a building facing `-30 C` with a cold slab. That is the `fbx_jan10` mode if the window has a cold-snap structure.

Fix:
- Make the `sc` floor depend on outdoor temperature, e.g. `sc_floor = clip((283.15 - t_out_ema_24h)/20, 0.5, 2.0)`.
- Or keep `sc` per temperature bin.
- Do not let the learned scale decay on days where `t_out_ema` is mild if the forecast factor is not tracking the change. `forecast_lead_factor` handles the diurnal OAT only.

### 2.3 Root Cause 2: the latch is incomplete

At `lead_tuner_v6.py:298-299`, `global_lead = max(ahu_leads)` and the whole preheat block is entered only if `wait <= global_lead`. When air warms, the leads of **all** AHUs can fall below `wait`, and the code falls through to idle. A per-AHU `engaged[k]` latch does not stop that.
- A2 only cut `b2` from 26 to 18 `>5K` steps (peak 8.46 to 7.71 K). It is not the main lever. A3 (the floor) is.
- Latch both the outer gate and `engaged[k]`.
- Apply the latch to cold regimes only (`not is_warm_regime`). In the warm regime an early latch only wastes cooling energy.

### 2.4 The occupied-hours `ON -> OFF` question

I cannot prove from code that it cannot happen. Mechanics (`plant_solver_v6.py:385-439`):
- `cost_off` is comfort-only and aggregate over the AHU.
- `if engaged and cost_off > 0` gates the whole optimization. If the predicted `floating` temperature is at or above `lo_g` for every zone, `cost_off = 0` and the AHU shuts off with no hysteresis, even while occupied.
- `floating` uses `pull = load + coupling*mass`, and `mass` is the air-EMA proxy. It is too warm when the slab is frozen, so the prediction can read "fine" when it is not.
- With one cold zone and 9 warm ones, the AHU-wide `cost[best]` includes overshoot penalties from heating the whole supply stream. That is the V4 `room_57` pattern: `cost_off ~ 9 kW` against a minimum useful on-plan above that.
- DEV A3 shows 0 `>5K`, so this is not visible in DEV. It still costs you on an unseen building.

Fix (observer-independent, cheap): while `cm_now`, if any zone has `t_air_now < zlo_c + 0.3 K`, force `run=1` and keep it on for at least 3 steps. Add a DEV scan for occupied `run=0` events with `min zone < zlo + 0.5 K`; the count must be 0.

### 2.5 Boiler slew

With A3 the preheat starts 2-4 h earlier, so the 30 min slew is irrelevant on Day 0-5. Residual risk: `cold_lead_max_h = 8` combined with a small `sc` cap. The check in 7A: log `t_hw_obs - t_hw_cmd` over the first 6 preheat steps. Do not revive A4 (it cost 0.5-1.5% MAE).

### 2.6 Cooling / hot / ASHP / NoFP regressions

- P3 is gated on `t_out < 268.15 K`, so it cannot fire in warm weather. But P1 and P2 apply everywhere.
- ASHP's `-13.4%` and `-8.2%` came from FP + per-AHU lead. The corridor change touches the same observer. A1 improved `v2_cold_heavy` by `-0.28%`, which is encouraging, but there is no DEV evidence on any warm or ASHP scenario yet: `atlanta_1` was "no trigger" over 5 days.
- Require the full D1-D6 suite plus a regression cap of `+0.15%` MAE vs V6b on each of the 6 stations.

### 2.7 A 4th and 5th failure mode

4. **Slab proxy error.** If air is above the receding ramp (`low = t_est + (c_lo - t_est)/steps_left`) and the proxy says the slab is warm, `cost_off = 0` and the solver turns off. This can produce the mid-preheat crash without any lead-tuner flip. It would explain why the latch alone left 18 of 26 steps. DEV check: compare the proxy with the simulator's true slab temperature on `b2_m15k` and `fairbanks_2` (DEV only).
5. **Commanded versus realized coil.** `record_action` stores commanded `coil_w`. If the realized coil is limited by water temperature or slew, `err` stays persistently negative and `load` winds up (clip `±40 kW`). On release it overshoots. That matches `coil 0 <-> 41.3 kW`. DEV check: log commanded versus `COIL_WK*sqrt(dp)*(t_hw_obs - supply)` during oscillation windows. Add anti-windup: freeze `load` while any coil is at its limit.

### 2.8 Cross-platform determinism

- The linear loop at `K = 2.3` is unstable (`|lambda| = 1.8`). A 1e-15 difference can seed it, but only if it first gets past the clipped / discrete events (`err` clip, `changed`, `argmin` over the grid, `cost[best] < cost_off`).
- Inside a contractive corridor, a perturbation decays. So P1 removes the amplifier but not the discrete event.
- Kaggle's numpy / BLAS build can differ from GCE. Do not assume GCE equals Kaggle.
- Required test: add `1e-9 * randn` to the readings, 3 seeds, on the 6 coldest DEV scenarios. The `>5K` count and `wK` must match within 0.1 K. Also pin BLAS threads.

---

## 3. Specification critique

### 3.1 P1

| Item | Recommendation |
|---|---|
| (a) `cold_disturbance_rate` | **0.35** (corridor `g_hat/g_true` in [0.60, 2.9]). 0.50 only gives [0.65, 2.05]. Do not use the adaptive 2-step damper: it adds discrete switching that works against determinism, and the linear margin is cleaner. Keep warm at 0.50 only if the FP ceiling is `<= 1.25*gain0`. Check the MAE cost of 0.35 on DEV (A/B in 7A). |
| (b) `drive_ref` | `25*A` is fine (equivalent to `~1/gain0` scaling). It is cosmetic. The freeze rules matter. |
| (c) per-step clip | **±3%**. NoFP learning from 1.0 to 1.7 takes about 18 steps (1.5 h), which is fine. |
| (d) bounds | FP: `[0.70, 1.25]*gain0`. NoFP: the area is estimated, so `g/g0` can be 1.7+ (true) with `gamma_d <= 0.30`; band `[0.6, 3.0]`; consider disabling online gain learning outside clean excitation windows (`|err| < 1.5 K`, `|drive| > 10*A W`, no mode change). |
| (e) NoFP safety | Set `nofp_coupled_slab=False` for V7 (or cap `coupling/coupling0 <= 1.5` and slew-limit it). Coupling `= coupling0/g_ratio` raises `stiff` by about 11x when `gain` falls, which pushes the loop out of the corridor. |

Also add: freeze `load` and `gain` while the coil is saturated (windup). And update `gain` from the post-`load` residual.

### 3.2 P2 and P3

- Keep `phys_floor_h = (0.09 + 0.11*cold_sev)*gap_eff` for now, but make `cold_sev = smoothstep((283.15 - t_out_ema)/25)` and remove the `8 K` and `268.15 K` hard thresholds. Hard thresholds reintroduce chatter at the crossing point.
- It has about 7 hand-set constants (`0.09`, `0.11`, `8 K`, `268.15`, `8 h`, `0.30`, `1.3-2.2`) chosen after looking at 3 DEV cases. Treat it as over-tuned until it passes on scenarios it has not seen (§4).
- Physics alternative: `h = gap_eff*(C_eff/A) / (q_avail/A - UA_loss/A*(T_set - t_out))`, with `q_avail` = AHU coil limit divided by the zone area it serves. It depends on `t_out` and the coil share directly and needs no thresholds. It is more work than the 54 h window allows for a first cut, so I would do the smooth version and keep the physics version for the paper.
- P3 should also set `sc[1] = max(sc[1], sc[0])` and the Day-0 to weekday transfer, as proposed. Fine.

### 3.3 Candidate matrix (max 3)

1. `V7a_StablePerAhu`: V6b base + P1 (`gamma_d = 0.35`, ceiling 1.25) + P2 (outer + inner latch, cold only) + P3 (smooth) + M4.
2. `V7b_StableShared`: V6a base + the same. It is a cheaper control of whether per-AHU lead still pays.
3. `V7c_ConservativeFloor`: `V7a` + a higher `sc` floor tied to outdoor temperature (§2.2). Run it only as the third slot.
Primary: `V7a`. V6a-based `V7b` is the fallback, because V6a was the stable one in the traces.

---

## 4. Statistical hygiene and `fresh_v7-24`

- The mechanism that tails is **Day 0-5 on a cold start**: every scenario starts at `sc = 1.0`. So every Arctic scenario is a cold-start test. Weight the bank accordingly.
- Suggested mix (24 scenarios): 8 deep Arctic Jan/Feb (Fairbanks-class), 4 cold-snap-after-mild-week (Fairbanks / Minneapolis / Denver), 4 shoulder, 4 hot (Phoenix / Singapore), 4 Atlanta. Use all 4 constructions. Report per-stratum results.
- Gates F1a-F1d and G1-G6: keep identical (no relaxation after a failure; relaxing now looks like moving the goalposts).
  - Note the G1-G3 MAE gates are weak after six touches. F1 is the clean test of the MAE claim.
  - G4/G5 are one-sided "do no harm" checks, so repeated touches inflate false passes less.
  - Accept explicitly that a 57-scenario zero-tolerance conjunction has a high false-reject rate. You are choosing that.
- DEV gates to add (7A):
  - D7: every cold DEV scenario (including NoFP and `proc_curtain/fairbanks_cold`) has `wK <= 3.5 K` and 0 `>5K` on the **full** 8,640 steps. Holdout peaks have been 1.5-3 K above DEV.
  - D8: the 1e-9 perturbation test.
  - D9: 0 occupied `run=0` events with a zone below `zlo + 0.5 K`.
  - D10: warm / ASHP regression cap of `+0.15%` MAE per station vs V6b.
  - Hold out at least 2 of the 6 coldest DEV scenarios from design (`proc_curtain/fairbanks_cold` and the NoFP variant were not in the ablation table).
- The ablation evidence is 5-16 day horizons on 3-4 scenarios, and "first controller to reach 0 `>5K` on `b2_m15k`" is a 5-day DEV claim. Say so in the paper.

---

## 5. Stop-loss and paper synergy

Timeline (UTC):

| When | Action |
|---|---|
| Dec 20 21:00 | M1-M5 applied to the plan, `reports/v7_preregistration.md` frozen, `fresh_v7-24` seeded and SHA-locked |
| Dec 21 04:00 | `src/sb_ctrl_v7/` coded |
| Dec 21 12:00 | Stage 7A result (1 GCE round) |
| Dec 21 14:00 | **Latest V7 hash freeze** (after at most one single-factor DEV fix) |
| Dec 21 16:00 | Stage 7B launched |
| Dec 21 18:00 | Stage 7B result |
| Dec 22 06:00 | Notebook packaged and submitted (buffer to 23:59) |

Hard abort triggers:
1. 7A fails any D-gate after one single-factor fix by Dec 21 12:00: abort, lock V3 + V2.
2. D8 (perturbation) fails: abort.
3. No frozen hash by Dec 21 14:00: abort.
4. Any component costing more than `+0.2%` MAE on `dev_29` vs V6b: drop that component, do not retune.
5. Stage 7B is single-shot: no re-run, no waiver.
I would allow the one DEV fix up to Dec 21 12:00, not Dec 22 06:00, because 7B plus packaging need about 18 h of slack.

Paper:
- Restate Theorem 1 as a **two-sided stability corridor** `g_hat/g_true in [kappa_lo(gamma), kappa_hi(gamma)]` for the delay-compensated deadbeat observer-controller (table in §2.1). The one-sided Nyquist cliff understates the result, and the lower edge (Period-2) is a new, checkable prediction.
- Pair it with the misattribution mechanism for the LMS, the stateless preheat-gate chatter, and the cold-start learning cost. The A1-A4 ablations are your causal evidence.
- If V7 passes, report the fix as closed-loop validation. If it fails, the DEV evidence and the failed gate are still an honest negative result alongside "Accuracy-Induced Tail Inversion". Keep the claims inferential where holdout traces were not inspected.

---

## 6. Top 3 hidden risks for Stage 7B

1. **Day-0 cold start on an unseen Arctic building** (P3 over-tuned to 3 DEV cases). Check before 7A is read: run on `proc_curtain/fairbanks_cold` and the NoFP Fairbanks variant (not used to design A3) and require `wK <= 3.5 K`, 0 `>5K`. Also run a leave-one-scenario-out refit of the floor constants.
2. **Kaggle-environment / platform sensitivity** (discrete events: `err` clip, `argmin`, `cost[best] < cost_off`). Check: the 1e-9 perturbation test (3 seeds, 6 cold DEV scenarios) plus an x86 versus ARM comparison, with pinned BLAS threads.
3. **Occupied `OFF` and slab-proxy error** (§2.4 and §2.7 items 4-5) on a building unlike DEV. Check: DEV scan for occupied `run=0` events with a cold zone, plus the proxy-versus-true-slab comparison and the commanded-versus-realized coil log on `b2_m15k` and `fairbanks_2`. All three must show 0 events and a bounded error before the hash freeze.
