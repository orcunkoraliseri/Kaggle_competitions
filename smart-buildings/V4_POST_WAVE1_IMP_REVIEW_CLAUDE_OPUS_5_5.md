# V4 (`v8`) Post-Stage-4A.1 Wave 1 — Forensic IMP Review — Claude Opus 5.5 (repo-aware, read-only)

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic), running as a repo-aware CLI agent in Claude Code
**Prompt:** [`Prompt/v4_post_wave1_imp_evaluator.md`](Prompt/v4_post_wave1_imp_evaluator.md)
**Date:** 2026-12-17 · **Anchor:** `L0_V3` (`238f96383688d7e3`, Ref `59971136`, Public LB `0.01000`)
**Scope kept:** No edits to `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md` or `data/raw/`. No contact with `conf-15`, `audit-18` or `reports/holdout/`. No SSH, SLURM or GCE. Only file reads, `grep`, and two web look-ups of cited papers (abstract pages only).

---

## 0. Bottom Line

1. **The paradox is mostly not about energy physics.** The Wave 1 evidence and the source agree: on the training climates V3 sits close to the actuator floors, and the remaining energy levers total about −2% to −4% of LB. Most of the `0.01000 → 0.00814` gap is in two places we cannot see locally:
   - **(a) transfer failures on hidden scenarios.** The hidden weather stations appear nowhere in training, and the buildings are new.
   - **(e) leaderboard structure.** The public subset is a small *rotating* set of deterministic scenarios that teams can probe hundreds of times.
2. **Two Wave 1 "facts" in the dossier are wrong and must be corrected before anything is built on them:**
   - **OmniDep's AM half (−3.85% on `atlanta_1`) is a look-ahead artefact.** At action *t*, the oracle reads the occupancy of the interval that action is scored on (`clairvoyant_probe.py:115-118`, `waterfall_policy.py:369`). A zone's air can be lifted ~2 K in one step, so the oracle never pays an arrival penalty. A causal controller always does. **Only the PM (departure) half is a fair ceiling.**
   - **The "Rudra et al. −3.7%, 82.5% recall, 0.1% FPR" anchor is not supported by the paper's abstract.** arXiv `2611.35718` is real (Rudra et al., *Diagnosing the Transfer Gap of a Physics Prior Planner for HVAC Control*). Its abstract reports public scores of **`0.0182 → 0.0160`**, mentions no departure tracker, and contains none of those numbers. The deep-research synthesis attributes them to an "Extended Appendix". **Treat them as unverified until someone reads the PDF.** The same applies to Chen et al. (`2611.33946`): the `0.00850 / 0.01184` figures are not in its abstract.
3. **KILL occupied AHU PWM permanently.** There is a conservation argument (§1b) for why `Strict50_0.60` *raised* gas. Deep cold makes it worse, not better. Keep only empty-AHU OFF and end-of-day coast.
4. **Verdict: `TARGET_0092_0094_ROBUST_TRANSFER_PLUS_TOMOGRAPHY`, with honest numbers: point `0.0095`, p10–p90 `0.0091–0.0099`.** Sub-`0.0090` is not supported by any evidence we hold. The V4 thesis must pivot from "more physics levers" to **"robust on scenarios we have never seen"**: online identification, return-air parity, morning landing feedback, and tail-scenario feasibility.
5. **Wave 1b:** 11 isolated rungs, ~94 episodes, one `c2d-highcpu-32` VM, about 40–45 min (§2). Two of the rungs are **lag-honest diagnostics** that settle the tomography and tail-transfer questions before any `src/sb_ctrl_v4/` code is written.

---

## 1. Solving the `0.01000 → 0.00814` Paradox

### 1.0 Facts the decomposition rests on (all verified in source unless marked)

| # | Fact | Evidence |
|---|---|---|
| F1 | Score = **unweighted mean over scenarios** of each scenario's mean reward. One bad scenario moves the LB by `1/|S|` of its excess. | `kaggle_evaluation/gateway.py:331-347` (`scenario_rewards.append(total / step_index)`); docstring L9-21 |
| F2 | Public LB = **"a rotating, publicly-visible subset"** of the 30 hidden pairs. The fraction is not stated. The "~1/3" figure comes from deep research and is unverified. | arXiv `2610.18511` (organiser paper, fetched) |
| F3 | Hidden test = 6 buildings × 5 weather stations that **"appear nowhere in the training set"**. **No hidden scenario uses Atlanta, Denver, Fairbanks, Phoenix or Singapore weather.** | arXiv `2610.18511` |
| F4 | Sample evaluation scenarios ship `floor_plan.npy` and `zone_map.npy`, and the gateway loads them whenever they exist. **A literal NoFP on the hidden set is unlikely. NoFP is a proxy for a mis-specified prior, which *is* likely on new constructions.** | `smart_buildings/evaluation_scenarios/building_train_1/atlanta_2/`; `smart_buildings/evaluate.py:433-436`; gateway docstring L74 |
| F5 | Per-scenario loss is fat-tailed. On `tier1_8` it spans 7.7× (`0.0027–0.0208`). On `dev-29`, **4 of 29 scenarios carry 40.3% of total loss** (`0.0472+0.0352+0.0343+0.0238 = 0.1405` of `29 × 0.012035 = 0.349`). | `v3_census.json`; dossier §1 |
| F6 | Local gains shrink on the LB, and they shrink *more* for the V1→V3 jump than for V2→V3. V1→V3: `tune_fast` `0.009219 → 0.008589` (−6.8%) vs LB `0.01032 → 0.01000` (−3.1%), **ratio 0.46**. V2→V3: pooled holdout −1.78% vs LB −1.28%, **ratio 0.72**. | `reports/experiment_log.csv:34`; `PROJECT_BOARD.md:22-29` |
| F7 | Exchange rates for K = 3 (b8): **1 kW gas ≈ 0.00037/step, 1 kW electricity ≈ 0.00073/step**. One zone of V = 30 that is 1 K out for one step, with equal occupancy, costs `0.6 · (1/30) · 0.2 = 0.004/step` ≈ **11 kW of gas**. | `reward/setpoint_energy_carbon_regret.py:216-221`; `base_setpoint_energy_carbon_reward.py:106-118`; `config.gin` rates |
| F8 | Comfort setpoints in the reward come from the **fixed schedule**, not from agent actions. There is no reward hack there. | `simulator_flexible_floor_plan.py:643-646` |
| F9 | Hard actuator floors: damper `0.1`, static pressure `200 Pa`, recirculation `≤ 0.7`, SAT `[285, 305] K`. Below these, only AHU OFF removes ventilation. | `config.gin:162-164, 312`; `vav.py:454-493` |
| F10 | Occupants arrive in hours `6..12` *inclusive* (84 steps, `p = 1/36`) and depart in `[13, 19)`. **Nobody re-arrives after 13:00**, so per-zone headcount only falls in the afternoon. All-day absence per occupant = `(35/36)^84 = 9.4%`. | `randomized_arrival_departure_occupancy.py:112-141` |

### 1.1 Gap decomposition (my estimate; (a) and (e) are inferred, not measured)

| Bucket | Share of the 18.6-pt gap | What we can realistically capture by Jan 15 (LB) | Confidence |
|---|---:|---:|---|
| **(a) Transfer / robustness on unseen buildings and climates** | **~6–10 pts** | **−1.5% to −4%** | Medium on direction, low on size |
| (b) Occupied AHU duty-cycling | **0 pts** | 0 | High |
| (c) Per-zone departure tomography (PM only) | ~1–2 pts | −0.5% to −1.5% | Medium |
| (d) Untested legal levers (morning landing, tank drain, night flush, σ) | ~1–2 pts | −0.5% to −1.5% | Medium |
| (e) LB structure (rotation, selection over many submissions, probing, possible ASHP exploitation by others) | ~2–6 pts | not ours to capture | Low |
| Unexplained remainder | 0–5 pts | — | — |
| **Total realistically ours** | | **−2.5% to −8% → `0.0092–0.0098`, point `0.0095`** | |

#### (a) Transfer failures: the largest bucket

Why I put most of the gap here:

1. **The median team (`0.00973`) beats V3, yet V3 wins comfortably on our training banks.** A controller that is strong in-distribution but sits at the 65th percentile on the LB is losing *on the hidden set*. That is transfer by definition. F6 shows the same thing from our own history: the more a version was tuned locally, the less of the gain reached the LB (ratio 0.46 vs 0.72).
2. **The fat tail sets the mean (F1, F5).** On `dev-29`, V3 has quadratic-regime failures on generated cold buildings, e.g. `proc_shift/b2_fairbanks_m15k` with `>5K = 3.17%` and `wK = 8.06 K`. With ~10 public scenarios, **one hidden scenario where V3 scores `0.035` and a robust controller scores `0.020` is worth `−0.0015`, i.e. 15% of LB.** On `dev-29`, cutting the four tail scenarios by 30% alone moves the bank mean by **−12%**.
3. **V3's comfort control depends on its prior.** NoFP makes `P` 4.6–5.7× worse (`atlanta_1 +10.41%`, `fairbanks_8 +3.72%`). V3 does have online identification, but it is slow and fenced to the prior:
   - UA is updated by `0.99·old + 0.01·sample`, **only when unoccupied or on a holiday**.
   - It is clamped to `[0.45, 2.2] ×` prior when the floor plan matches (`src/sb_ctrl_v3/observer_v3.py:707-731`).
   - `q_int` RLS is blended at 3% per step (`:733-741`).

   A curtain-wall or heavy-masonry building whose real UA or capacitance sits outside that fence is never learned. `proc_curtain/fairbanks_cold = 0.0352` is consistent with this. Shieh & Fu's abstract (arXiv `2611.33656`, verified) reports that removing *both* the floor-plan prior and online ID costs 28% / 20% / 42%, and that **either one alone recovers most of it**. V3 has the first and a weak version of the second.
4. **Return-air parity (PR #3) is missing in V3's model.** The simulator flow-weights `T_ret` (`simulator_flexible_floor_plan.py:693-740`). V3 area-weights it in three places (`switched_mpc_v7.py:342, 368, 387`). This biases `T_mix` whenever dampers are uneven, which is exactly the heating case where perimeter VAVs open and interior VAVs sit at `d = 0.1`. It also causes **neighbour cross-talk in any departure tracker**: releasing one zone shifts `T_ret` for every zone on that AHU. I did not size this effect alone. Wave 1b rung W3 does.
5. `header_resistance` in V3's reheat inversion: **not verified in this review.** I did not find or check it, so I make no claim.

**What fixes (a):** faster, wider online ID (a per-zone scalar disturbance EMA of about 1 h, and UA/C RLS that also runs in occupied hours with clamps of at least `[0.3, 4.5]×`), flow-weighted `T_ret`, and self-calibrating morning timing (§1d). First, **measure whether the tail losses are avoidable at all** (rung W1). If even maximum heating cannot keep `TAIL4` in band, the tail is capacity-bound, everyone pays it, and bucket (a) shrinks.

#### (b) Occupied AHU PWM: KILL permanently. Here is why `Strict50_0.60` raised gas.

The reheat discharge cap is `T_dis ≤ 308.15 K`. For any zone whose heat need exceeds what floor flow can carry at 35 °C (call it **capacity-bound**), the airflow it needs over time is fixed:

`∫ṁ dt = ∫ Q_z / (c·(308.15 − T_z)) dt` (independent of the duty cycle)

So its outdoor-air heat, `∫ ṁ·(1 − r)·c·(T_ret − T_out) dt`, is **conserved** under PWM. Pre-charging makes it **strictly worse**: a higher `T_z` shrinks `308.15 − T_z` (more flow needed) and raises `T_ret` (larger OA ΔT).

Only **floor-flow-bound** zones (`d = 0.1`, `T_dis < 305 K`) can save, and the most they can save is `(1 − duty) × 22.9 W/K × (T_ret − T_out)` per VAV. Against that saving you pay:

- the pre-charge needed to survive OFF steps (the zone air relaxes toward the slab with a time constant of ~12 min; 0.35 K of charge froze the rooms, `P` 50× worse);
- the ON-step static-pressure surge when capacity-bound zones need double the flow (fan 253 W × 2 vs 303 W measured). Electricity costs 2× gas per kW (F7).

In Atlanta the OA ΔT is about 10 K, so the saving is small and the charge cost wins: **gas +3.0%**. That fits the measured result.

**Deep cold is not the untested good regime.** In Fairbanks the OA saving per floor-flow VAV is 3–4× larger. But perimeter zones there are capacity-bound (C_kink is active 3.7–14.9% of steps), and an OFF step drops a perimeter zone with UA·ΔT ≈ 60 W/K × 45 K by about `2.7 kW × 300 s / 0.4–0.5 MJ/K ≈ 1.5 K`. That needs a 1.5 K pre-charge, which is exactly the losing trade above.

The only regime left is **"drift-only OFF"**: every zone on an AHU is floor-flow-bound, *and* the one-step OFF trough clears `zlo + 2.58σ` with **zero** pre-charge and **no** make-up flow. That is rare. I include one 4-episode rung (W9) only to close the question for the paper. Kill if it fires on fewer than 2% of occupied steps or gains less than 0.3%.

#### (c) Per-zone departure tomography: PM-only, realistic −0.5% to −1.5% LB

- **Correct the oracle first.** `OmniDep_Full −6.55% = AM −3.85% + PM −2.74%` on `atlanta_1`. The AM part assumes arrival knowledge one step before any causal signal exists.

  Causally, an arrival into a zone released by 2.1 K costs about `0.6·(1/N_t)·0.42` per step for 1–3 steps. At 07:00 in b8, `N_t ≈ 17`, so that is `0.015/step` ≈ **40 kW of gas**. The gain is ≈ 0.2–0.5 kW × ~18 empty steps. **AM release loses about 10× causally**, so drop it.

  The PM part is a fair ceiling: nobody re-arrives (F10), so a late release costs only lost savings, never comfort.
- **Why 99.2% precision only broke even (`fairbanks_8 +0.35%`).** In K·step terms, comfort costs `0.12/N_t` per K-step and energy saves `UA_eff × 0.00037/kW`, with `UA_eff ≈ 0.1 kW/K` per zone. That is a ratio of ~100 at `N_t ≈ 30`, so **break-even false-release rate ≈ 1/(1+100) ≈ 1%**. To keep two-thirds of the gross saving you need **≤ 0.3% false releases, K·step-weighted**. The measured result sits exactly at break-even, which is what this predicts.
- **Wave 1's GCE `L1b_CausalDep` does not test the idea.** It marks a zone empty after **one** attributed departure, ignoring `zone_assignment = 2` (`waterfall_policy.py:396`). It only acts after 14:30 (`:376`), only on rooms ≤ 85 m² (`:385`), and with a different pad than the oracle (0.9 vs 2.1 K, `:894`). Only the local `za=2` variant is valid evidence.
- **Algorithmic fix** (each step is cheap and causal):
  1. **AM headcount by attribution.** Each `ΔN_t = +1` (lag-aligned, +1 step) is assigned to a zone by a categorical posterior over zones with `n_z < 2`. The likelihood is the zone's **energy-balance innovation** (not `T_z`, because the controller masks `T_z`) against a +70 W step template. By 13:00 every zone has a posterior over `n_z ∈ {0, 1, 2}`. Zones with `P(n_z = 0) ≥ 0.997` at 13:00 are empty for the rest of the day by construction (F10).
  2. **PM delayed GLR attribution.** For each `ΔN_t = −1`, keep the candidate set open for M = 3–6 steps and accumulate a **persistent-step** log-likelihood per candidate, not a one-step pulse. Run the innovation through a disturbance-augmented filter (per-zone `q_z` state) so the observer cannot absorb the step. That absorption is the decaying `[−1.08, +0.47, +0.24, …]` shape.
  3. **Flow-weighted `T_ret`** in the innovation model, to remove AHU-wide cross-talk (§1a.4).
  4. **Hard constraint `Σ E[n_z] = N_t`**, with N_t observed exactly at lag +1.
  5. **Release rule.** Release only when `P(n_z = 0) ≥ 0.997`. The pad depth grows with time-since-release (drift-limited anyway). An AHU goes OFF when all of its zones are released (`AHU_only` oracle −0.23%).
- **Go/no-go before coding** (rung W6): a **lag-honest PM oracle** that uses `occ_zones_step` (the occupancy a controller could know after the lag) and only after 13:00. **If W6 is weaker than −1.5% mean on `tier1_8`, kill tomography.** A causal tracker captures at most 50–70% of it.

#### (d) Untouched legal levers: what is real

| Lever | Verdict | Reason |
|---|---|---|
| **Morning landing feedback** (replace a fixed `0.55×` with a per-AHU, per-day correction from yesterday's 06:00 landing error) | **KEEP, top of (d)** | `fairbanks_8` shows a real convex optimum (`0.55× = −1.27%`), but Atlanta (`0.65× = +0.15%`) and Phoenix (`+5.16%`) show that a fixed scale cannot transfer. A landing-error integrator self-calibrates on climates we have never seen. Its 3-day result needs 30-day confirmation. |
| Tank drain (`L1a`) | KEEP (−0.2%) | 6/6 wins. Re-run without the 165 kW clamp bug. |
| Pre-dawn **OA-only** night flush (cooling days, chiller off, `r = 0`, guard `T ≥ zlo + 1 K` at 06:00) | TEST (W8) | The fan at 200 Pa costs ~0.44 kW per m³/s with `(2−r)` against ~6 kW of free cooling at ΔT = 5 K, so the thermodynamics are favourable. Wave 1's L3 failed on a *trigger bug* (`fut_max > 289.5 K`), not on physics. Denver is the guard scenario. |
| SAT `285..295 K` in cooling | **No lever** | V3 already sits at the 285 K bound (`config.gin:312`). Raising SAT raises flow, OA and fan for every zone above floor flow. |
| Return-plenum redistribution | **No lever** | Recirculation is capped at 0.7, so extra air through warm interior zones exhausts 30% of it at `T_ret`. |
| Cooling `T_air` 296.81 → ~297.0 K, heating 294.22 → 294.1 K | Small (−0.1% to −0.3%) | Newsvendor: the optimal margin is 2.58σ (comfort 0.12/K·step vs energy ≈ 2.2 kW/K × 0.00037). V3's 0.22 K margin implies σ ≈ 0.085 K. The only route is a smaller σ, which comes as a by-product of W2. |
| Multi-step H = 24..48 morning OCP | Not in 29 days | The landing-feedback rule captures most of it robustly. |

#### (e) Leaderboard reality check

- **Rotation (F2).** If the public subset rotates and old submissions are not rescored, best scores recorded at different times are on different scenario sets. The organiser paper says nothing about rescoring. Our three submissions (V1 Dec 1, V2, V3 Dec 16) moved in line with local results, so in that window the effect was small or absent.
- **Selection and probing.** ~10 deterministic public scenarios, `5 subs/day × ~65 days`, and `building_meta_data` plus weather that fingerprint each scenario. That allows per-scenario parameter selection through the LB. It is probably not illegal, it is not something to copy, and most of it will not survive a Private LB over all 30. Shieh & Fu even benchmark a G36 "partly tuned on the public leaderboard".
- **ASHP unbilled heat.** Under a *non-exploiting* V3, `v2_ashp_fairbanks` already gets **21.7%** of its heat unbilled (`8,619 / (8,619 + 31,102)` kWh). A deliberate exploiter on a cold hidden ASHP building could cut that scenario's score by 40–60%, which is −4% to −6% of a ~10-scenario public mean. **We guard and never exploit.** I cannot tell whether anyone is doing this.
- **Round-1 bug residue.** The deep research reports R1 outliers down to `0.00470` (PR #2 billing gap). They are not on today's board, so the current LB appears to be rescored on R2 or cleaned. This is an inference.
- **#1 is an outlier.** It sits 4.7% below the top-1% cut (`0.00854`), while the top-10% → top-1% span is 4.8%. The top 1% looks like normal competition. #1 may be a better method, a lucky rotation, probing, or an exploit. We cannot tell which.
- **True legal floor (estimate):** about **`0.0085–0.0090`** on the current subset for a robust, well-tuned physics controller. **Ours by Jan 15: `0.0092–0.0098`, point `0.0095`.** Final-pick rule: **select on the one-shot pooled holdout, not on public LB**, because Private covers all 30.

---

## 2. Verdict & Wave 1b Design

**Verdict: `TARGET_0092_0094_ROBUST_TRANSFER_PLUS_TOMOGRAPHY`.** Read the label as a direction, not a forecast. `0.0092–0.0094` is roughly my p10–p30, and the point is `0.0095`. The pivot: transfer robustness is pillar 1, PM tomography is pillar 2 and conditional on W6, and occupied PWM, A4 margins and high `T_hw` are dead.

### 2.1 Pre-run fixes (Wave 1 bugs; harness only, `scripts/v4_stage4a/`)
1. Every rung = **`L0_V3` + one change**. No cumulative stack.
2. Remove the hard 165 kW ASHP clamp. Cap only *discretionary* heat (pre-charge, pre-heat bursts) to keep total ≤ 180 kW, and **never clamp comfort-critical load**.
3. `CausalDep` must respect `zone_assignment` (headcount, not a boolean).
4. The night-flush/economizer trigger must require a *cooling* day (yesterday's cooling demand > 0, or `T_out` peak forecast > `zhi`), never `fut_max > 289.5 K`.
5. Log per-AHU blower power, so a single AHU being OFF is visible.

### 2.2 Scenario sets (no holdout contact)
- **T8** = `tier1_8` (6 boiler + 2 ASHP; the `L0` anchors already exist and are deterministic; re-check `code_hash`).
- **NF4** = NoFP copies of `atlanta_1`, `fairbanks_8`, `denver_3`, `fairbanks_2`.
- **TAIL4** = the four worst `dev-29` scenarios: `proc_shift/b8_fairbanks_m18k`, `proc_curtain/fairbanks_cold`, `v2_cold_heavy_m15k`, `proc_shift/b2_fairbanks_m15k`. These come from `train_proc` and `v2_stress`, **not** `conf-15` or `audit-18`.

### 2.3 Rungs (isolated, 30-day, paired vs `L0_V3`)

| Rung | Change (single lever) | Set | Eps | Role |
|---|---|---|---:|---|
| **W0** `L0_anchor` | none | NF4 + TAIL4 | 8 | anchors |
| **W1** `Feas_MaxHeat` | comfort-feasibility oracle: `T_hw = 350 K`, valves 1, dampers at the C_kink-optimal `d`, AHUs ON from 00:00 on cold days. Report **comfort term and `>5K` only** | TAIL4 | 4 | **diagnostic:** are the tail losses avoidable? |
| **W2** `FastID` | per-zone 1-h disturbance EMA; UA/C RLS active in all hours; clamps `[0.3, 4.5]×` prior | T8 + NF4 + TAIL4 | 16 | transfer pillar |
| **W3** `TretFlow` | flow-weighted `T_ret` in `_evaluate_all_ahus_v3` and the heating branch | T8 | 8 | PR #3 parity |
| **W4** `MorningLand` | per-AHU start-time integrator on yesterday's 06:00 landing error (bounded `0.4×..1.2×`) | T8 | 8 | (d) #1 |
| **W5** `TankDrain` | `L1a`, ASHP clamp removed | T8 boiler (6) | 6 | 30-day confirmation |
| **W6** `OmniDep_PM_lagged` | oracle on `occ_zones_step` (not `occ_zones`), only ≥ 13:00, pad 2.1 K, empty-AHU OFF | T8 | 8 | **diagnostic:** true causal ceiling |
| **W7** `CausalDep_v2` | §1c algorithm (AM headcount + PM delayed GLR + flow `T_ret` + `P ≥ 0.997`) | T8 | 8 | tomography pillar |
| **W8** `NightFlush` | OA-only pre-dawn slab pre-cool on cooling days, chiller off, 06:00 guard `zlo + 1 K` | T8 | 8 | (d) cooling |
| **W9** `DriftOff` | zero-charge opportunistic AHU-OFF (§1b rule) | `fairbanks_2`, `fairbanks_8`, `atlanta_1`, `denver_3` | 4 | close PWM for the paper |
| **W10** `SlotA_combo` | W2 + W3 + W4 + W5 pre-registered stack | T8 + NF4 + TAIL4 | 16 | interaction / Shapley check |

**Total ≈ 94 episodes ≈ 40–45 min** on one `c2d-highcpu-32` (Wave 1 ran 88 in ~39 min), about $0.70. To stay at ≤ 35 min, drop W9 and run W10 on T8 + TAIL4 only (82 episodes).

### 2.4 Pre-registered gates
- **Promote** a candidate rung iff all hold:
  - paired mean Δ ≤ **−0.30%** on its set;
  - wins ≥ **75%** of the scenarios where it fires;
  - worst Δ ≤ **+0.50%**;
  - **zero new `>5K` steps**, and max `wK` not worse;
  - `pol_ms` mean ≤ 10, p99 ≤ 20.
- **W2 extra:** the NF4 gap (NoFP − FP) closes by ≥ 50% **and** T8 stays within ±0.15%, **and** TAIL4 improves.
- **Decisions:**
  - W6 weaker than −1.5% → **kill tomography** (W7 not built).
  - W1 cuts the TAIL4 comfort term by ≥ 50% → **tail robustness is V4 workstream #1**.
  - W1 cannot → the tail is capacity-bound; deprioritise and lower the LB target.
  - W9 → kill on any non-win.
  - W10 interaction worse than +0.2% vs the sum of parts → ship the parts separately.

---

## 3. `src/sb_ctrl_v4/` Architecture & Paper Track

### 3.1 Architecture: V3 core read-only, thin overlays, always a V3 fallback
```
src/sb_ctrl_v4/
  policy.py          # wraps V3 Policy; composes overlays; any exception/timeout -> V3 action
  plant_parity.py    # flow-weighted T_ret (W3); subclass/patch V3's AHU evaluator, never edit V3
  online_id.py       # W2: per-zone disturbance EMA + UA/C RLS, wide clamps, NaN/drift guards
  morning.py         # W4: per-AHU landing-error start integrator
  tank.py            # W5: afternoon drain
  occupancy.py       # W7 (only if W6 passes): headcount + GLR attribution, P(n_z=0)
  night_flush.py     # W8 (only if it passes)
  guards.py          # ASHP discretionary-heat cap <=180 kW (never comfort), billing-parity
                     #   monitor, action-range checks, per-step time budget (<10 ms) watchdog
```
- **Slot A (conservative, ~Jan 6):** V3 + W2 + W3 + W4 + W5 (+ W8 if promoted). This is the transfer-robust build.
- **Slot B (~Jan 9):** Slot A + W7 (only if W6 ≥ −1.5% *and* W7 promotes *and* the holdout one-shot is non-negative).
- **Holdout:** one pre-registered `conf-15 + audit-18` run of both slots. **Pick the final two by pooled paired holdout, not Public LB.**
- **Timeline:**
  - Dec 18: harness fixes and rungs.
  - Dec 19: Wave 1b.
  - Dec 20–28: overlays and `dev-29` / NF / TAIL runs.
  - Dec 29–Jan 2: holdout one-shot.
  - Jan 3–9: package and submit.
  - Jan 10–14: paper.

### 3.2 Paper (`SB26` track, due Jan 14): a negative-results and methodology paper, which is stronger than a leaderboard paper
**Working title:** *Lag-Honest Oracles and Exact-Parity Falsification: What Transfers in the Smart Buildings Challenge*
1. **Exact-parity replay harness.** 0.000000% NMBE, `max|Δr| = 1.7e-8` over 69,120 steps, so paired single-lever tests have zero model error.
2. **OA conservation theorem for occupied duty-cycling.** At the 308.15 K discharge cap, capacity-bound zones conserve outdoor-air heat under PWM. Only floor-flow zones can gain, and the pre-charge cost exceeds that gain: measured gas +3.0%, `P` 39× worse. A clean, mechanistic negative result.
3. **Look-ahead bias in occupancy oracles.** An oracle aligned to the scored interval overstates per-zone sensing value by about 2.4× (AM −3.85% of −6.55%). W6 supplies the lag-honest ceiling.
4. **Precision economics of departure trackers.** The comfort/energy ratio of ~100 implies a ≤ 1% break-even false-release rate, which explains why 99.2% precision scored +0.35%.
5. **Prior dependence and its fix.** NoFP +10.4%, and W2 online ID on generated tail buildings.
6. **Billing audit.** ASHP heat above 180 kW is unbilled: 755 steps, up to 722 kW, 21.7% of heat under a non-exploiting controller. We describe a guard-not-exploit policy.
7. **Citation hygiene (do this before submitting).** Read the full Rudra PDF. Its abstract (`0.0182 → 0.0160`) does not support the "−3.7% / 82.5% / 0.1%" claims we planned to compare against. Confirm the EDITH `0.00947` figure in a browser; OpenReview blocked automated fetch.

---

## Appendix A — what I ran
- `grep`/`sed` reads of the reward, occupancy, VAV, return-air and gateway source; `config.gin`; V3 `observer_v3.py` and `switched_mpc_v7.py`; Wave 1 `waterfall_policy.py` and `clairvoyant_probe.py`.
- `v3_census.json` summarised by a short `python3 -I` script (8 rows).
- Web: one search for the competition structure; abstract fetches of arXiv `2610.18511`, `2611.35718`, `2611.33656` and `2611.33946`. OpenReview `tbB7JrCJaq` could not be fetched.
- No simulator runs and no holdout files.

## Appendix B — Speed HPC Rules & Detached Cloud Compute Compliance (embed verbatim in any Wave 1b execution prompt)
- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute run while Speed `32/32` user CPUs are full, use our proven cloud-detached GCE launcher (`scripts/v4_stage4a/run_waterfall_gce.py`, `c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via `tenj-nat-router`, GCS `gs://tenj-c9778841-staging/`, periodic sync, unconditional `EXIT` + 3h watchdog VM self-delete). **NEVER use laptop-tethered Colab CLI sessions** for unattended jobs (`0` active Colab sessions, `1,776.96 CU` preserved).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: sweep via detached GCE / `sbatch`, sync verified weights/configs back locally, package clean offline Kaggle notebooks (`<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

## Appendix C — Sources checked online
- Organiser paper: https://arxiv.org/abs/2610.18511
- Rudra et al.: https://arxiv.org/abs/2611.35718
- Shieh & Fu: https://arxiv.org/abs/2611.33656
- Chen et al.: https://arxiv.org/abs/2611.33946
- NeurIPS 2026 competitions: https://blog.neurips.cc/2026/07/28/neurips-2026-competitions-announced/
