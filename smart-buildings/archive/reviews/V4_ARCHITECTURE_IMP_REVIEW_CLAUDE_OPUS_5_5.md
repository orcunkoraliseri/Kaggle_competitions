# V4 (`v8`) Clean-Sheet Architecture — Pre-Design IMP Review — Claude Opus 5.5 (repo-aware, read-only)

**Date:** 2026-12-17 (29 days to the `2027-01-15 23:59 UTC` deadline)
**Mode:** Read-only audit. No sim runs, no SSH/SLURM, no edits outside this file. Two < 1 s scripts read `reports/v2_diagnostics/reviewer_probe/v2_{bucket_audit,flow_probe}.json`. Every physics claim below cites the `sbsim` source.

---

## 0. Bottom Line

- **Verdict: `REVISE_PILLARS_FIRST`** (1–2 days, gated by a re-scoped Stage 4A). After that, build a **narrow physics OCP as a safety-shielded overlay on V3** in `src/sb_ctrl_v4/` (V3 is imported read-only and stays the fallback action). **No learned Slot B.**
- **Realistic Public LB: point `0.0094` (−6%), p10–p90 `0.0089 – 0.0100`.** The p90 is "V4 fails its gates and V3 stays in Slot A". Top 10% (`0.00897`) is reachable only in the p10 tail. Top 1% and #1 are not credible in 29 days unless `sbsim` hides a lever none of us has found.
- **The gap lives mostly in one place: the outdoor-air (OA) tax inside occupied heating.** In `O_on_heat`, OA load is **45–66% of gas** (flow probe). V3 pays it because it delivers heat at a mean **~30 °C discharge through a floor-flow air stream that is never switched off** (`O_off = 0`). The cap is 35 °C. The fix is pillar A2 done right, generalised to **"minimum-airflow 35 °C heating"**.
- **Kill or fold 4 of 6 pillars:** A5 (no COP arbitrage exists in `sbsim`), A6 (no time, high zero-shot risk), A4's lone-zone shedding (never optimal), and A3's tank drain and survival-curve parts (< 0.3% and zero expected value).
- **Two levers missing from the pillars:**
  1. **Holidays.** Comfort mode ignores US holidays but occupancy does not, so every episode has about one comfort-mode day with no occupants.
  2. **Unexplained comfort losses**, which the forensic JSON cannot currently size (see §2.1, flag F0).
- **One simulator bug to guard against, not exploit:** ASHP heat above 180 kW is delivered but not billed.

---

## 1. Verdict & LB Estimate

| Item | Value |
|---|---|
| Verdict | **`REVISE_PILLARS_FIRST`**, then `BUILD_HYBRID_OCP` as a V3-shielded overlay |
| Can V4 cut −8% to −16% in 29 days without overfitting? | **−8% is a stretch target. −16% is not realistic.** The physics ceiling for the levers I can verify is about −12% to −18% on the dev bank. Capturing 40–60% of it, with a comfort-safety haircut, gives −5% to −10%. |
| Point estimate | **`0.0094`** (−6%) |
| p10 / p50 / p90 | **`0.0089` / `0.0094` / `0.0100`** |
| Biggest risk | Comfort-trough misprediction during duty-cycling. A systematic 0.1 K undershoot across occupied zones costs `0.012`/step, about **10.9 kW gas-equivalent per AHU**, which is more than the whole lever saves. This is how V2 `pulse_coast` (+11–24%) and V3 `L1_wake` (+5.9–7.2%) died. |
| Why "clean-sheet" is the wrong framing | A full rewrite in 29 days puts the 0.01000 baseline at risk for nothing. Every lever below is an **override** with a provable "fall back to V3's action" branch. |

---

## 2. Physics & Headroom Budget

### 2.1 Dossier verification (each claim against `sbsim` source)

| # | Dossier claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Comfort is an occupancy-weighted average; even 1 occupant carries 100% of the 0.6 | **True per realization; misleading in expectation.** With `min_productivity = 0`, `p = −Σ occ_z·shortfall_z / Σ occ_z`. By zone symmetry, **E[weight of zone j] = 1/V at every hour**, so starting one zone late saves nothing in expectation. It only adds variance, which peaks early in the morning and near the end of the day. | `reward/setpoint_energy_carbon_regret.py:216-221`; `reward/base_setpoint_energy_carbon_reward.py:37-67, 69-~125`; `config.gin:281-283` (`min_productivity_personhour_usd = 0.0`) |
| 2 | Marginal rates `0.0011/kW_g`, `0.0022/kW_e` (K=1) | **Verified.** Energy and carbon are each normalised by the *combined* elec+gas maximum. Carbon dominates the gas term (`0.00081` of the `0.0011`). | `setpoint_energy_carbon_regret.py:297-313, 333-342` |
| 3 | AHU OFF ⇒ zero flow, zero pressure, **zero OA** | **Verified.** OFF returns `air_flow_rate = 0` and `static_pressure = 0`, so VAV flow floors at `1e-5` m³/s and reheat is about 0.4 W. **The reward has no ventilation/IAQ term**, so occupied AHU-OFF is legal but physically unrealistic (see §5, paper-track note). | `simulator/air_handler.py:206-210, 228-231`; `simulator/vav.py:265-290` |
| 4 | Mandatory ≥ 30% OA when ON | **Verified** (`recirculation` clamped to `max_recirculation = 0.7`). | `air_handler.py:200-203`; `config.gin:164` |
| 5 | AHU can heat | **False, and the dossier doesn't claim it, but the design depends on it.** The AHU only cools (`supply = setpoint if mixed > setpoint and ON else mixed`). All heating is VAV reheat, capped at `T_dis ≤ 308.15 K`. | `air_handler.py:271-290, 347-364`; `vav.py:316-373` |
| 6 | Floor flow `Q_v = d·Q_max·√(P/2000)` | **Verified.** At `d=0.1`, `P=200 Pa`, `Q_max=2.0`: **0.0632 m³/s per VAV**, i.e. air conductance **G = 76 W/K**. Capacity at 35 °C ≈ **1.07 kW per VAV**. OA tax at the floor ≈ **22.9 W/K × (T_z − T_out)** per VAV. | `vav.py:265-290`; `config.gin:152, 162-163` |
| 7 | Fan power | `Q·P/η` (supply) plus `Q·(1−r)·P/η` (exhaust), η = 0.9. At the floor across 10 VAVs this is about 0.18 kW. **Fan is a rounding error in heating; OA is not.** | `air_handler.py:366-397`; `config.gin:149` |
| 8 | Boiler burner fires to `T_hw_sp` even when HWS=OFF | **Verified** (`apply_heat_draw` never reads `run_command`). | `simulator/boiler.py:138-180` |
| 9 | "Boiler ramp 0.5 K/min is a multi-AHU bottleneck" | **False.** `max_rate = max(coil_heat_w,0) + loss + C·rate/60`, so **the burner always covers the coil draw**. The ramp only limits *raising the setpoint*. There is no bottleneck for synchronised AHUs on boiler buildings. | `boiler.py:175-176` |
| 10 | Tank standing loss 6.25 W/K | **Verified**: 2π·2/(ln(0.56/0.5)/0.067 + 1/(5.6·0.56)) = 6.25 W/K. At 340 K vs 10 °C this is about 0.37 kW, which explains `U_off` (1.3–2.2 kW gas incl. recharge). | `boiler.py:45-50, 314-362` |
| 11 | ASHP 180 kW, `COP = clip(3.2 + 0.05(T−7), 1, 5)` | **Verified, plus a bug.** Supply water is *always* at setpoint (no tank), but billing is `min(required, 180 kW)/COP`. **Coil heat above 180 kW is delivered and never billed.** | `simulator/air_source_heat_pump.py:122-125, 151-160, 196-205` |
| 12 | Zone temperature in the reward | **Mean of air CVs only.** The slab node is excluded, so **every duty-cycle air swing is fully visible to the comfort term**. | `simulator/building.py:1069-1081, 1083-1093` |
| 13 | Occupancy | **Verified, with sharper numbers.** `p_arrival = p_departure = 1/36` per step. **`work_occupancy = 2` per zone** (`= 1` in `building_train_4`). Hard departure at 19:00. **Departed occupants cannot re-arrive** (arrivals only fire in hours 6–12). Comfort hours are 06–19 in every training config. | `simulator/randomized_arrival_departure_occupancy.py:104-110, 141, 155`; `config.gin:124-125, 257-262` |
| 14 | Holidays | **New finding.** Occupancy uses `holidays.US()`, but `SetpointSchedule.is_comfort_mode` only excludes `self.holidays`, which defaults to empty and is not set in any config. **On a US holiday, comfort mode (and the 10 W/m² gains) is ON with zero occupants.** | `utils/conversion_utils.py:59-66`; `simulator/setpoint_schedule.py:44, 67, 90-95` |
| 15 | Observation | Building-total `num_occupants`, `comfort_mode_now/soon`, and hour-of-day/day-of-week sinusoids. **No absolute date**, so holidays must be *detected*, not looked up. | `src/sb_ctrl/io.py:205-208` |

**F0 — the forensic basis does not reconcile. Fix it before using it to rank levers.** Reconstructing the per-step loss from `v2_bucket_audit.json` as `Σ(−0.6p + 0.2c + 0.2e)/N` gives `0.00090` for `b8/atlanta_1`, but the dossier's MAE is `0.00428`. The ratio is 4.3–4.9× and **not constant** across scenarios. Energy-bucket shares agree with the dossier table to within 1 pp (`U_precond` 29.3 vs 29.9%, `O_on_heat` 54.5 vs 54.6%). The **comfort shares do not**: Denver comes out at 22.5% from the JSON vs 8.8% in the table, Singapore 15.5% vs 5.8%. So the energy levers below are robust, but **the size of the involuntary-comfort lever is unknown, somewhere between 2% and 22% of score**. Stage 4A item 0 fixes this.

### 2.2 Where V3's loss sits (dev bank, shares from the bucket JSON)

| Scenario | `O_on_heat` (gas kW / OA kW) | `U_precond` (gas / OA) | `C_empty_on` | `U_off` | VAVs at min damper (heating) | Mean T_dis |
|---|---|---|---|---|---|---|
| b8/atlanta_1 | 54.5% (26.9 / 12.4) | 29.3% (141 / 29) | **4.2%** | 6.4% | 74.8% | 29.6 °C |
| b8/fairbanks_8 | 64.8% (110.6 / 50.2) | 30.5% (267 / 87) | **2.1%** | 1.8% | 44.7% | 31.6 °C |
| b2/fairbanks_2 | 68.6% (155.3 / 102.8) | 27.4% (282 / 106) | **2.3%** | 1.1% | 53.6% | 30.2 °C |
| b5/denver_3 | 73.2% (65.4 / 29.0) | 13.4% | 0.1% | 2.4% | — | — |
| b2/phoenix_6 | `O_on_cool` 85.6% | 12.8% | 1.6% | 0.0% | 16.7% (cool) | — |
| b5/singapore_4 | `O_on_cool` 89.1% | 8.4% | 2.5% | 0.0% | 10.4% (cool) | — |

By absolute loss (dossier MAE), the two Fairbanks scenarios carry about 60% of the dev-bank total. **Heating levers dominate the LB average.**

### 2.3 Lever budget (my first-principles numbers)

Ceilings use bucket means: zone heat ≈ reheat − OA, and ideal OA = zone heat × 0.3(T_z − T_out)/(35 − T_z). Using means *overstates* the ceiling a little, because need and cold weather are correlated.

| Lever | Mechanism (`sbsim`-exact) | Dev-bank ceiling (% of scenario score) | Realistic capture | **LB effect** |
|---|---|---|---|---|
| **L1 Min-airflow 35 °C heating** (A2 done right) | Deliver each zone's heat at `T_dis = 308.15 K`. (a) Above-floor VAVs: cut damper, raise valve. (b) Below-floor need: **AHU-level duty cycle** so the floor-flow OA tax is paid only for fraction f of the time. | atlanta **15.7%**, fairbanks_8 **5.9%**, fairbanks_2 **24.0%**. The (a)-only part, with no OFF, is 3.0 / 3.8 / 5.6%. | 40–60% | **−3% to −7%** |
| **L2 Holiday detection** (new) | `C_empty_on + C_empty_off` = 176–177 steps ≈ one holiday (156 comfort steps) + ~21 workday first steps; Singapore has 331 (two holidays). **Control case: Denver's window has no holiday, and its `C_empty_on` is only 21 steps (0.1%).** So V3 runs the AHU for about 35–40 steps on each holiday. Use a Bayesian zero-arrival test instead of V3's fixed `morning_start + 1.75 h` (`src/sb_ctrl/observer.py:460-467`). | 0.1–4.2% (mean ≈ 2%) | 40–70% | **−0.5% to −1.5%** |
| **L3 Morning latest-start** (A3, narrowed) | Precondition OA share is already near the 35 °C ideal (atlanta 20.5% vs ~18% ideal; fairbanks 32–38% vs ~33–35%). **Only timing is avoidable**, not the efficiency of re-warming. | 1.5–4.5% of heating score (5–15% of `U_precond`) | 30–50% | **−0.5% to −1.5%** |
| **L4 Terminal coast to 19:00** (part of L1's horizon) | P(building occupied at 18:30) ≈ 1 for 2V ≥ 20 occupants, so pre-charge perimeter zones and run AHU-OFF for the last 6–9 steps. | 1–2.5% of heating score | 40–60% | **−0.3% to −1%** |
| **L5 σ-calibrated margins + 1.0× weights** (A4, narrowed) | Newsvendor: zone energy ≈ 83 W/K vs comfort ≈ 10.9 kW-gas/K gives **optimal margin ≈ 2.4σ** of the 1–2-step prediction error. Shrink σ, not the safety factor. | 1–3% | 50% | **−0.5% to −1.5%** |
| **L6 Unexplained comfort losses** (new, size unknown, F0) | Comfort loss is about 10–14% in Phoenix/Singapore/Fairbanks_2/Denver *if* the JSON comfort share is right. Never voluntary, since the exchange rate makes trading comfort for energy irrational, so it comes from prediction error or morning misses. | 0.5–7% | 30% | **0% to −2%** |
| A5 Pre-cool / thermal battery | Cooling COP is a **constant 3.5** (`air_handler.py:347-364`), so there is **no thermodynamic arbitrage**. Only the TOU (16→20 c, +25%) and carbon (+19%) spread remains, minus storage loss. | ≤ 1% (cooling only) | — | **KILL** (fold "float to band edge" into L5) |
| Tank drain / `T_hw_sp → 310 K` | Loss is 6.25 W/K, the tank cools only by its own loss (0.2 K/h), and the burner re-covers any draw. | < 0.3% | — | **KILL** |

**Total realistic: about −5% to −12% if executed cleanly. The point estimate is −6% after execution risk.**

### 2.4 Explicit test: is `O_off > 0` worth −5% to −12%, or does slab/wall rebound eat it?

**Rebound is a 5–15% haircut, not a killer. Comfort-trough risk is the killer.** For a typical b8 zone (~150 m²):

- Air node `C_air ≈ 543 kJ/K`, slab coupling `5 W/m²K × 150 = 750 W/K`, so **τ_air ≈ 12 min**. In one 5-min step the air closes about 35% of the gap to the slab.
- ON at floor flow and 35 °C: quasi-steady air-over-slab offset ≈ `76·14/(750+76) ≈ 1.3 K`. At f = ½ the air swings about 0.3–0.45 K peak to peak. At f = ⅓ it swings about 0.5–1.2 K, depending on how much charge the ON step carries.
- The trough must stay ≥ `294 K + m`, so mean air rises by about half the swing (+0.15–0.6 K). Cost: perimeter UA ≈ facade 36 m² × U 1.18–2.08 ≈ 42–75 W/K, i.e. **+6–45 W per perimeter zone**. Core zones run on internal gains and lose almost nothing.
- Saving: the floor-flow OA tax × (1 − f). At f = ½ that is **130 W per VAV (Atlanta, ΔT ≈ 11 K)** and **350 W per VAV (Fairbanks, ΔT ≈ 31 K)**.
- In a linear RC system, conduction losses depend on *mean* temperatures, so rebound only costs the rise in mean temperature, not the cycling itself. **The net is +85–95% of gross.**

**Why V2 `pulse_coast` regressed:** it charged *deep* (0.35–0.55 of the 3 K band, i.e. 1–1.65 K) at 250–350 Pa. That pushes about **5 MJ per zone into the slab** and raises building mean temperature by about 1 K. That is the wrong regime. **Duty-cycling must be shallow (1–2 step period), at 200 Pa, with a model-checked trough.**

### 2.5 Explicit test: how much of the 24–31% `U_precond` is avoidable?

**About 85–95% of it is physically unavoidable.** The night float already "saved" that energy by letting the mass cool, and recovery at 35 °C already runs near the minimum OA ratio. Recovery efficiency per unit heat is `(35 − T_z)/(35 − T_mix)` regardless of flow, and *better* when zones are colder. So:

- **Higher-flow, shorter recovery** changes the OA ratio by nothing and adds fan power (∝ Q³). Use it only to buy a later start.
- **Avoidable = extra envelope loss from reaching 294 K early, plus overshoot.** That is 5–15% of `U_precond`, or 1.5–4.5% of heating score. It must be measured with a privileged in-sim oracle (P4, §4).
- **Zone-level "start late" has zero expected value** (E[weight] = 1/V, §2.1 #1), and the building-level first arrival is near-certain within 1–2 steps of 06:00: P(none in the first step) = (35/36)^(2V), which is 0.18 at V = 30. So **every zone must be in band at `morning_start_hour`**. The only freedom is *when* to start the ramp.

### 2.6 Levers not in the pillars

1. **Holiday detection (L2).** See §2.1 #14 and §2.3. A sequential test fires after k* = ln(α)/(N·ln(35/36)) steps of zero arrivals, where N is the expected occupants (~1–2 × V). For a false-alarm rate α = 10⁻³/day: **N = 60 → 5 steps (25 min), N = 20 → 13 steps, N = 10 → 25 steps.** V3 uses a fixed 21 steps, which is too slow for big buildings and slightly too fast for `work_occupancy = 1` buildings. A false alarm is catastrophic (one occupant, 100% weight, cold zone), so keep α strict and let the AHU restart on the first arrival.
2. **Afternoon "empty rooms" (value of information to measure, not to build yet).** Departed occupants never return the same day (§2.1 #13), so a zone emptied after 13:00 stays empty. About 40% of zone-hours in 13–19 are empty (P = (1 − (35/36)^k)² per zone). Detecting it means spotting a 140 W step, about 0.17 K quasi-steady, from zone temperatures. The SNR is marginal, and a false "empty" late in the day hits a 20–50% occupant weight. **Measure the oracle ceiling (P6). Build only if ≥ 3%.**
3. **ASHP unbilled heat (§2.1 #11). Guard it, don't exploit it.** Duty-cycle bursts in large ASHP buildings in deep cold can cross 180 kW and pick up free heat. That inflates dev scores, invites an organiser patch, and fails the owner's own Paper `10J` anti-reward-hacking standard. Add a **billing-parity monitor** (delivered vs billed) and a **phase-stagger** across AHUs so total reheat stays ≤ 180 kW.
4. **Heating-mode recirculation.** Any heating step with r < 0.70 when T_out < T_ret, and no zone needing economizer cooling, is pure waste. Assert it in 4A.
5. **Close reheat valves whenever the AHU is OFF.** Otherwise there is phantom HWS flow and pump power (`simulator_flexible_floor_plan.py:341-342`). Trivial.

---

## 3. Pillar-by-Pillar `KEEP` / `MODIFY` / `KILL`

| Pillar | Call | #1 hidden bug / zero-shot failure | Exact fix |
|---|---|---|---|
| **A1** 3-timescale online ID | **MODIFY** (it enables L1/L3/L5; it is not a lever by itself) | **Identifiability under closed loop.** HVAC heat is collinear with T_out, so RLS confuses UA with gains. Also, `floor_plan`/`zone_map` may be omitted, which makes C_air unknown. | Fix the *structure* from `sbsim` (air node + slab node at k/z = 5 W/m²K + one slow wall node for perimeter zones). Identify **time constants and ratios** rather than absolute capacities. Use **nights and weekends (AHU OFF, standby gains only) as free-response identification windows**: clean exponential decay gives τ_slab and UA directly. Bound parameters and fail closed to V3's ObserverV2. Gate on 1- and 2-step air prediction σ ≤ 0.05 K (needed for L1) and on 12–60 h Monday-morning prediction error, ASHRAE G14-style. |
| **A2** Occupied switched MPC / PWM | **KEEP, upgraded to L1** (the #1 lever) | (i) **The swing is visible to the reward** (air-only CVs, `building.py:1069-1081`). (ii) **1-step action lag**, so the trough arrives one step later than a naive check expects. (iii) **ASHP > 180 kW bursts** hit the billing bug. (iv) **Interior zones drift up during OFF** (10 W/m² + people). | **Trough-constrained pattern enumeration per AHU.** Use H = 6, prune with min-ON = min-OFF = 1, giving ≤ 21 patterns. For each pattern, solve per-zone damper/valve **in closed form** (linear 2-node model) so that predicted air stays ≥ 294 + m_z at *every* step, including the lagged one. Score with the exact reward marginals. Apply the first step and recede. **Enable only** when occupied, heating, and floor capacity at 35 °C exceeds the zone need. Stagger phases across AHUs on ASHP buildings. Interior zones can float to 297 − m. Runtime: about 1 ms/step in numpy. |
| **A3** Full-day OCP, survival, barrier, tank drain | **MODIFY → L3 + L4 only** | V3 `L1_wake` failed on slow-wall under-prediction (+3.8 K morning tails). The "hard ≤ 3.5 K barrier" is wrong by an order of magnitude: the barrier must be **0 K deficit during occupancy**. | **Morning:** a once-per-day bisection on start time using A1's slow model with a lower-confidence bound, plus closed-loop catch-up at max useful flow. **Evening:** a terminal condition at 19:00 inside A2's horizon. **KILL** the tank drain (< 0.3%) and the survival-probability term (zero expected value). |
| **A4** Exact soft-ℓ₁, 1.0× weights, zero margin | **MODIFY → L5** | **Lone-zone shedding never triggers.** It needs one zone's marginal energy above `0.012/K` ≈ 10.9 kW-gas/K, but a zone costs about 0.08 kW/K. "Zero margin" without a better σ is a comfort blowup. | Keep the exact soft-ℓ₁ cost (it is cheap). Set the margin to `m_z = z·σ̂_z` with z ≈ 2.4, where σ̂ is the online-tracked 1–2-step residual. Move toward 1.0× weights only as σ̂ falls. Fold in "float to the band edge in cooling". |
| **A5** Full-deadband pre-cool / arbitrage | **KILL** | Constant COP 3.5 means no arbitrage. Storage loss eats the 19–25% TOU/carbon spread. Regression risk in hot climates. | Only "hold cooling zones at 297 − m instead of mid-band" survives, inside L5. |
| **A6** Learned / differentiable Slot B | **KILL** for this deadline | Procedural-to-hidden distribution shift, plus −42 °C zero-shot risk, plus 29 days of time cost. The lever is structural (an OFF state), not a residual a learner would find. | Slot B = **V3** (or a conservative V4 variant, §5). Keep the GPU/Colab budget for the paper's ablations, not the LB. |

---

## 4. Stage 4A Specification (≤ 1 day wall-clock on Speed `ps`, falsification-first)

**Principle: no surrogate oracle.** V3's `oracle_v3_surrogate.py` had a +21% baseline bias and invalid counterfactuals. **`sbsim` itself is the oracle:** run *privileged* prototypes in the real simulator. Each ceiling is then exact by construction, so no 1:1 parity test is needed. Use `tune_fast` (6 dev scenarios) + `proc/b8_fai_m18k`. **Never `conf-15` / `audit-18`.**

**4A-0 Reconcile the ledger (local, < 30 s unit test plus 1 Speed run).** Log `normalized_productivity_regret`, `normalized_energy_cost` and `normalized_carbon_emission` *straight from `RewardResponse`* every step, and assert `Σ = episode score` to 1e-6. Re-derive every bucket from this ledger. **This resolves F0 and sizes L6.**

**4A-1 V3 step-level instrumentation (same runs).** Log per AHU: on/off, P, r, T_mix, flow. Per VAV: damper, valve, **flow-weighted T_dis**, reheat W, OA W, floor-OA W. Per zone: T_air, plus true occupancy (diagnostic only). Per plant: burner/tank, **ASHP delivered vs billed**. Also a holiday flag and per zone-hour comfort loss. Outputs:
- the T_dis histogram;
- the fraction of heating steps with r < 0.70;
- comfort loss by hour-of-day × zone;
- `C_empty_on` broken down into holiday vs first-step vs post-departure.

**4A-2 Privileged prototypes in real `sbsim`.** Each is V3 + one override. Simulator state is cloned with `copy.deepcopy` for lookahead, so RNG and occupancy are privileged; that is deliberate, because these are ceilings.

| ID | Prototype | Measures | Kill rule (vs V3 on the same scenarios) |
|---|---|---|---|
| P1 | V3 + T_dis-max re-allocation on above-floor VAVs (no OFF, **non-privileged**) | The safe floor of L1 | — (informational) |
| P2 | P1 + duty-cycle via sim-cloned lookahead (H = 3, 8 shared patterns, only in `O_on_heat` steps, reject any pattern with a deficit) | **L1 ceiling** | < 2% mean → KILL L1(b); ≥ 4% → GO |
| P3 | V3 + true-calendar holidays | L2 ceiling | < 0.5% → drop L2 |
| P4 | V3 + latest-start via sim-cloned bisection (all zones ≥ 294.0 at 06:00) | L3 ceiling | < 1% → keep V3 morning |
| P5 | V3 + earliest terminal OFF via sim clone (all occupied zones ≥ 294 until 19:00) | L4 ceiling | < 0.5% → drop L4 |
| P6 | V3 + true per-zone occupancy (zones dropped from constraints once empty after 13:00) | "Empty rooms" value of information | < 3% → never build detection |

**Hard gates for every prototype:** 0.00% steps > 5 K; no zone-step below 294 K while occupied that V3 did not also have (P2/P4/P5 by construction).

**Compute.** About 49 ms per sim step on Speed. P2 costs about 2,900 steps × 24 lookahead steps, roughly 1.5–2 h per scenario including deepcopy. That is 7 scenarios × 6 prototypes ≈ 42 jobs, run as **`sbatch --array=…%32`**, `-p ps -t 7-00:00:00`, `-J sb_v4a`, `umask 077`, with BLAS threads pinned to 1, an explicit `--mem`, and caches in `$SLURM_TMPDIR` behind a `trap` cleanup. Check `squeue -u $USER -t R,PD` first and keep shared CPUs ≤ 32. One background watcher ends on the terminal `sacct`. **About 4–6 h wall-clock.** Locally, only edits and < 30 s parity checks.

**Decision on Dec 19:** freeze V4 scope to the levers whose privileged ceilings passed. Rank them by **ceiling × (1 − comfort risk)**, not by ceiling alone.

---

## 5. 29-Day Gated Plan & 2-Slot Portfolio

| Dates | Stage | Deliverable | Gate to advance |
|---|---|---|---|
| Dec 17–19 | **4A** | Ledger, instrumentation, P1–P6 (§4) | Ledger reconciles to 1e-6. Scope frozen by kill rules. |
| Dec 19–25 | **4B — Core** | `src/sb_ctrl_v4/`: (i) A1-lite model with night free-response ID; (ii) L1 engine (T_dis-max + trough-constrained enumeration); (iii) L2 sequential holiday test; (iv) **shield**: any V4 action whose predicted trough < 294 + m, or whose model σ̂ is above its gate, reverts to V3's action. Unit tests: action-spec validity, dynamic (K, V), missing `floor_plan`, ASHP stagger, < 20 ms/step worst case. | `tune_fast` mean ≤ −3% vs V3, with 0.00% > 5 K and comfort loss no worse than V3 |
| Dec 26–30 | **4C — Timing & margins** | L3 morning bisection, L4 terminal coast, L5 σ-margins. **Morris screening** over ≤ 8 knobs (r = 10 → 90 configs × 6 scenarios ≈ 2 h on 32 CPUs), then **QMC-GP** refinement on survivors (≤ 64 configs). | `tune_fast` ≤ −5%. No knob sitting at the edge of its range. |
| Dec 31 – Jan 3 | **4D — Robustness** | `dev-30` plus procedural stress: −42/−57 °C, `curtain_wall`/`light_steel_frame`, ASHP, K/V extremes, omitted `floor_plan`/`zone_map`, shifted schedules, `work_occupancy = 1`. Kaggle-like full run (< 2 h target). **Then the one-shot `conf-15`.** | `dev-30` ≤ −4%. Stress set 0.00% > 5 K. `conf-15` not worse than V3. |
| Jan 4–6 | **4E — Ship** | One-shot `audit-18` → package the offline notebook → **Slot A submission** | `audit-18` ≤ V3 |
| Jan 7–10 | Readback | Public LB check. **At most one** pre-registered correction (margin z only). | — |
| Jan 11–15 | Buffer | Final slot selection | — |

**Portfolio:**
- **Slot A = V4** (shielded overlay, levers that passed 4A).
- **Slot B = V3 `d08_g100_L5s2_253` (LB 0.01000) as zero-shot insurance.** Replace it with a **V4-conservative** variant (z = 3, duty-cycle disabled below −30 °C, L4 off) only if that variant beats V3 on all of `dev-30`, `conf-15` and `audit-18` with 0.00% > 5 K.
- No learned Slot B.

**Paper-track note** (the $15k OpenReview track, aligned with the owner's `10J` discipline):
- Occupied AHU-OFF gives **zero ventilation**, which ASHRAE 62.1 would forbid. It wins only because the reward has no IAQ term.
- Report V4 **with and without** a minimum-occupied-OA constraint as a headline ablation.
- Disclose the ASHP billing guard and the holiday/comfort-mode mismatch as simulator findings.

That is a cleaner contribution ("What the reward actually rewards, measured with privileged in-sim ceilings") than another LB-only controller.

---

### Appendix — what I ran

- `mdmap.py outline` on the prompt. Targeted `grep`/`sed` reads of the `sbsim` reward, AHU, VAV, boiler, ASHP, HWS, building, occupancy, schedule and `config.gin` files, plus V3/V6 `switched_mpc*.py`, `observer.py` and `io.py`. No file was read in full.
- Two read-only Python summaries of the probe JSONs. The bucket shares and the L1 ceiling table above come from them. Floor G = 76.2 W/K; capacity at 35 °C = 1,067 W; floor OA = 22.9 W/K per VAV.
- No simulator, Speed, SSH or Kaggle calls. No edits outside this file.
