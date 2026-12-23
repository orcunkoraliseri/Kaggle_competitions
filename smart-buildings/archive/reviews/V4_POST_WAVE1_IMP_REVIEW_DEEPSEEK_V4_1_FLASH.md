# V4 (`v8`) Post-Stage-4A.1 Wave 1 — Independent Forensic IMP Review

**Model:** `DeepSeek V4.1 Flash` (repo-aware read-only audit mode)  
**Date:** `2026-12-17`  
**Scope:** Read-only audit of `reports/v4_stage4a/`, `src/sb_ctrl_v3/`, `src/sb_ctrl/`, and `data/raw/smart_buildings/smart_control/`. No files under `src/`, `scripts/`, `reports/`, `submissions/`, `KAGGLE_PUSH*/`, `PROJECT_BOARD.md`, or `data/raw/` were edited. `conf-15`, `audit-18`, and `reports/holdout/` were not inspected. No SSH/SLURM/GCE jobs were launched.

---

## 1. Executive Verdict

### Verdict: **`TARGET_0092_0094_ROBUST_TRANSFER_PLUS_TOMOGRAPHY`** — with a brutal caveat

**Conditional GO for one Wave 1b gate run, NO-GO on `TARGET_SUB_0090_CLEAN_ARCHITECTURE`, and NO-GO on chasing `#1 = 0.00814` from shipped-`sbsim` legal physics.**

The honest legal zero-exploit target from `L0_V3 = 0.01000` is:

- **Central estimate:** **`0.0094–0.0096`** (`-4%` to `-6%` vs V3) on the currently observed mix, matching published strong Round 1/2 controllers (`EDITH 0.00947`, `Shieh & Fu 0.00961`, `Rudra et al. 0.00968`).
- **Optimistic tail if unseen-building transfer fixes land cleanly:** **`0.0090–0.0093`** (`-7%` to `-10%`).
- **Sub-`0.0088` (`Top 5%` = `0.00877`, `#1 = 0.00814`):** not supported by any verified legal physics lever in `sbsim`; `< 5%` probability from clean physics, likely driven by hidden-set composition/OOD transfer failures or non-physics leaderboard contamination (including possible exploitation of the ASHP `180 kW` uncoupled-heat bug, which we must not use).

The key reason is quantitative, not rhetorical: on `tune_fast-6`, V3's score-weighted MAE is dominated by **energy/carbon (`92%–99%` of MAE on 5 of 6 scenarios)**, and V3 is already at the physical actuator floors on the dominant cold/hot scenarios (`P_stat=200 Pa`, `rec=0.70`, `fight=0`, `35 °C` discharge cap, `(2-r)` fan billing, `C_kink` cap). The **complete measured legal-oracle stack** — omniscient per-zone occupancy release + deep-cold start-late + boiler tank drain — is only **`≈ -4.0%` to `-5.0%`** on `tune_fast-6`, not `-10.3%` to `-18.6%`.

---

## 2. Audit Verification of the Wave 1 Evidence Base

### 2.1 What Is Trustworthy

- **Tier-1 parity is real and exceptionally strong:** `reports/v4_stage4a/tier1_summary.md:3-19` shows `PASS 8/8`, `max |Δr| = 1.700e-08`, `|NMBE_elec| = 0.000000%`, `|NMBE_gas| = 0.000000%`, `CV(RMSE) <= 0.00001%` over `8 × 8,640 = 69,120` steps. This validates the exact-billing evaluator used for all subsequent counterfactual reasoning.
- **The 2-day V3 actuator X-ray is consistent with the source code:** `wave1_forensic_autopsy.md:53-58` matches `v3_census.json` regret shares and the code in `src/sb_ctrl_v3/switched_mpc_v7.py:602-711`.
- **The isolated local falsification lab (`52` rollouts) is the cleanest evidence:** Wave 2.1 table (`wave1_forensic_autopsy.md:41-51`) correctly kills occupied heating/cooling PWM, `1.0×/0 mK` frontier weights, cooling start-late, and high `T_hw=348 K`.

### 2.2 Audit Bugs / Weak Claims in the Current Wave 1 Reporting

These matter because they affect how much headroom we believe exists:

1. **Cumulative `L1..L5` table is poisoned and should not be used for headroom budgeting.**
   - `wave1_forensic_autopsy.md:13-24` correctly identifies four bugs in `waterfall_policy.py`. The headline `L1b_OmniDep` deltas (`-7.78%` atlanta, `-6.58%` denver, `-3.24%` fairbanks_2, `-3.15%` fairbanks_8) are **relative to the broken `L1_StartLate_Full` rung**, which itself regressed `+3.36%..+6.69%` on five scenarios (`oracle_bound.md:40-47`).
   - Against clean `L0_V3`, the cumulative table shows `L1b_OmniDep` at `+2.18%` on `fairbanks_8` and `+3.45%` on `fairbanks_2`. That does **not** mean OmniDep hurts; it means the `+5.33%` L1 bug was not cancelled by the `-3.15%` OmniDep increment. Clean isolated numbers must be used instead.
2. **The isolated `OmniDep_Full = -6.55%` (atlanta_1 5-day) is an oracle ceiling with only a `-2.1 K` pad.**
   - `waterfall_policy.py:893-897` sets `dep_pad = 2.1` for empty zones and `1.8` for warm standby (`:905`). It does not test the full wide standby band described for Rudra et al., and it only shuts an AHU off if all its zones are empty and `min(T_air) >= c_lo - 2.0` (`waterfall_policy.py:1122-1135`).
3. **The Wave 1 causal tomography result is not a fair test of Rudra et al.'s algorithm.**
   - `waterfall_policy.py:370-405` uses only a **single-step** residual proxy (`self.obs3r3c.last_innov_wm2 * est_area_m2`), restricted to `cont_hour >= 14.5`, small/medium rooms (`area <= 85 m²`), with a hard `drop_w < -55 W` and `innov_w < -30 W` rule. It does **not** implement the 5-step matched filter `[-1.08, +0.47, +0.24, +0.12, +0.08]` occupant units, does not compensate airflow-weighted `T_ret` cross-talk, and uses a hard `-0.9 K` pad (`dep_pad = 0.9`) rather than continuous Bayes comfort weights.
   - Therefore the `96.3%` precision / `12.5%` recall result is a **valid negative result for that particular heuristic**, not a falsification of matched-filter tomography.

### 2.3 Source-Code Verification of the Key Physics Constraints

- **Reward weight and normalization:**
  - `setpoint_energy_carbon_regret.py:199-221`: productivity regret is zero when `total_occupancy == 0`; otherwise normalized by occupancy-weighted shortfall.
  - `base_setpoint_energy_carbon_reward.py:106-118`: comfort shortfall is linear `dev/5 K` for `dev <= 5 K` and unbounded quadratic `1+((dev-5)/5)^2` above `5 K`.
  - `setpoint_energy_carbon_regret.py:229-311`: both electricity and gas cost/carbon use **shared denominators** `max_electricity_rate*price(h) + max_natural_gas_rate*gas_price(m)` and `max_electricity_rate*c_e(h) + max_natural_gas_rate*c_g`; the energy and carbon terms are **not clipped**, and final reward is weighted `0.6 p - 0.2 c - 0.2 e` (`:333-344`).
  - `energy_scale.py:43-44`: `C_ELECTRICITY_PER_AHU = 80,000 W`, `C_NATURAL_GAS_PER_AHU = 205,000 W`.
  - Exact marginal normalized weights at noon (`K=3`) computed from these formulas: `λ_e = 7.79e-7 /W/AHU`, `λ_g = 3.46e-7 /W/AHU`; gas per Watt costs ~`0.445×` electricity per Watt, but gas average power can be `5–10×` electricity power in cold buildings. This is why `v3_census.json` shows gas-carbon term dominating Fairbanks/Atlanta/Denver while electricity cost dominates Phoenix/Singapore.
- **Air handler physics:** `air_handler.py:199-203` clamps recirculation to `[0, 0.70]`; `:227-231` floors running static pressure at `200 Pa`; `:257-289` supply air is `min(T_mix, T_sa_sp)` and **only cools** (never heats); `:366-399` bills intake + exhaust fan `Q*P/0.9 * (2-r)`; `:325-364` bills chiller thermal `Q*ρ*cp*(T_mix-T_sa)/3.5`.
- **VAV physics:** `vav.py:279-290` flow demand `= d * Q_max * sqrt(P/2000)`; `:454-496` damper floor `0.10` applies while AHU is on; `:316-373` reheat effectiveness is capped by `min(1, Cw/Ca, (308.15-T_sa)/(T_hw-T_sa))`; `:375-395` reheat heat equals `eff*C_air*flow*(T_hw-T_sa)`. There is no free-heat path in the coil accounting.
- **Hydronic/boiler physics:** `hot_water_system.py:332-364` flow uses header resistance `R_hdr`; `:291-293` pump power; `boiler.py:138-179` energy-balanced tank and `:253-271` billed burner heat = coil draw + tank standing loss + tank charging; `pump.py:73-88` pump electrical power; `air_source_heat_pump.py:151-205` dynamic COP and the `min(required, 180 kW)` billing cap while `simulator_flexible_floor_plan.py` delivers uncapped coil heat — the known ASHP `180 kW` bug (explicitly forbidden to exploit).
- **Occupancy/thermal timing:** `simulator_flexible_floor_plan.py:442-464` injects `70 W` per occupant into the occupied zone; `simulator_building.py:320-329` reports `num_occupants` over `[t-5m, t]`; `environment.py:1337-1350` exposes raw count because `occupancy_normalization_constant` is read as `0.0`; `simulator_flexible_floor_plan.py:533-534` increments timestamp after the PDE solve; `environment.py:1710-1725` computes reward after `wait_time()` at the advanced timestamp with occupancy over `[t+5m, t+10m)` (`simulator_flexible_floor_plan.py:658-669`). This is the exact `+1`/`+2` lag structure behind the `70 W` tomography signature.

---

## 3. Solving the `0.01000 -> 0.00814` Paradox

### 3.1 Score-Weighted Anatomy of V3

From `reports/v4_stage4a/v3_census.json` and `waterfall_cache/L0_V3/*.json`, using `tune_fast-6` MAE weights (`fairbanks_8 40.4%`, `fairbanks_2 20.4%`, `phoenix_6 13.8%`, `singapore_4 10.3%`, `atlanta_1 8.2%`, `denver_3 7.0%`):

| Scenario | V3 MAE | Comfort share | Occupied energy share | Pre-cond energy share | Key actuator state |
|---|---:|---:|---:|---:|---|
| `fairbanks_8` | 0.020837 | 1.6% | 64.6% | 32.4% | `P=200 Pa`, `rec=0.70`, `SAT=305 K`, damper med `0.10`, `T_air=294.22 K`, `fight=0` |
| `fairbanks_2` | 0.010498 | 6.0% | 63.2% | 29.3% | `P=200 Pa`, `damper<=0.12 57.8%`, `T_dis<305 K 41.2%`, `C_kink 14.9%` |
| `phoenix_6` | 0.007084 | 0.8% | 85.8% | 12.3% | `P=200 Pa`, `rec=0.70`, `SAT=285 K`, `T_air=296.83 K`, `fight=0` |
| `singapore_4` | 0.005305 | 0.4% | 92.6% | 5.5% | `P=200 Pa`, `rec=0.70`, `SAT=285 K`, `T_air=296.81 K`, `fight=0` |
| `atlanta_1` | 0.004203 | 2.3% | 61.8% | 32.4% | `damper<=0.12 51.5%`, moderate cold/mild |
| `denver_3` | 0.003608 | 7.9% | 81.8% | 10.1% | `damper<=0.12 44.0%`, `C_kink 9.7%` |

**Critical observation:** `fairbanks_8` alone is `41%` of the unweighted mean and is `0.0208` MAE with `0.0205` of that from energy+carbon and only `0.00033` from comfort. On Fairbanks-8, V3 already runs at `200 Pa`, `r=0.70`, `T_air=294.22 K`, `fight=0`, and `damper med=0.10`. The only remaining physical lever on that scenario is the `5 W/m²K` slab sink + `308.15 K` discharge ceiling; the `35°C` headroom theorem in Gemini's review (`V4_ARCHITECTURE_IMP_REVIEW_GEMINI_4_CARBON.md` §2.2) and Wave 1's `Strict50_0.60` measurement (`gas +3.0%`, `P 39×`) show that PWM cannot beat continuous min-flow operation there.

### 3.2 Bucket (a): Unseen-Building / Hidden-Test Transfer Failures in V3 — **THE ONLY PLAUSIBLE LARGE LEGAL BRIDGE**

**Evidence on shipped dev scenarios:**

- **`NoFP` (strip `floor_plan` + `zone_map`):** isolated local tests measured **`atlanta_1 +10.41%` (`P 5.7×`), `fairbanks_8 +3.72%` (`P 4.6×`), `denver_3 +2.70%`, `phoenix_6 -0.04%`** (`wave1_forensic_autopsy.md:51`). Score-weighted across `tune_fast-6` this is approximately **`+2.5%`** if hidden metadata omits floor plans, before counting additional OOD geometry/material misestimation.
- **Why V3 is fragile without floor plan / on unseen materials:**
  - `observer_v3.py:88-97` gates graph priors on `floor_plan`/`zone_map`.
  - `observer_v2.py:126-141` falls back to `areas = 100 m²` and `exposures = 0.35` for every zone when floor plan is absent, and hard-codes `alpha0 = 12.06 * areas`, `g_mass0 = 1.0 * alpha0` — a slab-coupling prior roughly `2.4×` the simulator's actual `G_slab = 5 W/m²K` (`SIM_SLAB_G_PER_M2 = 5.0` in `src/sb_ctrl/observer.py:26`).
  - `switched_mpc_v7.py:342,368,387` uses **area-weighted** return temperature `_ahu_area_mat @ st.t_air_now`, whereas the simulator uses **flow-weighted** return temperature (`simulator_flexible_floor_plan.py:738-751`). PR #3 notes bias up to `+1.39 K`; this affects economizer/recirculation and heating supply estimates.
  - `switched_mpc_v7.py` does not include `header_resistance` in its hydronic inversion (`policies/switched_mpc.py:614-660` assumes `R_hdr=0`; shipped configs default to 0, but hidden scenarios with non-zero header resistance would bias pump flow/power).
  - `switched_mpc_v7.py:358-366` early-exits when predicted free-float is inside band with zero margins; with an OOD observer bias this can either over-condition or miss tails.
- **Dev-29 extreme stress demonstrates the magnitude of OOD loss:** `dev-29` balanced MAE `0.012035` vs `tune_fast-6` `0.008589`; worst scenarios include `proc_shift/b8_fairbanks_m18k = 0.0472`, `proc_curtain/fairbanks_cold = 0.0352`, `v2_cold_heavy_m15k = 0.0343`, `proc_shift/b2_fairbanks_m15k = 0.0238` (prompt §1). Hidden test uses **6 unseen buildings × 5 unseen weather stations** (`COMPETITION_BRIEF.md:11`), so hidden scenarios are much more likely to resemble these stress regimes than the six `tune_fast` training buildings. A robust zero-shot controller can plausibly recover **`3–8%`** on such scenarios relative to V3's floor-plan/topology/observer dependence.
- **Other transfer gaps:** non-standard schedules/holidays, multi-zone VAVs, different `zone_assignment`/occupant density, unseen heavy-masonry/curtain-wall material bounds, air-source heat-pump capacity handling, and `floor_plan=None` fallback. These are **legitimate physics/robustness fixes**, not leaderboard gaming.

**Conclusion for (a):** This is the only bucket large enough to explain most of the gap between `0.0095` published/physics scores and `0.00897/0.00814` live LB scores. It is also the bucket with the highest variance and the least direct local evidence — Wave 1b must test it explicitly on `NoFP` copies and OOD stress scenarios.

### 3.3 Bucket (b): Occupied AHU Duty-Cycling (`O_off > 0`) — **KILL PERMANENTLY**

**Verdict: occupied AHU PWM is dead in every tested heating/cooling regime, and there is no credible strict-`200 Pa` mild-part-load rescue worth more than ~0–1% on the LB.**

Exact proof from the simulator:

- At a fixed continuous `200 Pa` operating point, a zone's heating delivery per unit airflow is `cp*(T_dis - T_zone)`. The discharge cap is hard at `308.15 K` (`vav.py:369-373`). Under `ON(k_on)/OFF(k_off)` cycling, `T_zone` during `ON` must rise above `294 K` to survive the `OFF` coast, shrinking `(308.15 - T_zone)` and **increasing** required time-averaged airflow and `30%` OA heat load.
- In deep cold (`fairbanks_8`), V3's continuous X-ray has `damper med = 0.10` but `42.2%` of damper commands above `0.12`, and `T_dis` is already pushed near the `308.15 K` ceiling for active zones (`T_dis<305 K = 41.2%` on fairbanks_2; `C_kink` active `14.9%`). That is precisely the `d > 0.10` convexity regime where pulsing cannot help.
- Experimental confirmation: `Strict50_0.35` froze rooms (`MAE +98%`); `Strict50_0.60` raised gas `+3.0%` (`9672 -> 9962 W`) and comfort penalty `39×`; `Pure200_1_1` achieved only `O_off 5–6%` and regressed `+8.0%..+9.8%`; cooling `CoolPWM_1_1/1_2` regressed `+9.12%..+9.18%` with `O_off=0%` (`wave1_forensic_autopsy.md:43-45`).
- The only mathematically possible win is when **every zone on an AHU** is simultaneously at the min-damper floor (`d=0.10`) and the continuous discharge temperature is well below `308.15 K` (mild/shoulder partial-load). Even then, the AHU must be OFF as a whole; with 9–10 zones per AHU, zone occupancy/cold-drift asynchrony makes the eligible fraction tiny. Wave 1's oracle bookkeeping already shows `empty_ahu_on_frac` only `0.0%–2.9%` (`tier1_summary.md:36-45`), and `AHU_only = -0.23%` on `atlanta_1` (`wave1_forensic_autopsy.md:49`).
- **Do not spend Wave 1b or `src/sb_ctrl_v4/` compute on occupied AHU PWM.** It is falsified by both real `sbsim` and the exact discharge-headroom convexity bound.

### 3.4 Bucket (c): Per-Zone Empty-Room Tomography — **REAL ORACLE, NARROWER CAUSAL WIN; EXACT FIX REQUIRED**

**Oracle ceiling (clean isolated):** `OmniDep_Full = -6.55%` on `atlanta_1` 5-day, decomposed as `AM_only (06–12) = -3.85%`, `PM_only (12–19) = -2.74%`, `AHU_only = -0.23%` (`wave1_forensic_autopsy.md:49,80-82`). Score-weighted across `tune_fast-6` using the Wave 1 OmniDep increments (`atlanta -7.78%`, `denver -6.58%`, `fairbanks_2 -3.24%`, `fairbanks_8 -3.15%`, `phoenix_6 -1.60%`, `singapore_4 -0.60%`) gives **`≈ -3.3%`** as an upper bound — and that is with **100% omniscient per-zone occupancy** and only a `-2.1 K` pad. Even a perfect causal tracker cannot beat this oracle; it can realistically achieve **`-1.5%` to `-2.5%`** on the LB mix (perhaps `-2.5%..-3%` on cooling/mild-heavy hidden mixes).

**Why the Wave 1 causal test failed:** See §2.2.3. It used a one-step heuristic instead of the matched filter and did not use exact airflow-weighted `T_ret` compensation.

**Exact algorithmic fix for Wave 1b / `src/sb_ctrl_v4/`:**

1. **Use exact integer `ΔN_t` from raw `num_occupants`** (valid `+1` lookback in `simulator_building.py:320-329`), and exploit the fact that reward occupancy is `[t+5m, t+10m)` (`simulator_flexible_floor_plan.py:658-669`). Gate only on post-`13:00` departures first (`hour >= 13`), where each occupant departs with hazard `1/36` per 5-min step (`randomized_arrival_departure_occupancy.py:104-119,141-145`).
2. **Build a 5-step matched filter** in `70 W` occupant units: template `h = [-1.08, +0.47, +0.24, +0.12, +0.08]` on the per-zone heat-balance residual (or equivalently on the exact state-space innovation of the observer). Compute the residual using **flow-weighted `T_ret`** (`simulator_flexible_floor_plan.py:738-751`) so neighbor-return-air cross-talk does not create false attribution.
3. **Simplex-constrained Bayesian update:** maintain per-zone posterior `p_z(n_z)` over `n_z ∈ {0,1,2}`; on `ΔN_t = -1`, evaluate likelihoods for each candidate occupied zone using the matched-filter norm and enforce `Σ_z E[n_z] = N_t`. **Release only when `p_z(n_z=0 | history) >= 0.999`** and the same zone wins across two consecutive steps with a rebound/thermal-response veto (precision gate, not recall gate).
4. **Remove the `-2.0 K` cliff:** do not drop `zlo` by a fixed `2 K` on a hard boolean. Use continuous Bayes comfort weight
   `w_z = (1-α_tom)/V + α_tom * E[n_z]/N_t`, with `α_tom ∈ [0, 0.75]` gated by innovation RMSE `< 0.03 K`, plus an elastic safety floor: for any zone with `P(occ) > 1e-4`, never allow predicted `T_z < 294.0 - 2.2 K`, and keep a steep comfort slope near `dev = 3.0 K` so the unbounded `>5 K` cliff (`base_setpoint_energy_carbon_reward.py:106-118`) is unreachable even under a rare false-empty call.
5. **Morning/arrival tracking is a separate rung:** positive `+70 W` arrival events have higher attribution ambiguity (`66%` raw Top-1) and comfort penalty happens immediately on arrival; test it isolated only after the post-13 departure tracker passes `FPR <= 0.2%`, `recall >= 60%`, and `>= -1.5%` paired gain on `tune_fast-6`. Otherwise keep morning warm-up conservative.

**Honest bound:** even with Rudra et al.'s reported `0.1% FPR / 82.5% recall`, a `-3.7%` paired result on 48 scenarios is consistent with our `-3.3%` weighted oracle ceiling only on a mix with more cooling/mild scenarios or a wider standby band; on the current `tune_fast-6` weighting, expect **`-1.5%` to `-2.5%` net**, not `-10%`.

### 3.5 Bucket (d): Undiscovered Legal Actuator/Physics Levers — **REAL BUT SMALL IN SUM**

We checked the remaining source-code levers not exercised by V3's promoted config (`d08_g100_L5s2_253`; see `reports/sweeps/v3_stage3c2/manifest.json`):

| Candidate | Exact mechanism / source evidence | Realistic weighted LB gain | Verdict |
|---|---|---:|---|
| Exact flow-weighted `T_ret` + exact hydronic/header/discharge model | V3 uses area-weighted return (`switched_mpc_v7.py:342,368,387`), exact sim is flow-weighted (`simulator_flexible_floor_plan.py:738-751`); header resistance omitted (`switched_mpc.py:614-660`, even though default is 0). Needed for robust transfer and correct economizer decisions. | `0.2–0.6%` direct, plus prevents transfer error | **KEEP (foundation)** |
| Pre-dawn `P_AC=0` free-economizer flush | V3 has no occupied-unoccupied pre-cool trigger; `full_economizer` only acts during active occupied hours (`switched_mpc_v7.py:555-562`). In hot/mild climates where `T_out < T_ret - fan penalty`, fan-only night/morning slab flush can shift daytime AC. Must be strictly gated to `P_AC == 0` and `T_out` below mixed-air threshold; mechanical pre-cooling to `294 K` in hot weather is bad because normalized cost/carbon denominators dilute TOU spread and lower zone temperature raises chiller electricity per unit cooling via `P_AC ∝ (T_mix - T_sa)` (`air_handler.py:325-364`). | `0.3–1.2%` cooling-weighted; unknown, may be negative in humid Singapore | **TEST in Wave 1b only as gated `P_AC=0` free flush** |
| Cooling upper-edge / SAT continuous optimization | V3's candidate grid uses `sat_levels_5 = {285,288,291,294,296.5}` and `T_air med = 296.83 K` (Phoenix/Singapore). Exact `p_ac` vs `T_sa` relationship is smooth; V3's fixed 5-level grid and `0.12–0.22 K` margins leave perhaps `0.2–0.8%` on cooling scenarios. Must not remove margins without better observer; Wave 1 `CoolMargin_00_noAD` regressed `+3.56%` (`P 3.8×`) on `phoenix_6`. | `0.2–0.8%` | **MODIFY (observer-gated only)** |
| Deep-cold start-late | Wave 1 isolated on `fairbanks_8`: `0.75x=-0.77%`, `0.55x=-1.27%`, `0.35x=-0.38%`, `0.20x=+0.78%` — real convex optimum at `~0.55x`; `atlanta_1`/`phoenix_6` regress. | `-0.5%` weighted (`fairbanks_8` alone `-0.51%` weighted) | **KEEP, gated to deep-cold heavy preheat** |
| Boiler tank JIT / drain | Wave 1 `L1a_Hygiene_TankDrain` `6/6` wins, mean `-0.21%`; V3 already enables `enable_boiler_drain=True` with `1.5 h` window and KKT HWS. Extra JIT precharge/tank-loss schedule can add at most `~0.1–0.2%`. | `0.1–0.2%` incremental | **KEEP minor** |
| Full `1.0×` weights / zero margin / lone-zone micro-shedding | Wave 1 isolated: `atlanta_1` `+0.10%..+2.73%`; `phoenix_6` `CoolMargin_00_noAD +3.56%`. Reason: linear comfort slope `0.12/K` is ~`5×` steeper than normalized energy per K in mild zones (`base_setpoint_energy_carbon_reward.py:106-118` + `setpoint_energy_carbon_regret.py:333-344`). | negative | **KILL as standalone; keep only observer-gated conformal margins** |
| High `T_hw=348 K` | Wave 1 `fairbanks_2 +0.12%`, `fairbanks_8 +0.80%`; headroom cap makes discharge temperature independent of `T_hw` once `T_hw > 308.15 K` (`vav.py:369-373`). | negative | **KILL** |
| Return-plenum redistribution / asymmetric conformal margins | Return air is mixed per AHU; changing warm-core damper opening increases fan/OA floor. Asymmetric margins (`0.15–0.24 K` cold edge, `0.02–0.08 K` warm edge) may recover ~`0.2–0.5%` after observer repair. | `0.2–0.5%` speculative | **TEST only after exact observer** |

**Total legal lever sum beyond V3:** tank drain `-0.2%` + causal tomography `-1.5..-2.5%` + deep-cold start-late `-0.5%` + cooling/economizer/margins `0.5–1.5%` + **transfer-robustness recovery `2–6%` if hidden is OOD** = **`-3%` to `-8%` overall**, not `-10%` to `-18.6%` on the current mix.

### 3.6 Bucket (e): Leaderboard Artifact Reality Check

Several non-physics explanations are consistent with `115` teams below `0.00897` and `#1 = 0.00814` while published strong physics controllers sit at `0.00947–0.00968`:

1. **Hidden-set composition/OOD transfer inflation:** Hidden test is `6 unseen buildings × 5 unseen weather stations` (`COMPETITION_BRIEF.md:11`). If hidden includes unseen heavy-masonry/curtain-wall buildings, colder weather stations, shifted schedules, or `floor_plan=None` scenarios, V3's transfer tax can easily be `5–15%` on those scenarios. Public LB `0.01000` vs `tune_fast-6` `0.008589` (+16%) is itself evidence that hidden is harder/out-of-distribution relative to the shipped tuning scenarios. A robust controller with fallback topology, exact flow-weighted `T_ret`, corrected `G_slab`, and bounded online ID could recover a large fraction of that gap legally without any simulator exploit.
2. **ASHP `180 kW` unbilled-heat bug contamination:** Under V3, `v2_ashp_fairbanks` already has `755` steps `>180 kW` up to `722 kW`, with `8,619 kWh` unbilled vs `31,102 kWh` billed (`wave1_forensic_autopsy.md:18`; `v3_census.json`). A deliberately heat-spiking controller on ASHP buildings can harvest `~20–30%+` free heat on those scenarios. If hidden test includes a meaningful ASHP fraction, top LB entries could be partially driven by this bug. **We must not use it.** Even V3's `165 kW` naive clamp froze the building (`+190.45%`), so V4 must only avoid discretionary spikes while never starving active comfort.
3. **Public/private split variance and small hidden scenario count:** Kaggle public LB may be a subset of the 30 hidden scenarios or weighted by scenario; a few favorable/unfavorable scenarios can shift the mean by several percent. Published papers measured on a different split/season can legitimately differ. Do not interpret `0.00814` as a physical target without paired bootstrap on fixed multi-building stress grids (per Shieh & Fu / Rudra et al. methodology).
4. **Potential leaderboard gaming/overfitting to public split:** Some teams may have tuned directly against the public LB or exploited quirks (e.g., action-normalizer/floorplan assumptions, ASHP bug, or hidden scheduler quirks). We should explicitly exclude these from planning and keep a clean pre-registered evaluation.

### 3.7 True Legal Zero-Exploit Floor Projection

Starting from locked V3 `L0_V3` Public LB `0.01000`:

| Lever | Expected clean net | Risk / note |
|---|---:|---|
| Tank drain/hygiene (already largely in V3) | `-0.1%` | small |
| Causal post-13 tomography (exact matched filter, conservative precision) | `-1.5%` to `-2.5%` | only after Wave 1b gate; max oracle `≈-3.3%` |
| Deep-cold start-late (`0.55x` regime) | `-0.4%` to `-0.6%` | Fairbanks-heavy; `0/0 >5K` mandatory |
| Exact flow-`T_ret`, header, `G_slab=5`, global-material ID + `NoFP` fallback | `+` transfer robustness: `-2%` to `-6%` on OOD hidden mix (`0–1%` on shipped-only mix) | highest-variance lever; test on `NoFP` copies |
| `P_AC=0` pre-dawn free flush + continuous cooling SAT/margins | `0.0%` to `-1.5%` | must be gated; may be negative in Singapore |
| Schedule-edge/holiday/18:55/standby edge hygiene | `-0.2%` to `-0.5%` | V3 census shows many already ~0 |
| **Central legal clean V4** | **`-3%` to `-6%` (`0.0094–0.0097`)** | matches published `0.00947–0.00968` |
| **Optimistic legal clean V4 (transfer fixes land)** | **`-7%` to `-10%` (`0.0090–0.0093`)** | requires OOD hidden composition and clean generalization gates |
| **`0.00814` (`-18.6%`)** | **not reachable from verified `sbsim` physics** | do not target; likely hidden-mix/exploit/artifact |

---

## 4. Exact Go / No-Go Verdict and Wave 1b Design

### 4.1 Verdict

**GO (`conditional`) for `TARGET_0092_0094_ROBUST_TRANSFER_PLUS_TOMOGRAPHY`** — one detached GCE Wave 1b run (~35 min on `c2d-highcpu-32`), then implement only the rungs that pass pre-registered gates.  
**NO-GO** for `TARGET_SUB_0090_CLEAN_ARCHITECTURE` (no verified legal lever stack supports it on the current mix).  
**NO-GO** for any plan that assumes `#1 = 0.00814` is achievable via legal `sbsim` physics; if we reach `0.0092–0.0094` with clean zero-exploit physics, that is the rational ceiling unless hidden transfer recovery proves larger.

### 4.2 Stage 4A.1 Wave 1b — 10 Isolated Rungs (`tier1_8` + `NoFP` stress copies)

**Protocol:** One detached GCE job (`run_waterfall_gce.py`, `c2d-highcpu-32`, `EXIT`+3h self-delete, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, temp in `$SLURM_TMPDIR`, sync results back, never touch `conf-15`/`audit-18`). Pre-register all rungs and gates before launch. Keep `NoFP` copies of at least `building_train_8/atlanta_1`, `building_train_8/fairbanks_8`, `building_train_5/denver_3`, `building_train_2/phoenix_6` (strip `floor_plan.npy`/`zone_map.npy` and corresponding metadata entries) in addition to the 8 tier-1 scenarios. Each rung must be a **single isolated lever** on top of `W1b_R0` (never cumulative), with paired Δ vs `R0`, wins, worst-scenario Δ, new `>5 K` count, and policy latency recorded.

| Rung ID | Isolated change | Primary evidence / what it isolates | Pre-registered gate |
|---|---|---|---|
| **`W1b_R0_CleanAnchor`** | Frozen V3 `d08_g100_L5s2_253` re-run | Replicates `0.000000%` parity; paired reference for every rung | Must match L0 to `< 1e-6` |
| **`W1b_R1_NoFP_RobustTopology`** | V3 + floor-plan-free fallback: infer zone areas/mass from active-HVAC step response (`ΔT_z / Q_hvac_z`), bounded material priors `[0.7,1.4]×` construction hull, graph multi-step disabled when no floor plan, conservative `tau` bank | Recovers `NoFP` tax (`atlanta_1 +10.41%`, `fairbanks_8 +3.72%`, `denver_3 +2.70%`) and tests unseen-building transfer | `NoFP` mean improvement `>= -4%` vs `R0` on `NoFP` copies; regular tier-1 regression `<= +0.5%`; `0` new `>5 K` |
| **`W1b_R2_ExactPhysicsObserver`** | V3 + exact flow-weighted `T_ret`, exact `G_slab=5 W/m²K`, 3-node Air+Slab+Wall global-material observer, exact header-resistance/discharge-cap inversion, bounded low-order RLS + fast residual EMA | Fixes `observer_v2.py:126-141` / `switched_mpc_v7.py:342,368,387` model error; foundation for all margins/economizer gains | Paired `tune_fast-6` `>= -0.5%`; `NoFP` no regression vs `R0`; `0` new `>5 K`; observer RMSE improvement vs V3 on held-out trace |
| **`W1b_R3_Tomography_Post13`** | Exact `ΔN_t=-1` 5-step matched filter `[-1.08,+0.47,+0.24,+0.12,+0.08]` + flow-`T_ret` cross-talk compensation + simplex Bayes posterior + 2-step rebound veto + continuous `w_z` + `2.2 K` elastic floor, post-13 only | Tests corrected causal version of Rudra et al. against Wave 1's failed heuristic; isolates PM release | `tune_fast-6` paired `<= -1.0%`; `FPR <= 0.2%`, `recall >= 50%` on held-out trace; `0` new `>5 K`; no scenario worse than `+0.5%` |
| **`W1b_R4_Tomography_Morning_AHU`** | **Separate** morning/arrival (`ΔN_t=+1` +70 W positive matched filter) + empty-AHU shutdown only when all zones on AHU believed empty and `min T_air >= c_lo - 2.2 K`; no morning release unless `P(occ) < 1e-4` | Tests AM oracle component (`AM_only = -3.85%` atlanta 5d) and empty-AHU `-0.23%` separately from PM | Paired `>= -0.8%`; `FPR <= 0.1%`; `0` new `>5 K`; worst scenario `<= +0.5%`; else KILL |
| **`W1b_R5_StartLate_DeepCold`** | V3 convex ramp gated to deep-cold heavy-preheat regime with `0.55x`-optimality curve from Wave 1 (`fairbanks_8 -1.27%` optimum) and strict `T_req` capacity guard | Isolates A3 real convex optimum; does not activate on atlanta/phoenix/mild | `fairbanks_8`/`fairbanks_2` paired `<= -0.5%`; no scenario worse than `+0.25%`; `0` new `>5 K` |
| **`W1b_R6_PreDawn_FreeFlush`** | Pre-dawn/off-hours free-economizer flush **only** when predicted `P_AC=0` (`T_out < T_ret - fan penalty` and `T_mix <= T_sa_target`) and forecast daytime cooling exists; never mechanical pre-cool | Tests the one untried cooling-side legal lever; avoids known `+11–18%` mechanical pre-cool trap (`air_handler.py:325-364`; shared denominator dilution) | Cooling scenarios `phoenix_6/singapore_4/denver_3/atlanta_1` paired `<= -0.3%`; zero comfort regression; no heating gas increase; else KILL |
| **`W1b_R7_CoolingEdge_SAT_Margin`** | V3 + continuous cooling SAT/P_stat candidate refinement and asymmetric cooling margin `0.04–0.10 K` only after exact observer; keep hard `0.15–0.22 K` on cold edge | Isolates small cooling efficiency gain from `T_air=296.83 -> ~296.93 K` and continuous SAT grid instead of `{285,288,291,294,296.5}` | `phoenix_6/singapore_4` paired `<= -0.3%`; `0` new `>5 K`; comfort share not worse than `+0.05 pp` |
| **`W1b_R8_Conformal_Margins_Weights`** | V3 + observer-gated asymmetric conformal margins (`0.15–0.24 K` cold edge, `0.02–0.08 K` warm edge) + JIT boiler tank-loss/drain refinement; keep `0.72/0.65` weights unless exact observer RMSE gate passes, then test `0.90/0.85` only | Recovers small over-margin waste without Wave 1's `1.0×/0 mK` comfort blowup; tank drain already `-0.21%` | Paired `<= -0.3%`; `0` new `>5 K`; comfort share no worse; else downgrade to R2 alone |
| **`W1b_R9_ScheduleHoliday_ASHPStress`** | V3 + exact schedule-edge (`18:55` all-off when last-step occupancy is zero, non-standard `morning/evening` metadata, holiday latch with adaptive `N_max` Bayesian wait) + ASHP capacity-aware stagger guard that never intentionally spikes `>180 kW` and never starves active comfort | Tests hidden schedule/holiday/ASHP transfer; isolates from normal tier-1 | No regression on tier-1; `v2_stress` ASHP scenarios no worse than V3; `0` new `>5 K`; explicit audit confirms no `>180 kW` discretionary preheat spikes |

**Wave 1b success rule:** If `R1+R2` show clean transfer gains on `NoFP`/regular and at least one of `R3/R4/R5/R6/R7/R8` clears its gate with `0 >5K`, lock the surviving smallest stack as `IMPLEMENTATION_PLAN_V4` final. If `R3/R4` fail the `FPR/recall` or paired-gain gates, **kill tomography permanently** and ship `R1+R2+R5+R6/R7/R8` conservative transfer-robust architecture. Do not run more than one Wave 1b GCE job before implementing no further idea.

---

## 5. `src/sb_ctrl_v4/` Architecture and `$15,000` NeurIPS Paper Track Synergy

### 5.1 Minimal Bulletproof `src/sb_ctrl_v4/` (Slot A + Slot B)

Keep V3 immutable and preserve locked submissions. New package modular, pure NumPy, no `smart_buildings` import at policy runtime (same isolation invariant as V3), `<= 3 ms/step` policy budget, deterministic.

- **`src/sb_ctrl_v4/__init__.py`**
- **`src/sb_ctrl_v4/exact_billing.py`**: port of verified `scripts/v4_stage4a/exact_billing.py`; exact timestamp, flow-weighted `T_ret`, fan `(2-r)`, COP `3.5` AC, VAV discharge cap, boiler energy balance, pump/header physics. Unit-gated by Tier-1 parity `< 1e-6` and `NMBE=0.000000%`.
- **`src/sb_ctrl_v4/topology_v4.py`**: `BuildingTopologyParser`-compatible metadata reader with robust fallback when `floor_plan`/`zone_map` absent or mismatched; handles arbitrary `K`, `V`, schedules, setpoints, `zone_assignment`, multi-VAV zones, ASHP/Boiler.
- **`src/sb_ctrl_v4/observer_v4.py`**: exact 3-node Air+Slab+Wall global-material observer (`G_slab=5 W/m²K`, bounded 5 scalar material params + per-zone residual EMA) + exact flow-weighted `T_ret`; **tomography module** with 5-step matched filter, simplex Bayesian posterior, precision/rebound gate, continuous comfort weights, elastic floor. No `floor_plan` graph dependency for stability.
- **`src/sb_ctrl_v4/switched_mpc_v8.py`**: V3-derived deterministic switched MPC with only Wave-1b-winning levers:
  - exact physical model from `observer_v4`;
  - gated deep-cold start-late `R5`;
  - gated `P_AC=0` free flush `R6`;
  - continuous SAT/P_stat refinement + observer-gated asymmetric margins `R7/R8`;
  - boiler tank JIT/drain hygiene;
  - schedule/holiday/18:55 edge hygiene and ASHP capacity-aware non-exploit guard `R9`;
  - **no `A2` occupied PWM, no mechanical TOU pre-cooling, no `1.0×/0 mK` indiscriminate frontier, no ASHP `>180 kW` heat harvesting.**
- **`src/sb_ctrl_v4/README.md` / contract tests**: unit tests for `NoFP` fallback, arbitrary schedule, multi-VAV, ASHP guard, Tier-1 parity, deterministic reset.
- **Slot A:** full `SwitchedMPCV8Policy` with all gates enabled only if Wave 1b passes; if tomography gates fail, Slot A ships without tomography (still `~-2–6%`).
- **Slot B:** locked V3 `d08_g100_L5s2_253` (`0.01000`) remains the zero-risk hedge unless V4 passes one-shot holdout and beats V3 on dev-29 by a clear margin; then Slot B = conservative V4 sibling with `R3/R4/R6` disabled and wider margins (risk-orthogonal hedge). Never submit two highly correlated experimental variants without a holdout gate.

### 5.2 Paper Track (`$15,000`, NeurIPS 2026 Smart Buildings, due `Jan 14, 2027`)

Our real-`sbsim` evidence is a compelling paper even without reaching `0.00814`:

1. **Exact simulator accounting proof:** `0.000000%` NMBE on 69,120 steps (`tier1_summary.md`) gives a reproducible exact-billing benchmark and oracle harness; explain the five bugs in naive surrogate oracles and why closed-loop real-`sbsim` verification is mandatory.
2. **Negative-result physics theorem:** derive and verify the **`35 °C` discharge-headroom convexity bound** that falsifies occupied AHU PWM under `5 W/m²K` slab coupling, despite pre-design claims of `-3..-12%`. Report real closed-loop falsification numbers (`Strict50_0.60 gas +3.0%`, `P 39×`, cooling PWM `+9.1%`).
3. **Exact `70 W` occupancy tomography discovery and honest causal result:** report the exact `lag=+1` occupancy / `lag=+2` thermal-pulse timing, the `+52.3/-49.8 W` step vs `6.09 W` MAD (`8.6×` SNR) measurement, the 5-step matched filter and Bayes precision/recall trade-off; report both oracle `-3.3%` weighted and causal comfort-cliff findings. This is a publishable negative/positive boundary result.
4. **Hidden-transfer gap audit:** quantify `NoFP +10.41%` on `atlanta_1`, `+3.72%` on `fairbanks_8`, `+2.70%` on `denver_3`, and show what topology-free fallback + exact physics recovers. This directly addresses the competition's core generalization challenge.
5. **Benchmark integrity note:** document the ASHP `180 kW` uncoupled coil-delivery/billing mismatch (`722 kW` delivered vs `180 kW` billed; `8,619` unbilled kWh on `v2_ashp_fairbanks`) as a simulator audit finding **without exploiting it**, and warn that leaderboard entries must be screened for exploitation. This is valuable to the community and aligns with the competition's anti-reward-hacking norms.
6. **Timeline (Dec 18–Jan 14):**
   - `Dec 18–19`: Wave 1b one GCE gate run + pre-registered kill decisions.
   - `Dec 20–31`: implement `src/sb_ctrl_v4/` clean (exact billing, topology fallback, observer, gated V3 levers); unit/parity tests; dev-29 ablations on `tune_fast-6` + `NoFP` copies.
   - `Jan 01–05`: pre-register final V4 config and gates; verify `0.000% >5K`, `pol_ms <= 3.0 ms`.
   - `Jan 06–07`: one-shot untouched holdout (`conf-15`/`audit-18`) per governance; **no peeking before freeze**.
   - `Jan 08`: package offline Kaggle notebook (`<= 9 h`, target `< 2 h`, `< 10 ms/step`) and submit Slot A; preserve Slot B V3.
   - `Jan 09–13`: write paper with real-`sbsim` falsification tables, exact parity proof, tomography analysis, NoFP transfer audit, and ASHP billing audit; internal reproducibility check.
   - `Jan 14`: OpenReview submission (`<= Jan 15 23:59 UTC`).

### 5.3 Final Hard Rules

- **Do not** exploit `air_source_heat_pump.py`'s `180 kW` unbilled-heat bug or any other simulator billing bug. Do not command discretionary preheat/precharge spikes intended to exceed `180 kW`; do not starve active occupied comfort when physical load exceeds it (V3 `v2_ashp_fairbanks` shows `+190.45%` freeze if naive-clamped).
- **Do not** spend R&D budget on occupied AHU PWM, high `T_hw`, mechanical TOU pre-cooling, or unconstrained `1.0×/0 mK` frontier weights — all are empirically falsified in real `sbsim`.
- **Do not** chase `#1 = 0.00814` with overfit hidden-specific tricks. Build the honest robust transfer + conservative tomography V4; target **`0.0092–0.0094`**, accept **`0.0094–0.0097`** as central, and treat sub-`0.0090` as possible only if Wave 1b transfer rungs reveal genuine unseen-building recoveries.

**Bottom line:** The `0.01000 -> 0.00814` paradox is **not** solved by a hidden legal heating/cooling gadget in `sbsim`; it is explained by a combination of (i) V3's unseen-building transfer tax (especially topology/observer/material OOD and missing exact flow/hydraulic physics), (ii) speculative hidden-set composition/OOD weight, and (iii) possible leaderboard contamination from simulator-bug exploitation or public-split variance. The rational clean strategy is `TARGET_0092_0094_ROBUST_TRANSFER_PLUS_TOMOGRAPHY`, one Wave 1b gate run, minimal gated V4, untouched holdout, and an honest paper — not another sweep chasing `0.00814`.
