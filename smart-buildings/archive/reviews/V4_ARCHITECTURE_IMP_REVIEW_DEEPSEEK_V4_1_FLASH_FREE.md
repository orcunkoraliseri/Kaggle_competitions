# V4 Clean-Sheet Architecture: Pre-Design IMP Review (Read-Only Audit)

**Model:** `deepseek-v4.1-flash-free`  
**Date:** 2026-12-17  
**Scope:** Read-only, first-principles audit of `Prompt/v4_architecture_imp_evaluator.md` against the local `sbsim` simulator source, reward code, locked V2/V3 policy code, dev diagnostics, and sweep/holdout summaries.  
**Hygiene:** No files under `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*`, `PROJECT_BOARD.md`, or `data/raw/` were modified. No `conf-15` / `audit-18` trajectories were inspected. No SSH, SLURM, rollouts, or heavy compute were run; only local read-only checks under 30 s. Only this report was written.  
**Status tags:** Claims not directly verified from local files or offline-checkable data are marked `UNVERIFIED` or `CHECK`. Leaderboard numbers are owner-provided snapshots and cannot be independently checked without network access (`UNVERIFIED`).

---

## 0. Executive P0/P1/P2 Checklist

**P0 (must fix or gate before any V4 code):**
1. **P0-1: Do not trust the dossier's cooling-physics claim.** The dossier asserts a temperature-dependent effective cooling COP `(1/3.5) * (1 + 0.30*(T_out - T_z)/(T_z - T_sa))`. The simulator has no such equation: DX cooling uses a **constant COP of 3.5** (`data/raw/smart_buildings/smart_control/simulator/air_handler.py:67, 347-364`). The `0.30` expression is a policy heuristic (`src/sb_ctrl/policies/switched_mpc.py:439-443`), and it over-penalizes hot-weather mechanical cooling by up to ~33% at 35 C outside relative to the true simulator. Fix this internal model before using cooling cost in A2/A4/A5.
2. **P0-2: No V4 code until Stage 4A proves a bug-free, energy-parity-verified oracle.** The prior V3 Stage 3A oracle was broken (`reports/v3_diagnostics/v3_multistep_oracle_bound.md`: `O1 +187.3%`, `O2 +341.0%`, `O3 +243.3%`, baseline bias ~`+21%`). Any counterfactual claim about duty-cycling, start-late, or deadband storage must come from real `sbsim` replay with `<1%` fuel parity and `<1e-6` reward parity.
3. **P0-3: Focus V4 on the verified cold-climate losses, not on comfort or hot-climate micro-optimizations.** In dev diagnostics, comfort is only `2.89%` of aggregate loss and energy+carbon is `97.11%`. Four cold dev scenarios account for `82.5%` of summed dev loss. Outdoor-air heating penalty is `47.3%` of all dev natural gas (up to `56.3%` in `fairbanks_2`). Non-comfort preheat/freeze-guard buckets (`U_precond` + `U_freeze`) are `29.6%` of loss on `8.3%` of steps. Any plan that spends most of 29 days on hot-climate A5 or learned A6 is misallocated.
4. **P0-4: Every structural lever needs a hard comfort barrier and zero-`>5K` proof.** Comfort shortfall is linear (`dev/5`) to 5 K, then quadratic and unbounded (`base_setpoint_energy_carbon_reward.py:80-118`), weighted `0.6` vs `0.2/0.2` (`config.gin:286-288`; `setpoint_energy_carbon_regret.py:332-336`). One 5-min step with 1 K miss in all occupied zones costs `0.12` reward; that is 6-8 average steps of total dev loss in cold scenarios (`0.015-0.021`/step). A 1-step-lag controller cannot gamble at the 06:00 arrival boundary or near the 5 K cliff.

**P1 (architecture decisions that change the plan):**
5. **P1-1: Merge A2, A3, A4, A5 into one convex receding-horizon hybrid economic MPC** with one shared 3-state observer. Do not build six separate pillars or phase-locked PWM heuristics. The verified physics shows one dominant resource: **AHU-on time exposes the building to a mandatory 30% outdoor-air heating penalty and fixed minimum VAV flow**; the controller's job is to minimize that exposure while keeping every zone inside `[294, 297] K` when occupied.
6. **P1-2: Modify A1, do not build unconstrained 3-timescale online identification.** Use an explicit RC state `(T_air, T_slab/T_mass, T_env)` with priors from floor plan/zone map or construction defaults, bounded adaptation, and fail-closed fallback to the V2/V3 observer. The existing V3 observer is already a calibrated tau-bank (`1.5-8 h`) with fast slab filter `beta=0.08` and RLS/kappa, not a single 1-hour mass (`observer.py:25-29, 182-190`; `observer_v2.py:138-144, 572-605, 721-755`).
7. **P1-3: Kill lone-zone shedding.** The policy observes only building-wide `num_occupants`, not per-zone occupancy (per the competition interface and dossier); zone reward weighting uses per-zone occupancy (`simulator_flexible_floor_plan.py:612-668`). Selecting a zone to shed without knowing which zone is occupied is not implementable reliably.
8. **P1-4: Defer/KILL A6 learned residual on the critical path.** Keep Slot B as Locked V2 `59272988` (`0.01013`) while A is locked V3 `59971136` (`0.01000`). Only evaluate a learned residual after pure physics OCP clears strict holdout gates, and never on the primary route to `<=0.0091`.
9. **P1-5: Pre-register Stage 4E gates and apply local-to-LB transfer discount.** V3 local pooled holdout was `-1.78%` (`0.006987` pooled) while Public LB moved `-1.28%` (`0.01013 -> 0.01000`), roughly a `0.72x` transfer. To target `-8%` LB, Stage 4C dev should require at least `-11%` local headroom; otherwise do not spend the submission slot.

**P2 (doc/data hygiene, no architecture impact):**
10. **P2-1: Resolve holdout-record inconsistency.** `reports/holdout/v3_stage3e/summary.md:3` still says `Decision: NO_V7_SUBMISSION` with portfolio `Locked_V2_59272988, Locked_V1_59216721`, while `reports/v3_preregistration.md:108-112` and `PROJECT_BOARD.md:6, 180-181` record an owner Gate-5 waiver, promotion of P, and Ref `59971136` scored `0.01000`. The board/preregistration narrative is the later record; the summary artifact should be annotated or regenerated. This is documentation drift, not a runtime bug.
11. **P2-2: Fix hardcoded Windows paths in reviewer probes.** `reports/v2_diagnostics/reviewer_probe/v2_bucket_audit.py:21` and `v2_flow_probe.py:16` set `REPO = pathlib.Path(r"C:\Users\o_iseri\Desktop\kaggle\smart-buildings")`, so they are not runnable as-is on macOS/Linux. Use a relative repository root or env var.
12. **P2-3: Credit only incremental headroom.** Boiler tank drain, KKT hot-water setpoint, EOD exact weights, full unoccupied shutoff, and adaptive margins are already enabled defaults in locked V2/V3 (`switched_mpc.py:49-80, 1110-1116, 1246-1252, 1332-1379`). They are not new V4 levers. Measured mean static pressure when on in cold flow probes is already `200-209 Pa` (`v2_flow_probe.json`), so large fan-pressure headroom does not exist while AHUs are on.

---

## 1. Verdict and Realistic Public LB Estimate

**Verdict:** **`REVISE_PILLARS_FIRST`** (conditional GO to `BUILD_HYBRID_OCP` only after Stage 4A passes its oracle gates).

**Why not `LOCK_V3_AND_STOP`:** There is large, verified physical waste in the locked controller:
- `O_off` is **0 steps** across all 8 bucket-audit scenarios, while occupied cooling+heating steps consume `66.8%` of dev loss (`O_on_heat 57.1%`, `O_on_cool 9.7%`).
- Forced ventilation/OA penalty is `47.3%` of all dev gas; minimum ventilation floors guarantee a continuous OA tax whenever an AHU is on (`min_damper 0.1`, `min_static 200 Pa`, `max_recirculation 0.7`; `vav.py:58,65`; `air_handler.py:59,62`).
- `U_precond + U_freeze` is `29.6%` of dev loss on `8.3%` of steps, with preheat gas power `2.4x` average occupied heating power in `fairbanks_8` (`267 kW` vs `111 kW`). Exact backward-reachability scheduling can plausibly cut much of the avoidable portion.
- Fixed policy mis-modeling of DX cooling COP (`switched_mpc.py:439-443`) is a free, verified correction target.

**Why not `BUILD_HYBRID_OCP` today:** the dossier contains a false cooling-COP physics claim, the oracle is broken, the pillar set is over-broad for 29 days, and two proposed levers (boiler drain/KKT HWS, EOD exact weights) already exist. Writing `src/sb_ctrl_v4/` before Stage 4A would risk another 1-3% parameter-like cycle rather than a clean-sheet gain.

**Realistic Public LB estimate (lower is better):**
- **Point estimate:** `0.0091` (`-9.0%` vs V3 `0.01000`, `-10.1%` vs V2 `0.01013`).
- **p10-p90 score range:** `0.00865` to `0.00955` (`-13.5%` to `-4.5%` vs V3). Treat p10 as the optimistic tail and p90 as the pessimistic tail because lower score is better.
- **Probability framing (`CHECK` after Stage 4A):** ~55-65% chance of beating `0.0092` (`-8%`), ~35-45% chance of Top 10% (`0.00897`, `-10.3%`), ~10-15% chance of `<=0.0084` (`-16%`). Reaching `#1 = 0.00814` (`-18.6%`) in 29 days is not realistic without both A2 and A3 landing at the top of their oracle ceilings and a favorable hidden climate mix.
- **Conditions for this estimate:** Stage 4A proves `>=11%` local dev headroom and zero `>5K`; merged convex OCP meets `<=5 ms/step` and offline Kaggle `<9 h`; one-shot holdout passes without a second Gate-5-style waiver.

---

## 2. Physics and Headroom Budget: Where the `-10% to -18.6%` Actually Lives

### 2.1 Verified Loss and Energy Decomposition (dev 8 scenarios, locked V2/V3 base)

Recomputed from `reports/v2_diagnostics/reviewer_probe/v2_bucket_audit.json` using weighted contributions `loss = -p + c + e` (the JSON stores already-weighted `0.6 p`, `0.2 c`, `0.2 e`; `v2_bucket_audit.py:62-120`). Bucket definitions: `U_precond = non-comfort & AHU on & hours_to_comfort <= 9`, `U_freeze = non-comfort & AHU on & h_to > 9`, `O_off = occupied & no AHU on` (`v2_bucket_audit.py:36, 97-103`).

| Scenario | Loss/step | Comfort `p` share | Energy+carbon share | `U_precond` loss share | `O_on_heat` | `O_on_cool` | `U_off` | `C_empty_on` | `U_freeze` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b8/atlanta_1` | 0.00428 | 2.3% | 97.7% | 29.9% | 54.6% | 1.5% | 6.6% | 4.4% | 0.0% |
| `b8/fairbanks_8` | 0.02098 | 1.6% | 98.4% | 31.0% | 64.4% | 0.0% | 1.9% | 2.1% | 0.5% |
| `b2/fairbanks_2` | 0.01061 | 6.3% | 93.7% | 29.3% | 66.4% | 0.0% | 1.3% | 2.6% | 0.1% |
| `b5/denver_3` | 0.00367 | 8.8% | 91.2% | 13.1% | 76.0% | 6.5% | 2.8% | 0.2% | 0.0% |
| `b5/singapore_4` | 0.00564 | 5.8% | 94.2% | 7.4% | 0.0% | 89.8% | 0.0% | 2.8% | 0.0% |
| `b2/phoenix_6` | 0.00735 | 4.1% | 95.9% | 13.0% | 0.0% | 85.2% | 0.0% | 1.7% | 0.0% |
| `proc/fairbanks_cold` | 0.01997 | 1.3% | 98.7% | 24.0% | 71.9% | 0.0% | 2.4% | 1.6% | 0.0% |
| `proc/b8_fairbanks_m18k` | 0.04690 | 2.4% | 97.6% | 30.1% | 59.9% | 0.0% | 0.7% | 1.5% | 7.7% |
| **All 8 aggregate** | **0.01493** | **2.89%** | **97.11%** | **26.5%** | **57.1%** | **9.7%** | **1.5%** | **1.9%** | **3.1%** |

Aggregate step shares: `U_off 53.8%`, `U_precond 5.3%`, `U_freeze 3.0%`, `C_empty_off 1.4%`, `C_empty_on 0.7%`, `O_on_heat 23.0%`, `O_on_cool 9.8%`, `O_on_vent 3.0%`, `O_off 0.0%`. Summed loss across the 8 scenarios is `1031.7`; the four cold scenarios (`fairbanks_8`, `fairbanks_2`, `fairbanks_cold`, `m18k`) contribute `850.7` = **`82.5%`** of absolute dev loss. Absolute LB is therefore a heating-and-OA problem first, a cooling problem second.

**Verified energy decomposition (`v2_bucket_audit.json`, sums of `kW * step`):**

| Scenario | Gas (kW-steps) | OA heating penalty (kW-steps) | OA share of gas | `U_precond` gas / day | `U_precond` avg gas power | `O_on_heat` avg gas power |
|---|---:|---:|---:|---:|---:|---:|
| `atlanta_1` | 90,361 | 31,752 | 35.1% | small | - | - |
| `fairbanks_8` | 478,648 | 194,273 | 40.6% | 402 kWh/day | 267 kW | 111 kW |
| `fairbanks_2` | 678,369 | 382,112 | 56.3% | - | - | - |
| `fairbanks_cold` | 461,613 | 208,104 | 45.1% | - | - | - |
| `m18k` (extreme) | 1,063,431 | 508,003 | 47.8% | - | - | - |
| `denver_3` | 192,365 | 78,533 | 40.8% | - | - | - |
| `singapore_4` | 177 | ~0 | ~0% | - | - | - |
| `phoenix_6` | 63 | ~0 | ~0% | - | - | - |
| **Total all 8** | **2,965,027** (`247,086 kWh`) | **1,403,031** (`116,919 kWh`) | **47.3%** | - | - | - |

The OA term in `v2_bucket_audit.py:72-80` is `(1-r) * m_dot * cp * max(0, T_ret - T_out)`, which is the exact extra reheat energy caused by mixing cold outdoor air into return air relative to recirculating only: `m*cp*(T_dis - T_mixed) = m*cp*(T_dis - T_ret) + (1-r)*m*cp*(T_ret - T_out)` (mixed-air formula `air_handler.py:257-270`; supply-air selection `:271-290`; reheat energy `vav.py:375-395`). In `fairbanks_8`, `U_precond` gas is `12,067 kWh/month` (`402 kWh/day` over `1.5 h/day`) vs `O_on_heat` `26,029 kWh/month` (`868 kWh/day` over `7.8 h/day`). Preheat runs at `2.42x` occupied average gas power. `U_precond` OA penalty is `32.4%` of preheat gas; the remaining `67.6%` is envelope plus thermal-mass warming plus reheat inefficiency.

### 2.2 The Core Physical Mechanism Missed or Understated in the Dossier

1. **Mandatory ventilation floor while ON.** Every running AHU draws at least `30%` outdoor air (`max_recirculation = 0.7`; `air_handler.py:62, 199-203`), every VAV damper is at least `0.1` (`vav.py:65`), and flow scales as `sqrt(P / 2000)` (`vav.py:276-290`). At the floor `P = 200 Pa`, each zone has minimum flow fraction `0.1 * sqrt(200/2000) = 0.0316` of `Q_max = 2.0 m^3/s` (`building_train_8/fairbanks_8/config.gin:152,162-164`). With 10 zones per AHU, minimum OA flow is `10 * 0.0632 * 0.30 = 0.19 m^3/s` per AHU, giving a fixed sensible OA tax of `~229 W/K` per AHU: `8.0 kW/AHU` at `Delta T = 35 K` and `14.4 kW/AHU` at `Delta T = 63 K`. The only action that removes this tax is `AHU OFF`, because `run_command = OFF` zeroes airflow, fan, and OA (`air_handler.py:230-236`). This is why occupied duty-cycling (`O_off > 0`) is the single largest untapped lever in cold climates.
2. **Zero comfort penalty when empty.** `normalized_productivity_regret = 0.0` whenever `total_occupancy == 0` (`setpoint_energy_carbon_regret.py:216-218`). Night `U_precond` and `U_freeze` energy is therefore only justified by morning reachability and model safety, not by an imposed night temperature reward floor. The policy's heuristic `hours_to_comfort <= 9`/cold-guard lead is not an optimal reachability boundary.
3. **No hourly gas price/carbon arbitrage.** Gas denominator uses monthly mean gas price and fixed gas carbon (`supervisory.py:21-25, 67-82`), so heating reward savings come purely from reducing thermal energy, not from shifting gas in time. Electricity has TOU price `16/18/20 c/kWh` and hourly carbon `87.8-104.7 kg/MWh` (`supervisory.py:25-40`), so only cooling/electric load benefits from time-shifting and pre-cooling.
4. **Constant DX COP.** `compute_cooling_electrical_energy_rate = thermal / 3.5` always (`air_handler.py:67, 347-364`). There is no outdoor-temperature DX efficiency gain; the only cooling efficiency benefit from cool outdoor air is free economizer cooling when `T_mixed <= supply_air_temperature_setpoint` (`air_handler.py:271-290`, because `get_supply_air_temp` returns `T_mixed` in that case and `compute_thermal_energy_rate` subtracts `T_mixed`, yielding zero cooling load).
5. **Boiler/ASHP constraints for aggressive scheduling.** Boiler tank `1.5 m^3` with `6.27 MJ/K` capacity and `0.5 K/min` heating rate means burner thermal output can cover coil draw plus `~52 kW/AHU` ramp, but tank temperature cannot rise faster than `2.5 K/step` (`boiler.py:138-180`; `building_train_8/fairbanks_8/config.gin:145-147`). ASHP has `180 kW` max capacity and `COP = clip(3.2 + 0.05*(T_C - 7), 1, 5)`, which hits `COP = 1.0` below `-37 C` and is billed as electricity (`air_source_heat_pump.py:85-86, 151-170`). Any A2/A3 schedule must explicitly enforce these ramp/capacity limits; extreme cold ASHP buildings are the worst zero-shot case.

### 2.3 A2 Stress Test: Occupied AHU Duty-Cycling vs Slab/Wall Rebound

**Verdict on math: real, but net is smaller than the naive `-5% to -12%` claim unless OA elimination is explicitly counted.**

- `O_on_heat` is `57.1%` of aggregate dev loss (`59.9-76.0%` in cold/mixed scenarios). OA penalty is `45.3%` of `fairbanks_8` occupied-heating gas and up to `~56%` in `fairbanks_2`. A duty cycle that turns an AHU OFF for `30%` of occupied heating time removes `30%` of that OA penalty on those steps: in `fairbanks_8`, gross savings `~0.30 * 11,798 kWh/month = 3,539 kWh/month`, about `13.6%` of `O_on_heat` gas and `~8.8%` of total scenario loss, before rebound. That is a large real ceiling.
- **Rebound accounting:** From `fairbanks_8`, non-OA `O_on_heat` gas is `(312,347 - 141,582)/2823 = 60.5 kW` at mean `T_out ~263.7 K` and zone `~294 K` (`Delta T ~30 K`), giving an effective envelope-plus-other conductance of about `2.0 kW/K` (`CHECK`: first-principles split, to be measured by oracle). Holding an average zone temperature `1.5 K` higher during storage-based pre-charge increases envelope loss by `~3.0 kW`, about `2.7%` of occupied gas. A storage cycle also has round-trip efficiency `<1` and slab/wall conduction lag (`C_slab`/`C_wall` large, interior film coupling finite). Expect rebound plus charge cost to eat `20-40%` of gross OA savings, especially in heavy masonry. That leaves `~5-8%` of cold-scenario loss net from A2, not `12%`.
- **Fast air vs slow mass:** Air CV time constant is minutes (`C_air = 3.62 kJ/m^2K`; `observer.py:25-27`; dossier values consistent), while slab/wall nodes respond over 2-6 h plus. A naive phase-locked PWM that turns all AHUs off together while only air is warm will cross the lower comfort bound in 10-20 min and pay the steep `0.6 * dev/5` penalty. A safe design must pre-charge slab/air to a predicted buffer using the slow-mode forecast, leave heterogeneous zones individually guarded (worst-zone hard constraint per AHU), and cap simultaneous on/off transitions to avoid boiler/ASHP ramp saturation.
- **Hot climates:** OA cooling penalty is much smaller: at `T_out ~302 K`, `T_ret ~296 K`, mixed-air OA adds only `~0.6 K` to an `~11.6 K` cooling coil delta, roughly `5%` of cooling load; fan electric is `~6%` of cooling electric in Singapore/Phoenix. Duty cycling in cooling saves maybe `2-4%` of cooling loss plus modest fan energy, not 10%. A2 is primarily a cold-heating lever.
- **Net budget contribution:** `+3` to `+6` LB points (i.e. `3-6%` of V3 score, `0.0003-0.0006`), with medium-low confidence until Stage 4A oracle confirms achievable `O_off` fraction with zero comfort misses.

### 2.4 A3 Stress Test: "Start Late" Morning Preconditioning vs Physically Unavoidable Energy

**Verdict on math: largest single potential lever, but the avoidable fraction is unknown and must be measured, not assumed.**

- Cold-scenario `U_precond` loss shares: `29.3%` (`fairbanks_2`), `29.9%` (`atlanta_1`), `30.1%` (`m18k`), `31.0%` (`fairbanks_8`), `24.0%` (`fairbanks_cold`), plus `U_freeze` `7.7%` in `m18k`. This is the biggest single bucket in cold scenarios and is driven by heuristic preheat timing: `v2_bucket_audit.py:97` labels `h_to <= 9`; policy uses `_compute_cold_guard_and_wakeup` and `is_precond_k` in `switched_mpc.py:1101-1108, 1215`, not an exact reachability calculation.
- **What is physically unavoidable:** (i) raising zone air/slab/wall state enough to be `>=294 K` for any occupied zone at `06:00`; (ii) envelope and OA losses incurred during the shortest feasible high-power warm-up interval; (iii) comfort penalty if the building misses `06:00`, which is massive per step. Building `b8` floor area from the floor plan is `77,127 interior CVs * 0.04 m^2 = 3,085 m^2`; using dossier heat capacities (`~203-276 kJ/m^2K` air+slab+wall) a full 5 K swing of the whole building would require `~860-1,170 kWh` thermal, larger than observed `U_precond` gas of `402 kWh/day` in `fairbanks_8`. Therefore the actual overnight slab/wall swing is much less than 5 K or not all mass is coupled; the exact stored-energy change must be read from simulator states in Stage 4A (`CHECK`).
- **What is avoidable:** starting preheat too early and holding zones near `294 K` while paying envelope+OA losses; maintaining an overly conservative night floor (`night_lo`, `precond_lead_h` in V2 `supervisory.py:144-160`); and running AHUs during `U_freeze` for many hours before dawn at extreme cold (`m18k U_freeze`: `1,785` steps, `~83.6M kW-steps` gas = `~6,967 kWh/month`, ~`7.9%` of scenario gas). In `fairbanks_8`, preheat OA penalty is `32.4%` of preheat gas; delaying the start shortens both OA and envelope loss during preheat, while the minimum mass-warming energy is fixed. A plausible avoidable fraction is `30-50%` of `U_precond + U_freeze` loss (`~9-15%` of cold-scenario loss, `~7-12%` of aggregate dev loss, cold-weighted LB headroom `~4-9` points), but this is `CHECK` until Stage 4A measures the exact reachability-constrained minimum against V3 replay.
- **EOD coast/boiler drain caveat:** `U_off` is only `1.5%` of aggregate dev loss, and boiler drain/KKT HWS are already active defaults (`switched_mpc.py:50-55, 1332-1379`). Do not count boiler drain or EOD coast as a new large lever. A3's real headroom is morning reachability plus avoiding unnecessary shoulder-hour preheat, not `U_off`.

### 2.5 First-Principles Basis-Point Budget Across A1-A6

Units: "LB points" = relative percent of V3 `0.01000` (`1 LB point = 0.0001 score = 1.0%`). Ranges are net expected contribution after rebound/overlap, not additive independent gross ceilings.

| Lever | Verified physical mechanism | Gross potential | Net LB budget (central/range) | Confidence / dependency |
|---|---|---:|---:|---|
| **A1** 3-timescale observer | Better 1-12 h forecasts of slab/wall pullback, enabling safe A2/A3; alone only reduces conservative margins | 1-2% | **+0.5 to +1.5** (central +1.0) | Medium; must beat V2/V3 multi-step RMSE by >20% and not drift on omitted `floor_plan`/`zone_map` |
| **A2** occupied AHU off/duty cycle | Remove mandatory 30% OA heating penalty and fan/exhaust work during occupied OFF steps; primarily heating | 5-9% cold; 1-2% cooling | **+3 to +6** (central +4.5) | Medium-low; hard worst-zone comfort constraint; rebound eats 20-40% of gross; Stage 4A oracle kill gate |
| **A3** exact morning reachability + full-day OCP + EOD | Cut avoidable `U_precond`/`U_freeze` envelope+OA losses and over-early preheat; not boiler drain (already default) | 7-13% | **+3 to +7** (central +5) | Medium; depends on measured avoidable fraction; must use bounded observer and hard `06:00` barrier |
| **A4** exact cost model + joint plant optimization | Fix fake `econ_disc`; exact COP=3.5/free-cooling piecewise; exact fan `Q*P/eta`, damper/reheat coupling; safe weight ramp; drop unobserved lone-zone shedding | 2-4% | **+1 to +3** (central +2) | Medium-high for cost-model bug fix; low for blind `1.0x` weights/margin removal |
| **A5** full 3K deadband pre-cooling/arbitrage | TOU/carbon electricity swing (`~24%` weight range) plus economizer free cooling; no DX weather-efficiency bonus (COP constant 3.5) | 2-5% of cooling loss; <1% of cold loss | **+0.5 to +1.5** (central +1.0) | Medium-low absolute LB; fold into A3/A4 OCP, no separate path |
| **A6** learned residual / differentiable MPC | Could correct unmodeled physics or occupancy allocation | 0-3% | **0 to +2** (central +0.5, high variance) | Low; defer; reward-hacking and hidden-generalization risk; not on critical path |
| **Policy physical-model bug fix** | Exact `econ_disc` cooling model; exact OA/reheat accounting; exact fan power | 1-2% of hot/mixed loss | **+0.5 to +1.5** (central +1.0) | Verified code/phys mismatch; quick win in hot scenarios |
| **Overlap/risk haircut** | A2/A3/A4 share OA/envelope load and observer error; selection risk | - | **-2 to -4** on sum | Apply before central estimate |

**Central additive net after haircut:** `~8-11 LB points` (`0.0089-0.0092` local expected if all gates pass), consistent with the Section 1 point estimate `0.0091` and p10-p90 `0.00865-0.00955`. To reach `-16%` (`0.0084`) one needs top-of-range A2 and A3, low rebound, and a hidden climate mix weighted toward cold scenarios; it is not the base case.

### 2.6 Major Levers / Bugs Still Unnoticed in the Dossier

1. **Exact cooling-COP policy bug:** `switched_mpc.py:439-443` uses `econ_disc = 0.06` when `T_out < mean_zhi - 2` (reasonable free-cooling branch) but `(1 + 0.30*max(0, T_out - mean_zhi)/10)/3.5` otherwise. At `T_out = 308 K`, `mean_zhi = 297 K`: policy cost `0.38/kW` vs true simulator `0.286/kW` (`air_handler.py:347-364`), a `~33%` over-penalty. This distorts A2/A4/A5 cooling allocation and pre-cooling decisions in hot climates. Replace with exact piecewise simulator model: if `T_mixed <= T_sa_setpoint`, cooling electric is zero (economizer/free cooling) aside from fans; else `electric = m_dot * cp * (T_mixed - T_sa) / 3.5`.
2. **OA heating penalty is the dominant controllable energy term:** `47.3%` of all dev gas, not a secondary reheat detail. The dossier discusses reheat and pre-cooling but under-weights `(1-r)*m*cp*(T_ret - T_out)`. The objective should explicitly price OA exposure per AHU-on step.
3. **Zero-occupancy reward asymmetry:** night comfort penalty is exactly zero (`setpoint_energy_carbon_regret.py:216-218`), so the only reason to run night heat is reachability. The current heuristic `h_to <= 9` window (`v2_bucket_audit.py:97`) is a policy artifact, not a physical requirement.
4. **Per-AHU minimum flow floor taxes every ON step:** at `P=200 Pa` and `d=0.1`, minimum OA flow cannot be reduced further while on. Static pressure is already near the floor in cold flow probes (`mean_p_on 200-209 Pa`), so A2 is the only way to cut the floor tax.
5. **Fan electric power is small compared with heating gas in cold climates:** `fairbanks_8` total fan energy `6,608 kW-steps` (~0.76 kW average over all steps) vs gas `478,648 kW-steps`; do not oversell fan savings. In hot climates fan is ~6% of electric, still secondary to AC.
6. **Existing defaults shrink A3/A4 claimed novelty:** boiler drain, KKT HWS, full unocc shutoff, EOD exact weights, adaptive margins are already in V2/V3 (`switched_mpc.py:49-80`). Only incremental gains count.

---

## 3. Pillar-by-Pillar KEEP / MODIFY / KILL Table

| Pillar | Decision | #1 hidden bug / zero-shot failure mode | Exact mathematical fix |
|---|---|---|---|
| **A1** 3-timescale physics-normalized online system ID | **MODIFY** | **(1) Parameter divergence and unobservability:** wall/envelope node temperature is not directly observed; unconstrained per-zone RLS/EKF can drift on unseen construction (`heavy_masonry`, `curtain_wall`), omitted `floor_plan`/`zone_map`, or `-42 C` polar stress, recreating V3 `L1_wake` `+5.9-7.2%` regression and `+3.8 K` morning tails caused by slow wall pullback (`observer.py:182-190`; `switched_mpc.py` cold guard `:237+`). **(2) Runtime/NaN risk** across dynamic `(K,V)` if covariance/regularization not bounded. | Expose explicit states `x = [T_air, T_mass, T_env]` with fixed physics prior matrix from construction defaults and optional floor plan/zone map priors (`topology.py:91-160`); adapt only bounded scalars `(UA, g_mass, alpha_scale)` with trust region (e.g. `+/-30%` around prior), covariance floor/ceiling, Joseph update, and innovation gating. Require multi-step open-loop forecast RMSE (15/60/180 min) to improve `>=20%` over V3 before enabling; fall back per-zone to V2/V3 observer on NaN/innovation breach/omitted geometry. Never pass raw wall temperature as a control constraint unless robustly bounded. |
| **A2** Occupied AHU switched MPC / phase-locked PWM (`O_off > 0`) | **MODIFY (KEEP core, drop hard PWM)** | **Heterogeneous-zone shared-AHU drift + 1-step lag:** one AHU serves 10 zones; an ON/OFF command affects all; fast air responds in minutes while slab/wall pullback differs by zone and construction. Forcing a phase-locked OFF with a biased observer will cross the `294 K` lower bound or `297 K` upper bound and pay `0.6*dev/5` per occupied step (quadratic beyond 5 K). In extreme cold, pre-charging to the top of the band raises envelope loss and may exceed boiler ramp / ASHP `180 kW` capacity; synchronized restarts can saturate plant. | Formulate per-AHU mixed-integer receding-horizon problem: binary `u_AHU(t)` plus continuous `(T_sa, P_stat, r, d_v, v_rh)` minimizing exact expected reward + hard per-zone terminal/recursive constraints `T_z(t+k) >= 294 + guard_z(t+k)` and `<= 297 - guard_z(t+k)` for all zones served, using worst-case observer uncertainty over the next 1-2 lag steps. Only allow OFF when predicted drift time from current charged state exceeds `>= 2` steps with explicit margin, and predicted `Delta J` (OA + fan savings minus extra envelope/storage loss) is positive. Enforce min-on/min-off dwell, per-zone guard, and plant ramp/capacity constraints (`boiler.py:138-180`, `air_source_heat_pump.py:85-86,151-170`). Do not use fixed `depth=0.35-0.55` pulse heuristics; Stage 4A oracle must prove achievable `O_off` fraction and zero comfort cost. |
| **A3** Full-day multi-step OCP (`00:00-19:00`) for start-late, EOD coast, tank drain | **MODIFY (KEEP as core, rewrite as convex RHP)** | **Nonconvexity + arrival/occupancy tail:** full 19 h mixed-integer nonlinear OCP cannot meet `<5 ms/step`; an optimistic start-late schedule misses `06:00` (arrival can happen at 06:00 sharp) or extends past 19:00 if departure is stochastic; boiler tank ramp and ASHP saturation can make schedule infeasible; V3 L2/L3 bugs already showed `p_max` coasting, ASHP diversity drop, and `310 K` drain failures. | Use receding-horizon convex LP/QP (blocked, warm-started, `<= 15-30` s lookahead but compute each 5-min step in `<3 ms`) with exact linear/quadratic reward costs and hard `06:00` reachability constraints derived backward from max heating/cooling power and worst-case wall pullback. For EOD use exact occupancy survival `P(N_{t+k}>0 | N_t) = 1 - (1 - (1 - 1/36)^k)^{N_t}` (`randomized_arrival_departure_occupancy.py:99-143`) in chance constraints, but keep a hard guard (`zlo+0.5 K`, `zhi-0.5 K`) that overrides speculative coasting. Include explicit `T_tank` with `310 K` drain floor only when no coil demand and `max_h_def < 0.5 K` (`switched_mpc.py:1359-1373`), enforce boiler ramp and ASHP capacity/COP, and fail closed to V2/V3 action if LP is infeasible or forecast error is large. |
| **A4** Exact soft-l1 per-zone joint co-optimization, zero artificial margins, `1.0x` weights | **MODIFY (KEEP exact cost/plant; KILL lone-zone shedding and blind margin removal)** | **Unobserved per-zone occupancy + tail blow-up:** policy sees only building-wide `num_occupants`, so "lone-zone micro-shedding" can shed the one occupied zone and trigger full productivity penalty for that person; removing `0.12-0.22 K` margins and lowering weight scales to `1.0x` with a biased observer causes comfort excursions and `>5K` tails on hidden heavy-wall buildings. Separately, current `econ_disc` over-prices hot cooling by up to 33%. | Keep robust per-zone safety margins derived from forecast residual covariance (e.g. `margin_z = min(0.25, k_sigma * sigma_z)` with hard guard `0.5 K` inside band unless an explicit expected-value gain exceeds the worst-case shortfall bound); ramp weights toward `1.0x` only after Stage 4A/4C verifies forecast calibration and zero `>5K`. Merge per-zone plant optimization (`P_stat, T_sa, d_v, v_rh`) into the same convex solver with exact fan `Q*P/eta` (`air_handler.py:366-383`) and exact VAV sqrt pressure flow (`vav.py:276-290`), and replace `econ_disc` with the true piecewise model: free cooling if `T_mixed <= T_sa_set`, else `m*cp*(T_mixed - T_sa)/3.5`. Drop lone-zone shedding; if occupancy inference is ever built, require per-zone detection accuracy `>90%` on dev before use. |
| **A5** Full `3.0 K` deadband morning economizer pre-cooling / thermal arbitrage | **MODIFY (fold into A3/A4 OCP; low priority)** | **Wrong efficiency premise + storage loss:** dossier assumes temperature-dependent COP benefit from cool morning air, but simulator DX COP is constant `3.5` (`air_handler.py:67,347-364`). Pre-cooling 3 K increases envelope heat gain and slab storage losses (`eta_storage < 1`) while TOU/carbon electricity weight swing is only `~24%` peak-offpeak (`supervisory.py:25-40`); night/morning pre-cooling can also conflict with `U_precond` and exceed the `1-step` lag/reheat capacity. | Do not build a separate A5 path. Expose the full comfort band in the A3/A4 OCP with explicit storage efficiency accounting: pre-cool only if predicted peak-period reward weight times shifted cooling exceeds charging cost + added envelope gain + storage loss by a safety margin (e.g. `>=5%`); use free economizer cooling first when `T_mixed <= T_sa_set - 0.5 K`, cap target `<=296.4 K` to avoid upper-bound overshoot, and require Stage 4A oracle net delta before enabling. |
| **A6** Optional learned/differentiable-MPC residual | **KILL on critical path (defer to optional Slot B)** | **Hidden-distribution and reward-hacking risk + schedule risk:** 29 days is insufficient to train and fail-closed validate a learned residual across unseen constructions, omitted floor plans, ASHP vs boiler, `-57 C` cold, and varied `(K,V)`. Surrogates can exploit simulator quirks; the owner's own anti-reward-hacking work warns against optimizing an uncalibrated surrogate. It also competes for time with A2/A3, which hold the verified headroom. | Remove from V4 critical path. Only consider as a frozen residual ensemble after pure physics OCP clears `<0.0091` dev/holdout with zero `>5K`; train strictly on procedural `sbsim` scenarios, use causal features only, include a fail-closed OOD check and fallback to physics policy when prediction/state deviates. Otherwise keep Slot B locked to `59272988` (`0.01013`) as the safe hedge. |

**Gate-level summary:** Build only **one merged V4 package** (`src/sb_ctrl_v4/`) implementing the modified A1 observer + A2/A3/A4/A5 convex receding-horizon hybrid OCP. Do not implement six code paths or six sweeps.

---

## 4. Minimal Bug-Proof Stage 4A Oracle and Diagnostic Specification (<= 1 Day)

**Objective:** Falsify weak pillars and measure verified headroom per lever on real `sbsim` in `<= 1 day` wall clock on Speed `ps` (or Colab), with zero holdout inspection. All new scripts go in `scripts/v4_stage4a/` (executor creates; this audit does not edit). Scenarios: dev only, explicitly `building_train_2/{fairbanks_2,phoenix_6}`, `building_train_5/{denver_3,singapore_4}`, `building_train_8/{atlanta_1,fairbanks_8}`, plus `proc_tight/fairbanks_cold` and extreme `proc_shift/b8_fairbanks_m18k`; optionally one `k1_v10_ashp` stress case from the existing scenario generator metadata. Never `conf-15`/`audit-18`.

### 4A.1 Exact V3 step-level audit (reproducible, no Windows paths)
- Re-run locked V3 `d08_g100_L5s2_253` (and V2 anchor if needed) on the 8 dev scenarios; verify logged policy hash. For each 5-min step log: reward components `0.6p`, `0.2c`, `0.2e`; recomputed reward; `total_occupancy`; `is_comfort_mode`; `hours_to_comfort`; per-AHU on/off, `P_stat`, `r`, flow, supply temperature; per-zone temperature, damper, reheat valve, reheat power; fuel split gas/electric, fan, pump, tank temperature/loss; OA enthalpy-deficit penalty; and exact stored thermal energy proxy `sum_z C_air*T_air + C_slab*T_slab + C_env*T_env` using simulator state.
- Gate: recomputed reward equals `rr.agent_reward_value` within `1e-9` on all steps; bucket totals reconcile to logged totals within `1e-6` relative. Output JSON/MD only.
- Report new diagnostics beyond the old bucket table: exact OA share per bucket, mass stored-energy change per preheat event, fraction of `U_precond`/`U_freeze` attributable to envelope vs OA vs mass warming, and static-pressure/fan headroom.

### 4A.2 Real-simulator replay oracle with energy parity gate
- Implement a deterministic replay harness that applies a recorded action sequence to a fresh `sbsim` environment and reproduces state/trajectory. Then add snapshot/restore or shadow-branch replay: at selected step `t0`, clone/fork the true simulator state (zone CV temperatures including slab/wall fields, tank temperature, occupancy RNG state, weather pointer) and roll forward candidate counterfactual actions in real `sbsim`; compare to real `sbsim` replay, not a custom energy surrogate.
- If any reduced/surrogate model is used for fast inner search, it must pass closed-loop acceptance:
  - one-step thermal/reward prediction parity at `>=1,000` random dev states: max error `<=1e-6` relative;
  - 24 h open-loop rollout from 30 random states: gas/electric/carbon error `<=1%` each, productivity/reward error `<=0.5%`;
  - full V3 replay on all 8 dev scenarios: total gas `<1%`, total electricity `<1%`, total carbon `<1%`, mean reward per scenario `<0.5%`. On V3 replay specifically, target `<0.2%` because actions are exact.
- Hard fail-closed: if parity fails, abort Stage 4A and report failure; never tune V4 against a failed oracle. Verify exact equations: constant COP `3.5` (`air_handler.py:67,347-364`), fan `flow*P/eff` (`:366-383`), mixed air `r*T_ret+(1-r)*T_out` (`:257-270`), flow-weighted return mixing (`simulator_flexible_floor_plan.py:693-756`), VAV flow `d*Qmax*sqrt(P/2000)` (`vav.py:276-290`), discharge cap `308.15 K` (`vav.py:79`), internal gain step `10 W/m2` / standby `0.2` (`simulator_flexible_floor_plan.py:429-452`), occupant `70 W` (`:454-466`), ASHP capacity/COP (`air_source_heat_pump.py:85-86,151-170`), boiler tank balance (`boiler.py:138-180`), occupancy survival (`randomized_arrival_departure_occupancy.py:99-143`).

### 4A.3 Counterfactual ceiling experiments (falsification gates)
Run perfect-foresight/local-search counterfactual schedules on real `sbsim` snapshots for the 8 dev scenarios (selected representative days + one full-day replay per scenario). Each experiment reports net reward delta vs V3, comfort violation steps (`>0.1 K` outside band, `>2 K`, `>5 K`), fuel savings, rebound cost, and oracle ceiling.

1. **Occupied AHU-off duty-cycle ceiling (A2):**
   - At each occupied heating step, evaluate forcing one AHU OFF for `1-6` consecutive steps while other AHUs stay on, with V3/optimal pre-charge to upper band prior. Enforce hard constraint: no occupied zone below `294.05 K` or above `296.95 K` (allow tiny numerical tolerance only) and zero `>5 K`.
   - Report achievable `O_off` step fraction, net reward delta vs V3, OA/fan savings, extra envelope/storage cost, and worst-zone temperature.
   - Also test simultaneous vs staggered AHU off to measure boiler/ASHP ramp conflicts.
   - **Kill gate:** if best safe net delta `<2%` on cold scenarios (`fairbanks_8`, `fairbanks_2`, `fairbanks_cold`, `m18k`), drop A2 or reduce to mild/transition tuning only.
2. **Morning start-late reachability ceiling (A3):**
   - From V3-reset snapshots at `21:00`, `00:00`, and `03:00`, search feasible preheat start times and supply-water/AHU trajectories that hit `294 K` in every occupied zone by `06:00` with zero comfort violation. Use real replay.
   - Decompose gas into unavoidable stored-mass energy (exact simulator state delta), unavoidable envelope loss over the minimal warm-up interval, and avoidable envelope+OA loss avoided by delaying start vs V3 `U_precond`; include `U_freeze` in extreme cold.
   - **Kill/scope gate:** if avoidable fraction `<20%` of V3 `U_precond+U_freeze` loss, shrink A3 to EOD/guard only; if `>=35%`, make A3 primary. Record whether preheat at `-42 C`/ASHP capacity is feasible under `0.5 K/min` tank ramp and `180 kW` ASHP.
3. **Full-deadband storage/EOD ceiling (A5 and A3 EOD):**
   - Roll out candidate pre-cooling (hot/mixed days) and pre-charge/EOD coast (heating days) within `[294,297] K`; report storage efficiency `eta = usable shifted thermal load / charging thermal load`, net reward delta, and peak electricity/carbon shift. Test assertion: constant COP `3.5` means no DX efficiency benefit; any benefit must come from free economizer cooling or TOU/carbon weights.
   - **Kill gate:** if net `<=0` in hot scenarios, keep A5 disabled and rely on A3/A4 only.
4. **Observer forecast and margin/weight ceiling (A1/A4):**
   - On dev trajectories, fit V2/V3 observer vs proposed 3-state bounded observer; measure open-loop multi-step RMSE at 15/60/180 min per zone and worst-zone; require `>=20%` RMSE reduction at 60 min and no tail regression to justify A1.
   - Replay V3 actions with true reward weights (`1.0x`) and zero artificial margin to estimate gross headroom, then add worst-case forecast error barrier; report safe weight/margin setting that has zero dev `>5K` on 8 dev + `train_proc` stress. **Kill gate:** if `1.0x` weights/margin removal cannot hold zero `>5K` with observer uncertainty, keep risk-adjusted weights in Stage 4B.

### 4A.4 Decision artifact and go/no-go
- Write `reports/v4_stage4a/oracle_bound.md` + JSON summarizing: parity status, per-lever oracle net ceiling, overlap-adjusted combined dev headroom, and explicit decision:
  - **STOP** if parity fails (`>1%` fuel or `>0.5%` reward): fix oracle, no V4 code.
  - **FALLBACK_LOCK_V3_V2** if combined safe oracle headroom is `<8%` dev (below local-to-LB target): do not spend 29 days; keep V3 Slot A + V2 Slot B, only fix P2 docs/path bugs.
  - **BUILD_NARROW_V4** if `8-11%` dev: implement merged A2/A3/A4 OCP only, 4-6 pre-registered configs, no A5/A6.
  - **BUILD_FULL_V4** if `>=11%` dev: implement merged observer + A2/A3/A4/A5 convex OCP, 10-12 pre-registered configs max.
- Runtime budget: 8 scenario baseline replays at ~6-12 min each on Speed `ps` (`OMP_NUM_THREADS=1`), 8-way parallel = `< 20 min` wall; `<= 800` short snapshot counterfactual rollouts (`<= 3 h` each? no, snapshot window rollouts limited to 1-2 days) bounded to `<= 100` CPU-hours, comfortably `< 1 day` at `<= 32` CPUs. All Speed jobs follow the strict compliance block: `sbatch -p ps -t 7-00:00:00`, `<= 32` total CPUs across all `$USER` running/pending jobs, `<= 4` GPUs, no login-node compute, `OMP_NUM_THREADS=1`, explicit `--mem`, `$SLURM_TMPDIR` staging with cleanup trap.

---

## 5. Recommended 29-Day Gated Execution Plan and Slot A/Slot B Portfolio

Deadline: `2027-01-15 23:59 UTC`; today `2026-12-17`; 29 days including weekends. All Speed jobs obey the mandatory compliance rules (`sbatch -p ps -t 7-00:00:00`, `<=32` CPUs, `<=4` GPUs, no login-node compute, pinned BLAS threads, cleanup traps, one watcher ending on terminal `sacct`).

| Phase / Dates | Work | Pre-registered Gate / Decision |
|---|---|---|
| **Stage 4A: Days 1-2 (Dec 17-18)** | Run audit + parity replay + 4 counterfactual ceilings on dev 8. Fix README/P2 doc paths if time (no src edits). | Parity `<1%` fuel / `<0.5%` reward. Oracle combined dev headroom `<8%` -> lock V3+V2 and stop; `8-11%` -> narrow V4 (A2/A3/A4 only); `>=11%` -> full merged V4. No `src/sb_ctrl_v4/` before PASS. |
| **Stage 4B: Days 3-7 (Dec 19-23)** | Build isolated `src/sb_ctrl_v4/` clean-sheet: bounded 3-state observer (A1 modified), one convex receding-horizon hybrid OCP merging A2/A3/A4/A5, exact simulator cost equations (constant COP 3.5, OA term, fan power, VAV flow, tank/ASHP limits), fail-closed fallback to V2/V3 action. No changes to locked V3 `src/sb_ctrl_v3/` or V2 `src/sb_ctrl/`. Unit tests: deterministic mock, NaN/Inf, physics parity, infeasible fallback, dynamic `(K,V)`. | Smoke dev-6 improves vs V3, zero crash, active `(K=12,V=120)` latency `<=5 ms/step` (target `<=3 ms/step`); code import isolation AST-clean (no `smart_buildings` imports in policy path). |
| **Stage 4C: Days 8-13 (Dec 24-29)** | Dev-30 evaluation + `train_proc` stress matrix (extreme `-57 C`, `heavy_masonry`, `curtain_wall`, omitted `floor_plan`/`zone_map`, ASHP `k1_v10_ashp`, varied `(K,V)`). At most 12 pre-registered configs total; use Morris/QMC one-factor screening, not grid sweeps. No holdout. | Local dev mean improvement `>=11%` vs V3 (to yield `>=8%` LB after ~0.72 transfer), `>=80%` scenario wins, zero `>5K` on all dev+stress, worst `dWK <= +0.50 K`, `pol_ms <=5.0`, Kaggle offline runtime projection `<=9 h` (target `<=4 h` end-to-end, policy overhead `<=2.5 ms/step`). If gate fails after one bug-fix iteration -> `LOCK_V3_V2`, stop V4. |
| **Stage 4D: Days 14-16 (Dec 30-Jan 1)** | Freeze code hash, `policy_kwargs`, config; write `reports/v4_preregistration.md` with exact holdout gates; package clean offline Kaggle notebook; verify gateway parity on one small scenario (`0.0` diff), self-contained imports, output schema; no holdout access. | Frozen hash recorded. Any code/config edit after freeze requires returning to Stage 4C and re-freezing; no post-holdout edits. |
| **Stage 4E: Days 17-19 (Jan 2-4)** | One-shot holdout `conf-15` + `audit-18` exactly as V3 protocol (66 tasks), deterministic; no early peeking, no parameter changes. | Pass all: pooled improvement `>=5%` vs V3 (stretch; minimum `>=3%` worth promoting), `conf-15 >=10/15` wins, `audit-18 >=12/18` wins, `0.000% >5K` on `33/33`, unconditional worst `dWK <= +0.50 K` (no waiver assumed), `pol_ms <=5.0`, runtime `<=9 h`. If any fail -> lock `{V3 59971136, V2 59272988}` and stop. |
| **Stage 4F: Days 20-23 (Jan 5-8)** | If holdout PASS: submit V4 once to Kaggle as Slot A; validate runtime on largest scenario (`<=9 h` hard cap) and completion; no Public-LB-driven tuning. If holdout FAIL: finalize locked V3/V2 pair in Kaggle UI; do not submit V4. | Submission `COMPLETE`, runtime `<=9 h`, output valid; Public LB is recorded once, not used to iterate. |
| **Stage 4G: Days 24-27 (Jan 9-12)** | Contingency: fix only infrastructure/packaging bugs if submission fails (no new architecture). Optional Slot B learned residual only if (i) V4 Slot A holdout PASS and Public LB `<=0.0093`, (ii) physics work frozen, (iii) Colab/Speed budget permits, (iv) residual passes fail-closed parity/zero `>5K` gate; otherwise skip A6. Build ablation table for paper track. | Slot B learned residual default KILL unless all four conditions hold and it beats V2 on dev+stress. |
| **Final Lock: Days 28-29 (Jan 13-14)** | Final Kaggle UI selection before `2027-01-15 23:59 UTC`; verify two final submissions selected; archive audit trail. | **Portfolio:** if V4 passes Stage 4E+4F: Slot A = V4, Slot B = Locked V2 `59272988` (`0.01013`) as pre-registered hedge (or Locked V3 `59971136` if owner prefers expected-score dominance over architecture diversity; V3 weakly dominates V2 on public/holdout, but V2 is the board's preselected safe tail hedge). If V4 does not pass: Slot A = Locked V3 `59971136` (`0.01000`), Slot B = Locked V2 `59272988` (`0.01013`), retiring V1 `59216721` (`0.01032`). Never leave fewer than 2 valid completed submissions. |

**Strict holdout hygiene reminder:** Do not inspect `conf-15` or `audit-18` trajectories during Stage 4A-4D. Stage 4E is one-shot after code/kwargs freeze; if it fails, no second holdout attempt and no post-hoc kernel edits. Public LB is recorded once after submission; no Public-LB iteration.

---

## 6. Verified-Clean List and Unverified / Error List

### 6.1 Verified against ground truth (exact citations)
- Reward weights `0.6 / 0.2 / 0.2`: `data/raw/smart_buildings/training_scenarios/building_train_8/fairbanks_8/config.gin:286-288`; `data/raw/smart_buildings/smart_control/utils/floor_generator.py:1536-1538`; reward weighted average and zero when `total_occupancy == 0`: `setpoint_energy_carbon_regret.py:216-218, 332-336`.
- Comfort shortfall: linear `dev/5` up to 5 K, quadratic `1 + ((dev - 5)/5)^2` above 5 K: `base_setpoint_energy_carbon_reward.py:80-118`; `productivity_deviation_ref = 5.0`: `:26-29`.
- Normalization scales `80,000 W/AHU` electricity and `205,000 W/AHU` gas: `energy_scale.py:43-44`; exact marginal weights and TOU/carbon tables: `src/sb_ctrl/policies/supervisory.py:25-82`.
- Simulator AHU: min static pressure `200 Pa` (`air_handler.py:59`), max recirculation `0.7` clamped (`:62, 199-203`), constant cooling COP `3.5` (`:67, 347-364`), mixed-air formula (`:257-270`), supply temp selection (`:271-290`), fan power `flow_rate * static_pressure / fan_efficiency` (`:366-383`).
- Simulator VAV: design static pressure `2000 Pa`, min damper `0.1`, max discharge `308.15 K` (`vav.py:58, 65, 79`); flow formula `damper * max_flow * sqrt(P/2000)` (`:276-290`); reheat effectiveness/discharge cap (`:316-395`).
- Flow-weighted return-air mixing: `simulator_flexible_floor_plan.py:693-756`; internal gain `10 W/m2` with standby `0.2` and occupant `70 W` (`:93-95, 429-466`); config values in `phoenix_6/config.gin:124-129, 145-147, 164, 316-317` and `fairbanks_8/config.gin:145-164, 172-199, 229-239`.
- Boiler tank energy balance and standing loss: `boiler.py:138-181, 314-352`; ASHP `180 kW`, `COP = clip(3.2 + 0.05*(T_C - 7), 1, 5)`: `air_source_heat_pump.py:85-86, 151-170`.
- Occupancy windows/config: `phoenix_6/config.gin:337-348`; event probability `1/n_halfway`, `p = 1/36` for 6-hour half-window: `randomized_arrival_departure_occupancy.py:99-143`.
- Locked policy defaults and existing features: `switched_mpc.py:33-36, 49-80, 439-443, 1110-1116, 1246-1252, 1332-1379`; V3 flags: `switched_mpc_v7.py:45-64`.
- Dev diagnostics numbers: recomputed from `reports/v2_diagnostics/reviewer_probe/v2_bucket_audit.json`; flow probe readings: `v2_flow_probe.json`; old oracle failure: `reports/v3_diagnostics/v3_multistep_oracle_bound.md`.
- Holdout / preregistration status: `reports/v3_preregistration.md:108-112`, `PROJECT_BOARD.md:6, 180-181`; stale summary decision: `reports/holdout/v3_stage3e/summary.md:3`, `summary.json` decision_code `NO_V7_SUBMISSION`.

### 6.2 Dossier errors / misleading claims
1. **False cooling effective COP formula (major):** dossier claims `P_AC/Q_cool = (1/3.5)*(1 + 0.30*(T_out - T_z)/(T_z - T_sa))`; actual simulator uses constant COP `3.5` (`air_handler.py:67, 347-364`). The `0.30` expression is only policy heuristic `econ_disc` (`switched_mpc.py:439-443`).
2. **Observer description off:** dossier calls it a "1-hour lumped-mass `ObserverV2` (`beta=0.08`)". Actual V2/V3 uses `TAU_BANK_H = [1.5, 2.5, 4.0, 6.0, 8.0]` with `BETA_BANK = 1/(1+12*tau)` and fast slab filter `beta_fast = 0.08` plus online kappa/RLS (`observer.py:25-29, 182-190`; `observer_v2.py:138-144, 572-605, 721-755`). It still lacks an explicit wall/envelope node, but the characterization as a single 1-hour lumped mass is inaccurate.
3. **Already-implemented "V4" features:** boiler tank drain, KKT HWS, adaptive margins, full unoccupied shutoff, and EOD exact weights are defaults in locked V2/V3 (`switched_mpc.py:49-80, 1110-1116, 1246-1252, 1332-1379`). Counting them as new V4 pillars overstates headroom.
4. **Lone-zone shedding is not observable:** only building-wide `num_occupants` is observed; per-zone occupancy enters reward only (`simulator_flexible_floor_plan.py:612-668`). "Selective lone-zone micro-shedding" as written is not implementable without a validated per-zone occupancy estimator.
5. **Holdout record drift:** `summary.md` says no V7 submission, board/prereg addendum says owner waiver and submitted scored `59971136`; authoritative status needs annotation (`P2-1`).

### 6.3 Unverified / `CHECK` items
- **Leaderboard numbers/ranks:** all Public LB values, ranks, and gap percentages in the prompt are owner-provided; not independently verified offline (`UNVERIFIED`).
- **Hidden test composition:** exact 30 hidden scenarios, weather stations, construction mix, ASHP fraction, and weighting across climates are unknown (`UNVERIFIED`).
- **A2 and A3 net ceilings:** rebound fraction, achievable `O_off` fraction, morning avoidable fraction, and exact stored-mass swing must be measured by Stage 4A oracle (`CHECK`).
- **3-state observer gain:** whether `>=20%` multi-step RMSE reduction is achievable with bounded adaptation on omitted floor plan/zone map is `CHECK`.
- **Local-to-LB transfer:** the `0.72x` discount is inferred from a single V3 cycle (`-1.78%` local pooled vs `-1.28%` LB); variance across hidden sets is `UNVERIFIED`.
- **`reports/v3_diagnostics/v3_multistep_oracle_bound.json` details:** read only headline failure magnitudes (`O1 +187.3%`, `O2 +341.0%`, `O3 +243.3%`) from the report; full notebook JSON not independently audited line by line (`CHECK`).

---

## 7. Copy-Pasteable Next Prompt for Gemini Executor

```text
You are the V4 execution agent in /Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/. Read ONLY `V4_ARCHITECTURE_IMP_REVIEW_DEEPSEEK_V4_1_FLASH_FREE.md` and follow it as the controlling audit. Do not modify V1/V2/V3 locked code (`src/sb_ctrl/`, `src/sb_ctrl_v3/`, submissions, kaggle_push*) and do not inspect conf-15/audit-18 trajectories.

MODE: Stage 4A first, read-only on locked src; write new scripts only under `scripts/v4_stage4a/` and diagnostics under `reports/v4_stage4a/`. Use Speed HPC `sbatch -p ps -t 7-00:00:00` with <=32 total CPUs across all $USER R/PD jobs and <=4 GPUs; never compute on login nodes; pin OMP/OPENBLAS/MKL/NUMEXPR/NUMBA threads to 1; stage temp files in $SLURM_TMPDIR with trap cleanup.

Tasks (<= 1 day wall-clock):
1. Re-run exact V3 `d08_g100_L5s2_253` step-level audit on the 8 dev scenarios listed in the report (NEVER conf-15/audit-18). Verify logged hash; exact per-step reward parity <=1e-9; exact fuel/bucket/OA/envelope/mass/tank decomposition; fix relative repo paths instead of the Windows paths in v2_bucket_audit.py/v2_flow_probe.py.
2. Implement real-sbsim replay oracle with snapshot/restore or shadow replay. Enforce parity gate: V3 full-scenario replay gas/electric/carbon <1% (target <0.2%), reward <0.5%; any surrogate must pass 1-step reward parity <=1e-6 at >=1,000 random states and 24h rollout <=1% each fuel. Fail closed if parity fails; do not proceed to V4 code.
3. Run the four counterfactual ceiling experiments in report section 4A.3 on real sbsim: (a) occupied AHU-off duty-cycle under hard zone band [294.05, 296.95] K and zero >5K; (b) morning start-late reachability to 06:00 with exact V3 U_precond/U_freeze decomposition; (c) full-deadband storage/economizer/EOD net delta with constant COP 3.5 and exact OA/fan equations; (d) multi-step observer forecast RMSE (15/60/180 min) and safe margin/weight test. Report net reward delta vs V3 per lever and overlap-adjusted dev headroom.
4. Write `reports/v4_stage4a/oracle_bound.md` + JSON with explicit decision: parity failure -> STOP; combined safe dev headroom <8% -> LOCK {V3 59971136, V2 59272988} and stop V4; 8-11% -> BUILD_NARROW_V4 (merged A2/A3/A4 OCP only, <=6 configs); >=11% -> BUILD_FULL_V4 (merged observer+A2/A3/A4/A5 OCP, <=12 configs). Do not start src/sb_ctrl_v4/ until this decision is PASS. Also fix the stale `reports/holdout/v3_stage3e/summary.md` status note as a doc-only P2 correction (no code changes).

Report back concisely with: exact hashes/commands, parity numbers, oracle ceiling per lever, GO/NO-GO decision, and next Stage 4B prompt including the full Speed HPC Rules & Compliance block.
```

---

## 8. Appendix: Exact Audit Result Tables (Recomputed Offline)

All values below were recomputed read-only from `reports/v2_diagnostics/reviewer_probe/v2_bucket_audit.json` and `reports/v2_diagnostics/reviewer_probe/v2_flow_probe.json`. No simulator runs or file edits outside this report were performed. In the JSON, `p` is a negative productivity penalty and `c`, `e` are positive cost/carbon penalties; all are already weighted by `0.6/0.2/0.2`, so per-bucket loss is `-p + c + e`. Comfort share is therefore `(-p) / loss`.

### 8.1 Per-scenario loss decomposition

| Scenario | Steps | Loss/step | Comfort share (`-p`) | Energy+carbon share | `O_on_heat` loss share | `U_precond` loss share | `O_on_cool` loss share | `U_freeze` loss share | `C_empty_on` loss share | `U_off` loss share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `training_scenarios/building_train_8/atlanta_1` | 8,640 | 0.00428 | 2.29% | 97.71% | 54.64% | 29.89% | 1.50% | 0.00% | 4.42% | 6.62% |
| `training_scenarios/building_train_8/fairbanks_8` | 8,640 | 0.02098 | 1.65% | 98.35% | 64.39% | 30.95% | 0.00% | 0.47% | 2.14% | 1.87% |
| `proc_shift/b8_fairbanks_m18k` | 8,640 | 0.04690 | 2.39% | 97.61% | 59.87% | 30.06% | 0.00% | 7.72% | 1.53% | 0.75% |
| `proc_tight/fairbanks_cold` | 8,640 | 0.01997 | 1.33% | 98.67% | 71.94% | 23.96% | 0.00% | 0.00% | 1.63% | 2.35% |
| `training_scenarios/building_train_5/singapore_4` | 8,640 | 0.00564 | 5.76% | 94.24% | 0.00% | 7.36% | 89.80% | 0.00% | 2.81% | 0.03% |
| `training_scenarios/building_train_5/denver_3` | 8,640 | 0.00367 | 8.80% | 91.20% | 75.95% | 13.15% | 6.47% | 0.00% | 0.15% | 2.77% |
| `training_scenarios/building_train_2/fairbanks_2` | 8,640 | 0.01061 | 6.28% | 93.72% | 66.45% | 29.28% | 0.00% | 0.16% | 2.56% | 1.27% |
| `training_scenarios/building_train_2/phoenix_6` | 8,640 | 0.00735 | 4.13% | 95.87% | 0.00% | 13.04% | 85.24% | 0.00% | 1.70% | 0.01% |
| **All 8** | **69,120** | **0.01493** | **2.89%** | **97.11%** | **57.06%** | **26.48%** | **9.74%** | **3.13%** | **1.88%** | **1.45%** |

### 8.2 Per-scenario energy totals (kW-steps) and OA heating share

| Scenario | Gas | OA heating penalty | OA share of gas | AC electricity | Fan electricity | Pump electricity |
|---|---:|---:|---:|---:|---:|---:|
| `training_scenarios/building_train_8/atlanta_1` | 90,360,634.1 | 31,752,200.4 | 35.14% | 259,096.0 | 3,442,660.8 | 128,572.9 |
| `training_scenarios/building_train_8/fairbanks_8` | 478,648,274.6 | 194,273,169.0 | 40.59% | 0.0 | 6,608,444.0 | 1,366,833.5 |
| `proc_shift/b8_fairbanks_m18k` | 1,063,431,068.9 | 508,003,312.9 | 47.77% | 0.0 | 12,594,701.1 | 4,439,343.2 |
| `proc_tight/fairbanks_cold` | 461,612,608.9 | 208,103,705.2 | 45.08% | 0.0 | 5,561,819.9 | 674,961.6 |
| `training_scenarios/building_train_5/singapore_4` | 177,116.5 | 14,881.5 | 8.40% | 148,229,851.1 | 9,386,132.1 | 0.0 |
| `training_scenarios/building_train_5/denver_3` | 192,364,693.5 | 78,532,940.3 | 40.83% | 3,173,343.0 | 8,450,603.7 | 178,664.0 |
| `training_scenarios/building_train_2/fairbanks_2` | 678,368,943.5 | 382,111,672.8 | 56.33% | 2,767.9 | 11,822,053.6 | 3,144,773.9 |
| `training_scenarios/building_train_2/phoenix_6` | 62,611.4 | 239,297.9 | 382.20% | 223,735,591.8 | 12,905,663.0 | 0.0 |
| **All 8** | **2,965,025,951.4** | **1,403,031,180.2** | **47.32%** | **375,400,649.9** | **70,772,078.3** | **9,933,149.1** |

### 8.3 Exact aggregate bucket table (all 8 dev scenarios)

| Bucket | Steps | Step share | Raw weighted p | Weighted c | Weighted e | Loss | Loss share | Gas | OA heat | AC | Fan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `O_on_heat` | 15,895 | 23.00% | -19.44 | 149.56 | 419.70 | 588.69 | 57.06% | 1,946,008,971.2 | 1,040,091,117.7 | 79,790.5 | 30,501,832.6 |
| `U_precond` | 3,681 | 5.33% | -4.25 | 81.46 | 187.51 | 273.22 | 26.48% | 824,485,275.1 | 302,899,281.5 | 40,854,530.3 | 13,708,349.5 |
| `O_on_cool` | 6,797 | 9.83% | -5.23 | 77.30 | 17.98 | 100.52 | 9.74% | 245,362.4 | 362,861.1 | 325,688,035.9 | 21,292,468.6 |
| `U_freeze` | 2,072 | 3.00% | 0.00 | 8.93 | 23.37 | 32.29 | 3.13% | 86,981,682.0 | 30,304,297.6 | 0.0 | 903,715.3 |
| `C_empty_on` | 467 | 0.68% | 0.00 | 6.84 | 12.52 | 19.36 | 1.88% | 56,391,768.7 | 27,421,615.5 | 8,729,560.6 | 1,384,167.8 |
| `U_off` | 37,159 | 53.76% | -0.00 | 3.94 | 11.05 | 15.00 | 1.45% | 50,794,391.9 | 0.0 | 0.0 | 0.0 |
| `O_on_vent` | 2,104 | 3.04% | -0.86 | 1.41 | 0.36 | 2.62 | 0.25% | 113,365.0 | 1,952,006.8 | 48,732.5 | 2,981,544.5 |
| `C_empty_off` | 945 | 1.37% | 0.00 | 0.00 | 0.00 | 0.00 | 0.00% | 5,135.0 | 0.0 | 0.0 | 0.0 |
| `O_off` | 0 | 0.00% | 0.00 | 0.00 | 0.00 | 0.00 | 0.00% | 0.0 | 0.0 | 0.0 | 0.0 |
| **Total** | **69,120** | **100.00%** | **-29.78** | **329.44** | **672.49** | **1031.71** | **100.00%** | **2,965,025,951.4** | **1,403,031,180.2** | **375,400,649.9** | **70,772,078.3** |

### 8.4 Cold-climate bucket gas and OA split

| Scenario | `O_on_heat` gas | `O_on_heat` OA | `O_on_heat` OA share | `U_precond` gas | `U_precond` OA | `U_precond` OA share | `U_freeze` gas | `U_freeze` OA | `U_off` gas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `training_scenarios/building_train_8/atlanta_1` | 51,224,961.9 | 23,659,597.0 | 46.19% | 28,335,420.1 | 5,820,248.2 | 20.54% | 0.0 | 0.0 | 6,502,940.3 |
| `training_scenarios/building_train_8/fairbanks_8` | 312,346,639.6 | 141,581,953.9 | 45.33% | 144,800,733.4 | 46,911,803.9 | 32.40% | 2,186,678.7 | 1,184,549.4 | 9,174,601.8 |
| `proc_shift/b8_fairbanks_m18k` | 641,140,063.9 | 342,494,759.9 | 53.42% | 314,428,305.7 | 128,382,721.5 | 40.83% | 83,609,237.7 | 28,673,761.8 | 8,183,146.1 |
| `proc_tight/fairbanks_cold` | 335,567,257.1 | 166,045,392.0 | 49.48% | 107,622,668.8 | 38,390,555.7 | 35.67% | 0.0 | 0.0 | 10,982,409.6 |
| `training_scenarios/building_train_5/denver_3` | 158,794,878.1 | 70,333,772.9 | 44.29% | 26,662,999.1 | 6,745,975.5 | 25.30% | 0.0 | 0.0 | 6,432,375.2 |
| `training_scenarios/building_train_2/fairbanks_2` | 446,935,170.6 | 295,975,641.9 | 66.22% | 202,624,465.1 | 76,393,797.3 | 37.70% | 1,185,765.6 | 445,986.3 | 9,366,356.5 |

### 8.5 Flow probe raw readings

| Scenario | Heating steps | Mean pressure when on (Pa) | Fraction at VAV min damper | Mean discharge (C) | Excess pressure vs 200 Pa | Reheat excess flow | Gas | OA load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `building_train_8/atlanta_1` | 1906 | 200.16 | 0.748 | 29.60 | 51.24 | 51.24 | 26,875.6 | 12,510.4 |
| `building_train_8/fairbanks_8` | 2823 | 208.97 | 0.447 | 31.58 | 240.78 | 229.85 | 110,643.5 | 49,982.2 |
| `building_train_2/fairbanks_2` | 2878 | 202.88 | 0.536 | 30.19 | 353.86 | 309.11 | 155,293.7 | 102,349.2 |

### 8.6 Key reproducer formulas and arithmetic

- Aggregate dev loss = sum over buckets of `(-p + c + e)` = `1,031.71` over `69,120` steps = `0.01493` per step.
- Cold-scenario loss share = `(850.7 / 1,031.7) = 82.5%`.
- OA share of total dev gas = `1,403,031,180 / 2,965,025,951 = 47.32%`.
- `fairbanks_8` preheat vs occupied average gas power: `U_precond` `267 kW` vs `O_on_heat` `111 kW` = `2.42x`.
- Discharge cap and minimum ventilation: `200 Pa` minimum static (`air_handler.py:59`), `max_recirculation = 0.7` (`:62`), `min_damper = 0.1` (`vav.py:65`), `sqrt(P/2000)` flow (`vav.py:276-290`), `308.15 K` discharge cap (`vav.py:79`).
- Simulator cooling electricity uses constant COP `3.5` (`air_handler.py:67, 347-364`); policy `econ_disc` heuristic with `0.30` term is at `switched_mpc.py:439-443`.
- Actual occupancy event probability for a 6-hour window is `1/36` per 5-min step (`randomized_arrival_departure_occupancy.py:99-143`).
- Reward weights `0.6/0.2/0.2` (`config.gin:286-288`), energy scales `80,000/205,000 W/AHU` (`energy_scale.py:43-44`), comfort zero when `total_occupancy == 0` (`setpoint_energy_carbon_regret.py:216-218`).
