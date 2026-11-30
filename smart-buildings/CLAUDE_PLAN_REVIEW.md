# Independent Second-Opinion Plan & Implementation Review (Phase 3D Gate)

**Reviewer:** Claude (independent auditor, read-only) · **Date:** 2026-11-30
**Scope:** `IMPLEMENTATION_PLAN.md`, `COMPETITION_BRIEF.md`, `IMP_REVIEW.md`, `PROJECT_BOARD.md`, `src/sb_ctrl/**`, `scripts/**`, `reports/{folds.csv, experiment_log.csv, rollouts/*, rollout_cache/*, smoke_phase0/*}`, checked against the official code in `data/raw/`.
**Method:** I read the source and ran a few small read-only calculations. I ran no rollouts, did not evaluate on `conf` or `audit`, submitted no HPC jobs, and wrote no files under `reports/`. Every number below is cited from code or config, derived arithmetically from cited constants, or read from `reports/rollouts/*.json` / `reports/rollout_cache/*`. Statements I could not check against a trace are labelled *hypothesis*.

---

## 1. Executive Verdict: `REVISE_PLAN`

Branch A (`supervisory_v2`–`v4`) is a strong, physics-based controller. Comfort regret is already only about 3% of the `tune_fast` MAE (Σ`0.6·p` = 0.00163 of Σ`MAE` = 0.05661 for `v4_tight`). Its coil and air-side constants match the simulator exactly. The 1-step sensor lag it compensates for is real. Policy-container isolation holds.

The plan is still not ready for Phase 3D spending, for five reasons:

1. **Occupancy signal.** The holiday and early-departure shutoffs read a raw occupant count that exists only because of a host-side typo. The hosts' own comment invites a fix. If they fix it, both branches shut the whole building down during occupied hours.
2. **Submission path.** It has never been exercised in a meaningful way. The 48-step gateway "parity" compares 0.0 with 0.0 on a Sunday, and no Kaggle submission exists.
3. **Phase 3C selection.** Every decision was made on a 6-scenario screen in which 5 scenarios use `building_train_8`. The winner's margin is 10–60× smaller than the pre-registered promotion threshold, and the winning kwargs were never recorded.
4. **Observer.** The "exact 2R2C" observer relaxes its thermal-mass node 2–6× faster than the simulator's slab. The error is largest on exactly the heavy-mass buildings held out in `conf`.
5. **Branch C.** It plans a neural ES residual (thousands of CPU-hours) aimed at the ~3% comfort slice, while ~97% of the MAE is energy, governed by plant physics.

None of this requires redesigning Branch A. Fix the two blockers, re-base selection on tune-15 with recorded configs, and turn Branch C into calibration and robustness work.

## 2. Summary Counts

`BLOCKER: 2 | MAJOR: 6 | MINOR: 10 | OPPORTUNITY: 5`

## 3. Physics & Contract Verification Table

| Subsystem | Status | Simulator / harness truth (`data/raw/...`) | Our code / plan | Verdict detail |
| :--- | :---: | :--- | :--- | :--- |
| **Metric & Reward Parity** (Axis 1.1) | **PASS** | `kaggle_evaluation/gateway.py:346` (per-scenario mean = total / steps); `smart_control/reward/setpoint_energy_carbon_regret.py:216-221` (regret normalized by **total present occupancy**), `:294-313` (**one combined, price-weighted** denominator per term: `80k·K·p_e(t) + 205k·K·p_g(month)`), `:333-344`; `reward/base_setpoint_energy_carbon_reward.py:106-114` (linear ≤ 5 K, then `1+((d-5)/5)^2`, unbounded) | `src/sb_ctrl/env_utils.py:99-104` (identity check < 1e-5) | `r_t = 0.6p − 0.2c − 0.2e` (weights sum to 1). The comfort term is a weighted **mean** over present occupants, so a single early arrival carries full weight. Rewards can fall below −1, despite the gateway docstring's "[-1, 0]" (`gateway.py:12`). |
| **Inference Contract & Isolation** | **PASS / RISK** | `smart_buildings_inference_server.py:17-20, 106-107` (fresh `Policy` whenever `building_meta_data` arrives); `gateway.py:195-199` + `remote_game_drivers/gymnasium_remote_driver/game_driver.py:102` (metadata on turn 0 only; `info` replaced by `env.step`'s each turn, so state persists within a scenario); `smart_buildings/evaluate.py:301-341` (index grouping); `smart_control/utils/scenario_generator.py:784-794` (AHU tuples emitted in numeric order) | `topology.py:253-327`; AST check `io.py:103-114`, `scripts/test_core.py:55-58` | No `smart_buildings` imports in `topology`, `observer`, `supervisory` or `mpc`. Shapes and dtypes are correct; `pressure_indices[-1]` = HWS ΔP and `discrete[-1]` = HWS are correct; ordering is safe for K ≥ 10. **RISK:** B1 (occupancy normalization), B2 (no meaningful end-to-end test), m2 (single-AHU naming). |
| **CV & Leakage** | **PASS / RISK** | `weather/*.yaml`: strips start 42 days apart and last 30 days, so there is **no temporal overlap**; `training_set.yaml` pairs each building with 5 strips | `cv.py:82-108` (disjoint buildings and strips, 48-strip partition, audit locked) | Splits are leak-free by construction. **RISK:** `tune_fast` is 5/6 `b8` (M2); conf buildings are heavier (thermal-mass time constant τ 3.9–6.0 h vs tune 1.9–4.7 h) and conf holds both extremes (`fairbanks_1` −42 °C, `phoenix_5` July), so tuning never sees them (M4); conf is not pristine (m9). |
| **1-Step Lag & 2R2C Observer** | **PASS (lag) / BUG (mass)** | `simulator/simulator_flexible_floor_plan.py:296-306` (the VAV sensor reads the **pre-solve** temperature, so obs(t) = T(t−1)); reward uses post-solve temps; `simulator/building.py:34` + `config.gin:72-74` (mass node per CV, coupling `k/z = 5 W/m²K`, slab "about four hours behind") | `observer.py:177, 197, 248-249, 441-451` | The lag structure is right. Mass node β is fixed at 0.08 (τ ≈ 1.0 h) vs true τ 1.9–6.0 h; `g_mass0` = 12.06 vs true 5 W/m²K; the mass is a low-pass filter of measured air temperature with no energy balance. See M1. |
| **Boiler Tank & Gas Economics** | **PASS (boiler logic) / BUG (weights)** | `simulator/boiler.py:160-176` (energy-balance tank; `run_command` ignored), `:270-271` (gas = burner heat, **efficiency 1.0**), `:353-362` (loss = **6.25 W/K·(T_w − T_out)**); `reward/natural_gas_energy_cost.py:15-28, 86`; `utils/constants.py:33, 41` (gas 0.1813 kg CO₂/kWh) | `supervisory.py:47-55, 658-663, 736-770, 935-936` | Tank pre-charge and the 344 K floor waste less than 1% of gas (Error Analysis §4.5(b)). `exact_marginal_weights` is **not exact**: gas weight is 15–29% high and the time-of-use (TOU) electricity price spread is overstated about 3× (m1). |
| **VAV Coil / Pump / AHU / Economizer** | **PASS / RISK** | `simulator/vav.py:58, 79, 279-290, 343-375`; `simulator/hot_water_system.py:349-356` (`header_resistance` defaults to 0.0 and is not set in any config); `simulator/pump.py:73-80, 134-139`; `simulator/air_handler.py:200-203, 228-231, 257-290, 347-363`; `config.gin` AHU `max_air_flow_rate = 20.0` | `observer.py:15-24, 63-121`; `supervisory.py:15-22, 542-610` | 308.15 K discharge cap, 0.108/3600 valve coefficient, 0.10 min damper, 200 Pa minimum pressure, 0.7 max recirculation, 2000 Pa design pressure, COP 3.5, fan efficiency 0.9 and `ECON_K_PER_PA = 0.003221 K/Pa` are all exact. **RISK:** observer flow-cap prior 0.75·Σq_max vs 20 m³/s (m4); pump power is ignored (m5); the mandatory 30% outdoor air is never charged as future heat debt (O1). |
| **Occupancy / Holiday / Departure Heuristics** | **PASS (defaults) / RISK** | `simulator/randomized_arrival_departure_occupancy.py:99-110` (p = 1/36 per step), `:115-120` (arrivals only while hour ≤ 12), `:138-143` (forced departure at ≥ 19), `:155` (US holidays AWAY); `simulator/simulator_building.py:320-329` (`[t−5 min, t)`, `int`); `environment/environment.py:1346-1350` | `observer.py:359-368`; `supervisory.py:648, 665-697`; `mpc.py:525-538, 618-649` | `all_departed` is **exact** under generator defaults (occupancy cannot rise after 13:00). Holiday false-positive rate is ≤ 2e-8 per weekday for N ≥ 30. **Catastrophic if the occupancy normalization changes (B1).** |
| **ASHP Compatibility** | **RISK (low probability)** | `simulator/air_source_heat_pump.py:124` (no tank; supply = setpoint), `:166-169` (COP = 3.2 + 0.05·(T_out − 7 °C), clamped to [1, 5]), `:201` (billing capped at 180 kW thermal); heat is billed as **electricity**; `utils/scenario_generator.py:1023` hard-codes `Boiler` | `io.py:233` (the "ASHP mock" only lowers max T_hw to 335 K) | Crash-safe, but reheat is priced with the gas weight. The generator never emits ASHP (m6). |
| **Runtime & HPC Safety** | **RISK** | `gateway.py:90-91` (15 min first turn, 60 s per turn); simulator 37–84 ms/step measured (`experiment_log.csv`), i.e. 2.7–6.0 h for 259,200 steps | `rollout_cache/*` policy time 0.70–5.10 ms/step; `scripts/speed/*.sbatch` | No CSV race (atomic JSON + a single gather job); per-task Numba/Matplotlib caches; no login-node compute. **RISK:** `mpc_pulse_v2` hits 5.10 ms/step on `b2`, above its own hard gate (M6); Kaggle wall-clock is unmeasured (B2). |

---

## 4. Detailed Findings

### BLOCKER

#### B1 — The occupancy signal is a single point of catastrophic failure for the holiday/departure shutoffs (both branches)
- **Exact Evidence**
  - `smart_control/environment/environment.py:1346-1350`: `obs[num_occupants] = (N − c) / (c + 1)` with `c = self.occupancy_normalization_constant` (config value 0.0).
  - `kaggle_evaluation/gateway.py:321-327` and `smart_buildings/evaluate.py` assign `env._occupancy_normalization_constant = 125.0`. That is a **typo attribute**, so `c` stays 0 and the observation is the raw count. The gateway comment says: *"Kept rather than corrected … correcting it here alone would rescale NUM_OCCUPANTS for the gateway only. **Fix it upstream first.**"* `src/sb_ctrl/io.py:63` copies the typo, so local evaluation would never notice a host-side fix.
  - `topology.py:397-398` clamps `max(0.0, num_occ)`; `observer.py:367` sets `is_holiday = dow<5 and hour>=7.75 and max_occ_today<=0 and num_occ<=0`; `observer.py:368` sets `all_departed = hour>=13.5 and max_occ_today>0 and num_occ<=0`.
  - `supervisory.py:648` (`active_occupied = cm_now and not is_holiday and not all_departed`) leads to `supervisory.py:665-697`: **all AHUs OFF, HWS OFF**. `mpc.py:531` zeroes today's occupancy weights, leading to the same full-OFF branch at `mpc.py:618-649`.
- **Concrete Risk / Quantified Impact**
  - If the hosts fix the typo, `c = 125` and the observation is negative whenever fewer than 126 occupants are present.
  - Buildings below that count (`b1` 78, `b4` 54, `b7` 36, `b8` 60 occupants): `is_holiday` turns True at 07:45 **every weekday**, so the building free-floats through all occupied hours.
  - Larger buildings (`b2` 170, `b5` 158): `is_holiday` holds until about 74–79% of occupants have arrived (≈ 10:00–10:35 under p = 1/36). `all_departed` then fires in the afternoon as soon as headcount drops below 126.
  - Net effect: the `all_off` regime (Track B MAE **1.149**, vs our 0.0094) on most scenarios, roughly a 100× score loss. No existing test can detect it.
- **Exact Fix Required**
  1. Self-calibrate the zero level. The step-0 observation covers `[05:55, 06:00)`, which is always empty under generator arrival windows. Also track the running minimum over nights. Then `occupied ⇔ obs > z0 + 1e-4`. Recover the count as `N = obs·(c+1) + c` with `c = −z0/(1+z0)`.
  2. On holiday or departure detection, go to warm standby (floor `c_lo − 2 K`, occupancy weight 0.3) instead of full OFF, so any false positive costs at most about 2 K.
  3. Add a regression test that replays one tune rollout's observations with `c ∈ {0, 125}` and asserts identical actions.

#### B2 — The submission path has never been exercised meaningfully, and no Kaggle run exists
- **Exact Evidence**
  - `reports/smoke_phase0/smoke_report.json`: policy `mpc_pulse_v2`, 48 steps, `gateway_reward = direct_reward = 0.0`.
  - The scenario `evaluation_scenarios/building_train_1/atlanta_2` starts `2023-03-05 06:00` (`weather/atlanta_2.yaml`), which is a **Sunday**. 48 steps covers 06:00–10:00 Sunday: no occupants, the policy idles, and both rewards are exactly 0. The test therefore checks nothing about actions, state persistence across turns, or reward agreement. `PROJECT_BOARD.md:41` nonetheless reports "parity PASS".
  - `scripts/smoke_gateway.py:24` hard-codes `MAX_STEPS=48`. The plan and `IMP_REVIEW.md` m1 require a full 8,640-step parity run; it has not been done.
  - `submissions/` is empty. The charter's Phase 3 requires an *"early end-to-end kaggle_evaluation smoke notebook submission … to confirm the submission pipeline and leaderboard scoring early"*. Not done.
- **Concrete Risk / Quantified Impact**
  - Packaging of `sb_ctrl` into the separate policy container (`gateway.py:77-80`) is unverified, including the hard `scipy` import at `topology.py:22`.
  - Per-turn relay latency and the Kaggle-hardware wall-clock are unknown. The simulator alone takes 2.7–6.0 h for 259,200 steps at 37–84 ms/step before any Kaggle slowdown.
  - A packaging or timeout failure found late burns submissions; a runtime breach scores nothing.
- **Exact Fix Required**
  1. Run gateway parity on a **tune** scenario with non-zero reward. Point `competition_data_folder` at a scratch copy whose `evaluation_scenarios/` holds, for example, `building_train_8/atlanta_1` (starts Sunday 2023-01-22, so use ≥ 576 steps or the full 8,640). Require |Δ| < 1e-6 and compare per-step action hashes.
  2. Submit the current Branch A to Kaggle now. Record wall-clock, per-scenario logs and Public LB.
  3. Replace the projected budget with the measured one.

### MAJOR

#### M1 — The observer's mass node is mis-specified and non-adaptive ("exact 2R2C" is not exact)
- **Exact Evidence**
  - **Simulator truth:** `simulator/building.py:34` (`InteriorMass`: "same volume as the CV … coupling k·u·v/z") and `config.gin:72-74` (`k/z = 5 W/m²K`). Computed from each building's `config.gin` (`C = ρ·c·z`, `g = k/z`):

    | Building | τ = C/g | true β per step | observer β | ratio |
    | :--- | :---: | :---: | :---: | :---: |
    | `b8` (tune_fast ×5) | 1.91 h | 0.0436 | 0.08 | 1.8× |
    | `b2` | 2.39 h | 0.0348 | 0.08 | 2.3× |
    | `b4` (conf) | 3.90 h | 0.0214 | 0.08 | 3.7× |
    | `b5` | 4.67 h | 0.0179 | 0.08 | 4.5× |
    | `b1` (conf) | 5.38 h | 0.0155 | 0.08 | 5.2× |
    | `b7` (conf) | 5.95 h | 0.0140 | 0.08 | 5.7× |

  - **Code:**
    - `observer.py:197`: β = 0.08 for every building.
    - `observer.py:248-249`: `g_mass0 = alpha0 = 12.06 W/m²K`, 2.4× the true 5 W/m²K.
    - `observer.py:451`: the mass is updated as a low-pass of the **measured air temperature**. There is no energy balance, so heat moved by `g_mass` is never debited from the mass.
    - `observer.py:441-446`: κ rescales `alpha` (the air capacity, which is known exactly as area × 3 m × ρc_p / 300 s whenever the floor plan matched) together with `g_mass`.
    - The docstring at `observer.py:172` claims "Exact implicit 2R2C … matching coupled FD solve".
- **Concrete Risk / Quantified Impact**
  - The model's slab "forgets" 2–6× too fast. It under-predicts how long a cold slab keeps pulling air down after pre-heat (morning rebound) and how long a warm slab carries comfort.
  - The bias is smallest on `b8`, which makes up 5/6 of `tune_fast`, and largest on all three conf buildings and any heavy-mass unseen building.
  - Pre-conditioning constants were tuned through this bias on light buildings (`supervisory.py:976-996`: `heat_lead_per_k = 0.12 h/K`, cap 2.5 h).
  - The `q_load` integrator (`observer.py:448-449`, gain 0.35) hides the bias in steady state, which is why `tune_fast` looks clean.
- **Exact Fix Required**
  1. Fix `alpha` to the exact air capacity when `floor_plan_matched`, and drop κ from `alpha`.
  2. Make the mass an energy-balance node: `C_m·dT_m = g_m·(T_a − T_m)·dt`.
  3. Identify τ online with a vectorized bank of candidates {1.5, 2.5, 4, 6, 8 h}, selected by trailing 24-h innovation MAE.
  4. Derive pre-conditioning lead from the identified τ.
  5. Validate on `b5` (τ 4.7 h, tune) before any conf look.

#### M2 — The Phase 3C winner is not supported by the evidence
- **Exact Evidence**
  - `cv.py:14-21`: `tune_fast` = 5 × `building_train_8` + `building_train_2/fairbanks_2`. `b8` is the lightest-mass (τ 1.9 h) and smallest (K = 3, V = 30) building.
  - `experiment_log.csv`: `v4_tight` 0.009435, `v4_econ` 0.009466, `v4_base` 0.009600. The gaps are 0.000031–0.000165 (0.3–1.7%). The plan's own threshold (`IMPLEMENTATION_PLAN.md:100`) is 0.0005 absolute, or 1% relative once below 0.030. `mpc_pulse_v2` (0.010124) is 7% behind on the same 6 scenarios.
  - Only `supervisory_v2` has a 15-scenario tune result (0.006904). `v3`, all `v4*`, and `mpc_v1`/`v2` exist only on `tune_fast`.
  - Concentration: `fairbanks_8` + `fairbanks_2` contribute 0.03347 of the 0.05661 `tune_fast` sum for `v4_tight` (**59%**). Comfort is **2.9%** of MAE.
- **Concrete Risk / Quantified Impact:** Selection is tuned to one light-mass building and two Fairbanks strips. The "best overall" label (`PROJECT_BOARD.md:46`) is unproven, and later decisions will compound the bias.
- **Exact Fix Required**
  1. Rebalance `tune_fast` to 2 scenarios per tune building spanning τ and climate, e.g. `b8/fairbanks_8`, `b8/atlanta_1`, `b2/fairbanks_2`, `b2/phoenix_6`, `b5/singapore_4`, `b5/denver_3`.
  2. Require tune-15 for every compared candidate.
  3. Apply the pre-registered thresholds, and treat sub-threshold variants as ties broken toward robustness.

#### M3 — Reproducibility gap: the winning configurations are not recorded anywhere
- **Exact Evidence**
  - `scripts/run_eval.py:139-147`: the rollout payload has no kwargs, git SHA or code hash. `env_utils.py:180-216` records no kwargs per episode, and `experiment_log.csv` has no kwargs column.
  - A repository-wide search finds no `v4_tight` / `v4_econ` kwargs. They existed only as `eval_array.sbatch` arguments on Speed (`scripts/speed/eval_array.sbatch:17, 36`).
  - `run_eval.py:82-84` caches by `run_id` only, so a reused id silently returns stale results after code or kwargs change.
  - `run_eval.py:159-165` writes `tune_fast` aggregates into `conf_*` columns.
- **Concrete Risk / Quantified Impact:** The "best overall" policy cannot be rebuilt from artifacts. Ledger readers can mistake `tune_fast` numbers for conf numbers. Stale-cache false results are possible.
- **Exact Fix Required**
  1. Persist `policy_kwargs`, git SHA, a `git diff` hash and an `sb_ctrl` source hash in every rollout JSON and ledger row.
  2. Put a kwargs hash in the cache path.
  3. Use split-neutral metric columns, or NaN in `conf_*` when `split != conf`.
  4. Recover the `tight`/`econ` kwargs from Speed shell history and commit them as named presets in `policies/__init__.py`.

#### M4 — Extreme-cold and heavy-mass regimes go untested before conf; heating capacity is tight
- **Exact Evidence**
  - Strip statistics from `weather/csv/fairbanks.csv`:
    - Tune: `fairbanks_8` mean −10.6 °C (min −23.9); `fairbanks_2` mean −8.2 °C (min −25.6).
    - Conf: `fairbanks_1` **mean −21.4 °C, min −42.0 °C, 82% of hours below −10 °C**.
    - The planned mitigation (`train_proc`, `IMPLEMENTATION_PLAN.md:95`) does not exist.
    - The gateway docstrings use names like `building_0203/riyadh_jul` (`gateway.py:96, 280`), hinting at stations beyond the six shipped ones.
  - Heating capacity per VAV, derived from `vav.py:343-375`, `hot_water_system.py:349-356` and `air_handler.py:200-203, 257-269`:
    - Recirculation is capped at 0.7, so `T_mix = 0.7·T_ret + 0.3·T_out`. At −42 °C with `T_ret = 290 K`, `T_mix = 272.3 K`.
    - At 20 bar with the valve fully open, the water-side capacity is `C_w = 4.18e6·(0.108/3600)·√20 = 561 W/K`.
    - The airflow that keeps discharge at the 308.15 K cap is `C_a* = 561·(350 − 272.3)/(308.15 − 272.3) = 1,216 W/K`.
    - Maximum net heat into a 294 K zone is therefore about **17.2 kW per VAV**.
  - Freeze-guard semantics (`supervisory.py:649-653, 725-730`): it activates only if `T_out < 263.15 K` **and** a zone is already below `c_lo − 11 = 283 K`. Between −10 °C and +5 °C a 59-hour weekend has no floor at all. Pre-conditioning lead is capped at 2.5 h (`supervisory.py:939, 976-983`).
- **Concrete Risk / Quantified Impact**
  - Monday and cold-snap recoveries on heavy, leaky unseen buildings can fail (a `b7`-like building has U = 2.08 W/m²K and τ = 6 h).
  - Because regret is normalized by present occupants, one early arrival in a zone 6–8 K below band produces normalized regret of 1.0–1.4 per step (× 0.6 weight). Ten to twenty such steps outweigh a whole day of energy.
  - `pid_water`'s worst scenario was exactly `b1/fairbanks_1` (0.30178).
  - Cooling has no capacity cap (`air_handler.py:281-290`: `T_sa = min(T_mix, setpoint)`), so hot extremes are a cost risk rather than a comfort risk.
- **Exact Fix Required**
  1. Build the `train_proc` extreme bank now: tune buildings plus seed-scanned procedural `curtain_wall` / `heavy_masonry` buildings, × synthetic strips made by shifting **tune** strip temperatures by −15/−20 K and +8 K. Never use conf strips or `minneapolis_*`.
  2. Make pre-conditioning lead capacity-aware: `lead = deficit·C_zone / (q_net_max(T_out) − loss)`, using the identified τ/UA, with the cap raised to 4–6 h in deep cold.
  3. Replace the conditional freeze guard with the plan's own ambient- and τ-dependent floor (`IMPLEMENTATION_PLAN.md:117`).

#### M5 — Branch B is not an orthogonal hedge to Branch A
- **Exact Evidence**
  - `mpc.py:13-26` imports the same observer, parser, constants and `exact_marginal_weights`.
  - `mpc.py:686-711` duplicates `supervisory.py:736-770` (HWS logic, 344 K floor, ΔP from `cw_req`).
  - `mpc.py:876-921` duplicates `supervisory.py:967-1003` (same pre-conditioning formula, same 2.5 h cap, same 0.12 h/K).
  - `mpc.py:525-538, 604-608` reuse the same holiday/departure flags and freeze guard.
- **Concrete Risk / Quantified Impact:** B1, M1 and M4 hit Slot A and Slot B at the same time. The 2-slot portfolio hedges only small tuning differences, not the failure modes most likely on unseen buildings.
- **Exact Fix Required:** Define Slot B by what it must **not** share (see §5.3): model nowcast, occupancy-driven shutoff during comfort hours, the 2.5 h lead cap, and the conditional 283 K floor.

#### M6 — The plan has drifted from the code, and the gate documents contain unverified or false claims (including a latency-gate violation)
- **Exact Evidence**
  - **Branch B.** The plan (`IMPLEMENTATION_PLAN.md:127-129`) promises H = 12–24 receding-horizon optimization with boiler lag and 2-node identification at under 1.5 ms/step. The code (`mpc.py:242-513`) enumerates step-0 candidates only, rolls steps h ≥ 1 with heuristic "maintenance" costs, holds `t_hw` fixed, and uses H = 6 (8 near dawn).
  - **Latency** (`rollout_cache/mpc_pulse_v2_tfast/*`): 1.57–3.53 ms on `b8` and **5.10 ms/step on `b2/fairbanks_2`**. That exceeds the plan's hard gate of ≤ 5.0 ms (`IMPLEMENTATION_PLAN.md:103`) and IMP_REVIEW M4's < 1.5 ms on `b2` (`IMP_REVIEW.md:104`). `PROJECT_BOARD.md:49` reports only the mean (2.618 ms). `v4` takes 2.14–2.26 ms on `b2`, above the preferred 2.0.
  - **Stress tests** (`io.py:340-380`): checking determinism and bounds is not checking correctness.
    - The K = 12 / V = 120 latency case uses a single static mock observation, so it never exercises the heating/cooling candidate paths that dominate real latency.
    - The "ASHP" case only lowers max T_hw (`io.py:233`).
    - The single-AHU case passes even though the parser misreads it (m2).
  - **A2 night floor.** Plan: the floor rises toward 292.5 K as T_out falls below 0 °C. Code: 283 K, conditional, and only below −10 °C.
  - **A1 pre-charge lead.** Plan: `(T_target − T_hw)/2.5` steps. Code: fixed 1.35–3 h.
  - **Missing:** `graph_residual.py`, `conservative_shield.py`, `generate_procedural.py`, `train_es_hpc.py`, `scripts/audit/`, `data/generated/`.
  - **"Exact" docstrings are false:** `observer.py:172` (M1) and `supervisory.py:48` (m1).
- **Concrete Risk / Quantified Impact:** Phase 4/5 auditors read the plan as the gate document, so false "exact" and latency claims will flow into the submission decision.
- **Exact Fix Required**
  1. Sync `IMPLEMENTATION_PLAN.md` with the code before Phase 3D.
  2. Replace mock latency with realistic-rollout p95 and max on `b2`/`b5`, and log the max per run.
  3. Either vectorize `mpc_pulse_v2` under 5 ms max, or drop it from slot consideration.

### MINOR

#### m1 — `exact_marginal_weights` is not exact, and the TOU spread is overstated about 3×
- **Evidence**
  - The reward divides by **combined** price-weighted denominators (`setpoint_energy_carbon_regret.py:294-313`). The code uses constant denominators 21.45 and 45.1 plus a fixed gas weight of 1.31e-6/K (`supervisory.py:53-54`).
  - Exhaustively over 24 h × 12 months × weekday/weekend, per W per AHU:

    | Marginal weight | True range | Code | Code error |
    | :--- | :--- | :--- | :--- |
    | Electricity | 2.07–2.39e-6 | 1.88–2.33e-6 | −16% … +3% |
    | Gas | 1.02–1.14e-6 | 1.31e-6 | **+15% … +29%** |

    Boiler efficiency is 1.0 (`boiler.py:270-271`), so efficiency does not explain the gas gap.
  - **TOU:** the night-vs-peak spread of the *normalized* electricity marginal is only about 8% (cost part 7%: 0.16/19.1 vs 0.20/22.3), because the max-cost denominator scales with the same hourly price. The code implies 25%. Normalized gas cost is ~6% *higher* at night.
  - Holidays are priced as weekdays (`reward/electricity_energy_cost.py:157` uses `is_work_day`).
  - `v4` then rescales by 0.75/0.65 (`supervisory.py:935-936`).
- **Impact:** Small directly. Strategically, TOU thermal-mass shifting (A5) is worth at most ~8% of the shifted kWh, minus storage losses.
- **Fix**
  1. Compute exact per-step weights from the combined denominators. Month is not observable, so use the 12-month mean gas price (error ±3%).
  2. Price detected holidays as weekends.
  3. Keep 0.75/0.65 only as explicitly tuned scales.

#### m2 — Single-AHU field names (no `ahs_` prefix) are read as raw units
- **Evidence:** `topology.py:338-352` strips only `VAV_`, `ahs_` and `hws_` prefixes. For `ahu_1_outside_air_temperature_sensor` it looks up the full name and falls back to NormSpec(0, 1). The simulator normalizer matches `outside_air_temperature_sensor` (`utils/observation_normalizer.py:48-55`). Reproduced read-only with `io._build_mock_scenario(single_ahu_no_ahs_prefix=True)`: the metadata says mean 295 / std 10, but the parser uses mean 0 / std 1, so T_out ≈ 0 is clipped to 200 K. The stress test still passes.
- **Impact:** Catastrophic if triggered. Probability is low because the generator always wraps AHUs in `ahs` (`scenario_generator.py:737-754`).
- **Fix:** Strip a leading `ahu_\d+_` before lookup. Add semantic assertions to the stress test (denormalized OAT within ±0.5 K of the mock's native value).

#### m3 — Holiday heuristic uses absolute thresholds and a full-OFF reaction
- **Evidence:** `observer.py:367-368` hard-codes 07:45 and 13:30. With arrival probability 1/36 per step from 06:00, P(none of N occupants has arrived by the 07:45 observation) = 0.5534^N:

  | N | P(false holiday per weekday) |
  | :---: | :---: |
  | 5 | 5.2% |
  | 10 | 0.27% |
  | 20 | 7e-6 |
  | 30 | 2e-8 |

  `all_departed` is exact under defaults.
- **Impact:** Negligible for generator-sized buildings. Material if hidden configs shift arrival windows later than 07:45 or have very few occupants.
- **Fix:** Express thresholds relative to `morning_start_hour`, and use warm standby (B1).

#### m4 — Observer AHU flow-cap prior contradicts the configs; `alpha` is rescaled
- **Evidence:** Every config sets `max_air_flow_rate = 20.0` (= 2.0 m³/s × `max_zones_per_ahu` 10, `scenario_generator.py:301-308`), so the cap never binds. The observer initializes it to max(8.67, 0.75·Σq_max), e.g. 15 for a 10-zone AHU (`observer.py:261, 346`), and has a downward EMA (`observer.py:329-330`).
- **Fix:** Initialize to Σq_max. Lower it only on repeated evidence that observed flow falls below commanded flow. Stop rescaling `alpha` (M1).

#### m5 — Plant constants are hard-coded and pump power is omitted
- **Evidence:** Min damper 0.10, 200 Pa, 0.70 recirculation, 308.15 K, 0.108 valve coefficient, COP 3.5 and fan efficiency 0.9 (`supervisory.py:15-22`, `observer.py:15-24`) match generator defaults but are not in the metadata. Pump power `Q_w·ΔP·1e5/0.98` (`pump.py:73-80`) appears in no cost model; measured 33–566 W, ≤ ~1% of energy.
- **Fix:** Learn the damper, pressure and recirculation floors from telemetry. Add a pump term ∝ `C_w·ΔP`, which favours wide-open valves at the lowest ΔP.

#### m6 — ASHP is crash-safe but mis-weighted
- **Evidence:** See table row: no tank, COP(T_out), heat billed as electricity, and billing capped at 180 kW while the delivered heat is not capped (`air_source_heat_pump.py:124, 166-169, 201`).
- **Fix:** Detect ASHP (the T_hw sensor equals the last setpoint with zero lag) and switch the reheat weight to `lam_elec/COP(T_out)`. Always use maximum T_hw, since COP does not depend on T_hw in this model.

#### m7 — `unocc_energy_share` is not a waste metric
- **Evidence:** `env_utils.py:112-136` classifies a step as unoccupied whenever `total_occupancy == 0`. That includes comfort-mode minutes before the first arrival, pre-conditioning, and gas that charges the tank and is drawn later (`boiler.py:160-179`).
- **Fix:** Report energy by regime (night/weekend free-float, freeze-guard, pre-conditioning, occupied), plus estimated ventilation heat and tank state of charge.

#### m8 — SLURM hygiene
- **Evidence**
  - 7-day walltime for ~10-minute single-scenario tasks (`eval_array.sbatch:4`, `gather.sbatch:4`) hurts backfill.
  - `TASK_CACHE` is never removed (`eval_array.sbatch:22-25`).
  - The `afterok` dependency between array and gather jobs is manual.
  - `setup_speed.sbatch:19-25` runs `curl | sh` and `uv sync` on a compute node, which needs outbound network.
  - Two ledger copies exist (Speed and local).
  - **Passes:** atomic `os.replace` writes (`experiment.py:45-49`), a single gather job, per-task caches, no login-node compute.
- **Fix:** Use `-t 02:00:00` for eval tasks; add `trap 'rm -rf "$TASK_CACHE"' EXIT`; add a submit wrapper that chains `--dependency=afterok`; treat the local ledger as the master copy.

#### m9 — Conf-tier hygiene
- **Evidence:** Gateway smoke runs execute candidates on `evaluation_scenarios/building_train_1/atlanta_2`, which is a conf scenario. Phase 0 EDA analysed conf baselines in detail (`COMPETITION_BRIEF.md:121` cites `b1/fairbanks_1` and `b1/phoenix_5`), and that informed design.
- **Fix:** Run gateway smoke on a tune scenario (B2). Allow at most 3 pre-registered conf promotion looks, each logged.

#### m10 — Runtime targets are inconsistent with the simulator
- **Evidence:** The charter (`Prompt/smart_buildings_manager_prompt.md:24`) targets "< 2 h … < 20 ms/step", but the simulator alone runs 37–84 ms/step (`experiment_log.csv` `sim_ms_per_step`; `COMPETITION_BRIEF.md:102`), i.e. 2.7–6.0 h. The plan says "<< 7 h".
- **Fix:** Replace both with the measured Kaggle budget (B2) and a policy budget of ≤ 2 ms p95 on the largest building.

### HIGH_VALUE_OPPORTUNITY

#### O1 — Mandatory outdoor-air heating is the largest controllable energy sink in cold climates
- **Physics**
  - Whenever an AHU runs, at least 30% of its airflow is outdoor air (`air_handler.py:200-203`), and every VAV on it draws at least `0.1·2.0·√(P/2000)` m³/s (0.063 m³/s at 200 Pa) (`vav.py:279-290`, min damper 0.1).
  - Upper-bound estimate for `v4_tight` on `b8/fairbanks_8`:
    - Mean blower power is 704 W. At 200 Pa and recirculation 0.7, mean supply flow is at most `704·0.9/(200·1.3) = 2.44` m³/s, so outdoor air is at most 0.73 m³/s.
    - With strip mean T_out = −10.6 °C and T_ret ≈ 292 K, outdoor-air heating is `0.73·1207·29 ≈ 26 kW`, **up to ~44% of the 59.2 kW mean gas**.
  - For a zone that genuinely needs heat, the ventilation penalty per joule delivered is `0.3·(T_ret − T_out)/(308.15 − T_z)` (≈ 0.6 J/J at −10 °C). That part is fixed by physics.
  - The avoidable part is min-damper air sent to in-band zones, and AHU-on time that delivers no heat. The 1-step loss (`supervisory.py:592-610`) charges only the current step's reheat. It ignores the heat debt that min-damper cold air builds up in in-band zones.
- **Action**
  1. Add a per-AHU ventilation-debt term `λ_gas·Σ_inband g_min,z·(T_z − T_mix)` to the candidate loss.
  2. Duty-cycle heating AHUs: fewer ON steps at maximum discharge temperature instead of continuous minimum flow.
  3. Recover zones while they are cold. The penalty scales with `1/(308.15 − T_z)`, which favours deep setback followed by fast recovery.
- **Expected value:** −5…−15% of cold-climate gas, i.e. about **−3…−8% of tune MAE** (Fairbanks is 59% of `tune_fast`).

#### O2 — Self-calibrating plant and thermal model
One module covering M1 + m4 + m5: online least-squares per-zone UA and τ from innovations, plus plant clamps learned from telemetry. It generalizes to unseen buildings by construction and has low overfit risk.

#### O3 — Capacity-aware setback and recovery planner
Each night, optimize one scalar per AHU (the recovery start time) using the identified model and the heating-capacity bound from M4. This replaces fixed-lead heuristics and allows deeper weekend setbacks with guaranteed recovery.
- Rough order of magnitude (UA is my estimate, not measured): lowering the average indoor temperature by 3 K more over a 59-hour weekend saves about `UA·3 K·59 h`. For `b8` (UA ≈ 2 kW/K) that is ≈ 350 kWh of gas per weekend, ≈ 3% of `fairbanks_8` MAE.
- The larger value is avoiding morning comfort-penalty tails on heavy buildings.

#### O4 — Replace the neural ES residual with low-dimensional robust tuning
Use CMA-ES or Bayesian optimization over ~8–12 interpretable knobs: margin, night floor, lead per K, energy scales, ventilation-debt weight and τ prior.
- Validation: leave-one-building-out over `b2`/`b5`/`b8` + 6–12 procedural buildings + synthetic extreme strips.
- Objective: mean MAE + λ·CVaR₂₀% (the mean of the worst 20% of scenarios).
- Needs roughly 10–20× fewer rollouts than weight-space ES, with far lower overfit risk.

#### O5 — Measure the headroom before paying for it
- Build a privileged offline "oracle" variant with true current zone temperatures from `env.building`, a perfect 24-hour weather and occupancy preview, run on tune only and never submitted. It bounds what better estimation and forecasting can buy.
- Log energy by regime (m7).
- If the oracle gains less than 5%, stop optimizing tune MAE and spend the effort on robustness.

### 4.5 Phase 3C-2 Error Analysis (Axis 4.2)

**(a) Why does `b2/fairbanks_2` show 0.48–6.35% of occupied steps more than 5 K out of band on `v4`, but 0% on `mpc_pulse_v2`?**

Normalized regret by hour bucket (from rollouts):

| Run | 06–09 | 12–16 | 16–19 |
| :--- | :---: | :---: | :---: |
| `v4_tight` | −0.0045 | | |
| `v4_base` | −0.0060 | | |
| `v4_econ` | −0.0103 | | |
| `mpc_v2` | −0.0023 | −0.0060 | −0.0063 |

Totals on this scenario:

| Run | p term | MAE | Mean gas | Mean blower |
| :--- | :---: | :---: | :---: | :---: |
| `v4_tight` | −0.00053 | 0.01136 | 85.2 kW | 1.47 kW |
| `mpc_v2` | −0.00145 | 0.01332 | 92.5 kW | 1.83 kW |

`mpc_v2`'s comfort term is **2.7× worse** despite 0% >5 K, and it uses 8.6% more gas and 24% more blower power. The ">5K %" figure is a misleading selection signal: rank on p-term and MAE, and treat >5 K as a tail constraint.

*Hypothesis* (consistent with the code; not confirmed against a trace):
- `v4` is a 1-step controller that holds zones at `zlo + 0.12 K` (`supervisory.py:930, 732`) with a pre-conditioning lead of at most 2.5 h (`:939`).
- Its slab model relaxes 2.3× too fast for `b2` (τ_obs 1.0 h vs 2.4 h). After cold nights and weekends the real slab keeps pulling `b2`'s large leaky perimeter zones (up to 328 m², U = 1.68, lowest envelope capacity 0.523 MJ/m³K) below band after 06:00.
- Because regret is normalized by present occupants, the few early arrivals in those zones dominate.
- `mpc_v2` uses an H-step minimum-drift trigger (`mpc.py:283-286, 675-684`) and band-depth targets (`heat_depths` up to 0.55 of the band). Together they pre-load heat, so there is no tail. But its bounded-recovery model and heuristic maintenance cost (`mpc.py:861-874, 474-488`) let zones sit just outside band every afternoon.
- **To confirm:** a traced rerun of `b2/fairbanks_2` (tune, allowed) logging per-zone T, observer `T_mass` vs the true slab, first-arrival times and coil saturation, 05:00–10:00 on Mondays.

**(b) Why do `fairbanks_2`, `fairbanks_8` and `atlanta_1` spend 41–54% of energy while unoccupied?**

- **It is not boiler waste.** The prompt's hypothesis is rejected:
  - Tank standing loss is 6.25 W/K·(T_w − T_out) (`boiler.py:353-362`: L = 2 m, r = 0.5 m, 0.06 m insulation, k = 0.067, h = 5.6). Holding 345 K vs 310 K at −25 °C costs 219 W, which is 0.4% of 59 kW gas.
  - A 310→345 K charge (35 K × 6.27 MJ/K = 219 MJ) is stored and drawn by the coils later (`boiler.py:160-179`).
  - The residual charge left at the end of the episode is at most 219 MJ per 30 days, ≈ 85 W average.
  - The 344 K daytime floor costs only standing loss.
- **Actual causes**
  1. A metric artifact (m7): tank charging before 06:00 and comfort minutes before the first arrival count as "unoccupied".
  2. Physics: only ~36% of steps are occupied, and envelope plus ventilation losses continue during freeze guard, up to 2.5 h of pre-conditioning and up to 3 h of pre-charge.
  3. Every AHU-on step at night carries at least 30% outdoor air (O1).
- **Levers that remain:** O1 and O3. Boiler pre-charge tweaks are not a lever.

**(c) What floor on MAE is still left?**

- **Comfort:** at most 0.00027 (2.9%) of `tune_fast` MAE remains.
- **Energy (~97%):** bounded below by envelope losses, removal of the comfort-mode internal gains (10 W/m², `simulator_flexible_floor_plan.py:429-437`), and mandatory outdoor air.
  - Practically removable with known levers: 5–15% in cold climates (O1, O3) and 2–5% in hot ones (TOU shifting is worth at most ~8% of the shifted kWh).
  - That puts a realistic `tune_fast` floor for this architecture at about **0.0082–0.0090**.
- The larger, unmeasured term is the unseen-building generalization gap (M1, M4), which can add 0.005–0.05 on individual cold or heavy scenarios. That is where the next points are. O5 replaces this estimate with a measurement.

---

## 5. Strategic Recommendation for Phases 3D–6

### 5.1 Branch C: **replace** it with C′ "Calibrate-and-Tune"

**Why drop the neural ES residual policy:**
1. **Little to gain.** The term a residual can plausibly improve beyond physics (comfort) is ~3% of MAE. Energy is near physical floors set by plant limits a residual cannot change (outdoor-air fraction ≥ 30%, discharge ≤ 308.15 K, C_w ≤ 561 W/K per VAV).
2. **High cost.** One 8,640-step rollout takes 5–12 CPU-minutes at 37–84 ms/step. A modest ES run (population 32 × 8 scenarios × 150 generations ≈ 38k rollouts) needs **≈ 3–8k CPU-hours**, before generating the procedural pool.
3. **Overfitting.** There are only 3 real tune buildings plus generator clones. A residual learns building-specific corrections, which is exactly what the hidden test punishes.
4. **More failure surface.** The safety shield adds code that can break.
5. **Nothing is built yet:** `generate_procedural.py`, `train_es_hpc.py` and `graph_residual.py` are all missing.

**Arguments for keeping it:** nonlinear correction of slab lag and weather anticipation, and novelty for the Paper Track. They do not outweigh the above for the leaderboard.

**C′ = O2 + O3 + O4**, run as Speed `sbatch` arrays on the existing harness. If a learned component is wanted for the Paper Track, train a small LOBO-validated regressor that predicts τ/UA from floor-plan priors and the first 48 h of telemetry, not a policy residual.

### 5.2 Prioritized roadmap, ranked by expected unseen-test MAE reduction relative to risk

| # | Phase | Work item | Expected effect | Cost / risk |
| :---: | :---: | :--- | :--- | :--- |
| 1 | 3D-0 | **B1** occupancy self-calibration + warm standby; **m2** prefix fix; semantic stress tests | Removes a ~100× catastrophic tail | ≤ 1 day; none |
| 2 | 3D-0 | **B2** full-length tune-scenario gateway parity + first Kaggle submission of `v4` | Measured runtime and packaging; de-risks every later phase | 1 submission |
| 3 | 3D-1 | **M3** kwargs / SHA / cache-key / ledger fixes; recover `v4_tight`/`econ` kwargs | Makes comparisons valid | Trivial |
| 4 | 3D-1 | **M2** rebalanced `tune_fast`; tune-15 for `v4*` and `mpc_v2` | Correct selection | ≈ 15 rollouts per candidate on Speed |
| 5 | 3D-2 | **M1/O2** exact `alpha`, energy-balance slab, τ-bank identification; **M4/O3** capacity-aware lead and floor | −2…−10% on heavy/unseen buildings plus tail safety | Moderate engineering, low overfit |
| 6 | 3D-2 | `train_proc` extreme bank (shifted tune strips; heavy / curtain-wall procedural buildings) | First exposure to −40 °C before conf | Generator work |
| 7 | 3D-3 | **O1** ventilation-debt cost + heating duty-cycling | −3…−8% tune MAE | Moderate |
| 8 | 3E | **O4** CMA-ES/BO over ~10 knobs, LOBO + CVaR | −2…−5% | Speed compute, low overfit |
| 9 | 3E | **m1** exact weights, **m5** pump term, **m6** ASHP switch | −0.5…−2% | Trivial |
| 10 | 3F | Build the decorrelated Slot B (§5.3) | Hedges correlated failures | Moderate |
| 11 | 4 | One pre-registered conf confirmation for A-final and B-final; (K, V) and missing-floor-plan stress; realistic p95 latency on `b2`/`b5` | Gate | ~30 rollouts |
| 12 | 5 | Materialize the locked audit bank; full parity, runtime and `PRE_SUBMISSION_REVIEW.md` | Gate | — |
| 13 | 6 | Package, submit and lock | — | — |

**Deprioritize:** A5 TOU pre-cooling (≤ 8% of shifted kWh), boiler pre-charge tweaks (< 1%), and the neural ES residual.

### 5.3 Two-slot final portfolio

**Slot A (primary): Branch A v5**
- **Composition:** `v4` + B1 fix + calibrated observer (O2) + capacity-aware setback and recovery (O3) + ventilation-debt cost (O1) + exact weights (m1). Hyper-parameters come from O4 (LOBO + CVaR).
- **Selection:** tune-15 + `train_proc`, confirmed **once** on conf.
- **Latency target:** ≤ 2 ms p95.

**Slot B (hedge): a deliberately decorrelated conservative controller**
- **Must not share:** the model nowcast, occupancy-driven shutoff during comfort hours, the 2.5 h lead cap, and the conditional 283 K floor.
- **Design:**
  - schedule-only comfort logic;
  - lagged-sensor PI control with a 0.4–0.5 K margin inside the band;
  - generous fixed pre-heat (≈ 4 h when T_out < 0 °C, 2 h otherwise);
  - night floor ≈ 288 K;
  - maximum-discharge heating rule, reusing the verified coil and outdoor-air physics constants.
- **Expected:** ~5–15% more energy than Slot A on tune, with near-zero >5 K tails on heavy, cold or unseen buildings.
- **`mpc_pulse_v2`:** qualifies only if it drops the shared heuristics and gets under 5 ms max.

**Selection rule.** Slot A must win on conf mean. Slot B must win on conf worst-3 CVaR **or** on the synthetic-extreme bank. If B does neither, it adds no hedge; replace it with an A-variant that uses a different state estimator. Kaggle scores the better of the two final selections, so B is only worth its slot if its failure modes are genuinely different from A's.
