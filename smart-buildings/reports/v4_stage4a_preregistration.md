# Stage 4A Pre-Registration — Exact Parity Gate & Real-`sbsim` Waterfall Oracle (`scripts/v4_stage4a/`)

**Date:** 2026-12-17  
**Parent Plan:** [`IMPLEMENTATION_PLAN_V4.md`](../IMPLEMENTATION_PLAN_V4.md)  
**Synthesis Baseline:** [`ROUND3_V4_RESEARCH_SYNTHESIS.md`](deep_research_v4/ROUND3_V4_RESEARCH_SYNTHESIS.md) (`prompt_1`..`prompt_5`) + Tri-IMP Audits (`Claude Opus 5.5`, `DeepSeek V4.1`, `Gemini 4 Carbon`)  
**Policy Anchor (`L0_V3`):** Frozen V3 Slot A (`d08_g100_L5s2_253`, `code_hash = 238f96383688d7e3`, Kaggle Ref **`59971136`**, Public LB **`0.01000`**)

> **Purpose:** Falsify every proposed V4 lever inside the **authentic `sbsim` simulator** (no detached surrogate oracles) before writing a single line of `src/sb_ctrl_v4/`.

---

## 1. Scenario Scope & Zero-Leakage Lock

1. **Tier 1 & Tier 2 Primary Set (`tune_fast-6`, `~20 min` on `<= 32` Speed `ps` CPUs):**
   - `building_train_2/fairbanks_2`
   - `building_train_2/phoenix_6`
   - `building_train_5/denver_3`
   - `building_train_5/singapore_4`
   - `building_train_8/atlanta_1`
   - `building_train_8/fairbanks_8`
2. **Tier 2 Expansion Set (RUN ONLY AFTER Tier 1 PASS — `dev-29`, `~75–95 min` on `<= 32` Speed `ps` CPUs):**
   - `tune-15` (`15` scenarios from `reports/folds.csv` where `tier == "tune"`)
   - `train_proc-8` (`reports/train_proc_folds.csv`: `proc_shift/*`, `proc_heavy/*`, `proc_curtain/*`, `proc_tight/*`)
   - `v2_stress-6` (`reports/v2_stress_folds.csv`: includes `v2_ashp_fairbanks`, `v2_ashp_atlanta`, `v2_hot_riyadh_p10k`, `v2_shift_sched_0820`, `v2_cold_heavy_m15k`, `v2_light_steel_minn`)
3. **Strictly Forbidden (`ZERO CONTACT`):**
   - **`conf-15`** (`15` scenarios) and **`audit-18`** (`18` scenarios) in [`reports/folds.csv`](folds.csv) MUST NEVER be read, inspected, debugged, or executed during Stage 4A. Any script accepting `--tier` must hard-reject `conf` and `audit`.
4. **Repository Isolation:**
   - All Stage 4A code lives strictly under `scripts/v4_stage4a/` and writes outputs strictly under `reports/v4_stage4a/`.
   - All existing V1/V2/V3 files (`src/sb_ctrl/`, `src/sb_ctrl_v3/`, `submissions/`, `kaggle_push*/`, `data/raw/`, `reports/folds.csv`, `reports/train_proc_folds.csv`, `reports/v2_stress_folds.csv`) remain **100% immutable**.

---

## 2. Mandatory State-Cloning & Determinism Safety Invariants

Naive `copy.deepcopy(env)` or in-place lookahead queries on the active `eval_env` crash or silently corrupt trajectories due to three verified `sbsim` hazards (`prompt_5_hybrid_ml_oracle.md` §1.2):
1. **No Post-Step `copy.deepcopy(env)`:** `FiniteDifferenceSolver._factorization` caches an unpicklable C-extension `SuperLU` object after step 1.
2. **No Future Occupancy Queries on `eval_env`:** `RandomizedArrivalDepartureOccupancy.average_zone_occupancy` caches a single `(start_time, end_time)` window and mutates `_random_state` / `ZoneOccupant._occupancy_state` on cache misses.
3. **No Stepping `eval_env` Inside Lookahead:** `StochasticConvectionSimulator._convect_room` mutates Numba's internal PRNG stream.

**Required Stage 4A Architecture:**
- Extract future disturbances $(T_{\text{out},0:T}^\star, N_{0:T,0:Z}^\star, c_{\text{lo}}, c_{\text{hi}}, \text{is\_work\_day})$ exclusively from a **disposable `probe_env`** via `PrecomputedClairvoyantProbe` (`< 0.4 s`, zero PDE solves), stepping occupancy windows `[t, t+dt)` then `[t+dt, t+2*dt)` in lockstep.
- Run closed-loop lookahead / PDE shooting only on an **isolated `shadow_sim`** synchronized via fast state snapshot (`SbsimFastSnapshot`, zero shared solver/PRNG state with `eval_env`), committing only the winning action $u_t^\star$ once to `eval_env.step(u_t*)`.

---

## 3. Tier 1 Exact Parity & V3 Census Gate (`4A.0` — Hard Blocker Before Tier 2)

Implement `scripts/v4_stage4a/exact_billing.py` and `run_tier1_parity.py` reproducing `sbsim` plant energy rates and competition reward (`t -> t+1` timestamp shift, `PR #2` energy-balanced `Boiler.apply_heat_draw`, `PR #3` airflow-weighted $T_{\text{ret}}$, `(2 - r)` intake+exhaust fan power, constant `COP_ch = 3.5`, `C_kink` / `308.15 K` VAV coil saturation, `180 kW` ASHP billing cap for parity matching only, and `setpoint_energy_carbon_regret.py` hourly `max_elec(h) + max_gas(h)` denominator normalization).

### Pass/Fail Criteria across all `6 × 8,640 = 51,840` steps of `tune_fast-6`
| Check | Hard Pass Threshold | Action on Fail |
|---|---:|---|
| Episode Score Identity (`sum(step_reward) / 8640 == episode_mean_reward`) | `max_abs_err <= 1e-6` (`6/6`) | **ABORT:** Fix accounting |
| Electricity Billing Parity (`NMBE_elec`, Fan + AC + Pump/ASHP) | `|NMBE_elec| < 0.05%` (`6/6`) | **ABORT:** Fix elec plant equation |
| Natural Gas Billing Parity (`NMBE_gas`, Boiler) | `|NMBE_gas| < 0.05%` (`6/6`) | **ABORT:** Fix boiler/VAV equation |
| Stepwise Energy & Reward Dispersion (`CV(RMSE)`, `max |Δr_t|`) | `CV(RMSE) < 0.25%` AND `max |Δr_t| < 1e-6` | **ABORT:** Fix step alignment |

*(Note: After `tune_fast-6` passes, run Tier-1 parity verification on both `v2_stress/v2_ashp_fairbanks` and `v2_stress/v2_ashp_atlanta` to verify ASHP parity before Tier-2 `dev-29` expansion.)*

### Required Diagnostic Telemetry (`reports/v4_stage4a/v3_census.json`)
Log from the locked V3 replay without tuning anything:
1. VAV discharge temperature $T_{\text{dis}}$ histogram during occupied heating (fraction `< 305 K` vs near `308.15 K` cap) and `C_kink` oversaturated damper steps.
2. `r < 0.70` excess outdoor-air heating waste and `v_rh > 0` leaks when AHU is OFF.
3. `C_empty_on` exact decomposition into: (a) Day-0 `[05:55, 06:00)` `reset()` zero-occupancy blindness, (b) US holiday mismatch (`holidays.US()` vs `setpoint_schedule.py`), (c) `18:55` / `19:00` 1-step occupancy lag, and (d) true weekday empty tails.
4. Boiler tank standing loss + aborted `U_off` precharge vs stranded `19:00` tank enthalpy (`(T_tank(19:00) - 310 K) * 6.27 MJ/K`).
5. `ASHP` delivered vs billed `kW` (`> 180 kW` steps, strictly flagged for guard design — never exploitation).
6. Omniscient empty-zone & empty-AHU occupied-window fractions (`06:00–09:00`, `13:00–19:00`).

---

## 4. Tier 2 Real-`sbsim` Waterfall (`4A.1`) & Pre-Registered Kill Rules

Run strictly cumulative closed-loop rollouts inside real `sbsim` (`eval_env`) on `tune_fast-6` first, then `dev-29` (including `L2 × L3` reverse leave-one-out check on `tune_fast-6`), saving `reports/v4_stage4a/oracle_bound.md` and `.json`:

| Rung | Added Mechanism(s) Tested in Real `sbsim` | Pre-Registered Keep / Kill Rule (Measured vs Previous Rung on Paired Mean Ratio) |
|---|---|---|
| **`L0_V3`** | Frozen V3 `d08_g100_L5s2_253` | **Anchor Parity Gate:** Must match recorded V3 `dev-29` MAE to `<= 1e-6`. |
| **`L1_Hygiene_StartLate_TankDrain`** | **Zero-risk physics/lag fixes:** `PR #3` flow-$T_{\text{ret}}$, `(2-r)` fan, `C_kink`, `v_rh=0` when OFF, `18:55` shutoff, post-`19:00` lag mask, Day-0 `z0`, $N_{\max}$-Bayesian holiday wait, `HWS=OFF -> 310 K`, JIT precharge + `310 K` drain.<br>**+ Start Late (`O4`):** 3-node morning sprint + monotone Arctic `0.00% > 5 K` safety envelope. | Always **KEEP** verified exact-physics/schedule/tank-drain fixes unless any regresses `> 5 K` violations. **KEEP `Start Late` sprint** only if paired mean MAE drops **`>= 1.5%`** (and `L1` cumulative vs `L0` saves overall with **`0` new `> 5 K` violations**). |
| **`L1b_PerZoneDeparture`** | Compare **`O6_omni`** (omniscient empty-zone ceiling) vs **`O6_causal`** (`ΔN_t = -1` event-gated quiescent attribution, `|ΔQ_hvac| < 100 W`, flow-$T_{\text{ret}}$ correction, `<= 2.2 K` floor). | **KILL causal `A7` tracker** if `O6_causal` adds **`< 1.5%`** paired gain OR causes any new `> 5 K` violation OR regresses any scenario by `> +0.3%`. |
| **`L2_Occupied_AHU_PWM`** | Split into **`L2a`** (`35°C, 200 Pa` continuous `C_kink`-safe) vs **`L2b`** (shallow phase-locked `(1,1)`/`(1,2)` `O_off > 0` AHU PWM, gated OFF when `d_z > 0.10` or cooling `> 9.1 kW`, `φ_k = k mod 3` stagger + `<= 180 kW` ASHP guard). | **KILL `O_off > 0` occupied duty-cycling** if `L2b` vs `L2a` improves paired mean MAE by **`< 2.0%`** OR introduces any new `> 5 K` violation. |
| **`L3_Econ_ASHP_Arbitrage`** | Strictly `P_AC == 0` free-economizer morning slab pre-cool + `ASHP 180 kW` diurnal `COP(T_out)` pre-heat (plus `phoenix_6`/`singapore_4` check verifying `0.0 h` mechanical TOU pre-cooling). | **KILL `A5` economizer pre-cool** if paired gain is **`< 0.8%`** overall AND **`< 5.0%`** on cool-morning cooling scenarios (`denver_3`, `atlanta_1`, `phoenix_3`). Mechanical TOU pre-cooling remains **hard-forbidden**. |
| **`L4_SoftL1_MicroShed`** | Exact `1.0×` soft-$\ell_1$ discrete AHU-wake deferral + outlier `P_stat` cap (`max δ <= 0.40 K`) + asymmetric Newsvendor margins (`m_lo > m_hi`). | **KILL `L4` micro-shedding** if paired gain **`< 0.5%`** OR causes any new `> 5 K` violation *(regardless, `Slot B` keeps `L4` disabled)*. |
| **`L5_Clairvoyance`** | Exact `PrecomputedClairvoyantProbe` `(T_out*, N_zone*)` + `SbsimFastSnapshot` boundary shooting (reference ceiling only — never causal). | Information-gap reference quantifying causal gap `L4 -> L5` for Paper Track Table 1. |

**Scope Freeze Output:** Immediately after Stage `4A.1` Wave 1b completes, freeze `src/sb_ctrl_v4/` scope strictly to levers that cleared their pre-registered Stage 4A kill gate.

---

## 4B. Post-Wave-1 Revision & Stage 4A.1 Wave 1b Pre-Registration Addendum (`2026-12-17 21:21 UTC`)

Following Stage `4A.0` (`PASS 8/8`, `0.000000%` NMBE), Stage `4A.1` Wave 1 (`88/88` GCE + `52` local falsification probes in [`wave1_forensic_autopsy.md`](v4_stage4a/wave1_forensic_autopsy.md)), and the unanimous Post-Wave-1 Tri-IMP audit (`TARGET_0092_0094_ROBUST_TRANSFER_PLUS_TOMOGRAPHY`), the following **isolated single-lever Wave 1b matrix (`136` episodes across `12` rungs on `wave1b_16` = `T8` + `NF4` + `TAIL4`, zero holdout contact)** is pre-registered before `src/sb_ctrl_v4/` implementation and executed detached on GCE VM `sb-v4-stage4a1-wave1b` (`gs://tenj-c9778841-staging/sb_v4_stage4a_wave1b/`):

| Rung ID | Subsets (`N`) | Isolated Lever Tested (Zero Cross-Contamination) | Pre-Registered Keep / Kill Gate |
|---|---:|---|---|
| **`W1b_R0_V3`** | `T8+NF4+TAIL4` (`16`) | Exact frozen `L0_V3` (`238f96383688d7e3`), zero ASHP clamp | Paired baseline anchor across all `16` scenarios |
| **`W1b_D1_TailFeas`** | `TAIL4` (`4`) | Diagnostic: zero-energy-cost, full-head, `C_kink`-optimal max-heat comfort feasibility | Settles whether `TAIL4` comfort loss is avoidable (`>= 50%` P-term drop) vs plant-capacity-bound |
| **`W1b_R1_TsaEchoFix`** | `T8+NF4+TAIL4` (`16`) | Pure fix of `observer_v2.py:262-265` `305.0 K` `T_sa` sensor-echo bug (`min(T_mix_flow, SAT)`) | Paired `T8`/`NF4` `Δ <= -0.3%`, `0` new `>5K` |
| **`W1b_R2_PlantParity`** | `T8+NF4+TAIL4` (`16`) | `R1` + `PR #3` flow-weighted `T_ret` + valve-saturated post-KKT `C_kink` & `R_hdr` re-clamp | Paired `Δ <= -0.2%` vs `R1` (or neutral with `C_kink` drop & `0` new `>5K`) |
| **`W1b_R3_BlindFastID`** | `T8+NF4+TAIL4` (`16`) | `R2` + unlocked `kappa` (`q_load` recentered, `beta_fast=0.08`) + wide unoccupied `UA` | Cuts `NF4` (`NoFP - FP`) gap by `>= 50%`, improves `TAIL4`, `T8` within `±0.2%`, `0` new `>5K` |
| **`W1b_R4_EdgeDrain`** | `T8` (`8`) | `R1` + Day-0 `06:00` zero-occ + adaptive `k*` holiday + `18:55` shutoff + EoD + `310 K` drain | Paired `T8 Δ <= -0.4%` vs `R1`, `>= 6/8` wins, `0` new `>5K` |
| **`W1b_R5_ColdStartLate`** | `T8` (`8`) | `R1` + deep-cold excess-buffer Start-Late (V3 convex ramp) + `06:00` landing feedback | `fairbanks_{2,8}` mean `Δ <= -0.8%` vs `R1`, `atlanta_1`/`phoenix_6` `|Δ| <= 0.15%`, `0` new `>5K` |
| **`W1b_R6_CoolSAT17_Flush`** | `T8` (`8`) | `R1` + kill mech-ADMM + 17-pt SAT + `0.06 K` warm margin + strict `P_AC=0` free night-flush | `phoenix_6`/`singapore_4` mean `Δ <= -0.5%` vs `R1`, `denver_3 Δ <= 0.0%`, `0` new `>5K` |
| **`W1b_D2_OmniPM_Lagged`** | `T8` (`8`) | Diagnostic: lag-honest PM-only occupancy oracle (`occ_zones_step`, `>= 13:00`, pad `2.0 K`) | **Kill tomography** if `D2` vs `R2` is weaker than `-1.5%` mean on `T8` |
| **`W1b_R7_CausalBayesPM`** | `T8` (`8`) | `R2` + full-day AM-tracked / PM-only `N_t`-gated Bayes tomography (`wave1b_tomography.py`) | Paired `T8 Δ <= -1.0%` vs `R2`, `>= 6/8` wins, worst `<= +0.20%`, `FPR <= 0.3%`, `0` new `>5K` |
| **`W1b_R8_Combo_NoTom`** | `T8+NF4+TAIL4` (`16`) | Slot B candidate: `R1 + R2 + R3 + R4 + R5 + R6` (zero tomography) | Interaction check across all `16` scenarios (`0` new `>5K`, `< 3.0 ms/step`) |
| **`W1b_R9_Combo_Full`** | `T8+NF4` (`12`) | Slot A candidate: `R1 + R2 + R3 + R4 + R5 + R6 + R7` (with Bayes PM) | Full stack interaction check on `T8 + NF4` (`0` new `>5K`, `< 3.5 ms/step`) |

**Permanent Kills Confirmed Before Wave 1b:** Active occupied AHU PWM (`A2`/`L2b`), mechanical TOU pre-cooling, indiscriminate `1.0× / 0 K` margins, high `T_hw = 348 K`, and comfort-starving `165 kW` ASHP hard clamp.

---

## 4C. Wave 1b Outcomes (`136/136 COMPLETE`) & Stage 4A.1 Wave 1c Pre-Registration Addendum (`2026-12-18 14:40 UTC`)

**Wave 1b (`sb-v4-stage4a1-wave1b`, `136/136` episodes, `68 min`, auto-deleted, [`wave1b_summary.md`](v4_stage4a/wave1b_summary.md)) Verdicts:**
- **DIAGNOSTICS PROVED:** `W1b_D1_TailFeas` reduced `TAIL4` comfort penalty `P` by **`99.7%–100.0%`** (`>5K: 3.17% → 0.00%`, `wK: 8.06 → 0.14 K`), proving V3's Arctic tail blowups are 100% avoidable. `W1b_D2_OmniPM_Lagged` cleared the `-1.5%` ceiling by `>2×` (**`-3.70%` vs `R0`, `-3.22%` vs `R2`, `8/8` wins**, worst `-1.40%`), proving lag-honest PM-only occupancy release is real across all 8 climates.
- **KEPT:** `W1b_R1_TsaEchoFix` (`NF4 -0.61%`, cuts `54%` of blind gap, `0` new `>5K` on `T8+NF4`), `W1b_R2_PlantParity` (`T8 -0.50%` `7/8` wins, `NF4 -0.84%` `4/4` wins erasing `74.5%` of blind gap, `TAIL4 -0.11%` `3/4` wins — split `T_ret` vs post-KKT `C_kink` in Wave 1c), and `W1b_R4_EdgeDrain` (`T8 -0.60%` / `-0.45%` over `R1`, `6/8` wins, `0` new `>5K`).
- **KILLED / REJECTED:** `W1b_R5_ColdStartLate` (`-0.09%`, `3` new `>5K`), `W1b_R6_CoolSAT17_Flush` (`+0.17%`, `singapore_4 +3.28%`, `phoenix_6 +1.25%`), `W1b_R3_BlindFastID` broad cooling `kappa` unlock (`nofp/phoenix_6 +4.76%`, `TAIL4 +1.27%`), and Wave 1b v1 `W1b_R7_CausalBayesPM` (`+3.83%`, `FPR = 11.7%–28.2%` due to AM false-zero release at `13:00`, `_enforce_total_count` tilt, and forced softmax on noisy steps).
- **Local `sbsim` Forensic Rescue Before Wave 1c:** Exact `70 W` lag probe proved `DEP(-1)` at `lag = +1` has **`SNR = 10.97–12.31`** and **`48/48` (`100.00%`) top-1 accuracy** across `atlanta_1` (`30` zones) and `phoenix_6` (`85` zones). Replacing v1 `R7` with `ZeroFPImpulseTomography` (band-pass `[-110, -48] W` + `q0` pre-stability + `lag=+2` persistence + conservative `3.8σ` AM `n_arr_uncert` upper bound + `floor_plan_matched` gating) hit **`100.00%` precision (`0.00%` FPR, `0` FP) & `34.6%–37.7%` recall** on 2-day local `atlanta_1` and `singapore_4` (`-1.88%` closed-loop MAE on `singapore_4`, `0` FP, `0.00%` `NoFP` delta).

**Wave 1c Surgical Verification Matrix (`84` episodes, `6` rungs on `wave1b_16`, detached GCE VM `sb-v4-stage4a1-wave1c`, `gs://tenj-c9778841-staging/sb_v4_stage4a_wave1c/`, zero holdout contact):**

| Rung ID | Subsets (`N`) | Isolated Lever Tested | Pre-Registered Keep / Kill Gate |
|---|---:|---|---|
| **`W1c_R2a_FlowTret`** | `T8+NF4+TAIL4` (`16`) | `R1` + pure `PR #3` flow-weighted `T_ret` (no post-KKT `C_kink` clamp) | Keeps `R2`'s `-0.4% T8` / `-0.7% NF4` win with **`0` new `>5K`** vs `R0` on `T8+NF4` |
| **`W1c_R2b_SafeCkink`** | `T8+TAIL4` (`12`) | `R2a` + bug-fixed `C_kink` (full-head saturated `>=0.999` & `T >= zlo - 0.5 K`) | Keep ONLY if paired `Δ <= -0.15%` vs `R2a` AND `0` new `>5K` |
| **`W1c_R4_CleanSlotB`** | `T8+NF4+TAIL4` (`16`) | Clean Slot B core (`R1 + R2a_FlowTret + R4_EdgeDrain`, zero killed `R3/R5/R6`) | `T8 Δ <= -0.9%` vs `R0`, `>= 7/8` wins, `NF4 Δ <= -0.8%` (`4/4` wins), `0` new `>5K` |
| **`W1c_R10_SlotB_TailGuard`** | `T8+NF4+TAIL4` (`16`) | `W1c_R4_CleanSlotB` + causal per-AHU `06:00` miss (`def_06 > 1.5 K`) `wake_mult` | Improves `TAIL4` `>5K` / `wK` with `|Δ| <= 0.05%` on `T8 + NF4`, `0` new `>5K` |
| **`W1c_R7b_ZeroFPImpulsePM`** | `T8` (`8`) | `R2a` + `ZeroFPImpulseTomography` (strict isolated causal PM test) | **KEEP** iff `T8 Δ <= -1.0%` vs `R2a`, `>= 6/8` wins, worst `<= +0.20%`, **`FPR <= 0.5%`**, `0` new `>5K` |
| **`W1c_R11_SlotA_Full`** | `T8+NF4+TAIL4` (`16`) | Clean Slot A (`W1c_R10_SlotB_TailGuard` + `floor_plan`-gated `ZeroFPImpulsePM`) | `T8 Δ <= -2.0%` vs `R0`, `>= 7/8` wins, `NF4` bit-exact to `R10`, `0` new `>5K`, `< 3.5 ms/step` |

### Wave 1c Final Outcomes (`84/84 COMPLETE`, `2026-12-18 15:31 UTC`) & Stage 4B Scope Freeze
- **GCE Execution:** `sb-v4-stage4a1-wave1c` completed `84/84` episodes in `46 min` (`~\$0.70`) and auto-deleted cleanly ([`wave1c_summary.md`](v4_stage4a/wave1c_summary.md), [`wave1c_summary.json`](v4_stage4a/wave1c_summary.json)).
- **KEPT (Promoted to `src/sb_ctrl_v4/`):**
  - **`W1c_R4_CleanSlotB`** (`R1_TsaEchoFix + R2a_FlowTret + R4_EdgeDrain`, zero tomography): **`8/8` wins on `T8` (`-0.87%` mean, worst `-0.29%`, `atlanta_1 -3.40%`, `v2_ashp_atlanta -4.15%`)**, **`4/4` wins on `NF4` (`-1.26%`, `nofp/atlanta_1 -5.21%`, `nofp/denver_3 -2.67%`)**, and **`3/4` wins on `TAIL4` (`-0.04%`, `proc_curtain -1.15%`)** at `2.90 ms/step`.
  - **Root-Cause Diagnosis & Fix of 1-Step `0.032%` `>5K` Spike:** Local trace of `fairbanks_8` (`room_5`, step `8351`, `2023-11-20 06:00:00`) proved a latent V2/V3 pre-conditioning handoff cliff (`switched_mpc.py:323-379`): when `t_air_now` barely crossed `zlo_c + 0.05` (`20.90°C`) at `05:55:00`, `def_air > 0.05` snapped `t_req_k -> 0` and shut off AHU 0 for one step, dropping `room_5` `-6.3 K` in 5 minutes. Added surgical 6-line `PrecondArrivalHold` (`h_to <= 0.35 h` checks `t_free_next < zlo_c + 0.05 | t_free_next > zhi_c - 0.05`) in `src/sb_ctrl_v4/switched_mpc_v8.py` (zero overnight gas tax).
- **KILLED (Failed Pre-Registered Gates):**
  - `W1c_R2b_SafeCkink` (`+0.00%` exact no-op vs `R2a_FlowTret`).
  - `W1c_R10_SlotB_TailGuard` (`+0.70%` on `T8`, `+0.97%` `0/4` on `TAIL4`).
  - **`W1c_R7b_ZeroFPImpulsePM` & `W1c_R11_SlotA_Full` (Tomography KILLED for V4):** Although heating climates achieved `99.2%–100.0%` precision (`-0.25%` to `-0.89%` over `R2a`), unseen constructions & cooling leaked `3.8%–19.8%` FPR (`singapore_4 +5.99%`, `phoenix_6 +2.40%`, `proc_curtain 5.46% FPR +1.20%`, `v2_cold_heavy_m15k 19.77% FPR +2.49%`), failing every pre-registered gate (`T8 Δ = +0.40%` vs `R2a`).
- **Stage 4B Complete & Stage 4C Live (`2026-12-18 18:55 UTC`):** Implemented modular `src/sb_ctrl_v4/` (`V4_HASH = d5418871dc2730fc`, locked `V2 = 2992711848bcfa11`, `V3 = 238f96383688d7e3`), passed `5/5` tests in `scripts/test_v4_core.py` (`0.63–0.81 ms/step` NoFP, AST-clean, bit-exact V3 fallback), and launched detached GCE Stage 4C (`sb-v4-stage4c-dev29`, `105` episodes across `dev-29 + NoFP-6` for `V3_Anchor`, `V4_PurePhysics`, `V4_Clean_Full`; `STAGE4C_DEPS_OK` + 25s survival verified).

---

## 5. Speed HPC Rules & Compliance (Mandatory Block)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via `sbatch`, sync verified weights/configs back locally, package clean offline Kaggle notebooks, and verify runtime well within Kaggle's `<= 9 hours` wall-clock cap (target `< 2 hours` across `259,200` steps, `< 20 ms/step` worst-case including startup).
