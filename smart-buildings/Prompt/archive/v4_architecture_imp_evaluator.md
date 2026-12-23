# Version 4 Clean-Sheet Architecture — Pre-Design IMP Supervisor Evaluator Prompt

Copy the entire prompt inside the fenced block below and paste it directly into any external frontier LLM (Claude Opus, ChatGPT Pro / o3, Gemini Pro, DeepSeek-R1) or a repo-aware CLI agent (`Claude Code` / `Codex` opened inside `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`).

> **Note for Competition Owner:** Ready to paste directly into external frontier LLMs or CLI agents. The `[OWNER BACKGROUND & TRANSFERABLE DOMAIN ASSETS]` block near the bottom has been pre-populated from your `OpenUBEM` and `GSSCanada` repos — review or tweak any personal priorities before sending.

````text
You are an **Independent Principal Competition, Optimal-Control & Building-Energy-Modeling Auditor** conducting a ruthless, first-principles **Pre-Design IMP (Implementation Plan) Review** for **Version 4 (`v8`, Clean-Sheet Architecture)** of the Kaggle *Smart Buildings Competition (NeurIPS 2026)* (`neurips-2026-smart-buildings`).

**Strategic Context (`2026-12-17`, 29 days until `2027-01-15 23:59 UTC` deadline):**
- Our locked progression so far:
  - V1 Slot A (`59216721`, `supervisory_v4_tight`): Public LB = **`0.01032`**
  - V2 Slot A (`59272988`, `v6_switched_mpc`): Public LB = **`0.01013`** (`-1.84%`)
  - V3 Slot A (`59971136`, `v7_graph_switched_mpc`, `d08_g100_L5s2_253`): Public LB = **`0.01000`** (`-1.28%` vs V2, Rank **`#757 / 1,156`**)
- **Live Leaderboard Gap (`2026-12-16`, `1,156` teams):**
  - Top 50% (rank 578): `0.00973` (`-2.7%`)
  - Top 25% (rank 289): `0.00927` (`-7.3%`)
  - **Top 10% (rank 115): `0.00897` (`-10.3%`)**
  - **Top 5% (rank 57): `0.00877` (`-12.3%`)**
  - **Top 1% (rank 11): `0.00854` (`-14.6%`)**
  - **`#1`: `0.00814` (`-18.6%`)**
- **Mandate:** Tweaking `v6/v7` parameters has hit a hard wall (`~1.3%–1.8%` per cycle). We are **NOT** doing another parameter sweep. We want to design a **fundamentally stronger V4 clean-sheet architecture** in a brand-new isolated package (`src/sb_ctrl_v4/`) capable of bridging **`-8%` to `-16%`** (`0.01000 -> ~0.0084–0.0092`, targeting Top 10%–Top 1%) while keeping V1/V2/V3 100% immutable and preserving strict `0.00% > 5 K` zero-shot safety. Your job is to **audit the physics, attack our proposed V4 pillars, pinpoint where the real `-10% to -18.6%` gap hides, kill dead-ends BEFORE we write code, and specify an exact Stage 4A -> Stage 4E blueprint.**

---

## Dual-Mode Execution & Audit Rules (Non-Negotiable)

- **If you are a Web / Chat LLM (no repo access):** Reason strictly from the verified ground-truth dossier below and first-principles building thermodynamics / optimal control math. Do **not** fabricate unseen file paths, line numbers, or unmeasured simulation results. State explicitly whenever a decision depends on a Stage 4A measurement.
- **If you are a Repo-Aware CLI Agent (`Claude Code` / `Codex`) in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/` (`MODE: Read-Only Audit ONLY`):**
  1. **Read-Only Audit:** Do **not** edit `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md`, or `data/raw/`. Optionally write your audit report to `V4_ARCHITECTURE_IMP_REVIEW_<MODEL>.md` in the workspace root (or print cleanly in chat).
  2. **Zero Leakage & Zero Heavy Compute:** NEVER evaluate or inspect `conf-15` or `audit-18` trajectories for design tuning; NEVER launch SSH/SLURM jobs; run only lightweight read-only checks (`< 30 s`).
  3. **Verify Against Ground Truth:** Cross-check `data/raw/smart_buildings/smart_control/simulator/` (`simulator_flexible_floor_plan.py`, `air_handler.py`, `vav.py`, `boiler.py`, `air_source_heat_pump.py`, `building.py`, `randomized_arrival_departure_occupancy.py`), `data/raw/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py`, `src/sb_ctrl/policies/switched_mpc.py`, `src/sb_ctrl_v3/switched_mpc_v7.py`, and `reports/v2_diagnostics/reviewer_probe/v2_{bucket_audit,flow_probe}.json`, citing exact file paths and line numbers.
- **Be Brutally Honest:** Do not flatter our ideas. If an idea violates `sbsim` physics, cannot beat continuous operation, risks `> 5 K` blowup on `-42°C` unseen buildings, or won't move LB by `>= 2%`, kill it cleanly and tell us what WILL move LB by `10%–18%`!

---

## Mandatory Speed HPC Rules & Compliance Block (Always Enforce)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via `sbatch`, sync verified weights/configs back locally, package clean offline Kaggle notebooks, and verify runtime well within Kaggle's `<= 9 hours` wall-clock cap (target `< 2 hours` across `259,200` steps, `< 20 ms/step` worst-case including startup).

*(Compute assets available for V4: Speed HPC `ps` CPU arrays `<= 32` CPUs [free, ~7 min per full 30-day `sbsim` batch] + `<= 4` MIG GPUs + Google Colab Pro+ CLI `1,777.44 CU` remaining. Local macOS strictly restricted to code edits and `< 30 s` unit/parity checks.)*

---

## Verified Ground-Truth Dossier (`sbsim` Physics & V1–V3 Forensic Audit)

### 1. Exact Competition Contract & Reward Mathematics
- **Hidden Evaluation:** `6` unseen buildings × `5` unseen weather stations = `30` deterministic 30-day scenarios × `8,640` 5-minute steps (`259,200` total steps). Strictly offline Kaggle Notebook (`internet=False`, `<= 9 h`; our V3 took `720 s` on `atlanta_2` and `~6.1 h` end-to-end including queue at `2.5 ms/step` policy overhead).
- **Per-Step Reward (`SetpointEnergyCarbonRegretFunction`):**
  $$r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0, \qquad \text{Score} = -\frac{1}{|S|}\sum_{s\in S}\bar{r}_s \text{ (lower is better)}$$
  - **Comfort (`p_t <= 0`):** Zero identically whenever `total_occupancy == 0` (~`63.8%` of episode steps). When `total_occupancy > 0`, occupancy-weighted average over zones (`divides by total_occupancy`, so even 1 occupant carries 100% of `0.6`!): inside `[294, 297] K` shortfall `= 0`; for `dev <= 5 K`, `shortfall = dev / 5`; for `dev > 5 K`, unbounded quadratic `shortfall = 1 + ((dev - 5)/5)^2`.
  - **Energy (`c_t >= 0`) & Carbon (`e_t >= 0`):** Uncapped; denominators scale with AHU count $K$: `80,000*K` W electricity (`16/18/20 c/kWh` weekday TOU, `16 c` weekend; `87.8–104.7 kg/MWh` peaking `13–16h`) and `205,000*K` W natural gas (`$6.69–9.02/kft³` monthly; `0.181 kg/kWh`).
  - **Exact Marginal Exchange Rates (per 1 AHU, `K=1`, `V=10` equal-occ zones):**
    - Winter peak (`$9.02/kft³`, `18 c/kWh`, `98 kg/MWh`): `0.002174 / kW_e`, `0.001103 / kW_g`.
    - Summer peak (`$6.77/kft³`, `20 c/kWh`, `104 kg/MWh`): `0.002386 / kW_e`, `0.001020 / kW_g`.
    - `1 K` linear shortfall in **1 out of 10 zones** = `0.012` loss/step = **`10.5–11.8 kW` gas** or **`5.0–5.8 kW` electricity**!
    - `1 K` linear shortfall in **all 10 zones** = `0.120` loss/step = **`105–118 kW` gas** or **`50–58 kW` electricity**.
- **Interface & Hidden-Test Generalization Constraints:**
  - `Policy(building_meta_data, action_spec)` + causal `get_action(obs)`. Zero `smart_buildings` imports inside policy code.
  - Dynamic `(K, V)` dimensions, varied construction (`heavy_masonry`, `medium_concrete`, `light_steel_frame`, `curtain_wall`), `Boiler` OR `AirSourceHeatPump (ASHP)`, potentially altered schedules or omitted `floor_plan`/`zone_map`.
  - Raw `num_occupants` observed directly (building-wide total, not per-zone); `1-step` lag between action and observed zone temperatures.

### 2. Exact Simulator Physics (`data/raw/smart_buildings/smart_control/simulator/`)
1. **3-Timescale Thermal PDE (`building.py`, `config.gin`, `finite_difference_solver.py`):**
   - **Room Air:** `C_air = 1.2 * 1005 * 3.0 m = 3.62 kJ/(m²·K)` (`C_air / dt = 12.06 W/(m²·K)` -> ~12 min fast response).
   - **Interior Slab & Furnishings:** Second node on every room CV, `C_slab = 34–107 kJ/(m²·K)` (`rho = 11.5–35.7 kg/m³`), coupled to room air at `k/z = 5 W/(m²·K)` (~2–6 h lag).
   - **Exterior Facade + Interior Partitions:** **`~165 kJ/(m²·K)`** (exterior envelope `0.40–1.87 MJ/(m³·K)`, facade `U = 1.18–2.08 W/(m²·K)`, partition `~2.5 W/(m²·K)`).
   - **Internal Gains:** `2 W/m²` standby -> **`10 W/m²`** instantly at `comfort_mode` (`06:00`), plus `70 W/occupant` sensible heat in occupied zones. **Zero solar radiation model.** Stochastic room convection (`p = 0.1, radius = 2`).
2. **Air Handler & VAV Mechanics (`air_handler.py`, `vav.py`, `simulator_flexible_floor_plan.py`):**
   - **AHU ON (`discrete = 1`):** `P_stat in [200, 2000] Pa`, `r in [0, 0.70]` (mandatory `>= 30%` OA!), `d_v in [0.10, 1.0]`, `Q_v = d_v * Q_max_v * sqrt(P_stat/2000)` scaled by `min(1, Q_ahu_cap / sum Q_v)`.
   - **Flow-Weighted Return Mixing (`simulator_flexible_floor_plan.py:693-756`):** `T_ret,k = sum(T_v * Q_v) / sum(Q_v)` (NOT area-weighted!).
   - **Cooling Effective COP:** `P_AC / Q_cool,net = (1/3.5) * (1 + 0.30*(T_out - T_z)/(T_z - T_sa))` (`T_sa = min(T_mixed, T_sa_sp)`, `T_sa_sp in [285, 305] K`).
   - **Heating Reheat Cap:** `T_dis <= 308.15 K` (`35°C`). At `-42°C`, `T_mixed = 275.15 K` (`r=0.70`), so even at `35°C` max discharge, peak net thermal efficiency is only `42.9%` (`57.1%` burned heating `-42°C` OA); at `30°C` discharge it collapses to `~35%`.
   - **AHU OFF (`discrete = 0`):** `Q_v = 0`, `P_fan = 0`, `P_AC = 0`, `Q_rh = 0`, **0% OA loss**.
3. **Hot-Water System (`hot_water_system.py`, `boiler.py`, `air_source_heat_pump.py`, `pump.py`):**
   - **Boiler:** `1.5 m³` energy-balanced tank (`C_tank = 6.27 MJ/K`), max ramp `0.5 K/min` (`2.5 K/step`), standing loss `6.25 W/K * (T_tank - T_out)`. Burner fires to hold `T_hw_sp` even when `HWS=OFF` unless `T_hw_sp -> 310 K`!
   - **ASHP:** No tank (`T_hw = T_hw_sp` instantaneously), `max_capacity = 180 kW`, `COP = clip(3.2 + 0.05*(T_out_C - 7), 1.0, 5.0)`, billed as electricity.
4. **Occupancy (`randomized_arrival_departure_occupancy.py`):**
   - Weekday arrivals `[06:00, 12:00)`, departures `[13:00, 19:00)` (hard empty at `19:00`; `AWAY` weekends & US holidays; `p = 1/36` per 5-min step per occupant). Exact survival probability after `13:00`: $P(N_{t+k} > 0 \mid N_t) = 1 - (1 - (1 - 1/36)^k)^{N_t}$.

### 3. Forensic Evidence — Where Our V2/V3 Controller Actually Loses Its `0.01000`
Step-level bucket audit (`reports/v2_diagnostics/reviewer_probe/v2_bucket_audit.json` & `v2_flow_probe.json`, identical base architecture to V3 `d08_g100_L5s2_253`, which turned OFF all structural levers `L1_wake`/`L2`/`L3`/`L4`/`pulse_coast`):

| Scenario (Dev Bank) | MAE | `0.6*p` % | `0.2*(c+e)` % | `U_precond` % | `O_on_heat` % | `O_on_cool` % | `U_off` % | `C_empty_on` % | `O_off` steps | Cold Min-Dmp VAV% / OA% (`Mean T_dis`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `b8/atlanta_1` | `0.00428` | `2.3%` | **`97.7%`** | **`29.9%`** | `54.6%` | `1.5%` | **`6.6%`** | `4.4%` | **`0`** | `74.8%` / `46.5%` (`29.6°C`) |
| `b8/fairbanks_8` | `0.02098` | `1.6%` | **`98.4%`** | **`31.0%`** | `64.4%` | `0.0%` | `1.9%` | `2.1%` | **`0`** | `44.7%` / `45.2%` (`31.6°C`) |
| `b2/fairbanks_2` | `0.01061` | `6.3%` | **`93.7%`** | **`29.3%`** | `66.4%` | `0.0%` | `1.3%` | `2.6%` | **`0`** | `53.6%` / **`66.6%`** (`30.2°C`; `35.1%` min200 OA!) |
| `b5/denver_3` | `0.00367` | `8.8%` | **`91.2%`** | `13.1%` | `76.0%` | `6.5%` | `2.8%` | `0.2%` | **`0`** | `Cool MinDmp 67.2%` |
| `b2/phoenix_6` | `0.00736` | `4.1%` | **`95.9%`** | `13.0%` | `0.0%` | **`85.2%`** | `0.0%` | `1.7%` | **`0`** | `Cool OA 22.2% (Min200 10.3%)`, `MinDmp 16.7%` |
| `b5/singapore_4` | `0.00564` | `5.8%` | **`94.2%`** | `7.4%` | `0.0%` | **`89.8%`** | `0.0%` | `2.8%` | **`0`** | `Cool OA 12.7% (Min200 6.5%)`, `MinDmp 10.4%` |
| `proc/b8_fai_m18k` | `0.04690` | `2.4%` | **`97.6%`** | **`30.1%`** | `59.9%` | `0.0%` | `0.7%` | `1.5%` | **`0`** | Extreme `-57°C` polar stress |

**Key V2/V3 Failure History (Do Not Repeat):**
- V2 `enable_pulse_coast=True` (`250–350 Pa`, hardcoded `depth = 0.35–0.55` of `3 K` deadband, crude 7-step heuristic) regressed `+11%..+24%`.
- V3 `L1_wake` (ad-hoc Pontryagin wake using 1-hour single-mass `ObserverV2` `beta=0.08`) regressed `+5.9%..+7.2%` with `+3.8 K` morning tails because it under-predicted slow exterior-wall thermal pull-back.
- V3 `L2_eod_coast` / `L3_200pa_duty_cycle` had implementation bugs (`p_max` coasting, ASHP diversity drop, `310 K` drain) and were turned off; symmetric `margin_floor = 0.08 K` hurt heating (`Denver +0.55 pp`).
- V3 Stage 3A surrogate oracle (`oracle_v3_surrogate.py`) had 4 energy-model bugs (`+21%` baseline bias, `+187%..+341%` invalid counterfactuals), so **we still do NOT have a verified bug-free multi-step lower-bound oracle**.
- **Public Round 1 SB26 OpenReview Signals (Nov–Dec 2026):** Top community themes include *EDITH: "Float, Land, Learn"* (physics-normalized ARX + online RLS + predictive functional deadband landing, LB `0.00947`), *"Starting Late and Seeing Empty Rooms"* (Zimmermann), *"Walls Remember, Air Forgets"* (Tyagi — multi-timescale online wall/air ID), *"What the Reward Actually Rewards"* (Huq — line-level metric audit & soft-$\ell_1$ MPC), and *FlowHVAC* (graph flow policies).

---

## Proposed V4 Clean-Sheet Architectural Pillars (Stress-Test Every One!)

We are considering a clean-sheet architecture in **`src/sb_ctrl_v4/`** built around **6 candidate pillars**, preceded by a mandatory **Stage 4A Bug-Free Oracle & V3 Loss Audit**:

- **Stage 4A (Mandatory Pre-Code Gate — Truth-Seeking Diagnostics & Verified Oracle):**
  1. Run exact step-level V3 (`d08_g100_L5s2_253`) bucket + hourly + zone-level loss audit on `tune_fast` (`6` dev scenarios, NEVER touching `conf-15`/`audit-18`).
  2. Build and **replay-verify inside real `sbsim`** a bug-free multi-step mixed-integer oracle (checking exact 1:1 energy parity `< 1%` on V3 replay first!) quantifying exact headroom of: (a) occupied AHU duty-cycling (`O_off > 0`), (b) late-start / optimal morning OCP (`U_precond`), (c) full `3 K` deadband thermal-mass pre-cooling/arbitrage, (d) soft-$\ell_1$ lone-zone shedding & zero inward margin, and (e) end-of-day coasting + boiler tank thermal drain.
- **Pillar A1 — True 3-Timescale Physics-Normalized Online System ID (`Air + Slab + Envelope/Partition`):**
  Replace `ObserverV2`'s 1-hour lumped mass (`beta=0.08`) with explicit `C_air` (`3.62 kJ/m²K`), `C_slab` (`5 W/m²K` coupling), and `C_wall/env` (`165 kJ/m²K` slow wall node) initialized from `floor_plan`/`zone_map` (`A_z`, `L_ext`, `L_int`) and refined online via regularized RLS/EKF, plus **exact flow-weighted `T_ret`**, exact `2 -> 10 W/m²` internal gain step, and causal 24h diurnal `T_out` forecaster.
- **Pillar A2 — Occupied AHU Switched Economic MPC / Phase-Locked PWM (`O_off > 0`):**
  Short-horizon (`H = 6–12` steps) per-AHU switched optimization at `P_stat = 200 Pa`, `T_dis = 308.15 K` (heating) or `T_sa = 285 K` (cooling), explicitly **phase-locking heterogeneous sibling zones** (charging each zone proportionally to its drift rate so all zones coast together while AHU is `OFF`), attacking the `19%–35%` min-damper OA tax and `30°C -> 35°C` discharge inefficiency.
- **Pillar A3 — Full-Day Multi-Step Economic OCP (`00:00 -> 19:00`) for "Start Late" Morning Sprint, End-of-Day Survival Coasting & Boiler Tank Drain:**
  Replace heuristic `U_precond` ramps with an online receding-horizon LP/QP over `(T_air, T_slab, T_wall, T_tank)` from current step to `19:00` incorporating `2 -> 10 W/m²` gain step, stochastic arrival/departure survival $P(N_{t+k}>0 \mid N_t)$, hard `<= 3.5 K` safety barrier against the `5 K` quadratic cliff, and afternoon `T_tank -> 310 K` thermal drain.
- **Pillar A4 — Exact Soft-$\ell_1$ Per-Zone Joint Co-Optimization (Zero Artificial Margins & `1.0×` True Weights):**
  Replace deadbeat zone tracking + `0.65/0.72` weights + `0.12–0.22 K` margins with exact soft-$\ell_1$ optimization of `(P_stat, T_sa, r, d_1..V, v_rh,1..V)` under `1.0×` true weights, allowing outlier `P_stat` capping and selective lone-zone micro-shedding when energy cost strictly exceeds `0.012 / K`.
- **Pillar A5 — Full-Deadband (`3.0 K`) Morning Economizer Pre-Cooling & Thermal Battery Arbitrage:**
  Remove V2/V3's `0.12 K` ADMM clamp; use the outer 12–18 h Economic OCP with explicit $\eta_{\text{storage}}$ accounting to pre-cool the slab down to `294.1 K` during cool morning economizer hours (`Phoenix`, `Denver`, `Atlanta`) and float upward to `297.0 K` across afternoon peaks.
- **Pillar A6 — Optional Orthogonal Learned / Differentiable-MPC Slot B (Speed GPU / Colab `1,777 CU`):**
  Evaluate whether a learned zero-shot residual (Hierarchical GNN / DeepSets / Differentiable MPC cost-shaper trained on procedural buildings + climates) is worth pursuing for Slot B vs dedicating 100% of our 29 days to making pure Physics-Exact Hybrid OCP hit `< 0.0088`.

**[OWNER BACKGROUND & TRANSFERABLE DOMAIN ASSETS — Scanned from Owner's `OpenUBEM` & `GSSCanada` Repos]:**
- **Building Physics & Multi-Timescale Thermal Mass (`OpenUBEM/gpusim/ctf.py`, `zone_air.py`):** Author of an EnergyPlus-parity GPU/Rust building simulator featuring exact diagonal modal state-space Conduction Transfer Functions (`ModalConductionModel`: exact exponential decay modes $\exp(-\lambda_k \Delta t)$ + fast-mode lag folding) and 3rd-order BDF zone air-heat balance. **Implication for Q1 / Pillar A1:** Strongly favors physically identifiable multi-timescale modal/RC state-space observers (`Air + Slab + Wall` with exact ZOH exponential decay and bounded online RLS/EKF/MHE adaptation) over unconstrained black-box ARX, validated with strict fail-closed ASHRAE Guideline 14 `NMBE / CV(RMSE)` parity gates (`openubem/analysis/glue_calibration.py`).
- **HVAC, Plant Inertia & Dynamic Carbon (`openubem/scenarios/ashp_retrofit.py`, `results/dynamic_carbon.py`):** Deep BEM fluency in VAV systems, hydronic loops, staged heat pumps with outdoor-temp reset & buffer tanks, and dynamic hourly carbon/peak pricing. **Implication for Q2 / Pillars A2–A5:** Directly supports demand-driven boiler/tank suppression during `U_off`/`O_off` (eliminating `atlanta_1`'s `6.6%` `U_off` tank waste), outdoor-temp-aware economizer/chiller arbitrage across the full `3 K` deadband, and burst-coast PWM to stop `d=0.10` / `200 Pa` freezing-OA waste.
- **Stochastic Occupancy, Surrogates, Anti-Reward-Hacking & Global SA/UQ (`GSSCanada` `1J`–`10J`, `openubem/analysis/`):** Author of 10 active BEM/occupancy/ML journal papers (including *JBPS* accepted, *Energy & Buildings* / *Applied Intelligence* under review, and *TMLR* Paper `10J` on surrogate-in-the-loop RLVR reward hacking against EnergyPlus), PyTorch causal TCN/1D-ResNet/Transformer EnergyPlus surrogates (`5J`), Rust/CUDA accelerators (`occ_rs`, `gpusim`), and Morris / Owen-QMC Sobol / ARD-GP UQ (`openubem/analysis/{morris,surrogate_uq}.py`). **Implication for Q3 / Scope & Paper Track:**
  1. Enforce strict **fail-closed real-`sbsim` verification** (never optimize against an uncalibrated surrogate, echoing Paper `10J` anti-reward-hacking discipline).
  2. Replace ad-hoc grid searches with **Morris screening / QMC-GP optimization** on Speed HPC (`sbatch --array` `%32` throttle).
  3. **Primary Slot A (`75–85%` of 29 days):** Pure Physics-Exact Multi-Timescale Hybrid Economic OCP targeting `< 0.0089` LB + clean scientific ablations suitable for the **\$15,000 NeurIPS 2026 OpenReview Paper Track**.
  4. **Secondary Slot B (strictly gated after Slot A clears `< 0.0091` on `dev-30`):** Lightweight PyTorch causal TCN / DeepSets or Differentiable-MPC residual trained on Google Colab GPU (`1,777 CU`) via procedural `sbsim` scenarios, or skip Slot B if pure OCP captures the full gain.

---

## Required Structured Audit Deliverables from You

Please answer every section rigorously, quantitatively, and concisely:

1. **Verdict (`BUILD_HYBRID_OCP` / `BUILD_OCP_PLUS_LEARNED_SLOTB` / `REVISE_PILLARS_FIRST` / `LOCK_V3_AND_STOP`):** Can a clean-sheet V4 realistically cut `-8%` to `-16%` (`0.01000 -> 0.0084–0.0092`) in 29 days without overfitting? Give a realistic point estimate & `p10–p90` Public LB range.
2. **Physics & Headroom Budget Audit (Where Does the `-18.6%` to `#1 = 0.00814` ACTUALLY Live?):**
   - Provide your own first-principles **basis-point / `%` budget** across `A1`–`A6` (and call out ANY major lever in `sbsim` we STILL haven't noticed!).
   - Explicitly test our math on **occupied AHU duty-cycling (`A2`)** vs **slab/wall conduction rebound**: is `O_off > 0` genuinely worth `-5%` to `-12%`, or will wall/slab rebound eat most of it?
   - Explicitly test **"starting late" (`A3`)**: how much of the `24%–31%` `U_precond` bucket is genuinely avoidable vs physically unavoidable energy required to re-warm cold walls/air?
3. **Pillar-by-Pillar `KEEP` / `MODIFY` / `KILL` Table (`A1`–`A6`):** For each pillar, identify the #1 hidden bug or zero-shot failure mode (e.g., `-42°C` Arctic heavy-wall `>5K` blowup, `1-step` lag limit cycles, ASHP `180 kW` saturation, multi-AHU synchronized boiler ramp bottleneck, `> 5 ms/step` runtime blowup) and exact mathematical fix.
4. **Stage 4A Oracle Specification:** Specify the exact minimal, bug-proof Stage 4A diagnostic & oracle experiment (`<= 1 day` wall-clock on Speed `ps` or Colab) that will **falsify** weak pillars and prove exact ceiling per lever BEFORE we write `src/sb_ctrl_v4/`.
5. **Recommended 29-Day Gated Execution Plan & 2-Slot Portfolio (`Slot A` + `Slot B`):** Map concrete milestones (`Stage 4A -> Stage 4E`) respecting strict `conf-15`/`audit-18` holdout hygiene, Speed `<= 32` CPU / `<= 4` GPU caps, and Kaggle's `<= 9 h` inference cap.
````
