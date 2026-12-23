# Deep Research Prompts — Smart Buildings Competition (Round 3 / V4 Clean-Sheet Architecture)

**Created:** 2026-12-17  
**Competition:** NeurIPS 2026 Smart Buildings Competition (`neurips-2026-smart-buildings`, deadline **Jan 15, 2027 23:59 UTC**, 29 days left; `$25,000` LB + `$15,000` OpenReview Paper Track)  
**Current Standing:** V3 Slot A (`v7_graph_switched_mpc`, Ref `59971136`) = **`0.01000`** (`Rank #757 / 1,156`), improving incrementally over Locked V2 (`59272988`, `0.01013`) and V1 (`59216721`, `0.01032`).  
**Leaderboard Gap (`2026-12-16`):** Top 50% `0.00973` (`-2.7%`), Top 25% `0.00927` (`-7.3%`), **Top 10% `0.00897` (`-10.3%`)**, **Top 5% `0.00877` (`-12.3%`)**, **Top 1% `0.00854` (`-14.6%`)**, **`#1 = 0.00814` (`-18.6%`)**.

---

## Diagnostic Reality Check — Why V1–V3 Plateaued at `0.01000`

Code and step-level energy audits of our V2/V3 architecture reveal **why incremental tweaks stopped at ~1.3%–1.8% per cycle** and where a **`10%–19%`** clean-sheet breakthrough must come from:

1. **V3 (`0.01000`) Shipped ZERO Structural Control Levers:** Every major architectural flag in `switched_mpc_v7.py` (`enable_pulse_coast`, `enable_l1_pontryagin_wake`, `enable_l2_eod_coast`, `enable_l3_200pa_duty_cycle`, `enable_l4_outlier_p_and_admm`) was turned **OFF** in the promoted config (`d08_g100_L5s2_253`); V3 only added morning internal-gain feedforward, 1-step warm arrival lock, and a holiday latch.
2. **Severe Pareto Imbalance (`91%–99%` Energy+Carbon vs `1%–9%` Comfort):** Across `8` full 30-day audited scenarios (`v2_bucket_audit.json`), comfort regret (`0.6*p_t`) is only **`1.3%–8.8%`** of total MAE (`1.6%` in `fairbanks_8`, `2.3%` in `atlanta_1`, `4.1%` in `phoenix_6`, `5.8%` in `singapore_4`), while energy+carbon (`0.2*c_t + 0.2*e_t`) is **`91.2%–98.7%`**.
3. **Zero Occupied AHU Coasting (`O_off = 0` on 8/8 episodes):** Every AHU stays ON for 100% of occupied steps, continuously paying the hard `P_stat >= 200 Pa`, `d >= 0.10`, `>= 30%` outdoor air (OA) tax. In cold climates (`v2_flow_probe.json`), **`44.7%–74.8%` of VAVs sit clamped at `d = 0.10`**, **`46%–66%` of occupied heating gas heats freezing OA**, **`19%–35%` of ALL heating gas is purely min-damper `200 Pa` OA waste**, and mean discharge temperature is only **`29.6–31.6°C`** instead of **`35.0°C`** (`308.15 K`), sacrificing ~15%–21% thermal delivery efficiency.
4. **Massive Unoccupied Pre-Conditioning Burn (`U_precond` = `24.0%–31.0%` of ENTIRE MAE):** Even mild `atlanta_1` burns **`29.9%`** of its total episode MAE before `06:00` (plus `6.6%` in `U_off` tank precharge/standing loss); `fairbanks_8` burns **`31.0%`** and `fairbanks_2` burns **`29.3%`**. Slow 1–3 hour partial-load preheat ramps dump heat into massive walls/slab (**`165 kJ/m²K` facade/partitions + `43–107 kJ/m²K` interior slab**, vs only **`3.62 kJ/m²K` room air** — 45× smaller!) at the coldest hour of the day before `06:00`'s `5×` free internal gain jump (`2 -> 10 W/m²`).
5. **1-Step Myopic Deadbeat Tracking & Artificial Energy Down-Weighting:** Our solver forces deadbeat zone tracking (`d_heat`/`d_cool` to `zlo_t`/`zhi_t` with `0.12–0.22 K` inward margin) under artificially shrunken energy weights (`elec_weight_scale=0.72`, `gas_weight_scale=0.65`), clamps ADMM multi-step shifting to **`<= 0.1225 K`** (wasting 96% of the `3.0 K` free deadband battery!), uses area-weighted instead of simulator-exact **flow-weighted** return air (`T_ret`), and never performs true soft-$\ell_1$ per-zone economic optimization.
6. **Cold-Climate Dominance:** In `conf-15` + `audit-18`, top-7 highest-MAE scenarios are cold/extreme (`fairbanks_1 = 0.04403`, `denver_1 = 0.02129`, `phoenix_5 = 0.01446`, `minneapolis_1 = 0.01294`), and V3 slightly *regressed* on `fairbanks_1` (`+0.20%`) and `denver_1` (`+0.52%`).

---

## How to Use These Prompts

1. Run **Prompts 1–5** in Gemini Deep Research, Claude Deep Research, or OpenAI Deep Research (each prompt is 100% self-contained and ready to copy-paste as-is).
2. Save each Deep Research output into `reports/deep_research_v4/` (e.g., `prompt_1_sb26_round1_scan.md` ... `prompt_5_hybrid_ml_oracle.md`).
3. Pair the Deep Research findings with our **Stage 4A Physics-Exact Multi-Step Oracle & V3 Loss Decomposition** and run `Prompt/v4_architecture_imp_evaluator.md` across multiple frontier LLMs before writing any V4 controller code in a new isolated package (`src/sb_ctrl_v4/`).

---

## Prompt 1 — Exhaustive Scan of NeurIPS 2026 Smart Buildings (SB26) Round 1 OpenReview Papers & Top-Leaderboard Mechanisms

> Copy everything inside the block below:

```text
You are conducting a deep, forensic technical literature review focused specifically on the **NeurIPS 2026 Smart Buildings Challenge (SB26)** (Kaggle `neurips-2026-smart-buildings` + OpenReview venue `NeurIPS 2026 Workshop SB26 Challenge`) and closely related zero-shot commercial HVAC control benchmarks (`google/sbsim`, CityLearn, BOPTEST, ASHRAE Guideline 36).

### Current Competition Context (December 2026)
- Metric: Mean Absolute Error vs 0.0 of per-scenario mean 5-minute step rewards across 30 unseen (building, weather) 30-day episodes (8,640 steps each):
  r_t = 0.6 * p_t - 0.2 * c_t - 0.2 * e_t <= 0 (score = -mean(r_t), lower is better).
  - p_t <= 0: occupancy-weighted comfort regret. IDENTICALLY 0.0 whenever total_occupancy == 0 (~64% of steps: nights, weekends, US holidays, post-departure). Inside [294, 297] K regret is 0; linear dev/5 up to 5 K; unbounded quadratic 1 + ((dev - 5)/5)^2 beyond 5 K.
  - c_t, e_t >= 0: electricity + gas cost and carbon normalized by 80,000*K W (elec) and 205,000*K W (gas) per K AHUs (uncapped).
- Hardware physics in `sbsim`:
  - Each AHU has discrete ON/OFF. When ON: P_stat >= 200 Pa (range 0..2000 Pa), VAV dampers d >= 0.10, recirculation r <= 0.70 (mandatory >= 30% outdoor air!), cooling COP = 3.5 with T_sa = min(T_mixed, T_sa_sp), fan power = Q * (1 + (1-r)) * P_stat / 0.9, flow-weighted return air T_ret = sum(T_v * Q_v) / sum(Q_v).
  - When AHU is OFF (discrete = 0): airflow = 0, fan = 0, chiller = 0, 0% OA infiltration via HVAC.
  - HWS: discrete ON/OFF, 1.5 m^3 energy-balanced boiler tank (0.5 K/min ramp, standing ambient loss even when HWS=OFF unless T_hw_sp drops to 310 K) OR unseen ASHP (linear COP degradation with T_out), VAV discharge air cap 308.15 K (35°C).
  - Building PDE: backward-Euler 2D finite-difference grid with 3 distinct thermal capacitances: fast room air (3.62 kJ/m²K, ~12 min), interior slab/furnishings node (34–107 kJ/m²K coupled at 5 W/m²K, ~2–6 h), and exterior facade + interior partitions (~165 kJ/m²K, ~6–24 h). Internal gains jump 5x at comfort-mode start (2 -> 10 W/m²) plus 70 W/occupant sensible heat. No solar radiation model.
- Leaderboard Standing (Dec 16, 2026; 1,156 teams):
  - Our current physics-based 1-step switched MPC (V3) scores **0.01000** (#757/1,156), with 91%–99% of loss from energy+carbon (0% occupied AHU coasting, 24%–31% of cold/mild MAE burned in unoccupied pre-conditioning before 06:00).
  - Top 10% = **0.00897** (-10.3%), Top 5% = **0.00877** (-12.3%), Top 1% = **0.00854** (-14.6%), **#1 = 0.00814** (-18.6%).

### Deep Research Tasks
1. **Forensic Review of SB26 Round 1 OpenReview Submissions (Nov–Dec 2026):**
   Retrieve, inspect, and dissect every available Round 1 SB26 workshop paper and organizer summary on OpenReview and arXiv, including (but not limited to):
   - *"Round One of the NeurIPS 2026 Smart Buildings Challenge: What Participants Found"* (Challenge Organizers, Nov 2026)
   - *"Float, Land, Learn: Transferable HVAC Control for Unseen Buildings"* (EDITH — Rajkumar et al.)
   - *"Starting Late and Seeing Empty Rooms: A Twin-Driven Supervisory Layer for Building Control"* (Rafael Zimmermann)
   - *"Walls Remember, Air Forgets: A Model Based HVAC Controller That Learns Each Building Online"* (Prerna Tyagi)
   - *"What the Reward Actually Rewards: A Line-Level Audit of the Smart Buildings Challenge Metric, Two Failed Levers, and a Validated MPC Path"* (Masum Huq)
   - *"A First-Principles HVAC Controller with Online Zone Identification for the Smart Buildings Challenge"* (Zarate, Serra, Vidal)
   - *"A Lag-Compensated Rule Controller and a Train-Like / Hidden-Like Validation Protocol"* (Nguyen Chi Cuong)
   - *"FlowHVAC: Adaptive HVAC Control with Graph-Structured Flow Policies"* (Yi et al.)
   - *"Scenario Variance and Ranking Reliability"* and any other SB26 / `arXiv:2610.18511` / `arXiv:2606.01665` papers.
2. **Exact Mechanism Attribution for Sub-0.0090 Scores:**
   For every method reporting scores in the `0.0080–0.0095` range (or reporting large percentage drops below `0.0100`), extract:
   - Exact control architecture (system ID model order, prediction horizon, continuous vs mixed-integer solver, neural vs physics).
   - How they handle **occupied AHU ON/OFF duty-cycling / coasting** against the `30%` OA & `200 Pa` floors.
   - How they handle **morning pre-conditioning ("starting late" vs soaking walls)** and **end-of-day coast-down**.
   - How they handle **soft-L1 comfort vs energy tradeoff** (do top solutions allow deliberate small excursions, lone-zone shedding, or zero inward deadband margin?).
   - How they infer **occupancy / empty rooms / holidays** and **multi-timescale wall/slab states**.
   - Exact per-step inference runtime (ms/step) and zero-shot failure modes (extreme cold `-42°C`, ASHP plants, missing floor plans).
3. **Synthesis Table:** Produce a quantitative comparison matrix mapping each mechanism to estimated score reduction (basis points / % below `0.01000`), climate applicability (Arctic heating / mild shoulder / hot-dry desert / hot-humid tropical), implementation risk, and zero-shot safety.
```

---

## Prompt 2 — Breaking the `O_off = 0` Barrier: Exact Mixed-Integer / PWM / Switched Economic MPC Under Hard `30%` OA & `200 Pa` Floors

> Copy everything inside the block below:

```text
We are designing a clean-sheet Version 4 HVAC controller for the NeurIPS 2026 Smart Buildings Competition (`sbsim`). Our current V3 controller scores `0.01000` (vs `#1 = 0.00814`, `-18.6%`). Step-level audits prove that:
- `91.2%–98.7%` of total loss is Energy + Carbon (`0.2*c_t + 0.2*e_t`); comfort regret (`0.6*p_t`) is only `1.3%–8.8%`.
- Occupied AHU OFF steps (`O_off`) = **0 out of ~3,100 occupied steps** across all 8 audited episodes!
- In cold climates (`fairbanks_2`, `fairbanks_8`, `atlanta_1`), **`44.7%–74.8%` of VAVs sit pinned at `d = 0.10` minimum damper** while their AHU runs continuously. **`46%–66%` of all occupied heating gas is burned purely to temper mandatory `30%` freezing outdoor air**, **`19%–35%` of ALL heating gas is solely `d = 0.10, 200 Pa` min-flow OA waste**, and mean VAV discharge temperature is only **`29.6–31.6°C`** instead of the `35.0°C` (`308.15 K`) maximum!
- In cooling climates (`phoenix_6`, `singapore_4`, `denver_3`, `atlanta_1`), `Cool MinDmp%` is `10.4%–16.7%` in peak desert/tropical and `49.5%–67.2%` in mild/shoulder climates.

### Exact Simulator Switching Physics (5-Minute Steps, `dt = 300 s`)
- **AHU ON (`discrete[k] = 1`):**
  - Static pressure `P_stat in [200, 2000] Pa`, recirculation `r in [0, 0.70]` (so outdoor air fraction `1 - r >= 0.30`), supply air `T_sa = min(T_mixed, T_sa_sp)` with `T_sa_sp in [285, 305] K`.
  - Return air is **flow-weighted**: `T_ret = sum(T_v * Q_v) / sum(Q_v)`.
  - Each VAV `v` on AHU `k` has `d_v in [0.10, 1.0]`, airflow `Q_v = d_v * Q_max_v * sqrt(P_stat / 2000)` scaled by `min(1, Q_ahu_cap / sum Q_v)`.
  - Fan power: `P_fan = Q_tot * (1 + (1 - r)) * P_stat / 0.9`.
  - Chiller electric power: `P_AC = (rho * cp / 3.5) * Q_tot * max(0, T_mixed - T_sa)`.
  - Reheat power per VAV: `Q_rh,v = eff_v * rho * cp * Q_v * (T_hw - T_sa)` capped at `T_dis <= 308.15 K` (`35°C`).
- **AHU OFF (`discrete[k] = 0`):** `Q_v = 0`, `P_fan = 0`, `P_AC = 0`, `Q_rh,v = 0`, **0% OA ventilation loss**.
- **Building Thermal Capacitance:** Room air is tiny (`C_air = 3.62 kJ/m²K`, ~12 min coupling to slab), interior slab is `34–107 kJ/m²K` (coupled at `5 W/m²K`, ~2–6 h), exterior facade + interior partitions are `~165 kJ/m²K` (~6–24 h).
- **What Failed Previously (Do NOT Repeat):**
  - Naive deep pulsing at `P_stat = 250–350 Pa` with hardcoded `depth = 0.35–0.55` of the `3 K` deadband regressed `+11%..+24%` (over-heated/over-cooled air leaked straight into cold walls/slab or paid higher `P_stat` fan/OA penalties, and a heuristic 7-step rollout mis-estimated future cycling).
  - Running 1-step greedy evaluation (`H = 1`) with `margin_v = 0.12–0.22 K` and `gas_weight_scale = 0.65` prevented `AHU = OFF` from EVER beating `AHU = ON`.

### Deep Research Tasks
1. **Exact Thermodynamic Condition for Profitable Duty-Cycling Under 3-Node (`Air + Slab + Wall`) Dynamics:**
   Derive the exact energy balance comparing **continuous min-turndown** vs **intermittent `(m_on, m_off)` pulse-coast cycling** at `P_stat = 200 Pa`, `T_dis = 308.15 K` (heating) or `T_sa = 285.0 K` (cooling), explicitly accounting for:
   - Parasitic `d = 0.10` min-damper OA saved on idle zones AND active zones.
   - Discharge-temperature efficiency gain (`30°C -> 35°C` cuts gas per useful W by `~20%` in sub-zero cold).
   - **Conduction/slab rebound penalty** (how much extra heat leaks into `C_slab` / `C_wall` / `UA_ext` during an ON pulse of amplitude `Delta T_air` vs staying flat at `294.0 K`!). Does a **small-amplitude, high-frequency pulse** (e.g., `1 step ON, 1–3 steps OFF`, `Delta T_air = 0.3–1.0 K` inside `[294, 297] K`) strictly beat both continuous operation AND deep `1.5 K` pulses? Prove it quantitatively!
   - **Cooling Effective-COP Law:** In Phoenix (`40°C`) and Singapore (`31°C`), when does pulsing `T_sa = 285 K, P = 200 Pa` ON/OFF beat continuous partial-load cooling, and when does high load saturate to continuous ON?
2. **Real-Time (`< 5 ms/step`, Pure NumPy) Mixed-Integer / Switched Control Algorithms:**
   Compare exact algorithmic formulations for multi-zone hybrid (discrete AHU ON/OFF + continuous `(P_stat, T_sa, r, d_v, v_rh)`) control:
   - **Per-AHU Short-Horizon Dynamic Programming / Rollout Tree Search** over binary ON/OFF sequences (`2^H` or structured duty patterns `(1,0)`, `(1,1,0)`, `(1,0,0)`, `(1,0,0,0)` + continuous optimal inner step) coupled to a slow outer 12–18 h continuous Economic MPC value function $V(T_{\text{air}}, T_{\text{slab}}, T_{\text{wall}})$.
   - **Periodic/Average-Cost Economic MPC + Sigma-Delta ($\Sigma\Delta$) / PWM Modulator** (solve continuous optimal average thermal power $u^*$ over horizon $H$, then execute via optimal duty-cycle scheduler with exact multi-zone synchronization).
   - **Event-Triggered / Hysteretic Bang-Coast-Bang with Dynamic Switching Surfaces** (derived via HJB / Pontryagin for piecewise-linear comfort + fixed-cost switching).
   - **Alternating Direction / Penalized Homotopy MIQP / L0-Relaxed MPC.**
3. **Zone-Heterogeneity & Synchronization Problem:**
   When an AHU serves 10 heterogeneous zones (e.g., 2 cold corner zones, 4 moderate perimeter zones, 4 warm core zones), naive duty-cycling can de-synchronize zones so that EVERY step at least 1 zone is at `294.0 K`, trapping the AHU ON forever! How do optimal switched multi-zone controllers **phase-lock / synchronize** zone temperatures during each ON pulse (charging each zone proportionally to its drift rate `tau_drift,v` so all zones reach the lower boundary simultaneously after `m_off` steps) — AND combine this with **selective lone-zone micro-shedding**?
4. **Deliverable:** Concrete equations, pseudocode for `< 5 ms/step` pure-NumPy implementation, exact failure modes (e.g., `1-step` sensor lag oscillation, boiler ramp saturation during synchronized ON spikes across multiple AHUs, ASHP `180 kW` capacity clipping), and expected `%` savings by climate regime.
```

---

## Prompt 3 — Optimal Multi-Timescale (`Air + Slab + Wall`) Morning "Start Late" OCP, End-of-Day Coast-Down & Boiler Tank Conservation

> Copy everything inside the block below:

```text
In our NeurIPS 2026 Smart Buildings Competition (`sbsim`) V3 controller (`0.01000` vs `#1 = 0.00814`), **unoccupied pre-conditioning (`U_precond`) alone accounts for `24.0%–31.0%` of the ENTIRE 30-day MAE** in cold and mild climates (`31.0%` in `fairbanks_8`, `29.3%` in `fairbanks_2`, `29.9%` in `atlanta_1`, `13.0%` in `phoenix_6`, `13.1%` in `denver_3`), plus another **`1.3%–6.6%`** in `U_off` (boiler tank precharge & standing loss) and **`1.5%–4.4%`** in `C_empty_on` (occupied schedule active while 0 occupants are present).

### Exact Multi-Timescale Physics & Occupancy Mechanics
- **3 Thermal Capacitances per Zone (from `config.gin`):**
  1. Room Air: `C_air = 3.62 kJ/m²K` (`C_air / dt = 12.06 W/m²K` for `dt = 300 s`) — responds in `~12 min` (`2–3` steps).
  2. Interior Slab/Furnishings: `C_slab = 34–107 kJ/m²K`, coupled to room air at `5 W/m²K` (`tau_slab ~ 2–6 h`).
  3. Exterior Facade + Interior Partitions: `C_env+part ~ 165 kJ/m²K`, `U_facade = 1.18–2.08 W/m²K` (`tau_wall ~ 6–24 h`, up to `1.87 MJ/m³K` in heavy buildings like `building_train_1`).
- **Internal Heat Gain Step-Change:** `2 W/m²` during unoccupied/eco hours, jumping **5×** to **`10 W/m²`** instantly at `06:00` (`comfort_mode_now == 1`), plus `70 W/occupant` sensible heat.
- **Stochastic Occupancy (`RandomizedArrivalDepartureOccupancy`):**
  - Arrivals `[06:00, 12:00)`, departures `[13:00, 19:00)` (forced empty at `19:00`; `AWAY` all day on weekends & US holidays).
  - Bernoulli transition rate `p = 1/36 = 0.02778` per 5-min step per occupant.
  - Observation exposes exact building-wide raw occupant count `N_t = num_occupants`.
  - Reward comfort regret `p_t` divides by `total_occupancy`: `p_t == 0` identically whenever `N_t == 0`; when `N_t > 0`, linear `0.6 * dev / 5` for `dev <= 5 K`, unbounded quadratic `0.6 * (1 + ((dev-5)/5)^2)` for `dev > 5 K`.
- **Boiler Tank (`1.5 m³`, `C_tank = 6.27 MJ/K`):**
  - Energy-balanced: `C_tank dT/dt = Q_burner - Q_coils - Q_loss`, `Q_loss = 6.25 W/K * (T_tank - T_out)`, max heating ramp `0.5 K/min = 2.5 K/step`.
  - **Quirk:** Setting `HWS = OFF` does NOT stop `Q_burner` from covering `Q_loss` unless `T_hw_sp` is lowered to `310 K`! Furthermore, charging the tank to `344 K` (`+34 K = 213 MJ`) early in the morning and leaving it hot at `19:00` throws away `~150–213 MJ` of burned gas every evening!
- **Why Naive Morning Tweaks Failed in V3:**
  - Our V3 `L1_wake` Pontryagin heuristic regressed `+5.9%..+7.2%` and caused `+3.8 K` cold-morning spikes because it mis-estimated cold wall/slab pull-back after overnight soak (using a 1-hour single-mass observer `beta = 0.08` instead of true Air + Slab + Wall states!) and hit discharge saturation (`308.15 K`) in `-42°C` Fairbanks.

### Deep Research Tasks
1. **Optimal Control Theory (Pontryagin / Multi-Step LP-QP) for Morning Wake-Up ("Starting Late"):**
   - Formulate the exact **multi-step optimal pre-conditioning problem** for a 3-node (`T_air`, `T_slab`, `T_wall`) building from midnight to `19:00`, explicitly accounting for:
     - Zero comfort penalty before `06:00` vs linear (`0.6/5`) + quadratic (`> 5 K`) penalty after `06:00`.
     - Maximum discharge-air heating capacity saturation (`308.15 K`) and `30%` OA thermal efficiency penalty $\eta(T_{\text{out}}, T_{\text{air}})$.
     - The `2 -> 10 W/m²` internal gain step at `06:00` and exact arrival probability $P(N_t > 0)$ at `06:00, 06:05, ...`.
   - Quantify the **exact trade-off between pre-heating early (soaking walls/slab) vs starting late (accepting `0.5–2.5 K` brief linear morning regret at `06:00–06:30` while sprinting the fast `3.6 kJ/m²K` air node up at `308.15 K`)**! Under what building/weather conditions is a brief controlled morning arrival deficit strictly optimal, and how do we guarantee **strictly `0.00% > 5 K` safety** in `-42°C` Arctic heavy buildings (`building_train_1/fairbanks_1`)?
2. **Online Multi-Timescale Identification (`3R3C` / `2-Pole ARX` / Dual-Timescale KF):**
   - How can a zero-shot controller accurately identify BOTH the fast air/slab dynamics (~15–90 min) AND the slow exterior-wall/envelope thermal soak (~6–24 h) online within the first 1–3 days of a 30-day episode (using `floor_plan.npy` / `zone_map.npy` geometric priors for `A_z`, `L_ext`, `L_int`), so morning recovery forecasts don't under-predict cold-wall pull-back?
   - Review literature on **physics-normalized ARX + RLS** (e.g., EDITH / ASHRAE grey-box 3R2C/4R3C online ID) vs **Extended/Unscented Kalman Filtering** vs **Multi-Hypothesis Thermal-Mass Banks** in `< 0.3 ms/step` pure NumPy.
3. **Stochastic Occupancy-Aware End-of-Day Coast-Down & Holiday Inference:**
   - Given exact closed-form departure survival probability $P(N_{t+k} > 0 \mid N_t) = 1 - (1 - (1 - p_{\text{dep}})^k)^{N_t}$ after `13:00` (and hard shutoff at `19:00`), derive the **exact optimal afternoon/evening coast-down policy** (15:00–19:00) for both heating and cooling! How much MAE can be saved in the final 1–3 hours without risking tail spikes if 1 lone occupant stays until `18:55`?
   - Can per-zone `70 W/occupant` sensible heat residuals realistically distinguish empty vs occupied individual zones, or is signal-to-noise too low (`0.7 W/m²` vs `10 W/m²` + stochastic convection)? Quantify SNR cleanly!
4. **Optimal Boiler Tank Charge/Drain Energy Conservation:**
   - Derive the exact **Just-In-Time Precharge + End-of-Day Tank Thermal Drain** algorithm for the `1.5 m³` energy-balanced boiler tank (`0.5 K/min` heating ramp, `T_hw_sp in [310, 350] K`). Specifically: if the tank is at `340 K` at `16:30` and remaining afternoon heating load is `Q_rem`, how should `T_hw_sp` be dropped to `310 K` while smoothly letting the coils draw down the tank's stored `188 MJ` so `T_tank` hits `310 K` right at `19:00` (recovering `100%` of the tank charge instead of losing it overnight!) without starving reheat coils?
```

---

## Prompt 4 — Full-Deadband (`3 K`) Diurnal Thermal-Mass Arbitrage, Soft-$\ell_1$ Per-Zone Co-Optimization & Cooling Efficiency

> Copy everything inside the block below:

```text
We are building a clean-sheet Version 4 controller for the NeurIPS 2026 Smart Buildings Competition (`sbsim`). In hot and mild climates, our current V3 controller (`0.01000`) loses:
- `phoenix_6`: `85.2%` of MAE in occupied cooling (`O_on_cool`), `13.0%` in `U_precond`, `95.9%` energy+carbon vs `4.1%` comfort.
- `singapore_4`: `89.8%` of MAE in `O_on_cool`, `7.4%` in `U_precond`, `94.2%` energy+carbon vs `5.8%` comfort.
- `denver_3` / `atlanta_1`: `76%` / `55%` in `O_on_heat`, `6.5%` / `1.5%` in `O_on_cool`, `13%` / `30%` in `U_precond`.
Meanwhile, our V3 controller:
1. Clamps multi-step ADMM thermal-mass shifting to `<= 0.1225 K` (leaving >95% of the `[294.0, 297.0] K` free deadband unused!).
2. Uses **deadbeat zone tracking** (`d_v`, `v_rh` forced to hit `zlo_t`/`zhi_t` with `0.12–0.22 K` inward margin) under artificially scaled energy weights (`0.72` elec / `0.65` gas), rather than solving the true **soft-$\ell_1$ per-zone economic optimization** under exact competition weights (`0.6*p_t - 0.2*c_t - 0.2*e_t`).
3. Approximates return air `T_ret` as area-weighted instead of the simulator's exact **flow-weighted** mixing `T_ret = sum(T_v * Q_v) / sum(Q_v)`.

### Exact Simulator Economics & Thermodynamics
- **Effective Cooling COP Law:** Chiller power is `P_AC = (rho*cp/3.5) * Q_air * (T_mixed - T_sa)`, while net zone cooling is `rho*cp * Q_air * (T_z - T_sa)`. Thus `P_AC / Q_cool,net = (1/3.5) * (1 + 0.30*(T_out - T_z)/(T_z - T_sa))`!
  - At `T_out = 40°C` (Phoenix), supplying `T_sa = 285 K` (`11.85°C`) gives `Effective COP = 2.49`, vs `1.75` at `T_sa = 19°C` — AND morning free economizer (`T_out = 18°C`, `r = 0`) delivers `Effective COP ~ 20–30` (fan power only)!
- **Normalized TOU + Carbon Spread:** Because reward denominators scale hourly with `(80000*K*p_e(t) + 205000*K*p_g(m))` and `(80000*K*c_e(t) + 205000*K*c_g)`, the net normalized electricity cost+carbon spread is `+7.94%` (`02:00` vs `15:00`), whereas the **outdoor-temperature COP + OA-enthalpy spread** in high-diurnal-swing climates (`Phoenix` `13.2°C`, `Denver` `14.9°C`, `Atlanta` `10.5°C`) is **`5× to 15×`**!
- **ASHP Plant Regime (Unseen Test Risk):** `COP(T_out) = clip(3.2 + 0.05*(T_out_C - 7.0), 1.0, 5.0)`, max capacity `180 kW` thermal, billed as electricity (higher marginal weight per kW than gas, AND strong diurnal COP swing with `T_out`!).

### Deep Research Tasks
1. **True Multi-Step Full-Deadband (`3 K`) Economic MPC & $\eta_{\text{storage}}$ Round-Trip Efficiency:**
   - Formulate a **12–18 hour receding-horizon Economic LP/QP** over the multi-timescale `(T_air, T_slab, T_wall)` model that uses the **entire `3.0 K` deadband** `[294.0, 297.0] K` for morning economizer pre-cooling (`Phoenix`, `Denver`, `Atlanta`) and ASHP warm-afternoon pre-heating!
   - Analytically derive the exact **thermal storage round-trip efficiency $\eta_{\text{storage}}(\tau_{\text{slab}}, \tau_{\text{wall}}, UA)$** so the MPC ONLY pre-cools/pre-heats when `cost_now / eta_storage < cost_future` (automatically avoiding wasteful pre-cooling in leaky `curtain_wall` buildings or flat-diurnal humid `singapore` while harvesting massive gains in `heavy_masonry`/`medium_concrete` `phoenix`/`denver`/`atlanta`!).
   - What is the best **strictly causal online 24-hour outdoor temperature forecaster** (using only past `T_out` observations in the current 30-day episode, e.g., rolling diurnal harmonic / Kalman diurnal-cycle + AR(1) anomaly / analog-day filter) to drive 12–18 h Economic MPC without weather lookahead leakage?
2. **Exact Soft-$\ell_1$ Per-Zone Joint Optimization of `(P_stat, T_sa, r, d_1..V, v_rh,1..V)`:**
   - Formulate the exact non-convex/biconvex per-AHU optimization problem under true `1.0×` competition weights (`0.6*p_t - 0.2*c_t - 0.2*e_t`), including:
     - **Exact flow-weighted return air `T_ret = sum(T_v * Q_v) / sum(Q_v)`** (can intentional damper modulation across heterogeneous core/perimeter zones exploit free internal heat redistribution via the return plenum when `0.7*T_core + 0.3*T_out > T_perim`?).
     - **Outlier-zone `P_stat` capping & selective micro-shedding:** Exact KKT optimality condition for when letting 1 outlier zone sit `0.2–2.0 K` outside `[294, 297] K` strictly beats raising `P_stat` above `200 Pa` (or turning on an entire AHU) for all `n_k` sibling zones!
     - **Zero-margin deadband riding ("Float & Land"):** Optimal asymmetric stochastic-control boundary target under `1-step` lag + `sbsim` stochastic convection noise (`p=0.1, radius=2`), replacing ad-hoc `0.12–0.22 K` inward margins.
3. **Exact Joint Boiler/ASHP Hydronic Optimization (`T_hw`, `dP`, `v_rh`):**
   - Derive the exact KKT optimal `(T_hw, dP)` pair for BOTH `Boiler` (`310–350 K` tank + `0.98`-eff pump) and `ASHP` (`180 kW` cap, no tank, dynamic `COP(T_out)`) — including when throttling `T_hw` down reduces standing loss without increasing pump work or starving the `308.15 K` reheat discharge cap.
4. **Compute Budget Check:** Show how to solve the outer 12–18 h multi-step continuous Economic MPC (updated every 30–60 min) + inner 5-min switched/exact-physics step in **`<= 4 ms/step` average CPU** in pure NumPy/SciPy (compatible with Kaggle's `<= 9 h` offline notebook limit across `259,200` steps).
```

---

## Prompt 5 — Physics-Exact Hybrid OCP vs. Zero-Shot Learned Policies (GNN / DeepSets / FlowHVAC / Amortized-MPC) & Bug-Free Oracle Bounds

> Copy everything inside the block below:

```text
We are deciding the clean-sheet **Version 4** architecture for the NeurIPS 2026 Smart Buildings Competition (`neurips-2026-smart-buildings`, 29 days until Jan 15, 2027 final deadline; 2 final Kaggle slots + `$15,000` OpenReview Paper Track).

### Strategic Context & Available Compute
- Current best submission: V3 (`0.01000`, Rank #757/1,156). Top 10% = `0.00897` (`-10.3%`), Top 1% = `0.00854` (`-14.6%`), `#1 = 0.00814` (`-18.6%`).
- Evaluation contract: Zero-shot generalization across 6 completely unseen buildings × 5 unseen weather stations (`K = 1..15` AHUs, `V = 10..150` zones, varied construction `heavy_masonry`/`medium_concrete`/`light_steel_frame`/`curtain_wall`, `Boiler` or `ASHP`, possibly omitted `floor_plan`/`zone_map`), strictly offline CPU/GPU Kaggle notebook `<= 9 h` (`259,200` total steps -> target policy latency `<= 5–10 ms/step`).
- Available compute:
  - **Speed HPC Cluster:** CPU arrays (`<= 32` CPUs, free, ~7 min per full 30-day `sbsim` sweep batch) + GPUs (`<= 4` A100 MIG slices).
  - **Google Colab Pro+ CLI:** `1,777 CU` available (A100/L4/High-RAM CPU).
- In Version 3, we deferred neural/RL approaches because pure physics looked cleaner, AND our Stage 3A surrogate oracle had 4 code bugs that produced invalid `+187%..+341%` numbers, leaving us **blind** to the true theoretical lower bound of `sbsim`!

### Deep Research Tasks
1. **Designing a 100% Bug-Free Multi-Step Mixed-Integer Physical Lower-Bound Oracle (`Stage 4A`):**
   - How do researchers in building control (`sbsim`, BOPTEST, CityLearn) compute a **trustworthy, physics-exact counterfactual lower bound** directly against a slow PDE simulator (`~45–75 ms/step`, ~6–15 min per 30-day episode) to decompose the exact headroom of each lever (`L1` perfect multi-timescale model + late start, `L2` optimal occupied AHU duty-cycling, `L3` full 3 K deadband thermal-mass arbitrage, `L4` soft-L1 lone-zone shedding, `L5` perfect weather/occupancy clairvoyance)?
   - Specifically: how to verify exact **1:1 energy-balance parity** between the surrogate used for MIQP/MILP/OCP oracle solving and real `sbsim` (avoiding the `+21%` energy bias bug we hit in V3!), AND how to validate oracle trajectories by **replaying them open-loop/closed-loop inside real `sbsim`**!
2. **Physics-Exact Online-ID Hybrid MPC vs. Learned Zero-Shot Policies (Honest Evidence Assessment):**
   - Critically compare 4 candidate V4 paradigms for **zero-shot transfer across unseen `(K, V, materials, plant, climate)`**:
     - **(A) Pure Physics-Exact Online-ID Multi-Timescale Hybrid Economic MPC** (online 3R3C/ARX-RLS + outer 18h Economic LP/QP + inner exact-physics switched AHU duty-cycler + soft-L1 zone solver).
     - **(B) Differentiable Physics / End-to-End Parameterized MPC** (backprop through a fast differentiable multi-zone `sbsim` surrogate across procedurally generated buildings/climates to learn optimal MPC cost shaping, switching thresholds, horizon terminal values, and weather-anticipation embeddings, while executing exact physics constraints at test time!).
     - **(C) Amortized Oracle / DAgger Distillation into Graph/DeepSets Residual Policy + CBF Physics Shield** (generate offline MILP/MPC oracle rollouts across 50+ procedural buildings & climates, distill a lightweight pure-NumPy/ONNX Heterogeneous GNN / DeepSets policy predicting macro setpoints / AHU duty-cycle probabilities / terminal mass shadow prices `lambda_m`, wrapped inside an exact physics actuator layer).
     - **(D) Offline/Online Reinforcement Learning with Graph Policies** (e.g., `FlowHVAC`, `HVAC-GRACE`, `SAC`/`TD3`/`PPO` with GNN/Attention, explicitly addressing `arXiv:2606.01665` replay-buffer bias and effective discount horizon truncation!).
3. **2-Slot Portfolio Strategy & NeurIPS 2026 Paper Track Synergy:**
   - Given Kaggle's **best-of-2 final submissions**, what is the mathematically optimal pairing of **Slot A** and **Slot B** to maximize Top-10%/Top-1% upside while guaranteeing zero catastrophic tail failure (`> 5 K` quadratic blowup on unseen Arctic/ASHP buildings)?
   - Which V4 design + Stage 4A oracle decomposition simultaneously produces a compelling, award-competitive **NeurIPS 2026 SB26 Final Paper Track (`$15,000`, OpenReview due Jan 15, 2027)**?
4. **Hard Anti-Hype Checklist:** Flag every common trap (training-time vs test-time distribution shift on `floor_plan`, `ASHP` capacity clipping, variable `(K, V)` permutation invariance, `1-step` sensor delay mismatch, over-fitting `tune-15` weather strips, exceeding Kaggle's `9 h` wall-clock cap) with exact architectural defenses.
```

---

## Suggested Execution Order for Round 3 (V4)

1. Run **Prompt 1** (SB26 Round 1 OpenReview scan) + **Prompt 2** (Occupied AHU Duty-Cycling) + **Prompt 3** (Morning "Start Late" & Multi-Timescale OCP) **first** — these directly attack **`85%–95%`** of our remaining `0.01000` MAE.
2. Run **Prompt 4** (Full `3 K` Thermal-Mass Arbitrage & Soft-$\ell_1$ Co-Optimization) + **Prompt 5** (Bug-Free Oracle & Physics-OCP vs Learned/Differentiable-MPC) in parallel.
3. Combine the Deep Research outputs with our **owner's building energy modeling insights** and run **`Prompt/v4_architecture_imp_evaluator.md`** across 2–3 independent frontier LLMs BEFORE coding `src/sb_ctrl_v4/`.
