# Deep Research Prompts — Smart Buildings Competition (Round 2)

**Created:** 2026-12-02  
**Goal:** Close the gap from First-Trial **Rank 490 / 689 (`0.01032`)** to **Top 10% (`0.00919`) / 1st Place (`0.00837`)** before the **Jan 15, 2027** deadline (`5 submissions/day`, `$15,000` Paper Track due Jan 15, 2027).  
**Diagnostic Reality Check:** In our current Slot A (`supervisory_v4_tight`), **comfort penalty (`0.6 * p_t`) is only 3–5% of total error**, while **energy + carbon (`0.2 * (c_t + e_t)`) accounts for 95–97% of the score** — and roughly **25% of all energy is spent when nobody is in the building**. Better tuning of the same 1-step continuous loop will not unlock a 15–19% reduction; architectural changes (discrete ON/OFF cycling, unoccupied/holiday zero-heat shutdown, multi-step thermal storage, and learned/MPC residuals) will.

---

## How to Use These Prompts

1. Run **Prompts 1, 2, and 3** first in Gemini Deep Research / Claude / ChatGPT Deep Research (each prompt is 100% self-contained and ready to copy-paste as-is).
2. Save findings or paste them back into your coding session alongside local diagnostics breaking down `v4_tight` energy across **fan vs. chiller vs. pump vs. boiler gas** and **occupied vs. unoccupied** hours.
3. Build any Round 2 controller in a **new isolated branch** (`v6_*`) without touching locked `v4_tight` / `v5_econp`. If submitting a 3rd+ notebook before Jan 15, 2027, manually re-select the top 2 final submissions in the Kaggle UI.

---

## Prompt 1 — Literature & Benchmark Scan (Google `smart_buildings`, CityLearn & Guideline 36)

> Copy everything inside the block below:

```text
You are conducting an exhaustive technical literature review for a closed-loop commercial HVAC optimal control competition: Kaggle's "Smart Buildings Competition (NeurIPS 2026)" built on Google's open-source `smart_buildings` simulator (finite-difference building thermal PDE coupled to AHUs, VAV reheat boxes, boiler/ASHP hot-water loop, and stochastic occupancy).

### Exact Problem & Simulator Physics
- 30-day episodes at 5-minute steps (8,640 steps/episode). Zero-shot evaluation across unseen buildings with varying numbers of AHUs (K) and zones/VAVs (V), varied envelope thermal mass and U-values, and unseen weather stations (-42°C Arctic to +46°C desert and +28°C humid tropical).
- Objective: maximize mean step reward r_t = 0.6 * p_t - 0.2 * c_t - 0.2 * e_t <= 0 (competition score = -mean(r_t), lower is better).
  - p_t <= 0 is productivity/comfort regret: IDENTICALLY 0.0 whenever total_occupancy == 0 (~64% of all steps, including nights, weekends, US holidays, and late afternoons after stochastic departures). When occupied (within 06:00-19:00), regret is 0 inside [294 K, 297 K], linear inside 5 K outside the band, and QUADRATIC 1 + ((dev - 5)/5)^2 beyond 5 K.
  - c_t >= 0 is normalized electricity + natural gas cost (weekday TOU electricity 16/18/20 c/kWh peaking 12:00-19:00; monthly gas price $6.69-$9.02/MMBtu).
  - e_t >= 0 is normalized CO2 emissions (electricity grid intensity peaking 13:00-16:00; gas fixed 0.181 kg/kWh).
- Critical hardware constraints inside the simulator:
  1. Each AHU has a discrete ON/OFF command. When ON: static pressure floor P_stat >= 200 Pa (range 0..2000 Pa), VAV damper floor d >= 0.10, recirculation cap r <= 0.70 (meaning >= 30% outdoor air whenever an AHU runs!), cooling coil COP = 3.5 with T_sa = min(T_mixed, T_sa_sp), and fan power P_intake + P_exhaust proportional to air_flow * P_stat.
  2. When an AHU is turned OFF (discrete = 0): airflow = 0, fan power = 0, chiller power = 0, and 0% outdoor air infiltration via HVAC.
  3. Hot-water system (HWS) has a discrete supervisor ON/OFF command, a 1.5 m^3 boiler tank with standing ambient heat loss, pump power proportional to water_flow * delta_P, and VAV reheat coil discharge cap at 308.15 K (35°C).
- Current Baseline Reality: A strong physics-based 1-step delay-compensated supervisory PI/QP controller already gets comfort regret down to only ~3-5% of total loss (0.6*p_t ≈ -0.0004), yet loses 0.01032 total MAE (95-97% from 0.2*(c_t + e_t)) vs top leaderboard entries at 0.00837 (~19% better). About 25% of its energy is currently spent during unoccupied hours.

### Research Questions
1. Search academic papers (NeurIPS, AAAI, BuildSys, e-Energy, Applied Energy, Energy and Buildings, Google Research `smart_buildings` / `sbsim` publications, CityLearn Challenge winners, ASHRAE Guideline 36 trim-and-respond papers) for **control architectures that minimize energy+carbon by 15-30% below rule-based/supervisory HVAC baselines** when comfort is already near-saturated.
2. What specific mechanisms explain large gains in switched/hybrid HVAC benchmarks (e.g., intermittent AHU duty-cycling vs continuous minimum-airflow running, zero-energy night/holiday shutdown with optimal morning wake-up, deadband riding, fan/pump cubic/quadratic power exploits, RL policy topologies over variable (K, V) graphs)?
3. Compare top-performing approaches from CityLearn and prior Google `smart_buildings` papers (offline/online RL, SAC/PPO with Graph Attention / Set Transformers, Differentiable MPC, Explicit/Implicit Economic MPC, Hybrid Physics-Shield + Learned Residual): what worked, what failed to generalize zero-shot across buildings, and what exact sample efficiency / compute complexity they had?

Provide a structured synthesis with concrete citations, quantitative savings numbers where available, failure modes under unseen buildings, and a ranked shortlist of implementable control ideas ordered by expected score impact and zero-shot safety.
```

---

## Prompt 2 — Switched ON/OFF Duty-Cycling & Eliminating the 95% Energy+Carbon Cost

> Copy everything inside the block below:

```text
We are optimizing a building HVAC controller in a finite-difference simulator where 95-97% of our remaining error is electricity + gas cost and emissions (0.2*c_t + 0.2*e_t), while comfort penalty (0.6*p_t) is only 3-5%. Our score is 0.01032 vs 0.00837 for top leaderboard entries (~19% energy+carbon reduction still left on the table).

### Exact Simulator Actuator Laws
- Every 5-minute step:
  - K AHUs each have discrete ON/OFF in {0, 1}, continuous supply temp setpoint T_sa_sp in [285, 305] K, static pressure P_stat in [200, 2000] Pa when ON, and recirculation fraction r in [0, 0.70].
  - V VAV dampers have d in [0.10, 1.0] when their AHU is ON, yielding airflow Q_vav = d * 2.0 * sqrt(P_stat / 2000) capped at 20.0 m^3/s per AHU.
  - Because r <= 0.70, keeping an AHU ON forces at least 30% outdoor air intake (wasting massive heating energy in cold weather or chiller power in hot weather) PLUS mandatory fan power even when zones only need slight conditioning or zero conditioning!
  - Turning AHU discrete = 0 eliminates airflow, fan power, chiller load, and 30% outdoor-air ventilation loss cleanly.
  - Hot-water system (HWS) has discrete ON/OFF, boiler tank (1.5 m^3 with ambient heat loss), delta_P in [0, 20] bar, and water flow Q_w proportional to sum(v_rh * 0.108) * sqrt(delta_P). Turning HWS OFF drops pump and coil reheat to 0.
  - Comfort regret p_t is IDENTICALLY ZERO whenever total_occupancy == 0 (nights, weekends, US holidays, after afternoon departures). During occupancy, p_t = 0 everywhere inside [294 K, 297 K] and grows linearly inside +/-5 K, quadratically beyond 5 K.
  - There is a 1-step measurement delay on zone temperatures and a ~4-hour thermal lag to interior thermal mass (slab/furnishings).

### Deep Research Tasks
1. Formulate the optimal **mixed-integer / pulse-width-modulated (PWM) / hysteresis duty-cycling control** problem for a multi-zone VAV AHU + boiler loop with hard minimum flow/pressure/outdoor-air floors (d >= 0.10, P_stat >= 200 Pa, 1 - r >= 0.30). Under what load threshold is **alternating AHU ON at high efficiency vs AHU OFF** strictly cheaper in kWh/kg-CO2 than continuous minimum-turndown running? Derive or cite the exact analytical condition (especially including fan power = Q * P_stat vs Q proportional to d * sqrt(P_stat), so lower P_stat vs higher d trades off!).
2. Analyze **optimal boiler / hot-water-system (HWS) management**: given a 1.5 m^3 boiler tank with standing heat loss to ambient air and a 0.5 K/min heating rate limit, is it cheaper to keep HWS warm overnight or shut HWS OFF and fire high-delta-T pulses before morning arrival? How should T_hw and delta_P be co-optimized (since higher T_hw hits the 308.15 K discharge cap sooner and increases tank loss, while higher delta_P increases pump power)?
3. Investigate **deadband-hugging & minimum-energy coasting**: when zones sit inside [294 K, 297 K], holding a 0.16 K safety margin inside the band burns continuous energy fighting outdoor leakage (UA * |T_zone - T_out|). How do top controllers in literature choose optimal target temperatures inside an asymmetric deadband under sensor lag and stochastic convection noise, and how do they detect zero-occupancy (arrivals 06:00-12:00, departures 13:00-19:00, US holidays) to shut down early and push coasting to the exact arrival edge?
4. Summarize mathematical formulations (Hybrid MPC, Bang-Coast-Bang, PWM / Sigma-Delta modulation over discrete HVAC actuators, Pontryagin / HJB insights for piecewise-linear-plus-quadratic comfort costs) that run cleanly in < 2 ms per 5-minute step in pure NumPy.
```

---

## Prompt 3 — Multi-Step Economic MPC, TOU/Carbon Arbitrage & Stochastic Occupancy Exploitation

> Copy everything inside the block below:

```text
We need to design a sub-2ms-per-step (CPU, pure NumPy/SciPy) multi-step Model Predictive Controller (MPC) or approximate dynamic programming controller for the NeurIPS 2026 Smart Buildings Competition, improving upon a 1-step greedy physics controller that currently scores 0.01032 vs 1st place at 0.00837.

### System & Reward Structure
- Discrete 5-minute control steps over 30-day episodes. CPU budget forces policy inference latency <= ~2-5 ms/step on multi-zone buildings (K = 1..15 AHUs, V = 1..150 zones).
- Interior thermal mass (slab/furnishings) acts as thermal storage with ~4-hour time constant coupled to zone air temperature. No solar radiation exists in the simulator.
- Electricity TOU price changes on weekdays: 16 c/kWh (19:00-06:00 & weekends), 18 c/kWh (06:00-12:00), 20 c/kWh (12:00-19:00). Grid carbon intensity peaks 13:00-16:00 (87.8 to 104.7 kg/MWh). Natural gas has fixed price per episode/month and fixed 0.181 kg/kWh carbon. Chiller COP = 3.5; gas boiler converts fuel to hot water.
- Comfort regret is 0 whenever total_occupancy == 0, AND 0 inside [294 K, 297 K] when occupied.
  - Occupancy is stochastic per weekday: arrivals occur roughly in [06:00, 12:00), departures in [13:00, 19:00), zero on weekends and US holidays.
  - Observation gives `comfort_mode_now`, `comfort_mode_soon` (60-min lookahead), `num_occupants` (raw count!), and time encodings (`hod_sin/cos`, `dow_sin/cos`).

### Deep Research Tasks
1. **Closed-form / fast Economic MPC over a 4-12 hour horizon for 2R2C multi-zone buildings with discrete AHU/HWS ON-OFF**: How can one solve or tightly approximate multi-step switched Economic MPC (with variable K and V) in <= 2 ms/step in NumPy? Investigate coarse time-blocking (e.g., 5m, 15m, 60m move blocking), ADMM / dual decomposition per AHU, continuous relaxation + minimum-energy rounding/PWM, or explicit piecewise-linear value-function approximations for the 2-node thermal-mass battery.
2. **Pre-cooling / Pre-heating & TOU/Carbon Arbitrage**: Quantify from building energy MPC literature how much cost + carbon savings are achievable by pre-cooling thermal mass at 16-18 c/kWh (overnight / morning) to coast through 12:00-19:00 peak electricity & 13:00-16:00 carbon peaks (especially in hot climates like Phoenix/Singapore), vs delaying morning pre-heating as late as possible in cold climates so envelope heat loss (proportional to T_in - T_out) is minimized during empty early-morning hours.
3. **Stochastic Arrival / Early-Departure Exploitation**: Suppose occupancy ramps up gradually between 06:00 and 09:00 and drops to 0 before 19:00 (or stays 0 on US holidays). In expected value, conditioning the building aggressively at 06:00 when P(occupied) is low wastes energy, whereas waiting until the first occupant risks linear regret or >5K quadratic regret. Derive the exact risk-aware / chance-constrained or Bellman threshold rule relating expected comfort regret (0.6 * w_occ * P(occ_t)) vs energy+carbon savings (0.2 * (c_t + e_t)) and online Bayesian updating of `is_holiday` and `all_departed`.
4. **Online 2R2C System Identification**: What lightweight recursive estimators (RLS with forgetting factor, Extended/Unscented Kalman Filter, subspace or moving-horizon regression) accurately recover per-zone thermal capacitance C_air, mass coupling g_mass, C_mass, envelope UA, and AHU/reheat capacity online within 6-24 hours of episode start under 1-step measurement delay and stochastic convection noise?
```

---

## Prompt 4 — Zero-Shot Topology-Invariant Learned & Hybrid Residual Control (GNN / DeepSets / RL / Offline Distillation)

> Copy everything inside the block below:

```text
We are competing in Kaggle's NeurIPS 2026 Smart Buildings Competition, where policies are evaluated zero-shot on completely unseen commercial buildings with arbitrary floorplans, arbitrary numbers of AHUs (K) and zones (V), varied envelope materials (light steel, curtain wall, medium concrete, heavy masonry), potentially different heating plant types (gas boiler vs electric ASHP heat pump), and unseen climates. Execution is offline CPU-only inside a 9-hour cap across 259,200 steps.

Our current pure-physics 1-step supervisory controller scores 0.01032 on the Public LB while 1st place scores 0.00837 (~19% better). We want to know whether learned policies (RL, offline RL, behavioral cloning / DAgger from slow multi-step MPC oracles, or residual RL atop a physics shield) can reliably beat pure physics zero-shot across unseen (K, V) topologies without failing comfort in extreme weather.

### Deep Research Tasks
1. **Zero-Shot Transfer Across Variable Building Graphs (K, V)**: Review neural and hybrid HVAC control architectures that handle arbitrary zone counts V and AHU groupings K at inference time:
   - Graph Neural Networks (message passing between zones <-> shared AHUs <-> central HWS)
   - Set-Transformer / DeepSets / Per-Zone Shared MLP + AHU Pooling (as used in MARL / multi-agent VAV control)
   - Hypernetworks or Physics-Informed Neural Networks conditioned on online-identified RC parameters
   Which architectures empirically generalized best to unseen buildings in CityLearn, SustainDC, Energym, BOPTEST, or Google `smart_buildings`?
2. **RL vs MPC-Distillation vs Physics-Shielded Residual Control**:
   - Why do pure end-to-end RL policies (PPO/SAC) frequently suffer tail failures (>5K quadratic penalty) on unseen extreme climates or unseen building sizes, and how do winners prevent it?
   - Compare **DAgger / Supervised Distillation from a slow Trajectory-Optimization Oracle** (generating near-optimal multi-step MILP/DP trajectories offline on diverse procedural buildings, then distilling into a <1ms-per-step decentralized neural or LightGBM/ridge policy) vs **Online Residual RL / Contextual Bandits** adjusting a physics controller's deadband margins, AHU duty-cycle thresholds, and pre-heat lead times.
3. **Cross-Plant Generalization (Boiler vs ASHP)**: In the hidden test set, buildings might use either a gas boiler or an air-source heat pump (ASHP, COP temperature-dependent). How do controllers detect heating plant physics strictly from closed-loop observations without false positives, and how should marginal heating cost pricing adapt automatically in a unified physics or hybrid architecture?
4. Recommend the **lowest-risk, highest-payoff ML/Hybrid architecture** that can be trained cleanly on synthetic/procedural buildings locally/HPC and execute purely in NumPy (no heavy PyTorch/GPU bottleneck in Kaggle CPU inference) in <= 2 ms/step.
```

---

## Prompt 5 — Extreme-Cold Tail Guardrails & NeurIPS 2026 Paper Track ($15,000 Track)

> Copy everything inside the block below:

```text
We have two goals before Jan 15, 2027 in Kaggle's NeurIPS 2026 Smart Buildings Competition:
1. Eliminate worst-case comfort tail blowups (>5 K quadratic penalty) in extreme sub-arctic cold (-42°C) and undersized/low-mass buildings while pushing mean Public LB score down from 0.01032 toward <= 0.0090.
2. Prepare a competitive submission for the competition's Paper Track ($15,000 prize, OpenReview submission due Jan 15, 2027).

### Specific Technical Challenges Observed in First Trial
- Cold-weather failure mode: When outdoor temperature T_out causes mixed air T_mixed <= 285 K (ambient < -6.8°C at 70% recirculation), the AHU cooling coil setpoint is inert, so 30% outdoor intake continuously dumps freezing air unless the AHU runs intermittently or boiler reheat + 308.15 K discharge cap can offset both outdoor-air load and building UA heat loss. In deep cold (-42°C), one aggressive economy variant hit 30.9% >5K comfort violations while a more conservative variant held 3.14% >5K.
- Our two first-trial submissions shared ~85% of their code (same 1-step candidate solver and occupancy standby logic) and differed by only ~1.4% on Public LB (0.01032 vs 0.01046). We lack a truly orthogonal second-slot architecture.
- An automated ASHP heat-pump detector in our second slot falsely latched on ordinary boiler buildings due to weak step-change thresholds.

### Deep Research Tasks
1. **Optimal Sub-Arctic Cold-Start & Capacity-Limited Recovery**: In HVAC optimal control literature, how should supervisory/MPC controllers manage morning recovery when coil heating capacity hits the maximum discharge limit (35°C) and outdoor air intake imposes heavy preheat load? Specifically:
   - Night setback optimization under quadratic penalty beyond +/-5 K (balancing conductive loss saving vs early-morning capacity saturation).
   - Avoiding AHU over-ventilation during unoccupied/pre-heat hours (`r = 0.70` forces 30% -42°C air when AHU is ON! Should pre-heating pulse at full discharge/airflow vs keep AHU OFF longer vs minimize total air mass moved?).
2. **True Algorithmic Orthogonality for Portfolio Risk**: If Slot A is a switched Economic MPC / physics-first controller, what genuinely orthogonal Slot B controller family (e.g., Model-Free / Offline-Distilled GNN/MLP or Stochastic DP with chance constraints) provides uncorrelated errors across unseen plant types, schedules, and climate extremes?
3. **NeurIPS Competition Paper Track Best Practices**: Analyze winning NeurIPS competition track papers (CityLearn, Learning to Run a Power Network / L2RPN, NeurIPS Climate/Control tracks). What makes a winning submission stand out to reviewers beyond leaderboard rank (e.g., theoretical derivation of true oracle bounds, systematic ablation across `(K, V)` and climate regimes, failure-mode taxonomy, computational scaling proofs, and open-source reproducibility benchmarks)?
```

---

## Suggested Order of Execution for Round 2

1. **Local Diagnostic First (Before Writing New Control Code):** Break down our existing `v4_tight` rollouts on `tune-15` / `conf-15` by **actuator cost bucket** (intake+exhaust fan power vs chiller power vs pump power vs boiler gas) and **regime** (unoccupied nights/weekends/holidays vs weekday ramp-up vs occupied core hours), plus compute a **true multi-step + discrete-ON/OFF lower bound** (not `v5_oracle` which kept the 1-step `v5` control law).
2. **Run Prompts 1–3 via Deep Research** to verify the highest-leverage energy+carbon mechanisms (likely discrete ON/OFF cycling vs continuous `d >= 0.10 / P_stat >= 200 Pa`, early-departure / holiday / night zero-heating coasting, deadband edge-riding, and TOU/mass arbitrage).
3. **Prototype `v6` Branch (Isolated from Locked `v4_tight` / `v5_econp`):** Implement and validate strictly on `tune` / `train_proc` + fresh ASHP/schedule stress tests, fix `CLAUDE_FINAL_AUDIT_REVIEW.md` §7.5 audit gaps (`verify_artifacts.py` CRC/byte-diff, `submit_eval.sh` pending-CPU cap, strict ASHP test), and only promote on verified cross-building improvement.
