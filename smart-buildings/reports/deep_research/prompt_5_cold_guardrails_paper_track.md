# Prompt 5 Deep Research Report — Extreme-Cold Tail Guardrails, Algorithmic Orthogonality & NeurIPS 2026 Paper Track

**Competition:** NeurIPS 2026 Smart Buildings Competition (`neurips-2026-smart-buildings`, [smart-buildings-2026.github.io](https://smart-buildings-2026.github.io/))  
**Prepared:** 2026-12-02 · **Scope:** Prompt 5 Tasks 1–3 (`smart-buildings/Prompt/deep_research_prompts.md`)  
**Workspace Context Grounded In:** [`COMPETITION_BRIEF.md`](../../COMPETITION_BRIEF.md), [`submissions/DESCRIPTION.md`](../../submissions/DESCRIPTION.md), [`reports/submission_decision.md`](../submission_decision.md), [`reports/oracle_bound.json`](../oracle_bound.json), [`src/sb_ctrl/policies/supervisory.py`](../../src/sb_ctrl/policies/supervisory.py), [`src/sb_ctrl/observer.py`](../../src/sb_ctrl/observer.py)

---

## Executive Summary

1. **Task 1 — Sub-Arctic Cold-Start (`-42°C`) Rules:** Because the simulator enforces recirculation $r \le 0.70$ (`air_handler.py`) and caps VAV discharge at $T_{\max} = 308.15\text{ K}$ ($35^\circ\text{C}$, `vav.py`), running an AHU at $-42^\circ\text{C}$ outdoor air ($T_{\text{out}} = 231.15\text{ K}$) wastes **57.1% of reheat coil energy** solely heating freezing intake air up to $294\text{ K}$ room temperature ($\eta_{\text{AHU}} = 42.9\%$). Minimizing total air mass moved $M_{\text{air}}$ requires **always heating at maximum discharge temperature ($308.15\text{ K}$) whenever the AHU runs**, **keeping the AHU OFF overnight** rather than continuous low-flow trickling, and **setting the night setback floor dynamically from capacity feasibility**—never allowing a deeper setback than the plant can recover from (Air + Slab) inside the preheat horizon under the `>5 K` quadratic comfort penalty.
2. **Task 2 — True Slot B Orthogonality:** Both first-trial slots (`v4_tight` at `0.01032` LB and `v5_econp` at `0.01046` LB) share ~85% of their codebase and belong to the same 1-step parametric physics-supervisory family. True portfolio variance reduction under Kaggle's $\min(\text{Slot A}, \text{Slot B})$ rule requires pairing **Slot A (Multi-Step Switched Economic MPC with hard physics bounds and corrected ASHP detection)** with **Slot B (Offline-Distilled Bipartite Zone–AHU–HWS Set/Graph Policy via DAgger or Differentiable Predictive Control, wrapped in a minimal Control-Barrier Physics Shield)** running in pure NumPy at `< 1.5 ms/step`.
3. **Task 3 — NeurIPS 2026 Paper Track ($15,000, OpenReview due Jan 15, 2027):** Winning NeurIPS competition papers (CityLearn, L2RPN) distinguish themselves beyond leaderboard rank via: (i) **true multi-step foresight oracle lower bounds** (replacing the 1-step `v5_oracle` diagnostic), (ii) **systematic ablations across $(K,V)$, envelope materials, plant physics, and climates**, (iii) a **quantitative failure-mode taxonomy** (`>5 K` tail mechanisms, simultaneous heat/cool, occupancy zero-offset, ASHP latching), (iv) **`O(V + K)` computational scaling proofs**, and (v) **complete open-source reproducibility**.

---

## Part I — Optimal Sub-Arctic Cold-Start (`-42°C`) & Capacity-Limited Recovery

### 1.1 Exact Simulator Thermodynamics & Parasitic Outdoor-Air Penalty

From the verified simulator equations in [`COMPETITION_BRIEF.md`](../../COMPETITION_BRIEF.md#L73-L92):
- **Mixed-Air Floor:** $T_{\text{mixed}} = r\,T_{\text{ret}} + (1 - r)\,T_{\text{out}}$ with $r \in [0, 0.70]$. Since $T_{\text{sa,sp}} \in [285, 305]\text{ K}$ and $T_{\text{sa}} = \min(T_{\text{mixed}}, T_{\text{sa,sp}})$, whenever $T_{\text{mixed}} \le 285\text{ K}$ ($T_{\text{out}} < -6.8^\circ\text{C}$ at $r = 0.70, T_{\text{ret}} = 293\text{ K}$), the AHU cooling coil is strictly inert and 30% outdoor air enters unconditioned at $T_{\text{out}}$.
- **Reheat Coil & Discharge Ceiling:** Each VAV coil delivers heat $\dot{Q}_{\text{coil},i} = C_{a,i}(T_{\text{dis},i} - T_{\text{mixed}})$ with discharge temperature capped at $T_{\max} = 308.15\text{ K}$ ($35^\circ\text{C}$), and water-side capacity bounded by $C_w = \rho_w c_{p,w} (0.108\,v_{\text{rh}}\sqrt{\Delta P_{\text{bar}}}/3600)$ and $T_{\text{hw}} \le 350\text{ K}$, $\Delta P \le 20\text{ bar}$.
- **Decomposition of Coil Energy:** Assuming $T_{\text{ret}} \approx \bar{T}_z \approx T_i$ and $r = 0.70$, the coil heat splits into useful space heat $\dot{Q}_{\text{net},i}$ and outdoor-air preheat loss $\dot{Q}_{\text{OA},i}$:
  $$\dot{Q}_{\text{coil},i} = \underbrace{C_{a,i}\,(T_{\text{dis},i} - T_i)}_{\dot{Q}_{\text{net},i}\text{ (useful space heat)}} + \underbrace{0.30\,C_{a,i}\,(T_{\text{ret}} - T_{\text{out}})}_{\dot{Q}_{\text{OA},i}\text{ (parasitic OA load)}}$$
- **Thermal Efficiency of AHU Heating ($\eta_{\text{AHU}}$):**
  $$\eta_{\text{AHU}}(T_i, T_{\text{out}}, T_{\text{dis},i}) = \frac{\dot{Q}_{\text{net},i}}{\dot{Q}_{\text{coil},i}} = \frac{T_{\text{dis},i} - T_i}{(T_{\text{dis},i} - T_i) + 0.30\,(T_{\text{ret}} - T_{\text{out}})}$$
  At sub-arctic design extreme $T_{\text{out}} = 231.15\text{ K}$ ($-42^\circ\text{C}$) and occupied lower band $T_i = T_{\text{ret}} = 294\text{ K}$ ($20.85^\circ\text{C}$):
  - Max temperature lift above room air: $308.15 - 294 = 14.15\text{ K}$.
  - Parasitic OA penalty per unit airflow: $0.30 \times (294 - 231.15) = 18.855\text{ K}$.
  - **Peak efficiency:** $\eta_{\text{AHU}}^{\max} = \frac{14.15}{14.15 + 18.855} = \mathbf{42.87\%}$ (57.13% of coil gas immediately heats $-42^\circ\text{C}$ ventilation air to room temperature, before fan power $P_{\text{intake}} + P_{\text{exhaust}} = \frac{1.30\,Q_{\text{air}} P_{\text{stat}}}{0.9}$ is even counted).
  - If a controller instead heats with high airflow and low discharge temperature (say $T_{\text{dis}} = 299\text{ K}$, $5\text{ K}$ above zone), efficiency collapses to $\frac{5}{5 + 18.855} = \mathbf{20.96\%}$—more than doubling gas burn for the exact same space heat!

### 1.2 Analytical Answer: Keep AHU OFF Longer vs. Pulse at Full Discharge vs. Continuous Minimum Flow

Suppose the building requires net thermal energy $E_{\text{net}} = \int \dot{Q}_{\text{net}}(t)\,dt$ over an unoccupied/warm-up interval to satisfy comfort at arrival. Integrating the coil decomposition yields:
$$E_{\text{coil}} = E_{\text{net}} + 0.30\,c_p \int_{\text{AHU ON}} \dot{m}_{\text{air}}(t)\,(T_{\text{ret}}(t) - T_{\text{out}}(t))\,dt, \qquad M_{\text{air}} = \int_{\text{AHU ON}} \dot{m}_{\text{air}}(t)\,dt = \frac{E_{\text{net}}}{c_p\,\overline{(T_{\text{dis}} - T_z)}}$$

This establishes **three analytical laws** for sub-arctic AHU operation:

1. **Law 1 (Minimize Total Air Mass $M_{\text{air}}$ via $T_{\text{dis}} \to 308.15\text{ K}$):**  
   For any required net space heat $E_{\text{net}}$, $M_{\text{air}}$ is strictly minimized by maximizing $(T_{\text{dis}} - T_z)$, i.e., **pinning discharge air to the $308.15\text{ K}$ ceiling** whenever heating is active (achieved by matching airflow $C_{a,i} \le C_{a,i}^* = C_{w,i}\frac{T_{\text{hw}} - T_{\text{mixed}}}{308.15 - T_{\text{mixed}}}$). Because fan power $P_{\text{fan}} \propto Q_{\text{air}} P_{\text{stat}}$ also increases monotonically with $M_{\text{air}}$ and $P_{\text{stat}}$, maximizing $T_{\text{dis}} \to 308.15\text{ K}$ with VAV dampers open ($d_i \to 1.0$) and minimum feasible $P_{\text{stat}} \ge 200\text{ Pa}$ jointly minimizes coil gas, fan electricity, and carbon.

2. **Law 2 (Intermittent Full-Discharge Pulsing Strictly Dominates Continuous Low-Flow Trickling):**  
   In HVAC control with a minimum running airflow floor ($d \ge 0.10, P_{\text{stat}} \ge 200\text{ Pa}$, giving $Q_{\min} = 0.10 \cdot 2.0\sqrt{200/2000} = 0.0632\text{ m}^3/\text{s}$ per VAV), if the required overnight or standby heating power is $\dot{Q}_{\text{req}} < \dot{Q}_{\text{net}}(Q_{\min}, 308.15\text{ K})$ or if *some* zones on an AHU need zero heat while others need standby heat, continuous AHU operation forces $M_{\text{air}} \ge \rho Q_{\min} \Delta t$ across *all* VAVs on that AHU—incurring $0.30\,c_p \rho Q_{\min} (T_{\text{ret}} - T_{\text{out}})$ parasitic OA loss across unheated zones too.  
   By contrast, **discrete AHU ON/OFF pulsing** (keeping the AHU OFF for $N_{\text{off}}$ steps where $\dot{Q}_{\text{OA}} = P_{\text{fan}} = 0$, then pulsing ON at $T_{\text{dis}} = 308.15\text{ K}$ with heating dampers wide open and $P_{\text{stat}}$ tuned to the coil-coupled ceiling) shrinks $M_{\text{air}}$ toward the theoretical minimum $E_{\text{net}} / [c_p(308.15 - T_z)]$. This aligns directly with **ASHRAE Guideline 36** Morning Warm-Up (MWU) logic, which locks outdoor-air intake dampers closed during warm-up precisely to eliminate parasitic OA heating; here, because the simulator locks $r \le 0.70$ whenever the AHU is ON, **turning the AHU discrete command OFF (`discrete[k]=0`) is the only mechanism to close the 30% OA path**.

3. **Law 3 (Why "Keep AHU OFF Longer" Breaks Under Capacity Saturation):**  
   In unconstrained linear systems (classical Optimum Start, Seem et al., 1989; Braun, 1990), delaying start time as late as possible reduces conductive envelope loss $UA(T_z - T_{\text{out}})$ and OA loss. However, under the $308.15\text{ K}$ discharge cap and AHU $20\text{ m}^3/\text{s}$ / VAV $2.0\text{ m}^3/\text{s}$ caps, net space heating power is **strictly upper-bounded**:
   $$\dot{Q}_{\text{net,max}}(T_z, T_{\text{out}}) = \min\!\Big(\rho c_p Q_{\max},\; C_{w,\max}\frac{350 - T_{\text{mixed}}}{308.15 - T_{\text{mixed}}}\Big)(308.15 - T_z)$$
   Crucially, as $T_z$ rises toward $294\text{ K}$, $(308.15 - T_z)$ **shrinks** while envelope loss $UA(T_z - T_{\text{out}})$ **grows**. Thus, net surplus power available to recharge air and interior thermal mass,
   $$\dot{Q}_{\text{surplus}}(T_z, T_{\text{mass}}, T_{\text{out}}) = \dot{Q}_{\text{net,max}}(T_z, T_{\text{out}}) - UA(T_z - T_{\text{out}}) - G_{\text{mass}}(T_z - T_{\text{mass}}),$$
   can become tiny or even **negative** at $-42^\circ\text{C}$ in high-UA or heavy-mass buildings. Once the thermal mass drops below the recoverable threshold, **no delayed start time exists** that can restore $T_z \ge 294\text{ K}$ before $06:00$.

### 1.3 Optimal Night Setback Under the `>5 K` Quadratic Penalty

From [`COMPETITION_BRIEF.md`](../../COMPETITION_BRIEF.md#L13-L16) and [`COMPETITION_BRIEF.md`](../../COMPETITION_BRIEF.md#L91), when any occupied zone falls $\text{dev} = c_{\text{lo}} - T_z > 5\text{ K}$ below $c_{\text{lo}} = 294\text{ K}$, the per-step reward suffers:
$$r_{\text{comfort}} = -0.6\left[1 + \left(\frac{\text{dev} - 5}{5}\right)^2\right], \qquad \left|\frac{\partial r_{\text{comfort}}}{\partial T_z}\right| = 0.048\,(\text{dev} - 5)\text{ per K}$$
Even at $-42^\circ\text{C}$, holding $1\text{ K}$ warmer overnight costs on the order of $0.0005\text{–}0.002$ per step in $0.2(c_t + e_t)$, whereas a $6\text{–}10\text{ K}$ morning excursion costs **$0.62\text{–}1.20$ per step** (**300×–1000× larger**).

Therefore, the optimal night setback depth $\Delta T_{\text{setback}}^*$ is **not** a fixed constant (like `v5_econp`'s `12.5–13.0 K`): it is the **maximum capacity-recoverable setback** over a physical maximum warm-up horizon $H_{\max}$ (e.g., $4\text{–}8\text{ h}$):

1. **Zero-Surplus Condition (Continuous Standby Required):**  
   Whenever $\dot{Q}_{\text{net,max}}(c_{\text{lo}}, T_{\text{out}}) \le \alpha_{\text{safety}}\,UA(c_{\text{lo}} - T_{\text{out}})$ (with $\alpha_{\text{safety}} \approx 1.15$), the plant cannot overcome steady-state envelope loss at $c_{\text{lo}}$ with margin. Setback must be **clamped near zero** ($\Delta T_{\text{setback}}^* \le 1.5\text{–}2.5\text{ K}$) with pulsed full-discharge maintenance.
2. **2R2C Coupled Slab-Aware Recovery Horizon:**  
   During overnight setback, the interior mass node $T_{\text{mass}}$ lags $T_{\text{air}}$ by $\tau \approx 1.5\text{–}8\text{ h}$ (`building_train_1` $\tau \approx 5.38\text{ h}$). If setback guards only $\min(T_{\text{air}})$, air can touch $294\text{ K}$ briefly while cold thermal mass ($T_{\text{mass}} \ll 294\text{ K}$) drags zones back into `>5 K` violation once AHU load shifts. Using the identified 2R2C model $(C_{\text{air}}, C_{\text{mass}}, G_{\text{mass}}, UA)$, the recoverable setback floor must bound **both** air and slab deficit:
   $$C_{\text{air}}(c_{\text{lo}} - T_{\text{air}}) + \gamma_{\text{slab}}\,C_{\text{mass}}(c_{\text{lo}} - T_{\text{mass}}) \le \int_0^{H_{\max}} \big[\dot{Q}_{\text{net,max}}(T(t), T_{\text{out}}) - UA(T(t) - T_{\text{out}})\big]\,dt - E_{\text{margin}}$$
3. **Root Cause of `v5_econp`'s `30.9% >5K` Failure vs. `v4_tight`'s `3.14%`:**  
   Inspection of [`src/sb_ctrl/policies/supervisory.py`](../../src/sb_ctrl/policies/supervisory.py#L1154-L1262) and [`reports/submission_decision.md`](../submission_decision.md#L17-L28) explains the 10× tail blowup on `building_train_1/fairbanks_1` (`-42°C`):
   - `v5_econp` raised `gas_weight_scale` to `0.90` (vs. `0.55` in `v4_tight`) and added `vent_debt_weight = 0.50`, which directly penalized cold-weather AHU airflow (`q_vent_debt`), discouraging full preheat airflow.
   - Simultaneously, `v5_econp` allowed a `12.5–13.0 K` overnight drop (`night_drop_extreme_k = 12.5`) while **capping** preheat lead time at `max_cold_lead_h = 3.0` (`supervisory.py:1245`), leaving `building_train_1` ($\tau = 5.38\text{ h}$) physically unable to recharge its cooled thermal mass in 3 hours.

### 1.4 Actionable Cold-Start Control Guardrails

| Regime / Condition | Optimal Action Rule | Simulator Mechanism Exploited |
| :--- | :--- | :--- |
| **Unocc, $T_{\text{air}}, T_{\text{mass}}$ above recoverable floor** | **All AHUs OFF, HWS OFF** (`discrete = 0`) | Zero `30%` OA loss, zero fan/pump power; saves `26–43%` unocc waste |
| **Unocc, zone/slab hits adaptive recoverable floor** | **Pulse ON** at $T_{\text{dis}} = 308.15\text{ K}$, $T_{\text{hw}} = 346\text{–}350\text{ K}$, heating dampers $d \to 1.0$, lowest coil-matched $P_{\text{stat}}$ | Minimizes total air mass $M_{\text{air}}$ moved & fan power $Q P_{\text{stat}}$ |
| **Morning Warm-Up (`t >= t_occ - t_rec_phys`)** | **Unbounded lead time up to $8\text{ h}$** (never cap at $3\text{ h}$ if $E_{\text{req}}/\dot{Q}_{\text{surplus}} > 3\text{ h}$); disable `vent_debt` penalty whenever $T_z < c_{\text{lo}}$ | Eliminates `>5 K` quadratic knee (`0.048*(dev-5)/K`) |
| **Occupied extreme cold ($T_{\text{mixed}} \le 285\text{ K}$)** | Keep `T_sa_sp = 305 K` (no-op chiller guard), $r = 0.70$, never sub-cool; bias $T_{\text{dis}} \to 308.15\text{ K}$ for lagging zones | Prevents simultaneous cooling + reheat and maximizes $\eta_{\text{AHU}}$ |

### 1.5 Literature Grounding (Task 1)

- **Seem, J. E., Armstrong, P. R., & Hancock, C. E. (1989).** *Algorithms for Predicting Recovery Time from Night Setback*, *ASHRAE Transactions* — foundational adaptive optimum-start models accounting for outdoor temperature and building transient recovery.
- **Braun, J. E. (1990).** *Reducing Energy Costs and Peak Electrical Demand Through Optimal Control of Building Thermal Storage*, *ASHRAE Transactions* — proves how structural thermal mass acts as dynamic storage whose recharge time constrains intermittent setback depth.
- **ASHRAE Standard 90.1 & ASHRAE Guideline 36** — mandates optimum-start controls (`> 10,000 cfm`) and stipulates **closing outdoor-air dampers during Morning Warm-Up (MWU)** plus staged freeze protection; in the competition simulator where $r \le 0.70$ prevents closing OA while running, **discrete AHU OFF/ON pulsing** is the exact analogue of MWU OA lockout.
- **Oldewurtel, F., Parisio, A., Jones, C. N., Gyalistras, D., Gwerder, M., Stauch, V., Lehmann, B., & Morari, M. (2012).** *Use of model predictive control and weather forecasts for energy efficient building climate control*, *Energy and Buildings*, 45, 15–27 — establishes Stochastic MPC with chance constraints to handle recovery uncertainty without worst-case energy bloat.
- **Drgoňa, J., et al. (2020).** *All you need to know about model predictive control for buildings*, *Annual Reviews in Control*, 50, 190–232 ([DOI: 10.1016/j.arcontrol.2020.09.001](https://doi.org/10.1016/j.arcontrol.2020.09.001)) — unified formulation of capacity-constrained, multi-step building MPC under thermal-mass lag.

---

## Part II — True Algorithmic Orthogonality for the 2-Submission Portfolio

### 2.1 Why Our First-Trial Portfolio Was Highly Correlated (Plus the ASHP Detector Bug)

In [`submissions/DESCRIPTION.md`](../../submissions/DESCRIPTION.md#L8-L28) and [`reports/submission_decision.md`](../submission_decision.md#L7-L26):
- Slot A (`v4_tight`, `0.01032` Public LB) and Slot B (`v5_econp`, `0.01046` Public LB) share ~85% of their codebase: both are **1-step delay-compensated greedy supervisory solvers** sharing the same occupancy standby trigger, same structural AHU/HWS gating heuristics, and same single-step candidate evaluation.
- Under Kaggle's $\min(\text{Score}_A, \text{Score}_B)$ selection rule, if $\text{Score}_A = \mu_A + \epsilon_A$ and $\text{Score}_B = \mu_B + \epsilon_B$, two controllers sharing 85% of their structure exhibit $\text{Corr}(\epsilon_A, \epsilon_B) \to 1$, yielding almost zero portfolio upside when hidden buildings change plant type, schedules, or thermal-mass dynamics.
- **Observed ASHP Detector Bug in Slot B ([`src/sb_ctrl/observer.py`](../../src/sb_ctrl/observer.py#L416-L425)):**  
  Lines 417–422 declare `self._is_ashp = True` after 3 hits whenever `abs(t_hw_cmd - t_hw_obs_at_cmd) > 2.0` and `abs(t_hw_obs - t_hw_cmd) < 0.15`. Because the boiler tank heats at up to `0.5 K/min` = **`2.5 K` per 5-minute step** ([`COMPETITION_BRIEF.md`](../../COMPETITION_BRIEF.md#L85)), any boiler setpoint step between `2.0 K` and `2.5 K` (or downward drift) satisfies this threshold and **falsely latches `is_ashp = True`** on ordinary gas-boiler buildings.
  - **Fix for Any Plant Detector:** Require **large upward jumps** strictly exceeding the physical boiler ramp limit: `(t_hw_cmd - t_hw_obs_at_cmd) > 4.0` (above `2.5 K/step + sensor noise`) AND `t_hw_obs >= t_hw_cmd - 0.25` after one 5-min step, confirmed across $\ge 2$ positive jump events (plus hysteresis reset if a large positive step later exhibits $\Delta T_{\text{hw}} \le 2.7\text{ K}/\text{step}$).

### 2.2 Evaluating Orthogonal Slot B Architectures

To achieve genuinely **uncorrelated errors** against a physics-first **Slot A (Switched Multi-Step Economic MPC)** across unseen `(K, V)`, plants (boiler vs. ASHP), schedules, and extreme climates, we compare three distinct Slot B families grounded in building-control literature:

| Dimension | Candidate B1: **Offline-Distilled Bipartite Set/Graph NN + Minimal Physics Shield** | Candidate B2: **Chance-Constrained Stochastic MPC / Dynamic Programming** | Candidate B3: **Pure End-to-End Model-Free RL (PPO/SAC) over Set/Graph** |
| :--- | :--- | :--- | :--- |
| **Algorithmic Paradigm** | Imitation / **Differentiable Predictive Control (DPC)** or **DAgger** from offline multi-step MILP/DP oracle | Online multi-step scenario-tree optimization with probabilistic comfort constraints | Model-free value/policy optimization from environment rollouts |
| **Orthogonality vs. Slot A MPC** | **Highest** — zero reliance on online 2R2C/UA ID, no handcrafted preheat rules, direct end-to-end mapping | **Low–Moderate** — still relies on 2R2C/UA system ID and parametric thermal assumptions | **High**, but unstable under distribution shift |
| **Zero-Shot `(K, V)` Transfer** | **Native** via permutation-invariant **Bipartite Zone $\leftrightarrow$ AHU $\leftrightarrow$ HWS Graph / DeepSets / Set-Transformer** | Native via per-building online optimization | Native if using Set/Graph encoder, but poor sample generalization |
| **Extreme-Cold Tail Risk** | **Controlled** by thin model-agnostic **Control-Barrier Shield** (`arXiv:2208.02319`) | Controlled if disturbance uncertainty is well-calibrated | **Severe** — notorious `>5 K` tail blowups on unseen `-42°C` / heavy-mass buildings |
| **Kaggle CPU Latency (`(K=12, V=120)`)** | **`< 1.5 ms/step`** (pure NumPy matrix ops, no PyTorch needed at inference) | **`5–30+ ms/step`** unless heavily move-blocked/approximated (risks 9h cap) | `< 1.5 ms/step` |

### 2.3 Recommended Portfolio Pairing (Slot A + Slot B)

- **Slot A — Physics-First Switched Multi-Step Economic MPC (`O(V + K)` Move-Blocked):**  
  Exploits exact physics equations, 2R2C + UA online system ID, discrete AHU/HWS pulsing, capacity-bounded night setback (Part I), and the fixed `> 4.0 K` ASHP detector.
  - *Where Slot A excels:* Novel physical constants, extreme `-42°C` capacity bounds, unusual plant limits, and zero-shot physics invariants.
  - *Where Slot A can err:* Poor early-episode `tau`/`UA` identification, unmodeled stochastic convection / non-linear slab dynamics, or rigid schedule assumptions (e.g., unusual holiday/partial-occupancy patterns).
- **Slot B — Offline-Distilled Bipartite Set/Graph Policy + Minimal Comfort Shield (Pure NumPy):**  
  1. **Topology-Invariant Architecture:** Represent each building as a hierarchical bipartite graph:
     - **Zone nodes** $\mathbf{z}_v$ (temp, heating/cooling setpoints, static area/exposure priors from `zone_map.npy` / `floor_plan.npy`, short history EMA) $\to$ shared Zone MLP $\to$ **permutation-invariant pooling** (mean + max + attention pooling) to each parent **AHU node** $\mathbf{a}_k$.
     - **AHU nodes** (mixed/OA/SA temps, static pressure, cooling requests, pooled zone states) $\to$ AHU MLP $\to$ pooled to global **HWS / Building context node** $\mathbf{h}$ (water temp, $\Delta P$, `hod`/`dow` sin/cos, `comfort_mode_soon`, occupancy rate).
     - Top-down broadcast $(\mathbf{h}, \mathbf{a}_k, \mathbf{z}_v)$ outputs per-AHU `[discrete_on, T_sa_sp, P_stat, r]`, HWS `[discrete_on, T_hw, dP]`, and per-VAV `[damper, reheat_valve]`.
  2. **Training Paradigm (DAgger + Differentiable Predictive Control, Drgoňa et al. `arXiv:2011.03699`, `arXiv:2107.11843`):**  
     Train offline on `run_floor_generator.py` + `run_scenario_generator.py` across randomized `(K, V)`, all 4 envelope templates (`light_steel_frame`, `curtain_wall`, `medium_concrete`, `heavy_masonry`), randomized schedules, and **both boiler and ASHP dynamics** using an unconstrained multi-step trajectory-optimization oracle (on HPC `sbatch`) + DAgger rollouts.
  3. **Minimal Physics Safety Shield (Shaw Cortez, Drgoňa et al., `arXiv:2208.02319`):**  
     Keep the shield intentionally **thin and model-agnostic** so Slot B preserves orthogonality while eliminating catastrophic `>5 K` tails:
     - Hard `T_sa_sp = 305 K` when $T_{\text{mixed}} \le 285\text{ K}$ (no-op chiller protection),
     - Anti-simultaneous cooling + reheat interlock,
     - Emergency `>5 K` floor override when any occupied or soon-occupied zone approaches `c_lo - 4.0 K`.

**Why This Portfolio Decouples Errors:**  
- If the hidden test set contains **ASHPs with subtle dynamics or non-standard occupancy schedules**, Slot B (trained on randomized plants & schedules directly from closed-loop observations without rigid threshold detectors) adapts seamlessly even if Slot A's detector or schedule prior misfires.
- If the hidden test set contains **extreme out-of-distribution envelope parameters or `-42°C` capacity cliffs**, Slot A's exact algebraic coil/UA physics remains exact where neural weights extrapolate.

### 2.4 Literature Grounding (Task 2)

- **Goldfeder, J., & Sipple, J. / Google `sbsim` (`arXiv:2410.03756`)** — *The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability* — introduces the exact `sbsim` benchmark and highlights cross-building zero-shot generalization failure of single-building RL.
- **The Smart Buildings Challenge (`arXiv:2610.18511`, [smart-buildings-2026.github.io](https://smart-buildings-2026.github.io/))** — *The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale* — explicitly defines the NeurIPS 2026 objective as generalizable foundation/transferable policies across unseen `(K, V)`, layouts, materials, and climates.
- **Drgoňa, J., Tuor, A., & Vrabie, D. (`arXiv:2011.03699`, `arXiv:2107.11843`)** — *Differentiable Predictive Control (DPC)* — learns explicit neural control policies offline directly from economic MPC losses through differentiable building models, scaling linearly vs. exponential explicit MPC.
- **Shaw Cortez, W., Drgoňa, J., et al. (`arXiv:2208.02319`)** — *Differentiable Predictive Control with Safety Guarantees: A Control Barrier Function Approach* — formalizes wrapping learned policies in lightweight safety/comfort barrier shields.
- **Generalized Behavioral Cloning for Building Control (`arXiv:2103.12319`)** — demonstrates **DAgger-based MPC distillation** with constraint-informed parameter grouping and reverse-time RNNs for cross-building, cross-weather, cross-tariff zero-shot transfer.

---

## Part III — NeurIPS 2026 Paper Track ($15,000 Track) Winning Blueprint

### 3.1 Verified Competition Paper Track Rules & Judging Criteria

From [`smart-buildings-2026.github.io`](https://smart-buildings-2026.github.io/) and competition announcements:
- **Prize Structure:** `$15,000` Paper Track via **OpenReview** alongside the `$25,000` Kaggle leaderboard. Round 1 Poster awards closed Nov 13, 2026; **Round 2 Final Paper Awards are due January 15, 2027** (`$3,000` 1st, `$1,750` 2nd, `$750` 3rd, `$500` 4th–12th).
- **Explicit Judging Criteria:** Reviewers evaluate papers—*independently of raw leaderboard tie-breaks*—on:
  1. **Methodological Quality & Novelty:** Principled solutions to zero-shot transfer across arbitrary floorplans, `(K, V)` graphs, materials, plants, and hybrid continuous+discrete action spaces.
  2. **Clarity & Reproducibility:** Rigorous exposition, transparent diagnostics, and reproducible code/configs.
  3. **Alignment with Challenge Goals:** Insights that advance generalizable real-world building foundation models / scalable HVAC control rather than brittle building-specific tuning.

### 3.2 Lessons from Winning NeurIPS Competition Papers (CityLearn & L2RPN)

Synthesizing verified NeurIPS Competition Track proceedings and winning papers:
- **CityLearn Challenges (Nweye et al., NeurIPS 2022, PMLR Vol. 220, pp. 85–103; CityLearn v2 `arXiv:2405.03848`; 2023 Winner CHESCA by Garmendia, Morri, Cappart, & Le Cadre, ECAI):**
  - *What won attention:* Clean hierarchical decomposition (building-level vs. community coordinator), **full-information MPC oracle upper/lower bounds** quantifying exact percentage of theoretical headroom recovered, and **module-by-module ablation tables** proving what each design choice contributes over RBC and pure RL.
  - *Key CityLearn 2022 lesson:* Top RL submissions still struggled with distribution shift onto unseen building clusters/weather unless paired with strong state normalization, forecasting features, and structural priors.
- **L2RPN Challenges (Marot et al., NeurIPS 2020, PMLR Vol. 133, pp. 112–132, `arXiv:2103.03104`; Yoon, Hong, Lee, & Kim, ICLR 2021 *Semi-Markov Afterstate Actor-Critic*; Dorfer et al., *AlphaZero Topology Optimization*, L2RPN 2022):**
  - *What won attention:* Rather than treating episode reward as a black box, top L2RPN papers construct an explicit **Failure-Mode Taxonomy** (cascading thermal overloads, islanding, combinatorial paralysis), contrast **myopic reactive baselines vs. look-ahead/afterstate planning**, and benchmark directly against foresight oracles under stress contingencies.

### 3.3 Winning Paper Blueprint for OpenReview (Due Jan 15, 2027)

**Proposed Paper Framing:**  
Do not write a "Kaggle trick list." Frame the paper as a principled study of **topology-invariant, physics-informed zero-shot HVAC control across extreme thermal regimes**, anchored by five concrete scientific contributions:

1. **True Multi-Step + Discrete-Cycling Oracle Lower Bounds (Fixing Our Current `oracle_bound.json` Gap):**  
   In [`reports/oracle_bound.json`](../oracle_bound.json#L19-L28), our earlier `v5_oracle` only improved `0.08%` over `supervisory_v5` because it retained the 1-step `v5` control law. For the Paper Track, compute a **true foresight trajectory-optimization lower bound** (multi-step receding/full-horizon solver optimizing discrete AHU/HWS ON/OFF + continuous setpoints with exact weather and occupancy) on a representative 6-scenario slice (`atlanta`, `denver`, `fairbanks`, `minneapolis`, `phoenix`, `singapore` across light/medium/heavy mass). Decompose the remaining score gap into:
   - *(a)* Discrete ON/OFF pulsing vs. continuous minimum-flow floor,
   - *(b)* Multi-step thermal-mass & TOU arbitrage,
   - *(c)* Weather/occupancy foresight vs. causal estimation,
   - *(d)* Irreducible thermodynamic loss under `r <= 0.70` and `308.15 K` discharge limits.

2. **Systematic Cross-Topology, Cross-Material, Cross-Plant & Cross-Climate Ablations:**  
   Report normalized MAE, `CVaR20`, `% >5 K`, `worstK`, and energy/carbon split `(0.6p, 0.2c, 0.2e)` across:
   - **Splits:** `tune-15`, held-out `conf-15`, unseen-geometry `audit-18`, unseen `minneapolis` climate, and procedural stress tests (`light_steel_frame`, `curtain_wall`, `heavy_masonry`, synthetic ASHP, shifted occupancy schedules).
   - **Ablations:** (i) Baseline `pid_water`, (ii) No occupancy zero-offset self-calibration (`c in {0, 125}` bug diagnosis), (iii) No discrete AHU/HWS shutdown, (iv) Fixed vs. capacity-bounded setback, (v) 1-step greedy vs. multi-step switched MPC (Slot A), (vi) Pure neural Set/Graph policy vs. Shielded Distilled Set/Graph policy (Slot B).

3. **Quantitative Failure-Mode Taxonomy (L2RPN-Style Diagnostic Rigor):**  
   Present a crisp taxonomy of physical failure modes observed in commercial HVAC generalization:
   - **F1 — Sub-Arctic OA Preheat & Discharge Saturation (`T_mixed <= 285 K`, `308.15 K` cap):** Quantify the $\eta_{\text{AHU}} = 42.9\%$ efficiency ceiling and show why `vent_debt` + capped `3 h` recovery caused `30.9% >5 K` in `v5_econp` vs. `3.14%` (and `< 1%` target with unbounded capacity-aware setback) in `building_train_1/fairbanks_1`.
   - **F2 — Simultaneous Cooling & Reheat:** Quantify the `14–52 kW` gas waste of `pid_water` in `singapore`/`phoenix` (`COMPETITION_BRIEF.md` §4–5) eliminated by coil-coupled AHU reset + HWS shutdown.
   - **F3 — Observation Normalization & Occupancy Offset Traps:** Document the exact `ahs_ahu_k_*` fallthrough to native units and the `evaluate.py`/`gateway.py` `_occupancy_normalization_constant` vs. `occupancy_normalization_constant` mismatch, proving causal zero-offset invariance across `c in {0, 125}`.
   - **F4 — Plant Identification False Latching:** Document how boiler `0.5 K/min` ramp (`2.5 K/step`) overlaps naive `> 2.0 K` ASHP step detectors (`observer.py:418`) and validate the `> 4.0 K` physical ramp-ceiling test.

4. **Asymptotic `O(V + K)` Scaling & Edge-Deployment Proof:**  
   Prove analytically and empirically that policy inference scales linearly in zones $V$ and AHUs $K$—**completely independent** of the underlying `123k–293k` finite-difference PDE control volumes—measuring per-step wall-clock latency from `(K=1, V=1)` through `(K=12, V=120)` (`1.15–1.76 ms/step`, `<= 3%` of simulator step time) and full gateway bit/numerical parity (`abs_diff < 1e-10`) inside Kaggle's 9-hour offline CPU constraint.

5. **Open-Source Reproducibility Package:**  
   Provide deterministic seeds, standalone NumPy/SciPy policy code (no external internet/weights), procedural building stress-suite scripts, and exact reproduction commands so reviewers can verify every table and figure end-to-end.

---

## Verified References & Sources

### External Literature & Competition Docs
1. **The Smart Buildings Challenge (NeurIPS 2026)** — Official competition portal & Paper Track rules: [https://smart-buildings-2026.github.io/](https://smart-buildings-2026.github.io/) and `arXiv:2610.18511` (*The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale*).
2. **Goldfeder, J., Sipple, J., et al. (`sbsim`)** — *The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability*, `arXiv:2410.03756`.
3. **Seem, J. E., Armstrong, P. R., & Hancock, C. E. (1989)** — *Algorithms for Predicting Recovery Time from Night Setback*, *ASHRAE Transactions*.
4. **Braun, J. E. (1990)** — *Reducing Energy Costs and Peak Electrical Demand Through Optimal Control of Building Thermal Storage*, *ASHRAE Transactions*.
5. **ASHRAE Guideline 36 / ASHRAE Standard 90.1** — High-Performance Sequences of Operation for HVAC Systems (Morning Warm-Up OA lockout & staged freeze protection; optimum start controls).
6. **Oldewurtel, F., Parisio, A., Jones, C. N., Gyalistras, D., Gwerder, M., Stauch, V., Lehmann, B., & Morari, M. (2012)** — *Use of model predictive control and weather forecasts for energy efficient building climate control*, *Energy and Buildings*, 45, 15–27.
7. **Drgoňa, J., Arroyo, J., Cupeiro Figueroa, I., Blum, D., Arendt, K., Kim, D., Ollé, E. P., Oravec, J., Wetter, M., Vrabie, D. L., & Helsen, L. (2020)** — *All you need to know about model predictive control for buildings*, *Annual Reviews in Control*, 50, 190–232 ([DOI: 10.1016/j.arcontrol.2020.09.001](https://doi.org/10.1016/j.arcontrol.2020.09.001)).
8. **Drgoňa, J., Tuor, A., & Vrabie, D. (2020/2021)** — *Deep Learning Alternative to Explicit Model Predictive Control for Unknown Nonlinear Systems* (`arXiv:2011.03699`) & *Deep Learning Explicit Differentiable Predictive Control Laws for Buildings* (`arXiv:2107.11843`).
9. **Shaw Cortez, W., Drgoňa, J., et al. (2022)** — *Differentiable Predictive Control with Safety Guarantees: A Control Barrier Function Approach*, `arXiv:2208.02319`.
10. **Generalized Behavioral Cloning for Building Control (2021)** — *Generalized Reinforcement Learning for Building Control using Behavioral Cloning* (DAgger + CIPG + RT-RNN), `arXiv:2103.12319`.
11. **Nweye, K., Nagy, Z., Mohanty, S., et al. (2022/2024)** — *The CityLearn Challenge 2022: Overview, Results, and Lessons Learned*, *PMLR* Vol. 220, pp. 85–103; *CityLearn v2*, `arXiv:2405.03848`.
12. **Garmendia, A. I., Morri, F., Cappart, Q., & Le Cadre, H. (2023)** — *Winning the 2023 CityLearn Challenge: A Community-Based Hierarchical Energy Systems Coordination Algorithm (CHESCA)*, ECAI.
13. **Marot, A., Donnot, B., Dulac-Arnold, G., et al. (2021)** — *Learning to run a Power Network Challenge: a Retrospective Analysis*, *PMLR* Vol. 133, pp. 112–132, `arXiv:2103.03104`.
14. **Yoon, D., Hong, S., Lee, B.-J., & Kim, K.-E. (2021)** — *Winning the L2RPN Challenge: Power Grid Management via Semi-Markov Afterstate Actor-Critic*, *ICLR 2021*.
15. **Dorfer, M., et al. (2022)** — *Power Grid Congestion Management via Topology Optimization with AlphaZero* (L2RPN WCCI 2022).

### Verified Local Workspace Files
- [`COMPETITION_BRIEF.md`](../../COMPETITION_BRIEF.md)
- [`submissions/DESCRIPTION.md`](../../submissions/DESCRIPTION.md)
- [`reports/submission_decision.md`](../submission_decision.md)
- [`reports/oracle_bound.json`](../oracle_bound.json)
- [`src/sb_ctrl/policies/supervisory.py`](../../src/sb_ctrl/policies/supervisory.py)
- [`src/sb_ctrl/observer.py`](../../src/sb_ctrl/observer.py)
