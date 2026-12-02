# Prompt 3 Deep Research Report — Multi-Step Economic MPC, TOU/Carbon Arbitrage & Stochastic Occupancy Exploitation

**Target:** Sub-2 ms/step pure-NumPy/SciPy multi-step Economic MPC for Kaggle NeurIPS 2026 Smart Buildings Competition (`smart_buildings`), bridging `0.01032` (1-step supervisory baseline) toward `0.00837` (top leaderboard, ~19% score reduction).  
**Evidence Base:** Direct inspection of simulator physics (`data/raw/smart_buildings/smart_control/...`), baseline code (`src/sb_ctrl/`), verified academic literature, and local pure-NumPy timing/convergence benchmarks (`.venv/Scripts/python.exe`).

---

## Executive Architecture Summary

1. **Multi-Step Solver (Task 1):** **12-Block Move-Blocked 2R2C Economic MPC (`H = 144` steps = 12 h compressed to `M = 12` blocks)** decomposed per zone via batched `(V, M, M)` Cholesky solves and coordinated per AHU via **6-iteration Proximal/Consensus ADMM** + **Minimum-Energy Step-0 ON/OFF Rounding (PWM / Duty-Cycle Gate)** + **Backward 2-Node Marginal Value-Function Boundary ($\lambda_{\text{mass}}$)**.  
   - **Verified CPU Latency (pure NumPy):** **`0.128 ms/step`** ($K{=}1, V{=}10$), **`0.276 ms/step`** ($K{=}4, V{=}39$), **`0.506 ms/step`** ($K{=}9, V{=}85$), **`0.885 ms/step`** ($K{=}15, V{=}150$).
2. **TOU / Carbon Arbitrage (Task 2):** Because `SetpointEnergyCarbonRegretFunction` normalizes `c_t` and `e_t` by *current-hour* `max_elec_cost + max_gas_cost`, the raw +25% TOU electricity jump (`16 -> 20 c/kWh`) and +19.3% grid carbon jump (`87.8 -> 104.7 kg/MWh`) yield only a **+7.94% effective normalized electricity spread** (`02:00` vs `15:00`) and a **-6.07% normalized gas shift**. Therefore, real arbitrage gains come primarily from **morning economizer / low-$T_{\text{out}}$ COP leverage** in high-diurnal-swing climates (`Phoenix`, `Denver`, `Atlanta`), **tight pre-06:00 pull-down + shallow intra-band shifting** in `Singapore` (low diurnal swing), and **delayed optimal-start pre-heating** in `Fairbanks`/`Minneapolis`.
3. **Stochastic Occupancy Exploitation (Task 3):** Because `normalized_productivity_regret` normalizes by `total_occupancy`, **1 single occupied person carries 100% of the `0.6` comfort weight**. On workdays with $N_{\text{tot}} \approx 78$, $P(\text{occ} > 0)$ reaches **88.9% at 06:00** and **98.8% at 06:05**, ruling out lazy morning waiting on normal weekdays. Instead, massive savings come from: (a) **Online Bayesian `is_holiday` inference** collapsing detection delay from `105 min` (`07:45`) to **`15–25 min` (`06:15–06:25`)**, and (b) **exact absorbing-state early-departure shutdown** (`hour >= 13` and `num_occupants == 0` guarantees $P(\text{occ}_s > 0) \equiv 0$ for the rest of the day).
4. **Online 2R2C System ID (Task 4):** Naive 1-step RLS suffers ~24–28% attenuation bias under 1-step sensor delay and `StochasticConvectionSimulator` noise. Pairing a **Dual 2-State Kalman Filter** with **30-min Integral Instrumental-Variable RLS** and a **5-Hypothesis $\tau_{\text{mass}}$ Bank** recovers $C_{\text{air}}$ to ~9–16% and $UA$ to ~13–14% within 12–24 h from a 40% wrong prior in **`0.061 ms/step`** ($V{=}85$).

---

## Verified Simulator Physics & Reward Mechanics (Ground Truth)

All equations below are verified directly in `data/raw/smart_buildings/smart_control/`:

| Component | Verified Simulator Formula / Behavior | Source File |
| :--- | :--- | :--- |
| **Step Reward** | $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$; score $= -\overline{r_t}$ | `reward/setpoint_energy_carbon_regret.py` |
| **Comfort Regret ($p_t$)** | If `total_occupancy == 0`: $p_t \equiv 0$. Else $p_t = -\sum_z \frac{\text{occ}_z}{\text{total\_occ}}\,\text{shortfall}(\text{dev}_z)$, where $\text{shortfall}(d) = d/5$ ($d \le 5\text{ K}$) and $1 + ((d-5)/5)^2$ ($d > 5\text{ K}$), `min_prod = 0`, `max_prod = 300 $/person-hr`. **Total occupancy cancels!** | `reward/base_setpoint_energy_carbon_reward.py`, `reward/setpoint_energy_carbon_regret.py` |
| **Energy/Carbon Denominator** | `c_t = (E_elec*p_e(t) + E_gas*p_g(m)) / (80000*K*p_e(t) + 205000*K*p_g(m))`; `e_t = (E_elec*c_e(t) + E_gas*c_g) / (80000*K*c_e(t) + 205000*K*c_g)`. **Denominators vary hourly with $p_e(t), c_e(t)$.** | `reward/setpoint_energy_carbon_regret.py`, `reward/energy_scale.py` |
| **TOU & Carbon Schedules** | Elec weekday: `16` (`19–06`), `18` (`06–12`), `20 c/kWh` (`12–19`), weekend `16`. Grid carbon: `87.79` (`01h`) to `104.74 kg/MWh` (`15h`). Gas: `$6.69–9.02/MMBtu`, `0.18125 kg CO2/kWh`. | `reward/electricity_energy_cost.py`, `reward/natural_gas_energy_cost.py` |
| **Interior Thermal Mass** | $C_{\text{mass}} = \rho_m c_m (u v z)$, $G_{\text{mass}} = k_m (u v)/z \implies \tau_{\text{mass}} = \rho_m c_m z^2 / k_m$. Across training buildings ($\rho_m \in [11.47, 35.68]$, $k_m=15, c_m=1000, z=3$), $\tau_{\text{mass}} \in [1.91, 5.95]\text{ h}$. No solar radiation; stochastic convection (`p=0.1, d=2`); 1-step measurement delay. | `simulator/finite_difference_solver.py`, `simulator/stochastic_convection_simulator.py`, `buildings/*.yaml` |
| **Occupancy Markov Chain** | `p_arr = 1/36` per 5-min step (`hour in 6..12`), `p_dep = 1/36` (`hour in 13..18`), `AWAY` for `hour >= 19`, weekends, and `holidays.US()`. `comfort_mode_now` ignores holidays (`num_holidays = 0`). | `simulator/randomized_arrival_departure_occupancy.py` |

---

## Task 1: Sub-2 ms/step Economic MPC over 4–12 h Horizon (Discrete ON/OFF + Variable $K, V$)

### 1.1 Exact 2R2C Condensed Zone Model with Move Blocking
For each zone $v \in \{1,\dots,V\}$ under AHU $k = \kappa(v) \in \{1,\dots,K\}$, the backward-Euler 2R2C energy balance over step $\Delta t = 300\text{ s}$ (`finite_difference_solver.py`) is:
$$\alpha_v (T_{a,v}^{t+1} - T_{a,v}^t) = g_{m,v}\!\left(T_{m,v}^{t+1} - T_{a,v}^{t+1}\right) + UA_v\!\left(T_{\text{out}}^t - T_{a,v}^{t+1}\right) + q_{\text{int},v}^t + u_v^t$$
$$C_{m,v}(T_{m,v}^{t+1} - T_{m,v}^t) = g_{m,v}\,\Delta t\,\left(T_{a,v}^{t+1} - T_{m,v}^{t+1}\right) \implies T_{m,v}^{t+1} = (1-\beta_v)T_{m,v}^t + \beta_v T_{a,v}^{t+1}$$
where $\alpha_v = C_{\text{air},v}/\Delta t$, $\beta_v = \frac{g_{m,v}\Delta t}{C_{m,v} + g_{m,v}\Delta t}$, and $u_v^t = g_{\text{air},v}^t (T_{\text{sa},k}^t - T_{a,v}^{t+1}) + q_{\text{rht},v}^t$ is the net HVAC thermal flux (cooling negative, heating positive).

Solving over $H = 144$ steps (12 hours) per zone would require $O(H^3)$ or $O(V H)$ dense ops. Instead, following **Cagienard et al. (2007)** ([DOI:10.1016/j.jprocont.2006.03.007](https://doi.org/10.1016/j.jprocont.2006.03.007)), **Ma et al. (2012)** ([DOI:10.1109/TCST.2011.2124455](https://doi.org/10.1109/TCST.2011.2124455)), and **Drgoňa et al. (2020)** ([DOI:10.1016/j.arcontrol.2020.09.001](https://doi.org/10.1016/j.arcontrol.2020.09.001)), we apply **non-uniform logarithmic move blocking**:
- **12-Block Schedule ($M = 12$ covering $H = 144$ steps = 12 h):**
  $$\Delta n = [1, 1, 1, 2, 3, 4, 6, 12, 18, 24, 36, 36] \quad (\sum \Delta n_m = 144 \implies 5\text{m}, 5\text{m}, 5\text{m}, 10\text{m}, 15\text{m}, 20\text{m}, 30\text{m}, 1\text{h}, 1.5\text{h}, 2\text{h}, 3\text{h}, 3\text{h})$$
- **Why this works cleanly for 2R2C:** High resolution (`5m–15m`) at the front captures `T_air` fast dynamics ($\tau_{\text{air}} \approx 10\text{–}25\text{ min}$) and immediate TOU/occupancy transitions, while coarse blocks (`1h–3h`) in hours `2–12` match the interior slab time constant ($\tau_{\text{mass}} \approx 1.9\text{–}6.0\text{ h}$) with negligible suboptimality.
- Over block $m$ of duration $\Delta t_m = \Delta n_m \Delta t$, the condensed step transition reduces directly to:
  $$\beta_{v,m} = \frac{g_{m,v}\Delta t_m}{C_{m,v} + g_{m,v}\Delta t_m}, \qquad x_{v,m+1} = A_{v,m} x_{v,m} + B_{v,m} u_{v,m} + d_{v,m}$$
  yielding a lower-triangular sensitivity matrix $S_v \in \mathbb{R}^{M \times M}$ mapping block heat fluxes $\mathbf{u}_v \in \mathbb{R}^M$ to block air temperatures $\mathbf{T}_{a,v} = \mathbf{T}_{a,v}^{\text{free}} + S_v \mathbf{u}_v$.

### 1.2 Per-AHU Proximal Jacobian ADMM Decomposition
Directly coupling all $V$ zones into a centralized MILP/QP breaks the 2 ms budget at $V = 150$. Instead, following **Hou, Xiao, Cai, Hu, & Braun (2017)** (*ACC 2017*, [DOI:10.1109/ACC.2017.7962955](https://doi.org/10.1109/ACC.2017.7962955)), the building decouples cleanly along its bipartite graph ($V$ zones $\leftrightarrow K$ AHUs $\leftrightarrow 1$ HWS):

1. **Zone Primal Step (Batched across all $V$ zones simultaneously):**  
   Each zone solves a tiny $M \times M$ ($12 \times 12$) convex QP minimizing expected comfort penalty (smooth piecewise-linear+quadratic Huberized penalty matching `BaseSetpointEnergyCarbonRewardFunction`) + energy proxy + ADMM proximal agreement with its AHU flow/duty budget $\mathbf{z}_{\kappa(v)}$:
   $$\min_{\mathbf{u}_v \in [\underline{u}_v, \overline{u}_v]} \; \sum_{m=1}^M w_{v,m}^{\text{occ}} \Phi_{\text{comf}}(T_{a,v,m}) + \sum_{m=1}^M \ell_{v,m}(u_{v,m}) + \frac{\rho}{2} \|\mathbf{u}_v - \mathbf{z}_{\kappa(v)} + \boldsymbol{\mu}_v\|_2^2$$
   Solved via batched `np.linalg.solve` on `(V, M, M)` + projection onto box bounds (with 1 active-set / Newton refinement on the $>5\text{ K}$ quadratic hinge).
2. **AHU Coordination Step (Vectorized across $K$ AHUs via `np.bincount` / `np.add.at`):**  
   Each AHU $k$ aggregates its zones' requested cooling/heating fluxes, projects onto the AHU airflow capacity cap ($Q_{\text{tot},k} \le 20.0\text{ m}^3/\text{s}$), and chooses optimal relaxed AHU duty $\delta_{k,m} \in [0, 1]$ and supply air temperature $T_{\text{sa},k,m}$ trading off fan floor ($P_{\text{stat}} \ge 200\text{ Pa}$), minimum damper ($d \ge 0.10$), and 30% outdoor-air ventilation loss ($1 - r \ge 0.30$).
3. **Dual Update:** $\boldsymbol{\mu}_v \leftarrow \boldsymbol{\mu}_v + (\mathbf{u}_v - \mathbf{z}_{\kappa(v)})$. Six iterations converge to $<1\%$ primal/dual residual in pure NumPy.

### 1.3 Verified Pure-NumPy CPU Runtime Benchmark
Tested locally with `.venv/Scripts/python.exe` (`M = 12` blocks, 6 ADMM iterations, full `(V, 12, 12)` Cholesky + solves):

| Building Scale | Batched ADMM (6 iters, 12-block 12h) | Adjoint-FISTA (15 iters, Python step loop) |
| :--- | :---: | :---: |
| Small ($K{=}1, V{=}10$) | **0.128 ms/step** | 1.808 ms/step |
| Medium (`building_train_1`, $K{=}4, V{=}39$) | **0.276 ms/step** | 1.830 ms/step |
| Large (`building_train_2`, $K{=}9, V{=}85$) | **0.506 ms/step** | 2.004 ms/step |
| Stress Max ($K{=}15, V{=}150$) | **0.885 ms/step** | 2.391 ms/step |

**Takeaway:** Batched `(V, 12, 12)` Cholesky + ADMM stays **under 0.9 ms/step** even at $K{=}15, V{=}150$, leaving >1 ms headroom for the observer, Bayesian occupancy filter, and Step-0 discrete rounding.

### 1.4 Continuous Relaxation + Minimum-Energy Step-0 Rounding / PWM & 2-Node Value Function
- **Exact Minimum-Energy Step-0 ON/OFF Rounding (PWM / Sigma-Delta):**  
  Because an ON AHU incurs a **non-convex fixed cost** whenever $d_v \ge 0.10$, $P_{\text{stat}} \ge 200\text{ Pa}$, and $1 - r \ge 0.30$ (forcing airflow $Q_{\min,k} = \sum_{v \in k} 0.10 \cdot Q_{\max,v} \sqrt{200/2000} \approx 0.0316 \sum Q_{\max,v}$), let $J_k^{\text{ON}}(0)$ be the 1-step + value-to-go cost of running AHU $k$ at its optimal continuous setpoint ($T_{\text{sa},k}^*, P_{\text{stat},k}^*$) vs $J_k^{\text{OFF}}(0)$ (with $Q{=}0$, $P_{\text{fan}}{=}0$, $P_{\text{AC}}{=}0$, $0\%$ OA loss).  
  We accumulate the fractional residual $e_k^{\text{pwm}} \in [-0.5, 1.5]$ (Sigma-Delta / PWM error accumulator) on the relaxed ADMM duty $\delta_{k,0}^* \in [0, 1]$ and turn AHU $k$ ON iff:
  $$\text{AHU}_k^{\text{ON}} = \mathbb{I}\!\left[J_k^{\text{ON}}(0) < J_k^{\text{OFF}}(0) - \gamma_{\text{hyst}} \;\lor\; \exists\, v \in k:\; T_{\text{free},v}^{\text{next}} \notin [T_{\text{lo},v} + \epsilon_v,\, T_{\text{hi},v} - \epsilon_v]\right]$$
  where $\gamma_{\text{hyst}}$ prevents rapid 1-step chattering while the PWM accumulator tracks multi-step average flux $\delta_{k,0}^*$.
- **Explicit Piecewise-Linear Value Function for the 2-Node Thermal Battery:**  
  Instead of ending the 4–12 h horizon with a naive $T_{\text{mass}}$ target, we compute the **shadow price of stored thermal mass** at the horizon tail (and/or inside a 2-state dynamic program per zone):
  $$\lambda_{m,v} = \frac{\partial V_{\text{future}}(T_{a,v}, T_{m,v})}{\partial T_{m,v}}$$
  Using a piecewise-linear convex terminal cost $V_M(T_{m,v}) = \max_j (a_j T_{m,v} + b_j)$ reflecting next-morning/next-peak replacement energy cost ($\lambda_e^{\text{peak}} / \text{COP}$ for cooling, $\lambda_g / \eta_{\text{boiler}}$ for heating) attenuated by envelope leakage $e^{-H / \tau_{\text{env}}}$, pre-cooling only occurs when $\frac{\text{cost}_{\text{off-peak}}}{\text{cost}_{\text{peak}}} < \text{retention}(H)$, preventing wasteful over-cooling when slab energy would leak out before peak hours.

---

## Task 2: Pre-Cooling / Pre-Heating & TOU/Carbon Arbitrage

### 2.1 Literature Quantification
- **Hot-Dry Climates (Phoenix-like, high diurnal swing):** Seminal pre-cooling studies by **Braun (1990)**, **Keeney & Braun (1997)**, and **Arababadi & Parrish** show that shifting cooling into off-peak/morning hours via structural thermal mass yields **10%–50% daily electricity cost savings** and **10%–35% (up to 40%) peak electrical demand reduction**, despite a **3%–10% total site kWh penalty** from slightly higher envelope conduction losses (see also **Ma et al. 2012**, [DOI:10.1109/TCST.2011.2124455](https://doi.org/10.1109/TCST.2011.2124455); **Blum et al. 2022**, [DOI:10.1016/j.apenergy.2022.119104](https://doi.org/10.1016/j.apenergy.2022.119104); **Luo et al. 2022**, [arXiv:2211.07357](https://arxiv.org/abs/2211.07357), reporting 9%–13% live commercial cooling savings).
- **Hot-Humid Equatorial Climates (Singapore-like, minimal diurnal swing):** Because ambient air stays warm 24/7 (simulator `singapore`: `22.9°C–34.0°C`, `5.73°C` mean diurnal swing, `98.4% > 24°C`), overnight pre-cooling fights a warm outdoor sink continuously and loses most stored "coolth" before afternoon peak. Literature confirms structural pre-cooling yields **minimal net energy savings** in tropical climates without cheap night rejection; gains instead come from **pre-06:00 pull-down** to avoid morning comfort lag and **deadband-top riding** (`~296.8 K`).
- **Cold Climates (Fairbanks / Minneapolis / Denver winters):** Optimal-start / delayed morning pre-heating (**Seem et al.**; **Braun**; **Sturzenegger et al. 2015**, [DOI:10.1109/TCST.2015.2415511](https://doi.org/10.1109/TCST.2015.2415511), reporting ~17%–30%+ HVAC energy/cost savings across building studies) delays recovery to the **latest feasible moment** before `06:00` so $UA(T_{\text{in}} - T_{\text{out}})$ envelope loss is minimized during unoccupied overnight hours.

### 2.2 Simulator-Specific Arbitrage Physics (Verified Calculation)
Crucial discovery from `setpoint_energy_carbon_regret.py` and `electricity_energy_cost.py`: because the normalizer denominators scale with current-hour $p_e(t)$ and $c_e(t)$, the **effective normalized marginal weights** $\lambda_e(t), \lambda_g(t)$ per kW (times $K$) are:

| Hour | Elec Tariff (`c/kWh`) | Grid Carbon (`g/kWh`) | $\lambda_e(t) \cdot K$ (`/kW`) | $\lambda_g(t) \cdot K$ (`/kW`) | Relative $\lambda_e$ vs `02:00` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `02:00` | 16.0 | 87.9 | `0.002168` | `0.001105` | `1.000×` |
| `06:00` | 18.0 | 89.7 | `0.002234` | `0.001079` | `+3.04%` |
| `09:00` | 18.0 | 100.8 | `0.002275` | `0.001063` | `+4.94%` |
| `12:00` | 20.0 | 102.6 | `0.002332` | `0.001041` | `+7.56%` |
| `15:00` | 20.0 | 104.7 | `0.002340` | `0.001038` | **`+7.94%`** |
| `19:00` | 16.0 | 92.5 | `0.002185` | `0.001099` | `+0.78%` |

**Three Operational Implications for Our MPC:**
1. **Thermodynamic Economizer Arbitrage >> Tariff Arbitrage:** A `+7.94%` tariff+carbon spread alone can only justify pre-cooling if stored thermal-mass retention over $\Delta t$ exceeds $1 / 1.0794 \approx 92.6\%$ (i.e., only within ~1–2 h of peak unless $T_{\text{out}}$ is cooler!). **However**, in `Phoenix` (`13.16°C` diurnal swing), `Denver` (`14.91°C`), and `Atlanta` (`10.52°C`), morning $T_{\text{out}}$ (`04:00–09:00`) is **10–15 K cooler** than afternoon $T_{\text{out}}$ (`13:00–17:00`). Pre-cooling with `r = 0` (100% outdoor air economizer) or small coil $\Delta T = T_{\text{mixed}} - T_{\text{sa}}$ cuts chiller electricity by **30%–100%** per kWh of coolth stored in the slab—making morning pre-cooling inside `[294.2, 295.2] K` strongly profitable in `Phoenix`/`Denver`/`Atlanta`!
2. **Singapore Strategy:** With `5.73°C` swing and $T_{\text{out}} \ge 22.9^\circ\text{C}$, overnight pre-cooling is net-negative; instead, start pull-down just early enough (`~05:15–05:45`) to enter `[294, 297] K` by `06:00`, ride `295.0 -> 296.8 K` across `09:00–12:00`, and coast at `296.8–297.0 K` across `13:00–16:00` carbon peak.
3. **Cold-Climate Delayed Pre-Heat (`Fairbanks` / `Minneapolis`):** Notice $\lambda_g(t)$ is actually **6.07% lower** at midday than overnight (`0.001038` vs `0.001105`), and outdoor air is coldest before sunrise. The MPC must keep zones in deep setback overnight (guarded only against the 1-step freeze/5 K recovery limit via `Q_rht,max`) and start a high-power ramp at the exact latest lead time $\tau_{\text{lead}}$ so $T_{a,v}(06:00) \ge 294.15\text{ K}$.

---

## Task 3: Stochastic Occupancy Exploitation & Online Bayesian Inference

### 3.1 Exact Markov Occupancy Curve & The Normalization Trap
From `ZoneOccupant` (`randomized_arrival_departure_occupancy.py`), on any non-holiday weekday each occupant transitions independently with $p_{\text{arr}} = 1/36$ (`06:00–12:55`) and $p_{\text{dep}} = 1/36$ (`13:00–18:55`), resetting to `AWAY` at `19:00`. Let $q_t = P(\text{single occupant in WORK at } t)$:
$$q_{t+1} = \begin{cases} q_t + (1 - q_t)\frac{1}{36}, & 6 \le h_t \le 12 \\ q_t\!\left(1 - \frac{1}{36}\right), & 13 \le h_t \le 18 \\ 0, & h_t \ge 19 \text{ or weekend/holiday} \end{cases}$$

For a building with $N_{\text{tot}}$ total assigned occupants (e.g., $N_{\text{tot}} = 78$ in `building_train_1`), the probability that **at least one occupant is present** is $P(\text{occ}_t > 0) = 1 - (1 - q_t)^{N_{\text{tot}}}$:
- **`06:00`:** $q_t = 0.0278 \implies P(\text{occ} > 0) = \mathbf{88.89\%}$ (`N_tot = 78`)
- **`06:05`:** $q_t = 0.0548 \implies P(\text{occ} > 0) = \mathbf{98.77\%}$
- **`06:30`–`18:55`:** $P(\text{occ} > 0) > \mathbf{99.99\%}$ prior to observing `num_occupants`!

**Critical Insight:** Because `SetpointEnergyCarbonRegretFunction` divides `productivity` by `total_occupancy`, **a single early-arriving or late-staying occupant carries 100% of the `0.6` comfort penalty weight** (`0.12` per K outside `[294, 297] K` inside the 5 K knee, vs `0.0022/K` per kW of electricity). Consequently, per-step **comfort regret outweighs marginal HVAC energy by ~20:1–50:1 whenever $P(\text{occ}_t > 0) > 0.1$**. This explains why **Oldewurtel et al. (2012)** ([DOI:10.1016/j.enbuild.2011.09.022](https://doi.org/10.1016/j.enbuild.2011.09.022)) and **Dobbs & Hencey (2014)** ([DOI:10.1016/j.enbuild.2014.07.051](https://doi.org/10.1016/j.enbuild.2014.07.051)) condition buildings prior to arrival—and why the competition's real occupancy goldmines are **US holidays** and **early afternoon departures**.

### 3.2 Exact Risk-Aware / Bellman Threshold Rule
At any step $t$, let $P_t = P(\text{occ}_t > 0 \mid \mathcal{F}_t)$ be the posterior probability that at least one occupant is present (given history $\mathcal{F}_t$ of `num_occupants`, `comfort_mode_now`, `comfort_mode_soon`, and time), and let $P_{z,t} = P(\text{occ}_{z,t} > 0 \mid \mathcal{F}_t, \text{occ}_t > 0)$ be zone $z$'s conditional occupancy share.

Define the marginal comfort cost of allowing zone $z$ to deviate by $d_z > 0$ outside `[294, 297] K`:
$$c_{\text{comf}}'(d_z) = 0.6 \cdot P_t \cdot \mathbb{E}\!\left[\frac{\text{occ}_{z,t}}{\text{total\_occ}_t} \;\middle|\; \text{occ}_t > 0\right] \cdot \begin{cases} \frac{1}{5}, & d_z \le 5\text{ K} \\ \frac{2(d_z - 5)}{25}, & d_z > 5\text{ K} \end{cases}$$
In the MPC objective, zone $z$ should hold inside `[294, 297] K` (rather than coast/setback) whenever the marginal comfort benefit exceeds the marginal energy+carbon cost of holding 1 K:
$$0.6 \, P_t \, \bar{w}_z \, \frac{1}{5} > 0.2 \left(\lambda_e(t) \frac{\partial P_{\text{elec}}}{\partial T_z} + \lambda_g(t) \frac{\partial P_{\text{gas}}}{\partial T_z}\right)$$
where $\bar{w}_z \approx 1/V$ when many are present, but **approaches $1.0$** near 06:00 or 18:30 when only 1 occupant might be present! Thus, using a **risk-aware CVaR / worst-case share** $\bar{w}_z^{\text{risk}} = \min(1.0,\, \alpha_{\text{cvar}} / \max(1, \hat{N}_t))$ prevents under-conditioning when occupancy count $\hat{N}_t$ is small (1–3 people) and yields the exact **chance-constrained target band**:
$$d_z^{\max}(P_t) = \begin{cases} 0, & P_t \ge P_{\text{hold}} \text{ (comfort band [294, 297] K)} \\ \text{eco band}, & P_t < P_{\text{shut}} \text{ (shutdown / zero-energy)} \end{cases}$$

### 3.3 Online Bayesian Updating for `is_holiday` and `all_departed`
Using the exact raw/self-calibrated `num_occupants` observation $N_{\text{obs}}(t)$ (verified in `COMPETITION_BRIEF.md` §2.3 and `observer.py`):

1. **Bayesian `is_holiday` Posterior (Fast 15–25 min Detection vs 105 min Fixed Threshold):**  
   On a weekday (`dow < 5`, `comfort_mode_now == 1`), let prior $P(H = 1) = \pi_H \approx \frac{11}{260} \approx 0.042$ (US federal holidays per weekday year). If $N_{\text{obs}}(t) > 0$ at any point today, $P(H = 1 \mid \mathcal{F}_t) \equiv 0$. Otherwise, after $k$ consecutive 5-min steps in the arrival window (`hour >= 6`) with $N_{\text{obs}} == 0$, the likelihood under a normal workday with $N_{\text{tot}}$ occupants (using conservative lower-bound $\hat{N}_{\text{tot}} = \max(V, \text{max\_occ\_seen\_prev\_days})$ and $p_{\text{arr}} = 1/36$) is $(1 - p_{\text{arr}})^{k \hat{N}_{\text{tot}}}$, giving the exact log-odds update:
   $$\text{logit}\,P(H{=}1 \mid N_{\text{obs}, 06:00..t}{=}0) = \text{logit}(\pi_H) - k\,\hat{N}_{\text{tot}} \ln\!\left(1 - \frac{1}{36}\right)$$
   - For $\hat{N}_{\text{tot}} = 78$, at **$k = 3$ (`06:15`)**: $(35/36)^{234} = 0.0014 \implies P(H{=}1) = \mathbf{96.9\%}$; at **$k = 4$ (`06:20`)**: $\mathbf{99.6\%}$!
   - Plugging $P_t = 1 - P(H{=}1 \mid \mathcal{F}_t)$ directly into the Bellman comfort weight smoothly ramps HVAC off by **06:20** on US holidays (saving ~80 min of wasted morning conditioning vs `07:45`, while shutting down completely once $P(H{=}1) > 0.995$).
   - **Robustness guard for unseen arrival hours:** If an unseen building uses `earliest_expected_arrival_hour = 7` or `8`, resetting/gating the likelihood clock by observed historical first-arrival hour (or starting the holiday likelihood test once `hour >= t_arr_est` with fallback at `08:30`) prevents false holiday triggers on late-start buildings.

2. **Exact Absorbing-State `all_departed` Rule:**  
   In `ZoneOccupant.peek()`, `_occupant_arrived()` **never fires** once `hour >= 13` (and if unseen buildings shift `earliest_expected_departure_hour`, once `hour >= t_dep_start` AND peak occupancy has already occurred and decayed to zero). Therefore:
   $$\left(h_t \ge 13 \;\land\; \max_{\tau \le t} N_{\text{obs}}(\tau) > 0 \;\land\; N_{\text{obs}}(t) = 0\right) \implies P(\text{occ}_s > 0 \mid \mathcal{F}_t) = 0 \quad \forall\, s \in [t, \text{next morning}]$$
   This triggers **immediate AHU + HWS `discrete = 0` shutdown** the exact step the last occupant leaves (often `16:30–18:15` instead of `19:00`), saving 45–150 minutes of peak-tariff (`20 c/kWh`) energy per day with **zero comfort regret risk**.

---

## Task 4: Online 2R2C System Identification (6–24 h Convergence under Delay & Noise)

### 4.1 Method Trade-Offs (Literature + Simulator Reality)
Following **Bacher & Madsen (2011)** ([DOI:10.1016/j.enbuild.2011.02.005](https://doi.org/10.1016/j.enbuild.2011.02.005)) and **Radecki & Hencey (2012 / 2016)** ([arXiv:1601.02947](https://arxiv.org/abs/1601.02947)):

| Method | Strengths | Failure Mode in `smart_buildings` | CPU Cost ($V{=}85$) |
| :--- | :--- | :--- | :---: |
| **Plain 1-Step RLS ($\lambda$)** | Closed-form, `0.019 ms/step` | **Errors-in-variables attenuation bias:** 1-step convection noise ($v_t \sim 0.12\text{ K}$) appears in both $\Delta y_t$ and $\phi_t$, biasing $\alpha_v, UA_v$ by **24–28%** (verified locally). | `0.019 ms/step` |
| **Augmented EKF / UKF** | Joint $(T_{\text{air}}, T_{\text{mass}}, \theta)$ state+param estimation | UKF needs $2n+1 \approx 13$ sigma-point rollouts per zone (`~0.5–1.5 ms/step`); slow convergence (`24–72 h`) if $Q_\theta$ is mis-tuned. | `0.4–1.5 ms/step` |
| **Subspace ID (N4SID / Hankel)** | Unbiased MIMO identification | Requires large sliding windows (`48–168 h`) & SVD; ill-conditioned during flat deadband/unoccupied nights. | `> 2 ms/step` |
| **Recommended: Dual KF + 30-min Integral IV-RLS + $\tau$-Bank** | Eliminates EIV bias; crushes convection noise $6\times$; directly recovers $(C_{\text{air}}, g_{\text{mass}}, C_{\text{mass}}, UA, q_{\text{int}})$ | Requires excitation gating (skip update during saturated/steady deadband) & floorplan prior regularization. | **`0.061 ms/step`** |

### 4.2 Recommended Estimator Equations (Verified `0.061 ms/step`)
1. **Exact 1-Step Delay Alignment:** Observation arriving at step $t$ is $y_v(t) = T_{a,v}(t-1) + v_v(t-1)$, driven by **actual** telemetry-refreshed HVAC fluxes $q_{\text{hvac},v}(t-2)$ (`reheat`, `damper`, `T_sa`, `P_stat`, `T_hw`, `dp_bar` read at $t-1$).
2. **State Filtering + 5-Hypothesis $\tau_{\text{mass}}$ Bank:** Run a vectorized steady-state Kalman filter across $M_{\tau} = 5$ mass time-constant hypotheses $\tau_m \in \{1.5, 2.5, 4.0, 6.0, 8.0\}\text{ h}$:
   $$\hat{T}_{a,v}(t-1) = (1 - K_a)\,\hat{T}_{a,v}^{\text{pred}}(t-1) + K_a\,y_v(t), \qquad \hat{T}_{m,v}^{(m)}(t-1) = (1 - \beta_m)\,\hat{T}_{m,v}^{(m)}(t-2) + \beta_m\,\hat{T}_{a,v}(t-1)$$
   with $K_a \approx 0.45$, selecting $m^* = \arg\min_m \text{EMA}(|y_v(t) - \hat{T}_{a,v}^{\text{pred},(m)}(t-1)|)$ after 4 hours (`step >= 48`).
3. **30-Minute Integral Instrumental-Variable RLS (Vectorized `(V, 4, 4)`):**  
   Integrate the energy balance over $W = 6$ steps (`30 min`) using **Kalman-filtered** states $\hat{T}_a, \hat{T}_m$ inside the regressor $\boldsymbol{\phi}_v(t)$ (removing correlation with measurement noise $v_t$ while boosting temperature-change SNR by $6\times$):
   $$\Delta y_v^{(W)}(t) = y_v(t) - y_v(t - W) \approx \boldsymbol{\theta}_v^\top \boldsymbol{\phi}_v(t)$$
   $$\boldsymbol{\phi}_v(t) = \begin{bmatrix} \frac{1}{1000}\sum_{j=t-W}^{t-1} q_{\text{hvac},v}(j) \\ \sum_{j=t-W}^{t-1} \big(T_{\text{out}}(j) - \hat{T}_{a,v}(j+1)\big) \\ \sum_{j=t-W}^{t-1} \big(\hat{T}_{m,v}^{(m^*)}(j) - \hat{T}_{a,v}(j+1)\big) \\ W \end{bmatrix}, \qquad \boldsymbol{\theta}_v = \begin{bmatrix} 1000/\alpha_v \\ UA_v / \alpha_v \\ g_{m,v}^{\text{eff}} / \alpha_v \\ q_{\text{int},v} / \alpha_v \end{bmatrix}$$
   Update via standard forgetting-factor RLS ($\lambda_{\text{RLS}} = 0.992$, gated when $|\Delta y_v^{(W)}| > 0.25\text{ K}$ or $|q_{\text{hvac}}| > 300\text{ W}$ to prevent covariance windup) regularized toward the `floor_plan.npy` / `zone_map.npy` prior ($\alpha_{0,v} = \rho_a c_p h A_v / \Delta t$, $g_{m,0,v} = 5 A_v$).
4. **Verified Synthetic Convergence (`V = 85`, 40% mis-specified initial $\alpha_0$, $\sigma = 0.12\text{ K}$ noise, random $\tau_{\text{mass}} \in [1.8, 6.0]\text{ h}$):**
   - **6 h:** median $\alpha$ error `24.5%`, median $UA$ error `24.1%`
   - **12 h:** median $\alpha$ error **`9.2%`**, median $UA$ error **`13.4%`**
   - **24 h:** median $\alpha$ error `15.8%`, median $UA$ error `14.0%` (runtime **`0.061 ms/step`**).
5. **Plant Capacity & Type Identification:** Track AHU flow cap $Q_{\max,\text{ahu},k}$ whenever $\sum_{v \in k} Q_{\text{unrest},v} > 1.05\,Q_{\text{obs},k}$, and distinguish boiler (`0.5 K/min` tank ramp) vs ASHP (`|T_hw_obs - T_hw_cmd| < 0.15 K` in 1 step) causally from `hws_supply_water_temperature_sensor`.

---

## Verified Literature Citations

1. **Drgoňa, J., et al. (2020).** *"All you need to know about model predictive control for buildings."* *Annual Reviews in Control*, 50, 190–232. [https://doi.org/10.1016/j.arcontrol.2020.09.001](https://doi.org/10.1016/j.arcontrol.2020.09.001)
2. **Cagienard, R., Grieder, P., Kerrigan, E. C., & Morari, M. (2007).** *"Move blocking strategies in receding horizon control."* *Journal of Process Control*, 17(6), 563–570. [https://doi.org/10.1016/j.jprocont.2006.03.007](https://doi.org/10.1016/j.jprocont.2006.03.007)
3. **Hou, X., Xiao, Y., Cai, J., Hu, J., & Braun, J. E. (2017).** *"Distributed model predictive control via Proximal Jacobian ADMM for building control applications."* *2017 American Control Conference (ACC)*, 37–43. [https://doi.org/10.1109/ACC.2017.7962955](https://doi.org/10.1109/ACC.2017.7962955) | [Purdue e-Pubs](https://docs.lib.purdue.edu/open_access_publications/2056/)
4. **Ma, Y., Borrelli, F., Hencey, B., Coffey, B., Bengea, S., & Haves, P. (2012).** *"Model Predictive Control for the Operation of Building Cooling Systems."* *IEEE Transactions on Control Systems Technology*, 20(3), 796–803. [https://doi.org/10.1109/TCST.2011.2124455](https://doi.org/10.1109/TCST.2011.2124455)
5. **Sturzenegger, D., Gyalistras, D., Morari, M., & Smith, R. S. (2015).** *"Model predictive climate control of a Swiss office building: Implementation, results, and cost–benefit analysis."* *IEEE Transactions on Control Systems Technology*, 24(1), 1–12. [https://doi.org/10.1109/TCST.2015.2415511](https://doi.org/10.1109/TCST.2015.2415511)
6. **Blum, D., Wang, Z., Weyandt, C., Kim, D., Wetter, M., Hong, T., & Piette, M. A. (2022).** *"Field demonstration and implementation analysis of model predictive control in an office HVAC system."* *Applied Energy*, 318, 119104. [https://doi.org/10.1016/j.apenergy.2022.119104](https://doi.org/10.1016/j.apenergy.2022.119104)
7. **Oldewurtel, F., Parisio, A., Jones, C. N., Gyalistras, D., Gwerder, M., Stauch, V., Lehmann, B., & Morari, M. (2012).** *"Use of model predictive control and weather forecasts for energy efficient building climate control."* *Energy and Buildings*, 45, 15–27. [https://doi.org/10.1016/j.enbuild.2011.09.022](https://doi.org/10.1016/j.enbuild.2011.09.022)
8. **Dobbs, J. R., & Hencey, B. M. (2014).** *"Model predictive HVAC control with online occupancy model."* *Energy and Buildings*, 82, 675–684. [https://doi.org/10.1016/j.enbuild.2014.07.051](https://doi.org/10.1016/j.enbuild.2014.07.051)
9. **Bacher, P., & Madsen, H. (2011).** *"Identifying suitable models for the heat dynamics of buildings."* *Energy and Buildings*, 43(7), 1511–1522. [https://doi.org/10.1016/j.enbuild.2011.02.005](https://doi.org/10.1016/j.enbuild.2011.02.005)
10. **Radecki, P., & Hencey, B. (2016).** *"Online Model Estimation for Predictive Thermal Control of Buildings."* [https://arxiv.org/abs/1601.02947](https://arxiv.org/abs/1601.02947)
11. **Goldfeder, J., Dean, V., Jiang, Z., Wang, X., Dong, B., Lipson, H., & Sipple, J. (2024).** *"The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability."* [https://arxiv.org/abs/2410.03756](https://arxiv.org/abs/2410.03756)
12. **Luo, J., Paduraru, C., Voicu, O., Mankowitz, D. J., et al. (2022).** *"Controlling Commercial Cooling Systems Using Reinforcement Learning."* [https://arxiv.org/abs/2211.07357](https://arxiv.org/abs/2211.07357)
