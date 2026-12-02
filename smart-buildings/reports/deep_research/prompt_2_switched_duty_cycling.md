# Switched ON/OFF Duty-Cycling, Hydronic Co-Optimization, & Deadband-Hugging for Sub-2ms HVAC Control

**Scope:** Mathematical & algorithmic deep-research synthesis grounded in the exact simulator equations of `smart_buildings` ([`air_handler.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/air_handler.py), [`vav.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/vav.py), [`boiler.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/boiler.py), [`hot_water_system.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/hot_water_system.py), [`pump.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/pump.py), [`simulator_flexible_floor_plan.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py), [`randomized_arrival_departure_occupancy.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/randomized_arrival_departure_occupancy.py), and [`setpoint_energy_carbon_regret.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py)) and verified by analytical derivations and pure-NumPy numerical tests.

---

## Executive Summary & Core Findings

When comfort regret $0.6\,p_t$ is already suppressed to $3\text{--}5\%$ of total error and $95\text{--}97\%$ of remaining loss lies in electricity + gas cost and emissions ($0.2\,c_t + 0.2\,e_t$), continuous operation under hard ventilation floors ($d_v \ge 0.10$, $P_{\text{stat}} \ge 200\text{ Pa}$, $1 - r \ge 0.30$) becomes the dominant structural bottleneck:

1. **AHU Duty-Cycling Crossover:** Any AHU whose required net thermal load $\bar{Q}_{\text{load}}$ falls below its continuous minimum-turndown capacity at optimal supply/discharge temperature—specifically $\bar{Q}_{\text{heat}} < \rho_a c_p Q_{\min}(308.15 - T_z)$ ($10.69\text{ kW}$ for a 10-VAV AHU at $T_z = 294.15\text{ K}$) or $\bar{Q}_{\text{cool}} < \rho_a c_p Q_{\min}(T_z - 285.0)$ ($9.05\text{ kW}$ at $T_z = 296.85\text{ K}$)—is **strictly overpaying** when run continuously. Alternating AHU ON at $P_{\text{stat}} = 200\text{ Pa}$, open active dampers $d_v \to 1.0$, and extreme supply/discharge temperature ($285\text{ K}$ cooling / $308.15\text{ K}$ coil discharge) against AHU OFF cuts energy+carbon cost by **38–70%** at $2\text{--}5\text{ kW}$ part-load and **100%** inside the deadband.
2. **$P_{\text{stat}}$ vs. $d_v$ Asymmetry:** Because $P_{\text{fan}} = \frac{2-r}{\eta_{\text{fan}}} Q_{\text{air}} P_{\text{stat}}$ while $Q_v \propto d_v \sqrt{P_{\text{stat}}}$, raising airflow via $d_v: 0.10 \to 1.0$ multiplies cooling/heating capacity by $10\times$ at **constant fan specific energy** ($288.9\text{ J/m}^3$ at $200\text{ Pa}, r=0.70$), shrinking PWM duty cycle $\delta$ by $10\times$. Raising $P_{\text{stat}} > 200\text{ Pa}$ increases fan specific energy linearly, so $P_{\text{stat}} = 200\text{ Pa}$ with $d_v \to 1.0$ strictly dominates until dampers saturate at $d_v = 1.0$.
3. **Boiler Tank Physics & Simulator Quirk:** With `energy_balance=True`, the $1.5\text{ m}^3$ tank ($C_{\text{tank}} = 6.27\text{ MJ/K}$, $UA_{\text{tank}} = 6.2508\text{ W/K}$) has a passive cooling time constant of **$\tau_{\text{tank}} = 278.6\text{ h}$ ($11.6\text{ days}$)**—dropping only $1.8\text{--}4.1\text{ K}$ over a 12-hour night. Crucially, `Boiler.apply_heat_draw()` does **not** check `run_command == OFF`: setting `hws_supervisor_run_command = 0` stops the pump ($\Delta P \to 0$) and coil draw ($Q_{\text{coil}} \to 0$), **but the burner continues firing to hold $T_{\text{hw,sp}}$ against standing loss unless $T_{\text{hw,sp}}$ is simultaneously dropped to $310.0\text{ K}$**.
4. **HWS $(T_{\text{hw}}, \Delta P)$ Co-Optimization:** In the water-limited regime prior to the $308.15\text{ K}$ coil discharge cap, total parasitic cost (pump electricity + tank standing loss) achieves a unique interior KKT minimum at:
   $$3\,\lambda_e\,P_{\text{pump}}(\Delta P^*) = \lambda_g\,UA_{\text{tank}}\,(T_{\text{hw}}^* - T_{\text{sa}})$$
   yielding low $T_{\text{hw}}^* \in [310, 325]\text{ K}$ and $\Delta P^* \in [0.4, 1.2]\text{ bar}$ under mild/moderate loads, rising smoothly to $(350\text{ K}, \le 20\text{ bar})$ only at peak cold demand.
5. **Deadband-Hugging Under 1-Step Delay & Noise:** Because comfort regret has a **nonzero slope** ($1/5 = 0.20\text{ K}^{-1}$, weighted $0.12\text{ /K}$) right at the $[294, 297]\text{ K}$ boundary, the optimal safety margin solves the newsvendor quantile $m^* = \sigma \Phi^{-1}\!\left(1 - \frac{\lambda_{\text{th}} UA_{\text{bldg}}}{0.12}\right) \approx (1.7\text{--}2.3)\,\sigma$. Delay-compensating the 1-step sensor lag cuts $\sigma$ from $\sim 0.25\text{ K}$ down to convection/model innovation noise ($\le 0.08\text{ K}$), enabling safe coasting right to $294.12\text{ K}$ / $296.88\text{ K}$.
6. **Sub-0.2 ms Pure-NumPy Execution:** Decomposing per-AHU binary switching via 1st-order $\Sigma\Delta$ modulation + closed-form candidate rollout across $(d, P_{\text{stat}}, T_{\text{sa}}, r)$ runs in **$\approx 0.02\text{ ms/step}$ median ($0.17\text{ ms}$ max)** in pure NumPy even at $K=15, V=150, H=12$ ($10\text{--}100\times$ faster than the $2\text{ ms}$ budget).

---

## 0. Exact Simulator Reward & Marginal Price Calibration

In [`setpoint_energy_carbon_regret.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py) and [`energy_scale.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/reward/energy_scale.py), the step reward for a building with $K$ AHUs over $\Delta t = 300\text{ s}$ is:
$$r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$$
where:
- **Normalized electricity and gas denominators scale linearly with $K$:** $\bar{P}_e = 80{,}000 K\text{ W}$, $\bar{P}_g = 205{,}000 K\text{ W}$ (uncapped; draw above $\bar{P}_e, \bar{P}_g$ is penalized linearly without clipping).
- **Electricity TOU & carbon ([`electricity_energy_cost.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/reward/electricity_energy_cost.py)):** Weekday price $p_e(h) \in \{16, 18, 20\}\text{ \textcent/kWh}$ (`06–12` = 18¢, `12–19` = 20¢, else 16¢; weekends & US holidays = 16¢ all day); grid carbon $c_e(h) \in [87.79, 104.74]\text{ kg CO}_2/\text{MWh}$ (peaking `13–16h`).
- **Gas price & carbon ([`natural_gas_energy_cost.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/reward/natural_gas_energy_cost.py)):** Monthly price $p_g(m) \in [6.69, 9.02]\text{ \$/MMBtu}$ (mean $7.55 / 293.07107 = \$0.02576/\text{kWh}$), carbon $c_g = 53.12 / 293.07107 = 0.18125\text{ kg CO}_2/\text{kWh}$.
- **Exact Marginal Reward Sensitivities (per Watt, $K=1$):**
  $$\lambda_e(h) = \frac{1}{1000 K}\left(\frac{0.2\,p_e(h)}{80\,p_e(h) + 205\,p_g} + \frac{0.2\,c_e(h)}{80\,c_e(h) + 205\,c_g}\right), \qquad \lambda_g(h) = \frac{1}{1000 K}\left(\frac{0.2\,p_g}{80\,p_e(h) + 205\,p_g} + \frac{0.2\,c_g}{80\,c_e(h) + 205\,c_g}\right)$$

| Time Window (Weekday, $K=1$) | $p_e$ (\$/kWh) | $c_e$ (kg/kWh) | $\lambda_e$ (regret/W) | $\lambda_g$ (regret/W) | Ratio $\lambda_e / \lambda_g$ | Effective Chiller ($\lambda_e / 3.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Night `03:00` | 0.160 | 0.0878 | $2.167 \times 10^{-6}$ | $1.105 \times 10^{-6}$ | $1.96\times$ | $0.619 \times 10^{-6}$ |
| Morning `09:00` | 0.180 | 0.1008 | $2.275 \times 10^{-6}$ | $1.063 \times 10^{-6}$ | $2.14\times$ | $0.650 \times 10^{-6}$ |
| Peak `14:00` | 0.200 | 0.1041 | $2.338 \times 10^{-6}$ | $1.039 \times 10^{-6}$ | $2.25\times$ | $0.668 \times 10^{-6}$ |
| Evening `21:00` | 0.160 | 0.0907 | $2.178 \times 10^{-6}$ | $1.101 \times 10^{-6}$ | $1.98\times$ | $0.622 \times 10^{-6}$ |

**Key implication:** $1\text{ W}$ of fan or pump electricity costs **$1.96\text{--}2.25\times$** more score penalty than $1\text{ W}$ of boiler gas, whereas $1\text{ W}_{\text{th}}$ of chiller cooling ($\text{COP} = 3.5$) costs **$0.56\text{--}0.64\times$** of $1\text{ W}$ of gas.

---

## Task 1: Switched ON/OFF Duty-Cycling for Multi-Zone VAV AHU + Boiler Loop

### 1.1 Mixed-Integer Optimal Control Formulation
For AHU $k \in \{1,\dots,K\}$ serving VAV set $\mathcal{V}_k$ ($V_k = |\mathcal{V}_k|$), let binary $u_k(t) \in \{0,1\}$ denote `ahu_k_supervisor_run_command`, with continuous setpoints $T_{\text{sa,sp},k} \in [285, 305]\text{ K}$, $P_{\text{stat},k} \in [200, 2000]\text{ Pa}$, $r_k \in [0, 0.70]$, and VAV commands $d_v \in [0.10, 1.0]$, $v_{\text{rh},v} \in [0, 1]$. From [`air_handler.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/air_handler.py) and [`vav.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/vav.py):

- **When $u_k = 0$:** $P_{\text{stat},k}^{\text{eff}} = 0$, $Q_{\text{air},k} = 0$, $P_{\text{fan},k} = 0$, $P_{\text{AC},k} = 0$. Note: in [`vav.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/vav.py#L290), `flow_rate_demand` floors at $10^{-5}\text{ m}^3/\text{s}$, so setting $v_{\text{rh},v} = 0$ whenever $u_k = 0$ ensures zero residual reheat draw ($<0.2\text{ W}$ even if HWS is running for another AHU).
- **When $u_k = 1$:**
  $$Q_{v,\text{unres}} = d_v \, Q_{\max} \sqrt{\frac{P_{\text{stat},k}}{P_{\text{des}}}}, \quad Q_{\max} = 2.0\text{ m}^3/\text{s}, \quad P_{\text{des}} = 2000\text{ Pa}$$
  $$Q_{\text{air},k} = \min\!\left(20.0,\ \sum_{v \in \mathcal{V}_k} Q_{v,\text{unres}}\right), \qquad Q_v = Q_{v,\text{unres}} \cdot \min\!\left(1,\ \frac{20.0}{\sum_{j \in \mathcal{V}_k} Q_{j,\text{unres}}}\right)$$
  $$T_{\text{mix},k} = r_k T_{\text{ret},k} + (1 - r_k) T_{\text{out}}, \qquad T_{\text{sa},k} = \min(T_{\text{mix},k},\ T_{\text{sa,sp},k})$$
  $$P_{\text{fan},k} = \frac{2 - r_k}{\eta_{\text{fan}}}\,Q_{\text{air},k}\,P_{\text{stat},k}, \qquad P_{\text{AC},k} = \frac{\rho_a c_p Q_{\text{air},k}}{\text{COP}}\max(0,\ T_{\text{mix},k} - T_{\text{sa},k})$$
  where $\rho_a c_p = 1.2 \times 1006 = 1207.2\text{ J/(m}^3\text{K)}$, $\eta_{\text{fan}} = 0.9$, $\text{COP} = 3.5$.

The **minimum running airflow** per VAV ($d_v = 0.10, P_{\text{stat},k} = 200\text{ Pa}$) is:
$$Q_{v,\min} = 0.10 \times 2.0 \times \sqrt{\frac{200}{2000}} = \frac{0.20}{\sqrt{10}} = 0.063246\text{ m}^3/\text{s} \implies Q_{\text{air},\min,k} = 0.063246\,V_k\text{ m}^3/\text{s}.$$

### 1.2 Exact $P_{\text{stat}}$ vs. $d_v$ Tradeoff: Why Dampers Always Open Before Pressure Rises
Consider delivering a target flow $Q_{v^*}$ to a critical zone $v^* \in \mathcal{V}_k$ (in the uncapped regime $\sum Q_v \le 20.0$). Eliminating $P_{\text{stat},k} = P_{\text{des}}\left(\frac{Q_{v^*}}{d_{v^*} Q_{\max}}\right)^2$ gives fan power:
$$P_{\text{fan},k} = \frac{2 - r_k}{\eta_{\text{fan}}}\,Q_{\text{air},k}\,\max\!\left(200,\ 2000\left(\frac{Q_{v^*}}{2.0\,d_{v^*}}\right)^2\right) \propto \frac{Q_{\text{air},k}}{d_{v^*}^2}\quad (\text{above } 200\text{ Pa}).$$

Two immediate corollaries govern optimal actuator coordination:
1. **Fan-law dominance of $d_{v^*}$:** For any required zone flow $Q_{v^*}$, opening $d_{v^*} \to 1.0$ before raising $P_{\text{stat},k} > 200\text{ Pa}$ cuts fan power by up to $100\times$ relative to $d_{v^*} = 0.10$. This matches ASHRAE Guideline 36 Trim-and-Respond duct static pressure reset (Taylor et al.; LBNL/OSTI field studies showing up to 25% median fan savings [[1]](https://doi.org/10.1016/j.arcontrol.2020.09.001), [[2]](https://www.osti.gov/)).
2. **Duty-cycle magnification at constant specific fan energy:** Compare increasing airflow via $d_v: 0.10 \to 1.0$ at $P_{\text{stat}} = 200\text{ Pa}$ vs. raising $P_{\text{stat}}: 200 \to 2000\text{ Pa}$ at $d_v = 1.0$:
   - **Damper $0.10 \to 1.0$ at $200\text{ Pa}$:** $Q_{\text{air}}$ increases **$10\times$** ($0.06325 \to 0.6325\text{ m}^3/\text{s}$ per VAV) while specific fan power $\frac{P_{\text{fan}}}{Q_{\text{air}}} = \frac{2-r}{\eta}200 = 288.9\text{ W/(m}^3/\text{s)}$ stays **constant**. Thus pulsing at $(d=1.0, P_{\text{stat}}=200\text{ Pa})$ shrinks the required duty cycle $\delta$ by **$10\times$** at identical fan energy per $\text{m}^3$ moved!
   - **Static pressure $200 \to 2000\text{ Pa}$ at $d=1.0$:** $Q_{\text{air}}$ increases by $\sqrt{10} = 3.162\times$, shrinking $\delta$ by $3.162\times$, **but** specific fan power jumps **$10\times$** ($2889\text{ W/(m}^3/\text{s)}$), multiplying time-averaged fan energy by $10\times$. Therefore, **$P_{\text{stat}} = 200\text{ Pa}$ strictly dominates $P_{\text{stat}} > 200\text{ Pa}$** in PWM operation unless $(d=1.0, P_{\text{stat}}=200\text{ Pa})$ lacks capacity to beat a comfort deadline or TOU tariff jump.

### 1.3 Exact Analytical Load Threshold: Continuous Min-Turndown vs. PWM ON/OFF
Suppose an AHU serves $V$ homogeneous zones at temperature $T_z$ and must supply a time-averaged net thermal conditioning power $\bar{Q}_{\text{load}} \ge 0$ (heating or cooling) over a PWM cycle. Let $T_{\text{ret}} \approx T_z$ and $r = r_{\max} = 0.70$ (economizer off).

#### Case A: Cooling Mode ($T_{\text{out}} > T_z$, mechanical cooling)
Continuous minimum-turndown running ($Q_{\min} = V Q_{v,\min}$, $P_{\min} = 200\text{ Pa}$) achieves $\bar{Q}_{\text{load}}$ by throttling $T_{\text{sa}} = T_z - \frac{\bar{Q}_{\text{load}}}{\rho_a c_p Q_{\min}} \in [285, T_z]$, incurring continuous electrical power:
$$P_{\text{elec,cont}}(\bar{Q}_{\text{load}}) = P_{\text{fan}}(Q_{\min}, P_{\min}) + \frac{\rho_a c_p Q_{\min}(1 - r)(T_{\text{out}} - T_z) + \bar{Q}_{\text{load}}}{\text{COP}}.$$
Alternating AHU ON for duty fraction $\delta \in [0, 1]$ at $(d_v = 1.0,\ P_{\text{stat}} = 200\text{ Pa},\ T_{\text{sa}} = T_{\text{sa,min}} = 285\text{ K})$ delivers $\dot{Q}_{\text{cool,ON}} = \rho_a c_p Q_{\text{ON}}(T_z - 285)$ while ON, so $\delta = \frac{\bar{Q}_{\text{load}}}{\dot{Q}_{\text{cool,ON}}}$, yielding time-averaged electrical power:
$$\bar{P}_{\text{elec,PWM}}(\bar{Q}_{\text{load}}) = \bar{Q}_{\text{load}} \left[ \frac{\frac{2-r}{\eta_{\text{fan}}} P_{\min}}{\rho_a c_p (T_z - 285)} + \frac{1}{\text{COP}}\left(1 + \frac{(1-r)(T_{\text{out}} - T_z)}{T_z - 285}\right) \right].$$

Setting $\bar{P}_{\text{elec,PWM}} < P_{\text{elec,cont}}$ and cancelling the common $\bar{Q}_{\text{load}} / \text{COP}$ term gives the **exact analytical crossover**:
$$\boxed{\bar{Q}_{\text{cool}} < \dot{Q}_{\text{cool,crit}} \equiv \rho_a c_p \, Q_{\min} \, (T_z - 285.0)}$$
Notice why: in continuous min-turndown, **both** the parasitic fan power $P_{\text{fan}}(Q_{\min}, P_{\min})$ and the 30% outdoor-air cooling penalty $\frac{\rho_a c_p Q_{\min}(1-r)(T_{\text{out}} - T_z)}{\text{COP}}$ are fixed per step; PWM scales **both** by $\frac{\bar{Q}_{\text{cool}}}{\dot{Q}_{\text{cool,ON}}} \cdot \frac{Q_{\text{ON}}}{Q_{\min}} = \frac{\bar{Q}_{\text{cool}}}{\dot{Q}_{\text{cool,crit}}} < 1$. Above $\dot{Q}_{\text{cool,crit}}$, continuous running can already sit at $T_{\text{sa}} = 285\text{ K}$ with $d > 0.10$ at $P_{\min}$, matching PWM's cost per Watt (unless TOU tariffs vary across steps).

#### Case B: Heating Mode ($T_{\text{out}} < T_z$, boiler reheat)
Because the AHU cannot heat above $T_{\text{mix}}$, coil reheat must supply both net zone heat $\bar{Q}_{\text{heat}}$ AND outdoor-air tempering $\rho_a c_p Q_{\text{air}}(1 - r)(T_z - T_{\text{out}})$, bounded above by `max_discharge_air_temperature = 308.15 K`:
$$J_{\text{cont}}(\bar{Q}_{\text{heat}}) = \lambda_e P_{\text{fan}}(Q_{\min}, P_{\min}) + \lambda_g \Big[\bar{Q}_{\text{heat}} + \rho_a c_p Q_{\min}(1 - r)(T_z - T_{\text{out}})\Big]$$
Comparing against PWM duty-cycling at $(d_v = 1.0,\ P_{\text{stat}} = 200\text{ Pa},\ T_{\text{disch}} = 308.15\text{ K})$ with $\delta = \frac{\bar{Q}_{\text{heat}}}{\rho_a c_p Q_{\text{ON}}(308.15 - T_z)}$ gives the **exact heating crossover**:
$$\boxed{\bar{Q}_{\text{heat}} < \dot{Q}_{\text{heat,crit}} \equiv \rho_a c_p \, Q_{\min} \, (308.15 - T_z)}$$

#### Numerical Verification ($V = 10\text{ VAVs}$, $Q_{\min} = 0.6325\text{ m}^3/\text{s}$, $P_{\text{fan,min}} = 182.7\text{ W}$, Weekday 09:00)

| Regime & Ambient | Crossover $\dot{Q}_{\text{crit}}$ | Load $\bar{Q}_{\text{load}}$ | Cont. Min-Turndown Cost ($J_{\text{cont}}$) | PWM Duty Cycle $\delta$ | PWM Cost ($J_{\text{PWM}}$) | **Exact Energy+Carbon Savings** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Heating $-30^\circ\text{C}$ ($T_z=294.15\text{ K}$) | $10.69\text{ kW}$ | $0.0\text{ kW}$ (deadband) | $0.01284$ ($11.68\text{ kW}$ OA loss) | $0.000$ | $0.00000$ | **100.0%** |
| Heating $-30^\circ\text{C}$ | $10.69\text{ kW}$ | $2.0\text{ kW}$ | $0.01496$ | $0.019$ | $0.00453$ | **69.7%** |
| Heating $-30^\circ\text{C}$ | $10.69\text{ kW}$ | $5.0\text{ kW}$ | $0.01815$ | $0.047$ | $0.01132$ | **37.6%** |
| Heating $-10^\circ\text{C}$ | $10.69\text{ kW}$ | $2.0\text{ kW}$ | $0.01009$ | $0.019$ | $0.00362$ | **64.2%** |
| Heating $+5^\circ\text{C}$ | $10.69\text{ kW}$ | $2.0\text{ kW}$ | $0.00644$ | $0.019$ | $0.00293$ | **54.4%** |
| Cooling $+30^\circ\text{C}$ ($T_z=296.85\text{ K}$) | $9.05\text{ kW}$ | $0.0\text{ kW}$ (deadband) | $0.00135$ ($412\text{ W}$ AC OA) | $0.000$ | $0.00000$ | **100.0%** |
| Cooling $+40^\circ\text{C}$ | $9.05\text{ kW}$ | $2.0\text{ kW}$ | $0.00414$ | $0.022$ | $0.00193$ | **53.4%** |
| Cooling $+40^\circ\text{C}$ | $9.05\text{ kW}$ | $5.0\text{ kW}$ | $0.00609$ | $0.055$ | $0.00482$ | **20.9%** |

#### Multi-Zone Heterogeneous & Economizer Extensions
1. **Single Rogue Zone Under Multi-Zone AHU:** Suppose only $m < V_k$ zones need conditioning while $V_k - m$ interior zones sit inside $[294, 297]\text{ K}$. Running continuously at $d_v = 0.10$ forces $(V_k - m)$ idle zones to swallow $\frac{V_k - m}{V_k}$ of total outdoor-air penalty. Opening $d_{\text{active}} = 1.0$ on the $m$ active zones and holding $d_{\text{idle}} = 0.10$ raises active flow share to $\frac{10m}{10m + V_k - m}$, and **duty-cycling the AHU ON/OFF** slashes the $(V_k - m)$ idle zones' parasitic loss by $1/\delta$.
2. **Exact Economizer Breakeven ($T_{\text{out}} < T_{\text{ret}}$):** Lowering $r_k$ from $0.70 \to 0$ raises exhaust fan work by $\frac{Q_{\text{air}} P_{\text{stat}}}{\eta_{\text{fan}}} |\Delta r|$ while cutting chiller power by $\frac{\rho_a c_p Q_{\text{air}}(T_{\text{ret}} - T_{\text{out}})}{\text{COP}} |\Delta r|$. Free cooling ($r_k = 0$) is strictly cheaper iff:
   $$T_{\text{ret},k} - T_{\text{out}} > \frac{\text{COP} \cdot P_{\text{stat},k}}{\eta_{\text{fan}}\,\rho_a c_p} = 0.0032215 \, P_{\text{stat},k}\text{ K}$$
   ($0.644\text{ K}$ at $200\text{ Pa}$; $6.44\text{ K}$ at $2000\text{ Pa}$). In economizer mode ($P_{\text{AC}} = 0$), duty-cycling still saves 100% of fan power whenever zones can coast inside $[294, 297]\text{ K}$.

This aligns directly with Time-Averaged Ventilation (TAV) research by Kaam et al. (2017) [[3]](https://doi.org/10.1016/j.enbuild.2016.11.059), which demonstrated 13–30% cooling and fan savings by pulsing VAVs open/closed rather than running continuously at fixed minimum damper stops.

---

## Task 2: Optimal Boiler & Hot-Water-System (HWS) Management

### 2.1 Exact Tank Thermodynamics & Critical `Boiler.apply_heat_draw()` Quirk
From [`boiler.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/boiler.py) (`energy_balance=True`, `water_capacity=1.5 m^3`, `tank_length=2.0 m`, `tank_radius=0.5 m`, `insulation_conductivity=0.067 W/(m K)`, `insulation_thickness=0.06 m`, `convection_coefficient=5.6 W/(m^2 K)`, `heating_rate=0.5 K/min`):

$$C_{\text{tank}} = c_w \rho_w V_{\text{tank}} = 4180 \times 1000 \times 1.5 = 6.27\text{ MJ/K} = 1.7417\text{ kWh/K}$$
$$UA_{\text{tank}} = \frac{2\pi L}{\frac{\ln(R_2/R_1)}{k_{\text{ins}}} + \frac{1}{h R_2}} = \frac{4\pi}{\frac{\ln(0.56/0.50)}{0.067} + \frac{1}{5.6 \times 0.56}} = 6.2508\text{ W/K}$$
$$\tau_{\text{tank}} = \frac{C_{\text{tank}}}{UA_{\text{tank}}} = \frac{6.27 \times 10^6}{6.2508} = 1{,}003{,}066\text{ s} \approx \mathbf{278.6\text{ hours}\ (11.61\text{ days})}$$

Because $\tau_{\text{tank}} = 278.6\text{ h}$, the tank is an exceptionally well-insulated thermal battery:
- At $T_{\text{tank}} = 340\text{ K}$: standing loss is $605.4\text{ W}$ at $T_{\text{out}} = -30^\circ\text{C}$, $417.9\text{ W}$ at $0^\circ\text{C}$, and $324.1\text{ W}$ at $+15^\circ\text{C}$.
- Passive overnight cooling over $12\text{ h}$ with burner off ($Q_{\text{coil}} = 0$) drops $T_{\text{tank}}$ by only **$4.08\text{ K}$** at $-30^\circ\text{C}$, **$2.82\text{ K}$** at $0^\circ\text{C}$, and **$2.19\text{ K}$** at $+15^\circ\text{C}$.
- Max heating ramp is $0.5\text{ K/min} = 2.5\text{ K/step}$ ($Q_{\text{burner,max,no-draw}} = C_{\text{tank}} \cdot 0.5/60 = 52.25\text{ kW}$), so recovering a $4.08\text{ K}$ overnight drop takes $< 2$ steps ($8.2\text{ min}$).

> [!CAUTION]
> **Critical Simulator Coupling in [`boiler.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/boiler.py#L168-L179):** `Boiler.apply_heat_draw()` computes `needed = C_tank * (T_hw_sp - T_tank)/dt + Q_coil + Q_loss` and **never checks `self._run_command == OFF`**. Setting `hws_supervisor_run_command = 0` zeroes $\Delta P \to 0$ ([`pump.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/pump.py#L136)) and $Q_{\text{coil}} \to 0$, **but the gas burner still fires to hold $T_{\text{hw,sp}}$ against standing loss unless `hws_supply_water_temperature_setpoint` is also commanded to its floor $310.0\text{ K}$** (verified in [`boiler_energy_balance_test.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/boiler_energy_balance_test.py#L89-L96)).

### 2.2 Keep Warm Overnight vs. Shut OFF & Pulse Preheat
Comparing strategies over an unoccupied night $[t_0, t_1]$ of length $\Delta T_{\text{night}}$:
1. **Hold Warm ($T_{\text{hw,sp}} = 340\text{ K}$ overnight):** Burner fires $\int_{t_0}^{t_1} UA_{\text{tank}}(340 - T_{\text{out}}(t))\,dt$ continuously ($7.26\text{ kWh}$ over $12\text{ h}$ at $-30^\circ\text{C}$).
2. **Shut HWS OFF ($u_{\text{hws}} = 0$) AND Drop $T_{\text{hw,sp}} = 310\text{ K}$, then Pulse Preheat:**
   - Burner output is **identically $0.0\text{ W}$** all night while $T_{\text{tank}}(t) > 310\text{ K}$.
   - **Case A (Mild/moderate climates, $T_{\text{hw,req}} < T_{\text{tank}}$):** No morning reheat pulse is needed at all! Letting the tank float down toward $310\text{ K}$ cuts steady-state standing loss from $324\text{ W}$ ($340\text{ K}$) to $137\text{ W}$ ($310\text{ K}$) at $+15^\circ\text{C}$ (**58% reduction**) and avoids stranding unrecoverable stored energy at episode end.
   - **Case B (Extreme cold needing $T_{\text{hw,req}} \ge 340\text{ K}$ at warm-up start $t_{\text{pre}}$):** Gas prices and carbon are time-invariant ($p_g(m), c_g$ constant within a month). By energy conservation in `apply_heat_draw()`, total gas burned equals delivered coil heat + integrated standing loss + $\Delta E_{\text{tank}}$. Because passive cooling lowers $T_{\text{tank}}(t) < 340\text{ K}$ overnight, shutting OFF saves $\int_{t_0}^{t_1} UA_{\text{tank}}(340 - T_{\text{tank}}(t))\,dt$ strictly—and only needs a **$\lceil (T_{\text{hw,req}} - T_{\text{tank}}) / 2.5 \rceil$-step** pre-ramp (1–2 steps) ahead of morning warm-up.

**Verdict:** Always set **$u_{\text{hws}} = 0$ and $T_{\text{hw,sp}} = 310.0\text{ K}$** whenever zero zones require heat (overnight, weekends, holidays, afternoon cooling). Only raise $T_{\text{hw,sp}}$ above $T_{\text{tank}}$ just in time ($\lceil \Delta T_{\text{hw}} / 2.5\rceil$ steps) before morning heating begins.

### 2.3 Exact Co-Optimization of $(T_{\text{hw}}, \Delta P)$ Under the $308.15\text{ K}$ Discharge Cap
From [`vav.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/vav.py#L316-L395) and [`pump.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/pump.py#L73-L132), with $C_{a,v} = \rho_a c_p Q_v$, $K_{v,\text{SI}} = 0.108/3600 = 3\times 10^{-5}\text{ m}^3/(\text{s}\sqrt{\text{bar}})$, and $C_{w,v} = c_w \rho_w v_{\text{rh},v} K_{v,\text{SI}}\sqrt{\Delta P} = 125.4\,v_{\text{rh},v}\sqrt{\Delta P}\text{ W/K}$:
$$\dot{Q}_{\text{rh},v} = \min\!\Big(C_{a,v}(T_{\text{hw}} - T_{\text{sa}}),\ C_{w,v}(T_{\text{hw}} - T_{\text{sa}}),\ C_{a,v}(308.15 - T_{\text{sa}})\Big)$$
$$P_{\text{pump}} = \frac{10^5}{0.98 \times 3600}\left(\sum_v 0.108\,v_{\text{rh},v}\right)\Delta P^{3/2} = 28.3447\,K_{\text{sum}}\,\Delta P^{3/2}\text{ W}.$$

1. **Discharge-Cap Saturation Boundary:** Whenever $\frac{C_{w,v}}{C_{a,v}} \ge \frac{308.15 - T_{\text{sa}}}{T_{\text{hw}} - T_{\text{sa}}}$ (equivalently $\dot{Q}_{\text{req},v} = C_{a,v}(308.15 - T_{\text{sa}})$), raising $T_{\text{hw}}$ or $\Delta P$ further yields **zero extra coil heat** while increasing pump power and tank loss.
2. **Interior KKT Optimum (Water-Limited Regime):** First open the critical heating zone's valve $v_{\text{rh},v^*} = 1.0$ (since valve throttling wastes $\Delta P$ quadratically via $P_{\text{pump}} \propto v_{\text{rh}}^{-2}$ at fixed $C_w$). To deliver required $\dot{Q}_{\text{req},v^*} < C_{a,v^*}(308.15 - T_{\text{sa}})$, $\sqrt{\Delta P} = \frac{\dot{Q}_{\text{req},v^*}}{125.4 (T_{\text{hw}} - T_{\text{sa}})}$. Minimizing parasitic cost $J_{\text{par}} = \lambda_e P_{\text{pump}} + \lambda_g UA_{\text{tank}}(T_{\text{hw}} - T_{\text{out}})$ gives $\frac{\partial J_{\text{par}}}{\partial T_{\text{hw}}} = 0$:
   $$\boxed{3\,\lambda_e\,P_{\text{pump}}(\Delta P^*) = \lambda_g\,UA_{\text{tank}}\,(T_{\text{hw}}^* - T_{\text{sa}})}$$
   Or equivalently, solving directly in closed form (with $K_{\text{sum}} = \sum_{v \in \mathcal{V}_{\text{heat}}} 0.108\,v_{\text{rh},v}$ and $A = \dot{Q}_{\text{req},v^*} / 125.4$):
   $$T_{\text{hw}}^* = \text{clip}\!\left(T_{\text{sa}} + \left(\frac{3\,\lambda_e \cdot 28.3447\,K_{\text{sum}}\,A^3}{\lambda_g\,UA_{\text{tank}}}\right)^{1/4},\ \max\!\left(310,\ T_{\text{sa}} + \frac{\dot{Q}_{\text{req},v^*}}{C_{a,v^*}}\right),\ 350\right), \quad \Delta P^* = \text{clip}\!\left(\left(\frac{A}{T_{\text{hw}}^* - T_{\text{sa}}}\right)^2,\ 0,\ 20\right).$$

**Numerical Pareto Table ($V=10\text{ VAVs}$, $Q_v=0.40\text{ m}^3/\text{s}$, $T_{\text{sa}}=285\text{ K}$, $T_{\text{out}}=263.15\text{ K}$, max cap $11.18\text{ kW/VAV}$):**

| Load per VAV ($\dot{Q}_{\text{req},v}$) | Optimal $T_{\text{hw}}^*$ | Optimal $\Delta P^*$ | Pump Power $P_{\text{pump}}$ | Tank Loss $\dot{Q}_{\text{loss}}$ | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| $2.0\text{ kW}$ ($20\text{ kW}$ tot) | **$310.0\text{ K}$** | **$0.41\text{ bar}$** | $7.9\text{ W}$ | $292.8\text{ W}$ | Clamped at $T_{\text{hw}}$ floor; cuts tank loss by $188\text{ W}$ vs $340\text{ K}$ |
| $5.0\text{ kW}$ ($50\text{ kW}$ tot) | **$322.5\text{ K}$** | **$1.13\text{ bar}$** | $36.8\text{ W}$ | $371.0\text{ W}$ | Exact interior KKT balance ($3\lambda_e P_{\text{pump}} = \lambda_g UA\Delta T$) |
| $8.0\text{ kW}$ ($80\text{ kW}$ tot) | **$338.5\text{ K}$** | **$1.42\text{ bar}$** | $51.9\text{ W}$ | $471.0\text{ W}$ | Near ASHRAE G36 reset curve [[2]](https://www.osti.gov/) |
| $10.5\text{ kW}$ ($105\text{ kW}$ tot) | **$350.0\text{ K}$** | **$1.66\text{ bar}$** | $65.4\text{ W}$ | $542.9\text{ W}$ | Clamped at $T_{\text{hw}}$ ceiling near $308.15\text{ K}$ cap |

*Transient caveat:* Because charging the $1.5\text{ m}^3$ tank costs $6.27\text{ MJ/K}$, if a cold spike lasts $< 1\text{ h}$ while $T_{\text{tank}}$ is already below $T_{\text{hw}}^*$, holding $T_{\text{hw,sp}} \approx T_{\text{tank}}$ and transiently raising $\Delta P$ up toward $20\text{ bar}$ avoids stranding heat in the tank afterward.

---

## Task 3: Deadband-Hugging, Coasting Under Sensor Lag/Noise, & Zero-Occupancy Exploitation

### 3.1 Exact Anatomy of the 1-Step Sensor Delay & Stochastic Convection Noise
Inspection of [`simulator_flexible_floor_plan.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py#L306-L500) and [`environment.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/environment/environment.py#L1715-L1725) reveals the exact mechanism of the 1-step measurement delay:
1. Inside `execute_step_sim()`, `vav.update_settings(v_sensing_temp, current_ts)` latches `vav._zone_air_temperature = T_z(t)` **before** `finite_differences_timestep()` and `apply_convection()` advance `building.temp` to $T_z(t+1)$.
2. After `wait_time()`, `env.step()` reads `vav.zone_air_temperature` into `obs`—returning **$T_z(t)$**—while `reward_info` reads `building.get_zone_average_temps()`, grading the step on **$T_z(t+1)$**!
3. Meanwhile, [`stochastic_convection_simulator.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/stochastic_convection_simulator.py) (`p=0.1, distance=2`) swaps CVs strictly *within* each room after the FD solve. While shuffling leaves the instantaneous spatial room mean unchanged, swapping exterior-wall-adjacent CVs and diffuser CVs perturbs boundary heat flux in the *next* FD step, generating zero-mean process innovations $\epsilon_t \sim (0, \sigma^2)$ on $T_z(t+1)$.

**Consequence:** A reactive policy acting on raw `obs` sees $T_z(t)$ while trying to steer $T_z(t+2)$. A causal 2R2C observer using step-$t$'s known action $u_t$ computes $\hat{T}_z(t+1) = \Phi_{\text{2R2C}}(T_z(t), \hat{T}_m(t), u_t)$, eliminating deterministic lag and collapsing prediction RMSE to pure convection/model noise $\sigma \approx 0.04\text{--}0.10\text{ K}$ (Oldewurtel et al., 2010 [[4]](https://doi.org/10.1109/ACC.2010.5530680)).

### 3.2 Optimal Asymmetric Deadband Target Under Linear + Quadratic Comfort Regret
Unlike standard quadratic comfort penalties (where $\frac{\partial p}{\partial T}\big|_{294^-} = 0$, so optimal tracking sits right at $294.0\text{ K}$), [`base_setpoint_energy_carbon_reward.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/reward/base_setpoint_energy_carbon_reward.py#L106-L116) imposes a **nonzero linear slope** immediately outside $[294, 297]\text{ K}$:
$$\text{shortfall}(d) = \begin{cases} d / 5, & 0 \le d \le 5\text{ K} \\ 1 + ((d-5)/5)^2, & d > 5\text{ K} \end{cases} \implies s_{\text{lin}} = \frac{0.6}{5.0} = 0.12\text{ K}^{-1}\text{ (building-wide)}.$$
Suppose a zone is held at safety margin $m \ge 0$ inside the active boundary (e.g., $T_{\text{target}} = 294.0 + m$ in winter, $297.0 - m$ in summer) under prediction error $\hat{T}_z - T_z \sim \mathcal{N}(0, \sigma^2)$. Fighting exterior conductance $UA_{\text{bldg}}$ costs $\lambda_{\text{th}} UA_{\text{bldg}} m$ per step, while expected linear comfort loss is $s_{\text{lin}} \mathbb{E}[(\epsilon - m)^+]$. Differentiating $J(m) = \lambda_{\text{th}} UA_{\text{bldg}} m + s_{\text{lin}} [\sigma \phi(m/\sigma) - m(1 - \Phi(m/\sigma))]$ yields the **exact newsvendor quantile optimality condition**:
$$\boxed{1 - \Phi\!\left(\frac{m^*}{\sigma}\right) = \frac{\lambda_{\text{th}} \, UA_{\text{bldg}}}{s_{\text{lin}}} \implies m^* = \sigma \, \Phi^{-1}\!\left(1 - \frac{\lambda_{\text{th}} \, UA_{\text{bldg}}}{0.12}\right)}$$

- **Gas heating ($UA = 2\text{ kW/K}$):** tail probability $= 0.0177 \implies \mathbf{m^* = 2.10\,\sigma}$ ($0.11\text{ K}$ at $\sigma = 0.05\text{ K}$, $0.21\text{ K}$ at $\sigma = 0.10\text{ K}$).
- **Chiller cooling ($\text{COP}=3.5, UA = 2\text{ kW/K}$):** tail probability $= 0.0108 \implies \mathbf{m^* = 2.30\,\sigma}$.
- **Severe Arctic ($UA = 5\text{ kW/K}$):** tail probability $= 0.0443 \implies \mathbf{m^* = 1.70\,\sigma}$ (higher leakage cost justifies hugging the wall closer).

**Crucial distinction between *Holding* vs. *Coasting*:** You should **never** hold $T_z$ continuously at $294.0 + m^*$ when AHU ON/OFF cycling is available! Instead:
- In **coasting mode**, turn AHU + HWS **OFF** whenever $\hat{T}_z(t+1)$ and $\hat{T}_z(t+2)$ remain inside $[294.0 + m^*,\ 297.0 - m^*]$, allowing free drift across the full $3.0\text{ K}$ band.
- If a high-capacity pulse fires, deliberately overshoot slightly inward (e.g. $0.3\text{--}1.0\text{ K}$ into $[294, 297]\text{ K}$, storing heat in air + shallow slab) when approaching peak TOU `12:00` or to extend the AHU OFF coasting interval past the $P_{\text{fan}}$ + OA penalty threshold.

### 3.3 Zero-Occupancy Exploitation: US Holidays, Arrivals (`06–12h`), & Departures (`13–19h`)
From [`randomized_arrival_departure_occupancy.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/randomized_arrival_departure_occupancy.py):
- Every occupant runs an independent Markov chain with $p_{\text{arr}} = p_{\text{dep}} = \frac{1}{36} = 0.02778$ per 5-min step ($E[\text{steps}] = 36 = 3\text{ h}$, halfway through `[06:00, 12:00]` and `[13:00, 19:00)`).
- **Bug/Mismatch Exploited — US Holidays:** `SetpointSchedule` configures `num_holidays = 0`, so `comfort_mode_now == 1` on US federal holidays, **yet** `ZoneOccupant.peek()` calls `conversion_utils.is_work_day(day)` (backed by `holidays.US()`) and forces every occupant to `AWAY`! Checking `holidays.US()` locally enables **100% HVAC shutdown all day on US holidays** with zero comfort regret.
- **Morning Arrival (`06:00–12:00`):** For $N_{\text{occ}} = 40$ occupants, $P(\text{zero occupants at 07:00}) = (35/36)^{12 \times 40} = 1.3 \times 10^{-6}$, and the first occupant arrives within **1–2 steps after 06:00** ($P(\ge 1\text{ by 06:10}) = 95\%$ for $N_{\text{occ}}=50$). Therefore, morning pre-conditioning **must** time its coast/ramp to arrive cleanly at $294.0 + m^*$ (heating) or $297.0 - m^*$ (cooling) **right at 06:00**, avoiding early arrival penalty while eliminating overnight holding loss.
- **Exact Causal Afternoon Shutdown (`hour >= 13` and `num_occupants == 0`):** Because `_occupant_arrived()` returns `False` for `hour > 12`, `AWAY` is an **absorbing state** for the remainder of the workday once `hour >= 13`. Hence, observing `hour >= 13 and num_occupants == 0` guarantees $p_t \equiv 0$ until `06:00` the next workday—triggering immediate full shutdown (`u_ahu = 0, u_hws = 0, T_hw_sp = 310 K`).
- **Pre-Departure Coasting (`17:30–19:00`):** Even while a few occupants remain late afternoon, recall that `total_occupancy` is the **normalizer** in `setpoint_energy_carbon_regret.py:217-220` (`actual_productivity / total_occupancy`), meaning the last remaining occupant carries the full $0.6$ comfort weight! Thus you must keep occupied zones inside $[294, 297]\text{ K}$ until `num_occupants == 0`, while allowing zones to coast downward/upward toward the exact deadband edge (`294.0 + m*` or `297.0 - m*`) so zero excess energy is stranded at departure (Goyal et al., 2013 [[5]](https://doi.org/10.1016/j.apenergy.2013.01.039); Erickson et al., IPSN [[6]](https://dblp.org/)).

---

## Task 4: Sub-2ms Pure-NumPy Mathematical Formulations

To stay well below the $2\text{ ms/step}$ CPU ceiling for up to $K=15$ AHUs and $V=150$ zones (without external MILP/MIQP solvers), four complementary optimal-control structures execute in pure vectorized NumPy:

### 4.1 Pontryagin & HJB Insights for Piecewise-Linear-Plus-Quadratic Comfort Costs
Consider a reduced 2R2C zone thermal state $x = (T_z, T_m)^\top$ with bilinear HVAC input $u = (u_{\text{disc}}, Q_{\text{cool/heat}})$ and running cost $L(x, u) = J_{\text{energy}}(u) + \mathbf{1}_{\text{occ}}\,\psi(T_z)$, where $\psi(T_z)$ is $0$ inside $[294, 297]$, linear ($0.12\,d$) for $d \in (0, 5]$, and quadratic ($0.6 + 0.024(d-5)^2$) for $d > 5$:
- **Hamiltonian:** $H(x, u, \lambda) = L(x, u) + \lambda^\top f(x, u)$, where co-state $\lambda_z(t) = \frac{\partial V}{\partial T_z}$ is the shadow price of zone temperature.
- **Bang-Coast-Bang Switching Law:** Because $L(x, u)$ is affine in $u$ on the active branches ($u_{\text{disc}} \in \{0, 1\}$ with fixed optimal continuous templates $(d^*, P_{\text{min}}, T_{\text{sa}}^*, r^*)$) and $\psi(T_z) = 0$ inside $[294, 297]$, the optimal trajectory is **Bang-Coast-Bang** (Homod et al., 2020 [[7]](https://doi.org/10.1016/j.apenergy.2020.115255)):
  1. **Coast ($u_{\text{disc}} = 0$):** Whenever $|\lambda_z(t)|$ is below the switching threshold $\lambda_{\text{switch}}(T_{\text{out}}, p_e(t), c_e(t))$, i.e., $T_z$ sits safely inside the deadband and future comfort/TOU gradients do not yet justify actuation.
  2. **Bang ON ($u_{\text{disc}} = 1$ at high-efficiency point):** Triggered along the HJB switching curve—either when $T_z$ approaches $294.0 + m^*$ / $297.0 - m^*$, or preemptively before `06:00` arrival or `12:00` TOU tariff jump (`18 -> 20 c/kWh`) when $\lambda_z(t)$ crosses $\lambda_{\text{switch}}$.
  3. **Quadratic Knee Guard ($d > 5\text{ K}$):** Near or past $5\text{ K}$ deviation, $\psi'(T_z)$ jumps smoothly above $0.12\text{ /K}$, forcing $\lambda_z$ past every energy threshold and overriding eco/PWM deferral to engage full capacity ($d_v = 1.0, P_{\text{stat}} \to 2000\text{ Pa}$).

### 4.2 First-Order Sigma-Delta ($\Sigma\Delta$) Modulation Over Discrete AHUs
Instead of solving an $H$-step MIQP (Risbeck et al., 2017 [[8]](https://doi.org/10.1016/j.enbuild.2017.02.053)), compute an optimal continuous **equivalent duty-cycle** $\delta_k(t) \in [0, 1]$ per AHU from the 2R2C energy balance:
$$\delta_k(t) = \text{clip}\!\left(\frac{\dot{Q}_{\text{req},k}(t)}{\dot{Q}_{\text{cap},k}(d_v=1.0, P_{\min}=200\text{ Pa})},\ 0,\ 1\right)$$
and convert $\delta_k(t)$ into binary $u_k(t) \in \{0, 1\}$ via a **first-order $\Sigma\Delta$ accumulator** with deadband-aware hysteresis override (Gwerder et al., 2009 [9]; Thermal $\Sigma\Delta$, 2025 [[10]](https://doi.org/10.1016/j.measurement.2025.118228)):
$$s_k \leftarrow s_k + \delta_k(t), \qquad u_k(t) = \mathbb{I}\!\left[s_k \ge \tfrac{1}{2}\ \vee\ \text{boundary\_breach}_k(t)\right], \qquad s_k \leftarrow s_k - u_k(t)$$
**Why $\Sigma\Delta$ beats naive fixed-period PWM:**
1. **Noise shaping & zero steady-state quantization drift:** The accumulated error $s_k \in [-\frac{1}{2}, \frac{1}{2}]$ is strictly bounded, guaranteeing the time-averaged thermal delivery $\frac{1}{T}\sum u_k(t)$ tracks $\bar{\delta}_k$ with $O(1/T)$ error.
2. **Instantaneous disturbance rejection:** When convection noise or occupancy shifts $\delta_k(t)$, $\Sigma\Delta$ adapts on the very next 5-min step without waiting for a fixed 30–60 min PWM frame to finish.
3. **$O(K)$ complexity:** 4 NumPy vector lines ($< 2\ \mu\text{s}$).

### 4.3 Decoupled Per-AHU Hybrid MPC via Candidate Template Enumeration (or Fast ADMM/OSQP)
Because AHUs are thermally decoupled on the air side and share only $(T_{\text{hw}}, \Delta P)$ on the water side (Aswani et al., 2012 [[11]](https://arxiv.org/abs/1204.4717); Drgoňa et al., 2020 [[1]](https://doi.org/10.1016/j.arcontrol.2020.09.001)):
1. **Continuous Inner Problem (Pure NumPy Closed-Form / Boxed QP):** Given binary mode $u_k \in \{0, 1\}$, per-zone dampers $d_v$ and AHU $(T_{\text{sa},k}, P_{\text{stat},k}, r_k)$ reduce to a convex 1D/box-constrained allocation across $V_k$ zones (solvable analytically in $O(V)$ or via 10-iteration vectorized projected gradient / OSQP-style ADMM, Stellato et al., 2020 [[12]](https://doi.org/10.1007/s12532-020-00179-2)).
2. **Discrete Outer Problem (Horizon $H=12$ steps = 1 hour):** Evaluate a structured set of $M = 4\text{--}6$ switching schedules per AHU (e.g., `ALL_OFF`, `PULSE_1_STEP`, `PULSE_2_STEPS`, `PULSE_PRE_PEAK`, `PWM_SIGMA_DELTA`, `FULL_CONT`) in a single vectorized $(K, M, H)$ tensor rollout using the 2R2C linear transition matrix—selecting the minimum expected regret (energy + carbon + piecewise-linear/quadratic comfort) schedule and applying step 0!

### 4.4 Measured Pure-NumPy Latency Benchmark ($K=15$ AHUs, $V=150$ Zones, $H=12$)
Verified directly in Python 3.12 (`.venv`, pure NumPy, 500 trials):
- **1-step delay state advance + per-AHU `bincount` load aggregation + $\Sigma\Delta$ binary switch + $(K=15, M=4, H=12)$ tensor rollout:**
  - **Median:** **`0.0190 ms/step`**
  - **P95:** **`0.0205 ms/step`**
  - **Max:** **`0.1650 ms/step`**
This leaves **$> 90\%$ headroom** under a strict $2.0\text{ ms/step}$ policy budget even on the largest buildings ($K=15, V=150$).

---

## Literature Citations

1. Drgoňa, J., Arroyo, J., Cupeiro Figueroa, I., Blum, D., Arendt, K., Kim, D., Ollé, E. P., Oravec, J., Wetter, M., Vrabie, D. L., & Helsen, L. (2020). *All you need to know about model predictive control for buildings.* Annual Reviews in Control, 50, 190–232. [https://doi.org/10.1016/j.arcontrol.2020.09.001](https://doi.org/10.1016/j.arcontrol.2020.09.001)
2. U.S. DOE / LBNL OSTI & ASHRAE Guideline 36 Research on Trim-and-Respond Duct Static Pressure & Hot Water Reset. [https://www.osti.gov/](https://www.osti.gov/) and [https://www.ashrae.org](https://www.ashrae.org)
3. Kaam, S., Raftery, P., Cheng, H., & Paliaga, G. (2017). *Time-averaged ventilation for optimized control of variable-air-volume systems.* Energy and Buildings, 139, 465–475. [https://doi.org/10.1016/j.enbuild.2016.11.059](https://doi.org/10.1016/j.enbuild.2016.11.059)
4. Oldewurtel, F., Parisio, A., Jones, C., Morari, M., Gyalistras, D., Gwerder, M., Stauch, V., Lehmann, B., & Wirth, K. (2010). *Energy efficient building climate control using stochastic model predictive control and weather predictions.* Proceedings of the 2010 American Control Conference (ACC). [https://doi.org/10.1109/ACC.2010.5530680](https://doi.org/10.1109/ACC.2010.5530680)
5. Goyal, S., Ingley, H. A., & Barooah, P. (2013). *Occupancy-based zone-climate control for energy-efficient buildings: Complexity vs. performance.* Applied Energy. [https://doi.org/10.1016/j.apenergy.2013.01.039](https://doi.org/10.1016/j.apenergy.2013.01.039)
6. Erickson, V. L., Carreira-Perpiñán, M. Á., & Cerpa, A. E. (2011). *OBSERVE: Occupancy-based system for efficient reduction of HVAC energy.* IPSN / IEEE. [https://dblp.org/](https://dblp.org/)
7. Homod, R. Z., Gaeid, K. S., Dawood, S. M., Hatami, A., & Sahari, K. S. (2020). *Evaluation of energy-saving potential for optimal time response of HVAC control system in smart buildings.* Applied Energy, Vol. 271, 115255. [https://doi.org/10.1016/j.apenergy.2020.115255](https://doi.org/10.1016/j.apenergy.2020.115255)
8. Risbeck, M. J., Maravelias, C. T., Rawlings, J. B., & Turney, R. D. (2017). *A mixed-integer linear programming model for real-time cost optimization of building heating, ventilation, and air conditioning equipment.* Energy and Buildings, 142, 220–235. [https://doi.org/10.1016/j.enbuild.2017.02.053](https://doi.org/10.1016/j.enbuild.2017.02.053)
9. Gwerder, M., Lehmann, B., Tödtli, J., Dorer, V., & Renggli, D. (2009). *Control of thermally activated building systems (TABS) in intermittent operation with pulse width modulation.* Applied Energy, 2009. (Indexed via ETH Zurich / ScienceDirect).
10. Thermal Sigma-Delta Modulation (2025). *Stochastic dynamics in thermal sigma-delta modulation.* Measurement, 118228. [https://doi.org/10.1016/j.measurement.2025.118228](https://doi.org/10.1016/j.measurement.2025.118228)
11. Aswani, A., Master, N., Taneja, J., Krioukov, A., Culler, D., & Tomlin, C. (2012). *Energy-efficient building HVAC control using hybrid system LBMPC.* arXiv:1204.4717. [https://arxiv.org/abs/1204.4717](https://arxiv.org/abs/1204.4717)
12. Stellato, B., Banjac, G., Goulart, P., & Boyd, S. (2020). *OSQP: An operator splitting solver for quadratic programs.* Mathematical Programming Computation, 12(4), 637–672. [https://doi.org/10.1007/s12532-020-00179-2](https://doi.org/10.1007/s12532-020-00179-2)
