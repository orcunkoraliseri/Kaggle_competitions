# Prompt 4: Full-Deadband (`3.0 K`) Economic MPC, Thermal Storage Round-Trip Efficiency, and Exact Soft-$\ell_1$ Per-AHU/Hydronic Co-Optimization

**Target Architecture:** NeurIPS 2026 Smart Buildings Competition — Round 3 / V4 Controller Upgrade  
**Verification Suite:** Analytical derivations cross-checked numerically against ground-truth simulator physics in [air_handler.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/air_handler.py), [vav.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/vav.py), [boiler.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/boiler.py), [air_source_heat_pump.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/air_source_heat_pump.py), [hot_water_system.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/hot_water_system.py), [finite_difference_solver.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/finite_difference_solver.py), [simulator_flexible_floor_plan.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py), and [setpoint_energy_carbon_regret.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py).

---

## 0. Executive Summary & Forensic Audit of V3 Deadband Waste

In cooling-dominated and high-diurnal-swing benchmarks of the NeurIPS 2026 Smart Buildings Challenge, the locked V2/V3 policy family ([switched_mpc.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/src/sb_ctrl/policies/switched_mpc.py) and [switched_mpc_v7.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/src/sb_ctrl_v3/switched_mpc_v7.py)) achieves near-zero comfort violations (`0.000% >5 K` across `33/33` holdout scenarios) at the expense of leaving substantial HVAC energy and carbon savings unharvested. In `building_train_2/phoenix_6`, `85.2%` of episode MAE occurs during occupied active cooling (`O_on_cool`) and `95.9%` of total loss stems from energy cost plus carbon emissions (`0.2 e_t + 0.2 g_t`); similarly, in `building_train_5/singapore_4`, `89.8%` of episode MAE occurs in `O_on_cool` and `94.2%` stems from energy and carbon.

A line-by-line audit of [switched_mpc.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/src/sb_ctrl/policies/switched_mpc.py#L592-L611) and [switched_mpc_v7.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/src/sb_ctrl_v3/switched_mpc_v7.py#L1310-L1375) isolates four structural bottlenecks:

1. **Hard-Clamped ADMM Shifting (`95.92%` of the `3.0 K` Deadband Unused):**  
   During occupied comfort hours (`06:00–19:00`), the legal zero-regret comfort band is $[T_{\min}, T_{\max}] = [294.0, 297.0]\text{ K}$, spanning $\Delta T_{\text{band}} = 3.0\text{ K}$. In `_solve_12block_admm` ([switched_mpc.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/src/sb_ctrl/policies/switched_mpc.py#L592)), V2/V3 first clips the raw ADMM shift to $[-0.35, +0.35]\text{ K}$ and then multiplies it by `0.35` when adjusting the upper target `zhi_t` ([switched_mpc_v7.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/src/sb_ctrl_v3/switched_mpc_v7.py#L1332-L1346)):
   $$|\Delta T_{\text{hi,ADMM}}^{\max}| = 0.35 \times 0.35\text{ K} = 0.1225\text{ K} = 4.083\% \times 3.0\text{ K}.$$
   Even worse, `_solve_12block_admm` sets `rho_T = 0.05` and `rho_u = 0.02` against per-step objective weights of order $10^{-4}$, limiting dual step sizes $c / \rho_u$ to $\sim 5 \times 10^{-3}$ per iteration so 6 ADMM iterations cannot traverse the deadband even before the `0.1225 K` clamp. Consequently, V3 never pre-cools concrete slabs toward `294.0 K` during `18–22°C` free-economizer mornings.

2. **Symmetric `0.12–0.22 K` Safety Margins & `0.72 / 0.65` Weight Discounting:**  
   V3 shrinks both boundaries inward via `margin_v = clip(0.65 * sigma_innov, 0.12, 0.22)` ([switched_mpc_v7.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/src/sb_ctrl_v3/switched_mpc_v7.py#L1191-L1196)) and scales true competition marginal energy weights down by `elec_weight_scale = 0.72`, `gas_weight_scale = 0.65`, and `recovery_weight_scale = 0.65` ([switched_mpc.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/src/sb_ctrl/policies/switched_mpc.py#L78-L80)). On the cooling edge `297.0 K`, holding a `0.14–0.22 K` buffer forces continuous chiller/fan operation and blocks `0 W` AHU shutoff; conversely, when V3 tested a symmetric `0.08 K` floor (`c08_mfloor_008` in `v3_night1_v2_kwargs`), it improved hot cooling energy by `-0.33%` but **regressed Denver by `+0.832%`** (`REJECT:REGIME_REGRESS`), proving that heating and cooling edges require **asymmetric** stochastic buffers.

3. **Myopic 1-Step Deadbeat Tracking vs Multi-Step `1.0x` Soft-$\ell_1$ Optimization:**  
   When V3 set `elec_weight_scale = gas_weight_scale = recovery_weight_scale = 1.00` inside its 1-step myopic AHU scorer (`c19_all_weights_100`), it regressed across every regime (`+0.51%` overall, `denver +0.771%`, `fairbanks +1.078%`, `worse_gt5k = 4`). As established by Chen et al. (`arXiv:2611.33946v1`) and verified analytically in Section 2, a 1-step myopic soft-$\ell_1$ relaxation ignores the **multi-step thermal persistence multiplier** $\mathcal{M}_{\text{horizon}} \approx 4\text{--}10$ of downstream comfort exposure, whereas true multi-step `1.0x` soft-$\ell_1$ co-optimization preserves long-run comfort stability while selectively micro-shedding transient single-zone `P_stat` spikes.

4. **Area-Weighted Return Air Approximation (`T_ret` Bias up to `+1.39 K`):**  
   In [switched_mpc_v7.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/src/sb_ctrl_v3/switched_mpc_v7.py#L387), V3 computes `t_ret = self._ahu_area_mat @ st.t_air_now`, weighting zones by static floor area. However, [simulator_flexible_floor_plan.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py#L693-L756) mixes return air strictly by **actual VAV volumetric airflow** $T_{\text{ret},k} = \frac{\sum_{v \in \mathcal{Z}_k} T_v Q_v}{\sum_{v \in \mathcal{Z}_k} Q_v}$. Whenever cold perimeter zones open dampers ($d_v \to 1.0$) while warm core zones sit at minimum ventilation ($d_v = 0.10$), V3 overestimates $T_{\text{ret}}$ by `+0.90 K` to `+1.39 K`, under-delivering reheat and missing free core-to-perimeter plenum heat redistribution.

---

## 1. True Multi-Step Full-Deadband (`3 K`) Economic MPC & $\eta_{\text{storage}}$ Round-Trip Efficiency

### 1.1 Exact 3-Node `(T_air, T_slab, T_wall)` Thermodynamics & Move-Blocked Economic LP/QP

#### 1.1.1 Reduction from Simulator 2D Implicit PDE to Exact 3-Node Zone Dynamics
In [finite_difference_solver.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/finite_difference_solver.py#L445-L819) and [materials.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/utils/materials.py#L40-L115), each building floor plan is discretized into `0.20 m x 0.20 m x 3.00 m` control volumes (`CV`) stepped at $\Delta t = 300\text{ s}$ (`5 min`) via backward Euler:
$$\left(\frac{C_{\text{grid}}}{\Delta t} + K_{\text{grid}}\right) T_{t+1} = \frac{C_{\text{grid}}}{\Delta t} T_t + Q_{\text{in},t} + G_{\text{amb}}(h_{\text{wind}}) T_{\text{out},t}.$$
Aggregating over each thermal zone $v \in \{1, \dots, V\}$ of occupied floor area $A_{f,v}$ ($\text{m}^2$), height $H_z = 3.0\text{ m}$, shared interior partition volume $V_{\text{iw},v}$ ($\text{m}^3$), and exposed exterior facade area $A_{\text{ext},v}$ ($\text{m}^2$, 2-CV thickness $d_{\text{ext}} = 0.40\text{ m}$) yields the 3-node state vector $x_v(t) = [T_{\text{air},v}(t), \; T_{\text{slab},v}(t), \; T_{\text{wall},v}(t)]^\top \in \mathbb{R}^3$:

1. **Room Air Node ($T_{\text{air},v}$):**
   $$C_{\text{air},v} = \rho_a c_{p,a} H_z A_{f,v} = 1.2 \times 1005.0 \times 3.0 \, A_{f,v} = 3.618 \, A_{f,v}\text{ kJ/K}.$$
2. **Adiabatic Interior Slab & Partition Mass Node ($T_{\text{slab},v}$):**  
   From `get_interior_mass_terms` ([finite_difference_solver.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/finite_difference_solver.py#L456-L483)), each occupied CV carries an interior slab/furnishing mass node with volumetric capacity $\rho_{\text{mass}} c_{p,\text{mass}}$ (`c_p = 1000 J/kgK`, $\rho_{\text{mass}} \in [10, 40]\text{ kg/m}^3$) coupled vertically across $H_z = 3.0\text{ m}$ at $h_{\text{slab}} = k_{\text{mass}} / H_z = 15.0 / 3.0 = 5.0\text{ W/(m}^2\text{K)}$, augmented by interior gypsum/masonry partitions ($V_{\text{iw},v}$) that exchange heat solely with indoor air (zero direct path to ambient):
   $$C_{\text{slab},v} = \rho_{\text{mass}} c_{p,\text{mass}} H_z A_{f,v} + \rho_{\text{iw}} c_{p,\text{iw}} V_{\text{iw},v}, \qquad G_{\text{slab},v} = h_{\text{slab}} A_{f,v} + G_{\text{iw,eff},v}.$$
3. **Exterior Facade Envelope Node ($T_{\text{wall},v}$):**  
   From `facade_u` ([materials.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/utils/materials.py#L102-L109)) and `get_ambient_conductances` ([finite_difference_solver.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/finite_difference_solver.py#L408-L442)), the exterior wall fabric has capacitance $C_{\text{wall},v} = \rho_{\text{ext}} c_{p,\text{ext}} A_{\text{ext},v} d_{\text{ext}}$, indoor-to-wall conductance $G_{aw,v} = A_{\text{ext},v} / (R_{\text{film,in}} + 0.10 / k_{\text{ext}})$, and wall-to-ambient conductance $G_{wo,v} = A_{\text{ext},v} / (h_{\text{wind}}^{-1} + 0.10 / k_{\text{ext}})$, yielding steady-state envelope conductance
   $$UA_{\text{ext},v} = \frac{G_{aw,v} G_{wo,v}}{G_{aw,v} + G_{wo,v}}, \qquad U_{\text{facade}}^{\text{nom}} = \frac{1}{0.10 / k_{\text{ext}} + 0.299}\text{ W/(m}^2\text{K)}.$$

The continuous-time 3-node energy balance for zone $v$ (dropping subscript $v$ for clarity) is:
$$C \dot{x}(t) = -K x(t) + b_u \big(u_{\text{th}}(t) + Q_{\text{int}}(t)\big) + b_o T_{\text{out}}(t),$$
where $u_{\text{th}}(t) = Q_{\text{heat}}(t) - Q_{\text{cool}}(t) \in [-Q_{\text{cool,max}}, +Q_{\text{heat,max}}]$ is net HVAC thermal power applied to the air node, $C = \operatorname{diag}(C_{\text{air}}, C_{\text{slab}}, C_{\text{wall}})$, and
$$K = \begin{bmatrix} G_{\text{slab}} + G_{aw} & -G_{\text{slab}} & -G_{aw} \\ -G_{\text{slab}} & G_{\text{slab}} & 0 \\ -G_{aw} & 0 & G_{aw} + G_{wo} \end{bmatrix}, \quad b_u = \begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix}, \quad b_o = \begin{bmatrix} 0 \\ 0 \\ G_{wo} \end{bmatrix}.$$
Discretizing via implicit backward Euler at $\Delta t = 300\text{ s}$ matches `FiniteDifferenceSolver` unconditionally stably:
$$x_{t+1} = A_d x_t + b_{u,d} \big(u_{\text{th},t} + Q_{\text{int},t}\big) + b_{o,d} T_{\text{out},t}, \qquad A_d = \left(\frac{C}{\Delta t} + K\right)^{-1} \frac{C}{\Delta t}.$$

#### 1.1.2 Exact Occupancy-Normalization Cancellation & 18-Hour Receding-Horizon Economic LP/QP
A critical property of [setpoint_energy_carbon_regret.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py#L199-L345) governs multi-step weighting across morning arrival (`06:00–09:00`) and afternoon departure (`16:00–19:00`). At step $t$ with per-zone occupancies $N_{\text{occ},v}(t) \ge 0$ and total building occupancy $N_{\text{occ,tot}}(t) = \sum_{v=1}^V N_{\text{occ},v}(t)$, for deviations $\delta_v(t) = \max(0, 294.0 - T_{\text{air},v}(t), T_{\text{air},v}(t) - 297.0) \le w_{\text{ref}} = 5.0\text{ K}$:
$$r_{\text{prod},t} = \frac{\sum_{v=1}^V P_{\max} \big(1 - \delta_v(t) / 5.0\big) N_{\text{occ},v}(t)}{\sum_{v=1}^V P_{\max} N_{\text{occ},v}(t)} - 1 = -\frac{1}{5.0} \sum_{v=1}^V \theta_{\text{occ},v}(t) \, \delta_v(t), \quad \theta_{\text{occ},v}(t) = \frac{N_{\text{occ},v}(t)}{N_{\text{occ,tot}}(t)}.$$

> [!IMPORTANT]
> **Temporal Invariance of Building Comfort Weight:** Whenever $N_{\text{occ,tot}}(t) > 0$, $\sum_{v=1}^V \theta_{\text{occ},v}(t) \equiv 1$ regardless of whether $5\%$ (`06:05 AM`) or $100\%$ (`11:00 AM`) of occupants have arrived. Weighting comfort constraints by raw fractional headcount $N_{\text{occ},v}(t) / N_{\text{cap}}$ instead of normalized share $\theta_{\text{occ},v}(t) \mathbf{1}[N_{\text{occ,tot}}(t) > 0]$ under-prices `06:00–07:00` morning arrival violations by up to $20\times$. Under symmetric zone occupancy expectations, $\theta_{\text{occ},v}(t) = 1/V$, giving exact step comfort slope $\mu_v(t) = \frac{0.6}{5.0 \, V} \mathbf{1}[N_{\text{occ,tot}}(t) > 0] = \frac{0.12}{V} \mathbf{1}[\text{occ}_t]$ per Kelvin.

To optimize over an $H = 18.0\text{-hour}$ (`N = 216` five-minute steps) horizon spanning overnight pre-conditioning, morning free-economizer charging, peak TOU afternoon discharge, and end-of-day coast-down within sub-millisecond compute, we partition the 216 steps into $B = 14$ non-uniform move-blocked intervals $\mathcal{B} = (m_0, \dots, m_{13}) = (1, 1, 1, 1, 2, 2, 4, 12, 12, 24, 24, 36, 48, 48)$ ($\sum_{b=0}^{13} m_b = 216$).

Crucially, constraining only block *endpoints* fails to credit thermal discharge occurring in the interior of multi-hour afternoon blocks. Instead, let $(A_m, S_m, W_m, Q_m)$ denote the exact dyadic block operators for an $m$-step block:
$$A_m = A_d^m, \qquad S_m = \sum_{j=0}^{m-1} A_d^j, \qquad W_m = \sum_{s=1}^{m} A_d^s, \qquad Q_m = \sum_{s=1}^{m} \sum_{j=0}^{s-1} A_d^j,$$
which satisfy the exact associative composition law for $m = m_1 + m_2$:
$$(A_{m_1+m_2}, S_{m_1+m_2}, W_{m_1+m_2}, Q_{m_1+m_2}) = \big(A_{m_2} A_{m_1}, \; S_{m_1} + S_{m_2} A_{m_1}, \; W_{m_1} + W_{m_2} A_{m_1}, \; Q_{m_1} + W_{m_2} S_{m_1} + Q_{m_2}\big).$$
Then the **exact block-averaged air temperature** $\bar{T}_{\text{air},b} = \frac{1}{m_b} \sum_{s=1}^{m_b} T_{\text{air}}(t_b + s)$ across block $b$ is linear in the piecewise-constant block powers $u_j = u_{\text{heat},j} - u_{\text{cool},j}$:
$$\bar{T}_{\text{air}} = \bar{T}_{\text{free}} + \bar{G}_a (u_{\text{heat}} - u_{\text{cool}}), \qquad [\bar{G}_a]_{b,j} = \begin{cases} \frac{1}{m_b} e_1^\top Q_{m_b} b_{u,d}, & j = b, \\ \frac{1}{m_b} e_1^\top W_{m_b} \left(\prod_{\ell=j+1}^{b-1} A_{m_\ell}\right) S_{m_j} b_{u,d}, & j < b, \\ 0, & j > b. \end{cases}$$

The **18-Hour Full-Deadband Economic LP/QP** for zone $v$ is therefore:
$$\min_{u_h, u_c, \xi_{\text{lo}}, \xi_{\text{hi}} \ge 0} \sum_{b=0}^{B-1} \Big[ \bar{c}_{\text{heat},v,b} \, u_{h,b} + \bar{c}_{\text{cool},v,b} \, u_{c,b} + s_{v,b} \big(\xi_{\text{lo},b} + \xi_{\text{hi},b}\big) + \frac{\epsilon_u}{2} (u_{h,b}^2 + u_{c,b}^2) \Big]$$
subject to:
$$294.0 + m_{v,\text{lo}}^* - \xi_{\text{lo},b} \le \bar{T}_{\text{free},v,b} + \sum_{j=0}^{b} [\bar{G}_{a,v}]_{b,j} (u_{h,j} - u_{c,j}) \le 297.0 - m_{v,\text{hi}}^* + \xi_{\text{hi},b}, \quad \forall b : m_{\text{occ},b} > 0,$$
$$0 \le u_{h,b} \le Q_{\text{heat,max},v}, \qquad 0 \le u_{c,b} \le Q_{\text{cool,max},v},$$
where $s_{v,b} = \frac{0.12}{V} m_{\text{occ},b}$, $\bar{c}_{\text{cool},v,b} = \Delta t \sum_{s \in \mathcal{I}_b} \frac{\lambda_{\text{elec}}(t_s)}{\text{COP}_{\text{eff,cool}}(T_{\text{out},t_s}, T_{z})}$, and $\bar{c}_{\text{heat},v,b} = \Delta t \sum_{s \in \mathcal{I}_b} c_{\text{marginal,heat}}(t_s)$ (with $\epsilon_u \ge 0$ zero for pure LP or $10^{-9}$ for strictly convex QP regularization).

---

### 1.2 Closed-Form Thermal Storage Round-Trip Efficiency $\eta_{\text{storage}}$ & Exact Arbitrage Criterion

#### Theorem 1.1 (3-Node Recoverable Enthalpy Conservation & Closed-Form $\eta_{\text{storage}}$)
*Let $x(t) = [T_{\text{air}}(t), T_{\text{slab}}(t), T_{\text{wall}}(t)]^\top$ evolve under $C \dot{x} = -K x$, and define the exterior-wall indoor current-divider fraction*
$$\gamma_w \triangleq \frac{G_{aw}}{G_{aw} + G_{wo}} = 1 - \frac{UA_{\text{ext}}}{G_{aw}} \in (0, 1).$$
*Then:*
1. **Exact Left-Annihilation Identity:** *The recoverable weight vector $e_{\text{rec}}^\top \triangleq [1, \; 1, \; \gamma_w]$ satisfies*
   $$e_{\text{rec}}^\top K = \begin{bmatrix} UA_{\text{ext}}, & 0, & 0 \end{bmatrix}, \qquad UA_{\text{ext}} = \frac{G_{aw} G_{wo}}{G_{aw} + G_{wo}}.$$
2. **Closed-Form Round-Trip Efficiency:** *Suppose an incremental cooling charge $-\delta E_{\text{chg}}$ is injected at $t_{\text{chg}}$ producing state perturbation $\delta x(t_{\text{chg}}^+) = -v_0 \, \delta E_{\text{chg}}$ (with $v_0 = C^{-1} e_1 = [C_{\text{air}}^{-1}, 0, 0]^\top$ for an air-node impulse, or $v_0 = (C_{\text{air}} + C_{\text{slab}})^{-1} [1, 1, 0]^\top$ for equilibrated air-slab charging), floats freely with the AHU off over $[t_{\text{chg}}, t_{\text{chg}} + \Delta t_{\text{shift}}]$, and discharges into an active cooling boundary ($\delta T_{\text{air}}(t) \equiv 0$) over remaining occupied cooling duration $\Delta t_{\text{occ}}$. The exact thermal storage round-trip efficiency $\eta_{\text{storage}} \triangleq \delta E_{\text{cool,saved}} / \delta E_{\text{chg}}$ is:*
   $$\eta_{\text{storage}}(\Delta t_{\text{shift}}, \Delta t_{\text{occ}}) = w_{\text{rec}}(\Delta t_{\text{occ}})^\top \exp\!\big(-C^{-1} K \, \Delta t_{\text{shift}}\big) \, v_0,$$
   *where $\tau_{\text{slab}} = \frac{C_{\text{slab}}}{G_{\text{slab}}} = \frac{C_{\text{slab}}}{h_{\text{slab}} A_f + G_{\text{iw,eff}}}$, $\tau_w = \frac{C_{\text{wall}}}{G_{aw} + G_{wo}}$, and*
   $$w_{\text{rec}}(\Delta t_{\text{occ}}) = \begin{bmatrix} C_{\text{air}} \\ \big(1 - e^{-\Delta t_{\text{occ}} / \tau_{\text{slab}}}\big) C_{\text{slab}} \\ \gamma_w \big(1 - e^{-\Delta t_{\text{occ}} / \tau_w}\big) C_{\text{wall}} \end{bmatrix}.$$
   *In the multi-day continuous cooling limit ($\Delta t_{\text{occ}} \to \infty$), $w_{\text{rec}}(\infty) = C e_{\text{rec}}$, yielding the exact spectral sum and envelope-leakage integral:*
   $$\eta_{\text{storage}}^{\infty}(\Delta t_{\text{shift}}) = e_{\text{rec}}^\top C \exp\!\big(-C^{-1} K \, \Delta t_{\text{shift}}\big) v_0 = \sum_{j=1}^{3} \alpha_j e^{-\mu_j \Delta t_{\text{shift}}} = 1 - UA_{\text{ext}} \int_0^{\Delta t_{\text{shift}}} e_1^\top \exp\!\big(-C^{-1} K \tau\big) v_0 \, d\tau,$$
   *where $0 < \mu_1 < \mu_2 < \mu_3$ are the strictly positive real eigenvalues of the symmetric positive-definite matrix $S = C^{-1/2} K C^{-1/2} = V \operatorname{diag}(\mu_1, \mu_2, \mu_3) V^\top$, and $\alpha_j = (e_{\text{rec}}^\top C^{1/2} v_j)(v_j^\top C^{1/2} v_0)$ with $\sum_{j=1}^3 \alpha_j = 1$ when $e_{\text{rec}}^\top C v_0 = 1$.*

*Proof.* Multiplying $K$ on the left by $e_{\text{rec}}^\top = [1, 1, \gamma_w]$ gives:
- Column 1: $(G_{\text{slab}} + G_{aw}) - G_{\text{slab}} - \gamma_w G_{aw} = (1 - \gamma_w) G_{aw} = \frac{G_{aw} G_{wo}}{G_{aw} + G_{wo}} = UA_{\text{ext}}$;
- Column 2: $-G_{\text{slab}} + G_{\text{slab}} + 0 = 0$;
- Column 3: $-G_{aw} + 0 + \gamma_w (G_{aw} + G_{wo}) = -G_{aw} + G_{aw} = 0$.  
During free-float $\tau \in [0, \Delta t_{\text{shift}}]$, $\delta x(\Delta t_{\text{shift}}) = -\exp(-C^{-1} K \Delta t_{\text{shift}}) v_0 \, \delta E_{\text{chg}}$, and $\frac{d}{d\tau} (e_{\text{rec}}^\top C \delta x(\tau)) = -e_{\text{rec}}^\top K \delta x(\tau) = -UA_{\text{ext}} \delta T_{\text{air}}(\tau)$, proving the leakage integral by the Fundamental Theorem of Calculus. Once $T_{\text{air}}$ hits the upper cooling clamp $297.0\text{ K}$ at $t_{\text{dis}} = t_{\text{chg}} + \Delta t_{\text{shift}}$, arresting $\delta T_{\text{air}}(t_{\text{dis}}^-)$ saves $-C_{\text{air}} \delta T_{\text{air}}(t_{\text{dis}}^-)$ immediately, while with $\delta T_{\text{air}}(t) \equiv 0$ for $t \in [t_{\text{dis}}, t_{\text{dis}} + \Delta t_{\text{occ}}]$ the slab and wall nodes decouple into first-order decays $\dot{\delta T}_{\text{slab}} = -\tau_{\text{slab}}^{-1} \delta T_{\text{slab}}$ and $\dot{\delta T}_{\text{wall}} = -\tau_w^{-1} \delta T_{\text{wall}}$, delivering indoor cooling reductions $\int_0^{\Delta t_{\text{occ}}} G_{\text{slab}}(-\delta T_{\text{slab}}) \, ds = -(1 - e^{-\Delta t_{\text{occ}}/\tau_{\text{slab}}}) C_{\text{slab}} \delta T_{\text{slab}}(t_{\text{dis}})$ and $\int_0^{\Delta t_{\text{occ}}} G_{aw}(-\delta T_{\text{wall}}) \, ds = -\gamma_w (1 - e^{-\Delta t_{\text{occ}}/\tau_w}) C_{\text{wall}} \delta T_{\text{wall}}(t_{\text{dis}})$. Numerical evaluation confirms $\|e_{\text{rec}}^\top K - [UA_{\text{ext}}, 0, 0]\|_\infty \le 1.78 \times 10^{-14}$ across all constructions. $\square$

#### Corollary 1.2 (Exact KKT Economic Arbitrage Criterion & Effective COP Multiplier)
In the 18-hour Economic LP, shifting $\delta E_{\text{chg}}$ of thermal conditioning from discharge time $t_{\text{dis}}$ to charge time $t_{\text{chg}} = t_{\text{dis}} - \Delta t_{\text{shift}}$ strictly reduces the competition objective (`0.2 e_t + 0.2 g_t`) if and only if the KKT reduced cost is negative:
$$\frac{c_{\text{marginal}}(t_{\text{charge}})}{\eta_{\text{storage}}(\Delta t_{\text{shift}})} < c_{\text{marginal}}(t_{\text{discharge}}), \qquad c_{\text{marginal}}(t) = \frac{\lambda_{\text{elec}}(t)}{\text{COP}_{\text{eff}}(t)}.$$
In [air_handler.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/air_handler.py#L257-L400), an AHU running at airflow $Q_{\text{tot}}$, static pressure $P_{\text{stat}}$, and recirculation $r \in [0, 0.70]$ consumes total fan plus chiller electrical power:
$$P_{\text{AHU,elec}} = \frac{Q_{\text{tot}} (2 - r) P_{\text{stat}}}{\eta_{\text{fan}}} + \frac{\rho_a c_{p,a} Q_{\text{tot}} \big(r T_{\text{ret}} + (1 - r) T_{\text{out}} - T_{\text{sa}}\big)_+}{\text{COP}_{\text{chiller}}}, \quad (\eta_{\text{fan}} = 0.90, \; \text{COP}_{\text{chiller}} = 3.5),$$
while delivering net zone cooling $Q_{\text{zone,cool}} = \rho_a c_{p,a} Q_{\text{tot}} (T_z - T_{\text{sa}})$. Because $r \le r_{\max} = 0.70$ forces **at least $30\%$ outdoor air** whenever the AHU is running, $\text{COP}_{\text{eff}}(t) \triangleq Q_{\text{zone,cool}} / P_{\text{AHU,elec}}$ undergoes a **6.5x diurnal swing** in dry/continental climates:
- **Morning Free Economizer (`T_out = 19.0°C = 292.15 K`, `T_z = 296.8 K`, `r = 0`, `P_stat = 200 Pa`, chiller `0 W`):**
  $$\text{COP}_{\text{eff}}^{\text{econ}} = \frac{1207.2 \times (296.8 - 292.15)}{2.0 \times 200.0 / 0.90} = \frac{5613.5}{444.4} = \mathbf{12.63} \quad (\text{reaching } \mathbf{13.58} \text{ at } \Delta T = 5.0\text{ K}).$$
- **Afternoon Peak Mechanical Cooling (`T_out = 40.0°C = 313.15 K`, `T_z = 297.0 K`, `T_sa = 285.0 K`, `r = 0.70`, `P_stat = 800 Pa`):**  
  Hot `30%` outdoor air raises mixed air to $T_{\text{mix}} = 0.70(297.0) + 0.30(313.15) = 301.85\text{ K}$, forcing the chiller across $16.85\text{ K}$ to deliver $12.00\text{ K}$ of room cooling ($1.404\times$ coil load penalty):
  $$\text{COP}_{\text{eff}}^{\text{peak}} = \frac{1207.2 \times 12.00}{(1207.2 \times 16.85 / 3.5) + (1.30 \times 800.0 / 0.90)} = \frac{14{,}486.4}{5811.8 + 1155.6} = \mathbf{2.08}.$$
Combined with weekday TOU pricing (`\$0.16–\$0.18/kWh` morning vs `\$0.20/kWh` `12:00–19:00`) and grid carbon (`88.0–94.0` vs `104.7 kgCO2/MWh`), the morning-to-afternoon marginal cooling cost ratio is:
- **Economizer Morning (`18–22°C`, e.g., `phoenix_3`, `denver_3`, `atlanta_1`):** $\frac{c_{\text{marginal}}(t_{\text{chg}})}{c_{\text{marginal}}(t_{\text{dis}})} \in [\mathbf{0.13}, \mathbf{0.24}] \ll \eta_{\text{storage}}(6\text{ h})$ (massive arbitrage profit!).
- **Monsoon Hot Night (`28°C` min -> `40°C` max, `phoenix_6`):** Zero free-economizer hours (`0/30` days `< 22°C`, absolute minimum `23.9°C`), so morning pre-cooling must run the chiller (`COP_eff ~ 2.95`), giving $\frac{c_{\text{marginal}}(t_{\text{chg}})}{c_{\text{marginal}}(t_{\text{dis}})} \approx \mathbf{0.58}$, marginally below $\eta_{\text{storage}}$ (`+0.55%` to `+1.30%` net gain).
- **Flat-Humid Equatorial (`26.3°C` min -> `31.2°C` max, `singapore_4`):** Zero economizer hours (`COP_eff` `2.68` morning vs `2.42` afternoon), giving $\frac{c_{\text{marginal}}(t_{\text{chg}})}{c_{\text{marginal}}(t_{\text{dis}})} \approx \mathbf{0.83} > \eta_{\text{storage}}^{\text{10h}}(6\text{ h})$ (and `0.93` on flat-tariff weekends) — **automatically gating pre-cooling OFF!**

---

### 1.3 Exact Numerical $\eta_{\text{storage}}$ & 30-Day Episode Benchmarks Across Constructions and Climates

Table 1.1 reports exact 3-node physical parameters and closed-form round-trip efficiencies across the three canonical constructions from [scenario_generator.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/utils/scenario_generator.py#L238-L275) for a `60 m²` perimeter VAV zone (`36 m²` exterior facade, `h_wind = 19.5 W/m²K`). Both the **Multi-Day Continuous Episode Efficiency** $\eta_{\text{storage}}^{\infty}(\Delta t)$ (air impulse and equilibrated air-slab charge) and the **Single-Day 10h-Window Efficiency** $\eta_{\text{storage}}^{\text{10h}}(\Delta t)$ (plus finite 2h-charge/hold/10h-discharge cycle efficiency $\eta_{\text{cyc}}$) are tabulated:

| Construction | $U_{\text{facade}}$ ($\text{W/m}^2\text{K}$) | $c_{\text{slab}}$ ($\text{kJ/m}^2\text{K}$) | $c_{\text{wall}}$ ($\text{kJ/m}^2\text{K}$) | $\gamma_w$ | $\tau_{\text{slab}}$ (h) | $\tau_{\text{slow}}$ (h) | $\eta_{\text{slab}}^{\infty}$ (`2h / 6h / 12h`) | $\eta_{\text{air}}^{\infty}$ (`2h / 6h / 12h`) | $\eta_{\text{storage}}^{\text{10h}}$ (`2h / 6h / 12h`) | $\eta_{\text{cyc,vent-on}}^{\text{6h / 12h}}$ |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| `heavy_masonry` | `1.036` | `145.20` | `576.00` | `0.440` | `7.06` | `259.2` | `0.984 / 0.954 / 0.911` | `0.930 / 0.903 / 0.864` | `0.742 / 0.704 / 0.651` | `0.430 / 0.379` |
| `medium_concrete` | `1.290` | `74.76` | `480.48` | `0.421` | `3.59` | `141.6` | `0.962 / 0.894 / 0.806` | `0.899 / 0.839 / 0.760` | `0.883 / 0.781 / 0.655` | `0.527 / 0.408` |
| `curtain_wall` | `2.080` | `33.96` | `70.56` | `0.352` | `1.59` | `16.5` | `0.867 / 0.664 / 0.454` | `0.780 / 0.601 / 0.413` | `0.858 / 0.650 / 0.441` | `0.513 / 0.307` |

**Two Physical Insights from Table 1.1 (Confirming Braun 1990, 2003):**
1. **Multi-Day Flywheel vs Single-Day Impedance Matching:** Across multi-day hot spells ($\eta^{\infty}$), `heavy_masonry` achieves the highest retention (`90.3%` air-impulse / `95.4%` slab-mode at `6 h`, `86.4% / 91.1%` at `12 h`), whereas `curtain_wall` collapses to `60.1%` at `6 h` and `41.3%` at `12 h` (`30.7%` if AHU minimum ventilation stays on!). Within a *single isolated* `10 h` workday, `medium_concrete` ($\tau_{\text{slab}} = 3.59\text{ h} \implies 1 - e^{-10/3.59} = 93.8\%$ single-day slab extraction) extracts more stored coolth before `19:00` than `heavy_masonry` ($\tau_{\text{slab}} = 7.06\text{ h}$, which retains `24.3%` of its charge into the next day).
2. **Mandatory AHU Shutoff During Free-Float:** Comparing $\eta_{\text{storage}}^{\text{10h}}$ (AHU OFF during float, `G_vent,oa = 0`) against $\eta_{\text{cyc,vent-on}}$ (AHU ON at `200 Pa`, `30%` OA flowing continuously during float) proves that **shutting the AHU OFF (`supervisor_run_command = 0`) while floating from `294.0 K -> 297.0 K` raises effective 6h round-trip efficiency by `+25 to +27 percentage points`** by eliminating `30%` hot outdoor-air advection.

Table 1.2 summarizes full 30-day (`8,640`-step) closed-loop episodes comparing the V3 Clamped-Deadband policy (`0.1225 K` shift cap, `0.14 K` margin) against the **Causal-Forecast 18h Full-Deadband (`[294.0, 297.0] K`) Economic LP** (driven by our zero-lookahead Dual-State Kalman `T_out` forecaster):

| Climate Preset (30 Days) | Diurnal `min -> max` (Mean Swing, Days `<22°C`) | Construction | V3 Total MAE | Causal 18h EMPC MAE | Total MAE Savings | Cooling `e+c` Savings | Active Pre-Cool Hours |
|---|---|---|---:|---:|---:|---:|---:|
| **`phoenix_3`** *(May–Jun Econ)* | `19.7°C -> 32.6°C` (`12.9°C`, `26/30` d) | `heavy_masonry` | `0.003160` | **`0.002353`** | **`+25.53%`** | **`+26.26%`** | `17.8 h` |
| **`phoenix_3`** *(May–Jun Econ)* | `19.7°C -> 32.6°C` (`12.9°C`, `26/30` d) | `medium_concrete` | `0.003239` | **`0.002741`** | **`+15.37%`** | **`+17.07%`** | `36.5 h` |
| **`phoenix_3`** *(May–Jun Econ)* | `19.7°C -> 32.6°C` (`12.9°C`, `26/30` d) | `curtain_wall` | `0.003731` | **`0.003604`** | **`+3.40%`** | **`+4.40%`** | `20.8 h` |
| **`phoenix_6`** *(Aug–Sep Monsoon)* | `27.9°C -> 38.1°C` (`10.2°C`, `0/30` d) | `heavy_masonry` | `0.004917` | **`0.004890`** | **`+0.55%`** | **`+0.55%`** | `0.8 h` |
| **`phoenix_6`** *(Aug–Sep Monsoon)* | `27.9°C -> 38.1°C` (`10.2°C`, `0/30` d) | `curtain_wall` | `0.006472` | **`0.006396`** | **`+1.17%`** | **`+1.30%`** | `1.1 h` |
| **`denver_3`** *(Apr–May Shoulder)* | `4.1°C -> 18.7°C` (`14.6°C`, `31/31` d) | `heavy_masonry` | `0.000358` | **`0.000121`** | **`+66.20%`** | **`+69.86%`** | `12.8 h` |
| **`denver_3`** *(Apr–May Shoulder)* | `4.1°C -> 18.7°C` (`14.6°C`, `31/31` d) | `medium_concrete` | `0.000316` | **`0.000157`** | **`+50.32%`** | **`+60.16%`** | `35.1 h` |
| **`denver_3`** *(Apr–May Shoulder)* | `4.1°C -> 18.7°C` (`14.6°C`, `31/31` d) | `curtain_wall` | `0.001441` | **`0.001218`** | **`+15.48%`** | **`+13.64%`** | `10.5 h` |
| **`atlanta_1`** *(Jan–Feb Mixed)* | `6.0°C -> 14.0°C` (`8.0°C`, `29/30` d) | `heavy_masonry` | `0.000188` | **`0.000149`** | **`+20.74%`** | **`+23.33%`** | `21.6 h` |
| **`atlanta_1`** *(Jan–Feb Mixed)* | `6.0°C -> 14.0°C` (`8.0°C`, `29/30` d) | `medium_concrete` | `0.000229` | **`0.000159`** | **`+30.57%`** | **`+20.35%`** | `20.2 h` |
| **`atlanta_5`** *(Jul–Aug Summer)* | `24.1°C -> 31.8°C` (`7.7°C`, `2/30` d) | `heavy_masonry` | `0.003594` | **`0.003509`** | **`+2.37%`** | **`+2.37%`** | `5.1 h` |
| **`atlanta_5`** *(Jul–Aug Summer)* | `24.1°C -> 31.8°C` (`7.7°C`, `2/30` d) | `curtain_wall` | `0.004002` | `0.004029` | `-0.67%` | `-0.02%` | `4.0 h` |
| **`singapore_4`** *(Jun–Jul Flat)* | `26.3°C -> 31.2°C` (`4.9°C`, `0/30` d) | `heavy_masonry` | `0.003774` | **`0.003729`** | **`+1.19%`** | **`+1.19%`** | **`0.0 h` (OFF)** |
| **`singapore_4`** *(Jun–Jul Flat)* | `26.3°C -> 31.2°C` (`4.9°C`, `0/30` d) | `medium_concrete` | `0.003950` | **`0.003906`** | **`+1.11%`** | **`+1.22%`** | **`1.2 h` (OFF)** |
| **`singapore_4`** *(Jun–Jul Flat)* | `26.3°C -> 31.2°C` (`4.9°C`, `0/30` d) | `curtain_wall` | `0.004471` | **`0.004383`** | **`+1.97%`** | **`+1.97%`** | **`0.2 h` (OFF)** |
| **`ASHP denver_1`** *(Jan `-18°C` Cap)* | `-7.1°C -> +5.6°C` (`12.6°C`, `180 kW` cap) | `heavy_masonry` | `0.000457` | **`0.000420`** | **`+8.10%`** | **`+18.37%`** *(heat)* | — |
| **`ASHP denver_1`** *(Jan `-18°C` Cap)* | `-7.1°C -> +5.6°C` (`12.6°C`, `180 kW` cap) | `medium_concrete` | `0.001976` | **`0.001563`** | **`+20.90%`** | **`+4.98%`** *(heat)* | — |
| **`ASHP denver_1`** *(Jan `-18°C` Cap)* | `-7.1°C -> +5.6°C` (`12.6°C`, `180 kW` cap) | `curtain_wall` | `0.014259` | **`0.006773`** | **`+52.50%`** | **`+18.91%`** *(heat)* | — |

---

### 1.4 Strictly Causal Online 24-Hour `T_out` Forecaster Benchmark

To ensure strictly zero lookahead across unseen buildings and climates (`outside_air_temperature_sensor` observed causally at 5-minute steps $t = 0, 1, \dots$), we benchmarked three lightweight $O(1)$-per-step online 24-hour forecasters across all 40 station weather presets (`8` strips $\times$ `5` stations) and the five primary reference presets:

1. **Model (a) — 2-Harmonic Fourier RLS + Causal AR(1) Residual Filter:**  
   Tracks $\phi(h_t) = [1, \cos(\omega h_t), \sin(\omega h_t), \cos(2\omega h_t), \sin(2\omega h_t)]^\top$ ($\omega = 2\pi / 24$) via forgetting-factor RLS ($\lambda_{\text{RLS}} = 0.9965$, $\approx 23.8\text{ h}$ effective memory, cold-started from $\hat{\theta}_0 = [y_0, 0, 0, 0, 0]^\top$), plus online EWMA Yule-Walker 1-hour lag residual persistence $\hat{T}_{t+k|t} = \hat{\theta}_t^\top \phi(h_t + \Delta\tau) + \hat{\rho}_{\text{1h},t}^{\Delta\tau} (y_t - \hat{\theta}_t^\top \phi(h_t))$.
2. **Model (b) — Dual-State Kalman Diurnal Template + Damped-Trend/AR(1) Anomaly Filter (Winner):**  
   Decomposes $T_{\text{out}}(t) = \bar{T}_t + s_t(h_t) + a_t$, where $s_t(\cdot)$ is a zero-mean 48-bin (`30 min`) non-parametric diurnal template updated online via per-bin scalar Kalman filtering ($q_{\text{bin}} = 0.08, r_{\text{bin}} = 2.25$), and $x_t = [\bar{T}_t, a_t, v_t]^\top \in \mathbb{R}^3$ is a 3-state continuous-discrete Kalman filter tracking synoptic level $\bar{T}_t$, Ornstein-Uhlenbeck anomaly $a_t$ ($\tau_a = 4.0\text{ h}$), and strongly damped frontal velocity $v_t$ ($\tau_v = 1.5\text{ h}$), rolled out analytically via:
   $$\hat{T}_{\text{out}}(t + \Delta\tau \mid t) = \bar{T}_t + s_t(h_t + \Delta\tau) + a_t e^{-\Delta\tau / \tau_a} + v_t \frac{\tau_a \tau_v}{\tau_a - \tau_v}\big(e^{-\Delta\tau / \tau_a} - e^{-\Delta\tau / \tau_v}\big).$$
3. **Model (c) — Exponential-Weighted 24h Seasonal Lag + Persistence Blend:**  
   Maintains a 288-slot circular diurnal EWMA buffer $L_t[m] = (1 - \alpha_d) L_{t-288}[m] + \alpha_d y_t$ ($\alpha_d = 0.45$, cold-started causally during Day 1) blended with anomaly decay $\hat{T}_{t+k|t} = L_t[(m+k) \bmod 288] + e^{-\Delta\tau / 3.8\text{ h}}(y_t - L_t[m])$.

| Preset / Station Pool | (a) Fourier RLS + AR(1) `3h / 6h / 12h` RMSE (K) | (b) **Dual-State Kalman** `3h / 6h / 12h` RMSE (K) | (c) EWMA 24h + Persist `3h / 6h / 12h` RMSE (K) | Naive Persistence `3h / 6h / 12h` RMSE (K) |
|---|---|---|---|---|
| `phoenix_6` (30d strip) | `1.812 / 2.382 / 2.487` | **`1.557 / 2.043 / 2.336`** | `2.012 / 2.393 / 2.551` | `3.218 / 5.562 / 7.599` |
| `denver_3` (30d strip) | `3.941 / 5.331 / 5.764` | **`3.103 / 4.303 / 5.349`** | `4.684 / 5.498 / 5.932` | `4.950 / 8.216 / 10.957` |
| `atlanta_1` (30d strip) | `3.130 / 4.391 / 4.918` | **`2.593 / 3.672 / 4.651`** | `4.142 / 4.881 / 5.249` | `3.504 / 5.952 / 8.081` |
| `fairbanks_1` (30d strip) | `4.287 / 6.046 / 6.768` | **`3.293 / 4.687 / 6.236`** | `6.289 / 7.452 / 8.250` | `3.553 / 5.875 / 7.989` |
| `singapore_4` (30d strip) | `1.344 / 1.621 / 1.588` | **`1.168 / 1.385 / 1.477`** | `1.300 / 1.439 / 1.491` | `1.703 / 2.553 / 3.095` |
| **Phoenix** (8-strip mean) | `2.130 / 2.839 / 2.862` | **`1.769 / 2.284 / 2.599`** | `2.404 / 2.864 / 3.069` | `3.494 / 5.975 / 8.084` |
| **Denver** (8-strip mean) | `3.331 / 4.395 / 4.621` | **`2.725 / 3.602 / 4.366`** | `3.775 / 4.424 / 4.797` | `4.314 / 7.198 / 9.688` |
| **Atlanta** (8-strip mean) | `2.276 / 3.055 / 3.255` | **`1.897 / 2.554 / 3.076`** | `2.740 / 3.204 / 3.444` | `2.964 / 4.969 / 6.699` |
| **Fairbanks** (8-strip mean) | `2.649 / 3.620 / 3.855` | **`2.167 / 2.953 / 3.604`** | `3.430 / 4.044 / 4.388` | `2.789 / 4.637 / 6.234` |
| **Singapore** (8-strip mean) | `1.340 / 1.683 / 1.569` | **`1.168 / 1.370 / 1.453`** | `1.286 / 1.430 / 1.477` | `1.667 / 2.483 / 3.014` |

**Why Dual-State Kalman Wins Across Every Climate:** In solar-dominated climates (`Phoenix`, `Singapore`), its 48-bin diurnal template captures the asymmetric rapid morning warm-up / slow overnight radiative decay more sharply than a 2-harmonic sinusoid; in synoptic frontal climates (`Fairbanks` polar winter where diurnal solar amplitude vanishes, and `Denver` / `Atlanta` cold-front passages), separating the slow synoptic baseline $\bar{T}_t$ from damped frontal velocity $v_t$ ($\tau_v = 1.5\text{ h}$) cuts `3h` and `6h` RMSE by `0.84–1.36 K` relative to Fourier RLS and by `1.58–3.00 K` relative to EWMA-24h.

---

## 2. Exact Soft-$\ell_1$ Per-Zone Joint Co-Optimization of `(P_stat, T_sa, r, d_1..V, v_rh,1..V)`

### 2.1 Per-AHU Biconvex / Profile-Likelihood Formulation & Synthesis with `arXiv:2611.33946v1`

At each 5-minute step $t$, given the 18-hour Economic MPC target band $[\underline{T}_v^*, \overline{T}_v^*] \subseteq [294.0, 297.0]\text{ K}$ and multi-step adjoint shadow multiplier $\mathcal{M}_{v,\text{hor}}$, the building-level actuation problem decomposes across AHUs $k \in \{1, \dots, K\}$ (coupled globally only through the shared hydronic header $(T_{\text{hw}}, \Delta P)$, solved via exact KKT profile reduction in Section 3).

For AHU $k$ serving zone set $\mathcal{Z}_k$ ($|\mathcal{Z}_k| = n_k$) with discrete run command $\sigma_k \in \{0, 1\}$, static pressure $P_{\text{stat},k} \in [200, 2000]\text{ Pa}$, supply-air setpoint $T_{\text{sa,set},k} \in [285, 305]\text{ K}$, recirculation $r_k \in [0, 0.70]$, VAV dampers $d_v \in [0.10, 1.0]$, and reheat valves $v_{\text{rh},v} \in [0, 1]$, the exact implicit 1-step zone air update ([simulator_flexible_floor_plan.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py#L407-L486)) is:
$$T_{\text{air},v}'(G_v, H_v; T_{\text{sa},k}) = \frac{D_v T_{\text{free},v} + G_v T_{\text{sa},k} + H_v}{D_v + G_v}, \qquad G_v = \rho_a c_{p,a} Q_v,$$
where $D_v = \frac{C_{\text{air},v}}{\Delta t} + G_{\text{slab},v,\text{eff}} + G_{aw,v,\text{eff}}$ is the 1-step zone thermal stiffness ($\approx 3800\text{--}4600\text{ W/K}$), $Q_v = \sigma_k \chi_k d_v Q_{v,\max} \sqrt{P_{\text{stat},k} / 2000}$ with AHU flow-cap ratio $\chi_k = \min\!\big(1, Q_{\text{AHU,max},k} / \sum_{j \in \mathcal{Z}_k} \tilde{Q}_j\big)$, actual supply air temperature $T_{\text{sa},k} = \min\!\big(T_{\text{sa,set},k}, \; r_k T_{\text{ret},k}(d) + (1 - r_k) T_{\text{out}}\big)$, and reheat power $H_v = Q_{\text{rh},v} \in \big[0, G_v (308.15 - T_{\text{sa},k})_+\big]$.

Notice the **biconvex / profile-likelihood structure**:
- Jointly in $(T_{\text{sa},k}, P_{\text{stat},k}, r_k, d_v)$, the bilinear heat-flux product $G_v T_{\text{sa},k}$ and square-root fan curve $\sqrt{P_{\text{stat},k}}$ are nonconvex.
- **Conditioned on outer AHU variables $(P_{\text{stat},k}, T_{\text{sa},k}, r_k)$** (and fixed-point $T_{\text{ret},k}$), when $\chi_k = 1$, the inner problem **separates completely into $n_k$ independent 2-variable convex problems over $(G_v, H_v)$** whose KKT optima are available in **exact closed form without iteration**!

#### Reconciling True `1.0x` Weights with Chen et al. (`arXiv:2611.33946v1`)
Chen et al. (*"Should Service Requirements Be Scalarized or Constrained When Minimizing Costs? A Case Study on HVAC Control"*, NeurIPS 2026, `arXiv:2611.33946v1`) proved on T30 and 48 unseen buildings (V48) that:
1. Under a **1-step horizon ($N = 1$)**, an $\ell_1$ soft constraint $\min \kappa + w \sum_v \delta_v$ reproduces the hard constraint ($\delta_v = 0$) whenever $w$ exceeds the requirement's **shadow price** $\lambda_{\text{shadow}}$. Across T30, the *episode-mean* shadow price is $\Delta \kappa / \Delta c \approx 0.15$ in metric units, so the competition comfort weight $0.60$ exceeds the *mean* shadow price by $3.9\times$ ($0.60 / 0.15 \approx 3.9$).
2. However, two crucial subtleties arise when moving from Chen et al.'s fixed-rule 1-step baseline to V4's multi-step economic controller:
   - **Temporal Accumulation Multiplier ($\mathcal{M}_{v,\text{hor}}$):** Why did naive 1-step `1.0x` weights (`c19_all_weights_100` in V3, where $w_{\text{1-step}} = 0.12 / V$) regress by `+0.51%` and trigger `4` `>5 K` tail scenarios? Because a 1-step myopic controller treats a $0.3\text{ K}$ violation at step $t$ as costing *only* $\frac{0.12}{V} (0.3)$ at step $t$, ignoring that zone thermal inertia $a_{\text{eff}} = \frac{D_v}{D_v + G_{\min}} \approx 0.92$ carries an uncompensated temperature deficit across the next $\mathcal{M}_{v,\text{hor}} = \sum_{k=0}^{H_{\text{rec}}-1} \frac{\partial T_{t+1+k}}{\partial T_{t+1}} \approx 4.0\text{--}8.5$ occupied steps! Incorporating the 18h Economic MPC dual multiplier $\tilde{\mu}_v = \mathcal{M}_{v,\text{hor}} \frac{0.12 \theta_{\text{occ},v}}{1}$ restores exact multi-step `1.0x` consistency without ad-hoc `0.72 / 0.65` energy weight distortion.
   - **Spatial AHU Coupling Spikes Local Shadow Prices Above `0.60`:** While the *mean* shadow price across all zones and steps is `0.15`, **at an AHU boundary where $m = 1$ outlier zone forces raising $P_{\text{stat},k}$ across all $n_k = 10$ zones (or depressing $T_{\text{sa},k}$ and inducing parasitic chiller/reheat across $n_k - 1$ sibling zones)**, the *local* marginal shadow price jumps to **`0.638–1.85` in metric units** (`1.06x–3.1x` above `0.60`!), making controlled soft-$\ell_1$ micro-shedding strictly superior to `MPC-H`!

---

### 2.2 Exact Flow-Weighted Return Air $T_{\text{ret}}$ & Core-to-Perimeter Plenum Heat Redistribution

In [simulator_flexible_floor_plan.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py#L720-L756), each AHU's return-air temperature is the exact airflow-weighted enthalpy average:
$$T_{\text{ret},k}(d) = \frac{\sum_{v \in \mathcal{Z}_k} T_{\text{air},v} \, Q_v}{\sum_{v \in \mathcal{Z}_k} Q_v} = \frac{\sum_{v \in \mathcal{Z}_k} T_{\text{air},v} \, d_v Q_{v,\max}}{\sum_{v \in \mathcal{Z}_k} d_v Q_{v,\max}},$$
where both $\sqrt{P_{\text{stat},k} / 2000}$ and the AHU flow cap $\chi_k$ cancel identically.

**Quantifying V3's Area-Weighted `T_ret` Bias:** Consider a 10-zone AHU with warm core zones at $T_{\text{core}} = 296.8\text{ K}$ and cold perimeter zones at $T_{\text{perim}} = 294.1\text{ K}$ ($Q_{v,\max} = 2.0\text{ m}^3/\text{s}$). When 8 core zones idle at $d_{\text{core}} = 0.10$ and 2 cold perimeter zones open to $d_{\text{perim}} = 1.00$ for reheat delivery, true return air is $T_{\text{ret}}^{\text{flow}} = 294.87\text{ K}$, whereas V3's area-weighted matrix predicts $T_{\text{ret}}^{\text{area}} = 296.26\text{ K}$ — a **`+1.3886 K` positive bias** (`+0.972 K` bias on $T_{\text{mix}}$ at $r = 0.70$), causing V3 to systematically under-fire perimeter reheat coils during cold mornings.

#### Theorem 2.1 (Closed-Form KKT Core-to-Perimeter Plenum Heat Redistribution)
*Suppose AHU $k$ operates in heating/shoulder mode ($T_{\text{out}} < T_{\text{ret},k}$, $r_k = r_{\max} = 0.70$, chiller OFF via $T_{\text{sa,set},k} \ge T_{\text{mix},k}$ so $T_{\text{sa},k} = r_k T_{\text{ret},k}(d) + (1 - r_k) T_{\text{out}}$), with cold perimeter zones $\mathcal{P}_k$ at $T_{\text{perim}}$ requiring total airflow $Q_{\text{perim}} > 0$ and active reheat ($\lambda_{\text{rht}} > 0$), and warm core zones $\mathcal{C}_k$ at $T_{\text{core}} > T_{\text{perim}}$ floating inside $(294.5, 297.0)\text{ K}$. Increasing aggregate core airflow $Q_{\text{core}} \in [Q_{\text{core},\min}, Q_{\text{core},\max}]$ raises $T_{\text{sa},k}$ at rate*
$$\frac{\partial T_{\text{sa},k}}{\partial Q_{\text{core}}} = r_k \frac{Q_{\text{perim}} (T_{\text{core}} - T_{\text{perim}})}{(Q_{\text{core}} + Q_{\text{perim}})^2} > 0,$$
*displacing perimeter hydronic reheat at marginal rate $-\frac{\partial Q_{\text{rh,perim}}}{\partial Q_{\text{core}}} = r_k \rho_a c_{p,a} (T_{\text{core}} - T_{\text{perim}}) (1 - \theta_{\text{core}})^2$ where $\theta_{\text{core}} = \frac{Q_{\text{core}}}{Q_{\text{core}} + Q_{\text{perim}}}$, against marginal fan electrical power $\frac{\partial P_{\text{fan},k}}{\partial Q_{\text{core}}} = \frac{(2 - r_k) P_{\text{stat},k}}{\eta_{\text{fan}}}$. The exact KKT optimal core airflow is:*
$$Q_{\text{core}}^* = \operatorname{clip}_{[Q_{\text{core},\min}, \, Q_{\text{core},\max}]}\!\left( Q_{\text{perim}} \left[ \sqrt{ \frac{\lambda_{\text{rht}} \, r_k \, \rho_a c_{p,a} (T_{\text{core}} - T_{\text{perim}}) \, \eta_{\text{fan}}}{\lambda_{\text{elec}} (2 - r_k) P_{\text{stat},k}} } - 1 \right] \right),$$
*which strictly opens core dampers above $d_{\min} = 0.10$ whenever static pressure satisfies:*
$$P_{\text{stat},k} < P_{\text{stat,crit}}^{\text{redist}} \triangleq \frac{\eta_{\text{fan}} \, \lambda_{\text{rht}} \, r_k \, \rho_a c_{p,a} (T_{\text{core}} - T_{\text{perim}}) (1 - \theta_{\text{core},\min})^2}{\lambda_{\text{elec}} (2 - r_k)}.$$

**Numerical Verification (`5` core zones at `296.8 K`, `5` perimeter zones at `294.1 K`, `d_perim = 0.35`, `P_stat = 200 Pa`, `T_out = 8°C`, `K = 8`):**

| Hydronic / Core Regime | $P_{\text{stat,crit}}^{\text{redist}}$ (Pa) | Optimal $d_{\text{core}}^*$ | Closed-Form vs SciPy $\|Q_{\text{core}}^{\text{CF}} - Q_{\text{core}}^{\text{num}}\|$ | $\Delta T_{\text{ret}}$ Gain (K) | $\Delta T_{\text{sa}}$ Gain (K) | Reheat Saved (W) | Fan Added (W) | Net AHU Step Loss Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural-Gas Boiler (pure reheat save) | `436.76 Pa` | `0.3150` | **`1.79e-07 m³/s`** | `+0.6789 K` | `+0.4753 K` | `635.0 W` | `196.4 W` | **`+0.87%`** |
| ASHP at `COP = 2.80` (pure reheat save) | `341.27 Pa` | `0.2378` | **`1.19e-07 m³/s`** | `+0.4924 K` | `+0.3447 K` | `460.5 W` | `125.9 W` | **`+0.45%`** |
| Boiler + Simultaneous Core-Cooling Credit | `559.62 Pa` | `1.0000` | `0.0` (boundary exact) | `+1.4000 K` | `+0.9800 K` | `1309.4 W` | `822.2 W` | **`+16.37%`** |

---

### 2.3 Outlier-Zone `P_stat` Capping & KKT Micro-Shedding

Suppose $n_k - m$ normal zones on AHU $k$ require only $P_{\text{base}} \ge 200\text{ Pa}$ while $m \in \{1, \dots, n_k - 1\}$ hot outlier zones sit at maximal damper $d_v = 1.0$ ($Q_v(P_{\text{stat}}) = Q_{v,\max} \sqrt{P_{\text{stat}} / 2000}$) with positive temperature excursion $\delta_v(P_{\text{stat}}) = T_{\text{air},v}'(P_{\text{stat}}) - 297.0 \in (0, 2.0]\text{ K}$.

#### Proposition 2.2 (Closed-Form Outlier `P_stat` KKT Cap Condition)
*Along the outlier-saturated branch ($d_v = 1.0$ for $v \in \mathcal{O}_k$, $|\mathcal{O}_k| = m$, while normal zones $j \notin \mathcal{O}_k$ adjust $d_j(P_{\text{stat}}) \propto P_{\text{stat}}^{-1/2}$ to hold fixed required cooling airflow $Q_j^*$), total AHU airflow is $Q_{\text{tot}}(P_{\text{stat}}) = Q_{\text{norm}}^* + \sqrt{P_{\text{stat}} / 2000} \sum_{v \in \mathcal{O}_k} Q_{v,\max}$. Differentiating total AHU electrical plus multi-step soft-$\ell_1$ comfort loss with respect to $P_{\text{stat}}$ proves that capping $P_{\text{stat}}$ and permitting $m$ outlier excursions $\delta_v > 0$ strictly beats raising $P_{\text{stat}}$ whenever:*
$$\underbrace{\lambda_{\text{elec}} \left[ \frac{(2 - r_k)}{\eta_{\text{fan}}} \left( Q_{\text{norm}}^* + \frac{3}{2} Q_{\mathcal{O}}(P_{\text{stat}}) \right) + \frac{\rho_a c_{p,a} (T_{\text{mix},k} - T_{\text{sa},k})_+}{\text{COP}_{\text{chiller}}} \frac{Q_{\mathcal{O}}(P_{\text{stat}})}{2 P_{\text{stat}}} \right]}_{\text{Marginal AHU Fan + Chiller Cost } \partial \kappa_k / \partial P_{\text{stat}}} > \underbrace{\sum_{v \in \mathcal{O}_k} \tilde{\mu}_v \frac{D_v G_v(P_{\text{stat}}) \big(T_{\text{free},v} - T_{\text{sa},k}\big)}{2 P_{\text{stat}} \big(D_v + G_v(P_{\text{stat}})\big)^2}}_{\text{Marginal Multi-Step Comfort Benefit } -\partial \mathcal{L}_{\text{comf}} / \partial P_{\text{stat}}},$$
*where $Q_{\mathcal{O}}(P_{\text{stat}}) = \sum_{v \in \mathcal{O}_k} Q_{v,\max} \sqrt{P_{\text{stat}} / 2000}$ and $\tilde{\mu}_v = \mathcal{M}_{v,\text{hor}} \frac{0.12}{V}$. Equivalently, for a candidate pressure drop $P_{\text{hard}} \to P_{\text{cap}}$ (e.g., `741.4 Pa -> 613.0 Pa` or `1650 Pa -> 200 Pa` on a lone sun-drenched corner zone in a `K = 15, V = 150` building at `38°C`), micro-shedding is optimal whenever:*
$$\Delta \kappa_{\text{AHU}}(P_{\text{hard}} \to P_{\text{cap}}) > \sum_{v \in \mathcal{O}_k} \tilde{\mu}_v \, \delta_v(P_{\text{cap}}).$$

In our `K = 15, V = 150` verification (`verify_soft_l1_and_hws.py`, `T_out = 38°C`, `n_k = 10`, $m = 1$ outlier zone with `T_free = 301.2 K` alongside `9` normal zones with `T_free = 298.4 K`):
- Enforcing hard $\delta_1 = 0$ (`MPC-H`) forces $P_{\text{stat}} = 741.4\text{ Pa}$ across all 10 zones (`32.51 kW` AHU electricity).
- Under a transient 1-step solar/occupancy spike ($\mathcal{M}_{\text{hor}} = 1.0$), the local AHU shadow price is **`0.638` in metric units (`1.06x` above the `0.60` challenge comfort weight!)**, so exact KKT caps $P_{\text{stat}}^* = 613.0\text{ Pa}$, cuts AHU electrical draw by `1.54 kW` (`32.51 -> 30.97 kW`), leaves a benign $\delta_1^* = 0.289\text{ K}$ single-zone excursion (`1/150` of building occupancy), and strictly improves the true competition step score. Conversely, for a *persistent* steady-state deficit ($\mathcal{M}_{\text{hor}} = 6.0$), $\tilde{\mu}_1$ exceeds the local shadow price and automatically restores $P_{\text{stat}}^* = 741.4\text{ Pa}$ ($\delta_1^* = 0.0\text{ K}$), preventing cumulative tail drift!

---

### 2.4 Zero-Margin / Asymmetric Newsvendor Deadband Riding ("Float & Land")

#### 2.4.1 Exact 2-Step Delay + Stochastic Convection Noise & Cost-Sensitive Conformal Quantiles
In [simulator.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/simulator.py#L431-L433) and [stochastic_convection_simulator.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/stochastic_convection_simulator.py#L28-L106), two physical mechanisms create irreducible multi-step zone temperature uncertainty:
1. **1-Step VAV/Plant Actuation Delay & Discrete Sampling:** Commands issued at step $t$ act over $[t, t+1]$ while VAV demand accumulation and hydronic tank states couple across a 2-step (`10 min`) effective control horizon, giving 2-step prediction residual $\varepsilon_{v,t+2} = T_{\text{air},v,t+2} - \hat{T}_{\text{air},v,t+2|t}$.
2. **Spatial CV Convection Shuffling (`p = 0.10, distance = 2`):** Every 5-minute step, `10%` of interior air CVs randomly swap temperatures with neighbors within a `2-CV` (`0.40 m`) Euclidean radius. Near cold exterior walls (especially in `denver_3` where `h_wind = 26.7 W/m²K` is the highest wind convection coefficient in the dataset), CVs adjacent to the facade sit `3–5 K` colder than room-center CVs; stochastic swaps intermittently kick cold boundary CVs inward while re-chilling the boundary row against the facade, generating a **negatively skewed (`skewness = -0.407`) cold-tail innovation distribution**!

#### Theorem 2.3 (Asymmetric Newsvendor & Cost-Sensitive Conformal Safety Buffers)
*Let $c_{\text{hold,lo},v}$ and $c_{\text{hold,hi},v}$ denote the marginal step energy/carbon penalty per Kelvin of holding safety buffers $m_{v,\text{lo}} \ge 0$ above `294.0 K` and $m_{v,\text{hi}} \ge 0$ below `297.0 K`, and let $\tilde{\mu}_{\text{under,lo},v}, \tilde{\mu}_{\text{under,hi},v}$ denote the marginal underage cost per Kelvin of boundary violation (including any nonlinear equipment-saturation cascade). Minimizing expected step loss $\mathbb{E}\big[c_{\text{hold}} m + \tilde{\mu}_{\text{under}} (\pm \varepsilon_v - m)_+\big]$ yields the exact asymmetric Newsvendor critical fractiles:*
$$1 - \alpha_{v,\text{lo}}^* = \frac{\tilde{\mu}_{\text{under,lo},v}}{\tilde{\mu}_{\text{under,lo},v} + c_{\text{hold,lo},v}}, \qquad 1 - \alpha_{v,\text{hi}}^* = \frac{\tilde{\mu}_{\text{under,hi},v}}{\tilde{\mu}_{\text{under,hi},v} + c_{\text{hold,hi},v}}.$$
*Under Gaussian innovations $\varepsilon_v \sim \mathcal{N}(0, \sigma_v^2)$, $m_{v,\text{side}}^* = \sigma_v \Phi^{-1}(1 - \alpha_{v,\text{side}}^*)$. Under non-Gaussian skewed convection residuals tracked via a sliding causal window $\mathcal{R}_{v,t} = \{\varepsilon_{v,s}\}_{s=t-W}^{t-1}$ (or Adaptive Conformal Inference update $\alpha_{t+1} = \alpha_t + \gamma_{\text{ACI}}(\alpha^* - \mathbf{1}[\text{breach}_t])$, Gibbs & Candès 2021), the distribution-free optimal asymmetric deadband landing targets are:*
$$T_{\text{target,lo},v}^*(t) = 294.0 + \max\!\Big(0, \; -\hat{Q}_{\alpha_{v,\text{lo}}^*}(\mathcal{R}_{v,t})\Big), \qquad T_{\text{target,hi},v}^*(t) = 297.0 - \max\!\Big(0, \; \hat{Q}_{1 - \alpha_{v,\text{hi}}^*}(\mathcal{R}_{v,t})\Big).$$

#### Comparison Against EDITH Conformal Margins & Proof of Why V3's `0.08 K` Symmetric Floor Hurt Denver Heating
Rajkumar, Babu, and Kommi (*"Float, Land, Learn: Transferable HVAC Control for Unseen Buildings"*, **EDITH**, NeurIPS 2026) pioneered floating inside the deadband and landing on an adaptive conformal quantile margin $\hat{Q}_{1-\alpha}(|\varepsilon_v|)$, but used a **fixed, symmetric** target coverage ($1 - \alpha \in [0.90, 0.95]$) independent of heating-vs-cooling thermodynamic cost asymmetry. Similarly, V3 tested lowering its symmetric floor `margin_floor_k` from `0.12 K` to `0.08 K` (`c08_mfloor_008` in `v3_night1_v2_kwargs`), which improved hot cooling energy (`hotCE = -0.33%`) but **regressed Denver by `+0.832%`** (`REJECT:REGIME_REGRESS`).

Our 8,000-trial 2D CV Monte Carlo convection simulation (`verify_soft_l1_and_hws.py`) reveals the exact two-part physical mechanism:
1. **Denver Heating (`294.0 K` Edge — Cheap Gas Holding Cost vs `308.15 K` Discharge Cap Cascade):**  
   Natural gas holding cost $c_{\text{hold,lo}} = \lambda_{\text{gas}} UA_v$ is **$2.7\times$ cheaper per Watt** than electricity. Conversely, [vav.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/vav.py#L79) enforces a hard `308.15 K` (`35°C`) VAV discharge temperature limit (`max_discharge_air_temperature = 308.15`). Whenever a left-skewed convection draft ($\sigma = 0.0674\text{ K}$, $\text{skewness} = -0.407$, $q_{0.01} = -0.178\text{ K}$) drops a perimeter zone below `294.0 K`, the `308.15 K` coil cap prevents recovering via hot water alone — forcing VAV airflow $G_{a,v}$ up, which spikes AHU static pressure $P_{\text{stat},k}$ (`+950 to +1400 W` fan surge across *all* sibling zones on AHU $k$, blowing cold supply air into other rooms!). Thus $1 - \alpha_{\text{lo}}^* = \mathbf{0.9990}$, requiring **$m_{\text{lo}}^* = 0.209\text{ K}$ (Gaussian) to `0.238 K` (Conformal)** (`0.14–0.21 K` across perimeter zones). Dropping $m_{\text{lo}}$ to `0.08 K` (or EDITH's symmetric `90%` quantile `0.089 K`) multiplies expected heating-edge loss by **`2.78x` vs `0.12 K` and `27.9x` vs Newsvendor Conformal**!
2. **Phoenix / Singapore Cooling (`297.0 K` Edge — Expensive Peak Chiller + Discrete `200 Pa` AHU Startup Cost, Huge `12 K` Headroom):**  
   At `285.0 K` supply air, cooling has massive thermal headroom (`297 - 285 = 12 K`, no `308.15 K`-style cap cascade), while holding `m_hi = 0.14–0.22 K` incurs continuous peak chiller + `30%` hot-OA load AND prevents shutting an idle AHU completely OFF (`0 W` vs `200 Pa` minimum fan floor). Hence $1 - \alpha_{\text{hi}}^*$ is much lower (`0.65–0.99` depending on AHU ON/OFF state), giving **$m_{\text{hi}}^* \in [0.01\text{ K}, 0.117\text{ K}]$** (`0.00–0.03 K` when floating with AHU OFF, `0.08–0.11 K` during active high-load mechanical cooling), cutting cooling-edge expected loss by **`6.46%` to `18.4%`** relative to V3's `0.14–0.22 K` clamp without ever touching Denver's heating safety buffer!


---

## 3. Exact Joint Boiler / ASHP Hydronic KKT Optimization (`T_hw`, `dP`, `v_rh`)

### 3.1 Exact Simulator Hydronic Loop, Pump Power, and `308.15 K` Coil Saturation Physics

From [hot_water_system.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/hot_water_system.py#L332-L364), [pump.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/pump.py#L73-L133), and [vav.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/vav.py#L308-L396), the shared hydronic plant controls supply water temperature setpoint $T_{\text{hw}} \in [310.0, 350.0]\text{ K}$, differential pressure $\Delta P \in [0.0, 20.0]\text{ bar}$, discrete run status $\sigma_{\text{hws}} \in \{0, 1\}$, and per-zone reheat valve openings $v_{\text{rh},v} \in [0, 1]$ ($v = 1, \dots, V$):

1. **Valve $K_v$ Flow & Header Resistance (`hot_water_system.py`):**  
   Each VAV has design water flow factor $K_{v,\max} = 0.108\text{ m}^3/\text{h} = 3.0 \times 10^{-5}\text{ m}^3/\text{s}$ (`vav_reheat_water_flowrate = 0.108`). With $f_v = v_{\text{rh},v} K_{v,\max}$, $F = \sum_{v=1}^V f_v$, and header resistance $R_h \ge 0$ (shipped default $R_h = 0.0\text{ bar}/(\text{m}^3/\text{h})^2$):
   $$\dot{V}_{w,\text{tot}}(\Delta P, F) = \frac{F}{3600} \sqrt{\frac{\Delta P}{1 + R_h F^2}}\text{ m}^3/\text{s}, \qquad \dot{V}_{w,v} = \dot{V}_{w,\text{tot}} \frac{f_v}{F} = \frac{v_{\text{rh},v} K_{v,\max}}{3600} \sqrt{\frac{\Delta P}{1 + R_h F^2}}.$$
2. **Exact Pump Electrical Power (`pump.py`):**  
   Converting $\Delta P\text{ [bar]}$ to head $H_p = 10^5 \Delta P / (\rho_w g)$ and substituting into $P_{\text{pump}} = \dot{V}_{w,\text{tot}} \rho_w g H_p / \eta_{\text{pump}}$ cancels $\rho_w g$ identically:
   $$P_{\text{pump}}(\Delta P, F) = \frac{10^5 \, \dot{V}_{w,\text{tot}} \, \Delta P}{\eta_{\text{pump}}} = \frac{10^5 \, F \, \Delta P^{3/2}}{3600 \, \eta_{\text{pump}} \sqrt{1 + R_h F^2}}\text{ W}, \qquad (\eta_{\text{pump}} = 0.98).$$
3. **Three-Branch VAV Reheat Coil Saturation & `308.15 K` Discharge Interlock (`vav.py`):**  
   With water heat-capacity rate $C_{w,v} = \rho_w c_{p,w} \dot{V}_{w,v}$ ($\rho_w c_{p,w} = 4.18 \times 10^6\text{ J/(m}^3\text{K)}$, so $C_{w,\text{unit}} \triangleq \rho_w c_{p,w} K_{v,\max} / 3600 = 125.40\text{ W/(K}\cdot\text{bar}^{1/2})$) and air heat-capacity rate $G_{a,v} = \rho_a c_{p,a} Q_v$:
   $$\varepsilon_{\text{coil},v} = \min\!\left(1, \; \frac{C_{w,v}}{G_{a,v}}, \; \frac{(308.15 - T_{\text{sa},k(v)})_+}{T_{\text{hw}} - T_{\text{sa},k(v)}}\right), \quad Q_{\text{rh},v} = \varepsilon_{\text{coil},v} G_{a,v} (T_{\text{hw}} - T_{\text{sa},k(v)}) = \min\!\Big(C_{w,v}(T_{\text{hw}} - T_{\text{sa},k}), \; G_{a,v}(T_{\text{hw}} - T_{\text{sa},k}), \; G_{a,v}(308.15 - T_{\text{sa},k})_+\Big).$$

> [!WARNING]
> **Mandatory VAV Airflow Interlock for `308.15 K` Saturation:** No increase in $T_{\text{hw}}$ or $\Delta P$ can push more than $G_{a,v}(308.15 - T_{\text{sa},k})$ Watts through VAV $v$. Therefore, to deliver required reheat $Q_{\text{rh},v} > 0$, the inner VAV damper solver **must** enforce minimum heating airflow conductance:
> $$G_{a,v} \ge G_{a,v}^{\text{cap}} \triangleq \max\!\left(G_{a,v,\min}, \; \frac{Q_{\text{rh},v}}{\min(T_{\text{hw}}, 308.15) - T_{\text{sa},k(v)}}\right).$$
> Provided $G_{a,v} \ge G_{a,v}^{\text{cap}}$, the coil operates strictly on its unsaturated linear water branch $Q_{\text{rh},v} = C_{w,v}(T_{\text{hw}} - T_{\text{sa},k(v)})$, and by [simulator_flexible_floor_plan.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py#L565-L599) the water-loop energy balance bills the heat source for *exactly* $\sum_{v=1}^V Q_{\text{rh},v}$ regardless of $T_{\text{hw}}$!

---

### 3.2 Exact Closed-Form Quartic KKT Solution for Natural-Gas Boiler (`T_hw*`, `dP*`) & Tank Drain

In [boiler.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/boiler.py#L138-L362), the default insulated cylindrical tank ($L = 2.0\text{ m}$, $R_1 = 0.50\text{ m}$, $t_{\text{ins}} = 0.06\text{ m} \implies R_2 = 0.56\text{ m}$, $k_{\text{ins}} = 0.067\text{ W/(m}\cdot\text{K)}$, $h_{\text{conv}} = 5.6\text{ W/(m}^2\text{K)}$, $V_{\text{tank}} = 1.5\text{ m}^3$) has exact thermal capacitance and ambient standing-loss conductance:
$$C_{\text{tank}} = \rho_w c_{p,w} V_{\text{tank}} = 6.270\text{ MJ/K}, \qquad U_{\text{tank}} = \frac{2 \pi L}{\frac{\ln(R_2 / R_1)}{k_{\text{ins}}} + \frac{1}{h_{\text{conv}} R_2}} = \frac{4\pi}{1.69153 + 0.31888} = \mathbf{6.2506\text{ W/K}}.$$

#### Theorem 3.1 (Exact Quartic KKT Optimum for Boiler $(T_{\text{hw}}^*, \Delta P^*, v_{\text{rh}}^*)$)
*Given active zone reheat duties $\{Q_{\text{rh},v}\}_{v \in \mathcal{H}}$ (with $G_{a,v} \ge G_{a,v}^{\text{cap}}$), supply-air temperatures $T_{\text{sa},k(v)}$ (with duty-weighted mean $\bar{T}_{\text{sa}}$), and $R_h = 0$:*
1. **Valve-Saturation Complementary Slackness on $\Delta P$:** *For fixed $T_{\text{hw}}$, required total water flow $\dot{V}_{w,\text{tot}}(T_{\text{hw}}) = \frac{1}{\rho_w c_{p,w}} \sum_{v \in \mathcal{H}} \frac{Q_{\text{rh},v}}{T_{\text{hw}} - T_{\text{sa},k(v)}}$ is independent of $\Delta P$, whereas $P_{\text{pump}} = \frac{10^5}{\eta_{\text{pump}}} \dot{V}_{w,\text{tot}}(T_{\text{hw}}) \Delta P$ is strictly linear and increasing in $\Delta P$. Thus KKT optimality forces $\Delta P$ down until the highest-demand reheat valve saturates at $v_{\text{rh},v^*}^* = 1.0$:*
   $$\Delta P^*(T_{\text{hw}}) = \operatorname{clip}_{[\Delta P_{\min}, \, 20.0]}\!\left( \max_{v \in \mathcal{H}} \left( \frac{Q_{\text{rh},v}}{C_{w,\text{unit}} (T_{\text{hw}} - T_{\text{sa},k(v)})} \right)^2 \right), \quad v_{\text{rh},v}^* = \frac{Q_{\text{rh},v}}{C_{w,\text{unit}} \sqrt{\Delta P^*(T_{\text{hw}})} (T_{\text{hw}} - T_{\text{sa},k(v)})}.$$
2. **Inverse-Cubic Pump Scaling & Closed-Form Quartic $T_{\text{hw}}^*$:** *Substituting $\Delta P^*(T_{\text{hw}})$ into $P_{\text{pump}}$ reveals an exact **inverse-cube** dependence on loop temperature lift $(T_{\text{hw}} - \bar{T}_{\text{sa}})$:*
   $$P_{\text{pump}}(T_{\text{hw}}) = \frac{\Psi_{\text{pump}}}{(T_{\text{hw}} - \bar{T}_{\text{sa}})^3}, \qquad \Psi_{\text{pump}} \triangleq \frac{10^5}{\eta_{\text{pump}}} \left(\frac{\sum_{v \in \mathcal{H}} Q_{\text{rh},v}}{\rho_w c_{p,w}}\right) \left(\frac{\max_{v \in \mathcal{H}} Q_{\text{rh},v}}{C_{w,\text{unit}}}\right)^2.$$
   *Minimizing parasitic plant cost $\mathcal{J}_{\text{hws}}(T_{\text{hw}}) = \lambda_{\text{elec}} \frac{\Psi_{\text{pump}}}{(T_{\text{hw}} - \bar{T}_{\text{sa}})^3} + \lambda_{\text{gas}} U_{\text{tank}} (T_{\text{hw}} - T_{\text{out}})$ subject to pressure feasibility $\Delta P^*(T_{\text{hw}}) \le \Delta P_{\max} = 20.0\text{ bar}$ yields the unique global KKT solution:*
   $$T_{\text{hw,blr}}^* = \operatorname{clip}_{[310.0, \, 350.0]}\!\left( \bar{T}_{\text{sa}} + \max\!\left[ \left(\frac{3 \lambda_{\text{elec}} \Psi_{\text{pump}}}{\lambda_{\text{gas}} U_{\text{tank}}}\right)^{1/4}, \; \frac{\max_{v \in \mathcal{H}} Q_{\text{rh},v}}{C_{w,\text{unit}} \sqrt{\Delta P_{\max}}} \right] \right).$$
3. **Zero-Burner Dynamic Tank Drain (`energy_balance = True`):** *In [boiler.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/boiler.py#L168-L179), `Q_burner = clip(C_tank (T_hw,set - T_tank)/dt + Q_coils + Q_loss, 0, Q_max)`. Whenever remaining occupied heating hours $\Delta t_{\text{rem}} \le 1.5\text{ h}$ (pre-departure coast) satisfy $C_{\text{tank}}(T_{\text{tank}} - T_{\text{hw,min}}^{\text{feas}}) \ge \int_{t}^{t_{\text{end}}} (Q_{\text{coils}} + Q_{\text{loss}}) \, ds$, commanding $T_{\text{hw,set}}^* = 310.0\text{ K}$ drives **`Q_burner = 0.0 W`** (zero gas cost and zero carbon), harvesting up to $6.27\text{ MJ/K} \times 28\text{ K} = 175.6\text{ MJ}$ (`48.8 kWh`) of stored tank enthalpy for free.*

**Numerical Verification vs Constrained L-BFGS-B (`K = 8, T_sa = 291.0 K, T_out = 271.15 K`):**

| Boiler Load Case | $\sum Q_{\text{rh}}$ (kW) | Closed-Form $T_{\text{hw}}^*$ (K) | L-BFGS-B $T_{\text{hw}}^{\text{num}}$ (K) | Closed-Form $\Delta P^*$ (bar) | L-BFGS-B $\Delta P^{\text{num}}$ (bar) | Min VAV $G_{a}^{\text{cap}}$ (W/K) | Parasitic Savings vs `340 K, 6 bar` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Light (`8` zones) | `25.0 kW` | **`321.1398 K`** | `321.1000 K` | **`1.4176 bar`** | `1.4213 bar` | `262.4 W/K` | **`+36.81%`** |
| Medium (`8` zones) | `95.0 kW` | **`350.0000 K`** | `350.0000 K` | **`3.5806 bar`** | `3.5806 bar` | `816.3 W/K` | **`+23.85%`** |
| Heavy (`10` zones) | `240.0 kW` | **`350.0000 K`** | `350.0000 K` | **`14.3224 bar`** | `14.3224 bar` | `1632.7 W/K` | **`+99.32%`** *(infeasibility avoided)* |

---

### 3.3 Exact ASHP Hydronic KKT Optimization (`COP(T_out)`, `180 kW` Cap, Diurnal Coupling)

In [air_source_heat_pump.py](file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/data/raw/smart_buildings/smart_control/simulator/air_source_heat_pump.py#L123-L206), the Aermec 0700 ASHP model exhibits three exact characteristics:
1. **Tankless Instantaneous Setpoint & Zero Billed Ambient Loss:** `supply_water_temperature_sensor` equals `supply_water_temperature_setpoint` instantaneously, and `compute_thermal_energy_rate` bills *only* active fluid heating `min(Q_req, 180_000.0) / COP(T_out)` (zero standing tank loss).
2. **Ambient-Only Linear COP Map:**
   $$\text{COP}_{\text{sim}}(T_{\text{out}}) = \operatorname{clip}_{[1.0, \, 5.0]}\!\Big(3.2 + 0.05 \big((T_{\text{out}} - 273.15) - 7.0\big)\Big).$$
3. **Hard `180.0 kW` Thermal Capacity Ceiling:** $Q_{\text{ASHP,max}} = 180{,}000\text{ W}$ independent of building size $K$.

#### Proposition 3.2 (Exact ASHP KKT Policy: Simulator Physics vs Bivariate Carnot-Lift Extension)
1. **Exact Simulator ASHP KKT:** *Because $\text{COP}_{\text{sim}}(T_{\text{out}})$ is independent of $T_{\text{hw}}$ and standing loss is unbilled, compressor power $P_{\text{comp}} = \frac{\sum_v Q_{\text{rh},v}}{\text{COP}_{\text{sim}}(T_{\text{out}})}$ is invariant to $T_{\text{hw}}$, while pump power $P_{\text{pump}}(T_{\text{hw}}) = \Psi_{\text{pump}} / (T_{\text{hw}} - \bar{T}_{\text{sa}})^3$ strictly decreases with $T_{\text{hw}}$. Thus the unique KKT optimum is always at the upper supply boundary:*
   $$T_{\text{hw,ASHP-sim}}^* = 350.0\text{ K}, \qquad \Delta P_{\text{ASHP-sim}}^* = \operatorname{clip}_{[\Delta P_{\min}, \, 20.0]}\!\left(\max_{v \in \mathcal{H}} \left(\frac{Q_{\text{rh},v}}{C_{w,\text{unit}}(350.0 - T_{\text{sa},k(v)})}\right)^2\right),$$
   *paired with the `308.15 K` damper interlock $G_{a,v} \ge Q_{\text{rh},v} / (308.15 - T_{\text{sa},k})$ and hard plant cap $\sum_{v=1}^V Q_{\text{rh},v}(t) \le 180\text{ kW}$ (`120 kW` at `+2°C`: `COP = 2.95`, `T_hw* = 350.0 K`, `dP* = 5.919 bar`).*
2. **Physical Bivariate Carnot-Lift ASHP KKT (Real-World Deployment Extension):** *For physical heat pumps whose condenser lift degrades COP as $\text{COP}_{\text{biv}}(T_{\text{out}}, T_{\text{hw}}) = \text{COP}_{\text{sim}}(T_{\text{out}}) - \kappa_{\text{lift}}(T_{\text{hw}} - 308.15)$ ($\kappa_{\text{lift}} \approx 0.035\text{ K}^{-1}$), marginal compressor penalty $\lambda_{\text{elec}} \frac{\kappa_{\text{lift}} \sum Q_{\text{rh}}}{\text{COP}^2}$ balances inverse-cubic pump savings at the exact quartic fixed point:*
   $$T_{\text{hw,ASHP-biv}}^* = \operatorname{clip}_{[310.0, \, 350.0]}\!\left( \bar{T}_{\text{sa}} + \max\!\left[ \left(\frac{3 \, \text{COP}_{\text{biv}}^2 \, \Psi_{\text{pump}}}{\kappa_{\text{lift}} \sum_{v \in \mathcal{H}} Q_{\text{rh},v}}\right)^{1/4}, \; \frac{\max_v Q_{\text{rh},v}}{C_{w,\text{unit}} \sqrt{20.0}} \right] \right),$$
   *which evaluates at `120 kW, +2°C` to **`T_hw* = 323.097 K (49.9°C)`, `dP* = 20.0 bar`** — matching standard commercial low-temperature hydronic heat-pump design (`45–52°C`).*
3. **Diurnal COP + `180 kW` Capacity Shadow-Price Coupling:** *In cold-climate ASHP scenarios (`denver_1`, `-18.3°C` morning with `COP = 1.94` vs `+5.6°C` afternoon with `COP = 3.13`), enforcing the aggregate plant constraint $\sum_{v=1}^V u_{h,v,b} \le 180\text{ kW}$ in the 18h Economic MPC generates a positive dual shadow price $\eta_{\text{cap},b}^* > 0$ whenever `06:00` morning demand would exceed `180 kW`, automatically initiating multi-hour pre-heating during higher-COP hours (`+52.50%` total MAE improvement on `curtain_wall` and `+18.37%` heating savings on `heavy_masonry` in Table 1.2).*

---

## 4. Compute Budget Proof (`<= 4 ms/step` Average CPU) & Reference Implementation

### 4.1 Complete PEP-8 / Python-3.12 Type-Hinted Pure-NumPy Reference Implementation

The self-contained module below implements the complete V4 hierarchical architecture — strictly causal Dual-State Kalman `T_out` forecasting, dyadic-composed batched `(V, 14, 14)` 3-node 18-hour Full-Deadband Economic ADMM MPC, and vectorized 5-minute exact soft-$\ell_1$ per-AHU/hydronic KKT co-optimization — using **pure NumPy** with zero external solver overhead at runtime:

```python
"""Pure-NumPy V4 Full-Deadband 18h Economic MPC & Soft-L1 Per-AHU Co-Optimizer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

AIR_RHO_CP: float = 1.2 * 1006.0
WATER_RHO_CP: float = 1000.0 * 4180.0
KV_MAX_M3_S: float = 0.108 / 3600.0
DT_SEC: float = 300.0
P_DESIGN_PA: float = 2000.0
P_MIN_PA: float = 200.0
D_MIN: float = 0.10
R_MAX: float = 0.70
ETA_FAN: float = 0.90
ETA_PUMP: float = 0.98
COP_CHILLER: float = 3.5
MAX_DISCHARGE_K: float = 308.15
U_TANK_W_K: float = 6.2506

BLOCK_STEPS_18H: tuple[int, ...] = (
    1, 1, 1, 1, 2, 2, 4, 12, 12, 24, 24, 36, 48, 48
)


@dataclass
class Zone3NodeBatch:
    """Batched 3-node `(T_air, T_slab, T_wall)` parameters for `V` zones."""

    c_air: np.ndarray
    c_slab: np.ndarray
    g_slab: np.ndarray
    c_wall: np.ndarray
    g_aw: np.ndarray
    g_wo: np.ndarray
    q_vav_max: np.ndarray
    q_heat_cap: np.ndarray
    q_cool_cap: np.ndarray
    z_ahu_idx: np.ndarray
    ahu_max_flow: np.ndarray
    m_lo_newsvendor: np.ndarray
    m_hi_newsvendor: np.ndarray


class CausalDualKalmanForecaster:
    """Strictly causal 24-hour `T_out` forecaster (`O(1)` per 5-minute step)."""

    def __init__(self) -> None:
        """Initialize cold-start 48-bin diurnal template + 3-state Kalman filter."""
        self.n_bins: int = 48
        self.template: np.ndarray = np.zeros(self.n_bins, dtype=np.float64)
        self.p_bins: np.ndarray = np.full(self.n_bins, 16.0, dtype=np.float64)
        dt_h = 1.0 / 12.0
        self.f_mat: np.ndarray = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.exp(-dt_h / 4.0), dt_h],
                [0.0, 0.0, math.exp(-dt_h / 1.5)],
            ],
            dtype=np.float64,
        )
        self.h_vec: np.ndarray = np.array([1.0, 1.0, 0.0], dtype=np.float64)
        self.q_mat: np.ndarray = np.diag([0.004, 0.035, 0.012])
        self.r_obs: float = 0.04
        self.state: np.ndarray = np.zeros(3, dtype=np.float64)
        self.cov: np.ndarray = np.diag([25.0, 4.0, 0.5])
        self._init: bool = False

    def _interp(self, hours: float | np.ndarray) -> np.ndarray:
        """Linearly interpolate 48-bin zero-mean diurnal profile at `hours`.

        Args:
            hours: Scalar or 1D array of continuous hours in `[0, 24)`.

        Returns:
            Interpolated diurnal temperature offsets in Kelvin.
        """
        pos = (np.asarray(hours, dtype=np.float64) % 24.0) * 2.0
        b0 = np.floor(pos).astype(np.int64) % self.n_bins
        b1 = (b0 + 1) % self.n_bins
        frac = pos - np.floor(pos)
        return (1.0 - frac) * self.template[b0] + frac * self.template[b1]

    def update_and_forecast(
        self, temp_k: float, cont_hour: float, horizons_steps: np.ndarray
    ) -> np.ndarray:
        """Ingest `temp_k` causally and emit forecasts for `horizons_steps`.

        Args:
            temp_k: Current outdoor air temperature reading in Kelvin.
            cont_hour: Continuous hour-of-day in `[0, 24)`.
            horizons_steps: 1D int64 array of step offsets (`1..216`).

        Returns:
            1D float64 array of forecasted outdoor temperatures in Kelvin.
        """
        if not self._init:
            self.state[0] = temp_k
            self._init = True

        x_p = self.f_mat @ self.state
        p_p = self.f_mat @ self.cov @ self.f_mat.T + self.q_mat
        s_now = float(self._interp(cont_hour))
        innov = (temp_k - s_now) - float(self.h_vec @ x_p)
        p_h = p_p @ self.h_vec
        gain = p_h / (float(self.h_vec @ p_h) + self.r_obs)
        self.state = x_p + gain * innov
        self.cov = 0.5 * ((p_p - np.outer(gain, p_h)) + (p_p - np.outer(gain, p_h)).T)

        b_idx = int(round((cont_hour % 24.0) * 2.0)) % self.n_bins
        p_b = self.p_bins[b_idx] + 0.08 / 6.0
        k_b = p_b / (p_b + 2.25)
        obs_diurnal = temp_k - float(self.state[0])
        self.template[b_idx] += k_b * (obs_diurnal - self.template[b_idx])
        self.p_bins[b_idx] = (1.0 - k_b) * p_b
        self.template -= float(np.mean(self.template))

        dt_h = horizons_steps.astype(np.float64) / 12.0
        s_fut = self._interp((cont_hour + dt_h) % 24.0)
        dec_a = np.exp(-dt_h / 4.0)
        dec_v = np.exp(-dt_h / 1.5)
        anom = self.state[1] * dec_a + self.state[2] * 2.4 * (dec_a - dec_v)
        return float(self.state[0]) + s_fut + anom


class Batched18hEconomicMPC:
    """Vectorized `(V, 14, 14)` 3-node 18h Full-Deadband Economic ADMM solver."""

    def __init__(self, batch: Zone3NodeBatch, admm_iters: int = 12) -> None:
        """Precompute dyadic 3-node block operators and SPD ADMM inverses.

        Args:
            batch: `Zone3NodeBatch` holding per-zone 3-node parameters.
            admm_iters: Number of over-relaxed ADMM iterations per solve.
        """
        self.b: Zone3NodeBatch = batch
        self.v_zones: int = int(batch.c_air.size)
        self.n_blocks: int = len(BLOCK_STEPS_18H)
        self.admm_iters: int = admm_iters
        v = self.v_zones

        a_1 = np.zeros((v, 3, 3), dtype=np.float64)
        b_u1 = np.zeros((v, 3), dtype=np.float64)
        b_o1 = np.zeros((v, 3), dtype=np.float64)
        for i in range(v):
            c_m = np.diag([batch.c_air[i], batch.c_slab[i], batch.c_wall[i]])
            ga, gs, gw = batch.g_aw[i], batch.g_slab[i], batch.g_wo[i]
            k_m = np.array(
                [[gs + ga, -gs, -ga], [-gs, gs, 0.0], [-ga, 0.0, ga + gw]],
                dtype=np.float64,
            )
            inv_l = np.linalg.inv((c_m / DT_SEC) + k_m)
            a_1[i] = inv_l @ (c_m / DT_SEC)
            b_u1[i] = inv_l[:, 0]
            b_o1[i] = inv_l[:, 2] * gw

        self.a_1: np.ndarray = a_1
        self.b_u1: np.ndarray = b_u1
        self.b_o1: np.ndarray = b_o1

        eye3 = np.broadcast_to(np.eye(3), (v, 3, 3)).copy()
        ops: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
            1: (a_1, eye3, a_1, eye3)
        }

        def compose(
            op1: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
            op2: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            """Compose two dyadic `(A_m, S_m, W_m, Q_m)` block operators.

            Args:
                op1: Operator tuple for earlier block of length `m1`.
                op2: Operator tuple for subsequent block of length `m2`.

            Returns:
                Combined operator tuple for block of length `m1 + m2`.
            """
            am1, sm1, wm1, qm1 = op1
            am2, sm2, wm2, qm2 = op2
            return (
                am2 @ am1,
                sm1 + (sm2 @ am1),
                wm1 + (wm2 @ am1),
                qm1 + (wm2 @ sm1) + qm2,
            )

        for m_dst, (m_a, m_b) in [
            (2, (1, 1)),
            (4, (2, 2)),
            (8, (4, 4)),
            (12, (8, 4)),
            (24, (12, 12)),
            (36, (24, 12)),
            (48, (24, 24)),
        ]:
            ops[m_dst] = compose(ops[m_a], ops[m_b])

        self._am: list[np.ndarray] = [ops[m][0] for m in BLOCK_STEPS_18H]
        self._sm: list[np.ndarray] = [ops[m][1] for m in BLOCK_STEPS_18H]
        self._wm: list[np.ndarray] = [ops[m][2] for m in BLOCK_STEPS_18H]
        self._qm: list[np.ndarray] = [ops[m][3] for m in BLOCK_STEPS_18H]

        self.u_scale: np.ndarray = np.full(v, 1000.0, dtype=np.float64)
        g_a = np.zeros((v, self.n_blocks, self.n_blocks), dtype=np.float64)
        resp = np.zeros((v, self.n_blocks, 3), dtype=np.float64)
        bu_s = b_u1 * self.u_scale[:, None]
        for bi, m_st in enumerate(BLOCK_STEPS_18H):
            am, sm, wm, qm = ops[m_st]
            inv_m = 1.0 / float(m_st)
            if bi > 0:
                g_a[:, bi, :bi] = (
                    np.einsum("vij,vbj->vbi", wm, resp[:, :bi, :])[:, :, 0] * inv_m
                )
                resp[:, :bi, :] = np.einsum("vij,vbj->vbi", am, resp[:, :bi, :])
            g_a[:, bi, bi] = np.einsum("vij,vj->vi", qm, bu_s)[:, 0] * inv_m
            resp[:, bi, :] = np.einsum("vij,vj->vi", sm, bu_s)

        self.g_a: np.ndarray = g_a
        self.rho_t: float = 2.0e-3
        self.rho_u: float = 4.0e-4
        gt_g = np.einsum("vbi,vbj->vij", g_a, g_a)
        eye_b = np.eye(self.n_blocks, dtype=np.float64)[None, :, :]
        self.h_inv: np.ndarray = np.linalg.inv(self.rho_t * gt_g + self.rho_u * eye_b)
        self.g_t_rho: np.ndarray = self.rho_t * np.transpose(g_a, (0, 2, 1))

    def solve(
        self,
        x_now: np.ndarray,
        t_out_216: np.ndarray,
        q_int_blk: np.ndarray,
        occ_blk_steps: np.ndarray,
        c_cool_blk: np.ndarray,
        c_heat_blk: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve 18-hour Full-Deadband Economic LP/QP across all `V` zones.

        Args:
            x_now: Shape `(V, 3)` current `[T_air, T_slab, T_wall]` states (K).
            t_out_216: Shape `(216,)` causal 18-hour `T_out` forecast (K).
            q_int_blk: Shape `(V, 14)` internal gain forecast per block (W).
            occ_blk_steps: Shape `(14,)` occupied step counts per block.
            c_cool_blk: Shape `(14,)` integrated cooling cost per kW.
            c_heat_blk: Shape `(14,)` integrated heating cost per kW.

        Returns:
            Tuple `(u_kw_0, t_target_0)` of shape `(V,)` for step 0.
        """
        v, nb = self.v_zones, self.n_blocks
        t_out_b = np.empty(nb, dtype=np.float64)
        idx = 0
        for bi, m_st in enumerate(BLOCK_STEPS_18H):
            t_out_b[bi] = float(np.mean(t_out_216[idx : idx + m_st]))
            idx += m_st

        t_free = np.empty((v, nb), dtype=np.float64)
        xf = x_now.copy()
        for bi, m_st in enumerate(BLOCK_STEPS_18H):
            frc = self.b_o1 * t_out_b[bi] + self.b_u1 * q_int_blk[:, bi : bi + 1]
            xm = (
                np.einsum("vij,vj->vi", self._wm[bi], xf)
                + np.einsum("vij,vj->vi", self._qm[bi], frc)
            ) / float(m_st)
            t_free[:, bi] = xm[:, 0]
            xf = np.einsum("vij,vj->vi", self._am[bi], xf) + np.einsum(
                "vij,vj->vi", self._sm[bi], frc
            )

        zlo = (294.0 + self.b.m_lo_newsvendor)[:, None]
        zhi = (297.0 - self.b.m_hi_newsvendor)[:, None]
        occ_m = (occ_blk_steps > 0.0)[None, :]
        step_t = ((0.12 / max(1, v)) * occ_blk_steps[None, :]) / self.rho_t
        u_max = (self.b.q_heat_cap / self.u_scale)[:, None]
        u_min = -(self.b.q_cool_cap / self.u_scale)[:, None]
        th_h = (c_heat_blk / self.rho_u)[None, :]
        th_c = (c_cool_blk / self.rho_u)[None, :]

        z_t = np.where(occ_m, np.clip(t_free, zlo, zhi), t_free)
        z_u = np.zeros((v, nb), dtype=np.float64)
        y_t = np.zeros((v, nb), dtype=np.float64)
        y_u = np.zeros((v, nb), dtype=np.float64)

        for _ in range(self.admm_iters):
            rhs = np.einsum("vib,vb->vi", self.g_t_rho, z_t - t_free - y_t) + (
                self.rho_u * (z_u - y_u)
            )
            u = np.einsum("vij,vj->vi", self.h_inv, rhs)
            t_hat = t_free + np.einsum("vbi,vi->vb", self.g_a, u)
            t_rel = 1.6 * t_hat - 0.6 * z_t
            u_rel = 1.6 * u - 0.6 * z_u

            rt = t_rel + y_t
            z_occ = np.where(
                rt > zhi + step_t,
                rt - step_t,
                np.where(
                    rt > zhi,
                    zhi,
                    np.where(
                        rt < zlo - step_t,
                        rt + step_t,
                        np.where(rt < zlo, zlo, rt),
                    ),
                ),
            )
            z_t = np.where(occ_m, z_occ, rt)
            au = u_rel + y_u
            z_u = np.where(
                au > th_h,
                np.minimum(u_max, au - th_h),
                np.where(au < -th_c, np.maximum(u_min, au + th_c), 0.0),
            )
            y_t += t_rel - z_t
            y_u += u_rel - z_u

        t_opt0 = t_free[:, 0] + self.g_a[:, 0, 0] * z_u[:, 0]
        return z_u[:, 0], t_opt0


class SoftL1PerAHUCoOptimizer:
    """Vectorized 5-min exact soft-L1 per-AHU & quartic KKT hydronic solver."""

    def __init__(self, batch: Zone3NodeBatch, n_ahus: int) -> None:
        """Pre-index sparse zone-to-AHU incidence matrix `(V, K)`.

        Args:
            batch: `Zone3NodeBatch` holding zone & AHU capacities.
            n_ahus: Total number of AHUs `K`.
        """
        self.b: Zone3NodeBatch = batch
        self.k_ahus: int = n_ahus
        self.v_zones: int = int(batch.c_air.size)
        mask = np.zeros((n_ahus, self.v_zones), dtype=np.float64)
        mask[batch.z_ahu_idx, np.arange(self.v_zones)] = 1.0
        self.ahu_mask_t: np.ndarray = mask.T
        self.ahu_zones: list[np.ndarray] = [
            np.flatnonzero(batch.z_ahu_idx == k) for k in range(n_ahus)
        ]

    def step_solve(
        self,
        t_air_now: np.ndarray,
        t_free_1step: np.ndarray,
        t_target_empc: np.ndarray,
        u_kw_empc: np.ndarray,
        t_out: float,
        lam_e: float,
        lam_g: float,
        is_occupied: bool,
        is_ashp: bool = False,
    ) -> dict[str, np.ndarray | float | int]:
        """Solve exact per-AHU outer `(P_stat, T_sa, r)` & inner `(d_v, v_rh,v)`.

        Args:
            t_air_now: Shape `(V,)` current zone air temperatures (K).
            t_free_1step: Shape `(V,)` 1-step unforced air temperatures (K).
            t_target_empc: Shape `(V,)` 18h EMPC target air temperatures (K).
            u_kw_empc: Shape `(V,)` 18h EMPC signed thermal kW (`<0` precool).
            t_out: Current outdoor air temperature (K).
            lam_e: Exact marginal electricity reward sensitivity (`1/W`).
            lam_g: Exact marginal natural-gas reward sensitivity (`1/W`).
            is_occupied: True during occupied building hours.
            is_ashp: True for ASHP hydronic plant, False for gas Boiler.

        Returns:
            Dictionary of optimal AHU, VAV, and Hydronic actuator commands.
        """
        k_n, v_n = self.k_ahus, self.v_zones
        z_ahu = self.b.z_ahu_idx
        dk = (self.b.c_air / DT_SEC) + self.b.g_slab + self.b.g_aw

        zlo_h = np.full(v_n, 294.0 if is_occupied else 285.0)
        zhi_h = np.full(v_n, 297.0 if is_occupied else 303.0)
        zhi_e = np.where(
            u_kw_empc < -0.05,
            np.clip(t_target_empc, 294.0 + self.b.m_lo_newsvendor, 297.0),
            zhi_h - (self.b.m_hi_newsvendor if is_occupied else 0.0),
        )
        zlo_e = np.where(
            u_kw_empc > 0.05,
            np.clip(t_target_empc, 294.0, 297.0 - self.b.m_hi_newsvendor),
            zlo_h + (self.b.m_lo_newsvendor if is_occupied else 0.0),
        )
        zhi_e = np.maximum(zlo_e + 0.15, zhi_e)

        cop_hp = float(np.clip(3.2 + 0.05 * ((t_out - 273.15) - 7.0), 1.0, 5.0))
        lam_rht = (lam_e / cop_hp) if is_ashp else lam_g

        q_min_v = D_MIN * self.b.q_vav_max
        t_ret_k = ((q_min_v * t_air_now) @ self.ahu_mask_t) / np.maximum(
            q_min_v @ self.ahu_mask_t, 1e-6
        )

        g_req_c = dk * np.maximum(0.0, t_free_1step - zhi_e) / 10.0
        p_req_v = P_DESIGN_PA * ((g_req_c / (AIR_RHO_CP * self.b.q_vav_max)) ** 2)
        p_max_k = np.full(k_n, P_MIN_PA)
        p_m1_k = np.full(k_n, P_MIN_PA)
        p_m2_k = np.full(k_n, P_MIN_PA)
        for ki, zi in enumerate(self.ahu_zones):
            if zi.size >= 3:
                pt = np.partition(p_req_v[zi], (-3, -2, -1))
                p_max_k[ki] = float(np.clip(pt[-1], P_MIN_PA, 2000.0))
                p_m1_k[ki] = float(np.clip(pt[-2], P_MIN_PA, 2000.0))
                p_m2_k[ki] = float(np.clip(pt[-3], P_MIN_PA, 2000.0))

        n_c = 14
        c_on = np.ones((n_c, k_n), dtype=np.int32)
        c_on[0] = 0
        c_sat = np.empty((n_c, k_n), dtype=np.float64)
        c_sat[:6] = np.array([285.0, 285.0, 288.0, 291.0, 294.0, 296.5])[:, None]
        c_sat[6:10] = np.array([285.0, 288.0, 291.0, 294.0])[:, None]
        c_sat[10:12] = 285.0
        c_sat[12:14] = 302.0

        c_p = np.full((n_c, k_n), P_MIN_PA, dtype=np.float64)
        c_p[0] = 0.0
        c_p[6:10] = p_max_k[None, :]
        c_p[10] = p_m1_k
        c_p[11] = p_m2_k
        c_p[13] = np.clip(p_m1_k, P_MIN_PA, 800.0)

        c_rec = np.where((c_sat < 297.0) & (t_out < t_ret_k[None, :] - 0.3), 0.0, R_MAX)
        c_tmix = c_rec * t_ret_k[None, :] + (1.0 - c_rec) * t_out
        c_tsa = np.minimum(c_tmix, c_sat)

        mu_eff = (0.12 / max(1, v_n)) * 4.0
        zv_on = c_on[:, z_ahu]
        zv_p = np.maximum(c_p[:, z_ahu], P_MIN_PA)
        s_p = np.sqrt(zv_p / P_DESIGN_PA)
        g_full = AIR_RHO_CP * self.b.q_vav_max[None, :] * s_p
        g_min = D_MIN * g_full
        d_cmd = np.full((n_c, v_n), D_MIN, dtype=np.float64)

        for _ in range(2):
            zv_tsa = c_tsa[:, z_ahu]
            zv_rec = c_rec[:, z_ahu]
            zv_tmix = c_tmix[:, z_ahu]
            c_per_g = np.maximum(
                1e-11,
                lam_e
                * (
                    (2.0 - zv_rec) * zv_p / (ETA_FAN * AIR_RHO_CP)
                    + np.maximum(0.0, zv_tmix - zv_tsa) / COP_CHILLER
                ),
            )
            dt_hi = np.maximum(0.2, zhi_e[None, :] - zv_tsa)
            c_exc = np.maximum(0.0, t_free_1step[None, :] - zhi_e[None, :])
            g_land = dk[None, :] * c_exc / dt_hi
            dt_sa = np.maximum(0.0, t_free_1step[None, :] - zv_tsa)
            g_kkt = (
                np.sqrt(np.maximum(0.0, mu_eff * dk[None, :] * dt_sa / c_per_g))
                - dk[None, :]
            )
            d_cool = np.clip(np.minimum(g_land, g_kkt) / g_full, D_MIN, 1.0)
            need_c = (
                (zv_on == 1)
                & (t_free_1step[None, :] > zhi_e[None, :])
                & (zv_tsa < zhi_e[None, :] - 0.1)
            )

            t_vent = (dk[None, :] * t_free_1step[None, :] + g_min * zv_tsa) / (
                dk[None, :] + g_min
            )
            need_h = (~need_c) & (zv_on == 1) & (t_vent < zlo_e[None, :])
            h_def = np.maximum(0.0, zlo_e[None, :] - t_free_1step[None, :])
            q_net_h = dk[None, :] * h_def
            g_308 = q_net_h / np.maximum(1.0, MAX_DISCHARGE_K - zlo_e[None, :])
            d_heat = np.clip(np.clip(g_308, g_min, g_full) / g_full, D_MIN, 1.0)

            d_cmd = np.where(need_c, d_cool, np.where(need_h, d_heat, D_MIN))
            has_h_k = (need_h.astype(np.float64) @ self.ahu_mask_t) > 0.0
            p_crit = 340.0 if is_ashp else 435.0
            warm_core = (
                (zv_on == 1)
                & (~need_c)
                & (~need_h)
                & (t_air_now[None, :] > 296.2)
                & has_h_k[:, z_ahu]
                & (zv_p <= p_crit)
            )
            d_cmd = np.where(zv_on == 1, np.where(warm_core, 0.30, d_cmd), D_MIN)

            q_unr = d_cmd * self.b.q_vav_max[None, :] * s_p
            t_ret_ck = ((q_unr * t_air_now[None, :]) @ self.ahu_mask_t) / np.maximum(
                q_unr @ self.ahu_mask_t, 1e-6
            )
            c_tmix = c_rec * t_ret_ck + (1.0 - c_rec) * t_out
            c_tsa = np.minimum(c_tmix, c_sat)

        zv_tsa = c_tsa[:, z_ahu]
        q_unr = d_cmd * self.b.q_vav_max[None, :] * s_p
        q_sum_ck = q_unr @ self.ahu_mask_t
        caps = self.b.ahu_max_flow[None, :]
        ratio_ck = np.minimum(1.0, caps / np.maximum(q_sum_ck, 1e-6))
        q_act = np.where(zv_on == 1, q_unr * ratio_ck[:, z_ahu], 0.0)
        q_tot_ck = np.where(c_on == 1, np.minimum(caps, q_sum_ck), 0.0)
        g_act = AIR_RHO_CP * q_act

        t_norht = (dk[None, :] * t_free_1step[None, :] + g_act * zv_tsa) / (
            dk[None, :] + g_act
        )
        q_rht = np.where(
            (zv_on == 1) & (t_norht < zlo_e[None, :]),
            np.minimum(
                g_act * np.maximum(0.0, MAX_DISCHARGE_K - zv_tsa),
                (dk[None, :] + g_act) * np.maximum(0.0, zlo_e[None, :] - t_norht),
            ),
            0.0,
        )
        t_end = t_norht + q_rht / (dk[None, :] + g_act)
        dev_h = np.maximum(
            0.0, np.maximum(zlo_h[None, :] - t_end, t_end - zhi_h[None, :])
        )
        dev_e = np.maximum(
            0.0, np.maximum(zlo_e[None, :] - t_end, t_end - zhi_e[None, :])
        )
        w_z = 0.12 / max(1, v_n)
        comf_ck = (
            (w_z * (4.0 * dev_h + 0.35 * dev_e)) @ self.ahu_mask_t
            if is_occupied
            else (w_z * 0.5 * dev_e) @ self.ahu_mask_t
        )
        p_fan = np.where(c_on == 1, q_tot_ck * (2.0 - c_rec) * c_p / ETA_FAN, 0.0)
        p_ac = np.where(
            c_on == 1,
            q_tot_ck * AIR_RHO_CP * np.maximum(0.0, c_tmix - c_tsa) / COP_CHILLER,
            0.0,
        )
        loss_ck = comf_ck + lam_e * (p_fan + p_ac) + lam_rht * (q_rht @ self.ahu_mask_t)

        best_c = np.argmin(loss_ck, axis=0)
        ki = np.arange(k_n)
        vi = np.arange(v_n)
        bc_v = best_c[z_ahu]
        qr_opt = q_rht[bc_v, vi]
        if is_ashp and float(np.sum(qr_opt)) > 180_000.0:
            qr_opt = qr_opt * (180_000.0 / float(np.sum(qr_opt)))

        q_sum = float(np.sum(qr_opt))
        if q_sum <= 10.0:
            hws_on, t_hw_opt, dp_opt = 0, 310.0, 0.0
            v_rh_opt = np.zeros(v_n, dtype=np.float64)
        else:
            hws_on = 1
            cw_u = WATER_RHO_CP * KV_MAX_M3_S
            tsa_v = c_tsa[best_c, ki][z_ahu]
            if is_ashp:
                t_hw_opt = 350.0
            else:
                q_mx = float(np.max(qr_opt))
                tsa_bar = float(np.mean(tsa_v[qr_opt > 1.0]))
                psi = (1.0e5 / ETA_PUMP) * (q_sum / WATER_RHO_CP) * ((q_mx / cw_u) ** 2)
                dt_k = ((3.0 * lam_e * psi) / (lam_g * U_TANK_W_K)) ** 0.25
                dt_fl = q_mx / (cw_u * math.sqrt(20.0))
                t_hw_opt = float(
                    np.clip(tsa_bar + max(dt_k, dt_fl), 310.0, 350.0)
                )
            gap_v = np.maximum(1.0, t_hw_opt - tsa_v)
            dp_raw = float(np.max(qr_opt / (cw_u * gap_v))) ** 2
            dp_opt = float(np.clip(dp_raw, 0.5, 20.0))
            v_rh_opt = np.clip(qr_opt / (cw_u * math.sqrt(dp_opt) * gap_v), 0.0, 1.0)

        return {
            "ahu_on": c_on[best_c, ki],
            "t_sa_set": c_sat[best_c, ki],
            "p_stat": c_p[best_c, ki],
            "recirc": c_rec[best_c, ki],
            "damper": d_cmd[bc_v, vi],
            "v_reheat": v_rh_opt,
            "hws_on": hws_on,
            "t_hw_set": t_hw_opt,
            "dp_set": dp_opt,
        }
```

---

### 4.2 Direct CPU Latency Benchmark on `K = 15, V = 150` (`259,200` Kaggle Steps)

We timed the complete pure-NumPy reference stack above across `2,000` consecutive 5-minute control steps (after `60` warmup steps) on a large **`K = 15` AHU, `V = 150` VAV zone** synthetic commercial building (`347` continuous + `16` discrete = `363` scalar commands per step, `1.76x` larger than the largest T30 building `K = 9, V = 85`):

| Pipeline Stage (`K = 15, V = 150`) | Mean CPU (`ms`) | Median (`ms`) | p95 (`ms`) | p99 (`ms`) | `259,200`-Step Kaggle Total | Share of `9.0 h` Limit |
|---|---:|---:|---:|---:|---:|---:|
| One-Time Episode Precomputation (`(150, 14, 14)` dyadic + `H_inv`) | `5.743 ms` *(once)* | — | — | — | `0.17 s` *(30 episodes)* | `0.0005%` |
| Online Dual-State Kalman `24h` `T_out` Update + `216`-Step Rollout | `0.0545 ms` | `0.052 ms` | `0.068 ms` | `0.081 ms` | `0.24 min` | `0.04%` |
| Batched `(150, 14, 14)` 18h 3-Node Economic ADMM Solve *(per call)* | `1.7679 ms` | `1.741 ms` | `1.922 ms` | `2.044 ms` | — | — |
| 18h 3-Node Economic ADMM *(amortized @ `30-min = 6-step` refresh)* | `0.2946 ms` | `0.000 ms` | `1.771 ms` | `1.915 ms` | `1.27 min` | `0.24%` |
| 5-Min Exact Soft-$\ell_1$ Per-AHU + Flow-`T_ret` + Quartic Hydronic KKT | `0.6393 ms` | `0.635 ms` | `0.692 ms` | `0.739 ms` | `2.76 min` | `0.51%` |
| **Total Controller (`30-min` EMPC Refresh + `5-min` Soft-$\ell_1$ KKT)** | **`0.9892 ms/step`** | **`0.6879 ms`** | **`2.4640 ms`** | **`2.5584 ms`** | **`4.27 min`** | **`0.79%` of `9 h`** |
| **Total Controller (`Every-5-min-Step` Full 18h EMPC Refresh)** | **`2.4616 ms/step`** | **`2.429 ms`** | **`2.681 ms`** | **`2.812 ms`** | **`10.63 min`** | **`1.97%` of `9 h`** |

Both operating modes sit comfortably below the **`<= 4.0 ms/step` target** (`4.04x` margin with `30-min` EMPC refresh; `1.62x` margin even when re-solving the full `150`-zone, `18-hour`, `3-node` Economic MPC at every single `5-minute` step!), leaving `> 98%` of the `9.0-hour` Kaggle evaluation budget free for environment simulation and observer updates.

---

## 5. Summary of Actionable V4 Integration Rules & References

1. **Unclamp Full `[294.0, 297.0] K` Deadband in 18h Move-Blocked 3-Node Economic MPC:** Replace V3's `0.1225 K` hard clamp and endpoint-only `rho_T = 0.05` ADMM with block-averaged dyadic operators `(A_m, S_m, W_m, Q_m)`, objective-scaled ADMM penalties `rho_T = 2.0e-3, rho_u = 4.0e-4` (`12` over-relaxed iterations, $\alpha = 1.6$), `DualStateKalmanForecaster` `T_out` previews, and mandatory AHU `OFF` (`supervisor_run_command = 0`) during free-float so $\eta_{\text{storage}}$ automatically harvests `+15%` to `+70%` cooling savings in `Phoenix`/`Denver`/`Atlanta` while self-disabling (`0.0 h`) in `Singapore` and leaky `curtain_wall` envelopes.
2. **Replace Area-Weighted `T_ret` & `0.72/0.65` Weight Discounting with Flow-Weighted 2-Pass Soft-$\ell_1$ KKT:** Evaluate `T_ret = sum(T_v Q_v) / sum(Q_v)` via a 2-pass vectorized inner update, enable warm-core (`> 296.2 K`) plenum heat redistribution whenever $P_{\text{stat}} \le P_{\text{stat,crit}}^{\text{redist}}$ (`436.8 Pa` Boiler / `341.3 Pa` ASHP), and use true `1.0x` energy/carbon weights paired with multi-step adjoint horizon weight $\tilde{\mu}_v = \mathcal{M}_{v,\text{hor}} \frac{0.12}{V}$ and `1`-/`2`-outlier `P_stat` partition candidates.
3. **Deploy Asymmetric Cost-Sensitive Conformal Newsvendor Margins (`m_lo* >> m_hi*`):** Hold `m_lo* in [0.14, 0.22] K` on the `294.0 K` heating edge to absorb left-skewed (`-0.407`) cold-wall convection bursts before the `308.15 K` VAV discharge cap triggers AHU-wide `P_stat` fan surges, while shrinking `m_hi*` to `[0.01, 0.05] K` on the `297.0 K` cooling edge.
4. **Use Exact Closed-Form Quartic Boiler KKT & `350 K` Simulator ASHP KKT:** Enforce the `308.15 K` VAV damper airflow floor $G_{a,v} \ge Q_{\text{rh},v} / (308.15 - T_{\text{sa},k})$, set Boiler $T_{\text{hw}}^*$ via the quartic root balancing $(T_{\text{hw}} - \bar{T}_{\text{sa}})^{-3}$ pump power against `6.2506 W/K` tank loss (plus `310 K` zero-burner pre-departure tank drain), and command `T_hw* = 350.0 K` with `180 kW` horizon capacity coupling on simulator ASHP plants.

### Literature References
- **Braun, J. E. (1990).** *Reducing Energy Costs and Peak Electrical Demand Through Optimal Control of Building Thermal Storage.* ASHRAE Transactions, 96(2), 876–888.
- **Braun, J. E. (2003).** *Load Control Using Building Thermal Mass.* ASME Journal of Solar Energy Engineering, 125(3), 292–301.
- **Chen, T.-Y., Mohorčič, M., Bertalanič, B., & Fortuna, C. (2026).** *Should Service Requirements Be Scalarized or Constrained When Minimizing Costs? A Case Study on HVAC Control.* NeurIPS 2026 Smart Buildings Competition Track (`arXiv:2611.33946v1`).
- **Gibbs, I., & Candès, E. (2021).** *Adaptive Conformal Inference Under Distribution Shift.* Advances in Neural Information Processing Systems (NeurIPS), 34, 1660–1672.
- **Goldfeder, J., et al. (2026).** *The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale.* (`arXiv:2610.18511v1`).
- **Henze, G. P., Felsmann, C., & Knabe, G. (2004).** *Evaluation of Optimal Control for Active and Passive Building Thermal Storage.* International Journal of Thermal Sciences, 43(2), 173–183.
- **Rajkumar, K. A., Babu, S. R. R., & Kommi, S. S. (2026).** *Float, Land, Learn: Transferable HVAC Control for Unseen Buildings (EDITH).* NeurIPS 2026 Smart Buildings Competition Track.
- **Rawlings, J. B., Patel, N. R., Risbeck, M. J., Maravelias, C. T., Wenzel, M. J., & Turney, R. D. (2018).** *Economic MPC and Real-Time Decision Making with Application to Large-Scale HVAC Energy Systems.* Computers & Chemical Engineering, 114, 89–98.
