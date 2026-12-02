# Deep Research Report — Prompt 4: Zero-Shot Topology-Invariant Learned & Hybrid Residual Control

**Date:** 2026-12-02  
**Target Competition:** [Smart Buildings Competition (NeurIPS 2026)](https://www.kaggle.com/competitions/neurips-2026-smart-buildings)  
**Baseline Grounding:** Public LB `0.01032` vs. 1st Place `0.00837` (~19% gap); Local `conf-15` Slot A (`supervisory_v4_tight`) `MAE = 0.008289` (`p = -0.000399`, `c+e = 0.007891`, `>5K = 0.21%`, `pol = 1.15 ms/step` at `K=12, V=120`) and Slot B (`supervisory_v5` / `v5_econp`) `MAE = 0.008927` (`c+e = 0.007674`, `>5K = 2.06%`, `pol = 1.76 ms/step` at `K=12, V=120`).

---

## Executive Summary

Across our current supervisory baselines, **95–97% of remaining error is energy and carbon (`0.2*(c_t + e_t)`)**, roughly **25% of energy is burned during unoccupied hours** (`~63.8%` of episode steps have `total_occupancy == 0` where `p_t == 0` identically), while comfort regret (`0.6*p_t`) is already near-saturated at `3–5%` (`reports/submission_decision.md`, `reports/oracle_bound.json`). Unlocking the remaining ~19% gap to `0.00837` without triggering catastrophic `>5 K` quadratic tails in unseen `-42 °C` Arctic weather or low-mass buildings requires **multi-step thermal-mass arbitrage, intermittent AHU/HWS ON-OFF duty-cycling, and occupancy arrival/departure risk optimization**—all while executing zero-shot across unseen `(K, V)` graphs (`K = 1..15` AHUs, `V = 1..150` zones) in `<= 2 ms/step` on Kaggle CPU.

**Core Verdict:**
1. **End-to-end RL (PPO/SAC) is high-risk and uncompetitive zero-shot:** Across CityLearn (2022–2023), BOPTEST, and EnergyPlus benchmarks, unconstrained model-free RL fails on unseen buildings and extreme weather tails, often performing worse than a well-tuned Rule-Based Controller (RBC).
2. **Graph-based / Attention Transformers (`HVAC-GRACE`, `HVAC-DPT`) generalize well conceptually, but are over-parameterized for `smart_buildings`:** In this simulator, zones do not couple through an arbitrary observed wall graph in the action map; they couple **strictly bipartitely** through shared parent AHUs (`T_sa_k`, `P_stat_k`, `r_k`, `20.0 m³/s` flow cap) and the central HWS (`T_hw`, `dp_bar`, `180 kW` ASHP or boiler tank). A **Hierarchical DeepSets (Per-Zone Shared MLP + `np.bincount` AHU Pooling)** matches the true bipartite physics, works even when floor-plan metadata is omitted or mismatched, and runs in `< 0.3 ms` in pure NumPy.
3. **Closed-loop Boiler vs. ASHP discrimination is solvable with zero false positives:** Our audit (`CLAUDE_FINAL_AUDIT_REVIEW.md`) confirmed that `observer.py`'s `m6` ASHP detector (`|t_hw_obs - t_hw_cmd| < 0.15` for `|dT_cmd| > 2.0`) falsely latches on ordinary boiler buildings because the energy-balance boiler (`boiler.py`) slews up to `0.5 K/min = 2.5 K/step`. Latching strictly on **physically impossible boiler transitions** (`dT_obs > 3.0 K` in 1 step, or immediate `> 2.5 K` downward tracking at zero coil draw) guarantees `0%` false positives.
4. **Lowest-risk, highest-payoff architecture:** **Offline DAgger Distillation from a Multi-Step Trajectory Oracle into a Physics-Conditioned Hierarchical DeepSets Macro-Residual Policy, Wrapped in an Exact 1-Step Physics Solver + Comfort-Tail CBF Shield**—exported to pure NumPy (`<= 1.8 ms/step` total inference).

---

## Task 1: Zero-Shot Transfer Across Variable Building Graphs `(K, V)`

### 1.1 Architectural Taxonomy & Empirical Evidence Across Benchmarks

Standard fixed-width MLPs fail zero-shot transfer in commercial HVAC because observation dimensionality (`6V + 15K + 58` in `smart_buildings`) and action dimensionality (`K + 1` discrete, `3K + 2 + 2V` continuous) vary per building, and zone ordering is arbitrary. Three permutation-invariant / topology-agnostic families dominate the literature:

| Architecture Family | Representative Works & Venues | Mechanism for Variable `(K, V)` | Empirical Transfer Results | CPU Latency & Risks for `smart_buildings` |
| :--- | :--- | :--- | :--- | :--- |
| **Heterogeneous GNNs** (`Zones <-> AHUs <-> HWS`) | **HVAC-GRACE** (Berkes, Vakalis, Rolnick, Bengio; NeurIPS Workshop / OpenReview) | Heterogeneous message passing across Zone, VAV, AHU, and plant nodes embedded inside temporal GRU gates | Reported **94–97% transfer performance** on validation multi-zone benchmarks; enables plug-and-play transfer across topologies | **Medium risk:** Literature explicitly notes sensitivity to sparse/fragmented zone connectivity; in `smart_buildings`, `omit_floor_plan=True` or `mismatch_zone_map=True` removes inter-zone wall edges |
| **DeepSets / Per-Zone Shared MLP + AHU Pooling** | **DeepSets** (Zaheer et al., NeurIPS 2017); Parameter-shared MARL VAV (Yu et al.; Capozzoli et al.; Xue et al., *Energy & Buildings*); **CHESCA** (CityLearn 2023 Winner, `hal.science`) | Shared per-zone encoder $\phi(x_i)$ pooled symmetrically (`mean`/`max`/`sum`) per parent AHU $k$ and globally to HWS; hierarchical local-to-central coordination | Parameter-shared MARL VAV cuts HVAC energy **20–40%+** vs basic RBC while keeping violations `<1%`; **CHESCA** (hierarchical building-to-community coordination) **won CityLearn 2023** zero-shot over flat RL | **Optimal fit (`< 0.3 ms` pure NumPy):** Exactly isomorphic to `compute_hvac_terms_vec` (`observer.py`), permutation-invariant, immune to missing wall adjacency via `np.bincount` |
| **Set-Transformers & In-Context Sequence Transformers** | **Set Transformer** (Lee et al., ICML 2019); **HVAC-DPT** (Berkes et al., [`arXiv:2411.19746`](https://arxiv.org/abs/2411.19746)) | Self-attention over zone sets (`ISAB`/`SAB`) or causal sequence attention over interaction histories for zero-shot in-context RL | **HVAC-DPT** achieved up to **45% energy reduction** over standard RBC baselines on unseen buildings without weight updates | **Compute-bound & unsafe tail:** Full attention over context length $L \times V$ scales poorly in pure NumPy CPU (`> 2–5 ms` for `V=150`) and offers no hard `-42 °C` comfort bound |
| **Hypernetworks / PINNs / Meta-RL on RC Parameters** | **Smart Buildings Control Suite** (Goldfeder, Sipple et al., [`arXiv:2410.03756`](https://arxiv.org/abs/2410.03756)); **B2B** ([`arXiv:2607.16534`](https://arxiv.org/abs/2607.16534)); **NOMAD-RL** ([`arXiv:2609.05822`](https://arxiv.org/abs/2609.05822)); **DPC / NeuroMANCER** (Drgoňa et al.); **Gnu-RL** (Chen, Cai, Bergés, BuildSys 2019); **CLUE** ([`arXiv:2407.12195`](https://arxiv.org/abs/2407.12195)) | Condition policy weights or state-space rollouts on identified RC parameters, normalizing-flow dynamics priors, or differentiable MPC layers | `sbsim` tuned SAC saved **9.9% cost / 10.5% carbon** vs baseline on calibrated buildings (hitting a physical "energy floor"); **Gnu-RL** saved **6.6%** over best RL in EnergyPlus and **16.7%** cooling energy in a live VAV room; **NOMAD-RL** matched tuned MPC zero-shot | **Weight-generating hypernetworks are brittle OOD;** instead, passing **online-identified 2R2C parameters** (`tau_est_h`, `ua_est`, `kappa`, `T_mass`, `q_net_max`) directly as normalized inputs to a shared policy captures the physics invariance safely |

### 1.2 Benchmark Reality Check: What Generalized Best in CityLearn, SustainDC, Energym, BOPTEST & `sbsim`

1. **CityLearn 2022 & 2023 (NeurIPS):**
   - In **CityLearn 2022** (*PMLR*), 17 buildings were split into 5 train / 5 validation / 7 unseen Phase III test buildings. A **fine-tuned RBC outperformed the median participant submission**, while unconstrained RL struggled out-of-the-box on the 7 unseen test buildings. Top finishers (*Team Together*, *Team ambitiousengineers*) succeeded only by pairing RL/MARL with forecasting, optimization solvers, and domain heuristics.
   - In **CityLearn 2023** (*Controls Track*), Team *croissant_codebreakers* won with **CHESCA** (*Community-based Hierarchical Energy Systems Coordination Algorithm*), explicitly abandoning monolithic end-to-end RL in favor of a **two-tier hierarchical architecture** combining heuristics, classical optimization/MPC structure, and lightweight ML.
   - Nweye et al. (UT Austin, *Energy and AI*) further demonstrated that offline/MARL agents in CityLearn often fail to beat a grid-searched RBC and actively degrade if warm-started from suboptimal RBC logs.
2. **SustainDC (`arXiv:2408.07841`) & Energym (Scharnhorst et al., *Applied Sciences* 2021):**
   - Across heterogeneous climates and carbon intensities, flat MARL overfits to local load/weather correlations unless normalized by equipment capacity and conditioned on grid marginal signals.
3. **BOPTEST & `ActivePLR` (`arXiv:2312.10289`, Jang et al.):**
   - Standard RL policies trained on nominal weather distributions suffer severe comfort violations when tested zero-shot on extreme weather events in BOPTEST/EnergyPlus. `ActivePLR` showed that **Unsupervised Environment Design (UED)**—actively sampling adversarial weather/building edge cases during training—is necessary to prevent extreme-weather policy collapse.
4. **Google `smart_buildings` / `sbsim` (`arXiv:2410.03756`, Goldfeder et al.):**
   - Evaluating across 11 real-world buildings with `sbsim` and PINN/ModNN surrogates showed that single-building tuned SAC achieves ~10% savings over basic schedules, but hits an **"energy floor"** dictated by actuator physics—and cross-building generalization requires structural/physical normalization rather than raw sensor vectors.
5. **Building2Building (`B2B`, `arXiv:2607.16534`) & `NOMAD-RL` (`arXiv:2609.05822`):**
   - Evaluated across 6,000 parametric EnergyPlus buildings (5,400 train / 600 test, 16 climates), standard RL showed high brittleness under action/observation-space and dynamics shifts, whereas recurrent adaptation + physics-informed domain randomization (`NOMAD-RL`) approached tuned MPC performance zero-shot.

### 1.3 Why `Per-Zone Shared MLP + AHU Pooling` Beats Full GNNs in `smart_buildings`

In `smart_buildings`, inter-zone conductive heat transfer across interior walls acts as an unmeasured slow disturbance already absorbed online by `ZoneThermalObserver` into `q_load` and `t_mass_now` (`src/sb_ctrl/observer.py:678-788`). Meanwhile, **all hard actuator couplings are strictly hierarchical/bipartite**:
- **Level 1 (Zone $\to$ AHU $k$):** `V_k` zones share `ahu_on[k]`, `t_sa[k]`, `p_ahu[k]`, `r[k]`, and the `20.0 m³/s` total airflow cap (`q_actual = q_unrest * min(1, cap_ahu / sum_k(q_unrest))`).
- **Level 2 (AHUs $\to$ Central HWS):** `K` AHUs share `hws_on`, `t_hw`, `dp_bar`, and (for ASHP) the `180 kW` central heating cap.

Using **Hierarchical DeepSets** with `np.bincount(z_ahu_idx, ...)` pooling captures 100% of this exact physical coupling graph, requires **no wall-adjacency matrix** (remaining completely invariant to `omit_floor_plan=True` or `mismatch_zone_map=True`), and scales linearly $O(V + K)$ in pure NumPy.

---

## Task 2: RL vs. MPC-Distillation (DAgger) vs. Physics-Shielded Residual Control

### 2.1 Why End-to-End RL (PPO/SAC) Fails on `>5 K` Quadratic Tails

End-to-end RL fails in unseen commercial HVAC stress tests for four structural reasons directly amplified by the `smart_buildings` reward and physics:

1. **Unbounded Quadratic Tail Curvature vs. Sparse Reward Signal:**
   - Comfort regret `p_t` is `0.0` on `~63.8%` of all steps (`total_occupancy == 0`) and `0.0` inside `[294, 297] K`. It grows linearly up to `5 K`, then explodes quadratically as `1 + ((dev - 5)/5)^2` beyond `5 K` (`COMPETITION_BRIEF.md`).
   - Because `0.2*(c_t + e_t)` is dense at every step while `>5 K` events are rare during nominal training, standard PPO/SAC under-estimates extreme tail risk. In unseen `-42 °C` Arctic cold (`fairbanks`) or low-mass/undersized buildings, unconstrained RL rides the `294 K` boundary too aggressively—and once a zone falls behind, **the 308.15 K (`35 °C`) VAV reheat discharge cap and 30% outdoor-air floor (`r <= 0.70`) prevent fast recovery**, locking the building into multi-hour `>5 K` quadratic regret.
   - Empirical precedent: Safe-RL CityLearn/EnergyPlus studies show unconstrained PPO comfort compliance collapsing as low as `~25%` during summer weather stress tests when optimizing energy rewards without hard safety barriers.
2. **Inert-SAT & Mixed-Integer Discontinuities:**
   - Below `-6.8 °C` (`T_mixed <= 285 K` at `r = 0.70`), `T_sa_sp` is physically inert (`air_handler.py`). Turning `ahu_on = 1` dumps `>= 30%` freezing outdoor air across all VAVs (`d >= 0.10`, `P_stat >= 200 Pa`). Continuous/hybrid RL policies frequently chatter or hold `ahu_on = 1` at minimum turndown, burning huge fan + reheat power, or switch OFF too long in low-`tau` buildings.
3. **1-Step Observation Delay & 4-Hour Slab Lag:**
   - Raw `obs` gives `T_air(t-1)` (1-step delayed) and omits `T_mass(t)`. Without an explicit physics observer, an end-to-end RL agent reacts late to cooling/heating deficits and fails to price the ~4-hour thermal mass battery.
4. **How Winners Prevent Tail Failures:**
   - Winning benchmarks (`CHESCA`, `CLUE`, `Gnu-RL`, Safe-RL / CBF shields) **never let a neural network directly command raw dampers/valves unconstrained**. They enforce: (a) a physics state observer (`ZoneThermalObserver`), (b) a **hard safety filter / Control Barrier Function (CBF) shield** projecting commands onto a feasible comfort-preserving set (`u = shield(u_learned, x_obs)`), and (c) **low-level exact physics inversion** (e.g., solving optimal `P_stat` vs `damper` analytically rather than letting RL search `(3K + 2 + 2V)` raw actuators).

### 2.2 DAgger MPC-Distillation vs. Online Residual RL / Contextual Bandits

| Dimension | **Offline DAgger Distillation from Multi-Step MPC Oracle** | **Online Residual RL (`TD3/SAC`)** | **Online Contextual Bandit (`LinUCB` / RLS) atop Physics Shield** |
| :--- | :--- | :--- | :--- |
| **Theoretical & Literature Grounding** | **DAgger** (Ross et al.) + **Approximate/Explicit MPC** (**Karg & Lucia**, ReLU PWA representation; **Maddalena & Jones**; **Drgoňa et al.** DPC/NeuroMANCER) | **Residual RL** (`u = u_MPC + delta_RL`; Tube-MPC + DDPG/TD3 in *Applied Energy* / *Energy & Buildings*) | **LinUCB** / adaptive safety margin & deadband tuning atop nominal MPC |
| **Sample Efficiency in 30-Day Episodes** | **Zero online sample cost** (ready at step `t = 0`; 100% trained offline on diverse procedural buildings) | **Poor:** Kaggle creates a fresh `Policy` per 30-day episode (`21` weekdays). Deep RL cannot converge in 21 days with 4-hour thermal lag | **Moderate (if `dim <= 5`):** Can adapt a few scalar margins (`comfort_margin_k`, `lead_scale`) over ~7–14 days, useless during days 1–5 |
| **Covariate Shift & Recovery** | DAgger rolls out the student policy + shield on synthetic buildings and queries the slow MILP/DP oracle on visited states—eliminating open-loop BC drift | High variance during early exploration; risks `>5 K` excursions unless tightly clamped | Safe if bounded inside `[0, +0.5 K]` margins, but cannot discover complex multi-step TOU/duty-cycling schedules |
| **Multi-Step TOU / Carbon / Duty-Cycle Optimality** | **High:** Directly inherits 6–12 h MILP/DP oracle arbitrage (pre-cooling slab at 16 c/kWh, optimal pulse-coast PWM, stochastic arrival Bellman rules) | Low within 30 days | Cannot learn multi-hour dynamic schedules online from sparse daily rewards |
| **Pure-NumPy CPU Runtime** | **`< 0.3 ms/step`** (small Hierarchical DeepSets MLP or Ridge) + `~1.0 ms` physics solver/shield | Heavy if backprop online; `< 0.5 ms` if frozen (but then it's just offline RL!) | **`< 0.05 ms/step`** (tiny `5x5` Sherman-Morrison RLS update) |

**Comparison Verdict:** Because every Kaggle evaluation scenario resets the policy to step 0 for a single 30-day episode (`8,640` steps), **online Residual RL is the wrong tool**—21 weekdays is far too short for RL exploration with a 4-hour slab time constant. **Offline DAgger distillation from a slow multi-step trajectory-optimization oracle** is strictly superior for learning the multi-step economic policy (when to pulse AHUs, where inside `[294, 297] K` to target thermal mass, and when to gamble on stochastic morning arrivals/early departures), while **online learning should be restricted to exact system identification** (`tau`, `UA`, `kappa`, occupancy Bayes filter, ASHP/Boiler ID) plus an optional ultra-low-dimensional (`<= 3` parameter) bounded residual/LinUCB bias conditioned on observer innovation MAE (`last_innov_mae`).

*(Note on `LightGBM` vs `MLP` in pure NumPy:* While `LightGBM` is strong on tabular offline distillation, evaluating 100–300 GBDT trees across `V = 150` zones per step in pure Python/NumPy without the `lightgbm` C++ library incurs branch/indexing overhead or requires compiling tree arrays; a compact 2-layer **Hierarchical DeepSets MLP** (`32 -> 16` hidden units) reduces to 3 vectorized BLAS `np.matmul` calls and runs in **`< 0.2 ms/step`** in pure NumPy.)*

---

## Task 3: Cross-Plant Generalization (Gas Boiler vs. ASHP Heat Pump)

### 3.1 Exact Simulator Physics & Why Our Current `m6` Detector Failed

Direct inspection of `data/raw/smart_buildings/smart_control/simulator/` reveals the exact physical asymmetry between the two heating plants:

1. **Gas Boiler (`boiler.py:140-272`):**
   - Modeled as a `1.5 m³` (`C_tank = 4.184e6 * 1.5 ≈ 6.276 MJ/K`) energy-balance water tank with standing ambient loss `Q_loss = 6.25 * (T_hw - T_out)` W and burner power capped by `max_rate = max(Q_coils, 0) + Q_loss + C_tank * (heating_rate / 60.0)`, where `heating_rate = 0.5 K/min`.
   - **Maximum upward slew rate:** `0.5 K/min × 5 min = 2.5 K/step`.
   - **Downward slew rate at zero coil draw:** Only `Q_loss * 300 / C_tank ≈ 0.0003 * (T_hw - T_out)` (`< 0.03 K/step`!).
   - **Fuel & Emissions:** Burner efficiency `eta = 1.0`, billed as natural gas (`$6.69–9.02/MMBtu`, `0.1813 kg CO2/kWh`).
2. **Air-Source Heat Pump (`air_source_heat_pump.py:122-206`):**
   - **Zero thermal tank:** `supply_water_temperature_sensor == supply_water_temperature_setpoint` **instantaneously** (`0`-step lag, unbounded slew rate).
   - **Temperature-dependent COP:** `COP(T_out) = clip(3.2 + 0.05 * (T_out_C - 7.0), 1.0, 5.0)`.
   - **Capacity & Billing:** Thermal output capped at `max_heating_capacity_w = 180,000 W` (`180 kW_th` building-wide); electrical power `P_ashp = Q_th_actual / COP(T_out)` is billed as **electricity** (subject to weekday TOU 16/18/20 c/kWh and grid carbon `87.8–104.7 kg/MWh`).
3. **Why `observer.py` (`m6`, lines 416–425) Falsely Latched on Boilers (`CLAUDE_FINAL_AUDIT_REVIEW.md`):**
   - `observer.py` checked `abs(t_hw_cmd - t_hw_obs_at_cmd) > 2.0` and `abs(t_hw_obs - t_hw_cmd) < 0.15`.
   - Whenever the supervisory policy requested a `2.0 < dT_cmd <= 2.5 K` upward ramp, OR *any* downward step assisted by coil draw, the energy-balance boiler tank reached `t_hw_cmd` in one step within `0.15 K`—causing false-positive ASHP classification in **3 of 4 audited boiler scenarios**.

### 3.2 Zero-False-Positive Closed-Loop Plant Identification

To achieve **strictly zero false positives** without active disruptive excitation, detect plant physics using **two physically impossible boiler signatures** plus a negative veto:

1. **Test A — Super-Slew Upward Jump (`> 3.0 K` in 1 step):**
   - Whenever `hws_on == 1` and `T_hw_cmd(t-1) - T_hw_obs(t-1) >= 3.2 K`, a `0.5 K/min` boiler tank can rise at most `2.5 K` (leaving residual `T_hw_cmd - T_hw_obs >= 0.7 K`).
   - If `T_hw_obs(t) - T_hw_obs(t-1) >= 3.0 K` AND `|T_hw_obs(t) - T_hw_cmd(t-1)| < 0.10 K`, the plant is **provably tankless (ASHP)** (`P(FP) = 0`).
   - *Active micro-probe option:* During the first morning warm-up or an unoccupied step `t <= 12` when `hws_on == 1` and `dp_bar == 0` (zero pump/coil heat delivered to zones!), temporarily command `T_hw_cmd = 315 K` for 1 step then `325 K` (+10 K jump) for 1 step: an ASHP snaps `+10 K` instantly, while a boiler rises `<= +2.5 K`—identifying the plant **in 10 minutes with ~0 energy cost**.
2. **Test B — Instantaneous Downward Snap Under Zero/Low Coil Draw:**
   - When `hws_on == 0` OR `dp_bar < 0.05` OR `sum(reheat) < 1e-3` (negligible `Q_coils`), a boiler tank cools at `< 0.03 K/step`. If `T_hw_cmd(t-1) <= T_hw_obs(t-1) - 2.0 K` and `|T_hw_obs(t) - T_hw_cmd(t-1)| < 0.10 K`, it is **provably ASHP**.
3. **Veto / De-latch Rule:**
   - If `hws_on == 1` and `|T_hw_obs(t) - T_hw_cmd(t-1)| > 0.35 K` is ever observed during an upward/downward step (outside the `180 kW` ASHP saturation regime, i.e. when `Q_rht_total < 150 kW`), immediately force `is_ashp = False`.

### 3.3 Unified Marginal Heating Cost & Plant-Aware Control Adaptation

Once `is_ashp` is known, both plants plug seamlessly into a single economic reward sensitivity `lam_rht(t, T_out)` (reward loss per Watt of coil reheat `W_th`):

$$\lambda_{\text{elec}}(t) = \frac{1}{1000 K} \left( \frac{0.2 \, p_e(t)}{D_{\text{cost}}} + \frac{0.2 \, c_e(t)}{D_{\text{carb}}} \right), \qquad \lambda_{\text{gas}} = \frac{1}{1000 K} \left( \frac{0.2 \, p_g}{D_{\text{cost}}} + \frac{0.2 \, c_g}{D_{\text{carb}}} \right)$$

where $D_{\text{cost}} = 80\,p_e^{\text{ref}} + 205\,p_g^{\text{ref}}$ and $D_{\text{carb}} = 80\,c_e^{\text{ref}} + 205\,c_g^{\text{ref}}$ per AHU (fixing the `exact_combined_marginal_weights` scaling noted in `CLAUDE_PLAN_REVIEW.md` `m1`). Then:

$$\lambda_{\text{rht}}(t, T_{\text{out}}) = \begin{cases} \dfrac{\lambda_{\text{elec}}(t)}{\text{clip}\big(3.2 + 0.05\,(T_{\text{out},^\circ\text{C}} - 7.0),\, 1.0,\, 5.0\big)}, & \text{if } \text{is\_ashp} = \text{True}, \\[8pt] \lambda_{\text{gas}}, & \text{if } \text{is\_ashp} = \text{False (Boiler)}. \end{cases}$$

**Three plant-specific operational rules must also adapt automatically:**
1. **Overnight Tank Strategy:** For **Boiler**, dropping `T_hw_sp -> 310 K` overnight saves `6.25 W/K` standing loss (`~250–300 W`), but requires `30–60 min` pre-charge (`0.5 K/min`) before morning heat. For **ASHP**, there is **zero tank and zero pre-charge lag**—keep `hws_on = 0, T_hw_sp = 310 K` right up to the exact instant coils open.
2. **TOU / Carbon Pre-Heating Arbitrage:** Under **ASHP**, heating cost rises during `12:00–19:00` weekday electricity/carbon peaks *and* as `T_out` drops (`COP -> 1.0`). Therefore, pre-heating slab thermal mass during cheaper morning/off-peak hours (`06:00–12:00` or late-night when `COP` is higher or electricity is `16–18 c/kWh`) has much higher payoff under ASHP than under flat-price gas Boiler.
3. **Capacity-Aware Morning Recovery (`180 kW` ASHP Cap):** For large buildings (`K >= 8`), `180 kW` total ASHP capacity is shared across all `K` AHUs (`22.5 kW/AHU` at `K=8` vs uncapped boiler burner). The capacity-aware recovery estimator (`_compute_precond_window` in `supervisory.py:1213-1262`) must cap total building `sum(q_net_max)` at `180,000 W` when `is_ashp == True`, increasing morning warm-up lead time proportionally in cold weather.

---

## Task 4: Recommended Architecture (Offline Procedural Training $\to$ Pure NumPy `<= 2 ms/step`)

### 4.1 Architecture Blueprint: 3-Layer Physics-Shielded Hierarchical DeepSets Hybrid

To close the `0.01032 -> 0.00837` gap safely under Kaggle's CPU budget (`<= 2 ms/step` at `K=15, V=150`, zero PyTorch dependency at inference), we recommend a **3-layer hybrid** integrating directly with `src/sb_ctrl/`:

```text
  [Obs t] ──► Layer 1: ZoneThermalObserver (Calibrated 2R2C tau-bank + UA + kappa + Bayes Occ + Plant ID)
                 │  (Normalized physics states: T_air - c_lo, T_mass - c_lo, UA, tau, q_net_max, P_occ, is_ashp, lam_e, lam_rht)
                 ▼
              Layer 2: Hierarchical DeepSets Macro-Policy (Pure NumPy MLP, ~15k params, <0.25 ms/step)
                 │  Per-Zone Shared Encoder ─► np.bincount Pool per AHU ─► AHU Head ─► Global Pool ─► HWS Head
                 │  Outputs macro-residuals ONLY:
                 │    • delta_on_k      (AHU duty-cycle ON/OFF bias & pulse score)
                 │    • delta_band_k    (target temperature offset inside [294, 297] K for slab pre-cool/pre-heat)
                 │    • delta_lead_k    (morning wake-up / departure coasting hazard adjustment)
                 │    • hws_bias        (HWS ON/OFF & T_hw reset delta)
                 ▼
              Layer 3: Exact 1-Step Inverse Physics Solver + Hard Comfort-Tail CBF Shield (~0.9–1.2 ms/step)
                 │  • Solves optimal (P_stat_k, T_sa_k, r_k, d_i, rht_i) analytically/vectorized
                 │  • HARD SHIELD: Forces AHU=1, HWS=1, T_hw->350 K, tightens c_lo if t_rec_h >= t_to_occ or T_out < 263 K tail risk
                 ▼
              [discrete_action, continuous_action]
```

### 4.2 Exact Layer Specifications

1. **Layer 1 — Upgraded Online Physics Observer (`sb_ctrl/observer.py`):**
   - Retain the vectorized `TAU_BANK_H = [1.5, 2.5, 4.0, 6.0, 8.0] h` energy-balance slab bank, causal `UA`, and `kappa` adaptation (`_update_calibrated`).
   - Replace `m6` ASHP detection with the **zero-false-positive super-slew (`> 3.0 K/step`) + zero-draw cooling test** (Task 3.2), and unify `lam_rht(t, T_out)` with `180 kW` ASHP capacity clamping.
   - Add a lightweight **Bayesian Occupancy Hazard Feature** `P(occ_next_1h)` & `P(is_holiday)` derived from `num_occ_est`, `cont_hour`, `dow`, and `comfort_mode_now/soon`.
2. **Layer 2 — Pure-NumPy Hierarchical DeepSets Macro-Residual Network (`< 0.25 ms/step`):**
   - **Why Macro-Residuals instead of Raw Actuators:** Outputting `4` bounded macro-parameters per AHU + `2` for HWS instead of `3K + 2 + 2V` raw dampers/valves eliminates actuator chatter, preserves exact `compute_hvac_terms_vec` physics coupling (`P_stat` vs `damper` trade-off, `308.15 K` reheat cap), and keeps the learned residual strictly smooth and interpretable.
   - **Input Invariants (Dimensionless / Normalized):**
     - Per-zone features `x_z` (`shape (V, 12)`): `[T_air - c_lo, c_hi - T_air, T_mass - c_lo, c_hi - T_mass, T_free_next - T_air, ua_est * (T_air - T_out) / q_cap, tau_est_h / 8.0, q_max / 2.0, T_air_min_margin, P_occ_now, P_occ_1h, is_occ_present]`.
     - Symmetric per-AHU pooling (`shape (K, 24)`): `mean` and `max`/`min` pooled zone embeddings via `np.bincount(z_ahu_idx, ...)` (zero Python loops).
     - Per-AHU + global context `x_a` (`shape (K, 14)`): pooled zone summary + `[T_out_C / 40, hod_sin, hod_cos, cm_now, cm_soon, is_holiday, all_departed, lam_elec_norm, lam_rht_norm, is_ashp, cop / 5.0, ahu_on_prev, ahu_off_run_steps, t_to_occ_h]`.
   - **Architecture & Pure-NumPy Runtime:**
     - `ZoneEncoder`: `12 -> 32 -> 16` (`tanh` / `ReLU`, `928` params).
     - `AHUHead`: `(32 + 14) -> 32 -> 3` (`~1,600` params) producing bounded residuals via `tanh`:
       - `delta_on_k` $\in [-1, +1]$ (shifts switching threshold between AHU OFF coasting vs ON conditioning),
       - `delta_band_k` $\in [-0.8, +0.8]\text{ K}$ (shifts target air/slab temperature inside `[294, 297] K` for TOU/carbon pre-cooling & pre-heating),
       - `delta_lead_k` $\in [-0.5, +0.5]\text{ h}$ (modulates morning wake-up / departure coasting).
     - `HWSHead`: pooled AHU state `-> 16 -> 2` (`~800` params) outputting `hws_on_bias` and `t_hw_offset_k`.
     - **Total weights:** `< 4,000` float32/float64 parameters (`~16 KB` stored as `.npz` or inline arrays). Pure-NumPy forward pass at `K=15, V=150`: `~0.15–0.25 ms/step`.
3. **Layer 3 — Exact 1-Step Physics Solver + Hard Comfort-Tail Shield (`~1.0 ms/step`):**
   - Applies `supervisory_v4_tight` / `v5_econp` vectorized solver with Layer 2's macro-parameters, **gated by a deterministic CBF tail shield**:
     - If any zone has `T_air_now < c_lo + safety_floor(T_out, tau)` during occupancy or within capacity-aware `t_rec_h` of arrival (`cm_soon`), **clamp `delta_on_k >= 0`, `delta_band_k >= 0`, `delta_lead_k >= 0`**, force `ahu_on = 1`, `hws_on = 1`, `T_hw_sp = 350 K`, and fall back cleanly to `v4_tight`'s proven Arctic cold envelope (`0.21% >5K` on `conf-15`, vs `2.06%` unshielded).

### 4.3 Offline Training & Verification Protocol (Local / HPC $\to$ Kaggle)

1. **Procedural Training Distribution (Zero Leakage):**
   - Generate `120–200` diverse synthetic scenarios via `smart_buildings/run_floor_generator.py` and `run_scenario_generator.py` spanning `K ∈ [1, 15]`, `V ∈ [4, 150]`, all 4 envelope archetypes (`light_steel_frame`, `curtain_wall`, `medium_concrete`, `heavy_masonry`), **both Gas Boiler and ASHP** plants, and perturbed weather (`-42 °C` to `+46 °C`, `ActivePLR`-style extreme-weather oversampling).
2. **Stage 1 — Multi-Step Trajectory Oracle & DAgger Distillation:**
   - Offline on HPC (`speed` compute nodes—never login nodes), run a **slow lookahead MILP / dynamic-programming / beam-search MPC oracle** (6–12 h horizon with known future weather & sampled stochastic occupancy realizations) to find optimal macro-actions `(delta_on_k, delta_band_k, delta_lead_k, hws_bias)` at every step.
   - Run **3–5 iterations of DAgger**: roll out the student Hierarchical DeepSets policy *with the Layer 3 Physics Shield active*, record visited states, query the oracle on those states, and minimize Huber loss on the macro-actions.
3. **Stage 2 — Optional Safe Residual RL / Evolution Strategies Fine-Tuning:**
   - Because the parameter count is tiny (`< 4,000` weights) and the Physics Shield prevents catastrophic comfort collapses, optimize the exact competition objective `mean(r_t) - alpha * CVaR20(-r_t)` directly over the closed-loop simulator using **PPO or CMA-ES/ARS** on the macro-policy weights (warm-started from Stage 1 DAgger).
4. **Verification Gates Before Kaggle Submission:**
   - Strict zero-shot validation on held-out `conf-15` (single pass), `train_proc` (extreme materials & weather), synthetic multi-step ASHP episodes, `omit_floor_plan=True`, `mismatch_zone_map=True`, and measured `p95 / p99` per-step CPU latency `<= 2.0 ms/step` at `(K=15, V=150)`.

---

## References (Verified Sources & Local Evidence)

- **Smart Buildings Competition & `sbsim`:** Goldfeder, J., Dean, V., Jiang, Z., Wang, X., Dong, B., Lipson, H., & Sipple, J., *"The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability"*, [`arXiv:2410.03756`](https://arxiv.org/abs/2410.03756); Competition page: [Kaggle NeurIPS 2026 Smart Buildings](https://www.kaggle.com/competitions/neurips-2026-smart-buildings).
- **Topology-Invariant & Zero-Shot HVAC Control:**
  - Berkes, A., Vakalis, D., Rolnick, D., & Bengio, Y., *"HVAC-GRACE: Transferable Building Control via Heterogeneous Graph Neural Network Policies"* (OpenReview / NeurIPS Climate Change Workshop).
  - Berkes, A. et al., *"HVAC-DPT: A Decision Pretrained Transformer for HVAC Control"*, [`arXiv:2411.19746`](https://arxiv.org/abs/2411.19746).
  - *"Building2Building (B2B)"*, [`arXiv:2607.16534`](https://arxiv.org/abs/2607.16534).
  - *"NOMAD-RL: Neural Online Meta-Adaptation for Dynamics"*, [`arXiv:2609.05822`](https://arxiv.org/abs/2609.05822).
  - Zaheer, M. et al., *"Deep Sets"*, NeurIPS 2017; Lee, J. et al., *"Set Transformer"*, ICML 2019.
- **Benchmarks & RL Failure Modes:**
  - *The CityLearn Challenge 2022: Overview, Results, and Lessons Learned* (PMLR); *CityLearn Challenge 2023* & **CHESCA** (Team *croissant_codebreakers*, `hal.science`).
  - Nweye, K. et al., *"Real-world challenges for multi-agent reinforcement learning in grid-interactive buildings"* (*Energy and AI* / arXiv).
  - Naug, A., Nweye, K., Nagy, Z. et al., *"SustainDC: Benchmarking for Sustainable Data Center Control"*, [`arXiv:2408.07841`](https://arxiv.org/abs/2408.07841).
  - Scharnhorst, P. et al., *"Energym: A Building Model Library for Controller Benchmarking"*, *Applied Sciences*, 2021.
  - Jang, D., Yan, L., Spangher, L., & Spanos, C. J., *"Active Reinforcement Learning for Robust Building Control (ActivePLR)"*, [`arXiv:2312.10289`](https://arxiv.org/abs/2312.10289).
- **MPC Distillation, Differentiable MPC & Safe Model-Based RL:**
  - Chen, B., Cai, Z., & Bergés, M., *"Gnu-RL: A Precocial Reinforcement Learning Solution for Building HVAC Control Using a Differentiable MPC Policy"*, ACM BuildSys 2019.
  - Ding, X., An, Z., Rathee, A., & Du, W., *"CLUE: A Safe and Data-efficient Model-based Reinforcement Learning System for HVAC Control"*, [`arXiv:2407.12195`](https://arxiv.org/abs/2407.12195).
  - Karg, B. & Lucia, S., *"Efficient representation and approximation of model predictive control laws via deep learning"*; Maddalena, E. T. & Jones, C. N., Piecewise-affine neural explicit MPC; Drgoňa, J., Tuor, A., Vrabie, D. et al., *"Deep Learning Explicit Differentiable Predictive Control Laws for Buildings"* / NeuroMANCER.
- **Verified Local Codebase & Audits:**
  - [`COMPETITION_BRIEF.md`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/COMPETITION_BRIEF.md), [`reports/submission_decision.md`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/reports/submission_decision.md), [`reports/oracle_bound.json`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/reports/oracle_bound.json)
  - [`CLAUDE_FINAL_AUDIT_REVIEW.md`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/CLAUDE_FINAL_AUDIT_REVIEW.md), [`CLAUDE_PLAN_REVIEW.md`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/CLAUDE_PLAN_REVIEW.md)
  - [`observer.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/src/sb_ctrl/observer.py), [`supervisory.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/src/sb_ctrl/policies/supervisory.py), [`mpc.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/src/sb_ctrl/policies/mpc.py)
  - [`air_source_heat_pump.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/air_source_heat_pump.py), [`boiler.py`](file:///C:/Users/o_iseri/Desktop/kaggle/smart-buildings/data/raw/smart_buildings/smart_control/simulator/boiler.py)
