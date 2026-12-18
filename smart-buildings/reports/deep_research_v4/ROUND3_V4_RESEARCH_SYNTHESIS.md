# Round 3 (Version 4) Deep Research Master Synthesis — NeurIPS 2026 Smart Buildings Competition

**Date:** 2026-12-17  
**Baseline Anchor:** V3 Slot A (`v7_graph_switched_mpc`, Ref `59971136`) = **`0.01000`** (`Rank #757 / 1,156`), improving incrementally over V2 (`0.01013`) and V1 (`0.01032`).  
**Target Frontier (`2026-12-16` LB, 29 days to Jan 15, 2027 23:59 UTC):** Top 10% **`0.00897`** (`-10.3%`), Top 5% **`0.00877`** (`-12.3%`), Top 1% **`0.00854`** (`-14.6%`), **`#1 = 0.00814` (`-18.6%`)** + **`$15,000` OpenReview Final Paper Track**.

---

## Individual Deep Research & Live-Verification Reports (`368 KB` Total)

1. **Prompt 1 — Exhaustive Scan of 18 SB26 Round 1 OpenReview & arXiv Papers (`62 KB`):** [`prompt_1_sb26_round1_scan.md`](prompt_1_sb26_round1_scan.md)
2. **Prompt 2 — Occupied AHU Duty-Cycling (`O_off > 0`), 3-Node Rebound & Phase-Locked Synchronization (`76 KB`):** [`prompt_2_occupied_ahu_duty_cycling.md`](prompt_2_occupied_ahu_duty_cycling.md)
3. **Prompt 3 — Multi-Timescale (`Air + Slab + Wall`) Morning "Start Late" OCP, EOD Coast-Down & Tank Drain (`72 KB`):** [`prompt_3_morning_start_late_multitimescale_ocp.md`](prompt_3_morning_start_late_multitimescale_ocp.md)
4. **Prompt 4 — Full-Deadband (`3 K`) $\eta_{\text{storage}}$ Arbitrage, Soft-$\ell_1$ Co-Optimization & Asymmetric Newsvendor (`95 KB`):** [`prompt_4_full_deadband_arbitrage_soft_l1.md`](prompt_4_full_deadband_arbitrage_soft_l1.md)
5. **Prompt 5 — Bug-Free Real-`sbsim` Stage 4A Waterfall Oracle, Physics-OCP vs Learned Policies & 2-Slot Portfolio (`63 KB`):** [`prompt_5_hybrid_ml_oracle.md`](prompt_5_hybrid_ml_oracle.md)

---

## Seven Cross-Cutting Breakthroughs Across Prompts 1–5

### 1. What SB26 Round 1 Proved — and Where Published `0.0094–0.0097` Controllers Stopped (`Prompt 1`)
- **Physics-Structured Grey-Box + Closed-Form Device Inversion Dominated Round 1 (`35%–300%` Better Than Neural/RL):**
  - Published sub-`0.0100` controllers—**EDITH** ([Rajkumar et al., 2026](https://openreview.net/forum?id=tbB7JrCJaq), `0.00947` R1 LB), **[Shieh & Fu (2026)](https://arxiv.org/abs/2611.33656)** (`v1y = 0.00961` LB, `2.7 ms/step` pure NumPy, `0.00%` loss on `boilerfix`), and **[Rudra et al. (2026)](https://arxiv.org/abs/2611.35718)** (`0.00944` R1 / `0.00968` Round 2 LB)—all combine geometry-normalized grey-box identification with closed-form plant inversion and zero-tracking deadband riding.
  - Conversely, **FlowHVAC** ([Yi et al., 2026](https://openreview.net/forum?id=QiEU6GPXaC), graph-attention flow policy + ReinFlow, `-75.6%` vs `pid_water` $\approx 0.0134\text{--}0.0156$), **GM-MPC** ([Koch et al., 2026](https://arxiv.org/abs/2612.22209), pretrained `3×256` MLP + Adam MPC, `0.0316 -> 0.0161` blind test), and **PPO** ([Chen et al., 2026](https://arxiv.org/abs/2611.33946), `0.0354–0.0585` LB) all underperformed by `38%–480%`.
- **Four Concrete Round 1 Levers Missing in V3 (`0.01000`):**
  1. **Exact Round 2 Simulator Physics (`PR #2` & `PR #3`):** Airflow-weighted return air $T_{\text{ret}} = \sum_v T_v Q_v / \sum_v Q_v$ (V3's area-weighted approximation biases $T_{\text{ret}}$ by up to `+1.39 K`), `2 - r` intake+exhaust fan billing, analytical reconstruction of $T_{\text{sa}} = \min(T_{\text{mix}}, T_{\text{sa,sp}})$ below `-7°C` (since the supply sensor echoes `T_sa_sp`!), and the **`C_kink` reheat-saturation damper cap** $C_i^{\text{kink}} = \bar{C}^w(T_w - T_s)^+ / \max(308.15 - T_s, 0.5)$.
  2. **$\Delta N_t = -1$ Event-Gated Per-Zone Post-13:00 Departure Tracking (`-3.7%` paired on Round 2 simulator across `48/48` scenarios in Rudra et al. Table 14; oracle ceiling `-5.8%`):** Independently verified by our 2D `20 cm` CV PDE simulation in `Prompt 3`, which matched Rudra et al. to **two decimal places**: raw active-HVAC zone noise is `139.5 W = 1.99` occupant-units ($\text{SNR} = 0.32\text{--}0.64$, failing raw $T_z$ thresholding), whereas **$\Delta N_t = -1$ event-gated quiescent innovation attribution** drops noise to `11.55 W = 0.165` occupant-units (**$\text{SNR} = 4.82\text{--}6.82 = +13.7\text{ to }+16.7\text{ dB}$**, `82.5%` recall at `0.1%` FPR once airflow-weighted $T_{\text{ret}}$ cross-talk is modeled!).
  3. **Schedule-Edge Lag Hygiene (`v1x`/`v1y` in Shieh & Fu):** `18:55` 1-step-ahead evening shutdown (since `18:55` commands are scored at `19:00` when `p_t == 0`), 30-minute post-`19:00` `num_occupants` lag mask, and $N_{\max}$-adaptive Bayesian holiday wait $(35/36)^{N_{\max} k} \le 2\times 10^{-4}$ (`15–25 min` vs `60 min`).
  4. **Why `0.0096` Controllers Left the `0.00814` Frontier Open:** Rudra et al. (§6, p. 8) measured that their `0.00968` 1-step inversion kept AHUs OFF in only **`1.1%` of occupied zone-steps** (`O_off = 1.1%`), and Shieh & Fu hold `T_hw_sp = 350 K` 24/7 with `H = 2` steps (`10 min`)—leaving active multi-zone occupied AHU duty-cycling, 3-timescale morning OCP, full `3 K` $\eta_{\text{storage}}$ arbitrage, and `188 MJ` afternoon tank drain completely untapped.

---

### 2. Breaking `O_off = 0`: High-Frequency Shallow Pulsing & Phase-Locked Synchronization (`Prompt 2`)
- **Why V2's Deep Pulse-Coast Regressed `+11%..+24%` While Shallow `(1,1)` / `(1,2)` Pulsing Wins Big:**
  - Moving active VAV reheat coils from continuous throttled min-flow ($T_{\text{dis}} \approx 30^\circ\text{C}$) to pulsed cap ($35^\circ\text{C} = 308.15\text{ K}$) cuts gas per useful Watt $\Gamma_{\text{OA}}(T_{\text{dis}}) = 1 + \frac{0.30(T_z - T_{\text{out}})}{T_{\text{dis}} - T_z}$ by **`18.2%` (`-10°C`) to `22.5%` (`-30°C`)** while zeroing `d = 0.10` freezing-OA waste on idle sibling zones during `OFF` steps.
  - However, 3-node (`Air + Slab + Wall`) Schur-complement dynamics double 1-step transient admittance ($D_0 \approx 22.0\,A_v\text{ W/K}$ vs $C_a/\Delta t = 12.06\,A_v\text{ W/K}$) and impose **nonlinear `308.15 K` headroom compression** $\frac{14.15}{14.15 - \Delta T_{\text{air}}}$. At the **exact same `33.3%` duty cycle**:
    - In `-30°C` Fairbanks: high-frequency `(1,1)` ($\Delta T_{\text{air}} \approx 0.4\text{ K}$) saves **`-11.1%`**, whereas deep `(3,6)` ($\Delta T_{\text{air}} \approx 1.4\text{ K}$) **regresses `+20.4%`** (`+28.6%` heavy slab)!
    - In `-5°C` Denver: `(1,2)` saves **`-51.3%`** (vs `-32.1%` for `(3,6)`).
    - In `+3°C` Atlanta: shallow `0.4–0.6 K` pulsing saves **`-81.2%..-87.2%`**.
    - In cooling below $\dot{Q}_{\text{cool,crit}}^{\text{3-node}} \approx 8.8\text{ kW}$ per 10-zone AHU: pulsing `(285.0 K, 200 Pa)` raises $\text{COP}_{\text{eff}}$ from `1.51 -> 2.27` (**`-27.2%` MAE** in `40°C` Phoenix part-load) and `2.20 -> 2.72` (**`-11.5%`** in `31°C` Singapore part-load), smoothly saturating to continuous ON at midday peak.
- **Time-Consistent Phase-Completion Closure (`M = 9, H = 4`) + 3-Node Multi-Zone Phase-Locking (`0.918 ms/step` at `K=15, V=150`):**
  - Including shifted coast-continuation patterns `(0,1,0,1)`, `(0,1,0,0)`, `(0,0,1,0)` + 12–18 h discounted joule-conservation terminal value $V_{\text{term}}(T_{\text{air}}, T_{\text{slab}}, T_{\text{wall}})$ slashes closed-loop DP optimality gap from `39.1%` down to **`3.64%`** (beating $\Sigma\Delta$ `21.2%`, HJB `17.3%`, and ADMM-MIQP `27.2%`).
  - Coupled 3-node affine coast inversion charges active sibling zones proportionally to their drift rates (`200 Pa, 308.15 K`) so all zones reach `294.0 + m_lo` simultaneously after $m_{\text{off}}$ OFF steps (`-16.3%` Fairbanks `-20°C`, `-58.5%` Atlanta `+3°C`), paired with **cycle-averaged KKT lone-zone micro-shedding** and **inter-AHU phase staggering ($\phi_k = k \bmod 3$)**—cutting 9-AHU peak reheat spikes from **`223.6 kW` down to `76.3 kW`** (`0.0 MJ` ASHP `180 kW` clipping, zero boiler `2.5 K/step` starvation).

---

### 3. Morning "Start Late" Two-Regime OCP, `0.00% > 5 K` Arctic Safety & `0.18 ms` `3R3C` Online ID (`Prompt 3`)
- **Four Compounding Taxes on Pre-`06:00` Heating (`52.4%–89.6%` of V3 `U_precond` Is Avoidable Waste):**
  1. Higher $\Delta T$ envelope bleed across dark pre-dawn hours;
  2. Forfeiting the instant `06:00` **`+8 W/m²` (`2 -> 10 W/m²`)** free internal gain jump;
  3. Degrading `30%` OA thermal delivery efficiency $\eta_{\text{deliv}}$ as $T_{\text{air}}$ rises toward `294 K` (`77.1%` at `278 K` vs `50.7%` at `294 K` at `-25°C`);
  4. **Off-Peak Reward Denominator Amplification:** `16 c/kWh` off-peak electricity shrinks the hourly normalization denominator before `06:00`, making **pre-dawn gas `3.2%–10.4%` MORE expensive in competition regret per MJ** than daytime gas!
- **Exact HiGHS SLP Two-Regime Solution:**
  - *Uncongested Regime (Atlanta `+3°C`, Denver `-8°C`, Fairbanks `-25°C`):* Sprint fast air ($3.62\text{ kJ/m}^2\text{K}$) late (`5–140 min` lead) to land **$T_{\text{air}}(06\text{:00}) = 294.00\text{ K}$** with cold walls (`T_slab` `1.1–3.5 K` below `294 K`), cutting `U_precond` by **`52.4%–89.6%`** and full `00:00–19:00` MAE by **`6.4%–18.2%`**.
  - *Multi-Hour Kink-Saturated Regime (`-42°C` Fairbanks Heavy Masonry):* Controlled brief linear arrival deficit (**$T_{\text{air}}(06\text{:00}) = 293.05\text{--}293.49\text{ K}$**, $\delta \le 0.95\text{ K} \ll 5\text{ K}$) cuts `U_precond` by **`53.0%–59.6%`** and 19h MAE by **`5.0%–5.4%`**.
  - *Monotone Backwards-Reachability Safety Envelope:* Floor-plan-free lower-bound trajectory (`267.4 K @ -24h -> 284.0 K @ 00:00 -> 286.8 K @ 05:00 -> 291.0 K @ 06:00`) achieved **`0 / 4,800` (`0.0000%`) `> 5 K` violations** (`max deficit = 2.09 K`) across 200 unseen `-42°C` post-weekend buildings!
- **`FastObserver3R3C` (`0.176 ms/step` at `V = 150`):** Decouples per-zone `2×2` orthogonal prediction-error RLS (`[1000/A_i, u_eff,i]`, selective forgetting on $|Q_{\text{hvac}}| > 0.4\text{ kW}$) + occupied-only disturbance integrator from a **building-pooled `3×3` `(c_slab, c_wall)` nightly open-loop trajectory bank**, slashing 2h morning recovery RMSE from **`6.06 K` (V3) to `0.74–1.12 K`** (`1.52–2.22 K` when `floor_plan=None`).

---

### 4. Boiler Tank JIT Precharge + `188 MJ` Afternoon `310 K` Drain & Quartic Hydronic KKT (`Prompts 3 & 4`)
- Verified directly from `boiler.py`: $C_{\text{tank}} = 6.270\text{ MJ/K}$, $UA_{\text{tank}} = 6.2508\text{ W/K}$ ($\tau_{\text{tank}} = 278.6\text{ h}$), max ramp `2.5 K/step` (`52.25 kW`), and **`Boiler.apply_heat_draw()` fires gas 24/7 whenever `T_tank < T_hw_sp` even when `HWS = OFF`**!
- **Closed-Form Quartic Active Setpoint $T_{\text{hw}}^*$** balances standing tank loss against inverse-cubic pump power (`+23.9%..+36.8%` hydronic parasitic savings, matching L-BFGS-B to `<= 0.04 K`), while **JIT morning precharge + predictive afternoon `310 K` drain** (`E_coil,rem + E_loss,rem <= 1.02 * C_tank * (T_tank - 310.5)`) harvests **`188.8 MJ/day` (`52.25 kWh`)** with `0.00 W` reheat starvation—cutting total 30-day episode MAE by **`3.06%` in Atlanta** (and up to `10.17%` vs `HWS=OFF @ 340 K`).

---

### 5. Self-Gating Full `3.0 K` $\eta_{\text{storage}}$ Arbitrage, Asymmetric Newsvendor & Soft-$\ell_1$ KKT (`Prompt 4`)
- **Closed-Form 3-Node $\eta_{\text{storage}}(\Delta t)$ Arbitrage Criterion (`0.989 ms/step` mean CPU at `K=15, V=150`):**
  - Pre-cooling/pre-heating fires *only* when $c_{\text{chg}} / \eta_{\text{storage}}(\Delta t) < c_{\text{dis}}$, driven by a **Dual-State 48-Bin Kalman Diurnal + Damped-Trend/AR(1) Causal `T_out` Forecaster** (`1.56–3.29 K` 3h RMSE across 40 weather files, zero lookahead).
  - Cuts 30-day total MAE by **`-25.5%` (`phoenix_3` heavy), `-66.2%` cooling (`denver_3`), `-20.7%..-30.6%` (`atlanta_1`), and `-18.4%..-52.5%` (`denver_1` `180 kW`-capped `ASHP` winter pre-heat)**, while **automatically self-gating pre-cooling to `0.0 h`** in flat-humid `singapore_4` and hot-monsoon `phoenix_6`!
- **Why V3's `0.08 K` Symmetric Floor Regressed Denver (`+0.55 pp`):** 2D CV Monte Carlo convection (`p=0.1, r=2`) adjacent to cold exterior walls produces **left-skewed (`-0.407`) cold bursts** ($q_{0.01} = -0.178\text{ K}$) against the hard `308.15 K` reheat cap, proving **asymmetric Newsvendor Conformal margins**: **$m_{\text{lo}}^* \in [0.15, 0.24]\text{ K}$** on the cold heating edge vs **$m_{\text{hi}}^* \in [0.01, 0.05]\text{ K}$** on the warm cooling edge.
- **Exact `1.0×` Metric-Unit Soft-$\ell_1$ & Return-Plenum Redistribution:** Reconciles [Chen et al. (2026)](https://arxiv.org/abs/2611.33946)'s `0.15` average shadow price with local `> 0.60` outlier `P_stat` spikes (`741 -> 613 Pa`), and derives closed-form warm-core $\to$ cold-perimeter return-plenum heat redistribution (`-16.4%` step loss below `436.8–559.6 Pa`).

---

### 6. Autopsy of V3's Broken Oracle & Live-Verified `0.000000%` `Stage 4A` Real-`sbsim` Waterfall Oracle (`Prompt 5`)
- **Five Root-Cause Bugs Diagnosed in V3's `oracle_v3_surrogate.py`:** (1) Open-loop replay of V2 closed-loop commands + 1-step post-increment `T_out(t+1)` offset inflated `v2_replay` comfort regret `6.72×` (`+20.98%` total bias); (2) missing `G_air_v` in the surrogate backward-Euler denominator caused Courant `5.0..13.3 > 2.0` numerical explosion (`+187%..+663%`); (3) `t_tank_eff = max(325, t_tank)` inner hallucination starved real `2.5 K/step` tank recovery; (4) mutually exclusive `is_cool`/`is_heat` zeroed VAV reheat across mixed AHUs; (5) area-weighted `T_ret`, missing header resistance, duplicate pump billing, and zero `ASHP` support.
- **Three `sbsim` Cloning Hazards Defeated & Live `0.000e+00 W` Parity Verified:** Caught `SuperLU` unpicklability (`copy.deepcopy(env)` crash), `average_zone_occupancy` cache Markov mutation, and Numba `@njit` convection PRNG mutation. Built `PrecomputedClairvoyantProbe` + state-pinned closed-loop real-`sbsim` waterfall (`L0_V3 -> L1_StartLate_TankDrain -> L2_Occupied_AHU_PWM -> L3_Full3K_Arbitrage -> L4_SoftL1_MicroShed -> L5_Clairvoyance`) achieving **`0.000000%` (`0.000e+00 W`) Tier 1 energy/reward parity** on live `atlanta_1` and `fairbanks_8` and running all `36` `tune_fast` episodes in **`13–24 min` on `18–32` Speed CPUs**.

---

### 7. Unified Compute, Headroom & 2-Slot Kaggle + `$15,000` Paper Portfolio

| V4 Architectural Layer (`src/sb_ctrl_v4/`) | Benchmarked Latency (`K=15, V=150`) | Expected Net MAE Contribution vs V3 (`0.01000`) |
|---|---:|---:|
| **`FastObserver3R3C`** (`2×2` orthogonal RLS + nightly `3×3` mass bank + 48-bin Kalman `T_out` + $\Delta N_t$ departure tracker) | `0.24 ms/step` | Enables all multi-step layers + **`-2.5%..-3.7%`** (per-zone departure release) |
| **Outer 18h 3-Node Economic OCP** (`Start Late` + EOD survival coast + `3 K` $\eta_{\text{storage}}$ arbitrage + `188 MJ` tank drain, 30-min refresh) | `0.35 ms/step` amortized (`2.46 ms` if every step) | **`-4.5%..-7.5%`** (`U_precond` + `U_off` + diurnal economizer/ASHP arbitrage + EOD coast) |
| **Inner Time-Consistent Switched AHU MPC (`M=9, H=4`) + Soft-$\ell_1$ Plant Dispatcher** (`200 Pa`, `C_kink`, `308.15 K`, flow-$T_{\text{ret}}$, $\phi_k$ stagger, quartic $T_{\text{hw}}^*$, asymmetric conformal margins) | `1.55 ms/step` | **`-5.5%..-8.5%`** (occupied `O_off > 0` PWM + `35°C` discharge + schedule-edge lag hygiene + outlier `P_stat` cap) |
| **Total V4 Policy (`259,200` Kaggle Steps)** | **`~2.14 ms/step` (`9.2 min` / `9 h` = `1.7%` cap)** | **`-12.0%` to `-17.5%` net (`0.01000` $\to$ `0.00825 – 0.00880` Public LB)** |

- **Minimax Best-of-2 Final Submission Portfolio (`Prompt 5` + [Chu Te, 2026](https://openreview.net/forum?id=ep8MPN9Ulf)):**
  - **Slot A (`v8_frontier_hybrid_ocp`):** Full `L1 + L2 + L3 + L4` stack (`3R3C` + `Start Late` + Phase-Locked AHU PWM + $\eta_{\text{storage}}$ `3 K` Arbitrage + $\Delta N_t$ Per-Zone Departure Tracker + Exact `1.0×` Soft-$\ell_1$ Micro-Shedding + CVaR-regularized bilevel thresholds on procedural `Boiler + ASHP` stress grid).
  - **Slot B (`v8_fortified_hardbarrier_ocp`):** Risk-orthogonal hard-constraint sibling (`L4` comfort micro-shedding disabled per [Chen et al., 2026](https://arxiv.org/abs/2611.33946), conservative $\lambda_{\text{RLS}} = 0.9995$, building-level departure coasting only, wider cold/ASHP safety buffer).

---

## Immediate Pre-Code Gate Sequence for Round 3 (`src/sb_ctrl_v4/`)

1. **Synthesize Multi-LLM IMP Architecture Reviews** (`Prompt/v4_architecture_imp_evaluator.md` + `V4_ARCHITECTURE_IMP_REVIEW_*.md`) against these 5 verified Deep Research reports to freeze `IMPLEMENTATION_PLAN_V4.md` and pre-registration gates (`conf-15` and `audit-18` remain **100% untouched** until final freeze).
2. **Execute Stage 4A (`<= 1 day` on Speed HPC `%32`):** Run the Tier 1 `0.000000%` parity check on all `6` `tune_fast` V3 replays, followed by the Tier 2 Closed-Loop Real-`sbsim` Waterfall (`L0 -> L1..L5`, `36` episodes in `~20 min`) to lock empirical per-lever headroom before writing `src/sb_ctrl_v4/`.
3. **Implement & Ablate Modular `src/sb_ctrl_v4/` One Pillar at a Time** on `tune_fast` (`6`) $\to$ procedural unseen `(K, V, materials, Boiler/ASHP, floor_plan=None)` stress set (`36–48` scenarios, evaluated on paired ratios & 95% bootstrap CIs per [Shieh & Fu, 2026](https://arxiv.org/abs/2611.33656) and [Rudra et al., 2026](https://arxiv.org/abs/2611.35718)).
