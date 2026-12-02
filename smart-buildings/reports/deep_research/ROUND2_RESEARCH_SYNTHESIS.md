# Round 2 Deep Research Master Synthesis — Smart Buildings Competition (NeurIPS 2026)

**Date:** 2026-12-02  
**Goal:** Close the gap from First-Trial Rank 490 / 689 (`0.01032` Public LB; `0.008289` local `conf-15` `v4_tight`) toward Top 10% (`0.00919`) / 1st Place (`0.00837`) and prepare a competitive `$15,000` OpenReview Paper Track submission before **Jan 15, 2027**.

---

## Individual Deep Research Reports

1. **Prompt 1 — Literature & Benchmark Scan:** [`prompt_1_literature_benchmark_scan.md`](prompt_1_literature_benchmark_scan.md)
2. **Prompt 2 — Switched Duty-Cycling & Hydronic Co-Optimization:** [`prompt_2_switched_duty_cycling.md`](prompt_2_switched_duty_cycling.md)
3. **Prompt 3 — Multi-Step Economic MPC, TOU/Carbon Arbitrage & Occupancy:** [`prompt_3_economic_mpc_occupancy.md`](prompt_3_economic_mpc_occupancy.md)
4. **Prompt 4 — Zero-Shot Topology-Invariant Learned & Hybrid Residual Control:** [`prompt_4_zeroshot_hybrid_ml.md`](prompt_4_zeroshot_hybrid_ml.md)
5. **Prompt 5 — Extreme-Cold Tail Guardrails & NeurIPS 2026 Paper Track:** [`prompt_5_cold_guardrails_paper_track.md`](prompt_5_cold_guardrails_paper_track.md)

---

## Five Highest-Impact Cross-Cutting Discoveries

### 1. Exact Simulator Quirks & Root-Cause Bugs Uncovered
- **`Boiler.apply_heat_draw()` Ignores `run_command == OFF`:** Setting `hws_supervisor_run_command = 0` stops the pump ($\Delta P \to 0$) and coil draw ($Q_{\text{coil}} \to 0$), **but the boiler burner still fires to hold $T_{\text{hw,sp}}$ against standing ambient loss ($UA_{\text{tank}} = 6.2508\text{ W/K}$)** unless $T_{\text{hw,sp}}$ is simultaneously lowered to `310.0 K` (`prompt_2_switched_duty_cycling.md`). Moreover, the $1.5\text{ m}^3$ tank has $\tau_{\text{tank}} = 278.6\text{ h}$, losing only $1.8\text{--}4.1\text{ K}$ over 12 h and recovering in 1–2 steps at $0.5\text{ K/min}$—making full overnight HWS shutdown + `T_hw_sp = 310 K` strictly optimal.
- **Reward Denominators Scale Hourly with $p_e(t), c_e(t)$:** In `SetpointEnergyCarbonRegretFunction`, `c_t` and `e_t` divide by `80000*K*p_e(t) + 205000*K*p_g(m)` and `80000*K*c_e(t) + 205000*K*c_g`. Consequently, the raw `+25%` weekday TOU spread (`16 -> 20 c/kWh`) + `+19.3%` grid carbon spread shrinks to only a **`+7.94%` normalized electricity spread** (`02:00` vs `15:00`) and `-6.07%` normalized gas shift (`prompt_3_economic_mpc_occupancy.md`). Real thermal-mass arbitrage comes primarily from **morning economizer / low-$T_{\text{out}}$ COP leverage** in high-diurnal-swing climates (`Phoenix`, `Denver`, `Atlanta`), not tariff spread alone.
- **Occupancy Normalization Cancels `total_occupancy`:** Because `normalized_productivity_regret` divides by `total_occupancy`, **1 single occupied person carries 100% of the `0.6` comfort weight** ($P(\text{occ} > 0) = 88.9\%$ at `06:00` and $98.8\%$ at `06:05` for $N_{\text{tot}} = 78$). Thus normal weekdays cannot skip `06:00` readiness; massive savings instead come from **Bayesian `is_holiday` inference** (96.9% confidence by `06:15` vs `07:45` fixed timeout, since `comfort_mode_now` ignores US holidays) and **absorbing-state early-departure shutdown** (`hour >= 13`, peak occ > 0, `num_occupants == 0` $\implies P(\text{occ}_s > 0) \equiv 0$).
- **ASHP False Latching (`observer.py:416-425`):** `abs(t_hw_cmd - t_hw_obs_at_cmd) > 2.0` falsely latches `is_ashp = True` on ordinary gas boilers because their ramp ceiling is `0.5 K/min = 2.5 K/step`. Fix: require upward jumps `> 4.0 K` landing within `0.25 K` across `>= 2` heating steps (`prompt_4_zeroshot_hybrid_ml.md`, `prompt_5_cold_guardrails_paper_track.md`).
- **Root Cause of `v5_econp`'s `30.9% >5K` Failure in `-42°C` Cold (`fairbanks_1`):** Combining `gas_weight_scale=0.90`, `vent_debt_weight=0.50`, and `night_drop_extreme_k=12.5` with a hardcoded `max_cold_lead_h=3.0` (`supervisory.py:1154-1262`) starved `building_train_1` ($\tau = 5.38\text{ h}$) of warm-up horizon (`prompt_5_cold_guardrails_paper_track.md`).

### 2. Analytical Law for Switched AHU Duty-Cycling (Biggest Energy+Carbon Lever)
Because every running AHU imposes $P_{\text{stat}} \ge 200\text{ Pa}$, $d_v \ge 0.10$, and $1 - r \ge 0.30$ ($\ge 30\%$ outdoor air):
- **Open Dampers First:** Raising $d_v: 0.10 \to 1.0$ at $P_{\text{stat}} = 200\text{ Pa}$ scales airflow $10\times$ at **constant specific fan energy** ($288.9\text{ J/m}^3$ at $r=0.70$), cutting PWM duty cycle $10\times$; raising $P_{\text{stat}} > 200\text{ Pa}$ increases specific fan energy linearly.
- **Exact PWM vs. Continuous Min-Turndown Crossover (`prompt_2_switched_duty_cycling.md`):**
  - Cooling: $\bar{Q}_{\text{cool}} < \rho_a c_p Q_{\min}(T_z - 285.0)$ ($\approx 9.05\text{ kW}$ for 10 VAVs at $296.85\text{ K}$).
  - Heating: $\bar{Q}_{\text{heat}} < \rho_a c_p Q_{\min}(308.15 - T_z)$ ($\approx 10.69\text{ kW}$ for 10 VAVs at $294.15\text{ K}$).
  - Below this crossover, pulsing AHU ON at $(d=1.0, P_{\text{stat}}=200\text{ Pa}, T_{\text{dis}}=308.15\text{ K} \text{ or } T_{\text{sa}}=285\text{ K})$ against AHU OFF (`discrete=0`) cuts cost by **38–70%** at $2\text{--}5\text{ kW}$ part-load and **100%** inside `[294, 297] K`.
- **Sub-Arctic `-42°C` Efficiency Limit (`prompt_5_cold_guardrails_paper_track.md`):** At $-42^\circ\text{C}$, peak net heating efficiency is $\eta_{\text{AHU}} = \frac{308.15 - 294}{(308.15 - 294) + 0.30(294 - 231.15)} = 42.87\%$. Always pin $T_{\text{dis}} \to 308.15\text{ K}$ when heating, never trickle at $d=0.10$, and bound night setback depth dynamically by recoverable `(T_air, T_mass)` capacity surplus over an unconstrained (up to `6–8 h`) warm-up horizon.

### 3. Sub-2 ms Pure-NumPy Multi-Step Architecture (Slot A)
- **System ID (`0.061 ms/step` at $V=85$):** Dual 2-State Kalman Filter + 30-min (`W=6`) Integral Instrumental-Variable RLS + 5-Hypothesis $\tau_{\text{mass}}$ Bank removes the ~24–28% attenuation bias caused by 1-step lag and stochastic convection (`prompt_3_economic_mpc_occupancy.md`).
- **12-Block Move-Blocked ADMM MPC (`0.13–0.89 ms/step` across $K=1..15, V=10..150$):** Condense 12 h (`144` steps) into `M=12` blocks (`[1,1,1,2,3,4,6,12,18,24,36,36]`), solve batched `(V, 12, 12)` Cholesky zone QPs coordinated per AHU via 6-iter ADMM + piecewise-linear terminal thermal-mass shadow price $\lambda_{m,v}$ + Step-0 $\Sigma\Delta$/PWM ON/OFF rounding (`prompt_3_economic_mpc_occupancy.md`).
- **Deadband-Hugging Margin:** Optimal safety margin $m^* = \sigma \Phi^{-1}(1 - \lambda_{\text{th}} UA_{\text{bldg}} / 0.12) \approx (1.7\text{--}2.3)\,\sigma$, letting delay-compensated zones coast safely to $294.12\text{ K}$ / $296.88\text{ K}$ (`prompt_2_switched_duty_cycling.md`).

### 4. Truly Orthogonal Second-Slot Architecture (Slot B)
- **Why Pure End-to-End RL Loses:** Literature across `sbsim` (`arXiv:2606.01665`: replay-buffer bias locks SAC `4.7%` above energy floor; $\gamma_{\text{eff}} = 0.891$ truncates horizon to `46 min`), CityLearn 2022–2023 (`CHESCA`, `Team Together`), and BOPTEST confirms pure RL violates tails on unseen buildings (`prompt_1_literature_benchmark_scan.md`, `prompt_4_zeroshot_hybrid_ml.md`).
- **Recommended Orthogonal Slot B:** **Offline DAgger Distillation (from a slow 6–12 h multi-step trajectory oracle across synthetic `(K,V)`/Boiler/ASHP/extreme-weather buildings) into a Pure-NumPy Hierarchical DeepSets Macro-Residual MLP (`< 0.25 ms/step`, `np.bincount` Zone->AHU->HWS pooling) + Exact Physics Inversion & Comfort-Tail CBF Shield (`<= 1.8 ms/step` total)** (`prompt_4_zeroshot_hybrid_ml.md`, `prompt_5_cold_guardrails_paper_track.md`). Zero dependence on online `tau`/`UA` convergence or rigid ASHP threshold detectors.

### 5. NeurIPS 2026 Paper Track ($15,000, OpenReview due Jan 15, 2027)
Build the OpenReview paper around five artifacts (`prompt_5_cold_guardrails_paper_track.md`):
1. **True Multi-Step + Discrete-Cycling Oracle Lower Bounds** (replacing `reports/oracle_bound.json`'s 1-step `v5_oracle`).
2. **Cross-`(K, V)` / Material / Plant / Climate Ablations** (`tune-15`, `conf-15`, `audit-18`, `minneapolis`, synthetic ASHP/schedule stress tests).
3. **L2RPN-Style Quantitative Failure-Mode Taxonomy** (`F1` `-42°C` OA/discharge saturation, `F2` simultaneous cool+reheat, `F3` `ahs_ahu_k_*` & `c in {0, 125}` zero-offset trap, `F4` ASHP `2.5 K/step` false latching).
4. **`O(V + K)` Scaling & Gateway Parity Proof** (`< 2 ms/step` independent of 293k PDE cells, `abs_diff < 1e-10`).
5. **Reproducibility Package** with deterministic seeds and procedural stress generators.

---

## Immediate Execution Order for `v6_*`
1. **Run `v4_tight` diagnostic breakdown** (`fan` vs `chiller` vs `pump` vs `gas` across `occupied` vs `unoccupied`) + compute a **true multi-step discrete-ON/OFF oracle bound**.
2. **Fix known audit/physics bugs first:** ASHP `> 4.0 K` jump detector, `HWS OFF` + `T_hw_sp -> 310 K` simultaneous drop, unbounded cold-start recovery horizon (`<= 8 h`) + capacity-bounded setback.
3. **Build Slot A (`v6_switched_mpc`):** `2R2C` Dual-KF + Integral IV-RLS observer + Bayesian `is_holiday`/absorbing departure + 12-block ADMM + $\Sigma\Delta$ AHU/HWS PWM + $(T_{\text{hw}}, \Delta P)$ KKT co-optimizer.
4. **Build Slot B (`v6_deepsets_dagger`):** Generate multi-step oracle trajectories on HPC `sbatch` across diverse procedural buildings (Boiler + ASHP + extreme weather) and distill into pure-NumPy Hierarchical DeepSets + CBF shield.
