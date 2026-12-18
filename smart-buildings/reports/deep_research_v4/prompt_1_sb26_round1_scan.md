# Exhaustive Forensic Scan of NeurIPS 2026 Smart Buildings (SB26) Round 1 Papers & Sub-0.0090 Leaderboard Mechanisms

**Prepared for:** NeurIPS 2026 Smart Buildings Competition (`neurips-2026-smart-buildings`, Round 3 / V4 Clean-Sheet Architecture)  
**Date:** 2026-12-17  
**Baseline Anchor:** V3 Slot A (`v7_graph_switched_mpc`, Kaggle Ref `59971136`) = **`0.01000`** (`Rank #757 / 1,156`), vs Top 10% **`0.00897`** (`-10.3%`), Top 5% **`0.00877`** (`-12.3%`), Top 1% **`0.00854`** (`-14.6%`), and `#1` = **`0.00814`** (`-18.6%`).  
**Sources Audited:** 14 OpenReview papers from `NeurIPS.cc/2026/Workshop/SB26_Challenge` (published Nov 30, 2026; presented Dec 13, 2026 in Paris), 5 Nov–Dec 2026 SB26/NeurIPS 2026 arXiv full-text preprints (`arXiv:2611.33656`, `arXiv:2611.35718`, `arXiv:2611.33946`, `arXiv:2612.22209`, `arXiv:2610.18511`), foundational `sbsim` benchmarks (`arXiv:2606.01665`, `arXiv:2410.03756`, `arXiv:2310.08569`), and direct cross-verification against local Round Two `sbsim` source (`data/raw/smart_buildings/`) and `switched_mpc_v7.py`.

---

## 1. Executive Synthesis: Five Paradigm-Shifting Findings from SB26 Round 1

A line-by-line forensic synthesis of the entire NeurIPS 2026 Smart Buildings Challenge (SB26) Round 1 corpus reveals **why V3 plateaued at `0.01000`**, **how published Round 1 controllers reached `0.00944–0.00968`**, and **where the remaining `-15%` to `-18.6%` (`0.0096 -> 0.00814`) lives**:

1. **The Round 1 $\to$ Round 2 Simulator Regime Shift Eliminated Billing Exploits and Changed Return-Air Coupling:**
   - During Round One (Oct – Nov 13, 2026), the stock starter-kit simulator contained two physical accounting bugs publicly patched for Round Two (`github.com/smart-buildings-2026/starter-kit` PR #2 / Kaggle Forum `749531` & `751998`, and PR #3 / Forum `753804`; documented in [Shieh & Fu, 2026](https://arxiv.org/abs/2611.33656) and [Rudra et al., 2026](https://arxiv.org/abs/2611.35718)):
     1. *Boiler Setpoint Billing Gap (`PR #2`):* Stock Round One billed gas against `T_hw_sp` while reheat coils drew from actual `T_tank`. Cycling `T_hw_sp` down to `310 K` while drawing unbilled tank heat artificially cut scores by `-20.8%` to `-22.1%` (explaining transient Round One leaderboard outliers down to `0.00470`). Our local `data/raw/smart_buildings` already runs the **corrected Round Two energy-balanced tank (`Boiler.apply_heat_draw`)**, which moved the official `pid_water` public LB baseline from `0.06404` (Round One) to **`0.07414` (Round Two)** (`+15.8%`).
     2. *Airflow-Weighted Return Air (`PR #3`):* Stock Round One weighted AHU return air $T_{\text{ret}}$ by zone floor area; Round Two weights $T_{\text{ret}}$ by **actual VAV airflow** $T_{\text{ret}} = \sum_v T_v Q_v / \sum_v Q_v$. Our V3 controller (`observer_v3.py` / `switched_mpc_v7.py`) still assumes area-weighted $T_{\text{ret}}$, introducing both mixed-air temperature bias and neighbor cross-talk whenever individual zones modulate dampers or release early.
     3. *Host Ruling on 1-Step Observation & Occupant-Count Lag (`Forum 749945`):* Zone temperature sensors lag plant commands by 1 step (`5 min`), **and `num_occupants` reports the backward 1-step average**—meaning at `19:00` (when everyone has departed and `p_t == 0` identically), `num_occupants` still reads `> 0` for one step, and actions computed at `18:55` govern the already-empty `19:00` reward evaluation!

2. **Physics-Normalized Grey-Box + Closed-Form Device Inversion Crushed Both Pure RL and Pretrained Neural MPC by `35%–300%`:**
   - Every published sub-`0.0100` Round 1 controller is a **physics-structured grey-box + exact actuator-inversion controller** running in `1.5–9.0 ms/step` CPU:
     - **EDITH ("Float, Land, Learn", [Rajkumar et al., 2026](https://openreview.net/forum?id=tbB7JrCJaq)):** **`0.00947` Round 1 Public LB** (`0.0066` on `train-30`, `-88%` vs `pid_water`, `< 9 ms/step`).
     - **[Shieh & Fu (2026)](https://arxiv.org/abs/2611.33656) (`v1y`):** **`0.00961` Public LB** (`0.095×` PID on untouched `hold18`, `0.000%` loss under `boilerfix`, **`2.7 ms/step`** single-file NumPy).
     - **[Rudra et al. (2026)](https://arxiv.org/abs/2611.35718) (upgraded `Wu / MorS1337` inversion + per-zone departure tracker + CMA-ES):** **`0.00944` Round 1 LB / `0.00968` Round 2 Public LB** (`1.55×` `bang_bang` runtime).
     - **[Tai-You Chen et al. (2026)](https://arxiv.org/abs/2611.33946) (`MPC-H / MPC-S`):** **`0.00850` on `train-30`** (`98.1%` energy+carbon, `1.9%` comfort), `0.01184` Public LB (without adaptive start/holiday/departure enhancements).
   - By contrast, the strongest learned/neural policies in Round 1 lagged substantially on unseen buildings:
     - **FlowHVAC ([Yi et al., 2026](https://openreview.net/forum?id=QiEU6GPXaC)):** Graph-attention + recurrent flow-matching hybrid policy fine-tuned via ReinFlow achieved `-75.6%` vs `pid_water` (`~0.0134–0.0156` equivalent)—the best pure neural policy in Round 1, yet **`38%–65%` higher loss** than physics-inversion controllers.
     - **GM-MPC ([Koch et al., 2026](https://arxiv.org/abs/2612.22209)):** Pretrained 3-layer `256`-unit Generalized Model MLP (`33` source buildings $\times$ 1 yr BuilDyn excitation) + Adam gradient MPC scored `0.0316` blind test (`L0` pure neural MPC) and **`0.0161` blind test** even with full `L3` optimal-start & holiday rule guardrails (`61%` worse than our V3).
     - **PPO Variants ([Chen et al., 2026](https://arxiv.org/abs/2611.33946)):** After `1.2M–3.0M` environment steps, Lagrangian PPO scored **`0.0354` Public LB**, Dykstra-Projected PPO **`0.0499` LB**, and Fixed-Penalty PPO **`0.0585` LB**.

3. **Published `0.0094–0.0097` Controllers Expose Four Concrete Levers Missing from V3 (`0.01000`) Worth `-6%` to `-9%` Immediately:**
   - **Per-Zone Post-13:00 Empty-Room Departure Tracking (`-3.0%` to `-3.7%` paired Round 2 gain, `48/48` scenarios won; oracle ceiling `-5.8%`):** Contrary to naive SNR pessimism, [Rudra et al. (2026)](https://arxiv.org/abs/2611.35718) (and [Liu, 2026](https://openreview.net/profile?id=~Tsz_Chai_Alan_Liu1)) proved that Conditioning on observed **building-wide `num_occupants` step-downs ($\Delta N_t = -1$)** turns zone occupancy detection from an ill-posed steady-state SNR problem into a high-precision **matched-filter innovation attribution problem** (`[-1.08, +0.47, +0.24, +0.12]` in `70 W` occupant units), capturing **`82.5%` of individual departures with `0.1%` false releases** once airflow-weighted $T_{\text{ret}}$ cross-talk is compensated! V3 currently waits for `num_occupants == 0` building-wide, which fails until `19:00` whenever even 1 of 80 occupants stays late (`~88%` of weekdays!).
   - **`C_kink` Reheat-Saturation Damper Cap ([Shieh & Fu, 2026](https://arxiv.org/abs/2611.33656), Eq. 6–8; [Rudra et al., 2026](https://arxiv.org/abs/2611.35718), §B):** Below `-7°C` outside, mixed air $T_{\text{mix}} < 285\text{ K}$ overwhelms the finite hot-water coil capacity $\bar{C}^w(T_w - T_s)$ if a VAV damper opens past $C_i^{\text{kink}} = \bar{C}^w(T_w - T_s)^+ / \max(308.15 - T_s, 0.5)$—**opening the damper wider cools the discharge air below `308.15 K` and delivers LESS net heat to the room while burning MORE fan + freezing-OA gas!**
   - **Pre-Dawn Chiller-Off Economizer Slab Night-Flush (`3h 40m` window, `P_stat = 200 Pa`, `T_sa_sp = 305 K`, `r = 0` when `T_out <= T_ret - 3.3 K`) + `18:55` Lag-Compensated Evening Shutdown + Post-19:00 `num_occupants` Mask + Dynamic $N_{\max}$-Scaled Holiday Wait (`P_false <= 0.0002`):** Proven in `v1r -> v1y` ([Shieh & Fu, 2026](https://arxiv.org/abs/2611.33656)) to drop Public LB monotonically from `0.00996` to `0.00961` (`-3.5%`).
   - **Adaptive Conformal / Earned Deadband Margins ("Float & Land", `0.02–0.12 K` steady-state):** Both [Rajkumar et al. (2026)](https://openreview.net/forum?id=tbB7JrCJaq) (`EDITH`) and [Rudra et al. (2026)](https://arxiv.org/abs/2611.35718) replace static `0.15–0.28 K` inward buffers with per-zone adaptive conformal / earned margins paired with a fast `36–60 min` disturbance residual EMA $d_i$ (worth `-4.5%..-10.1%`).

4. **Why Even the Best Published Round 1 Papers Stopped at `~0.0094–0.0096` (Leaving the `0.0096 -> 0.00814` Frontier Open for V4!):**
   - A critical discovery from [Rudra et al. (2026)](https://arxiv.org/abs/2611.35718) (§6, p. 8) and [Shieh & Fu (2026)](https://arxiv.org/abs/2611.33656) (§4.3–4.4) is that **published `0.0096` controllers use `H = 1` or `H = 2` step (`5–10 min`) myopic planners that NEVER actively duty-cycle occupied AHUs**:
     - Rudra et al. explicitly measured that the `0.00968` 1-step inversion kept AHUs OFF in only **`1.1%` of occupied zone-steps** (`O_off ≈ 1%`), leaving almost the entire `19%–35%` `d = 0.10, 200 Pa, 30% OA` heating/cooling parasitic floor untouched!
     - Shieh & Fu hold `T_hw_sp = 350 K` 24/7 (except after 24h idle in `> 15°C` weather), forfeiting the afternoon `188–213 MJ` boiler tank thermal drain to `310 K` and continuous standing tank loss reduction.
     - Neither solves a **multi-timescale (`Air + Slab + Wall`) receding-horizon Economic OCP** for (a) **active phase-locked multi-zone AHU `(m_on, m_off)` PWM duty-cycling** (`O_off = 30%–65%` in part-load heating/shoulder regimes), (b) **exact multi-step Morning "Start Late" vs cold-wall pull-back**, (c) **full `3.0 K` `[294, 297] K` diurnal COP/economizer slab arbitrage**, and (d) **true `1.0×` metric-unit soft-$\ell_1$ KKT lone-zone micro-shedding**.

5. **Statistical Evaluation Hygiene Is Mathematically Settled ([Chu Te, 2026](https://openreview.net/forum?id=ep8MPN9Ulf)):**
   - Across 374 30-day runs, raw scenario scores for a single controller vary by **`35×`** (`68%` of log-variance comes from weather $\times$ building), and unpaired validation means can differ from Public LB by `2.3×` (`1.285×` in Rudra et al.). However, **paired ratios / paired bootstrap differences across fixed multi-building stress grids** reproduce Public LB pairwise rankings with **`100%` consistency** (`< 0.3%–0.96%` log-ratio error across consecutive submissions in Shieh & Fu Fig. 5b!), and differences `< 0.00003` lie inside 1 Public LB standard error.

---

## 2. Complete Census & Forensic Dissection of SB26 Round 1 Papers (18 Works)

### 2.1 Organizer Overview, Benchmark Architecture & Statistical Reliability

#### (1) *The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale*
- **Authors:** Judah Goldfeder, Ayush Rai, Philippe M. Wyder, Na Li, Victoria Dean, Donna Vakalis, Jiong Lin, Bing Dong, Michael Rossetti, Nathan Kutz, Sohei Arisaka, John Sipple, Hod Lipson, Yoshua Bengio ([arXiv:2610.18511](https://arxiv.org/abs/2610.18511), Oct 2026).
- **Exact Evaluation Contract Verified from Full Text (§1.4–2.1):**
  - Procedural generator varies floors (`2–4`), footprint width/length, perimeter geometry, room layout, occupancy count, **6 envelope material archetypes**, AHU count $K$, and VAV zones $V$ (**at most 10 zones per AHU** in the standard generator; 1 HWS per building).
  - Test set: **6 completely unseen buildings $\times$ 5 completely unseen climate stations = 30 deterministic 30-day (`8,640`-step) scenarios** (`259,200` total steps). Public LB evaluates a rotating subset (~1/3) of the 30 hidden scenarios; Private LB evaluates all 30 scenarios deterministically (top 7 teams re-verified at a fixed simulator commit for anti-cheating rule compliance).
  - **Runtime Cap (§2.1, p. 7):** Per-rollout wall-clock is bounded at **`10×` the `bang_bang` baseline runtime** inside an offline container with zero network access (`bang_bang` policy overhead is sub-millisecond; simulator step is `~45–75 ms`, giving a comfortable **`<= 5–10 ms/step`** policy CPU budget).
  - **Metric Exact Properties (§1.6, pp. 5–6):** $r_t = 0.6 p_t - 0.2 c_t - 0.2 e_t \le 0$; $\text{MAE}(\pi) = -\frac{1}{|\mathcal{S}|}\sum_{s \in \mathcal{S}} \bar{R}^{(s)}(\pi)$. Comfort regret $p_t$ weights zones by **each zone's own occupant count** (not floor area!), is `0` when unoccupied or inside `[294, 297] K`, linear $\delta / 5$ for $0 < \delta \le 5\text{ K}$, and unbounded quadratic $1 + ((\delta - 5)/5)^2$ for $\delta > 5\text{ K}$.

#### (2) *Round One of the NeurIPS 2026 Smart Buildings Challenge: What Participants Found*
- **Authors:** The Smart Buildings Challenge Team ([OpenReview SB26 Venue](https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge), Nov 30, 2026).
- **Key Synthesis Findings:**
  - Synthesizes Round One submissions (Nov 13, 2026 deadline; Dec 13, 2026 Paris Workshop): confirms that **online adaptive grey-box / first-principles MPC and lag-compensated supervisory inversion controllers** dominated zero-shot generalization, while pure offline RL and uncalibrated neural foundation models suffered severe out-of-distribution transfer gaps across unseen room sizes, thermal inertias, and extreme climates.
  - Highlights four universal structural findings discovered independently by top teams: (i) multi-timescale separation between fast room air and slow structural walls/slabs (*"Walls Remember, Air Forgets"*), (ii) massive unoccupied pre-conditioning waste and demand-driven *"Starting Late"* optimal start, (iii) occupancy-driven empty-building/empty-room shutdown, and (iv) audit-driven discovery of the two Round One simulator accounting issues (`PR #2` boiler tank energy balance and `PR #3` airflow-weighted return air) subsequently patched for Round Two.

#### (3) *Scenario Variance and Ranking Reliability in the NeurIPS 2026 Smart Buildings Challenge*
- **Author:** Ian Herve U. Chu Te ([OpenReview `ep8MPN9Ulf`](https://openreview.net/forum?id=ep8MPN9Ulf), Nov 30, 2026).
- **Exact Quantitative Findings (374 Full 30-Day Runs):**
  - **35× Scenario Dynamic Range:** A single controller's MAE spans a factor of **`35×`** across scenarios (matching our local range from `0.0013` mild Denver/Atlanta to `0.0440` Arctic `fairbanks_1`).
  - **Variance Decomposition:** **`68%`** of the variance of $\log(\text{MAE})$ is explained by `weather_period × building` interaction; **`0%`** of across-scenario variance is explained by the difference between two competitive model-based controllers.
  - **Paired Ranking Stability & LB Standard Error:** Public LB differences **`< 0.00003`** fall within 1 standard error. However, in paired comparisons across 30 scenarios, the superior model-based controller beat the inferior one on **`21 / 30` scenarios**, **zero random 15-scenario halves reversed their aggregate ranking**, and local validation sets preserved `100%` of pairwise Public LB rankings despite raw mean scores differing by up to **`2.3×`** due to climate mix.
  - **V4 Actionable Takeaway:** Never judge V4 ablations by unpaired mean shifts or tiny `< 0.0001` tweaks; require **paired per-building / per-scenario ratio & bootstrap CI gates** across a balanced cold + hot-dry + hot-humid + large-room stress set.

---

### 2.2 Sub-0.0100 Physics-Normalized Grey-Box & Closed-Form Inversion Controllers

#### (4) *Float, Land, Learn: Transferable HVAC Control for Unseen Buildings (`EDITH`)*
- **Authors:** Kavin Aravindhan Rajkumar (Distyl AI), Sri Roopa Ramesh Babu (Red Hat), Siva Sathwik Kommi (Stony Brook Univ.) ([OpenReview `tbB7JrCJaq`](https://openreview.net/forum?id=tbB7JrCJaq), [PDF](https://openreview.net/pdf?id=tbB7JrCJaq), Nov 30, 2026).
- **Reported Scores & Runtime:** **`0.0066`** mean MAE on `train-30` (`88%` below `pid_water`), **`0.00947` on Public LB**; runtime **`< 9 ms/step`**.
- **Exact Architecture ("Float, Land, Learn"):**
  1. **Learn (Physics-Normalized Grey-Box ARX + Online RLS):** Extracts zone floor area $A_v$, exterior wall exposure, and neighbor adjacency from `floor_plan` / `zone_map` raster at `__init__` to initialize structural thermal priors, then continuously updates per-zone grey-box ARX parameters online via **Recursive Least Squares (RLS)**, cutting 1-hour-ahead temperature prediction RMSE by **`3×`** vs static priors.
  2. **Float (Zero-Tracking Deadband Drift):** Because energy cost scales roughly linearly with thermal power while comfort regret inside `[294, 297] K` is identically zero, EDITH eliminates midpoint tracking (`295.5 K`) and allows occupied zones to float freely across the deadband (and float unconstrained during nights, holidays, and confirmed post-departure empty states).
  3. **Land (Predictive Functional Boundary Landing + Economic Conformal Margins):** When a zone approaches `[294, 297] K`, a predictive functional controller computes the minimum thermal impulse needed to "land" the zone on $294.0 + m_v^{\text{lo}}$ or $297.0 - m_v^{\text{hi}}$. The safety margins $m_v$ are **per-zone adaptive conformal prediction quantiles** targeting the exact economic quantile $\alpha^\star$ that balances marginal comfort regret slope (`0.6 / 5 = 0.12 / K`) against marginal energy+carbon cost, self-stabilizing within Days 8–10 of each 30-day episode.
  4. **Exact Actuator Inversion:** Maps target zone thermal powers into `(P_stat, T_sa, r, d_v, v_rh)` by inverting the exact `sbsim` VAV airflow, damper floor (`0.10`), coil effectiveness, and `308.15 K` discharge cap equations.

#### (5) *Online Identification Can Replace a Floor-Plan Prior on Unseen Buildings*
- **Authors:** Elias T.-H. Shieh (UIUC) & Chun Fu (National Taiwan Univ.) ([arXiv:2611.33656v1](https://arxiv.org/abs/2611.33656), NeurIPS 2026 SB26 Competition Track, Nov 25, 2026).
- **Reported Scores & Runtime:**
  - Single-file pure NumPy + `scipy.ndimage` policy running at **`2.7 ms/step`** (`<= 28 s` per 30-day episode!).
  - Public LB progression (zero exploitation of boiler billing gap; verified identical on `boilerfix` simulator):
    - `G36` (basic ASHRAE Guideline 36 NumPy implementation): `0.01385` Public LB
    - `G36-t` (CMA-ES + LB-tuned Guideline 36 with adaptive start ramp, holiday detection, deep-cold `-3°C` unoccupied coast): `0.01044` Public LB
    - `v0c` (initial model-based): `0.01095` LB $\to$ `v1n` (hand-set constants): `0.01026` LB $\to$ `v1r` (CMA-ES constants): **`0.00996` LB** $\to$ `v1s`: `0.00991` $\to$ `v1t`: `0.00984` $\to$ `v1u`: `0.00978` $\to$ `v1x`: `0.00964` $\to$ **`v1y`: `0.00961` Public LB** (`0.095×` PID on untouched `hold18`: `0.004004` vs `0.042057`).
  - Residual loss breakdown (`Appendix B.10`, p. 15): **comfort regret is only `1.5%` (`val18p`) to `2.2%` (`hard18x`) of total score; `97.8%–98.5%` is energy + carbon (split ~50/50), dominated by cold-climate heating fuel!**
- **Forensic Dissection of Exact Equations & Mechanisms:**
  - **6-Parameter Projected RLS + Dual-Timescale Slab/Disturbance Filters (§4.1–4.2, Appendix A–B):**
    $$x_{k+1,i} - x_{k,i} = \theta_i^\top \phi_{k,i}, \quad \phi_{k,i} = \big[T_k^o - x_{k,i},\; Q_{k,i},\; m_{k,i} - x_{k,i},\; \bar{x}_k - x_{k,i},\; c_k,\; 1\big]^\top$$
    where $m_{k+1,i} = m_{k,i} + (x_{k+1,i} - m_{k,i}) / 24$ is a **2-hour (`24-step`) exponential slab proxy**, $\bar{x}_k$ is the building-mean zone temperature, $c_k \in \{0, 1\}$ is the weekday schedule flag (capturing the `2 -> 10 W/m²` internal gain step!), and $Q_{k,i} = C_{k,i}(T_{k,i}^d - x_{k,i})/1000$ is commanded VAV thermal power (kW).
    - **Floor-plan cell-count initialization (`Eq. 4`):** Labels 4-connected room components ($n_i$ interior cells, $e_i$ exterior-contact cells within 2 steps of exterior; matches `sbsim` `room_N` cell-for-cell across 2,076 rooms!). Sets $\theta_{2,i}^0 = \text{clip}(s(T_0^o)\cdot 1000/n_i, 0.01, 0.5)$ with climate scale $s(T_0^o) = 1 - 0.65\,\text{clip}((T_0^o - 278)/15, 0, 1)$ (`1.0` in cold $\le 5^\circ\text{C}$, `0.35` in warm $\ge 20^\circ\text{C}$—fixing a massive warm-weather cooling gain over-estimation!) and $\theta_{1,i}^0 = \text{clip}(1.1 e_i / n_i, 0, 0.05)$. Falls back cleanly to global median $\theta^g = (0.018, 0.115, 0.31, 0.05, 0.3, 0.08)$ if `zone_map` is missing!
    - **Slow Week-Long RLS ($\lambda = 0.9995$, ~2,000-step memory) + Box Projection + Fast 36-Min Residual EMA ($d_i$, $\tau_d = 7.28\text{ steps}$):** Crucially, when CMA-ES reduced $\lambda$ to `0.99906` (~1,060 steps), an extreme-cold Duluth January scenario **blew up by `+49%` (`1.49×`)**! Keeping RLS slow ($\lambda = 0.9995$, clipping innovations $|\Delta y - \phi^\top \theta| \le 0.5\text{ K}$, projecting $\theta_{1..4}$ onto physical boxes, rescaling $P$ when $\text{tr}(P) > 1$) while letting the separate 36-minute EMA $d_i$ absorb intra-day solar/occupancy/convection drift prevented closed-loop parameter drift and saved `4.5%–5.6%`.
    - **Prior vs Online ID Redundancy Discovery (§6, Fig. 4 & 6):** Removing *only* the floor-plan prior costs `1.7%–2.8%` (64–70% of that loss occurs in Week 1); freezing *only* RLS costs `4.4%` (`val18p`) to `8.1%` (`hard18x` cold stress); removing **both** costs **`+20.2%` to `+42.1%`**! Thus floor-plan priors carry Days 1–7 & post-weekend cold starts, while online RLS carries Weeks 2–4 (and rescues missing floor plans!).
  - **`1-Step` Lag Advance + `H = 2` Admissible Heat Interval + `C_kink` Plant Mapping (§4.3–4.4, Appendix A.1):**
    - Advances $y_k$ one step forward using command $u_{k-1}$ + $d_i$ to get $\hat{x}_k$, then computes 2-step admissible heat $[q_i^{\text{lo}}, q_i^{\text{hi}}]$ for band $[T_{\text{lo}} + m_{\text{lo}}, T_{\text{hi}} - m_{\text{hi}}]$ (`m_hi` narrowed to `0.12 K` after `09:00` in `v1u`, `m_lo` adaptive hourly learned floor in `v1w`).
    - **`C_kink` Reheat Cap (`Eq. 6–8`):** Caps heating zone air capacity rate at $C_i^{\text{kink}} = \bar{C}^w(T^w - T^s)^+ / \max(308.15 - T^s, 0.5)$ so high airflow never dilutes discharge air below `308.15 K`, sets $P_{\text{stat}} = \text{clip}(2000 \max_{i \in \mathcal{Z}_a}(C_i^{\text{want}}/C_i^{\text{full}})^2, 200, 2000)\text{ Pa}$, and scans $T^{\text{sp}} \in [285, 305]\text{ K}$ in `1 K` steps (`v1w`) minimizing $2 P_{\text{fan}} + 2 P_{\text{chiller}} + Q_{\text{reheat}}$ (reflecting the exact `1.81–2.35` electricity-to-gas score weight ratio per Watt!).
  - **Schedule-Edge & Extreme-Cold Refinements (`v1s -> v1y`, Appendix B.3, B.7, B.16):**
    - *Optimal Start (`B.16`):* Unlatched 15-min rollout up to `n = min(S_k, 192)` steps (`16 h`!) heating at $\kappa = 0.752$ of modelled capacity *only* when delaying $\ell = 2$ steps at $0.752 \bar{Q}_i^h$ would miss $L$ (`v1t` adds an `L - 8.5 K` pre-dawn 3h floor when $T_{\text{out}} < -20^\circ\text{C}$).
    - *Free Economizer Night-Flush (`A` & `B.3`):* Last `44 steps` (`3h 40m`) before `06:00` on cooling days: if planner left AHU OFF and $T_{\text{out}} \le T_{\text{ret}} - 3.3\text{ K}$ and $\max T_z \ge T_{\text{lo}} + 1.08\text{ K}$ and $\min T_z \ge T_{\text{lo}} + 0.60\text{ K}$, runs AHU at `200 Pa`, `T_sa_sp = 305 K` (chiller OFF), $r = 0$ (or tempered to `289 K` if $T_{\text{out}} < 289\text{ K}$), $d_i = 1.0$ on zones $> T_{\text{lo}} + 0.98\text{ K}$.
    - *Evening Lag Trim (`B.3` & `v1x`):* Switches AHUs & pump OFF at **`18:55` and `19:00`** and ignores lagged `num_occupants` for 30 min after `19:00` (`0.00978 -> 0.00964` LB!).
    - *Adaptive Holiday Wait (`v1y`):* Shrinks `0.979 h` holiday wait once observed $N_{\max} \ge 12$ so $(35/36)^{N_{\max} k_{\text{wait}}} \le 0.0002$ (`0.00964 -> 0.00961` LB).

#### (6) *Diagnosing the Transfer Gap of a Physics Prior Planner for HVAC Control* (plus `Daniel Wu` / `MorS1337` Inversion & Per-Zone Departure Tracker)
- **Authors:** Hironmoy Roy Rudra, Md. Moshiur Rahman, Anik Fouzder, Abu Nafis Mohammod Noor Rohan, Nafis Fuyad (BRAC Univ.) ([arXiv:2611.35718v1](https://arxiv.org/abs/2611.35718), Nov 26, 2026).
- **Two Controllers Audited Across 48 Stress Scenarios & Round 1 / Round 2 Public LBs:**
  1. **10-Parameter Frozen Population Prior + 90-Min Move-Blocked Enumeration Planner (`0.01823 -> 0.01602` R1 LB):**
     - **Why it failed (`Transfer Gap Diagnosis`):**
       - *Fixed VAV Box Size vs Large Rooms (§5.2):* In the `sbsim` generator, every VAV box has roughly the same `max_air_flow_rate` while room capacitance grows with floor area $A_v$; a population-median prior (without $1/A_v$ geometry scaling!) overstates heating gain by `+3.45 K/h` and cooling by `-2.47 K/h` in large rooms (e.g., a `1,196 m²` Fairbanks room held `1.5 K` below `[294, 297] K` all day at `d = 0.52`).
       - *10-Parameter Online Kalman Filter Degraded Closed-Loop Score by `+22.5%` (§4.1 & §C):* Under closed-loop feedback ([Forssell & Ljung, 1999](https://doi.org/10.1016/S0005-1098(99)00022-9)), 10 collinear parameters (airflow, lagged airflow, valve, lagged valve, mass, envelope, diurnal harmonics) are unidentifiable; by contrast, **1 scalar disturbance offset per zone (`1-hour` residual EMA) was well-conditioned and cut score by `-10.1%`**!
       - *Predictive Comfort Filter Collapsed `+175.1%` (§4.4 & §D):* Overriding MPC with full reheat/cooling on a 1-hour rollout crossing caused violent violent overshoot across the 1-step reheat lag.
       - *Learned Terminal Value Function Failed Preregistered Gate (`+6.3%` mean, `+11.7%` Fairbanks, §C):* Underheated Fairbanks nights (`18.8°C` vs `20.5°C`) because model optimism understated morning recovery cost.
  2. **Upgraded Implicit 1-Step Zone Inversion + Per-Zone Departure Tracker (`0.01032 -> 0.00944` R1 LB; `0.00986 -> 0.00968` Round 2 Public LB, Extended Appendix §E–H):**
     - Built upon open-source SB26 entrants Daniel Wu (`danielwuu/cpu-a-alpha075-control-20261022`) and `MorS1337/sb26-stop-heating` (`0.0102` R1 LB):
     - **Exhaust Fan `2 - r` Correction (`-0.3%`, `42/48` scenarios won, Table 8):** Accounting for both intake (`1`) and exhaust (`1 - r`) fan power prevents under-costing economizer airflow by `2×`.
     - **Per-Zone Departure Tracker (`-3.7%` on Corrected Round 2 Simulator, `48/48` scenarios won, Table 14!):**
       - When total `num_occupants` drops by 1 after `13:00`, the vacated zone exhibits a sharp 1-step thermal innovation signature of **`[-1.08, +0.47, +0.24, +0.12, +0.08]` in `70 W` occupant units** (vs baseline innovation std `0.17` when flat!).
       - Accounting for **airflow-weighted return air $T_{\text{ret}}$** (eliminating `42/43` neighbor-release false positives!) + power-step guards detects **`82.5%` of individual departures** 3 steps after they occur with **`0.1%` wrong calls**, releasing **`65%` of empty zone-steps** (`82%–90%` in cooling, `40%–48%` in heating) to a wide standby band! (True per-zone departure oracle ceiling = **`-5.8%`** on shipped, **`-2.8%`** additional on top of the Round 2 searched controller).
     - **Late Start + Earned Margin (`-0.5%` additional on Round 2 simulator, `35/48` won, Table 17):** Delaying morning preheat when an AHU group is within `4 K` of `294 K` (`-6.0%` alone in Denver!) and earning up to `0.02 K` tighter deadband margin (`0.04 -> 0.02 K`) while zones stay in-band.
     - **Crucial Physical Ceiling Insight (§B, p. 11 & §6, p. 8):**
       - In `-28.5°C` Fairbanks, `21%–36%` of zones are physically plant-capacity-limited below `20.8°C` even at max coil heat; opening dampers to `1.0` *cools* the room (`d ≈ 0.4` maximizes delivered heat due to the `308.15 K` / coil-capacity kink!).
       - Pure TOU electricity price shifting alone (without COP/economizer leverage) is worth `< 0.1%` (`0.15 kWh` stored per `109 m²` zone vs `100 kWh/day` Phoenix load), confirming our Round 2 finding that **morning low-$T_{\text{out}}$ free economizer & Effective-COP spread—NOT raw TOU tariff spread—is the real diurnal cooling lever**!
       - Most importantly: **their `0.00968` inversion kept AHUs OFF in only `1.1%` of occupied zone-steps** (`O_off = 1.1%`)!

#### (7) *Should Service Requirements Be Scalarized or Constrained When Minimizing Costs? A Case Study on HVAC Control*
- **Authors:** Tai-You Chen, Mihael Mohorčič, Blaž Bertalanič, Carolina Fortuna (Jožef Stefan Institute) ([arXiv:2611.33946v1](https://arxiv.org/abs/2611.33946), NeurIPS 2026 SB26 Track, Nov 25, 2026).
- **Exact Formulation & Scores:**
  - Implicit 1-step bilinear heat balance $T' = \frac{T + d + \gamma(G T_s + H)}{1 + \gamma G}$ with online RLS for $(\gamma, d)$, enumerating $T_s$ (`0.5 K` grid), economizer mode, and AHU `OFF`, with exact piecewise-linear breakpoint solution for per-zone $(G_i, H_i)$ (`11` breakpoints).
  - Scores **`0.00850` on `T30` (`train-30`)** (`comfort = 0.00016 [1.9%]`, `energy+carbon = 0.00834 [98.1%]`), `0.01106` on `V48` (`48` unseen buildings), and `0.01184` Public LB.
- **Shadow-Price Theorem for V4 Soft-$\ell_1$ Co-Optimization (§4.3, Table 1, Fig. 2):**
  - Measures the average shadow price of the `[294, 297] K` comfort constraint in SB26 metric units at **$\lambda_{\text{shadow}} = \Delta \kappa / \Delta c \approx 0.15$**, whereas the metric's comfort weight is **`0.60` (`3.9×` higher)**.
  - Tuning a heuristic soft weight $w = 10^4$ (in $\text{W/K}$) on `T30` degraded unseen `V48` by **`+3.9%`** (`+11.6%` in Phoenix, `+4.9%` in Minneapolis, `+3.8%` in Fairbanks) because building/climate shadow prices vary across `(K, V)` and $T_{\text{out}}$.
  - **V4 Architectural Rule:** Never tune an empirical `W/K` penalty weight $w$ or down-scale energy weights (`0.72/0.65` in V3!). Express both energy/carbon $\Delta(0.2 c_t + 0.2 e_t)$ and comfort $\Delta(0.6 p_t)$ in **exact dimensionless competition reward units (`1.0×`)**: whenever a zone's local marginal energy cost $< 0.60$ (the `95%+` normal regime where shadow price $\approx 0.15$), the exact soft-$\ell_1$ objective automatically enforces the hard comfort band with zero tuning; whenever a discrete AHU wake or outlier `P_stat` spike pushes local marginal cost $> 0.60$, it relaxes *only* that exact step/zone optimally!

---

### 2.3 Twin-Driven Supervisory, Multi-Timescale Online-ID, First-Principles & Diagnostic Audits (OpenReview SB26)

#### (8) *Starting Late and Seeing Empty Rooms: A Twin-Driven Supervisory Layer for Building Control*
- **Author:** Rafael Zimmermann ([OpenReview SB26](https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge), Nov 30, 2026).
- **Core Mechanisms:** Sits a lightweight online-calibrated digital twin above local AHU/VAV loops to attack the two largest unoccupied/semi-occupied energy sinks: (1) **"Starting Late" Inertial Delay:** simulates forward warmup rollouts from live zone states and ambient temperature to compute the *latest feasible morning activation timestamp* rather than static early pre-conditioning ramps that bleed heat through the envelope for hours before arrival; and (2) **"Seeing Empty Rooms" Dynamic Zone Gating:** combines building occupancy signals and zone thermal residuals to gate off conditioning and widen setback bands on unoccupied rooms, coordinating central AHU SAT and static pressure solely around active occupied demand.

#### (9) *Walls Remember, Air Forgets: A Model Based HVAC Controller That Learns Each Building Online*
- **Author:** Prerna Tyagi ([OpenReview SB26](https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge), Nov 30, 2026).
- **Core Mechanisms:** Directly targets the **`45×` timescale separation** in `sbsim` between fast room air ($C_{\text{air}} = 3.62\text{ kJ/m}^2\text{K}$, forgets within `10–15 min` when AHU turns OFF) and slow structural mass ($C_{\text{slab}} + C_{\text{wall}} \approx 200\text{--}270\text{ kJ/m}^2\text{K}$, remembers overnight cooling/heating over `6–24 h`). Splits per-zone grey-box identification into **two decoupled learning rates**: fast adaptation for immediate convective airflow/reheat response on $T_{\text{air}}$, and slow filtered adaptation for hidden wall/envelope states $T_{\text{wall}}$, preventing single-node ARX models from confusing cold-wall pull-back after morning air sprint or AHU OFF coasting with external weather drift.

#### (10) *Where Should Morning Heat Go? Auditing Control in Coupled Building Systems*
- **Author:** Grzegorz Haranczyk ([OpenReview SB26](https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge), Nov 30, 2026).
- **Core Mechanisms:** Audits multi-zone inter-room conduction and shared-AHU coupling during morning warm-up. Demonstrates that uncoordinated per-zone morning preheat causes neighboring zones and shared AHU static-pressure/mixed-air loops to fight one another (over-ventilating already-warm interior zones at `d = 0.10` while perimeter zones demand high $P_{\text{stat}}$), and shows that **prioritizing thermal allocation across coupled structural mass and perimeter/core adjacency** cuts morning peak energy and prevents arrival overshoot/undershoot oscillations.

#### (11) *What the Reward Actually Rewards: A Line-Level Audit of the Smart Buildings Challenge Metric, Two Failed Levers, and a Validated MPC Path*
- **Author:** Masum Huq ([OpenReview `9gc4nPLlxq`](https://openreview.net/forum?id=9gc4nPLlxq), [PDF](https://openreview.net/pdf?id=9gc4nPLlxq), Nov 30, 2026).
- **Exact Quantitative Audit & Pre-Registered Negative Results:**
  - Decomposes `pid_water` (`~0.064` R1 loss; `0.0249` Atlanta to `0.2139` Fairbanks), showing `24%` of subarctic Fairbanks loss is pure unoccupied overnight heating for zero `p_t` credit.
  - **Falsifies two naive heuristic levers across 30 scenarios:** (1) reactive binary occupancy-gating (`v1/v2/v3`) and (2) simple `OAT < 284 K` pre-conditioning schedule back-off. Both failed pre-registered global improvement gates by an order of magnitude—winning in hot-dry Phoenix (`+65.0` mean reward delta) while regressing in cooling/rebound-sensitive climates where unmodeled slab/wall thermal accumulation caused disproportionately expensive morning/re-entry clawback spikes. Validates **horizon-aware MPC pre-conditioning timing** over binary threshold rules.

#### (12) *Physical Accounting, First-Order Optimality, and the Value of Information in the Smart Buildings HVAC Challenge*
- **Author:** Vladimir Pyltsov ([OpenReview Profile](https://openreview.net/profile?id=~Vladimir_Pyltsov1), SB26 Venue, Nov 30, 2026).
- **Core Mechanisms:** Formulates strict conservation-of-energy physical accounting across `sbsim`'s coupled air-side and water-side loops, derives **Karush-Kuhn-Tucker (KKT) first-order optimality conditions** for steady-state and transient actuator allocation, and establishes **Value of Information (VoI) oracle bounds** separating how much loss comes from missing plant physics/suboptimal actuation vs unknown future weather and stochastic occupancy realizations (confirming Rudra et al.'s finding that once plant physics and online thermal state are accurate, **perfect weather clairvoyance adds `< 0.2%–1%`**, whereas **per-zone occupancy departure VoI is `3%–6%`** and **exact plant/switching KKT optimality dominates!**).

#### (13) *Thermal Inference of Room Occupancy from HVAC Power and Building-Wide Counts*
- **Author:** Tsz Chai Alan Liu ([OpenReview Profile](https://openreview.net/profile?id=~Tsz_Chai_Alan_Liu1), SB26 Venue, Nov 30, 2026).
- **Core Mechanisms:** Dedicated paper solving per-zone occupancy disaggregation in `sbsim` using ONLY observable zone temperatures, commanded VAV cooling/reheat power, and building-wide `num_occupants`. Confirms that while raw standalone `70 W/occupant` steady-state temperature offset is masked by `10 W/m²` scheduled gain and envelope drift, **conditioning on discrete $\Delta N_t$ transitions in building-wide head-count coupled with zone heat-balance residual innovations** enables reliable empty-room identification during afternoon departures (`13:00–19:00`).

#### (14) *A First-Principles HVAC Controller with Online Zone Identification for the Smart Buildings Challenge*
- **Authors:** Gaston Zarate, Luciano Serra, Javier Vidal ([OpenReview SB26](https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge), Nov 30, 2026).
- **Core Mechanisms:** First-principles thermodynamic heat-balance controller coupled with online per-zone parameter identification and hierarchical AHU/VAV coordination, demonstrating zero-shot transfer without offline neural training.

#### (15) *Physics Before Parameters: A Self-Calibrating, Metadata-Driven HVAC Controller that Transfers to Unseen Buildings*
- **Authors:** Shambhavi Srivastava & Rohan Saha ([OpenReview Profile](https://openreview.net/profile?id=~Shambhavi_Srivastava2), SB26 Venue, Nov 30, 2026).
- **Core Mechanisms:** Metadata-driven self-calibrating architecture that parses runtime `action_spec`, device mappings, and geometric metadata first to establish exact physical gain Signs/scales before online parameter calibration, guaranteeing safe zero-shot Day-1 control before online estimators converge.

#### (16) *A Lag-Compensated Rule Controller and a Train-Like / Hidden-Like Validation Protocol for Hidden-Building HVAC Control*
- **Author:** Nguyen Chi Cuong ([OpenReview SB26](https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge), Nov 30, 2026).
- **Core Mechanisms:** Explicitly compensates `sbsim`'s 1-step (`5-min`) sensor/actuator lag and thermal inertia within a lightweight rule hierarchy, paired with a strict **Train-Like vs Hidden-Like split protocol** (unseen generated buildings + unseen weather stations) to prevent hyperparameter overfitting to `train-30`.

#### (17) *Where the Energy Goes: An Honest, Reproducible Transfer Controller and Local Evaluation Protocol for the Smart Buildings Challenge* & (18) *Fixing Structural Decisions in a PID Baseline: A Diagnosis-Led Ablation Study*
- **Authors:** Mohamad Ramdan Bin Ibrahim; Don Morrison ([OpenReview SB26](https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge), Nov 30, 2026).
- **Core Mechanisms:** Diagnosis-led subsystem energy accounting (separating fan, chiller, pump, and reheat gas across occupied vs unoccupied intervals) showing that fixing structural loop-pairing errors—simultaneous cooling + reheat, static-pressure chattering, integral windup across overnight setbacks, and hot-water idling—recovers `75%–82%` of baseline loss before any complex ML is introduced.

---

### 2.4 End-to-End Neural, Flow-Matching & Pretrained Generalized-Model MPC Benchmarks

| Paper & Venue | Architecture | Training Budget | Reported SB26 Score | Gap vs Top Physics (`0.0081–0.0096`) & Root Cause |
|---|---|---|---|---|
| **FlowHVAC** ([Yi et al., 2026](https://openreview.net/forum?id=QiEU6GPXaC), Seoul Nat. Univ.) | Type-shared Graph Attention + Recurrent Memory + Hybrid Discrete/Continuous Flow-Matching Decoder | Loss-guided rule teacher BC + **ReinFlow** RL fine-tuning (`+4.33%` over BC) | **`-75.6%`** vs `pid_water` (`~0.0134–0.0156`) | **`+40%..+70%` higher MAE:** Smooth stochastic flow policies blur hard `200 Pa` / `d=0.10` / `C_kink` boundaries and leave residual idle power on unseen `(K, V)`. |
| **GM-MPC** ([Koch et al., 2026](https://arxiv.org/abs/2612.22209), KIT / TUM) | Pretrained 3×256 Zone-Shared MLP (`294`-dim, `L=12` lookback) + `H=12` (1h) Adam Gradient MPC + `L0–L3` rules | `33` procedural buildings × `1 yr` (`BuilDyn` fast/slow ramps + 6–60h free-float) | `0.0316` (`L0` blind) $\to$ **`0.0161`** (`L3` blind); `0.0130` dev | **`+68%..+98%` higher MAE:** Adam backprop through 256-MLP forced `10-min` update cadence & `1h` horizon to fit runtime cap; soft-min smoothed out sharp `T_sa` / ON-OFF discontinuities. |
| **PPO (Lagrangian / Projected / Fixed)** ([Chen et al., 2026](https://arxiv.org/abs/2611.33946)) | Zone-shared `2×32` tanh Actor-Critic (`9` grey-box features) + AHU grid search | `1.2M–3.0M` env steps (`16` CPU workers) | **`0.0354`** (Lagrangian LB), **`0.0499`** (Projected LB), **`0.0585`** (Fixed LB) | **`+265%..+500%` higher MAE:** Scalar team reward shared across $V$ zones dilutes per-zone credit; Dykstra projection creates policy-gradient off-policy bias (`+43%` late-training degradation). |
| **SAC Energy Floor Audit** ([Li & Zhang, 2026](https://arxiv.org/abs/2606.01665)) | Soft Actor-Critic on `sbsim` with rule-baseline vs empty replay buffer | Full single-building offline RL convergence | `+4.7%` trapped above `$35.51/day` energy floor | Rule-seeded replay buffer permanently biases critic away from discrete `OFF` (`0`); $\gamma_{\text{eff}} = 0.891$ collapses effective horizon to **`46 min` (`9 steps`)**. |

---

## 3. Exact Mechanism Attribution: Bridging `0.01000` (V3) $\to$ `0.0095` (Round 1 Published Frontier) $\to$ `0.00814` (`#1` LB)

Cross-referencing every published Round 1 mechanism against our V3 code (`src/sb_ctrl_v3/switched_mpc_v7.py`, `observer_v3.py`) and step-level diagnostic audits (`v2_bucket_audit.json`, `v2_flow_probe.json`, `v2_cooling_and_residual_audit.md`) yields a crystal-clear **two-stage attribution waterfall**:

### Stage I — Proven Round 1 Community Levers Currently Missing or Suboptimal in V3 (`0.01000 -> ~0.00915`, `-8.5%`)

1. **Exact Airflow-Weighted $T_{\text{ret}}$ + `2 - r` Exhaust Fan Cost + `C_kink` Reheat Saturation Cap (`-1.5%` to `-2.5%`):**
   - V3 models return air via static zone weights rather than live $T_{\text{ret},k} = \frac{\sum_{v \in \mathcal{Z}_k} T_v Q_v}{\sum_{v \in \mathcal{Z}_k} Q_v}$ (`PR #3`), and lacks Shieh & Fu's exact closed-form **`C_kink` damper ceiling** (`Eq. 6–8` of `arXiv:2611.33656`):
     $$C_i^{\text{kink}} = \frac{\bar{C}_i^w (T_w - T_s)^+}{\max(308.15 - T_s,\; 0.5)}$$
     In Fairbanks (`-25°C` to `-42°C`), where $T_s = T_{\text{mix}} \approx 268\text{--}278\text{ K}$, opening a VAV damper above $C_i^{\text{kink}}$ *lowers* net zone heat delivery while pumping freezing 30% OA into the building! Furthermore, heating discharge temperature in V3 averages only **`29.6–31.6°C`** (`v2_flow_probe.json`) instead of **`35.0°C` (`308.15 K`)**, wasting `15%–21%` of heating gas to OA dilution.

2. **Per-Zone Post-13:00 Departure Tracking (`num_occupants` $\Delta N_t < 0$ + `70 W` Innovation Matched Filter + Airflow-$T_{\text{ret}}$ Guard) (`-2.5%` to `-3.7%`):**
   - Verified on `48/48` Round Two corrected-simulator scenarios by [Rudra et al. (2026)](https://arxiv.org/abs/2611.35718) (`Table 14`, `-3.7%` paired!). V3 only checks building-wide `num_occupants == 0`, missing `65%` of empty zone-hours between `13:30` and `18:55` when individual 1–2 person offices vacate early, allowing entire 10-zone AHUs (or outlier perimeter dampers) to shut down hours before `19:00`.

3. **Schedule-Edge & Bayesian Holiday Precision (`18:55` 1-Step Lag Shutdown + Post-19:00 Occupant Mask + $N_{\max}$-Adaptive Holiday Wait + Pre-Dawn Chiller-Off Economizer Slab Flush) (`-2.0%` to `-3.0%`):**
   - V3 runs full occupied HVAC at `18:55` (whose outcome lands at `19:00` when `p_t == 0`!), uses a conservative fixed 2-stage holiday timer instead of $(35/36)^{N_{\max} k} \le 2\times 10^{-4}$ once $N_{\max}$ is observed on Day 1–2, and lacks Shieh & Fu's **chiller-OFF (`T_sa_sp = 305 K`, `P_stat = 200 Pa`, `r = 0`) pre-dawn outdoor-air slab flush** (`-3.5%` combined in `v1r -> v1y`).

4. **Adaptive Conformal / Earned Deadband Margins + Well-Conditioned Dual-Rate (`Slow RLS + Fast 36-Min Disturbance EMA`) Identification (`-1.5%` to `-2.5%`):**
   - Replaces V3's static `0.08–0.22 K` margins and 1-hour single-mass observer (`beta = 0.08`) with slow physically-projected RLS ($\lambda = 0.9995$) + fast 36-minute disturbance offset $d_i$ + per-zone adaptive conformal landing margins (`0.02–0.12 K`).

### Stage II — Unexploited Clean-Sheet V4 Frontiers Beyond Published Round 1 (`~0.00915 -> 0.00814–0.00850`, `-7%` to `-11%` Additional)

Why did `Shieh & Fu` (`0.00961`), `Rudra et al.` (`0.00968`), and `EDITH` (`0.00947`) stop around `~0.0095`, while `#1` on Dec 16, 2026 sits at **`0.00814`**? Because all three published sub-`0.0100` papers rely on **1-to-2 step (`5–10 min`) local horizon planners** and leave four massive multi-step / switched-system levers on the table:

1. **Breaking `O_off ≈ 0–1.1%`: Phase-Locked Multi-Zone Occupied AHU Duty-Cycling at `200 Pa`, `308.15 K` / `285 K` (`-4.0%` to `-7.5%`):**
   - When 10 zones on an AHU float asynchronously across `[294.0, 297.0] K`, a 1-step inversion controller almost ALWAYS finds $\ge 1$ zone near `294.02 K`, keeping the AHU ON (`O_off = 0%` in V3; `O_off = 1.1%` in Rudra et al.!) and paying `d = 0.10` freezing-OA waste on the other 7–9 idle zones (`19%–35%` of total heating gas in `fairbanks_2`, `fairbanks_8`, `atlanta_1`!).
   - **Active Phase-Locking:** During an ON step at `P_stat = 200 Pa`, opening dampers $d_v \in [0.10, d_v^{\text{kink}}]$ on *all* cooling-drifting sibling zones proportionally to their drift rates $\dot{T}_{\text{drift},v}$ charges every zone to $294.0 + m_{\text{off}}|\dot{T}_{\text{drift},v}|$ (`+0.35–0.85 K`, keeping slab/wall rebound minimal!), enabling **`m_off = 1..4` consecutive steps of `AHU = OFF` (`discrete = 0`, zero fan, zero OA tax!)** across all zones simultaneously!

2. **3-Timescale (`Air + Slab + Wall`) Multi-Step Morning "Start Late" OCP (`00:00 -> 19:00`) (`-2.5%` to `-4.5%`):**
   - `U_precond` burns `24%–31%` of our entire MAE in cold/mild climates. Because $C_{\text{air}} = 3.62\text{ kJ/m}^2\text{K}$ is `45×` smaller than $C_{\text{wall}} \approx 165\text{ kJ/m}^2\text{K}$ and internal gains jump **`+8 W/m²` (`2 -> 10 W/m²`)** for free at `06:00`, solving an explicit 3-node (`Air + Slab + Wall`) morning LP/QP sprints the fast air node just before `06:00` (compensating exact identified cold-wall pull-back so `-42°C` Fairbanks never breaches `> 5 K`, avoiding V3 `L1_wake`'s 1-mass observer bug!) while letting post-`06:00` `+8 W/m²` free internal gains soak the walls!

3. **Just-In-Time Boiler Tank Precharge + Afternoon `310 K` Thermal Drain (`-1.0%` to `-2.2%`):**
   - Shieh & Fu hold `T_hw_sp = 350 K` continuously (`+40 K × 6.27 MJ/K = 251 MJ` stored hot water abandoned at `19:00` + 24/7 standing ambient loss!). Dropping `T_hw_sp -> 310 K` (`40–90 min` before `19:00` matched to remaining afternoon reheat demand $Q_{\text{rem}}$) drains stored tank energy usefully into the zones before `19:00` and eliminates overnight burner firing (`atlanta_1` burns `6.6%` of total MAE in `U_off` alone!).

4. **Full `3.0 K` Deadband Economizer/COP Arbitrage ($\eta_{\text{storage}}$-Gated) + True `1.0×` Soft-$\ell_1$ KKT Lone-Zone Micro-Shedding (`-1.5%` to `-3.0%`):**
   - Extending Shieh & Fu's pre-dawn free economizer night-flush into an $\eta_{\text{storage}}$-gated 12–18 h Economic LP across `[294.0, 297.0] K` (`Phoenix` morning `Effective COP = 20–30` economizer / `2.49` low-$T_{\text{out}}$ chiller vs afternoon `40°C`, and `ASHP` warm-afternoon COP pre-heating) plus exact `1.0×` metric-unit KKT outlier shedding ([Chen et al., 2026](https://arxiv.org/abs/2611.33946)).

---

## 4. Quantitative Mechanism Comparison & V4 Implementation Matrix

| Mechanism / Design Lever | Source Paper(s) | Est. V4 Impact vs V3 (`0.01000`) | Primary Climate Regimes | Runtime Cost (`V=150`) | Zero-Shot Risk & Required Guardrail |
|---|---|---:|---|---:|---|
| **M1. Phase-Locked Multi-Zone Occupied AHU Duty-Cycling (`P=200 Pa`, `T_dis=308.15 K` / `T_sa=285 K`, `O_off > 0`)** | Novel V4 beyond Rudra (`O_off=1.1%`) & Shieh (`H=2`) | **`-4.0%` to `-7.5%`** (`40–75 bps`) | Cold heating, mild/shoulder cooling & heating | `0.4–0.8 ms` | **Risk:** Synchronized multi-AHU ON spikes starving `2.5 K/step` boiler tank or `180 kW` ASHP; 1-step lag chatter. **Fix:** Stagger AHU PWM phases + shallow `0.35–0.8 K` pulses + 1-step state predictor. |
| **M2. 3-Timescale (`Air+Slab+Wall`) "Start Late" Morning OCP + `+8 W/m²` Gain Credit** | Tyagi (SB26), Zimmermann (SB26), Haranczyk (SB26) | **`-2.5%` to `-4.5%`** (`25–45 bps`) | Fairbanks, Minneapolis, Denver, Atlanta | `0.3–0.6 ms` | **Risk:** Cold-wall pull-back causing `> 5 K` morning cliff in `-42°C` heavy masonry. **Fix:** Explicit `C_wall` slow state + `0.75×` conservative capacity safety envelope (`<= 3.0 K` hard barrier). |
| **M3. Per-Zone Post-13:00 Departure Tracker (`ΔN_t < 0` + `70 W` Innovation Signature)** | Rudra et al. (`arXiv:2611.35718`, `-3.7%` R2), Liu (SB26) | **`-2.2%` to `-3.5%`** (`22–35 bps`) | All climates (`82–90%` recall cooling, `40–48%` heating) | `0.05 ms` | **Risk:** False release (`+1.8%` in kernel fit) or neighbor `T_ret` shift. **Fix:** Model exact **airflow-weighted $T_{\text{ret}}$** + power-step guard + conservative 3-step rebound check (`0.1%` FPR). |
| **M4. Exact Plant Physics: Airflow-Weighted $T_{\text{ret}}$, `C_kink` Reheat Cap, `35°C` Discharge, `2-r` Exhaust Fan** | Shieh & Fu (`arXiv:2611.33656`), Rudra et al. (`PR #3`) | **`-1.5%` to `-2.5%`** (`15–25 bps`) | Cold (`C_kink`, `35°C`), economizer/mild (`2-r`, `T_ret`) | `0.10 ms` | **Risk:** Supply-air sensor echoes `T_sa_sp` when $T_{\text{mix}} < 285\text{ K}$ (`<-7°C`). **Fix:** Always reconstruct $T_{\text{sa}} = \min(r T_{\text{ret}}^{\text{flow}} + (1-r)T_{\text{out}}, T_{\text{sa,sp}})$ analytically! |
| **M5. JIT Boiler Tank Precharge + Afternoon `310 K` Thermal Drain (`188–213 MJ/day`)** | Round 2/V4 physics + `PR #2` `Boiler.apply_heat_draw` | **`-1.0%` to `-2.2%`** (`10–22 bps`) | Atlanta (`6.6% U_off`), Denver, Minneapolis, Fairbanks | `0.02 ms` | **Risk:** Starving reheat coils at `17:30` in `-35°C` Arctic cold; false ASHP latch (`2.5 K/step`). **Fix:** Drain only when $E_{\text{tank}}(T_w - 312) \ge 1.25 Q_{\text{rem,19h}}$; ASHP jump gate `> 4.0 K`. |
| **M6. Schedule-Edge Hygiene: `18:55` Lag Trim, Post-19h Occ Mask, $N_{\max}$-Scaled Holiday Wait** | Shieh & Fu (`v1x`, `v1y`, `-1.7%` LB) | **`-1.0%` to `-1.8%`** (`10–18 bps`) | All climates (holidays + 22 weekday evenings) | `0.01 ms` | **Risk:** Hidden scenario with schedule ending $\ne 19:00$. **Fix:** Read `evening_start_hour` dynamically from `building_meta_data` (never hardcode `19:00`!). |
| **M7. $\eta_{\text{storage}}$-Gated Full `3 K` Deadband Economizer Night-Flush & Diurnal COP Arbitrage** | Shieh & Fu (`44-step` flush) + V4 18h Economic LP | **`-1.2%` to `-2.5%`** (`12–25 bps`) | Phoenix, Denver, Atlanta, ASHP cold/mild | `0.4–0.9 ms` | **Risk:** Wasteful pre-cooling in flat-humid Singapore or leaky curtain-wall buildings (Rudra §E). **Fix:** Gate strictly on $\text{cost}_{\text{now}} / \eta_{\text{storage}}(\tau, UA) < \text{cost}_{\text{peak}}$ + chiller-OFF free economizer first. |
| **M8. Exact `1.0×` Metric-Unit Soft-$\ell_1$ KKT Co-Optimization + Adaptive Conformal Margins** | Chen et al. (`arXiv:2611.33946`), Rajkumar (`EDITH`) | **`-1.0%` to `-2.0%`** (`10–20 bps`) | Multi-zone heterogeneous AHUs (`V=30..150`) | `0.25 ms` | **Risk:** Training-tuned `W/K` weight fails to transfer (`+3.9%` on `V48`). **Fix:** Use exact dimensionless competition metric units (`0.6` vs `0.2 + 0.2`) + hard `3.5 K` barrier before `5 K` cliff. |
| **M9. Dual-Rate Online ID: Floor-Plan Prior + Projected Slow RLS ($\lambda=0.9995$) + Fast 36-Min Offset $d_i$** | Shieh & Fu (`arXiv:2611.33656`), Rudra (`-10.1%` offset) | **Foundation** (prevents `+20..42%` transfer loss) | All unseen `(K, V, materials)`, `floor_plan=None` | `0.08 ms` | **Risk:** Unconstrained 10-param KF blows up `+22.5%`; fast $\lambda=0.99906$ blows up `+49%` in deep cold. **Fix:** Low-order (`<= 6` params) box-projected RLS ($\lambda \ge 0.9995$) + separate `36-min` residual EMA + $\theta^g$ fallback. |

> **Combined Realistic Net Headroom (Accounting for Sub-Additive Overlap):** **`-12.0%` to `-17.5%`** below V3 (`0.01000` $\to$ **`0.00825 – 0.00880`** Public LB), at **`~1.6 – 2.8 ms/step`** total pure-NumPy/SciPy CPU runtime (`< 13 min` total across all `259,200` Kaggle evaluation steps vs the `9 h` cap).

---

## 5. Clean-Room Pure-NumPy Reference Primitives Extracted from Round 1 Findings

Below are PEP-8, fully type-hinted pure-NumPy reference primitives synthesizing the highest-leverage verified findings from SB26 Round 1 (`C_kink` reheat-cap plant inversion with exact airflow-weighted $T_{\text{ret}}$ and `2 - r` exhaust fan power, plus $N_{\max}$-adaptive Bayesian holiday & lag-compensated evening gating):

```python
from typing import NamedTuple

import numpy as np


class AhuPlantDispatch(NamedTuple):
    """Exact closed-form AHU and VAV actuator commands for one 5-min step."""

    ahu_on: int
    p_stat_pa: float
    t_sa_setpoint_k: float
    recirc_frac: float
    dampers: np.ndarray
    reheat_valves: np.ndarray
    t_ret_flow_k: float


def compute_reheat_kink_capacities(
    c_air_full_wk: np.ndarray,
    c_water_max_wk: np.ndarray,
    t_water_k: float,
    t_supply_k: float,
    t_dis_max_k: float = 308.15,
) -> np.ndarray:
    """Compute per-zone airflow capacity kink above which discharge drops < 308.15 K.

    When supply air is colder than the zone (e.g. sub-zero mixed air), opening a VAV
    damper beyond ``c_kink`` saturates the hot-water reheat coil and reduces net heat
    delivered to the zone while increasing freezing-OA and fan penalties.

    Args:
        c_air_full_wk: Full-damper air heat capacity rate at 2000 Pa [W/K], shape (V_k,).
        c_water_max_wk: Max reheat coil water heat capacity rate [W/K], shape (V_k,).
        t_water_k: Observed hot-water supply temperature floored at 310.0 K [K].
        t_supply_k: Actual AHU supply-air temperature ``min(T_mix, T_sa_sp)`` [K].
        t_dis_max_k: VAV discharge-air temperature cap (308.15 K in sbsim).

    Returns:
        Maximum effective heating air capacity rate ``c_star_wk`` [W/K], shape (V_k,).
    """
    delta_tw: float = max(0.0, t_water_k - t_supply_k)
    denom: float = max(t_dis_max_k - t_supply_k, 0.5)
    c_kink_wk: np.ndarray = (c_water_max_wk * delta_tw) / denom
    return np.minimum(c_air_full_wk, c_kink_wk)


def compute_adaptive_holiday_wait_steps(
    observed_max_occupants: int,
    arrival_prob_per_step: float = 1.0 / 36.0,
    max_false_holiday_prob: float = 2.0e-4,
    default_wait_steps: int = 12,
    min_occupants_for_shrink: int = 12,
) -> int:
    """Compute steps after morning start with 0 arrivals required to latch a holiday.

    Under ``RandomizedArrivalDepartureOccupancy`` (Bernoulli hazard 1/36 per step per
    occupant), observing 0 arrivals across ``k`` steps on a normal working day with
    ``N`` scheduled occupants has probability ``(1 - p)**(N * k)``.

    Args:
        observed_max_occupants: Peak ``num_occupants`` observed on prior working days.
        arrival_prob_per_step: Per-occupant 5-min arrival hazard (1/36 in sbsim).
        max_false_holiday_prob: Target upper bound on false-holiday rate (e.g. 2e-4).
        default_wait_steps: Fallback wait steps (~60 min = 12 steps) before N_max known.
        min_occupants_for_shrink: Minimum building headcount required to shrink wait.

    Returns:
        Integer number of 5-minute steps to wait with ``num_occupants == 0``.
    """
    if observed_max_occupants < min_occupants_for_shrink:
        return default_wait_steps
    stay_away_prob: float = 1.0 - arrival_prob_per_step
    denom: float = float(observed_max_occupants) * np.log(stay_away_prob)
    k_req: int = int(np.ceil(np.log(max_false_holiday_prob) / denom))
    return int(np.clip(k_req, 3, default_wait_steps))
```

---

## 6. Verified Citations & Direct URLs

*(Note: Literature search and full-text retrieval on arXiv were performed using the `literature-search-arxiv` skill in accordance with arXiv API Terms of Use; all URLs below were directly verified.)*

### A. NeurIPS 2026 Smart Buildings Challenge (SB26) — Official & arXiv Papers
1. **Goldfeder, J., Rai, A., Wyder, P. M., Li, N., Dean, V., Vakalis, D., Lin, J., Dong, B., Rossetti, M., Kutz, N., Arisaka, S., Sipple, J., Lipson, H., & Bengio, Y. (2026).** *The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale.* arXiv:2610.18511. https://arxiv.org/abs/2610.18511
2. **Shieh, E. T.-H., & Fu, C. (2026).** *Online Identification Can Replace a Floor-Plan Prior on Unseen Buildings.* Smart Buildings Competition Track at 40th NeurIPS 2026. arXiv:2611.33656. https://arxiv.org/abs/2611.33656
3. **Rudra, H. R., Rahman, M. M., Fouzder, A., Rohan, A. N. M. N., & Fuyad, N. (2026).** *Diagnosing the Transfer Gap of a Physics Prior Planner for HVAC Control.* arXiv:2611.35718. https://arxiv.org/abs/2611.35718
4. **Chen, T.-Y., Mohorčič, M., Bertalanič, B., & Fortuna, C. (2026).** *Should Service Requirements Be Scalarized or Constrained When Minimizing Costs? A Case Study on HVAC Control.* Smart Buildings Competition Track at 40th NeurIPS 2026. arXiv:2611.33946. https://arxiv.org/abs/2611.33946
5. **Koch, F., Raisch, F., Schäfer, B., & Tischler, B. (2026).** *Data-Efficient Control for Office Buildings with Generalized Model-based MPC.* 40th NeurIPS 2026 Workshop: The Smart Buildings Challenge. arXiv:2612.22209. https://arxiv.org/abs/2612.22209
6. **Li, B., & Zhang, C. (2026).** *Quantifying the Energy Floor: Direct Measurement and Replay Buffer Bias in SAC-Based HVAC Control on sbsim.* arXiv:2606.01665. https://arxiv.org/abs/2606.01665
7. **Ham, S. W., Kim, D., Rossetti, M., & Sipple, J. (2026).** *Tensorized Radiative Heat Transfer for a Scalable and Calibrated Building Energy Simulator.* ACM BuildSys '26 / arXiv:2605.29003. https://arxiv.org/abs/2605.29003
8. **Goldfeder, J., Dean, V., Jiang, Z., Wang, X., Dong, B., Lipson, H., & Sipple, J. (2024).** *The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability.* arXiv:2410.03756. https://arxiv.org/abs/2410.03756
9. **Goldfeder, J., & Sipple, J. (2023).** *A Lightweight Calibrated Simulation Enabling Efficient Offline Learning for Optimal Control of Real Buildings.* ACM BuildSys '23 / arXiv:2310.08569. https://arxiv.org/abs/2310.08569

### B. NeurIPS 2026 Workshop SB26 Challenge — OpenReview Portal Submissions (Nov 30, 2026)
- **Venue Portal:** https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge
- **Official Challenge Portal & Starter Kit:** https://smart-buildings-2026.github.io/ | https://github.com/smart-buildings-2026/starter-kit
10. **The Smart Buildings Challenge Team (2026).** *Round One of the NeurIPS 2026 Smart Buildings Challenge: What Participants Found.* OpenReview SB26 Workshop. https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge
11. **Rajkumar, K. A., Ramesh Babu, S. R., & Kommi, S. S. (2026).** *Float, Land, Learn: Transferable HVAC Control for Unseen Buildings (`EDITH`).* OpenReview SB26 Workshop. https://openreview.net/forum?id=tbB7JrCJaq (PDF: https://openreview.net/pdf?id=tbB7JrCJaq)
12. **Huq, M. (2026).** *What the Reward Actually Rewards: A Line-Level Audit of the Smart Buildings Challenge Metric, Two Failed Levers, and a Validated MPC Path.* OpenReview SB26 Workshop. https://openreview.net/forum?id=9gc4nPLlxq (PDF: https://openreview.net/pdf?id=9gc4nPLlxq)
13. **Yi, S.-W., Cho, S., Ann, H., & Oh, M.-H. (2026).** *FlowHVAC: Adaptive HVAC Control with Graph-Structured Flow Policies.* OpenReview SB26 Workshop. https://openreview.net/forum?id=QiEU6GPXaC
14. **Chu Te, I. H. U. (2026).** *Scenario Variance and Ranking Reliability in the NeurIPS 2026 Smart Buildings Challenge.* OpenReview SB26 Workshop. https://openreview.net/forum?id=ep8MPN9Ulf
15. **Zimmermann, R. (2026).** *Starting Late and Seeing Empty Rooms: A Twin-Driven Supervisory Layer for Building Control.* OpenReview SB26 Workshop. https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge
16. **Tyagi, P. (2026).** *Walls Remember, Air Forgets: A Model Based HVAC Controller That Learns Each Building Online.* OpenReview SB26 Workshop. https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge
17. **Zarate, G., Serra, L., & Vidal, J. (2026).** *A First-Principles HVAC Controller with Online Zone Identification for the Smart Buildings Challenge.* OpenReview SB26 Workshop. https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge
18. **Cuong, N. C. (2026).** *A Lag-Compensated Rule Controller and a Train-Like / Hidden-Like Validation Protocol for Hidden-Building HVAC Control.* OpenReview SB26 Workshop. https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge
19. **Haranczyk, G. (2026).** *Where Should Morning Heat Go? Auditing Control in Coupled Building Systems.* OpenReview SB26 Workshop. https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge
20. **Pyltsov, V. (2026).** *Physical Accounting, First-Order Optimality, and the Value of Information in the Smart Buildings HVAC Challenge.* OpenReview SB26 Workshop. https://openreview.net/profile?id=~Vladimir_Pyltsov1
21. **Liu, T. C. A. (2026).** *Thermal Inference of Room Occupancy from HVAC Power and Building-Wide Counts.* OpenReview SB26 Workshop. https://openreview.net/profile?id=~Tsz_Chai_Alan_Liu1
22. **Srivastava, S., & Saha, R. (2026).** *Physics Before Parameters: A Self-Calibrating, Metadata-Driven HVAC Controller that Transfers to Unseen Buildings.* OpenReview SB26 Workshop. https://openreview.net/profile?id=~Shambhavi_Srivastava2
23. **Ibrahim, M. R. B. (2026).** *Where the Energy Goes: An Honest, Reproducible Transfer Controller and Local Evaluation Protocol for the Smart Buildings Challenge.* OpenReview SB26 Workshop. https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge
24. **Morrison, D. (2026).** *Fixing Structural Decisions in a PID Baseline: A Diagnosis-Led Ablation Study for the Smart Buildings 2026 Challenge.* OpenReview SB26 Workshop. https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge

### C. Referenced Public Baselines & Related Transfer/MPC Literature
25. **Wu, D. (2026).** *CPU A, alpha 0.75 control (`danielwuu/cpu-a-alpha075-control-20261022`).* Kaggle Public Notebook (Apache-2.0). https://www.kaggle.com/code/danielwuu/cpu-a-alpha075-control-20261022
26. **MorS1337 (2026).** *sb26-stop-heating: Stop heating an empty building.* GitHub Repository (Apache-2.0). https://github.com/MorS1337/sb26-stop-heating
27. **Raisch, F., Koch, F., Xuereb Conti, Z., Goebel, C., & Tischler, B. (2026).** *Very Exciting: Zero-Shot Model Predictive Control of Buildings via Excitation-Based Generalized Transfer Learning Models.* arXiv:2609.12853. https://arxiv.org/abs/2609.12853
28. **Raisch, F., Germann, T., Ham, S.-W., Kutz, J. N., Goebel, C., & Tischler, B. (2026).** *Neural Parameter Estimation of RC Thermal Building Models for Model Predictive Control.* arXiv:2604.05904. https://arxiv.org/abs/2604.05904
29. **Forssell, U., & Ljung, L. (1999).** *Closed-loop identification revisited.* Automatica, 35(7), 1215–1241. https://doi.org/10.1016/S0005-1098(99)00022-9
30. **Blum, D., Arroyo, J., Huang, S., Drgoňa, J., Jorissen, F., Walnum, H. T., et al. (2021).** *Building optimization testing framework (BOPTEST) for simulation-based benchmarking of control strategies in buildings.* Journal of Building Performance Simulation, 14(5), 586–610. https://doi.org/10.1080/19401493.2021.1986574
