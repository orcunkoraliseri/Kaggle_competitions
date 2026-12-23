# Overall Supervision IMP Audit (`V1 -> V7` End-to-End Learning, `5 °C` Gate Governance, Feature Preservation, Energy Bottlenecks & Strategic Roadmap)

- **Reviewer:** Independent Principal BEM Scientist, Optimal-Control / MPC Architect & Kaggle Competition Strategist (`Gemini Carbon`)
- **Audit Timestamp:** `2026-12-21 19:15 UTC` (`~28.7 h` to `2026-12-22 23:59 UTC` V7 Hard Stop; `24.2 d` to `2027-01-15 23:59 UTC` Final Competition & Round 2 OpenReview Paper Track Deadline)
- **Audit Mode & Hygiene:** Repo-aware **100% Read-Only Supervision Audit** in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`. Zero edits to `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md`, `Prompt/`, or `data/raw/`. Zero trajectories inspected or executed on `conf-15`, `audit-18`, `fresh_v5-24`, `fresh_v6-24`, or pristine `fresh_v7-24` (`0` policy steps).
- **Executive Supervision Verdict:**
  1. **Keep `src/sb_ctrl_v7/` (`5d0a5de398e440c6`) 100% frozen through `Dec 22 23:59 UTC`**—do **not** back-port unported V2/V3/V4 micro-features before the cutoff.
  2. **Blocking V6 (`074d6bede30ca821`) was scientifically and competitively the RIGHT outcome**, not because a brief `5.1 K` dip hurts Kaggle's MAE metric, but because our strict safety gate caught a hidden **closed-loop Period-4 Nyquist limit cycle (`|λ_max| = 1.89–2.72`) and cross-platform x86_64/ARM64 divergence (`8.60 K`)** that aggregate MAE (`57/57` wins) completely masked.
  3. **Hold the zero-waiver pre-registered line (`D1–D7`, `F1a–F1d`, `G1–G6`) through Stage 7B:** if V7 passes all 10 Stage 7B gates, submit once and upgrade the 2-slot Kaggle portfolio to **`{Slot A: V7 (~0.0094–0.0095), Slot B: Locked V3 59971136 (0.01000)}`** (retiring dominated V2 `0.01013`); if V7 fails *any* Stage 7B gate—even by `<= 5` steps at `5.1 K`—**grant ZERO post-holdout waivers (`NO_V7_SUBMISSION`)**, because moving from `#757 (0.01000)` to `~#430 (0.00948)` carries **`$0` Main-LB prize expected value** (Top 8 only: `<= ~0.0084`), whereas an unbroken zero-waiver pre-registered audit + 3-bank fresh-holdout treatise directly maximizes expected value in the **`$10,000` Round 2 OpenReview Paper Track (`12` prizes, zero LB rank threshold)**.

---

## 1. End-to-End Learning Audit (`V1 -> V7`)

### 1.1 Five Genuinely Important Scientific & Engineering Discoveries (`0.05787 -> 0.01000 LB -> ~0.00945 Projected`)

1. **Plant-Level Hydraulics & Self-Tuning Morning Lead Dominate LocalOccupied Tweaks by `8×` (`-5.09%` DEV / `-6.02%` Fresh Holdout vs `-0.65%`):**
   - Across `V3 -> V4 -> V5`, four days of surgical local fixes (`TsaEchoFix`, `FlowTret`, `ArrHold`, `EdgeDrain`, `BellmanGuard`) yielded `-0.63%` to `-0.65%` on `dev_29` (`-0.72%` on `pooled-33`, `-1.32%` on `fresh_v5-24`).
   - Why? `reports/v4_stage4a/tier1_summary.md` (`0.000000%` NMBE parity) proved that **morning preconditioning (`U_pre` before `06:00`) consumes `22.6%–32.4%` of total episode MAE in cold/mild heating buildings** (`32.4%` on `atlanta_1` and `fairbanks_8`, `29.3%` on `fairbanks_2`, `22.6%–24.7%` on ASHP), while over-pressurized hot-water loops and static supply-water targets bled occupied plant energy.
   - `V6` (`V6b_PerAhuLead`, clean-sheet rewrite combining delay-compensated Graph-2R2C, self-tuning per-AHU weekday/Monday wake-up lead, zero-floor pump pressure `dp_min`, demand-following HWS `320/322/332/350 K`, `9×10×4` joint `(P, SAT, Rec)` grid, and gated free night flush) jumped **`-5.09%` (`29/29`) on `dev_29`, `-5.12%` (`6/6`) on blind `nofp_6`, `-6.02%` (`24/24`) on unseen `fresh_v6-24`, and `-5.01%` (`33/33`) on `pooled-33`**—beating `OptSplitV4_ReleaseOff` (`-4.32%`) on pure physics and crushing full `OptSplitV4` on ASHP (`-8.96%` vs `-2.09%`) and blind `nofp_6` (`-5.12%` vs `-0.51%`).

2. **Exact (`0.000000%` NMBE) Simulator Falsification Killed Five Plausible HVAC Control Dogmas:**
   - Building an exact reward/billing parity harness (`max |Δr_t| = 1.70e-8`) in Stage 4A falsified five textbook or theoretically appealing MPC heuristics in authentic closed-loop `sbsim`:
     - **Occupied Heating & Cooling AHU PWM (`Strict50`, `Pure200`, `CoolPWM`):** Pre-design surrogate theory predicted `-3%` to `-12%`; real `sbsim` delivered **`+8.0%` to `+98.0%` MAE regression** (`+2.1%` energy+carbon, `+3.0%` gas, `39×` comfort penalty on heating; `+9.12%..+9.18%` on `singapore_4` cooling). Continuous `5 W/(m²·K)` slab heat sink, `35 °C` (`308.15 K`) discharge cap, ON-step fan static-pressure recovery surges, and asynchronous multi-zone drift make whole-AHU duty cycling strictly counterproductive.
     - **Mechanical TOU Pre-Cooling & Aggressive Cooling Flush (`R6`):** Reward denominator normalization (`MAX_ELEC_KW_PER_AHU`, `MAX_GAS_KW_PER_AHU`) dilutes TOU price spreads while pre-chilled slabs absorb extra ambient heat (`+1.25%` Phoenix, `+3.28%` Singapore).
     - **Causal `70 W` Per-Zone Thermal-Pulse Occupancy Tomography (`R7` / `R7b`):** Even after cracking the exact `lag = +2` `±70 W` occupant convection pulse (`8.6×` SNR, `99.2%–100.0%` precision on cold boiler runs in `wave1c_summary.md`), cooling dynamics and unseen heavy/curtain materials leaked `3.84%–19.77%` FPR (`+2.40%` Phoenix, `+5.99%` Singapore, `+2.49%` `v2_cold_heavy_m15k`). Because `sbsim` normalizes comfort penalty by active building headcount (`0.6 / N_t`), a single false-empty room late in the afternoon when `N_t` is small magnifies comfort regret by `10×–30×`.
     - **Zero-Margin Frontier Weights (`A4`) & Fixed High `T_hw = 348 K`:** Linear comfort slope (`0.6 × 0.20 / N_t`) is `~5×` steeper than marginal energy savings near `[c_lo, c_hi]` (`+1.47%..+3.56%`), and V3/V6 already captured `C_kink` discharge lift without `348 K` jacket waste (`+0.12%..+0.80%`).

3. **"Accuracy-Induced Tail Inversion" Under Myopic Hybrid Switching (`V3 -> V4 -> V5`):**
   - `reports/v4_coldtail_diag/ROOT_CAUSE.md` proved a counter-intuitive control theorem: **fixing real sensor/model biases (`FlowTret` removing `+1.51 K` optimistic return-air bias + `TsaEchoFix` removing `305 K` echo) degraded closed-loop `>5 K` safety** (`99 -> 196` `>5 K` steps on `b2_fairbanks_m15k`; `4.56 K -> 5.62 K` on `building_train_1/fairbanks_1`). V3's biased `AreaTret` accidentally subsidized reheat by `-0.000124`, keeping a myopic 1-step `ON vs OFF` knife-edge (`+0.000009`) ON; exact V4 physics exposed the true 1-step reheat cost (`+0.000134`) and shut an entire 10-zone AHU OFF while one corner zone sat at `15.4 °C`, plunging it into the `(d - 5)^2` quadratic cliff. Multi-step `BellmanGuard` (`E2` dose response: `200–218 -> 65–71` `>5 K` steps) and V7's `must_run` guard (`P4a`) resolved the myopic switching flaw structurally.

4. **Hidden Closed-Loop Nyquist Limit Cycles & Hardware Floating-Point Bifurcations in Dual-Control MPC (`V6 -> V7`):**
   - `reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md` exposed a textbook adaptive-control trap: `V6b` won `57/57` unseen holdout scenarios and `35/35` DEV+NoFP scenarios on GCE Linux x86_64, yet contained a latent **Period-4 (`3.58–3.83` step) Nyquist instability** whenever plant-to-model gain ratio $K = g_{\text{true}}/\hat{g}$ crossed $K_{\text{crit}} = 1.341$ ($\lambda = -0.184 \pm 0.983j$ at $\gamma_d = 0.85$). An area-unnormalized `400 W` LMS denominator slammed $\hat{g}/g_0 \to 0.25–0.35$ in **one 5-minute step**, triggering `±39 kW` load oscillations and an `8.60 K` afternoon breach on macOS ARM64 (`nofp/fairbanks_2`, `room_8`) that never appeared on GCE Linux due solely to BLAS reduction tie-breaks. Proving universal room-air capacitance (`3,618.0 J/(m²·K)` in `materials.py:25`) and enforcing two-sided Schur bounds (`[0.75, 1.35]` FP / `[0.55, 3.00]` NoFP at $\gamma_d = 0.50/0.40$), dimensionless Kelvin log-gain NLMS, bilateral P2+P4 damping, and BLAS-free canonical tie-breaking (`P4c`) in `src/sb_ctrl_v7/` eliminated the limit cycle completely (`0 >5K` across all `35/35` DEV+NoFP scenarios in Stage 7A R1, `max wK = 2.91 K`).

5. **Blind-Building (`NoFP`) Coupled-Slab Scaling Is Essential for Unseen Metadata Robustness:**
   - Stripping `floor_plan.npy` / `zone_map.npy` degraded V3 by `+10.41%` on `atlanta_1` and `+3.72%` on `fairbanks_8` (and regressed `OptSplitV4` by `+4.36%` on `nofp/fairbanks_8`). Coupling online `NoFP` slab conductance inversely to EMA thermal gain (`coupling = coupling0 / clip(EMA(g/g0), 0.65, 3.00)`) with a `120 m²` prior turned blind buildings into a `-5.12%` (`6/6`) strength.

### 1.2 Workflow Anti-Patterns & Wasted Effort We Must Not Repeat

1. **Cumulative "Waterfall" Bundling Prior to Single-Lever Isolation (Stage 4A Wave 1):** Stacking 10 untested levers sequentially in `waterfall_policy.py` allowed two bugs (`L1_StartLate_Full` step-target replacing V3's convex ramp `+33.5%` fan power, plus a hard `165 kW` ASHP clamp causing `+190.45%` freeze on `v2_ashp_fairbanks`) to poison all `88` episodes across rungs `L1..L5`, requiring `220` extra episodes in Waves 1b/1c to untangle single levers. *Rule:* Always run 1-factor-at-a-time (`LOI` / factorial) against the frozen anchor first.
2. **Spending 5 Days & `>1,500` Episodes Polishing a Local Optimum (`V3 -> V4 -> V5`, `-0.7%`) Before Running the `E1` Subsystem Benchmark:** Running the clean `OptSplitV4` vs `OptSplitV4_ReleaseOff` diagnostic (`E1`) on Dec 15 instead of Dec 19 would have immediately revealed that **`~85%` (`-4.32%` of `-5.11%`) of the gap to `0.00916` came from pure-physics morning lead + zero-floor HWS dispatch**, giving 4 extra days to stabilize V6/V7 calmly.
3. **DEV-to-Holdout Safety Gate Asymmetry (`D1` Allowing `28–65` `>5K` Steps on DEV While `G4/F1b` Required `0` on Holdout):** Because `D1` tolerated dozens of Day-0/Monday cold-start `>5 K` steps on `b2_fairbanks_m15k` during Stage 5A and Stage 6A, V5 and V6 sailed past DEV gates (`PASS D1–D6`) with unfixed Day-0 `sc = 1.0` starvation and mid-preheat chatter, burning **two sealed fresh holdout banks (`fresh_v5-24` and `fresh_v6-24`)** on predictable cold-morning tail breaches (`fairbanks_1` and `fbx_jan10`). DEV stress gates must always be *at least as strict* on failure modes as holdout promotion gates (as V7 finally enforced with `D1 <= 10` -> `0` and `D2` oscillation = `0`).
4. **Multi-Knob Over-Correction Under Deadline Pressure (`V7 R1`):** Simultaneously adding `low_anc`, `0.25 K` cold arrival tolerance, Day-8 Monday->weekday scale copy, `sc_floor = 1.0`, `4 K` `gap_gate`, and unconditional preheat latching in `V7 R1` crushed `wK` to `2.91 K` (`0 >5K`) at the cost of `+1.09%` over-preheating drag vs `V6b` (`-4.00%` vs `-5.09%`, failing `D3`/`D7`) and zero-hysteresis night-flush chatter (`D2`), consuming the single pre-holdout bugfix round (`7A-R2`) inside the final 36 hours.

---

## 2. The `5 °C` Safety Gate Dilemma — Did Our Own Rule Help Us or Trap Us?

### 2.1 Why V2/V3 Passed While V4, V5, and V6 (`57/57` Wins, Fewer Total `>5 K` Steps) Were Blocked

- **V2 and V3 were NOT globally `>5 K`-free controllers:** On `b2_fairbanks_m15k`, V3 logs `99` `>5 K` steps (`8.06 K`); on `nofp/fairbanks_2`, V3 logs `0.673% >5 K` (`6.87 K`); on `fresh_v5-24`, V3 logs `576` `>5 K` steps (more than V5's `512`!); and on `fresh_v6-24`, V3 logs **`52` `>5 K` steps (more than V6's `35`!)**.
- V2 (`wK = 4.91 K`) and V3 (`wK = 4.56 K`) passed `G4` (`0.000% >5K`) on `pooled-33` (`conf-15 + audit-18`) because `building_train_1/fairbanks_1` happened to sit *just* below `5.000 K` under V3's **chronic morning over-preheating (`29%–32%` of total MAE)** plus V3's **`+1.06 K` optimistic `AreaTret`/`305 K` sensor-echo bias**. Moreover, V3 actually *failed* `G5` (`dWK = +0.675 K > +0.500 K` on `building_audit_3/fairbanks_3` in `reports/holdout/v3_stage3e/summary.md`) and was promoted via an explicit owner waiver before zero-waiver discipline was locked for V4–V7.
- When V4/V5 removed the optimistic sensor bias (and V6 replaced chronic over-preheating with adaptive `sc = 1.0` Day-0 lead), `building_train_1/fairbanks_1` crossed `4.56 K -> 5.62 K` (V4) / `5.73 K` (V5) / `7.05 K` (V6), and `building_fresh_v6_5/fbx_jan10` crossed `4.36 K -> 8.03 K` (`35` steps) in V6—triggering `G4/G5` and `F1b/F1c` vetoes despite V6 reducing total `fresh_v6-24` `>5 K` steps (`52 -> 35`) and winning **`57/57` unseen holdout scenarios (`-6.02%` and `-5.01%`)**.

### 2.2 Exact Quantitative Audit Against Kaggle's True Objective (`MAE`)

In `base_setpoint_energy_carbon_reward.py:109-116`, per-step reward is $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$, and Kaggle scores $\text{MAE} = \frac{1}{30}\sum_{s=1}^{30} |\bar{r}_s|$ with **zero disqualification** at `5.0 K`. Crucially, at $d = 5.0\text{ K}$ the comfort penalty has a verified **non-convex $C^0$ marginal slope drop from `0.20 /K` down to `0.00 /K`**, staying *flatter* than the linear `[0, 5 K]` slope until **`7.50 K`**!

Quantifying the exact MAE cost of a minor tail excursion:
- Even if `10%` of occupied headcount sits at **`5.10 K` for `5` steps** in `1` of `30` test scenarios (`p_t` impact $\approx 0.10 \times 1.01 = 0.101$, weighted by `0.6` $\to 0.061$/step), the episode MAE increase is:
  $$\Delta |\bar{r}_s| \approx \frac{5 \times 0.061}{8,640} = 3.5 \times 10^{-5} \quad \Longrightarrow \quad \Delta \text{LB}_{30} \approx \frac{3.5 \times 10^{-5}}{30} \approx +1.2 \times 10^{-6}\;(+0.012\%).$$
- Compare **`+0.012%`** against V6/V7's **`-5.0%` to `-6.0%` (`-500` to `-600` $\times 10^{-6}$ LB points)** energy reduction across all scenarios: **the energy gain is `~400×` larger than a 5-step `5.1 K` tail blip!** Indeed, even on `fbx_jan10` (`35` steps up to `8.03 K`) and `fairbanks_1` (`0.506% >5K` up to `7.05 K`), **V6 beat V3 on total scenario MAE by `-4.37%` and `-5.06%` respectively**.

### 2.3 Verdict 1 — Was Blocking V6 (`074d6bede30ca821`) the Right Call?

- **YES — blocking V6 was the right decision, because V6's `8.03 K` / `7.05 K` breaches exposed a genuine closed-loop dynamical instability (`|λ_max| = 1.89–2.72`), NOT a benign `5.1 K` calibration blip.**
- Submitting an adaptive dual-control observer whose gain floor (`0.25–0.35 × gain0`) violates the Nyquist stability boundary ($K_{\text{crit}} = 1.341$) and bifurcates across CPU SIMD architectures (`4.71 K` on x86_64 vs `8.60 K` afternoon blow-up on ARM64) would have carried severe unbounded quadratic risk (`10–18 K` occupied afternoon limit cycles) on unseen private-test geometries.
- **However, our gate *formulation* (`0.000% >5K` hard L-infinity veto per scenario) was structurally mis-calibrated for an L1/MAE competition:** a metric-aligned safety gate would enforce **(i) zero Nyquist limit-cycle oscillations**, **(ii) `total_gt5k_steps <= V3_total_gt5k` across the bank**, and **(iii) quadratic comfort-tail MAE contribution `<= 0.15%` (or `wK <= 6.0 K` on extreme `-30 °C` Day-0 cold starts)** rather than vetoing a `-6.02%` (`57/57`) controller over a localized Day-0 preheat lag.

### 2.4 Verdict 2 — What If V7 Wins `57/57` by `-4.5%..-5.5%`, Kills the Nyquist Cliff, and Has `<= 5` Steps at `5.1 K` on `1/57` Arctic Scenario?

We must separate **pure Kaggle LB expected value** from **total project prize expected value (`Main LB + Round 2 Paper Track`)**:

1. **Pure Kaggle Hidden-Test Expected Score Analysis:**
   - Because Kaggle evaluates the **best of 2 final submissions** and Slot B can hold `Locked V3 (0.01000)` (retiring strictly dominated `V2 0.01013`), pairing **`{Slot A: Schur-Stable V7, Slot B: V3}`** strictly dominates `{V3, V2}` in expected Kaggle LB score (`~0.00945–0.00955` vs `0.01000`, `>4×` V3's gain over V2, zero downside below `0.01000`).
2. **Total Dollar Expected Value & Scientific Integrity Analysis (The Decisive Supervision Call):**
   - Look at the Main LB payout table (`1,156` teams): **`$25,000` is paid ONLY to Top 8 (`#1 = 0.00814`, `Top 1% (#11) = 0.00854`)**. Jumping ~320 ranks from `#757 (0.01000)` to `~#430 (0.00948)` pays **`$0.00` in Main LB prize money** (`P(Top 8 | LB ≈ 0.00948) = 0`).
   - Conversely, the **`$10,000` Round 2 OpenReview Paper Track (`12` prizes: `$3,000 / $1,750 / $750 / 9 × $500`)** has **no minimum LB rank** and judges scientific rigor, honesty, and generalizable BEM/control contributions.
   - `reports/v7_preregistration.md:12,123,138` explicitly pre-registered **"ZERO Relaxation, ZERO Waivers"** after six touches on `pooled-33` and two spent fresh banks (`fresh_v5-24`, `fresh_v6-24`). Granting an *ad-hoc post-holdout* waiver after inspecting Stage 7B results would compromise the paper's centerpiece methodological claim (*zero-waiver pre-registered control engineering across cryptographically sealed fresh banks*).
   - **Actionable Rule:**
     - Note first that `V7 R1` already achieved **`0 >5K` across all `35/35` DEV+NoFP episodes (`max wK = 2.91 K`)** and `7A-R2` local checks hit `0 >5K` (`wK = 3.22–3.60 K` on `b2_fairbanks_m15k` / `nofp/fairbanks_2`), so **V7 has a high probability of passing `0.000% >5K` (`F1b/F1c/G4/G5`) outright with zero conflict!**
     - **If V7 passes all 10 Stage 7B gates:** Submit V7 once, lock **`{Slot A: V7, Slot B: V3 59971136}`**, and enjoy both `~0.00948` LB and 100% zero-waiver integrity.
     - **If V7 fails Stage 7B solely on `<= 5` steps at `5.1 K`:** **HOLD THE ZERO-WAIVER LINE (`NO_V7_SUBMISSION` on Kaggle, keeping `{V3, V2}` locked)**, and make that exact tension—*tenant SLA L-infinity comfort guarantees (`0.000% >5K`) vs competition L1 energy MAE (`-5%` across `57/57` episodes)*—a headline section and Pareto table in our Round 2 OpenReview paper! Trading `$0` of Main-LB EV to preserve unimpeachable scientific governance for a `$10,000` peer-reviewed prize track is a clear dominant strategy.

---

## 3. Unified Preservation Audit (`V1 -> V7`) — Should Anything Be Recovered?

### 3.1 Direct Code Verification of `src/sb_ctrl_v7/` Against Frozen `V2`, `V3`, `V4`, `V5`, `V6`

Direct line-by-line inspection of `src/sb_ctrl_v7/{switched_mpc_v11.py,observer_v7.py,lead_tuner_v7.py,plant_solver_v7.py}` confirms that **all primary structural upgrades from V1–V7 ARE cleanly unified** in one modular ~`2,100`-line package:
- **V1/V2 Core:** 2R2C air+slab physics, causal diurnal OAT lead factor (`observer_v7.py:590`), zero-FP Boiler vs ASHP plant detector (`observer_v7.py:658`), outdoor-air economizer, Day-0-calibrated empty-building/holiday shutoff (`observer_v7.py:695`, confirming empty in `15 min` warm / `30 min` cold!), joint `(P, SAT, Rec)` optimization.
- **V3 Core:** Shared-wall neighbor conduction (`use_neighbors=True, nb_kw=3.0`, `observer_v7.py:229-230`), `18:55` unscored last-step release (`eos_skip_steps=1`, `lead_tuner_v7.py:306-311`), tight `0.06 K` cold margin.
- **V4 Core:** Exact `T_sa` supply-air physics (eliminating V2/V3's `305 K` echo bug natively in `plant_solver_v7.py:285`), deterministic 1-pass `FlowTret` fixed point (`plant_solver_v7.py:431-447`), Day-0 `06:00` zero-occupancy calibration (`observer_v7.py:703-706`).
- **V5 Core:** Smooth `C^1` quadratic `>5 K` cliff barrier (`cliff_knee_k=3.5, cliff_quad_w=60_000`, `plant_solver_v7.py:258-264`) + `must_run` anti-shutoff guard (`plant_solver_v7.py:451-464`).
- **V6 Core:** Self-tuning per-AHU weekday/Monday (`lc ∈ {0,1}`) morning lead, `9×10×4` joint `(P, SAT, Rec)` grid, gated free night flush, zero-floor pump pressure (`dp_min`), demand-following HWS (`320/322/332/350 K`), `NoFP` coupled-slab invariant (`observer_v7.py:932-943`).
- **V7 Core:** Two-sided Schur-stable gain bounds (`[0.75, 1.35]` FP / `[0.55, 3.00]` NoFP at $\gamma_d = 0.50/0.40$), dimensionless Kelvin log-gain NLMS (`observer_v7.py:909-930`), bilateral P2+P4 oscillation damper (`observer_v7.py:820-893`), `06:05` `t_air_obs` arrival alignment (`lead_tuner_v7.py:297`), deep-cold heating-only latch (`< 268.15 K`, `> 3.0 K`) + smooth `C^0` area-scaled cold-start floor (`< 263.15 K`, `gap > 14 K`), `1.5 K` night-flush hysteresis (`plant_solver_v7.py:503`), and BLAS-free cross-platform determinism (`P4c`).

### 3.2 Quantitative Audit of the Unported `V2/V3/V4` Features on Top of V7

| Unported Feature (Verified Source Location) | Exact Difference vs `src/sb_ctrl_v7/` | Realistic Gain on Top of V7 (`%` MAE) | Tail / Safety Risk (`dWK`) | Supervision Recommendation |
|---|---|---:|---|---|
| **1. Afternoon Boiler `EdgeDrain` to `310 K` + Immediate `18:55` `310 K` Idle** (`switched_mpc_v8.py:1155-1192` vs `plant_solver_v7.py:139,599-612`) | `PlantSolverV7` holds cold boiler target at `320 K` for `heat_clock < 24` (**2 full hours past `19:00`**) and then idles at **`cold_hw_idle_k = 313.5 K`** instead of `310.0 K`, with zero `17:30–18:55` tank drain. | **`-0.08%` to `-0.22%`** on boiler eps (`~-0.05%` to `-0.14%` pooled; smaller than V4's `-0.21%` because V7 runs `320 K` demand-following HWS instead of V3's `336–342 K`, leaving ~`1/3` as much stranded `19:00` tank heat). | **Very Low (`0.00–0.05 K`)** if drain requires `max_h_def < 0.30 K` & `dp_cmd < 6 bar`; `0.00 K` risk for dropping idle to `310 K` at `18:55`. | **DO NOT TOUCH V7 NOW.** Test in post-`Dec 22` paper ablations. |
| **2. V3 `25–30 min` 2-Row Graph-2R2C EoD Coast-Down (`L2`/`L1`)** (`switched_mpc_v7.py:940-995` vs `lead_tuner_v7.py:306-311`) | V7 skips only `1` step (`18:55`, unscored due to 1-step lag); V3 compares `ALL-OFF` vs `best_ON` over final `25 min` (`n_left = 2..5` steps) when free-float `max_oob_off <= 0.80 K`. | **`-0.12%` to `-0.25%`** pooled (`-0.15%..-0.40%` on mild/heavy buildings; acts on `20 / 780 = 2.6%` of occupied steps). | **Low-Moderate (`+0.15–0.45 K` late-PM drift)** on Day-0 blind light-steel zones, well below `5.0 K` cliff. | **DO NOT TOUCH V7 NOW.** Test alongside `EdgeDrain` in post-`Dec 22` paper ablations. |
| **3. V3 Two-Stage Holiday Standby (`L5`)** (`switched_mpc_v7.py:1037-1055` vs `observer_v7.py:254-255,695-750`) | **Subtle Code Finding:** `ObserverV7` *already* shuts the building completely OFF within **`15 min` (warm) / `30 min` (cold)** of Day-0-calibrated `occ_est == 0`! V3 `L5`'s `-0.37%` beat *V2's slow Bayesian detector*, not V7's fast `15–30 min` detector. V3 `L5`'s `< -20 °C` polar holiday hold actually burns *more* holiday gas than V7's full shutoff + `unocc_off_hours >= 36 h` (`lc=1`) `8 h` preheat! | **`0.00%` to `-0.05%`** (effectively redundant with `ObserverV7._update_empty_building`; relaxing bands on low *non-zero* occupancy `N_t = 2` is unsafe under `0.6 / N_t`). | **Low-Negative** (`l5_cold_latch_k` adds polar holiday gas drag; partial-occupancy release risks `0.6 / N_t` spike). | **DO NOT RECOVER.** V7's exact zero-occupancy shutoff + `36 h` soak timer is cleaner. |
| *(Bonus)* **4. Multi-Step (`30–90 min`) Convex Preheat & Coast Rollout** (replacing `lead_tuner_v7.py:414-420` linear ramp) | Pontryagin-optimal exponential back-loaded morning preheat + multi-step afternoon mass discharge (mid-day 12h ADMM is unnecessary since TOU arbitrage was falsified). | **`-0.25%` to `-0.55%`** additional beyond `EoD Coast` (mostly cutting early-morning high-$\Delta T$ preheat loss). | **Moderate** if coil saturation or slab `mass_rate` mismatch is under-estimated in `-30 °C` weather. | **DO NOT TOUCH V7 NOW.** Document in paper's theoretical headroom & future-work section. |

- **Crisp Verdict:** **Keep `src/sb_ctrl_v7/` (`5d0a5de398e440c6`) 100% frozen for the `Dec 22 23:59 UTC` cutoff.** Re-opening code now for a combined `~-0.20%..-0.35%` micro-gain (`EdgeDrain + 25m EoD Coast`) breaks pre-registration lock `5d0a5de398e440c6`, jeopardizes the 29-hour hard stop, and yields `$0` Main-LB prize difference. Instead, run a clean 2-factor DEV ablation (`V7 + EdgeDrain + EoDCoast`) on `Dec 23–25` strictly for the Round 2 paper's headroom table.

---

## 4. Energy-Efficiency Bottleneck Map — Where Are the Real Remaining Gains (`0.0094 -> 0.0085`)?

### 4.1 Direct Answer to the Owner's Core Energy Question

> *"Since our goal is energy efficiency, what specific energy-consuming subsystem or time window should be attacked next if we want further legitimate efficiency gains?"*

After V6/V7 slashed morning preconditioning waste (`U_pre`), **`65%–94%` of all remaining loss occurs during occupied hours (`06:00–19:00`)**, concentrated in **two specific physical sinks**:
1. **Occupied-Hour Conditioning of Empty Rooms (`06:00–09:00` Arrival Stagger & `13:00–19:00` Departure Tail, Especially `15:30–18:55`):** `tier1_summary.md` proves **`38.4%–39.6%` of zones are empty during `06:00–09:00` and `42.4%–45.3%` are empty during `13:00–19:00`**, while `< 2.9%` of whole-AHUs are empty—so only **per-zone VAV setpoint/damper shading + `18:15–18:55` slab thermal coast-down** can harvest this (`-3.70%` lag-honest PM-only oracle; up to `-6.5%..-13.6%` full AM+PM oracle).
2. **Minimum-Ventilation (`30%` Outdoor Air + `10%` VAV Damper Floor) Reheat Parasitics in Heating/Mild Climates (`06:00–18:50`):** Even with `P_stat = 200 Pa` and `recirc = 0.70`, every active AHU ingests `30%` cold outdoor air with no central heating coil, forcing VAV boxes at their `10%` damper minimum (`57.8%` of zone-steps on `fairbanks_8`) to continuously burn gas/electricity reheating over-ventilated rooms (`63.7 kW` continuous gas on `fairbanks_8`).

### 4.2 Full Quantitative Decomposition of the Leaderboard Gap (`~0.00945 -> 0.00814`)

#### (a) Strictly Legal, Unfalsified Energy Levers Available Inside `sbsim` (Ranked 1–5)

1. **Cliff-Safe Statistical Per-Zone Expected-Regret Shading (`Poisson-Binomial / Survival-Prior Bounded Soft Release`, `-0.8%` to `-2.2%` overall; `-1.8%` to `-5.4%` on Mild/Swing):**
   - *Why `OptSplitV4` (`0.00916`) beats `V6b` (`~0.00945`) on Mild (`-8.51%` vs `-6.65%`) while our `R7/R7b` Tomography failed (`+0.4%..+6.0%`):* `R7/R7b` attempted **binary `12 K` setback release**, where a `1%–5%` FPR detonates `0.6 / N_t`. Using observed building headcount fraction $p_t = N_t / N_{\max}$ + time-of-day departure hazard + smooth zone thermal-innovation priors to relax zone comfort targets by a **strictly bounded `0.3–1.2 K` soft offset** (so a `5.0 K` cliff breach is mathematically impossible even at `100%` classification error!) captures the bulk of `OptSplitV4`'s `-0.8%` `dev_29` advantage (`-3.3%..-5.4%` on `denver_6`, `shift_sched`, `atlanta_3`) safely.
2. **Convex Multi-Step (`30–90 min`) Back-Loaded Preheat & End-of-Day Slab Coast-Down (`-0.4%` to `-0.9%` overall):**
   - Replacing V7's linear preheat ramp (`lead_tuner_v7.py:414-420`, which warms air hours early and pays extra $\Delta T$ envelope heat loss) with a Pontryagin-optimal exponentially back-loaded trajectory (`-0.25%..-0.55%`) plus `25–35 min` Graph-2R2C afternoon slab discharge (`-0.15%..-0.35%`).
3. **Online Nocturnal Free-Decay System Identification of `(UA_ext, G_mass, C_mass)` (`-0.2%` to `-0.5%` overall; `-1.0%` to `-1.8%` on Heavy Masonry / Light Steel):**
   - V7 fixes `cold_mass_w_per_m2k = 12.45` and `cold_mass_rate = 0.026` across all 4 wall/slab material archetypes (`observer_v7.py:233-236`), explaining why V6/V7 gains `-6%..-18%` on medium buildings vs only `-0.84%..-2.02%` on `v2_cold_heavy_m15k` and `proc_heavy/fairbanks_m15k`. Fitting the 2-exponential passive RC decay during zero-HVAC night windows (`19:30–02:00`, Nights 0–2) identifies hidden `materials.py` slab mass without closed-loop adaptive gain instability.
4. **Multi-Zone Coupled VAV Damper & Return-Air (`T_ret`) Co-Optimization on Shared AHUs (`-0.2%` to `-0.5%` overall):**
   - Co-optimizing dampers across zones on the same AHU to raise `T_ret` (`FlowTret`) using warm interior core zones during heating and running slightly warmer `SAT` (`+0.5..+1.5 K`) with wider dampers in dry cooling to stop sub-cooling `10%`-damper sibling rooms.
5. **Boiler Afternoon `EdgeDrain` (`310 K`), Immediate `18:55` `310 K` Standby & Continuous `(T_hw, dp)` KKT Dispatch (`-0.15%` to `-0.35%` overall):**
   - Eliminating the 2-hour post-`19:00` `320 K` hold, `313.5 -> 310.0 K` cold idle gap, and stranded `17:30–18:50` tank heat.

> **Combined Legitimate Generalizable Physics + Causal Statistics Ceiling:** Adding levers `1–5` (`-1.8%` to `-4.4%` cumulative, accounting for sub-additivity) onto V6/V7 (`~0.00945`) places the **true clean closed-loop optimum at `~0.00900 – 0.00925` (`Top 10%–20%` LB), or `~0.00885 – 0.00900` (`Top 5%–10%`) with aggressive Bayesian soft occupancy shading**.

#### (b) Hard Thermodynamic & Actuator Floors Inside `sbsim`

- Across dominant scenarios (`fairbanks_8`, `phoenix_6`, `singapore_4` = `64%` of `tune_fast-6` weight), occupied control already sits at **`P_stat = 200 Pa`**, **`recirc = 0.70` (`30%` mandatory OA)**, **`fight = 0`**, and `24%–58%` of dampers at `0.10`. Even an **omniscient future-knowing occupancy + weather oracle (`L1b_OmniDep` / `L5_Clairvoyance`)** lands around **`~0.00885–0.00900` equivalent LB** under honest thermal billing because conditioning `30%` mandatory `-30 °C` or `+42 °C` outdoor air plus envelope conduction requires irreducible physical work.

#### (c) What Separates `~0.0089` (Clean Oracle Ceiling) from `#1 = 0.00814` / `Top 1% = 0.00854`?

1. **Known Simulator Billing/Physics Quirks (Strictly Off-Limits Under Our Anti-Reward-Hacking Charter):**
   - **`air_source_heat_pump.py` `180 kW` Unbilled-Heat Plateau:** `tier1_summary.md` verified that even unoptimized V3 incidentally crossed `180 kW` on `755` steps (`8,619 kWh` unbilled vs `31,102 kWh` billed on `v2_ashp_fairbanks`). Any unconstrained RL, evolutionary, or black-box trajectory optimizer trained directly on `sbsim` rewards automatically discovers **synchronized high-power reheat pulsing (`> 180 kW` bursts alternating with `0 kW` steps)** on ASHP buildings, artificially cutting billed heating energy by `40%–70%`.
   - **Test-Distribution / Occupancy-Generator Overfitting:** Exploiting fixed `RandomState(17321)` arrival/departure draws or tuning scenario-specific priors via months of daily public-LB probing.
2. **Intentional Single-Outlier Comfort Shedding Under High Building Headcount (`N_t >> 1`) & the `5.0–7.5 K` Slope Drop:**
   - At midday peak (`N_t = 150` occupants), `1` occupant's marginal comfort slope (`0.6 × 0.20 / 150 = 0.0008 /K`, dropping toward `0.0000 /K` just above `5.0 K`!) can be *smaller* than the normalized plant energy+carbon cost of boosting whole-building `dp` to `20 bar` and `T_hw` to `350 K` for one starved corner zone—an arbitrage real building operators would never allow, which our paper should highlight explicitly.

---

## 5. Strategic Supervision Roadmap (`Dec 21 19:00 UTC -> Jan 15 23:59 UTC`)

### 5.1 Exact Decision Tree for the Final ~29 Hours (`Now -> 2026-12-22 23:59 UTC`)

```
[NOW: Stage 7A-R2 (V7_HASH = 5d0a5de398e440c6) Running on Detached GCE c2d-highcpu-32]
   │
   ├──► IF ALL 3 Candidates (V7a, V7b, V7c) FAIL ANY Gate in D1–D7:
   │       • HARD STOP on controller code & Kaggle submissions (Zero 7A-R3, Zero V8).
   │       • Confirm GCE VM self-deleted (0 active VMs).
   │       • Permanently lock Kaggle 2-slot portfolio: {Locked V3 59971136 (0.01000), Locked V2 59272988 (0.01013)}.
   │       • Pivot 100% to Round 2 Paper Track (keep fresh_v7-24 untouched until single frozen paper benchmark run).
   │
   └──► IF >= 1 Candidate PASSES ALL Gates D1–D7 (<= Dec 22 12:00 UTC):
           • Deterministically pick SINGLE winner via pre-registered rule (lowest dev_29 MAE; 0.15% tie-break on max wK).
           • Lock winner SHA-256 & launch Stage 7B One-Shot Dual Holdout on Speed HPC (81 tasks, <= 29/32 CPUs via _cpu_cap.sh).
           │
           ├──► IF Single Winner PASSES ALL 10 Gates (F1a–F1d on fresh_v7-24 AND G1–G6 on pooled-33):
           │       1. Package isolated offline submissions/sub_v7_slotA_stable_physics_mpc.{py,ipynb} (internet=False).
           │       2. Pass full 8,641-step Boiler + ASHP local gateway parity (< 10 ms/step, 0 NaNs/clips).
           │       3. Push SINGLE Kaggle submission before Dec 22 23:59 UTC.
           │       4. Lock upgraded 2-slot Kaggle portfolio: {Slot A: V7 (~0.00945), Slot B: Locked V3 59971136 (0.01000)}.
           │       5. Pivot 100% to Round 2 Paper Track on Dec 23 00:00 UTC.
           │
           └──► IF Single Winner FAILS ANY Gate in F1a–F1d / G1–G6 OR Misses Dec 22 23:59 UTC:
                   • Enforce ZERO post-holdout waivers -> NO_V7_SUBMISSION.
                   • Permanently lock {Locked V3 59971136, Locked V2 59272988} on Kaggle.
                   • Disclose full Stage 7B fresh_v7-24 & pooled-33 results transparently in the Round 2 paper.
```

### 5.2 Framing `V1 -> V7` Into a Prize-Winning `$10,000` Round 2 OpenReview Paper (`Dec 23 – Jan 15`)

- **Winning Thesis (Differentiating From ~162 Round 1 Papers):** Do **not** frame the paper as a leaderboard-chasing diary. Frame it as a **rigorous control-theoretic and building-physics benchmark treatise**:
  > *"When Better Models Fail Closed-Loop Buildings: Exact-Parity Falsification, Accuracy-Induced Tail Inversion, and Schur-Stable Adaptive MPC Across Unseen Smart Buildings."*
- **Four Pillar Contributions Reviewers Will Reward:**
  1. **Exact (`0.000000%` NMBE) Closed-Loop Falsification & Loss Census:** Quantifying why `92%–99.6%` of loss is energy+carbon (`62%–93%` occupied, `6%–32%` morning preheat, `38%–45%` empty rooms), why five popular heuristics (heating/cooling PWM, TOU mechanical pre-cool, zero-margin weights, and `99.2%`-precision causal thermal tomography under `0.6 / N_t`) fail in closed loop, and where honest thermodynamic oracle bounds (`~0.0089`) end versus simulator billing anomalies (`180 kW` ASHP plateau).
  2. **Accuracy-Induced Tail Inversion (`V3 -> V4 -> V5`):** Formalizing and proving empirically how removing optimistic state-estimation bias (`AreaTret` / `305 K` echo) worsens tail excursions (`2×` `>5 K` steps) under myopic 1-step hybrid switching, and how multi-step `BellmanGuard` / `must_run` restores monotonic safety.
  3. **Hardware-Triggered Nyquist Limit Cycles & Provably Schur-Stable Blind-Transfer MPC (`V6 -> V7`):** Exact 6-state eigenvalue proof ($K_{\text{crit}} = 1.341$, Period-`3.58` oscillation), demonstration that `57/57` aggregate MAE wins on Linux x86_64 masked an `8.60 K` ARM64 afternoon limit cycle, universal air-capacitance proof (`3,618 J/(m²·K)`), two-sided Schur-stable Kelvin log-gain NLMS + `NoFP` coupled-slab invariant (`-5.12%` blind transfer at `~3.8 ms/step`).
  4. **Gold-Standard Pre-Registered Reproducibility Protocol:** Full disclosure of longitudinal (`k = 6` touches) vs three single-use cryptographically locked fresh procedural building banks (`fresh_v5-24`, `fresh_v6-24`, `fresh_v7-24`), including the exact L-infinity tenant-safety (`0.000% >5K`) vs L1 competition-MAE Pareto tradeoff.

- **Top 3 Highest-Impact Figures & Tables to Generate Post-`Dec 22` (`Dec 23–29`, DEV + Frozen Benchmarks Only):**
  1. **Figure 1 — Closed-Loop Nyquist Bifurcation & Cross-Platform Stabilization (`V6` vs `V7`):** Left: 6-state eigenvalue root locus crossing the unit circle at $K_{\text{crit}} = 1.341$ ($\gamma_d = 0.85$) vs V7's Schur-stable invariant box $[0.75, 1.35]$ ($\gamma_d = 0.50$). Right: `nofp/building_train_2/fairbanks_2` (`room_8`, Day 29) showing x86_64 vs ARM64 BLAS tie-break triggering a 1-step LMS crash (`0.423 -> 0.250`), `±39 kW` Period-4 oscillation, and `8.60 K` breach—eliminated to `0.01 K` in V7.
  2. **Figure 2 — Exact-Parity Energy Waterfall & Falsified-Heuristics Map:** Stacked subsystem loss breakdown (`Occupied Base`, `Empty-Zone Conditioning`, `Morning Preheat U_pre`, `Boiler Tank/Standby`, `Comfort`) across Cold Boiler, ASHP, Mild, Hot, and Blind `NoFP` from `Default PID (0.0579)` $\to$ `V1` $\to$ `V3` $\to$ `V6/V7` $\to$ `V7 + EdgeDrain/EoDCoast` (post-cutoff DEV ablation) $\to$ `OptSplitV4` $\to$ `Omniscient Zone Oracle`, alongside the red-zone inset of falsified levers (`+0.4%` to `+98%`).
  3. **Table 1 / Figure 3 — Complete Pre-Registered `V1 -> V7` Generalization & Safety Pareto Ledger:** Paired MAE deltas, win rates, `>5 K` step counts, peak excursions (`wK`), blind `NoFP` transfer deltas (`V3 +10.4%` vs `V6/V7 -5.1%`), and runtime (`ms/step`) across `dev_29`, `nofp_6`, `pooled-33`, and sealed `k=1` fresh banks (`fresh_v5-24`, `fresh_v6-24`, `fresh_v7-24`), transparently contrasting strict `0.000% >5K` SLA governance against raw Kaggle MAE.

- **23-Day Paper Execution Calendar (`Dec 23 – Jan 14`):**
  - **`Dec 23–25`:** Lock final frozen V7 artifacts; run strictly DEV-only post-cutoff ablations (`EdgeDrain + 310 K idle`, `25m EoD Coast`, and `(V, K)` analytical comfort-weight scaling) to complete the paper's headroom table.
  - **`Dec 26–29`:** Script-generate Figures 1–3 and LaTeX Tables 1–4 directly from verified JSON summaries (`0` manual copy-paste numbers).
  - **`Dec 30–Jan 06`:** Draft complete NeurIPS Workshop LaTeX paper + Reproducibility Appendix (cryptographic hashes, exact pre-registration timeline including V3's `dWK` waiver and V4–V7 zero-waiver decisions).
  - **`Jan 07–12`:** Run 3-persona adversarial review pass (Control Theory, Building Physics/ASHRAE, ML Evaluation) + camera-ready revision.
  - **`Jan 13–14`:** Upload complete PDF + supplementary code/hash manifest to OpenReview (`>= 36 h` ahead of `2027-01-15 23:59 UTC`).

### 5.3 Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block (Always Enforce)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, `building_fresh_*`, `fresh_v5_holdout`, `fresh_v6_holdout`, and `fresh_v7_holdout`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

---

## 6. Top 3 Strategic or Technical Blind Spots Across the Entire Project

1. **Blind Spot 1 — Universal Fixed `comfort_w_per_k = 30,000 W/K` Ignores Exact Building Dimension `(V, K)` Scaling and Real-Time `NUM_OCCUPANTS` (`N_t`) Dynamics:**
   - **What Went Unchallenged:** `PlantSolverV7` (`plant_solver_v7.py:126, 258-264`) prices 1 K of zone comfort miss at a universal constant **`30,000 W/K`** whether a building has `V = 20` zones on `K = 2` AHUs or `V = 90` zones on `K = 8` AHUs, and regardless of observed `NUM_OCCUPANTS` (`st.occ_est`, known at `lag = +1` with exact Day-0 zero calibration!). Yet in `sbsim`'s true reward, energy/carbon denominators scale linearly with **`K` (`MAX_ELEC_KW_PER_AHU`, `MAX_GAS_KW_PER_AHU`)** while expected per-zone comfort penalty scales with **`1 / V` (under uniform occupancy) or $\pi_{z,t} / N_t$ (under non-uniform departure priors)**—creating up to a **`3×–4×` comfort-to-energy shadow-price miscalibration** across building sizes and occupancy phases!
   - **Concrete Fix (Post-Cutoff Paper Ablation):** Derive the exact closed-form shadow price $\lambda_{\text{comf}}(V, K, p_e, p_g)$ directly from `sbsim`'s reward Jacobian and evaluate bounded (`<= 0.8 K`) `N_t / N_{\max}`-weighted afternoon soft margin shading on DEV for the paper's theoretical ceiling table.

2. **Blind Spot 2 — Hardcoding Passive Slab Parameters (`cold_mass_w_per_m2k = 12.45`, `cold_mass_rate = 0.026`) Across Heavy Masonry, Curtain Wall & Light Steel:**
   - **What Went Unchallenged:** While we proved room *air* capacitance is universal (`3,618 J/(m²·K)`) and bounded `gain` tightly (`[0.75, 1.35]`), the **6 hidden `materials.py` scalars** actually vary **slab capacitance (`C_mass`), air-slab coupling (`G_mass`), and exterior `UA_ext` by `3×–5×`**. Fixing `mass_rate = 0.026` across all constructions explains why V6/V7 achieves `-6%..-18%` on medium-mass buildings but only **`-0.84%` to `-2.02%` on `v2_cold_heavy_m15k` and `proc_heavy/fairbanks_m15k`**: overnight, `t_mass_now` decays at the wrong time constant, biasing morning preheat lead and forcing `load` to absorb unmodeled slab dynamics with a 1-step lag.
   - **Concrete Fix (Post-Cutoff Paper Analysis):** Demonstrate offline nocturnal free-decay RC identification (`19:30–02:00` zero-input decay on Nights 0–2) on `dev_29` to show how passive envelope/slab identification closes the heavy-masonry gap *without* reopening daytime closed-loop observer stability risk.

3. **Blind Spot 3 — L1 Metric vs L-Infinity Gate Misalignment + Under-Utilized 2-Slot Kaggle Portfolio (`{V3, V2}`):**
   - **What Went Unchallenged:** We evaluated an L1/MAE optimizer using an asymmetric per-scenario L-infinity holdout veto (`0.000% >5K` on `G4/F1b`, despite `sbsim`'s marginal comfort slope *dropping* from `0.20 -> 0.00 /K` between `5.0 K` and `7.5 K`!), failed to mirror that `0 >5K` requirement in DEV `D1` until V7 (burning two fresh holdout banks), and left strictly dominated `V2 (0.01013)` sitting in Kaggle Slot B instead of viewing Kaggle's `best-of-2` rule as a `{High-Upside V7, Safe-Anchor V3}` portfolio.
   - **Concrete Fix:** Keep V7's pre-registered gates frozen through `Dec 22 23:59 UTC` (protecting `$10,000` Paper Track integrity; if V7 passes `7B`, immediately upgrade to `{V7, V3}`), and turn this exact insight into a dedicated **Deployment SLA (`L_∞` comfort guarantee) vs Competition Metric (`L_1` energy MAE) Pareto Analysis** in the Round 2 paper—turning our conservative governance record into a compelling real-world engineering contribution.
