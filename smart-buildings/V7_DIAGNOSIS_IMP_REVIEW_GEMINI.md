# Version 7 (`v11_stable_physics_mpc`) Diagnosis, Control-Stability & Architecture IMP Audit

- **Reviewer Role:** Independent Principal Control Theorist, Building-Energy-Modeling (BEM) Physicist & Kaggle Competition Auditor
- **Audit Mode:** Strictly Read-Only Code, Eigenvalue & DEV-Artifact Audit (zero edits to `src/`, `scripts/`, `reports/`, `submissions/`, `PROJECT_BOARD.md`, `Prompt/`, or `data/raw/`; zero holdout steps or trajectories touched; zero SSH/SLURM/GCE jobs launched)
- **Decision Point:** `2026-12-20 18:00 UTC` (`54 hours` to Hard Stop `2026-12-22 23:59 UTC`; Round 2 Paper Track `Dec 23 – Jan 14`)
- **Audited Frozen Baseline:** `src/sb_ctrl_v6/` (`V6_HASH = 074d6bede30ca821`), `reports/v7_diag/{ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md,v6_cold_morning_dev_trace.json,p4_osc_results.json,v7_dev_ablations.json}`, `reports/v6_stage6a_r3/stage6a_summary.md`, `reports/holdout/v6_stage6b/summary.md`, `reports/v6_preregistration.md`, `data/raw/smart_buildings/smart_control/utils/materials.py`, and `src/sb_ctrl/policies/switched_mpc.py:237-392`.

---

## 1. Verdict & Strategic Go/No-Go Check (`54 Hours Left -> Dec 22 23:59 UTC`)

### Verdict: **`REVISE_V7_DESIGN_FIRST`**

**Do NOT abort V7**, and **do NOT code `src/sb_ctrl_v7/` from the current draft plan as written.**

### Why Not `ABORT_V7_PIVOT_PAPER`?
1. **The pure-physics signal is overwhelming and already holdout-validated:** Frozen `V6b_PerAhuLead` won **`57/57` (100%)** unseen scenarios in Stage 6B (`fresh_v6-24`: **`-6.02%`**, `24/24` wins, `35` vs V3 `52` total `>5 K` steps; `longitudinal-33`: **`-5.01%`**, `33/33` wins across all 6 climates `-2.19%..-10.77%`), projecting **`~0.0094–0.0095` Public LB** vs locked V3 `0.01000`.
2. **Failure is strictly concentrated in tail/stability mechanics, not the core solver:** Both Stage 6B gate failures (`building_fresh_v6_5/fbx_jan10` `8.031 K` / `35 >5 K`; `building_train_1/fairbanks_1` `7.051 K` / `0.506% >5 K`) still beat V3 MAE by `-4.37%` and `-5.06%`.
3. **Compute & calendar ROI are asymmetric:** Full Stage 7A on detached GCE (`c2d-highcpu-32`, ~35–40 min) + one-shot Stage 7B on Speed HPC (`<= 29/32` CPUs, ~45 min) consumes **< 2 hours of compute** inside a **54-hour window**, leaving 100% of the 23-day `$10,000` Round 2 OpenReview Paper Track (`Dec 23 – Jan 14`) completely intact.

### Why `REVISE_V7_DESIGN_FIRST` (Not `GO_V7_CLEAN_CYCLE`)?
Our read-only source-code audit and exact 6-state closed-loop eigenvalue verification uncovered **six concrete defects**—three hidden bugs in `src/sb_ctrl_v6/` that the DEV forensic report missed, and three fatal flaws inside the drafted `P1 / P2 / P3` specification—that **can still cause a `>5.0 K` breach on `fresh_v7-24` or `longitudinal-33`**:

1. **Draft `P1` is STILL mathematically unstable in both FP (light-slab) and NoFP (small-room) regimes, AND its `|err| > 2.0 K` gain freeze creates a permanent limit-cycle trap** (`|λ| = 1.13–1.14` in FP low-slab at `g_lo = 0.65`, `γ_d = 0.50`; `|λ| = 1.41–1.89` at initialization for `25–40 m²` NoFP rooms; plus an **undiscovered Period-2 flip bifurcation** `|λ| = 1.11–1.23` at `γ_d = 0.85` when `g_hat > g_true`, to which an `err_t * err_{t-2} < 0` damper is 100% blind!).
2. **Draft `P1`'s `drive_ref = 25 * A` omits `(1 + g * G_tot)^2` in the denominator**, leaving a `~2×` area-dependent gain-step bias (`9.0%` at `30 m²` vs `4.8%` at `300 m²`). Exact dimensionless Kelvin log-gain NLMS is 100% invariant.
3. **Undiscovered Bug 4 (`lead_tuner_v6.py:242`) — 1-Step Lag Corruption of Arrival-Scale Learning:** `_update_arrival_scales` passes `st.t_air_now` (`06:05` post-heating nowcast, `+0.5–1.5 K` warmer) instead of `st.t_air_obs` (the actual scored `06:00` arrival temperature!). In `v6_cold_morning_dev_trace.json`, this actively **SHRANK `sc`** on **`11/19` (`V6b`) / `12/19` (`V6a`) mornings of `v2_cold_heavy_m15k`** despite arriving `0.28–0.77 K` late, and shrank `sc` on `proc_curtain/fairbanks_cold` when **`0.745 K` late**.
4. **Undiscovered Bug 5 (`lead_tuner_v6.py:313` + `plant_solver_v6.py:385-439, 545-560`) — Asymmetric-AHU Early-Preheat Self-Shutoff & Boiler `320 K` Starvation Under `8.0 h` Linear Ramp:** Stretching `cold_lead_max_h` to `8.0 h` makes the self-resetting ramp ask for only `+0.20–0.28 K/step`, yielding `cost_off < cost_on` on asymmetric `10–20`-zone AHUs (1 cold perimeter zone + 9–19 warm core zones) so `PlantSolverV6` overrides `P2`'s latch and outputs `run = 0` for hours while keeping `dp < 9 bar` (boiler stuck at `320 K` instead of `350 K`, which requires `12 steps = 1.0 h` to slew at `+2.5 K/step`).
5. **Draft `P3`'s Discontinuous Step-Function Cliff (`t_out < 268.15 K` & `gap_eff > 8.0 K`) Fails Cold-Snap-After-Mild-Week (`sc = 0.50`):** At `-23.1 °C` (`250 K`) and `gap_eff = 7.9 K` with `sc = 0.50`, draft `P3` collapses to **`0.50 h` (30 min)**, jumping `2.76×` discontinuously to `1.38 h` at `8.1 K`. At `-4.6 °C` (`268.5 K`) and `gap = 12.0 K`, it collapses to `0.50 h`.
6. **Draft `P2` Latch Reset Bug on `>= 16 h` Shifts + Cross-Platform `np.argmin(cost)` Degeneracy + Stale Bounds in `_configure_regime_params`:** All three are 2–5 line fixes that must be in `src/sb_ctrl_v7/` before Stage 7A.

### Mandatory Edits Required Before Coding `src/sb_ctrl_v7/`
Apply all **6 Mandatory Edits (M1–M6)** specified in Section 3 below, freeze `fresh_v7-24` + `reports/v7_preregistration.md` with tightened Stage 7A gates (`D1, D2, D2b`), and then execute a single bounded Stage 7A (GCE) -> one-shot Stage 7B (Speed HPC) cycle.

---

## 2. Forensic Audit of Our Three Root Causes — What Did We Miss?

### 2.1 Verification of Root Cause 1 (Period-4 Nyquist Limit Cycle) — Correct Core, Incomplete Stability Map

We independently built the exact 6-state linearized closed-loop matrix for `ObserverV6` (`observer_v6.py:718-784`) + `PlantSolverV6` (`plant_solver_v6.py:282`) on state $s_t = [x_t, x_{t-1}, x_{t-2}, u_{t-1}, u_{t-2}, L_{t-1}]^\top$.

**Finding 1A — Exact reproduction AND missing second bifurcation:**
With $a_t = a_m = 0.88$, our eigenvalues reproduce Report Table 2 to 3 decimal places, **but also expose an undocumented lower stability boundary ($K_{\text{crit,lo}} < 1$, Period-2 flip bifurcation $\lambda < -1$)**:

| $\gamma_d$ | $K_{\text{crit,hi}}$ ($a=0.88$, Period-4) | Period (steps) | **$K_{\text{crit,lo}}$ ($a=0.88$, Period-2 — MISSED!)** | Unstable $\hat{g}/g_{\text{true}}$ Upper Ceiling |
|---:|---:|---:|---:|---:|
| **`0.85` (V6 Cold)** | `1.341` | `3.58` | **`0.704`** | **`> 1.420`** |
| `0.65` | `1.433` | `3.72` | `0.596` | `> 1.678` |
| **`0.50` (V6 Warm)** | **`1.530`** | `3.83` | **`0.487`** | **`> 2.053`** |
| `0.35` | `1.664` | `3.91` | `0.343` | `> 2.915` |

**Finding 1B — Crucial physics correction: $a \approx 0.88$ is NOT the physical operating point; the true bifurcation parameter is $r = b_{\text{true}} / b_{\text{model}}$:**
In `ObserverV6`, `gain0 * coupling0 = (300 / 3890) * 12.45 = 0.960`, so $a_m = 1 / (1 + g_m G_m) \approx 0.51$ at idle and $0.33\text{–}0.42$ at high airflow (`g_air = 600–1300 W/K`), NOT `0.88`. By nondimensionalizing $v_t = b_m u_t$, $\tilde{L}_t = b_m L_t$, closed-loop stability depends strictly on $(a_t, a_m, r = b_t/b_m, \gamma_d)$, where:
$$r = \frac{b_{\text{true}}}{b_{\text{model}}} = \frac{g_{\text{true}} / (1 + g_{\text{true}} G_{\text{true}})}{\hat{g} / (1 + \hat{g} \hat{G})}.$$
Evaluating exact eigenvalues across physical `(U, C)` constructions (`materials.py`: `interior_mass_cv_density` spans `4×`, `exterior_cv_density` spans `6.86×`) reveals **three critical vulnerabilities that draft `P1` does NOT fix**:

1. **FP Light-Slab Vulnerability Under Draft `P1` (`g_lo_mult = 0.65`, `γ_d = 0.50`):** When a light-steel or curtain-wall zone has lower effective slab conductance ($G_{m,\text{true}} \approx 0.2\text{–}0.25\,G_{m,\text{model}}$ so $a_t = 0.78\text{–}0.82$ while $a_m = 0.61$), hitting draft `P1`'s `g_lo_mult = 0.65` pushes $r = b_t/b_m = 2.15\text{–}2.22$, giving **$|\lambda_{\max}| = 1.099$ (`30 m²`), `1.134` (`120 m²`), `1.142` (`300 m²`) — STILL UNSTABLE EVEN AT $\gamma_d = 0.50$!** Raising FP `g_lo_mult` to **`0.75`** (`max |λ| = 0.966` even at `4×` low slab, `0.616` nominal) or **`0.80`** (`max |λ| = 0.908`) closes this completely.
2. **NoFP Small-Room Initialization Explosion + `|err| > 2.0 K` Freeze Trap:** When `has_floor_plan == False` and `q_max` is uniform (`std(q_max) <= 0.05`, e.g., `building_train_2`), every zone initializes to `DEFAULT_NOFP_AREA_M2 = 120 m²`.
   - A `40 m²` zone has true $g_t/g_0 = 3.23$ -> at **step 0 initialization (`g_rat = 1.0`)**, $r = 2.96$, giving **$|\lambda_{\max}| = 1.771$ ($\gamma_d = 0.85$), `1.407` ($\gamma_d = 0.50$), `1.220` ($\gamma_d = 0.35$)**!
   - A `25 m²` zone has true $g_t/g_0 = 5.16$ -> at **step 0**, $r = 4.54$, giving **$|\lambda_{\max}| = 2.358$ ($\gamma_d = 0.85$), `1.887` ($\gamma_d = 0.50$)**!
   - At draft `P1`'s NoFP floor `g_lo_mult = 0.45` (`coup_floor = 0.50`), even a **`120 m²` room** has $r = 2.16$ -> **`|λ|(0.50) = 1.126` (UNSTABLE)**, and a `70 m²` room (`room_8`) has $r = 3.64$ -> **`|λ|(0.50) = 1.677` (VIOLENTLY UNSTABLE)**!
   - **Fatal Interaction with Draft `P1`'s `|err| > 2.0 K` Gain Freeze:** If a `40 m²` NoFP room starts oscillating at step 5 and hits `|err| > 2.0 K`, freezing `gain` **locks `gain` permanently at `1.0 * gain0`**, making it **impossible for `gain` to climb toward `3.23 * gain0`** and trapping the room in an eternal limit cycle!
3. **NoFP Large-Room Period-2 Flip Bifurcation at `γ_d = 0.85`:** At draft `P1`'s `g_hi_mult = 3.5` on `120 m²` ($r = 0.31$) or `260 m²` ($r = 0.15$) NoFP zones, `γ_d = 0.85` yields **`|λ| = 1.108` and `1.226` with exact Period `2.0` ($\lambda \in \mathbb{R}_{<-1}$)**. Because `err_t * err_{t-2} > 0` in a Period-2 cycle, the proposed 2-step oscillation damper (`err_t * err_{t-2} < 0`) **never detects it**. Dropping `γ_d` to `0.50` eliminates Period-2 completely (`|λ| = 0.832 / 0.924`).

**Finding 1C — Systematic downward `gain` drift on heavy buildings (`V6a` is NOT immune!):**
In `reports/v7_diag/p4_osc_results.json`, **ALL FOUR** configurations on `v2_cold_heavy_m15k`—including `V6a` and `OnlyFlowTretFP`—hit **`min_g_rat = 0.35`** on `room_4`! Why? Because `observer_v6.py:740-766` uses the **same innovation `err`** for both `load` and `gain`, and during cold morning warm-ups on heavy masonry buildings, unmodeled multi-node wall/slab heat absorption produces systematic **`err < 0` while `drive > 0`** -> `err * drive < 0`, systematically misattributing heavy wall absorption to air capacitance and crushing `gain` downward toward the stability cliff! Plus, `observer_v6.py:764` puts `(1 + g * G_tot)` in the numerator without squaring it in the denominator (a missing NLMS Jacobian norm factor), amplifying the gain step by `3×–9×` during high-airflow heating.

---

### 2.2 Verification of Root Causes 2 & 3 + Three Undiscovered Failure Modes (Bugs 4, 5, 6)

Root Causes 2 (Mid-Preheat Chatter) and 3 (Day 0/1 Under-Lead, Flat `1.30×` Ramp, Decoupled Monday `lc=1`) are 100% verified by the trace. **However, we found three additional bugs in `lead_tuner_v6.py`, `plant_solver_v6.py`, and `observer_v6.py`:**

#### Undiscovered Bug 4 (HIGH SEVERITY): 1-Step Lag Corruption of Arrival-Scale Learning (`lead_tuner_v6.py:240-243`)
```python
if st.cm_now:
    elapsed = (st.cont_hour - self.morning_start_hour) % 24.0
    if (not self.morning_checked) and elapsed < 0.50:
        self._update_arrival_scales(st.t_air_now, zlo_c, zhi_c, st.is_warm_regime)
```
Because observations carry a 1-step lag, the first step with `st.cm_now == True` (e.g., `s = 288`, `ch = 6.000`) has:
- **`st.t_air_obs`** = exact temperature at the first scored occupied step (`s = 287 -> 288`, `06:00`; verified in `fairbanks_2`: `t_air_obs = 289.41 K`, `294.0 - 289.41 = 4.59 K == worst_k 4.588 K`),
- **`st.t_air_now`** = 1-step-ahead nowcast for **`06:05`** AFTER another 5 minutes of `35–41 kW` full-blast heating (`+0.53 K` to `+1.50 K` warmer!).

Passing `st.t_air_now` causes `MorningLeadTunerV6` to **actively SHRINK `lead_scale` (`*= 0.92`) on mornings that arrived `0.26–0.77 K` LATE!** Direct count across `reports/v7_diag/v6_cold_morning_dev_trace.json`:
- `v2_stress/v2_cold_heavy_m15k`: **`12/19` mornings shrank when late (`V6a`, up to `0.69 K` late)** and **`11/19` mornings shrank when late (`V6b`, up to `0.77 K` late)** — collapsing weekday `sc` `1.0 -> 0.92 -> 0.846 -> 0.779 -> 0.716` (`0.53–0.74` by Day 16 `-34.4 °C`, delaying preheat until `05:35 AM`!)
- `proc_curtain/fairbanks_cold`: `3/17` (`V6b`, up to **`0.745 K` late**), `3/16` (`V6a`, up to `0.596 K` late).
- `proc_shift/b8_fairbanks_m18k`: `2/17` (`V6b`, up to `0.446 K` late).

**Related Holiday-Tuesday Blind Spot (`lead_tuner_v6.py:141-144`):** `_lead_class_for` only assigns `lc = 1` on `dow == 6` or Monday morning (`dow == 0`). If Monday is a holiday (`is_empty_confirmed == True`), Tuesday morning follows an **84-hour unheated soak** yet gets weekday `lc = 0`! Tracking `unocc_off_hours` (force `lc = 1` whenever `unocc_off_hours >= 36.0`) fixes this cleanly.

#### Undiscovered Bug 5 (HIGH SEVERITY): Asymmetric-AHU Early-Preheat Self-Shutoff + Boiler `320 K` Starvation (`lead_tuner_v6.py:310-316`, `plant_solver_v6.py:385-439, 545-560`)
1. **Early-Preheat Self-Shutoff Overrides `P2` Latch:** `lead_tuner_v6.py:313` sets `low = t_est + (c_lo - t_est) / steps_left`. Stretching `cold_lead_max_h` from `6.0 h -> 8.0 h` (`steps_left = 93`) cuts the per-step increment for a `22 K` cold room to `+0.237 K/step`. On an asymmetric AHU (`1` cold `250 m²` corner room + `9–19` warmer core rooms near `293.5 K` at `-33 °C` OAT, `30%` OA minimum -> `T_mix ≈ 275.6 K`):
   - `10`-zone AHU at `wait = 8.0 h`: `cost_off = 15,748 W <= cost_on = 16,093 W -> run = 0`!
   - `15`-zone AHU at `wait = 8.0 h`: `cost_off = 19,555 W <= cost_on = 22,542 W -> run = 0`!
   - `20`-zone AHU down to `wait = 6.0 h`: `cost_off = 26,896 W <= cost_on = 29,238 W -> run = 0`!
   Because `low` re-anchors to `t_est` every step, `miss_off` **never accumulates**, so `PlantSolverV6` starves the cold corner zone for hours even with `P2` latched `engaged[k] == True`!
2. **Occupied-Hours Shutoff Audit (`plant_solver_v6.py:439`):** We explicitly checked the V4 `b1/fairbanks_1` failure mode (`1` cold room vs `9–19` warm rooms at `294.06 K` during occupied freezing weather). Because `comfort_w_per_k = 30,000 W/K` (plus `60,000 W/K²` above `3.5 K`), `cost_off` exceeds `cost_on` (`~15 kW` for 10 zones, `~30 kW` for 20 zones) by `miss_off = 0.5–1.0 K`. Thus **`PlantSolverV6` will NOT cause a `>5 K` occupied shutoff breach**—the shutoff danger is strictly during **early preheat** where `low` caps `miss_off` at `~0.25 K`! (Also verified in trace: `engaged_off_occ_steps` = `147 × n_ahus` exactly across all buildings, reflecting `is_empty_confirmed` holiday + `eos_skip` + `cost_off == 0` coasting, not starvation.)
3. **Boiler `320 -> 350 K` Slew Lag (`plant_solver_v6.py:545-560`):** Verified directly in `fairbanks_2` (`s = 270..280`) and `b8_fairbanks_m18k` (`s = 2259..2271`): the boiler slews at **`+2.5 K` per 5-min step**, requiring **`12 steps = 1.0 full hour`** (`320 -> 350 K`) or **`15 steps = 1.25 hours`** (`313.5 -> 350 K`). During `s = 275..277`, `dp` was already pinned at `20.0 bar` while `t_hw` was only `335..340 K`, forfeiting `5–15 kW` per zone! Under a gentle `6–8 h` linear ramp, `dp` stays `< 9.0 bar` (`2–6 bar`) for hours until peak demand arrives too late for a 1-hour slew. Note that **`A4` failed ONLY because of its wasteful `1.35×` front-loaded air ramp** (`+0.5%..+1.5%` MAE); a **decoupled pure JIT boiler pre-boost** (`t_hw_cmd = 350 K` when `wait <= 1.5 h & t_out < 268.15 K & any(engaged) & max_cold_gap > 5 K`) costs `< 0.05%` MAE (30–40 min of tank standby loss) while guaranteeing full `41.5 kW` coil capacity at arrival!

#### Undiscovered Bug 6 (MEDIUM SEVERITY): Sudden Cold-Snap Cliff + Stale Bounds + Day-1 Regime Lock + Cross-Platform Ties
1. **Sudden Cold-Snap After Mild Week (`sc = 0.50`):** In draft `P3`, gating `phys_floor_h` on `t_out < 268.15 K` AND `gap_eff > 8.0 K` creates two severe cliffs:
   - At `t_out = 250 K (-23.1 °C)` with `sc = 0.50`: `gap_eff = 7.9 K -> 0.50 h` (30 min!), jumping `2.76×` to `1.38 h` at `8.1 K`.
   - At `t_out = 268.5 K (-4.6 °C)` with `sc = 0.50`: `gap_eff = 12.0 K -> 0.50 h`!
2. **Stale Clipping in `_configure_regime_params` (`observer_v6.py:416-421`):** On Day-1 regime confirmation, `gain` and `coupling` re-clip to hardcoded `[0.25, 5.0]` and `0.35`. Must use the unified `P1` bounds.
3. **Day-1 Permanent Climate Lock (`observer_v6.py:564-580`):** Locking `is_warm_regime = True` forever after Day 1 risks disabling cold protection if a mild/warm Day 1 precedes a cold front. Gate `P3`'s smooth heating floor directly on live `t_out_mean` & heating deficit (not `not st.is_warm_regime`).
4. **Cooling / Hot-Summer / ASHP / Shift Regressions Check:**
   - Lowering `cold_disturbance_rate` (`0.85 -> 0.50`) has **zero** effect on warm regimes (already `0.50`!) and **negligible** steady-state RMS cost (`0.25 K -> 0.27 K`) on cold/mild regimes.
   - `P2` latch reset on `wait > max_h + 0.5` (`8.5 h`) **FAILS on `>= 16 h` occupied shifts** (overnight gap `<= 8.0 h`); resetting `ahu_preheat_latched[:] = False` unconditionally inside `if st.cm_now:` eliminates this completely.
   - Night flush (`plant_solver_v6.py:462-492`) only runs when `not engaged` and `step - last_heat_step > 288`, so `P2`/`P3` cannot interfere with Phoenix/Singapore cooling.
5. **Cross-Platform Determinism Root Cause (`macOS ARM64` vs `GCE/Kaggle Linux x86_64`):**
   - `PlantSolverV6` evaluates `supply = np.minimum(grid_s, mixed)`. Whenever `grid_s >= mixed` (ubiquitous in winter and mild weather), multiple `(SAT, Rec)` grid points produce **identical `cost` up to `1e-15` BLAS ULP differences** in `FlowTretFP` (`cond @ temp` on Apple `Accelerate` vs Linux `OpenBLAS`).
   - On `V6b_nofp`, that `1e-15` tie-break flip perturbed a trajectory sitting on an unstable Period-4 eigenvalue (`|λ| = 2.27–2.93`), amplifying exponentially into `9 >5 K / 8.60 K`!
   - **Fix requires BOTH:** (a) Schur-stable closed loop (`|λ| < 0.90` everywhere so perturbations contract exponentially), AND (b) an explicit deterministic tie-breaker on `cost` (`+ 1e-6 * grid_s - 1e-6 * grid_r + 1e-9 * grid_p`, favoring lower SAT, higher recirc, lower pressure on exact ties).

---

## 3. Exact Specification Critique of `P1`, `P2`, `P3` & Candidate Matrix (`V7a / V7b / V7c`)

### 3.1 Revised `P1` — Provably Stable Delay-Compensated Observer (`observer_v7.py`, Mandatory Edits M1 & M2)

| Component | Draft V7 Plan | Critique | **Mandatory Revised `P1` Specification** |
|---|---|---|---|
| **Disturbance gain $\gamma_d$** | Open question: `0.50` vs `0.85 + 2-step damper` | `0.85 + damper(|err|>1.5K)` **FAILS**: leaves `2.99 K` chattering limit cycle on `70 m²` NoFP and is **100% blind to Period-2** (`260 m²` NoFP). Meanwhile `0.50` adds only `+0.02 K` RMS on nominal rooms! | **BOTH:** Set base **`cold_disturbance_rate = 0.50`** (matching warm `0.50`, eliminating Period-2 and raising $K_{\text{crit}}$) **AND** add a **secondary Period-2 + Period-4 IMC Oscillation Guard** (below). |
| **Gain LMS law** | `drive_ref = 25 * area_m2`, freeze on `|err| > 2.0 K` | Missing `(1+g*G)^2` gives `2×` step bias at `30 m²` (`9.0%` vs `4.8%`); **`|err|>2K` freeze traps small NoFP rooms forever!** | **Dimensionless Kelvin Log-Gain NLMS with Huber Error Clip (NO total freeze on large `err`!):**<br>$s = \frac{g \cdot \text{drive}}{1 + g \cdot (g_{\text{air}} + G_m + G_{\text{nb}})}$ `[K]`, $e_g = \text{clip}(\text{err}, -1.5, 1.5)$ `[K]`<br>$\Delta \ln g = \text{clip}\!\left(\eta \cdot \frac{e_g \cdot s}{s^2 + s_{\text{ref}}^2},\; -0.04,\; +0.04\right)$ with $s_{\text{ref}} = 1.5\text{ K}$, $g \leftarrow g \exp(\Delta \ln g)$.<br>**Max single-step change is identically `2.9%` for ALL areas (`30–300 m²`) and ALL airflows!** Still freeze on `changed` (mode-step transitions). |
| **Gain & Slab Bounds** | FP `[0.65, 2.20]`; NoFP `[0.45, 3.50]`, `coup_floor = 0.50` | FP `0.65` is **UNSTABLE** on light-slab (`|λ|=1.14`); NoFP `0.45` is **UNSTABLE** even on `120 m²` (`|λ|=1.13`). | **FP (`has_floor_plan=True`):** **`[0.75, 1.60] * gain0`** (`max |λ| = 0.616` nom, `0.966` even at `4×` low slab; physical air is universal `3,618 J/(m²·K)`!).<br>**NoFP (`has_floor_plan=False`):** **`[0.50, 3.50] * gain0`** (covers `34–240 m²`), **`coup_floor = 0.65`** (caps `coupling` amplification at `1.54×` instead of `2.86×`). Apply identical bounds inside `_configure_regime_params`! |
| **Secondary Nyquist IMC Guard (M2)** | Not specified | Required to tame `25–50 m²` NoFP rooms (`r = 2.5–5.2` at step 0!) before `gain` converges. | Track `err_prev1`, `err_prev2` per zone:<br>• `osc_p4 = (err * err_prev2 < 0) & (min(|err|, |err_prev2|) > 0.5)` -> **Period-4** ($g$ too small!)<br>• `osc_p2 = (err * err_prev1 < 0) & (min(|err|, |err_prev1|) > 0.5)` -> **Period-2** ($g$ too big!)<br>On triggered zone `i`: (1) use `gamma_d_eff[i] = 0.20` for `load` update, (2) nudge `dln_g = max(dln_g, +0.05)` if `osc_p4` else `min(dln_g, -0.05)` if `osc_p2`, (3) pass `imc_alpha[i] = 0.50` to `PlantSolver` (relax target halfway toward `t_now`: `lo_eff = t_now + 0.5*(lo - t_now)` when `osc` active). Verified in sim: reduces `40 m²` NoFP tail `1.35 -> 0.10 K` and `25 m²` NoFP tail `5.49 -> 0.16 K`, with **zero triggers** on well-behaved zones! |

### 3.2 Revised `P2` & `P3` — Latch-Anchored Preheat, Exact Arrival Obs & Smooth Capacity-Aware Lead (`lead_tuner_v7.py`, Mandatory Edits M3–M6)

1. **M3 — Fix Arrival-Scale 1-Step Lag Bug + Holiday-Tuesday Soak (`lead_tuner_v7.py`):**
   - Pass **`st.t_air_obs`** (or worst-of-both `late = max(late(t_air_obs), late(t_air_now))`, `slack = min(slack(t_air_obs), slack(t_air_now))`) into `_update_arrival_scales` instead of `st.t_air_now`.
   - Track `self.unocc_off_hours` (increment `+1/12` whenever `not cm_now` or `is_empty_confirmed`, reset `0` on active occupied step). Set `lc = 1` if `_lead_class_for(...) == 1` **OR** `self.unocc_off_hours >= 36.0` (catches post-holiday Tuesdays!).
   - Keep proportional lateness update `mult = clip(1.0 + 0.30 * late, 1.30, 2.20)` + Day-0->weekday transfer (`if lc == 1 and day == 0: sc[0, k] = max(sc[0, k], sc[1, k])`) + Monday coupling (`sc[1, k] = max(sc[1, k], sc[0, k])`).
   - **Cold-snap decay protection:** When `st.t_out_ema_24h < 278.15 K`, floor `sc` at **`0.85`** (instead of letting mild mornings decay `sc` to `0.50` right before a cold front).

2. **M4 — Latch-Anchored Ramp Trajectory + Clean Reset (`P2`):**
   - Reset `self.ahu_preheat_latched[:] = False` **unconditionally inside `if st.cm_now:`** (and also if `wait > max_h + 0.5`), fixing `>= 16 h` shifts.
   - Apply the latch in **both cold/mild AND warm regimes** (once `wait <= ahu_leads[k]`, AHU `k` stays eligible until `cm_now`; `PlantSolver` still outputs `run = 0` automatically whenever `cost_off == 0`).
   - **Replace the self-resetting Markov ramp** (`t_est + (c_lo - t_est)/steps_left`) with a **Latch-Anchored Linear Trajectory**: when `ahu_preheat_latched[k]` transitions `False -> True`, store `ramp_t0[z_idx] = st.t_air_now[z_idx]` and `ramp_w0[k] = max(wait, 1.0 / 12.0)`. On each latched preheat step, compute:
     $$\alpha_k = \text{clip}\!\left(\frac{\text{ramp\_w0}[k] - \max(0,\, \text{wait} - \text{ramp\_slack\_steps}/12)}{\max(\text{ramp\_w0}[k] - \text{ramp\_slack\_steps}/12,\; 1/12)},\; 0,\; 1\right),$$
     $$\text{low}[z] = \text{clip}\!\left(\text{ramp\_t0}[z] + \alpha_k (c_{\text{lo}}[z] - \text{ramp\_t0}[z]),\; \text{ramp\_t0}[z],\; c_{\text{lo}}[z]\right)$$
     (and symmetric for cooling `high[z]`). If `PlantSolverV7` skips a step on an asymmetric AHU, `low[z]` keeps advancing and accumulates deficit debt until `cost_off > cost_on`, eliminating early-preheat starvation with **zero** `A4`-style overheating penalty!

3. **M5 — Smooth, Dimensionless Capacity-Aware Cold-Start Floor (`P3`, Zero Discontinuous Cliffs):**
   Replace draft `P3`'s piecewise cliff (`t_out < 268.15 and gap_eff > 8.0`) with a **$C^0$-continuous, area/airflow-scaled physics floor** applied **after** `f_fc` (so `f_fc < 1.0` cannot undercut it) and **independent of `is_warm_regime`**:
   - Per zone `i`: $t_{\text{eff}, i} = \min(T_{\text{air,now}, i},\, T_{\text{mass,now}, i})$, $g_{\text{eff}, i} = \max(0,\, c_{\text{lo}, i} - t_{\text{eff}, i})$.
   - Smooth cold severity & deficit ramp (zero cliffs):
     $$\text{cold\_sev} = \text{clip}\!\left(\frac{278.15 - T_{\text{out,mean}}}{38.0},\; 0,\; 1\right), \qquad w_{\text{gap}, i} = \text{clip}\!\left(\frac{g_{\text{eff}, i} - 3.0}{5.0},\; 0,\; 1\right).$$
   - Dimensionless thermal-capacity-to-airflow scaling (exact `1.0` for nominal `120 m² / 2.0 m³/s` or NoFP; automatically gives up to `1.65×` longer lead to huge `260 m²` corner zones served by one VAV box!):
     $$\kappa_i = \begin{cases} \text{clip}\!\left(\dfrac{A_i}{60.0 \cdot q_{\max, i}},\; 0.75,\; 1.65\right) & \text{if }\text{has\_floor\_plan}, \\[6pt] 1.0 & \text{otherwise.} \end{cases}$$
   - Per-AHU floor (capped at `cold_lead_max_h = 8.0 h`):
     $$\text{phys\_floor\_h}[k] = \max_{i \in \text{AHU}_k}\Big(w_{\text{gap}, i} \cdot (0.08 + 0.12 \cdot \text{cold\_sev}) \cdot \kappa_i \cdot g_{\text{eff}, i}\Big),$$
     $$\text{ahu\_leads}[k] = \text{clip}\!\left(\max(\text{raw\_l}[k],\; \text{phys\_floor\_h}[k]),\; \text{min\_h},\; \text{max\_h}\right).$$
   - Notice: at `-33 °C`, `gap = 24 K`, `120 m²`, this matches `A3`'s proven `4.80 h` (`0 >5 K` on `b2_m15k`); at `-23 °C`, `gap = 7.9 K`, `sc = 0.50`, it smoothly provides **`1.31 h`** instead of draft `P3`'s **`0.50 h` cliff**; and on mild Atlanta/Phoenix/Singapore nights (`gap <= 3 K` or `T_out >= 278 K`), `phys_floor_h == 0.0` (zero mild/warm regression!).

4. **M6 — Pure JIT Boiler Pre-Boost + Deterministic Tie-Breaker (`plant_solver_v7.py`):**
   - **Decoupled Boiler Pre-Boost (NO `A4` air ramp!):** In `solve_hws`, when `(not st.is_ashp) and (st.t_out_mean < 268.15) and (not st.cm_now) and (0.0 < st.hours_to_start <= 1.50) and any_ahu_engaged and max_cold_gap > 5.0`, set `t_hw_cmd = hw_boost_k` (`350.0 K`). Guarantees `1.0 h` boiler slew finishes *before* peak arrival demand at `< 0.05%` MAE cost.
   - **Cross-Platform Tie-Breaker:** In `dispatch_ahu`, select `best = int(np.argmin(cost + 1e-6 * self.grid_s - 1e-6 * self.grid_r + 1e-9 * self.grid_p))`.

### 3.3 Candidate Matrix (`V7a / V7b / V7c`) — Strictly 3 Candidates on GCE (`105` Episodes, ~35–40 min)

`V6b` beat `V6a` by `-0.33%` on `dev_29`, `-1.88%` on `proc_curtain/fairbanks_cold`, `-1.48%` on `b2_fairbanks_m15k`, and `-3.26%` on `b5/phoenix_1` (`3.56 ms` vs `2.51 ms`), and `p4_osc_results.json` proved `V6a` was ALSO hitting `min_g_rat = 0.35`. Keep `V6b`'s architecture as primary, keep `V6a` as the fast parsimony control, and use the 3rd slot for conservative tail-safety insurance:

1. **`V7a_StablePerAhu` (Primary):** `V6b` base (`per_ahu_lead_scale=True, use_flow_tret_fixed_point=True`) + **M1–M6** (`gamma_d = 0.50`, FP `g_lo = 0.75`, NoFP `g_lo = 0.50`, `coup_floor = 0.65`, Kelvin log-gain NLMS + IMC osc guard, latch-anchored ramp, `t_air_obs` arrival, smooth `phys_floor_h`, JIT boiler pre-boost, tie-break).
2. **`V7b_StableShared` (Parsimony / Speed Control):** Identical to `V7a`, except `per_ahu_lead_scale=False, use_flow_tret_fixed_point=False` (`~2.5 ms/step`). Directly tests whether per-AHU lead still beats shared lead cleanly once M1–M6 eliminate instability and arrival lag.
3. **`V7c_ConservativePerAhu` (Tail-Safety Insurance):** Identical to `V7a`, except `cold_disturbance_rate = 0.45`, FP `g_lo_mult = 0.80`, `cold_base_margin_k = 0.12 K` (vs `0.06 K`), and `1.15×` smooth `phys_floor_h` multiplier.

**Pre-Registered Stage 7A Single-Winner Rule:** Among candidates passing **ALL** tightened `D1–D6` gates, select the lowest `dev_29` mean MAE (if two passing candidates are within `0.10%` relative `dev_29` MAE, pick the one with lower `max wK` across `dev_29 \ {b2_m15k}` and `nofp_6`).

---

## 4. Statistical Hygiene, `fresh_v7-24` Design & Multiple-Testing Audit

### 4.1 Honest Multiple-Testing Accounting
- **`longitudinal-33` (`conf-15 + audit-18`) is on its 6th evaluation (`V1–V6 -> V7`)** and we know `building_train_1/fairbanks_1` failed `G4/G5` on V4/V5/V6. Therefore, `longitudinal-33` is strictly a **non-regression safety guardrail**, NOT an unbiased estimator of generalization.
- **`fresh_v5-24` and `fresh_v6-24` MUST remain permanently sealed** in `assert_scenarios_safe` (zero V7 steps ever!).
- **`fresh_v7-24` (`k = 1`, zero-touch, SHA-256 locked BEFORE writing `src/sb_ctrl_v7/`) is the SOLE valid out-of-sample generalization test.**

### 4.2 Genuinely Adversarial `fresh_v7-24` Composition (`6` Buildings × `4` Disjoint 2023 Windows = `24` Episodes)
- **6 Procedural Buildings (`building_fresh_v7_1..6`, seeds `30101..30601`):**
  1. Cover **all 4 `(U, C)` quadrants** of `materials.py`'s LHS space (heavy-leaky masonry, heavy-tight concrete, light-leaky curtain wall, light-tight steel/panel) — specifically ensuring light-slab (`low interior_mass_cv_density`) is paired with cold weather to stress `P1` stability!
  2. Include **1 large multi-AHU building (`7–9` AHUs, `60–85` zones with large `220–300 m²` perimeter rooms)** to stress `41.5 kW` coil saturation.
  3. Include **1 high-fanout asymmetric AHU building (`12–18` zones per AHU)** to stress early-preheat `cost_off < cost_on` starvation and occupied-hours shutoff.
  4. Include **1 ASHP building** and **1 extended/shifted-schedule building** (e.g., `06:00–22:00` or `07:00–21:00`) to verify ASHP detection and `P2` latch reset on short overnight windows.
- **4 Strictly Disjoint 2023 30-Day Weather Windows (0 overlap with `fresh_v5-24` and `fresh_v6-24`):**
  1. **Deep Arctic Winter** (`-25 °C` to `-38 °C`, e.g., Fairbanks-class mid-winter): tests Day 0 cold start, post-weekend Monday soak, `8.0 h` lead, and boiler slew.
  2. **Mild-to-Sudden-Cold-Snap Transition** (**MANDATORY adversarial addition!** Week 1 mild `0..+10 °C` letting `sc` decay -> sudden Week 2/3 `-20..-30 °C` cold snap): directly stress-tests smooth `P3` floor, `sc >= 0.85` floor, and `Bug 9` arrival tracking!
  3. **High-Diurnal Shoulder / Swing** (`-5..+5 °C` dawns, `+22..+26 °C` afternoons, Denver/Minneapolis-class): tests Day-1 regime lock, mixed heating+cooling AHUs, and night flush gating.
  4. **Extreme Summer Heatwave / Humid Tropical** (`+35..+45 °C` Phoenix/Singapore-class): tests cooling stability, Period-2 immunity, and zero warm regression.

### 4.3 Pre-Registered Gates: Identical Stage 7B (Zero Relaxation) + Tightened Stage 7A DEV Gates
- **Stage 7B (`F1a–F1d` on `fresh_v7-24` + `G1–G6` on `longitudinal-33`): KEEP 100% IDENTICAL TO STAGE 6B (ZERO WAIVERS, ZERO RELAXATION).** Relaxing any gate after V4/V5/V6 failed would invalidate both Kaggle risk management and Round 2 paper rigor.
- **Stage 7A DEV Gates (`D1–D6`) — Tighten Before Running GCE** (Stage 6A's loose `b2_gt5k <= 65` and absence of a `wK <= 4.0 K` buffer let V6 leak into Stage 6B):
  - **`D1` (Tightened):** `proc_shift/b2_fairbanks_m15k`: **`gt5k_steps <= 5`** (down from `65`) **AND** `max wK <= 5.20 K` **AND** `mae <= 0.022500` (still >5% better than V3 `0.02379`).
  - **`D2` (Tightened):** Across all remaining `28` `dev_29` scenarios: **`0` `>5 K` steps AND `max wK <= 4.00 K`** (providing a `>= 1.0 K` safety buffer below the `5.0 K` cliff; V6 had `4.59 / 4.32 / 4.28 K`!). Across all `6` `nofp_6` scenarios: **`0` `>5 K` steps AND `max wK <= 4.20 K`** (V6 had `4.71 K` on GCE, `8.60 K` on ARM64!).
  - **`D2b` (NEW — Stability & Cross-Platform Determinism):** `v2_cold_heavy_m15k` `max wK <= 2.20 K` (was `4.32 K`); plus local macOS ARM64 parity spot-check on `{nofp/building_train_2/fairbanks_2, v2_cold_heavy_m15k}` confirming `|MAE_mac - MAE_gce| <= 1e-4` and `|wK_mac - wK_gce| <= 0.10 K` (`0 >5 K`).
  - **`D3` (Tightened MAE Floor):** `tune_15 <= -4.00%` (`15/15`), `dev_29 <= -4.20%` (`29/29`), `nofp_6 <= -4.00%` (`6/6`).
  - **`D4`, `D5`, `D6`:** Unchanged (`ASHP` beats V3 on both; `mean pol_ms <= 5.0 ms`; frozen `V2–V6` hashes intact; unit tests in `tests/test_sb_ctrl_v7.py` asserting Schur stability `|λ| < 1` across FP/NoFP grid, `t_air_obs` arrival measurement, `16 h`-shift latch reset, `C^0` continuity of `phys_floor_h`, and tie-break determinism).

---

## 5. Stop-Loss Guardrails, Compute Compliance & Paper-Track Synergy (`Dec 23 – Jan 14`)

### 5.1 Hard Abort Triggers Inside the 54-Hour Window (`Dec 20 18:00 -> Dec 22 23:59 UTC`)
1. **Compute Budget Cap:** Strictly **at most `1` Stage 7A GCE round** (`3` candidates × `35` DEV scenarios = `105` tasks, ~35–40 min on `c2d-highcpu-32` with zero-holdout tar audit + unconditional `EXIT`/3h watchdog VM self-delete) + **at most `1` single-factor pre-holdout DEV amendment round** (ONLY if Stage 7A fails a single isolatable DEV gate AND finishes before **`2026-12-22 06:00 UTC`**) + **strictly `1` one-shot Stage 7B Speed HPC run** (`81` tasks, `#SBATCH -p ps -t 7-00:00:00`, `<= 29/32` shared CPUs via `_cpu_cap.sh`, zero login-node compute, pinned `OMP/OPENBLAS/MKL_NUM_THREADS=1`).
2. **Immediate Abort Conditions:**
   - **Abort Trigger A:** If Stage 7A fails `D1–D6` on all 3 candidates AND no single-factor root cause is isolated and re-verified by **`2026-12-22 06:00 UTC`** -> **ABORT V7 immediately** (0 steps on `fresh_v7-24`), permanently lock `{V3 59971136, V2 59272988}`, pivot 100% to Paper Track.
   - **Abort Trigger B:** If Stage 7B fails ANY of the 10 zero-waiver gates (`F1a–F1d`, `G1–G6`) -> **NO V8, ZERO WAIVERS**, permanently lock `{V3 59971136, V2 59272988}`, pivot 100% to Paper Track.
   - **Abort Trigger C:** Hard submission cutoff **`2026-12-22 23:59 UTC`** (must complete 8,641-step Boiler + ASHP gateway parity check before Kaggle upload).

### 5.2 Round 2 OpenReview Paper Track Synergy (`$10,000`, `Dec 23 – Jan 14`)
Whether V7 promotes (`~0.0094–0.0095` LB) or locks V3 (`0.01000` LB), this diagnosis elevates the paper from a "competition diary" to a **publishable NeurIPS-grade control-systems paper** with three airtight theoretical + empirical contributions:
1. **Theorem 1 (Bilateral Nyquist Instability of Delay-Compensated Deadbeat Disturbance Observers):** Exact closed-form stability boundaries in $(a_t, a_m, r = b_t/b_m, \gamma_d)$ exposing **BOTH** the upper Period-4 Hopf-like bifurcation ($r > r_{\text{crit,hi}}$, driven by unnormalized LMS + heavy-wall misattribution) **AND** the lower Period-2 flip bifurcation ($r < r_{\text{crit,lo}}$ at $\gamma_d = 0.85$), plus the **cross-platform ULP-to-8.6 K chaos amplification** mechanism (`macOS ARM64` vs `Linux x86_64`)!
2. **Three Coupled Preconditioning Pathologies in 2-Node (Air+Slab) Buildings:** (i) stateless mid-preheat air-vs-slab self-disengagement chatter, (ii) 1-step-lagged arrival-scale sign inversion (`t_air_now` shrinking lead on late mornings), and (iii) asymmetric-AHU `cost_off < cost_on` starvation under self-resetting linear ramps.
3. **Methodological Gold Standard (Pre-Registered Zero-Waiver Longitudinal + Fresh-Bank Auditing):** Combining V4/V5 "Accuracy-Induced Tail Inversion", exact-parity falsification of reward-hacking/tomography shortcuts, and zero-waiver rejection of V4/V5/V6 (`57/57` wins rejected over 2 safety breaches!) before V7's principled control-theoretic cure makes an unusually compelling story for OpenReview reviewers.

---

## 6. Top 3 Hidden Risks That Could Still Cause Stage 7B to Fail

| Rank | Highest-Probability Failure Mode on Stage 7B (`fresh_v7-24` / `longitudinal-33`) | Concrete Mechanism | **Pre-Stage-7A Verification Check (Mandatory Before GCE)** |
|---:|---|---|---|
| **1** | **Unphysical/Extreme Heavy-Masonry Corner Room Saturates Even at `8.0 h` Lead (`F1b/F1c` or `G4/G5`)** | A `250–300 m²` high-`U`, high-`C` corner zone (e.g., `building_train_1/fairbanks_1` or `fresh_v7` Arctic building) after a 60-hour `-35 °C` weekend can cool to `255–265 K` in the slab; if the anchored linear ramp waits until the final hour to demand peak power, `41.5 kW` coil saturation in the last 30 min can still leave a `5.1–5.5 K` dip at `06:00`! | Run a fast local 10-day DEV stress test of `V7a` & `V7c` on `proc_shift/b2_fairbanks_m15k`, `proc_shift/b8_fairbanks_m18k`, and `proc_heavy/fairbanks_m15k` (Days 0–9 including Week-2 Monday), inspecting `max wK`, `t_hw` at `h_to = 0.5 h`, and `coil` saturation steps; verify **`0 >5 K` and `wK <= 3.5 K`** on all three before launching GCE! |
| **2** | **Residual `F1c` / `G5` Peak-Excursion Clip (`V7_wK > max(3.50, V3_wK + 0.50)`) on a Mild-to-Cold-Snap or Warm-Swing Transition** | Even with `0 >5 K` steps, `F1c`/`G5` fails if ANY single scenario has `V7_wK = 3.9 K` while `V3_wK = 2.8 K` (exceeding `max(3.50, 3.30) = 3.50 K`!). A sudden cold snap after a mild week (`sc` decayed), a post-holiday Tuesday (`unocc_h = 84 h`), or a Day-1 warm-regime mis-lock could create a `3.6–4.5 K` single-morning spike! | Add a synthetic **DEV-only unit/rollout test** in `tests/test_sb_ctrl_v7.py` feeding a synthetic 7-day mild (`283 K`) -> sudden `-28 °C` (`245 K`) OAT step + holiday Monday (`84 h` unocc) into `MorningLeadTunerV7` and asserting `ahu_leads >= 3.5 h` and `lc == 1` on Day 8 Tuesday; verify **all 28 non-`b2_m15k` DEV scenarios satisfy `wK <= 4.00 K` AND `wK <= max(3.50, V3_wK + 0.50)`** in Stage 7A! |
| **3** | **Unintended MAE Regression or Oscillation on `NoFP` / `Light-Steel` / `ASHP` from `P1` (`γ_d = 0.50`) or `P2` Latch-Anchored Ramp** | Lowering `γ_d` (`0.85 -> 0.50`), tightening FP `g_lo` (`0.75`), or holding an anchored ramp too high on mild/sunny mornings could slightly inflate `v2_light_steel_minn`, `v2_ashp_*`, or `building_train_8/atlanta_1` energy, OR cause `IMC_OscGuard` to false-trigger on benign 1-step mode transitions (degrading tracking). | Run a 3-scenario local DEV sanity check (`v2_cold_heavy_m15k`, `nofp/building_train_2/fairbanks_2`, `building_train_8/atlanta_1`) logging exact `osc_p4` and `osc_p2` trigger counts (must be `< 0.1%` of steps on FP/mild, and `0 >5 K` + `|wK_mac - wK_gce| <= 0.10 K` on `nofp/fairbanks_2`), plus verify `tests/test_sb_ctrl_v7.py` checks Schur stability `|λ| < 1` over the full `(A, g_air, slab)` grid. |
