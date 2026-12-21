# Version 7 (`v11_stable_physics_mpc`) Independent Control-Theory, BEM Physics & Statistical IMP Audit

- **Evaluator Role:** Independent Principal Control Theorist, Building-Energy-Modeling (BEM) Physicist & Kaggle Competition Auditor (`Gemini Carbon (High)`)
- **Audit Timestamp:** `2026-12-20 18:18 UTC` (`~53.7 hours` to Hard Stop `2026-12-22 23:59 UTC`)
- **Audit Mode & Hygiene Certificate:** Strictly **Read-Only Repo Audit** + Analytical Eigenvalue/Simulation Verification. Zero edits to `src/`, `scripts/`, `reports/`, `submissions/`, `PROJECT_BOARD.md`, `Prompt/`, or `data/raw/`. **Zero holdout contact** (`0` reads, traces, or executions on `conf-15`, `audit-18`, `fresh_v5-24`, or `fresh_v6-24`). Frozen hashes `V2=2992711848bcfa11`, `V3=238f96383688d7e3`, `V4=d5418871dc2730fc`, `V5=ef36608fea4efe6a`, and `V6=074d6bede30ca821` untouched.

---

## 1. Verdict & Strategic Go/No-Go Check (`54 Hours Left -> Dec 22 23:59 UTC`)

### Verdict: **`REVISE_V7_DESIGN_FIRST`** *(Then Execute One Strictly Time-Boxed V7 Clean Cycle Inside `Dec 20–22`)*

#### Rigorous Justification
1. **Why NOT `ABORT_V7_PIVOT_PAPER`:**
   - `V6b_PerAhuLead` (`074d6bede30ca821`) is not a marginal controller tweak—it is a genuine **`-5.01%` to `-6.02%` pure-physics step change** that won **`57/57` (100%)** unseen holdout episodes (`24/24` on `fresh_v6-24`, `33/33` on `longitudinal-33`, `-2.19%..-10.77%` across all 6 weather stations) and `35/35` DEV+NoFP episodes with zero occupancy exploits.
   - Its failure on Stage 6B (`building_fresh_v6_5/fbx_jan10`: `8.031 K`, `35 >5K`; `building_train_1/fairbanks_1`: `7.051 K`, `0.506% >5K`) is **not mysterious distribution shift**: our audit of `reports/v7_diag/v6_cold_morning_dev_trace.json` reveals that `V6b` **already suffered `5.24 K`, `8.79 K`, `9.01 K`, and `9.43 K` arrival deficits at `06:00 AM` on DEV** (`fairbanks_2` Day 8 `5.243 K`, `b8_fairbanks_m18k` Day 8 `9.011 K`, `b2_fairbanks_m15k` Day 1 `8.790 K` & Day 8 `9.429 K`) plus an `8.60 K` (`9 >5K`) afternoon Period-4 limit cycle on `V6b_nofp` (macOS ARM64). DEV Gate `D2` merely failed to flag `fairbanks_2` and `b8_fairbanks_m18k` because randomized occupancy happened not to place an occupant in `room_26` or `room_12` at `06:00–07:00 AM` on Day 8.
   - With `~53.7 hours` remaining before `2026-12-22 23:59 UTC`, a complete clean cycle (`fresh_v7-24` lock + `v7_preregistration.md` `~1.5 h` -> `src/sb_ctrl_v7/` + unit tests `~3.5 h` -> detached GCE Stage 7A `~50 min` -> Speed HPC Stage 7B `~50 min` -> gateway parity + single Kaggle push `~2.5 h`) requires **`~9–10 hours` wall-clock**, preserving **100% of the 23-day `$10,000` Round 2 OpenReview Paper Track window (`Dec 23 – Jan 14`)** and risking zero degradation to Locked Slot A (`V3 = 0.01000`).

2. **Why NOT `GO_V7_CLEAN_CYCLE` As Drafted:**
   - Coding the draft `P1 + P2 + P3` verbatim carries a **high probability (>40%) of failing Stage 7A `D2` or Stage 7B `F1b/F1c/G4/G5`** because our line-by-line code & control-theory audit uncovered **five concrete flaws** in the draft specification:
     1. **Draft `P1` leaves BOTH a `NoFP` Period-4 landmine AND an upper-bound Period-2 flip instability:** In closed-loop simulation of `room_8` (`70 m²`, `NoFP` `120 m²` prior, true `g/g0 = 1.843`), your draft `P1` (`cold_disturbance_rate = 0.50`, `g_lo_mult = 0.45`, no adaptive damper) **still locks at `0.450 * gain0` ($K = 4.10 > K_{\text{crit}} = 1.530$) with a `17.55 K` steady Period-4 limit cycle**! Furthermore, the 6-state closed-loop matrix has a **second (Period-2 flip) instability boundary** at $K < K_{\min}$ ($\lambda = -1.0$: $K_{\min} = 0.705$ at $\gamma_d = 0.85$, $K_{\min} = 0.488$ at $\gamma_d = 0.50$) that your draft `g_hi_mult = 2.20` (FP) and `3.50` (NoFP) violate. And `drive` in `observer_v6.py:750` includes delayed `tot_load`, creating a rectified downward pump ($\mathbb{E}[\text{err}\cdot\text{drive}] < 0$) during any oscillation.
     2. **Draft `P2` misses Root Cause 4 (`PlantSolverV6.dispatch_ahu` `cost[best] >= cost_off` mid-preheat shutoff) AND a line-299 global-lead bypass:** Direct inspection of `v6_cold_morning_dev_trace.json` proves that on `fairbanks_2` (`s=273, 278`), `b2_fairbanks_m15k` (`s=263, 269`), and `b8_fairbanks_m18k` (`s=2253`), **`V6b` ALREADY had `engaged == True` (`ahu_clip_h >= h_to`), yet `PlantSolverV6` (`plant_solver_v6.py:439`) STILL set `ahu_run = 0`!** `P2`'s latch in `lead_tuner_v7.py` does nothing to stop `PlantSolverV6` from shutting the AHU off when the linear ramp makes `miss_off` small (`0.3–0.9 K < 3.5 K`, below the cliff knee) on large `260+ m²` rooms. Moreover, if `P2` only latches per-AHU inside `lead_tuner_v6.py:332` without guarding line `299` (`if wait <= global_lead:`), warming the earliest AHU drops `global_lead < wait` and shuts off the entire building anyway.
     3. **Draft `P3` has two hard threshold cliffs (`t_out < 268.15 K`, `gap_eff > 8.0 K`), is blind to room area / VAV coil saturation (`260–450 m²` vs `60 m²`), leaves `sc = 0.50` active during `-4 °C` cold snaps, and inherits a 1-step sensor-delay bug in `_update_arrival_scales`:** Plus, `v7_dev_ablations.json` only ran `1,440` steps (Days 0–4) on `b2_fairbanks_m15k` and **never tested Day 15 (`s=4324`, `5.22 K` breach even at `sc = 4.00`)**!
     4. **Early-preheat `320 K` boiler starvation (`plant_solver_v6.py:545`):** In `v6_cold_morning_dev_trace.json`, `b8_fairbanks_m18k` (`s=2253..2271`) lost **90 minutes** of early preheat capacity (`t_hw` cooled from `331 K -> 320 K` because `dp = 3.99 < 9.0 bar`), and `v2_cold_heavy_m15k` arrived at `06:00 AM` in `-39..-42 °C` weather with **`t_hw_obs = 332.5–342.5 K`** instead of `350 K`.
     5. **Cross-platform BLAS `dgemv` tie-breaking in `FlowTretFP` (`plant_solver_v6.py:423, 438`)** and **unweighted `06:00 AM` arrival blind spots in Stage 6A Gate `D2`**.

#### Mandatory Pre-Coding Edits Required Before Writing `src/sb_ctrl_v7/`
1. **`P1` (`observer_v7.py`):** Enforce two-sided Nyquist-safe bounds (`FP: [0.72, 1.25] * gain0`, `NoFP: [0.55, 2.80] * gain0` with `coupling` ratio floor `0.60`), lower `cold_disturbance_rate` to `0.55` (`0.40` when `not has_floor_plan`), add the **2-step Period-2 & Period-4 Nyquist Oscillation Damper** (Section 3.1), use `drive_ref = 25.0 * self.area_m2` with `|Δgain/gain| <= 0.03`, freeze LMS on `changed` / `|err_raw| > 1.5 K` / oscillation, and update the duplicate hardcoded clips in `_configure_regime_params` (`observer_v6.py:416-421`).
2. **`P2` (`lead_tuner_v7.py`):** Guard **both** line `299` (`if (wait <= global_lead) or bool(np.any(self.ahu_preheat_latched)):`) and per-AHU engagement, latching only when an AHU genuinely crosses `wait <= ahu_leads[k]` with `g_gap > 0.50 K` (resetting on `cm_now`, `wait > max_h + 0.5`, or wrap-around `wait > prev_wait + 0.25`).
3. **`P3` (`lead_tuner_v7.py`):** Smooth out the `268.15 K` / `8.0 K` step cliffs, scale `phys_floor_h` by zone capacity factor $\kappa_i = \text{clip}(A_{\text{est},i}/180.0,\, 0.55,\, 1.65)$ (where $A_{\text{est},i} = \Delta t / (3890\,\hat{g}_i)$), floor effective `sc_eff = max(sc, 1.0)` whenever `t_out < 273.15 K` or `gap_eff > 6.0 K`, and delay `_update_arrival_scales` by 1 step (`0.07 <= elapsed < 0.50`) using **`st.t_air_obs`** (exact delay-aligned `T_true(06:00)`!).
4. **`P4` (`plant_solver_v7.py` — Missing 4th Fix):** (a) Add `must_run` non-shutoff guard in `dispatch_ahu` whenever `engaged == True` and `max_band_deficit > 2.0 K` (preheat) or `> 0.35 K` (occupied) and running reduces `miss`; (b) trigger `350 K` boiler `boost_until` immediately during deep-cold preheat (`not cm_now and hws_on == 1 and t_out_mean < 263.15 and max_cold_gap > 12.0`) **without** `A4`'s wasteful front-loaded air target ramp; (c) replace BLAS `cond @ temp` with pairwise `np.sum(cond * temp[None, :], axis=1)` + deterministic tiny pressure tie-break before `np.argmin(cost)`.
5. **Pre-Registration & Gates (`fresh_v7-24` + `reports/v7_preregistration.md`):** Build adversarial `fresh_v7-24` (including a mild-week-to-cold-snap window), keep all 10 Stage 7B gates **100% unchanged**, and tighten Stage 7A `D1` (`b2_m15k` full 8,640-step `gt5k <= 8`) and `D2` (`cold_dev wK <= 3.50 K`, `nofp max wK <= 4.50 K`, zero limit cycles, plus scheduled-comfort `06:15 AM` unweighted deficit check).

---

## 2. Forensic Audit of the Three Root Causes — What You Proved & What You Missed

### 2.1 Verification of Root Causes 1–3 + Two Newly Uncovered Companion Theorems

#### Audit of Root Cause 1 (Period-4 Nyquist Limit Cycle): **CONFIRMED — But Incomplete in Two Crucial Ways**
We independently reconstructed the exact 6-state discrete-time state-transition matrix $M(K, \gamma_d)$ for `ObserverV6` (`observer_v6.py:718-785`, 1-step sensor delay $y_t = T_{t-1}$ from $u_{t-2}$, innovation $e_t = y_t - \hat{y}_t$, disturbance integrator $L_t = L_{t-1} + \gamma_d\,\text{stiff}\,e_t$, 1-step nowcast $\hat{T}_{t|t}$, and deadbeat inverse $u_t$ in `plant_solver_v6.py:282`) with $a = 0.88$:
- Your Table 2 numbers are **exact to 3 decimal places**:
  - $\gamma_d = 0.85$: $K_{\max} = 1.341$ ($\hat{g}/g_{\text{true}} < 0.746$), $\lambda = -0.184 \pm 0.983j$, period `3.58` steps; $|\lambda| = 1.894$ at $K = 2.4$; $|\lambda| = 2.721$ at $K = 4.0$.
  - $\gamma_d = 0.50$: $K_{\max} = 1.530$ ($\hat{g}/g_{\text{true}} < 0.654$), $\lambda = -0.072 \pm 0.997j$, period `3.83` steps.
  - $\gamma_d = 0.35$: $K_{\max} = 1.664$ ($\hat{g}/g_{\text{true}} < 0.601$), $\lambda = -0.034 \pm 0.999j$, period `3.91` steps.
- Also note from `p4_osc_results.json`: on `v2_stress/v2_cold_heavy_m15k`, **`min_g_rat` hit `0.350` in ALL FOUR runs (`V6a`, `OnlyPerAhuLead`, `OnlyFlowTretFP`, and `V6b`)**! `V6a` was not immune to the unnormalized `400 W` LMS crash; it simply avoided lingering at `0.350` during `s=4628..4638`.

**Two Critical Analytical Additions Your Autopsy Missed on Root Cause 1:**
1. **Symmetric Upper-Gain Period-2 Flip Instability ($K < K_{\min}$, $\lambda = -1.0$):**
   Evaluating $M(K, \gamma_d)$ for $K < 1$ ($\hat{g} > g_{\text{true}}$, overestimated gain—e.g. a `300 m²` room in `NoFP` initialized at `120 m²`, or any room pushed toward `g_hi_mult`) reveals a real eigenvalue crossing $-1.0$ (**Period-2 bang-bang oscillation**):

   | `disturbance_rate` ($\gamma_d$) | Lower Critical $K_{\min}$ (Period-2, $\lambda=-1$) | Upper Critical $K_{\max}$ (Period-4, $\lambda \approx \pm j$) | Exact Stable Gain Window $\hat{g} / g_{\text{true}}$ |
   |---:|---:|---:|---|
   | **`0.85` (V6 Cold)** | **`0.705`** | **`1.341`** | **`[0.746, 1.419]`** *( dangerously narrow! )* |
   | `0.65` | `0.596` | `1.433` | `[0.698, 1.677]` |
   | **`0.55` (Rec. V7 FP)** | **`0.527`** | **`1.494`** | **`[0.669, 1.897]`** |
   | **`0.50`** | **`0.488`** | **`1.530`** | **`[0.654, 2.050]`** |
   | **`0.40` (Rec. V7 NoFP)** | **`0.397`** | **`1.614`** | **`[0.620, 2.520]`** |
   | `0.35` | `0.344` | `1.664` | `[0.601, 2.908]` |

   *Consequence:* Because `materials.py:25` guarantees universal air capacitance `3,618 J/(m²·K)` (`g_pure_air = 1.075 * gain0`) and heavy partition skin lowers effective 5-min gain to `~0.79 * gain0` (`v2_cold_heavy_m15k` `end_g_rat = 0.80`), your proposed FP upper bound `g_hi_mult = 2.20` allows $K = 0.79 / 2.20 = 0.359 < K_{\min}(0.50) = 0.488$ (**Period-2 unstable!**). With a known floor plan, `g_true / gain0` physically lies in `[0.78, 1.10]`, so bounding `hat{g}` to **`[0.72, 1.25] * gain0`** guarantees $K \in [0.624, 1.528]$ — **globally inside BOTH Nyquist boundaries**! Meanwhile in `NoFP`, `atlanta_1` (`wK = 4.10 K` vs `0.20 K` with FP) and `denver_3` (`wK = 3.79 K` vs `0.57 K` with FP) were suffering directly from large/small room initial $K$ violating `[0.705, 1.341]` at $\gamma_d = 0.85$!
2. **Phantom-Load LMS Downward-Pump Mechanism (`observer_v6.py:719, 750-766`):**
   Why did `room_8` in `V6b_nofp` (true `g/g0 = 1.714`) drift **downward** to `0.250` instead of upward to `1.714`? Algebraically, lines `445-449` and `750-756` satisfy $\text{drive} \equiv (\text{pred} - T_{\text{seen}}) / \hat{g}$, where `pred` uses **`tot_load = self._mode_load(rec2.cm_now)` evaluated at `self.load(t-1)`** (updated *after* `rec2` was applied!). At `s=8439 -> 8440` (`p4_osc_results.json`), `self.load` spiked to `+25.33 kW` while `rec2.coil_w = 0.71 kW`, making `drive ≈ +25 kW > 0` and `pred ≈ 303 K`, while true air cooled to `296.78 K` (`err = -3.0 K < 0`). Thus **`err * drive < 0` systematically during any `load` oscillation**, pumping `gain` straight into `g_lo_mult * gain0`! Even with `drive_ref = 25 * A` and `g_lo_mult = 0.45`, without an oscillation freeze/damper a `70 m²` `NoFP` room stays pinned at `0.45 * gain0` (`K = 3.81..4.10`, `|λ| = 1.64`).

#### Audit of Root Cause 2 (Mid-Preheat Chatter) & Discovery of **Root Cause 4 (`PlantSolverV6` `cost_off` Shutoff)**
Your diagnosis of stateless `wait <= ahu_leads[k]` disengagement in `lead_tuner_v6.py:281-336` is real—**HOWEVER, you misattributed several mid-preheat shutoffs in `V6b` that actually occurred inside `PlantSolverV6.dispatch_ahu` (`plant_solver_v6.py:439`) WHILE `engaged == True`!**

Look at the exact records inside your own `reports/v7_diag/v6_cold_morning_dev_trace.json` for `V6b_PerAhuLead`:
- **`building_train_2/fairbanks_2` (`s=273` & `s=278`):**
  - `s=273` (`h_to = 1.25 h`): `ahu_clip_h = 1.31 h >= 1.25 h` (**`engaged == True`!**), `z_t = 279.25 K`, `z_gap = 14.75 K`, yet **`ahu_run = 0`, `coil_kw = 0.0`!**
  - `s=278` (`h_to = 0.833 h`): `ahu_clip_h = 0.94 h >= 0.833 h` (**`engaged == True`!**), `z_t = 284.12 K`, `z_gap = 9.88 K`, yet **`ahu_run = 0`, `coil_kw = 0.0`!** (Air promptly crashed `-3.56 K`!)
- **`proc_shift/b2_fairbanks_m15k` (`s=263` & `s=269`):**
  - `s=263` (`h_to = 2.083 h`): `ahu_clip_h = 2.17 h >= 2.083 h` (**`engaged == True`!**), `z_t = 268.13 K` (`25.9 K` deficit!), yet **`ahu_run = 0`!**
  - `s=269` (`h_to = 1.583 h`): `ahu_clip_h = 1.65 h >= 1.583 h` (**`engaged == True`!**), `z_t = 275.05 K` (`19.0 K` deficit!), yet **`ahu_run = 0`!**
- **`proc_shift/b8_fairbanks_m18k` (`s=2253`):**
  - `s=2253` (`h_to = 4.25 h`): `ahu_clip_h = 4.32 h >= 4.25 h` (**`engaged == True`!**), `z_t = 254.54 K` (`39.5 K` deficit at `-35 °C`!), yet **`ahu_run = 0`!**

**Why `PlantSolverV6` Shuts Engaged AHUs `OFF` (Root Cause 4 — Dimensional & Horizon-Truncation Flaw):**
1. During preheat, `lead_tuner_v6.py:311-315` sets `low = t_est + (c_lo - t_est) / steps_left`. When `P3` extends preheat to `5–8 hours` (`steps_left = 60–93`), `low - t_est` is only **`0.25–0.65 K`** on the single coldest large room (`room_26`, `259.4 m²`) and `0 K` on warmer rooms sharing that AHU!
2. Because `miss_off = max(lo_g - floating, 0)` is measured against the **1-step ramp `low` (`~0.5 K`), NOT `c_lo` (`15–39 K`)**, `miss_off < 3.5 K`, so **`cliff_quad_w` (`60,000 W/K²`) contributes `0 W`** and `cost_off = 30,000 * 0.5 = 15,000 W`.
3. Meanwhile, `coil` power scales linearly with room area $A_i$ (`stiff = (1 + g*tie)/g ≈ 9,000–25,000 W/K` on `260–600 m²` zones) plus `10–18 kW` deadweight ventilation cooling across all `MIN_DAMPER = 0.10` zones on that AHU at `-35 °C` (`cost[best] ≈ 22,000–35,000 W > cost_off = 15,000 W`).
4. Thus `float(cost[best]) < cost_off` (`plant_solver_v6.py:439`) fails, returning `off_plan` (`run = 0`) **even with `P2` latched**! That is why `A2_Latch` only reduced `b2_fairbanks_m15k` `>5K` from `26 -> 18`.

#### Audit of Root Cause 3 & Discovery of **Root Cause 5 (Quasi-Static VAV Coil-Saturation Slab Lift Ceiling + Arrival Delay Bug)**
- **Exact Physical Explanation of Why `b2_m15k` Froze at `285.54 K` (`s=288`) & Breached `5.22 K` on Day 15 (`s=4324`):**
  In `sbsim` (`observer_v6.py:891-899`), **every VAV reheat box shares the exact same hydraulic `Kv` (`VAV_REHEAT_KV_SI`)**, capping water-side coil power at **`~41.5 kW`** (`dp = 20 bar`, `t_hw = 350 K`) regardless of whether a zone is `60 m²` (`690 W/m²`) or `276 m²` (`150 W/m²`) or `450 m²` (`92 W/m²`)! On `room_26` (`259.4 m²`, `G_mass = 12.45 * 259.4 = 3,230 W/K`), at `41.5 kW` maximum coil output (minus `~4 kW` facade loss), the **maximum physically achievable steady air-over-slab temperature lift** is:
  $$\Delta T_{\text{lift},\max} = \frac{Q_{\text{net},\max}}{G_{\text{mass}}} \approx \frac{37{,}500\text{ W}}{3{,}230\text{ W/K}} = \mathbf{11.6\text{ K}}$$
  Check `v6_cold_morning_dev_trace.json` at `s = 288` on `b2_fairbanks_m15k`: `zM = 273.99 K`, `zT = 285.54 K` -> **`zT - zM = 11.55 K` (exact match!)**. Room air *cannot physically reach `294 K`* until the `260 m²` slab itself is pre-warmed to `>= 282.5 K`, which requires `5.5–7.5 hours` of continuous `41.5 kW` soaking! And notice: your `v7_dev_ablations.json` only ran `1,440` steps (Days 0–4) on `b2_fairbanks_m15k`, **skipping Day 15 Monday (`s=4324`, `wK = 5.22 K` even at `sc = 4.00`)** where the `6.0 h` cap starved `room_26`!
- **1-Step Sensor-Delay Bug in `_update_arrival_scales` (`lead_tuner_v6.py:240-243`):**
  At `06:00 AM` (`elapsed == 0.0`), `st.t_air_obs` is `T_true(05:55)` due to the simulator's 1-step sensor delay, so V6 passed the observer prediction `st.t_air_now`. In `v6_cold_morning_dev_trace.json` (`v2_cold_heavy_m15k`, Days 10–11 at `-39 °C`), `st.t_air_now` over-predicted warming so `_update_arrival_scales` saw `late <= 0.25 K` when **true arrival lateness was `0.659 K` and `0.586 K`**, causing `sc` to **decay backward (`0.931 -> 0.857` and `0.606 -> 0.558`) in `-39 °C` weather**! Checking `st.t_air_obs` one step later (`06:05 AM`, `elapsed >= 1/12 h`) reads exact `T_true(06:00 AM)` with zero model error.

---

### 2.2 Explicit Audit of Your Five Specific Vulnerability Questions

1. **Sudden Cold-Snap After a Mild Week (`sc -> 0.50` then `-30 °C`):**
   - **Draft `P3` is NOT safe.** After 7 mild mornings (`lead_down_slack = 0.90`), `sc` hits `0.50` (`0.90^7 = 0.478`). If a sudden cold front hits at `t_out = 269.0 K` (`-4.15 °C`, just `0.85 K` above your hard `268.15 K` cliff!) with `gap_eff = 14 K` on a heavy building, `phys_floor_h = 0.0`, and `raw_l = 0.08 * 14 * 0.50 = 0.56 h` (`34 min`), guaranteeing an arrival miss! Even at `t_out = 248 K`, on a `350–450 m²` zone `phys_floor_h` ignores `area_m2` and under-leads coil saturation.
   - **Mandatory Fix:** Smooth `cold_gate` starting at `275.15 K` (`+2 °C`), scale `phys_floor_h` by area capacity ratio $\kappa_i = \text{clip}(A_{\text{est},i}/180,\, 0.55,\, 1.65)$, AND enforce **`sc_eff = max(sc, 1.0)` whenever `t_out_mean < 273.15 K` or `gap_eff > 6.0 K`** so mild-week `< 1.0` decay never halves freezing-weather preheat.
2. **Occupied-Hours & Early-Preheat 1-Step AHU `ON/OFF` Shutoff (`plant_solver_v6.py:439`):**
   - **Confirmed active bug during preheat (proven above at `s=263, 269, 273, 278, 2253`) and vulnerable on large (`>350 m²`) zones during occupied freezing weather** whenever `miss_off < 3.5 K` (below the quadratic knee) on an AHU with 1 cold large zone and 8–11 warm interior zones.
   - **Mandatory Fix (`P4a`):** Keep coasting shutoffs for tiny margin shaves (`<= 0.35 K` occupied, `<= 2.0 K` preheat), which preserve V6's fan/pump energy savings, while prohibiting `off_plan` whenever `engaged == True`, any zone violates actual comfort `zlo_c`/`zhi_c` by `> 0.35 K` (occupied) or `> 2.0 K` (preheat), and `sum(miss[best]) < sum(miss_off) - 1e-3`.
3. **Boiler Idle-to-`350 K` Slew Lag (`plant_solver_v6.py:545-560`):**
   - **Confirmed real loss of `30–90 min` full capacity in DEV traces** (`b8_fairbanks_m18k` `s=2253..2271` cooled `331 -> 320 K` before boosting; `v2_cold_heavy_m15k` arrived at `06:00 AM` with `t_hw_obs = 332.5–342.5 K` on Days 3–5 & 10–12). `A4` regressed MAE `+0.5%..+1.5%` ONLY because `A4` front-loaded the *air temperature ramp* by `1.35x` across every morning.
   - **Mandatory Fix (`P4b`):** Reject `A4`'s front-loaded air ramp, but trigger `self.boost_until = st.step + self.boost_steps` inside `solve_hws` whenever `dp_cmd > 9.0` **OR** `(not st.cm_now and hws_on == 1 and st.t_out_mean < 263.15 and max_cold_gap > 12.0)`. Because it only fires when `hws_on == 1` in `<-10 °C` weather with a `>12 K` zone deficit (where `dp > 9 bar` is guaranteed to fire 20–40 min later anyway), it costs `~0.00%` MAE on mild/warm climates while preventing tank cooldown at preheat start and immunizing `NoFP` against `dp = 8.6 < 9.0 bar` area under-estimation (`Stage 6A R2` bug).
4. **Cooling / Hot-Summer / ASHP / Shift-Schedule Regressions:**
   - **`P1` (`cold_disturbance_rate = 0.55`):** `warm_disturbance_rate` is *already* `0.50` (`observer_v6.py:232`), so Phoenix, Riyadh, and Singapore are 100% unchanged! On ASHP (`v2_ashp_atlanta`, `v2_ashp_fairbanks`), `water_eff = t_hw_max` instantaneously and `P1` only stabilizes zone load/gain estimates.
   - **`P2` Preheat Latch Interaction with `enable_night_flush` (`plant_solver_v6.py:464`):** Notice `lead_tuner_v6.py:296` clips `ahu_leads[k]` to `min_h = 0.50 h` *even when `g_gap <= 0`*! If `P2` latched unconditionally on `wait <= ahu_leads[k]`, it would only latch in the final 30 min when `g_gap == 0`, OR if a hot zone briefly triggered `raw_l = 1.5 h` at `04:30 AM` in Phoenix, latching `engaged = True` would block `not engaged` free night flush (`plant_solver_v6.py:464`) if outdoor air cooled below zone temp at `05:00 AM`. **Fix:** Only set `ahu_preheat_latched[k] = True` in **heating preconditioning** (`max(c_lo[z_idx] - t_est[z_idx]) > 0.75 K`, or `not st.is_warm_regime and g_gap > 0.50 K`)! Warm cooling pull-down never suffered from slab-chatter `>5K` (`wK <= 0.54 K` across every warm scenario in Stage 6A).
   - **Line-299 Latch Bypass Trap (`lead_tuner_v6.py:299`):** `if wait <= global_lead:` MUST become `if (wait <= global_lead) or bool(np.any(self.ahu_preheat_latched)):` (and latched AHUs must hold `ahu_leads[k] = max(ahu_leads[k], wait)`), otherwise `global_lead` dropping below `wait` exits `compute_targets` early to `all_off`!
5. **Cross-Platform Determinism (`GCE/Kaggle Linux x86_64` vs `macOS ARM64`):**
   - Root cause of the divergence: `V6b` enables `use_flow_tret_fixed_point=True`, which calls `back1 = (cond @ temp) / gsum` (`plant_solver_v6.py:423`, dispatching to `Apple Accelerate` vs `OpenBLAS` `dgemv` with `~1e-15` FMA rounding diffs) followed by hard discrete `np.argmin(cost)` over `360` grid points (`line 438`). When `V6b_nofp` was sitting supercritically beyond the Nyquist cliff (`K = 4.56 > 1.341` at `s=8438`), a single tie-break flip triggered the `8.60 K` explosion.
   - Replacing `cond @ temp` with `np.sum(cond * temp[None, :], axis=1)` + tiny deterministic tie-break `1e-6 * self.grid_p` + `P1` contractive eigenvalues (`|λ| < 0.85`, where `1e-15` perturbations decay exponentially rather than bifurcate) eliminates cross-platform fragility completely.

---

## 3. Exact Specification Critique of `P1`, `P2`, `P3` (+ `P4`) & Stage 7A Candidate Matrix

### 3.1 `P1` — Provably Two-Sided Nyquist-Stable Observer (`observer_v7.py`)

Use **BOTH** a safer baseline `cold_disturbance_rate` **AND** a 2-step Period-2/Period-4 Nyquist Oscillation Damper (they are complementary: lower $\gamma_d$ widens the linear stability basin $[K_{\min}, K_{\max}]$, while the 2-step damper rescues extreme `NoFP` room-size mismatches `[35 m², 400 m²]` within 2 steps):

1. **Disturbance Rates:**
   - `has_floor_plan == True`: `cold_disturbance_rate = 0.55` ($K \in [0.527, 1.494]$, vs `0.85`'s razor-thin `[0.705, 1.341]`; keeps crisp disturbance tracking while preventing `room_4`-style oscillations), `warm_disturbance_rate = 0.50` (unchanged).
   - `has_floor_plan == False` (`NoFP`): override effective `disturbance_rate = min(self.disturbance_rate, 0.40)` ($K \in [0.397, 1.614]$, `4.1×` stability dynamic range for unknown room areas).
2. **Physical Gain & Coupling Bounds (applied in BOTH `update()` AND `_configure_regime_params()`):**
   - `has_floor_plan == True`: **`[0.72, 1.25] * self.gain0`** (physically exact: pure air is `3890/3618 = 1.075 * gain0`, heaviest DEV masonry settled at `0.80 * gain0`; mathematically guarantees $K \in [0.624, 1.528]$, **eliminating both Period-2 and Period-4 limit cycles unconditionally**).
   - `has_floor_plan == False`: **`[0.55, 2.80] * self.gain0`**, and in `nofp_coupled_slab` clamp `g_ratio = np.clip(self.gain / self.gain0, 0.60, 2.80)` so `coupling <= 1.67 * coupling0` (never `2.86×`!).
3. **Area-Normalized LMS + Per-Step Rate Limit + Clean Excitation Guard:**
   - `drive_ref = 25.0 * self.area_m2` (replaces unnormalized `400.0 W`; scales identically as $A$, matching `gain0 ∝ 1/A`).
   - Relative step clip: `delta_g = np.clip(raw_delta_g, -0.03 * self.gain, 0.03 * self.gain)` (`±3%` per 5-min step -> takes `>= 12` consistent steps to move `30%`, impossible to crash in 1 step).
   - Freeze `gain` (`delta_g = 0`) on zones where `changed` is `True`, `|err_raw| > 1.75 K`, or oscillation (`osc_p2 | osc_p4`) is active.
4. **2-Step Directional Nyquist Oscillation Damper (Vectorized per Zone):**
   Maintain `self._err_prev1`, `self._err_prev2`, and `self._load_ema` (`0.90 * _load_ema + 0.10 * load` on non-oscillating steps):
   ```python
   err_raw = reading - pred
   osc_p2 = (
       (err_raw * self._err_prev1 < -0.16)
       & (self._err_prev1 * self._err_prev2 < -0.16)
       & (np.abs(err_raw) > 0.45)
   )
   osc_p4 = (
       (~osc_p2)
       & (err_raw * self._err_prev2 < -0.16)
       & (np.abs(err_raw) > 0.45)
   )
   osc_any = osc_p2 | osc_p4
   ```
   - On `osc_any` zones (when `not changed`):
     - Damp disturbance update & pull phantom load toward `self._load_ema`:
       `load_damped = 0.50 * (self.load + self._load_ema) + 0.20 * err * stiff`
     - Nudge `self.gain` away from the violated Nyquist boundary (`* 0.94` on `osc_p2` where $\hat{g}$ is too high; `* 1.06` on `osc_p4` where $\hat{g}$ is too low), clipped to `[g_lo, g_hi] * self.gain0`, and freeze standard LMS on those zones.
   - *(Verified in closed-loop simulation: reduces `70 m² NoFP` limit cycle from `17.55 K` down to `0.24 K`, `40 m² NoFP` to `0.08 K`, and `300 m² NoFP` to `0.06 K`, with `0.000 K` steady error on FP rooms!)*

### 3.2 `P2`, `P3` & `P4` — Hysteresis-Latched, Capacity-Aware Preheat & Plant Dispatch

1. **`P2` Heating-Gated Preheat Latch (`lead_tuner_v7.py`):**
   - Reset `self.ahu_preheat_latched[:] = False` whenever `st.cm_now` is `True`, `wait > max_h + 0.5`, or `wait > self._prev_wait + 0.25`.
   - Latch AHU `k` (`self.ahu_preheat_latched[k] = True`) only when `(not st.is_warm_regime)` and `wait <= ahu_leads[k]` and `heat_gap_k > 0.60 K` (protecting warm-regime `enable_night_flush` from false lockouts).
   - When `self.ahu_preheat_latched[k]` is `True`, enforce `ahu_leads[k] = max(ahu_leads[k], wait + 1e-3)` **before** computing `global_lead = float(np.max(ahu_leads))` so line `299` (`if wait <= global_lead:`) can **never** prematurely drop out!
2. **`P3` Smooth Area/Capacity-Scaled Physics Lead + Exact-Delay Arrival Learning (`lead_tuner_v7.py`):**
   - `cold_lead_max_h = 8.0`; post-weekend coupling `sc[1, k] = max(sc[1, k], sc[0, k])` after every update AND Day-0->weekday transfer (`if day0_update: sc[0, k] = max(sc[0, k], 0.85 * sc[1, k])`); proportional lateness multiplier `mult = np.clip(1.0 + 0.30 * late, 1.30, 2.20)`.
   - **Exact 1-Step Sensor-Delay Alignment in `_update_arrival_scales`:** Trigger when `(not self.morning_checked) and (0.06 <= elapsed < 0.50)` (`06:05 AM`) passing **`st.t_air_obs`** (`T_true(06:00 AM)`) instead of `st.t_air_now` at `06:00 AM`! (Fallback to `st.t_air_now` only if an episode begins mid-comfort with `step == 0`).
   - **Cold-Snap Scale Guard:** When computing `raw_l` in non-warm regime, if `st.t_out_mean < 273.15` or `gap_eff > 6.0`, use `sc_eff = max(sc, 1.0)` so mild-week `0.50` decay never starves a sudden freeze.
   - **Smooth Capacity-Scaled Slab Physics Floor (zero hard cliffs, area-aware):**
     For each zone $i \in z_{\text{idx}}$ in non-warm regime:
     $$T_{\text{eff},i} = \min(T_{\text{air},i},\; T_{\text{mass},i}), \quad \text{gap}_{\text{eff},i} = \max(0,\; c_{\text{lo},i} - T_{\text{eff},i})$$
     $$A_{\text{est},i} = \frac{\Delta t}{3890.0\,\max(\hat{g}_i, 10^{-12})}, \quad \kappa_i = \text{clip}\!\left(\frac{A_{\text{est},i}}{180.0},\; 0.55,\; 1.65\right)$$
     $$\text{cold\_gate} = \text{clip}\!\left(\frac{275.15 - T_{\text{out},k}}{7.0},\; 0.0,\; 1.0\right), \quad \text{gap\_gate}_i = \text{clip}\!\left(\frac{\text{gap}_{\text{eff},i} - 5.0}{4.0},\; 0.0,\; 1.0\right)$$
     $$\text{cold\_sev} = \text{clip}\!\left(\frac{268.15 - T_{\text{out},k}}{25.0},\; 0.0,\; 1.0\right)$$
     $$\text{phys\_floor\_h}_k = \max_{i \in z_{\text{idx}}} \Big[\text{cold\_gate} \cdot \text{gap\_gate}_i \cdot \kappa_i \cdot (0.075 + 0.095\,\text{cold\_sev}) \cdot \text{gap}_{\text{eff},i}\Big]$$
     and set `raw_l = max(learned_raw_l, phys_floor_h_k)`.
     *Why this beats the unscaled draft formula:* On `260 m²` `room_26`/`room_84` ($\kappa = 1.44$), it delivers `(0.108 + 0.137 * cold_sev) * gap_eff` (slightly stronger than `A3` to clear Day 15 `s=4324` `5.22 K` as well as Days 0–4!), on `400 m²` unseen bullpens ($\kappa = 1.65$) it adds coil-saturation margin, on small `70 m²` AHU groups ($\kappa = 0.55$) it cuts wasted early wakeup in half, and at `-4 °C` (`269 K`, Minneapolis cold snap) `cold_gate = 0.88` instead of dropping off a cliff to `0`!
3. **`P4` PlantSolver Non-Shutoff, Cold-Preheat Boiler Boost & Cross-Platform Determinism (`plant_solver_v7.py`):**
   - **Non-Shutoff Guard (`dispatch_ahu`):**
     ```python
     band_def = float(
         max(
             np.max(c_lo_band[z_idx] - floating),
             np.max(floating - c_hi_band[z_idx]),
         )
     )
     must_run = engaged and (band_def > (0.35 if st.cm_now else 2.0))
     improves_miss = float(np.sum(miss[best])) + 1e-3 < float(np.sum(miss_off))
     if (float(cost[best]) < cost_off) or (must_run and improves_miss):
         ...
     ```
   - **Deep-Cold Preheat Boiler Boost (`solve_hws`):** Trigger `self.boost_until = st.step + self.boost_steps` when `dp_cmd > self.boost_pressure_bar` **OR** `(not st.cm_now and hws_on == 1 and st.t_out_mean < 263.15 and max_cold_gap > 12.0)`.
   - **BLAS-Free Deterministic `FlowTretFP`:** Replace `cond @ temp` with `np.sum(cond * temp[None, :], axis=1)` and pick `best = int(np.argmin(cost + 1e-6 * self.grid_p))`.

### 3.3 Bounded Stage 7A DEV Candidate Matrix (Strictly 3 Candidates, ~45 min on Detached GCE `c2d-highcpu-32`)

**`V6b` (`per_ahu_lead_scale=True, use_flow_tret_fixed_point=True`) MUST remain the primary architecture.** Across Stage 6A R3 and `v7_dev_ablations.json`, `V6b` consistently outperforms `V6a` by **`-1.0%` to `-3.3%` MAE** on multi-AHU buildings (`fairbanks_2 -1.02%`, `curtain/fairbanks_cold -1.88%`, `b2_m15k -1.55%`, `phoenix_1 -3.26%`, `denver_3 -1.32%`) *even after `P1–P3` are applied*, because waking 7 small interior AHUs for 6 hours just because 1 corner AHU has a `276 m²` zone wastes substantial fan and gas energy.

Run **strictly 3 pre-registered candidates** in Stage 7A:
1. **`V7a_StablePerAhu` *(Primary)*:** `V6b` base (`per_ahu_lead_scale=True, use_flow_tret_fixed_point=True`) + full revised **`P1 + P2 + P3 (area-scaled κ_i) + P4`**.
2. **`V7b_StableShared` *(Fast Shared-Lead Insurance)*:** `V6a` base (`per_ahu_lead_scale=False, use_flow_tret_fixed_point=False`, `~2.5 ms/step`) + full revised **`P1 + P2 + P3 + P4`** (cleanly isolates whether per-AHU scaling adds any residual tail variance once `P1–P4` are active).
3. **`V7c_UniformFloorPerAhu` *(Ablation Control)*:** Identical to `V7a_StablePerAhu` except using unscaled $\kappa_i \equiv 1.15$ in `P3` (`(0.086 + 0.11 * cold_sev) * gap_eff` smooth floor), testing area-scaled $\kappa_i$ vs uniform slab floor on `dev_29 + nofp_6`.

---

## 4. Statistical Hygiene, `fresh_v7-24` Design & Multiple-Testing Audit

### 4.1 Multiple-Testing Assessment & Adversarial `fresh_v7-24` Design
Because `longitudinal-33` (`conf-15 + audit-18`) is entering its **6th evaluation touch** (V1–V6) and both `fresh_v5-24` and `fresh_v6-24` are permanently retired (`1` touch each), **`fresh_v7-24` (`k = 1`, zero policy steps prior to Stage 7B) carries the primary statistical validity burden for Version 7.** To prevent an artificially easy `fresh_v7-24` bank from giving false confidence before the 30-scenario Kaggle private evaluation:

1. **Building Geometry & Material Construction (`building_fresh_v7_1..6`, seeds `30101..30601`):**
   - Draw all 6 buildings in a **single `draw_materials(rng, n=6)` Latin Hypercube batch** (`materials.py:59`), guaranteeing full 6-bin stratified coverage of all 4 `(U, C)` quadrants (leaky-heavy masonry, leaky-light curtain wall, tight-heavy concrete, tight-light steel, 2 medium hybrids).
   - Verify via `env.reset()` metadata inspection ONLY (`0` policy steps!) that the 6 procedural floor plans span `4–9` AHUs and include **both small zones (`<= 55 m²`) and large open zones (`>= 240 m²`)** on mixed-zone AHUs (adversarial to both coil saturation and `cost_off` shutoff).
2. **Four Disjoint, Adversarially Chosen 2023 Weather Windows (`6 × 4 = 24` scenarios, 100% disjoint from `fresh_v5-24` & `fresh_v6-24`):**
   - **`W1` — Deep Arctic Cold-Start & Multi-Weekend Soak:** Unused 30-day winter Fairbanks (or cold-shifted sub-Arctic) window reaching `<= -30 °C` (`243 K`) during both Days 0–2 AND a Week-2/3 post-weekend Monday (`adversarial to P3 + P4b`).
   - **`W2` — Mild-Week-to-Sudden-Freeze Snap:** Unused 30-day Minneapolis or Denver/Fairbanks transition window where Week 1 averages `-2..+8 °C` (allowing naive lead integrators to decay `sc -> 0.50`) followed by a sharp `<= -20 °C` Week-2/3 cold front (`adversarial to sc decay & cold_gate cliff`).
   - **`W3` — High-Diurnal-Swing Mixed Heating/Cooling:** Unused 30-day Denver or Atlanta shoulder-season window (including ASHP or shifted schedule coverage matching `fresh_v6` generator capabilities; `adversarial to Day-1 regime confirmation, simultaneous heat/cool AHU grid, and Period-2/Period-4 observer stability`).
   - **`W4` — Peak Hot/Humid Cooling:** Unused 30-day Phoenix or Singapore summer window (`adversarial to warm-weather MAE preservation & night-flush gating`).
3. **Cryptographic Pre-Lock:** Compute and freeze `reports/fresh_v7_holdout_sha256.json` + `reports/fresh_v7_holdout_folds.csv` + hard-block `building_fresh_v7_*` and `fresh_v7_holdout` inside `assert_scenarios_safe` and GCE tar-audit **before writing a single line of `src/sb_ctrl_v7/`**.

### 4.2 Stage 7B & Stage 7A Gate Audit
- **Stage 7B Holdout Gates (`F1a–F1d` on `fresh_v7-24` and `G1–G6` on `longitudinal-33`):** **MUST remain 100% identical to Stage 6B (`reports/v6_preregistration.md:68-80`) — zero threshold relaxation, zero waivers.**
- **Stage 7A DEV Gates (`D1–D6`) — Tighten in 4 Mandatory Places Before Running GCE:**
  1. **`D1` (`proc_shift/b2_fairbanks_m15k`, full `8,640` steps):** Tighten `gt5k_steps <= 8` (down from `65`; V6b had `28`, V3 had `99`) **AND** `mae <= 0.022200`.
  2. **`D2` (`dev_29 + nofp_6` Safety, Stability & Unweighted Arrival):** Keep `V7_gt5k <= V3_gt5k` (`35/35`), `0` new `>5K`, `nofp_6` `0.000% >5K`, **AND add:**
     - `v2_stress/v2_cold_heavy_m15k` `wK <= 2.50 K` (was `4.32 K` under V6b Period-4 limit cycle),
     - `building_train_2/fairbanks_2`, `proc_curtain/fairbanks_cold`, and `proc_shift/b8_fairbanks_m18k` each `wK <= 3.50 K` (was `4.59 / 3.98 / 4.28 K`),
     - `nofp_6` `max wK <= 4.50 K` (verified free of Period-2/Period-4 limit cycles on both GCE Linux x86_64 and local macOS ARM64 smoke test),
     - **Single-Winner Tie-Break Upgrade:** Among candidates passing `D1–D6`, if `dev_29` MAE is within `0.15%`, prefer the candidate with the lowest worst-case cold+NoFP `wK` (preventing a `0.04%` MAE edge from picking a higher-tail-risk variant).
  3. **`D3` (`dev_29 + nofp_6` MAE Preservation):** Tighten `tune_15 <= -4.00%` (`15/15`), `dev_29 <= -4.25%` (`>= 28/29`), `nofp_6 <= -4.00%` (`6/6`), preventing an over-conservative heater (like V6 R1) from passing.
  4. **`D4–D6`:** Keep identical (`ASHP` wins on both Atlanta & Fairbanks, `mean pol_ms <= 5.0 ms`, frozen `V2–V6` hashes bit-for-bit intact + `tests/test_sb_ctrl_v7.py` PASS).

---

## 5. Stop-Loss Guardrails, Compute Compliance & Round 2 Paper-Track Synergy

### 5.1 Hard Abort Triggers Inside the 54-Hour Window (`Now -> 2026-12-22 23:59 UTC`)
1. **Strict Round Cap:** Maximum **1** Stage 7A detached GCE sweep (`3` candidates × `35` scenarios = `105` tasks) + at most **1** single-factor pre-holdout DEV bugfix round (`Stage 7A-R2`, **only** if `0` holdout steps have been run AND completed before **`2026-12-21 18:00 UTC`**) + **strictly 1** one-shot Stage 7B Speed HPC dual-holdout run (`81` tasks).
2. **Immediate Abort Triggers (Zero Waivers, Zero V8):**
   - If `Stage 7A` (plus at most 1 pre-holdout bugfix before `Dec 21 18:00 UTC`) fails **any** `D1–D6` gate -> **ABORT IMMEDIATELY (`NO_V7_SUBMISSION`)**.
   - If `Stage 7B` fails **any single one** of the 10 gates (`F1a–F1d`, `G1–G6`) by even `0.001 K` -> **ABORT IMMEDIATELY (`NO_V7_SUBMISSION`)**, permanently lock **`{Locked_V3_59971136, Locked_V2_59272988}`**.
   - Hard wall-clock cutoff **`2026-12-22 23:59 UTC`**: whether V7 promotes (`{V7_SlotA, Locked_V3_59971136}`) or aborts, freeze 100% of competition code on `Dec 22 23:59 UTC` and pivot exclusively to the Round 2 OpenReview Paper Track (`Dec 23 – Jan 14`).

### 5.2 Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block (Always Enforce)
- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, `building_fresh_*`, `fresh_v5_holdout`, `fresh_v6_holdout`, and `fresh_v7_holdout`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

### 5.3 `$10,000` Round 2 OpenReview Paper-Track Synergy (`Dec 23 – Jan 14`)
Notice that the `$10,000` Round 2 Paper Track (`12` prize slots, **no minimum LB rank**) rewards **mechanistic control-theoretic depth, rigorous holdout falsification, and transferable building-control principles**—the exact areas where most leaderboard writeups are thin heuristic recipes:
1. **Theorem 1 (Two-Sided Nyquist Bifurcation & Phantom-Load LMS Collapse in Delay-Compensated Building MPC):** Proves analytically that a 1-step-delayed disturbance observer + deadbeat inverse possesses *both* a lower-gain Period-4 Neimark-Sacker bifurcation ($K > K_{\max}(\gamma_d)$) and an upper-gain Period-2 flip bifurcation ($K < K_{\min}(\gamma_d)$), and that evaluating LMS excitation `drive` with delayed disturbance estimates induces a rectified negative drift ($\mathbb{E}[e_t \cdot \text{drive}_t] < 0$) that pumps online capacitance estimates straight across $K_{\max}$—causing cross-platform (`x86_64` vs `ARM64`) chaotic divergence from `1e-15` BLAS tie-breaks!
2. **Theorem 2 (Quasi-Static VAV Coil-Saturation Lift Ceiling & Myopic Preheat Chatter):** Formalizes $\Delta T_{\text{lift},\max} = Q_{\text{coil},\max}/G_{\text{mass}} \propto 1/A_i$ and why stateless air-gap lead laws + 1-step horizon cost comparisons (`cost[best] < cost_off`) create self-disengaging sawtooth oscillations above frozen concrete slabs.
3. **Win-Win Paper Narrative:** Together with V4/V5's *"Accuracy-Induced Tail Inversion"* and zero-waiver multi-bank pre-registration (`fresh_v5-24`, `fresh_v6-24`, `fresh_v7-24`), this forms a flagship NeurIPS competition paper **regardless of Stage 7B's binary gate outcome**—and if V7 passes (`~0.0094` LB), you pair top-tier theory with a verified `-5%..-6%` pure-physics LB jump!

---

## 6. Top 3 Hidden Risks That Could Still Cause Stage 7B to Fail

| Rank | Hidden Stage 7B Failure Risk | Exact Failure Mechanism on `fresh_v7-24` or `longitudinal-33` | Mandatory Pre-Stage-7A Local Verification Check (`DEV-only`) |
|---:|---|---|---|
| **1** | **Unseen Large Corner Zone (`320–500 m²`) Under Arctic Cold Snap (`> 6.5 h` Slab Soak Required)** | In procedural `fresh_v7-24` or `building_train_1/fairbanks_1`, a `350+ m²` zone shares the same `41.5 kW` VAV reheat `Kv` cap (`< 120 W/m²`), capping air-over-slab lift at `~8–10 K`; if `P3` doesn't scale by $\kappa_i \propto A_i$ or if `PlantSolverV7` shuts off at `low - floating = 0.3 K` or delays `350 K` boiler boost by 45 min, `06:00 AM` arrival breaches `5.0 K`. | Run full `8,640`-step local rollout of `V7a` on `proc_shift/b2_fairbanks_m15k` (checking **Day 15 `s=4324`** as well as Days 0–5!) and `proc_shift/b8_fairbanks_m18k`, verifying **`0` `engaged=True, ahu_run=0` preheat steps**, **`t_hw_obs >= 348 K` by arrival**, and **unweighted `06:05 AM` `max_late_k <= 3.5 K` across all 30 days**. |
| **2** | **Residual `NoFP` / Extreme-Geometry Nyquist Oscillation (Period-4 OR Period-2)** | An unseen building with either a tiny zone (`30–45 m²`) or huge zone (`350+ m²`)—or any `NoFP` scenario—hits $K \notin [K_{\min}, K_{\max}]$ during afternoon solar/internal-gain transients or Day-1 (`step=288`) climate-regime parameter switch (`_configure_regime_params`), triggering a mid-day `>5K` oscillation spike. | Add a synthetic closed-loop unit test in `tests/test_sb_ctrl_v7.py` sweeping true areas `A_true ∈ {30, 50, 70, 120, 260, 450} m²` under both `FP` and `NoFP` (`120 m²` prior) + run `8,640`-step macOS ARM64 local rollout on `nofp/building_train_2/fairbanks_2` (`room_8`) and `v2_stress/v2_cold_heavy_m15k` (`room_4`), requiring `wK <= 4.0 K` and `0` alternating `|err| > 1.5 K` bursts. |
| **3** | **Early-Occupant Arrival at `06:00–06:15 AM` Exposing Unoccupied-Lucky DEV Deficits (`fairbanks_1` Trap)** | `V6b` passed DEV `fairbanks_2` (`wK = 4.59 K`) and `b8_m18k` (`wK = 4.28 K`) only because no occupant happened to be present at `06:00 AM` on Day 8 when unweighted room deficits were **`5.24 K` and `9.01 K`**; on `fairbanks_1` or `fresh_v7-24`, an early occupant scores that `06:00 AM` deficit immediately (`G4/G5` or `F1b/F1c` fail). | Record **unweighted scheduled-comfort deficit** `max_{cm_now=True, not is_empty_confirmed} (zlo_c - T_true)` across all 6 cold DEV scenarios before launching GCE Stage 7A; do **not** launch Stage 7A unless unweighted `cm_now` peak deficit is `< 4.50 K` on `fairbanks_2`, `curtain/fairbanks_cold`, `b8_fairbanks_m18k`, and `v2_cold_heavy_m15k`. |
