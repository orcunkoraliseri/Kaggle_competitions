# Version 7 (`v11_stable_physics_mpc`) Diagnosis & Pre-Design IMP Review

- **Reviewer Role:** Independent Principal Control Theorist, Building-Energy-Modeling (BEM) Physicist, and Competition Auditor
- **Model:** Gemini Helium
- **Timestamp:** `2026-12-20 18:10 UTC` (`~53.8 h` to Hard Stop `2026-12-22 23:59 UTC`)
- **Audit Mode:** Strictly read-only (`src/`, `scripts/`, `reports/`, `submissions/`, `PROJECT_BOARD.md`, `Prompt/`, and `data/raw/` untouched). Zero holdout trajectory reads (`conf-15`, `audit-18`, `fresh_v5-24`, `fresh_v6-24` unprobed; only allowed aggregate summary `reports/holdout/v6_stage6b/summary.md` read). Zero SSH/SLURM/GCE jobs launched.
- **Files Audited:** `Prompt/v7_diagnosis_imp_evaluator.md`, `reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`, `reports/v7_diag/{v6_cold_morning_dev_trace.json,p4_osc_results.json,v7_dev_ablations.json}`, `src/sb_ctrl_v6/{__init__.py,observer_v6.py,lead_tuner_v6.py,plant_solver_v6.py,switched_mpc_v10.py}`, `src/sb_ctrl/policies/switched_mpc.py` (`L237–L392`), `data/raw/smart_buildings/smart_control/utils/materials.py`, `reports/v6_preregistration.md`, `reports/v6_stage6a_r3/stage6a_summary.md`, `reports/holdout/v6_stage6b/summary.md`.
- **Anti-Reward-Hacking Compliance:** Zero recommendations exploiting `air_source_heat_pump.py`, `RandomizedArrivalDepartureOccupancy`, or any simulator/evaluation loophole.

---

## 1. Verdict & Strategic Go/No-Go Check (`~53.8 h` Left -> `Dec 22 23:59 UTC`)

### Verdict: **`REVISE_V7_DESIGN_FIRST`**

Your DEV forensic diagnosis is **fundamentally correct and high-value**: Bugs 1, 2, and 3 are real, mechanistically verified in code and traces, and fixing them gives a strong, principled shot at turning a `57/57` (`-6.02%` fresh / `-5.01%` longitudinal) pure-physics breakthrough (`~0.0094–0.0095` projected LB vs V3 `0.01000`) into a clean zero-waiver promotion inside **`~10–14 h` of critical-path time** (leaving `~40 h` buffer before `Dec 22 23:59 UTC` and preserving 100% of the 23-day `$10,000` Round 2 Paper Track window).

**However, do NOT code `src/sb_ctrl_v7/` from the current draft spec in Section 4.** Direct line-by-line inspection and exact eigenvalue/matrix checks uncovered **6 concrete mathematical and implementation flaws** in the proposed `P1 / P2 / P3`, candidate matrix, and DEV ablation coverage that can still trigger a Period-4 limit cycle, starve cold corner zones, kill free night flush, or regress unseen mild-to-cold / light-steel / NoFP scenarios.

### Mandatory Edits Before Writing `src/sb_ctrl_v7/`
1. **Fix `P1` stability bounds (FP & NoFP):** Proposed `g_lo_mult = 0.65` with FP still yields $K = (3890/3618)/0.65 = \mathbf{1.654} > K_{\text{crit}}(\gamma_d=0.50) = \mathbf{1.530}$ (and $|\lambda| = \mathbf{1.039}$ in a low-interior-mass slab). Raise FP floor to **`0.70`**, cap FP ceiling at **`1.35`**, update the hard-coded `[0.25, 5.0]` and `[0.35, 4.0]` clips in `observer_v6.py:416-421` (`_configure_regime_params`) to share the exact same bounds, and switch to exact dimensionless Gauss-Newton NLMS (`s = gain0 * drive / (1 + g * G)`, `s0 = 1.0 K`), which fixes the **missing `(1 + g * G)^2` denominator factor** too.
2. **Fix `P1` blind `NoFP` guarantee:** Proposed `g_lo_mult = 0.45` in `NoFP` does **not** stabilize an area-underestimated room (`room_8`: $K = 1.714/0.45 = 3.81 \implies |\lambda| = \mathbf{1.690}$ at $\gamma_d = 0.50$; `40 m^2` room: $K = 6.67 \implies |\lambda| = \mathbf{2.400}$). Make the **adaptive Period-4 oscillation damper + upward `gain` nudge** mandatory in `P1` (not optional), and clamp `nofp_coupled_slab`'s `g_ratio` floor to `0.50` (not `0.35`).
3. **Guard `mode_step` in `observer_v6.py:732-738`:** Freeze `mode_step` on `|err| > 2.0 K` or oscillation-damper steps, and compute `stiff` with `gain` floored at `0.70 * gain0` (FP) during `mode_step` updates so a single cold-morning error cannot permanently bias occupied internal gains toward `40 W/m^2`.
4. **Restrict `P2` preheat latch to cold/mild heating (`not st.is_warm_regime`):** Otherwise latching `engaged[k] = True` permanently disables free night flush (`plant_solver_v6.py:464`: `and (not engaged)`) in Phoenix/Singapore/Riyadh/Atlanta summers.
5. **Fix `P3` discontinuities, holiday decay, and confound with `A4`:** Smooth `phys_floor_h` across `t_out = 268.15 K` and `gap_eff = 8.0 K` (no step cliff!), skip `_update_arrival_scales` decay on `is_empty_confirmed` days, and include **`V7c_PhysLeadBoost`** testing a dimensionless thermal-energy-balance recovery-time floor (no `b2_m15k`-tuned constants) plus a **standalone** cold-only boiler boost (`dp_cmd > 6.0` or `wait <= 1.0 h & engaged` when `t_out < 263 K`) decoupled from `A4`'s rejected `1.35x` ramp.
6. **Close the Stage 7A DEV coverage gap before trusting `A3`:** `v7_dev_ablations.json` only ran partial horizons (`5d` on `b2_m15k` missing `d=15 Mon`, `5d` on `fairbanks_2`, `9d` on `b8_m18k`, skipped `A2/A3` on `v2_cold_heavy_m15k` and `atlanta_1`, and ran **zero** ablations on `nofp/*`, `proc_curtain/fairbanks_cold`, `v2_light_steel_minn`, `v2_ashp_fairbanks`, or any warm station). Add full 30-day Stage 7A coverage plus explicit stability and mild-to-cold-snap checks.

---

## 2. Forensic Audit of the Three Root Causes — What Was Missed

### 2.1 Verification of Table 2 Eigenvalues (Exact Match — Plus a Critical Assumption Gap)

I reproduced your 6-state linearized matrix numerically from `observer_v6.py:719-782` and `plant_solver_v6.py:282`:
- With $a_p = a_m = 0.88$, $b_m = 0.88$, $b_p = 0.88 K$, and `stiff * b_m = 1` (assuming `g_hat * G_hat == g_true * G_true`):
  - $\gamma_d = 0.85$: $K_{\text{crit}} = \mathbf{1.341}$, $\lambda = -0.184 \pm 0.983j$ (`3.58` steps); $K=2.4 \implies |\lambda|=1.894$; $K=4.0 \implies |\lambda|=2.721$. **Exact match.**
  - $\gamma_d = 0.50$: $K_{\text{crit}} = \mathbf{1.530}$, $\lambda = -0.072 \pm 0.997j$ (`3.83` steps). **Exact match.**
  - $\gamma_d = 0.35$: $K_{\text{crit}} = \mathbf{1.664}$, $\lambda = -0.034 \pm 0.999j$ (`3.91` steps). **Exact match.**

**Critical Hidden Gap in Table 2:** Real buildings do **not** satisfy $a_p = a_m$ or $G_{\text{true}} = \hat{G}$. Re-running the exact `ObserverV6` matrix with actual `materials.py` / `observer_v6.py` parameters (`g0 = 300/(3890*A)`, true air cap `3618 J/(m^2*K)` $\implies g_{\text{true}}/g_0 = 1.0752$, `g0 * coupling0 = 300*12.45/3890 = 0.960`) gives:

| Case | `gamma_d` | `g_rat` (`g/g0`) | $K = g_{\text{true}}/\hat{g}$ | $|\lambda_{\max}|$ | Period (steps) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| FP, heavy slab (`g0*G=1.05`, `g_true/g0=0.82`, `room_4`) | `0.85` | `0.35` | `2.34` | **`1.391`** | `3.49` | **Unstable (explains `V6b`)** |
| FP, heavy slab (`g0*G=1.05`, `g_true/g0=0.82`, `room_4`) | `0.85` | `0.65` | `1.26` | `0.661` | `3.39` | Stable |
| FP, heavy slab (`g0*G=1.05`, `g_true/g0=0.82`, `room_4`) | `0.50` | `0.65` | `1.26` | `0.596` | non-osc | Stable |
| **FP, low interior mass (`coup_true=0.35*coup0`, `g_true/g0=1.075`)** | `0.85` | **`0.65`** | **`1.65`** | **`1.307`** | **`3.87`** | **UNSTABLE!** |
| **FP, low interior mass (`coup_true=0.35*coup0`, `g_true/g0=1.075`)** | **`0.50`** | **`0.65`** | **`1.65`** | **`1.039`** | **`4.16`** | **UNSTABLE even at `P1`!** |
| **FP, low interior mass (`coup_true=0.35*coup0`, `g_true/g0=1.075`)** | **`0.50`** | **`0.70`** | **`1.54`** | **`0.965`** | `4.24` | Marginally stable |
| **NoFP `room_8` (`g_true/g0=1.714`, `coup=coup0/clip(g_rat,0.35,4)`)** | `0.85` | `0.25` | `6.86` | **`2.934`** | `3.82` | **Explosive (`V6b_nofp`!)** |
| **NoFP `room_8` (`g_true/g0=1.714`)** | **`0.50`** | **`0.45`** | **`3.81`** | **`1.690`** | **`3.99`** | **UNSTABLE even at `P1`!** |
| **NoFP `room_8` (`g_true/g0=1.714`)** | **`0.50`** | **`0.65`** | **`2.64`** | **`1.291`** | **`3.99`** | **UNSTABLE!** |
| **NoFP `40 m^2` room (`g_true/g0=3.0`)** | **`0.50`** | **`0.45`** | **`6.67`** | **`2.400`** | **`4.00`** | **Explosive!** |

Also notice one critical nuance the root-cause report understated: **in `p4_osc_results.json`, `V6a`, `OnlyPerAhuLead`, `OnlyFlowTretFP`, AND `V6b` ALL hit `min_g_rat = 0.350` on `v2_cold_heavy_m15k` `room_4`.** `V6a` is **not** inherently immune to Bug 1; it simply escaped the `0.35` cliff on a luckier path.

### 2.2 Missed Algebraic Bug Inside `observer_v6.py:760-766` (LMS Missing `(1 + g * G)^2`)

For `pred = (T + g * Q) / (1 + g * G)` with `drive = Q - G * pred`, the exact derivative is $\partial\text{pred}/\partial g = \text{drive} / (1 + g G)$. So Levenberg-Marquardt / NLMS is:
$$\Delta g = \eta \cdot \text{err} \cdot \frac{\text{drive}/(1+gG)}{(\text{drive}/(1+gG))^2 + \lambda^2} = \eta \cdot \text{err} \cdot \frac{(1+gG)\cdot\text{drive}}{\text{drive}^2 + (\lambda(1+gG))^2}$$
`observer_v6.py:764-766` correctly placed `(1 + g*G)` in the numerator, **forgot to multiply `400.0` by `(1 + g*G)` in the denominator**, AND forgot to scale `400.0` by room area (`1/gain0`).

Numeric single-step $|\Delta g / g_0|$ at `err = 3.0 K`, `g * G = 1.0`, `gain_rate = 0.043`:

| Room Area `A` | `drive` (W) | Old `400 W` (`observer_v6.py`) | Proposed `25 * A` | Exact GN (`s0 = 1.0 K`) |
|---:|---:|---:|---:|---:|
| `70 m^2` | `400 / 1500 / 3000` | `29.3% / 14.6% / 7.7%` | `2.9% / 6.6% / 5.8%` | `2.7% / 6.3% / 5.7%` |
| `120 m^2` | `400 / 1500 / 3000` | `50.2% / 25.0% / 13.1%` | `1.8% / 5.4% / 6.7%` | `1.6% / 5.0% / 6.4%` |
| `260 m^2` | `400 / 1500 / 3000` | **`108.7% / 54.1% / 28.5%`** | `0.8% / 2.9% / 5.1%` | `0.8% / 2.7% / 4.8%` |
| `300 m^2` | `400 / 1500 / 3000` | **`125.5% / 62.5% / 32.9%`** | `0.7% / 2.6% / 4.6%` | `0.7% / 2.4% / 4.3%` |

Note that even with `25 * A` or exact GN at `s0 = 1.0 K`, `err = 3.0 K` still yields **`6.3–6.7%`** in one step — which is why **`|err| <= 2.0 K` gain-freeze + `|Δg/g| <= 0.03` relative clip** are both essential alongside exact GN!

### 2.3 Specific Checks Requested (Failure Modes 4, 5, 6 + Edge Cases)

1. **Failure Mode 4 (Missed) — Occupied-Hours & Early-Preheat 1-Step AHU `ON/OFF` Shutoff (`plant_solver_v6.py:439`):**
   - **Verified YES — this bug is real and quantitatively dangerous.** At `-35 °C` (`238.15 K`), `recirc = 0.70`, `t_ret = 294 K`, `mixed = 277.25 K` (below grid `sat_min = 285 K`, so `supply = 277.25 K`):
     - Normal 10-zone AHU (`q_max = 1.5 m^3/s`, `P = 200 Pa`, 1 cold corner room needing `25 kW` coil + 9 warm rooms at `MIN_DAMPER`): `cost_on ≈ 26.0 kW` (`25.0` coil + `1.0` weighted fan). **`dispatch_ahu` shuts the entire AHU `OFF` whenever 1-zone `miss_off < 0.87 K`!**
     - Large 10-zone AHU (`q_max = 4.0 m^3/s`, `P = 600 Pa`, 1 cold room needing `41 kW` coil + 9 warm rooms at `MIN_DAMPER`): parasitic tempering of the 9 warm rooms (`19.9 kW`) + weighted fan (`7.2 kW`) + cold coil (`41.0 kW`) = **`68.2 kW`**. **`dispatch_ahu` shuts the entire AHU `OFF` whenever 1-zone `miss_off < 2.27 K`!**
   - **Direct interaction with `P2` + `P3`:** With `5–8 h` lead (`steps_left = 60..96`) and a `20–25 K` deficit, the linear target ramp `low = t_est + (c_lo - t_est) / steps_left` only sets `low - t_est ≈ 0.25–0.42 K`! If only `1–3` perimeter zones lag colder than warmer core zones during early preheat, `cost_off` (`30 kW * 0.35 * 3 = 31.5 kW`) can stay **below `cost_on`**, causing `dispatch_ahu` to keep the AHU `OFF` for hours **even when `P2` latched `engaged = True`**, wasting `P3`'s extra lead! (It also risks occupied-hours chatter near `~1–2 K` on a single corner zone when the AHU has `9` warm rooms — note `engaged_off_occ_steps = 1327` in `fairbanks_2`, though many of those are `cost_off == 0` floating steps.)
   - **Fix note:** Consider adding a small minimum-run penalty/hysteresis during occupied cold weather or `engaged` preheat only if `max(lo_g - floating) > 0.15 K` AND only as a tested check (first measure how many `engaged_off_occ` and `engaged_off_pre` steps actually have `cost_off > 0` on DEV!).

2. **Failure Mode 5 (Missed) — Unprotected `mode_step`, `_configure_regime_params` Clip, & `NoFP` Flat `q_max` Fallback:**
   - `observer_v6.py:732-738`: `mode_step += 0.50 * sign * err * stiff` has no outlier gate (`|err| > 2.0 K`) and uses unfloored `gain` inside `stiff`. One cold-morning transition mismatch biases occupied internal gain permanently (capped only at `40 W/m^2`).
   - `observer_v6.py:416-423`: Day-1 regime flip hard-codes `ratio` clip `[0.25, 5.0]` and `coupling` clip `[0.35, 4.0]`, bypassing V7's `g_lo_mult / g_hi_mult` if you only edit `update()`.
   - `observer_v6.py:686-692`: When `has_floor_plan=False` and `std(q_max) <= 0.05` (uniform VAV sizing, e.g. missing sensor fallback), `area_m2` stays `120 m^2` even for `30–40 m^2` or `280 m^2` rooms — making `NoFP` rely on `gain` converging without crashing.

3. **Sudden Cold-Snap After a Mild Week (`sc = 0.50`):**
   - `P3`'s `phys_floor_h = (0.09 + 0.11 * cold_sev) * gap_eff` (`t_out < 268.15 K`, `gap_eff > 8.0 K`) strongly protects **deep** cold snaps (`OAT = -30 °C, T_eff = -10 °C -> 5.60 h` vs V6 `sc=0.5` `1.23 h`; `OAT = -25 °C, T_eff = -5 °C -> 4.22 h` vs `1.03 h`).
   - **Gaps remaining:**
     - Step discontinuity at `t_out = 268.15 K` (`-5 °C`) and `gap_eff = 8.0 K`: e.g. at `OAT = -2 °C` (`271.15 K`) after a mild `+15 °C` week (`sc = 0.50`) and `T_eff = +8 °C` (`gap = 12.9 K`), `phys_floor_h = 0.0 h` and V6 wakes only **`0.52 h` (31 min)** before arrival!
     - At `OAT = -20 °C`, if `gap_eff = 7.9 K` (slab still cooling), `phys_floor_h = 0.0 h`.
     - If Week 1 is mild (`sc -> 0.50`) and Monday Week 2 drops to `-12 °C`, smooth ramp + floor `sc >= 0.85` when `t_out < 273.15 K` (or smooth `phys_floor_h` down to `t_out = 278.15 K`, `gap_eff > 3 K`) closes the hole cleanly without waking up warm/mild buildings.

4. **Boiler Idle-to-`350 K` Slew Lag (`plant_solver_v6.py:545-560`):**
   - Verified `COIL_WK = 125.40 W/(K * sqrt(bar))`. At `dp = 20 bar`, `t_sa = 277 K`: **`t_hw = 313.5 K -> 20.5 kW`**, `320 K -> 24.1 kW`, `335 K -> 32.5 kW`, vs **`350 K -> 40.9 kW`** (**2× capacity**!). Note also raising `SAT` from `277 K -> 285 K` drops `q_water` from `40.9 -> 36.5 kW` (though warmer air adds `cond * ΔT`).
   - **In `v6_cold_morning_dev_trace.json`, `15/19` late arrivals on `v2_cold_heavy_m15k` had `t_hw_obs < 349 K` (min `332.5 K`, max late `2.40 K`)**, and `1/17` on `b8_fairbanks_m18k` had `t_hw_obs = 345.0 K` (`2.78 K` late).
   - `A4` **confounded** `BoilerPrecharge` with the wasteful `1.35x` front-loaded ramp, so boiler precharge was **never ablated alone**. Even without waking the boiler before preheat, lowering `boost_pressure_bar` from `9.0 -> 6.0` (only when `t_out < 263.15 K` and `engaged` and `wait <= 1.5 h`) costs almost zero standby loss and prevents entering arrival at `332–345 K`.

5. **Cooling / Summer / ASHP / Shift-Schedule / Holiday Regressions:**
   - **Warm-regime night flush:** `P2` latch **will block free night flush** (`plant_solver_v6.py:464`) if enabled in `is_warm_regime`. Gate `P2` to `not st.is_warm_regime`.
   - **Light-steel cold buildings:** Empirical `phys_floor_h = 7.04 h` at `-34 °C` ignores thermal mass (`tau`, `gain`, `q_max`), so a light-steel building in Fairbanks could wake 4–5 h too early and burn avoidable gas/electricity.
   - **Holidays (`is_empty_confirmed`):** `lead_tuner_v6.py:240-245` runs `_update_arrival_scales` even on confirmed-empty holidays (decaying `sc` right after a holiday setback), and `P3` will preheat empty holidays longer before `empty_confirm_cold_h = 0.50` triggers.
   - **ASHP (`v2_ashp_fairbanks` / `v2_ashp_atlanta`):** `_update_plant_detector` (`observer_v6.py:581-616`) is unaffected by `P1/P2/P3`, and ASHP sets `water_eff = t_hw_max` immediately (no boiler slew lag). Must still be checked in Stage 7A because `P3` changes morning warm-up hours.
   - **Shifted schedules (`v2_shift_sched_0820`):** `_lead_class_for` and `elapsed` both parameterize on `self.morning_start_hour` — clean.

6. **Cross-Platform Determinism (`macOS ARM64` vs `GCE Linux x86_64` vs `Kaggle Linux x86_64`):**
   - Exact mechanism: `V6b_nofp` sits on an **open-loop unstable (`|\lambda| = 2.934`) trajectory** coupled to discrete `np.argmin(cost)` switching (`plant_solver_v6.py:438`). A `1e-15` BLAS/FP rounding delta in `nb_mat @ T` or `cond @ T` amplifies by `2.93^32 ≈ 10^15` in **just 32 steps (`2.7 h`)**, flipping `0 >5K` into `9 >5K / 8.60 K` (`s=8439 -> 8440`, `g_rat: 0.423 -> 0.250`, `load: +33.65 <-> -17.87 kW`).
   - `P1` fixes cross-platform sensitivity **only if** $|\lambda_{\max}| < 1$ across the entire reachable `(g_rat, G_hat, G_true)` domain — which requires our `P1` edits above (especially the adaptive oscillation damper + upward `gain` nudge in `NoFP`).

---

## 3. Exact Equation-Level Specification Critique (`P1`, `P2`, `P3` & Stage 7A Matrix)

### 3.1 `P1` — Provably Stable Delay-Compensated Observer (`observer_v7.py`)
- **(a) `cold_disturbance_rate`:** Set **`0.50`** universally (matches warm default; raises Table 2 $K_{\text{crit}}$ from `1.341 -> 1.530` and guarantees zero cross-platform sensitivity near the boundary) **AND** include the **adaptive Period-4 damper** as a mandatory safety net for blind `NoFP` / unmodeled plants:
  - Trigger (per zone `i`, skipping `changed` mode transitions): if `err_t[i] * err_prev2[i] < 0.0` **and** `abs(err_t[i]) > 1.5` **and** `abs(err_prev2[i]) > 1.5` (also consider checking `err_t * err_prev1 < 0` if `|err_t| > 2.0` to catch Period-2/3 drift!), set `damp_steps[i] = 12`, drop effective disturbance rate for zone `i` to **`0.25`**, **and nudge `gain[i] *= 1.10`** (clipped to `g_hi_mult * gain0[i]`).
  - *First-principles proof:* Period-4 divergence **only** occurs when $K = g_{\text{true}}/\hat{g} > K_{\text{crit}} > 1.3$, which unambiguously means $\hat{g}$ is too small. Moving $\hat{g}$ upward directly pulls the eigenvalue inside the unit circle — even in blind `NoFP`.
- **(b) Normalized `drive` denominator:** Use **exact dimensionless Gauss-Newton NLMS** in $\theta = g / g_0$ space:
  $$s_i = \frac{g_{0,i} \cdot \text{drive}_i}{1 + g_i G_i} \quad [\text{K}], \qquad \Delta\theta_i = \eta \cdot \text{err}_i \cdot \frac{s_i}{s_i^2 + s_0^2}, \qquad s_0 = 1.0\text{ K}$$
  Equivalently in raw `drive` units, `drive_ref = (1.0 + g * G) / gain0` (strictly superior to `25 * area_m2` because it is invariant to `area_m2`, `j_m2`, **and** `(1 + g * G)`).
- **(c) Per-step clip & outlier/transition freeze:** Clip `|\Delta g / g| <= 0.03` per step (`±3%`, still allows `~2.4×` adaptation over `30` excited steps / `2.5 h`), and freeze `gain` whenever `changed` (`applied[-3].cm_now != rec2.cm_now`) **or** `abs(err) > 2.0 K` **or** `damp_steps > 0` (except the upward recovery nudge). Keep `load` updating normally (only `gain` and `mode_step` freeze on `|err| > 2.0 K`).
- **(d) Physical capacitance bounds (applied identically in BOTH `update()` AND `_configure_regime_params()`!):**
  - `has_floor_plan = True`: **`g_lo_mult = 0.70`**, **`g_hi_mult = 1.35`** (covers `g_air_exact / g0 = 3890/3618 = 1.075` plus sub-step envelope coupling `~0.78–0.86` seen in `room_4`, while keeping worst-case $K \le 1.536$ even in low-mass rooms — $|\lambda| = 0.965 < 1$ at $\gamma_d = 0.50$!).
  - `has_floor_plan = False`: **`g_lo_mult = 0.45`**, **`g_hi_mult = 4.00`** (still covers `276 m^2` and `30 m^2` rooms relative to `120 m^2` default; stability relies on exact GN + `±3%` clip + mandatory Period-4 damper & upward `gain` nudge, **not** the floor!).
- **(e) `NoFP` `nofp_coupled_slab`:** Clamp `g_ratio` in `self.coupling = self.coupling0 / np.clip(g_ratio, 0.50, 4.0)` (caps spurious coupling amplification at `2.0×` instead of `2.86×`, still accurate for `240 m^2` rooms).
- **(f) `mode_step` safety (`observer_v6.py:732-738`):** Freeze on `|err| > 2.0 K` or `damp_steps > 0`; cap effective `gain` denominator in `stiff` at `max(gain, 0.70 * gain0)` when `has_floor_plan=True`.

### 3.2 `P2` Preheat Latch & `P3` Cold-Start Lead (`lead_tuner_v7.py`)
- **`P2` Latch:** Apply **only when `not st.is_warm_regime`** (preserves free night flush in cooling climates!). Latch `ahu_preheat_latched[k] = True` once `wait <= ahu_leads[k]` and reset on `cm_now == True` or `wait > max_h + 0.5` or `is_empty_confirmed == True`.
- **`P3` Floor Critique:** `phys_floor_h = (0.09 + 0.11 * cold_sev) * gap_eff` is **slightly over-coupled to heavy Fairbanks** (`b2_m15k` -> `7.04 h` even on light-steel buildings!) and has **two step discontinuities** (`t_out = 268.15 K`, `gap_eff = 8.0 K`).
  - **Recommended smooth baseline (`V7a / V7b`):** Ramp `cold_sev = clip((275.15 - t_out) / 37.0, 0.0, 1.0)` and `gap_w = clip((gap_eff - 3.0) / 5.0, 0.0, 1.0)` smoothly:
    `phys_floor_h = gap_w * (0.05 + 0.13 * cold_sev) * gap_eff` (zero discontinuity at `-5 °C` or `8 K`; at `-34 °C, gap=35.9 K` gives `~6.4 h`; at `-2 °C, gap=12.9 K` still protects mild-to-cold snaps with `~1.05 h`!). Retain `cold_lead_max_h = 8.0 h`, Monday `sc[1, k] = max(sc[1, k], sc[0, k])`, proportional lateness update `clip(1 + 0.30 * late, 1.30, 2.20)` with Day-0->weekday transfer, and skip `_update_arrival_scales` when `is_empty_confirmed`.
  - **Recommended cleaner physics alternative (`V7c`):** Replace `phys_floor_h` with a **dimensionless thermal-energy-balance recovery time** (analogous to V3 `switched_mpc.py:297-328`, using `observer`'s own `gain`, `coupling`, `load_now`, `q_max`, `COIL_WK * sqrt(20) * (350 - t_sa)` — zero building-specific magic constants!). That automatically wakes **heavy masonry** early (`~6–8 h`) and **light steel** late (`~1.5–2.5 h`)!

### 3.3 Primary Choice & Bounded Stage 7A Candidate Matrix (`3` Candidates, Detached GCE `c2d-highcpu-32`)
- **Primary expectation (`V6b` vs `V6a`):** In Stage 6A R3, `V6b_PerAhuLead` beat `V6a_Physics` by `-0.33%` on `dev_29` (`-0.50%` on `train_proc_8`, `-0.21%` on `nofp_6`) at only `+1.05 ms/step` (`3.56` vs `2.51 ms`). Per-AHU lead scaling stays worthwhile **once `P1–P3` kill the chaos** — but keeping `V7b_StableShared` in the 3-candidate run is a smart hedge (`~2.5 ms/step`, simpler state, fewer independent integrators that can lag).
- **Exact 3-candidate Stage 7A Matrix (`3 × 35 = 105` full 8,640-step DEV episodes, `~35–45 min` GCE):**
  1. **`V7a_StablePerAhu`:** `V6b` base (`per_ahu_lead_scale=True, FlowTretFP=True`) + revised `P1` (`γ=0.50`, exact GN, `0.70/1.35` FP, `0.45/4.0` NoFP, `coup_ratio >= 0.50`, mandatory damper + upward gain, guarded `mode_step`) + `P2` (cold/mild only) + `P3` (smooth floor, `8 h` cap, Monday coupling, proportional update).
  2. **`V7b_StableShared`:** `V6a` base (`per_ahu_lead_scale=False, FlowTretFP=False`) + identical revised `P1 + P2 + P3`.
  3. **`V7c_PhysLeadBoost`:** `V7a` base, replacing empirical `phys_floor_h` with **thermal-energy-balance recovery time** + cold-only boiler boost trigger (`dp_cmd > 6.0` when `t_out < 263.15 K` and `engaged`, **without** `A4`'s `1.35x` ramp).

---

## 4. Statistical Hygiene, `fresh_v7-24` Design & Multiple-Testing Audit

- **Multiple-Testing Reality:** `longitudinal-33` (`conf-15 + audit-18`) is now being evaluated across a **6th controller version** (`V1–V6`; labeled "5th touch" in `v6_stage6b/summary.md` since V1 predated `pooled-33`), and both `fresh_v5-24` and `fresh_v6-24` are permanently spent. Treat **`fresh_v7-24` (`k = 1`, zero-touch, SHA-256 locked)** as the **true statistical primary gate**, and recognize `longitudinal-33` strictly as a non-regression safety floor.
- **Adversarial `fresh_v7-24` Composition (`6` new buildings, `seeds 30101..30601`, `4` disjoint 2023 weather/shift windows = `24` episodes):**
  - **Buildings (`6`):** Deliberately cover **all 4 material quadrants** (`materials.py:16-18`) — (1) leaky heavy masonry, (2) tight heavy concrete, (3) leaky light steel / curtain wall, (4) tight light panel, (5) large-area multi-AHU (`8–10` AHUs, mixed core + corner zones to stress `plant_solver_v6.py:439`!), and (6) **small-room / asymmetric-zone geometry** (stressing `NoFP` & `ObserverV7` area scaling; also test `1` or `2` ASHP buildings if the generator supports plant switching, plus varied `morning_start` / `evening_start` shifts!).
  - **Weather Windows (`4` disjoint from `fresh_v5-24` and `fresh_v6-24`):**
    1. **Deep Arctic January** (Fairbanks/coldest unused window, `<-30 °C` Day 0–5 + deep Monday `d=8/15`).
    2. **Mild-to-Cold-Snap Transition** (e.g., Minneapolis/Denver/Fairbanks shoulder window: mild Week 1 to drive `sc -> 0.50`, sudden `-20..-30 °C` snap in Week 2 — directly adversarial to `P3`!).
    3. **Hot Humid / Extreme Cooling** (Phoenix/Miami/Singapore unused summer window — adversarial to `P2` night-flush & `P1` cooling tracking).
    4. **Swing / Mixed-Heating-Cooling** (Denver/Atlanta/Riyadh shoulder — adversarial to Day-1 regime classifier & `ON/OFF` shutoff).
  - Lock `bank_sha256` and `folds_csv_sha256` with `env.reset()` check **only** (`0` policy steps), hard-block `building_fresh_v7_*` / `fresh_v7_holdout` in `assert_scenarios_safe` and GCE tar audits, and freeze `reports/v7_preregistration.md` before writing `src/sb_ctrl_v7/`.
- **Stage 7B Holdout Gates (`F1a–F1d`, `G1–G6`):** Keep **ALL 10 gates 100% identical to Stage 6B** — **zero relaxation, zero waivers.**
- **Stage 7A DEV Gate Tightening (`D1–D6` + `D7`):**
  - Tighten **`D1`** (`b2_fairbanks_m15k`, full `8,640` steps including `d=15 Mon`): **`gt5k_steps <= 15`** (was `65`), `mae <= 0.022500` (was `0.023500`), `worst_k <= 5.00 K` (target `0 >5K`, allowing buffer only on extreme `-34 °C` unsolvable physics).
  - Tighten **`D2`**: Keep `nofp_6` `0.000% >5K` **and add `nofp_6` `max wK <= 4.50 K`**, plus add **`D2b` Stability Check**: zero Period-4 limit cycles on all `35` episodes (no zone with `|T(t) - T(t-1)| > 3.5 K` alternating sign `>= 3` times in any 8-step window outside `changed` transitions, and `min(gain / gain0) >= 0.70` on all FP scenarios).
  - Add **`D7` Warm/ASHP Non-Regression vs V6b**: No warm station (`phoenix`, `singapore`, `v2_hot_riyadh_p10k`) or ASHP scenario regresses MAE by `> +0.50%` vs Stage 6A R3 `V6b_PerAhuLead`.

---

## 5. Stop-Loss Guardrails & Round 2 Paper-Track Synergy

### Hard Abort Triggers Inside the `53.8 h` Window
- **Max 1 Stage 7A GCE round** (`~45 min`), **max 1 single-factor Stage 7A R2 amendment** (strictly allowed only if Stage 7A fails a single clear DEV gate and R2 launches before **`2026-12-22 06:00 UTC`**), and **max 1 Stage 7B Speed HPC one-shot dual holdout** (must launch before **`2026-12-22 18:00 UTC`**).
- **Abort immediately -> Lock `{V3 59971136, V2 59272988}`** if:
  1. `fresh_v7-24` + `reports/v7_preregistration.md` aren't locked by `2026-12-21 06:00 UTC`, OR
  2. Stage 7A fails `D1–D7` after at most 1 single-factor R2 (or misses `2026-12-22 12:00 UTC`), OR
  3. Stage 7B fails **any** of `F1a–F1d` / `G1–G6` (zero waivers, zero V8!).
- **Strict Final Cutoff:** `2026-12-22 23:59 UTC`. `Dec 23 – Jan 14` (23 full days) goes 100% to the `$10,000` Round 2 OpenReview Paper Track.

### Paper-Track Synergy (Win-Win Regardless of Stage 7B Outcome)
Your V4 -> V5 -> V6 -> V7 arc is now an **unusually strong NeurIPS-caliber systems & control paper** whether V7 lands `~0.0094` LB or locks `0.01000`:
1. **Theorem 1 (Delay-Induced Period-4 Nyquist Limit Cycle under Unnormalized Online Capacitance LMS):** Closed-form critical gain ratio $K_{\text{crit}}(\gamma_d)$ + real empirical demonstration where a `1e-15` ARM64-vs-x86_64 FP delta bifurcates a `0 >5K` controller into an `8.60 K` Period-4 limit cycle (`|\lambda| = 2.93`).
2. **Timescale-Separation Failure (Mid-Preheat Self-Disengagement Chatter):** Stateless air-only lead gating coupling to fast air (`3.6 kJ/(m^2*K)`) vs frozen slab (`10–40×` heavier), producing `-1.8..-4.0 K` pre-arrival air crashes.
3. **Accuracy-Induced Tail Inversion:** Four iterations (`V4, V5, V6`, and `OptSplitV4`) crushing mean MAE (`57/57` unseen wins, `-6.02%`) while failing rare `5.0 K` quadratic-cliff tails on `1–2` extreme scenarios — proving aggregate-MAE benchmarks systematically reward fragile controllers.
4. **Pre-Registered Zero-Waiver Validation Protocol:** Three consecutive rejected high-MAE candidates with SHA-256 locked fresh holdouts — rare rigor in ML-for-energy papers (with V7 providing the clean ablation closing the loop if it passes!).

---

## 6. Top 3 Hidden Risks That Could Still Cause Stage 7B to Fail

| # | Hidden Risk | Why It Can Break a Zero-Waiver Gate (`F1b/F1c/G4/G5`) | Concrete Pre-Stage-7A Verification Check |
|---:|---|---|---|
| **1** | **Single Cold Corner Zone Starved `OFF` by `plant_solver_v6.py:439` (`cost_on >= cost_off`)** | On a large 10-zone AHU at `-35 °C`, parasitic tempering of 9 warm rooms pushes `cost_on` to `~26–68 kW`, so `dispatch_ahu` shuts the AHU **`OFF`** even when `P2` latched `engaged=True` whenever 1 cold zone misses by `< 0.87–2.27 K` (early linear ramp has `miss ~ 0.35 K`!). | Add a **read-only DEV probe** on `b2_fairbanks_m15k`, `proc_curtain/fairbanks_cold`, and `v2_cold_heavy_m15k` counting `engaged_off_preheat` and `engaged_off_occ` steps where **`cost_off > 0.0` AND `max(lo_g - floating) > 0.25 K`**. If `> 10` steps exist near cold peaks, add a small `engaged`-only cold-morning hysteresis floor before Stage 7A. |
| **2** | **Blind-`NoFP` or Low-Mass Slab Still Crossing `|\lambda_{\max}| >= 1` (Cross-Platform Instability)** | If `NoFP` starts with `std(q_max) <= 0.05` (`120 m^2` fallback for a `35 m^2` room) or a transient pulls `gain` down, `g_lo_mult = 0.45` alone yields `|\lambda| = 1.69..2.40` — recreating the `V6b_nofp` ARM64-vs-Linux cliff. | Run a **unit + closed-loop perturbation test** (`tests/test_sb_ctrl_v7.py`): (a) synthetic `6`-state & full-2R2C eigenvalue sweep over all `(g_rat, coup_true/coup0, A)` quadrants, and (b) `nofp/building_train_2/fairbanks_2` (full `8,640` steps) with **`±1e-12` Gaussian sensor/obs jitter** comparing `0` vs perturbed trajectories — require `0 >5K`, `0` Period-4 alerts, and `|ΔMAE| < 0.05%`. |
| **3** | **Unseen Mild-to-Cold Snap (`sc -> 0.50`) or Heavy-Building Boiler Slew (`t_hw < 349 K`)** | `v7_dev_ablations.json` never tested `d=15 Mon` on `b2_m15k`, a mild-Week-1 -> `-25 °C`-Week-2 snap (where `sc` decays to `0.50`), `v2_light_steel_minn`, or standalone boiler boost (`v2_cold_heavy` had `15/19` late arrivals at `t_hw_obs = 332.5..347 K`, half coil power!). | Run a **synthetic DEV cold-snap stress test** (splicing 7 mild Atlanta/Denver days into 7 Fairbanks days inside `assert_scenarios_safe`-approved DEV dirs) plus full `8,640`-step `b2_m15k`, `v2_light_steel_minn`, `v2_ashp_fairbanks`, and `proc_curtain/fairbanks_cold` before freezing `src/sb_ctrl_v7/` for Stage 7A. |

---

## 7. Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, `building_fresh_*`, `fresh_v5_holdout`, `fresh_v6_holdout`, and `fresh_v7_holdout`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).
