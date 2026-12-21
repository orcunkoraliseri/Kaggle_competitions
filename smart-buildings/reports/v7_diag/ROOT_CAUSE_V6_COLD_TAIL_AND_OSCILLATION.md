# Version 6 (`074d6bede30ca821`) DEV Root-Cause Diagnosis: Cold-Morning Tail & Period-4 Limit-Cycle Instability

- **Timestamp:** `2026-12-20 17:52 UTC`
- **Holdout Hygiene:** **Strictly DEV-only** (`assert_scenarios_safe` enforced across every diagnostic and ablation run; **0** diagnostic steps executed on `conf-15`, `audit-18`, `fresh_v5-24`, or `fresh_v6-24`). Frozen packages `src/sb_ctrl/` (`2992711848bcfa11`), `src/sb_ctrl_v3/` (`238f96383688d7e3`), `src/sb_ctrl_v4/` (`d5418871dc2730fc`), `src/sb_ctrl_v5/` (`ef36608fea4efe6a`), and `src/sb_ctrl_v6/` (`074d6bede30ca821`) remain bit-for-bit untouched.
- **Triggering Context:** Stage 6B one-shot dual holdout (`reports/holdout/v6_stage6b/summary.md`, Speed `1818945`/`1818946`, `81/81 0:0`) returned **`NO_V6_SUBMISSION`** (zero waivers) despite `V6b_PerAhuLead` winning **`57/57` (100%)** unseen scenarios (`fresh_v6-24`: **`-6.02%`**, `24/24` wins, `35` vs V3 `52` total `>5K`; `longitudinal-33`: **`-5.01%`**, `33/33` wins, all 6 stations `-2.19%..-10.77%`), solely because two extreme Fairbanks scenarios breached the `5.0 K` comfort safety gate (`building_fresh_v6_5/fbx_jan10`: `35 >5K`, `8.031 K` vs V3 `4.357 K`; `building_train_1/fairbanks_1`: `0.506% >5K`, `7.051 K` vs V3 `4.560 K`).
- **Saved Forensic Artifacts:**
  - `reports/v7_diag/v6_cold_morning_dev_trace.json` (`12` full 8,640-step DEV traces: `V6a_Physics` & `V6b_PerAhuLead` across the 6 coldest DEV scenarios, via `scripts/v7/diagnose_v6_cold_morning_dev.py`)
  - `reports/v7_diag/p4_osc_results.json` (`6` targeted Period-4 oscillation isolators on `v2_cold_heavy_m15k` & `nofp/building_train_2/fairbanks_2`)
  - `reports/v7_diag/v7_dev_ablations.json` (`25` counterfactual DEV physics ablation runs)

---

## Executive Summary: Three Distinct, Mechanistically Proven Bugs

Full step-by-step DEV forensic traces + exact linearized closed-loop eigenvalue analysis isolated **three independent first-principles flaws** in `src/sb_ctrl_v6/`—including a **hidden Period-4 closed-loop oscillation instability** that was invisible in aggregate MAE tables:

1. **Bug 1 — Closed-Loop Period-4 Nyquist Limit Cycle Driven by Unnormalized `gain` LMS & Unphysical Capacitance Floor (`observer_v6.py:231, 740-774`):**
   - **Exact Linear Control Theory Proof:** For `ObserverV6`'s 1-step-delayed deadbeat disturbance observer + deadbeat plant inverse (`plant_solver_v6.py:282`), let $K = g_{\text{true}} / \hat{g}$ be the plant-to-model thermal-gain ratio and $\gamma_d = \text{disturbance\_rate}$ (with 5-min air persistence $a \approx 0.88$). The 6-state linearized closed-loop matrix crosses the unit circle at:
     - **`cold_disturbance_rate = 0.85` (V6 default):** **$K_{\text{crit}} = 1.341$** ($\hat{g}/g_{\text{true}} < 0.746$), dominant unstable eigenvalue $\lambda = -0.184 \pm 0.983j$ -> **exact Period-3.6 to Period-4.0 limit cycle (`3.58–3.79` steps)**! At $K = 2.4$, $|\lambda_{\max}| = 1.894$ (period `3.72` steps); at $K = 4.0$, $|\lambda_{\max}| = 2.721$ (period `3.79` steps).
     - **`disturbance_rate = 0.50`:** $K_{\text{crit}} = 1.530$ ($\hat{g}/g_{\text{true}} < 0.654$, period `3.83` steps).
     - **`disturbance_rate = 0.35`:** $K_{\text{crit}} = 1.664$ ($\hat{g}/g_{\text{true}} < 0.601$, period `3.91` steps).
   - **Simulator Physics Proof (`data/raw/smart_buildings/smart_control/utils/materials.py:25`):** *"The interior AIR node is deliberately never drawn. Room air is room air."* Verified across training `config.gin` files: `floor_height_cm = 300.0`, `interior_cv_density = 1.2`, `interior_cv_heat_capacity = 1005.0` -> **universal interior air capacitance = `3,618.0 J/(m²·K)`** across all constructions (only facade/wall/slab densities vary). Thus when `has_floor_plan == True`, `g_lo_mult = 0.35` (`11,100 J/(m²·K)`) is completely unphysical and allows $K \approx 2.4 > K_{\text{crit}} = 1.341$.
   - **Dimensional Bug in LMS Step (`observer_v6.py:760-769`):** `gain_rate * err * (1 + g*G) * drive / (drive^2 + 400^2)` uses an **unnormalized `400 W` denominator** independent of room area `A`, even though `gain0` scales as $1/A$ (`6.4e-4 K/W` for `120 m²`, `2.6e-4 K/W` for `300 m²`). When net `drive` crosses `~400–1,500 W` with `err = -3 K`, a **single 5-minute step drops `gain` by `50%–130%` of `gain0`**, slamming `gain` directly into the `0.35 * gain0` (or `0.25 * gain0` in NoFP) floor and detonating a self-sustaining Period-4 limit cycle!
   - **Direct Empirical Proof on DEV (`reports/v7_diag/p4_osc_results.json`):**
     - `v2_stress/v2_cold_heavy_m15k` (`room_4`, `118.4 m²`, Day 16 `ch=08:05`): Under `V6a` (`win_wK = 0.022 K`) and `OnlyFlowTretFP` (`win_wK = 0.027 K`), `g/g0 ≈ 0.81` and `load ≈ -2.5 kW`. Under `V6b_PerAhuLead`, `g/g0` crashed to **`0.350`** ($K \approx 2.34$), triggering a Period-4 limit cycle (`296.7 K <-> 289.7 K`, `load: -12.8 <-> +7.4 kW`, `coil: 0 <-> 41.3 kW`, **`wK = 4.32 K`**) that vanished only after `g/g0` climbed back above `~0.60` (`g/g_true ≈ 0.74`)!
     - `nofp/building_train_2/fairbanks_2` (`room_8`, true area `~70 m²`, NoFP `120 m²`, true `g/g0 = 1.714`, Day 29 `ch=13:35`): On macOS ARM64 (different FP tie-break than GCE Linux), `V6b_PerAhuLead` crashed `g/g0` from `0.423 -> 0.250` in **one single step** (`s=8439 -> 8440`), spiking `coupling/coupling0` to `2.857`, slamming `load` between `-22.3 kW` and `+39.0 kW`, and driving a violent Period-4 limit cycle (`299.6 K <-> 285.4 K`, **`wK = 8.60 K`, `9 >5K` steps** in the middle of the afternoon!). Under `V6a_nofp` on the exact same machine, `room_8` held `g/g0 = 1.714`, `win_wK = 0.011 K`.
     - **Counterfactual Fix Proof:** Adding `A1_GainFloor` (`g_lo_mult = 0.65` with FP, `0.45` NoFP + freeze `gain` on mode transitions) on `v2_cold_heavy_m15k` **eliminated the oscillation (`wK 4.32 K -> 1.75 K`) AND improved MAE by `-0.28%` (`0.034043 -> 0.033949`)**!

2. **Bug 2 — Mid-Preheat Self-Disengagement Chatter (`lead_tuner_v6.py:281-336`):**
   - `compute_targets` recomputes `engaged[k] = (wait <= ahu_leads[k])` statelessly every 5 minutes using instantaneous air temperature `t_air_now` (`g_gap = max(c_lo - t_air_now)`), with **no hysteresis latch** and **no slab-temperature awareness**.
   - On every cold morning, room air (tiny capacitance) warms rapidly while the concrete slab (`t_mass_now`) remains frozen (`260–277 K`). As soon as air rises `3–5 K`, `g_gap` shrinks -> `ahu_leads[k]` drops below `wait` -> **the controller turns AHU `k` completely OFF mid-preheat**, letting the frozen slab + `-25 °C` exterior crash air temperature back down `-1.8 K` to `-4.0 K` right before arrival!
   - **Direct Trace Evidence (`v6_cold_morning_dev_trace.json`):**
     - `off_pre` (engaged-window OFF steps): `b2_fairbanks_m15k`: **`395` (`V6b`) / `498` (`V6a`)**; `building_train_2/fairbanks_2`: **`246` / `420`**; `proc_curtain/fairbanks_cold`: **`147` / `157`**; `b8_fairbanks_m18k`: **`137` / `136`**.
     - `building_train_2/fairbanks_2` (`s=270..279`, Day 0): `s=270` wakes (`zT=274.75`, `zM=276.36`, `rawH=1.54 >= h_to=1.50`); at **`s=273`** (`h_to=1.25`), air warmed to `279.25` -> `rawH` drops to `1.18 < 1.25` -> **`run=0`**, air crashes `279.25 -> 277.41 (-1.84 K)`; at **`s=278`** (`h_to=0.83`), air reaches `284.12` -> `rawH=0.80 < 0.83` -> **`run=0`**, air crashes **`284.12 -> 280.56 (-3.56 K)`** just 50 min before arrival!
     - `proc_shift/b8_fairbanks_m18k` (`s=2277 -> 2283`, Monday Day 8): `zT` drops `275.81 -> 271.78 (-4.03 K)` mid-preheat while `zM = 261.7 K`!
   - **Counterfactual Fix Proof (`A2_Latch`):** Latching AHU `k` engaged once morning preheat starts (until `cm_now=True`) cut `b2_fairbanks_m15k` `>5K` **`26 -> 18` (`-31%`)**, `wK 8.46 -> 7.71 K`; `fairbanks_2` `wK 4.59 -> 4.03 K` **AND improved MAE `-0.25%`**; `b8_fairbanks_m18k` `wK 4.28 -> 3.43 K` (`-0.85 K`).

3. **Bug 3 — Cold-Start (`Day 0/1`), Slow Flat `1.30x` Ramp & Decoupled Monday (`lc=1`) Starvation (`lead_tuner_v6.py:133-189, 294`):**
   - `ahu_lead_scales` initializes to `1.0` for both weekday (`lc=0`) and post-weekend Monday (`lc=1`) with `cold_lead_h_per_k = 0.08` and `cold_lead_max_h = 6.0 h`.
   - On Day 0/1 with a `19–27 K` deficit (`zT = 267–275 K`, `zM = 269–276 K`), `rawH = 0.08 * 19.2 = 1.54 h` — so a heavy Fairbanks building sleeps until **`04:30 AM`**, leaving only 90 min of heating even though the water reheat coil physically saturates at **`41.5 kW`** (`dp = 20 bar`, `t_hw = 350 K`).
   - After an `8.79 K` arrival miss (`b2_fairbanks_m15k` Day 1), `sc` only increases by a flat `* 1.30` (`1.0 -> 1.30`). Worse, weekday (`lc=0`) starts at `1.0` independently on Day 2 (`7.40 K` late), `1.30` on Day 3 (`5.79 K` late), `1.69` on Day 4 (`3.46 K` late)! And on Week-2 Monday (`d=8`), Monday `lc=1` lags behind weekday `lc=0` (`sc[1] < sc[0]`) despite following a 60-hour unheated weekend!
   - **Direct Trace Evidence:** On `b2_fairbanks_m15k`, **26 of the 28 `>5K` steps** occurred in Days 0–5 while `sc` slowly crawled `1.0 -> 1.3 -> 1.69 -> 2.2`, plus `d=15` Monday (`5.22 K`) hitting the `6.0 h` lead cap. On `fairbanks_2`, **all 3 peaks >= 2.5 K** occurred on Days 0–2 (`4.59 / 4.11 / 3.60 K` at `sc = 1.0`) and **0 peaks** occurred in Days 4–29 once `sc >= 2.2`! On `proc_curtain/fairbanks_cold` (`3.98 K`) and `b8_fairbanks_m18k` (`4.28 K`), the single worst peak occurred on **Week-2 Monday (`d=8`)**.
   - **Counterfactual Fix Proof (`A3_ColdLead` = `A1 + A2` + slab-aware cold-start physics floor `min(t_air, t_mass)` when `t_out < 268.15 K` & `gap_eff > 8 K`, proportional lateness update, Monday `sc[1] >= sc[0]` coupling, `cold_lead_max_h = 8.0 h`):**
     - `proc_shift/b2_fairbanks_m15k` (Days 0–5): **`>5K: 26 -> 0`**, **`wK: 8.46 K -> 3.03 K` (`-5.43 K`!)**, `MAE +0.25%` vs V6b (still ~`-10%` vs V3).
     - `building_train_2/fairbanks_2` (Days 0–5): **`wK: 4.59 K -> 2.03 K` (`-56%`)**, **`MAE -0.41%` BETTER than V6b!**
     - `proc_shift/b8_fairbanks_m18k` (Days 0–9): **`wK: 4.28 K -> 0.19 K` (`-96%`)**, **`MAE -0.17%` BETTER than V6b!**

4. **Falsified Lever (`A4` — Aggressive Boiler Precharge + `1.35x` Front-Loaded Ramp):**
   - Adding `A4` on top of `A3_ColdLead` regressed MAE by **`+0.46%` to `+1.38%`** across all 3 cold cases (`b2_m15k +1.30%`, `fairbanks_2 +0.87%`, `b8_m18k +1.55%`) for negligible extra peak reduction (`0.08–0.39 K`). **Reject `A4`'s front-loaded ramp** in V7.

---

## Complete DEV Forensic & Counterfactual Tables

### Table 1: Full 8,640-Step DEV Cold-Stress Baseline Trace (`reports/v7_diag/v6_cold_morning_dev_trace.json`)

| DEV Cold Scenario | Config | MAE | `>5K` Steps | `>3.5K` Steps | `wK` (K) | Worst Peak `(day, dow, ch, zone)` | `off_pre` Steps | Primary Failure Mode |
|---|---|---:|---:|---:|---:|---|---:|---|
| `proc_shift/b2_fairbanks_m15k` | `V6a` | `0.021686` | `28` | `71` | `8.46` | `d=0, Mon 05:55, room_26` | `498` | Cold-start `sc=1.0` + mid-preheat shutoff + `6h` cap (`d=15`) |
| `proc_shift/b2_fairbanks_m15k` | `V6b` | `0.021335` | `28` | `69` | `8.46` | `d=0, Mon 05:55, room_26` | `395` | Same (`26/28` `>5K` in Days 0–5; `d=15` `5.22 K`) |
| `building_train_2/fairbanks_2` | `V6a` | `0.009932` | `0` | `5` | `4.59` | `d=0, Mon 05:55, room_26` | `420` | Cold-start `sc=1.0` + mid-preheat shutoff (`s=273, 278`) |
| `building_train_2/fairbanks_2` | `V6b` | `0.009826` | `0` | `5` | `4.59` | `d=0, Mon 05:55, room_26` | `246` | Same; 0 peaks >= 2.5 K after Day 3 |
| `nofp/building_train_2/fairbanks_2` | `V6a` | `0.009926` | `0` | `6` | `4.71` | `d=1, Tue 05:55, room_84` | `441` | Cold-start `sc=1.0` (`room_8` rock-solid `0.011 K`) |
| `nofp/building_train_2/fairbanks_2` | `V6b` | `0.009897` | **`9`** | `19` | **`8.60`** | **`d=29, Mon 13:35, room_8`** | `255` | **Period-4 limit cycle (`g/g0 -> 0.250`, `c/c0=2.86`, `ld ±39 kW`)** |
| `v2_stress/v2_cold_heavy_m15k` | `V6a` | `0.033754` | `0` | `0` | `1.67` | `d=15, Mon 06:05` | `93` | Stable (`room_4` `g/g0=0.81`, `0.022 K`) |
| `v2_stress/v2_cold_heavy_m15k` | `V6b` | `0.033795` | `0` | `4` | **`4.32`** | **`d=16, Tue 08:05, room_4`** | `80` | **Period-4 limit cycle (`g/g0=0.350`, `ld -12.8..+7.4 kW`)** |
| `proc_curtain/fairbanks_cold` | `V6a` | `0.033346` | `0` | `2` | `3.98` | `d=8, Mon 06:15, room_22` | `157` | Week-2 Monday `lc=1` under-lead + mid-preheat chatter |
| `proc_curtain/fairbanks_cold` | `V6b` | `0.032684` | `0` | `2` | `3.98` | `d=8, Mon 06:15, room_22` | `147` | Same |
| `proc_shift/b8_fairbanks_m18k` | `V6a` | `0.043742` | `0` | `5` | `4.04` | `d=8, Mon 07:15, room_12` | `136` | Week-2 Monday frozen slab (`254 K`) + mid-preheat chatter |
| `proc_shift/b8_fairbanks_m18k` | `V6b` | `0.043712` | `0` | `8` | `4.28` | `d=8, Mon 07:15, room_12` | `137` | Same (`zT` crashed `-4.03 K` at `s=2283` mid-preheat) |

### Table 2: Linearized Closed-Loop Stability Thresholds ($a = 0.88$, 1-Step Delay + Disturbance Observer)

| `disturbance_rate` ($\gamma_d$) | Critical Gain Ratio $K_{\text{crit}} = g_{\text{true}} / \hat{g}$ | Unstable Floor $\hat{g}/g_{\text{true}}$ | Dominant Eigenvalue at $K_{\text{crit}}$ | Oscillation Period (Steps) | $|\lambda_{\max}|$ at $K=2.4$ | $|\lambda_{\max}|$ at $K=4.0$ |
|---:|---:|---:|---|---:|---:|---:|
| **`0.85` (V6 Cold Default)** | **`1.341`** | **`< 0.746`** | `-0.184 ± 0.983j` | **`3.58`** | **`1.894`** | **`2.721`** |
| **`0.50` (V6 Warm Default)** | **`1.530`** | **`< 0.654`** | `-0.072 ± 0.998j` | **`3.83`** | `1.587` | `2.297` |
| `0.35` | `1.664` | `< 0.601` | `-0.034 ± 1.000j` | `3.91` | `1.438` | `2.090` |

### Table 3: 25-Run DEV Counterfactual Ablation Summary (`reports/v7_diag/v7_dev_ablations.json`)

| DEV Scenario (Horizon) | `V6b_Base` MAE (`>5K`, `wK`) | `A1_GainFloor` | `A2_Latch` (`A1+A2`) | **`A3_ColdLead` (`A1+A2+A3`)** | `A4_FullStack` (`A1..A4`) |
|---|---|---|---|---|---|
| `proc_shift/b2_fairbanks_m15k` (`1,440` = 5d) | `0.033311` (`26`, `8.46 K`) | `0.033287` (`26`, `8.41 K`) | `0.033351` (`18`, `7.71 K`) | **`0.033396` (`0`, `3.03 K`)** | `0.033828` (`0`, `2.64 K`) |
| `building_train_2/fairbanks_2` (`1,440` = 5d) | `0.017437` (`0`, `4.59 K`) | `0.017432` (`0`, `4.59 K`) | `0.017393` (`0`, `4.03 K`) | **`0.017366` (`0`, `2.03 K`)** | `0.017517` (`0`, `1.67 K`) |
| `proc_shift/b8_fairbanks_m18k` (`2,600` = 9d) | `0.042077` (`0`, `4.28 K`) | `0.042108` (`0`, `4.25 K`) | `0.042088` (`0`, `3.43 K`) | **`0.042004` (`0`, `0.19 K`)** | `0.042657` (`0`, `0.11 K`) |
| `v2_stress/v2_cold_heavy_m15k` (`4,660` = 16d) | `0.034043` (`0`, `4.32 K`) | **`0.033949` (`0`, `1.75 K`)** | *(skipped)* | *(next in V7)* | `0.034280` (`0`, `0.17 K`) |
| `building_train_8/atlanta_1` (`1,440` = 5d) | `0.002559` (`0`, `0.04 K`) | *(skipped)* | *(skipped)* | *(zero mild trigger)* | `0.002566` (`0`, `0.04 K`) |
