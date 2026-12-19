# Post-Stage-4D General Strategic & Technical IMP Review (`V5` vs. Clean-Sheet vs. `\$15,000` Paper Track)

- **Reviewer Role:** Independent Principal Competition Strategist, Optimal-Control / MPC Researcher, and Building-Energy-Modeling (BEM) Auditor (Repo-Aware Read-Only Audit)
- **Date:** `2026-12-19` (`27` days to `2027-01-15 23:59 UTC`; Entry/Merger `2027-01-03`)
- **Audit Scope & Compliance:** Strictly read-only inspection of disk reports (`reports/v4_coldtail_diag/ROOT_CAUSE.md`, `reports/holdout/v4_stage4d/summary.md`, `reports/v4_stage4c/stage4c_summary.md`, `reports/v4_stage4a/{tier1_summary,oracle_bound,wave1_forensic_autopsy,wave1b_summary,wave1c_summary}.md`, `reports/v4_preregistration.md`, `IMPLEMENTATION_PLAN_V4.md`, `COMPETITION_BRIEF.md`, `reports/deep_research_v4/{ROUND3_V4_RESEARCH_SYNTHESIS,prompt_1_sb26_round1_scan}.md`), controller source (`src/sb_ctrl_v4/{switched_mpc_v8,observer_v4}.py`, `src/sb_ctrl_v3/switched_mpc_v7.py`, `src/sb_ctrl/{topology.py,policies/switched_mpc.py,policies/supervisory.py}`, `scripts/v4_stage4a/wave1c_tomography.py`), and Round 2 `sbsim` source (`air_handler.py`, `air_source_heat_pump.py`, `boiler.py`, `hot_water_system.py`, `pump.py`, `vav.py`, `simulator.py`, `simulator_flexible_floor_plan.py`, `simulator_building.py`, `setpoint_schedule.py`, `randomized_arrival_departure_occupancy.py`, `setpoint_energy_carbon_regret.py`, `base_setpoint_energy_carbon_reward.py`, `energy_scale.py`, `electricity_energy_cost.py`, `natural_gas_energy_cost.py`, `evaluate.py`, `kaggle_evaluation/gateway.py`, `run_floor_generator.py`, `run_scenario_generator.py`). **Zero edits to protected trees, zero holdout re-runs, zero remote compute.**

---

## Executive Verdict

> **PRIMARY VERDICT: `A_TIMEBOXED_V5_THEN_PAPER` — with a HARD `Dec 22 23:59` Kill Clock and a Sharp Pivot in Paper Framing**
>
> Spend **`<= 3 days` (`Dec 19–22`)** executing a strictly scoped, zero-feature-creep surgical **`src/sb_ctrl_v5/`** fix (symmetric `H`-step `ON`-vs-`OFF` `Graph-2R2C` switch guard + two newly audited `switched_mpc_v8.py` code bugs) validated once against a **fresh untouched procedural unseen-building bank (`fresh_unseen-24`)** plus `conf-15 + audit-18`. Pass all gates -> push V5 once and lock `{V5, V3}`; fail any gate -> lock `{V3 59971136, V2 59272988}` with zero waivers. Then dedicate **`100%` of `Dec 23 – Jan 14` (`23` full days)** to the OpenReview Paper Track—**not** because V5 will win leaderboard money (it will not: `~0.00990` still wins `\$0`), but because **closing the Accuracy-Induced Tail Inversion loop end-to-end is the single highest-leverage upgrade to your Paper Track win probability and journal-transfer value.**

---

## 1. Strategic Verdict & 27-Day Allocation (`Dec 19 -> Jan 15`)

### 1.1 Brutally Honest Expected Value (EV) Math

First, strip away optimism about the prize pools:
- **Leaderboard Track (`\$25,000` total, NO Kaggle medals, NO Kaggle points):** Top-heavy payout (`~\$5,750` for 1st, scaling down across top finishers). Today (`Dec 19`), you sit at **`0.01000` (`#757 / 1,156`)** while `#1 = 0.00814 (-18.6%)`, `Top 1% (rank 11) = 0.00854 (-14.6%)`, `Top 5% (rank 57) = 0.00877 (-12.3%)`, and `Top 10% (rank 115) = 0.00897 (-10.3%)`. Over the final 27 days, the prize cutoff will likely tighten to `~0.0080–0.0084`. **Moving from `#757` to `#650` (`0.00990`) OR even burning 20 days to reach `#120` (`0.00895`) yields exactly `\$0`, `0` medals, and `0` Kaggle points.**
- **Research Paper Track (`\$15,000` total across Round 1 + Final Paper Awards, OpenReview):** Part of the `\$15,000` pool was already allocated to Round 1 paper awards (Nov 2026); the remaining Final Paper Track pool (est. `~\$7,500–\$10,000` across tiered awards—verify exact remaining split on Kaggle/OpenReview!) rewards **Transfer/Generalization, Multi-Objective Balance, Methodological Innovation, and Rigorous Diagnostics/Reproducibility**. Importantly, Round 1 already accepted pure diagnostic/audit papers (e.g., Chu Te on scenario variance; Huq on metric/negative results), and organizers explicitly praised simulator-bug audits (`PR #2`, `PR #3`).

| Strategic Option | Time Split (`Dec 19 -> Jan 15`) | Realistic Final LB | `P(LB Cash)` × Avg Payout | `P(Paper Award)` × Avg Payout | **Total Cash EV** | **Scientific / Career ROI** |
|---|---|---:|---:|---:|---:|---|
| **`A_TIMEBOXED_V5_THEN_PAPER` (PICK)** | `3d` V5 (`Dec 19–22`) + `23d` Paper (`Dec 23–Jan 14`) | `~0.00990` (if pass) / `0.01000` (fallback) | `0% × \$0 = \$0` | **`25%–35% × \$1,800–\$2,500`** | **`\$450 – \$875`** | **HIGHEST:** Closed discovery-to-resolution paper + `PR #4` conservation audit + ASHRAE 62.1 audit + direct bridge to *Applied Energy* / *TMLR* / `OpenUBEM` portfolio |
| **`B_LOCK_NOW_AND_FULL_PAPER`** | `0d` V5 + `26d` Paper | `0.01000` (`#757`) | `0% × \$0 = \$0` | `15%–20% × \$1,500–\$2,000` | `\$225 – \$400` | **MEDIUM:** Unresolved `NO_V4_SUBMISSION` reads like an unfinished self-bug post-mortem; weaker peer-review closure |
| **`C_CLEAN_SHEET_LEADERBOARD_PUSH`** | `20d` Rewrite + `6d` Rushed Paper | `~0.00885–0.00915` (best case `#70–#200`) | `2% × \$2,500 = \$50` | `5% × \$1,500 = \$75` | `\$125` | **LOW / NEGATIVE:** High risk of landing `#100` (`\$0`, `0` medals) while sabotaging the paper and exhausting holdout |

### 1.2 Why `A` Dominates `B` (and Why `C` Is a Value Trap)

1. **Why NOT `C_CLEAN_SHEET_LEADERBOARD_PUSH`:** Even though Section 2 proves strictly legal physics can reach `~0.0088–0.0091` (not `0.0094–0.0099`), bridging `-18.6%` to prize money (`<= 0.0083`) strictly legally in 20 days requires simultaneously landing 4–5 interacting subsystems (6-param RLS + conformal margins, clean PM tomography, unlatched multi-timescale optimal start, pre-dawn free economizer, event-driven part-load AHU cycling) without breaking Arctic tail safety or leaking holdout. Your empirical velocity across V1→V4 (`0.01032 -> 0.01000 -> ~0.00993`) proves a `-18%` clean-sheet leap in 20 days has `< 2–3%` success probability, while destroying the paper track.
2. **Why `A` Beats `B`:** Going from `23` to `26` paper-writing days has near-zero marginal utility for an author who already manages 10 active BEM/ML journal papers. Conversely, spending **`<= 3` strictly capped days (`< \$3` GCE + 1 Speed HPC array)** to close the **Accuracy-Induced Tail Inversion** story with a principled, verified V5 fix (`H`-step switch guard) turns the paper's centerpiece from *"we found a bug in our own V4 and aborted"* into *"we discovered a general hybrid-MPC failure mode where better plant physics degrades tail safety, derived the exact horizon-mismatch mechanism, and proved a symmetric multi-step switch guard resolves it across `57` unseen scenarios (`0.000% >5K`, `-0.7%` MAE, `-1.5%` blind-building `NoFP`)."*
3. **Hard Guardrail on `A`:** Zero leaderboard chasing inside V5. Do **not** add RLS rewrites, occupancy tomography, or night-flush into `src/sb_ctrl_v5/`. If V5 fails any pre-registered gate by `Dec 22 23:59`, stop immediately, lock `{V3, V2}`, and enter `Dec 23` completely unburdened.

---

## 2. Blind-Spot Audit — Are We Wrong About the `0.01000 -> 0.00814` Gap?

### 2.1 Direct Challenge: Your "`~0.0094–0.0099` Legal Ceiling" Claim Is Wrong by `~6%–10%`

Your evidence dossier claims V3 is "pinned against physical actuator floors" (`P_stat = 200 Pa`, `rec = 0.70`, `fight = 0`, `comf = 0.4%–2.3%`) and therefore clean legal physics tops out around `~0.0094–0.0099`. **That conclusion commits a classic local-vs-global optimality fallacy:**
- Being at `P_stat = 200 Pa, r = 0.70, fight = 0` only proves V3 is near the **1-step steady-state actuator floor conditional on (i) the AHU staying ON continuously, (ii) all zones being assumed occupied, (iii) early heuristic pre-conditioning, and (iv) thick `0.12–0.22 K` margins under distorted `0.72 / 0.65` energy weights.**
- Look at your own `reports/v4_stage4a/tier1_summary.md` (`L25-45`):
  - **`U_pre` is `29.3%–32.4%`** of total 30-day MAE on `fairbanks_2`, `fairbanks_8`, and `atlanta_1` (`22.6%–24.7%` on ASHP scenarios)!
  - **`O_off` is `0.0%–0.2%`** while **`T_dis < 305 K`** (throttled reheat coils paying `30%` freezing OA across all 10 zones!) occurs on **`31.0%–51.5%`** of heating steps!
  - **`38.4%–45.3%`** of `06:00–09:00` and `13:00–19:00` zone-steps are empty, and V3 releases `0%` of individual empty zones.
  - Even on identical `train-30` buildings, **`V3` (`0.00690`) already trails `EDITH` (`0.0066`) by `4.4%`**—and `V3`'s `Public LB / train-30` ratio (`0.01000 / 0.00690 = 1.448×`) is virtually identical to `EDITH`'s (`0.00947 / 0.0066 = 1.435×`) and `Chen et al.`'s (`0.01184 / 0.00850 = 1.393×`).
- Furthermore, the November published frontier (`EDITH = 0.00947`, `Shieh & Fu v1y = 0.00961`, `Rudra = 0.00968`) was **not** a physical lower bound: none of those single papers combined all known legal levers at once (`Shieh & Fu` had zero per-zone departure tracking and held `T_hw = 350 K` 24/7; `Rudra` had `O_off = 1.1%` and no 6-param RLS / night-flush / tank drain; `EDITH` lacked `PR #3` flow `T_ret` and `18:55` lag trim).

### 2.2 Three Genuinely Untested / Prematurely-Killed Strictly Legal Mechanisms (`>= 2%` Each)

1. **Bug-Free Pure-PM Per-Zone Occupancy Disaggregation (`-2.5%` to `-3.7%`) — Prematurely Killed by a Morning-Miss Coding Bug!**
   - **Source-Verified Bug in `scripts/v4_stage4a/wave1c_tomography.py:165-173`:** `W1c_R7b_ZeroFPImpulsePM` tried to track morning arrivals (`n_arr_cert + n_arr_uncert`) and set `tau_susp = min(15.0, 65.0 - 3.8 * sig_loc)`. Whenever a true morning arrival's `+70 W` pulse was attenuated below `15 W` by cooling chiller modulation (`singapore_4`, `phoenix_6`), heavy thermal mass (`v2_cold_heavy_m15k`), or convection swaps, that zone was **omitted from `suspect`**, leaving `n_arr_cert + n_arr_uncert == 0` so `n_ub == 0` at `13:00` **falsely released an occupied room for the entire afternoon** (`1,172` FP steps / `9.96%` FPR in Singapore; `19.77%` FPR in `v2_cold_heavy_m15k`)!
   - Yet on clean heating scenarios even that buggy code achieved `99.85%` precision on `fairbanks_2` (`-0.79%`), `99.55%` on `atlanta_1` (`-2.95%`), and `99.21%` on `v2_ashp_atlanta` (`-3.82%`), and your own lag-honest PM oracle `W1b_D2_OmniPM_Lagged` confirmed **`-3.70%` across `T8` (`8/8` wins, up to `-6.09%`)**.
   - **Untested Legal Path:** Never infer emptiness from missed AM arrivals. Initialize every zone full (`n_ub(13:00) = m_cap`) at `13:00`, subtract exact `PR #3` airflow-weighted `T_ret` cross-talk, and apply a multi-step matched filter (`lag +1/+2/+3` decay profile) conditioned strictly on `ΔN_t < 0` departures (note: **causal AM release** cannot recover the `-3.85%` AM oracle because `p_t` normalizes by `N_t` in `setpoint_energy_carbon_regret.py:216-219`, so holding unarrived rooms cold at `06:00` when `N_t = 2` risks catastrophic `0.6 / 2` comfort spikes!).

2. **True Multi-Timescale Unlatched Optimal Start + Isolated Chiller-OFF Pre-Dawn Free Economizer (`-2.0%` to `-3.5%` combined)**
   - **Why `W1b_R5` Didn't Falsify Optimal Start:** `W1b_R5` capped `t_v3` at `min(t_v3, 1.15 + 0.45 * max(0, t_v3 - 1.15))` while keeping V3's slow `precond_convex_exp = 1.90` ramp, V3's `lock_h = 0.25 h` (`05:45` full-band landing when `T_out < 0 °C`, `switched_mpc_v8.py:930-931`), and V3's heuristic `soak_mult * precond_slab_frac` (`switched_mpc.py:315-333`). Even a crude `0.55x` scale on `fairbanks_8` saved `-1.27%` (`0 >5K`) locally! Unlatched `16 h` 2-step-delay reachability rollouts sprinting fast air (`C_air = 3.62 kJ/m²K`) late and crediting the `06:00` `+8 W/m²` gain step remain genuinely untested in `v8`. (Caveat: avoid claiming `50%–89%` of `U_pre` is free—most cold-wall heat debt is repaid after `06:00`, so the true net episode ceiling is `~1.0%–2.5%`, not `10%`.)
   - **Why `W1b_R6` Didn't Falsify Free Night-Flush:** `W1b_R6` bundled pre-dawn night-flush with a `17-pt SAT` change and regressed Singapore (`+3.28%`), whereas a properly gated Shieh & Fu chiller-OFF flush (`T_out <= T_ret - 3.3 K`, `T_sa_sp = 305 K`, `P = 200 Pa`, `r = 0`, `min T_z >= T_lo + 0.60 K`) literally fires **`0.0` steps** in Singapore (`min T_out = 22.9 °C`)!

3. **Slow Projected 6-Param RLS (`λ = 0.9995`) + Fast `36-min` Disturbance EMA + Asymmetric Conformal Margins + Load-Gated Event-Driven Part-Load `O_off` Cycling (`-2.0%` to `-4.0%`)**
   - **Why `A4` (`1.0× / 0 K`) Failed:** Stripping V3's `0.12–0.22 K` buffer without lowering 1-step prediction variance (`CalibratedObserverV3` vs slow projected RLS + fast `36-min` residual EMA + asymmetric conformal quantiles: `0.02–0.05 K` warm vs `0.08–0.15 K` cold) guarantees comfort regressions. Also `switched_mpc_v8.py:361-368` only scans 5 coarse cooling `SAT` levels (`[285, 288, 291, 294, 296.5] K`).
   - **Why `A2` (`Strict50` / `Pure200_1_1`) Only Falsified Clock PWM, Not Light-Load Deadband Cycling:** Clock-forced `1 ON / 1 OFF` on heterogeneous multi-zone AHUs fails (`+8%..+79%`) whenever any perimeter zone demands `> 0.5 × g_min × (308.15 - T_z) ≈ 530 W` (causing `d > 0.10`, `P_stat` surges, slab sink losses, and `39×` comfort dips). However, on AHUs where **every** heating zone needs `< 450 W` (`T_dis < 305 K` on `31%–52%` of steps!), `switched_mpc_v8.py:520` only heats zones back to `zlo_t` (`+0.10 K`), pinning `O_off = 0%` continuously instead of pulsing `d = 0.10, 200 Pa, 35 °C` (`+0.5–0.8 K`) and coasting `OFF` for `2–4` steps (`-20%..-30%` gas in shoulder hours, zero `P_stat` surge).

### 2.3 What Actually Explains `#1 = 0.00814` (`-18.6%`) and `Top 10% = 0.00897` (`-10.3%`)?

- **Top 10% (`0.00897`) to Top 5% (`0.00877`) Is Legally Explained:** Stacking V4 parity (`-0.8%`) + Clean PM Tomography (`-3.2%`) + Optimal Start & Free Night-Flush (`-2.5%`) + RLS/Conformal Margins/Event-Driven Part-Load Cycling (`-3.0%`), minus sub-additivity haircut, lands squarely at **`-9.0%` to `-11.5%` (`0.00885–0.00910`)**. Since `EDITH`, `Shieh & Fu`, `Rudra`, `Liu`, `Tyagi`, and `Zimmermann` were all public by Nov 30, dozens of Kaggle teams had 2+ weeks before Dec 16 to combine them.
- **The Remaining `~0.0088 -> 0.00814` (`~7%`) Gap Has Three Plausible Contributors:**
  1. **Public LB 10-Scenario Overfitting / Iterative Probing:** Public LB evaluates only ~1/3 (`10`) of the 30 hidden scenarios (`arXiv:2610.18511`). Teams running 50–150 submissions with CMA-ES / hyperparameter search directly against Public LB can extract `3%–6%` of subset-specific gain exposed to Private LB shakeup.
  2. **Genuine Deeper Multi-Step Joint Optimal Control:** Full multi-step receding-horizon 2R2C/3R3C trajectory optimization + fine continuous `(SAT, P_stat, d_v)` dispatch + high-recall PM (and careful mid-morning) occupancy release could plausibly push legal physics down to `~0.0084–0.0086`.
  3. **Potential Simulator Quirk Exposure (Diagnostic Only — Strictly Non-Actionable):**
     - `air_source_heat_pump.py:201` caps billed thermal power at `180 kW` while `Vav` delivers uncapped heat (`21.7%` free heat accidentally under V3 on `v2_ashp_fairbanks`, `>50%` if deliberately spiked). Note that `scenario_generator.py:1016-1023` defaults to `Boiler`, so it is **not** proven that hidden test contains ASHP—and Top 7 teams undergo organizer code audit!
     - Minor additional simulator quirk identified in `simulator_flexible_floor_plan.py:317,774-795`: `execute_step_sim()` computes cooling `T_sa` from start-of-step `T_ret`, cools the rooms, and then `reward_info()` bills `P_AC` using **end-of-step** `T_ret(T_end)` (slightly under-billing large cooling pulses by `~0.2%–0.5%`; minor, not an `18%` lever).

### 2.4 Quantifying `NoFP` (Blind-Building) Risk of Frozen V3 (`59971136`) vs. V5

- **Source-Verified Reality Check:** In `kaggle_evaluation/gateway.py:198,328` and `smart_buildings/evaluate.py:433-458`, the Kaggle Inference Server explicitly calls `evaluate.create_building_meta_data(env, scenario_dir)` (commenting that `building_meta_data` is *"a few MiB"* specifically because `floor_plan.npy` and `zone_map.npy` are loaded from `scenario_dir`!). Moreover, V3's `Public LB / train-30` ratio (`1.448×`) matches `EDITH` (`1.435×`), confirming **Public LB supplied valid floor plans to V3**.
- **Residual Risk:** `NoFP` fallback (`src/sb_ctrl/topology.py:104-139`) would only trigger on Private LB if a hidden scenario omits `.npy` files OR uses non-`room_(\d+)` zone IDs / mismatched component counts. Thus `NoFP` is a **low-probability catastrophic tail hedge** (`+3%..+10%` and `0.673% >5K` on V3 if triggered), NOT an active Public LB bleed. Still, getting V4's **`-1.49%` / `0.000% >5K`** `NoFP` fix for free inside a clean 2-day V5 (`{V5, V3}`) is strictly dominant portfolio insurance.

---

## 3. Surgical V5 Critique & Holdout Multiple-Testing Hygiene

### 3.1 Two Newly Audited Code Bugs in `src/sb_ctrl_v4/switched_mpc_v8.py`

Direct inspection of `switched_mpc_v8.py` uncovered **two concrete bugs** compounding the `ROOT_CAUSE.md` cold-tail inversion:
1. **Dead `recovery_weight_scale` on All Boiler Buildings (`switched_mpc_v8.py:626-628, 1046-1057` & `switched_mpc.py:79-80`):** Both `gas_weight_scale` and `recovery_weight_scale` default to **`0.65`**, so `lam_rht_rec = min(0.65, 0.65) * lam_g_raw == lam_rht` identically! The entire `in_recovery_k = (not is_active_occ) | (max_oob_k >= 0.60)` guard does **literally nothing** to reheat cost on boiler buildings.
2. **Stale `heat_m` Mask After `FlowTret` Recompute (`switched_mpc_v8.py:512-573`):** `heat_m` (`t_vent < zlo_t0`) is evaluated at `L516` using *pre-candidate* `t_ret_init`, **before** `L557-563` recomputes exact per-candidate `t_ret_ck` and `zv_tsa`. When a cold corner zone (`room_57` at `288.6 K`) opens its damper, `t_ret_ck` drops `1.51 K` (`292.83 -> 291.32 K`) and `zv_tsa` drops `1.06 K`. Any healthy sibling zone whose `t_vent` was just above `zlo_t0` under `t_ret_init` but falls below `zlo_t0` under the colder `t_ret_ck` stays locked at `heat_m == False` (`reheat_0 = 0.0`), artificially penalizing `reg_on`! **Fix:** evaluate `heat_m_2 = (~cool_m) & (zv_on == 1) & (hws_on != 0) & (t_hw_eff > zv_tsa + 1.0) & (q_rht_req_2 > 0.0)` at `L566` using the updated `zv_tsa` (and recompute `d_heat` if needed for newly active zones, or allow `reheat_0` on `d = MIN_DAMPER` so sibling rooms never sag below `zlo_t0`).

### 3.2 Control-Theoretic Critique of `H1`, `H2`, and `H3`

- **`H1` (Symmetric `H = 6..8` Multi-Step `OFF` vs. `best_on` `Graph-2R2C` Switch Guard) — ADOPT AS PRIMARY FIX, WITH ONE ESSENTIAL FORMULATION CORRECTION:**
  - **Why it hits the exact mathematical root cause:** In `switched_mpc_v8.py:634-638`, `total_loss_ck` charges `100%` of 1-step heating energy (`0.003213`) while crediting only `1` step (`5 min`) of comfort relief (`0.003079`), ignoring that a `+2.8 K` air/mass perturbation decays with factor `~0.65/step` (`~3×–5×` multi-step comfort value across `H = 6..8` steps!).
  - **CRITICAL TRAP — Do NOT naively mirror `L673-699` (free-float for both rows) if you want clean recoverable-vs-infeasible separation!**
    - Under a pure `1-step action + (H-1)-step free-float` rollout, an already-deep infeasible zone (`-7.8 K` on `b2_fairbanks_m15k`) has a *steeper* quadratic slope than a `-4.5 K` recoverable zone, so naive free-float forces `ON` on BOTH.
    - **The Exact Bellman / 1-Step Policy-Iteration Comparison (Zero Hacks!):** Whenever `best_c[k] == 0` AND any zone on AHU `k` has `max(zlo - tf, tf - zhi) > 0.30 K` (symmetric for **both cold AND hot** deficits!):
      - Let `c_on_k` be the best `ON` candidate (`argmin_{c >= 1} total_loss_ck[c, k]`).
      - Roll out **2 closed-loop `Graph-2R2C` trajectories** for `H = 6` steps (`30 min`, clipped to remaining `n_left` steps before comfort end):
        - **Row 0 (`Delay-1-Step`):** Step `0` = `OFF` (`ta[0]`, `tm[0]`, energy `0`); steps `h = 1..H-1` = closed-loop proportional heating/cooling bounded by each zone's `q_heat_cap` / `q_cool_cap` (targeting `zlo_t` / `zhi_t`), paying exact step energy `E_h^{(0)}` + comfort regret `R_h^{(0)}`.
        - **Row 1 (`Act-Now`):** Step `0` = `c_on_k` (`ta[c_on_k]`, `tm[c_on_k]`, energy `E_0`); steps `h = 1..H-1` = the same closed-loop bounded controller paying `E_h^{(1)}` + `R_h^{(1)}`.
      - Keep AHU `k` **`ON` (`best_c[k] = c_on_k`)** iff `J_1 < J_0`.
    - **Why this cleanly separates the two regimes with zero arbitrary thresholds:**
      1. **Recoverable Cold/Hot Cliff (`fairbanks_1` `4.56 K`, `minneapolis_3`, `denver_3`, `phoenix_1`):** Row 1 lands back in band within `1–3` steps (`R_h^{(1)} = 0`), while Row 0 pays `(dev - 5)^2` quadratic regret AND must repay almost the same recovery energy `E_h^{(0)} ≈ E_0` on steps `1..H-1` -> **`J_1 << J_0`, AHU stays `ON`!**
      2. **Physically Infeasible Corner (`-34 °C` `b2_fairbanks_m15k`, `room_57` saturated at max reheat while 9 healthy rooms sit at `21 °C`):** Both rows saturate max reheat on `h = 1..H-1` (`E_h^{(0)} == E_h^{(1)}` cancels!), so `J_0 - J_1` equals **exact `H`-step compounding comfort regret difference minus 1-step saved parasitic energy `E_0`**. It sheds `1` step **if and only if** the true `H`-step quadratic regret is genuinely cheaper than the `16 kW` parasitic OA burn!
      3. **Runtime:** Fires on `< 5%` of steps; vectorized `2 × V` loop over `H = 6` adds `< 0.05 ms/step` amortized (`pol_ms` stays `~2.7 ms`).
- **`H2` (Hard `dev_off > 3.0 K` Veto / Ad-Hoc `lam_rht_rec` Discount):** **REJECT as standalone hack.** Your own Wave 1c (`W1c_R10_SlotB_TailGuard`) already proved blunt tail guards regress `T8` by `+0.70%` and `TAIL4` by `+0.97%`. Only use `H2` (specifically a clean `recovery_weight_scale` fix at `max_oob >= 1.5 K`, NOT a hard veto) if `H1` alone fails to clear `b2_fairbanks_m15k` on DEV.
- **`H3` (Mild/Hot `wK` Jump Check on `denver_3`, `phoenix_1`, `atlanta_1` + `lambda_m` Consistency):** **MANDATORY 15-second DEV diagnostic first!** Verify whether the `+0.5..+0.9 K` `wK` jumps in `stage4c_summary.md` (`denver_3: 1.31->2.22 K`, `phoenix_1: 1.10->1.97 K`, `atlanta_1: 1.14->1.67 K`) are the exact same 1-step `best_c == 0` shutoff bug (confirming why `H1` MUST guard both heating AND cooling deficits symmetrically!).

### 3.3 Holdout Multiple-Testing Hygiene

- **Honest Assessment:** Evaluating V2, V3, V4, and now V5 on `conf-15 + audit-18` constitutes a **4th look** at the same 33 scenarios. Even with zero holdout parameter tuning, knowing that `building_train_1/fairbanks_1` (`5.62 K`) and `building_audit_2/minneapolis_3` (`+1.70 K`) drove the V4 failure introduces **adaptive hypothesis-selection bias**. In a NeurIPS paper, calling a 4-times-evaluated split "strictly untouched" would be rightfully challenged.
- **Concrete Gold-Standard Solution:** Generate a **fresh, zero-prior-touch procedural unseen-building bank (`fresh_unseen-24`)**: `6` brand-new buildings via `run_floor_generator.py --start-seed 900 --count 6` (stratified unseen envelope materials + unseen footprints/AHU counts) × `4` diverse climates (`minneapolis` unused strips, `fairbanks` cold, `phoenix` hot, `singapore` humid), stored outside GCE uploads and evaluated **strictly ONCE** in Stage 5B alongside `conf-15 + audit-18`. In the paper, report **both** transparently: `conf-15 + audit-18` (longitudinal V2–V5 progression, explicitly disclosing 4 evaluations) AND `fresh_unseen-24` (pristine `k = 1` single-shot blind confirmation!).

### 3.4 Exact Pre-Registered V5 Kill Gates (Zero Waivers)

- **Stage 5A — DEV Gate (`dev-29 + NoFP-6` on GCE, hard cutoff `Dec 21 23:59`, `<= 1` code revision):**
  1. `proc_shift/b2_fairbanks_m15k`: `>5K` steps `<= V3_Anchor (99)` (`196 -> <= 99`) **and** `MAE <= V3_Anchor (0.023787)`.
  2. `tune_15`: Mean MAE `<= -0.85%` vs V3, `>= 13/15` wins, `0` new `>5K` scenarios, and `wK` on `{denver_3, phoenix_1, atlanta_1}` each `<= max(1.50 K, V3_wK + 0.35 K)`.
  3. `nofp_6`: Mean MAE `<= -1.20%` vs V3, `6/6` wins, `0.000% >5K` on all `6/6`.
  4. `dev_29_all`: Mean MAE `<= -0.50%` vs V3, `>= 23/29` wins, `mean pol_ms <= 3.5 ms/step`.
- **Stage 5B — One-Shot Holdout + Fresh Bank (`conf-15 + audit-18 + fresh_unseen-24` = `57` scenarios on Speed HPC, hard cutoff `Dec 22 23:59`):**
  1. **G1 (`conf-15`):** Mean MAE `<= 0.007911` (`V3`) **and** `>= 11/15` wins.
  2. **G2 (`audit-18`):** Mean MAE `<= 0.006218` (`V3`) **and** `>= 13/18` wins.
  3. **G3 (`pooled-33`):** Paired mean MAE `<= -0.40%` vs V3, `>= 25/33` wins, **and** 95% paired bootstrap CI upper bound `< 0.0%`.
  4. **G4 (`fresh_unseen-24`, pristine 1-shot):** Paired mean MAE `< 0.0%` vs V3, `>= 16/24` wins, **and** `0` new `>5K` scenarios vs V3.
  5. **G5 (Tail Safety on `pooled-33`):** `0.000% >5K` on **all `33/33`** **and** `worst_occ_excursion_k <= min(5.00 K, max(3.50 K, V3_worst_k + 0.50 K))` on **all `33/33`**.
  6. **G6 (Runtime & Parity):** `mean pol_ms <= 4.0 ms/step`, plus full `8,641`-step gateway parity (`max_abs_diff == 0.0`, `0` AST violations) on Boiler + ASHP before single Kaggle push.
  - **Binding Disposition:** Pass G1–G6 -> push V5 once, lock `{V5, V3}`. Fail any gate -> **`NO_V5_SUBMISSION`**, lock `{V3 59971136, V2 59272988}`, immediately begin Paper Track on `Dec 23`.

---

## 4. Winning the `\$15,000` OpenReview Paper Track (`Jan 15, 2027`)

### 4.1 Confronting the `#757` Elephant in the Room — and Crowded Round 1 Literature

Be brutally realistic on **two** fronts:
1. **The `#757` (`0.0099–0.0100`) Score:** You will almost certainly **not** beat a well-written `#1–#3` (`0.00814`) paper for "Best Overall Leaderboard Solution." **Do NOT frame your paper around leaderboard performance.** Frame your `2.6 ms/step` pure-NumPy physics MPC explicitly as an **instrumented, zero-exploit diagnostic probe** (`-86.5%` vs `pid_water`, zero `>5 K` breaches) used to establish **generalizable scientific laws about building-control benchmarks**.
2. **The Crowded Round 1 OpenReview Field (Critical Blind Spot in Your Working Thesis!):** Look at the 18 Round 1 SB26 papers already on OpenReview (Nov 30, 2026):
   - Negative-results / metric audit already exists (`Huq`, *What the Reward Actually Rewards*).
   - Per-zone thermal occupancy inference already exists (`Rudra et al.`, `Liu`).
   - Floor-plan-free online ID already exists (`Shieh & Fu`).
   - Physical accounting / VoI oracles already exist (`Pyltsov`, `Ibrahim`).
   - Multi-timescale morning preheat already exists (`Tyagi`, `Zimmermann`, `Haranczyk`).

**Therefore, to rank #1 in the Analysis / Benchmark-Audit / Methodology award tier, lead with the FOUR genuinely novel contributions that NONE of those 18 papers have:**
1. **The Round 2 `ASHP > 180 kW` Energy-Conservation Bug (`PR #4` Candidate):** Line-level proof in `air_source_heat_pump.py:201` (`755` steps up to `721.7 kW`, `8,619 kWh` / `21.7%` unbilled under non-exploiting V3), proof that naive `165 kW` clamping causes `+190.5%` Arctic comfort collapse, and a ready-to-merge simulator patch (`K`-scaled capacity + `COP = 1.0` backup electric resistance heat). Organizers explicitly rewarded `PR #2` and `PR #3` audits in Round 1!
2. **Exact-Parity Surrogate-to-PDE Falsification (`0.000000%` NMBE Replay):** Quantitative autopsy showing *why* reduced-order analytic/3-node predictions (`-11%` to `-87%` occupied AHU PWM, mechanical TOU pre-cooling) catastrophically invert (`+8%` to `+79%`) inside the 200,000-CV PDE `sbsim` (slab `5 W/m²K` admittance + `308.15 K` discharge headroom + denominator dilution + multi-zone asynchrony).
3. **Accuracy-Induced Tail Inversion (Named, Isolated, & Resolved in V5):** Counterintuitive hybrid-MPC result showing how *improving* plant physics (`PR #3` flow `T_ret` + cooling-coil `T_sa`) improves `31/33` unseen scenarios (`-0.69%`) while **doubling extreme `>5 K` tail breaches** via myopic 1-step `ON -> OFF` knife-edge flips—and proving that a symmetric `H`-step closed-loop switch guard eliminates the inversion while preserving the MAE win across `conf-15 + audit-18 + fresh_unseen-24`.
4. **ASHRAE 62.1 Minimum Outside-Air & IAQ Compliance Audit (Owner's BEM Domain Moat):** Quantifying delivered `L/s·person` and `L/s·m²` vs ASHRAE 62.1 office standards across `sbsim`'s `d=0.10, P=200 Pa, r=0.70` floors and its `"AHU OFF = 0 OA"` loophole—bridging competition RL/MPC to real building codes as only a professional BEM researcher (`OpenUBEM`) can.

### 4.2 Critique & Upgrade of Your Working Thesis

- **Keep & Elevate (Strongest):** (i) `0.000000%` NMBE exact-parity replay + real-`sbsim` surrogate falsification, (ii) Accuracy-Induced Tail Inversion + V5 resolution, (iii) `ASHP > 180 kW` conservation patch audit + ASHRAE 62.1 IAQ ablation.
- **Repair or Cut (Weakest / Reviewer Traps):**
  - **DO NOT claim causal `70 W` occupancy tomography is impossible!** Because `wave1c_tomography.py:167-173` had the `tau_susp = 15 W` morning-arrival miss bug, asserting impossibility will be torn apart by any reviewer familiar with `Liu (2026)` / `Rudra et al. (2026)`. Instead, frame Section 3 around **(a) the `2.4×` Non-Causal AM Look-Ahead Bias** (`-6.55%` AM+PM vs `-2.74%..-3.70%` lag-honest PM-only oracle) and **(b) Closed-Form `0.6 / N_t` Precision Economics** (exact break-even precision `p_min(N_t)` showing why even `1%–4%` FPR wrecks cooling climates).
  - **DO NOT insinuate leaderboard leaders cheated via ASHP.** State clearly that `scenario_generator.py` defaults to `Boiler` and that combining published legal levers legally reaches `~0.0088–0.0091`.
- **Two High-Impact Cheap Paper Experiments (`Dec 23–28`, `~\$1.50` GCE total):**
  1. **Clean PM-Only Conservative Tomography Diagnostic (`n_init(13:00) = m_cap`, `~30 min` GCE):** Removes the `tau_susp` bug and sweeps precision/FPR against your closed-form `p_min(N_t)` break-even curve across heating vs cooling climates—making your occupancy-economics section bullet-proof.
  2. **ASHRAE 62.1 Min-OA Audit + 3-Way `ASHP > 180 kW` Conservation-Patch Benchmark (`~45 min` GCE):** Benchmarks (i) stock unbilled ASHP, (ii) naive `165 kW` clamp, and (iii) physics-correct `K`-scaled ASHP + `COP = 1.0` electric resistance backup, alongside occupied-hour ASHRAE 62.1 continuous-OA compliance cost.

### 4.3 Upgraded Title, Paper Structure & Day-by-Day Schedule (`Dec 19 -> Jan 14`)

- **Proposed Title:** *"When Better Physics Breaks Tail Safety: Exact-Parity Falsification, Accuracy-Induced Tail Inversion, and Conservation Audits in the Smart Buildings Challenge"*
- **8-Page NeurIPS Workshop Structure (+ Reproducibility Appendix):**
  1. **Abstract & Sec 1 (Introduction, 1.0p):** Why surrogate-to-PDE gaps and silent simulator conservation bugs distort benchmark conclusions; 4 concrete contributions; transparent positioning of `V3/V5` as a `2.6 ms/step` zero-exploit probe.
  2. **Sec 2 (Exact-Parity Replay & Surrogate-to-PDE Falsification, 1.5p):** `0.000000%` NMBE verification (`69,120` steps) + Table of `52` controlled falsifications (occupied AHU PWM, TOU pre-cooling, frontier weights, `348 K` `T_hw`) with mechanistic PDE explanations.
  3. **Sec 3 (Lag-Honest Occupancy Bounds & `0.6 / N_t` Precision Economics, 1.25p):** Exact `lag = +1/+2` `70 W` heat-balance structure, `2.4×` AM look-ahead bias, closed-form `p_min(N_t)` break-even theorem, and clean PM-only conservative precision sweep.
  4. **Sec 4 (Accuracy-Induced Tail Inversion & Multi-Step Switch-Guard Resolution, 1.75p):** 8-config DEV factorial (`+62` `FlowTret`, `+28` `TsaEcho`), `step=298` knife-edge autopsy, recoverable-cliff vs infeasible-corner bifurcation, symmetric `H=6` closed-loop V5 fix, and full evaluation on `conf-15 + audit-18` (4-touch disclosed) + pristine `fresh_unseen-24` (`k = 1`) + `nofp_6`.
  5. **Sec 5 (Benchmark Conservation & Code-Compliance Audits, 1.5p):** `air_source_heat_pump.py:201` `>180 kW` unbilled-heat audit + 3-way `PR #4` patch ablation; ASHRAE 62.1 `L/s·person` & `L/s·m²` ventilation compliance audit of `sbsim`'s `AHU OFF` loophole.
  6. **Sec 6 (Discussion, Limitations & Reproducibility, 1.0p):** Honest gap analysis to `~0.0088–0.0091` legal frontier & `0.00814` LB, open code/hash/seed artifact release.

- **27-Day Execution Schedule (`Dec 19 -> Jan 14`, 24h Buffer Before `Jan 15 23:59 UTC`):**
  - **`Dec 19–20`:** Run 15-sec DEV diagnostic (`H3` on `denver_3`, `phoenix_1`, `atlanta_1`), implement `src/sb_ctrl_v5/` (`H1` symmetric `H=6` closed-loop switch guard + `L566` `heat_m` fix + `recovery_weight_scale` cleanup), run `test_v5_core.py`.
  - **`Dec 21`:** Run Stage 5A (`dev-29 + NoFP-6`, `105/105`) on detached GCE (`~\$0.90`); generate & freeze `fresh_unseen-24` locally (`seeds 900–905`). Evaluate Phase 5A kill gate by `23:59`.
  - **`Dec 22`:** If 5A passes, run Stage 5B one-shot (`conf-15 + audit-18 + fresh_unseen-24`) on Speed HPC (`<= 32` CPUs), verify G1–G6, run `8,641`-step gateway parity, push V5 once to Kaggle, lock `{V5, V3}` (or `{V3, V2}` on failure). **Hard drop-dead stop for all controller dev at `23:59`.**
  - **`Dec 23–25`:** Run Paper Experiments 1 & 2 (clean PM-only conservative tomography sweep + ASHRAE 62.1 IAQ & 3-way `ASHP > 180 kW` patch ablation) on detached GCE (`~\$1.50`).
  - **`Dec 26–27`:** **Primary-Source Citation Audit** (download & verify exact full PDFs of `arXiv:2610.18511`, `2611.33656`, `2611.35718`, `2611.33946`, `2612.22209`, and OpenReview SB26 papers—zero unverified Deep Research numbers!). Generate publication-grade vector figures (Matplotlib/PDF).
  - **`Dec 28 – Jan 1` (*Jan 1 Checkpoint*):** Complete full draft of Sections 1–6 + LaTeX tables. Verify Kaggle Entry/Merger compliance before `Jan 3`.
  - **`Jan 2–7` (*Jan 7 Checkpoint*):** Hostile self-review & external LLM referee pass; tighten mathematical proofs (`p_min(N_t)`, `H`-step Bellman guard), polish figures, package clean open-source reproducibility repo (excluding holdout data, including hashes + `PR #4` patch diff).
  - **`Jan 8–11`:** Finalize Kaggle 2-slot selection (`{V5, V3}` or `{V3, V2}`) cleanly ahead of deadline; verify all numbers in paper match disk JSONs to 4 decimal places.
  - **`Jan 12–14`:** Final LaTeX formatting, anonymization check (if double-blind on OpenReview—verify!), and **submit to OpenReview by `Jan 14 23:59 UTC`** (`24 h` safety buffer).

---

## 5. Top 3 Hidden Risks We Are Currently Underestimating

1. **Citation Contamination from Unverified Deep Research Summaries (Paper-Track Disqualifier Risk):**
   - *Evidence:* `reports/deep_research_v4/prompt_1_sb26_round1_scan.md` attributes detailed `-3.7%` / `82.5%` recall / `0.1%` FPR / `0.00968` Round 2 results to `Rudra et al. (arXiv:2611.35718)`, while a prior audit (`V4_POST_WAVE1_IMP_REVIEW_CLAUDE_OPUS_5_5.md:214`) flagged that the abstract only states `0.0182 -> 0.0160` and that OpenReview `EDITH (tbB7JrCJaq)` failed automated fetch. Citing hallucinated or misattributed numbers from a Round 1 paper—potentially reviewed by that paper's own authors or organizers—is an instant fatal desk-level credibility blow.
   - *Mitigation:* Enforce a hard **"No Primary PDF, No Citation"** gate on `Dec 26–27`: download and inspect every cited arXiv PDF and OpenReview page directly, logging exact page/table references in a `citation_verification.md` ledger.

2. **Scientific Backfire from Overclaiming Two Vulnerable Points (`W1c_R7b` Tomography & `ASHP > 180 kW` Attribution):**
   - *Evidence:* (a) `wave1c_tomography.py:167-173`'s `tau_susp = 15 W` morning-miss bug—not fundamental physics—caused the `10%` Singapore and `19.8%` heavy-masonry FPR; framing that as an impossibility proof will be refuted easily. (b) `scenario_generator.py:1016-1023` defaults to `Boiler`; implying `#1 = 0.00814` relies on an ASHP exploit without proof that hidden test uses ASHP will read as defensive rationalization from `#757`.
   - *Mitigation:* Run the 30-min clean PM-only conservative diagnostic (`n_init(13:00)=m_cap`) to anchor Section 3 on exact `p_min(N_t)` economics; present `ASHP > 180 kW` purely as a constructive `PR #4` engineering audit on `air_source_heat_pump.py:201` with a verified patch; and transparently acknowledge the legal `~0.0088–0.0091` composite frontier.

3. **V5 Scope Creep, Holdout Exhaustion & Silent Kaggle Submission Regressions:**
   - *Evidence:* Reading Section 2's blind-spot list creates a strong psychological lure to bolt 6-param RLS, clean PM tomography, and pre-dawn night-flush onto V5 to chase `0.0092`—blowing past `Dec 22`, triggering a 5th/6th evaluation on `conf-15 + audit-18`, and starving the paper. Meanwhile, adding a rollout loop inside `_evaluate_all_ahus_v3` without worst-case latency (`V = 85..150`) and full `8,641`-step gateway parity risks a silent Kaggle timeout or `ACTION_REJECTION_REWARD = -inf`.
   - *Mitigation:* Freeze `src/sb_ctrl_v5/` scope strictly to `{H1 symmetric H=6 closed-loop switch guard, L566 heat_m consistency fix, recovery_weight_scale cleanup}` with an absolute **`Dec 22 23:59` kill clock**; validate once against pristine `fresh_unseen-24` + `conf-15 + audit-18`; and require full `8,641`-step Boiler+ASHP gateway parity + `bundle_hash` + AST audit before pushing V5 once.

---

## Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block (For V5 & Paper Experiment Prompts)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, and `fresh_unseen-24`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).
