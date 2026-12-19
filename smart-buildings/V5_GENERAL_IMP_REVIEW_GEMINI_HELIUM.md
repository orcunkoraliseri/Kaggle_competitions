# Post-Stage-4D General Strategic & Technical IMP Review (`Gemini Helium`)

**Date:** `2026-12-19` (27 days to final deadline `2027-01-15 23:59 UTC`; Entry/Merger `2027-01-03`)  
**Mode:** Read-only repo-aware audit (`src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md`, and `data/raw/` untouched; zero holdout re-runs; zero SSH/SLURM/GCE jobs launched).  
**Primary Verdict:** **`A_TIMEBOXED_V5_THEN_PAPER`** — strictly capped at `<= 3 days` (`Dec 19–22`) with a hard kill-switch straight into **`B_LOCK_NOW_AND_FULL_PAPER`** if V5 misses any pre-registered gate on a **fresh procedural unseen-building bank**.

> **Critical Factual Correction (Prize Pool):** Verified directly against `smart-buildings-2026.github.io`:
> - **`$25,000` Kaggle Leaderboard (Top 8 paid only):** 1st `$5,750`, 2nd `$3,750`, 3rd `$3,000`, 4th–8th `$2,500` each.
> - **`$15,000` OpenReview Paper Track is split across two rounds:** Round 1 (Nov 13, 2026 — **closed**) took `$5,000` (`$1,000 / $750 / $500 / 11×$250`). **Round 2 (deadline `2027-01-15 23:59 UTC`, open) is `$10,000` total across 12 paid slots:** 1st **`$3,000`**, 2nd **`$1,750`**, 3rd **`$750`**, 4th–12th **`$500` each**. Adjust all EV math accordingly.

---

## 1. Strategic Verdict & 27-Day Allocation (`Dec 19 -> Jan 15`)

### Verdict: `A_TIMEBOXED_V5_THEN_PAPER` (Hard Stop `2026-12-22 23:59 UTC`)

Spend **at most 3 days (`Dec 19–22`)** implementing and verifying a minimal, surgical `src/sb_ctrl_v5/` containing **only** the symmetric receding-horizon `ON`-vs-`OFF` switch guard (`H1`) + diagnostic check (`H3`) on top of V4's already-proven clean physics core (`TsaEchoFix + FlowTret + EdgeDrain + PrecondArrivalHold`). Validate once on a **fresh procedural unseen-building bank** (primary gate) plus a disclosed secondary check on `conf-15 + audit-18`.

- **Pass:** Lock `{V5, V3 59971136}` as final 2 Kaggle slots (replacing V2 `59272988`, eliminating V3's `+2.7%..+10.4%` `NoFP` exposure and closing the paper's "accuracy-induced tail inversion" arc).
- **Fail or slip past `Dec 22 23:59 UTC`:** Kill V5 immediately, lock `{V3 59971136, V2 59272988}`, and move straight to the paper with V4/V5 honestly framed as a diagnostic ablation.
- **Days 4–27 (`Dec 23 – Jan 14`):** **100% OpenReview Round 2 Paper Track** + 2 cheap, high-leverage scientific experiments (`~$1–$2` GCE total) + code/reproducibility package + `2027-01-14` submission buffer.

### Explicit Expected Value (EV) Math

*Note: Cash EVs below reflect the actual verified Round 2 pool (`$10,000`, 12 slots) and Leaderboard pool (`$25,000`, Top 8 only). Non-cash career/publication value is separated explicitly.*

| Option | `LB` Cash EV (`$25k`, Top 8 `~<= 0.00850`) | Paper Cash EV (`$10k` R2, 12 paid) | Total Cash EV | Non-Cash BEM / Career ROI | Verdict |
|---|---:|---:|---:|---|---|
| **`A_TIMEBOXED_V5_THEN_PAPER`** (`<= 3 d` V5 + `24 d` paper) | **`~$30`** (`P(Top 8) ~ 0.01`, only via extreme private/NoFP shakeup or DQ of exploiters) | **`~$740`** (`P(1st)=0.08, P(2nd)=0.12, P(3rd)=0.12, P(4-12)=0.40`) | **`~$770`** | **Highest.** Closes diagnose→fix→verify scientific arc; adds fresh 24–30-building benchmark; journal expansion ready | **PICK** |
| **`B_LOCK_NOW_AND_FULL_PAPER`** (`0 d` V5 + `27 d` paper) | **`~$10`** (frozen V3 retains `+2.7..+10.4%` `NoFP` risk and latent bang-bang) | **`~$445`** (`P(1st)=0.04, P(2nd)=0.06, P(3rd)=0.08, P(4-12)=0.32` — unfinished story) | **`~$455`** | High, but leaves reviewers asking "did fixing the knife-edge actually recover `-0.7%` / `-1.5% NoFP` with `0 >5K`?" | Fallback if A fails Dec 22 |
| **`C_CLEAN_SHEET_LEADERBOARD_PUSH`** (`20 d` LB + `7 d` paper) | **`~$35`** (`P(Top 8) ~ 0.01` — no unfalsified legal `-15%` lever exists; even *omniscient* AM+PM hits `~0.0093–0.0095`) | **`~$150`** (rushed 7-day writeup loses Top 3–12 odds) | **`~$185`** | **Worst.** High burnout, self-deception risk, likely misses *both* Top 8 LB and Top 12 paper | **REJECT** |

Why **`A` strictly beats `B`**: Those 3 days buy **two correlated payoffs** simultaneously — (1) **+66% paper EV** by converting an incomplete rejection into a closed-loop scientific intervention (`diagnose -> predict -> intervene -> verify`), and (2) **downside insurance on Kaggle** in case the private 6×5 test set strips floor plans (`NoFP`) or undergoes a Round 2 / post-DQ shakeup. What you *must not* do is spend 10–15 days chasing `0.00814` under option `C`.

---

## 2. Blind-Spot Audit — Are We Wrong About the `0.01000 -> 0.00814` Gap?

### Direct Source Audit Findings (Read-Only Checks on `sbsim` + `sb_ctrl_v4`)

We inspected `air_handler.py`, `vav.py`, `boiler.py`, `hot_water_system.py`, `pump.py`, `air_source_heat_pump.py`, `simulator.py`, `simulator_flexible_floor_plan.py`, `setpoint_energy_carbon_regret.py`, `base_setpoint_energy_carbon_reward.py`, `electricity_energy_cost.py`, `natural_gas_energy_cost.py`, `randomized_arrival_departure_occupancy.py`, `switched_mpc_v8.py`, `observer_v4.py`, `supervisory.py`, and `switched_mpc.py:450-640`.

**Bottom line on physical headroom:** Your core conclusion is **right on boiler Round 2 physics** — there is **no hidden legal `-15%` knob** in `sbsim` Round 2! Even combining **100% omniscient** per-zone occupancy (`W1b_D2_OmniPM_Lagged` = `-3.70%` on `T8`, `OmniDep_Full` = `-6.55%` on `atlanta_1`) + tank drain (`-0.21%`) + deep-cold start-late (`~-1.0%`) lands near **`~0.0093–0.0095`**, right next to Round 1 winner **EDITH (`0.00947`)**, Shieh & Fu (`0.00961`), and Rudra et al. (`0.00968`).

However, **three subtle, genuinely untested, strictly legal mechanisms** remain in your codebase (`~1%–5%` combined ceiling — **NOT** `15%–18%`):

1. **Dead Cost-Weight Machinery + Month-Blind Gas Pricing + Myopic 1-Step Weight Distortion (`switched_mpc.py:78-80, 596-611`, `switched_mpc_v8.py:1020, 1045-1057`):**
   - **`lam_rht_rec == lam_rht` is dead code:** `gas_weight_scale = 0.65` and `recovery_weight_scale = 0.65`, so `min(eff_g_scale, 0.65) * lam_g_raw` is identically `0.65 * lam_g_raw` (`7.796e-8` at `step=298` on `V=85, K=9`). It *never* discounts recovery reheat.
   - **`lambda_m` is identically `0.0` for boiler heating:** `switched_mpc.py:596-611` computes `lam_m_out` purely from **future-vs-now TOU price delta** (`dc_heat`). Natural gas price & carbon are flat across hours (and denominator dilution `p_e: 0.18 -> 0.20` at noon even makes `c_heat_fut < c_heat_now`, clamping `dc_heat = 0.0`). Your `Graph-2R2C` slab shadow price encodes **zero** multi-step comfort/cliff value.
   - **Month-blind gas pricing:** `supervisory.py:47` hardcodes `GAS_MEAN_PRICE_USD_KWH = 7.55 / 293.07107`, ignoring the **`35%` monthly swing** in `natural_gas_energy_cost.py:15-28` (`$6.69` May vs `$9.02` Jan) — small, easy fix, but unimplemented (`obs` doesn't pass month directly, though seasonal OAT/calendar isn't strictly guaranteed; skip if unavailable from `building_meta_data`!).
   - **Circular `A4` falsification:** Because V3/V4 are **myopic 1-step** switchers, `0.65x / 0.72x` secretly compensates for missing multi-step compounding. Testing `1.0x` weights *inside a 1-step controller* (`A4`) therefore regressed (`+0.1%..+1.47%`). **Untested:** true `1.0x` reward weights inside a **multi-step (`H=6..12`) continuous+discrete rollout**. Estimated legal upside: **`-0.5%` to `-1.5%`**.
2. **Regime-Gated (Heating-Only) Exact-Conservation Occupancy Tomography (`R7c`, distinct from `R7b`):**
   - Look closely at `reports/v4_stage4a/wave1c_summary.md:67-74`: `W1c_R7b_ZeroFPImpulsePM` **already worked strongly on heating & ASHP scenarios**: `fairbanks_2` (`99.85%` prec, `-0.79%`), `atlanta_1` (`99.55%` prec, `-2.95%`), `fairbanks_8` (`100.00%` prec, `-0.72%`), `v2_ashp_atlanta` (`99.21%` prec, `-3.82%`), `v2_ashp_fairbanks` (`99.79%` prec, `-0.63%`). It failed *only* on cooling (`singapore_4` `90.04%` prec -> `+5.99%`; `phoenix_6` `96.16%` -> `+2.40%`) and `v2_cold_heavy_m15k` (`80.23%` -> `+2.49%`).
   - Because cooling scenarios have weaker/masked ΔT pulses (or SAT cycling), disabling release during pure cooling / high-residual regimes and pairing heating-only release with exact `PR #3` flow-`T_ret` + variance-normalized airflow innovation could plausibly harvest **`-0.5%` to `-2.0%`** legally — *however*, **do not touch this before Dec 22**, because false-positive tail risk under `0.6 / N_t` takes more than 3 days to verify cleanly.
3. **Full Multi-Parameter Online Envelope ID (Replacing Scalar `kappa` for `NoFP` & Unseen Materials):**
   - Shieh & Fu's `EDITH` (`arXiv`, Nov 2026) demonstrated RLS online ID can compensate for missing floor plans. V3/V4 still scale a floor-plan prior by scalar `kappa` (with `W1b_R3_BlindFastID` regressing `nofp/phoenix_6` by `+4.76%`). Replacing scalar `kappa` with regularized per-zone RLS for `(C_air, C_mass, UA, q_int)` plus a **heating-mode `rec = 0` check** when `t_out > t_ret` (`switched_mpc_v8.py:471` hardcodes `c_rec = 1.0` in heating) could gain **`-0.5%` to `-2.0%`**, chiefly on `NoFP` / unseen envelopes. *(Note: minor `0.1–0.2%` on `rec = 0` only when `t_out > t_ret`.)*

### What Most Likely Explains `#1 = 0.00814` (`-18.6%` vs V3; `-14.0%` vs Round 1 Winner EDITH `0.00947`)?

Given `0.000000%` NMBE exact parity over `69,120` boiler steps and `OmniDep_Full` capping around `~0.0093–0.0095`, the **`-14%` gap below EDITH** cannot plausibly come from minor MPC tuning or occupancy inference alone. Most likely drivers (strictly analytical, **do NOT exploit**):
1. **Hidden-test distribution mismatch + `ASHP > 180 kW` unbilled heat (`air_source_heat_pump.py:201`):** Even *non-exploiting* V3 leaves `8,619 kWh` unbilled vs `31,102 kWh` billed (**`21.7%` of heating load unbilled**) on `v2_ashp_fairbanks` (`755` steps up to `721.7 kW`). If Kaggle's hidden 6×5 test includes ASHP buildings in cold climates, both accidental and intentional high-power spikes compress scores drastically. Notice also your Public LB (`0.01000`) is **`+43%` worse** than `pooled-33` (`0.006987`), proving the hidden test set has substantially heavier thermal load / harsher envelopes / different plant mix (or `NoFP`).
2. **Undocumented Round-1/Round-2 evaluator drift or reward-hacking quirks:** If any hidden evaluator runs unpatched legacy billing (`simulator_flexible_floor_plan.py:567-577` documents the pre-PR#2 bug that cut gas bills to `1/700th`), or exploits an edge case we refuse to use (e.g., pulsing ASHP `> 180 kW`), scores below `0.0088` become easily reachable. *(Your `0.000000%` parity rules this out for local Round 2 boilers.)*
3. **Blind-building (`NoFP`) tax on V3:** Explains *part* of V3 (`0.01000`) vs EDITH (`0.00947`) — roughly `2%–5%` — **not** the gap to `0.00814`.

### Weighing `NoFP` Risk: Frozen V3 (`59971136`) vs Upgraded V5

In `stage4c_summary.md`, `V4_Clean_Full` improved `nofp_6` by **`-1.49%` (`6/6` wins, worst `-0.30%`, `max >5K%: 0.673% -> 0.000%`, `max wK: 6.87 K -> 4.82 K`)**; in `wave1_forensic_autopsy.md`, frozen V3 took **`+10.41%`** on `nofp/atlanta_1` (`P 5.7×` worse) and **`+3.72%`** on `nofp/fairbanks_8` (`P 4.6×` worse). **That is a material hidden-test risk.** If Kaggle strips `floor_plan`/`zone_map` (or ships novel geometry), upgrading Slot A to a tail-safe V5 carrying V4's core is the single highest-value engineering safeguard available inside 3 days.

---

## 3. Surgical V5 Critique & Holdout Multiple-Testing Hygiene

### 3.1 Exact Control Fix Critique (`H1`, `H2`, `H3`)

- **`H1` — Multi-Step (`H=6..12`) Symmetric `ON`-vs-`OFF` Switch Guard: `KEEP` (ONLY primary change in V5), with one critical bug fix!**
  - **Bug to avoid when mirroring `switched_mpc_v8.py:657-701`:** The existing EoD coast-down rollout turns HVAC **OFF on BOTH rows** for steps `h = 1..n_left-1` (measuring only the residual decay of step 0's impulse). If you copy that template for `best_c == 0` under a cold deficit, you will severely *undervalue* staying ON (because shutting off again at `h=1` collapses `room_57` back down!).
  - **Correct formulation (apples-to-apples receding-horizon comparison):** Whenever `best_c == 0` and any zone `z` on AHU `k` is in deficit (`t_free_next < zlo_b + 0.5` or `t_free_next > zhi_b - 0.5`, **symmetric for both cold AND hot!**), compute `best_on = argmin_{c != 0} total_loss_ck[c, k]` (excluding `invalid`) and roll out **two persistent policies** over `H = 6..12` steps (capped by `n_left` before comfort end) using `Graph-2R2C`:
    - **Row 0 (`π_OFF`):** `ahu_on = 0` for all `h = 0..H-1`; `e_cost = rht_cost = 0`; accumulate `reg_off_h` with exact piecewise linear/quadratic comfort penalty (`(dev - 5)^2` beyond `5 K`).
    - **Row 1 (`π_ON`):** Keep AHU `k` ON with fixed `(SAT, P_stat, rec)` of `best_on` (recomputing **closed-loop** `d_h`, `reheat_h`, `q_rht_h`, `p_fan_h`, `p_ac_h`, `p_pump_h` capped by `g_peak` and `308.15 K` at every `h = 0..H-1`), summing **both** `reg_on_h` **and** `e_cost_h + rht_cost_h` for all `H` steps.
    - Override `best_c[k] = best_on` iff `J_H(π_ON) < J_H(π_OFF)`.
  - **Why this cleanly separates recoverable cold cliffs from infeasible Arctic shedding (zero magic hacks):**
    - *Recoverable deficit (`4.5 K -> 5.6 K`):* Staying ON prevents crossing the `5.0 K` linear→quadratic kink; `q_rht_h` decays as the zone warms while `dev_off` climbs past `5 K`. `J_H(π_ON) < J_H(π_OFF)` -> stays ON.
    - *Truly infeasible corner (`-34 °C`, `b2_fairbanks_m15k`):* **Check honestly on DEV!** Because `π_OFF` drops `-0.45 K/step` deeper into the *unbounded* `(dev - 5)^2` quadratic branch, `H1` *may* actually turn AHU 6 ON there too — raising gas and slightly lifting MAE (`+0.3%..+0.9%` vs V4's `-1.13%`), while cutting `>5K` steps from `196` toward `< 99`! **Do not fudge `H1` to chase `-1.13%` on one `-34 °C` outlier!** If the true `sbsim` objective penalizes `(dev - 5)^2` more than `~16 kW` parasitic reheat, staying ON is optimal; if `~16 kW` truly beats `(dev - 5)^2`, `H1` itself will shed AHU 6 once `q_rht_h` exceeds multi-step quadratic growth! *(Watch: test whether `J_H` should use `current (0.65/0.72)` vs `1.0x` energy weights inside `H1` — strictly on DEV — because multiplying `H=12` rollout by `0.65x` stacks two comfort biases!)*
    - **Runtime:** Rare trigger (`best_c == 0` with `dev > 0.5 K`), vectorized across `(2, V)` -> `< 0.1 ms/step` amortized.
    - **Also remove tie-break bias** (`switched_mpc_v8.py:652` subtracts `1e-8` from `OFF` unconditionally; harmless unless exact knife-edge, keep or apply only when `max_dev == 0`).
- **`H2` (Discounting `lam_rht_rec` / Anti-Shutoff Veto at `dev_off > 3.0 K`): `REJECT` as primary fix.**
  - Fragile magic-number band-aid; breaks on infeasible Arctic scenarios (locking parasitic reheat ON permanently when a corner room physically cannot warm) and leaves bang-bang switching broken below `3.0 K`. Do not stack `H2` on top of `H1`.
- **`H3` (Diagnostics on `denver_3`, `phoenix_1`, `atlanta_1` `wK` jumps + dead knobs): `RUN FIRST (30 min)`.**
  - Verify whether `denver_3` (`1.31 -> 2.22 K`), `phoenix_1` (`1.10 -> 1.97 K`), and `atlanta_1` (`1.14 -> 1.67 K`) in `stage4c_summary.md` are caused by the **exact same 1-step `ON <-> OFF` flip** (including cooling mode!). If yes, making `H1` symmetric across heating **and** cooling kills all of them in one clean mechanism.

### 3.2 Holdout Integrity & Multiple-Testing Risk

**How serious is a 4th touch of `conf-15 + audit-18`?** **Moderately-to-seriously compromised for tail gates.** Evaluating V2, V3, V4, and V5 on the same 33 scenarios — *after* observing V4's failure on `building_train_1/fairbanks_1` (`5.620 K > 5.000 K`) — introduces clear **adaptive selection pressure on the single-scenario `max >5K == 0%` gate**, even with zero parameter fitting on holdout. Passing `0% >5K` on the 4th try provides much weaker statistical evidence than a 1st-try pass.

**Required protocol:**
1. **Build a fresh, untouched procedural unseen-building bank (`fresh_v5-24` or `30`, `~$0.65` GCE run):** Generate brand-new seeds via `run_floor_generator.py` + `run_scenario_generator.py` covering all 4 constructions (`heavy_masonry`, `medium_concrete`, `light_steel_frame`, `curtain_wall`), both `FP` and `NoFP` subsets, cold-feasible strips (Minneapolis, Fairbanks mild/mid), and cooling/swing strips (Denver, Atlanta, Phoenix, Singapore), with **zero overlap** against `dev-29`, `conf-15`, `audit-18`. Lock its manifest + SHA before running V5.
2. **Primary promotion gate = `fresh_v5-24/30`.** Secondary sanity check = **one disclosed shot** on `conf-15 + audit-18` (explicitly reporting `"4th evaluation; prior V4 cold-tail failure motivated H1"` in the paper — zero hiding!).

### 3.3 Exact Pre-Registered Kill Gates for V5 (Zero Waivers)

Run **one** DEV screen (`dev-29 + nofp-6`), freeze `V5_HASH`, then run **one** GCE/Speed evaluation on `fresh_v5-24/30` (primary) + `conf-15 + audit-18` (secondary):

- **DEV Gates (`dev-29 + nofp-6`, vs `V3_Anchor` & `V4_Clean_Full`):**
  1. `tune_15` mean Δ vs V3 `<= -0.80%` and `>= 13/15` wins; `0` new `>5K` scenarios vs V3.
  2. `nofp_6` mean Δ vs V3 `<= -1.10%`, `6/6` wins, `max >5K% == 0.000%`.
  3. `b2_fairbanks_m15k` `>5K` steps `<= V3 (99)` (verifying `H1` actually cured the mechanistic root cause, even if MAE gives back `+0.2..+0.8%` vs V4!).
  4. `dev_29_all` mean Δ vs V3 `<= -0.45%`; `mean pol_ms <= 3.5 ms` (`<= 10 ms` hard).
  5. Exact unit test: `H1` disabled recovers bit-for-bit `V4_Clean_Full`; `NoFP` + `ASHP` + `K=1..12` smoke pass with zero `NaN`/rejections.
- **Primary Unbiased Holdout Gates (`fresh_v5-24/30`, vs `V3_Anchor`):**
  1. Pooled mean Δ `<= -0.50%`, win rate `>= 75%`, every weather station mean Δ `<= +0.10%`.
  2. **`NoFP` subset** mean Δ `<= -0.80%`, `0` new `>5K` scenarios vs V3.
  3. **Tail Safety (cold-feasible scenarios where `V3 max wK <= 5.0 K`):** `V5 max wK <= 5.00 K` (zero cliff crossings!) AND `V5 >5K% <= V3 >5K%` on all extreme infeasible scenarios (zero tail regressions!).
  4. Runtime `<= 4.0 ms/step` (projected Kaggle `< 5 h`, target `< 3 h` inside `9 h` cap).
- **Secondary Sanity Check (`conf-15 + audit-18`, disclosed 4th touch, vs `V3_Anchor`):**
  1. Pooled-33 Δ `<= -0.50%`, `>= 27/33` wins, `0` new `>5K` scenarios (`max >5K% == 0.000%`), `max wK <= 5.00 K`.
  2. **Failure of ANY gate above -> IMMEDIATE `NO_V5_SUBMISSION`, lock `{V3 59971136, V2 59272988}`, freeze engineering, start paper.**

---

## 4. Winning the `$10,000` Round 2 OpenReview Paper Track (`Jan 15, 2027`)

### 4.1 The `#757` Elephant in the Room

Let's be brutal: **If you write a "look at our controller" paper from `Rank #757 (0.01000)`, you will lose to Top-10 leaderboard papers.** Reviewers reject weak-score method claims.

**How a `#700–#757` team realistically wins Top 1–3 (and strongly locks Top 12):** Pivot 100% away from *"we won the leaderboard"* to ***"we ran the most rigorous scientific audit of what actually works, what fails in real `sbsim`, and why better physics can break myopic control."*** Remember Round 1 winner **Shieh & Fu (`EDITH`)** won 1st place *not* by holding `#1` on Kaggle, but by answering a crisp, falsifiable, ablation-backed scientific question. NeurIPS competition-track reviewers actively reward **reusable negative results, benchmark bug disclosures, exact-parity audits, and transfer failure modes** — *provided* they are tightly framed, mathematically grounded, and free of leaderboard sour grapes.

### 4.2 Critique & Upgrade of Working Thesis

- **Working title critique:** *"Lag-Honest Oracles, Exact-Parity Falsification, and Accuracy-Induced Tail Inversion: What Actually Transfers in the Smart Buildings Challenge"* stuffs **three** unrelated nouns before the colon. Tighten it to **one memorable headline**:
  - **Recommended Title:** ***When Better Physics Breaks Myopic Control: Exact-Parity Falsification, Precision Economics, and Unbilled-Load Audits in the Smart Buildings Challenge***
- **Strongest pillars (lead with these!):**
  1. **Accuracy-Induced Tail Inversion (`FlowTret + TsaEchoFix` -> `V5`):** Removing `+1.39 K` `AreaTret` bias improved pooled MAE (`-0.69%`, `31/33`) and `NoFP` (`-1.49%`, `6/6`) yet flipped a latent 1-step bang-bang knife-edge (`TOT_ON: 0.010159 -> 0.010284 vs OFF 0.010150`), causing a `4.56 K -> 5.62 K` cliff violation — cleanly cured by symmetric receding-horizon switching (`V5`). This is genuinely novel, generalizable to real-world BMS/MPC engineering, and visually unforgettable (one crisp `step=298` figure!).
  2. **Exact-Parity Audit (`0.000000%` NMBE, `max|Δr_t| = 1.70e-8` over `69,120` steps) + Real-`sbsim` Falsification of Popular HVAC Folklore:** Occupied AHU PWM (`Strict50_0.60`: gas `+3.0%`, `P 39×`, `MAE +79%`; cooling PWM `+9.1%`), mechanical TOU pre-cooling (denominator dilution), and naive `1.0x` myopic weights — proven with analytic `35 °C` coil-headroom conservation + real PDE rollouts.
  3. **Ethical `ASHP > 180 kW` Unbilled-Heat Audit + ASHRAE 62.1 Min-OA Floor:** Non-exploiting V3 triggers `755` steps (`8,619 kWh` unbilled vs `31,102 kWh` billed = `21.7%`). Present calmly, with a minimal reproducible unit test and **zero speculation or accusation** about other leaderboard teams.
- **Weakest parts (tighten or demote!):**
  - *"`R7`/`R7b` failed twice"* reads like an engineering diary unless reframed as a **Precision-Recall Break-Even Frontier Theorem for `0.6 / N_t` Penalties**: derive the exact required precision `p*(N_t, ΔT)` vs hour of day, and explain *why* `R7b` achieved `99.2–100%` precision and net gains on heating (`-0.63%..-3.82%`) yet collapsed to `90.0–96.2%` on cooling (`+2.40%..+5.99%`).
  - *Edge-hygiene bundle (`18:55`, Day-0, `310 K` drain):* Demote to a 3-row Appendix/ablation table; reviewers do not prize `0.2%` implementation housekeeping.
  - *Keep `conf-15 + audit-18` disclosure crystal clear:* State exact touch counts (`V2`, `V3`, `V4`, `V5`) and anchor generalization claims on the **brand-new untouched procedural bank**.
- **Two cheap, high-leverage new experiments (`~$1–$2` GCE total) to elevate impact dramatically:**
  1. **Surrogate-vs-Real Ranking Inversion Study (direct synergy with owner's *TMLR* paper!):** Replay the *exact same* `8–10` controller variants (`PWM`, `StartLate`, `R6`, `R7b`, `V3`, `V4`, `V5`, `PID`) on (a) a detached 2R2C surrogate simulator vs (b) exact `sbsim`, reporting **Spearman ρ, top-1 pick, and exact sign flips**. Proves quantitatively *why* surrogate-in-the-loop RL/MPC papers hallucinate `-5%..-12%` wins that vanish in real PDEs.
  2. **Fresh Procedural Envelope × `FP/NoFP` × ASHRAE 62.1 `d_min` Frontier (`fresh_v5-24/30` + `d_min ∈ {0.0, 0.05, 0.10, 0.15, 0.20}`):** Gives reviewers (i) a true generalization benchmark beyond the 6 shipped buildings (`heavy_masonry`, `medium_concrete`, `light_steel_frame`, `curtain_wall`), (ii) `PID` vs `V3` vs `V4` vs `V5` (+ `ASHRAE G36` baseline if trivial to include), and (iii) the exact **irreducible ventilation-code energy floor** mapping `min_damper` / `max_recirc` to ASHRAE 62.1 (`L/s·person` + `L/s·m²`).

### 4.3 Recommended Paper Structure & Schedule (`Dec 19 -> Jan 14`)

**8–9 page NeurIPS Workshop Paper Outline:**
1. **Introduction & Contributions (1 p):** Three headline findings + honest LB positioning (`0.0099–0.0100`, focusing on scientific transferability, not SOTA-chasing).
2. **Simulator Physics, Exact-Parity Audit & Benchmark Discrepancies (1.25 p):** Table 1 (`0.000000%` NMBE over `69,120` steps) + `PR #2/#3` notes + concise `ASHP > 180 kW` ethical audit (`guard-not-exploit`).
3. **Real-`sbsim` Falsification & Surrogate-vs-Real Ranking Inversion (1.5 p):** `35 °C` coil-headroom proof + Table 2 (PWM, TOU, Start-Late, `1.0x` myopic) + **New Experiment 1** (Spearman rank inversion).
4. **Lag-Honest Occupancy Oracles & `0.6 / N_t` Precision Economics (1.25 p):** AM look-ahead bias, `lag=+1/+2` `70 W` convection SNR (`8.6×`), analytic break-even precision curve + `R7b` heating-vs-cooling asymmetry.
5. **Accuracy-Induced Tail Inversion & Symmetric Receding-Horizon Fix (1.5 p):** Exact `step=298` causal dissection (`FlowTret` unmasking `TOT_ON: 0.010159 -> 0.010284`), `V5` `H1` cure, and `dev-29` + **`fresh_v5-24/30`** + disclosed `conf-15 + audit-18` tables.
6. **ASHRAE 62.1 Ventilation Floor & Generalization (`FP` vs `NoFP`) (1 p):** **New Experiment 2** (`4` constructions × `FP/NoFP` + `d_min` sensitivity curve) explaining why `97%+` of regret is irreducible occupied/ventilation load.
7. **Limitations, Reproducibility & Ethics (0.5 p):** Double-blind safe artifact hashes, compute budget, explicit multiple-testing log. *(Appendix: edge hygiene, exact equations, full per-scenario tables.)*

**Schedule:**
- **`Dec 19–22` (Hard Cap, 3 days):** `H3` 30-min diagnostic -> build `src/sb_ctrl_v5/` (`H1` only) -> build `fresh_v5-24/30` (locked manifest) -> DEV + 1 GCE holdout cycle -> lock Kaggle final 2 slots (`{V5, V3}` or `{V3, V2}`) and run full `internet=False` gateway smoke!
- **`Dec 23–28` (6 days):** Run **New Experiment 1** (Surrogate-vs-Real ranking inversion) + **New Experiment 2** (ASHRAE 62.1 `d_min` sweep + `G36`/PID baseline on `fresh_v5`) + verify **every single external citation** directly from PDF/OpenReview (Shieh & Fu `EDITH`, Rudra et al., `arXiv:2611.35718`).
- **`Dec 29–Jan 3` (6 days):** Draft full LaTeX paper + 5 publication-grade vector figures; **Jan 3 checkpoint:** confirm Kaggle **Entry/Merger** status & selected 2 final submissions.
- **`Jan 4–Jan 9` (6 days):** Adversarial self-review (double-blind compliance check, numbers audit against JSONs, clarity pass on `step=298` and `0.6/N_t` precision theorem).
- **`Jan 10–Jan 13` (4 days):** Final polish, clean anonymized reproducibility repo/supplementary bundle, final Kaggle submission sanity check (`internet=False`, `<= 9 h` projection, Slot A/B checkboxes).
- **`Jan 14`:** Submit to OpenReview **24+ hours before `2027-01-15 23:59 UTC`** deadline (zero last-day outage risk).

---

## 5. Top 3 Hidden Risks We Are Currently Underestimating

1. **Double-Blind Desk Rejection, Unverified Citations & Prize-Framing Drift (Paper Track):**
   - *Risk:* OpenReview Round 2 reviews typically enforce anonymity — accidentally referencing your GitHub URL, Kaggle team name, `OpenUBEM`, or your *TMLR* RLVR paper in first person triggers desk rejection. Worse, citing unverified numbers (`arXiv:2611.35718`, `EDITH 0.00947`, or the wrong Round 2 prize pool) destroys reviewer trust immediately.
   - *Mitigation:* Check OpenReview Round 2 CfP anonymity/disclosure rules on `Dec 23`; read full PDFs of every cited work before inserting a single number; strip author/team/repo identifiers if double-blind; cite own prior work strictly in the third person if needed.
2. **Scope Creep Past `Dec 22` + Final Kaggle Packaging / Runtime Failure (`2027-01-15`):**
   - *Risk:* `"Just one more tweak to H1 / R7c / kappa"` burns 10–14 days, starving the paper and rushing Kaggle packaging. Meanwhile, hidden test buildings can exceed training grid sizes (pushing `sim_ms` higher under Kaggle's `9 h` wall clock) or pass `floor_plan=None` / unexpected `K` / `ASHP`, and forgetting to tick the **2 final submission checkboxes** (or letting `internet=False` / import paths break) throws away weeks of work.
   - *Mitigation:* Enforce the `Dec 22 23:59 UTC` hard stop unconditionally. Before locking V5 (or V3), run an offline `internet=False` Kaggle gateway test with `NoFP`, `ASHP`, and worst-case `K`/`V`, verify `pol_ms <= 3.5 ms` (`< 15%` overhead on top of `sbsim`), and explicitly screenshot/verify Slot A + Slot B selection on Kaggle on both `Jan 3` and `Jan 13`.
3. **Statistical Over-Claiming from Adaptive Holdout Reuse & Unchecked Round-2 Competition Rule Compliance:**
   - *Risk:* Calling a 4th evaluation on `conf-15 + audit-18` an "untouched holdout" after fixing a bug observed on `building_train_1/fairbanks_1` will get shredded by a sharp NeurIPS reviewer. Separately, publicly disclosing the `ASHP > 180 kW` billing bug on OpenReview/arXiv *before* checking competition rules (or posting code early before `2027-01-15`) could inadvertently violate embargo or fair-play rules — or help exploiters right before the deadline!
   - *Mitigation:* Use `fresh_v5-24/30` as the sole unbiased claim-bearing holdout; explicitly label `conf-15 + audit-18` as `"4th evaluation (secondary regression check, post-V4 diagnostic)"`; privately report the `ASHP > 180 kW` bug to hosts if not already disclosed, and hold public paper/code release until **after** the `2027-01-15` final submission cutoff (or confirm OpenReview Round 2 visibility rules are private/post-deadline).

---

## Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block (Propagated Verbatim)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}` and `building_audit_*`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).
