# Version 4 (`v8`) Implementation Plan — Smart Buildings Competition (NeurIPS 2026)

**Date:** 2026-12-18 *(Stage 4C `105/105` Complete | V4 Pre-Registration Locked `524aa21` | Stage 4D Live on Speed HPC)*  
**Status:** **Stage 4A (`316/316`) + Stage 4B (`src/sb_ctrl_v4/` `5/5 PASS`, `V4_HASH = d5418871dc2730fc`) + Stage 4C (`105/105` GCE `49.4 min`, `V4_Clean_Full` `15/15` `tune_15` `-1.10%` & `6/6` `nofp_6` `-1.49%`) COMPLETE** | **Stage 4D One-Shot Holdout (`66` tasks, `conf-15 + audit-18`) RUNNING DETACHED ON SPEED HPC (`1805099`/`1805100`, `29/32` CPUs)** | **Stage 4E Bundle Built (`747fe4f2f348e804`)** ([`reports/v4_preregistration.md`](reports/v4_preregistration.md))  
**Workspace:** `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`  
**Locked Baselines:**
- **V3 Slot A (`v7_graph_switched_mpc`, `P = d08_g100_L5s2_253`):** `code_hash = 238f96383688d7e3`, `bundle_hash = 4e041317503beaa1`, Kaggle Ref **`59971136`**, Public LB **`0.01000`**, Rank **`#757 / 1,156`**; holdout `pooled-33 = 0.006987`, `0.000% >5K`, `pol_ms = 2.54 ms`.
- **V2 Slot B (`v6_switched_mpc`):** `code_hash = 2992711848bcfa11`, Kaggle Ref **`59272988`**, Public LB **`0.01013`**.
- **V1 Retired Backup:** `59216721` (`0.01032`, retired from final 2-slot pair).

**Targets (`2026-12-16` LB, `29` days to `2027-01-15 23:59 UTC`; Entry/Merger `2027-01-03`):**
- Leaderboard tiers: Top 50% `0.00973` (`-2.7%`), Top 25% `0.00927` (`-7.3%`), **Top 10% `0.00897` (`-10.3%`)**, **Top 5% `0.00877` (`-12.3%`)**, Top 1% `0.00854` (`-14.6%`), `#1 = 0.00814` (`-18.6%`).
- **Post-Wave-1 Calibrated V4 LB Projection (Unanimous Tri-IMP Verdict: `TARGET_0092_0094_ROBUST_TRANSFER_PLUS_TOMOGRAPHY`):** Realistic zero-exploit **`0.0091–0.0095`** (`-5%` to `-9%`), optimistic clean tail **`0.0089–0.0091`** (`Top 8%–15%`) if unseen-building transfer recovery + lag-honest PM Bayes tomography clear Wave 1b gates — paired with the **\$15,000 OpenReview Final Paper Track** (\$10,000 remaining Round 2 Final Paper Awards, due **`2027-01-15 23:59 UTC`**). *Do NOT chase `#1 = 0.00814` via ASHP `>180 kW` unbilled-heat exploitation or Public-LB probing.*

---

## 1. Strict Immutability, Zero-Leakage, Ethical & Compute Guardrails

1. **Locked Artifacts (NEVER EDIT):**
   - **V1:** `submissions/sub_final_slotA_v4_tight.{py,ipynb}`, `submissions/sub_final_slotB_v5_econp.{py,ipynb}`, `kaggle_push/`, `src/sb_ctrl/observer.py`, `src/sb_ctrl/policies/supervisory.py`.
   - **V2:** `submissions/sub_v2_slotA_switched_mpc.{py,ipynb}`, `kaggle_push_v2/`, `src/sb_ctrl/observer_v2.py`, `src/sb_ctrl/policies/switched_mpc.py` (`code_hash = 2992711848bcfa11`, tag `v2-m4-slotA-2992711848bcfa11`).
   - **V3:** `submissions/sub_v3_slotA_graph_switched_mpc.{py,ipynb}`, `kaggle_push_v3/`, `src/sb_ctrl_v3/` (`code_hash = 238f96383688d7e3`, `bundle_hash = 4e041317503beaa1`).
   - **Shared Ground Truth & Frozen Splits:** `data/raw/`, `reports/folds.csv`, `reports/train_proc_folds.csv`, `reports/v2_stress_folds.csv`. Existing `scripts/test_core.py` (`5/5 PASS`), `scripts/test_v2_core.py` (`8/8 PASS`), and V3 unit/parity tests must remain passing at all times.
2. **V4 Isolation:**
   - Stage 4A verification & waterfall scripts live strictly in `scripts/v4_stage4a/`.
   - All V4 controller modules live strictly in an isolated sibling package `src/sb_ctrl_v4/` (zero `smart_buildings` imports inside the runtime policy core).
3. **Zero-Leakage Discipline:**
   - `conf-15` (`15` scenarios) and `audit-18` (`18` scenarios) in `reports/folds.csv` remain **100% untouched** across Stages 4A, 4B, and 4C until the single pre-registered one-shot Stage 4E holdout after full code and hyperparameter freeze.
   - Development & ablation use strictly:
     - `tune_fast-6`: `building_train_2/fairbanks_2`, `building_train_2/phoenix_6`, `building_train_5/denver_3`, `building_train_5/singapore_4`, `building_train_8/atlanta_1`, `building_train_8/fairbanks_8`.
     - `dev-29`: `tune-15` + `train_proc-8` + `v2_stress-6` (`v2_ashp_fairbanks`, `v2_ashp_atlanta`, `v2_hot_riyadh_p10k`, `v2_shift_sched_0820`, `v2_cold_heavy_m15k`, `v2_light_steel_minn`).
     - Freshly generated unseen procedural stress scenarios (`4` constructions × Boiler/ASHP × `floor_plan=None` × shifted schedules, disjoint from holdouts).
4. **Anti-Reward-Hacking Rule (ASHP `180 kW` Unbilled-Heat Bug):**
   - In `data/raw/smart_buildings/smart_control/simulator/air_source_heat_pump.py`, delivered heat is uncapped while electrical billing caps at `min(Q_req, 180_000 W) / COP(T_out)`.
   - Stage 4A `exact_billing.py` matches this simulator billing equation strictly to verify `0.000%` billing parity, **but `src/sb_ctrl_v4/` MUST enforce a hard aggregate guard & inter-AHU phase stagger keeping demand `<= 180 kW` — NEVER exploit unbilled heat** — and disclose the bug transparently in the OpenReview paper.
5. **Compute & Budget Hygiene:**
   - **Zero heavy local macOS compute:** local macOS is restricted strictly to code edits, git, and `< 30 s` unit/parity checks.
   - Heavy rollouts/sweeps run exclusively on **Speed HPC `ps`** (`<= 32` CPUs) or optional **Google Colab Pro+** (`1,777.44 CU` remaining, hard V4 cap `<= 25.0 CU`, mandatory `colab stop --all` + `Usage rate: 0.00/hr` verification). Keep **GCP Spot credits** completely untouched.
6. **Kaggle Final Selection Rule (Deadline `2027-01-15 23:59 UTC`):**
   - Manually select the top 2 final submissions in the Kaggle UI before `2027-01-15 23:59 UTC` (current safe floor `{59971136 (0.01000), 59272988 (0.01013)}`; replace with V4 Slot A and Risk-Orthogonal Slot B only after pre-registered holdout gates pass).

---

## 2. Speed HPC Rules & Compliance (Mandatory Block)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via `sbatch`, sync verified weights/configs back locally, package clean offline Kaggle notebooks, and verify runtime well within Kaggle's `<= 9 hours` wall-clock cap (target `< 2 hours` across `259,200` steps, `< 20 ms/step` worst-case including startup).

*(Existing Speed helpers: `scripts/speed/_cpu_cap.sh`, `scripts/speed/submit_eval.sh`, `scripts/speed/submit_sweep.sh`, `scripts/speed/eval_sweep_array.sbatch`, and `scripts/speed/gather_sweep.sbatch` enforce `<= 32` peak `R+PD` CPUs across array expressions via POSIX `awk` without touching login-node Python.)*

---

## 3. Source-Verified Arbitration: Tri-IMP Audits vs. Round 3 Deep Research vs. `sbsim`

All three independent IMP reviews ([`V4_ARCHITECTURE_IMP_REVIEW_CLAUDE_OPUS_5_5.md`](V4_ARCHITECTURE_IMP_REVIEW_CLAUDE_OPUS_5_5.md), [`V4_ARCHITECTURE_IMP_REVIEW_DEEPSEEK_V4_1_FLASH_FREE.md`](V4_ARCHITECTURE_IMP_REVIEW_DEEPSEEK_V4_1_FLASH_FREE.md), [`V4_ARCHITECTURE_IMP_REVIEW_GEMINI_4_CARBON.md`](V4_ARCHITECTURE_IMP_REVIEW_GEMINI_4_CARBON.md)) unanimously voted **`REVISE_PILLARS_FIRST`** prior to writing `src/sb_ctrl_v4/`. Synthesizing those audits with our 5 live-verified Round 3 Deep Research reports ([`ROUND3_V4_RESEARCH_SYNTHESIS.md`](reports/deep_research_v4/ROUND3_V4_RESEARCH_SYNTHESIS.md)) and direct `sbsim` source checks establishes the following eight binding decisions:

| Topic / Tension | Tri-IMP Positions | Round 3 Deep Research + `sbsim` Ground Truth | Binding V4 Decision |
|---|---|---|---|
| **1. Baseline Accounting & `F0` Discrepancy** | Claude flagged `4.3–4.9×` `v2_bucket_audit.json` gap (`F0`); DeepSeek §2.1/§8 ledger exact. | `v2_bucket_audit.py` already weighted components by `(0.6, 0.2, 0.2)`; Claude double-weighted them. Exact 8-scenario aggregate: `2.89%` comfort, `97.11%` E+C (`O_on_heat 57.1%`, `U_precond 26.5%`, `O_on_cool 9.7%`, `U_freeze 3.1%`, `C_empty_on 1.9%`, `U_off 1.5%`, `O_off 0.0%`; cold = `82.5%`; OA = `47.3%` dev gas). | **Closed.** Use DeepSeek §8 ledger + verify `sum(step_reward) / 8640 == episode_score` to `1e-6` in Stage `4A.0`. |
| **2. Round 2 Simulator Shifts Missing in V3** | Gemini noted `t+1` shift, Day-0 `reset()` bug, `(2-r)` fan; Claude noted US holiday mismatch & `180 kW` ASHP bug. | `Prompt 1` & `sbsim` verify local repo runs **Round 2 (`PR #2` energy-balanced tank, `PR #3` airflow-weighted $T_{\text{ret}}$, `Forum 749945` 1-step `num_occupants` lag)**. V3 uses area-weighted $T_{\text{ret}}$ (`+1.39 K` bias), misses `(2-r)` fan, misses `C_kink` damper cap & analytical $T_{\text{sa}} = \min(T_{\text{mix}}, T_{\text{sa,sp}})$, misses `18:55` shutoff / Day-0 `z0`, and ignores `holidays.US()`. | **Adopt Unconditionally** in `plant_physics.py` & `observer_3r3c.py` + `N_max`-adaptive Bayesian holiday wait (`<= 2e-4` FPR). |
| **3. `A2` Occupied AHU Duty-Cycling (`O_off > 0`)** | Claude: `-3%..-7%` at `35°C, 200 Pa` with shallow swing; Gemini: Gate OFF when `d_z > 0.10` (`> 1,079 W/zone`, `35°C` cap). | `Prompt 2` proves 3-node Schur-complement rebound + `308.15 K` headroom penalty makes shallow `(1,1)`/`(1,2)` at `200 Pa` save `-11.1%` (Fairbanks `-30°C` core/part-load), `-51.3%` (Denver `-5°C`), `-81..87%` (Atlanta `+3°C`), and `-27.2%` (Phoenix part-load `< 8.8 kW`), while naturally saturating ON above `d_z > 0.10` or `> 9.1 kW` cooling. Inter-AHU `φ_k = k mod 3` stagger cuts 9-AHU peak reheat `223.6 -> 76.3 kW`. | **Keep Conditional PWM + Hard Headroom Gate.** Verify `L2b` (`O_off > 0`) vs `L2a` (`35°C` continuous) in Stage `4A.1`; **KILL `O_off > 0`** if paired gain `< 2.0%` or any new `> 5 K`. |
| **4. `A3` Morning "Start Late" & `1.5 m³` Boiler Drain** | Claude: `U_precond` `85–95%` unavoidable, tank drain `< 0.3%`; Gemini: `30–38%` `U_precond` avoidable (`-3.2%..-4.8%` LB). | `Prompt 3` finds `Boiler.apply_heat_draw` fires 24/7 even when `HWS=OFF`, **off-peak electricity shrinks reward denominator (`+3.2%..+10.4%` pre-dawn gas penalty!)**, and `06:00` adds `+8 W/m²`. HiGHS SLP shows `52%–89%` `U_precond` waste on uncongested mornings; JIT + `310 K` drain saves `~600 MJ/30d` (`-3.06%` Atlanta, `-0.55%` Denver, `-0.24%` Fairbanks, zero risk). | **Fix `HWS=OFF -> 310 K` + JIT/`310 K` drain unconditionally.** Settle avoidable Start-Late sprint ceiling empirically in Stage `4A.1` (`L1`, keep if `>= 1.5%` gain & `0 > 5 K` using monotone Arctic envelope). |
| **5. `A5` Full-Deadband Arbitrage & Denominator Dilution** | Unanimous **KILL** on mechanical TOU pre-cooling (`setpoint_energy_carbon_regret.py:298-311` dilutes `+25%` TOU to `+7.5%..+8.7%` vs `-31%` DX COP loss). | `Prompt 4` proves **strictly `P_AC == 0` free economizer** achieves `COP_eff = 12.6 vs 2.08` (`6.5×` diurnal swing in `denver_3`, `atlanta_1`, `phoenix_3`), self-gates `singapore_4`/`phoenix_6` to `0.0 h`, and saves `-18.4%..-52.5%` on `180 kW`-capped `ASHP` winter mornings via `COP(T_out)` lift. | **Hard-forbid mechanical TOU pre-cooling.** Test `P_AC == 0` economizer + ASHP diurnal arbitrage in Stage `4A.1` (`L3`); **KILL `A5` econ** if `< 0.8%` overall AND `< 5.0%` on cool-morning scenarios. |
| **6. `A7` Per-Zone Empty-Room Tracking (`ΔN_t = -1`)** | Claude skeptical on low SNR; Gemini proposed `70 W` convection tomography (`0.000 mK` direct room-mean swap error). | `Prompt 1` (Rudra et al. `-3.7%` on `48/48` Round 2 runs) + `Prompt 3` 2D CV PDE proof reconcile both: unconditioned $T_z$ fails (`SNR = 0.32–0.64`), but **`ΔN_t = -1` event-gated quiescent innovation attribution** with flow-$T_{\text{ret}}$ correction hits **`+13.7..+16.7 dB` SNR** (`82.5%` recall at `0.1%` FPR). | **Gate on Stage `4A.1` (`L1b`)** contrasting omniscient (`O6_omni`) vs causal (`O6_causal`) with unconditional `<= 2.2 K` floor; **KILL** if `< 1.5%` causal gain or any `> 5 K` / `> +0.3%` regression. |
| **7. `A4` Soft-$\ell_1$ & Asymmetric Conformal Margins** | Keep `A4` (`1.0×` units), never continuous shedding while ON; remove symmetric `0.08 K` floor (regressed Denver). | `Prompt 1` & `Prompt 4` confirm Chen et al. (`2611.33946`): average shadow price `0.15 < 0.60` enforces hard band in `95%+` steps while `1.0×` soft-$\ell_1$ relaxes only discrete wakes / outlier `P_stat`. `-0.407` left-skewed convection bursts prove asymmetric Newsvendor margins (`[0.15, 0.24] K` cold vs `[0.01, 0.05] K` warm). | **Keep Exact `1.0×` Soft-$\ell_1$** in `Slot A` (discrete wake & outlier `P_stat <= 0.40 K`), disabled in `Slot B`; use asymmetric Newsvendor conformal margins calibrated to `A1` `σ_z`. |
| **8. `A6` Learned / GNN / RL Slot B & Oracle** | Unanimous **KILL `A6`** (Days 1–20+) and **DROP detached surrogate oracle** in Stage 4A. | `Prompt 1` shows published neural/RL policies trail physics inversion by `38%–480%` (`0.0134–0.0585` vs `0.00944`). `Prompt 5` diagnoses all 5 V3 surrogate oracle bugs and builds live-verified `0.000e+00 W` Tier 1 + `~365 us` `SbsimFastSnapshot` Tier 2 real-`sbsim` oracle. | **KILL `A6` permanently on critical path.** Use real-`sbsim` Tier-1/Tier-2 waterfall in Stage 4A; make Slot B a **risk-orthogonal Hard-Barrier Physics OCP sibling** (`v8_fortified_hardbarrier_ocp`). |

---

## 4. Revised V4 (`v8`) Thin V3-Shielded Architecture (`src/sb_ctrl_v4/`, Post-Wave-1 Pivot)

Based on Wave 1 real-`sbsim` falsification ([`wave1_forensic_autopsy.md`](reports/v4_stage4a/wave1_forensic_autopsy.md)) and the unanimous Post-Wave-1 Tri-IMP audit ([Gemini](V4_POST_WAVE1_IMP_REVIEW_GEMINI_4_CARBON.md), [Claude](V4_POST_WAVE1_IMP_REVIEW_CLAUDE_OPUS_5_5.md), [DeepSeek](V4_POST_WAVE1_IMP_REVIEW_DEEPSEEK_V4_1_FLASH.md)), we **permanently KILL** active occupied AHU PWM (`inner_switched_mpc.py` pulsing), mechanical TOU pre-cooling, indiscriminate `1.0× / 0 K` frontier weights, high `T_hw = 348 K`, and heavy 14-block SLP rewrites. Instead, `src/sb_ctrl_v4/` will be built ONLY from levers clearing Wave 1b pre-registered gates as a **thin, modular, V3-shielded pure-NumPy overlay (`< 900` lines, `~1.2–2.5 ms/step`, `< 2 h` Kaggle total, zero `smart_buildings` imports, frozen `src/sb_ctrl/` & `src/sb_ctrl_v3/` untouched)**:

1. **`src/sb_ctrl_v4/plant_physics.py` — Exact Plant Parity & Schedule-Edge Hygiene (`R1 + R2 + R4 + R6`)**
   - **`observer_v2.py:262-265` `305.0 K` `T_sa` Echo Fix (`R1`):** Reconstructs actual AHU supply air $T_{\text{sa}} = \min(T_{\text{mix,flow}}, T_{\text{sa,sp}})$ (since `air_handler.py` has cooling coil only; `-2.08%` FP / `-3.53%` NoFP on 2-day `atlanta_1`).
   - **Exact `PR #3` Flow-Weighted `T_ret` + Post-KKT `C_kink` & `R_hdr` Projection (`R2`):** Evaluates candidate `(C, K)` return air using actual VAV airflows with re-solved reheat valves, and re-clamps valve-saturated (`reheat >= 0.98`) dampers to `<= 0.99 * g_peak_actual` (strictly more net heat, strictly less fan/OA).
   - **Schedule-Edge Hygiene & Clean `310 K` Drain (`R4`):** Fixes Day-0 `06:00` zero-occupancy blindness (`observer_v2.py:322-328`), replaces V3's artificial `min(8.0, ...)` holiday arrival cap (`L394`) with true $N_{\max}$-scaled Bayesian holiday detection, adds `18:55` zero-comfort hard shutoff + `enable_l2_eod_coast`, and runs clean `310 K` afternoon boiler tank drain (**zero `165 kW` ASHP comfort-starving clamp**).
   - **Cooling Precision & Gated `P_AC=0` Free Night-Flush (`R6`, gated on Wave 1b):** Kills mechanical cooling `admm_shift < 0` when `T_out >= T_ret`, expands cooling SAT grid to 17 points including the `t_out + 0.05 K` free-economizer breakpoint, tightens warm-edge margin to `0.06 K`, and gates pre-dawn `P_AC=0` free night-flush strictly on `yesterday_rht_steps == 0` & cooling climate confirmation.

2. **`src/sb_ctrl_v4/observer_v4.py` — Blind & Unseen-Material Fast Online ID (`R3`, Pillar #1)**
   - Subclasses `CalibratedObserverV3` read-only with `R1` `T_sa` echo fix, unlocked `kappa` adaptation (`|hvac_shift| > 0.20 K`, `kappa ∈ [0.20, 3.80]` on `NoFP`) with exact `q_load` continuity recentering, fixed stable `beta_fast = 0.08`, and widened unoccupied/holiday `UA` bounds `[0.0, 5.5 * area * max(kappa, 0.5)]` (slashing 2-day `nofp/atlanta_1` by `-4.66%` and `-48 °C` `b8_fairbanks_m18k` worst excursion `4.04 K -> 1.06 K`).

3. **`src/sb_ctrl_v4/tomography_bayes.py` — Lag-Honest PM-Only Bayes Occupancy Tomography (`R7`, Pillar #2, strictly conditional on Wave 1b `D2` & `R7` gates)**
   - Exact `05:55` zero-state reset $p_z(0) = 1.0$; tracks morning arrivals (`06:00–12:55`, **zero AM release** to avoid look-ahead/arrival penalty) so `13:00` captures `0/1/2`-occupant rooms; attributes afternoon departures (`>= 13:00`) via 2-step persistence-checked `70 W` heat-balance innovations (common-mode median subtracted, HVAC command-step noise inflated, lag `+1/+2` aligned) + global count conservation; gates release by `P(n_z = 0) >= 0.985/0.994` + `N_t`-scaled Bayes break-even check + `N_t >= max(4, 0.08 N_max)` late-day re-lock + 2-step warming rebound revocation (verified `100.00%` precision / `0` FP on 2-day `atlanta_1` & `fairbanks_8`).

4. **`src/sb_ctrl_v4/policy_v8.py` — Thin V3-Shielded Orchestrator & Failsafe Guards (`R5` + OOD Shield)**
   - Composes Wave-1b-promoted modules cleanly on top of `SwitchedMPCV7Policy`, adds gated deep-cold excess-buffer Start-Late (`min(t_v3, 1.15 + 0.45*max(0, t_v3 - 1.15))` keeping V3 convex ramp) × bounded per-AHU `06:00` landing-error self-calibration + monotone Arctic safety floor, enforces ethical non-exploitative ASHP handling (no discretionary `>180 kW` bursts, never starves comfort), and falls back cleanly to frozen V3 on any anomaly.

---

## 5. Gated Execution Roadmap (`Stage 4A -> Stage 4E` + Paper Track, Dec 17 – Jan 15)

| Stage | Dates | Compute Target | Scenario Scope (Zero Holdout Contact) | Exit Gate |
|---|---|---|---|---|
| **Stage 4A.0 & Wave 1** | `Dec 17` (**DONE**) | Colab Pro+ (`4A.0`) + Detached GCE `c2d-highcpu-32` (`Wave 1`) | `tier1_8` (`8` Boiler+ASHP) + `52` local falsification probes | `4A.0` **`PASS 8/8` (`0.000000%` NMBE)**; Wave 1 (`88/88`) + Tri-IMP falsified PWM & uncovered `T_sa` echo / `NoFP` / `TAIL4` leaks |
| **Stage 4A.1 Wave 1b** | `Dec 17` (**DONE**) | Detached GCE `c2d-highcpu-32` (`sb-v4-stage4a1-wave1b`, `68 min`, `~\$1.15`, auto-deleted) | `wave1b_16` (`136/136` complete, [`wave1b_summary.md`](reports/v4_stage4a/wave1b_summary.md)) | **KEEP:** `R1` (`NF4 -0.61%`), `R2` (`T8 -0.50%`, `NF4 -0.84%` `-74.5%` gap, `TAIL4 -0.11%`), `R4` (`T8 -0.60%`, `0` new `>5K`). **PROVED:** `D1` (`TAIL4` `P -99.9%`), `D2` (`T8 -3.70%` / `-3.22%` vs `R2`, `8/8` wins). **KILL:** `R5`, `R6`, `R3` cooling unlock, v1 `R7` (`12–28%` FPR) |
| **Stage 4A.1 Wave 1c** | `Dec 18` (**DONE**) | Detached GCE `c2d-highcpu-32` (`sb-v4-stage4a1-wave1c`, `46 min`, `~\$0.70`, auto-deleted) | `wave1b_16` (`84/84` complete, [`wave1c_summary.md`](reports/v4_stage4a/wave1c_summary.md)) | **KEEP:** `W1c_R4_CleanSlotB` (`T8 -0.87%` `8/8`, `NF4 -1.26%` `4/4`, `TAIL4 -0.04%` `3/4`) + 6-line `PrecondArrivalHold` fix for V2/V3 `05:55` cliff. **KILL:** `R2b_SafeCkink` (`+0.00%`), `R10_TailGuard` (`+0.70%`), and tomography `R7b`/`R11` (`3.8–19.8%` FPR on cooling & unseen constructions) |
| **Stage 4B (Build `src/sb_ctrl_v4/`)** | `Dec 18` (**DONE**) | Local `< 2 min` unit, AST, OOD & 2-day smoke suite (`scripts/test_v4_core.py`) | `atlanta_1`, `nofp/atlanta_1`, `phoenix_6` NoFP, `v2_ashp_atlanta` (zero holdout) | Modular `src/sb_ctrl_v4/` (`V4_HASH = d5418871dc2730fc`, locked V2/V3 intact); **`5/5 PASS`** (`16/16` AST-clean, bit-exact V3 fallback, `0.63–0.81 ms/step`, `-2.19%..-3.97%` 2d smoke wins) |
| **Stage 4C (`dev-29 + NoFP-6` Validation)** | `Dec 18` (**DONE**) | Detached GCE `c2d-highcpu-32` (`sb-v4-stage4c-dev29`, `49.4 min`, `~\$0.90`, auto-deleted) | `dev-29` (`29`) + `NoFP-6` (`6`) × `3` configs (`105/105`, zero holdout) | **`V4_Clean_Full` WON:** `tune_15` **`-1.10%` (`15/15`)**, `nofp_6` **`-1.49%` (`6/6`, `0.000% >5K`)**, `dev_29` **`-0.65%` (`24/29`, `2.54 ms`)**; saved [`stage4c_summary.md`](reports/v4_stage4c/stage4c_summary.md) & [`dev29_v4_ablation.md`](reports/v4_ablations/dev29_v4_ablation.md); locked [`reports/v4_preregistration.md`](reports/v4_preregistration.md) (`524aa21`) |
| **Stage 4D/4E (One-Shot Holdout + Submit V4)** | `Dec 18–19` (**4D `DONE` -> `NO_V4_SUBMISSION`**) | Speed `ps` (`1805099`/`1805100`, `66/66 COMPLETED 0:0`, zero cloud upload) | **One-shot** `conf-15` (`15`) + `audit-18` (`18`) × `{P_V4_Clean_Full, F_V4_PurePhysics}` (`66` tasks) | [`summary.md`](reports/holdout/v4_stage4d/summary.md): **`NO_V4_SUBMISSION`**. `P_V4_Clean_Full` passed G1/G2/G3/G6 (`conf-15 -0.66% 15/15`, `audit-18 -0.73% 16/18`, `pooled-33 -0.69% 31/33`, all 6 stations negative, `2.66 ms`), failed G4/G5 on `building_train_1/fairbanks_1` (`0.101% >5K`, `5.62 K` vs V3 `4.56 K`); `F` failed G3/G4/G5 (`21/33`, `5.63 K`). Stage 4E bundle (`747fe4f2f348e804`) on hold; keeping `{V3 59971136, V2 59272988}` pending owner decision |
| **Stage 5 (V5 Cold-Tail Fix / LB Triage & Paper Track)** | `Dec 19–Jan 15` | Local DEV -> Speed `ps` / GCE + LaTeX / OpenReview | DEV root-cause (`b2_fairbanks_m15k`) done; optional `src/sb_ctrl_v5/` + ASHRAE 62.1 min-OA ablation | [`ROOT_CAUSE.md`](reports/v4_coldtail_diag/ROOT_CAUSE.md) isolated latent V2/V3 1-step bang-bang `ON->OFF` shutoff (`FlowTret` `+62`, `Tsa` `+28` `>5K` steps; `s=298` `TOT_ON=0.010284` vs `OFF=0.010150`). Decide V5 `H=6..12` switch guard (`Dec 19–Jan 10`) vs. locking `{V3 59971136, V2 59272988}` and focusing on OpenReview paper (`Jan 12–14`, deadline `2027-01-15 23:59 UTC`; *Jan 1 & Jan 7 checkpoints*) |

---

## 6. Best-of-2 Minimax Portfolio, Revised Headroom Budget & Risk Register

### Post-Wave-1 Score-Weighted Headroom Budget (vs V3 `0.01000`)

| Bucket / Wave 1b Rung | Realistic Clean Public LB Share | Notes & Empirical Verification Status |
|---|---:|---|
| **(a) Transfer, Observer & Plant Parity (`R1 + R2 + R3 + R4`)** | **`-3.5%` to `-6.0%`** | `305 K` `T_sa` echo (`-2.08%` FP / `-3.53%` NoFP 2d), `NoFP` `kappa`/`UA` (`-4.66%` 2d; `b8_m18k` `wK 4.04 → 1.06 K`), `PR #3` flow-`T_ret`, post-KKT `C_kink`, Day-0 occ + `k*` holiday + `18:55` + `310 K` drain |
| **(b) Active Occupied AHU PWM (`A2` / `L2b`)** | **`0.0%` (`KILLED`)** | Falsified in real `sbsim` (`Strict50_0.60` gas `+3.0%`, `P 39×`; `CoolPWM +9.1%`) & proven by `35°C` headroom conservation |
| **(c) Lag-Honest PM-Only Bayes Tomography (`R7`)** | **`-1.0%` to `-2.5%`** | Conditional on Wave 1b `D2` (`<= -1.5%`) & `R7` (`FPR <= 0.3%`); 2-day smoke hit `100%` prec / `0` FP (`-0.31%` incremental on `fairbanks_8`) |
| **(d) Gated Trajectory & Cooling Levers (`R5 + R6`)** | **`-0.8%` to `-1.8%`** | Deep-cold excess-buffer Start-Late + landing feedback (`-1.27%` `fairbanks_8`); 17-pt SAT + `0.06 K` warm margin + strict `P_AC=0` night-flush |
| **Interaction / Sub-Additivity Haircut** | **`+0.5%` to `+1.2%`** | Explicitly deducted |
| **Total Strictly Legal, Zero-Exploit V4 Reach** | **`-5.0%` to `-9.5%` (`0.00905–0.00950`)** | **Optimistic clean tail `~0.00890`**; do NOT chase `#1 = 0.00814` (exposed to ASHP `>180 kW` bug / LB probing) |

### Dual-Slot Best-of-2 Kaggle Portfolio (Post-Wave-1c Scope Freeze)
- **V4 Slot A (`v8_clean_physics_mpc`, `src/sb_ctrl_v4/`):** Pure physics-exact, zero-tomography V4 controller (`R1_TsaEchoFix` + `R2a_FlowTret` + `R4_EdgeDrain` + 6-line `PrecondArrivalHold` fixing V2/V3's `05:55` precond shutoff cliff; `V4_HASH = d5418871dc2730fc`, `< 1 ms/step` NoFP local, zero fragile occupancy heuristics).
- **Slot B Hedge:** Frozen V3 Slot A (`59971136`, Public LB `0.01000`, `code_hash = 238f96383688d7e3`) stays locked as our zero-risk floor until/unless a post-V4 candidate beats it on untouched pooled holdout. *(Final 2 slots chosen strictly on pooled holdout, never Public LB).*

### Top 5 Technical Risks & Fail-Closed Defenses
1. **PM tomography false release under low `N_t`:** Hard `N_t >= max(4, 0.08 N_max)` late-day re-lock + `p_empty >= 0.994` tightening at low `p_crit` + 2-step warming rebound revocation + `2.0 K` progressive elastic floor (`>5 K` unreachable); hard kill if Wave 1b `R7` fails `FPR <= 0.3%` or regresses any scenario `> +0.20%`.
2. **Online `kappa`/`UA` divergence on unseen buildings:** Exact `q_load` continuity recentering on every `kappa` step, fixed `beta_fast = 0.08`, unoccupied-only `UA` updates, strict physical clamps, and V3 fallback on innovation divergence.
3. **Extreme Arctic `-48 °C` tail (`TAIL4`):** `W1b_D1_TailFeas` + `W1b_R3_BlindFastID` test directly on `TAIL4` (`b8_fairbanks_m18k` already proven `0.00 K` feasible and `wK 4.04 → 1.06 K`).
4. **ASHP `180 kW` billing bug ethics & safety:** Never exploit `>180 kW` unbilled heat (forbid discretionary bursts `>180 kW`), AND never hard-clamp active comfort demand below physical heat loss (`v2_ashp_fairbanks` needs up to `722 kW`).
5. **Citation & paper integrity:** Verify full `arXiv:2611.35718` PDF and OpenReview `EDITH = 0.00947` page directly before citing in the Jan 14 paper.

---

## 7. \$15,000 OpenReview Final Paper Track Auto-Logging Spec (*Negative-Results + Methodology Paper*)

Working angle (unanimously endorsed across all 3 IMP reviewers as stronger than a leaderboard-only paper): ***Lag-Honest Oracles and Exact-Parity Falsification: What Actually Transfers in the Smart Buildings Challenge***:
1. **Table 1 — Exact-Parity Replay (`0.000000%` NMBE, `max|Δr| = 1.7e-8` over `69,120` steps)** & why detached RC surrogate oracles fail in closed-loop `sbsim`.
2. **Theorem & Table 2 — OA Conservation / `35 °C` Headroom Falsification of Occupied AHU PWM:** Mechanistic proof + real-`sbsim` falsification (`Strict50_0.60` gas `+3.0%`, `P 39×`, cooling PWM `+9.1%`).
3. **Table 3 — Lag-Honest Occupancy Oracles & `0.6 / N_t` Precision Economics:** Quantifying the `2.4×` AM look-ahead bias (`AM -3.85%` vs lag-honest PM `D2`), exact `lag=+1/+2` `70 W` tomography (`MAD=6.09 W`), and causal `N_t`-gated Bayes results (`R7`).
4. **Table 4 — Hidden-Transfer & Live Observer Bug Audit (`T8 + NF4 + TAIL4`):** Quantifying the `305 K` `T_sa` sensor-echo bug (`-2.08%` FP / `-3.53%` NoFP), `NoFP +10.41%` tax, `TAIL4` feasibility (`D1`), and recovery via `R1..R3`.
5. **Section 5 — Ethical Benchmark Audit & Untouched `conf-15 + audit-18` Holdout:** Documenting the `ASHP 180 kW` unbilled-heat mismatch (`755` steps, `8,619 kWh` unbilled under non-exploiting V3) with guard-not-exploit policy + paired bootstrap holdout evaluation (`V1..V4`).
