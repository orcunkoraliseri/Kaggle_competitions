# Version 3 (`v7`) Implementation Plan — Smart Buildings Competition (NeurIPS 2026)

**Date:** 2026-12-15  
**Status:** **Stage 3C Stack Sweep (`v3_stage3c_stack`, `1792918`/`1792919`, `257/464` = `55.4%` at 19:53 UTC) LIVE on Speed `ps` | Early Preview First Clean `PASS` (`v7c_03_qcm_ff100`: `J_rel = -1.38%`, `tune15 = -2.25%`, `hot = -2.62%`, `0` tail regressions)** (`src/sb_ctrl_v3/`, `code_hash = 2e740845abcfd609`, `8/8 PASS`; Locked V2 Slot A `code_hash = 2992711848bcfa11`, Kaggle ref `59272988`, Public LB **`0.01013`**; Locked V1 Slot A `code_hash = 153a43253d69995a`, Kaggle ref `59216721`, Public LB **`0.01032`**)  
**Workspace:** `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`  
**Target:** Deliver a realistic **`-2%` to `-4%` climate-balanced LB improvement** over V2 (`0.01013 -> ~0.0092–0.0099`, preserving Top-10% `0.00919` upside without overfitting LB noise), retire dominated V1 (`59216721`), finalize a clean 2-slot portfolio (`v7` + Locked V2 `59272988`), and preserve `$15,000` OpenReview Paper Track compatibility (due **Jan 15, 2027**).

---

## 1. Strict Immutability, Leakage & Compute Guardrails

1. **Locked V1 & V2 Artifacts (NEVER EDIT):**
   - V1: `submissions/sub_final_slotA_v4_tight.{py,ipynb}`, `submissions/sub_final_slotB_v5_econp.{py,ipynb}`, `kaggle_push/`, `src/sb_ctrl/observer.py`, `src/sb_ctrl/policies/supervisory.py`.
   - V2: `submissions/sub_v2_slotA_switched_mpc.{py,ipynb}`, `kaggle_push_v2/`, `src/sb_ctrl/observer_v2.py`, `src/sb_ctrl/policies/switched_mpc.py` (`code_hash = 2992711848bcfa11`, tag `v2-m4-slotA-2992711848bcfa11`).
   - Shared ground truth: `data/raw/`, `reports/folds.csv`, `reports/experiment_log.csv` (until Stage 3B/3C logged V3 runs). Both `scripts/test_core.py` (`5/5 PASS`) and `scripts/test_v2_core.py` (`8/8 PASS`) must remain passing at all times.
2. **Zero Leakage Discipline:**
   - Stage 3A uses **strictly `tune_fast` (`6` scenarios)** (`b2/fairbanks_2`, `b2/phoenix_6`, `b5/denver_3`, `b5/singapore_4`, `b8/atlanta_1`, `b8/fairbanks_8`).
   - `conf-15` and `audit-18` remain **strictly untouched** throughout Stage 3A, Stage 3B, and Stage 3C until one-shot pre-registered promotion in Stage 3E.
3. **Zero Heavy Local Compute Policy:**
   - Local macOS is restricted strictly to code edits, git, and lightweight `< 30 s` unit/parity checks (`test_core.py`, `test_v2_core.py`, `test_v3_core.py`).
   - Multi-step rollouts, multi-fidelity sweeps, and any GPU training run exclusively on **Google Colab CLI** (`colab`) or **Speed HPC `ps` CPU nodes** (`sbatch`).
4. **Google Colab CLI Budget & Hygiene:**
   - Current balance: `1,777.44 CU` (`colab usage`; `0.12 CU` spent in Stage 3A from `1,777.56 CU`). Hard Trial 3 cap: **`<= 25.0 CU` total** (remaining `<= 24.88 CU`) without explicit user re-approval (Stage 3A diagnostic + surrogate oracle spent **`0.12 CU`** vs `<= 5.0 CU` cap).
   - Always terminate sessions immediately (`colab stop --all`) after downloading results and verify `No active sessions` and `Usage rate: 0.00/hr`.
   - Keep **GCP Spot credits (`~£212` est.)** completely untouched.
5. **Kaggle Final Selection Rule (Deadline `2027-01-15 23:59 UTC`):**
   - Manually select the top 2 final submissions in the Kaggle UI before `2027-01-15 23:59 UTC` (currently **`59272988`** V2 `0.01013` + **`59216721`** V1 `0.01032`; replace V1 only if a V3 Slot A or orthogonal Slot B passes all pre-registered `conf-15`/`audit-18` gates and improves Public LB).

---

## 2. Speed HPC Rules & Compliance (Mandatory Block)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via `sbatch`, sync verified weights/configs back locally, package clean offline Kaggle notebooks, and verify runtime well within Kaggle's `<= 9 hours` wall-clock cap (target `< 2 hours` across `259,200` steps, `< 20 ms/step` worst-case including startup).

*(Blocker B1 RESOLVED: `scripts/speed/_cpu_cap.sh` computes exact peak `R+PD` CPUs across array expressions via POSIX `awk` without touching login-node Python; `submit_eval.sh` reserves `+1` gather CPU and caps arrays `<= 28`; unified `submit_sweep.sh` + `eval_sweep_array.sbatch` + `gather_sweep.sbatch` run `(config x scenario)` sweeps inside ONE single SLURM array so peak `R+PD <= 32`.)*

---

## 3. Verified Baseline & Why V2 (`0.01013`) Still Leaves Headroom

From `V2_M4_EVALUATOR_REVIEW.md`, `reports/v2_diagnostics/reviewer_probe/v2_bucket_audit.json`, `v2_flow_probe.json`, and `src/sb_ctrl/policies/switched_mpc.py`:

| Metric / Split | V1 Slot A (`59216721`) | V2 Slot A (`59272988`) | Leaderboard / Budget Benchmark |
|---|---|---|---|
| Public LB | `0.01032` (Rank `490/689`) | **`0.01013`** (`-1.84%`) | Top 10% `0.00919`, 1st `0.00837` |
| `tune-15` MAE | `0.006347` | **`0.006076`** (`-4.28%`, `14/15` wins) | Held-out 9 within `tune-15`: `-3.31%` |
| `conf-15` MAE (one-shot) | `0.008289` (`0.21% >5K`) | **`0.008051`** (`-2.88%`, `0.00% >5K`) | `13/15` wins, `worstK = 4.91 K` |
| `audit-18` MAE (one-shot) | `0.006668` (`0.00% >5K`) | **`0.006333`** (`-5.02%`, `0.00% >5K`) | `17/18` wins, `worstK = 2.42 K` |
| Inference Compute | `1.15 ms/step` | `1.18 ms/step` | Kaggle `748 s` on `atlanta_2`, `~20–30 ms/step` headroom |

### Five Structural Bottlenecks Confirmed in V2 Code & Diagnostics
1. **Zero Occupied AHU Coasting (`O_off = 0`) & Minimum-Damper `30%` OA Tax:**
   - Across all `8` scenarios in `v2_bucket_audit.json`, `O_off = 0` steps.
   - In cold climates (`v2_flow_probe.json`), `44.7%–74.8%` of heating VAVs sit at the `d = 0.10` minimum damper, burning `19%–35%` of occupied heating gas just to temper `200 Pa` minimum-flow `30%` OA (`46%–66%` total OA heating load).
   - In hot climates (`v2_bucket_audit.json`), `O_on_cool` is **`85.2%`** (`phoenix_6`) and **`89.8%`** (`singapore_4`) of total MAE, yet cooling min-damper OA waste and shallow cooling duty-cycling were never audited.
2. **Effectively 1-Step Myopic Control & Artificial Energy Down-Weighting:**
   - `enable_pulse_coast=False` by default (`switched_mpc.py:51`); the disabled Lever 2 only tested deep high-pressure pulses (`250–350 Pa`, `depth=0.35–0.55`, `switched_mpc.py:782-811`).
   - ADMM authority is clamped to `<= 0.1225 K` on `zhi_t` only (`switched_mpc.py:592,1241-1242`) and `|lambda_m| <= 1e-3` (`switched_mpc.py:611`).
   - Marginal energy costs are scaled down (`elec_weight_scale=0.72`, `gas_weight_scale=0.65`, `switched_mpc.py:78-79`), and `margin_v` pushes every zone `0.12–0.22 K` inside `[294, 297] K`—blocking selective micro-shedding when 1 lone perimeter zone keeps a 10-zone AHU ON.
3. **Morning Recovery (`24%–31%` of Cold MAE) & Open-Loop Arrival Tail (`M2`):**
   - `06:00–09:00` regret rose `9–13x` on cold dev scenarios (`b8_fairbanks_m18k` `5.46 K`, `proc_tight/fairbanks_cold` `5.56 K`) due to fixed open-loop convex preconditioning (`precond_convex_exp=1.90`, `precond_init_slack=0.88`, `switched_mpc.py:64-68,1205-1213`).
4. **Decoupled Zone Physics & `24+` Unscreened Knobs:**
   - `topology.py:91-173` discards inter-zone interior-wall conductance (`E_wall`) from `floor_plan`/`zone_map`, whereas `building.py` solves a coupled 2D finite-difference PDE.
   - `switched_mpc.py:57-80` exposes `24+` unscreened continuous knobs set manually without global sensitivity screening or constrained multi-fidelity BO.
5. **Low-Risk Uncollected Quick Wins (`m6`, `m7`, `C_empty_on`):**
   - `C_empty_on` contributes `1.5%–4.4%` of MAE (`v2_bucket_audit.json`), while `observer_v2.py:394` uses `0.35 * V` (`3.1–8.9 h` holiday lag) instead of `N_min = V`, and `switched_mpc.py:1106-1107` disables freeze-guard during detected holidays (`m7`).

---

## 4. Method Transfer Matrix from `B-NES-Heritage-P-LNZ` *(Revised Post-IMP)*

| `B-NES-Heritage-P-LNZ` Asset | Trial 3 (`v7`) Adaptation | Post-IMP Status & Anti-Hype / Exclusion Rule |
|---|---|---|
| `J14` Dual-Lens XAI & Symbolic Residuals | **2R2C-vs-`sbsim` Residual Attribution Audit**: decomposed 1-step `T_true - T_pred` and regime MAE (`U_precond`, `C+E`, `r_wall`) prior to designing `v7`. | **KEPT & DONE (Stage 3A).** Proved `r_wall ~ 0` at 1-step and localized `0.171–0.608 K` `ObserverV2` error to `unocc_precond`. |
| `J12` + `S24` Thermal Graph & Storage Audit | **Multi-Relational `Graph-2R2C` Multi-Step Rollout** (strictly in multi-step planner with online `h6` residual gate vs decoupled & `omit_floor_plan` fallback) + **`S24` $\eta_{\text{storage}}$ conduction-rebound check** on widened ADMM. | **KEPT (Multi-Step Only).** **KILLED:** `E_wall` inside 1-step KF (`r_wall ~ 0`), `plnz-env` 3D solar/BVH, and `WUFI`/VTT moisture modules. |
| `Protocol 03` + `J05` Paired CRN & Holiday Guard | **Paired CRN (`p05..p95`, `P(V3 < V2)`, fail-closed gates)** + **Inverse-Scaled `1/V` Two-Stage Holiday Gate (`+-1.8 K` standby -> late mild shutoff)** + always-on `freeze_guard_k` (`m7`). | **KEPT & FIXED (`B2`).** **KILLED:** Naive `N_min = V` gate (scales backwards!), Day-1 shortcut, weekday/Monday KOH arrival ILC, rolling conformal K-quantile margins, LLMs/VLMs/TSFMs (`J13`/`J19`). |
| `fast_sa_ml` (`J08` Screening / Co-Kriging) | **RETIRED for `v7`:** Exact 30-day (`8,640`-step) full-fidelity `sbsim` runs take only `~7 min` wall-time on `28` Speed CPUs (`~45–85` configs/night). | **KILLED:** `5`-day `LF` slices (break cold soak & holidays), `log1p(>5K%)` (zero gradient `< 5 K`), 24-knob Co-Kriging / Sparse PCE / Shapley -> replaced by **HF one-factor ablations -> `2^(k-p)` fractional factorial**. |

---

## 5. Revised Gated Roadmap (`Stage 3A -> Stage 3E`)

- **Single High-Rigor Track (`Track B` — `v7_graph_switched_mpc`):** Lightweight pure-NumPy switched MPC + explicit `UA + q_int(cm)` `ObserverV3` in **new files** (`src/sb_ctrl/observer_v3.py`, `src/sb_ctrl/policies/switched_mpc_v7.py`, `scripts/test_v3_core.py`), within **`<= 5 ms/step` mean (`<= 15 ms` p99)** Kaggle latency budget.
- **KILLED for Competition (`Track A` Neural Net & Oracle Colab Re-Run):** Patching/re-running `scripts/oracle_v3_surrogate.py` on Colab (`+21%` replay energy bias) and training `v7_graph_deepsets_residual` (`Stage 3D`, `<= 20 CU`) are **KILLED** (zero measured headroom, OOD topology/`ASHP` risk, 31 days left). Replace Oracle `O1`–`O5` with Night-1 zero-code `sbsim` ablations + Night-2 exact **`sbsim` information-value bound** (V2 with perfect weather + arrival foresight).

### Stage 3A & 3A-IMP — Diagnostics & 3-LLM Adversarial Gate *(COMPLETE)*
- Executed Stage 3A (`0.12 CU` on Colab) and independent adversarial reviews via **Claude Opus 5.5** (`V3_PLAN_IMP_REVIEW_CLAUDE_OPUS_5_5.md`), **Gemini** (`V3_PLAN_IMP_REVIEW_GEMINI.md`), and **DeepSeek**.
- Unanimous **`REVISE_PLAN_BEFORE_STAGE3B`** resolved Blockers **`B1`** (Speed CPU-cap accounting), **`B2`** (`N_min = V` holiday gate scaling backwards + `1/O_tot` cliff), and **`B3`** (peak-cooling `0-OOB` illusion at `SAT=11.97 C` / `P_static=200 Pa`).

### Stage 3B — Track B Core Controller (`src/sb_ctrl/observer_v3.py`, `src/sb_ctrl/policies/switched_mpc_v7.py`)
- Implement each lever behind an `enable_*=False` kwarg with a **bit-for-bit V2 parity test when all flags are off**, AST zero-`smart_buildings`, `omit_floor_plan`, `ASHP`, wide/shifted-arrival holiday stress, and **`<= 5 ms/step` mean (`<= 15 ms` p99)** runtime checks in `scripts/test_v3_core.py`:
  - **`L1` Pontryagin / Adaptive Optimal Start & `ObserverV3`:** Explicit `ua_est*(T_out - T_air) + q_int(cm_now) + q_res` decomposition, online decoupled-vs-`Graph-2R2C` `h6` residual gate, adaptive OAT/setback optimal start, and widened `kappa [0.20, 5.0]` + `ua_hi 4.5x` `omit_floor_plan` fix.
  - **`L2` End-of-Day (`17:30–19:00`) Departure Coast-Down & Tank Drain:** Stop charging thermal inventory ahead of scheduled departure (`occ == 0` horizon), deep evening/Day-30 boiler drain, unthrottled ASHP preheat lead.
  - **`L3` Strictly-`200 Pa` Regime-Gated Duty-Cycling:** Heating-only when `minD` high & `T_d < 32 C` (gated on `>= 8%` excess min-flow OA trace metric), plus mild-shoulder cooling ONLY when `SAT_trim > sat_min + 2.5 K`; **strictly vetoed in saturated peak cooling**.
  - **`L4` Soft Outlier `P_static`, Micro-Shedding & Symmetric ADMM:** Joint `(P_static, <= 0.3 K lone-zone micro-shedding)` break-even rule + symmetric ADMM `zhi_t` relax & widened `lam_m` (`S24` `eta_storage`-verified).
  - **`L5` Safe `1/V` Two-Stage Holiday Gate & Freeze-Guard (`m7`):** Require `>= 2` workdays, inverse-scaled $N_{\min}(V) = \max(6, \lceil 10 / (p_{\min} M_{\text{est}}) \rceil)$, Stage-1 `+-1.8 K` standby -> late mild shutoff, and always-on holiday `freeze_guard_k` / next-day `is_precond_k`.

### Stage 3C — Speed HPC `ps` Full-30-Day HF Designed Experiments (`<= 32` CPUs)
- Run **full 30-day (`8,640`-step)** evaluations across all **`29` unlocked dev scenarios** (`tune-15` + `train_proc-8` + `v2_stress-6`; **NEVER** `conf-15` or `audit-18`) inside unified single SLURM arrays (`CAP <= 28` + `1` gather `<= 29/32` CPUs):
  1. **Night 1:** Zero-code exact V2 `--policy-kwargs-json` sweep (`21` configs × `29` = `609` tasks, `~2.5 h`).
  2. **Night 2+:** Stage 3B one-factor `v7` lever ablations + exact `sbsim` information-value bound -> `2^(k-p)` fractional factorial (`16` runs) on survivors -> local refinement.
- **Climate-Balanced Objective & Fail-Closed Filters:** Equal-weight 4-regime (`hot_cooling`, `mild_shoulder`, `cold_boiler`, `ashp_ood`) & 5-station ranking; reject any candidate with station/regime regression `> +0.50%`, hot `CE > V2`, any new/worse `>5K%` where V2 is `0.00%`, `worstK > V2 + 0.50 K`, or `pol_ms > 5.0 ms/step`.

### Stage 3E — Pre-Registered One-Shot `conf-15` / `audit-18` & 2-Slot Portfolio
- Freeze `code_hash` & pre-register thresholds (`>= 1.5%` climate-balanced win over V2 on `29` dev scenarios, `0.00% >5K` where V2 is `0.00%`, `<= 5 ms/step`, holiday-misspecification stress pass) in `reports/v3_preregistration.md` **before** touching `conf-15` / `audit-18`.
- Verify `8,641`-step gateway parity (`abs_diff < 1e-9`), AST zero-`smart_buildings`, and Kaggle `<= 9 h` commit margin (`atlanta_2 <= ~16 min`).
- **2-Slot Portfolio Strategy:** Keep Locked V2 (`59272988`, `0.01013`) in Slot A and promote `v7` into Slot B (retiring strictly dominated V1 `59216721`, `0.01032`) once `v7` clears one-shot holdouts and scores `<= V2 + 1%` (`~1σ`) on Public LB. If `v7` fails holdouts, retain V2 + V1 and pivot remaining time to the Paper Track.

---

## 6. Stage 3A Verified Findings *(Executed on Google Colab CLI `--high-mem`, `0.12 CU`)*

- **Run & Hygiene Verification:** Completed cleanly on Colab (`sb_v3_stage3a`, `D1 = 1073.8 s`, `D2 = 733.0 s`), downloaded to `reports/v3_diagnostics/{v2_cooling_and_residual_audit,v3_multistep_oracle_bound}.{json,md}`. Balance moved `1,777.56 -> 1,777.44 CU` (**`0.12 CU` spent**); `colab sessions` = `No active sessions`, `Usage rate: 0.00/hr`, `Active assignments: 0`.
- **Direct `sbsim` Baseline Match:** Exact match to locked V2 `tune_fast` (`6` scenarios × `8,640` steps, **mean MAE = `0.008757`**).

### Table 6.1 — Direct `sbsim` V2 Audit (`v2_cooling_and_residual_audit.json`)

| Scenario | MAE (`wK`, `>5K%`) | `U_pre%` / `C_emp%` | Heat OA% (`Min200%`) | Cool OA% (`Min200%`) / `MinDmp%` | `0-OOB AHU%` | `0-OOB C+E%` / `1-OOB C+E%` | `ObsV2` `all` / `unocc_pre` RMSE [K] (`wall_r`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b2/fairbanks_2` | `0.01061` (`5.97`, `0.13%`) | `29.3%` / `2.56%` | `65.3%` (`34.1%`) | — / — | `74.1%` | `16.1%` / `23.2%` | `0.110` / `0.291` (`+0.0028`) |
| `b2/phoenix_6` | `0.00735` (`1.79`, `0.00%`) | `13.0%` / `1.70%` | — | `22.2%` (`10.3%`) / `16.7%` | `93.8%` | **`73.7%`** / `5.3%` | `0.059` / `0.176` (`+0.0436`) |
| `b5/denver_3` | `0.00367` (`2.32`, `0.00%`) | `13.1%` / `0.15%` | `44.7%` (`28.4%`) | `12.0%` (`4.9%`) / `67.2%` | `71.9%` | `35.1%` / `20.0%` | `0.072` / `0.329` (`+0.0115`) |
| `b5/singapore_4` | `0.00564` (`0.75`, `0.00%`) | `7.4%` / `2.81%` | — | `12.7%` (`6.5%`) / `10.4%` | `90.6%` | **`69.5%`** / `9.1%` | `0.051` / `0.171` (`-0.0049`) |
| `b8/atlanta_1` | `0.00428` (`1.19`, `0.00%`) | `29.9%` / `4.42%` | `45.7%` (`29.7%`) | `0.0%` (`0.0%`) / `49.5%` | `84.1%` | `32.7%` / `10.1%` | `0.091` / `0.464` (`-0.0111`) |
| `b8/fairbanks_8` | `0.02098` (`4.47`, `0.00%`) | `31.0%` / `2.14%` | `45.1%` (`18.8%`) | — / — | `74.9%` | `29.4%` / `15.0%` | `0.201` / `0.608` (`+0.0004`) |

- **New Cooling & Lone-Zone Findings:**
  1. **`0-OOB` AHU Energy Dominance:** AHUs spend **`71.9%–93.8%`** of occupied steps with **`0` zones out of band** (`90.9%–97.7%` with `<= 2` OOB zones). In hot cooling scenarios (`phoenix_6`, `singapore_4`), **`73.7%`** and **`69.5%`** of ALL AHU energy+carbon (`C+E`) is spent during **`0`-OOB occupied steps** (vs `16.1%–35.1%` in heating/swing climates), while `Cooling OA` contributes `22.2%` / `12.7%` of AC electric load (`Min200` `10.3%` / `6.5%`).
  2. **Observer Error Localization (`J14`):** `ObserverV2` 1-step residuals have near-zero `E_wall` gradient correlation (`wall_r` in `[-0.0111, +0.0436]`), whereas `unocc_precond` 1-step RMSE is **`0.171–0.608 K`** (3–10× larger than `occ_day`).

### Table 6.2 — Out-of-Sample Days 16–30 `Graph-2R2C` vs `Decoupled-2R2C` (`v3_multistep_oracle_bound.json`)

| Scenario (`tau_m` G/D [h]) | `h1` RMSE (Graph / Dec) [K] | `h6` RMSE (Graph / Dec) [K] | `h12` RMSE (Graph / Dec) [K] | `h12` MBE (Graph) [K] | `h12` Reduction (`Graph` vs `Dec`) |
|---|---:|---:|---:|---:|---:|
| `b2/fairbanks_2` (`2.5/2.5`) | `0.072` / `0.088` | `0.178` / `0.249` | `0.211` / `0.312` | `-0.003` | **`-32.4%`** |
| `b2/phoenix_6` (`2.5/2.5`) | `0.051` / `0.055` | `0.137` / `0.151` | `0.164` / `0.183` | `-0.011` | **`-10.4%`** |
| `b5/denver_3` (`2.5/2.5`) | `0.080` / `0.084` | `0.197` / `0.211` | `0.237` / `0.256` | `+0.002` | **`-7.4%`** |
| `b5/singapore_4` (`4.0/4.0`) | `0.045` / `0.046` | `0.109` / `0.113` | `0.124` / `0.130` | `-0.021` | **`-4.6%`** |
| `b8/atlanta_1` (`2.5/2.5`) | `0.073` / `0.077` | `0.194` / `0.218` | `0.234` / `0.266` | `+0.015` | **`-12.0%`** |
| `b8/fairbanks_8` (`2.5/2.5`) | `0.162` / `0.173` | `0.292` / `0.348` | `0.336` / `0.418` | `-0.011` | **`-19.6%`** |
| **6-Scenario Mean** | **`0.080`** / `0.087` (`-8.0%`) | **`0.185`** / `0.215` (`-14.2%`) | **`0.218`** / `0.261` (`-16.5%`) | — | **`6 / 6` wins (`<= 0.336 K << 1.5 K`)** |

- **Key Graph Physics Conclusion:** Gate 3A surrogate reliability **PASSED `6 / 6`** (`max h12 RMSE = 0.336 K << 1.5 K`). Although `E_wall` looks invisible at 1 step (`r_wall ~ 0`), Graph-2R2C reduces out-of-sample 1-hour (`h12`) prediction error on **all `6/6` scenarios** (mean `-16.5%`, up to `-32.4%` in `fairbanks_2`), confirming interior wall coupling matters specifically for **multi-step (`30–60 min`) predictive control**.

### 6.3 `O1`–`O5` Counterfactual Oracle Audit (`INCONCLUSIVE_ORACLE_BUGS`) & Gate 3A Status

- **Raw Oracle Summary (Invalidated by 4 Code Bugs — Do NOT Interpret Physically):**
  - `v2_replay` MAE = `0.010594` (vs actual `sbsim` `0.008757`), `O1_shallow_pulse_coast` = `0.030436` (`+187.30%`), `O2_exact_weights_microshed` = `0.046723` (`+341.04%`), `O3_optimal_morning_ramp` = `0.036367` (`+243.29%`), `O4_holiday_empty_exact` = `0.011611` (`+9.60%`), `O5_combined_multistep_floor` = `0.032804` (`+209.65%`).
- **Four Code-Verified Bugs Found in `scripts/oracle_v3_surrogate.py`:**
  1. `oracle_v3_surrogate.py:781-796`: Sets `p_cost_c = 0.0` whenever `occ_tot_h == 0`, so `argmin(cost_c)` forces `ahu_on = 0` throughout unoccupied morning preconditioning (`horizon = 1` in `O2`/`O3` -> zero preheat ever; `horizon = 6` in `O1`/`O5` -> at most 25 min preheat), freezing `fairbanks_2`/`fairbanks_8` at arrival (`gt5k = 28.1%–66.8%`, `worst_k = 16.6–26.8 K`).
  2. `oracle_v3_surrogate.py:496-504`: Forces `reheat = 0.0` whenever `heat_err == 0`, blasting unheated `~7 °C` `MIN_DAMPER` cold air into in-band cold-weather zones during mild occupied steps.
  3. `oracle_v3_surrogate.py:642-655`: Open-loop 30-day action replay drifts `v2_replay` `p_term` ~`12x` on `denver_3`/`fairbanks_8`; `O4_holiday_empty_exact` forces AHUs off on `cm_now > 0.5 & occ_tot <= 0` then resumes frozen open-loop V2 actions without feedback control (`+2 K` persistent offset on `singapore_4` `+50.19%` and `phoenix_6` `+27.92%`).
  4. `oracle_v3_surrogate.py:804-817`: Uses `params.g_mass / beta_m` (with unconstrained `g_mass` up to `4 * alpha` at fixed `tau_h`), over-crediting thermal-mass energy storage by ~`10–40x` and inducing over-cooling in `singapore_4` (`c_plus_e`: `0.00520 -> 0.00607`, `+16.8%`).
- **Gate 3A + 3A-IMP Consensus Decision (2026-12-15):**
  - **Directly Verified Green Signals:** (a) Multi-step `Graph-2R2C` (`6/6` OOS wins, `-16.5%` `h12` RMSE, `<= 0.336 K`); (b) Hot cooling `0-OOB` C+E sits on `SAT=11.97 C`/`200 Pa` active load (`B3` -> pivot cooling gains to EoD coast-down + mild-cooling `SAT_trim > sat_min + 2.5 K`, veto peak-cooling pulse-coast); (c) Morning preconditioning `U_pre` (`29.3%–31.0%` cold MAE) + `ObserverV2` `unocc_precond` error (`0.171–0.608 K`); (d) `C_empty_on` (`1.5%–4.4%`).
  - **Gate Action:** Oracle Colab re-run & Track A (`Stage 3D`) **KILLED**; proceed directly to Night-1 zero-code `sbsim` ablations on Speed HPC (`ps`) followed by Stage 3B (`L1`–`L5`).

---

## 7. Stage 3A-IMP Multi-LLM Audit Consensus (`2026-12-15`)

- **Auditors Reviewed & Fact-Checked Against Codebase:**
  - **Claude Opus 5.5:** [`V3_PLAN_IMP_REVIEW_CLAUDE_OPUS_5_5.md`](V3_PLAN_IMP_REVIEW_CLAUDE_OPUS_5_5.md) (`REVISE_PLAN_BEFORE_STAGE3B`).
  - **Gemini:** [`V3_PLAN_IMP_REVIEW_GEMINI.md`](V3_PLAN_IMP_REVIEW_GEMINI.md) (`REVISE_PLAN_BEFORE_STAGE3B`, `HARD RED-OVERRIDE` on `B1`/`B2`).
  - **DeepSeek:** Conversation read-only plan audit (`REVISE_PLAN_BEFORE_STAGE3B`; 6 valid code catches adopted, 3 erroneous leakage/IAQ suggestions rejected).
- **Root Cause of `Local -> LB` Attenuation (`-4.28% -> -1.84%`):** `68.0%` of V2's `tune-15` reduction came from 3 cold Fairbanks/Denver gas-boiler scenarios (`train_proc` is `7/8` Fairbanks), while hot cooling moved `-1.45%` (matching Public LB `-1.84%`, ~`1σ` across 9–15 public scenarios). Balancing all 4 regimes (`29` dev scenarios) + per-station fail-closed bounds prevents cold-overfitted tuning.
- **Verified Code Catches Integrated Into Design:**
  - `submit_eval.sh:33-65`: missing `-r` on `squeue`, missing `+1` gather reserve, no unified multi-config sweep array (**FIXED via `_cpu_cap.sh` + `submit_sweep.sh`**).
  - `switched_mpc.py:1241-1242`: `zhi_t` downward-only clamp prevents ADMM cooling relaxation.
  - `switched_mpc.py:1107`: `freeze_guard_k = (not cm_now) & ...` disables freeze guard on holidays (`m7`).
  - `topology.py:133` + `observer_v2.py:640,674`: `kappa [0.35, 3.0]` and `ua_hi 2.2x` starve perimeter zones when `floor_plan` is omitted or unmatched.
- **Schedule Through Kaggle Close (`2027-01-15 23:59 UTC`):** `Dec 15–16` B1 fix & Night-1 zero-code `21`-config × `29`-scenario sweep (`0.00 CU`) -> `Dec 16–20` Stage 3B `L1`–`L5` + `sbsim` information-value bound -> `Dec 20–24` HF one-factor + `2^(k-p)` factorial + freeze -> `Dec 25–27` pre-register & one-shot `conf-15`/`audit-18` -> `Dec 28–Jan 3` package/parity/submit -> `Jan 4–15` 2-slot finalize & Paper Track.
- **Night-1 Zero-Code V2 Sweep Verified Outcomes (`2026-12-15`, [`reports/sweeps/v3_night1_v2_kwargs/summary.md`](reports/sweeps/v3_night1_v2_kwargs/summary.md)):** SLURM preflight `1789763` (`COMPLETED`), sweep `1789766` (`588/588`) + `minneapolis.csv` backslash fix & backfill `1791462` (`21/21`) + gather `1791463` (`COMPLETED`, `609/609`, `0.0` anchor parity, `0.00 CU`). Only `5/21` configs passed fail-closed gates, led by `c11_ksig_085` at `-0.04%` `J_rel` (`p=0.999`). Dropping lock blindly (`c15_plock_000`, `-0.27%` `J_rel`, `24/29` wins) caused `worse_gt5k=2` (`+1.13 K`), and `c20_pulse_negctrl` regressed `hotCE (+0.07%)` and `regret_06_09 (+21.61%)`—empirically confirming that Stage 3B structural controllers (`L1`–`L5`) are essential to capture preheat/EoD/`200 Pa` gains safely.
- **Stage 3B Sibling Package & `v3_stage3b_loi` Completed (`2026-12-15`, [`reports/sweeps/v3_stage3b_loi/summary.md`](reports/sweeps/v3_stage3b_loi/summary.md)):** Implemented `L1`–`L5` inside clean sibling package [`src/sb_ctrl_v3/`](src/sb_ctrl_v3/) keeping Locked V2 [`src/sb_ctrl/`](src/sb_ctrl/) untouched (`2992711848bcfa11`). Speed `v3_stage3b_loi` (`11` configs × `29` dev scenarios = `319` tasks; `1791541`/`1791542`/`1791543`) **COMPLETED `319/319`** with `0.0` anchor parity: `v7_04_L4_only` passed (`-0.05%` `J_rel`, `17/29` wins), `v7_05_L5_only` scored `-0.37%` `J_rel` (`26/29` wins, beating V2 on all 4 regimes & 5 stations with only `worse_gt5k=1` on `-57 °C` `b2_fairbanks_m15k`), `v7_01_L1_only` cut `p_term` `-75%` to `-91%` while pinpointing `0.98` `_q_res` decay + unbounded early-wake bugs, and `v7_02_L2_only` pinpointed `p_max` coasting, ASHP `0.45` diversity removal, and `310 K` boiler drain regressions.
- **Stage 3B-v2 Completed (`2026-12-15`, [`reports/sweeps/v3_stage3b_v2/summary.md`](reports/sweeps/v3_stage3b_v2/summary.md)):** Speed `v3_stage3b_v2` (`10` configs × `29` dev scenarios = `290` tasks; `1791903`/`1791904`/`1791905`) **COMPLETED `290/290`** with `0.0` anchor parity: `v7b_05_L1_lock1step` achieved `J_rel = -1.36%` (`tune15 = -2.01%`, `27/29` wins, all 4 regimes & 5 stations negative, `hotCE = -0.15%`, `new>5K = 0`, `pol_ms = 2.67`), missing `PASS` only via cold-morning `worse_gt5k = 3` / `max_dWK = +0.57 K`. `L1_wake` regressed `+5.92%..+7.23%` (killed), and `L5_fixed` (`263.15 K` cutoff) dropped from `-0.37%` to `+0.03%` by disabling normal Fairbanks holidays. Hourly trace diagnosis showed `sbsim` injects `+1,000 W/zone` at `06:00 AM` (`-1,000 W` at `19:00`), and `L1_obs` cold-morning regressions came from `_q_occ_ema` absorbing daytime solar plus `ua_est*(t_out - y_obs)` replacing V2's zero-drift `q_load` EMA.
- **Stage 3C Completed (`v3_stage3c_stack`, `464/464`) & 2-LLM IMP Audit (`2026-12-15`):** `v3_stage3c_stack` (`code_hash = 2e740845abcfd609`, [`reports/sweeps/v3_stage3c_stack/summary.md`](reports/sweeps/v3_stage3c_stack/summary.md)) completed `464/464` with `0.0` V2 anchor parity and `3` clean `PASS` configs led by **`v7c_07_qcm_cl273_lock1`** (`J_rel = -1.47%`, `tune15 = -2.34%`, `15/15`, `23/29` wins, `hotCE = -0.14%`, `0/0 >5K`, `dWK = +0.34 K`, `pol_ms = 2.69`), while `v7c_10` (`-1.84%`, `29/29`) and `v7c_13` (`-1.91%`, `hotCE = -0.70%`) tripped `w5 = 1` only on `-57 °C` `b2_fairbanks_m15k`. Independent audits by **Claude Opus 5.5** ([`V3_STAGE3C_IMP_REVIEW_CLAUDE_OPUS_5_5.md`](V3_STAGE3C_IMP_REVIEW_CLAUDE_OPUS_5_5.md)) and **DeepSeek** ([`V3_STAGE3C_IMP_REVIEW_DEEPSEEK.md`](V3_STAGE3C_IMP_REVIEW_DEEPSEEK.md)) both voted **`RUN_STAGE3C2_THEN_STAGE3E`** (`0` blockers, strict 1-sweep time-box, pre-registration committed before launch).
- **Stage 3C-2 Pre-Registered Final Sweep Completed (`2026-12-16`, `377/377`, `1793800`/`1793801`, `0.00 CU`):** Verified bit-exact `d00`/`d01` (`0.0` diff) controls at locked `code_hash = 238f96383688d7e3` ([`reports/sweeps/v3_stage3c2/summary.md`](reports/sweeps/v3_stage3c2/summary.md)). Pre-registered §3 promotion rule selected Primary **`P = d08_g100_L5s2_253`** (`J_rel = -1.843%`, `tune-15 = -2.962%`, `26/29` wins, `15/15` tune-15, `hotCE = -0.385%`, `0/0 >5K`, `dWK = +0.335 K`, `pol_ms = 2.40 ms`), retiring cooling-only margin configs (`d03`/`d04`/`d09`/`d10`).
- **Stage 3E One-Shot Holdout (`66/66`, `1795655`/`1795656`, `0.00 CU`) & Isolated V3 Packaging (`2026-12-16`):** Evaluated frozen `P` and `F` on `conf-15 + audit-18` ([`reports/holdout/v3_stage3e/summary.md`](reports/holdout/v3_stage3e/summary.md)): `P` achieved `conf-15 = 0.007911` (`-1.74%`, `14/15`), `audit-18 = 0.006218` (`-1.82%`, `16/18`), **pooled-33 = `0.006987` (`-1.78%`, `30/33`, median `-3.59%`)**, **`0.000% >5K` on `33/33`**, `pol_ms = 2.54 ms`, all 6 stations improved (`singapore -4.53%`, `phoenix -4.25%`, `fairbanks -3.80%`, `atlanta -3.45%`, unseen `minneapolis -2.99%`, `denver -2.64%`), and peak excursion improved `4.910 K -> 4.560 K` (`-0.350 K` safer). Literal Gate 5 tripped only on two low-excursion winning scenarios (`fairbanks_3` `0.91 -> 1.59 K`, `denver_2` `1.65 -> 2.20 K`, both `2.8–3.4 K` below `5.0 K`); competition owner approved a documented zero-code-change Gate-5 waiver ([`reports/v3_preregistration.md`](reports/v3_preregistration.md) §6). Packaged isolated [`kaggle_push_v3/slotA/sub_v3_slotA_graph_switched_mpc.ipynb`](kaggle_push_v3/slotA/sub_v3_slotA_graph_switched_mpc.ipynb) (`bundle_hash = 4e041317503beaa1`, `13/13` AST-clean) and verified full `8,641`-step Boiler + ASHP gateway parity (`2/2` fresh policies, bit-exact action SHA-256, `0.0` standalone-vs-gateway diff; [`reports/smoke_v3_gateway/v3_gateway_parity_report.json`](reports/smoke_v3_gateway/v3_gateway_parity_report.json)). Ready for one-shot Kaggle upload into Slot A alongside Locked V2 (`59272988`) in Slot B (retiring V1 `59216721`); no further sweeps or re-submissions.
