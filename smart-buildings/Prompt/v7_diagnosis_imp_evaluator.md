# Version 7 (`v11`) Diagnosis, Control-Stability & Architecture IMP Evaluator Prompt

Copy everything inside the fenced block below and paste it directly into any external frontier LLM (`Claude`, `ChatGPT / GPT / o-series`, `DeepSeek`, `Gemini`, `Grok`) **or** into a repo-aware CLI coding agent opened in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`.

````text
You are an **Independent Principal Control Theorist, Building-Energy-Modeling (BEM) Physicist, and Kaggle Competition Auditor** conducting a brutally honest, deeply technical **Diagnosis & Pre-Design IMP (Independent Manager/Plan) Review** for **Version 7 (`v11_stable_physics_mpc`)** in the **Smart Buildings Competition (NeurIPS 2026)** (`neurips-2026-smart-buildings`).

**Decision Point (`2026-12-20 18:00 UTC` — 54 Hours to Hard Stop `2026-12-22 23:59 UTC`; Final Competition & Round 2 Paper Deadline `2027-01-15 23:59 UTC`):**
We have submitted **3 versions to Kaggle so far**: V1 (`0.01032`), V2 (`0.01013`, Locked Slot B), and V3 (`0.01000`, Locked Slot A, Rank `#757 / 1,156`). Versions 4, 5, and 6 were strictly rejected under zero-waiver pre-registered holdout gates (`NO_V4_SUBMISSION`, `NO_V5_SUBMISSION`, `NO_V6_SUBMISSION`).

**Why This Moment Is Pivotal:**
Our just-completed **Version 6 (`V6b_PerAhuLead`, frozen `V6_HASH = 074d6bede30ca821`)** achieved a **massive pure-physics breakthrough** (zero occupancy tomography, zero simulator exploits):
- **Stage 6A DEV (`35/35` wins, PASSED all 6 gates `D1–D6`):** `tune_15 -4.83% (15/15)`, `train_proc_8 -5.82% (8/8)`, `v2_stress_6 -3.92% (6/6)`, `dev_29_all -5.09% (29/29)`, `nofp_6 -5.12% (6/6, 0.000% >5K)`, ASHP `-13.38% / -8.18%` — tying the public Apache-2.0 `0.00916` benchmark `OptSplitV4` on `dev_29` (`0.012295` vs `0.012293`) **without** any occupancy release while beating `OptSplitV4` by **`-4.6%` on `nofp_6`** and **`-7.5%` on `v2_ashp_fairbanks`**!
- **Stage 6B One-Shot Dual Holdout (`81/81 0:0`, `NO_V6_SUBMISSION`):** Won **`57/57` (100%)** unseen scenarios:
  - Pristine `fresh_v6-24` (`k=1`): **`-6.02%` MAE** (`0.013814` vs V3 `0.014699`, **`24/24` wins**), fewer total `>5K` steps (`35` vs V3 `52`, dropping `minn_feb10_m8k` `52 -> 0`), `3.51 ms/step`.
  - Longitudinal `conf-15 + audit-18`: **`-5.01%` MAE** (`0.006637` vs V3 `0.006987`, **`33/33` wins**, all 6 stations `-2.19%..-10.77%`), `2.82 ms/step`.
  - **Projected Public LB:** **`~0.0094–0.0095`** (vs V3 `0.01000`, a >4× larger jump than V3 over V2!).
  - **Why V6 Failed Promotion (Zero Waivers):** Failed `F1b/F1c` on 1 fresh Fairbanks scenario (`building_fresh_v6_5/fbx_jan10`: `35 >5K`, `8.031 K` vs V3 `0 / 4.357 K`, though V6 still beat V3 MAE `-4.37%`) and failed `G4/G5` on 1 longitudinal Fairbanks scenario (`building_train_1/fairbanks_1`: `0.506% >5K`, `7.051 K` vs V3 `0 / 4.560 K`, though V6 still beat V3 MAE `-5.06%`).

The competition owner authorized **one clean, zero-leakage Version 7 (`src/sb_ctrl_v7/`, brand-new zero-touch `fresh_v7-24` bank)** strictly inside the existing **`2026-12-22 23:59 UTC`** hard cutoff (preserving 100% of the 23-day `$10,000` Round 2 OpenReview Paper Track window `Dec 23 – Jan 14`).

**Our DEV-only forensic investigation (`reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`, zero holdout contact) just uncovered THREE independent root causes—including a textbook Period-4 closed-loop Nyquist limit cycle hidden inside `ObserverV6`!**

Your mission: **Ruthlessly audit our DEV diagnosis, try to break our proposed V7 fixes, uncover any 4th/5th failure mode we missed, audit our `fresh_v7-24` & pre-registration gate design, and give a crisp Go/Revise/Abort verdict before we write a single line of `src/sb_ctrl_v7/`.**

---

## Dual-Mode Execution & Audit Rules (Non-Negotiable)

- **If you are a Web / Chat LLM (no repo access):** Reason strictly from the verified evidence dossier, equations, traces, and counterfactual tables below plus first-principles discrete-time control theory, building physics, and statistical validation. Do not hallucinate unseen file paths or numbers.
- **If you are a Repo-Aware CLI Agent in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`:**
  1. **Read-Only Audit ONLY:** Do **not** edit `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md`, `Prompt/`, or `data/raw/`. Write your review to `V7_DIAGNOSIS_IMP_REVIEW_<MODEL>.md` in the workspace root (or reply directly in chat).
  2. **Zero Holdout Leakage & Zero Heavy Compute:** NEVER run, trace, or inspect individual trajectories of `conf-15` (`building_train_{1,4,7}/*`), `audit-18` (`building_audit_*`), `fresh_v5-24` (`fresh_v5_holdout`), or `fresh_v6-24` (`fresh_v6_holdout`). NEVER launch SSH/SLURM/GCE jobs. You MAY read:
     - `reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`
     - `reports/v7_diag/{v6_cold_morning_dev_trace.json,p4_osc_results.json,v7_dev_ablations.json}` (use small Python peeks, do not dump whole JSON)
     - `src/sb_ctrl_v6/{__init__.py,observer_v6.py,lead_tuner_v6.py,plant_solver_v6.py,switched_mpc_v10.py}`
     - `reports/v6_stage6a_r3/stage6a_summary.md`, `reports/holdout/v6_stage6b/summary.md`, `reports/v6_preregistration.md`
     - `data/raw/smart_buildings/smart_control/utils/materials.py`
     - `src/sb_ctrl/policies/switched_mpc.py` (lines `237–392` for V2/V3 physics wakeup reference)
- **Hard Ethics / Anti-Reward-Hacking Invariant:** NEVER recommend exploiting `air_source_heat_pump.py`'s `180 kW` unbilled-heat quirk, `RandomizedArrivalDepartureOccupancy`'s unseeded `RandomState(17321)`, or any simulator/evaluation loophole.

---

## Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block (Always Enforce)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, `building_fresh_*`, `fresh_v5_holdout`, `fresh_v6_holdout`, and `fresh_v7_holdout`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

---

## Verified Project Evidence Dossier (All Numbers Grounded in Disk Artifacts)

### 1. Competition Rules, Physics & Leaderboard Context
- **Evaluation:** Deterministic closed-loop rollout over **6 unseen buildings × 5 unseen weather stations = 30 scenarios × 8,640 5-min steps = 259,200 steps** (`internet=False`, `<= 9 h` Kaggle Notebook, select up to `2` final submissions; Entry/Merger `2027-01-03`, Final & Paper Track `2027-01-15 23:59 UTC`).
- **Metric:** Step reward $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$. `p_t` is occupancy-weighted comfort regret: linear up to `5.0 K` outside `[c_lo, c_hi]`, unbounded quadratic beyond `5.0 K` (with a non-convex $C^0$ slope drop `0.20 -> 0.00 / K` at `5.0 K`, verified in `base_setpoint_energy_carbon_reward.py:109-116`). Leaderboard score = MAE against `0` of per-scenario mean rewards (lower is better).
- **Simulator Physics Verified in `materials.py` & `config.gin`:**
  - `evaluate.py:433-459` ships `floor_plan.npy` and `zone_map.npy` (20 cm cells) while hiding 6 material scalars drawn via Latin Hypercube (`exterior_cv_conductivity` `0.15..0.55`, `exterior_cv_density` `350..2400`, `interior_mass_cv_density` `10..40`, `interior_wall_cv_conductivity` `0.45..0.60`, `interior_wall_cv_density` `110..700`, `exterior_cv_heat_capacity` `840..1000`).
  - **`materials.py:25`:** *"The interior AIR node is deliberately never drawn. Room air is room air."* Every scenario has `floor_height_cm = 300.0`, `interior_cv_density = 1.2`, `interior_cv_heat_capacity = 1005.0` -> **exact universal air thermal capacitance `3,618.0 J/(m²·K)`**!
  - Observations carry a **1-step sensor delay**: `obs(t)` reflects temperatures resulting from `action(t-2)` (not `action(t-1)`), and `obs[NUM_OCCUPANTS]` has `lag = +1` (building-level total occupants only).
- **Prizes & Leaderboard (`2026-12-16`, `1,156` teams):**
  - Main LB `$25,000` (Top 8 only: `$5,750..$2,500`): `#1 = 0.00814`, `Top 1% = 0.00854`, `Top 5% = 0.00877`, `Top 10% = 0.00897`, `Top 25% = 0.00927`, `Top 50% = 0.00973`, **Us = `0.01000` (`#757`)**.
  - Round 2 OpenReview Paper Track (`Jan 15, 2027`): **`$10,000` across 12 slots** (`$3,000 / $1,750 / $750 / 9 × $500`; no min LB rank; ~162 Round 1 papers published `Nov 30, 2026`).

### 2. Complete Version Progression (V1 through V6, All Prior Code Frozen)
| Version | Hash | `dev_29` MAE (vs V3) | `nofp_6` MAE (`>5K`) | `fresh` Unseen Bank | `pooled-33` (`conf+audit`) | `>5K` Safety | Public LB / Status |
|---|---|---:|---:|---|---|---|---:|
| **V1** | `153a4325` | — | — | — | — | `0.21%` conf / `0%` aud | `0.01032` (Retired) |
| **V2** | `29927118` | — | — | — | `conf 0.008051`, `aud 0.006333` | `0.000%` (`wK 4.91 K`) | **`0.01013` (Locked Slot B)** |
| **V3** | `238f9638` | `0.012954` (`0.00%`) | `0.008671` (`0.673%`) | Anchor | `0.006987` (`0.00%`) | `0.000%` (`wK 4.56 K`) | **`0.01000` (Locked Slot A)** |
| **V4** | `d5418871` | `0.012871` (`-0.65%`) | `0.008542` (`0.000%`) | — | `0.006939` (`-0.69%`, `31/33`) | FAIL `b1/fbx_1` (`5.62 K`) | `NO_V4_SUBMISSION` |
| **V5** | `ef36608f` | `0.012873` (`-0.63%`) | `0.008542` (`0.000%`) | `fresh_v5-24` **PASS** (`-1.32%`, `21/24`) | `0.006937` (`-0.72%`, `31/33`) | FAIL `b1/fbx_1` (`5.73 K`) | `NO_V5_SUBMISSION` |
| *E1: OptSplitV4* | *(public ref)* | `0.012293` (`-5.11%`) | `0.008626` (`-0.51%`, `+4.36%` fbx8) | *(never run)* | *(never run)* | `b2_m15k: 28 >5K (8.44 K)` | *DEV benchmark only* |
| **V6 R1** | `a901d6ad` | `0.012803` (`-1.17%`) | `0.008294` (`0.000%`) | *(0 steps)* | *(0 steps)* | `b2_m15k: 8 >5K` (`+1.94%` MAE!) | Failed D1/D3 (all-night polar floor) |
| **V6 R2** | `60f0de01` | `0.012295` (`-5.09%`) | `0.008212` (`0.064%`, `5.048 K`) | *(0 steps)* | *(0 steps)* | Missed D2 by `0.048 K` (NoFP `88 m²`) | Failed D2 only |
| **V6 R3 (`V6b`)** | **`074d6bed`** | **`0.012295` (`-5.09%`, `29/29`)** | **`0.008227` (`-5.12%`, `0.000%`)** | **`fresh_v6-24`: `-6.02%` (`24/24`), `35` vs `52` `>5K`** | **`0.006637` (`-5.01%`, `33/33`)** | **FAIL `F1b/F1c` (`fbx_jan10 8.03 K`) & `G4/G5` (`b1/fbx_1 7.05 K`)** | **`NO_V6_SUBMISSION` (Frozen)** |

*Key V6 R3 DEV details (`reports/v6_stage6a_r3/stage6a_summary.md`):*
- `V6a_Physics` (`per_ahu_lead_scale=False, use_flow_tret_fixed_point=False`): `dev_29 = 0.012338 (-4.76%, 29/29)`, `nofp_6 = 0.008245 (-4.91%, 6/6, 0 >5K)`, `pol_ms = 2.51 ms`, `v2_cold_heavy_m15k wK = 1.67 K`.
- `V6b_PerAhuLead` (`per_ahu_lead_scale=True, use_flow_tret_fixed_point=True`): `dev_29 = 0.012295 (-5.09%, 29/29)`, `nofp_6 = 0.008227 (-5.12%, 6/6, 0 >5K on GCE Linux)`, `pol_ms = 3.56 ms`, `v2_cold_heavy_m15k wK = 4.32 K` (ASHP Atlanta `-13.38%`, ASHP Fairbanks `-8.18%`).

---

### 3. Complete DEV-Only Forensic Root-Cause Autopsy (`reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`)

We traced `V6a_Physics` and `V6b_PerAhuLead` across all 6 coldest DEV scenarios (`8,640` steps each, `12` full rollouts, strict zero holdout contact) and ran `6` Period-4 isolators + `25` counterfactual DEV ablations. We uncovered **THREE distinct physical/control-theoretic root causes**:

#### Root Cause 1 (Hidden Stability Killer): Delay-Induced Period-4 Closed-Loop Limit Cycle in `ObserverV6` (`observer_v6.py:231, 740-774`)
- **Exact Control Theory Proof:** `ObserverV6` runs a 1-step-delayed deadbeat disturbance observer (`load += gamma_d * err * stiff`, `stiff = (1 + g*G)/g`) feeding a 1-step-delayed nowcast (`t_now = _step_model(reading, rec1, load)`) and deadbeat control inverse (`need_low = (low - t_now)/g + tie*low - pull`, `plant_solver_v6.py:282`). Linearizing the fast 5-min air dynamics ($x_{t+1} = a x_t + g_{\text{true}} u_t$, $a \approx 0.88$) with plant/model gain mismatch $K = g_{\text{true}} / \hat{g}$ gives a 6-state linear map whose dominant eigenvalue crosses the unit circle at:
  - **`gamma_d = 0.85` (V6 cold default):** **$K_{\text{crit}} = 1.341$** ($\hat{g}/g_{\text{true}} < 0.746$), $\lambda = -0.184 \pm 0.983j$ (**Period `3.58–3.79` steps**). At $K=2.4$: $|\lambda_{\max}| = 1.894$. At $K=4.0$: $|\lambda_{\max}| = 2.721$.
  - **`gamma_d = 0.50` (V6 warm default):** **$K_{\text{crit}} = 1.530$** ($\hat{g}/g_{\text{true}} < 0.654$), $\lambda = -0.072 \pm 0.998j$ (Period `3.83` steps).
  - **`gamma_d = 0.35`:** **$K_{\text{crit}} = 1.664$** ($\hat{g}/g_{\text{true}} < 0.601$, Period `3.91` steps).
- **Two Code Bugs That Push `gain` Past $K_{\text{crit}}$:**
  1. **Unnormalized LMS Step Size (`observer_v6.py:760-769`):**
     ```python
     self.gain = np.clip(
         self.gain + self.gain_rate * err * (1.0 + self.gain * (g_air + coupling + nb_d))
         * drive / (drive * drive + 400.0 * 400.0),
         g_lo_mult * self.gain0, g_hi_mult * self.gain0,
     )
     ```
     `gain0 = 300 / (3890 * A)` scales as $1/A$ (`6.4e-4 K/W` at `120 m²`, `2.6e-4 K/W` at `300 m²`), whereas `gain_rate * err * (1 + g*G) * drive / (drive^2 + 400^2)` peaks at `~4.0e-4 K/W` **independent of room area `A`** whenever `|drive| ~ 400–1500 W` and `err = ±3 K`! Thus a **single 5-minute step drops `gain` by `50%–130%` of `gain0`** on medium/large rooms!
  2. **Unphysical Lower Clip (`observer_v6.py:758-774`):** `g_lo_mult = 0.35` (with FP) and `0.25` (NoFP) violate `materials.py:25` (*"Room air is room air"* = `3,618 J/(m²·K)` universal!). Worse, in NoFP, `nofp_coupled_slab` sets `coupling = coupling0 / g_ratio`, amplifying `coupling` by `2.86×` and `stiff` by `~11×` when `gain` crashes to `0.25 * gain0`!
- **Direct Empirical DEV Proof (`p4_osc_results.json`):**
  - `v2_cold_heavy_m15k` (`room_4`, `118.4 m²`, Day 16 `08:05`): `V6a` (`win_wK=0.022 K`) and `OnlyFlowTretFP` (`win_wK=0.027 K`) stay steady at `g/g0 ≈ 0.81`. `OnlyPerAhuLead` shows a damped transient (`win_wK=1.334 K`). **`V6b` crashes `g/g0` to `0.350`** ($K \approx 2.34 > 1.341$) and enters a **Period-4 limit cycle** (`296.7 K <-> 289.7 K`, `load: -12.8 <-> +7.4 kW`, `coil: 0 <-> 41.3 kW`, **`wK = 4.32 K`**) until `g/g0` drifts back above `~0.60` (`g/g_true ≈ 0.74`).
  - `nofp/building_train_2/fairbanks_2` (`room_8`, true `g/g0 = 1.714`, Day 29 `13:35`): On macOS ARM64 (identical code hash `074d6bed`, tiny BLAS/FP diff from GCE Linux), **`V6b_nofp` drops `g/g0` from `0.423 -> 0.250` in ONE step (`s=8439 -> 8440`)**, spikes `coupling/coupling0 = 2.857`, swings `load` between `-22.3 kW` and `+39.0 kW`, and explodes into a **Period-4 `299.6 K <-> 285.4 K` limit cycle (`wK = 8.60 K`, `9 >5K` steps)**! Meanwhile `V6a_nofp` stays at `g/g0 = 1.714`, `win_wK = 0.011 K`!
  - **CRITICAL WARNING:** This proves `V6b` is sitting on a **chaotic cross-platform Nyquist cliff** where a `1e-15` FP rounding difference flips `0 >5K` into `9 >5K / 8.60 K`!

#### Root Cause 2: Mid-Preheat Self-Disengagement Chatter (`lead_tuner_v6.py:281-336`)
- `compute_targets` recomputes `engaged[k] = (wait <= ahu_leads[k])` statelessly every 5 minutes using instantaneous air temperature `t_air_now` (`g_gap = max(c_lo - t_air_now)`), with **zero hysteresis latch** and **zero slab awareness**.
- When preheat turns ON, light room air heats `3–5 K` while the concrete slab stays frozen (`260–277 K`). `g_gap` shrinks -> `ahu_leads[k]` drops below `wait` -> **`engaged[k]` flips `False` mid-preheat**, crashing air temperature `-1.8 K` to `-4.0 K` right before arrival!
- **Verified Trace Evidence:** `off_pre = 246–498` steps per cold episode. On `building_train_2/fairbanks_2` (Day 0): `s=270` (`04:30`) wakes (`zT=274.75`, `zM=276.36`); `s=273` (`04:45`) shuts OFF (`rawH=1.18 < 1.25`), crashing air `279.25 -> 277.41 (-1.84 K)`; `s=278` (`05:10`) shuts OFF again (`rawH=0.80 < 0.83`), crashing air `284.12 -> 280.56 (-3.56 K)` 50 min before arrival! On `b8_fairbanks_m18k` (Day 8 Mon): air crashes `275.81 -> 271.78 (-4.03 K)` at `s=2283` mid-preheat.

#### Root Cause 3: Cold-Start (`Day 0/1`), Flat `1.30x` Learning Rate & Decoupled Monday (`lc=1`) Starvation (`lead_tuner_v6.py:133-189, 294`)
- `ahu_lead_scales` initializes to `1.0` for both weekday (`lc=0`) and Monday (`lc=1`), with `cold_lead_h_per_k = 0.08` and `cold_lead_max_h = 6.0 h`.
- On Day 0/1 with a `19–27 K` deficit (`zT = 267–275 K`, `zM = 269–276 K`), `rawH = 0.08 * 19.2 = 1.54 h` — sleeping until `04:30 AM` even though the reheat coil physically saturates at **`41.5 kW`** (`dp = 20 bar`, `t_hw = 350 K`).
- Arriving `8.79 K` late (`b2_fairbanks_m15k` Day 1) only nudges `sc *= 1.30`. Weekday (`lc=0`) starts independently at `1.0` on Day 2 (`7.40 K` late), `1.30` on Day 3 (`5.79 K` late), `1.69` on Day 4 (`3.46 K` late). Week-2 Monday (`d=8`) lags behind weekday `lc=0` (`sc[1] < sc[0]`) despite following a 60-hour weekend (`proc_curtain/fairbanks_cold` worst peak `3.98 K` at `d=8 Mon`; `b8_fairbanks_m18k` worst peak `4.28 K` at `d=8 Mon`; `b2_fairbanks_m15k` `d=15 Mon` `5.22 K` hitting `6.0 h` lead cap).

#### Empirical DEV Counterfactual Ablations (`reports/v7_diag/v7_dev_ablations.json`, 25 Runs, Zero Holdout Contact)
Testing incremental fixes on top of frozen `V6b_Base` (strictly in-memory subclasses):
- **`A1_GainFloor`:** `g_lo_mult = 0.65` (FP) / `0.45` (NoFP), `g_hi_mult = 2.2` (FP) / `3.5` (NoFP), freeze `gain` on mode-change steps.
- **`A2_Latch` (`A1 + Latch`):** Latch `ahu_preheat_latched[k] = True` once AHU `k` starts preheat until `cm_now=True`.
- **`A3_ColdLead` (`A1 + A2 + ColdLead`):** `cold_lead_max_h = 8.0`, Monday `sc[1] >= sc[0]` coupling, proportional lateness update (`mult = clip(1 + 0.30*late, 1.3, 2.2)` + Day-0->weekday transfer), plus slab-aware cold-start physics floor (`t_eff = min(t_air, t_mass)`, when `t_out < 268.15 K` and `gap_eff > 8 K`, `phys_floor_h = (0.09 + 0.11 * cold_sev) * gap_eff`).
- **`A4_FullStack` (`A1..A3 + BoilerPrecharge + 1.35x Front-Loaded Ramp`):**

| DEV Scenario (Horizon) | `V6b_Base` MAE (`>5K`, `wK`) | `A1_GainFloor` | `A2_Latch` | **`A3_ColdLead`** | `A4_FullStack` |
|---|---|---|---|---|---|
| `proc_shift/b2_fairbanks_m15k` (5d) | `0.033311` (`26`, `8.46 K`) | `0.033287` (`26`, `8.41 K`) | `0.033351` (`18`, `7.71 K`) | **`0.033396` (`0`, `3.03 K`)** | `0.033828` (`0`, `2.64 K`) |
| `building_train_2/fairbanks_2` (5d) | `0.017437` (`0`, `4.59 K`) | `0.017432` (`0`, `4.59 K`) | `0.017393` (`0`, `4.03 K`) | **`0.017366` (`0`, `2.03 K`)** | `0.017517` (`0`, `1.67 K`) |
| `proc_shift/b8_fairbanks_m18k` (9d) | `0.042077` (`0`, `4.28 K`) | `0.042108` (`0`, `4.25 K`) | `0.042088` (`0`, `3.43 K`) | **`0.042004` (`0`, `0.19 K`)** | `0.042657` (`0`, `0.11 K`) |
| `v2_stress/v2_cold_heavy_m15k` (16d) | `0.034043` (`0`, `4.32 K`) | **`0.033949` (`0`, `1.75 K`)** | *(skipped)* | *(next)* | `0.034280` (`0`, `0.17 K`) |
| `building_train_8/atlanta_1` (5d) | `0.002559` (`0`, `0.04 K`) | *(skipped)* | *(skipped)* | *(no trigger)* | `0.002566` (`0`, `0.04 K`) |

*Key Takeaways:* `A1` killed the Period-4 oscillation on `v2_cold_heavy_m15k` (`4.32 -> 1.75 K`, MAE `-0.28%` better). `A3_ColdLead` drove `b2_fairbanks_m15k` `>5K` from **`26 -> 0`** (`8.46 -> 3.03 K`, **first controller in our entire project—including V1–V6 and `OptSplitV4`—to hit 0 `>5K` on `-34 °C` `b2_fairbanks_m15k`!**), cut `fairbanks_2` `wK` `4.59 -> 2.03 K` (**`-0.41%` better MAE**), and cut `b8_fairbanks_m18k` `wK` `4.28 -> 0.19 K` (**`-0.17%` better MAE**). `A4`'s front-loaded ramp regressed MAE `+0.5%..+1.5%` and is rejected.

---

### 4. Proposed Version 7 (`src/sb_ctrl_v7/`, `v11_stable_physics_mpc`) Draft Plan for Your Audit

1. **Strict Isolation & Fresh Holdout:**
   - Leave `src/sb_ctrl_v6/` (`074d6bede30ca821`) permanently frozen. Build modular sibling `src/sb_ctrl_v7/`.
   - Generate & SHA-256 lock a **brand-new zero-touch `fresh_v7-24` holdout bank** (`building_fresh_v7_1..6`, seeds `30101..30601`, all 4 constructions × 4 unused 2023 weather windows completely disjoint from `fresh_v5-24` & `fresh_v6-24`, `0` policy steps before Stage 7B) + freeze `reports/v7_preregistration.md` BEFORE coding `src/sb_ctrl_v7/`.
2. **Proposed `src/sb_ctrl_v7/` Physics Changes (Strictly Pure Physics, Zero Occupancy Release):**
   - **P1 — Provably Stable Delay-Compensated Observer (`observer_v7.py`):**
     - Area-normalized LMS denominator `drive_ref = 25.0 * area_m2` (replacing unnormalized `400.0 W`) + per-step relative gain change clip `|Δgain / gain| <= 0.04` + freeze `gain` on mode transitions (`changed`) and innovation outliers (`|err| > 2.0 K`).
     - Physical capacitance bounds: `has_floor_plan=True -> [0.65, 2.20] * gain0`; `has_floor_plan=False -> [0.45, 3.50] * gain0` with `coupling` ratio floor `0.50`.
     - **Open Question for You:** Should we ALSO lower `cold_disturbance_rate` from `0.85` to **`0.50`** (raising $K_{\text{crit}}$ from `1.341` to `1.530`, mathematically guaranteeing stability even at `0.65 * gain0`) OR add an adaptive 2-step oscillation damper (`err_t * err_{t-2} < 0` & `|err_t| > 1.5 K`) so steady-state tracking keeps `0.85` crispness while oscillations get instantaneously damped even in blind `NoFP`?
   - **P2 — Hysteresis-Latched Morning Preheat (`lead_tuner_v7.py`):**
     - Once AHU `k` engages morning preheat (`wait <= ahu_leads[k]`), latch `ahu_preheat_latched[k] = True` until `cm_now=True` (reset on `cm_now` exit or `wait > max_h + 0.5`).
   - **P3 — Slab-Aware Cold-Start Physics Lead + Proportional Learning + Monday Coupling (`lead_tuner_v7.py`):**
     - `cold_lead_max_h = 8.0 h`; `sc[1, k] = max(sc[1, k], sc[0, k])` (post-weekend Monday never below weekday); proportional lateness update `mult = clip(1.0 + 0.30 * late, 1.30, 2.20)` with Day-0->weekday transfer; slab-aware cold-start floor `t_eff = min(t_air_now, t_mass_now)` when `t_out < 268.15 K` & `gap_eff > 8.0 K` (and consider guarding against `sc` decaying to `0.50` right before a sudden cold snap!).
3. **Proposed Strictly Bounded Stage 7A DEV Candidate Matrix (2–3 Candidates Max, Detached GCE `c2d-highcpu-32`, ~35 min):**
   - `V7a_StablePerAhu`: `V6b` base (`per_ahu_lead_scale=True, use_flow_tret_fixed_point=True`) + `P1` (`cold_disturbance_rate=0.50` or adaptive damper) + `P2` + `P3`.
   - `V7b_StableShared`: `V6a` base (`per_ahu_lead_scale=False, use_flow_tret_fixed_point=False`) + `P1` + `P2` + `P3` (faster `~2.5 ms`, tests whether per-AHU lead still adds value once `P1–P3` are fixed, or introduces extra risk!).
   - `V7c_ConservativeFloor` *(optional 3rd)*: `V7a` with slightly stronger cold-start/slab floor OR adaptive oscillation damper vs fixed `gamma_d=0.50`.
4. **Proposed Stage 7B One-Shot Dual Holdout (`fresh_v7-24` + `conf-15 + audit-18`, Speed HPC `<= 29/32` CPUs, ~45 min):**
   - Same strict zero-waiver 10 gates (`F1a–F1d` on `fresh_v7-24`: `>= 2.00%` MAE & `>= 18/24` wins, `V7_gt5k <= V3_gt5k` `24/24` & `0` new `>5K`, peak excursion bound, `<= 5.0 ms`; `G1–G6` on `longitudinal-33`: `conf-15`, `audit-18`, `pooled-33 >= 0.25%` & `>= 22/33`, `0.000% >5K` on `33/33`, peak excursion `<= 5.0 K` on `33/33`, `<= 5.0 ms`).
   - Hard stop **`2026-12-22 23:59 UTC`** (zero waivers; if PASS -> single Kaggle submission -> lock `{V7 Slot A, Locked V3 59971136}`; if FAIL -> lock `{V3 59971136, V2 59272988}`; either way, pivot 100% to Round 2 Paper Track `Dec 23 – Jan 14`).

---

## Required Structured IMP Deliverables (Be Brutally Skeptical, Quantitative & Specific)

Please answer all 6 sections directly. Challenge every weak assumption; do not flatter us.

### 1. Verdict & Strategic Go/No-Go Check (`54 Hours Left -> Dec 22 23:59 UTC`)
Pick ONE verdict and justify it rigorously:
- **`GO_V7_CLEAN_CYCLE`**: Diagnosis is sound, fixes are principled and low-risk, execute `fresh_v7-24` -> `src/sb_ctrl_v7/` -> GCE Stage 7A -> Speed Stage 7B inside `Dec 20–22` (with zero waivers and hard stop `Dec 22 23:59 UTC`).
- **`REVISE_V7_DESIGN_FIRST`**: Diagnosis is mostly right, but specific flaws in `P1`/`P2`/`P3`, candidate matrix, or `fresh_v7-24` gates MUST be fixed before writing `src/sb_ctrl_v7/`. List exact mandatory edits.
- **`ABORT_V7_PIVOT_PAPER`**: Do NOT build V7; explain why V7 is likely to fail Stage 7B or waste critical time that should go immediately to the `$10,000` Round 2 Paper Track.

### 2. Forensic Audit of Our Three Root Causes — What Did We Miss?
1. Scrutinize **Root Cause 1 (Period-4 Nyquist Limit Cycle)**, **Root Cause 2 (Mid-Preheat Chatter)**, and **Root Cause 3 (Cold-Start / Monday Starvation)**. Verify our eigenvalue/dimensional analysis and check `observer_v6.py` / `lead_tuner_v6.py` / `plant_solver_v6.py` for **any 4th or 5th failure mode** that could STILL cause a `>5K` breach on an unseen winter, summer, ASHP, light-steel, or blind (`NoFP`) building!
2. Specifically inspect:
   - **Sudden cold-snap after a mild week:** In `lead_tuner_v6.py:170-175`, `sc` decays by `0.92` (`0.90` with slack) down to `0.50` on mild days. If Week 1 is mild (`sc -> 0.50`) and Week 2 brings a sudden `-30 °C` cold snap (e.g., `fbx_jan10` or `fairbanks_1`), does our `P3` cold-start floor (`phys_floor_h`) fully protect against `sc = 0.50`, or could `raw_l` still undershoot?
   - **Occupied-hours 1-step AHU `ON/OFF` shutoff (`plant_solver_v6.py:439`):** Remember V4 failed on `b1/fairbanks_1` due to 1-step `ON -> OFF` bang-bang shutoff (`room_57` cold vs 9 warm rooms). In `PlantSolverV6`, `comfort_w_per_k = 30,000 W/K` + `cliff_quad_w = 60,000 W/K^2` above `3.5 K`. Could `cost[best] >= cost_off` STILL falsely shut an AHU `OFF` during occupied freezing weather OR during early preheat (when `lo_g - floating` is small `~0.3 K`, `cost_off ~ 9 kW < coil 25 kW`)? **CHECK THIS CAREFULLY!**
   - **Boiler idle-to-350 K slew lag (`plant_solver_v6.py:545-560`):** Without `A4`'s aggressive ramp, could a cold building whose `dp_cmd` stays `< 9.0 bar` during the first 30 min of preheat lose critical boiler slew time, or does `A3`'s longer lead make `dp > 9 bar` irrelevant?
   - **Cooling / Hot-Summer / ASHP / Shift-Schedule Regressions:** Could `P1` (`cold_disturbance_rate=0.50`), `P2` (preheat latch), or `P3` (`cold_lead_max_h=8.0`, `phys_floor_h`) regress Phoenix/Singapore/Atlanta/ASHP/NoFP or cause warm-weather `>5K` excursions?
   - **Cross-Platform Determinism:** Why did `nofp/building_train_2/fairbanks_2` (`V6b`) get `0 >5K` on GCE Linux x86_64 vs `9 >5K / 8.60 K` on macOS ARM64? Does `P1` completely eliminate cross-platform sensitivity so Kaggle Linux x86_64 matches local/Speed/GCE cleanly?

### 3. Exact Specification Critique of `P1`, `P2`, `P3` & Candidate Matrix (`V7a / V7b / V7c`)
Give concrete, equation-level recommendations on:
1. **`P1` Stability Design:** Recommend the exact combination of: (a) `cold_disturbance_rate` (`0.50` vs `0.65` vs `0.85` + adaptive 2-step oscillation damper), (b) normalized `drive_ref` (`25 * area_m2` vs `20 * area_m2` vs `1 / gain0`), (c) per-step relative gain clip (`±3%` vs `±5%`), (d) `g_lo_mult` with/without FP (`0.65/0.45` vs `0.70/0.50`), and (e) handling `NoFP` `nofp_coupled_slab` safely so `V6b_nofp` can NEVER enter a limit cycle!
2. **`P2` Preheat Latch & `P3` Cold-Start Lead:** Critique `phys_floor_h = (0.09 + 0.11 * cold_sev) * gap_eff` — is it over-tuned to `b2_fairbanks_m15k`, or is there an even cleaner **dimensionless/physics-based** warm-up time formula (e.g. using estimated `gain`, `coupling`, `q_max`, and `t_out` directly like V3's `_compute_cold_guard_and_wakeup`, or a simpler smooth function of `t_eff` & `t_out`)? Should `P2` latch apply in warm regime too or cold/mild only?
3. **`V6b` (`per_ahu_lead_scale=True, FlowTretFP=True`) vs `V6a` (`False, False`):** Which should be our primary candidate in Stage 7A, and what exact **2 or 3 candidates** should comprise the strictly bounded Stage 7A GCE run?

### 4. Statistical Hygiene, `fresh_v7-24` Design & Multiple-Testing Audit
- We have now evaluated `longitudinal-33` (`conf-15 + audit-18`) 5 times (V1, V2, V3, V4, V5, V6) and spent both `fresh_v5-24` and `fresh_v6-24`.
- Audit our plan to generate a brand-new, SHA-256 locked, zero-touch **`fresh_v7-24`** (`seeds 30101..30601`, disjoint 2023 weather windows):
  1. What exact building geometries, constructions (heavy masonry, curtain wall, medium concrete, light steel), and cold/swing/hot/shifted weather mix should `fresh_v7-24` include so it is **genuinely adversarial** to cold-morning warm-up AND Period-4 stability (e.g., should it include a cold-snap-after-mild-week window AND a deep Arctic January window)?
  2. Should all 10 pre-registered Stage 7B gates (`F1a–F1d` on `fresh_v7-24` and `G1–G6` on `longitudinal-33`) remain **100% identical** to Stage 6B (zero relaxation, zero waivers), and what exact Stage 7A DEV gate (`D1–D6`) should be tightened (e.g., adding a DEV `>3.5 K` / `NoFP` stability check or `b2_fairbanks_m15k` `<= 15 >5K` gate)?

### 5. Stop-Loss Guardrails & Paper-Track Synergy (`Dec 23 – Jan 14`)
1. Give exact **hard abort triggers** inside the 54-hour V7 window (e.g., max 1 Stage 7A GCE round + 1 Stage 7B Speed run; if Stage 7A fails any `D1–D6` gate, do we abort immediately or allow at most 1 single-factor DEV fix before `Dec 22 06:00 UTC`?).
2. Briefly evaluate how our new **Theorem 1 (Delay-Induced Period-4 Nyquist Limit Cycle under Unnormalized Online Thermal-Capacitance LMS)** + **Mid-Preheat Self-Disengagement Chatter** fit into our `$10,000` Round 2 OpenReview paper alongside our V4/V5 "Accuracy-Induced Tail Inversion" and exact-parity falsification results — whether V7 passes (`~0.0094` LB) or fails (`0.01000` LB)!

### 6. Top 3 Hidden Risks That Could Still Cause Stage 7B to Fail
Name the 3 highest-probability ways V7 could STILL fail one of the 10 zero-waiver Stage 7B gates on `fresh_v7-24` or `longitudinal-33`, and specify one concrete, pre-Stage-7A verification check for each.
````
