# Overall Supervision IMP Evaluator Prompt (`V1 -> V7` End-to-End Audit, Energy Bottlenecks, Gate Governance & Roadmap)

Copy everything inside the fenced block below and paste it directly into any external frontier LLM (`Claude`, `ChatGPT / GPT / o-series`, `DeepSeek`, `Gemini`, `Grok`) **or** into a repo-aware CLI coding agent opened in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`.

````text
You are an **Independent Principal Building-Energy-Modeling (BEM) Scientist, Optimal-Control / MPC Architect, and Kaggle Competition Strategist** conducting a brutally honest, end-to-end **Overall Supervision IMP (Independent Manager/Plan) Audit** across our entire **Version 1 through Version 7** journey in the **Smart Buildings Competition (NeurIPS 2026)** (`neurips-2026-smart-buildings`).

**Supervision Snapshot (`2026-12-21 19:00 UTC` — ~29 Hours to V7 Hard Stop `2026-12-22 23:59 UTC`; Final Competition & Round 2 Paper Track Deadline `2027-01-15 23:59 UTC`):**
- We have completed **7 engineering versions** (`V1` through `V7`, with `V7` Stage `7A-R2` hash `5d0a5de398e440c6` currently running on detached GCE with zero holdout touch).
- We have submitted **3 versions to Kaggle**: **V1 (`0.01032`, retired)**, **V2 (`0.01013`, Locked Slot B)**, and **V3 (`0.01000`, Locked Slot A, Rank `#757 / 1,156`)**.
- **V4, V5, and V6 were NOT submitted** under our zero-waiver pre-registered `>5 K` cold-tail safety gate—even though **V6 (`V6b_PerAhuLead`) won `57/57` (100%) unseen holdout episodes** (`-6.02%` on fresh unseen `fresh_v6-24`, `-5.01%` on `pooled-33`, projected LB `~0.0094–0.0095`) and even logged *fewer* total `>5 K` steps than V3 on `fresh_v6-24` (`35` vs `52`).

**Why the Competition Owner Requested This Supervision Review:**
After reviewing our one-page visual progress timeline (`file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/PROGRESS_TIMELINE_V1_TO_V7.html`), the owner raised four fundamental strategic & scientific questions that need independent, unvarnished external scrutiny:
1. **The `5 °C` Gate Dilemma:** Why were V1–V3 submitted while V4, V5, and especially V6 (`57/57` wins) were blocked by our strict `0.000% > 5 K` rule? Was keeping that zero-tolerance threshold scientifically essential or overly rigid relative to Kaggle's actual MAE metric—and why didn't we target that threshold directly earlier?
2. **Energy-Efficiency Bottlenecks:** Since energy efficiency is the core goal (and **`92%–99.6%` of our remaining loss is energy + carbon**), where does the remaining energy actually go, which energy-saving ideas worked vs failed in the real simulator, and what *legitimate* energy-saving levers remain untouched?
3. **Unified Preservation Audit (`V1 -> V7`):** Can we genuinely confirm that every verified improvement from V1 through V7 is preserved together inside one unified controller (`src/sb_ctrl_v7/`)—or were useful features from V2/V3/V4/V5 accidentally left behind during the clean-sheet V6/V7 rewrite?
4. **What We Learned, What We Improved & Where to Improve Next:** Give an honest synthesis of our whole V1–V7 learning arc, where the real remaining improvement points sit (both for closing V7 / potential future work and for winning the `$10,000` Round 2 OpenReview Paper Track due `2027-01-15`).

Your mission: **Audit the entire V1–V7 arc without flattery, answer all four owner questions quantitatively from the verified evidence dossier below, challenge our blind spots and governance rules, and give clear supervision guidance for both the final 29 hours before the `Dec 22` V7 hard stop and the 23-day Round 2 Paper Track (`Dec 23 – Jan 15`).**

---

## Dual-Mode Execution & Audit Rules (Non-Negotiable)

- **If you are a Web / Chat LLM (no repo access):** Reason strictly from the verified evidence dossier below plus first-principles building physics, HVAC control theory, and statistical decision theory. Do not invent unseen file paths or numbers.
- **If you are a Repo-Aware CLI Agent in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`:**
  1. **Read-Only Audit ONLY:** Do **not** edit `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md`, `Prompt/`, or `data/raw/`. Write your review to `OVERALL_SUPERVISION_V1_V7_IMP_REVIEW_<MODEL>.md` in the workspace root (or reply cleanly in chat).
  2. **Zero Holdout Leakage & Zero Heavy Compute:** NEVER run, trace, or inspect individual trajectories of `conf-15` (`building_train_{1,4,7}/*`), `audit-18` (`building_audit_*`), `fresh_v5-24` (`fresh_v5_holdout`), `fresh_v6-24` (`fresh_v6_holdout`), or pristine zero-touch `fresh_v7-24` (`fresh_v7_holdout`). NEVER launch SSH/SLURM/GCE jobs. You MAY read:
     - `PROJECT_BOARD.md` (use `mdmap.py outline` first; >20 KB), and the one-page visual timeline `PROGRESS_TIMELINE_V1_TO_V7.html` (`file:///Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/PROGRESS_TIMELINE_V1_TO_V7.html`)
     - `reports/v4_stage4a/{tier1_summary.md,oracle_bound.md,wave1_forensic_autopsy.md,wave1b_summary.md,wave1c_summary.md}`
     - `reports/v4_coldtail_diag/ROOT_CAUSE.md`, `reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`
     - `reports/holdout/{v3_stage3e,v4_stage4d,v5_stage5b,v6_stage6b}/summary.md`
     - `reports/{v5_stage5a/stage5a_summary.md,v6_stage6a_r3/stage6a_summary.md,v7_stage7a/stage7a_summary.md,v7_preregistration.md}`
     - `src/sb_ctrl_v7/{observer_v7.py,lead_tuner_v7.py,plant_solver_v7.py,switched_mpc_v11.py}` and `src/sb_ctrl_v4/switched_mpc_v8.py` / `src/sb_ctrl_v3/switched_mpc_v7.py` for feature-preservation verification.
- **Hard Ethics / Anti-Reward-Hacking Invariant:** NEVER recommend exploiting `air_source_heat_pump.py`'s `180 kW` unbilled-heat simulator bug, `RandomizedArrivalDepartureOccupancy`'s unseeded `RandomState(17321)`, or any simulator/billing loophole.

---

## Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block (Always Enforce)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, `building_fresh_*`, `fresh_v5_holdout`, `fresh_v6_holdout`, and `fresh_v7_holdout`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

---

## Verified Project Evidence Dossier (`V1 -> V7`, All Numbers Grounded on Disk)

### 1. Competition Mechanics, Reward Structure & Standings
- **Task:** Closed-loop HVAC control across **6 unseen buildings × 5 unseen weather stations = 30 episodes × 8,640 5-min steps = 259,200 steps** (`internet=False`, `<= 9 h`, up to `2` final submissions).
- **Exact Metric:** Per-step reward $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$:
  - $p_t \le 0$: occupancy-weighted comfort regret across occupied zones. For zone excursion $d > 0$ outside $[c_{\text{lo}}, c_{\text{hi}}]$, penalty is **linear up to $5.0\text{ K}$** and **unbounded quadratic beyond $5.0\text{ K}$** (with a verified non-convex $C^0$ slope drop $0.20 \to 0.00\text{ /K}$ right at $5.0\text{ K}$ in `base_setpoint_energy_carbon_reward.py:109-116`, staying below $0.20\text{ /K}$ until $7.50\text{ K}$!).
  - $c_t \ge 0$: electricity + gas monetary cost; $e_t \ge 0$: electricity + gas carbon emissions.
  - **Kaggle Score:** Mean across the 30 scenarios of $|\bar{r}_{\text{scenario}}|$ (MAE vs `0`, lower is better). **Note:** Kaggle does *not* impose a hard disqualification at `>5 K`—it scores total MAE directly; the `>5 K` quadratic cliff is purely a tail-risk hazard inside $p_t$.
- **Physical Limits Enforced by Simulator (`sbsim`):**
  - Min AHU static pressure `200 Pa`, max recirculation `70%` (min `30%` outdoor air), min VAV damper `10%`, max discharge air `35 °C (308.15 K)`, no AHU heating coil (heating is VAV reheat only; `air_handler.py` echoes setpoint `305 K` even when true supply air is cold `T_mix`).
  - `1`-step temperature sensor lag (`obs(t)` reflects `action(t-2)`), `lag=+1` building-total occupant count (`NUM_OCCUPANTS`; zero per-zone occupancy sensors).
  - `evaluate.py:433-459` provides `floor_plan.npy` & `zone_map.npy` while hiding 6 wall/slab material scalars (`materials.py`); room air capacitance is universally `3,618.0 J/(m²·K)`.
- **Leaderboard & Prizes (`1,156` teams; Final & Paper Track `2027-01-15 23:59 UTC`; Entry/Merger `2027-01-03`):**
  - **Main LB (`$25,000`, Top 8 only: `$5,750..$2,500`):** `#1 = 0.00814`, `Top 1% = 0.00854`, `Top 5% = 0.00877`, `Top 10% = 0.00897`, `Top 25% = 0.00927`, `Top 50% = 0.00973`, **Us = `0.01000` (`#757`)**.
  - **Round 2 OpenReview Paper Track (`$10,000` across 12 slots: `$3,000 / $1,750 / $750 / 9 × $500`):** No minimum LB rank required; ~162 Round 1 papers already published `Nov 30, 2026`.
  - **Published Reference Benchmark:** Apache-2.0 `OptSplitV4` (claimed LB `0.00916`; self-tuning lead, climate router, Poisson-binomial per-zone occupancy release) evaluated in our Stage 5A `E1` benchmark ONLY (never submitted).

---

### 2. Complete Version Progression (`V1 -> V7`, Verified on Disk)

| Ver | Date | Core Aim / Architecture | `dev_29` MAE (vs V3) | `nofp_6` MAE (`>5K`) | Fresh Unseen Bank (`k=1`) | `pooled-33` (`conf+audit`) | `>5 K` Safety Outcome | Kaggle / Status |
|---|---|---|---|---|---|---|---|---|
| *Default* | Nov 30 | Simulator `pid_water` baseline | `0.05787` (30-train) | — | — | — | `14.70% >5K` (`18.0 K`) | Baseline |
| **V1** | Nov 30 | `v4_tight` rule-based supervisory + economizer | — | — | — | `0.007405` (`conf 0.008289`, `aud 0.006668`) | `0.21% >5K` (`7.27 K`) | **`0.01032`** (`59216721`, Retired) |
| **V2** | Dec 1–14 | `v6_switched_mpc`: 2R2C Dual-KF, IV-RLS, ASHP detector, KKT boiler (`310 K` standby + drain), ADMM 12h | — | — | — | `0.007114` (`-3.93%` vs V1) | **`0.000% >5K`** (`wK 4.91 K`) | **`0.01013`** (`59272988`, **Locked Slot B**) |
| **V3** | Dec 15–16 | `v7_graph_switched_mpc`: +30m EoD coast-down (`L1`), two-stage holiday (`L5`), tighter bands | `0.012954` (`0.00%`) | `0.008671` (`0.673%`, `6.87 K`) | Anchor | `0.006988` (`-1.78%` vs V2, `30/33`) | **`0.000% >5K`** (`wK 4.56 K`; owner waived mild-room `dWK +0.675 K`) | **`0.01000`** (`59971136`, **Locked Slot A**, `#757`) |
| **V4** | Dec 17–18 | `v8`: Exact `sbsim` parity audit + `TsaEchoFix` + `FlowTret` + `ArrHold` + `EdgeDrain` | `0.012871` (`-0.65%`, `24/29`) | `0.008542` (`-1.49%`, `0.000%`) | *(none)* | `0.006939` (`-0.69%`, `31/33`) | **FAIL G4/G5:** `b1/fbx_1` `0.101% >5K` (`5.62 K`) | `NO_V4_SUBMISSION` (Frozen) |
| **V5** | Dec 19 | `v9`: Multi-step `BellmanGuard` (`C^1` barrier) against cold-tail shutoff | `0.012873` (`-0.63%`, `24/29`) | `0.008542` (`-1.49%`, `0.000%`) | **`fresh_v5-24` PASS:** `-1.32%` (`21/24`, `512` vs `576` `>5K`) | `0.006937` (`-0.72%`, `31/33`) | **FAIL G4/G5:** `b1/fbx_1` `0.236% >5K` (`5.73 K`) | `NO_V5_SUBMISSION` (Frozen) |
| *E1 Ref* | Dec 19 | *Public `OptSplitV4`* (`ReleaseOff` in parens) | `0.012293` `-5.11%` (`-4.32%`) | `0.008626` (`-0.51%`, `+4.36%` fbx8) | *(never run)* | *(never run)* | `b2_m15k`: `28 >5K` (`8.44 K`) | *DEV benchmark only* |
| **V6 (`V6b`)** | Dec 20 | `v10` **clean-sheet rewrite**: delay-comp Graph-2R2C, online `gain`, self-tuning per-AHU lead, dense `(P,SAT,Rec)`, night flush, zero-floor pump, `NoFP` slab | **`0.012295` (`-5.09%`, `29/29`)** | **`0.008227` (`-5.12%`, `0.000%`, `4.71 K`)** | **`fresh_v6-24`:** **`-6.02%` (`24/24`)**, `35` vs `52` `>5K`, **FAIL `F1b/F1c`** (`fbx_jan10`: `35 >5K`, `8.03 K`, MAE `-4.37%`) | **`0.006637` (`-5.01%`, `33/33`)**, **FAIL `G4/G5`** (`b1/fbx_1`: `0.506% >5K`, `7.05 K`, MAE `-5.06%`) | **FAIL 2/57 scenarios** (cross-platform Period-4 Nyquist cliff + preheat chatter + Day-0/1 late start) | `NO_V6_SUBMISSION` (Frozen; est. LB `~0.0094–0.0095`) |
| **V7 R1** | Dec 20 | `v11` Schur-stable `[0.75, 1.35]`, log-gain NLMS, P2+P4 damper, `06:05` obs, preheat latch, `C^0` cold floor, `must_run` guard | `0.012437` (`-4.00%`, `29/29`) | `0.008411` (`-3.00%`, **`0 >5K`, `2.42 K`**) | *(0 steps)* | *(0 steps)* | **`0 >5K` on `35/35` DEV** (`b2_m15k` `28->0`, `2.91 K`), FAIL D2/D3/D7 (over-preheat & night-flush chatter) | Pre-holdout fix -> R2 |
| **V7 R2** | Dec 21 *(Live)* | `5d0a5de398e440c6`: tightened `phys_floor` (`cold_gate 263.15 K`, `gap_gate 14 K`), latch (`<268.15 K`, `>3 K`), `1.5 K` flush hysteresis | *Running GCE Stage 7A-R2 (`70` eps)* | *Local check: `ashp_fbx +0.36%`, `b2_m15k 0 >5K (3.60 K)`* | **`fresh_v7-24` pristine (`0` steps)** | *(not run yet)* | Pending Stage 7A-R2 `D1–D7` -> Stage 7B (`<= Dec 22 23:59 UTC`) | In progress (`7A-R2`) |

---

### 3. Energy-Efficiency & Loss Bottleneck Audit (Exact `0.000000%` Parity Data)

#### A. Where Does the Remaining Score Loss Actually Go? (`reports/v4_stage4a/tier1_summary.md`, `v3_census.json`)
Across all 8 `tier1_8` scenarios (`69,120` steps, `0.000000%` NMBE parity vs real `sbsim`):
- **Energy + Carbon = `92.1%–99.6%` of total MAE**; comfort penalty is only `0.4%–7.9%` (`0.4%` Singapore, `0.8%` Phoenix, `1.0%` ASHP-Fairbanks, `1.6%` Fairbanks-8, `2.3%` Atlanta-1, `2.5%` ASHP-Atlanta, `6.0%` Fairbanks-2, `7.9%` Denver-3).
- **Breakdown by Time of Day (V3 Baseline):**
  - **Occupied-hour energy (`06:00–19:00`):** **`61.8%–92.6%`** of total MAE (`92.6%` Singapore, `85.8%` Phoenix, `81.8%` Denver, `74.9%` ASHP-Fairbanks, `69.4%` ASHP-Atlanta, `61.8%–64.6%` Atlanta/Fairbanks).
  - **Morning preconditioning (`U_pre` before `06:00`):** **`5.5%–32.4%`** of total MAE (`32.4%` Atlanta-1 & Fairbanks-8, `29.3%` Fairbanks-2, `22.6%–24.7%` ASHP, `12.3%` Phoenix, `10.1%` Denver, `5.5%` Singapore). **This was the primary source of V6's `-5.09%` / `-6.02%` jump** (via self-tuning per-AHU lead, zero-floor pump, demand-following HWS, and shared-wall observer).
  - **Boiler tank waste (V3):** `1,932–2,834 MJ` wasted in aborted pre-charge (`U_off`) + `780–1,638 MJ` stranded above `310 K` at `19:00` (`1,113 MJ` Phoenix, `826 MJ` Singapore, `1,638 MJ` Fairbanks-8).
  - **Empty rooms during occupied hours (Omniscient Census):** **`38.4%–39.6%`** of rooms are empty during `06:00–09:00` and **`42.4%–45.3%`** during `13:00–19:00` (vs only `0.8%–2.9%` empty whole-AHUs).
    - **Omniscient Empty-Zone Oracle (`L1b_OmniDep` / `W1b_D2_OmniPM_Lagged`):** `-3.70%` across `T8` (`8/8` wins) for lag-honest PM-only release; up to `-7.78%` Atlanta / `-6.58%` Denver / `-13.64%` ASHP-Atlanta for full AM+PM.

#### B. Climate & Headroom Breakdown: `V3` vs `V6b` (Pure Physics) vs `OptSplitV4` (`dev_29`)
| Climate Group (`dev_29`) | V3 MAE | V6b MAE (`Δ%` vs V3) | `OptSplitV4_RelOff` (`Δ%`) | `OptSplitV4` Full (`Δ%`) | Key Insight |
|---|---:|---:|---:|---:|---|
| **Cold** (`12` boiler eps) | `0.02227` | `0.02107` (`-5.38%`) | `-4.86%` | `0.02103` (`-5.56%`) | V6b beats `OptSplit_RelOff` by `-0.52 pp` and ties full `OptSplit` |
| **Hot** (`8` Phx/Sin/Riy) | `0.00822` | `0.00803` (`-2.29%`) | `-2.18%` | `0.00799` (`-2.80%`) | Pinned near `200 Pa` / `70% recirc` floors; small `-0.51 pp` release gap |
| **Mild** (`7` Atl/Den/Shift) | `0.00354` | `0.00331` (`-6.65%`) | `-6.28%` | `0.00324` (`-8.51%`) | **Main remaining gap (`+1.86 pp`):** V6b beats `OptSplit_RelOff` (`-6.65%` vs `-6.28%`), so 100% of `OptSplit`'s advantage on `denver_6 (+5.38%)`, `shift_sched (+4.43%)`, `fairbanks_5 (+3.80%)`, `atlanta_3 (+3.32%)` is its Poisson-binomial statistical empty-room release! |
| **ASHP** (`2` Atl + Fbx) | `0.00899` | **`0.00818` (`-8.96%`)** | `-1.31%` | `0.00880` (`-2.09%`) | **V6b crushes `OptSplitV4` by `-3.6%` to `-7.6%`** (real ASHP detector + physics) |
| **Blind `nofp_6`** (`6` eps) | `0.00867` | **`0.00823` (`-5.12%`)** | — | `0.00863` (`-0.51%`) | **V6b crushes `OptSplitV4` by `-4.6%`** (`OptSplit` regresses `+4.36%` on `nofp/fbx_8`) |

#### C. Energy-Saving Mechanisms Permanently Falsified in Real `sbsim` (Do NOT Re-Propose Without New Physics)
1. **Occupied Heating AHU Duty-Cycling / PWM:** `+2.1%` energy+carbon, `+3.0%` gas, `39×` comfort regret (`+79%` MAE; strict `200 Pa` PWM `+8%..+9.8%`) due to `5 W/(m²·K)` slab sink + `35 °C` discharge cap + ON-step fan surge.
2. **Occupied Cooling AHU PWM (`singapore_4`):** `+9.12%..+9.18%` MAE.
3. **Mechanical TOU Pre-Cooling & Aggressive Cooling Flush (`R6`):** Denominator dilution kills TOU; `R6` regressed Singapore `+3.28%` and Phoenix `+1.25%`.
4. **Thermal-Pulse Per-Zone Causal Occupancy Tomography (`R7`/`R7b`):** Even after cracking the exact `70 W` convection pulse (`lag=+2`, `8.6×` SNR, `99.2–100%` precision on heating), cooling and unseen materials leaked `3.8%–19.8%` FPR, regressing `+0.40%..+5.99%` because `0.6 / N_t` makes even `1%` false releases catastrophic.
5. **All-Night Polar Freeze Guard (`<-18 °C`), High `T_hw=348 K`, Hard `165 kW` ASHP Cap, Zero-Margin Frontier Weights, Naive Start-Late (`R5`):** All regressed `+0.1%` to `+190%`.

---

### 4. Direct Code Audit: Are ALL Improvements from `V1 -> V7` Preserved in One Place (`src/sb_ctrl_v7/`)?

We directly audited `src/sb_ctrl_v7/` against frozen `src/sb_ctrl/` (V2), `src/sb_ctrl_v3/` (V3), `src/sb_ctrl_v4/` (V4), `src/sb_ctrl_v5/` (V5), and `src/sb_ctrl_v6/` (V6):

#### Preserved / Upgraded Inside `src/sb_ctrl_v7/` (Single Unified Controller)
- **From V1/V2:** 2R2C air+mass physics model, causal diurnal OAT forecast (`forecast_lead_factor`), zero-FP Boiler vs ASHP detector (`_update_plant_detector`), free-cooling/warm-OA economizer, empty-building/holiday shutoff (`_update_empty_building`), joint `(P, SAT, Rec)` optimization.
- **From V3:** Shared-wall neighbor conduction (`use_neighbors=True, nb_kw=3.0` — stronger in V6/V7 than V3), `18:55` last-step skip (`eos_skip_steps=1`), tight cold comfort margin (`0.06 K`).
- **From V4:** Exact `T_sa` model (eliminating V2/V3's `305 K` sensor-echo bug natively), `FlowTret` airflow-weighted return air (`use_flow_tret_fixed_point=True`), Day-0 `06:00` zero-occupancy calibration.
- **From V5:** Quadratic `>5 K` cliff awareness (`cliff_knee_k=3.5, cliff_quad_w=60_000`) + non-shutoff safety guard (`P4a` `must_run` preventing cold-deficit `run=0` shutoffs).
- **From V6:** Self-tuning per-AHU weekday/Monday morning lead, `9×10×4` joint grid, gated free night flush (upgraded with `1.5 K` hysteresis in V7), zero-floor pump pressure (`dp_min`), demand-following HWS (`320/322/332/350 K`), `NoFP` coupled-slab invariant.
- **From V7:** Provably Schur-stable `[0.75, 1.35]` FP / `[0.55, 3.00]` NoFP bounds (`γ=0.50/0.40`), dimensionless Kelvin log-gain NLMS, bilateral P2+P4 oscillation damper, `06:05` `t_air_obs` alignment, deep-cold heating-only latch (`<268.15 K, >3 K`), smooth `C^0` area-scaled cold-start floor (`263.15 K, 14 K`), cross-platform determinism (`P4c`).

#### **HONEST AUDIT — 3 Verified Features from `V2/V3/V4/V5` NOT Ported into `V6/V7` Clean-Sheet Rewrite**
1. **Afternoon Boiler Tank Thermal Drain to `310 K` (`EdgeDrain`, V2/V4):** `plant_solver_v7.py:139,599-611` holds cold-mode boiler setpoint at `320 K` until `heat_clock >= 24` (2 h after last heat call) and then drops only to **`cold_hw_idle_k = 313.5 K`** (warm idle is `310.0 K`). It has **no proactive afternoon tank drain** (`17:30–18:55`) down to `310 K` (zero-burner standby), even though V4's `L1a_Hygiene_TankDrain` / `EdgeDrain` won `6/6` boiler scenarios (`-0.21%` to `-0.45%`) by consuming stranded `19:00` tank heat (`780–1,638 MJ`).
2. **V3's `25–30 min` Multi-Step End-of-Day Coast-Down (`L1`) & Two-Stage Holiday Standby (`L5`):** `lead_tuner_v7.py:306-311` only skips the final **1 step (`5 min`, `18:55`)** and uses binary empty-building shutoff once confirmed, omitting V3's `18:30–18:55` 2-row coast-down rollout and V3's two-stage partial-holiday standby (`L5`, which alone gave `-0.37%` and `26/29` wins in V3 Stage 3B).
3. **True Multi-Step Horizon Trajectory Optimization (V2 ADMM 12h / V5 Explicit Multi-Step Bellman Rollout):** Replaced in V6/V7 by a fast 1-step shadow-price + quadratic barrier + heuristic linear preheat ramp (`lead_tuner_v7.py:414-420`), which gained `-5.1%` overall through much better plant dispatch & self-tuning lead, but cannot explicitly optimize multi-step thermal-mass charging/discharging or optimal cooling pre-coast trajectories.
*(Plus intentionally omitted: Poisson-binomial statistical empty-room release from `OptSplitV4`, which accounts for `~0.8%` on `dev_29` and `1.4%–5.4%` on mild scenarios.)*

---

## Required Structured Supervision Deliverables (Be Brutally Honest, Quantitative & Actionable)

Please answer all **6 sections** cleanly. Challenge our assumptions aggressively—especially where we may be over-optimizing the wrong constraint or missing a high-leverage opportunity.

### 1. End-to-End Learning Audit (`V1 -> V7`)
- Distill the **top 4–5 genuinely important scientific/engineering discoveries** from our V1–V7 journey (what actually moved the needle in real `sbsim` vs what looked smart on paper and failed).
- Identify any **anti-patterns or wasted effort** in our V1–V7 workflow that we must not repeat.

### 2. The `5 °C` Safety Gate Dilemma — Did Our Own Rule Help Us or Trap Us?
- Address the owner's exact question head-on:
  - V1–V3 were submitted (`V2`/`V3` had `0.000% >5 K`); V4, V5, and V6 were blocked despite V6 winning **`57/57` unseen episodes** (`-6.02%` fresh, `-5.01%` longitudinal) and having **fewer total `>5 K` steps than V3 on `fresh_v6-24` (`35` vs `52`)**.
- Give a rigorous quantitative verdict:
  1. Was rejecting **V6** under zero-waiver `F1b/F1c/G4/G5` the *right* call (given V6's hidden cross-platform Period-4 Nyquist cliff and `8.03 K` breach), or was our `0.000% > 5 K` per-scenario gate structurally too strict compared to Kaggle's MAE objective?
  2. What happens if **V7 Stage 7A-R2 / Stage 7B** wins `57/57` by `-4.5%..-5.5%` (projected LB `~0.0094–0.0095`, beating V3 `0.01000` by `>4×` V3's gain over V2), kills the Nyquist cliff completely, and has `<= 5` steps at `5.1 K` on `1/57` extreme Arctic scenario? **Should we hold the zero-waiver `0.000% > 5 K` line unconditionally (locking `V3 0.01000`), OR how should the pre-registered rule be judged scientifically and competitively?** (Be explicit about the tradeoff between zero-waiver paper integrity and real hidden-test Kaggle expected score.)

### 3. Unified Preservation Audit (`V1 -> V7`) — Should Anything Be Recovered?
- Audit the **3 unported V2/V3/V4 features** (`EdgeDrain` afternoon boiler drain to `310 K` + `cold_hw_idle_k=310 K`, V3 `25–30 min` EoD coast-down, V3 two-stage holiday standby `L5`):
  - Estimate the realistic MAE gain (`%`) and tail risk of each on top of V7.
  - Give a crisp **Do NOT touch V7 now (keep frozen for `Dec 22`) vs Worth testing in post-cutoff paper ablations** recommendation.

### 4. Energy-Efficiency Bottleneck Map — Where Are the Real Remaining Gains (`0.0094 -> 0.0085`)?
- Given that **`92%–99.6%` of remaining loss is energy+carbon**, diagnose the **exact remaining gap** between our physics controller (`~0.0094–0.0095` projected), `OptSplitV4` (`0.00916`), and leaderboard leaders (`Top 10% = 0.00897`, `Top 1% = 0.00854`, `#1 = 0.00814`):
  - Separate **(a) strictly legal, unfalsified energy levers** still available inside `sbsim` (rank top 3–5 with realistic `%` estimates: e.g., safe calibrated statistical occupancy release vs `0.6/N_t` cliff, multi-step cooling/heating MPC & EoD coast-down, hot-water tank/pump/economizer refinements, discharge-temp/`C_kink` optimization, etc.) from **(b) hard physical floors** and **(c) likely simulator-quirk / unbilled-ASHP / non-generalizable artifacts**.
  - Explicitly answer the owner's question: *"Since our goal is energy efficiency, what specific energy-consuming subsystem or time window should be attacked next if we want further legitimate efficiency gains?"*

### 5. Strategic Supervision Roadmap (`Dec 21 19:00 UTC -> Jan 15 23:59 UTC`)
- With **~29 hours left** until our immutable `Dec 22 23:59 UTC` V7 cutoff and **23 days (`Dec 23 – Jan 14`)** for the **`$10,000` Round 2 OpenReview Paper Track**:
  1. Give the exact decision tree for the next 29 hours (if `7A-R2` passes vs fails; if `7B` passes vs fails).
  2. Outline how the **entire V1 -> V7 arc** (including exact-parity falsification, accuracy-induced tail inversion, cross-platform Nyquist limit cycle discovery & Schur stabilization, energy bottleneck census, and zero-leakage fresh-bank validation) should be framed into a **prize-winning Round 2 NeurIPS Workshop paper** — including the 2–3 highest-impact paper figures/tables we should generate after `Dec 22`.

### 6. Top 3 Strategic or Technical Blind Spots Across the Entire Project
- Name the 3 biggest unchallenged assumptions or blind spots in how we have framed the problem, evaluated controllers, or planned the paper, with concrete fixes.
````
