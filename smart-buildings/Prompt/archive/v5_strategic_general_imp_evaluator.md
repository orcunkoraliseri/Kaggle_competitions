# Post-Stage-4D General Strategic & Technical IMP Evaluator Prompt (`V5` vs. Clean-Sheet vs. `$15,000` Paper Track)

Copy everything inside the fenced block below and paste it directly into any external frontier LLM (`Claude`, `ChatGPT / GPT / o-series`, `DeepSeek`, `Gemini`, `Grok`) **or** into a repo-aware CLI coding agent opened in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`.

````text
You are an **Independent Principal Competition Strategist, Optimal-Control / MPC Researcher, and Building-Energy-Modeling (BEM) Auditor** conducting a brutally honest, high-level **General IMP (Independent Manager/Plan) Review** for our team's entry in the **Smart Buildings Competition (NeurIPS 2026)** (`neurips-2026-smart-buildings`).

**Decision Point (`2026-12-19`, 27 days to final deadline `2027-01-15 23:59 UTC`; Entry/Merger `2027-01-03`):**
We just completed a rigorous, zero-leakage Version 4 (`v8`) cycle—including exact-parity simulator auditing, real-simulator falsification of popular HVAC control ideas, full DEV validation (`105/105`), one-shot untouched holdout (`66/66`), and DEV-only root-cause isolation. Our V4 candidate won `31/33` untouched holdout scenarios (`-0.69%`) and `6/6` blind-building (`NoFP`) scenarios (`-1.49%`), **yet failed our pre-registered cold-tail safety gate on 1/33 scenarios (`5.620 K > 5.000 K` vs V3 `4.560 K`)** and was strictly rejected (`NO_V4_SUBMISSION`).

We now face a classic, high-stakes **27-day allocation fork** across:
1. **Leaderboard Track (`$25,000`, no Kaggle medals/points):** We sit at **`0.01000` (`Rank #757 / 1,156`)** while `#1 = 0.00814`, `Top 1% = 0.00854`, `Top 5% = 0.00877`, `Top 10% = 0.00897`, `Top 50% = 0.00973`.
2. **Optional OpenReview Paper Track (`$15,000`, deadline `2027-01-15 23:59 UTC`):** We have an unusually deep set of exact-parity falsification results, lag-honest occupancy bounds, ethical simulator-bug audits, and a newly isolated "accuracy-induced tail inversion" phenomenon—backed by an owner who is a professional building energy modeler with 10 active BEM/ML journal papers.

Your mission: **Pressure-test our evidence, challenge our assumptions, tell us what you honestly recommend for the final 27 days, audit whether a clean V5 fix or a clean-sheet breakthrough is worth pursuing, and blueprint how to maximize total expected value (prize EV + scientific/engineering quality) without self-deception.**

---

## Dual-Mode Execution & Audit Rules (Non-Negotiable)

- **If you are a Web / Chat LLM (no repo access):** Reason strictly from the verified evidence dossier below and first-principles optimal control, building physics, and competition strategy. Do not invent unseen file paths or numbers.
- **If you are a Repo-Aware CLI Agent in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`:**
  1. **Read-Only Audit ONLY:** Do **not** edit `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md`, or `data/raw/`. Write your review to `V5_GENERAL_IMP_REVIEW_<MODEL>.md` in the workspace root (or reply concisely in chat).
  2. **Zero Holdout Leakage & Zero Heavy Compute:** NEVER tune on or re-run `conf-15` (`building_train_{1,4,7}/*`) or `audit-18` (`building_audit_*`); NEVER launch SSH/SLURM/GCE jobs. You may read `reports/v4_coldtail_diag/ROOT_CAUSE.md`, `reports/holdout/v4_stage4d/summary.md`, `reports/v4_stage4c/stage4c_summary.md`, `reports/v4_stage4a/{tier1_summary.md,wave1_forensic_autopsy.md,wave1b_summary.md,wave1c_summary.md}`, `IMPLEMENTATION_PLAN_V4.md`, and `src/sb_ctrl_v4/switched_mpc_v8.py` (especially lines `625-710`).
- **Hard Ethics / Anti-Reward-Hacking Invariant:** NEVER recommend exploiting `air_source_heat_pump.py`'s `180 kW` unbilled-heat simulator bug or any other billing/evaluation exploit. You *may* analyze whether leaderboard leaders could be affected by simulator quirks, hidden-test distribution differences, or genuine legal physics we missed.

---

## Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block (Always Enforce)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}` and `building_audit_*`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

---

## Verified Project Evidence Dossier (All Numbers Grounded in Disk Artifacts)

### 1. Competition Setup & Metric
- **Format:** Kaggle Code Competition (`Policy.__init__(building_meta_data, action_spec)` + `get_action(obs)`), `internet=False`, `<= 9 h` wall-clock across **6 unseen buildings x 5 unseen weather stations = 30 scenarios x 8,640 5-min steps = 259,200 steps** (`2` final submissions selectable).
- **Variable Topology:** Buildings vary in floors (`2–4`), footprint, AHUs (`K`), and zones (`V <= 10K`). Discrete actions `(K+1,)` in `{0, 1}` (HWS + K AHUs); continuous actions `(3K + 2 + 2V,)` in `[-1, 1]` (HWS setpoint/pump, AHU SAT/static pressure/recirc, per-zone damper/reheat). Simulator enforces physical safety limits (min static pressure `200 Pa`, `<= 70%` recirc, `>= 10%` damper opening).
- **Reward & Metric:** Step reward `r_t = 0.6 * p_t - 0.2 * c_t - 0.2 * e_t <= 0`, where `p_t` is occupancy-weighted comfort regret (**linear up to 5 K outside band, unbounded quadratic beyond 5 K**), `c_t` is energy cost, and `e_t` is carbon emissions. Leaderboard score = **MAE against 0** of per-scenario mean rewards (lower is better).
- **Important Simulator Details Verified in Source:**
  - `obs[k][NUM_OCCUPANTS]` updates with `lag = +1` (building-level total occupants only; no per-zone occupancy sensor).
  - Local repo runs Round 2 simulator (`PR #2` energy-balanced tank, `PR #3` airflow-weighted return temp `T_ret`).
  - `air_source_heat_pump.py` has a known billing saturation/unbilled-heat quirk above `180 kW` (`v2_ashp_fairbanks` hits `755` steps up to `721.7 kW` under normal non-exploiting V3, leaving `8,619 kWh` unbilled vs `31,102 kWh` billed). Our policy strictly forbids exploiting it.

### 2. Verified Submission Progression & Leaderboard Context (`2026-12-16`, `1,156` Teams)
| Version | Controller Architecture | `conf-15` MAE | `audit-18` MAE | `pooled-33` MAE | `>5K` on 33 | `pol_ms` | Public LB | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **V1 (`59216721`)** | `v4_tight` physics/MPC | — | — | — | `0.000%` | — | `0.01032` | Retired |
| **V2 (`59272988`)** | `v6_switched_mpc` | `0.008051` | `0.006333` | — | `0.000%` | — | **`0.01013`** | **Locked Slot B Hedge** |
| **V3 (`59971136`)** | `v7_graph_switched_mpc` | `0.007911` | `0.006218` | `0.006987` | `0.000%` (`max wK 4.56 K`) | `2.54 ms` | **`0.01000`** | **Locked Slot A Primary (`#757 / 1,156`)** |
| **V4 (`d5418871`, rejected)** | `v8` (`TsaEchoFix + FlowTret + ArrHold + EdgeDrain`) | `0.007859` (`-0.66%`, `15/15`) | `0.006172` (`-0.73%`, `16/18`) | `0.006939` (`-0.69%`, `31/33`) | **`0.101%`** (`5.62 K` on `b1/fairbanks_1`) | `2.66 ms` | *Not pushed* | **`NO_V4_SUBMISSION` (On Hold)** |

- **Live Kaggle Leaderboard (`2026-12-16`, `1,156` teams):** `#1 = 0.00814 (-18.6%)`, `Top 1% (rank 11) = 0.00854 (-14.6%)`, `Top 5% (rank 57) = 0.00877 (-12.3%)`, `Top 10% (rank 115) = 0.00897 (-10.3%)`, `Top 25% (rank 289) = 0.00927 (-7.3%)`, `Top 50% (rank 578) = 0.00973 (-2.7%)`, **Us = `0.01000` (`#757`)**.
- **Published Round 1/2 Paper Leaders (for reference):** `EDITH = 0.00947`, `Shieh & Fu = 0.00961`, `Rudra et al. = 0.00968`.

### 3. What Stage 4A Already Proved About Physical Headroom (Exact Parity + Real-`sbsim` Falsification)
Before building V4, we ran an exact-parity audit (`0.000000%` `NMBE_elec`/`NMBE_gas`, `max|Δr_t| = 1.70e-8` over `8 x 8,640 = 69,120` steps), `88` GCE waterfall episodes, `52` isolated local real-`sbsim` falsification rollouts, plus Wave 1b (`16` scenarios x `12` rungs) and Wave 1c (`16` scenarios x `6` rungs):

1. **V3 Is Already Pinned Against Actuator Floors on Dominant Scenarios:**
   - On `fairbanks_8`, `phoenix_6`, and `singapore_4` (`64%` of `tune_fast-6`), V3 already operates at `P_stat = 200 Pa`, `rec = 0.70`, `fight = 0` (zero simultaneous heating/cooling), `C_kink` damper cap + `35 °C` target + `(2 - r)` fan cost, and only `0.4%–2.3%` comfort regret (`97%+` of regret is unavoidable occupied/precond energy+carbon).
2. **Permanently Falsified / Killed Mechanisms (Real `sbsim`):**
   - **Occupied Heating AHU Duty-Cycling / PWM (`A2`):** Forced `1 ON / 1 OFF` (`O_off = 49.4%`) on `atlanta_1` raised gas `+3.0%`, `E+C +2.1%`, comfort regret `39x`, `MAE +79%` (slab `5 W/m²K` sink + `308.15 K` ceiling + ON-step `P_stat` surge). Strict `200 Pa` PWM gave `+8.0%..+9.8%` (`O_off = 5–7%`).
   - **Occupied Cooling AHU PWM (`singapore_4`):** `+9.12%..+9.18%` (`O_off = 0%`).
   - **Mechanical TOU Pre-Cooling & `P_AC=0` / `17-pt SAT` Flush (`A5`/`R6`):** Denominator dilution kills mechanical TOU; `R6` regressed Singapore `+3.28%` and Phoenix `+1.25%`.
   - **Morning Start-Late (`R5`):** Regressed Denver `+0.44%`, Fairbanks_2 `+0.18%`, added `3` new `>5K` scenarios.
   - **Frontier `1.0x` Weights / `0 K` Margins (`A4`), High `T_hw = 348 K`, `165 kW` Hard ASHP Clamp, Neural/RL (`A6`):** All regressed or failed (`+0.1%` to `+190.5%`; published RL/neural policies trail physics inversion by `38%–480%`).
   - **Causal Per-Zone Occupancy Tomography (`R7` / `R7b`):** Omniscient lag-honest PM empty-room release (`W1b_D2_OmniPM_Lagged`) is the **#1 real oracle lever (`-3.70%` across `T8`, `8/8` wins; up to `-6.55%` full AM+PM on `atlanta_1`)**. We cracked the exact `70 W` convection lag (`lag=+1` occupancy, `lag=+2` `T_z` pulse, `8.6x` SNR), **yet causal closed-loop failed twice** (`W1b_R7 +3.83%`; `W1c_R7b +0.40%` vs `R2a`, `+5.99%` Singapore, `+2.40%` Phoenix) because the `0.6 / N_t` comfort penalty makes even `0.5%–10%` false-release rates catastrophic!
3. **What Actually Worked Cleanly in V4 (`Stage 4C DEV 105/105` + `Stage 4D Holdout 66/66`):**
   - `V4_Clean_Full` = `TsaEchoFix` + `FlowTret` (PR #3 airflow-weighted `T_ret`) + `PrecondArrivalHold` (`05:40–05:55` cliff fix) + `EdgeDrain` (Day-0 `06:00`, `N_max` holiday, `18:55` shutoff, `310 K` drain).
   - **DEV (`105/105`):** `tune_15 = -1.10% (15/15)`, **`nofp_6` (stripped `floor_plan`/`zone_map` blind-building stress!) `= -1.49% (6/6, max >5K% 0.673% -> 0.000%)`**, `train_proc_8 = -0.82% (5/8)`, `v2_stress_6 = +0.10% (4/6, max wK 3.62 -> 2.08 K)`, `dev_29_all = -0.65% (24/29, 2.54 ms)`.
   - **Holdout (`66/66`, `NO_V4_SUBMISSION`):** `P_V4_Clean_Full` passed G1/G2/G3/G6 (`conf-15 -0.66% 15/15`, `audit-18 -0.73% 16/18`, `pooled-33 -0.69% 31/33`, all 6 stations negative, `2.66 ms`), **failing ONLY G4/G5** via `building_train_1/fairbanks_1` (`0.101% >5K`, `5.620 K` vs V3 `4.560 K`; `worst_dwk = +1.695 K` on `building_audit_2/minneapolis_3`).

### 4. Exact DEV Cold-Tail Root Cause (`ROOT_CAUSE.md`, Zero Holdout Contact)
An 8-config single-factor factorial on DEV `proc_shift/b2_fairbanks_m15k` (`occ = 3,120`, `-34 °C` polar) isolated the exact cause:
- `V3_Anchor`: `99` `>5K` steps (`3.173%`, `wK 8.06 K`, `MAE 0.023787`)
- `OnlyArrHold`: `101 (+2)` | `OnlyEdge`: `102 (+3)` | **`OnlyTsa`: `127 (+28, MAE 0.023801)`** | **`OnlyFlowTret`: `161 (+62, wK 8.21 K, MAE 0.023518 = -1.13%!)`** | `PurePhysics`: `172 (+73)` | `Clean_Full`: `196 (+97, MAE 0.023489)`.
- **Exact Mechanism (`step=298`, `ch=6.833`, `AHU 6`, `room_57` at `ta=288.60 K`, `tf=286.23 K` / `-7.77 K`, while 9 other rooms on AHU 6 sit at `20.3–21.2 °C`; `lam_rht_rec == lam_rht == 7.796e-8`, `lambda_m[room_57] == 0.0`):**
  - `OFF (c=0)`: `reg_off = 0.010150` (`e_cost = 0`, `rht_cost = 0`).
  - `ON (200 Pa)` with V3 biased `AreaTret` (`292.83 K` -> `T_sa = 276.76 K`): `qr_sum = 38.10 kW`, `reg_on = 0.007071`, `rht_cost = 0.002971` -> **`TOT_ON = 0.010159` (`+0.000009` knife-edge!)**.
  - `ON (200 Pa)` with V4 exact `FlowTret` (`291.32 K` -> `T_sa = 275.70 K`): `qr_sum = 39.70 kW`, `reg_on = 0.007071`, `rht_cost = 0.003095` -> **`TOT_ON = 0.010284` (`+0.000134` -> shuts AHU 6 `OFF`, plunging `room_57` to `-8.22 K`)**.
- **Structural Asymmetry in `switched_mpc_v8.py:656-701`:** The controller already runs a 2-row (`OFF` vs `best_c`) multi-step `Graph-2R2C` rollout to let `OFF` beat `ON` during end-of-day coast-down (`hours_left <= 0.42`), **but has zero symmetric multi-step rollout to evaluate `ON` vs `OFF` when `best_c == 0` under a zone deficit**—so it uses a myopic 1-step comparison with `lambda_m = 0.0` and undiscounted `lam_rht_rec`, ignoring multi-step `(dev - 5)^2` quadratic cliff compounding!
- **Crucial MAE-vs-Tail Nuance:** On physically *infeasible* `-34 °C` `b2_fairbanks_m15k` (where `room_57` cannot reach `21 °C` even at `25 kW` max reheat), shedding AHU 6 actually *improved* 30-day MAE by **`-1.13%`** by avoiding `~16 kW` parasitic reheat across 9 healthy rooms. So blindly forcing `ON` would hurt infeasible Arctic scenarios, whereas a multi-step `ON` vs `OFF` comparison should separate **recoverable cold deficits** (`4.5 K -> 5.6 K` cliff) from **unrecoverable corner loads**.
- **Holdout Hygiene Reality:** `conf-15` + `audit-18` have already been evaluated once each for V2, V3 (`Stage 3E`), and V4 (`Stage 4D`). Any V5 holdout touch adds a 4th evaluation on the same 33 scenarios (even though zero parameters were tuned on holdout).

### 5. Owner Domain Assets (Relevant to Paper Track & Feasibility)
- Professional building energy modeler; author of an EnergyPlus-parity GPU/Rust building simulator (`OpenUBEM`) and 10 active BEM/occupancy/ML journal papers (including a *TMLR* paper on surrogate-in-the-loop RLVR reward hacking against EnergyPlus).
- Compute available: Local macOS (`6–8` workers), Speed HPC (`<= 32` CPUs, `<= 4` GPUs), detached GCE (`c2d-highcpu-32`, ~$0.65 per 45-min run).

---

## Required Structured IMP Deliverables (Be Direct, Quantitative & Skeptical)

Please answer all 5 sections cleanly and concisely. Do not flatter us—challenge weak logic aggressively.

### 1. Strategic Verdict & 27-Day Allocation (`Dec 19 -> Jan 15`)
Pick ONE primary verdict and defend it with explicit Expected Value (EV) math (`$25,000` leaderboard prize EV vs `$15,000` OpenReview Paper Track EV + career/publication ROI):
- **`A_TIMEBOXED_V5_THEN_PAPER`**: Spend `<= 2–3 days` (`Dec 19–22`) on a strictly capped surgical V5 (`src/sb_ctrl_v5/`) + 1 pre-registered holdout cycle; pass -> lock `{V5, V3}`, fail -> lock `{V3, V2}`; then spend `Dec 23 – Jan 14` (`3+ weeks`) 100% on the `$15,000` Paper Track.
- **`B_LOCK_NOW_AND_FULL_PAPER`**: Do NOT build V5; lock `{V3 59971136, V2 59272988}` today and put all 27 days into winning the `$15,000` Paper Track (plus ASHRAE 62.1 min-OA ablation & reproducibility polish).
- **`C_CLEAN_SHEET_LEADERBOARD_PUSH`**: Only pick this if you can name a **concrete, unfalsified, strictly legal** control/physics mechanism likely to deliver **`-5%` to `-15%`** in real `sbsim` within 20 days.
- **`D_OTHER`**: Propose an alternative plan if A/B/C misses a better path.

### 2. Blind-Spot Audit — Are We Wrong About the `0.01000 -> 0.00814` Gap?
- Scrutinize our claim that V3 is pinned to physical actuator floors and that strictly legal clean physics tops out around `~0.0094–0.0099`.
- List **1–3 genuinely untested, strictly legal mechanisms** in `sbsim` (or in multi-step building control / hidden-test transfer) that *might* still yield meaningful gains (`>= 2%`)—OR explicitly explain why you believe no legal `-10%` lever exists and what most likely explains `#1 = 0.00814` (`Top 10% = 0.00897`).
- Specifically weigh how large the **blind-building (`NoFP`) risk** is if we stay on frozen V3 (`59971136`) vs upgrading to a V5 that carries V4's `-1.49%` / `0.000% >5K` `NoFP` fix.

### 3. Surgical V5 Critique & Holdout Multiple-Testing Hygiene (Even If You Vote `B`, Answer Briefly)
If we run a time-boxed `src/sb_ctrl_v5/`:
1. **Exact Control Fix:** Critique `H1` (`H=6..12` 2-row `OFF` vs `best_on` `Graph-2R2C` rollout mirroring `switched_mpc_v8.py:656-701`), `H2` (recovery `lam_rht_rec` / anti-shutoff floor), and `H3` (`lambda_m` startup / mild-hot `wK` jump check on `denver_3`, `phoenix_1`, `atlanta_1`). How do we cleanly distinguish **recoverable cold cliffs** (`4.5 K -> 5.6 K`) from **infeasible corner shedding** (`-34 °C` `b2_fairbanks_m15k`, `-1.13%` MAE) without hacks or overfitting?
2. **Holdout Integrity:** After evaluating V2, V3, and V4 on `conf-15 + audit-18`, how serious is **holdout multiple-testing / adaptive-selection risk** if we run a 4th one-shot holdout for V5? Should we generate a **fresh untouched procedural unseen-building bank** alongside (or instead of) re-using `conf-15 + audit-18`?
3. **Exact Pre-Registered Kill Gates:** Specify the crispest pass/fail gates for V5 (DEV + Holdout) so there is zero ambiguity or waiver temptation.

### 4. Winning the `$15,000` OpenReview Paper Track (`Jan 15, 2027`)
Be brutally realistic about what NeurIPS competition paper reviewers actually reward:
1. **The `#757` Elephant in the Room:** Can a paper from a `0.0099–0.0100` (`~#700–#757`) team realistically win a `$15,000` Paper Track prize against Top-5 leaderboard teams? What **specific differentiation** makes reviewers rank a negative-results / methodology / benchmark-audit paper #1?
2. **Critique & Upgrade Our Working Thesis:** Currently *"Lag-Honest Oracles, Exact-Parity Falsification, and Accuracy-Induced Tail Inversion: What Actually Transfers in the Smart Buildings Challenge"* — covering (i) `0.000000%` NMBE parity vs detached surrogates, (ii) real-`sbsim` falsification of occupied AHU PWM & TOU pre-cooling, (iii) lag-honest occupancy oracle & `0.6/N_t` precision economics, (iv) accuracy-induced tail inversion (`FlowTret` unmasking latent 1-step bang-bang shutoff) + V5 fix, (v) ethical `ASHP > 180 kW` unbilled-heat audit + ASHRAE 62.1 min-OA ablation. What is **strongest**, what is **weakest**, and what **1–2 additional experiments** (cheap on DEV/GCE) would dramatically elevate the paper's impact?
3. **Recommended Paper Structure & Schedule (`Dec 19 -> Jan 14`).**

### 5. Top 3 Hidden Risks We Are Currently Underestimating
Flag the 3 highest-impact risks (technical, statistical, competition-rules, or paper-track) that our team could walk into over the next 27 days, with concrete mitigations.
````
