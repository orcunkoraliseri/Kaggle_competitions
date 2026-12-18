# Version 4 (`v8`) Post-Stage-4A.1 Wave 1 — Emergency Physics & Leaderboard-Gap IMP Evaluator Prompt

Copy the entire prompt inside the fenced block below and paste it directly into any external frontier LLM (`Claude Opus`, `Gemini Pro/Carbon`, `DeepSeek-R1/V4`, `ChatGPT o3/Pro`) or a repo-aware CLI agent (`Claude Code` / `Codex` opened inside `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`).

````text
You are an **Independent Principal Competition, Optimal-Control & Building-Energy-Modeling Auditor** conducting a focused, brutally honest **Post-Stage-4A.1 Forensic IMP Review** for **Version 4 (`v8`)** of the Kaggle *Smart Buildings Competition (NeurIPS 2026)* (`neurips-2026-smart-buildings`).

**Why We Are Convening This Review RIGHT NOW (`2026-12-17`, 29 days to `2027-01-15 23:59 UTC`):**
We followed your Pre-Design IMP advice and ran **Stage 4A** inside the **authentic `sbsim` simulator** *before* writing a single line of `src/sb_ctrl_v4/`:
- **Stage 4A.0 (`PASS 8/8`, `69,120` steps):** Achieved **`0.000000%` `NMBE_elec`**, **`0.000000%` `NMBE_gas`**, **`CV(RMSE) <= 0.00001%`**, and **`max|Δr_t| = 1.700e-08`** (`reports/v4_stage4a/tier1_summary.md`).
- **Stage 4A.1 Wave 1 (`88/88` full `8,640`-step episodes on detached GCE `c2d-highcpu-32`):** Completed cleanly (`reports/v4_stage4a/oracle_bound.md`, `.json`), followed by **`52` isolated local real-`sbsim` falsification rollouts** (`reports/v4_stage4a/wave1_forensic_autopsy.md`).

**THE SHOCKING EMPIRICAL PARADOX WE JUST UNCOVERED:**
Almost every major theoretical V4 pillar (`A2` occupied heating & cooling PWM, `A4` `1.0×` weights & `0 K` margins, `A3` Phoenix late pre-cool, `High T_hw = 348 K`) **FAILED OR SHRUNK TO `< 1.3%`** when tested honestly inside real `sbsim`, while our X-ray of locked V3 (`0.01000` Public LB, `Rank #757 / 1,156`) shows V3 is **already sitting at the physical actuator floors (`P_stat = 200 Pa`, `rec = 0.70`, `fight = 0`, `C_kink`, `35 °C`, `(2-r)` fan)** on Fairbanks, Phoenix, and Singapore — **YET `115` teams on Kaggle Public LB beat `0.00897` (`-10.3%`), `57` beat `0.00877` (`-12.3%`), and `#1` sits at `0.00814` (`-18.6%`)!!**

Your single overriding mission: **Solve the `0.01000 -> 0.00814` paradox strictly from `sbsim` source code & our verified real-`sbsim` evidence, tell us what actually bridges `-10%` to `-18.6%` legally (zero reward hacking!), and give us an exact go/no-go blueprint for Wave 1b + `src/sb_ctrl_v4/` + the `$15,000` NeurIPS 2026 Paper Track.**

---

## Dual-Mode Execution & Audit Rules (Non-Negotiable)

- **If you are a Repo-Aware CLI Agent (`Claude Code` / `Codex` in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`):**
  1. **Read-Only Audit ONLY:** Do **not** edit `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md`, or `data/raw/`. Write your report to `V4_POST_WAVE1_IMP_REVIEW_<MODEL>.md` in the workspace root (or print concisely in chat).
  2. **Zero Holdout Leakage & Zero Heavy Compute:** NEVER inspect or run `conf-15` (`building_train_{1,4,7}/*`) or `audit-18` (`building_audit_*`) or `reports/holdout/`; NEVER launch SSH/SLURM/GCE jobs; keep any local read-only verification scripts `< 45 s`.
  3. **Verify Directly Against Source & Artifacts:** Read `reports/v4_stage4a/{wave1_forensic_autopsy.md,tier1_summary.md,oracle_bound.md,v3_census.json}`, `src/sb_ctrl_v3/{switched_mpc_v7.py,observer_v3.py}`, `src/sb_ctrl/policies/switched_mpc.py`, and `data/raw/smart_buildings/smart_control/{simulator,reward,environment}/`. Cite exact file paths & line numbers.
- **If you are a Web / Chat LLM (no repo access):** Reason strictly from the verified real-`sbsim` dossier below and first-principles physics/MPC/simulator math. Do not invent unseen file paths or numbers.
- **Hard Ethics / Anti-Reward-Hacking Invariant:** NEVER recommend exploiting `air_source_heat_pump.py`'s `180 kW` unbilled-heat simulator bug (or any other simulator billing bug). However, **DO** analyze whether `#1 = 0.00814` on Kaggle LB might be affected by simulator/test-set artifacts vs genuine legal physics we missed!

---

## Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block (Always Enforce)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute run while Speed `32/32` user CPUs are full, use our proven cloud-detached GCE launcher (`scripts/v4_stage4a/run_waterfall_gce.py`, `c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via `tenj-nat-router`, GCS `gs://tenj-c9778841-staging/`, periodic sync, unconditional `EXIT` + 3h watchdog VM self-delete). **NEVER use laptop-tethered Colab CLI sessions** for unattended jobs (`0` active Colab sessions, `1,776.96 CU` preserved).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: sweep via detached GCE / `sbatch`, sync verified weights/configs back locally, package clean offline Kaggle notebooks (`<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

---

## Verified Real-`sbsim` Evidence Dossier (`2026-12-17`)

### 1. Where Locked V3 (`0.01000` LB) Actually Stands (`v3_census.json` + X-Ray)
- **Local vs LB Discrepancy:** V3 (`d08_g100_L5s2_253`, `code_hash = 238f96383688d7e3`) scores:
  - `tune-15` mean = **`0.005896`** | `tune_fast-6` mean = **`0.008589`** | `dev-29` (`tune-15 + train_proc-8 + v2_stress-6`) balanced MAE = **`0.012035`** (worst: `proc_shift/b8_fairbanks_m18k = 0.0472`, `proc_curtain/fairbanks_cold = 0.0352`, `v2_cold_heavy_m15k = 0.0343`, `proc_shift/b2_fairbanks_m15k = 0.0238 [>5K=3.17%, wK=8.06 K]`).
  - **Public LB = `0.01000`** (`Rank #757 / 1,156`), vs Published Round 1/2 papers: `EDITH = 0.00947`, `Shieh & Fu (v1y) = 0.00961`, `Rudra et al. = 0.00968` — and live LB `Top 10% = 0.00897`, `Top 5% = 0.00877`, `Top 1% = 0.00854`, **`#1 = 0.00814`**.
- **V3 Already Implements:** `g_peak` (`C_kink`) damper cap (`switched_mpc_v7.py:624-637`), `308.15 K` min-flow heating target (`g_req_35`), `(2 - r)` intake+exhaust fan cost (`L704`), `1.0×` EoD weight ramp, boiler afternoon drain (`enable_boiler_drain`), and 2-stage cold-latched holiday standby (`L5s2_253`).
- **V3 Exact Census on `tier1_8` (`8 × 8,640` steps, `0.000000%` parity):**

| Scenario | V3 MAE | Comfort | Occ E | `U_pre` | Tail | `T_dis<305K` | `C_kink` | `19:00` Tank MJ | ASHP `>180kW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `building_train_2/fairbanks_2` | 0.01050 | 6.0% | 63.2% | 29.3% | 1.5% | 41.2% | 14.9% | 1269 | 0 |
| `building_train_2/phoenix_6` | 0.00708 | 0.8% | 85.8% | 12.3% | 1.1% | 0.0% | 0.0% | 1113 | 0 |
| `building_train_5/denver_3` | 0.00361 | 7.9% | 81.8% | 10.1% | 0.2% | 44.0% | 9.7% | 780 | 0 |
| `building_train_5/singapore_4` | 0.00531 | 0.4% | 92.6% | 5.5% | 1.5% | 0.0% | 0.0% | 826 | 0 |
| `building_train_8/atlanta_1` | 0.00420 | 2.3% | 61.8% | 32.4% | 3.6% | 51.5% | 6.5% | 804 | 0 |
| `building_train_8/fairbanks_8` | 0.02084 | 1.6% | 64.6% | 32.4% | 1.4% | 31.0% | 3.7% | 1638 | 0 |
| `v2_stress/v2_ashp_atlanta` | 0.00271 | 2.5% | 69.4% | 24.7% | 3.3% | 52.3% | 6.9% | 0 | 59 (`344 kW`) |
| `v2_stress/v2_ashp_fairbanks` | 0.01527 | 1.0% | 74.9% | 22.6% | 1.6% | 32.1% | 4.0% | 0 | 755 (`722 kW`) |

- **2-Day Actuator X-Ray of `L0_V3`:**
  - `fairbanks_8`: `OCC` `gas=63.7 kW, ac=0, fan=1.0 kW`; `PRE` (`37` steps = `3.1 h`) `gas=130.6 kW, fan=1.6 kW`; `P_stat med/p90 = 200/200 Pa`; `rec = 0.70`; `SAT = 305 K`; `Damper med = 0.10 (57.8% <= 0.12)`; `T_air med = 294.22 K`; `fight = 0`.
  - `phoenix_6`: `OCC` `ac=70.3 kW, fan=3.7 kW`; `PRE` (`37` steps = `3.1 h`) `ac=55.2 kW, fan=3.8 kW`; `P_stat med/p90 = 200/200 Pa`; `rec = 0.70`; `SAT = 285 K`; `Damper med = 0.20 (23.9% <= 0.12)`; `T_air med = 296.83 K` (`0.32 K` below `297.15 K`!); `fight = 0`.
  - `singapore_4`: `OCC` `ac=38.2 kW, fan=2.4 kW`; `PRE` (`10` steps) `ac=16.6 kW`; `P_stat = 200 Pa`; `rec = 0.70`; `SAT = 285 K`; `Damper med = 0.15 (32.3% <= 0.12)`; `T_air med = 296.81 K`; `fight = 0`.

### 2. Everything We Just Measured in Real `sbsim` (Wave 1 `88/88` + `52` Isolated Rollouts)
1. **Occupied Heating AHU Duty-Cycling (`A2` PWM) — FALSIFIED in Real `sbsim`:**
   - Forced staggered `1 ON / 1 OFF` on `atlanta_1` (achieving genuine `O_off = 49.4%`):
     - `+0.35 K` charge: `gas` dropped `-2.7%` (`9672 -> 9412 W`) ONLY because rooms froze (`P` blew up `50×`: `-0.00008 -> -0.00405`, `MAE +98%`).
     - `+0.60 K` charge: `gas` ALREADY ROSE **`+3.0%` (`9672 -> 9962 W`)**, `E+C` ROSE **`+2.1%`**, and `P` STILL blew up **`39×`** (`-0.00310`)! Notice ON-step fan power jumped (`253 W * 2 = 506 W` vs `303 W` continuous) because uniform charging + `5 W/m²K` slab sink + `308.15 K` ceiling forced `P_stat > 200 Pa` on the ON step!
     - Strictly `200 Pa`-capped `(1,1)` / `(1,2)` PWM only achieved `TRUE_Ooff = 5.0%–7.0%` (asynchronous interior zones hitting `zhi` or cold zones hitting `zlo` vetoed `93%` of OFF steps!) and regressed **`+8.0%..+13.0%`**.
2. **Occupied Cooling AHU PWM (`singapore_4`):** `CoolPWM_1_1` / `1_2` regressed **`+9.12%..+9.18%`** (`O_off = 0%`).
3. **Frontier `1.0×` Weights & `0.00 K` Margins (`A4`):** `atlanta_1` regressed `+0.10%` (`m04`) to `+2.73%` (`1.2×/m00`); `phoenix_6` `CoolMargin_00_noAD` regressed `+3.56%` (`P 3.8×` worse).
4. **Morning Start-Late (`A3`):**
   - `atlanta_1` (keeping V3's convex ramp): `0.65x = +0.15%`, `0.45x = +1.38%`, `0.30x = +2.59%` (`gas` only `-1.0%`, `P 2.5×` worse).
   - `phoenix_6` cooling (`0.35x`): `+5.16%`.
   - **`fairbanks_8` (`40%` of score!):** **`0.75x = -0.77%`, `0.55x = -1.27%` (`0 >5K`, `-839 W` gas!), `0.35x = -0.38%`, `0.20x = +0.78%`** — real convex optimum at `~0.55x`!
5. **High `T_hw = 348 K` (`fairbanks_2/8`):** `+0.12%` / `+0.80%` (V3 `_solve_kkt_hws` is already near-optimal).
6. **Boiler Tank Drain & Hygiene (`L1a` on `tune_fast-6`):** **`6/6` wins, `-0.21%` mean** (`-0.07%` to `-0.40%`), confirming Claude Opus's `< 0.3%` estimate.
7. **Omniscient Empty-Room Control (`L1b_OmniDep`) — MASSIVE VERIFIED ORACLE CEILING (`8/8` wins):**
   - Full 30-day delta vs `L1`: **`atlanta_1 -7.78%`**, **`denver_3 -6.58%`**, **`fairbanks_2 -3.24%`**, **`fairbanks_8 -3.15%`**, **`phoenix_6 -1.60%`**, `singapore_4 -0.60%`, **`v2_ashp_atlanta -13.64%`**.
   - Isolated 5-day decomposition on `atlanta_1`: **`OmniDep_Full = -6.55%`** = **`AM_only (06–12) -3.85%`** + **`PM_only (12–19) -2.74%`**, while **`AHU_only = -0.23%`** (`96%` of the gain is per-zone damper/reheat release, NOT whole-AHU shutoff!).
8. **Exact `70 W` Tomography Timing Discovered — Yet Causal Closed-Loop Still Hit `0.6 / N_t` Cliff:**
   - **Verified exact lag in `sbsim`:** `obs[k][NUM_OCCUPANTS]` updates at `lag = +1` (`284/284 = 100%`), while `obs[k+1][T_z]` carries the `±70 W` thermal step driven by `act[k-1]` (`+52.3 W / -49.8 W` median vs **`6.09 W` noise MAD = `8.6×` SNR**, raw Top-1 departure `77.4%`, arrival `66.3%`).
   - **Yet closed-loop failed even at `99.2%` precision:** On `atlanta_1` & `fairbanks_8` (`zone_assignment = 2` people/room + `12%` all-day absentees!), a lag-aligned post-`13:00` `ΔN = -1` tracker with 2-step rebound veto achieved `96.3%` prec / `12.5%` rec on `atlanta_1` (`+7.76%` MAE!) and **`99.2%` prec / `11.4%` rec on `fairbanks_8` (`+0.35%` MAE!)** — because even `0.8%` false-empty rate under `-2.0 K` hard pad costs more in `0.6 / N_t` comfort penalty than `11%` recall saves in gas!
9. **MASSIVE HIDDEN-TEST TRANSFER LEAK DISCOVERED IN V3 (`floor_plan = None` / `NoFP`):**
   - Stripping `floor_plan` and `zone_map` from `building_meta_data` degraded `L0_V3` by **`+10.41%` on `atlanta_1` (`P 5.7×` worse!)**, **`+3.72%` on `fairbanks_8` (`P 4.6×` worse!)**, and **`+2.70%` on `denver_3`**!
10. **ASHP `180 kW` Bug Exposure:** Under normal `L0_V3`, `v2_ashp_fairbanks` hits `755` steps `> 180 kW` (up to `722 kW`!), so a naive hard `165 kW` clamp froze the building (`+190.45%`, `wK = 13.81 K`).

---

## Required Forensic Audit Deliverables (Answer Every Question Strictly & Quantitatively)

1. **SOLVE THE `0.01000 -> 0.00814` PARADOX (Most Important Question!):**
   - Inspect `data/raw/smart_buildings/smart_control/` AND `src/sb_ctrl_v3/switched_mpc_v7.py` + `src/sb_ctrl/policies/switched_mpc.py` line by line.
   - Given that `L0_V3` is ALREADY at `200 Pa / rec=0.70 / d=0.10 / fight=0 / T_air=294.22K` on Fairbanks-8 and `200 Pa / rec=0.70 / SAT=285K / fight=0` on Phoenix-6/Singapore-4, **HOW can ANY strictly legal controller beat `L0_V3 = 0.01000` by `-10.3%` (`0.00897`, Top 10%) to `-18.6%` (`0.00814`, `#1`)?**
   - Break down explicitly how much of the `0.01000 -> 0.00814` gap comes from each of these buckets (with exact physics/code proofs, not hand-waving!):
     - **(a) Unseen-building / hidden-test transfer failures in V3** (e.g., `NoFP +10.4%`, `train_proc` / `v2_stress` observer mismatch, non-standard schedules, multi-zone VAVs, holidays, `PR #3` flow-weighted `T_ret` missing inside `switched_mpc_v7.py`'s `_evaluate_all_ahus_v3`, `header_resistance` missing in V3's reheat inversion, etc.).
     - **(b) True `O_off > 0` occupied duty-cycling — IS IT COMPLETELY DEAD, OR DID WE TEST THE WRONG REGIME?** Specifically: why did `Strict50_0.60` raise `gas` by `+3.0%`? Is there a **strictly `200 Pa` mild-part-load / zero-charge / drift-only regime** (or exact `H = 4..8` real-PDE optimal switching) where `O_off > 0` STILL genuinely beats `L0_V3` in real `sbsim`, OR should we permanently **KILL** occupied AHU PWM?
     - **(c) Per-zone empty-room tomography (`OmniDep = -3.2%..-7.8%`!):** How exactly did Rudra et al. (`arXiv:2611.35718` Table 14) get **`-3.7%` across `48/48` scenarios at `0.1%` FPR & `82.5%` recall** despite `zone_assignment = 2` and `12%` all-day absentees? Give the exact algorithmic fix to turn our `99.2%` prec / `11%` rec tracker into a **positive `-2.5%..-4.5%` causal winner** (e.g., 5-step matched filter `[-1.08, +0.47, +0.24, +0.12, +0.08]`, continuous Bayes comfort-weight scaling `w_z = 0.6 * E[n_z / N_t]` instead of hard `-2.0 K` cliff, morning arrival tracking, etc.) — OR tell us honestly if it cannot safely clear `>= +2%` without overfitting!
     - **(d) Any UNDISCOVERED legal actuator/physics lever in `sbsim`** that neither V3 nor our Stage 4A experiments touched yet (e.g., SAT optimization `285..295 K` + economizer blending in cooling/shoulder, true multi-step `H = 24..48` morning trajectory optimization beyond uniform `0.55x` scaling, pre-dawn night-flush integrated *before* V3's pre-cool trigger, return-plenum heat redistribution, cooling `T_air = 296.81 -> 297.08 K` via tighter prediction error `σ`, etc.).
     - **(e) Leaderboard artifact reality check:** Could `#1 = 0.00814` (and `Top 1% = 0.00854`) reflect Round 2 hidden-test climate/building mix (e.g., many blind/mild/holiday/cooling/ASHP buildings) or exploits we must NOT touch (`180 kW` ASHP bug, etc.)? What is the **TRUE legal, zero-exploit Public LB floor** achievable from `L0_V3 = 0.01000`?

2. **EXACT GO / NO-GO VERDICT & WAVE 1b EXPERIMENT DESIGN (`<= 1` Detached GCE Run, ~35 min):**
   - Verdict: **`TARGET_SUB_0090_CLEAN_ARCHITECTURE`** vs **`TARGET_0092_0094_ROBUST_TRANSFER_PLUS_TOMOGRAPHY`** vs **`MAJOR_PIVOT_REQUIRED`**.
   - Give the exact **`8–10` isolated rungs** we should run in **Stage 4A.1 Wave 1b** (on `tier1_8` + `NoFP` stress copies!) to verify every surviving lever cleanly with **zero cross-contamination** before coding `src/sb_ctrl_v4/`.

3. **`src/sb_ctrl_v4/` ARCHITECTURE & `$15,000` NEURIPS 2026 PAPER TRACK SYNERGY (`Dec 18 -> Jan 15`):**
   - Specify the exact minimal, bulletproof `src/sb_ctrl_v4/` architecture (Slot A + Slot B) AND how our real-`sbsim` falsification results (0.000000% Tier-1 parity, slab-sink falsification of occupied PWM, exact `lag = +1/+2` `70 W` tomography discovery, `+10.4%` `NoFP` transfer gap, `722 kW` ASHP `180 kW` unbilled-heat audit) anchor a winning **\$15,000 NeurIPS 2026 SB26 Paper Track** submission by `Jan 14, 2027`.
````
