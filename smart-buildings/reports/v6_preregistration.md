# V6 (`v10_pure_physics_mpc`) Pre-Registration — Final Owner-Authorized Improvement Cycle (`Dec 20 -> Dec 22`)

- **Frozen Prior to Stage 6A DEV Sweep & Any Holdout Touch:** `2026-12-20 00:55 UTC` (`0` policy steps executed on `fresh_v6-24`).
- **Owner Authorization:** Following Stage 5B `NO_V5_SUBMISSION` (`2026-12-20 00:30 UTC`), the competition owner explicitly authorized **one final architectural improvement cycle** (V6) targeting a genuine multi-percent pure-physics leap before pivoting 100% to the Round 2 OpenReview Paper Track (`$10,000` across 12 slots, due `2027-01-15 23:59 UTC`).
- **Hard Time-Box & Zero-Waiver Stop:**
  - **Stage 6A DEV Completion Gate:** **`2026-12-22 12:00 UTC`**.
  - **Stage 6B Holdout & Submission Hard Stop:** **`2026-12-22 23:59 UTC`**.
  - **Zero Waivers, Zero Post-Holdout Edits, Zero V7:** If V6 fails ANY gate (`D1–D6`, `F1a–F1d`, or `G1–G6`) or misses the clock, permanently lock **`{V3 59971136, V2 59272988}`** and switch 100% to the Round 2 Paper Track (`Dec 23 – Jan 14`).

---

## 1. Immutable Cryptographic Locks

- **Frozen Prior Controller Packages (100% Immutable — Zero Edits):**
  - `src/sb_ctrl/` (`V2`, Kaggle Ref `59272988`, LB `0.01013`): `2992711848bcfa11`
  - `src/sb_ctrl_v3/` (`V3`, Kaggle Ref `59971136`, LB `0.01000`): `238f96383688d7e3`
  - `src/sb_ctrl_v4/` (`V4`, `NO_V4_SUBMISSION`): `d5418871dc2730fc`
  - `src/sb_ctrl_v5/` (`V5`, `NO_V5_SUBMISSION`): `ef36608fea4efe6a`
- **Locked V6 Package (`src/sb_ctrl_v6/`, AST-Clean, Zero Simulator Imports):**
  - **`V6_HASH`:** `a901d6ad684a4d08`
- **Pristine Zero-Touch Fresh Holdout Bank (`fresh_v6-24`):**
  - Generator: `scripts/v6/build_fresh_v6_holdout.py` (`env.reset()` check only — **`0` policy steps executed**).
  - Composition: `6` brand-new unseen procedural buildings (`building_fresh_v6_1..6`, seeds `20101..20601`, `4–8` AHUs, `27–66` zones, all 4 constructions) × `4` unused 2023 30-day weather windows/shifts (100% disjoint from `fresh_v5-24`) = **`24` unseen episodes**.
  - **`bank_sha256`:** `e2c9bdc7aad61a8b0ca3778b92fc32553b1dc60f41dceb43b2736078e504c1f6` (`reports/fresh_v6_holdout_sha256.json`)
  - **`folds_csv_sha256`:** `338e4ee0cad8701973b4c3ae0cfed0a074fb00a7aae99f788815afc2fb68ce5d` (`reports/fresh_v6_holdout_folds.csv`)
  - Hard-blocked in `scripts/v4_stage4a/scenarios.py` (`assert_scenarios_safe`) and `scripts/v6/run_v6_dev_gce.py`.

---

## 2. Pure-Physics V6 Architecture (`src/sb_ctrl_v6/`, Strictly `<= 3` DEV Candidates)

Zero per-zone occupancy tomography / guessing — 100% building-physics and supervisory control upgrades:
1. **Bellman-Consistent Multi-Step Comfort Pricing + $C^1$ Cliff Barrier:** Replaces 1-step myopic comfort pricing with multi-step shadow weight (`30,000 W/K`) plus quadratic barrier past `3.5 K` (`60,000 W/K^2`) so feasible operating points never breach the `5.0 K` cliff.
2. **Dense Joint `(P, SAT, Rec)` Vectorized Dispatch + Zero-Floor Pump & Demand-Following Boiler/ASHP HWS:** Evaluates full `20 bar` coil capacity during AHU selection, eliminates the artificial `1.0 bar` pump differential-pressure floor, holds boiler at low standby-loss targets (`320 K` active / `313.5 K` idle cold, boosting to `350 K` only when `dp > 9 bar`), and preserves native zero-false-positive ASHP detection (`T_hw = t_hw_max`, `ew = COP(T_out)`).
3. **Self-Tuning Morning Preconditioning Lead Integrator:** Split weekday vs post-weekend Monday arrival-error integrators with saturation anti-windup, diurnal OAT forecast factor, smooth linear preconditioning ramp, and per-AHU cold-weather gating.
4. **Delay-Compensated Graph-2R2C Observer + NoFP Coupled-Slab Invariant:** Shared-wall neighbor conduction from `zone_map`, online `gain = dt / C_air` and occupied `mode_step` learning, plus inverse `G_mass ∝ 1 / gain` scaling when floor plans are absent.
5. **Gated Free Night Flush + Climate-Regime Adaptation + Clean Empty-Building Confirmation:** Free `200 Pa` / `0%` recirc night pre-cooling after cooling days and clean 24-hour warm/cold regime confirmation.

### Strictly Three Pre-Registered Stage 6A Candidates
- **`V6a_Physics`:** Standard `9×10×4` grid, building-level split weekday/Monday lead integrator, `last_flow` return air.
- **`V6b_PerAhuLead`:** `V6a_Physics` + per-AHU independent lead integrators + 1-step fixed-point `FlowTret`.
- **`V6c_FineGrid`:** `V6a_Physics` + denser `12×12×5` operating-point grid + 1-step fixed-point `FlowTret`.

---

## 3. Stage 6A — DEV Kill Gates & Single-Winner Selection (`dev_29 + nofp_6`, `35` Scenarios)

All Stage 6A runs execute on detached GCE `c2d-highcpu-32` with zero holdout files in the bundle. A candidate passes Stage 6A **ONLY if ALL 6 gates (`D1–D6`) pass**:

| ID | Scope | Mandatory Pass Threshold (Zero Waiver) |
|---|---|---|
| **`D1`** | `proc_shift/b2_fairbanks_m15k` | `gt5k_steps <= 65` (beating V3 `99` & matching V5a) **AND** `mae <= 0.023500` |
| **`D2`** | All `35` DEV + `nofp_6` | Every scenario `V6_gt5k <= V3_gt5k`; zero new `>5K` breaches (`V3_wK < 5.00` and `V6_wK >= 5.00`); `nofp_6` `0.000% >5K` (`max wK <= 5.00 K`) |
| **`D3`** | `tune_15`, `dev_29`, `nofp_6` MAE | `tune_15 <= -3.00%` (`>= 14/15` wins); `dev_29 <= -2.50%` (`>= 26/29` wins); `nofp_6 <= -1.00%` (`>= 5/6` wins) |
| **`D4`** | ASHP parity | Improves over V3 on **both** `v2_stress/v2_ashp_atlanta` and `v2_stress/v2_ashp_fairbanks` |
| **`D5`** | Inference latency | Mean `pol_ms <= 5.0 ms` across `dev_29` |
| **`D6`** | Hygiene & immutability | Frozen `V2/V3/V4/V5` hashes intact, AST clean, `tests/test_sb_ctrl_v6.py` PASS |

- **Single-Winner Selection:** Select the **ONE** candidate passing all `D1–D6` with the lowest `dev_29` mean MAE (tie-breaker: lowest `dev_29` max `wK`).

---

## 4. Stage 6B — One-Shot Dual Holdout Protocol (`fresh_v6-24` + `conf-15 + audit-18`)

- **Execution:** Run the **single** Stage 6A winner alongside frozen `V3_Anchor` on `fresh_v6-24` (`2 × 24 = 48` tasks) AND the single V6 winner on longitudinal `conf-15 + audit-18` (`33` tasks, 5th touch, paired against locked Stage 3E V3 reference) in **one** Speed HPC array (`81` tasks, `<= 32` CPUs).
- **Mandatory Pass Gates (V6 promotes ONLY if ALL `F1a–F1d` AND ALL `G1–G6` pass, zero waivers):**

| ID | Bank | Mandatory Pass Threshold (Zero Waiver) |
|---|---|---|
| **`F1a`** | `fresh_v6-24` (`k = 1` primary) | Pooled mean MAE improves `>= 2.00%` vs V3 **AND** `>= 18/24` wins vs V3 |
| **`F1b`** | `fresh_v6-24` tail (`24/24`) | On every scenario, `V6_gt5k <= V3_gt5k` **AND** zero new `>5K` breaches |
| **`F1c`** | `fresh_v6-24` peak (`24/24`) | On every scenario where `V3_wK < 5.00 K`, `V6_wK <= max(3.50 K, V3_wK + 0.50 K)` **AND** `V6_wK <= 5.00 K` |
| **`F1d`** | `fresh_v6-24` latency | Mean `pol_ms <= 5.0 ms` |
| **`G1`** | `conf-15` (unchanged) | Mean `<= 0.007911` **AND** `>= 9/15` wins vs V3 |
| **`G2`** | `audit-18` (unchanged) | Mean `<= 0.006218` **AND** `>= 11/18` wins vs V3 |
| **`G3`** | `pooled-33` (unchanged) | Mean improves `>= 0.25%` vs V3 (`<= 0.006970`) **AND** `>= 22/33` wins vs V3 |
| **`G4`** | `pooled-33` `>5K` (unchanged) | `pct_occ_steps_gt5k == 0.000%` on **all `33/33`** scenarios |
| **`G5`** | `pooled-33` peak (unchanged) | On **all `33/33`** scenarios, `worst_k <= max(3.50 K, V3_worst_k + 0.50 K)` **AND** `worst_k <= 5.00 K` |
| **`G6`** | `pooled-33` latency (unchanged) | Mean `pol_ms <= 5.0 ms` |

- **Promotion Rule:** ALL PASS -> package isolated `submissions/sub_v6_slotA_pure_physics_mpc.{py,ipynb}`, verify full `8,641`-step Boiler + ASHP gateway parity, submit **once** to Kaggle -> lock **`{V6 Slot A, Locked V3 59971136}`**, then pivot 100% to Round 2 Paper Track. ANY FAIL -> immediately lock **`{Locked V3 59971136, Locked V2 59272988}`** and pivot 100% to Round 2 Paper Track.

---

## 5. Mandatory Speed HPC Rules & Detached Cloud Compute Compliance

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, `building_fresh_*`, `fresh_v5_holdout`, and `fresh_v6_holdout`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

---

## 6. Pre-Holdout Stage 6A Round 2 Amendment (`2026-12-20 07:24 UTC`)

- **Round 1 Result (`V6_HASH=a901d6ad684a4d08`, preserved at `reports/v6_stage6a/`):** `105/105` completed on detached GCE (`2026-12-20T01:45:36Z`, zero VMs left). All three candidates failed `D1` and `D3` solely due to extreme cold-weather regressions (`b8_fairbanks_m18k +2.63%`, `b2_fairbanks_m15k +1.94%`, `v2_cold_heavy_m15k +2.97%`, `fairbanks_m15k +0.94%`), while `V6b_PerAhuLead` achieved `tune_15 -4.26% (15/15)` and `nofp_6 -4.35% (6/6, 0.000% >5K)`.
- **Controlled 7-Day DEV Root-Cause Diagnosis (`2,016` steps):** Disabling `enable_polar_freeze_guard` (which heated empty buildings below `255.15 K` / `-18°C` to `c_lo - 15 K` all night and weekend) cut `b8_fairbanks_m18k` loss by `-15.07%` and `v2_cold_heavy_m15k` by `-1.31%`, matching `OptSplitV4_ReleaseOff` within `0.01%` on all three probed cold scenarios (`v2_cold_heavy_m15k`, `b8_fairbanks_m18k`, `v2_light_steel_minn`). Neighbor conduction and the quadratic cliff barrier had negligible (`~0.00%`) effect.
- **Zero-Holdout Hygiene:** `0` policy steps executed on `fresh_v6-24`, `conf-15`, or `audit-18`.
- **Single-Factor Code Change (`V6_HASH=60f0de01bc6de94a`):** Changed default `enable_polar_freeze_guard` from `True` to `False` in `src/sb_ctrl_v6/{__init__.py,lead_tuner_v6.py,switched_mpc_v10.py}` (`tests/test_sb_ctrl_v6.py` PASS; frozen `V2/V3/V4/V5` hashes untouched).
- **Round 2 Run (`sb_v6_stage6a_r2`):** Evaluates `{V6a_Physics, V6b_PerAhuLead}` (`70` DEV episodes; `V6c_FineGrid` dropped after failing `D2` in `atlanta_1` NoFP and `D5` at `5.17 ms`) on detached GCE (`gs://tenj-c9778841-staging/sb_v6_stage6a_r2/`). **All pre-registered gates (`D1–D6`, `F1a–F1d`, `G1–G6`) and deadlines (`2026-12-22 12:00 UTC` / `23:59 UTC`) remain 100% unchanged (zero waivers).**

---

## 7. Pre-Holdout Stage 6A Round 3 Amendment (`2026-12-20 15:13 UTC`)

- **Round 2 Result (`V6_HASH=60f0de01bc6de94a`, preserved at `reports/v6_stage6a_r2/`):** `70/70` completed on detached GCE (`2026-12-20T08:00:02Z`, zero VMs left). Both `V6a_Physics` (`dev_29 -4.76%, 29/29`, `tune_15 -4.47%, 15/15`, `nofp_6 -5.01%, 6/6`, `pol_ms 2.49`) and `V6b_PerAhuLead` (`dev_29 -5.09%, 29/29`, `tune_15 -4.83%, 15/15`, `nofp_6 -5.29%, 6/6`, `pol_ms 3.51`) passed `D1`, `D3`, `D4`, `D5`, and `D6` by wide margins (`b2_fairbanks_m15k`: `28 <= 65` `>5K` steps, MAE `0.021335 <= 0.023500`), failing ONLY `D2` by `0.04–0.05 K` (`2` steps `>5K`: `5.039 K` / `5.048 K` vs `5.000 K`) on a single scenario (`nofp/building_train_2/fairbanks_2`).
- **Controlled 3.5-Day DEV Root-Cause Diagnosis (`1,008` steps):** Both `>5K` steps occurred at `step 287` (Mon 06:00, `room_26`, true area `259.4 m^2`, `5.002–5.005 K`) and `step 575` (Tue 06:00, `room_84`, true area `276.3 m^2`, `5.039–5.048 K`). When floor plans were absent, `ObserverV6` initialized room areas to `88.0 m^2` (instead of `120.0 m^2`), under-estimating early morning preheat coil load for large rooms so pump `dp` stayed below the `9.0 bar` boiler-boost trigger (`8.62 bar` vs `11.48 bar`), delaying the `350 K` boiler slew by ~15–20 minutes (`t_hw_obs = 345.0 K` at 06:00 arrival vs `350.0 K`). Raising the NoFP fallback area default to `120.0 m^2` (retaining `nofp_coupled_slab=True`) eliminated both breaches (`V6a`: `5.039 -> 4.715 K`, `0 >5K`, MAE `0.021062 -> 0.021026`; `V6b`: `5.048 -> 4.714 K`, `0 >5K`, MAE `0.021046 -> 0.021005`) while having **zero** effect on any scenario with a floor plan.
- **Zero-Holdout Hygiene:** `0` policy steps executed on `fresh_v6-24`, `conf-15`, or `audit-18`.
- **Single-Factor Code Change (`V6_HASH=074d6bede30ca821`):** Raised `DEFAULT_NOFP_AREA_M2` from `88.0` to `120.0` (and aligned the variable-`q_max` heuristic coefficient to `0.5 * DEFAULT_NOFP_AREA_M2`) in `src/sb_ctrl_v6/observer_v6.py` (`tests/test_sb_ctrl_v6.py` PASS; frozen `V2/V3/V4/V5` hashes untouched).
- **Round 3 Run (`sb_v6_stage6a_r3`):** Evaluates `{V6a_Physics, V6b_PerAhuLead}` (`70` DEV episodes) on detached GCE (`gs://tenj-c9778841-staging/sb_v6_stage6a_r3/`). **All pre-registered gates (`D1–D6`, `F1a–F1d`, `G1–G6`) and deadlines (`2026-12-22 12:00 UTC` / `23:59 UTC`) remain 100% unchanged (zero waivers).**
