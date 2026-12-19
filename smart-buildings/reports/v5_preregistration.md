# V5 (`v9_bellman_defer_mpc`) Pre-Registration — Time-Boxed Plan `A'` (`Dec 19 -> Dec 22`)

- **Committed Strictly Prior to Any V5 Code or Evaluation:** `2026-12-19 19:05 UTC` (zero files exist under `src/sb_ctrl_v5/`, zero policy steps have been executed on `fresh_v5-24`).
- **Competition:** NeurIPS 2026 Smart Buildings (`neurips-2026-smart-buildings`), Entry/Merger `2027-01-03 23:59 UTC`, Final Code & Round 2 Paper Track (`$10,000` across 12 slots on OpenReview) deadline `2027-01-15 23:59 UTC`.
- **Hard Time-Box & Kill Switch:**
  - **Stage 5A DEV Completion Gate:** **`2026-12-22 12:00 UTC`** (if `D1–D6` are not evaluated and passed by then, abort V5 immediately).
  - **Stage 5B Holdout & Submission Hard Stop:** **`2026-12-22 23:59 UTC`**.
  - **Zero Waivers, Zero Post-Holdout Edits, Zero V6:** If V5 fails ANY gate (`D1–D6`, `F1a–F1d`, or `G1–G6`) or misses the clock, permanently lock **`{V3 59971136, V2 59272988}`** and pivot 100% to the Round 2 OpenReview Paper Track (`Dec 23 – Jan 14`).

---

## 1. Immutable Cryptographic Locks (Pre-Code Attestation)

- **Frozen Controller Packages (100% Immutable — Zero Edits Allowed):**
  - `src/sb_ctrl/` (`V2`): `2992711848bcfa11`
  - `src/sb_ctrl_v3/` (`V3`, Kaggle Ref `59971136`, Public LB `0.01000`): `238f96383688d7e3`
  - `src/sb_ctrl_v4/` (`V4`, rejected Stage 4D `NO_V4_SUBMISSION`): `d5418871dc2730fc`
- **Pristine Zero-Touch Fresh Holdout Bank (`fresh_v5-24`):**
  - Generator: `scripts/v5/build_fresh_v5_holdout.py` (`env.reset()` load check only — **`0` policy steps executed**).
  - Composition: `6` brand-new unseen procedural buildings (`building_fresh_1..6`, seeds `10103, 10201, 10301, 10401, 10501, 10603`, `4–8` AHUs, `22–70` zones, stratified across all 4 constructions `curtain_wall`, `heavy_masonry`, `light_steel_frame`, `medium_concrete`) × `4` unused 30-day weather windows / cold-hot shifts (`12` cold/cold-tail, `6` swing/shoulder, `6` hot/humid) = **`24` unseen episodes**.
  - `reports/fresh_v5_holdout_sha256.json` **`bank_sha256`:** `e55ec57125d1fe53e95dfab2a5c1bdcba2d44b106940611f2f0b21717aa76c95`
  - `reports/fresh_v5_holdout_folds.csv` **`folds_csv_sha256`:** `a75be91a8d0a766271c7f6d9c6ed2d6ff2ac77b82d39be308c915a0d821bece1`
- **Zero-Leakage Enforcement:**
  - `scripts/v4_stage4a/scenarios.py` (`assert_scenarios_safe`) hard-rejects `FORBIDDEN_TIERS = {"conf", "audit", "fresh_holdout"}` and `FORBIDDEN_PREFIXES` (`building_train_{1,4,7}/`, `building_audit_`, `building_fresh_`, `fresh_v5_holdout`).
  - No `conf-15`, `audit-18`, or `fresh_v5-24` scenario is ever uploaded to GCE/GCS; Stage 5B runs exclusively on institutional Speed HPC (`o_iseri@speed.encs.concordia.ca`).

---

## 2. Motivation & Surgical Scope (`src/sb_ctrl_v5/`, Strictly `<= 2` DEV Candidates)

Stage 4C/4D and `reports/v4_coldtail_diag/ROOT_CAUSE.md` + 5-model IMP source audit established:
1. Removing V3's `+1.39 K` area-weighted `T_ret` bias via exact `FlowTret` exposed a latent **myopic 1-step (`H=1`, `lambda_m == 0.0`, dead `lam_rht_rec == lam_rht`) `ON <-> OFF` switching instability**, amplified by (a) a stale pre-`FlowTret` `heat_m` mask at `switched_mpc_v8.py:512-573` and (b) `sbsim`'s non-convex $C^0$ comfort slope drop at `dev = 5.0 K` (`0.20 -> 0.00 / K` in `base_setpoint_energy_carbon_reward.py:109-116`).
2. Only **two** clean, principled candidates are permitted in `src/sb_ctrl_v5/` (subclassing frozen `SwitchedMPCV8Policy`, with bit-exact V4 fallback when V5 flags are `False`):

### Candidate 1: `V5a_BellmanDefer` (`fix_stale_heat_m=True`, `enable_bellman_defer_guard=True`, `enable_jensen_uncertainty=False`)
1. **Post-`FlowTret` `heat_m` Consistency Fix:** Re-evaluate zone heating eligibility after `t_ret_ck` and `zv_tsa` update (`switched_mpc_v8.py:557-573`) so healthy sibling zones cooled by a low-temperature corner zone receive exact reheat rather than staying masked at `reheat_0 = 0.0`.
2. **Symmetric Cold & Hot 1-Step Bellman Deferment Switch Guard (`H1'`):**
   - **Trigger:** Fires **only** when `is_active_occ` (or preconditioning), `best_c[k] == 0`, a valid ON candidate `best_on[k] = 1 + argmin(total_loss_ck[1:, k])` exists, and any zone on AHU `k` has OFF-row comfort deficit `max(zlo_b - ta[0], ta[0] - zhi_b) > 0.30 K` (symmetric for **both cold and hot** deficits). Whenever not triggered, candidate selection is bit-identical to V4 (modulo the `heat_m` fix).
   - **Rollout (`H = min(12, n_left)` steps, vectorized over `(2, V)`):** Compares two closed-loop `Graph-2R2C` trajectories:
     - `Row 0 (Delay-1-Step)`: `[OFF at h=0, closed-loop best_on for h=1..H-1]`
     - `Row 1 (Act-Now)`: `[best_on at h=0, closed-loop best_on for h=1..H-1]`
     re-solving VAV damper, exact `FlowTret`, and capacity-capped reheat (`<= 308.15 K`, `<= cw_max`) at each step `h = 1..H-1`, charging **exact `1.0x` true marginal energy prices (`lam_e_raw`, `lam_rht_raw`)** at all `h = 0..H-1`, and weighting comfort regret by **forecast occupancy `occ_w_h`** (accounting for known arrival `[6, 12)` and departure `[13, 19)` hazards).
   - **$C^1$-Feasible Tail Separation:** Evaluates comfort inside the guard using $C^1$-tangent-convexified shortfall $\tilde{s}(\delta) = \delta/5 + \max(0, (\delta - 5)/5)^2$ **iff** Row 1 (`Act-Now`) stays `5 K`-feasible (`max_dev_on_H <= 4.95 K`), and exact `sbsim` `_regret_vec` otherwise (preventing avoidable `>5 K` excursions across the `[5.0, 7.5] K` concave pocket without blindly locking parasitic reheat ON during capacity-saturated `-34 °C` corners).
   - **Decision:** Override `best_c[k] = best_on[k]` iff `J_run(k) < J_defer(k)`.

### Candidate 2: `V5b_BellmanJensen` (`fix_stale_heat_m=True`, `enable_bellman_defer_guard=True`, `enable_jensen_uncertainty=True`)
- Exact `V5a_BellmanDefer`, **plus** zero-parameter closed-form **Gaussian Jensen expectation** $\mathbb{E}[\tilde{s}(\delta + \varepsilon_h)]$ inside the Bellman guard using the observer's existing `_sigma_innov` ($\sigma_h = \sigma_{\text{innov}}[z]\sqrt{h+1}$, clipped `[0.03, 0.25] K`, zero tuned magic thresholds):
  - Linear term: $\frac{1}{5}(\delta\,\Phi(\delta/\sigma_h) + \sigma_h\,\phi(\delta/\sigma_h))$
  - Quadratic excess past $5\text{ K}$ ($\mu = \delta - 5$): $\frac{1}{25}((\mu^2 + \sigma_h^2)\,\Phi(\mu/\sigma_h) + \mu\sigma_h\,\phi(\mu/\sigma_h))$

### Pre-Registered `H3` EoD Clause (Locked Before Running `H3` DEV Diagnostic)
- Before finalizing `V5a`/`V5b`, run a DEV-only trace diagnostic (`scripts/v5/diagnose_h3_dev.py`) on `denver_3`, `phoenix_1`, `atlanta_1`, and `b2_fairbanks_m15k` to classify V4's mild/hot `wK` jumps (`+0.5..+0.9 K`).
- **Pre-committed rule:** If and only if DEV telemetry shows those jumps stem specifically from `18:15–18:50` EoD coast-down (`max_oob_off <= 0.80` at `switched_mpc_v8.py:695`), both `V5a` and `V5b` may tighten EoD `max_oob_off` from `0.80` to `0.45 K`. Otherwise, EoD coast-down stays completely untouched. No other changes or tuned constants are permitted.

---

## 3. Stage 5A — DEV Kill Gates & Single-Winner Selection (`dev_29 + nofp_6`, `35` Scenarios)

All DEV evaluations run on local CPU or detached GCE `c2d-highcpu-32` with zero holdout files in the bundle. A candidate passes Stage 5A **ONLY if ALL 6 gates (`D1–D6`) pass**:

| ID | Scope | Mandatory Pass Threshold (Zero Waiver) |
|---|---|---|
| **`D1`** | `proc_shift/b2_fairbanks_m15k` | `gt5k_steps <= 99` (V3) **AND** `mae <= 0.023787` (V3) |
| **`D2`** | All `35` DEV + `nofp_6` scenarios | On **every** scenario `s`, `V5_gt5k_steps(s) <= V3_gt5k_steps(s)`; zero scenarios with `V3_wK < 5.00 K` and `V5_wK >= 5.00 K`; `nofp_6` has `0.000% >5K` (`max wK <= 5.00 K`) |
| **`D3`** | `tune_15`, `dev_29`, `nofp_6` MAE | `tune_15` mean Δ vs V3 `<= -0.90%` (`>= 13/15` wins); `dev_29` mean Δ vs V3 `<= -0.50%` (`>= 22/29` wins); `nofp_6` mean Δ vs V3 `<= -1.00%` (`>= 5/6` wins) |
| **`D4`** | Fix cost vs `V4_Clean_Full` | `dev_29` mean MAE `<= 0.012890` (`V4_Clean_Full × 1.0015`) |
| **`D5`** | Inference latency | Mean `pol_ms <= 4.0 ms` across `dev_29` |
| **`D6`** | Blast radius & hygiene | Unit tests pass bit-exact V4 fallback (all V5 flags `False`), guard fires on `<= 5.0%` of occupied AHU-steps on `tune_15`, AST clean (`0` forbidden calls), frozen hashes unchanged (`V2/V3/V4`) |

- **Single-Winner Selection Rule (No Holdout Cherry-Picking):**
  - Between `V5a_BellmanDefer` and `V5b_BellmanJensen`, select the **ONE** candidate passing all `D1–D6` with the lower `dev_29` mean MAE (tie-breaker: lower `dev_29` max `wK`).
  - Record its locked `V5_HASH` (`compute_v5_hash()`) and `policy_kwargs` before launching Stage 5B.
  - If **neither** passes `D1–D6` by `2026-12-22 12:00 UTC`, abort V5 (`NO_V5_SUBMISSION`) and lock `{V3 59971136, V2 59272988}`.

---

## 4. Stage 5B — One-Shot Dual Holdout Protocol (`fresh_v5-24` + `conf-15 + audit-18`)

- **Execution:** Run the **single** selected V5 winner alongside frozen `V3_Anchor` (`238f96383688d7e3`) on `fresh_v5-24` (`2 × 24 = 48` tasks) AND the single V5 winner on `conf-15 + audit-18` (`33` tasks, paired against locked Stage 3E/4D V3 reference) in **one** Speed HPC array (`81` tasks total, `<= 32` CPUs).
- **Multiple-Testing Transparency:** `conf-15 + audit-18` is explicitly disclosed as a **4th longitudinal evaluation** (used strictly for unchanged non-regression `G1–G6`), while **`fresh_v5-24` (`k = 1` first touch)** serves as the **primary confirmatory unseen-building & tail gate (`F1`)**.
- **Mandatory Pass Gates (V5 promotes ONLY if ALL `F1a–F1d` AND ALL `G1–G6` pass):**

| ID | Bank | Mandatory Pass Threshold (Zero Waiver) |
|---|---|---|
| **`F1a`** | `fresh_v5-24` (`k = 1` primary) | Pooled mean MAE improves `>= 0.25%` vs V3 **AND** `>= 15/24` wins vs V3 |
| **`F1b`** | `fresh_v5-24` tail (`24/24`) | On every scenario `s`, `V5_gt5k_steps(s) <= V3_gt5k_steps(s)` **AND** zero new `>5K` breaches where `V3_wK < 5.00 K` and `V5_wK >= 5.00 K` |
| **`F1c`** | `fresh_v5-24` peak (`24/24`) | On every scenario where `V3_wK < 5.00 K`, `V5_wK <= max(3.50 K, V3_wK + 0.50 K)` **AND** `V5_wK <= 5.00 K` |
| **`F1d`** | `fresh_v5-24` latency | Mean `pol_ms <= 5.0 ms` |
| **`G1`** | `conf-15` (unchanged V4 G1) | Mean `<= 0.007911` **AND** `>= 9/15` wins vs V3 |
| **`G2`** | `audit-18` (unchanged V4 G2) | Mean `<= 0.006218` **AND** `>= 11/18` wins vs V3 |
| **`G3`** | `pooled-33` (unchanged V4 G3) | Mean improves `>= 0.25%` vs V3 (`<= 0.006970`) **AND** `>= 22/33` wins vs V3 |
| **`G4`** | `pooled-33` `>5K` (unchanged V4 G4) | `pct_occ_steps_gt5k == 0.000%` on **all `33/33`** scenarios |
| **`G5`** | `pooled-33` peak (unchanged V4 G5) | On **all `33/33`** scenarios, `worst_k <= max(3.50 K, V3_worst_k + 0.50 K)` **AND** `worst_k <= 5.00 K` |
| **`G6`** | `pooled-33` latency (unchanged V4 G6) | Mean `pol_ms <= 5.0 ms` |

- **Final Packaging & Kaggle 2-Slot Rule:**
  - **ALL PASS:** Package isolated `submissions/sub_v5_slotA_bellman_mpc.{py,ipynb}` + `kaggle_push_v5/slotA/`, verify full `8,641`-step Boiler + ASHP gateway parity (`max_abs_diff == 0.0`, `< 1e-4` MAE parity, AST clean), push **once** to Kaggle, require clean completion `<= 9.0 h`, and lock **`{V5 Slot A, Locked V3 59971136}`** (never tuning on Public LB).
  - **ANY FAIL (or clock passes `2026-12-22 23:59 UTC`):** Lock **`{Locked V3 59971136, Locked V2 59272988}`** immediately with zero waivers, zero retries, and zero V6.

---

## 5. Companion Paper Experiments (`Plan A'`, Strictly DEV/GCE Only — Zero Holdout Contact)

1. **Experiment `E1` (`Dec 20`, detached GCE `~1 h`, `< $1`):** Wrap Apache-2.0 public notebook `fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916` (with full attribution, **never** submitted to our Kaggle account) in our exact-parity DEV harness across `tune_15 + nofp_6 + dev_29` alongside `{V1, V2, V3, V4}`, plus its per-zone vacancy-release-off ablation.
2. **Experiment `E2` (`Dec 21`, shared with V5 DEV sweep):** Controlled return-air bias dose-response ($\delta \in \{-1.0, -0.5, 0.0, +0.5\}\text{ K}$) across 8 cold DEV scenarios comparing V3/V4 vs `V5a`/`V5b`.
3. **Experiments `P1` & `P2` (`Dec 23–25`, detached GCE `< $1.50`):** Empirical PM occupancy precision-recall break-even phase diagram (`0.6 / N_t` frontier) and `sbsim` v3 fidelity counterfactual matrix (`ASHP > 180 kW` true energy balance, $C^1$ comfort curve, ASHRAE 62.1 occupied min-OA).

---

## 6. Mandatory Speed HPC Rules & Detached Cloud Compute Compliance

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, and `building_fresh_*` / `fresh_v5_holdout`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).
