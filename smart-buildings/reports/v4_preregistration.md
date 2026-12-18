# V4 (`v8_clean_physics_mpc`) Pre-Registration — One-Shot Stage 4D Holdout & Stage 4E Submission

- **Committed Before Holdout Execution:** `2026-12-18 UTC` (strictly prior to running Stage 4D and prior to inspecting any per-scenario `conf-15` or `audit-18` holdout result).
- **Competition:** NeurIPS 2026 Smart Buildings (`neurips-2026-smart-buildings`), deadline `2027-01-15 23:59 UTC`.
- **Holdout Hygiene Attestation:** **`0` touches** to `conf-15` (`building_train_{1,4,7}/*`) and **`0` touches** to `audit-18` (`building_audit_*`) during all of V4 Stages 4A–4C (Tier 1, Wave 1, Wave 1b, Wave 1c, Stage 4B build, and Stage 4C `105/105` validation). Holdout scenarios are NEVER uploaded to GCE/GCS; Stage 4D runs exclusively on institutional Speed HPC (`o_iseri@speed.encs.concordia.ca`).
- **Locked Hashes (Immutable):**
  - `src/sb_ctrl/` (`V2`): `2992711848bcfa11`
  - `src/sb_ctrl_v3/` (`V3`): `238f96383688d7e3`
  - `src/sb_ctrl_v4/` (`V4`): `d5418871dc2730fc`
  - Self-contained V4 submission `bundle_hash`: `747fe4f2f348e804`
- **Reference Baseline (Locked V3 Slot A, Kaggle Ref `59971136`, Public LB `0.01000`):**
  - `P_d08_g100_L5s2_253` (`v7_graph_switched_mpc`, `code_hash = 238f96383688d7e3`), recorded in `reports/v3_preregistration.md` §6:
    - `conf-15` mean MAE = `0.007911` (`0.000% >5K`)
    - `audit-18` mean MAE = `0.006218` (`0.000% >5K`)
    - `pooled-33` mean MAE = `0.006987` (`0.000% >5K`, `pol_ms = 2.54 ms`)

---

## 1. Stage 4C Dev Evidence Supporting Candidate Freeze (`dev-29 + NoFP-6`, `105/105`)

From [`reports/v4_stage4c/stage4c_summary.md`](v4_stage4c/stage4c_summary.md) (`V4_HASH = d5418871dc2730fc`, zero holdout contact):

| Config | `tune_15` (`N=15`) | `train_proc_8` (`N=8`) | `v2_stress_6` (`N=6`) | `dev_29_all` (`N=29`) | `nofp_6` (`N=6`, blind) | `pol_ms` |
|---|---|---|---|---|---|---:|
| `V3_Anchor` | `0.005896` (`+0.00%`) | `0.023745` (`+0.00%`) | `0.016214` (`+0.00%`) | `0.012954` (`+0.00%`) | `0.008671` (`+0.00%`, `0.673% >5K`) | `2.49` |
| `V4_PurePhysics` | `0.005848` (`-0.80%`, `9/15`) | `0.023558` (`-0.79%`, `5/8`) | `0.016205` (`-0.05%`, `4/6`) | `0.012876` (`-0.60%`, `18/29`) | `0.008561` (`-1.26%`, `4/6`, `0.000% >5K`) | `2.56` |
| **`V4_Clean_Full`** | **`0.005831` (`-1.10%`, `15/15`)** | **`0.023551` (`-0.82%`, `5/8`)** | **`0.016229` (`+0.10%`, `4/6`)** | **`0.012871` (`-0.65%`, `24/29`)** | **`0.008542` (`-1.49%`, `6/6`, `0.000% >5K`)** | **`2.54`** |

- **`PrecondArrivalHold`** eliminated both latent 1-step `05:55 -> 06:00` cliffs (`fairbanks_8`: `0.000% >5K`, `wK 3.49 -> 1.47 K`; `v2_ashp_fairbanks`: `0.000% >5K`, `wK 2.96 -> 1.03 K`) and eliminated blind `nofp/building_train_2/fairbanks_2` violations (`0.673% -> 0.000%`, `wK 6.87 -> 4.82 K`).
- **Pre-registered kill discipline honored:** Active occupied AHU PWM, mechanical TOU pre-cooling, occupancy tomography (`W1b_R7`, `W1c_R7b`, `W1c_R11`), `W1c_R10_SlotB_TailGuard`, and `W1c_R2b_SafeCkink` were all killed on dev evidence prior to Stage 4B/4C.

---

## 2. Locked Stage 4D Candidates (`2 × 33 = 66` Tasks)

Both candidates run `v8_clean_physics_mpc` (`SwitchedMPCV8Policy`, `V4_HASH = d5418871dc2730fc`) with locked V3 anchor parameters inherited from `V4_DEFAULT_KWARGS`:

1. **Primary `P` (`P_V4_Clean_Full`):**
   - Exact `Stage 4C` `V4_Clean_Full` (`TsaEchoFix + FlowTret + PrecondArrivalHold + EdgeDrain`).
   - Frozen `policy_kwargs`:
     ```json
     {
       "fix_tsa_echo": true,
       "enable_flow_tret": true,
       "enable_edge_hygiene": true,
       "enable_precond_arrival_hold": true
     }
     ```
2. **Fallback `F` (`F_V4_PurePhysics`):**
   - Exact `Stage 4C` `V4_PurePhysics` (`TsaEchoFix + FlowTret + PrecondArrivalHold`, zero schedule/drain changes).
   - Frozen `policy_kwargs`:
     ```json
     {
       "fix_tsa_echo": true,
       "enable_flow_tret": true,
       "enable_edge_hygiene": false,
       "enable_precond_arrival_hold": true
     }
     ```

---

## 3. Stage 4D — One-Shot Holdout Protocol (`conf-15` + `audit-18`)

- **Execution:** Run `P_V4_Clean_Full` and `F_V4_PurePhysics` together in one Speed HPC array (`conf-15` 15 scenarios + `audit-18` 18 scenarios = `33` holdout scenarios × `2` candidates = `66` tasks) at locked `V4_HASH = d5418871dc2730fc`. Compare each candidate independently against Locked V3 Slot A (`P_d08_g100_L5s2_253`, `V3_HASH = 238f96383688d7e3`).
- **Zero Post-Hoc Edits:** No code or `policy_kwargs` edits are permitted after reading any Stage 4D holdout output.
- **6 Mandatory Holdout Gates (a candidate passes ONLY if ALL 6 pass):**

| # | Gate | Threshold vs Locked V3 Slot A (`59971136`) |
|---|---|---|
| 1 | `conf-15` mean MAE & win count | Mean `<= V3 conf-15` (`0.007911`) **and** `>= 9/15` wins vs V3 |
| 2 | `audit-18` mean MAE & win count | Mean `<= V3 audit-18` (`0.006218`) **and** `>= 11/18` wins vs V3 |
| 3 | Pooled 33-scenario improvement | Mean MAE improves by `>= 0.25%` vs V3 **and** `>= 22/33` wins vs V3 |
| 4 | Extreme tail (`>5 K`) | `pct_occ_steps_gt5k == 0.000%` on **all `33/33`** holdout scenarios |
| 5 | Cliff-aware peak excursion guard | On **all `33/33`** scenarios, `worst_occ_excursion_k <= max(3.50 K, V3_worst_k + 0.50 K)` **and** `worst_occ_excursion_k <= 5.00 K` |
| 6 | Inference latency | Mean `policy_ms_per_step <= 5.0 ms` |

- **Strict Hierarchical Selection (No Holdout Comparison Between `P` and `F`):**
  1. If `P_V4_Clean_Full` passes all 6 gates -> **`SELECT_PRIMARY_P` (`Slot A = P_V4_Clean_Full`)**.
  2. Else if `F_V4_PurePhysics` passes all 6 gates -> **`SELECT_FALLBACK_F` (`Slot A = F_V4_PurePhysics`)**.
  3. Else -> **`NO_V4_SUBMISSION`**; keep locked Kaggle pair `{V3 59971136 (0.01000), V2 59272988 (0.01013)}` with zero holdout tuning.

---

## 4. Stage 4E — Gateway Parity, Packaging & Kaggle 2-Slot Portfolio Rule

1. **Isolated V4 Packaging (`scripts/build_v4_submission.py`):** Build self-contained `submissions/sub_v4_slotA_clean_physics_mpc.{py,ipynb}` and `kaggle_push_v4/slotA/` (never touching V1/V2/V3 files), embedding `sb_ctrl` (`2992711848bcfa11`), `sb_ctrl_v3` (`238f96383688d7e3`), and `sb_ctrl_v4` (`d5418871dc2730fc`) with import-time `EXPECTED_BUNDLE_HASH` (`747fe4f2f348e804`) assertion and AST security audit (`0` forbidden imports/calls).
2. **Full `8,641`-Step Gateway Parity (`scripts/verify_v4_gateway_parity.py`):** Verify on 1 Boiler (`building_train_2/fairbanks_2`) + 1 ASHP (`v2_stress/v2_ashp_atlanta`) episode over full `8,640` actions / `8,641` observations:
   - `2/2` fresh policy initializations (zero cross-building state leak),
   - bit-exact SHA-256 action parity (`max_abs_diff == 0.0`) vs repo policy,
   - exact MAE parity (`< 1e-4`) vs Stage 4C `reports/v4_stage4c/stage4c_summary.json`.
3. **Kaggle Submission & 2-Slot Portfolio Rule:**
   - Push & submit V4 Slot A **once** via Kaggle CLI; require clean completion within the `9.0 h` cap.
   - Pair **`{V4 Slot A, Locked V3 59971136 (0.01000)}`** (retiring V2 `59272988` once V4 scores cleanly; revert to `{V3, V2}` only on a V4 runtime error/timeout). Do not iterate on Public LB.

---

## 5. Speed HPC Rules & Compliance (`speed-submit`, `speed-submit1`, `speed-submit2`)

- **STRICT ZERO COMPUTE on login nodes (2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -c`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via `sbatch`, sync verified weights/configs back locally, package clean offline Kaggle notebooks, and verify runtime well within Kaggle's `<= 9 hours` wall-clock cap.
