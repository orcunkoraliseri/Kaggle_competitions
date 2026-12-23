# Smart Buildings Competition (NeurIPS 2026) — Implementation Plan V5 (Plan `A'`)

- **Created:** `2026-12-19 19:29 UTC`
- **Governing Pre-Registration:** [`reports/v5_preregistration.md`](reports/v5_preregistration.md) (frozen pre-code at `19:05 UTC`)
- **Locked Baseline Portfolio:** `{V3 Slot A (59971136, Public LB 0.01000, V3_HASH = 238f96383688d7e3), V2 Slot B (59272988, Public LB 0.01013, V2_HASH = 2992711848bcfa11)}`; frozen V4 (`d5418871dc2730fc`) archived as `NO_V4_SUBMISSION`.
- **Hard Calendar Stop:** **`2026-12-22 23:59 UTC`** (DEV gate `Dec 22 12:00 UTC`; zero gate waivers; zero V6) $\to$ **100% Round 2 OpenReview Paper Track (`Dec 23 – Jan 14`)**, deadline `2027-01-15 23:59 UTC`.

---

## 1. Strategic Objective & Verified Competition Rules

Five independent IMP audits (`V5_GENERAL_IMP_REVIEW_*.md`) plus live Kaggle/OpenReview verification established:
1. **Prize Reality:** Main LB (`$25,000`) pays Top 8 only (`$5,750 / $3,750 / $3,000 / 5 × $2,500`; `~0.0084–0.0085`, `-15%` from V3) with zero Kaggle medals/points. Final Paper Track (`Jan 15, 2027`) pays **`$10,000` across 12 slots** (`$3,000 / $1,750 / $750 / 9 × $500`), requires **no minimum LB rank**, and re-evaluates all **`~162` published Round 1 OpenReview papers** (`30 Nov 2026`, `https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/SB26_Challenge`).
2. **Why Plan `A'` (`<= 3d` Surgical V5 + `E1` Public Benchmark -> `23d` Paper Track):**
   - Closes the paper's flagship scientific arc (**Accuracy-Induced Tail Inversion**: diagnose $\to$ predict $\to$ fix $\to$ confirm on pristine `fresh_v5-24`) instead of stopping at an unfixed V4 rejection.
   - Benchmarks Apache-2.0 public notebook `fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916` (claimed LB `0.00916`, self-tuning morning lead + climate router + `0.9995–0.9999` Poisson-binomial per-zone release) + release-off ablation on our exact-parity DEV suite (**Experiment `E1`**, never submitted to Kaggle), eliminating the risk of page-2 falsification by Round 2 judges.

---

## 2. Surgical V5 Architecture (`src/sb_ctrl_v5/`, `V5_HASH = ef36608fea4efe6a`)

Subclasses frozen `SwitchedMPCV8Policy` (`src/sb_ctrl_v4/` untouched) with bit-exact V4 fallback when V5 flags are `False`. Strictly **two** DEV candidates:

1. **`V5a_BellmanDefer`** (`src/sb_ctrl_v5/bellman_guard.py`, `switched_mpc_v9.py`):
   - **Post-`FlowTret` `heat_m` Consistency Fix:** Re-evaluates zone heating eligibility against updated `FlowTret` `zv_tsa` and `q_rht_req_2`, fixing the stale mask at `switched_mpc_v8.py:512-573`.
   - **Symmetric Cold & Hot 1-Step Bellman Deferment Guard (`H1'`):** Triggers only when `best_c[k] == 0`, a valid `best_on[k]` exists, and any zone on AHU `k` has OFF-row deficit `> 0.30 K` (cold or hot). Rolls forward 2 closed-loop `Graph-2R2C` trajectories over `H = min(12, n_left)` steps: `Delay-1-Step [OFF, best_on^{H-1}]` vs `Act-Now [best_on, best_on^{H-1}]` at exact `1.0x` energy prices and forecast occupancy weights, using $C^1$-convexified shortfall (`dev/5 + max(0,(dev-5)/5)^2`) iff Row 1 remains `5 K`-feasible (`<= 4.95 K`), else exact `sbsim` shortfall.
2. **`V5b_BellmanJensen`:** Exact `V5a_BellmanDefer` plus closed-form zero-parameter Gaussian Jensen expectation $\mathbb{E}[\tilde{s}(\delta + \varepsilon_h)]$ inside the guard using `st.sigma_innov * sqrt(h + 1)`.
3. **Verified `H3` Outcome:** DEV trace (`reports/v5_diag/h3_mild_hot_wk.json`) confirmed `0` EoD coast-down shutoffs on `denver_3`, `phoenix_1`, `atlanta_1`, `phoenix_4`; EoD `max_oob_off` remains untouched at `0.80 K`.

---

## 3. Dual-Holdout Integrity & Execution Schedule (`Dec 19 -> Jan 14`)

| Dates | Stage / Milestone | Artifacts & Kill Gates |
|---|---|---|
| **`Dec 19` (DONE)** | Lock `fresh_v5-24` (`e55ec571...`), freeze `v5_preregistration.md`, run `H3`, build/test `src/sb_ctrl_v5/`, complete detached GCE **Stage 5A + `E1`** (`140/140`, `V5a_BellmanDefer` PASS all `D1–D6`), launch **Stage 5B** on Speed (`1806386`/`1806387`) & **`E2`** on GCE (`sb-v5-e2-bias-dose`) | `reports/v5_stage5a/stage5a_summary.{json,md}`, `reports/holdout/v5_stage5b/manifest.json`, `gs://tenj-c9778841-staging/sb_v5_e2_dose/` |
| **`Dec 20–21` (RUNNING)** | Sync Speed **Stage 5B** (`81` tasks) + GCE **Experiment `E2`** (`96` cold DEV eps); evaluate zero-waiver **`F1a–F1d` & `G1–G6`** | `reports/holdout/v5_stage5b/summary.{json,md}`, `reports/v5_e2_dose/e2_dose_summary.json` |
| **`Dec 22` (Hard Stop `23:59 UTC`)** | One-shot Speed HPC **Stage 5B Dual Holdout** (`fresh_v5-24` [`k = 1` primary `F1a–F1d`] + `conf-15 + audit-18` [longitudinal non-regression `G1–G6`], `81` tasks). Pass $\to$ package + `8,641`-step gateway parity + push once (`{V5, V3}`). Fail $\to$ lock `{V3 59971136, V2 59272988}` (zero waivers, zero V6) | `reports/holdout/v5_stage5b/summary.{json,md}`, optional `submissions/sub_v5_slotA_bellman_mpc.ipynb` |
| **`Dec 23–26`** | Read Round 1 synthesis (`/forum?id=ge2oYMt92x`) & overlapping audits (`9gc4nPLlxq`, `7TIcS01sh5`, `SWIotsilaM`, `PmSdis5NAp`); download paper template (`drive.google.com/file/d/1NHtpV2Kwz39wuPDwA2FiyVWaQr7vGbWt/view`); verify OpenReview `Readers` visibility; run detached GCE **`P1`** (occupancy precision-recall frontier) & **`P2`** (`sbsim` v3 fidelity matrix: uncapped ASHP, $C^1$ comfort, ASHRAE 62.1 min-OA) | `reports/paper_p1/`, `reports/paper_p2/`, verified bibliography |
| **`Dec 27 – Jan 07`** | Draft complete 8-page paper + vector PDF figures + internal adversarial review (`Jan 1` & `Jan 7` checkpoints); verify Entry/Merger (`Jan 3`) | Full LaTeX manuscript |
| **`Jan 08 – Jan 14`** | Reproducibility package, manual Kaggle 2-slot selection screenshot (**`Jan 12`**, no Kaggle submissions after), OpenReview submission (**`Jan 13–14`**, `> 24 h` buffer before `2027-01-15 23:59 UTC`; withhold seed integer / exploit code prior to deadline if OpenReview is public) | Camera-ready OpenReview submission + locked Kaggle 2-slot floor |

---

## 4. Mandatory Speed HPC Rules & Detached Cloud Compute Compliance

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, and `building_fresh_*` / `fresh_v5_holdout`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).
