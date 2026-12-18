# External Evaluator Review Prompt — Version 2 (`v6_switched_mpc`) Milestone 4 Audit & Phase 2D/2E Sign-Off

You are an independent, adversarial technical reviewer auditing **Version 2 (Phases 2A–2C, Milestone 4)** of our Kaggle *Smart Buildings Competition (NeurIPS 2026)* codebase at `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\`.

Your job is to inspect the real code, logs, rollouts, and tests on disk, verify every claim below against raw files, hunt for hidden bugs, leakage, overfitting, or physical/modeling blind spots, and deliver a blunt verdict (**`GO_PHASE2D`**, **`ITERATE_SLOTA_FIRST`**, or **`STOP_FIX_BLOCKER`**) plus concrete recommendations for:
1. Whether **Slot A (`v6_switched_mpc`, locked `code_hash = 2992711848bcfa11`)** has any remaining high-ROI, zero-overfit physics improvements left before freezing it, or should be frozen now.
2. What **Slot B (Phase 2D)** should be: proceed with `v6_deepsets_dagger` (pure-NumPy DeepSets macro-residual + CBF shield), or choose a cleaner/higher-leverage orthogonal hedge before running one-shot `conf-15` & `audit-18`.
3. Exact pre-flight gates before touching untouched `conf-15` and `audit-18` in **Phase 2E**.

---

## Mandatory Speed HPC Rules & Compliance (Always Enforce)

- **Speed HPC login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`) = STRICT ZERO COMPUTE (2026-11-19 AITS warning):** NEVER run `python`, `uv`/`pip` installs, training, simulations, large downloads, builds, `tar -xzf`/`unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH there; ONLY `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Speed HPC quotas, shell & job hygiene:** Check live usage across ALL projects (`squeue -u $USER -t R,PD`) before submitting and strictly respect shared user caps (**`<= 32` CPUs** across `R,PD` via `--array=...%CAP`/`--dependency=afterok`, **`<= 4` GPUs** requesting minimal MIG slice like `nvidia_a100_2g.20gb`); always use `#SBATCH -p ps -t 7-00:00:00`, project-prefixed `-J <proj>_...`, `umask 077`, pinned BLAS threads (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), explicit `--mem` without mmap RSS bloat, and `trap 'rm -rf ...' EXIT` for `SLURM_TMPDIR`. Default login shell is `tcsh` (never send bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."`; use `#!/bin/bash` scripts or `bash -s`), and monitor with one lightweight watcher ending on terminal `sacct`.
- **Execution venue note:** All Version 2 Milestone 4 rollouts below were executed locally on Windows (`.\.venv\Scripts\python.exe`, `--workers 6`) to respect active Speed HPC caps. Audit `scripts/speed/submit_eval.sh` to verify it enforces these rules strictly if Speed HPC is used later.

---

## Context & Verified Milestone 4 Evidence to Audit

### 1. Competition Anchor & Locked V1 Baselines (Must Be Verified Untouched)
- **Metric:** MAE vs `0.0` of per-scenario mean rewards: $-\frac{1}{|S|}\sum_{s \in S} \bar{r}_s$, $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$ (lower is better).
- **V1 Public LB (2026-12-01):** Slot A `supervisory_v4_tight` = **`0.01032`** (Rank `490 / 689`, median `0.00986`, top 25% `0.00963`, top 10% `0.00919`, 1st `0.00837`); Slot B `supervisory_v5_econp` = `0.01046`.
- **Immutability Check Required:** Confirm `submissions/sub_final_slotA_v4_tight.*`, `submissions/sub_final_slotB_v5_econp.*`, `kaggle_push/`, `data/raw/`, `reports/folds.csv`, `src/sb_ctrl/observer.py`, and `src/sb_ctrl/policies/supervisory.py` are unchanged, and that **`conf-15` and `audit-18` have ZERO V2 runs** in `reports/experiment_log.csv` and `reports/rollouts/`.

### 2. Files Implemented / Hardened in Phases 2A–2C
- `reports/v2_diagnostics/v4_tight_energy_audit.{md,json}` (V1 step-level energy-bucket audit on `tune_fast`)
- `src/sb_ctrl/observer_v2.py` (`CalibratedObserverV2`: Dual-KF + 30-min Joseph-form SPD IV-RLS + 5-`tau` bank + causal 24 h OAT forecast + zero-FP Boiler/ASHP detector + B1-invariant Bayesian holiday/departure filter)
- `src/sb_ctrl/policies/switched_mpc.py` (`SwitchedMPCV6Policy`, registered as `v6_switched_mpc`, locked `code_hash = 2992711848bcfa11`)
- `scripts/test_v2_core.py` (8-check unit, ASHP TP/FP, `310 K` zero-burner, exact B1 `c in {0, 125}`, shifted schedule, topology stress, uncontended latency, 10k-step SPD RLS)
- `scripts/audit/verify_v2_artifacts.py`, `scripts/build_v2_stress_bank.py`, `scripts/build_submission.py`, `scripts/run_eval.py`, `scripts/speed/submit_eval.sh`
- `IMPLEMENTATION_PLAN_V2.md`, `PROJECT_BOARD.md`, `METHODOLOGY_V2_BOARD.html`

### 3. Locked Milestone 4 Full 30-Day (`8,640`-Step) Results (`code_hash = 2992711848bcfa11`)
Verify directly in `reports/experiment_log.csv` and `reports/rollouts/v6_m4_*.json`:
- **`tune_fast` (`6` scenarios):** `v6_m4_admm_tfast` = **`0.008757`** vs V1 `0.009219` (**`-5.02%`**, **`6/6` wins**, `>5K = 0.021%` vs `0.118%`, `wK = 5.97 K` vs `6.83 K`, `pol = 1.115 ms/step`).
- **ADMM Ablation (`tune_fast`):** `v6_m4_noadmm_tfast` (`enable_admm_mpc=False`) = `0.008796` (`-4.59%`, `pol = 1.092 ms/step`) -> 12-block ADMM won **`6/6` scenarios** at `+0.023 ms/step`.
- **`tune-15` (`15` scenarios):** `v6_m4_tune15` = **`0.006076`** vs V1 `0.006347` (**`-4.28%`**, **`14/15` wins**, `CVaR20 = 0.013797` vs `0.014626` = **`-5.67%`**, `p = -0.000286` vs `-0.000300`, `>5K = 0.009%` vs `0.050%`, `wK = 5.97 K` vs `6.83 K`, `pol = 1.206 ms/step`). Only miss: `b5/atlanta_6` (`+1.20%`, `+0.000052`).
- **`v2_stress` (`6` extreme scenarios):** `v6_m4_v2stress` = **`0.016314`** vs V1 `v4_tight_v2stress` `0.017656` (**`-7.60%`**, **`6/6` wins**, `>5K = 0.00%`, `wK = 3.62 K` vs `4.48 K`; ASHP Fairbanks `-12.3%`, light-steel Minneapolis `-9.7%`, `+10 K` Riyadh `-9.3%`, `-42 °C` heavy masonry `-3.8%`, ASHP Atlanta `-2.1%`, shifted `08:00–20:00` `-1.2%`).
- **`train_proc` (`8` extreme procedural scenarios):** `v6_m4_train_proc` = **`0.023768`** vs V1 Slot A `0.025572` (**`-7.06%`**, **`8/8` wins**, `CVaR20 = 0.041122` vs `0.045204` = **`-9.03%`**, `>5K = 0.41%` vs `0.71%` Slot A / `3.10%` Slot B, `wK = 8.06 K` vs `8.20 K`).
- **Tests:** `scripts/test_v2_core.py` = `8/8 PASS` (`K12_V120_active = 1.111 ms/step`, B1 `max_diff = 0.00e+00`); `scripts/test_core.py` = `5/5 PASS`; `scripts/audit/verify_v2_artifacts.py` = `PASS`.

### 4. Known Honest Gaps & Negative Results to Scrutinize
1. **Deep AHU Pulse-Coast (`Lever 2`) Failed Physics Reality Check:** Disabled (`enable_pulse_coast=False`) because `30%` mandatory OA scales linearly with airflow and `MAX_DISCHARGE_AIR_K = 35 °C` caps heating per m³, making deep pulsing (`depth 0.35..0.85`) strictly `+11–24%` worse. As a result, `tune-15` reached **`0.006076` (`-4.28%`)** rather than the pre-ablation stretch target of `<= 0.0056`, even though `tune_fast` (`-5.02%`), `train_proc` (`0.02377 <= 0.0240`, `-7.06%`), `v2_stress` (`-7.60%`), and `14/15` wins all passed.
2. **Leaderboard Realism Check:** A `-4.3%` to `-7.6%` local gain translates V1 Public LB `0.01032` to roughly **`0.0096–0.0099`** (top 25%–50%), still short of Top 10% (`0.00919`) and 1st Place (`0.00837`). **Critical question for you:** Where is the remaining gap between `~0.0096` and `0.00837–0.00919` physically coming from in this simulator? Specifically inspect `switched_mpc.py` + `air_handler.py` + `boiler.py` + `vav.py` + `setpoint_energy_carbon_regret.py` and tell us if we missed a major legal physics/control lever (e.g., optimal zone-level damper/reheat coordination, HWS return-water/supply-water dynamics, true multi-step continuous-control MPC, occupancy ramp exploitation, or AHU on/off deadband coasting)!
3. **Code / Edge-Case Checks Requested:**
   - Audit `observer_v2.py` holiday gate (`arr_gate_h`, `>= 4` empty steps): any false-holiday risk on unseen small buildings (`V = 7..15`) or shifted arrival windows?
   - Audit `switched_mpc.py` `_unocc_off_hours` + `weekend_free_float` + `precond_init_slack = 0.88` on unseen extreme buildings (e.g., ultra-leaky curtain wall + `-42 °C` + ASHP combined, or `occupancy_normalization_constant = 125`, or 24/7 shifted schedules).
   - Audit `scripts/build_submission.py` to confirm `observer_v2.py` and `policies/switched_mpc.py` bundle cleanly with zero `smart_buildings` imports and exact gateway parity.

---

## Required Review Output Format
Write your review to `V2_M4_EVALUATOR_REVIEW.md` with:
1. **Verdict:** `GO_PHASE2D` / `ITERATE_SLOTA_FIRST` / `STOP_FIX_BLOCKER`
2. **Blockers / Major / Minor Findings** (citing exact file paths and line numbers; zero invented claims)
3. **Physics Headroom Audit (Gap to `0.00837–0.00919`):** Concrete, simulator-verified assessment of whether another `>= 3–8%` legal physics win exists in Slot A before freezing it
4. **Phase 2D Slot B Recommendation:** Exact architecture and go/no-go criterion for Slot B (`v6_deepsets_dagger` vs stronger alternative)
5. **Phase 2E Promotion Checklist:** Exact conditions required before spending one-shot `conf-15` and `audit-18`.
