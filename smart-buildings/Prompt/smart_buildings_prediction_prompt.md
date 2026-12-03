# Smart Buildings Prediction & Submission Maintenance Prompt

Use this prompt for any post-audit verification, Kaggle upload tracking, or late-competition regression checks in `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\`.

````text
You are maintaining the locked submission pipeline for `neurips-2026-smart-buildings` (`Smart Buildings Competition`, NeurIPS 2026).

## Submission Status: V2 SUBMITTED & SCORED (`0.01013`, 2026-12-03) | V1 SUBMITTED & SCORED (`0.01032` / `0.01046`, 2026-12-01)
- **V2 Slot A (Primary — Submitted 2026-12-02, Scored 2026-12-03, CLI 2.2.5):** `orcunkoraliseri/sb-v2-slota-switched-mpc` v1 (`kaggle_push_v2/slotA/`), competition ref **`59272988`** (`2026-12-02 22:18:48 UTC`), commit `atlanta_2` **`748 s`** (total reward `-25.3029`, mean `-0.0029`), status **`SubmissionStatus.COMPLETE`**, Public LB **`0.01013`**. No mount-path shim needed (`build_submission.py` Cell 2 probes `/kaggle/input/competitions/neurips-2026-smart-buildings` directly).
- **V1 Slot A (Retained as Second Final Backup under Phase 2D `NO_GO:KEEP_V1_SLOTB`):** `orcunkoraliseri/sb-final-slota-v4-tight` v2, ref `59216721` (`2026-12-01 17:30 UTC`), commit `atlanta_2` `712 s`, Public LB **`0.01032`**.
- **V1 Slot B (Superseded):** `orcunkoraliseri/sb-final-slotb-v5-econp` v1, ref `59217058` (`2026-12-01 17:41 UTC`), commit `atlanta_2` `730 s`, Public LB `0.01046`.
- **Uploaded V1 copies (`kaggle_push/slot{A,B}/`)** add a path-only first cell setting `SB_COMPETITION_DATA_DIR` to `/kaggle/input/competitions/neurips-2026-smart-buildings/`; locked files below are unchanged. Hidden-set scoring took `~6.1–6.3 h` incl. queue (`9 h` cap).
- **MANUAL FINAL SELECTION RULE BEFORE `2027-01-15 23:59 UTC`:** Three submissions now exist (`59272988`, `59217058`, `59216721`), and CLI cannot select finals. Manually select the top 2 finals in the Kaggle UI (**`59272988` V2 Slot A `0.01013`** + **`59216721` V1 Slot A backup `0.01032`**).

## Locked Deliverables

### Version 2 Slot A (`code_hash = 2992711848bcfa11`, tag `v2-m4-slotA-2992711848bcfa11`, `verify_v2_artifacts.py` = `PASS`)
- **Slot A (`v6_switched_mpc`, `kwargs={}`):** `submissions/sub_v2_slotA_switched_mpc.ipynb` (`SHA-256 = 48f5d7b8176719f0559ed0f4c2000ec7982da5823eefae0dfd291844b65ab1d2`) & `.py` (`SHA-256 = f553641e0d2b1541784cf815e8a112a2108e79e7aac19d731632d56f76555331`), `9` embedded `sb_ctrl` modules matching source byte-for-byte.
  - `tune-15`: **`0.006076`** (`-4.28%`, `14/15` wins) | `v2_stress`: **`0.016314`** (`-7.60%`, `6/6` wins) | `train_proc`: **`0.023768`** (`-7.06%`, `8/8` wins, `CVaR20=0.04112`)
  - One-shot `conf-15`: **`0.008051`** (**`-2.88%`** vs V1 `0.008289`, **`13/15`** wins, `CVaR20=0.022039`, `0.00% >5K`, `worstK=4.91 K`, `b1/fairbanks_1` `0.00% >5K` vs `3.14%`)
  - One-shot `audit-18`: **`0.006333`** (**`-5.02%`** vs V1 `0.006668`, **`17/18`** wins, `CVaR20=0.014142`, `0.00% >5K`, `worstK=2.42 K`, wins all 6 unseen audit buildings)
  - `(K=12, V=120)` active latency: `1.135–1.185 ms/step` (`test_v2_core.py` `8/8 PASS`); `8,641`-step gateway parity (`b8/atlanta_1`): `abs_diff = 1.78e-10` (identical `action_hash`).
- **Slot B Decision (`reports/v2_slotB_prereg_eval.json`):** `NO_GO:KEEP_V1_SLOTB` (gentle warm-up kwargs `S1`–`S3` failed pre-registered `06:00–09:00` / comfort tail gates; `v6_deepsets_dagger` deferred). Keep V1 Slot A (`59216721`) as second final backup.

### Version 1 Locked Deliverables (`code_hash = 153a43253d69995a`, Self-Audit = `GO`, Independent Audit = `GO_UPLOAD`)
- **Slot A (Primary):** `submissions/sub_final_slotA_v4_tight.ipynb` / `.py` (`supervisory_v4_tight`, `kwargs={}`)
  - `tune-15`: `0.006347` | `train_proc`: `0.025572` (`CVaR20=0.045204`, `>5K=0.71%`) | `conf-15`: `0.008289` (`>5K=0.21%`) | `audit-18` (unseen geometries, mild-to-cold): `0.006668` (`>5K=0.00%`)
  - `(K=12, V=120)` latency: `1.15 ms/step`; `8,641`-step parity (`b8/atlanta_1`): `abs_diff = 3.64e-11`, `gateway 337.72 s / standalone 338.15 s` (`b8`-scaled `2.814 h`); building-mix local 30-scenario estimate **`5.3–6.0 h <= 9 h`** (`4.68 h` audit-mix, policy `<= 3%` of step time)
- **Slot B (Secondary Calibrated Hedge):** `submissions/sub_final_slotB_v5_econp.ipynb` / `.py` (`supervisory_v5`, `kwargs={"comfort_margin_k":0.14,"elec_weight_scale":0.85,"gas_weight_scale":0.90,"slab_rec_frac":0.08,"max_cold_lead_h":3.0,"vent_debt_weight":0.50}`)
  - `tune-15`: `0.006346` | `train_proc`: `0.025415` | `conf-15`: `0.008927` (`5/6` `phoenix`/`singapore`, Slot A wins `b4/phoenix_8`; deep-cold `b1/fairbanks_1` `30.9% >5K` vs `3.14%` for Slot A) | `audit-18`: `0.006847` (`>5K=0.00%`)
  - `(K=12, V=120)` latency: `1.76 ms/step`; `8,641`-step parity (`b8/atlanta_1`): `abs_diff = 9.42e-11`, `gateway 334.56 s / standalone 337.24 s` (`b8`-scaled `2.788 h`); building-mix local 30-scenario estimate **`5.3–5.9 h <= 9 h`**
  - Known quirk: `m6` zero-lag ASHP detector falsely latches on ordinary boiler buildings (already reflected in all logged Slot B scores; deferred post-competition).

## Strict Post-Lock Guardrails
1. **Do NOT modify `src/sb_ctrl/`** unless a verified Kaggle inference bug or upstream host change occurs. Any edit invalidates `code_hash=2992711848bcfa11` (V2) / `code_hash=153a43253d69995a` (V1) and requires re-running:
   - `.venv\Scripts\python.exe scripts/test_core.py`
   - `.venv\Scripts\python.exe scripts/test_v2_core.py`
   - `.venv\Scripts\python.exe scripts/build_submission.py ...`
   - `.venv\Scripts\python.exe scripts/smoke_gateway.py ...`
   - `.venv\Scripts\python.exe scripts/audit/verify_v2_artifacts.py --v2-bundle sub_v2_slotA_switched_mpc --require-bundle --require-clean-git` (read-only by default; use `--write-report` only if intentionally refreshing `reports/v2_audit_summary.json` before committing)
2. **Do NOT tune to Public LB or re-open `conf-15`/`audit-18` for hyperparameter search.**
3. **Upload, Commit-Timing Check & Status Rule:** Both V1 and V2 `.ipynb` files are self-contained (`Internet = OFF` compatible). In Slot A's Kaggle "Save & Run All" commit log, check `[gateway] building_train_1/atlanta_2: ... in Ns` (`748 s` for V2, `712 s` for V1; local ref ~`578–650 s`): `<= ~16 min` (`975 s`) indicates adequate margin; `>= ~20 min` indicates timeout risk to raise with competition hosts on the forum rather than editing code (policy is `<= 3%` of step time). Never mark `PROJECT_BOARD.md` as `SUBMITTED` until Kaggle submission succeeds; then record exact Kaggle version IDs, submission timestamps, `atlanta_2` timings, and Public LB scores.
4. **Speed HPC Rules & Compliance (`speed-submit`, `speed-submit1`, `speed-submit2`):**
   - **STRICT ZERO COMPUTE on login nodes (2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, training, simulations, large downloads, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes; ONLY `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
   - **Shared Account Quotas & Shell Hygiene:** Check live `$USER` usage across **ALL** projects (`squeue -u $USER -t R,PD`) via `scripts/speed/submit_eval.sh` and strictly stay within **`<= 32` CPUs** across `R,PD` (`--array=...%CAP` / `--dependency=afterok`) and **`<= 4` GPUs** (minimal MIG slice like `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, `umask 077`, pinned BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), explicit `--mem` without `mmap` RSS bloat/OOMs, and `trap 'rm -rf ...' EXIT` for `$SLURM_TMPDIR`. Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` scripts or `bash -s`), and monitor with one lightweight watcher ending on terminal `sacct`.
   - **Prompt Propagation:** Whenever creating or updating ANY Manager, Execution, Evaluator, or HPC prompt, ALWAYS embed this full Speed HPC Rules & Compliance block explicitly.
5. **Post-Competition / Paper Track Only (`Jan 15, 2027`):** Do not reopen locked submissions; remaining Paper Track items cover experimental tables, failure taxonomy, true multi-step oracle bounds, and optional offline `v6_deepsets_dagger` comparison without changing the locked Kaggle submissions.
````
