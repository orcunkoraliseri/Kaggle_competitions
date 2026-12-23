# Pre-Submission Adversarial Audit Prompt (`neurips-2026-smart-buildings`)

Run an independent, adversarial Phase 5 verification across the full codebase, splits, standalone Kaggle submissions, and rollout logs, producing `PRE_SUBMISSION_REVIEW.md` backed by `scripts/audit/verify_artifacts.py` and `reports/pre_submission_audit/`.

## Required Verification Axes

1. **Zero Cross-Building / Cross-Weather Leakage & Untouched `audit-18` Generalization:**
   - Verify `reports/folds.csv` partitions all 48 shipped weather strips with zero building or weather-strip overlap across `tune` (15), `conf` (15), and `audit` (18), and `audit` includes `>= 1` unseen `minneapolis` strip on each of `building_audit_1..6`.
   - Verify Slot A (`supervisory_v4_tight`) and Slot B (`supervisory_v5` locked `v5_econp`) generalize across `tune-15`, `train_proc` (8), `conf-15`, and `audit-18` without >5 K runaway excursions or regression vs `pid_water`.

2. **Inference-Server Contract, Topology Invariance & Isolation:**
   - AST-scan `src/sb_ctrl/topology.py`, `src/sb_ctrl/observer.py`, `src/sb_ctrl/policies/*.py`, and both standalone `submissions/sub_final_*.py` + `.ipynb` bundles for zero `smart_buildings` imports and zero external network calls (`urllib`, `requests`, `http`, `socket`).
   - Stress-test `(K=1, V=1)` `m2` single-AHU prefix normalization, `(K=1, V=10)` `ASHP` mode with missing floor plan, non-contiguous room IDs with mismatched `zone_map`, `(K=12, V=120)` with `20,000 Pa`, `NaN/Inf` sanitization, determinism, and `B1` `occupancy_normalization_constant in {0, 125}` exact bitwise invariance.

3. **Full 8,640-Step Gateway Parity & `< 9 h` Offline Runtime Budget:**
   - Verify full `8,640`-step `kaggle_evaluation` gateway vs direct simulator vs standalone `.py` parity (`abs_diff < 1e-6`, identical SHA-256 action hashes) on `building_train_8/atlanta_1` for both Slot A and Slot B.
   - Verify projected 259,200-step wall-clock remains well below Kaggle's `<= 9.0 h` cap and `(K=12, V=120)` active policy latency stays `<= 2.0 ms/step` (`<< 5.0 ms/step` hard ceiling).

4. **Read-Only Artifact Audit & Plan-to-Code Fidelity:**
   - Run `scripts/audit/verify_artifacts.py` (strictly read-only by default; `--write-report` opt-in only) verifying `code_hash` consistency across `src/sb_ctrl/`, standalone submissions, `reports/rollouts/`, and `reports/experiment_log.csv`.
   - Confirm `data/raw/` is unmodified and zero stray `submission.parquet` / scratch files pollute the repo root.
