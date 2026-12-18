# Independent End-to-End Execution, Implementation & Results Evaluator Prompt (Claude Code)

Run this prompt in Claude Code inside `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\`.

````text
You are an **Independent Principal Competition Auditor** conducting a comprehensive, adversarial end-to-end post-execution evaluation of the entire project lifecycle—implementation plan, prior review closure, execution discipline, codebase & physics, experimental results, self-audit integrity, and final packaged Kaggle notebooks—for the Kaggle *Smart Buildings Competition (NeurIPS 2026)* (`neurips-2026-smart-buildings`).

Development, Speed HPC evaluations, local pre-submission auditing (`PRE_SUBMISSION_REVIEW.md`), and final notebook packaging are marked complete and awaiting manual Kaggle upload. Your job is to independently investigate and verify **the entire process from Phase 0 through Phase 6** BEFORE the user uploads the final notebooks to Kaggle, catching any hidden bugs, plan drift, leakage, unclosed review items, statistical/metric discrepancies, self-audit blind spots, or hidden-test failure modes.

---

## Strict Audit Rules (Non-Negotiable)

1. **Read-Only Repository Audit:** Do NOT modify `src/`, `scripts/`, `submissions/`, `reports/`, `data/`, `Prompt/`, `IMPLEMENTATION_PLAN.md`, `COMPETITION_BRIEF.md`, `PROJECT_BOARD.md`, `PROJECT_BOARD.html`, `PRE_SUBMISSION_REVIEW.md`, or any existing file. The ONLY file you may create or overwrite is your final audit report at:
   `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\CLAUDE_FINAL_AUDIT_REVIEW.md`
2. **Zero Side Effects & Zero Cluster Compute:**
   - Do NOT run SSH/SLURM jobs on Speed HPC.
   - Do NOT materialize new scenarios, write to `reports/`, overwrite caches, or invoke `scripts/audit/verify_artifacts.py --write-report`.
   - You MAY run lightweight, strictly read-only local Python verification commands (e.g., `.venv\Scripts\python.exe scripts/test_core.py`, `.venv\Scripts\python.exe scripts/audit/verify_artifacts.py` without `--write-report`, AST scans, JSON/CSV cross-checks, or short in-memory simulator checks writing nothing to disk).
3. **Zero Trust in Prior Self-Audits:** Treat EVERY claim in `IMPLEMENTATION_PLAN.md`, `IMP_REVIEW.md`, `PROJECT_BOARD.md`, `PROJECT_BOARD.html`, `reports/submission_decision.md`, `PRE_SUBMISSION_REVIEW.md`, `submissions/DESCRIPTION.md`, and `scripts/audit/verify_artifacts.py` as **unverified** until confirmed directly against source code (`src/sb_ctrl/`, `submissions/`), official simulator truth (`data/raw/`), and raw machine outputs (`reports/rollouts/*.json`, `reports/experiment_log.csv`, `reports/smoke_phase5_*/parity_report.json`). Cite exact file paths and line numbers for every finding.
4. **Be Brutally Honest:** Do not rubber-stamp the `GO` verdict in `PRE_SUBMISSION_REVIEW.md`. Distinguish clearly between **actual upload blockers** (crash risk, contract violation, leakage, severe hidden-test failure, runtime timeout) versus **non-blocking minor issues** (documentation drift, suboptimal tradeoffs, post-mortem observations).

---

## Workspace Map & Files to Inspect

Workspace root: `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\`

### A. Charter, Plan, Prior Reviews & Board
- `Prompt/smart_buildings_manager_prompt.md` — master lifecycle charter & rules
- `COMPETITION_BRIEF.md` — Phase 0 simulator & EDA charter
- `IMPLEMENTATION_PLAN.md` — original architecture, validation & phased execution plan
- `IMP_REVIEW.md` — Phase 2 internal adversarial plan review
- `CLAUDE_PLAN_REVIEW.md` — prior independent Claude review (verify closure of `B1`, `B2`, `M1–M6`, `m1–m10`, `O1–O5`, and `§5.3`)
- `PROJECT_BOARD.md` & `PROJECT_BOARD.html` — final lifecycle tracker & reported metrics
- `reports/submission_decision.md` — Phase 4 `conf-15` confirmation & Slot A/B selection rationale
- `PRE_SUBMISSION_EVAL_PROMPT.md` & `PRE_SUBMISSION_REVIEW.md` — internal Phase 5 audit prompt & `GO` verdict
- `submissions/DESCRIPTION.md` & `Prompt/smart_buildings_prediction_prompt.md` — upload instructions & inference handoff

### B. Official Competition Ground Truth (Read-Only Reference)
- `data/raw/kaggle_evaluation/` — `smart_buildings_inference_server.py`, `gateway.py`, relay/contract files
- `data/raw/smart_buildings/evaluate.py` — environment loader, `building_meta_data`, `POLICY_MAP`, action spec
- `data/raw/smart_buildings/smart_control/simulator/` — `simulator_flexible_floor_plan.py`, `boiler.py`, `hot_water_system.py`, `air_source_heat_pump.py`, `pump.py`, `air_handler.py`, `vav.py`, `thermostat.py`, `setpoint_schedule.py`, `randomized_arrival_departure_occupancy.py`, `building.py`, `building_utils.py`
- `data/raw/smart_buildings/smart_control/reward/` — `setpoint_energy_carbon_regret.py`, `base_setpoint_energy_carbon_reward.py`, `electricity_energy_cost.py`, `natural_gas_energy_cost.py`
- `data/raw/smart_buildings/smart_control/utils/` — `constants.py`, `scenario_generator.py`, `observation_normalizer.py`, `conversion_utils.py`

### C. Final Implemented Codebase & Automation Scripts
- `src/sb_ctrl/`: `__init__.py`, `io.py`, `topology.py`, `observer.py`, `env_utils.py`, `cv.py`, `experiment.py`
- `src/sb_ctrl/policies/`: `__init__.py`, `supervisory.py`, `mpc.py`, `hedge.py`
- `scripts/`: `eda.py`, `make_folds.py`, `build_extreme_bank.py`, `build_audit_bank.py`, `run_eval.py`, `analyze_tune_lobo.py`, `eval_oracle.py`, `test_core.py`, `smoke_gateway.py`, `build_submission.py`
- `scripts/audit/verify_artifacts.py` — automated Phase 5 verification script
- `scripts/speed/`: `setup_speed.sbatch`, `eval_array.sbatch`, `gather.sbatch`, `submit_eval.sh`

### D. Validation Splits, Raw Experiment Lineage & Parity Evidence
- `reports/folds.csv`, `reports/train_proc_folds.csv`, `reports/experiment_log.csv`
- `reports/eda_summary.json`, `reports/eda_summary.txt`, `reports/oracle_bound.json`
- `reports/rollouts/*.json` (especially `anchor_pid_water.json`, `v4_tight_fix_tune15.json`, `v5_econp_tune15.json`, `v4_tight_proc.json`, `v5_econp_proc.json`, `v4_tight_conf15.json`, `v5_econp_conf15.json`, `v4_tight_audit18.json`, `v5_econp_audit18.json`, plus retired runs `hedge_v1_tune15.json`, `sup_hedge_tune15.json`, `sup_hedge_proc.json`, `mpc_v2_b1_tune15.json`, `v4_b1_*_tune15.json`)
- `reports/smoke_phase5_slotA/parity_report.json` & `submission.parquet`
- `reports/smoke_phase5_slotB/parity_report.json` & `submission.parquet`
- `reports/pre_submission_audit/audit_summary.json`
- `data/generated/train_proc/` & `data/generated/audit_scenarios/` (inspect generated configs & scenario diversity)

### E. Final Packaged Kaggle Submission Deliverables
- `submissions/sub_final_slotA_v4_tight.ipynb` & `submissions/sub_final_slotA_v4_tight.py`
- `submissions/sub_final_slotB_v5_econp.ipynb` & `submissions/sub_final_slotB_v5_econp.py`

---

## Mandatory 7-Axis End-to-End Audit Checklist

### Axis 1 — Plan-to-Execution Traceability & `CLAUDE_PLAN_REVIEW.md` Closure Audit
1. Trace every phase in `IMPLEMENTATION_PLAN.md` and `Prompt/smart_buildings_manager_prompt.md` (Phases 0 through 6): verify which planned steps were executed verbatim, which were legitimately pivoted (e.g., Branch C ES neural residual → physics/calibrated Branch C′ `supervisory_v5`; `hedge_v1`/`supervisory_hedge` retired), and whether any planned safeguard was silently dropped.
2. Audit **every single finding** from `CLAUDE_PLAN_REVIEW.md` (`B1`, `B2`, `M1–M6`, `m1–m10`, `O1–O5`, and `§5.3` Slot A/B criteria): mark each as `CLOSED`, `PARTIALLY_CLOSED`, `BYPASSED`, or `REGRESSED` with exact `file:line` proof in the final code and deliverables.
3. Verify whether the `ahs_` sensor normalization bug that caused `v4_b1_*_tune15` to score `~0.041–0.042` was root-caused and cleanly fixed in `src/sb_ctrl/topology.py` / `io.py` without introducing any new assumption that could fail on unseen single-AHU or multi-AHU buildings.

### Axis 2 — Experimental Process, Data Hygiene & Anti-Leakage Audit
1. Audit `reports/folds.csv`, `reports/train_proc_folds.csv`, `scripts/make_folds.py`, `scripts/build_extreme_bank.py`, `scripts/build_audit_bank.py`, and `reports/experiment_log.csv` chronologically:
   - Confirm exact zero building overlap and zero weather-strip overlap across `tune` (15), `conf` (15), and `audit` (18), covering all 48 shipped strips.
   - Confirm `conf-15` and `audit-18` were evaluated **strictly once** per locked finalist, with zero post-`conf` or post-`audit` code/hyperparameter edits.
   - Audit the `code_hash` transition in `reports/experiment_log.csv`: `v4_tight_fix_tune15` ran on `code_hash=22f5729ee7cdf4d9`, whereas `v4_tight_proc`, `v4_tight_conf15`, and `v4_tight_audit18` ran on `code_hash=153a43253d69995a`. Determine whether any code change between those hashes could alter `supervisory_v4_tight` behavior, making `tune-15` non-comparable to locked `153a43253d69995a`.
   - Audit the Phase 4 decision to flip Slot A (`v4_tight`) and Slot B (`v5_econp`) after `conf-15`: does swapping the ordering of two already-locked finalists introduce selection bias, or is it statistically justified given `train_proc` `CVaR20`, `conf-15` `b1/fairbanks_1`, and `audit-18` confirmation?
   - Audit `data/generated/audit_scenarios/` (`building_audit_1..6`): inspect their `config.yaml`/`config.gin` (zones, AHUs, floor area, facade/thermal mass, `Boiler` vs `ASHP`, schedules, climates) and evaluate whether `audit-18` is genuinely representative of hard unseen Kaggle test buildings or suspiciously easier than `conf-15` (`0.00% >5K` on `audit-18` vs `0.21%/2.06%` on `conf-15`).

### Axis 3 — Final Code, Physics & Unseen-Test Edge-Case Verification
Independently inspect `src/sb_ctrl/io.py`, `topology.py`, `observer.py`, `policies/supervisory.py`, `policies/hedge.py`, `policies/mpc.py` against `data/raw/smart_buildings/`:
1. Verify Slot A (`supervisory_v4_tight`) and Slot B (`supervisory_v5` with locked `v5_econp` kwargs) end-to-end:
   - Check why `v5_econp` suffered `2.06% >5K` (`worstK=11.36 K`) on `conf-15` (`b1/fairbanks_1`) and `3.10% >5K` (`worstK=10.79 K`) on `train_proc` while `v4_tight` held `0.21%` / `0.71%`. Is there a structural bug in `v5_econp`'s `tau`-bank/UA observer, `vent_debt_weight=0.50`, or `gas_weight_scale=0.90` that could blow up on extreme unseen test scenarios?
   - Check **ASHP (`HeatSourceType.ASHP`)** handling in BOTH Slot A (`v4_tight`) and Slot B (`v5_econp`) against `data/raw/smart_buildings/smart_control/simulator/air_source_heat_pump.py`: were ASHP buildings ever evaluated across multi-step episodes, or only 1-step synthetic stress tests? Could either slot misbehave on an unseen ASHP test building (e.g., water setpoint limits, zero-lag detection, COP/electric marginal cost weights, `hws_on` behavior)?
   - Check **occupancy zero-level self-calibration (`B1`)**, `warm_standby`, holiday/departure heuristics (`m3`), timezones/DST, non-default `morning_start_hour`/`evening_start_hour`, non-contiguous room IDs, missing/mismatched `floor_plan`/`zone_map`, single-AHU (`ahu_1_*`) vs multi-AHU (`ahs_ahu_1_*`), `NaN/Inf` observations, and action bounds clipping.
   - Verify whether any stale or dead code in `src/sb_ctrl/` gets unnecessarily bundled into final submissions or creates risk.

### Axis 4 — Quantitative Results & Cross-Document Reconciliation
Cross-check EVERY reported metric across all summary documents against raw machine artifacts:
1. Recompute summary metrics (`MAE`, `CVaR20`, `0.6*p`, `0.2*c`, `0.2*e`, `>5K%`, `worstK`, per-building means, win counts, `max_identity_err`) directly from `reports/rollouts/*.json` and compare them against:
   - `reports/experiment_log.csv`
   - `PROJECT_BOARD.md` & `PROJECT_BOARD.html`
   - `reports/submission_decision.md`
   - `PRE_SUBMISSION_REVIEW.md`
   - `submissions/DESCRIPTION.md`
   - `reports/pre_submission_audit/audit_summary.json`
2. Flag ANY discrepancy, rounding mismatch, stale label (e.g., Phase 3E table roles vs Phase 4 flipped Slot A/B roles), missing baseline (`train_proc` / `audit-18` `pid_water` anchors), or unverified claim.

### Axis 5 — Standalone Kaggle Submission Bundles & Inference-Server Contract
Inspect `submissions/sub_final_slotA_v4_tight.{ipynb,py}` and `submissions/sub_final_slotB_v5_econp.{ipynb,py}` directly (do NOT rely solely on `verify_artifacts.py`):
1. Decode/extract the embedded `sb_ctrl` modules from BOTH `.ipynb` and `.py` files and verify byte-for-byte / SHA-256 identity with `src/sb_ctrl/` (`code_hash = 153a43253d69995a`), plus verify `.ipynb` and `.py` agree with each other.
2. Verify exact `POLICY_NAME`, `POLICY_KWARGS`, and constructor dispatch in both notebooks.
3. Verify strict offline Kaggle compatibility:
   - Zero `smart_buildings` imports in policy/observer/topology code.
   - Zero network calls (`urllib`, `requests`, `http`, `socket`) or non-stdlib/non-Kaggle-preinstalled dependencies (check `scipy` / `numpy` / `polars` / `pandas` usage and pure-NumPy fallback).
   - Exact alignment with `data/raw/kaggle_evaluation/smart_buildings_inference_server.py` and `gateway.py`: `predict(...)` signature, `SmartBuildingsInferenceServer(predict)` lifecycle, `KAGGLE_IS_COMPETITION_RERUN` branch vs local rerun branch, scenario reset (`Policy` re-instantiation per scenario vs shared state), output schema/types, and zero extraneous files written outside Kaggle's expected output.
4. Verify `reports/smoke_phase5_slotA/parity_report.json` & `submission.parquet` and `reports/smoke_phase5_slotB/parity_report.json` & `submission.parquet` for schema, NaNs, row counts (`8,640` / `8,641`), and action-hash/reward parity.

### Axis 6 — Self-Audit Blind Spots & `< 9 h` Kaggle Runtime Risk
1. Critically audit `scripts/audit/verify_artifacts.py` and `PRE_SUBMISSION_REVIEW.md`: identify any check that was weak, tautological, overly narrow, or missed an important failure mode (e.g., checking `.py` but skipping `.ipynb` cells, checking synthetic 1-step stress instead of multi-step ASHP, checking `code_hash` only on subset of runs).
2. Investigate the **wall-clock projection discrepancy**:
   - Local gateway smoke reports `2.814 h` (Slot A) and `2.788 h` (Slot B) projected for 30 scenarios.
   - Yet `reports/experiment_log.csv` Speed HPC runs report `proj_259200_h` between `4.887 h` and `10.372 h` (`v4_tight_conf15 = 6.381 h`, `v5_econp_conf15 = 8.423 h`, `v4_tight_audit18 = 7.425 h`, `v5_econp_audit18 = 4.887 h`, `v5_econp_tune15 = 8.246 h`), with `policy_max_ms_per_step` up to `7.15 ms`!
   - Decompose `sim_ms_per_step` vs `policy_ms_per_step` (CPU contention on shared Speed nodes vs single-threaded Kaggle CPU) and assess the **true risk of hitting Kaggle's 9-hour timeout** on 30 unseen scenarios (especially if hidden buildings have larger `(K, V)` or slower Kaggle CPUs).
3. Audit `scripts/speed/*.sbatch` and `submit_eval.sh` for reproducibility, isolation, and Speed HPC rule compliance.

### Axis 7 — Portfolio Orthogonality & Pre-Upload Strategic Verdict
1. Evaluate whether Slot A (`supervisory_v4_tight`) and Slot B (`supervisory_v5` `v5_econp`) are truly complementary across unseen climate/envelope/HVAC regimes, or whether they share correlated blind spots (e.g., both share `topology.py`, `io.py`, occupancy/holiday logic, `warm_standby`, and economizer/coil equations).
2. Compare achieved performance (`0.0063–0.0083` MAE vs `0.055–0.061` `pid_water` and `reports/oracle_bound.json`) and determine whether any realistic, low-risk fix is warranted before Kaggle upload—or whether both notebooks should be uploaded as-is immediately.

---

## Required Output Format (`CLAUDE_FINAL_AUDIT_REVIEW.md`)

Write your complete independent audit report to `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\CLAUDE_FINAL_AUDIT_REVIEW.md` using this exact structure:

1. **Executive Verdict:** `GO_UPLOAD` | `FIX_BEFORE_UPLOAD` | `NO_GO` + a clear 1-paragraph justification grounded in hard evidence.
2. **Summary Counts:** `BLOCKER: X | MAJOR: Y | MINOR: Z | OBSERVATION: W`
3. **End-to-End Lifecycle & `CLAUDE_PLAN_REVIEW.md` Closure Matrix:**
   - Table 1: Phases 0–6 Plan vs Execution status (`VERIFIED`, `DEVIATION_JUSTIFIED`, `GAP`, `FAILED`) with evidence paths.
   - Table 2: Every item from `CLAUDE_PLAN_REVIEW.md` (`B1`, `B2`, `M1–M6`, `m1–m10`, `O1–O5`, `§5.3`) with disposition (`CLOSED`, `PARTIALLY_CLOSED`, `BYPASSED`, `REGRESSED`) and exact `file:line` citations.
4. **Quantitative Results & Artifact Reconciliation Table:**
   - Independent recomputation from raw JSON/CSV/Parquet vs reported numbers across `PROJECT_BOARD.md`, `PROJECT_BOARD.html`, `submission_decision.md`, `PRE_SUBMISSION_REVIEW.md`, and `submissions/DESCRIPTION.md` (explicit `MATCH` / `MISMATCH` per metric).
5. **Runtime, Contract & Hidden-Test Edge-Case Verification Table:**
   - `PASS` / `RISK` / `FAIL` across: `Notebook & Embedded Hash Parity`, `Offline / Isolation AST`, `Kaggle Inference Server Lifecycle`, `ASHP Multi-Step Readiness`, `Extreme Cold / Tail Safety`, `Topology & Normalization Edge Cases`, `9-Hour Wall-Clock Margin`, `Anti-Leakage & Split Hygiene`, and `Self-Audit Completeness`.
6. **Detailed Findings (Grouped by `BLOCKER`, `MAJOR`, `MINOR`, `OBSERVATION`):**
   For each finding include:
   - **Title & Severity**
   - **Exact Evidence:** file paths + line numbers (and command/recomputation output if applicable)
   - **Concrete Impact on Kaggle Hidden Test or Scientific Validity**
   - **Exact Fix Required** (or explicit statement if safe to defer / leave as-is)
7. **Final Pre-Upload Action Plan for the User:**
   - Exact verdict on whether to upload `sub_final_slotA_v4_tight.ipynb` and `sub_final_slotB_v5_econp.ipynb` immediately or apply targeted fixes first (and if fixes are recommended, rank them strictly by risk reduction vs churn).

After writing `CLAUDE_FINAL_AUDIT_REVIEW.md`, print a brief summary in the terminal listing your verdict, severity counts, top findings, any numerical mismatches found, and the path to `CLAUDE_FINAL_AUDIT_REVIEW.md`.
````
