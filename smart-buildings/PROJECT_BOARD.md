# Smart Buildings Competition — Project Board

**Competition:** Kaggle *Smart Buildings Competition (NeurIPS 2026)* (`neurips-2026-smart-buildings`)  
**Metric:** MAE vs `0.0` of per-scenario mean rewards: $-\frac{1}{|S|}\sum_{s \in S} \bar{r}_s$, where $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$ (**lower is better**)  
**Evaluation:** `30` unseen scenarios (`6` unseen buildings × `5` unseen weather stations) × `8,640` 5-min steps (`259,200` total steps) · Offline Kaggle Notebook `<= 9h` (`internet=False`) · max `5 submissions/day` · select up to `2 final submissions`  
**Current Phase:** **Trial 3 (`v7`) Stage 3C Stack Sweep 55.4% LIVE (`v3_stage3c_stack`, `257/464` at 19:53 UTC, `1792918`/`1792919`) — Early Preview First Clean `PASS` (`v7c_03_qcm_ff100`: `J_rel = -1.38%`, `tune15 = -2.25%`, `hot = -2.62%`) | V2 (`0.01013`, `59272988`) & V1 (`0.01032`, `59216721`) Locked** · **Stage 3C Telemetry (`19:53 UTC`):** Array `1792918` (`0-463%28`, `code_hash = 2e740845abcfd609`) reached **`257/464` (`55.4%`)**, `28` running, `177` pending, `2` held (`1792918_62, _63` in `v7c_02_qcm_ff85` stuck in SLURM `db_index` lock; `1792918_57` released), `0` failed, `<= 29/32` CPUs, ETA ~`21:35–22:20 UTC`. Local `19:30 UTC` scratch preview (`5/16` complete configs, exact `29/29` parity `0.0`): **`v7c_03_qcm_ff100` = `PASS`** (`J_rel = -1.38%`, `tune15 = -2.25%`, `P(beat) = 1.000`, `hot = -2.62%` [`Singapore -4.49%`, `Phoenix -2.95%`], `mild = -2.82%` [`Atlanta -3.98%`, `Denver -1.52%`], `cold = -0.07%`, `ashp = 0.00%`, `hotCE = -0.08%`, `new>5K = 0`, `worse>5K = 0`, `max_dWK = +0.17 K`, `24/29` wins, `pol_ms = 3.01`), while `v7c_04..06` (`decomp_*`) rejected and partial `v7c_07_qcm_cl273_lock1` (`24/29`) tracks even stronger (`-1.83%`, `0` tail regressions). After drain + `_62, _63` rescue (if needed), pull `summary.{md,json}` and draft `Prompt/v3_stage3c_imp_evaluator.md` for multi-LLM audit before Stage 3C-2 or one-shot holdouts. · **Locked Baselines:** V2 Slot A (`59272988`, `0.01013`) and V1 Slot A (`59216721`, `0.01032`) stay untouched. · **Action Required Before `2027-01-15 23:59 UTC`:** Manually select top 2 final submissions (`59272988` + `59216721`, or promoted `v7`) in the Kaggle website UI.  
**Local Environment (2026-12-14 — macOS):** Workspace (`/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`), `data/raw/` & `data/generated/`, and `.venv/` (Python `3.12.16`, `opencv-python-headless==4.14.0.94`) restored and verified via `scripts/test_core.py` (`5/5 PASS`); `reports/folds.csv` has LF line endings on macOS (`verify_v2_artifacts.py` SHA-256 vs Windows CRLF).  
**Version 2 Plan & Visual Boards:** [IMPLEMENTATION_PLAN_V2.md](IMPLEMENTATION_PLAN_V2.md) (V2 roadmap & outcomes) · [V2 Pre-Registration](reports/v2_preregistration.md) · [External Review](V2_M4_EVALUATOR_REVIEW.md) · [METHODOLOGY_V2_BOARD.html](METHODOLOGY_V2_BOARD.html) (V2 plain-English board) · [Round 2 Research Synthesis](reports/deep_research/ROUND2_RESEARCH_SYNTHESIS.md) · [PROJECT_BOARD.html](PROJECT_BOARD.html) (V1 status) · [METHODOLOGY_BOARD.html](METHODOLOGY_BOARD.html) (V1 flowchart)

---

## Gated Lifecycle Status

| Phase | Gate | Status | Key Artifact(s) |
| :---: | :--- | :---: | :--- |
| **0** | Charter, Physics Audit, EDA & Gateway Smoke | **DONE** | [`COMPETITION_BRIEF.md`](COMPETITION_BRIEF.md), [`scripts/eda.py`](scripts/eda.py), [`reports/eda_summary.json`](reports/eda_summary.json), [`reports/eda_summary.txt`](reports/eda_summary.txt), [`scripts/smoke_gateway.py`](scripts/smoke_gateway.py), [`reports/smoke_phase0/smoke_report.json`](reports/smoke_phase0/smoke_report.json) |
| **1** | Architecture & Cross-Building Validation Plan | **DONE** | [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) |
| **2** | Adversarial Plan Review Gate | **DONE** | [`IMP_REVIEW.md`](IMP_REVIEW.md), [`CLAUDE_PLAN_REVIEW.md`](CLAUDE_PLAN_REVIEW.md) |
| **3** | Clean Baselines, Branch C′ Calibration & Slot B Selection | **DONE** | `src/sb_ctrl/`, `reports/folds.csv`, `reports/train_proc_folds.csv`, `reports/experiment_log.csv` |
| **4** | Policy Portfolio, `conf-15` Confirmation & Selection | **DONE** | [`reports/submission_decision.md`](reports/submission_decision.md), `v4_tight_conf15.json`, `v5_econp_conf15.json` |
| **5** | Independent Pre-Submission Audit & `audit-18` | **DONE (`GO`)** | [`PRE_SUBMISSION_REVIEW.md`](PRE_SUBMISSION_REVIEW.md), [`CLAUDE_FINAL_AUDIT_REVIEW.md`](CLAUDE_FINAL_AUDIT_REVIEW.md), [`scripts/audit/verify_artifacts.py`](scripts/audit/verify_artifacts.py), `v4_tight_audit18.json`, `v5_econp_audit18.json` |
| **6** | V1 Packaging & Submission Lock | **SUBMITTED** (2026-12-01; Public LB A `0.01032` / B `0.01046`) | [`submissions/DESCRIPTION.md`](submissions/DESCRIPTION.md), [`submissions/sub_final_slotA_v4_tight.ipynb`](submissions/sub_final_slotA_v4_tight.ipynb), [`submissions/sub_final_slotB_v5_econp.ipynb`](submissions/sub_final_slotB_v5_econp.ipynb), [`Prompt/smart_buildings_prediction_prompt.md`](Prompt/smart_buildings_prediction_prompt.md) |
| **V2 (2A–2C)** | V1 Energy Diagnostic, `v2_stress` & `v6_switched_mpc` Slot A | **DONE (Promoted)** | `src/sb_ctrl/observer_v2.py`, `src/sb_ctrl/policies/switched_mpc.py`, `reports/v2_stress_folds.csv`, `V2_M4_EVALUATOR_REVIEW.md` |
| **V2 (2D–2E)** | Slot B Evaluation, Holdout `conf-15`/`audit-18` & Kaggle Upload | **SUBMITTED & SCORED** (Ref `59272988` Public LB **`0.01013`**; Slot B keeps V1 `59216721`) | [`submissions/sub_v2_slotA_switched_mpc.ipynb`](submissions/sub_v2_slotA_switched_mpc.ipynb), [`reports/v2_preregistration.md`](reports/v2_preregistration.md), [`reports/v2_slotB_prereg_eval.json`](reports/v2_slotB_prereg_eval.json), [`reports/v2_phase2e_prereg_eval.json`](reports/v2_phase2e_prereg_eval.json) |
| **V3 (3A & 3A-IMP)** | Stage 3A Diagnostics, 3-LLM Adversarial IMP & Night-1 Sweep | **DONE (`609/609`)** — Zero-code `c11` topped at `-0.04%` (`J_rel`) | [`IMPLEMENTATION_PLAN_V3.md`](IMPLEMENTATION_PLAN_V3.md), [`reports/sweeps/v3_night1_v2_kwargs/summary.md`](reports/sweeps/v3_night1_v2_kwargs/summary.md), `scripts/speed/submit_sweep.sh` |
| **V3 (3B)** | Sibling `sb_ctrl_v3` LOI (`319/319`) & Stage 3B-v2 (`290/290`) | **DONE (`609/609`)** — `v7b_05_L1_lock1step` reached `-1.36%` `J_rel` (`-2.01%` `tune15`, `27/29` wins) | [`src/sb_ctrl_v3/`](src/sb_ctrl_v3/), [`reports/sweeps/v3_stage3b_loi/summary.md`](reports/sweeps/v3_stage3b_loi/summary.md), [`reports/sweeps/v3_stage3b_v2/summary.md`](reports/sweeps/v3_stage3b_v2/summary.md) |
| **V3 (3C)** | Stage 3C `L1_qcm_ff` + Cold-Safe Stack Sweep (`464` Tasks) | **RUNNING (`1792918`/`1792919`)** — `257/464` (`55.4%`) at 19:53 UTC; preview **`v7c_03_qcm_ff100` `PASS`** (`J_rel=-1.38%`, `tune15=-2.25%`) | [`scripts/build_v3_stage3c_stack_manifest.py`](scripts/build_v3_stage3c_stack_manifest.py), [`reports/sweeps/v3_stage3c_stack/manifest.json`](reports/sweeps/v3_stage3c_stack/manifest.json) |

---

## Verified Phase 0 Anchors

- **Environment & Namespace:** Python `3.12.13` (`.venv/` via `uv`), competition code isolated under [`src/sb_ctrl/`](src/sb_ctrl/__init__.py) to avoid shadowing `data/raw/smart_buildings`.
- **Gateway Smoke Test ([`scripts/smoke_gateway.py`](scripts/smoke_gateway.py)):** **PASS** on `evaluation_scenarios/building_train_1/atlanta_2` (`48` steps): schema `{"row_id": String, "reward": Float32}`, `gateway_reward = 0.0`, `direct_reward = 0.0`, `abs_diff = 0.0`, `gateway_wall_s = 6.273 s`.
- **Determinism & Reward Identity ([`scripts/eda.py`](scripts/eda.py)):** `abs(r1 - r2) == 0.0` (480 steps × 2), `max_identity_err = 4.77e-8` (and `< 1e-5` across all 55 full 8,640-step rollouts).
- **Track A (`pid_water`, all 30 training scenarios):**
  - **Overall MAE vs 0:** **`0.057872`** (`0.6*p = -0.035346`, `0.2*c = 0.012514`, `0.2*e = 0.010012`)
  - **Diagnostics:** `14.4%` energy spent unoccupied (`5,509.6 / 8,640` steps have zero occupants), `14.70%` occupied steps `> 5 K` out of band, `pol_ms = 0.306 ms/step` (`46.32 ms/step` single-core sim / `72.57 ms/step` 8-worker sim -> ~`3.3–5.2 h` across 259,200 steps).
- **Track B (6-policy × 5-station matrix, `building_train_8` & `building_train_7`):**
  - `pid_water`: `0.08181` · `fixed_setpoint`: `0.09693` · `pid`: `0.10018` · `bang_bang`: `0.26151` · `all_off`: `1.14920` · `transfer`: `1.14924`

---

## Phase 3 Benchmark Progression (Frozen CV: `tune` vs Anchor `pid_water`)

- **Frozen Split Anchors ([`reports/folds.csv`](reports/folds.csv)):** `pid_water` `tune_fast` MAE = `0.077772` (6 scenarios), `tune` MAE = `0.055122` (15 scenarios), `conf` = `0.060621` (15 scenarios, untouched until candidate confirmation), `audit` = 18 scenarios (locked).
- **`supervisory_v1` (`supervisory_v1_tfast`, `tune_fast`):** MAE = `0.104038` (`p=-0.053062`, `>5K=64.77%`) — **FAILED** vs `pid_water` due to 1-step zone sensor delay causing 4-step Nyquist oscillations on small zones.
- **`supervisory_v2` (2R2C delay-compensated exact-physics, `supervisory_v2_tfast`, `tune_fast`):** **MAE = `0.010348`** (`7.52x` better than `pid_water`; `p=-0.000546`, `>5K=0.016%`, `pol=0.668 ms/step`). Gateway 48-step parity: **PASS** (`abs_diff = 0.0`, `gateway_wall_s = 5.923 s`).
- **`supervisory_v2_tune` (15-scenario `tune` on Speed HPC):** **MAE = `0.006904`** (`8.0x` better than `pid_water` `0.055122`, **15/15 wins**, `p=-0.000614`, `c=0.003350`, `e=0.002940`, `>5K=0.0064%`, `unocc_energy_share=17.29%`, `proj_259200_h=6.10 h`).
- **`supervisory_v3` (`supervisory_v3_tfast`, `tune_fast`):** MAE = `0.010228` (`p=-0.001680`, `c=0.003926`, `e=0.004621`, `>5K=2.15%`, `worstK=9.36`, `unocc=11.55%`, `pol=0.634 ms/step`) — cut `c+e` by `12.8%` vs `v2_tfast`, but fixed short `0.65h` precond caused Fairbanks cold-start `>5K` excursions.
- **`mpc_pulse_v1` (`mpc_pulse_v1_tfast`, `tune_fast`):** MAE = `0.011384` (`p=-0.002391`, `c=0.004089`, `e=0.004904`, `>5K=0.69%`, `worstK=16.33`, `unocc=10.07%`, `pol=1.341 ms/step`) — unbounded 1-step future recovery skipped morning pre-heating before `06:00`.
- **`supervisory_v4` (`tune_fast` sweep on Speed HPC):**
  - **`supervisory_v4_tight_tfast`:** **MAE = `0.009435`** (`8.24x` better than `pid_water`, **best overall**; `p=-0.000271`, `c=0.004116`, `e=0.005047`, `>5K=0.12%`, `worstK=6.83`, `unocc=25.04%`, `worst_mae=0.022106`, `pol=1.174 ms/step`, `proj=4.35 h`).
  - **`supervisory_v4_econ_tfast`:** MAE = `0.009466` (`p=-0.000512`, `c=0.004044`, `e=0.004910`, `>5K=1.06%`, `worstK=8.38`, `unocc=24.06%`, `worst_mae=0.021840`, `pol=1.065 ms/step`).
  - **`supervisory_v4_base_tfast`:** MAE = `0.009600` (`p=-0.000342`, `c=0.004134`, `e=0.005125`, `>5K=0.08%`, `worstK=6.78`, `unocc=25.66%`, `worst_mae=0.022622`, `pol=1.159 ms/step`).
- **`mpc_pulse_v2` (`mpc_pulse_v2_tfast`, `tune_fast` on Speed HPC):** **MAE = `0.010124`** (`p=-0.000465`, `c=0.004296`, `e=0.005364`, **`>5K=0.00%`** across all 6 scenarios, **`worstK=1.95`**, `unocc=27.85%`, wins `singapore_7` `0.005508`, `pol=2.618 ms/step`, `proj=3.39 h`). *(Note: pre-3D `tune_fast` was 5/6 `building_train_8` and lacked B1/m2/m3 fixes.)*

---

## Phase 3D-0 & 3D-1: Plan Reconciliation, Parity & Clean `tune-15` Baseline

- **Blockers & Majors Reconciled (`CLAUDE_PLAN_REVIEW.md`):**
  - **B1 + m2 + m3 + Pure-NumPy (`src/sb_ctrl/`):** Added causal occupancy zero self-calibration (`occupancy_normalization_constant` invariant across `0` and `125`), replaced unoccupied full-off with `warm_standby` (`c_lo - 2.0 .. c_hi + 2.0`, `occ_weight = 0.30`), stripped `ahu_\d+_` prefixes (`m2`), made holiday/departure checks relative to schedule (`m3`), and added pure-NumPy morphology fallback. [`scripts/test_core.py`](scripts/test_core.py): **`5/5 PASS`** (including B1 exact action/reward invariance on `v4_tight` and `mpc_v2`).
  - **B2 Weekday Gateway Parity & Standalone Submission:** Fixed untruncated `8,641`-step episode loop and rebuilt [`scripts/build_submission.py`](scripts/build_submission.py). Full weekday episode on `building_train_8/atlanta_1` ([`reports/smoke_phase3d/parity_report.json`](reports/smoke_phase3d/parity_report.json)): **PASS** (`gateway = -0.0351029672`, `direct = -0.0351029658`, `abs_diff = 1.36e-09`, identical SHA-256 `action_hash`, `gateway_wall_s = 261.8 s`, projected 30-scenario runtime **`2.18 h`** `<= 9h`). Standalone [`submissions/sub_phase3d_supervisory_v4_tight.ipynb`](submissions/sub_phase3d_supervisory_v4_tight.ipynb) (and `.py`) passed `576`-step parity (`abs_diff = 1.14e-10`, [`reports/smoke_phase3d_sub576/parity_report.json`](reports/smoke_phase3d_sub576/parity_report.json)).
  - **M2 + M3 Reproducibility & Rebalanced CV:** Added `code_hash`, `git_sha`, `policy_kwargs`, split-neutral ledger columns (`reports/experiment_log.csv`), and rebalanced `tune_fast` (`2` scenarios each from `b2`, `b5`, `b8` in [`reports/folds.csv`](reports/folds.csv)). Presets `supervisory_v4_tight` and `supervisory_v4_econ` registered explicitly.
- **Note on Pre-Fix Runs:** Earlier `v4_b1_*_tune15` / `mpc_v2_b1_tune15` (`~0.041–0.042`) entries in [`reports/experiment_log.csv`](reports/experiment_log.csv) reflected a now-fixed `ahs_` sensor normalization bug in `src/sb_ctrl/topology.py`.
- **Clean Post-Fix `tune-15` Full-Month Sweeps (`Speed HPC`, `15` scenarios × `8,640` steps, `pid_water` anchor = `0.055122`):**

| Run (`policy`) | `tune-15` MAE | `CVaR20` | `0.6*p` | `0.2*(c+e)` | `>5K` | `worstK` | `b2 / b5 / b8` | `pol` mean / max | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v5_econp_tune15`** (`supervisory_v5` locked kwargs) | **`0.006346`** | `0.014669` | `-0.000309` | `0.006037` | `0.07%` | `7.75` | `0.00631 / 0.00356 / 0.00917` | `2.14 / 7.15 ms` | **Final Slot B (pre-conf A)** |
| `v5_def_tune15` (`supervisory_v5`) | `0.006347` | `0.014715` | `-0.000270` | `0.006077` | `0.05%` | `7.07` | `0.00630 / 0.00355 / 0.00919` | `2.96 / 8.17 ms` | Pre-conf Candidate |
| **`v4_tight_fix_tune15`** (`supervisory_v4_tight`) | `0.006347` | **`0.014626`** | `-0.000300` | `0.006048` | `0.05%` | `6.83` | `0.00631 / 0.00357 / 0.00916` | `1.64 / 2.76 ms` | **Final Slot A (pre-conf B)** |
| `v5_tcold_tune15` (`supervisory_v5` tcold kwargs) | `0.006349` | `0.014737` | `-0.000266` | `0.006084` | `0.05%` | `7.09` | `0.00631 / 0.00355 / 0.00919` | `2.84 / 3.98 ms` | Slot A Candidate |
| `v4_econ_fix_tune15` (`supervisory_v4_econ`) | `0.006367` | `0.014476` | `-0.000466` | `0.005901` | `0.43%` | `8.38` | `0.00642 / 0.00361 / 0.00907` | `2.17 / 3.89 ms` | Baseline |
| `sup_hedge_tune15` (`supervisory_hedge`) | `0.006413` | `0.014820` | `-0.000270` | `0.006143` | `0.00%` | `3.91` | `0.00635 / 0.00360 / 0.00929` | `2.20 / 6.67 ms` | Slot B Alt |
| `v5_base_tune15` (pre-observer-fix) | `0.006773` | `0.015443` | `-0.000572` | `0.006201` | `0.01%` | `6.28` | `0.00679 / 0.00394 / 0.00959` | `1.81 / 3.50 ms` | Superseded |
| `v5_econ_tune15` (pre-observer-fix) | `0.006780` | `0.015293` | `-0.000636` | `0.006143` | `0.02%` | `7.60` | `0.00678 / 0.00399 / 0.00957` | `2.48 / 7.24 ms` | Superseded |
| `hedge_v1_tune15` (`hedge_v1`) | `0.011391` | `0.025417` | `-0.002819` | `0.008572` | `0.00%` | `3.90` | `0.01072 / 0.00675 / 0.01671` | `5.00 / 7.82 ms` | Rejected |

- **Full 30-Day `train_proc` Extreme Bank (`8` scenarios × `8,640` steps, `-15/-18 K` Fairbanks, `+8 K` Phoenix, `heavy_masonry`, `curtain_wall`, undersized AHU):**

| Run (`policy`) | `train_proc` MAE | `CVaR20` | `0.6*p` | `0.2*(c+e)` | `>5K` | `worstK` | `curtain / b8_m18k` | `pol` mean / max | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v5_econp_proc`** (`supervisory_v5` locked kwargs) | **`0.025415`** | `0.045620` | `-0.001144` | `0.024272` | `3.10%` | `10.79` | `0.04168 / 0.04956` | `2.51 / 6.70 ms` | **Final Slot B (pre-conf A)** |
| `v5_def_proc` (`supervisory_v5`) | `0.025449` | `0.045629` | `-0.000942` | `0.024507` | `2.67%` | `9.37` | `0.04177 / 0.04949` | `1.97 / 3.02 ms` | Pre-conf Candidate |
| `v5_tcold_proc` (`supervisory_v5` tcold kwargs) | `0.025457` | `0.045603` | `-0.000827` | `0.024630` | `2.32%` | `9.35` | `0.04182 / 0.04938` | `1.92 / 3.05 ms` | Pre-conf Candidate |
| **`v4_tight_proc`** (`supervisory_v4_tight`) | `0.025572` | **`0.045204`** | `-0.000539` | `0.025034` | `0.71%` | `8.20` | `0.03992 / 0.05049` | `1.67 / 3.06 ms` | **Final Slot A (pre-conf B)** |
| `sup_hedge_proc` (`supervisory_hedge`) | `0.025946` | `0.046112` | `-0.000432` | `0.025514` | `0.38%` | `8.20` | `0.04101 / 0.05121` | `2.65 / 5.07 ms` | Slot B Alt |

- **Phase 4 One-Time `conf-15` Confirmation (`Speed HPC`, `15` held-out scenarios × `8,640` steps, `pid_water` anchor = `0.060621`):**

| Run (`policy`) | `conf-15` MAE | `CVaR20` | `0.6*p` | `0.2*(c+e)` | `>5K` | `worstK` | `b1 / b4 / b7` | Wins vs Anchor | `pol` mean / max | Final Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v4_tight_conf15`** (`supervisory_v4_tight`) | **`0.008289`** | **`0.022769`** | `-0.000399` | `0.007891` | `0.21%` | `7.27` | `0.01441 / 0.00443 / 0.00603` | `15/15` | `1.58 / 4.02 ms` | **Slot A (Primary)** |
| **`v5_econp_conf15`** (`supervisory_v5` locked kwargs) | `0.008927` | `0.026003` | `-0.001253` | **`0.007674`** | `2.06%` | `11.36` | `0.01635 / 0.00441 / 0.00602` | `15/15` | `2.56 / 5.13 ms` | **Slot B (Hedge)** |

- **Portfolio Selection (`reports/submission_decision.md`, `CLAUDE_PLAN_REVIEW.md` §5.3):**
  - **Slot A (`v4_tight`):** Promoted from pre-`conf` Slot B after winning held-out `conf-15` overall (`0.008289`, `7.31×` better than `pid_water`, `9/15` wins vs `v5_econp`), winning `conf-15` `CVaR20` (`0.022769`), winning `train_proc` `CVaR20` (`0.045204`, `0.71% >5K`), and holding `b1/fairbanks_1` (`-42 °C`) to `0.04541` (`p = -0.00218`, `3.14% >5K` vs `30.9%` for `v5_econp`).
  - **Slot B (`v5_econp`):** Calibrated `tau`-bank + UA + `vent_debt_weight=0.50` controller (pre-`conf` Slot A -> final Slot B; shares core topology/occupancy/solver stack with Slot A; ASHP detector falsely latches on boilers—already reflected in all logged scores; `comfort_margin_k=0.14`, `elec_weight_scale=0.85`, `gas_weight_scale=0.90`, `slab_rec_frac=0.08`, `max_cold_lead_h=3.0`); won `tune-15` (`0.006346`), `train_proc` mean (`0.025415`, `6/8` vs `v4_tight`), and `5/6` `conf` `phoenix`/`singapore` scenarios (Slot A wins `b4/phoenix_8`: `0.00172` vs `0.00176`; `14/15` non-arctic `conf` mean `0.005602` vs `0.005638`).
  - **Phase 5 Untouched `audit-18` Generalization (`Speed HPC`, `6` unseen procedural buildings × `18` unused weather strips incl. `minneapolis_{1..8}`, unseen geometries in mild-to-cold climates, `minneapolis_1` mean `-8.6 °C`, no Phoenix summer; deep-cold tail evidence comes from `conf` and `train_proc`):**

| Run (`policy`) | `audit-18` MAE | `CVaR20` | `0.6*p` | `0.2*(c+e)` | `>5K` | `worstK` | `b_audit_1 / 2 / 3 / 4 / 5 / 6` | `pol` mean / max | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v4_tight_audit18`** (Slot A) | **`0.006668`** | **`0.015286`** | `-0.000179` | `0.006489` | **`0.00%`** | `1.78` | `0.00880 / 0.01326 / 0.00530 / 0.00369 / 0.00225 / 0.00671` | `2.32 / 3.29 ms` | **`GO`** |
| **`v5_econp_audit18`** (Slot B) | `0.006847` | `0.016021` | `-0.000186` | `0.006661` | **`0.00%`** | **`1.13`** | `0.00873 / 0.01393 / 0.00537 / 0.00367 / 0.00231 / 0.00707` | `1.55 / 3.82 ms` | **`GO`** |

  - **Core Suite, Standalone Parity & Audits:** [`scripts/test_core.py`](scripts/test_core.py) `5/5 PASS`; dedicated `(K=12, V=120)` active latency `1.15 ms/step` (Slot A) and `1.76 ms/step` (Slot B); full `8,641`-step parity on smallest building `b8/atlanta_1`: Slot A `abs_diff = 3.64e-11` (`gateway 337.72 s / standalone 338.15 s`, `b8`-scaled `2.814 h`), Slot B `abs_diff = 9.42e-11` (`gateway 334.56 s / standalone 337.24 s`, `b8`-scaled `2.788 h`); independent building-mix local estimate `5.3–6.0 h` for `30` training-like scenarios (`4.68 h` audit-mix, policy `<= 3%` of step time; Kaggle hardware timing checked on commit run `building_train_1/atlanta_2`); [`PRE_SUBMISSION_REVIEW.md`](PRE_SUBMISSION_REVIEW.md) **`GO`**, [`CLAUDE_FINAL_AUDIT_REVIEW.md`](CLAUDE_FINAL_AUDIT_REVIEW.md) **`GO_UPLOAD`**.

---

## Version 2 (`v6_switched_mpc`) — Phases 2A–2E Complete (`code_hash = 2992711848bcfa11`, Kaggle Ref `59272988`)

- **Core Architecture ([`src/sb_ctrl/observer_v2.py`](src/sb_ctrl/observer_v2.py), [`src/sb_ctrl/policies/switched_mpc.py`](src/sb_ctrl/policies/switched_mpc.py)):**
  - Calibrated 2R2C Dual-KF + 30-min Joseph-form SPD IV-RLS + 5-`tau` bank + causal 24 h OAT forecast + zero-FP ASHP vs Boiler detector + exact B1-invariant Bayesian holiday/departure filter.
  - Vectorized mixed-mode 5-SAT (`285–296.5 K`) + analytical exact continuous `P_req(SAT, AHU)` search + full free-cooling/warm-OA economizer + KKT `(T_hw*, dp*)` boiler control (`310 K` zero-burner standby + JIT precharge + afternoon tank thermal drain) + per-AHU capacity-aware convex wakeup with `15 min` arrival lock, multi-day soak recovery, and weekend free-float + 12-block (`12 h`) batched ADMM Economic MPC.
  - **Verified Negative Results (Disabled by Default):** Deep AHU Pulse-Coast (`+11–24%` energy penalty due to linear `30%` OA flow + `35 °C` discharge cap), daytime `vent_debt_weight > 0`, and manual TOU slab over-cooling on flat tropical climates.
- **Verification Gates & Parity (Locked `code_hash = 2992711848bcfa11`, tag `v2-m4-slotA-2992711848bcfa11`):**
  - [`scripts/test_v2_core.py`](scripts/test_v2_core.py): **`8 / 8 PASS`** — AST zero `smart_buildings` isolation, `100% TP / 0% FP` ASHP detection, `310 K` zero-burner (`0.00 W` vs `427.2 W`), exact B1 invariance (`max_diff = 0.00e+00`), shifted `08:00–20:00` determinism, `(K=12, V=120)` active latency **`1.135 ms/step`** (`b2_85z_mean = 0.814 ms`, `p95 = 1.320 ms`), 10,000-step SPD RLS stability (`min_eig = 4.91e-06`).
  - [`scripts/test_core.py`](scripts/test_core.py): **`5 / 5 PASS`** (locked V1 files untouched).
  - [`scripts/audit/verify_v2_artifacts.py`](scripts/audit/verify_v2_artifacts.py): **`verdict: PASS`** (`170` immutable SHAs exact, `9` bundle modules `byte_exact_src_match: true`, `ipynb_bundle_exact: true`, `offline_ast_pass: true`, `v2_promotion_hash_mismatches: []`, `K12_V120_active = 1.184 ms/step`).
  - **`8,641`-Step Gateway Parity & Kaggle Commit:** Local `building_train_8/atlanta_1` parity ([`reports/smoke_v2_slotA/parity_report.json`](reports/smoke_v2_slotA/parity_report.json)) **`PASS`** (`gateway = -0.0042901658`, `direct = -0.0042901657`, `abs_diff = 1.78e-10`, identical SHA-256 `action_hash`); Kaggle live commit `building_train_1/atlanta_2` **`748 s`**, total reward `-25.3029` (`mean = -0.0029`).
- **Full 30-Day (`8,640`-Step) Benchmarks & One-Shot Holdout Confirmation vs Locked V1 `supervisory_v4_tight`:**

| Split (`# scenarios`) | V1 `supervisory_v4_tight` | **V2 `v6_switched_mpc`** | Delta vs V1 | Wins vs V1 | `CVaR20` (V1 → V2) | `>5K` (V1 → V2) | `worstK` (V1 → V2) | `pol_ms` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tune_fast` (`6`)** | `0.009219` (`v4_tight_tfast8640`) | **`0.008757`** (`v6_m4_admm_tfast`) | **`-5.02%`** | **`6 / 6`** | — | `0.118% → 0.021%` | `6.83 → 5.97 K` | `1.11 ms` |
| `tune_fast` no-ADMM (`6`) | `0.009219` | `0.008796` (`v6_m4_noadmm_tfast`) | `-4.59%` | `5 / 6` | — | `0.118% → 0.021%` | `6.83 → 5.97 K` | `1.09 ms` |
| **`tune-15` (`15`)** | `0.006347` (`v4_tight_fix_tune15`) | **`0.006076`** (`v6_m4_tune15`) | **`-4.28%`** | **`14 / 15`** | `0.01463 → 0.01380` (**`-5.67%`**) | `0.050% → 0.009%` | `6.83 → 5.97 K` | `1.21 ms` |
| **`v2_stress` (`6`)** | `0.017656` (`v4_tight_v2stress`) | **`0.016314`** (`v6_m4_v2stress`) | **`-7.60%`** | **`6 / 6`** | — | `0.00% → 0.00%` | `4.48 → 3.62 K` | `1.27 ms` |
| **`train_proc` (`8`)** | `0.025572` (`v4_tight_proc`) | **`0.023768`** (`v6_m4_train_proc`) | **`-7.06%`** | **`8 / 8`** | `0.04520 → 0.04112` (**`-9.03%`**) | `0.71% → 0.41%` | `8.20 → 8.06 K` | `1.37 ms` |
| **`conf-15` (`15`, one-shot)** | `0.008289` (`v4_tight_conf15`) | **`0.008051`** (`v6_slotA_conf15`) | **`-2.88%`** | **`13 / 15`** | `0.02277 → 0.02204` (**`-3.21%`**) | `0.21% → 0.00%` | `7.27 → 4.91 K` | `1.28 ms` |
| **`audit-18` (`18`, one-shot)** | `0.006668` (`v4_tight_audit18`) | **`0.006333`** (`v6_slotA_audit18`) | **`-5.02%`** | **`17 / 18`** | `0.01529 → 0.01414` (**`-7.48%`**) | `0.00% → 0.00%` | `1.78 → 2.42 K` | `1.26 ms` |

- **Phase 2D Slot B (`NO_GO:KEEP_V1_SLOTB`) & Phase 2E Promotion Outcomes:**
  - **Slot B Evaluation ([`reports/v2_slotB_prereg_eval.json`](reports/v2_slotB_prereg_eval.json)):** Per external review ([`V2_M4_EVALUATOR_REVIEW.md`](V2_M4_EVALUATOR_REVIEW.md)) & pre-registration ([`reports/v2_preregistration.md`](reports/v2_preregistration.md)), `v6_deepsets_dagger` was deferred and 3 gentle warm-up kwargs variants (`S1`–`S3`) were evaluated across `v2_stress` + `train_proc` + `tune_heldout`; all 3 returned `NO_GO` (`cold_0609_reduction_pct`: `10.03%`, `27.42%`, `32.95%` < `35%`, plus cold comfort tail failures). Locked V1 Slot A (`ref 59216721`, Public LB `0.01032`) stays as the second final backup without re-submission.
  - **Slot A Promotion & Kaggle Upload ([`reports/v2_phase2e_prereg_eval.json`](reports/v2_phase2e_prereg_eval.json)):** Zero post-hoc edits; passed every pre-registered Phase 2E gate (`PROMOTE = true`, cutting `b1/fairbanks_1` `>5K` from `3.14%` to `0.00%` and winning `13/15` on `conf-15` + `17/18` on `audit-18`). Pushed `kaggle_push_v2/slotA/` -> `orcunkoraliseri/sb-v2-slota-switched-mpc` v1, competition ref **`59272988`** (`SubmissionStatus.PENDING`). **Manually select `59272988` + `59216721` as top 2 finals in Kaggle UI before `2027-01-15 23:59 UTC`.**

## Version 3 (`v7`) — Stage 3A–3B Complete & Stage 3C Stack Sweep (`1792918`/`1792919`) Live on Speed `ps`

- **Plan & IMP Reviews:** [`IMPLEMENTATION_PLAN_V3.md`](IMPLEMENTATION_PLAN_V3.md) | [`Prompt/v3_plan_imp_evaluator_general.md`](Prompt/v3_plan_imp_evaluator_general.md) | [`V3_PLAN_IMP_REVIEW_CLAUDE_OPUS_5_5.md`](V3_PLAN_IMP_REVIEW_CLAUDE_OPUS_5_5.md) | [`V3_PLAN_IMP_REVIEW_GEMINI.md`](V3_PLAN_IMP_REVIEW_GEMINI.md)
- **Stage 3A Execution (Google Colab CLI `--high-mem`, `tune_fast` `6` scenarios × `8,640` steps):**
  - Cost & hygiene: **`0.12 CU` spent** (`1,777.56 -> 1,777.44 CU`, well under `<= 5.0 CU` Stage 3A cap); `No active sessions`, `Usage rate: 0.00/hr`, `Active assignments: 0`.
  - Direct `sbsim` V2 anchor exact match (`mean MAE = 0.008757`; `D1 = 1073.8 s`, `D2 = 733.0 s`), outputs archived in [`reports/v3_diagnostics/v2_cooling_and_residual_audit.md`](reports/v3_diagnostics/v2_cooling_and_residual_audit.md) ([`.json`](reports/v3_diagnostics/v2_cooling_and_residual_audit.json)) and [`reports/v3_diagnostics/v3_multistep_oracle_bound.md`](reports/v3_diagnostics/v3_multistep_oracle_bound.md) ([`.json`](reports/v3_diagnostics/v3_multistep_oracle_bound.json)).
- **3-LLM IMP Consensus (`REVISE_PLAN_BEFORE_STAGE3B`):**
  - **Resolved Blockers:** (`B1`) Speed HPC `squeue` CPU-cap accounting bug fixed via `scripts/speed/_cpu_cap.sh`, `submit_eval.sh`, and unified single-array `submit_sweep.sh` (`<= 28` workers + `1` gather `<= 29/32` CPUs); (`B2`) `N_min = V` holiday gate scales backwards and triggers `1/O_tot` lone-occupant cliffs -> replace with `1/V` Two-Stage standby (`+-1.8 K` -> late mild shutoff) + always-on holiday `freeze_guard_k` (`m7`); (`B3`) `phoenix_6`/`singapore_4` `0-OOB` (`73.7%`/`69.5%`) is active load at `SAT=11.97 C` / `P_static=200 Pa` (`83–90%` open dampers) -> veto peak-cooling pulse-coast, focus cooling gains on EoD (`17:30–19:00`) coast-down + mild-shoulder `200 Pa` cycling (`SAT_trim > sat_min + 2.5 K`).
  - **Killed Items:** Oracle Colab re-run (`+21%` energy bias), `E_wall` in 1-step KF (`r_wall ~ 0`), weekday/Monday KOH ILC, rolling conformal margins, 5-day `LF` slices + Co-Kriging/PCE/Shapley/`log1p`, and Track A (`Stage 3D`) Colab GPU neural residual.
- **Night-1 Zero-Code V2 Sweep (`COMPLETE`, `609/609`, Speed `ps`, `0.00 CU`):**
  - **SLURM Ledger:** Preflight `1789763` (`COMPLETED 0:0`, `00:02:40`), primary array `1789766` (`588/588` across 28 scenarios), fixed Windows backslash `\` -> `/` in `data/generated/v2_stress/v2_stress/v2_light_steel_minn/config.gin`, backfill array `1791462` (`21/21 COMPLETED`), gather `1791463` (`COMPLETED 0:0`, `00:00:25`). Peak CPUs `<= 29/32`.
  - **Verified Findings ([`reports/sweeps/v3_night1_v2_kwargs/summary.md`](reports/sweeps/v3_night1_v2_kwargs/summary.md), [`.json`](reports/sweeps/v3_night1_v2_kwargs/summary.json)):**
    - Exact anchor parity (`checked_scenarios=29`, `max_abs_mae_diff=0.0`); `5` configs passed (`c11_ksig_085` best at `-0.04%` `J_rel`, `-0.07%` `J_abs`, `16/29` wins, `p=0.999`, `+0.00 max_dWK`, `2.14 ms/step`; `c10_ksig_045` `-0.02%` `J_rel`).
    - Removing preheat lock blindly (`c15_plock_000`) improved all 4 regime means (`-0.27%` `J_rel`, `24/29` wins, `hot -0.08%`, `mild -0.49%`, `cold -0.35%`, `ashp_ood -0.15%`) **but failed** `worse_gt5k=2`, `+1.13 K max_dWK` (`REJECT:REGIME_REGRESS,NEW_GT5K,WORSTK_TAIL`); V2's `250–350 Pa` pulse negative control (`c20_pulse_negctrl`) failed `HOT_CE_REGRESS (+0.07%)` and `regret_06_09 +21.61%`.
    - **Gate Decision:** Zero-code V2 kwargs headroom is exhausted (`<= -0.04%`); proceed to **Stage 3B** modular code implementing `L1`–`L5`.
- **Stage 3B-1 (`v3_stage3b_loi`, `COMPLETE`, `319/319`) & Stage 3B-v2 (`v3_stage3b_v2`, `COMPLETE`, `290/290`, Speed `ps`, `0.00 CU`):**
  - **Sibling Package [`src/sb_ctrl_v3/`](src/sb_ctrl_v3/):** Built [`graph_priors.py`](src/sb_ctrl_v3/graph_priors.py), [`observer_v3.py`](src/sb_ctrl_v3/observer_v3.py), [`switched_mpc_v7.py`](src/sb_ctrl_v3/switched_mpc_v7.py), and [`__init__.py`](src/sb_ctrl_v3/__init__.py), keeping Locked V2 `src/sb_ctrl/` (`2992711848bcfa11`) untouched.
  - **`v3_stage3b_loi` (`1791541`/`1791542`/`1791543`, [`reports/sweeps/v3_stage3b_loi/summary.md`](reports/sweeps/v3_stage3b_loi/summary.md)):** `319/319` `COMPLETED`, `0.0` anchor parity; `v7_04_L4_only` passed (`-0.05%` `J_rel`, `17/29` wins), `v7_05_L5_only` scored `-0.37%` `J_rel` (`26/29` wins, beating V2 on all 4 regimes & 5 stations with `worse_gt5k=1` only on `-57 °C` `b2_fairbanks_m15k`), and `L1`/`L2` bugs were diagnosed.
  - **`v3_stage3b_v2` (`1791903`/`1791904`/`1791905`, [`reports/sweeps/v3_stage3b_v2/summary.md`](reports/sweeps/v3_stage3b_v2/summary.md)):** `290/290` `COMPLETED`, `0.0` anchor parity; `v7b_05_L1_lock1step` hit **`J_rel = -1.36%`**, **`tune15 = -2.01%`**, **`27/29` wins**, all 4 regimes & 5 stations negative (`hotCE = -0.15%`, `new>5K = 0`, `pol_ms = 2.67`), missing `PASS` only via cold-morning `worse_gt5k=3` / `max_dWK=+0.57 K`. `L1_wake` regressed `+5.92%..+7.23%` (killed); `L5_fixed` (`263.15 K` cutoff) disabled normal Fairbanks holidays.
- **Stage 3C Stack Build & Live Speed `ps` Sweep (`v3_stage3c_stack`, `RUNNING`, `257/464` = `55.4%`, `0.00 CU`):**
  - **Code (`code_hash = 2e740845abcfd609`):** Added 1-step-delay-aligned `L1_qcm_ff` (`_apply_qcm_feedforward` preserving V2's zero-drift `q_load` EMA), `l1_decomp_cold_safe`, `cold_lock_t_out_k`, and `l5_polar_standby_k = 238.15 K`. Local [`scripts/test_v3_core.py`](scripts/test_v3_core.py) **`8/8 PASS`** (`cont_diff=0.0`, `disc_diff=0`, `(K=12, V=120)` `mean = 1.943 ms/step`, `p99 = 5.207 ms/step`, PEP 8 `<= 88` chars, V2 hash `2992711848bcfa11` intact) + `test_speed_sweep_harness.py` **`3/3 PASS`**.
  - **Speed `v3_stage3c_stack` Ledger (`19:53 UTC`):** Preflight `1792907` (`COMPLETED 0:0`, `00:00:40`), array **`1792918`** (`0-463%28`, **`257/464` completed**, `28` running, `177` pending, `2` held `1792918_62, _63` in SLURM `db_index` lock, `0` failed; `1792918_57` released), gather **`1792919`** (`PENDING`, `afterany:1792918`, `<= 29/32` max CPUs, ETA ~`21:35–22:20 UTC`).
  - **Early Local Preview (`19:30 UTC` `224/464` snapshot, `5/16` complete configs, exact `29/29` parity `max_abs_mae_diff = 0.0`):**
    - **`v7c_03_qcm_ff100` (`PASS` — First Full-Gate Clean Pass):** **`J_rel = -1.38%`**, **`tune15 = -2.25%`**, `P(beat) = 1.000`, `24/29` wins, `hot = -2.62%` (`Singapore -4.49%`, `Phoenix -2.95%`), `mild = -2.82%` (`Atlanta -3.98%`, `Denver -1.52%`), `cold = -0.07%` (`Fairbanks -0.39%`), `ashp = 0.00%`, `hotCE = -0.08%`, `new>5K = 0`, `worse>5K = 0`, `max_dWK = +0.17 K`, `pol_ms = 3.01`. Cuts `singapore_4` OOB `19.43% -> 3.04%` (`-4.89%` MAE) and `phoenix_6` comfort regret by `77%` (`-3.10%` MAE) at zero extra energy.
    - **`v7c_04..06` (`decomp_*`):** all `REJECT` (`worse>5K = 1`, `max_dWK = +0.52..+0.97 K`).
    - **Partial Signals:** `v7c_07_qcm_cl273_lock1` (`24/29`) tracks even stronger at `-1.83%` unweighted mean (`new>5K = 0`, `worse>5K = 0`, `max_dWK = +0.34 K`); `v7c_01_L5_238K` (`28/29`) `-0.35%` pure energy/carbon cut (`25/28` wins, `1` `worse>5K` on `-57 °C` `proc_shift__b2_fairbanks_m15k`, `worst_k` unchanged `8.06 K`); `v7c_08..15` still executing.
  - **Next Step After Drain:** Rescue `1792918_62, _63` via 2-CPU `--array=62,63%2` + 1-CPU gather if SLURM `db_index` lock persists once `462/464` finish; pull `< 100 KB` `reports/sweeps/v3_stage3c_stack/summary.{md,json}`, analyze all 16 configs, and draft `Prompt/v3_stage3c_imp_evaluator.md` for multi-LLM audit before Stage 3C-2 refinement or Stage 3E pre-registered one-shot holdouts.



