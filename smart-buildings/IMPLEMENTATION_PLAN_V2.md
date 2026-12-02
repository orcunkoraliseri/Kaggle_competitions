# Version 2 (`v6`) Implementation Plan — Smart Buildings Competition (NeurIPS 2026)

**Date:** 2026-12-02  
**Status:** **Phases 2A–2C (Milestones 1–4) COMPLETE** (`code_hash = 2992711848bcfa11`; `28/29` full 30-day wins vs V1 across `tune-15` `-4.28%`, `tune_fast` `-5.02%`, `v2_stress` `-7.60%`, `train_proc` `-7.06%`; `test_v2_core.py` `8/8 PASS`; `test_core.py` `5/5 PASS`; `verify_v2_artifacts.py` `PASS`; `conf-15` & `audit-18` untouched). **Awaiting external review** ([`Prompt/v2_m4_evaluator_review_prompt.md`](Prompt/v2_m4_evaluator_review_prompt.md)) before Phase 2D (Slot B) and Phase 2E (`conf-15` / `audit-18` + Kaggle packaging).  
**Workspace:** `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\`  
**Evidence Base:** [`reports/deep_research/ROUND2_RESEARCH_SYNTHESIS.md`](reports/deep_research/ROUND2_RESEARCH_SYNTHESIS.md), [`reports/submission_decision.md`](reports/submission_decision.md), [`CLAUDE_FINAL_AUDIT_REVIEW.md`](CLAUDE_FINAL_AUDIT_REVIEW.md)  
**Target:** Close the Public LB gap from First-Trial **Rank `490 / 689` (`0.01032`, `supervisory_v4_tight`)** toward **Top 10% (`0.00919`) / 1st Place (`0.00837`)**, while building a genuinely orthogonal Slot B and clean artifacts for the `$15,000` OpenReview Paper Track (due **Jan 15, 2027**).

---

## Strict Immutability & Guardrails

1. **Locked V1 Artifacts (NEVER EDIT):**
   - `submissions/sub_final_slotA_v4_tight.{py,ipynb}` and `submissions/sub_final_slotB_v5_econp.{py,ipynb}`
   - `kaggle_push/`, `data/raw/`, `reports/folds.csv`
   - `src/sb_ctrl/observer.py` and `src/sb_ctrl/policies/supervisory.py` (V1 baselines must remain bit-for-bit intact; `scripts/test_core.py` must continue passing `5/5`).
2. **Leakage Discipline:** Do **not** touch `conf-15` or `audit-18` during development or ablations. Promote only after passing pre-registered `tune-15`, `train_proc`, and `v2_stress` gates.
3. **Speed HPC Rules:** Strictly **zero compute on `speed-submit*` login nodes**; retain `#SBATCH -t 7-00:00:00` in all `.sbatch` files; enforce `<= 32` shared CPUs across `R,PD` jobs via `scripts/speed/submit_eval.sh` (refusing submission when full). While external account jobs occupy `>= 32` CPUs, run rollouts locally with `max_workers=6..8`.
4. **Kaggle Final Selection Reminder:** Because 2 V1 submissions already exist on Kaggle, submitting any V2 notebook (`>= 3` total entries) requires manually re-selecting the top 2 finals in the Kaggle website UI before **Jan 15, 2027**.

---

## Why V1 Hit `0.01032` & Core Diagnostic Hypotheses

- **Energy+Carbon Dominates Loss (`95–97%`):** On `v4_tight`, comfort regret `0.6*p_t` is only `2.7–4.8%` of total MAE, whereas `0.2*(c_t + e_t)` is `95.2–97.3%`.
- **Unoccupied Energy Share (`14–54%`):** Cold scenarios burn `34–54%` of all energy during unoccupied steps (`denver_1`: `53.7%`, `fairbanks_3`: `49.0%`, `fairbanks_8`: `46.7%`, `fairbanks_2`: `45.2%`, `atlanta_1`: `41.5%`).
- **Four Structural Causes Confirmed Against Simulator Code:**
  1. `Boiler.apply_heat_draw()` (`boiler.py:138-180`) ignores `run_command == OFF` and keeps firing to hold `T_hw_sp` unless `T_hw_sp` is simultaneously lowered to `310.0 K`. Meanwhile `v4_tight` starts boiler precharge (`335–345 K`) up to `3.0 h` before `06:00` (`supervisory.py:1084`).
  2. `warm_standby` (`occ_weight=0.30`, `[292, 299] K`) remains active on US holidays (`07:45` fixed delay in `observer.py:460`) and after afternoon departures, burning unnecessary energy when `total_occupancy == 0` implies `p_t == 0` identically.
  3. Continuous low-load AHU operation near `d >= 0.10`, `P_stat >= 200 Pa`, `1 - r >= 0.30` forces continuous fan power and `30%` outdoor air conditioning even when intermittent high-damper (`d -> 1.0`) ON/OFF pulsing can cut part-load cost by `38–70%` and deadband holding cost by `100%`.
  4. Myopic 1-step candidate evaluation omits 12-hour 2R2C thermal-mass value, causal diurnal `T_out` economizer/COP arbitrage, and capacity-bounded cold-start recovery horizons (`v5_econp`'s `3.0 h` cap caused `30.9% >5K` on `b1/fairbanks_1`).

---

## Five-Phase Execution Blueprint

### Phase 2A — Step-Level V1 Energy-Bucket Diagnostic
- **Deliverable:** `scripts/diagnose_v1_energy.py` -> `reports/v2_diagnostics/v4_tight_energy_audit.{json,md}`.
- Run `SupervisoryV4TightPolicy` across the 6 rebalanced `tune_fast` scenarios (`8,640` steps each) and decompose `p_term`, `c_term`, `e_term`, `blower_w`, `ac_w`, `pump_w`, `gas_w` into mutually exclusive buckets:
  - `unocc_idle_boiler_loss`, `unocc_precond`, `unocc_freeze_guard`, `holiday_pre_detect`, `warm_standby_holiday`, `warm_standby_post_depart`, `occ_low_load_ahu` (`mean active damper < 0.30`), `occ_high_load_ahu`, `occ_coast_off`.
- **Gate:** Bucket `(c_term + e_term - p_term)` sums match episode `mae_vs_zero` within `1e-5` on all 6 scenarios (`max_identity_err < 1e-5`).

### Phase 2B — Isolated `v2_stress` Bank, `observer_v2.py`, & Tooling Hardening
- **`scripts/speed/submit_eval.sh`:** Count `R,PD` CPUs across `$USER` and exit nonzero if `AVAIL < 1`.
- **`scripts/build_submission.py`:** Probe `/kaggle/input/competitions/neurips-2026-smart-buildings` before `/kaggle/input/neurips-2026-smart-buildings` (`SB_COMPETITION_DATA_DIR` still overrides); include `observer_v2.py` and `policies/switched_mpc.py` once present.
- **`scripts/build_v2_stress_bank.py` -> `reports/v2_stress_folds.csv`:** 6 full 30-day stress scenarios under `data/generated/v2_stress/` covering 2 verified `AirSourceHeatPump` episodes (`v2_ashp_fairbanks`, `v2_ashp_atlanta`), extreme heat (`v2_hot_riyadh_p10k`), extreme cold heavy masonry (`v2_cold_heavy_m15k`), shifted `08:00–20:00` schedule (`v2_shift_sched_0820`), and low-mass light steel (`v2_light_steel_minn`). Register `--split v2_stress` in `scripts/run_eval.py`.
- **`src/sb_ctrl/observer_v2.py` (`CalibratedObserverV2` + `ObserverStateV2`):**
  - Strictly isolated (zero `smart_buildings` imports).
  - Dual-KF + 30-min (`W=6`) Integral IV-RLS + 5-`tau` bank (`{1.5, 2.5, 4.0, 6.0, 8.0} h`) + innovation EMA `sigma_innov` + causal 24 h `T_out` ring buffer forecast.
  - Zero-false-positive Boiler vs ASHP detector (super-slew upward `>= 3.2 K` on `>= 3.5 K` cmd jump, zero-draw downward snap `>= 2.5 K`, negative veto on `> 0.40 K` tracking lag below `150 kW` draw).
  - B1-invariant (`c in {0, 125}`) Bayesian occupancy filter (`P_is_holiday` + schedule-adaptive absorbing `all_departed_full`).
- **`scripts/audit/verify_v2_artifacts.py`:** Hardened V2 audit adding `.ipynb` bundle extraction, byte-exact `BUNDLE_FILES` comparison vs `src/sb_ctrl/`, CRC/integrity checks, and ledger `code_hash` verification.

### Phase 2C — Slot A: `v6_switched_mpc` (`src/sb_ctrl/policies/switched_mpc.py`)
Five independently togglable levers, ablated cleanly on `tune_fast`:
- **Lever 1 (`enable_full_unocc_shutoff` + `enable_kkt_hws`):** Full zero-energy shutoff on verified `all_departed_full` and `is_holiday_full` (with smooth `(1 - p_holiday)` ramp); `T_hw_sp = 310.0 K` whenever `hws_on == 0` unless within just-in-time boiler pre-ramp (zero pre-ramp for ASHP); closed-form KKT `(T_hw*, dp*)` balancing pump power vs tank standing loss with transient tank-charge guard.
- **Lever 2 (`enable_pulse_coast`):** Synchronized AHU Pulse-Coast Duty-Cycling + Sigma-Delta accumulator + multi-step (`H_eval = 6`) coasting evaluation scoring active `P_stat = 200 Pa`, open-damper (`d -> 1.0`), extreme `T_sa / 308.15 K` pulses + sibling zone pre-charge against `ALL_OFF` + terminal 2R2C mass/air value (pulsing only when future saved `0.30*OA + P_fan` beats conduction loss).
- **Lever 3 (`enable_admm_mpc`):** 12-block move-blocked 2R2C ADMM Economic MPC (`12 h` horizon, `[1,1,1,2,3,4,6,12,18,24,36,36]` blocks, batched `(V, 12, 12)` Cholesky + 6 ADMM iters) using `lam_elec(t)` / `lam_rht(t, T_out)` (Boiler vs ASHP COP + `180 kW` cap) and causal diurnal `T_out` forecast to output intra-band target shifts and terminal mass shadow price `lambda_m`.
- **Lever 4 (`enable_cold_capacity_guard`):** Unbounded capacity-aware cold-start horizon (up to `8.0 h`) comparing air+slab energy deficit vs plant surplus (`180 kW` capped if ASHP), dynamic setback floor clamping, and zero `vent_debt` when `T_air < c_lo`.
- **Lever 5 (`enable_adaptive_margin`):** Per-zone newsvendor margin `clip(k_sigma * sigma_innov_v, 0.06, 0.22)` tapering cleanly toward `0` over the last 30 min before departure.
- **Promotion Gate:** Beat `v4_tight` on `tune-15` (`<= 0.0056`, `>= 13/15` wins), `train_proc` (`<= 0.0240`, `>5K <= 0.7%`), and `v2_stress` (`0% FP / 100% TP` ASHP ID, `>5K <= 0.5%`), with active `(K=12, V=120)` latency `<= 2.0 ms/step` (`p95 <= 3.0 ms/step`).

### Phase 2D — Slot B: `v6_deepsets_dagger` (Truly Orthogonal Learned Backup)
- Offline DAgger distillation from a slow multi-step trajectory oracle across synthetic `(K, V)` / Boiler+ASHP / extreme-weather procedural scenarios into a pure-NumPy Hierarchical DeepSets macro-residual MLP (`< 4,000` params, `< 0.25 ms/step`, `np.bincount` Zone -> AHU -> HWS pooling) wrapped in a thin model-agnostic Control-Barrier comfort shield. Scheduled only after Phase 2C validates Slot A.

### Phase 2E — Confirmation, Audit, Packaging & Paper Track
- Single-pass confirmation on untouched `conf-15` + untouched `audit-18`.
- `8,641`-step gateway parity (`abs_diff < 1e-8`), `scripts/audit/verify_v2_artifacts.py` `PASS`, standalone Kaggle build & upload, manual UI re-selection of top 2 final submissions, and OpenReview Paper Track experimental tables + failure taxonomy + true multi-step oracle bounds before **Jan 15, 2027**.
