# Version 2 (`v6`) Implementation Plan — Smart Buildings Competition (NeurIPS 2026)

**Date:** 2026-12-03  
**Status:** **Phases 2A–2E COMPLETE — Slot A Scored on Kaggle Public LB (`0.01013`, `2026-12-03`) | Slot B Retains V1 Backup (`NO_GO:KEEP_V1_SLOTB`)** (`code_hash = 2992711848bcfa11`, git tag `v2-m4-slotA-2992711848bcfa11`; `conf-15` **`0.008051`** `-2.88%`, `13/15` wins; `audit-18` **`0.006333`** `-5.02%`, `17/18` wins; Kaggle `orcunkoraliseri/sb-v2-slota-switched-mpc` v1, ref **`59272988`**, `SubmissionStatus.COMPLETE`, Public LB **`0.01013`** vs V1 `0.01032` / `0.01046`; `test_v2_core.py` `8/8 PASS`; `test_core.py` `5/5 PASS`; `verify_v2_artifacts.py` `PASS`).  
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
- **Lever 5 (`enable_adaptive_margin`):** Per-zone newsvendor margin `clip(0.65 * sigma_innov_v, 0.12, 0.22)` (`k_sigma_margin=0.65`, `margin_floor_k=0.12`) tapering cleanly toward `0` over the last 30 min before departure.
- **M3 Promotion Gate & Formal Amendment ([`reports/v2_preregistration.md`](reports/v2_preregistration.md) §1):** Original pre-registered `tune-15 <= 0.0056` target was missed (`0.006076`, `-4.28%`, `14/15` wins vs V1 `0.006347`; `-5.0%` on dev-6 vs `-3.3%` on other 9), `train_proc = 0.023768` (`0.41% >5K` <= `0.7%`), `v2_stress = 0.016314` (`100% TP / 0% FP` ASHP ID, `0.00% >5K`), `(K=12, V=120)` active latency `1.135 ms/step` (`b2_85z p95 = 1.320 ms/step`). Formally amended with zero holdout leakage (`conf-15`/`audit-18` untouched) per [`V2_M4_EVALUATOR_REVIEW.md`](V2_M4_EVALUATOR_REVIEW.md) to freeze `code_hash = 2992711848bcfa11` as Slot A and evaluate gentle warm-up kwargs as Slot B.

### Phase 2D — Slot B Evaluation (`NO_GO:KEEP_V1_SLOTB`)
- **Deferred Architecture (`v6_deepsets_dagger`):** Offline multi-step trajectory oracle remains unbuilt and `v6_switched_mpc` takes `~1.2–1.3 ms/step`, so learned distillation was deferred for competition submission (kept as optional future paper-track exploration).
- **Pre-Registered Gentle Warm-Up Hedge (`S1`–`S3` -> [`reports/v2_slotB_prereg_eval.json`](reports/v2_slotB_prereg_eval.json)):** Tested 3 locked-code kwargs variants (`S1`, `S2`, `S3`) across `v2_stress` (6), `train_proc` (8), and `tune_heldout` (9) to mitigate `06:00–09:00` cold-morning regret without regressing MAE:
  - `S1`: `cold_0609_reduction = 10.03%` (< `35%`), `b8_m18k worstK = 5.33 K` (`0.064% >5K`), `b2_m15k = 3.237% >5K`, `tune9 = 0.004268`, `train_proc = 0.024095`, `v2_stress = 0.016547` -> `NO_GO`.
  - `S2`: `cold_0609_reduction = 27.42%` (< `35%`), `b8_m18k worstK = 4.95 K`, `v2_light_steel_minn worstK = 4.48 K` (> `4.0 K`), `tune9 = 0.004249`, `train_proc = 0.024134`, `v2_stress = 0.016608` -> `NO_GO`.
  - `S3`: `cold_0609_reduction = 32.95%` (< `35%`), `v2_ashp_fairbanks worstK = 5.37 K` (`0.032% >5K`), `b8_m18k worstK = 4.76 K`, `v2_light_steel_minn worstK = 4.48 K`, `tune9 = 0.004249`, `train_proc = 0.024197`, `v2_stress = 0.016664` -> `NO_GO`.
- **Mechanical Outcome:** `NO_GO:KEEP_V1_SLOTB` — locked V1 Slot A (`supervisory_v4_tight`, Kaggle ref `59216721`, Public LB `0.01032`) stays as the second final backup without re-submission.

### Phase 2E — Confirmation, Audit, Kaggle Packaging & Paper Track
- **One-Shot Holdout Confirmation ([`reports/v2_phase2e_prereg_eval.json`](reports/v2_phase2e_prereg_eval.json)):**
  - `conf-15`: MAE **`0.008051`** (**`-2.88%`** vs V1 `0.008289`), **`13/15`** wins, `CVaR20 = 0.022039`, `0.00% >5K` (vs `0.2092%`), `worstK = 4.91 K` (vs `7.27 K`), `b1/fairbanks_1` `>5K = 0.00%` (vs `3.1377%`).
  - `audit-18`: MAE **`0.006333`** (**`-5.02%`** vs V1 `0.006668`), **`17/18`** wins, `CVaR20 = 0.014142`, `0.00% >5K`, `worstK = 2.42 K`, winning every unseen audit building (`b_audit_1..6`).
  - Pre-registered promotion verdict: **`PROMOTE: true`** (zero post-hoc code/kwargs edits).
- **Packaging, Parity & Kaggle Submission (`2026-12-02` / Scored `2026-12-03`):**
  - `8,641`-step gateway parity (`abs_diff = 1.78e-10`), `test_core.py` `5/5 PASS`, `test_v2_core.py` `8/8 PASS`, `scripts/audit/verify_v2_artifacts.py` `PASS`, pushed `kaggle_push_v2/slotA/` -> `orcunkoraliseri/sb-v2-slota-switched-mpc` v1 (Kaggle `atlanta_2` commit `748 s`, mean `-0.0029`, no path shim needed), submitted competition ref **`59272988`** -> **`SubmissionStatus.COMPLETE`**, Public LB **`0.01013`** (beats V1 `0.01032` & `0.01046`).
  - **Remaining Manual User Action & Paper Track:** Manually select top 2 finals (**`59272988`** `0.01013` + **`59216721`** `0.01032`) in Kaggle UI and complete OpenReview Paper Track experimental tables + failure taxonomy + true multi-step oracle bounds before **Jan 15, 2027 23:59 UTC**.
