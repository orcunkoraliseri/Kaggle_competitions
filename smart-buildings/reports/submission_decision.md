# Phase 4 Submission Portfolio Decision (`neurips-2026-smart-buildings`)

**Date:** 2026-11-30 · **Status:** Phase 4 Confirmed (`conf-15` single-pass, zero `conf` overfitting)

## 1. Selected 2-Slot Submission Portfolio

Kaggle scores the **better of up to 2 final submissions** across 30 unseen scenarios (`6` unseen buildings × `5` unseen weather stations × `8,640` steps). We pair two complementary physics-supervisory controllers that share the core topology, occupancy, HWS, and 1-step solver stack while differing in state estimation, marginal cost weighting, and climate trade-offs:

1. **Slot A (Primary — Overall Winner & Tail-Safe): `supervisory_v4_tight`** (`policy_kwargs={}`)
   - **Architecture:** Legacy fixed-beta (`0.08`) 1-step delay-compensated 2R2C observer (`calibrated_observer=False`), exact coil discharge cap (`308.15 K`), `exact_marginal_weights`, `comfort_margin_k=0.16`, `gas_weight_scale=0.55`, `elec_weight_scale=0.65`, `freeze_guard_drop_k=14.0`, `max_precond_lead_h=2.5`, B1 causal occupancy zero-calibration + `warm_standby`.
   - **Confirmation (`conf-15`):** **`MAE = 0.008289`** (`7.31×` better than `pid_water` `0.060621`, `15/15` wins vs anchor, `delta = -0.052332`), `CVaR20 = 0.022769`, `p = -0.000399`, `c+e = 0.007891`, `>5K = 0.21%`, `worstK = 7.27`, `pol = 1.58 / 4.02 ms` (`b1=0.01441, b4=0.00443, b7=0.00603`).
   - **`tune-15` & `train_proc`:** `tune-15` `MAE = 0.006347` (`CVaR20 = 0.014626`), `train_proc` `MAE = 0.025572` (`CVaR20 = 0.045204`, `0.71% >5K`).

2. **Slot B (Secondary — Calibrated Efficiency & Warm/Mild Hedge): `supervisory_v5` (`v5_econp`)**
   - **Locked `policy_kwargs`:** `{"comfort_margin_k": 0.14, "elec_weight_scale": 0.85, "gas_weight_scale": 0.90, "max_cold_lead_h": 3.0, "slab_rec_frac": 0.08, "vent_debt_weight": 0.50}`
   - **Architecture:** Self-calibrating energy-balance `tau`-bank (`{1.5, 2.5, 4, 6, 8} h`) + causal UA estimation + `kappa` adaptation (`[0.55, 2.2]`), `exact_combined_marginal_weights` (`m1`), cold outdoor-air ventilation-debt costing (`O1`), pump power (`m5`), zero-lag ASHP detection (`m6`) (note: independent audit confirmed this detector falsely latches on ordinary boiler buildings; the effect is already baked into all logged Slot B scores and deferred post-competition), and capacity-aware recovery (`O3`).
   - **Confirmation (`conf-15`):** `MAE = 0.008927` (`15/15` wins vs `pid_water`), `CVaR20 = 0.026003`, `p = -0.001253`, lower energy `c+e = 0.007674` (vs `0.007891` for Slot A), `>5K = 2.06%`, `worstK = 11.36`, `pol = 2.56 / 5.13 ms` (dedicated `(K=12, V=120)` active latency `1.76 ms/step` per `reports/pre_submission_audit/audit_summary.json`). Beats `v4_tight` on `b4` (`0.00441` vs `0.00443`), `b7` (`0.00602` vs `0.00603`), and `5/6` `phoenix` / `singapore` `conf` scenarios (Slot A wins `b4/phoenix_8`: `0.00172` vs `0.00176`; `14/15` non-arctic `conf` mean `0.005602` vs `0.005638`). Fails comfort in deep cold (`b1/fairbanks_1`: `30.9% >5K` all-day vs `3.14%` for Slot A).
   - **`tune-15` & `train_proc`:** `tune-15` **`MAE = 0.006346`** (#1 overall), `train_proc` **`MAE = 0.025415`** (#1 overall, `6/8` wins vs `v4_tight`).

## 2. Portfolio Complementarity & Promotion Gate Verification

| Tier | Slot A (`v4_tight`) MAE / CVaR20 | Slot B (`v5_econp`) MAE / CVaR20 | Complementarity Evidence |
| :--- | :---: | :---: | :--- |
| **`tune-15`** | `0.006347` / **`0.014626`** | **`0.006346`** / `0.014669` | `v5_econp` wins `7/15` (`phoenix_4` `-0.000220`); `v4_tight` wins `CVaR20` |
| **`train_proc` (8 ext)** | `0.025572` / **`0.045204`** | **`0.025415`** / `0.045620` | `v5_econp` wins `6/8` (`b8_phoenix_p8k` `-0.00105`); `v4_tight` cuts `>5K` `4.4×` (`0.71%` vs `3.10%`) |
| **`conf-15` (held-out)** | **`0.008289`** / **`0.022769`** | `0.008927` / `0.026003` | `v4_tight` protects extreme arctic cold (`b1/fairbanks_1`: `0.04541` vs `0.05548`); `v5_econp` leads `b4`, `b7`, `phoenix`, `singapore` (`6/15` wins, lower `c+e`) |

- **Why Slot Order Flipped After `conf-15` (Post-`conf` Relabel Disclosure):** In Phase 3E, `v5_econp` was locked as the pre-`conf` Slot A candidate (`phase4_preconf_slotA_final_slotB_conf15`) after edging `v4_tight` on `tune-15` and `train_proc` mean MAE while `v4_tight` led `CVaR20`. On held-out `conf-15`, `v5_econp` failed the pre-registered "`conf`-mean" gate against `v4_tight` (`building_train_1/fairbanks_1` at `-42 °C`, `τ = 5.38 h` penalized `v5_econp`'s higher gas scale `0.90` and `0.50` ventilation debt with `p = -0.01544`, whereas `v4_tight` held `p = -0.00218` and won `conf-15` overall at `0.008289`, `9/15` wins). Relabelling `v4_tight` to **Slot A** and retaining `v5_econp` as **Slot B** post-`conf` introduces zero score bias because Kaggle evaluates both selected submissions on the full hidden set and keeps the better one, avoids `conf` overfitting (zero extra `conf` iterations), and preserves two complementary controllers covering extreme-cold comfort and warm/temperate efficiency.
- **Retired Candidates:** `hedge_v1` (`tune-15` `MAE=0.011391`, `pol=5.00/7.82 ms`), `supervisory_hedge` (`train_proc` `MAE=0.025946`, `CVaR20=0.046112` lost both to `v5` and `v4_tight`), and `mpc_pulse_v2` (`>5 ms` active latency gate failure).
- **Stress & Isolation Gates:** `scripts/test_core.py` `5/5 PASS`; dedicated `(K=12, V=120)` active latency `1.15 ms/step` (Slot A `v4_tight`) and `1.76 ms/step` (Slot B `v5_econp`) per `reports/pre_submission_audit/audit_summary.json`, both `< 2.0 ms/step` (uncontended single-process per-step benchmark means `0.5–2.3 ms`, max `1.4–7.6 ms`; building-mix local 30-scenario wall-clock estimate `5.3–6.0 h` with policy `<= 3%` of step time; Kaggle hardware remains unmeasured until the commit run); `(K=1, V=1)` `m2` prefix, `omit_floor_plan=True`, `mismatch_zone_map=True`, synthetic `ASHP` (lowers `T_hw max` only; no multi-step ASHP building simulated), `20 kPa`, `NaN/Inf`, and `B1` `c ∈ {0, 125}` invariance all **PASS**.
