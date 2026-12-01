# Smart Buildings Competition (`neurips-2026-smart-buildings`) — Final Submissions

**Locked `code_hash`:** `153a43253d69995a` · **Pre-Submission Audit:** `GO` ([`PRE_SUBMISSION_REVIEW.md`](../PRE_SUBMISSION_REVIEW.md))  
**Kaggle Settings Required:** Offline Notebook (`Internet = OFF`), CPU Notebook (`<= 9 h`), no external datasets required (all `sb_ctrl` source code is self-contained inside the notebook).

---

## Slot A (Primary): `sub_final_slotA_v4_tight.ipynb` (`.py`)

- **Policy:** `supervisory_v4_tight` (`policy_kwargs={}`)
- **Architecture:** Physics-exact 1-step delay-compensated supervisory controller with legacy fixed-beta (`0.08`) 2R2C observer, exact `308.15 K` VAV coil discharge saturation guard, exact electricity-breakeven economizer, dynamic deficit-driven pre-conditioning (`<= 2.5 h`), `14 K / 263.15 K` deep-cold freeze guard, causal occupancy zero-level self-calibration (`occupancy_normalization_constant` invariant across `{0, 125}`), and `warm_standby`.
- **Verified Benchmarks (MAE vs `0.0`, lower is better):**
  - `tune-15`: **`0.006347`** (`CVaR20=0.014626`, `>5K=0.05%`) vs `pid_water` `0.055122` (`8.68×` better)
  - `train_proc` (8 extreme): `0.025572` (**`CVaR20=0.045204`**, `>5K=0.71%`)
  - `conf-15` (held-out): **`0.008289`** (**`CVaR20=0.022769`**, `>5K=0.21%`, `15/15` wins vs `pid_water` `0.060621`)
  - `audit-18` (unseen procedural + `minneapolis`): **`0.006668`** (**`CVaR20=0.015286`**, **`>5K=0.00%`**)
- **Runtime & Parity:** `K=12, V=120` active latency `1.15 ms/step`; full `8,641`-step gateway parity `abs_diff = 3.64e-11`, projected 30-scenario wall-clock **`2.814 h <= 9 h`**.

## Slot B (Secondary Orthogonal Hedge): `sub_final_slotB_v5_econp.ipynb` (`.py`)

- **Policy:** `supervisory_v5` with locked kwargs `{"comfort_margin_k": 0.14, "elec_weight_scale": 0.85, "gas_weight_scale": 0.90, "slab_rec_frac": 0.08, "max_cold_lead_h": 3.0, "vent_debt_weight": 0.50}`
- **Architecture:** Self-calibrating coupled energy-balance `tau`-bank (`{1.5, 2.5, 4, 6, 8} h`) + causal UA observer, `exact_combined_marginal_weights`, cold outdoor-air ventilation-debt costing (`O1`), pump power (`m5`), zero-lag ASHP detection (`m6`), and capacity-aware recovery (`O3`).
- **Verified Benchmarks (MAE vs `0.0`, lower is better):**
  - `tune-15`: **`0.006346`** (#1 overall, `CVaR20=0.014669`, `>5K=0.07%`)
  - `train_proc` (8 extreme): **`0.025415`** (#1 overall, `6/8` wins vs Slot A)
  - `conf-15` (held-out): `0.008927` (`15/15` wins vs `pid_water`, lower energy `c+e=0.007674`, leads `b4`, `b7`, all `phoenix`/`singapore`)
  - `audit-18` (unseen procedural + `minneapolis`): `0.006847` (**`>5K=0.00%`**, leads `heavy_masonry` `building_audit_1`, `4`-floor `building_audit_4`, `singapore_5`)
- **Runtime & Parity:** `K=12, V=120` active latency `1.76 ms/step`; full `8,641`-step gateway parity `abs_diff = 9.42e-11`, projected 30-scenario wall-clock **`2.788 h <= 9 h`**.

## Upload Checklist (Manual Kaggle UI)

1. Upload `submissions/sub_final_slotA_v4_tight.ipynb` to Kaggle Notebook (`Internet = OFF`), Save & Run All (Commit), and submit to `neurips-2026-smart-buildings`.
2. Upload `submissions/sub_final_slotB_v5_econp.ipynb` to Kaggle Notebook (`Internet = OFF`), Save & Run All (Commit), and submit to `neurips-2026-smart-buildings`.
3. Select both submissions as the 2 final evaluations before `Jan 15, 2027` (`11:59 PM UTC`) and record exact notebook versions and Public LB scores in `PROJECT_BOARD.md`.
