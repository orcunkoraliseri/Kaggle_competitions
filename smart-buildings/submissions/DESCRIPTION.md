# Smart Buildings Competition (`neurips-2026-smart-buildings`) — Final Submissions

**Locked `code_hash`:** `153a43253d69995a` · **Pre-Submission Audit:** `GO` ([`PRE_SUBMISSION_REVIEW.md`](../PRE_SUBMISSION_REVIEW.md)) · **Independent Final Audit:** `GO_UPLOAD` ([`CLAUDE_FINAL_AUDIT_REVIEW.md`](../CLAUDE_FINAL_AUDIT_REVIEW.md), `0` blockers)  
**Kaggle Settings Required:** Offline Notebook (`Internet = OFF`), CPU Notebook (`<= 9 h`), no external datasets required (all `sb_ctrl` source code is self-contained inside the notebook).

---

## Slot A (Primary): `sub_final_slotA_v4_tight.ipynb` (`.py`)

- **Policy:** `supervisory_v4_tight` (`policy_kwargs={}`)
- **Architecture:** Physics-exact 1-step delay-compensated supervisory controller with legacy fixed-beta (`0.08`) 2R2C observer, exact `308.15 K` VAV coil discharge saturation guard, exact electricity-breakeven economizer, dynamic deficit-driven pre-conditioning (`<= 2.5 h`), `14 K / 263.15 K` deep-cold freeze guard, causal occupancy zero-level self-calibration (`occupancy_normalization_constant` invariant across `{0, 125}`), and `warm_standby`.
- **Verified Benchmarks (MAE vs `0.0`, lower is better):**
  - `tune-15`: **`0.006347`** (`CVaR20=0.014626`, `>5K=0.05%`) vs `pid_water` `0.055122` (`8.68×` better)
  - `train_proc` (8 extreme): `0.025572` (**`CVaR20=0.045204`**, `>5K=0.71%`)
  - `conf-15` (held-out): **`0.008289`** (**`CVaR20=0.022769`**, `>5K=0.21%`, `15/15` wins vs `pid_water` `0.060621`)
  - `audit-18` (unseen procedural geometries in mild-to-cold climates, `minneapolis_1` mean `-8.6 °C`; deep-cold tail evidence comes from `conf`/`train_proc`): **`0.006668`** (**`CVaR20=0.015286`**, **`>5K=0.00%`**)
- **Runtime & Parity:** `K=12, V=120` active latency `1.15 ms/step`; full `8,641`-step parity on smallest building `b8/atlanta_1` (`abs_diff = 3.64e-11`, gateway `337.72 s` / standalone `338.15 s`, `b8`-scaled `2.814 h`); building-mix local 30-scenario estimate **`5.3–6.0 h`** (`4.68 h` audit-mix, policy `<= 3%` of step time; Kaggle hardware runtime calibrated in commit run).

## Slot B (Secondary Calibrated Hedge): `sub_final_slotB_v5_econp.ipynb` (`.py`)

- **Policy:** `supervisory_v5` with locked kwargs `{"comfort_margin_k": 0.14, "elec_weight_scale": 0.85, "gas_weight_scale": 0.90, "slab_rec_frac": 0.08, "max_cold_lead_h": 3.0, "vent_debt_weight": 0.50}`
- **Architecture:** Self-calibrating coupled energy-balance `tau`-bank (`{1.5, 2.5, 4, 6, 8} h`) + causal UA observer, `exact_combined_marginal_weights`, cold outdoor-air ventilation-debt costing (`O1`), pump power (`m5`), zero-lag ASHP detection (`m6`) (note: falsely latches on boiler buildings; already reflected in all logged Slot B scores and deferred post-competition), and capacity-aware recovery (`O3`).
- **Verified Benchmarks (MAE vs `0.0`, lower is better):**
  - `tune-15`: **`0.006346`** (#1 overall, `CVaR20=0.014669`, `>5K=0.07%`)
  - `train_proc` (8 extreme): **`0.025415`** (#1 overall, `6/8` wins vs Slot A)
  - `conf-15` (held-out): `0.008927` (`15/15` wins vs `pid_water`, lower energy `c+e=0.007674`, leads `b4`, `b7`, `5/6` `phoenix`/`singapore` — Slot A wins `b4/phoenix_8`; fails comfort in deep cold on `b1/fairbanks_1` with `30.9% >5K` vs `3.14%` for Slot A)
  - `audit-18` (unseen geometries in mild-to-cold climates): `0.006847` (**`>5K=0.00%`**, leads `heavy_masonry` `building_audit_1`, `4`-floor `building_audit_4`, `singapore_5`)
- **Runtime & Parity:** `K=12, V=120` active latency `1.76 ms/step`; full `8,641`-step parity on smallest building `b8/atlanta_1` (`abs_diff = 9.42e-11`, gateway `334.56 s` / standalone `337.24 s`, `b8`-scaled `2.788 h`); building-mix local 30-scenario estimate **`5.3–5.9 h`** (policy `<= 3%` of step time; Kaggle hardware runtime calibrated in commit run).

## Submission Record — SUBMITTED (2026-12-01, Kaggle CLI 2.2.5)

| Slot | Kaggle Notebook (private, CPU, `Internet = OFF`) | Version | Submission ref | Submitted (UTC) | Commit `atlanta_2` | Status | Public LB |
|---|---|---|---|---|---|---|---|
| A | `orcunkoraliseri/sb-final-slota-v4-tight` | v2 | `59216721` | 2026-12-01 17:30 | `712 s` (reward −0.00306) | COMPLETE | **`0.01032`** |
| B | `orcunkoraliseri/sb-final-slotb-v5-econp` | v1 | `59217058` | 2026-12-01 17:41 | `730 s` (reward −0.00314) | COMPLETE | **`0.01046`** |

- **Runtime:** Kaggle `atlanta_2` ≈ `1.1×` local (~`650 s`); hidden-set submit→scored elapsed ≈ `6.1–6.3 h` including queue time, inside the `9 h` cap.
- **Mount-path shim (uploaded copies only):** Kaggle mounts competition data at `/kaggle/input/competitions/neurips-2026-smart-buildings/`, not the notebooks' default `/kaggle/input/neurips-2026-smart-buildings/` (Slot A v1 failed with `FileNotFoundError`). The staged copies in `kaggle_push/slot{A,B}/` add one first cell that only sets `SB_COMPETITION_DATA_DIR`; policy code and the locked `submissions/sub_final_*` files are unchanged (`code_hash = 153a43253d69995a`).
- **Finals:** exactly 2 submissions exist, so both count as the final evaluations. Any further submission requires re-selecting the 2 finals in the Kaggle UI before `Jan 15, 2027` (`11:59 PM UTC`).
- **Re-submit command (if ever needed):** `kaggle competitions submit -c neurips-2026-smart-buildings -k <user>/<slug> -v <N> -f submission.parquet -m "<msg>"` (CLI 2.2.5 requires `-f`).
