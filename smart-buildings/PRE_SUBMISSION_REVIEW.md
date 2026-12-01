# Pre-Submission Adversarial Audit Review (`neurips-2026-smart-buildings`)

**Date:** 2026-11-30 · **Verdict:** **`GO`**  
**Audit Prompt:** [`PRE_SUBMISSION_EVAL_PROMPT.md`](PRE_SUBMISSION_EVAL_PROMPT.md)  
**Audit Script & Output:** [`scripts/audit/verify_artifacts.py`](scripts/audit/verify_artifacts.py) → [`reports/pre_submission_audit/audit_summary.json`](reports/pre_submission_audit/audit_summary.json)  
**Locked Code Hash:** `153a43253d69995a`

---

## 1. Axis-by-Axis Audit Results

| Axis | Check | Result | Verified Evidence |
| :--- | :--- | :---: | :--- |
| **1. Zero Leakage & Untouched `audit-18`** | `tune` (15), `conf` (15), `audit` (18) disjoint buildings & 48 shipped strips; `audit-18` materialized once & evaluated once | **PASS** | `reports/folds.csv` (`48` rows verified); `v4_tight_audit18` **`MAE=0.006668`**, `CVaR20=0.015286`, **`>5K=0.00%`**, `worstK=1.78 K`; `v5_econp_audit18` **`MAE=0.006847`**, `CVaR20=0.016021`, **`>5K=0.00%`**, `worstK=1.13 K` |
| **2. Inference Contract & Isolation** | Zero `smart_buildings` / network imports across `src/sb_ctrl/` & embedded submission bundles; variable `(K, V)`, `m2` prefix, `ASHP`, missing floor plan, `B1` `c ∈ {0, 125}` | **PASS** | `verify_artifacts.py` AST check (`7` embedded modules each); `test_core.py` `5/5 PASS`; `(K=12, V=120)` active latency **`1.15 ms/step`** (Slot A) and **`1.76 ms/step`** (Slot B), both `<= 2.0 ms/step` |
| **3. Full 8,640-Step Gateway Parity & `< 9 h` Budget** | `kaggle_evaluation` server vs direct simulator vs standalone `.py` on `building_train_8/atlanta_1` (`8,641` steps) | **PASS** | Slot A (`reports/smoke_phase5_slotA/parity_report.json`): `abs_diff=3.64e-11`, `338.15 s`, projected 30-scenario **`2.814 h`**; Slot B (`reports/smoke_phase5_slotB/parity_report.json`): `abs_diff=9.42e-11`, `337.24 s`, projected **`2.788 h`** (`<= 9.0 h`) |
| **4. Artifact Integrity & Clean Repo** | `code_hash` parity, `max_identity_err < 1e-5`, zero stray `submission.parquet`, `data/raw/` untouched | **PASS** | All `8` canonical runs (`tune-15`, `train_proc`, `conf-15`, `audit-18`) logged in `reports/experiment_log.csv` with `max_identity_err <= 4.77e-08` |

---

## 2. Full Cross-Tier Verification Matrix (Slot A vs Slot B)

| Tier (Scenarios × 8,640 steps) | Slot A (`supervisory_v4_tight`) | Slot B (`supervisory_v5` `v5_econp`) | `pid_water` Anchor |
| :--- | :---: | :---: | :---: |
| **`tune-15`** (`b2, b5, b8` × 15 strips) | `0.006347` (`CVaR20 0.014626`, `>5K 0.05%`) | **`0.006346`** (`CVaR20 0.014669`, `>5K 0.07%`) | `0.055122` |
| **`train_proc`** (`8` extreme/shifted scenarios) | `0.025572` (**`CVaR20 0.045204`**, **`>5K 0.71%`**) | **`0.025415`** (`CVaR20 0.045620`, `>5K 3.10%`) | — |
| **`conf-15`** (held-out `b1, b4, b7` × 15 strips) | **`0.008289`** (**`CVaR20 0.022769`**, **`>5K 0.21%`**) | `0.008927` (`CVaR20 0.026003`, `>5K 2.06%`) | `0.060621` |
| **`audit-18`** (unseen `building_audit_1..6` × 18 strips incl. `minneapolis_{1..8}`) | **`0.006668`** (**`CVaR20 0.015286`**, **`>5K 0.00%`**) | `0.006847` (`CVaR20 0.016021`, **`>5K 0.00%`**) | — |

- **Complementarity Confirmed on Unseen `audit-18`:** Slot A (`v4_tight`) led overall (`0.006668` vs `0.006847`) and on leaky `curtain_wall` buildings (`building_audit_2`: `0.01326` vs `0.01393`), while Slot B (`v5_econp`) won `5/18` scenarios including all `3` scenarios on `heavy_masonry` `building_audit_1` (`0.00873` vs `0.00880`), `4`-floor `building_audit_4` (`0.00367` vs `0.00369`), and `singapore_5` (`0.00515` vs `0.00529`).

---

## 3. Clearance Verdict

All blocking, isolation, invariance, leakage, parity, and wall-clock gates pass cleanly. Final submission bundles [`submissions/sub_final_slotA_v4_tight.ipynb`](submissions/sub_final_slotA_v4_tight.ipynb) and [`submissions/sub_final_slotB_v5_econp.ipynb`](submissions/sub_final_slotB_v5_econp.ipynb) are cleared for Kaggle Notebook upload (`internet=False`).
