# ClimX Final Report (`climx-main-track` & `climx-uq-track`)

**Competition Deadline:** December 15, 2026 | **Generated:** 2026-12-03 EST  
**Final Status:** Audited & Submission-Ready (`reports/phase5_audit_report.json`: `passed: true`)

---

## 1. Executive Summary

We built an MIT-licensed, daily-fields-first climate model emulator (`climx_emu`) for **NorESM2-MM** at full `192 × 288` resolution using strictly the official ClimX dataset (`isp-uv-es/ClimX` + `vendor/ClimX` commit `142de094`). After verifying zero-leakage Leave-One-SSP-Out (LOSO) performance across `SSP1-2.6`, `SSP3-7.0`, and `SSP5-8.5`, evaluating three orthogonal model families on Concordia's Speed HPC cluster, and sweeping legal daily-distributional blends across 7 simplex combinations:

- **Winning Emulator:** `FamilyA_QDM_v2` (`wA=1.0, wB=0.0, wC=0.0`) with `ghg2` forcing (`CO2_LBC`, `N2O_LBC`), DOY-deseasonalized Ridge Quantile Delta Mapping (`alpha=50.0`), temperature-weighted stratified weather-analog sampling (`sigma=0.8`, `P2` heavy-tail precip mapping), and `M=100` daily realizations on held-out `SSP2-4.5`.
- **Full `192 × 288` Validation (`M=80`, `TUNE_1000`):** `rnNSE = +0.1355` (`ssp126 +0.0354`, `ssp370 +0.1669`, `ssp585 +0.2041`) and UQ `crps_nNSE = +0.2942`.
- **Confirmation & Untouched Audit Replication (`M=80`):** `CONFIRM_2000` `rnNSE = +0.135723` (`uq = +0.294349`) vs `AUDIT_9000` `rnNSE = +0.135483` (`uq = +0.294292`), with a cross-seed gap of only **`0.000240`**.
- **Final Deliverables (`M=100`, verified):**
  - `submissions/full_main_final_M100.parquet`: `4,755,456` rows × `16` columns (`194.19 MB`)
  - `submissions/full_uq_final_M100.parquet`: `4,755,456` rows × `139` columns (`1300.51 MB`)
  - **Zero invariant violations** across all `100` realizations (`nonfinite=0`, `temp_order_violations=0`, `neg_pr=0`, `neg_huss=0`, `neg_sfcWind=0`).

---

## 2. Architecture & Key Scientific Findings

1. **Daily-Fields-First + Expectation Over Extremes:** Deterministic regression (`Baseline1_DetLPS`) collapses daily weather variability, scoring `-0.3393` (`lite`) due to catastrophic spell/rain errors (`CWD -0.900`, `Rx5day -0.813`, `CDD -0.743`). Generating `M` coherent daily realizations via DOY-deseasonalized QDM (`5` quantile shifts per DOY window) and taking the unweighted mean across `M` realizations recovers `E[index(X) | F]` and stabilizes precipitation and spell indices near `nNSE ≈ 0` to `+0.009`.
2. **Aerosol Contamination Audit & `ghg2` Fix:** Inspection (`reports/full_aerosol_audit.json`) and ablation confirmed spatial aerosol channels degrade generalization under low-emission `ssp126` shifts; restricting regression inputs to clean well-mixed greenhouse gas proxies (`ghg2`) improved `M=20` lite `rnNSE` by `+0.0097`.
3. **Inverse-CDF Stratified Pool Sampling (`stratified`) & `M` Scaling:** Replacing independent analog draws with stratified quantile sampling across temperature-weighted historical/scenario analogs reduces realization Monte Carlo variance and boosts full-grid `FamilyA_QDM_v2` `rnNSE` monotonically: `+0.0965` (`M=10`) → `+0.1186` (`M=20`) → `+0.1301` (`M=40`) → `+0.1355` (`M=80`).
4. **Full-Grid Memory & Throughput Engineering (`96–128 GiB` SLURM Safe):** Eliminated 48–92 GB pre-materialization and Linux `mmap_mode="r"` page-cache OOMs via seek-based slice reading (`src/climx_emu/cache_io.py`), pool-grouped batch Numba kernels with cross-year `Rx5day` boundary stitching (`src/climx_emu/models/family_a_qdm.py`), reducing fold runtime from `>4.3h` to ~`50–60 min/fold` with empty `.err` logs across all final jobs (`1743357`, `1743358`, `1743359`, `1743360`).

---

## 3. Benchmark Results Summary

### 3.1 Lite (`12 × 18`) 3-Fold LOSO Trajectory (`reports/experiment_log.csv`)

| Model / Experiment | `M` | Mean `rnNSE` | `ssp126` | `ssp370` | `ssp585` | UQ `crps_nNSE` | Worst-3 Indices |
|---|---:|---:|---:|---:|---:|---:|---|
| `Baseline0_Climatology` | 1 | -0.4794 | -0.5023 | -0.4710 | -0.4649 | — | `CWD:-0.889, TXx:-0.836, Rx5day:-0.800` |
| `Baseline1_DetLPS` | 1 | -0.3393 | -0.4701 | -0.2973 | -0.2504 | — | `CWD:-0.900, Rx5day:-0.813, CDD:-0.743` |
| `FamilyA_PatternAnalog` (v0) | 20 | +0.0273 | -0.1357 | +0.0901 | +0.1277 | +0.2490 | `CWD:-0.267, CDD:-0.254, SDII:-0.130` |
| `FamilyA_QDM_v1` (P2, `a=50`) | 20 | +0.1562 | +0.0421 | +0.1971 | +0.2293 | +0.3323 | `CWD:-0.035, R10mm:-0.031, Rx5day:-0.029` |
| `FamilyA_QDM_v2` (`ghg2`, `strat`) | 80 | +0.1860 | +0.0591 | +0.2304 | +0.2685 | +0.3547 | `CWD:-0.013, CDD:-0.011, R10mm:-0.004` |
| `FamilyC_EOF` (`ghg2`, `24 EOFs`) | 80 | +0.1860 | +0.0594 | +0.2300 | +0.2686 | +0.3548 | `CWD:-0.013, CDD:-0.011, R10mm:-0.004` |

### 3.2 Full `192 × 288` Family Comparison (`reports/experiment_log_full.csv`)

| Family (Speed Job) | `M` | Tier | Mean `rnNSE` | `ssp126` | `ssp370` | `ssp585` | UQ `crps_nNSE` |
|---|---:|---|---:|---:|---:|---:|---:|
| `FamilyA_QDM_v2` (`1743357`) | 80 | `TUNE_1000` | **+0.1355** | +0.0354 | +0.1669 | +0.2041 | **+0.2942** |
| `FamilyC_EOF` (`1743359`) | 60 | `TUNE_1000` | +0.1342 | +0.0350 | +0.1646 | +0.2029 | +0.2931 |
| `FamilyB_PeriodicResUNet_v2` (`1743358`, GPU) | 60 | `TUNE_1000` | +0.0672 | -0.0654 | +0.0989 | +0.1680 | +0.2559 |

### 3.3 Phase 4 Distributional Simplex Blend Sweep (`M=40`, `1743360`)

| Weights `(wA, wB, wC)` | Mean `rnNSE` | `ssp126` | `ssp370` | `ssp585` | UQ `crps_nNSE` |
|---|---:|---:|---:|---:|---:|
| **`(1.00, 0.00, 0.00)` (Selected)** | **+0.13047** | +0.03131 | **+0.16173** | +0.19837 | **+0.28994** |
| `(0.50, 0.00, 0.50)` | +0.13041 | +0.03136 | +0.16062 | +0.19925 | +0.28994 |
| `(0.00, 0.00, 1.00)` | +0.13026 | **+0.03139** | +0.15942 | +0.19997 | +0.28989 |
| `(0.40, 0.30, 0.30)` | +0.12308 | +0.01774 | +0.15055 | **+0.20095** | +0.28656 |
| `(0.50, 0.50, 0.00)` | +0.11121 | -0.00107 | +0.13927 | +0.19543 | +0.28036 |
| `(0.00, 0.50, 0.50)` | +0.11088 | -0.00060 | +0.13767 | +0.19558 | +0.28024 |
| `(0.00, 1.00, 0.00)` | +0.06394 | -0.06753 | +0.09603 | +0.16331 | +0.25300 |

### 3.4 Untouched Confirmation & Audit Replication (`M=80`, `wA=1.00`)

- **`CONFIRM_2000`:** `rnNSE = +0.135723` (`ssp126 +0.035124`, `ssp370 +0.166945`, `ssp585 +0.205101`), UQ `crps_nNSE = +0.294349`.
- **`AUDIT_9000`:** `rnNSE = +0.135483` (`ssp126 +0.036172`, `ssp370 +0.166004`, `ssp585 +0.204273`), UQ `crps_nNSE = +0.294292`.
- **Per-Index Highlights (`AUDIT_9000` mean across SSPs):** Top indices `GSL (+0.5755)`, `WSDI (+0.3270)`, `TR (+0.2979)`, `TXx (+0.2275)`, `SU (+0.2222)`; hardest precipitation/spell indices stabilized cleanly near zero (`CDD -0.0139`, `CWD -0.0136`, `Rx5day -0.0134`, `R10mm -0.0098`, `SDII -0.0069`, `R95p -0.0033`, `CSDI -0.0076`).

---

## 4. Compliance & Phase 5 Independent Audit

All gates in `reports/phase5_audit_report.json` passed (`"passed": true`):
- **MIT & Repo Hygiene:** `LICENSE` (MIT), `pyproject.toml`, `uv.lock`, `.gitignore`, and `0` tracked binary artifacts in git.
- **Zero-Leakage Validation:** `ssp245` strictly absent from `LOSO_FOLDS` training/validation sets; percentile thresholds (`TX90p`, `TN10p`, `pr95p`) computed strictly over `1961-01-01`..`1990-12-31`.
- **Exact Official Parity (`scripts/test_parity.py`):** `0.000e+00` diff vs `vendor/ClimX/rnNSE.py`, `1.365e-10` diff vs `crps_nNSE.py`, exact 20-year chunked index parity.
- **Physical Bounds (`reports/final_submission_audit.json`):** `0` violations across `100` daily realizations and `5` full 7-variable spot realizations (`tas, tasmax, tasmin, pr, huss, psl, sfcWind`).
- **Parquet Schemas:** Verified exact `4,755,456` rows (`86 × 192 × 288`), exact `row_id`, exact columns (`16` Main / `139` UQ), sorted ordering, and quantile monotonicity (`q0.05 <= ... <= q0.95`).
