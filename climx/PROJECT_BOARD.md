# ClimX Project Board

**Competition:** `climx-main-track` & `climx-uq-track` | **Deadline:** December 15, 2026 | **Updated:** 2026-12-03 03:00 EST

## Phase Status
- **Phase 0 — Charter, Repo Audit & Lite EDA:** `DONE` (`vendor/ClimX` cloned at `142de09`, `eda_summary.json` & `uq_schema.json` verified, `COMPETITION_BRIEF.md` complete)
- **Phase 1 — Architecture, Speed HPC Staging & LOSO CV:** `DONE` (`src/climx_emu/` complete, `test_parity.py` PASS)
- **Phase 2 — Adversarial Plan Review (`IMP_REVIEW.md`):** `DONE` (`GO`)
- **Phase 3A — Lite Baselines, Family A v0/v1 & Smoke Schema Check:** `DONE`
  - `Climatology`: LOSO `rnNSE = -0.4794`
  - `DetLPS`: LOSO `rnNSE = -0.3393`
  - `FamilyA v0 (M=20)`: LOSO `rnNSE = +0.0273`, `uq = +0.2490`
  - `FamilyA v1 P2 temp_weighted alpha=50 (M=20)`: LOSO **`rnNSE = +0.1562`** (`ssp126 +0.0421 / ssp370 +0.1971 / ssp585 +0.2293`), **`uq_crps_nNSE = +0.3323`** (`CDD -0.030`, `CWD -0.032`, `R95p +0.000`, `GSL +0.644`, `WSDI +0.371`, `SU +0.356`, `TXx +0.261`)
  - Verified SSP2-4.5 lite smoke submissions: `submissions/smoke_main_famA_lite.parquet` (`22.42 MB`) & `submissions/smoke_uq_famA_lite.parquet` (`37.0 MB`)
- **Phase 3A v2 & Family C (Lite 3-Fold LOSO Optimization):** `DONE`
  - `FamilyA_QDM_v2` (`ghg2`, `P2`, `temp_weighted`, `sigma=0.8`, `alpha=50`, `stratified`): `M=20` `+0.1722` -> `M=40` `+0.1810` -> **`M=80` `+0.1860`** (`ssp126 +0.0591 / ssp370 +0.2304 / ssp585 +0.2685`; `uq_crps_nNSE +0.3547`; `worst3=[CWD:-0.013, CDD:-0.011, R10mm:-0.004]`)
  - `FamilyC_EOF` (`ghg2`, `n_eofs=24`, `rbf_weight=0.0`, `alpha=20`, `sigma=0.8`, `stratified`): `M=20` `+0.1723` -> `M=40` `+0.1808` -> **`M=80` `+0.1860`** (`ssp126 +0.0594 / ssp370 +0.2300 / ssp585 +0.2686`; `uq_crps_nNSE +0.3548`)
  - Legal daily-field A+C blend (`M=40`, `w_A in {0.0..1.0}`): `w_A=0.0` (`+0.1808`) and `w_A=0.5` (`+0.1808`) match/edge pure `w_A=1.0` (`+0.1807`)
- **Phase 3B & 4 — Full `192 × 288` Speed HPC DAG & Daily Blend:** `DONE` (`reports/experiment_log_full.csv`)
  - `1743357` (`climx_famA_v2`, `M=80`, `TUNE_1000`): **`main = +0.1355`** (`126 +0.0354 / 370 +0.1669 / 585 +0.2041`), **`uq = +0.2942`**
  - `1743359` (`climx_famC`, `M=60`, `TUNE_1000`): `main = +0.1342` (`126 +0.0350 / 370 +0.1646 / 585 +0.2029`), `uq = +0.2931`
  - `1743358` (`climx_famB_gpu`, `M=60`, `TUNE_1000`): `main = +0.0672` (`126 -0.0654 / 370 +0.0989 / 585 +0.1680`), `uq = +0.2559`
  - `1743360` (`climx_phase4`, `08:47:12`, `0:0`): 7-point distributional simplex sweep (`M=40`) selected **`(wA=1.0, wB=0.0, wC=0.0)`** (`+0.1305` vs `(0.5,0,0.5)` `+0.1304`); `CONFIRM_2000` (`M=80`) **`+0.1357`** / **`AUDIT_9000` (`M=80`) `+0.1355`** (`uq +0.2943`, seed gap `0.000240`); synthesized `M=100` `SSP2-4.5` finals (`0` invariant violations across 100 realizations + 5 full-7-var spot checks)
- **Phase 5 — Independent Pre-Submission & MIT Reproducibility Audit:** `DONE` (`reports/phase5_audit_report.json`: **`passed: true`** across MIT hygiene, zero leakage, exact `xclim`/`rnNSE`/`crps_nNSE` parity, `4,755,456 × 16` Main & `4,755,456 × 139` UQ monotonic schemas)
- **Phase 6 — Final Packaging & Kaggle Upload (>= 24h buffer):** `DONE` (`FINAL_REPORT.md` & `SUBMISSION_CHECKLIST.md` complete; both tracks submitted & scored on Kaggle: Main `0.09947` [ref `59292673`] and UQ `0.53950` / #7 LB [ref `59292594`])

## Key Artifacts
- Final Report: [FINAL_REPORT.md](FINAL_REPORT.md)
- Submission Checklist: [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md)
- Final Submissions (`M=100`): [submissions/full_main_final_M100.parquet](submissions/full_main_final_M100.parquet) (`194.19 MB`), [submissions/full_uq_final_M100.parquet](submissions/full_uq_final_M100.parquet) (`1300.51 MB`)
- Brief & Plan: [COMPETITION_BRIEF.md](COMPETITION_BRIEF.md) | [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | [IMP_REVIEW.md](IMP_REVIEW.md)
- Audit Reports: [reports/phase5_audit_report.json](reports/phase5_audit_report.json) | [reports/final_submission_audit.json](reports/final_submission_audit.json) | [reports/metrics/phase4_blend_summary.json](reports/metrics/phase4_blend_summary.json)
- Speed Ledger & Experiment Logs: [reports/speed_jobs.md](reports/speed_jobs.md) | [reports/experiment_log.csv](reports/experiment_log.csv) | [reports/experiment_log_full.csv](reports/experiment_log_full.csv)
