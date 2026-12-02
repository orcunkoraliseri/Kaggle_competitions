# ClimX Project Board

**Competition:** `climx-main-track` & `climx-uq-track` | **Deadline:** December 15, 2026 | **Updated:** 2026-12-02 05:07 EST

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
- **Phase 3B & 4 — Full `192 × 288` Speed HPC DAG (96G OOM-Safe):** `RUNNING / QUEUED`
  - `1740641` (`climx_cache`, `COMPLETED` `03:57:20`) -> `1740665` (`climx_qdm_stats`, `COMPLETED` `01:09:35`) -> `1742331` (`climx_famA_v2`, `RUNNING` on `speed-42`, 12 CPU, 96G, `02:29:09`, `MaxRSS 78.4G`, `oof_famA_v2_ssp126.npz` `4.9G` saved, empty `.err`) & `1742332` (`climx_famB_gpu`, `RUNNING` on `speed-42`, 8 CPU, 1 A100 `2g.20gb`, 96G, `02:29:09`, `MaxRSS 68.9G`, both neural seeds trained, `oof_famB_v2_ssp126.npz` `4.9G` saved, empty `.err`) -> `1742333` (`climx_famC`, `PENDING afterok:1742331`, 12 CPU, 96G, `M=60`) -> `1742337` (`climx_phase4`, `PENDING afterok:1742332:1742333`, 12 CPU, 96G, M=40 simplex + M=80 CONFIRM/AUDIT + M=100 final parquets)
- **Phase 5 — Independent Pre-Submission & MIT Reproducibility Audit:** `IN_PROGRESS` (`scripts/run_phase5_audit.py --smoke` verified locally; awaiting final M=100 parquets)
- **Phase 6 — Final Packaging & Kaggle Upload (>= 24h buffer):** `PENDING`

## Key Artifacts
- Brief: [COMPETITION_BRIEF.md](COMPETITION_BRIEF.md)
- Plan: [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)
- Adversarial Plan Review: [IMP_REVIEW.md](IMP_REVIEW.md)
- Folds: [reports/folds.csv](reports/folds.csv)
- Speed Ledger: [reports/speed_jobs.md](reports/speed_jobs.md)
- Experiment Log: [reports/experiment_log.csv](reports/experiment_log.csv)
- Smoke Verification: [reports/smoke_verification.json](reports/smoke_verification.json)
