# ClimX Submission Checklist & Reproducibility Guide

**Deadline:** December 15, 2026 | **Phase 5 Audit:** `PASSED` (`reports/phase5_audit_report.json`)

---

## 1. Ready Submission Artifacts

| Track | Competition ID | File Path | Rows × Cols | Size | Status |
|---|---|---|---:|---:|---|
| **Main Track** | `climx-main-track` | `submissions/full_main_final_M100.parquet` | `4,755,456 × 16` | `194.19 MB` | Submitted (`COMPLETE`, Public `0.09947`, ref `59292673`) |
| **UQ Track** | `climx-uq-track` | `submissions/full_uq_final_M100.parquet` | `4,755,456 × 139` | `1300.51 MB` | Submitted (`COMPLETE`, Public `0.53950` / #7 LB, ref `59292594`) |

> **Submission Note:** `full_main_final_M100.parquet` (`FamilyA_QDM_v2` with `M=100`, `AUDIT_9000 M=80 rnNSE = +0.1355`, `uq = +0.2943`) is our top-ranked LOSO & confirmation/audit candidate. Orthogonal individual backups (`full_main_famC_M60.parquet` and `full_main_famB_v2_M60.parquet`) remain archived on Speed HPC `/speed-scratch/o_iseri/climx/submissions/` if a secondary Kaggle slot hedge is desired.

---

## 2. Verification Sign-Offs

- [x] **Official Competition Rules:** Zero external CMIP6 data/weights; daily-fields-first generation of all 7 fields (`tas, tasmax, tasmin, pr, huss, psl, sfcWind`); zero index-space fitting or cross-model index blending.
- [x] **LOSO & Confirmation/Audit Tiers:** Full `192 × 288` 3-fold LOSO completed (`TUNE_1000`, `CONFIRM_2000`, `AUDIT_9000`); cross-seed gap = `0.000240`.
- [x] **Daily Physics Invariants (`reports/final_submission_audit.json`):** `0` non-finite values, `0` `tasmin <= tas <= tasmax` violations, `0` negative `pr`/`huss`/`sfcWind` values across `100` realizations + `5` full-7-var spot audits.
- [x] **Independent Phase 5 Audit (`reports/phase5_audit_report.json`):**
  - `mit_and_repo_hygiene`: `true` (`MIT LICENSE`, `pyproject.toml`, `uv.lock`, `.gitignore`, `0` tracked binaries)
  - `zero_leakage_structure`: `true` (`ssp245` excluded from LOSO; `1961–1990` base period)
  - `index_and_metric_parity`: `true` (`ALL PARITY TESTS PASSED`)
  - `main_submission_schema`: `true` (`4,755,456 × 16`)
  - `uq_submission_schema`: `true` (`4,755,456 × 139`, monotonic quantiles)
- [x] **External Kaggle Upload Completed (`2026-12-03`):**
  - `climx-main-track`: ref `59292673`, `SubmissionStatus.COMPLETE`, public score **`0.09947`**.
  - `climx-uq-track`: ref `59292594`, `SubmissionStatus.COMPLETE`, public score **`0.53950`** (rank **#7** on public leaderboard).

---

## 3. Kaggle Upload Commands (Run After User Confirmation)

```powershell
# Main Track (climx-main-track)
C:\Users\o_iseri\.kaggle-cli\Scripts\kaggle.exe competitions submit `
  -c climx-main-track `
  -f C:\Users\o_iseri\Desktop\kaggle\climx\submissions\full_main_final_M100.parquet `
  -m "FamilyA_QDM_v2 ghg2 alpha50 stratified M=100 (LOSO AUDIT rnNSE=+0.1355)"

# UQ Track (climx-uq-track)
C:\Users\o_iseri\.kaggle-cli\Scripts\kaggle.exe competitions submit `
  -c climx-uq-track `
  -f C:\Users\o_iseri\Desktop\kaggle\climx\submissions\full_uq_final_M100.parquet `
  -m "FamilyA_QDM_v2 ghg2 alpha50 stratified M=100 (LOSO AUDIT crps_nNSE=+0.2943)"
```

---

## 4. End-to-End Open-Source Reproducibility Commands (MIT License)

1. **Install locked dependencies:** `uv sync --frozen`
2. **Stage full `192 × 288` cache & QDM statistics on Speed HPC (`sbatch`):**
   - `scripts/run_full_cache.py` → `scripts/run_full_qdm_stats.py`
3. **Train & evaluate all three orthogonal daily-field families (`sbatch`):**
   - `scripts/run_full_famA_v2.py`
   - `scripts/run_full_famB_gpu.py` (GPU optional; `wB=0.0` in final submission)
   - `scripts/run_full_famC.py`
4. **Run Phase 4 simplex selection, confirmation/audit seeds, and `M=100` final synthesis (`sbatch`):**
   - `scripts/run_full_phase4_blend.py`
5. **Run independent Phase 5 audit locally:**
   - `uv run python -u scripts/run_phase5_audit.py --main-parquet submissions/full_main_final_M100.parquet --uq-parquet submissions/full_uq_final_M100.parquet`
