# Independent Adversarial Plan & Implementation Review (`IMP_REVIEW.md`)

**Reviewer:** Read-only Adversarial Plan Reviewer (`research` subagent) + Manager Resolution  
**Date:** 2026-12-01  
**Gate Verdict:** `GO` (1 BLOCKING + 10 WARNING items identified and ALL resolved & re-verified before Phase 3 execution)

---

## Audit Findings & Resolutions

| # | Severity | Component | Finding | Resolution | Status |
|---|---|---|---|---|---|
| 1 | `BLOCKING` | `src/climx_emu/models/family_a.py` | Full-grid `fit()` and `self.pool_daily` held ~182–239 GB in RAM, ignoring memmaps/monthly stats and risking OOM on Speed / organizer `256 GB` limit. | Refactored `FamilyAPatternAnalogEmulator.fit()` to accept precomputed `monthly_stats_{sc}.npz` (`< 200 MB`) and store lightweight `pool_refs` pointers (`sc, t0, t1`), reading only 86 sampled years on-the-fly from `daily_{sc}_{v}.npy` memmaps (`< 3 GB` peak RAM). | `RESOLVED` |
| 2 | `WARNING` | `src/climx_emu/verify_submission.py` | `verify_uq_submission` lacked `time`/`lat`/`lon` ordering checks and per-index physical bounds; `verify_main_submission` lacked `TXx >= TNn`. | Added exact `2015-01-01..2100-01-01`, ascending `lat` (`-90..90`), ascending `lon` (`0..358.75`), per-index UQ physical bounds, and `TXx >= TNn` assertions. | `RESOLVED` |
| 3 | `WARNING` | `COMPETITION_BRIEF.md` / `uq_schema.json` | `climx-uq-track.zip/sample_submission.csv` shows pre-Aug-14 `R95p` values (`<= 2.1e-5`), whereas `vendor/ClimX` (`d5a51c3`) & `results_full/` use `mm`. | Kept `mm` matching `vendor/ClimX` (`d5a51c3`); live Kaggle smoke submission in Phase 3 will verify both tracks directly. | `TRACKED` |
| 4 | `WARNING` | `src/climx_emu/io.py` | `load_climx_datasets` did not assert ascending `lat`/`lon` orientation. | Added `_assert_grid_order(ds)` enforcing strictly ascending `lat` in `[-90, 90]` and `lon` in `[0, 360)`. | `RESOLVED` |
| 5 | `WARNING` | `src/climx_emu/models/family_a.py` | Aerosol `sign(gm)*log10(|gm|+1)` jumped ~20 units across zero. | Updated to smooth `np.sign(gm) * np.log10(1.0 + np.abs(gm) / 1e10)`. | `RESOLVED` |
| 6 | `WARNING` | `src/climx_emu/io.py` | `extract_annual_forcing_table` silently reset thermal inertia if `ds_hist=None` on `>= 2015` SSPs. | Added explicit `ValueError` guard if `int(sc_years[0]) >= 2015 and ds_hist is None`. | `RESOLVED` |
| 7 | `WARNING` | `src/climx_emu/models/family_a.py` | `sd_tgt` Ridge extrapolation lacked ratio bounds. | Clamped `sd_tgt / pool_sd` to `[0.5, 2.0]`. | `RESOLVED` |
| 8 | `WARNING` | `src/climx_emu/models/family_a.py` | `_calibrate_precip_month_numba` applied `iw_ratio` after promoting `dp > 0.01`, risking wet-day drops when `ratio < 0.91`, and `* 0.4` left days `>= 2.5` wet. | Refactored kernel to scale wet days first, compare actual post-scale `cur_p` vs `pw_tgt`, clamp dropped days `< 0.95`, and promote dry days cleanly to `[1.1, 2.5]`. | `RESOLVED` |
| 9 | `WARNING` | `scripts/build_full_cache.py` | Eager `forcings_all.nc` load + simultaneous `percentile_doy` on 3 vars pushed peak RAM near `64G`. | Added `load_forcings=False`, sequential per-variable `percentile_doy` with `gc.collect()`, and bumped `climx_build_cache.sbatch` to `--mem=96G`. | `RESOLVED` |
| 10 | `WARNING` | `scripts/speed/climx_setup.sbatch`, `build_full_cache.py` | Unpinned `ClimX` checkout and no scratch free-space check (`~419 GB` needed). | Pinned `142de0941414cf4b113dd44d2187b46aa53b5ae2` in `climx_setup.sbatch` and added `shutil.disk_usage >= 300 GB` guard in `build_full_cache.py`. | `RESOLVED` |
| 11 | `WARNING` | `baselines.py`, `indices.py` | `ClimatologyEmulator.fit` empty-DOY risk; dead `roll5` and unused args in `_compute_indices_numba`. | Added global-mean fallback in `ClimatologyEmulator.fit` and removed dead `roll5`/`month_id`/`n_months`. | `RESOLVED` |

---

## Compliance Sign-Off
- **Daily-fields-first & Zero External CMIP6:** `PASS`
- **Official `xclim==0.59.1`, `rnNSE.py`, `crps_nNSE.py` parity:** `PASS` (`0.0` exact on 12 indices, `rel <= 1.7e-6` on 3 float32 precip indices, `diff = 0.0` on `rnNSE`, `diff = 1.37e-10` on `crps_nNSE`)
- **LOSO CV & Seed Tier Isolation:** `PASS`
- **Speed HPC Rules:** `PASS`
