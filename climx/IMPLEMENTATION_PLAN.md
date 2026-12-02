# Implementation Plan: ClimX (`climx-main-track` & `climx-uq-track`)

**Target Deadline:** December 15, 2026 (13-day sprint from December 1, 2026)  
**Compliance Standard:** 100% official `isp-uv-es/ClimX` data only, 100% daily-fields-first (`tas`, `tasmax`, `tasmin`, `pr`, `huss`, `psl`, `sfcWind`), official `xclim==0.59.1` indices, MIT license.

---

## 1. Core Scientific Strategy (Why Deterministic Emulators Fail & How We Win)

Official full-grid baselines (`Climatology: -0.565`, `GNN: -0.483`, `NN: -0.466`, `LPS: -0.449`) all score strongly negative because predicting the conditional daily mean $E[X_t \mid F_t]$ collapses daily weather variance and wet/dry spell persistence, creating huge systematic biases on extreme indices (`CDD R² ≈ -862`, `CWD R² ≈ -611`, `SDII R² ≈ -62`, `R10mm R² ≈ -12`, `R95p R² ≈ -9.8`).

Our winning design exploits the exact mathematical structure of both competition metrics within strict legality:
1. **Generate realistic, variance-preserving, temporally & spatially coherent daily fields** $X^{(m)} \sim \hat{P}(X_{2015:2100} \mid F_{2015:2100})$ across all 7 variables (`tasmin <= tas <= tasmax`, `pr >= 0`, `huss >= 0`, `sfcWind >= 0`).
2. **Compute all 15 ETCCDI indices per realization** using our Numba-accelerated kernel verified to `< 1e-5` parity (`0` integer diff) against `vendor/ClimX/src/indices_xclim.py`.
3. **Legal Index-Space Aggregation:**
   - **Main Track (`rnNSE`):** Average indices *unweighted* across $M$ independent stochastic daily realizations of the same emulator ($\bar{Y}_M = \frac{1}{M}\sum_{m=1}^M \text{index}(X^{(m)})$), eliminating Monte Carlo variance and converging to the Bayes-optimal MMSE predictor $E[\text{index}(X) \mid F]$.
   - **UQ Track (`crps_nNSE`):** Compute the 9 empirical quantiles (`0.05..0.95`) across the $M$ realizations per cell and year, directly minimizing trapezoidal CRPS.

---

## 2. Architecture & Directory Layout

- `vendor/ClimX/` — Read-only reference clone (`142de0941414cf4b113dd44d2187b46aa53b5ae2`).
- `src/climx_emu/`:
  - `io.py` — Clean NetCDF loading (bypassing `open_mfdataset` `time x time_month` broadcasting), 2-box GHG radiative forcing + aerosol features, `enforce_physical_invariants`.
  - `cv.py` — Frozen 3-fold Leave-One-SSP-Out (`fold_ssp126`, `fold_ssp370`, `fold_ssp585`) + disjoint seed tiers (`TUNE 1000..1099`, `CONFIRM 2000..2099`, `AUDIT 9000..9099`).
  - `indices.py` — Official `xclim==0.59.1` wrapper + Numba-accelerated `compute_indices_fast`.
  - `metrics.py` — Exact `rnNSE.py` and `crps_nNSE.py` wrappers with per-index and per-AR6-region diagnostics.
  - `verify_submission.py` — Schema, bounds, finite, ordering, and quantile-monotonicity checks for Main (`4,755,456 × 16`) and UQ (`4,755,456 × 139`).
  - `experiment.py` — Idempotent `reports/experiment_log.csv` writer.
  - `models/` — Orthogonal daily-field model families.
- `scripts/speed/` — SLURM `.sbatch` scripts (`-t 7-00:00:00`, `HDF5_USE_FILE_LOCKING=FALSE`, `<= 32` CPUs, `<= 4` GPUs, zero login-node compute).

---

## 3. Orthogonal Daily-Field Model Roadmap (Full `192 × 288` on Speed HPC)

1. **Family A — Physics-Statistical Pattern Scaling + Coherent Synoptic Weather Resampling (`src/climx_emu/models/family_a.py`):**
   - Fits per-fold forced shifts in monthly/seasonal mean, daily standard deviation (variance-ratio scaling for `tas`, `tasmax`, `tasmin`, `huss`, `psl`, `sfcWind`), diurnal temperature range (`DTR`), wet-day frequency (`pr >= 1 mm/day`), and wet-day intensity/tail quantiles as smooth Ridge/Huber functions of 2-box GHG radiative forcing + spatial/hemispheric aerosol forcings.
   - Resamples coherent full-year (or seasonal-block) de-trended synoptic trajectories from the fold's training pool (`hist` + 2 training SSPs only), applies non-stationary forced quantile/location-scale mapping in daily-field space, and generates $M = 20..50$ realizations.
   - Fast, zero drift, preserves spatial correlation, cross-variable coupling, and multi-day spell persistence (`WSDI`, `CSDI`, `CDD`, `CWD`, `Rx5day`).
2. **Family B — Spatiotemporal Neural Distributional Emulator on Speed A100 GPUs (`src/climx_emu/models/family_b.py`):**
   - Spherical/periodic-lon ConvNeXt / ResUNet predicting per-cell daily **distributional parameters** (mean + log-scale + AR(1)/wet-day logits + tail shape, NOT collapsed point MSE!) conditioned on radiative forcing, spatial aerosols, DOY harmonics, and static topography/latitude embeddings.
   - Trained with Gaussian/Gamma-hurdle NLL + differentiable soft-quantile/variance-matching auxiliary losses on daily fields.
   - Sampled with calibrated spatiotemporally correlated Gaussian/Markov weather innovations across $M$ realizations.
3. **Family C — Latent-EOF / Analog-Hybrid Generative Daily Emulator (`src/climx_emu/models/family_c.py`):**
   - Separates forced response (predicted in daily-field space via Family B / pattern scaling) from internal climate variability modeled via conditional spatial EOF + VAR(p) / flow-matching or analog-conditioned residual synthesis, capturing teleconnection modes (ENSO-like interannual variability affecting `CDD`, `CWD`, `Rx5day`, `GSL`).
4. **Legal Daily-Field Hybridization:**
   - Combine forced daily mean/variance maps from Family A + Family B in **daily-field space** before running `compute_indices_fast` (100% compliant with FAQ: weighted blending happens strictly on the 7 daily variables, and `M`-realization index aggregation uses only unweighted mean / empirical quantiles).

---

## 4. Phased 13-Day Sprint Schedule & Promotion Gates

- **Phases 0–2 (Days 1–2):** Brief, LOSO CV, parity tests (`< 1e-5` indices, `< 1e-10` metric), adversarial plan review (`IMP_REVIEW.md`), Speed `171.4 GB` download + float32 memmap cache, lite smoke submission.
- **Phase 3B (Days 3–5):** Full `192 × 288` baselines + Family A v1/v2 on Speed (`32` CPU parallel index workers) -> first full-grid Kaggle Main & UQ smoke submissions to verify public LB scoring and `R95p` units.
- **Phase 4 (Days 6–8):** Train Family B (A100 GPU) and Family C on Speed; evaluate $M \in \{1, 5, 10, 20, 40\}$ scaling; diagnose worst-3 indices (`CDD`, `CWD`, `Rx5day`/`CSDI`).
- **Phase 5 (Days 9–11):** Legal daily-field hybridization, `M` scaling, untouched `AUDIT_SEEDS` (`9000..9099`) & historical temporal audit (`PRE_SUBMISSION_REVIEW.md` -> `GO`), MIT reproducibility dry-run (`<= 1` GPU, `<= 24 h`).
- **Phase 6 (Days 12–13, >= 24h before Dec 15):** Final Parquet/CSV generation, Kaggle Main + UQ upload, slot selection (`Slot A`: best LOSO hybrid; `Slot B`: orthogonal pure Family A/B hedge), and lock `Prompt/climx_prediction_prompt.md`.
