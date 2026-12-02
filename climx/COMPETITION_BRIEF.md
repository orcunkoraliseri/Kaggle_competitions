# Competition Brief: ClimX (`climx-main-track` & `climx-uq-track`)

**Verified against:** `vendor/ClimX` commit `142de0941414cf4b113dd44d2187b46aa53b5ae2`, Hugging Face `isp-uv-es/ClimX`, `reports/eda_summary.json`, and `reports/uq_schema.json`.
**Deadline:** December 15, 2026 | **Prizes (Main Track):** €3,300 ESA Φ-lab (€1,800 / €1,000 / €500) + journal paper co-authorship | **License Requirement:** MIT or Apache-2.0 code + weights + reproducibility check (`<= 1` GPU `<= 80 GB` VRAM, `<= 256 GB` RAM, `<= 24 h`).

---

## 1. Problem Formulation & Official Data

- **Task:** Emulate the **NorESM2-MM** Earth System Model (single member `r1i1p1f1`) at `192 × 288` (~1°) spatial resolution:
  - **Training:** `Historical` (`1850–2014`, `60,224` daily steps; `2014-12-31` omitted in `noleap`) + `ssp126`, `ssp370`, `ssp585` (`2015–2100`, `31,389` daily steps; `2100-12-31` omitted in `noleap`).
  - **Test (Held-out):** `ssp245` (`2015–2100`, `31,389` daily steps; only forcings released).
- **Dataset Sizes:**
  - **Lite (`12 × 18`, subsampled 16×):** 7 NetCDF-4 files in `data/raw/lite/` (~708 MB uncompressed).
  - **Full (`192 × 288`):** 7 NetCDF-4 files on `isp-uv-es/ClimX` (`171.447 GB`), staged on Speed HPC `/speed-scratch/o_iseri/climx/data/full/`.
- **Forcing Variables (`10`):**
  - 5 Global annual GHGs (mole fractions): `CO2_LBC` (`284 ppm` in 1850 → `398 ppm` in 2014 → `446 / 603 / 867 / 1135 ppm` by 2100 across `ssp126 / ssp245 / ssp370 / ssp585`), `CH4_LBC`, `N2O_LBC`, `CFC11eq_LBC`, `CF2CL2_LBC`. Note `ssp245` lies cleanly between `ssp126` and `ssp370`/`ssp585` on `CO2_LBC` and `N2O_LBC`.
  - 5 Monthly spatial aerosols (`molecules cm-2 s-1`): `BC_AX`, `BC_N`, `SO2`, `SO4_PR`, `OM_NI` (contain negative values in SSPs; handle via signed `sign(x)*log10(|x|+eps)` or pos/neg split).
- **Daily Target Variables (`7`):**
  - `tas`, `tasmax`, `tasmin` (`K`), `pr` (`kg m-2 s-1`, `86400 * pr = mm/day`), `huss` (`1`), `psl` (`Pa`), `sfcWind` (`m s-1`).
  - Physical invariants observed in truth (`0` violations in `hist` and `train_ssps`): `tasmin <= tas <= tasmax`, `pr >= 0`, `huss >= 0`, `sfcWind >= 0`.
- **Grid & Ordering:**
  - `lat`: `192` points from `-90.0` to `+90.0` (`-90.0, -89.057592, ..., 90.0`).
  - `lon`: `288` points from `0.0` to `358.75` (`1.25°` step).
  - Calendar: `noleap` (`365` days/year, `2014-12-31` and `2100-12-31` absent).

---

## 2. Official 15 ETCCDI Indices (`vendor/ClimX/src/indices_xclim.py`, `xclim==0.59.1`)

All indices are annualized (`86` rows per cell for `2015–2100`):
- **Temperature Intensity & Counts (Kelvin / days):**
  - `TXx` (K): monthly max of `tasmax` → annual max (`K`).
  - `TNn` (K): monthly min of `tasmin` → annual min (`K`).
  - `SU` (days): annual count `tasmax > 298.15 K` (`25 °C`).
  - `TR` (days): annual count `tasmin > 293.15 K` (`20 °C`).
  - `FD` (days): annual count `tasmin < 273.15 K` (`0 °C`).
  - `ID` (days): annual count `tasmax < 273.15 K` (`0 °C`).
  - `GSL` (days): `xclim.indices.growing_season_length(tas, thresh="5 degC", freq="YS")` (`mid_date="07-01"`).
- **Temperature Percentile Spells (`base_period = 1961-01-01..1990-12-31`, `window=5` DOY percentile):**
  - `WSDI` (days): annual sum of `>= 6`-day consecutive runs with `tasmax > TX90p_doy`.
  - `CSDI` (days): annual sum of `>= 6`-day consecutive runs with `tasmin < TN10p_doy`.
- **Precipitation Extremes & Spells (`pr_mm = pr * 86400`):**
  - `Rx5day` (mm): monthly max 5-day precipitation sum → annual max.
  - `CDD` (days): annual max consecutive days with `pr_mm < 1 mm/day`.
  - `CWD` (days): annual max consecutive days with `pr_mm >= 1 mm/day`.
  - `R95p` (mm): annual sum of `pr_mm` on days where `pr_mm > pr95p_doy` (all-days 95th percentile over `1961–1990`, `window=5`). *Note: `climx-uq-track.zip/sample_submission.csv` shows tiny pre-Aug-14 `R95p` values (`<=2.1e-5`), whereas `vendor/ClimX` commit `d5a51c3` (2026-08-14) and `results_full/` use `mm`; verify against live Kaggle submission in Phase 3.*
  - `R10mm` (days): annual count of days with `pr_mm >= 10 mm/day`.
  - `SDII` (mm/day): annual mean `pr_mm` across wet days (`pr_mm >= 1 mm/day`; `0` if none).

---

## 3. Evaluation Metrics & Submission Schemas

- **Main Track (`climx-main-track`):** `vendor/ClimX/rnNSE.py`
  - Per cell `(i,j)` with `Var_t(gt) > 1e-6`: `R²_ij = 1 - MSE_ij / Var_t(gt)`, `nNSE_ij = R²_ij / (2 - R²_ij) ∈ (-1, 1]`.
  - Cosine-latitude weighted mean within each of the 46 AR6 land regions (`27,871 / 55,296` cells), uniform mean across regions, uniform mean across the 15 indices.
  - Submission: `4,755,456` rows (`86 × 192 × 288`, ordered `year -> increasing lat -> increasing lon`), **16 columns**: `row_id,TXx,TNn,SU,TR,FD,ID,WSDI,CSDI,GSL,Rx5day,CDD,CWD,R95p,R10mm,SDII`.
- **UQ Track (`climx-uq-track`):** `vendor/ClimX/crps_nNSE.py`
  - Same AR6 cosine-lat structure, replacing cell MSE with time-averaged trapezoidal CRPS across `9` quantiles `τ = [0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95]`, normalized by baseline CRPS `B_kv` before `nNSE`.
  - Verified `sample_submission.csv` schema (`reports/uq_schema.json`): `4,755,456` rows, **139 columns**: `row_id,time,lat,lon` + `15 × 9 = 135` `{idx}_{q}` columns.

---

## 4. Compliance Rules & Core Scientific Insight

- **Zero External CMIP6 Data / Pretrained Climate Models:** Train strictly on official `isp-uv-es/ClimX`.
- **Daily-Fields-First & Legal Aggregation:** Every model outputs the 7 daily fields first; indices are computed via official `xclim` logic. On computed index arrays, ONLY **unweighted averaging across realizations of the same emulator** (Main Track) or **empirical quantiles across realizations** (UQ Track) is allowed. Zero index-space fitting, bias correction, or cross-model index blending.
- **Why Official Baselines Fail (`rnNSE = -0.45` to `-0.57`):** Deterministic daily regression collapses daily variance (`CDD R² ≈ -862`, `CWD R² ≈ -611`, `SDII R² ≈ -62`, `R10mm R² ≈ -12`, `R95p R² ≈ -9.8`).
- **Legal Statistical Fix (Bayes-Optimal `M`-Realization Expectation):** Generating `M` realistic, variance-preserving, temporally coherent daily realizations $X^{(m)} \sim P(X \mid F)$ and taking the unweighted mean $\frac{1}{M}\sum_{m=1}^M \text{index}(X^{(m)})$ eliminates Monte Carlo variance and converges to $E[\text{index}(X) \mid F]$, turning negative `R²` on noise-dominated precipitation/spell indices into `R² >= 0` (`nNSE >= 0`) while simultaneously producing calibrated 9-quantile distributions for the UQ Track.
