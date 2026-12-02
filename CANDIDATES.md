# Kaggle Competition Candidates (Audited December 1, 2026)

Audit of active Kaggle competitions matched against Dr. Orcun Koral Iseri's background (`orcunkoraliseri.com`): Urban Building Energy Modeling (UBEM), occupancy and human behavior modeling, building physics and HVAC, indoor thermal comfort, climate change adaptation, and energy/carbon systems.

Excludes already-started `neurips-2026-smart-buildings` (confirmed no companion tracks exist) and completed `house-prices` / `store-sales`.

---

## Tier 1: Direct Building, MEP, & Energy Matches

### 1. Google — Agent Harness on Physical-Engineering's Last Exam (PLE)
- **URL:** https://www.kaggle.com/competitions/physical-engineerings-last-exam
- **Category:** Featured Hackathon (146 teams)
- **Prize:** $400,000 (1st: $250,000 | 2nd: $100,000 | 3rd: $50,000)
- **Deadline:** January 5, 2027, 11:59 PM UTC (~1 month left; no separate merger deadline)
- **Submission:** Kaggle Writeup (≤2,000 words) + GitHub code harness (Apache-2.0/MIT) targeting one of 11 Google-sponsored models; top 100 advance to 56 hidden container-evaluated engineering tasks ranked on the performance–cost Pareto frontier.
- **Background Fit:** Direct engineering and building-systems match. Benchmark tasks work over real 3D CAD/IFC4 BIM models, specs, and geotechnical/utility files—explicitly including chilled-water piping routing around structural grids and sprinklers, clash-free IFC4 building models, 25-year cooling-tower cost studies, seismic shear walls, and foundation settlement memos.

### 2. Heating systems optimalisation
- **URL:** https://www.kaggle.com/competitions/heating-systems-optimalisation
- **Category:** Community Prediction Competition (2 teams)
- **Prize:** Kudos
- **Deadline:** ~9 months remaining
- **Evaluation & Submission:** Custom 10-year TCO/energy score via `simulator.py` across 8,760 hourly steps (2024 ERA5 weather public, hidden weather year private); CSV (`id,value`, 78 rows specifying component/controller choices for 3 retrofit designs).
- **Background Fit:** Exact domain match to residential building energy modeling and HVAC sizing/control. Design three retrofit heating/energy systems for a 1927 Belgian coastal house using real equipment catalogues (heat pumps, PV, PVT, solar thermal, batteries, hot-water tanks, thermochemical storage) and rule-based vs. 48-hour forecast LP MPC control with ERA5 weather and Elia grid prices.

---

## Tier 2: Climate, Thermal Telemetry, & Urban Hazard Matches

### 3. ClimX: Extreme-aware climate model emulation (+ Optional UQ Track)
- **URLs:** https://www.kaggle.com/competitions/climx-main-track | https://www.kaggle.com/competitions/climx-uq-track
- **Category:** Community Prediction Competition (317 teams main / 13 UQ)
- **Prize:** €3,300 (~$3,700) ESA Φ-lab prize + co-authorship invitation on peer-reviewed paper (UQ track: Kudos)
- **Deadline:** December 15, 2026 (13 days remaining)
- **Evaluation & Submission:** Region-wise `nNSE` across 15 ETCCDI extreme indices (heatwaves `TXx`/`SU`/`TR`, droughts `CDD`, rainfall); CSV/Parquet (2015–2100 SSP2-4.5 projections on 192×288 NorESM2-MM grid; ~200 GB full dataset on Hugging Face, <1 GB lite debug dataset on Kaggle).
- **Background Fit:** Strong climate-resilience match (emulating extreme heatwaves, temperature, wind, humidity, and precipitation relevant to future building weather files and urban microclimate).

### 4. MeDiTwin: Extending the modalities of the MESOGEOS model
- **URL:** https://www.kaggle.com/competitions/mesogeos-plus-one
- **Category:** Community Prediction Competition (36 teams)
- **Prize:** €1,900 (~$2,100) + potential Digital Twin integration
- **Deadline:** ~2 months remaining
- **Evaluation & Submission:** AUPRC on next-day wildfire ignition; CSV (`competition_id,prediction`) adding exactly one external interpretable variable (ERA5, terrain, vegetation, or human/infrastructure) to a frozen 24-variable LSTM.
- **Background Fit:** Adjacent climate-hazard and spatiotemporal environmental/human-infrastructure feature engineering.

### 5. Blackout Transfer: Forecasting Through Sensor Outages
- **URL:** https://www.kaggle.com/competitions/blackout-transfer-forecasting-through-sensor-outages
- **Category:** Community Prediction Competition (1 team)
- **Prize:** Kudos
- **Deadline:** ~1 month remaining
- **Evaluation & Submission:** RMSE on `target_core_temp_c` across 20 unseen facilities; CSV (`row_id,target_core_temp_c`).
- **Background Fit:** Clean thermal-dynamics and cross-building transfer benchmark forecasting core temperature from 5-minute facility telemetry under sensor dropouts.

### 6. GPU Hotspot: Virtual Thermal Sensor
- **URL:** https://www.kaggle.com/competitions/sefixzaglotask
- **Category:** Community Prediction Competition (12 teams)
- **Prize:** Kudos
- **Deadline:** ~7 months remaining
- **Evaluation & Submission:** RMSE on `temp_hotspot_c` across 260 unseen devices; CSV.
- **Background Fit:** Adjacent thermal physics and cooling telemetry (`power_w`, fan duty, cold-aisle inlet air temperature) with cross-device generalization.

### 7. Territorial Convergence: Ahead of the Impact
- **URL:** https://www.kaggle.com/competitions/territorial-convergence-ahead-of-impact
- **Category:** Community Prediction Competition (newly launched)
- **Prize:** Kudos
- **Deadline:** ~4 months remaining
- **Evaluation & Submission:** Composite Anticipatory Skill Score (population-weighted RMSLE + Average Precision) across 1,121 Colombian municipalities; CSV.
- **Background Fit:** Adjacent municipal climate-risk and population-exposure modeling using NASA POWER climate reanalysis and census/population panels.

---

## Tier 3: Power Grid, Emissions, & Engineering Surrogates

- **Ensimag IF - Algorithmic trading 2026** (https://www.kaggle.com/competitions/ensimag-if-2026) — Community, Kudos, ~10 months left. German 15-min electricity price spread forecasting from day-ahead wind, solar, and load forecasts.
- **Earth Breathing** (https://www.kaggle.com/competitions/earth-breathing) — Community, Kudos, ~2 months left. Country-level annual CO₂ emissions prediction across 53 unseen countries from population, GDP, and energy/electricity mix.
- **SHARP Raptor Challenge** (https://www.kaggle.com/competitions/sharp-raptor-challenge) — Community, Knowledge, ~7 months left. CFD aerodynamic pressure surrogate modeling replacing expensive RANS simulations.
- **Squares in Squares** (https://www.kaggle.com/competitions/squares-in-squares) — Playground, $50,000, due July 18, 2027. Continuous spatial layout/packing optimization.
- **NFL Big Data Bowl 2027** (https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) — Featured Hackathon, $100,000, due January 6, 2027. High-frequency (10 Hz) tracking sensor analytics (sports domain, weak domain fit).

*(Note: Expiring within days and omitted from main tiers: `WattBot 2026` [1 day], `SNWA lab 3 26Z` [2 days], `Энергия умной теплицы / Smart Greenhouse Energy` [4 days], `Design a low-friction thrust bearing` [4 days], `Forecasting Turbulence` [11 days], `ROGII Wellbore curves` [19 days, $10k oil well logs], `OPV Molecule` solar-cell Q4 [30 days].)*

---

## ClimX Participation Checklist (`climx-main-track` & `climx-uq-track`)

- **Join on Kaggle:** Open https://www.kaggle.com/competitions/climx-main-track (and optionally https://www.kaggle.com/competitions/climx-uq-track), click **Join Competition**, and accept the rules before **December 15, 2026** (team merger window closed Nov 15, 2026).
- **Starter Kit & Full Data:** Clone https://github.com/IPL-UV/ClimX for data loaders, baselines, `rnNSE.py`, and `kaggle_submission.py`. Use Kaggle's lite dataset (`797 MB`, `12×18`) only for debugging; pull the full `192×288` NetCDF-4 dataset (`~200 GB`) from https://huggingface.co/datasets/isp-uv-es/ClimX for competitive training (local/HPC storage recommended).
- **Mandatory Rules:**
  - **No external climate data or pretrained climate models:** External CMIP6 data and models pretrained on CMIP6/NorESM2-MM are banned; train only on Historical (`1850–2014`) + `SSP1-2.6`, `SSP3-7.0`, `SSP5-8.5` (`2015–2100`) to predict held-out `SSP2-4.5` (`2015–2100`).
  - **Daily-fields-first rule:** Predict the 7 daily surface fields (`tas`, `tasmax`, `tasmin`, `pr`, `huss`, `psl`, `sfcWind`) first and compute the 15 ETCCDI indices via the official `climpact` code (direct index prediction or fitted post-processing on index maps is disallowed).
  - **Open-source winner requirement:** Top teams must release training/inference code and model weights under MIT or Apache 2.0 to pass reproducibility checks for prizes (€3,300 on Main Track) and journal paper co-authorship.
- **Submission Upload:** Offline prediction upload is allowed (Kaggle Notebook not required). Upload Parquet or index-free CSV matching `sample_submission.parquet` (`4,755,456` rows = `86 years × 192 lat × 288 lon`, `16` columns on Main Track; `136` quantile columns in `sample_submission.csv` on UQ Track).
