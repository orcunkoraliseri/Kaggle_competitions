# Store Sales Competition — Phase 0 Setup & Data Learning Prompt

Copy and paste the prompt inside the block below into a new or current agent session once you have downloaded the dataset zip or CSVs into `C:\Users\o_iseri\Desktop\kaggle\store-sales\data\raw\` (or `~\Downloads`).

````text
You are working on the Kaggle competition "Store Sales - Time Series Forecasting" (`store-sales-time-series-forecasting`, https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

Your goal in this session is to organize and verify the official dataset, inspect every competition rule and table relationship, run thorough time-series exploratory data analysis (EDA), and produce a complete, verified `COMPETITION_BRIEF.md` so we are ready for Phase 1 architecture and validation design.

Follow these rules strictly:
- Do not bypass authentication or competition rules. Look for the 7 raw CSVs or `.zip` archive in `C:\Users\o_iseri\Desktop\kaggle\store-sales\data\raw\`, `C:\Users\o_iseri\Desktop\kaggle\store-sales\`, `C:\Users\o_iseri\Desktop\kaggle\`, and `~\Downloads`. If any files are missing, stop and list exactly what is missing.
- If running any step on the Speed HPC cluster (`speed-submit*`), NEVER run Python, package installs, or archive extraction on login nodes — run all compute and unpacking inside `sbatch -t 7-00:00:00` jobs.
- Base every column name, row count, date range, missing count, metric definition, and distribution claim on actual files and script output you observed.

Execute these steps in order:

1. **Workspace & Data Verification**
   - Work inside `C:\Users\o_iseri\Desktop\kaggle\store-sales\` (`data/raw/`, `scripts/`, `reports/`, `src/store_sales/`, `submissions/`, `Prompt/`).
   - If a `.zip` archive (`store-sales-time-series-forecasting.zip`) is found, unpack it into `data/raw/`.
   - Verify all 7 official files exist in `data/raw/`:
     - `train.csv`, `test.csv`, `sample_submission.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`
   - Record file sizes, row counts, column headers, and date ranges for every file.

2. **Competition Rules, Metric & Submission Contract**
   - Inspect `sample_submission.csv` to verify exact ID column (`id`), target column (`sales`), row count, ID range, and formatting.
   - Confirm exact evaluation metric (`RMSLE` = `RMSE` on `log1p(sales)` with predictions clipped at `>= 0`), forecast horizon (`2017-08-16` to `2017-08-31`, 16 days), and daily submission limits.

3. **Reproducible Time-Series EDA (`scripts/eda.py`)**
   - Write and run `scripts/eda.py` (using `uv` / `.venv`) that prints and saves `reports/eda_summary.json` and `reports/eda_summary.txt` covering:
     - **Panel structure & completeness:** exact counts of unique dates, `store_nbr` (54), and `family` (33); check for duplicate `(date, store_nbr, family)` keys; identify missing calendar dates (e.g., Dec 25 closures), late-opening stores (leading zeros), and store-family pairs with all-zero sales (overall and in the last 3–6 months).
     - **Target (`sales`) distribution:** min/max/quantiles, negative-value check, zero-inflation rate overall and by family, integer vs fractional sales by family, and `log1p(sales)` distribution.
     - **Exogenous & auxiliary tables:**
       - `onpromotion`: distribution, zero rate, train-vs-test shift, and historical regime changes.
       - `oil.csv`: date coverage across train + test, missing days (weekends/holidays), and causal interpolation check.
       - `holidays_events.csv`: counts by `type`, `locale`, `locale_name`, and `transferred`; list all events overlapping the test window (`2017-08-16..31`) and matching August periods in prior years.
       - `transactions.csv`: exact date coverage (confirm it ends with `train.csv`), missing store-date pairs, and correlation with total daily store sales.
       - `stores.csv`: `city`, `state`, `type`, `cluster` counts and join integrity with `train`/`test`.
     - **Temporal dynamics & shocks:** day-of-week seasonality, Ecuador public-sector payday effect (15th and month-end), April 16 2016 earthquake anomaly window, and recent 2017 trend stability vs earlier years (2013–2015).

4. **Deliverable: Competition Knowledge Brief**
   - Write `C:\Users\o_iseri\Desktop\kaggle\store-sales\COMPETITION_BRIEF.md` summarizing everything verified:
     - Verified metric (`RMSLE`), exact loss (`RMSE` on `log1p`), and submission contract.
     - Schema and join map across all 7 tables, including test-time feature availability (no-leakage rules for `transactions.csv`, `oil.csv`, and lags).
     - Confirmed data quirks (Dec 25 gaps, late-opening stores, zero-sales series, `transferred` holidays, 2016 earthquake shock, payday spikes).
     - Recommended multi-origin 16-day temporal CV strategy, baseline model stack (e.g., seasonal naive + hybrid Ridge/GBDT + diverse tree/neural families), and highest-ROI domain features.
   - Do not train final submission models yet; stop after verifying `COMPETITION_BRIEF.md` and `scripts/eda.py` outputs, and provide a concise summary of key findings and any blockers.
````
