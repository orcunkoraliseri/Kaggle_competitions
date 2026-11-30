# House Prices Competition — Master Setup & Data Learning Prompt

Copy and paste the prompt inside the block below into a new or current agent session once you have either placed `kaggle.json` in `C:\Users\o_iseri\.kaggle\` or dropped the downloaded zip into `C:\Users\o_iseri\Desktop\kaggle\`.

````text
You are working on the Kaggle competition "House Prices - Advanced Regression Techniques" (`house-prices-advanced-regression-techniques`, https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

Your goal in this session is to download and organize the official dataset, inspect every piece of competition documentation and schema detail, run thorough exploratory data analysis (EDA), and produce a complete, verified competition knowledge brief so we are ready to build top-performing models next.

Follow these rules strictly:
- Do not bypass authentication or competition rules. If neither the dataset files/zip nor Kaggle credentials (`C:\Users\o_iseri\.kaggle\kaggle.json` or `KAGGLE_API_TOKEN`) are present, check `Downloads` first; if still missing, stop and tell me what is missing.
- If running any step on the Speed HPC cluster (`speed-submit*`), NEVER run Python, package installs, or archive extraction on login nodes — run all compute and unpacking inside `sbatch -t 7-00:00:00` jobs.
- Base every column name, row count, missing count, metric definition, and distribution claim on actual files and script output you observed.

Execute these steps in order:

1. **Workspace & Data Acquisition**
   - Work inside `C:\Users\o_iseri\Desktop\kaggle\house-prices\` with subdirectories `data/raw/`, `scripts/`, and `reports/`.
   - Check for existing files (`train.csv`, `test.csv`, `data_description.txt`, `sample_submission.csv`) or `.zip` archives in `C:\Users\o_iseri\Desktop\kaggle\` and `~\Downloads`.
   - If not downloaded yet and `kaggle.json` (or `KAGGLE_API_TOKEN`) is available, ensure `kaggle` CLI is installed (use `uv` if needed), download `house-prices-advanced-regression-techniques`, and unzip into `data/raw/`.
   - Verify all 4 files exist and record file sizes, line counts, and header columns.

2. **Competition Rules, Metric & Submission Contract**
   - Inspect `sample_submission.csv` to verify the exact ID column name, target column name, row count, ID range, and prediction format.
   - Verify the competition overview, evaluation metric (RMSLE on the target column), rules, and daily submission limits from https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques.

3. **Full Feature Dictionary Parsing (`data_description.txt`)**
   - Read the entire `data_description.txt` file carefully.
   - Classify every predictor column in `train.csv` into:
     1. Continuous numeric
     2. Discrete count, year, or area numeric
     3. Numeric codes that actually represent categorical values (e.g., building sub-class codes, sale month/year)
     4. True ordinal categoricals (extract the exact rank orderings directly from `data_description.txt`)
     5. Nominal categoricals
   - Explicitly list every column where `NA` means "feature absent" (e.g., no pool, no basement, no garage, no alley, no fireplace, no fence) versus columns where `NA` represents genuine missing data.

4. **Reproducible EDA (`scripts/eda.py`)**
   - Write and run a clean Python script `scripts/eda.py` (using `uv run` or the active environment) that prints and saves `reports/eda_summary.json` and `reports/eda_summary.txt` covering:
     - Train vs. test shapes, exact column differences, duplicate ID check, and train/test ID overlap check.
     - Target distribution: min, max, median, mean, std, quantiles, skewness/kurtosis before and after `np.log1p`, plus extreme outlier inspection (e.g., large floor area with anomalously low sale price or extreme leverage points).
     - Complete missing-value audit for both `train.csv` and `test.csv`, separating structural `NA`s from true missing values and highlighting columns missing only in `test.csv`.
     - Categorical audit: cardinality per column, rare levels (`< 5` rows), categories present in `test` but unseen in `train`, and near-zero-variance columns.
     - Numeric audit: zero-inflation rates, skewness, and anomalous/impossible values (such as out-of-range years, remodel year earlier than build year, or unexpected negatives).
     - Association and collinearity: top Pearson and Spearman correlations with `log1p(target)`, highly correlated feature pairs (`|r| > 0.8`), and a train-vs-test distribution shift check (e.g., adversarial AUC or feature-level shift summary).

5. **Deliverable: Competition Knowledge Brief**
   - Write `C:\Users\o_iseri\Desktop\kaggle\house-prices\COMPETITION_BRIEF.md` summarizing everything learned:
     - Verified evaluation metric and exact loss function (`RMSE` on `log1p` target).
     - Full feature taxonomy and exact ordinal mappings table.
     - Missingness and `NA`-handling rules (structural vs. true missing).
     - Confirmed outliers, data quirks, and train/test shift risks.
     - Recommended cross-validation scheme (e.g., stratified K-fold on binned target), baseline model stack (regularized linear models + gradient-boosted trees), and high-value domain feature engineering ideas tailored to residential building characteristics.
   - Do not train final submission models yet unless asked; stop after verifying `COMPETITION_BRIEF.md` and `scripts/eda.py` outputs, and provide a concise summary of key findings and any blockers.
````
