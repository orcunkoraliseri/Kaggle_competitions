"""Reproducible Phase 0 EDA for Store Sales - Time Series Forecasting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"

CSV_FILES = [
    "train.csv",
    "test.csv",
    "sample_submission.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
]
NA_TOKENS = ("", "NA", "NaN", "null", "None")


def audit_raw_csvs() -> dict:
    """Audit raw CSV byte sizes, columns, date ranges, and literal NA tokens."""
    inventory = {}
    for fname in CSV_FILES:
        path = RAW_DIR / fname
        size_bytes = path.stat().st_size
        df_raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        token_counts = {}
        for col in df_raw.columns:
            s = df_raw[col]
            col_counts = {tok if tok != "" else "<EMPTY>": int((s == tok).sum()) for tok in NA_TOKENS}
            nonzero = {k: v for k, v in col_counts.items() if v > 0}
            if nonzero:
                token_counts[col] = nonzero

        info = {
            "size_bytes": int(size_bytes),
            "rows": int(len(df_raw)),
            "columns": list(df_raw.columns),
            "literal_na_tokens": token_counts,
        }
        if "date" in df_raw.columns:
            dates = pd.to_datetime(df_raw["date"], format="%Y-%m-%d", errors="raise")
            info["date_min"] = dates.min().strftime("%Y-%m-%d")
            info["date_max"] = dates.max().strftime("%Y-%m-%d")
            info["unique_dates"] = int(dates.nunique())
        inventory[fname] = info
    return inventory


def compute_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Official RMSLE with predictions clipped at >= 0."""
    pred = np.clip(y_pred, 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(pred) - np.log1p(y_true)) ** 2)))


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("=== 1. FILE INVENTORY & EXPLICIT NA AUDIT ===")
    inventory = audit_raw_csvs()
    for fname, info in inventory.items():
        date_span = (
            f" | dates={info['date_min']}..{info['date_max']} ({info['unique_dates']} unique)"
            if "date_min" in info
            else ""
        )
        log(
            f"  {fname:23s} | {info['size_bytes']:10,d} B | {info['rows']:9,d} rows | "
            f"cols={info['columns']}{date_span} | NA_tokens={info['literal_na_tokens']}"
        )

    # Load typed tables cleanly
    train = pd.read_csv(
        RAW_DIR / "train.csv",
        dtype={"id": "int64", "store_nbr": "int16", "family": "string", "sales": "float64", "onpromotion": "int32"},
        parse_dates=["date"],
    )
    test = pd.read_csv(
        RAW_DIR / "test.csv",
        dtype={"id": "int64", "store_nbr": "int16", "family": "string", "onpromotion": "int32"},
        parse_dates=["date"],
    )
    sub = pd.read_csv(RAW_DIR / "sample_submission.csv", dtype={"id": "int64", "sales": "float64"})
    stores = pd.read_csv(
        RAW_DIR / "stores.csv",
        dtype={"store_nbr": "int16", "city": "string", "state": "string", "type": "string", "cluster": "int16"},
    )
    oil = pd.read_csv(RAW_DIR / "oil.csv", dtype={"dcoilwtico": "float64"}, parse_dates=["date"])
    holidays = pd.read_csv(
        RAW_DIR / "holidays_events.csv",
        dtype={"type": "string", "locale": "string", "locale_name": "string", "description": "string", "transferred": "bool"},
        parse_dates=["date"],
    )
    transactions = pd.read_csv(
        RAW_DIR / "transactions.csv",
        dtype={"store_nbr": "int16", "transactions": "int32"},
        parse_dates=["date"],
    )

    train["log_sales"] = np.log1p(train["sales"].to_numpy())

    # 2. Submission Contract
    log("\n=== 2. SUBMISSION CONTRACT ===")
    test_dates = sorted(test["date"].unique())
    n_test_dates = len(test_dates)
    n_test_stores = int(test["store_nbr"].nunique())
    n_test_families = int(test["family"].nunique())
    sub_contract = {
        "sample_submission_rows": int(len(sub)),
        "sample_submission_cols": list(sub.columns),
        "id_min": int(sub["id"].min()),
        "id_max": int(sub["id"].max()),
        "ids_equal_test_ids": bool(sub["id"].equals(test["id"])),
        "sample_sales_unique_values": [float(x) for x in sorted(sub["sales"].unique())],
        "test_date_min": test["date"].min().strftime("%Y-%m-%d"),
        "test_date_max": test["date"].max().strftime("%Y-%m-%d"),
        "n_test_dates": int(n_test_dates),
        "n_test_stores": n_test_stores,
        "n_test_families": n_test_families,
        "grid_product_matches_rows": bool(n_test_dates * n_test_stores * n_test_families == len(test)),
    }
    log(f"  {sub_contract}")

    # 3. Panel Completeness, Closures & Zero-Sales Series
    log("\n=== 3. PANEL COMPLETENESS, CLOSURES & ZERO-SALES SERIES ===")
    train_stores = set(train["store_nbr"].unique().tolist())
    test_stores = set(test["store_nbr"].unique().tolist())
    train_families = set(train["family"].unique().tolist())
    test_families = set(test["family"].unique().tolist())
    dup_train = int(train.duplicated(subset=["date", "store_nbr", "family"]).sum())
    dup_test = int(test.duplicated(subset=["date", "store_nbr", "family"]).sum())

    full_cal = pd.date_range(train["date"].min(), train["date"].max(), freq="D")
    obs_dates = pd.DatetimeIndex(sorted(train["date"].unique()))
    missing_dates = [d.strftime("%Y-%m-%d") for d in full_cal.difference(obs_dates)]
    rows_per_date = train.groupby("date").size()

    # Store opening dates & post-opening zero-sales dates
    store_daily = train.groupby(["store_nbr", "date"], as_index=False)["sales"].sum()
    store_lifecycle = []
    for s_nbr, grp in store_daily.groupby("store_nbr"):
        grp = grp.sort_values("date").reset_index(drop=True)
        pos = grp[grp["sales"] > 0]
        first_pos = pos["date"].min()
        last_pos = pos["date"].max()
        post_open = grp[(grp["date"] >= first_pos) & (grp["sales"] == 0)]
        zero_dates = post_open["date"].dt.strftime("%Y-%m-%d").tolist()
        # Group contiguous spans >= 2 days (within observed dates)
        spans = []
        if len(post_open) > 0:
            d_series = post_open["date"].reset_index(drop=True)
            grp_id = (d_series.diff().dt.days != 1).cumsum()
            for _, sp in d_series.groupby(grp_id):
                if len(sp) >= 2:
                    spans.append(f"{sp.min().strftime('%Y-%m-%d')}..{sp.max().strftime('%Y-%m-%d')} ({len(sp)}d)")
        if first_pos > train["date"].min() or len(spans) > 0 or len(zero_dates) > 5:
            store_lifecycle.append({
                "store_nbr": int(s_nbr),
                "first_pos_date": first_pos.strftime("%Y-%m-%d"),
                "last_pos_date": last_pos.strftime("%Y-%m-%d"),
                "post_open_zero_days": int(len(zero_dates)),
                "contiguous_zero_spans_ge2d": spans,
            })

    # Store-family zero-sales series across windows
    max_train_date = train["date"].max()
    windows = {
        "full_train": train["date"].min(),
        "year_2017": pd.Timestamp("2017-01-01"),
        "last_180d": max_train_date - pd.Timedelta(days=179),
        "last_90d": max_train_date - pd.Timedelta(days=89),
        "last_60d": max_train_date - pd.Timedelta(days=59),
        "last_30d": max_train_date - pd.Timedelta(days=29),
        "last_16d": max_train_date - pd.Timedelta(days=15),
    }
    test_promo_pairs = set(
        map(tuple, test.loc[test["onpromotion"] > 0, ["store_nbr", "family"]].drop_duplicates().to_numpy())
    )
    zero_series_counts = {}
    for w_name, start_dt in windows.items():
        sub_df = train[train["date"] >= start_dt]
        pair_max = sub_df.groupby(["store_nbr", "family"])["sales"].max()
        zero_pairs = set(pair_max[pair_max == 0].index.tolist())
        zero_with_test_promo = len(zero_pairs & test_promo_pairs)
        zero_series_counts[w_name] = {
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date": max_train_date.strftime("%Y-%m-%d"),
            "all_zero_pairs": int(len(zero_pairs)),
            "all_zero_with_test_promo_gt0": int(zero_with_test_promo),
        }

    # Per-family summary
    train_2017 = train[train["date"] >= "2017-01-01"]
    total_2017_ss = float(((train_2017["log_sales"] - train_2017["log_sales"].mean()) ** 2).sum())
    fam_rows = []
    for fam, grp in train.groupby("family"):
        grp17 = train_2017[train_2017["family"] == fam]
        nz = grp.loc[grp["sales"] > 0, "sales"]
        int_frac = float(np.isclose(nz, np.round(nz), atol=1e-6).mean()) if len(nz) > 0 else 1.0
        ss_17 = float(((grp17["log_sales"] - grp17["log_sales"].mean()) ** 2).sum())
        fam_rows.append({
            "family": str(fam),
            "zero_rate_all": round(float((grp["sales"] == 0).mean()), 4),
            "zero_rate_2017": round(float((grp17["sales"] == 0).mean()), 4),
            "nonzero_int_frac": round(int_frac, 4),
            "mean_log_2017": round(float(grp17["log_sales"].mean()), 4),
            "std_log_2017": round(float(grp17["log_sales"].std()), 4),
            "share_2017_within_ss": round(ss_17 / total_2017_ss, 4),
        })
    fam_rows.sort(key=lambda r: r["mean_log_2017"], reverse=True)

    panel_summary = {
        "n_train_dates": int(train["date"].nunique()),
        "n_train_stores": int(train["store_nbr"].nunique()),
        "n_train_families": int(train["family"].nunique()),
        "stores_match_test": bool(train_stores == test_stores),
        "families_match_test": bool(train_families == test_families),
        "duplicate_keys_train": dup_train,
        "duplicate_keys_test": dup_test,
        "missing_calendar_dates_in_train": missing_dates,
        "rows_per_observed_date_min": int(rows_per_date.min()),
        "rows_per_observed_date_max": int(rows_per_date.max()),
        "store_lifecycle_anomalies": store_lifecycle,
        "zero_series_counts": zero_series_counts,
        "family_summary": fam_rows,
    }
    log(
        f"  train dates={panel_summary['n_train_dates']}, missing calendar dates={missing_dates}, "
        f"rows/date=[{rows_per_date.min()}, {rows_per_date.max()}], dup_keys=(train={dup_train}, test={dup_test})"
    )
    log(f"  Late-opening / closure-span stores ({len(store_lifecycle)}):")
    for sl in store_lifecycle:
        log(f"    store {sl['store_nbr']:2d}: first_pos={sl['first_pos_date']}, last_pos={sl['last_pos_date']}, post_zero_days={sl['post_open_zero_days']}, spans={sl['contiguous_zero_spans_ge2d']}")
    log("  Store-family all-zero pairs (out of 1,782):")
    for w_name, info in zero_series_counts.items():
        log(f"    {w_name:10s} ({info['start_date']}..{info['end_date']}): {info['all_zero_pairs']:3d} zero pairs (test onpromotion>0: {info['all_zero_with_test_promo_gt0']})")

    # 4. Target Distribution & Anomalies
    log("\n=== 4. TARGET (sales) DISTRIBUTION & ANOMALIES ===")
    qs = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999]
    target_stats = {
        "all": {
            "min": float(train["sales"].min()),
            "negative_count": int((train["sales"] < 0).sum()),
            "zero_rate": round(float((train["sales"] == 0).mean()), 5),
            "sales_quantiles": {str(q): round(float(train["sales"].quantile(q)), 4) for q in qs},
            "sales_max": float(train["sales"].max()),
            "log_sales_mean": round(float(train["log_sales"].mean()), 5),
            "log_sales_std": round(float(train["log_sales"].std()), 5),
            "log_sales_quantiles": {str(q): round(float(train["log_sales"].quantile(q)), 4) for q in qs},
            "log_sales_max": round(float(train["log_sales"].max()), 5),
        },
        "year_2017": {
            "zero_rate": round(float((train_2017["sales"] == 0).mean()), 5),
            "sales_quantiles": {str(q): round(float(train_2017["sales"].quantile(q)), 4) for q in qs},
            "sales_max": float(train_2017["sales"].max()),
            "log_sales_mean": round(float(train_2017["log_sales"].mean()), 5),
            "log_sales_std": round(float(train_2017["log_sales"].std()), 5),
        },
    }
    top_spikes = train.nlargest(10, "sales")[["date", "store_nbr", "family", "sales", "onpromotion"]].copy()
    top_spikes["date"] = top_spikes["date"].dt.strftime("%Y-%m-%d")
    daily_log = train.groupby("date")["log_sales"].mean().sort_index()
    # Causal prior 28-day rolling median (shifted by 1 day so strictly causal)
    causal_med = daily_log.shift(1).rolling(28, min_periods=14).median()
    anom_df = pd.DataFrame({
        "mean_log_sales": daily_log,
        "prior_28d_med": causal_med,
        "residual": daily_log - causal_med,
    }).dropna()
    top_pos_days = anom_df.nlargest(15, "residual").reset_index()
    top_neg_days = anom_df.nsmallest(15, "residual").reset_index()
    top_pos_list = [
        {"date": r["date"].strftime("%Y-%m-%d"), "mean_log_sales": round(float(r["mean_log_sales"]), 4), "residual": round(float(r["residual"]), 4)}
        for _, r in top_pos_days.iterrows()
    ]
    top_neg_list = [
        {"date": r["date"].strftime("%Y-%m-%d"), "mean_log_sales": round(float(r["mean_log_sales"]), 4), "residual": round(float(r["residual"]), 4)}
        for _, r in top_neg_days.iterrows()
    ]
    log(f"  All sales: min={target_stats['all']['min']}, neg={target_stats['all']['negative_count']}, zero_rate={target_stats['all']['zero_rate']}, max={target_stats['all']['sales_max']}, log_mean={target_stats['all']['log_sales_mean']}")
    log(f"  2017 sales: zero_rate={target_stats['year_2017']['zero_rate']}, max={target_stats['year_2017']['sales_max']}, log_mean={target_stats['year_2017']['log_sales_mean']}")
    log(f"  Top negative daily anomalies (causal vs prior 28d med): {top_neg_list[:6]}")
    log(f"  Top positive daily anomalies (causal vs prior 28d med): {top_pos_list[:6]}")

    # 5. Exogenous & Auxiliary Tables
    log("\n=== 5. EXOGENOUS & AUXILIARY TABLES ===")
    # 5a. onpromotion
    train["year"] = train["date"].dt.year
    promo_by_year = (
        train.groupby("year")["onpromotion"]
        .agg(mean="mean", zero_rate=lambda s: (s == 0).mean(), max="max")
        .reset_index()
    )
    promo_first_nz = train.loc[train["onpromotion"] > 0, "date"].min()
    last16_train = train[train["date"] >= max_train_date - pd.Timedelta(days=15)]
    # Within-series correlation between log1p(onpromotion) and log1p(sales) in 2016-2017
    t1617 = train[train["date"] >= "2016-01-01"].copy()
    t1617["log_promo"] = np.log1p(t1617["onpromotion"].to_numpy())
    t1617["log_sales_dm"] = t1617["log_sales"] - t1617.groupby(["store_nbr", "family"])["log_sales"].transform("mean")
    t1617["log_promo_dm"] = t1617["log_promo"] - t1617.groupby(["store_nbr", "family"])["log_promo"].transform("mean")
    within_corr_promo = float(np.corrcoef(t1617["log_promo_dm"], t1617["log_sales_dm"])[0, 1])

    promo_fam_cmp = pd.DataFrame({
        "train_last16_mean": last16_train.groupby("family")["onpromotion"].mean(),
        "test_mean": test.groupby("family")["onpromotion"].mean(),
    }).reset_index()
    promo_fam_cmp["diff"] = promo_fam_cmp["test_mean"] - promo_fam_cmp["train_last16_mean"]
    promo_fam_cmp = promo_fam_cmp.sort_values("diff", ascending=False)

    promo_summary = {
        "train_min": int(train["onpromotion"].min()),
        "train_max": int(train["onpromotion"].max()),
        "train_zero_rate": round(float((train["onpromotion"] == 0).mean()), 5),
        "first_nonzero_date": promo_first_nz.strftime("%Y-%m-%d"),
        "by_year": [
            {"year": int(r["year"]), "mean": round(float(r["mean"]), 4), "zero_rate": round(float(r["zero_rate"]), 4), "max": int(r["max"])}
            for _, r in promo_by_year.iterrows()
        ],
        "last_16d_train_mean": round(float(last16_train["onpromotion"].mean()), 4),
        "last_16d_train_zero_rate": round(float((last16_train["onpromotion"] == 0).mean()), 4),
        "test_min": int(test["onpromotion"].min()),
        "test_max": int(test["onpromotion"].max()),
        "test_mean": round(float(test["onpromotion"].mean()), 4),
        "test_zero_rate": round(float((test["onpromotion"] == 0).mean()), 4),
        "within_series_log_corr_2016_2017": round(within_corr_promo, 4),
        "top_family_shifts_last16_vs_test": [
            {
                "family": str(r["family"]),
                "train_last16_mean": round(float(r["train_last16_mean"]), 3),
                "test_mean": round(float(r["test_mean"]), 3),
                "diff": round(float(r["diff"]), 3),
            }
            for _, r in promo_fam_cmp.head(8).iterrows()
        ],
    }
    log(f"  onpromotion: first_nonzero={promo_summary['first_nonzero_date']}, last16_mean={promo_summary['last_16d_train_mean']}, test_mean={promo_summary['test_mean']}, within_series_corr_2016_17={promo_summary['within_series_log_corr_2016_2017']}")

    # 5b. oil.csv
    full_span = pd.date_range(train["date"].min(), test["date"].max(), freq="D")
    oil_cal = pd.DataFrame({"date": full_span}).merge(oil, on="date", how="left")
    is_na_oil = oil_cal["dcoilwtico"].isna().to_numpy()
    # max consecutive missing days on full daily calendar
    max_consec = 0
    cur = 0
    for m in is_na_oil:
        cur = cur + 1 if m else 0
        if cur > max_consec:
            max_consec = cur
    oil_aug17 = oil_cal[(oil_cal["date"] >= "2017-08-01") & (oil_cal["date"] <= "2017-08-31")].copy()
    oil_ffill = oil_cal["dcoilwtico"].ffill()
    # causal ffill leaves only initial NaN on 2013-01-01 if not bfilled
    oil_summary = {
        "rows_in_csv": int(len(oil)),
        "date_min": oil["date"].min().strftime("%Y-%m-%d"),
        "date_max": oil["date"].max().strftime("%Y-%m-%d"),
        "missing_values_in_csv": int(oil["dcoilwtico"].isna().sum()),
        "absent_calendar_dates_in_train_plus_test": int(len(full_span) - len(oil[oil["date"].isin(full_span)])),
        "total_na_after_calendar_join": int(oil_cal["dcoilwtico"].isna().sum()),
        "max_consecutive_missing_calendar_days": int(max_consec),
        "val_2013_01_01": None if pd.isna(oil.loc[oil["date"] == "2013-01-01", "dcoilwtico"].iloc[0]) else float(oil.loc[oil["date"] == "2013-01-01", "dcoilwtico"].iloc[0]),
        "val_2013_01_02": float(oil.loc[oil["date"] == "2013-01-02", "dcoilwtico"].iloc[0]),
        "na_after_causal_ffill_only": int(oil_ffill.isna().sum()),
        "aug_2017_daily": [
            {"date": r["date"].strftime("%Y-%m-%d"), "dcoilwtico": None if pd.isna(r["dcoilwtico"]) else float(r["dcoilwtico"])}
            for _, r in oil_aug17.iterrows()
        ],
    }
    log(f"  oil.csv: {oil_summary['rows_in_csv']} rows, {oil_summary['missing_values_in_csv']} NaN in csv, max_consec_cal_gap={max_consec}d, 2013-01-01={oil_summary['val_2013_01_01']}, 2013-01-02={oil_summary['val_2013_01_02']}, na_after_ffill={oil_summary['na_after_causal_ffill_only']}")

    # 5c. holidays_events.csv
    hol_date_counts = holidays.groupby("date").size()
    dup_hol_dates = holidays[holidays["date"].isin(hol_date_counts[hol_date_counts > 1].index)].sort_values("date")
    local_names = set(holidays.loc[holidays["locale"] == "Local", "locale_name"].unique().tolist())
    regional_names = set(holidays.loc[holidays["locale"] == "Regional", "locale_name"].unique().tolist())
    unmatched_local = sorted(local_names - set(stores["city"].unique().tolist()))
    unmatched_regional = sorted(regional_names - set(stores["state"].unique().tolist()))

    aug_all_hol = holidays[
        ((holidays["date"] >= "2017-08-01") & (holidays["date"] <= "2017-09-05"))
        | (holidays["date"].dt.month == 8)
    ].sort_values("date")
    aug_hol_records = [
        {
            "date": r["date"].strftime("%Y-%m-%d"),
            "type": str(r["type"]),
            "locale": str(r["locale"]),
            "locale_name": str(r["locale_name"]),
            "description": str(r["description"]),
            "transferred": bool(r["transferred"]),
        }
        for _, r in aug_all_hol.iterrows()
    ]

    # Quantify average log1p(sales) residual by holiday type & transferred (2015-2017, matched to affected stores)
    # Causal 28-day same-DOW baseline (mean of prior 4 same-DOW days) per (store, family)
    t15_17 = train[train["date"] >= "2014-12-01"][["date", "store_nbr", "family", "log_sales"]].sort_values(["store_nbr", "family", "date"]).copy()
    t15_17["dow"] = t15_17["date"].dt.day_of_week
    # Use shifted 4-occurrence same-DOW mean
    grp_sd = t15_17.groupby(["store_nbr", "family", "dow"])["log_sales"]
    t15_17["causal_dow4"] = grp_sd.transform(lambda s: s.shift(1).rolling(4, min_periods=2).mean())
    t15_17 = t15_17[(t15_17["date"] >= "2015-01-01") & t15_17["causal_dow4"].notna()].copy()
    t15_17["resid"] = t15_17["log_sales"] - t15_17["causal_dow4"]
    store_day_resid = t15_17.groupby(["date", "store_nbr"], as_index=False)["resid"].mean()
    store_day_resid = store_day_resid.merge(stores[["store_nbr", "city", "state"]], on="store_nbr", how="left")

    hol_15_17 = holidays[(holidays["date"] >= "2015-01-01") & (holidays["date"] <= max_train_date)]
    hol_effects = []
    for (h_type, h_trans), hgrp in hol_15_17.groupby(["type", "transferred"]):
        matched_rows = []
        for _, hr in hgrp.iterrows():
            sub_r = store_day_resid[store_day_resid["date"] == hr["date"]]
            if hr["locale"] == "Local":
                sub_r = sub_r[sub_r["city"] == hr["locale_name"]]
            elif hr["locale"] == "Regional":
                sub_r = sub_r[sub_r["state"] == hr["locale_name"]]
            if len(sub_r) > 0:
                matched_rows.append(sub_r["resid"].to_numpy())
        if matched_rows:
            vals = np.concatenate(matched_rows)
            hol_effects.append({
                "type": str(h_type),
                "transferred": bool(h_trans),
                "n_event_rows": int(len(hgrp)),
                "n_store_days": int(len(vals)),
                "mean_log_resid": round(float(vals.mean()), 4),
            })

    holidays_summary = {
        "rows": int(len(holidays)),
        "unique_dates": int(holidays["date"].nunique()),
        "dates_with_gt1_event": int((hol_date_counts > 1).sum()),
        "type_x_transferred": pd.crosstab(holidays["type"], holidays["transferred"]).to_dict(),
        "locale_x_type": pd.crosstab(holidays["locale"], holidays["type"]).to_dict(),
        "unmatched_local_cities": unmatched_local,
        "unmatched_regional_states": unmatched_regional,
        "august_and_aug_sep2017_events": aug_hol_records,
        "holiday_log_residuals_2015_2017": hol_effects,
    }
    log(f"  holidays_events.csv: {len(holidays)} rows across {holidays['date'].nunique()} unique dates ({(hol_date_counts > 1).sum()} multi-event dates); unmatched_local={unmatched_local}, unmatched_regional={unmatched_regional}")
    log(f"  Holiday effects (2015-2017 vs causal 4w DOW mean): {hol_effects}")

    # 5d. transactions.csv
    tx_merge = store_daily.merge(transactions, on=["date", "store_nbr"], how="outer", indicator=True)
    sales_pos_no_tx = tx_merge[(tx_merge["_merge"] == "left_only") & (tx_merge["sales"] > 0)]
    tx_no_sales_row = tx_merge[tx_merge["_merge"] == "right_only"]
    tx_zero_sales_present = tx_merge[(tx_merge["_merge"] == "both") & (tx_merge["sales"] == 0)]
    tx_1617 = tx_merge[(tx_merge["date"] >= "2016-01-01") & (tx_merge["_merge"] == "both") & (tx_merge["sales"] > 0)].copy()
    store_mean_log = train[train["date"] >= "2016-01-01"].groupby(["date", "store_nbr"], as_index=False)["log_sales"].mean()
    tx_1617 = tx_1617.merge(store_mean_log, on=["date", "store_nbr"], how="inner")
    tx_corr = float(np.corrcoef(np.log1p(tx_1617["transactions"]), tx_1617["log_sales"])[0, 1])

    tx_summary = {
        "rows": int(len(transactions)),
        "date_min": transactions["date"].min().strftime("%Y-%m-%d"),
        "date_max": transactions["date"].max().strftime("%Y-%m-%d"),
        "overlaps_test": bool((transactions["date"] >= test["date"].min()).any()),
        "store_days_with_sales_gt0_missing_tx": int(len(sales_pos_no_tx)),
        "tx_rows_without_train_date": int(len(tx_no_sales_row)),
        "tx_rows_with_zero_store_sales": int(len(tx_zero_sales_present)),
        "corr_log_tx_vs_store_mean_log_sales_2016_2017": round(tx_corr, 4),
    }
    log(f"  transactions.csv: {tx_summary}")

    # 5e. stores.csv
    stores_summary = {
        "n_stores": int(len(stores)),
        "n_cities": int(stores["city"].nunique()),
        "n_states": int(stores["state"].nunique()),
        "type_counts": {str(k): int(v) for k, v in stores["type"].value_counts().sort_index().items()},
        "cluster_counts": {int(k): int(v) for k, v in stores["cluster"].value_counts().sort_index().items()},
        "join_matches_train_stores": bool(set(stores["store_nbr"]) == train_stores),
        "join_matches_test_stores": bool(set(stores["store_nbr"]) == test_stores),
        "stores_by_type": {str(t): sorted(grp["store_nbr"].astype(int).tolist()) for t, grp in stores.groupby("type")},
    }
    log(f"  stores.csv: 54 stores, {stores_summary['n_cities']} cities, {stores_summary['n_states']} states, types={stores_summary['type_counts']}")

    # 6. Temporal Dynamics, Shocks & Diagnostic Baseline
    log("\n=== 6. TEMPORAL DYNAMICS, SHOCKS & DIAGNOSTIC BASELINE ===")
    t1617_base = train[train["date"] >= "2016-01-01"].copy()
    t1617_base["dow"] = t1617_base["date"].dt.day_of_week  # 0=Mon..6=Sun
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_all = t1617_base.groupby("dow")["log_sales"].mean()
    dow_liq = t1617_base[t1617_base["family"] == "LIQUOR,WINE,BEER"].groupby("dow")["log_sales"].mean()
    dow_groc = t1617_base[t1617_base["family"] == "GROCERY I"].groupby("dow")["log_sales"].mean()
    dow_profile = [
        {
            "dow": dow_names[d],
            "all_mean_log": round(float(dow_all.loc[d]), 4),
            "liquor_mean_log": round(float(dow_liq.loc[d]), 4),
            "grocery1_mean_log": round(float(dow_groc.loc[d]), 4),
        }
        for d in range(7)
    ]

    # Payday profile (day of month 1..31 and month_end)
    t1617_base["dom"] = t1617_base["date"].dt.day
    t1617_base["is_month_end"] = t1617_base["date"].dt.is_month_end
    dom_profile = {int(k): round(float(v), 4) for k, v in t1617_base.groupby("dom")["log_sales"].mean().items()}
    month_end_mean = round(float(t1617_base.loc[t1617_base["is_month_end"], "log_sales"].mean()), 4)
    non_month_end_mean = round(float(t1617_base.loc[~t1617_base["is_month_end"], "log_sales"].mean()), 4)

    # Earthquake impact (2016-04-16)
    eq_pre = train[(train["date"] >= "2016-03-15") & (train["date"] <= "2016-04-14")]
    eq_win = train[(train["date"] >= "2016-04-10") & (train["date"] <= "2016-05-15")]
    eq_daily = (
        eq_win.groupby("date")
        .agg(total_sales=("sales", "sum"), mean_log_sales=("log_sales", "mean"))
        .reset_index()
    )
    pre_mean_log = float(eq_pre["log_sales"].mean())
    eq_post_2w = train[(train["date"] >= "2016-04-16") & (train["date"] <= "2016-04-30")]
    fam_lift = (eq_post_2w.groupby("family")["log_sales"].mean() - eq_pre.groupby("family")["log_sales"].mean()).sort_values(ascending=False)
    store_lift = (eq_post_2w.groupby("store_nbr")["log_sales"].mean() - eq_pre.groupby("store_nbr")["log_sales"].mean()).sort_values(ascending=False)

    earthquake_summary = {
        "pre_baseline_2016_03_15_to_04_14_mean_log": round(pre_mean_log, 4),
        "daily_series": [
            {
                "date": r["date"].strftime("%Y-%m-%d"),
                "total_sales": round(float(r["total_sales"]), 2),
                "mean_log_sales": round(float(r["mean_log_sales"]), 4),
                "diff_vs_pre": round(float(r["mean_log_sales"] - pre_mean_log), 4),
            }
            for _, r in eq_daily.iterrows()
        ],
        "top5_boosted_families_apr16_30": {str(k): round(float(v), 4) for k, v in fam_lift.head(5).items()},
        "top5_boosted_stores_apr16_30": {int(k): round(float(v), 4) for k, v in store_lift.head(5).items()},
        "top5_dropped_stores_apr16_30": {int(k): round(float(v), 4) for k, v in store_lift.tail(5).items()},
    }

    # Annual/monthly trend & August SCHOOL AND OFFICE SUPPLIES
    train["ym"] = train["date"].dt.to_period("M").astype(str)
    monthly_trend = {str(k): round(float(v), 4) for k, v in train.groupby("ym")["log_sales"].mean().items()}
    school = train[train["family"] == "SCHOOL AND OFFICE SUPPLIES"].copy()
    school["month"] = school["date"].dt.month
    school_aug = []
    for yr in [2014, 2015, 2016, 2017]:
        jj = school[(school["year"] == yr) & (school["month"].isin([6, 7]))]["log_sales"].mean()
        aug = school[(school["year"] == yr) & (school["month"] == 8)]["log_sales"].mean()
        school_aug.append({
            "year": yr,
            "jun_jul_mean_log": round(float(jj), 4),
            "aug_mean_log": round(float(aug), 4),
            "aug_lift": round(float(aug - jj), 4),
        })

    # Diagnostic naive benchmark on last 16 days of train (2017-07-31..2017-08-15)
    val_start = pd.Timestamp("2017-07-31")
    hist = train[train["date"] < val_start].copy()
    val = train[train["date"] >= val_start].copy()
    # (i) Exact lag-16 persistence
    origin_dt = val_start - pd.Timedelta(days=1)  # 2017-07-30
    lag16_map = (
        hist[hist["date"] == origin_dt]
        .set_index(["store_nbr", "family"])["sales"]
        .rename("pred_lag16")
    )
    # Wait: exact lag-16 persistence per date d uses d - 16 days (strictly <= 2017-07-30 for all d in 07-31..08-15)
    hist_lag16 = hist[["date", "store_nbr", "family", "sales"]].copy()
    hist_lag16["date"] = hist_lag16["date"] + pd.Timedelta(days=16)
    hist_lag16 = hist_lag16.rename(columns={"sales": "pred_lag16"})
    val_cmp = val.merge(hist_lag16, on=["date", "store_nbr", "family"], how="left")
    # Also fallback check (there shouldn't be missing since 2017-07-15..2017-07-30 all exist)
    # (ii) Causal 4-week same-DOW mean in log1p space (using ONLY dates in 2017-07-03..2017-07-30, i.e., 28 days strictly <= origin)
    hist_4w = hist[hist["date"] >= (val_start - pd.Timedelta(days=28))].copy()
    hist_4w["dow"] = hist_4w["date"].dt.day_of_week
    dow4_mean = (
        hist_4w.groupby(["store_nbr", "family", "dow"], as_index=False)["log_sales"]
        .mean()
        .rename(columns={"log_sales": "pred_log_dow4"})
    )
    val_cmp["dow"] = val_cmp["date"].dt.day_of_week
    val_cmp = val_cmp.merge(dow4_mean, on=["store_nbr", "family", "dow"], how="left")
    val_cmp["pred_dow4"] = np.expm1(val_cmp["pred_log_dow4"])

    rmsle_lag16 = compute_rmsle(val_cmp["sales"].to_numpy(), val_cmp["pred_lag16"].to_numpy())
    rmsle_dow4 = compute_rmsle(val_cmp["sales"].to_numpy(), val_cmp["pred_dow4"].to_numpy())
    val_cmp["sq_err_dow4"] = (val_cmp["log_sales"] - val_cmp["pred_log_dow4"]) ** 2
    fam_sq_share = (val_cmp.groupby("family")["sq_err_dow4"].sum() / val_cmp["sq_err_dow4"].sum()).sort_values(ascending=False)
    fam_rmsle = np.sqrt(val_cmp.groupby("family")["sq_err_dow4"].mean()).sort_values(ascending=False)

    diag_baseline = {
        "val_window": f"{val_start.strftime('%Y-%m-%d')}..{max_train_date.strftime('%Y-%m-%d')}",
        "n_rows": int(len(val_cmp)),
        "rmsle_lag16_persistence": round(rmsle_lag16, 5),
        "rmsle_causal_4w_same_dow_log_mean": round(rmsle_dow4, 5),
        "top10_families_sq_err_share_dow4": [
            {"family": str(f), "sq_err_share": round(float(fam_sq_share.loc[f]), 4), "rmsle": round(float(fam_rmsle.loc[f]), 4)}
            for f in fam_sq_share.head(10).index
        ],
    }
    log(f"  DOW profile (2016-17): {dow_profile}")
    log(f"  Payday DOM (2016-17): dom1={dom_profile[1]}, dom15={dom_profile[15]}, dom16={dom_profile[16]}, month_end={month_end_mean} vs non_month_end={non_month_end_mean}")
    log(f"  SCHOOL AND OFFICE SUPPLIES Aug vs Jun-Jul: {school_aug}")
    log(f"  Diagnostic naive benchmark (2017-07-31..08-15): lag16 RMSLE={rmsle_lag16:.5f}, causal 4w same-DOW RMSLE={rmsle_dow4:.5f}")

    # Save JSON and full TXT
    summary = {
        "inventory": inventory,
        "submission_contract": sub_contract,
        "panel": panel_summary,
        "target": target_stats,
        "top10_sales_spikes": top_spikes.to_dict(orient="records"),
        "top15_pos_anomaly_days": top_pos_list,
        "top15_neg_anomaly_days": top_neg_list,
        "onpromotion": promo_summary,
        "oil": oil_summary,
        "holidays_events": holidays_summary,
        "transactions": tx_summary,
        "stores": stores_summary,
        "dow_profile_2016_2017": dow_profile,
        "payday_dom_profile_2016_2017": {
            "by_dom": dom_profile,
            "month_end_mean_log": month_end_mean,
            "non_month_end_mean_log": non_month_end_mean,
        },
        "earthquake_2016_04_16": earthquake_summary,
        "monthly_mean_log_sales": monthly_trend,
        "school_office_august_effect": school_aug,
        "diagnostic_naive_benchmark": diag_baseline,
    }

    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Append detailed structured appendices to eda_summary.txt
    log("\n=== APPENDIX A: ALL 33 FAMILIES SUMMARY ===")
    for r in fam_rows:
        log(f"  {r['family']:28s} | zero_all={r['zero_rate_all']:.4f} | zero_17={r['zero_rate_2017']:.4f} | int_frac={r['nonzero_int_frac']:.4f} | mean17={r['mean_log_2017']:.4f} | ss17_share={r['share_2017_within_ss']:.4f}")

    log("\n=== APPENDIX B: AUGUST & AUG-SEP 2017 HOLIDAYS/EVENTS ===")
    for r in aug_hol_records:
        log(f"  {r['date']} | {r['type']:10s} | {r['locale']:8s} | {r['locale_name']:18s} | trans={str(r['transferred']):5s} | {r['description']}")

    log("\n=== APPENDIX C: OIL AUG 2017 ===")
    for r in oil_summary["aug_2017_daily"]:
        log(f"  {r['date']} | {r['dcoilwtico']}")

    log("\n=== APPENDIX D: TOP 10 DIAGNOSTIC NAIVE ERROR FAMILIES (2017-07-31..08-15) ===")
    for r in diag_baseline["top10_families_sq_err_share_dow4"]:
        log(f"  {r['family']:28s} | sq_err_share={r['sq_err_share']:.4f} | rmsle={r['rmsle']:.4f}")

    with open(REPORTS_DIR / "eda_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSaved {REPORTS_DIR / 'eda_summary.json'} and {REPORTS_DIR / 'eda_summary.txt'}")


if __name__ == "__main__":
    main()
