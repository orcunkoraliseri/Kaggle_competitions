"""Frozen 10-origin 16-day rolling temporal CV specification & masks."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from store_sales.io import HORIZON, N_TEST_ROWS, REPORTS_DIR

FROZEN_FOLDS = [
    # Tier 1: Tuning (seed bank [42])
    {"fold_id": "tune_01", "tier": "tune", "origin_date": "2017-02-15", "val_start": "2017-02-16", "val_end": "2017-03-03", "seeds": "42"},
    {"fold_id": "tune_02", "tier": "tune", "origin_date": "2017-05-15", "val_start": "2017-05-16", "val_end": "2017-05-31", "seeds": "42"},
    {"fold_id": "tune_03", "tier": "tune", "origin_date": "2017-07-14", "val_start": "2017-07-15", "val_end": "2017-07-30", "seeds": "42"},
    # Tier 2: Paired Confirmation (seed bank [101, 202, 303])
    {"fold_id": "conf_01", "tier": "conf", "origin_date": "2016-08-15", "val_start": "2016-08-16", "val_end": "2016-08-31", "seeds": "101,202,303"},
    {"fold_id": "conf_02", "tier": "conf", "origin_date": "2017-03-15", "val_start": "2017-03-16", "val_end": "2017-03-31", "seeds": "101,202,303"},
    {"fold_id": "conf_03", "tier": "conf", "origin_date": "2017-06-04", "val_start": "2017-06-05", "val_end": "2017-06-20", "seeds": "101,202,303"},
    {"fold_id": "conf_04", "tier": "conf", "origin_date": "2017-07-30", "val_start": "2017-07-31", "val_end": "2017-08-15", "seeds": "101,202,303"},
    # Tier 3: Untouched Final Audit (seed bank [701, 702, 703] -- LOCKED until Phase 5)
    {"fold_id": "audit_01", "tier": "audit", "origin_date": "2016-07-30", "val_start": "2016-07-31", "val_end": "2016-08-15", "seeds": "701,702,703"},
    {"fold_id": "audit_02", "tier": "audit", "origin_date": "2017-01-15", "val_start": "2017-01-16", "val_end": "2017-01-31", "seeds": "701,702,703"},
    {"fold_id": "audit_03", "tier": "audit", "origin_date": "2017-06-20", "val_start": "2017-06-21", "val_end": "2017-07-06", "seeds": "701,702,703"},
]


def build_eval_masks(
    val_df: pd.DataFrame,
    fold_id: str,
    unopened_stores_at_t0: set[int] | None = None,
) -> dict[str, np.ndarray]:
    """Return raw_mask, clean_mask (excludes Aug 2016 Store 18/25 closures), and active_clean_mask."""
    n = len(val_df)
    raw_mask = np.ones(n, dtype=bool)
    clean_mask = np.ones(n, dtype=bool)

    dates = pd.to_datetime(val_df["date"])
    stores = val_df["store_nbr"].to_numpy()

    if fold_id == "conf_01":
        # Store 18 closed 2016-08-15..2016-12-02; Store 25 closed 2016-08-22..2016-10-26
        bad_18 = stores == 18
        bad_25 = (stores == 25) & (dates >= pd.Timestamp("2016-08-22"))
        clean_mask = ~(bad_18 | bad_25)
    elif fold_id == "audit_01":
        # Store 18 closed starting 2016-08-15
        bad_18 = (stores == 18) & (dates == pd.Timestamp("2016-08-15"))
        clean_mask = ~bad_18

    if unopened_stores_at_t0:
        unopened = val_df["store_nbr"].isin(unopened_stores_at_t0).to_numpy()
        active_clean_mask = clean_mask & (~unopened)
    else:
        active_clean_mask = clean_mask.copy()

    return {
        "raw_mask": raw_mask,
        "clean_mask": clean_mask,
        "active_clean_mask": active_clean_mask,
    }


def generate_folds_df(train_df: pd.DataFrame, out_path: Path = REPORTS_DIR / "folds.csv") -> pd.DataFrame:
    """Validate and materialize frozen 10-origin CV folds to reports/folds.csv."""
    folds = pd.DataFrame(FROZEN_FOLDS)
    folds["origin_dt"] = pd.to_datetime(folds["origin_date"], format="%Y-%m-%d")
    folds["start_dt"] = pd.to_datetime(folds["val_start"], format="%Y-%m-%d")
    folds["end_dt"] = pd.to_datetime(folds["val_end"], format="%Y-%m-%d")

    seen_dates: set[pd.Timestamp] = set()
    rows_out = []
    for _, row in folds.iterrows():
        assert (row["start_dt"] - row["origin_dt"]).days == 1, f"{row['fold_id']}: val_start != origin + 1d"
        assert (row["end_dt"] - row["start_dt"]).days == HORIZON - 1, f"{row['fold_id']}: window != 16d"
        win_dates = set(pd.date_range(row["start_dt"], row["end_dt"], freq="D"))
        overlap = seen_dates & win_dates
        assert len(overlap) == 0, f"{row['fold_id']}: overlapping dates {sorted(overlap)}"
        seen_dates |= win_dates

        sub = train_df[(train_df["date"] >= row["start_dt"]) & (train_df["date"] <= row["end_dt"])]
        assert len(sub) == N_TEST_ROWS, f"{row['fold_id']}: expected {N_TEST_ROWS} rows, got {len(sub)}"

        hist = train_df[train_df["date"] <= row["origin_dt"]]
        store_sales_t0 = hist.groupby("store_nbr")["sales"].sum()
        unopened = set(store_sales_t0[store_sales_t0 == 0].index.astype(int).tolist())
        masks = build_eval_masks(sub, row["fold_id"], unopened_stores_at_t0=unopened)
        n_clean = int(masks["clean_mask"].sum())
        n_active_clean = int(masks["active_clean_mask"].sum())

        if row["fold_id"] == "conf_01":
            assert n_clean == 27654, f"Expected 27654 clean rows in conf_01, got {n_clean}"
        elif row["fold_id"] == "audit_01":
            assert n_clean == 28479, f"Expected 28479 clean rows in audit_01, got {n_clean}"
        else:
            assert n_clean == N_TEST_ROWS, f"Expected {N_TEST_ROWS} clean rows in {row['fold_id']}, got {n_clean}"

        rows_out.append({
            "fold_id": row["fold_id"],
            "tier": row["tier"],
            "origin_date": row["origin_date"],
            "val_start": row["val_start"],
            "val_end": row["val_end"],
            "horizon_days": HORIZON,
            "n_raw_rows": int(len(sub)),
            "n_clean_rows": n_clean,
            "n_active_clean_rows": n_active_clean,
            "unopened_stores_at_t0": ",".join(map(str, sorted(unopened))),
            "seeds": row["seeds"],
        })

    out_df = pd.DataFrame(rows_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df


def load_folds(tiers: Iterable[str] | None = None, path: Path = REPORTS_DIR / "folds.csv") -> pd.DataFrame:
    """Load frozen folds optionally filtered by tier ('tune', 'conf', 'audit')."""
    df = pd.read_csv(path, dtype={"fold_id": "string", "tier": "string", "seeds": "string", "unopened_stores_at_t0": "string"}, keep_default_na=False)
    if tiers is not None:
        df = df[df["tier"].isin(list(tiers))].reset_index(drop=True)
    return df
