"""Strict raw data I/O, RMSLE scoring, and submission verification."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"
PREDS_DIR = REPORTS_DIR / "preds"
SUBMISSIONS_DIR = ROOT / "submissions"

N_STORES = 54
N_FAMILIES = 33
HORIZON = 16
N_SERIES = N_STORES * N_FAMILIES  # 1,782
N_TEST_ROWS = HORIZON * N_SERIES  # 28,512


def compute_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Official RMSLE with predictions clipped at >= 0."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))


def compute_rmse_log(z_true: np.ndarray, z_pred: np.ndarray) -> float:
    """RMSLE computed directly in log1p(sales) space with z_pred clipped >= 0."""
    zt = np.asarray(z_true, dtype=np.float64)
    zp = np.clip(np.asarray(z_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((zp - zt) ** 2)))


def load_raw_data(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load all 7 official CSVs with strict typing and NA/key assertions."""
    train = pd.read_csv(
        raw_dir / "train.csv",
        dtype={"id": "int64", "store_nbr": "int16", "family": "string", "sales": "float64", "onpromotion": "int32"},
        keep_default_na=False,
    )
    train["date"] = pd.to_datetime(train["date"], format="%Y-%m-%d", errors="raise")

    test = pd.read_csv(
        raw_dir / "test.csv",
        dtype={"id": "int64", "store_nbr": "int16", "family": "string", "onpromotion": "int32"},
        keep_default_na=False,
    )
    test["date"] = pd.to_datetime(test["date"], format="%Y-%m-%d", errors="raise")

    sample_sub = pd.read_csv(
        raw_dir / "sample_submission.csv",
        dtype={"id": "int64", "sales": "float64"},
        keep_default_na=False,
    )

    stores = pd.read_csv(
        raw_dir / "stores.csv",
        dtype={"store_nbr": "int16", "city": "string", "state": "string", "type": "string", "cluster": "int16"},
        keep_default_na=False,
    )

    oil = pd.read_csv(
        raw_dir / "oil.csv",
        dtype={"dcoilwtico": "float64"},
        na_values=[""],
        keep_default_na=False,
    )
    oil["date"] = pd.to_datetime(oil["date"], format="%Y-%m-%d", errors="raise")

    holidays = pd.read_csv(
        raw_dir / "holidays_events.csv",
        dtype={"type": "string", "locale": "string", "locale_name": "string", "description": "string", "transferred": "bool"},
        keep_default_na=False,
    )
    holidays["date"] = pd.to_datetime(holidays["date"], format="%Y-%m-%d", errors="raise")

    transactions = pd.read_csv(
        raw_dir / "transactions.csv",
        dtype={"store_nbr": "int16", "transactions": "int32"},
        keep_default_na=False,
    )
    transactions["date"] = pd.to_datetime(transactions["date"], format="%Y-%m-%d", errors="raise")

    # Integrity checks
    assert len(sample_sub) == N_TEST_ROWS, f"Expected {N_TEST_ROWS} sample_submission rows, got {len(sample_sub)}"
    assert sample_sub["id"].equals(test["id"]), "sample_submission.id does not match test.id"
    assert (train["sales"] >= 0).all(), "Negative sales detected in train.csv"
    assert not train["family"].str.len().eq(0).any(), "Empty family in train.csv"
    assert not test["family"].str.len().eq(0).any(), "Empty family in test.csv"

    return {
        "train": train,
        "test": test,
        "sample_submission": sample_sub,
        "stores": stores,
        "oil": oil,
        "holidays": holidays,
        "transactions": transactions,
    }


def verify_submission(
    sub_df_or_path: Union[pd.DataFrame, str, Path],
    sample_sub_path: Path = RAW_DIR / "sample_submission.csv",
    ref_train_df: pd.DataFrame | None = None,
) -> dict:
    """Validate submission contract and print distribution sanity checks."""
    if isinstance(sub_df_or_path, (str, Path)):
        sub_df = pd.read_csv(sub_df_or_path, keep_default_na=False)
        label = str(sub_df_or_path)
    else:
        sub_df = sub_df_or_path.copy()
        label = "<DataFrame>"

    sample_sub = pd.read_csv(sample_sub_path, dtype={"id": "int64", "sales": "float64"}, keep_default_na=False)

    assert list(sub_df.columns) == ["id", "sales"], f"Bad columns: {list(sub_df.columns)}"
    assert len(sub_df) == N_TEST_ROWS, f"Expected {N_TEST_ROWS} rows, got {len(sub_df)}"
    sub_df["id"] = sub_df["id"].astype("int64")
    sub_df["sales"] = sub_df["sales"].astype("float64")
    assert sub_df["id"].equals(sample_sub["id"]), "Submission id column does not match sample_submission.id"
    assert np.isfinite(sub_df["sales"].to_numpy()).all(), "Non-finite values in submission sales"
    assert (sub_df["sales"] >= 0.0).all(), f"Negative sales in submission: min={sub_df['sales'].min()}"

    s = sub_df["sales"]
    z = np.log1p(s.to_numpy())
    stats = {
        "source": label,
        "rows": int(len(sub_df)),
        "mean": round(float(s.mean()), 4),
        "std": round(float(s.std()), 4),
        "zero_rate": round(float((s == 0).mean()), 5),
        "log_mean": round(float(z.mean()), 5),
        "log_std": round(float(z.std()), 5),
        "min": round(float(s.min()), 4),
        "q50": round(float(s.quantile(0.50)), 4),
        "q90": round(float(s.quantile(0.90)), 4),
        "q99": round(float(s.quantile(0.99)), 4),
        "max": round(float(s.max()), 4),
    }
    if ref_train_df is not None:
        recent = ref_train_df[ref_train_df["date"] >= (ref_train_df["date"].max() - pd.Timedelta(days=15))]
        rz = np.log1p(recent["sales"].to_numpy())
        stats["recent_16d_train_log_mean"] = round(float(rz.mean()), 5)
        stats["recent_16d_train_zero_rate"] = round(float((recent["sales"] == 0).mean()), 5)
        stats["recent_16d_train_mean"] = round(float(recent["sales"].mean()), 4)

    print(f"[verify_submission] PASS: {stats}")
    return stats


def write_submission_from_log_preds(
    test_ids: np.ndarray,
    test_pred_log: np.ndarray,
    out_path: Union[str, Path],
    sample_sub_path: Path = RAW_DIR / "sample_submission.csv",
    ref_train_df: pd.DataFrame | None = None,
) -> dict:
    """Align log1p predictions to sample_submission.id, write CSV, and verify."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample_sub = pd.read_csv(sample_sub_path, dtype={"id": "int64"}, usecols=["id"], keep_default_na=False)
    pred_df = pd.DataFrame({
        "id": np.asarray(test_ids, dtype=np.int64),
        "sales": np.expm1(np.clip(np.asarray(test_pred_log, dtype=np.float64), 0.0, None)),
    })
    assert len(pred_df) == len(sample_sub), f"Expected {len(sample_sub)} test predictions, got {len(pred_df)}"
    aligned = sample_sub.merge(pred_df, on="id", how="left", validate="one_to_one")
    assert aligned["sales"].notna().all(), "Missing test_ids when aligning predictions to sample_submission"
    aligned.to_csv(out_path, index=False)
    return verify_submission(out_path, sample_sub_path=sample_sub_path, ref_train_df=ref_train_df)
