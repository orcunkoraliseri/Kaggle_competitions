"""Safe data I/O, integrity assertions, prediction storage, and submission verification."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from house_prices import EXPERIMENT_LOG_PATH, PREDS_DIR, RAW_DIR

EXPERIMENT_LOG_COLUMNS = [
    "timestamp",
    "phase",
    "run_name",
    "model_family",
    "feature_set",
    "seed_group",
    "cv_clean_mean",
    "cv_clean_std",
    "cv_clean_repeats",
    "cv_full_mean",
    "err1299_mean",
    "err524_mean",
    "pred2550_usd",
    "delta_vs_ref",
    "wins_vs_ref",
    "decision",
    "notes",
]


def load_raw_data(
    raw_dir: Path = RAW_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw competition CSVs preserving literal 'None' strings."""
    train = pd.read_csv(
        raw_dir / "train.csv",
        keep_default_na=False,
        na_values=["NA", ""],
    )
    test = pd.read_csv(
        raw_dir / "test.csv",
        keep_default_na=False,
        na_values=["NA", ""],
    )
    sample_sub = pd.read_csv(
        raw_dir / "sample_submission.csv",
        keep_default_na=False,
        na_values=["NA", ""],
    )

    assert train.shape == (1460, 81), f"Unexpected train shape: {train.shape}"
    assert test.shape == (1459, 80), f"Unexpected test shape: {test.shape}"
    assert sample_sub.shape == (1459, 2), f"Unexpected sample_sub shape: {sample_sub.shape}"

    tr_none = int((train["MasVnrType"] == "None").sum())
    te_none = int((test["MasVnrType"] == "None").sum())
    assert tr_none == 864, f"Expected 864 literal 'None' in train MasVnrType, got {tr_none}"
    assert te_none == 878, f"Expected 878 literal 'None' in test MasVnrType, got {te_none}"

    assert test["Id"].equals(sample_sub["Id"]), "Test Id does not match sample_submission Id"
    assert int(test["Id"].min()) == 1461 and int(test["Id"].max()) == 2919
    assert 150 in set(test["MSSubClass"].tolist()), "Expected MSSubClass 150 in raw test"
    assert 150 not in set(train["MSSubClass"].tolist()), "Unexpected MSSubClass 150 in raw train"
    assert (train["SalePrice"] > 0).all(), "Non-positive SalePrice in train"

    return train, test, sample_sub


def assert_clean_integrity(train_clean: pd.DataFrame, test_clean: pd.DataFrame) -> None:
    """Verify deterministic cleaning invariants across train and test."""
    tr_na = int(train_clean.isna().sum().sum())
    te_na = int(test_clean.isna().sum().sum())
    assert tr_na == 0, f"Found {tr_na} NaNs in train after cleaning: {train_clean.isna().sum()[lambda s: s > 0].to_dict()}"
    assert te_na == 0, f"Found {te_na} NaNs in test after cleaning: {test_clean.isna().sum()[lambda s: s > 0].to_dict()}"

    for name, df in [("train", train_clean), ("test", test_clean)]:
        assert "Utilities" not in df.columns, f"Utilities still present in {name}"
        if "MSSubClass" in df.columns:
            vals = set(df["MSSubClass"].astype(str).unique())
            assert "150" not in vals, f"Unmapped MSSubClass 150 found in {name}"
        if "GarageYrBlt" in df.columns:
            assert (df["GarageYrBlt"] != 2207).all(), f"GarageYrBlt=2207 not fixed in {name}"
            assert (df["GarageYrBlt"] > 0).all(), f"Zero/negative GarageYrBlt found in {name}"
        if "Exterior2nd" in df.columns:
            bad_ext = set(df["Exterior2nd"].astype(str).unique()) & {"Brk Cmn", "CmentBd", "Wd Shng"}
            assert not bad_ext, f"Uncanonicalized Exterior2nd values in {name}: {bad_ext}"


def write_and_verify_submission(
    test_ids: np.ndarray | pd.Series,
    log1p_preds: np.ndarray,
    out_path: Path,
    train_log1p_y: np.ndarray | None = None,
    sample_sub_path: Path = RAW_DIR / "sample_submission.csv",
) -> dict[str, Any]:
    """Write a Kaggle submission from log1p predictions, run hard checks and log-space diagnostics."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sample_sub = pd.read_csv(sample_sub_path)
    ids_arr = np.asarray(test_ids, dtype=int)
    z_arr = np.asarray(log1p_preds, dtype=float)

    assert ids_arr.shape == (1459,), f"Bad test_ids shape: {ids_arr.shape}"
    assert z_arr.shape == (1459,), f"Bad log1p_preds shape: {z_arr.shape}"
    assert np.isfinite(z_arr).all(), "Non-finite values in log1p predictions"

    prices = np.expm1(z_arr)
    assert np.isfinite(prices).all(), "Non-finite values in SalePrice predictions"
    assert (prices > 0).all(), f"Non-positive SalePrice predictions found: min={prices.min()}"

    sub = pd.DataFrame({"Id": ids_arr, "SalePrice": prices})
    assert list(sub.columns) == ["Id", "SalePrice"]
    assert sub.shape == (1459, 2)
    assert np.array_equal(sub["Id"].to_numpy(), sample_sub["Id"].to_numpy()), "Id alignment mismatch"

    sub.to_csv(out_path, index=False)

    # Re-read from disk to guarantee file integrity
    check = pd.read_csv(out_path)
    assert check.shape == (1459, 2), f"Disk check shape mismatch: {check.shape}"
    assert list(check.columns) == ["Id", "SalePrice"], f"Disk check columns mismatch: {list(check.columns)}"
    assert np.array_equal(check["Id"].to_numpy(), sample_sub["Id"].to_numpy()), "Disk check Id mismatch"
    assert not check["SalePrice"].isna().any(), "Disk check found NaNs"
    assert np.isfinite(check["SalePrice"].to_numpy()).all(), "Disk check found Infs"
    assert (check["SalePrice"].to_numpy() > 0).all(), "Disk check found non-positive prices"

    top5_idx = np.argsort(prices)[::-1][:5]
    top5 = [(int(ids_arr[i]), float(prices[i])) for i in top5_idx]
    i2550 = int(np.where(ids_arr == 2550)[0][0])

    diag: dict[str, Any] = {
        "path": str(out_path),
        "log1p_mean": float(np.mean(z_arr)),
        "log1p_std": float(np.std(z_arr)),
        "log1p_p01": float(np.percentile(z_arr, 1)),
        "log1p_median": float(np.median(z_arr)),
        "log1p_p99": float(np.percentile(z_arr, 99)),
        "price_min": float(np.min(prices)),
        "price_median": float(np.median(prices)),
        "price_max": float(np.max(prices)),
        "pred2550_usd": float(prices[i2550]),
        "top5": top5,
    }
    if train_log1p_y is not None:
        diag["train_log1p_mean"] = float(np.mean(train_log1p_y))
        diag["train_log1p_std"] = float(np.std(train_log1p_y))

    return diag


def append_experiment_log(
    row: dict[str, Any],
    log_path: Path = EXPERIMENT_LOG_PATH,
) -> None:
    """Append a single experiment record to reports/experiment_log.csv."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists()

    record = {col: "" for col in EXPERIMENT_LOG_COLUMNS}
    record["timestamp"] = datetime.now().isoformat(timespec="seconds")
    for k, v in row.items():
        if k in record and v is not None:
            record[k] = v

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_LOG_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)


def save_preds(
    name: str,
    oof_repeats: np.ndarray,
    test_repeats: np.ndarray,
    seeds: tuple[int, ...] | list[int],
    metadata: dict[str, Any] | None = None,
    preds_dir: Path = PREDS_DIR,
) -> Path:
    """Save per-repeat and mean OOF/test log1p predictions to reports/preds/<name>.npz."""
    preds_dir = Path(preds_dir)
    preds_dir.mkdir(parents=True, exist_ok=True)
    out_path = preds_dir / f"{name}.npz"

    oof_arr = np.asarray(oof_repeats, dtype=np.float64)
    test_arr = np.asarray(test_repeats, dtype=np.float64)
    assert oof_arr.ndim == 2 and oof_arr.shape[1] == 1460
    assert test_arr.ndim == 2 and test_arr.shape[1] == 1459
    assert oof_arr.shape[0] == test_arr.shape[0] == len(seeds)

    meta_json = json.dumps(metadata or {}, sort_keys=True)
    np.savez_compressed(
        out_path,
        oof_repeats=oof_arr,
        test_repeats=test_arr,
        oof_mean=oof_arr.mean(axis=0),
        test_mean=test_arr.mean(axis=0),
        seeds=np.asarray(seeds, dtype=np.int64),
        metadata=np.asarray(meta_json),
    )
    return out_path


def load_preds(name: str, preds_dir: Path = PREDS_DIR) -> dict[str, Any]:
    """Load saved predictions from reports/preds/<name>.npz."""
    path = Path(preds_dir) / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        meta_raw = str(data["metadata"].item()) if "metadata" in data else "{}"
        return {
            "oof_repeats": data["oof_repeats"].copy(),
            "test_repeats": data["test_repeats"].copy(),
            "oof_mean": data["oof_mean"].copy(),
            "test_mean": data["test_mean"].copy(),
            "seeds": tuple(int(s) for s in data["seeds"].tolist()),
            "metadata": json.loads(meta_raw),
        }
