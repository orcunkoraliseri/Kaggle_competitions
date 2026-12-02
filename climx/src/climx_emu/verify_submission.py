"""Submission schema verification for Main Track (16 cols) and UQ Track (139 cols)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

EXPECTED_ROWS = 4_755_456
MAIN_COLUMNS = [
    "row_id",
    "TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI",
    "GSL", "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII",
]
QUANTILE_LEVELS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95]
UQ_INDEX_COLUMNS = MAIN_COLUMNS[1:]
UQ_QUANTILE_COLUMNS = [f"{idx}_{q}" for idx in UQ_INDEX_COLUMNS for q in QUANTILE_LEVELS]
UQ_COLUMNS = ["row_id", "time", "lat", "lon"] + UQ_QUANTILE_COLUMNS


def verify_main_submission(path: str | Path) -> dict:
    p = Path(path)
    if p.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)

    assert len(df) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(df)}"
    assert list(df.columns) == MAIN_COLUMNS, f"Column mismatch: {list(df.columns)}"
    rid = df["row_id"].to_numpy()
    assert np.array_equal(rid, np.arange(EXPECTED_ROWS, dtype=np.int64)), "row_id must be 0..4755455"

    vals = df[MAIN_COLUMNS[1:]].to_numpy(dtype=np.float64)
    assert np.isfinite(vals).all(), "Non-finite values in Main submission"

    # Physical range checks
    assert (df["TXx"] >= df["TNn"]).all(), "TXx < TNn physical invariant violated"
    assert df["TXx"].min() > 180.0 and df["TXx"].max() < 360.0, f"TXx out of Kelvin range: {df['TXx'].min()}..{df['TXx'].max()}"
    assert df["TNn"].min() > 150.0 and df["TNn"].max() < 340.0, f"TNn out of Kelvin range: {df['TNn'].min()}..{df['TNn'].max()}"
    for col in ("SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "CDD", "CWD", "R10mm"):
        assert df[col].min() >= 0.0 and df[col].max() <= 366.0, f"{col} out of [0, 366]: {df[col].min()}..{df[col].max()}"
    for col in ("Rx5day", "R95p", "SDII"):
        assert df[col].min() >= 0.0, f"{col} negative: {df[col].min()}"

    return {
        "path": str(p),
        "track": "main",
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "size_mb": round(p.stat().st_size / 1e6, 2),
        "means": {c: float(df[c].mean()) for c in MAIN_COLUMNS[1:]},
    }


def verify_uq_submission(path: str | Path, schema_json: Path | None = None) -> dict:
    p = Path(path)
    if p.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)

    expected_cols = UQ_COLUMNS
    if schema_json is not None and schema_json.exists():
        schema = json.loads(schema_json.read_text(encoding="utf-8"))
        expected_cols = schema["columns"]

    assert len(df) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(df)}"
    assert list(df.columns) == expected_cols, f"UQ column mismatch: got {len(df.columns)} cols"
    rid = df["row_id"].to_numpy()
    assert np.array_equal(rid, np.arange(EXPECTED_ROWS, dtype=np.int64)), "row_id must be 0..4755455"

    # Coordinate and ordering checks (year -> ascending lat -> ascending lon)
    n_lat, n_lon, n_years = 192, 288, 86
    expected_times = [f"{y:04d}-01-01" for y in range(2015, 2101)]
    times_arr = df["time"].astype(str).to_numpy().reshape(n_years, n_lat * n_lon)
    assert np.all(times_arr == np.array(expected_times)[:, None]), "UQ time coordinate mismatch"
    lats_arr = df["lat"].to_numpy(dtype=np.float64).reshape(n_years, n_lat, n_lon)
    lons_arr = df["lon"].to_numpy(dtype=np.float64).reshape(n_years, n_lat, n_lon)
    assert np.all(np.diff(lats_arr[0, :, 0]) > 0) and abs(lats_arr[0, 0, 0] + 90.0) < 1e-4 and abs(lats_arr[0, -1, 0] - 90.0) < 1e-4
    assert np.all(np.diff(lons_arr[0, 0, :]) > 0) and abs(lons_arr[0, 0, 0]) < 1e-4 and abs(lons_arr[0, 0, -1] - 358.75) < 1e-4

    # Check finite, quantile monotonicity, and physical bounds per index
    for idx in UQ_INDEX_COLUMNS:
        qcols = [f"{idx}_{q}" for q in QUANTILE_LEVELS]
        arr = df[qcols].to_numpy(dtype=np.float32)
        assert np.isfinite(arr).all(), f"Non-finite values in UQ index {idx}"
        diffs = np.diff(arr, axis=1)
        assert np.all(diffs >= -1e-6), f"Quantile crossing in {idx}: min diff={diffs.min()}"
        if idx == "TXx":
            assert arr.min() > 180.0 and arr.max() < 360.0, f"UQ TXx out of Kelvin range: {arr.min()}..{arr.max()}"
        elif idx == "TNn":
            assert arr.min() > 150.0 and arr.max() < 340.0, f"UQ TNn out of Kelvin range: {arr.min()}..{arr.max()}"
        elif idx in ("SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "CDD", "CWD", "R10mm"):
            assert arr.min() >= 0.0 and arr.max() <= 366.0, f"UQ {idx} out of [0, 366]: {arr.min()}..{arr.max()}"
        else:
            assert arr.min() >= 0.0, f"UQ {idx} negative: {arr.min()}"

    return {
        "path": str(p),
        "track": "uq",
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "size_mb": round(p.stat().st_size / 1e6, 2),
        "q50_means": {idx: float(df[f"{idx}_0.5"].mean()) for idx in UQ_INDEX_COLUMNS},
    }
