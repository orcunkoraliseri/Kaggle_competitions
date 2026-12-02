"""Idempotent experiment logging to reports/experiment_log.csv."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import pandas as pd


COLUMNS = [
    "timestamp_utc",
    "run_id",
    "family",
    "resolution",
    "M_realizations",
    "seed_tier",
    "main_rnNSE_mean",
    "main_rnNSE_ssp126",
    "main_rnNSE_ssp370",
    "main_rnNSE_ssp585",
    "uq_crps_nNSE_mean",
    "worst3_indices",
    "wall_sec",
    "notes",
    "decision",
]


def log_experiment(
    log_path: Path,
    *,
    run_id: str,
    family: str,
    resolution: str,
    M_realizations: int,
    seed_tier: str,
    main_rnNSE_mean: float,
    main_rnNSE_ssp126: float,
    main_rnNSE_ssp370: float,
    main_rnNSE_ssp585: float,
    uq_crps_nNSE_mean: float | None,
    worst3_indices: str,
    wall_sec: float,
    notes: str,
    decision: str,
) -> Path:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "family": family,
        "resolution": resolution,
        "M_realizations": int(M_realizations),
        "seed_tier": seed_tier,
        "main_rnNSE_mean": round(float(main_rnNSE_mean), 6),
        "main_rnNSE_ssp126": round(float(main_rnNSE_ssp126), 6),
        "main_rnNSE_ssp370": round(float(main_rnNSE_ssp370), 6),
        "main_rnNSE_ssp585": round(float(main_rnNSE_ssp585), 6),
        "uq_crps_nNSE_mean": round(float(uq_crps_nNSE_mean), 6) if uq_crps_nNSE_mean is not None else "",
        "worst3_indices": worst3_indices,
        "wall_sec": round(float(wall_sec), 2),
        "notes": notes,
        "decision": decision,
    }
    if log_path.exists():
        df = pd.read_csv(log_path)
        df = df[df["run_id"] != run_id]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row], columns=COLUMNS)
    df.to_csv(log_path, index=False)
    return log_path
