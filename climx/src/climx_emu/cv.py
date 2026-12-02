"""Frozen Leave-One-SSP-Out (LOSO) CV splits and disjoint seed tiers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd


@dataclass(frozen=True)
class LOSOFold:
    fold_id: str
    val_scenario: str
    train_scenarios: tuple[str, ...]
    proxy_role: str


LOSO_FOLDS: tuple[LOSOFold, ...] = (
    LOSOFold(
        fold_id="fold_ssp126",
        val_scenario="ssp126",
        train_scenarios=("hist", "ssp370", "ssp585"),
        proxy_role="low_forcing_lower_bound",
    ),
    LOSOFold(
        fold_id="fold_ssp370",
        val_scenario="ssp370",
        train_scenarios=("hist", "ssp126", "ssp585"),
        proxy_role="primary_ssp245_interpolation_proxy",
    ),
    LOSOFold(
        fold_id="fold_ssp585",
        val_scenario="ssp585",
        train_scenarios=("hist", "ssp126", "ssp370"),
        proxy_role="high_forcing_extrapolation_check",
    ),
)

TUNE_SEEDS: tuple[int, ...] = tuple(range(1000, 1100))
CONFIRM_SEEDS: tuple[int, ...] = tuple(range(2000, 2100))
AUDIT_SEEDS: tuple[int, ...] = tuple(range(9000, 9100))


def build_folds_dataframe() -> pd.DataFrame:
    rows = []
    for f in LOSO_FOLDS:
        rows.append(
            {
                "fold_id": f.fold_id,
                "val_scenario": f.val_scenario,
                "train_scenarios": ",".join(f.train_scenarios),
                "proxy_role": f.proxy_role,
                "tune_seeds": f"{TUNE_SEEDS[0]}..{TUNE_SEEDS[-1]}",
                "confirm_seeds": f"{CONFIRM_SEEDS[0]}..{CONFIRM_SEEDS[-1]}",
                "audit_seeds": f"{AUDIT_SEEDS[0]}..{AUDIT_SEEDS[-1]}",
            }
        )
    return pd.DataFrame(rows)


def write_folds_csv(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = build_folds_dataframe()
    df.to_csv(out_path, index=False)
    return out_path
