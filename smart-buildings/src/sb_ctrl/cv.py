"""Frozen 3-tier cross-building x cross-weather validation split definitions."""

from __future__ import annotations

import pathlib

import pandas as pd
import yaml

from sb_ctrl.io import REPORTS_DIR, SB_ROOT

TUNE_BUILDINGS = {"building_train_2", "building_train_5", "building_train_8"}
CONF_BUILDINGS = {"building_train_1", "building_train_4", "building_train_7"}
TUNE_FAST_SCENARIOS = {
    "building_train_8/fairbanks_8",
    "building_train_8/atlanta_1",
    "building_train_2/fairbanks_2",
    "building_train_2/phoenix_6",
    "building_train_5/denver_3",
    "building_train_5/singapore_4",
}

AUDIT_BUILDING_WEATHER_MAP: list[tuple[str, list[str]]] = [
    ("building_audit_1", ["minneapolis_1", "minneapolis_2", "atlanta_4"]),
    ("building_audit_2", ["minneapolis_3", "minneapolis_4", "denver_1"]),
    ("building_audit_3", ["minneapolis_5", "fairbanks_3", "phoenix_2"]),
    ("building_audit_4", ["minneapolis_6", "fairbanks_6", "singapore_2"]),
    ("building_audit_5", ["minneapolis_7", "denver_4", "phoenix_7"]),
    ("building_audit_6", ["minneapolis_8", "atlanta_7", "singapore_5"]),
]

FOLDS_PATH = REPORTS_DIR / "folds.csv"


def build_folds_dataframe() -> pd.DataFrame:
    """Construct and strictly validate the frozen 3-tier split table."""
    train_yaml = yaml.safe_load((SB_ROOT / "training_set.yaml").read_text(encoding="utf-8"))
    train_pairs = [(s["building"], s["weather"]) for s in train_yaml["scenarios"]]

    rows: list[dict[str, object]] = []
    for bld, wth in train_pairs:
        if bld in TUNE_BUILDINGS:
            tier = "tune"
        elif bld in CONF_BUILDINGS:
            tier = "conf"
        else:
            raise ValueError(f"Unexpected building in training_set.yaml: {bld}")
        scen_id = f"{bld}/{wth}"
        rows.append(
            {
                "scenario_id": scen_id,
                "tier": tier,
                "is_tune_fast": scen_id in TUNE_FAST_SCENARIOS,
                "building": bld,
                "weather": wth,
                "station": wth.rsplit("_", 1)[0],
                "scenario_dir": f"data/raw/smart_buildings/training_scenarios/{bld}/{wth}",
                "is_locked": False,
            }
        )

    for bld, weathers in AUDIT_BUILDING_WEATHER_MAP:
        for wth in weathers:
            rows.append(
                {
                    "scenario_id": f"{bld}/{wth}",
                    "tier": "audit",
                    "is_tune_fast": False,
                    "building": bld,
                    "weather": wth,
                    "station": wth.rsplit("_", 1)[0],
                    "scenario_dir": f"data/generated/audit_scenarios/{bld}/{wth}",
                    "is_locked": True,
                }
            )

    df = pd.DataFrame(rows)
    verify_folds_dataframe(df)
    return df


def verify_folds_dataframe(df: pd.DataFrame) -> None:
    """Assert zero building/strip leakage and exact alignment with shipped strips."""
    tune = df[df["tier"] == "tune"]
    conf = df[df["tier"] == "conf"]
    audit = df[df["tier"] == "audit"]

    assert len(tune) == 15, f"Expected 15 tune rows, got {len(tune)}"
    assert len(conf) == 15, f"Expected 15 conf rows, got {len(conf)}"
    assert len(audit) == 18, f"Expected 18 audit rows, got {len(audit)}"
    assert int(df["is_tune_fast"].sum()) == 6, "Expected 6 tune_fast scenarios"
    assert set(df[df["is_tune_fast"]]["tier"]) == {"tune"}, "tune_fast must sit strictly in tune"
    tf_counts = df[df["is_tune_fast"]].groupby("building")["scenario_id"].count().to_dict()
    assert tf_counts == {b: 2 for b in TUNE_BUILDINGS}, (
        f"tune_fast must include exactly 2 scenarios per tune building, got {tf_counts}"
    )

    b_sets = [set(tune["building"]), set(conf["building"]), set(audit["building"])]
    w_sets = [set(tune["weather"]), set(conf["weather"]), set(audit["weather"])]
    for i in range(3):
        for j in range(i + 1, 3):
            assert b_sets[i].isdisjoint(b_sets[j]), f"Building overlap between tiers {i} and {j}"
            assert w_sets[i].isdisjoint(w_sets[j]), f"Weather strip overlap between tiers {i} and {j}"

    all_shipped_strips = {p.stem for p in (SB_ROOT / "weather").glob("*.yaml")}
    assert (w_sets[0] | w_sets[1] | w_sets[2]) == all_shipped_strips, (
        "Tiers must partition all 48 shipped weather strips"
    )
    assert all(audit.groupby("building")["station"].apply(lambda s: "minneapolis" in set(s))), (
        "Every audit building must include >=1 unseen minneapolis strip"
    )
    assert all(audit["is_locked"]), "All audit rows must be locked"


def save_folds(path: pathlib.Path = FOLDS_PATH) -> pd.DataFrame:
    df = build_folds_dataframe()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_folds(path: pathlib.Path = FOLDS_PATH, include_locked: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    verify_folds_dataframe(df)
    if not include_locked:
        df = df[~df["is_locked"]].copy()
    return df
