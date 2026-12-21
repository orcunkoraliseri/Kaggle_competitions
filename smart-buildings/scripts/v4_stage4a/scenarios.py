"""Scenario catalog and zero-leakage locks for Stage 4A (`tune_fast-6` / `dev-29`)."""

from __future__ import annotations

import csv
import pathlib
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
REPORTS_DIR: pathlib.Path = REPO_ROOT / "reports"

FORBIDDEN_TIERS: frozenset[str] = frozenset({"conf", "audit", "fresh_holdout"})
FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "building_train_1/",
    "building_train_4/",
    "building_train_7/",
    "building_fresh_",
    "fresh_v5_holdout",
    "fresh_v6_holdout",
    "fresh_v7_holdout",
)

EXPECTED_V3_HASH: str = "238f96383688d7e3"

V3_ANCHOR_CONFIG: dict[str, Any] = {
    "config_id": "L0_V3_d08_g100_L5s2_253",
    "policy": "v7_graph_switched_mpc",
    "policy_kwargs": {
        "enable_l1_qcm_ff": True,
        "precond_arrival_lock_h": 0.085,
        "cold_lock_t_out_k": 273.15,
        "qcm_ff_warm_gain": 1.0,
        "enable_l5_safe_holiday": True,
        "l5_cold_latch_k": 253.15,
        "l5_cold_stage2_only": True,
    },
}

ASHP_PARITY_IDS: tuple[str, ...] = (
    "v2_stress/v2_ashp_fairbanks",
    "v2_stress/v2_ashp_atlanta",
)

NOFP_BASE_IDS: tuple[str, ...] = (
    "building_train_8/atlanta_1",
    "building_train_8/fairbanks_8",
    "building_train_5/denver_3",
    "building_train_2/phoenix_6",
)

TAIL4_IDS: tuple[str, ...] = (
    "proc_shift/b8_fairbanks_m18k",
    "proc_curtain/fairbanks_cold",
    "v2_stress/v2_cold_heavy_m15k",
    "proc_shift/b2_fairbanks_m15k",
)


def assert_scenarios_safe(scenarios: list[dict[str, Any]]) -> None:
    """Assert zero holdout (`conf`/`audit`), locked, or duplicate scenarios.

    Args:
        scenarios: List of scenario record dictionaries.

    Raises:
        AssertionError: If any scenario violates Stage 4A zero-leakage locks.
    """
    seen: set[str] = set()
    for scen in scenarios:
        sid = str(scen["scenario_id"]).strip()
        tier = str(scen["tier"]).strip()
        assert sid not in seen, f"Duplicate scenario in Stage 4A set: {sid}"
        seen.add(sid)
        assert not bool(scen.get("is_locked", False)), f"Locked scenario: {sid}"
        assert tier not in FORBIDDEN_TIERS, f"Forbidden holdout tier '{tier}': {sid}"
        assert "building_audit_" not in sid, f"Forbidden audit scenario: {sid}"
        sdir = str(scen.get("scenario_dir", "")).strip()
        assert "building_audit_" not in sdir, f"Forbidden audit path: {sdir}"
        for pref in FORBIDDEN_PREFIXES:
            assert pref not in sid, f"Forbidden conf scenario: {sid}"
            assert pref not in sdir, f"Forbidden conf path: {sdir}"


def _read_fold_csv(csv_path: pathlib.Path) -> list[dict[str, Any]]:
    """Read a fold CSV table into normalized scenario dictionaries.

    Args:
        csv_path: Path to a fold CSV file.

    Returns:
        List of parsed scenario records.
    """
    rows: list[dict[str, Any]] = []
    with csv_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "scenario_id": str(row["scenario_id"]).strip(),
                    "tier": str(row["tier"]).strip(),
                    "is_tune_fast": str(row["is_tune_fast"]).strip().lower() == "true",
                    "building": str(row["building"]).strip(),
                    "weather": str(row["weather"]).strip(),
                    "station": str(row["station"]).strip(),
                    "scenario_dir": str(row["scenario_dir"]).strip(),
                    "is_locked": str(row["is_locked"]).strip().lower() == "true",
                    "strip_floor_plan": False,
                    "subset_tag": str(row["tier"]).strip(),
                }
            )
    return rows


def load_stage4a_scenarios(
    suite: str = "tier1_8",
    repo_root: pathlib.Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    """Load an allowed Stage 4A scenario suite with hard holdout rejection.

    Args:
        suite: Suite selector (`"tune_fast_6"`, `"tier1_8"`, `"dev_29"`).
        repo_root: Repository root containing `reports/*folds.csv`.

    Returns:
        Deterministically ordered list of allowed scenario dictionaries.

    Raises:
        ValueError: If `suite` is unknown or requests holdout tiers.
    """
    if suite in {"conf", "audit", "holdout", "pooled"}:
        raise ValueError(f"Holdout suite '{suite}' is strictly forbidden in Stage 4A.")

    folds_main = _read_fold_csv(repo_root / "reports" / "folds.csv")
    tune_rows = sorted(
        [r for r in folds_main if r["tier"] == "tune"],
        key=lambda r: r["scenario_id"],
    )
    tune_fast_rows = [r for r in tune_rows if r["is_tune_fast"]]
    proc_rows = sorted(
        _read_fold_csv(repo_root / "reports" / "train_proc_folds.csv"),
        key=lambda r: r["scenario_id"],
    )
    stress_rows = sorted(
        _read_fold_csv(repo_root / "reports" / "v2_stress_folds.csv"),
        key=lambda r: r["scenario_id"],
    )

    if suite == "tune_fast_6":
        selected = tune_fast_rows
        assert len(selected) == 6, f"Expected 6 tune_fast rows, got {len(selected)}"
    elif suite == "tier1_8":
        ashp_rows = [r for r in stress_rows if r["scenario_id"] in ASHP_PARITY_IDS]
        assert len(ashp_rows) == 2, f"Expected 2 ASHP stress rows, got {len(ashp_rows)}"
        selected = tune_fast_rows + ashp_rows
        for r in selected:
            r["subset_tag"] = "T8"
        assert len(selected) == 8, f"Expected 8 tier1_8 rows, got {len(selected)}"
    elif suite == "wave1b_16":
        ashp_rows = [r for r in stress_rows if r["scenario_id"] in ASHP_PARITY_IDS]
        assert len(ashp_rows) == 2, f"Expected 2 ASHP stress rows, got {len(ashp_rows)}"
        t8_rows = [dict(r, subset_tag="T8") for r in (tune_fast_rows + ashp_rows)]
        nofp_rows: list[dict[str, Any]] = []
        by_id_t8 = {r["scenario_id"]: r for r in t8_rows}
        for base_id in NOFP_BASE_IDS:
            assert base_id in by_id_t8, f"Missing NoFP base scenario: {base_id}"
            copy_r = dict(by_id_t8[base_id])
            copy_r["scenario_id"] = f"nofp/{base_id}"
            copy_r["strip_floor_plan"] = True
            copy_r["subset_tag"] = "NF4"
            nofp_rows.append(copy_r)
        all_proc_stress = {
            r["scenario_id"]: r for r in (proc_rows + stress_rows)
        }
        tail_rows: list[dict[str, Any]] = []
        for tid in TAIL4_IDS:
            assert tid in all_proc_stress, f"Missing TAIL4 scenario: {tid}"
            tail_rows.append(dict(all_proc_stress[tid], subset_tag="TAIL4"))
        selected = t8_rows + nofp_rows + tail_rows
        assert len(selected) == 16, f"Expected 16 wave1b_16 rows, got {len(selected)}"
    elif suite == "dev_29":
        selected = tune_rows + proc_rows + stress_rows
        assert len(selected) == 29, f"Expected 29 dev_29 rows, got {len(selected)}"
    else:
        raise ValueError(
            f"Unknown Stage 4A suite '{suite}'. "
            "Allowed: 'tune_fast_6', 'tier1_8', 'wave1b_16', 'dev_29'."
        )

    assert_scenarios_safe(selected)
    return selected
