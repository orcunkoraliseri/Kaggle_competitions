"""Build Stage 4D one-shot holdout manifest (`conf-15` + `audit-18`)."""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import compute_sb_ctrl_hash
from sb_ctrl_v3 import compute_v3_hash
from sb_ctrl_v4 import compute_v4_hash

HOLDOUT_ID = "v4_stage4d"
PROTOCOL_TAG = "v4_stage4d_preregistered_oneshot"
EXPECTED_V2_HASH = "2992711848bcfa11"
EXPECTED_V3_HASH = "238f96383688d7e3"
EXPECTED_V4_HASH = "d5418871dc2730fc"

V3_SUMMARY_REF = "reports/holdout/v3_stage3e/summary.json"
V3_CACHE_DIR = "reports/holdout/v3_stage3e/cache/P_d08_g100_L5s2_253"
V3_REF_CONFIG_ID = "P_d08_g100_L5s2_253"

PRIMARY_CONFIG: dict[str, Any] = {
    "config_id": "P_V4_Clean_Full",
    "role": "primary",
    "source_stage4c_config_id": "V4_Clean_Full",
    "policy": "v8_clean_physics_mpc",
    "policy_kwargs": {
        "fix_tsa_echo": True,
        "enable_flow_tret": True,
        "enable_edge_hygiene": True,
        "enable_precond_arrival_hold": True,
    },
    "description": (
        "Pre-registered Primary P from Stage 4C V4_Clean_Full "
        "(TsaEchoFix + FlowTret + PrecondArrivalHold + EdgeDrain)."
    ),
}

FALLBACK_CONFIG: dict[str, Any] = {
    "config_id": "F_V4_PurePhysics",
    "role": "fallback",
    "source_stage4c_config_id": "V4_PurePhysics",
    "policy": "v8_clean_physics_mpc",
    "policy_kwargs": {
        "fix_tsa_echo": True,
        "enable_flow_tret": True,
        "enable_edge_hygiene": False,
        "enable_precond_arrival_hold": True,
    },
    "description": (
        "Pre-registered Fallback F from Stage 4C V4_PurePhysics "
        "(TsaEchoFix + FlowTret + PrecondArrivalHold, zero EdgeDrain)."
    ),
}


def load_holdout_scenarios(repo_root: pathlib.Path) -> list[dict[str, Any]]:
    """Load the 33 holdout scenarios (`conf-15` + `audit-18`) from `reports/folds.csv`.

    Args:
        repo_root: Repository root containing `reports/folds.csv`.

    Returns:
        Deterministically ordered list of 15 `conf` and 18 `audit` scenario records.
    """
    folds_path = repo_root / "reports" / "folds.csv"
    conf_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    with folds_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            tier = str(row["tier"]).strip()
            if tier not in {"conf", "audit"}:
                continue
            item = {
                "scenario_id": str(row["scenario_id"]).strip(),
                "tier": tier,
                "building": str(row["building"]).strip(),
                "weather": str(row["weather"]).strip(),
                "station": str(row["station"]).strip(),
                "scenario_dir": str(row["scenario_dir"]).strip(),
            }
            if tier == "conf":
                conf_rows.append(item)
            else:
                audit_rows.append(item)

    conf_rows.sort(key=lambda item: item["scenario_id"])
    audit_rows.sort(key=lambda item: item["scenario_id"])
    assert len(conf_rows) == 15, f"Expected 15 conf scenarios, got {len(conf_rows)}"
    assert len(audit_rows) == 18, f"Expected 18 audit scenarios, got {len(audit_rows)}"
    return conf_rows + audit_rows


def build_manifest(repo_root: pathlib.Path = REPO_ROOT) -> dict[str, Any]:
    """Assemble and validate the locked Stage 4D holdout manifest dictionary.

    Does not inspect per-scenario holdout metrics; only asserts frozen source hashes
    and existence of the locked Stage 3E reference summary file.

    Args:
        repo_root: Repository root directory.

    Returns:
        Validated Stage 4D manifest dictionary ready to serialize.
    """
    v2_hash = compute_sb_ctrl_hash()
    v3_hash = compute_v3_hash()
    v4_hash = compute_v4_hash()
    assert v2_hash == EXPECTED_V2_HASH, (
        f"Locked V2 hash drift: {v2_hash} != {EXPECTED_V2_HASH}"
    )
    assert v3_hash == EXPECTED_V3_HASH, (
        f"Locked V3 hash drift: {v3_hash} != {EXPECTED_V3_HASH}"
    )
    assert v4_hash == EXPECTED_V4_HASH, (
        f"Locked V4 hash drift: {v4_hash} != {EXPECTED_V4_HASH}"
    )

    v3_summary_path = repo_root / V3_SUMMARY_REF
    assert v3_summary_path.exists(), f"Missing locked V3 summary: {v3_summary_path}"

    scenarios = load_holdout_scenarios(repo_root)
    configs = [PRIMARY_CONFIG, FALLBACK_CONFIG]

    return {
        "holdout_id": HOLDOUT_ID,
        "holdout_protocol": PROTOCOL_TAG,
        "preregistration_doc": "reports/v4_preregistration.md",
        "expected_v2_hash": EXPECTED_V2_HASH,
        "expected_v3_hash": EXPECTED_V3_HASH,
        "expected_v4_hash": EXPECTED_V4_HASH,
        "v3_reference": {
            "summary_ref_path": V3_SUMMARY_REF,
            "cache_dir_path": V3_CACHE_DIR,
            "config_id": V3_REF_CONFIG_ID,
            "v3_code_hash": EXPECTED_V3_HASH,
            "expected_conf15_mean_approx": 0.007911,
            "expected_audit18_mean_approx": 0.006218,
            "expected_pooled33_mean_approx": 0.006987,
        },
        "gates": {
            "conf15_min_wins": 9,
            "audit18_min_wins": 11,
            "pooled_min_improve_pct": 0.25,
            "pooled_min_wins": 22,
            "max_gt5k_pct": 0.0,
            "cliff_floor_k": 3.50,
            "max_worst_k_delta_k": 0.50,
            "max_abs_worst_k": 5.00,
            "max_policy_ms_per_step": 5.0,
        },
        "configs": configs,
        "scenarios": scenarios,
        "n_tasks": len(configs) * len(scenarios),
    }


def main() -> None:
    """Write `reports/holdout/v4_stage4d/manifest.json` and `task_count.txt`."""
    manifest = build_manifest(REPO_ROOT)
    out_dir = REPO_ROOT / "reports" / "holdout" / HOLDOUT_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    count_path = out_dir / "task_count.txt"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    count_path.write_text(f"{manifest['n_tasks']}\n", encoding="utf-8")
    print(
        f"Wrote {manifest_path} ({len(manifest['configs'])} configs x "
        f"{len(manifest['scenarios'])} holdout scenarios = {manifest['n_tasks']} tasks)"
    )


if __name__ == "__main__":
    main()
