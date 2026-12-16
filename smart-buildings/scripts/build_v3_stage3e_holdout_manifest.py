"""Build Stage 3E one-shot holdout manifest (`conf-15` + `audit-18`)."""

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

HOLDOUT_ID = "v3_stage3e"
PROTOCOL_TAG = "v3_stage3e_preregistered_oneshot"
EXPECTED_V2_HASH = "2992711848bcfa11"
EXPECTED_V3_HASH = "238f96383688d7e3"

V2_CONF15_REF = "reports/rollouts/v6_slotA_conf15.json"
V2_AUDIT18_REF = "reports/rollouts/v6_slotA_audit18.json"

PRIMARY_CONFIG: dict[str, Any] = {
    "config_id": "P_d08_g100_L5s2_253",
    "role": "primary",
    "source_sweep_config_id": "d08_g100_L5s2_253",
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
    "description": (
        "Pre-registered Primary P promoted from v3_stage3c2 "
        "(qcm_ff gain 1.0 + cold-lock 273.15K + L5 Stage-2-only -20C latch)."
    ),
}

FALLBACK_CONFIG: dict[str, Any] = {
    "config_id": "F_d01_v7c07_replica",
    "role": "fallback",
    "source_sweep_config_id": "d01_v7c07_replica",
    "policy": "v7_graph_switched_mpc",
    "policy_kwargs": {
        "enable_l1_qcm_ff": True,
        "precond_arrival_lock_h": 0.085,
        "cold_lock_t_out_k": 273.15,
    },
    "description": (
        "Pre-registered Locked Fallback F (exact Stage 3C v7c_07_qcm_cl273_lock1)."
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


def verify_v2_references(
    repo_root: pathlib.Path,
    scenarios: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify Locked Phase 2E V2 holdout JSONs match expected hashes and scenarios.

    Args:
        repo_root: Repository root containing Phase 2E rollout JSONs.
        scenarios: List of 33 holdout scenarios from `reports/folds.csv`.

    Returns:
        Verified summary dictionary of V2 holdout reference statistics.
    """
    conf_ref = json.loads((repo_root / V2_CONF15_REF).read_text(encoding="utf-8"))
    audit_ref = json.loads((repo_root / V2_AUDIT18_REF).read_text(encoding="utf-8"))

    for label, ref, expected_n in (
        ("conf15", conf_ref, 15),
        ("audit18", audit_ref, 18),
    ):
        assert ref.get("policy") == "v6_switched_mpc", f"{label} wrong policy"
        assert ref.get("policy_kwargs", {}) == {}, f"{label} non-empty kwargs"
        assert ref.get("code_hash") == EXPECTED_V2_HASH, f"{label} wrong V2 hash"
        eps = ref.get("episodes", [])
        assert len(eps) == expected_n, f"{label} expected {expected_n} episodes"
        max_gt5k = max(float(ep["pct_occ_steps_gt5k"]) for ep in eps)
        assert max_gt5k == 0.0, f"{label} V2 ref has non-zero >5K: {max_gt5k}"

    conf_ids = {str(ep["scenario_id"]) for ep in conf_ref["episodes"]}
    audit_ids = {str(ep["scenario_id"]) for ep in audit_ref["episodes"]}
    fold_conf_ids = {s["scenario_id"] for s in scenarios if s["tier"] == "conf"}
    fold_audit_ids = {s["scenario_id"] for s in scenarios if s["tier"] == "audit"}
    assert conf_ids == fold_conf_ids, "conf-15 IDs mismatch folds.csv"
    assert audit_ids == fold_audit_ids, "audit-18 IDs mismatch folds.csv"

    conf_mean = sum(float(ep["mae_vs_zero"]) for ep in conf_ref["episodes"]) / 15.0
    audit_mean = sum(float(ep["mae_vs_zero"]) for ep in audit_ref["episodes"]) / 18.0
    pooled_mean = (15.0 * conf_mean + 18.0 * audit_mean) / 33.0
    assert abs(conf_mean - 0.00805054500339194) < 1e-9, f"Unexpected conf15 {conf_mean}"
    assert abs(audit_mean - 0.006333057592164136) < 1e-9, (
        f"Unexpected audit18 {audit_mean}"
    )

    return {
        "conf15_ref_path": V2_CONF15_REF,
        "audit18_ref_path": V2_AUDIT18_REF,
        "v2_code_hash": EXPECTED_V2_HASH,
        "v2_conf15_mean_mae": conf_mean,
        "v2_audit18_mean_mae": audit_mean,
        "v2_pooled33_mean_mae": pooled_mean,
    }


def build_manifest(repo_root: pathlib.Path = REPO_ROOT) -> dict[str, Any]:
    """Assemble and validate the locked Stage 3E holdout manifest dictionary.

    Args:
        repo_root: Repository root directory.

    Returns:
        Validated Stage 3E manifest dictionary ready to serialize.
    """
    v2_hash = compute_sb_ctrl_hash()
    v3_hash = compute_v3_hash()
    assert v2_hash == EXPECTED_V2_HASH, (
        f"Locked V2 hash drift: {v2_hash} != {EXPECTED_V2_HASH}"
    )
    assert v3_hash == EXPECTED_V3_HASH, (
        f"Locked V3 hash drift: {v3_hash} != {EXPECTED_V3_HASH}"
    )

    scenarios = load_holdout_scenarios(repo_root)
    v2_ref_info = verify_v2_references(repo_root, scenarios)
    configs = [PRIMARY_CONFIG, FALLBACK_CONFIG]

    return {
        "holdout_id": HOLDOUT_ID,
        "holdout_protocol": PROTOCOL_TAG,
        "preregistration_doc": "reports/v3_preregistration.md",
        "expected_v2_hash": EXPECTED_V2_HASH,
        "expected_v3_hash": EXPECTED_V3_HASH,
        "v2_reference": v2_ref_info,
        "gates": {
            "conf15_min_wins": 9,
            "audit18_min_wins": 11,
            "pooled_min_improve_pct": 0.30,
            "max_gt5k_pct": 0.0,
            "max_worst_k_delta_k": 0.50,
            "max_policy_ms_per_step": 5.0,
        },
        "configs": configs,
        "scenarios": scenarios,
        "n_tasks": len(configs) * len(scenarios),
    }


def main() -> None:
    """Write `reports/holdout/v3_stage3e/manifest.json` and `task_count.txt`."""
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
