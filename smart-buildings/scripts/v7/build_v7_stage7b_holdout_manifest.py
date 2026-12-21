"""Build Stage 7B one-shot dual-holdout manifest (`fresh_v7-24` + `conf/audit`)."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import compute_sb_ctrl_hash
from sb_ctrl_v3 import compute_v3_hash
from sb_ctrl_v4 import compute_v4_hash
from sb_ctrl_v5 import compute_v5_hash
from sb_ctrl_v6 import compute_v6_hash
from sb_ctrl_v7 import V7A_STABLE_PER_AHU_KWARGS, compute_v7_hash

HOLDOUT_ID = "v7_stage7b"
PROTOCOL_TAG = "v7_stage7b_preregistered_dual_oneshot"

EXPECTED_V2_HASH = "2992711848bcfa11"
EXPECTED_V3_HASH = "238f96383688d7e3"
EXPECTED_V4_HASH = "d5418871dc2730fc"
EXPECTED_V5_HASH = "ef36608fea4efe6a"
EXPECTED_V6_HASH = "074d6bede30ca821"
EXPECTED_V7_HASH = "ec3490f849fe6378"

EXPECTED_FRESH_BANK_SHA256 = (
    "586bda22d738419d7d333d7905b77d9475aa0d597811376542d773778015c7b9"
)
EXPECTED_FRESH_FOLDS_SHA256 = (
    "1ec0701ecb58fab2696bba070b8315f73aeaaf786f0bef6f23653b5db28330f3"
)

V3_SUMMARY_REF = "reports/holdout/v3_stage3e/summary.json"
V3_CACHE_DIR = "reports/holdout/v3_stage3e/cache/P_d08_g100_L5s2_253"
V3_REF_CONFIG_ID = "P_d08_g100_L5s2_253"
FRESH_SHA_PATH = "reports/fresh_v7_holdout_sha256.json"
FRESH_FOLDS_PATH = "reports/fresh_v7_holdout_folds.csv"

V7_WINNER_CONFIG_ID = "V7a_StablePerAhu"

V7_WINNER_CONFIG: dict[str, Any] = {
    "config_id": V7_WINNER_CONFIG_ID,
    "role": "v7_winner",
    "source_stage7a_config_id": V7_WINNER_CONFIG_ID,
    "policy": "v11_stable_physics_mpc",
    "policy_kwargs": dict(V7A_STABLE_PER_AHU_KWARGS),
    "expected_code_hash": EXPECTED_V7_HASH,
    "description": (
        "Single Stage 7A Round 3 winner V7a_StablePerAhu "
        "(two-sided Schur-stable observer, Kelvin log-gain NLMS + bilateral P2/P4 "
        "damper, 06:05 arrival alignment, gated heating-only preheat latch, "
        "C^0 cold-start floor, P4a non-shutoff guard, BLAS-free FlowTretFP)."
    ),
}

V3_ANCHOR_CONFIG: dict[str, Any] = {
    "config_id": "V3_Anchor",
    "role": "v3_anchor",
    "source_stage3e_config_id": V3_REF_CONFIG_ID,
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
    "expected_code_hash": EXPECTED_V3_HASH,
    "description": (
        "Locked V3 Slot A primary anchor (Kaggle ref 59971136, Public LB 0.01000)."
    ),
}


def load_fresh_holdout_scenarios(repo_root: pathlib.Path) -> list[dict[str, Any]]:
    """Load the 24 pristine `fresh_v7-24` holdout scenarios with SHA-256 checks.

    Args:
        repo_root: Repository root containing `reports/fresh_v7_holdout_folds.csv`.

    Returns:
        Deterministically ordered list of 24 `fresh_holdout` scenario records.
    """
    folds_path = repo_root / FRESH_FOLDS_PATH
    sha_path = repo_root / FRESH_SHA_PATH
    assert folds_path.exists(), f"Missing fresh folds CSV: {folds_path}"
    assert sha_path.exists(), f"Missing fresh bank SHA JSON: {sha_path}"

    folds_sha = hashlib.sha256(folds_path.read_bytes()).hexdigest()
    assert folds_sha == EXPECTED_FRESH_FOLDS_SHA256, (
        f"fresh_v7_holdout_folds.csv SHA drift: {folds_sha}"
    )
    sha_doc = json.loads(sha_path.read_text(encoding="utf-8"))
    assert sha_doc.get("bank_sha256") == EXPECTED_FRESH_BANK_SHA256, (
        f"fresh_v7 bank_sha256 drift: {sha_doc.get('bank_sha256')}"
    )
    assert sha_doc.get("folds_csv_sha256") == EXPECTED_FRESH_FOLDS_SHA256, (
        f"fresh_v7 sha JSON folds mismatch: {sha_doc.get('folds_csv_sha256')}"
    )

    rows: list[dict[str, Any]] = []
    with folds_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            tier = str(row["tier"]).strip()
            assert tier == "fresh_holdout", f"Unexpected tier in fresh CSV: {tier}"
            rows.append(
                {
                    "scenario_id": str(row["scenario_id"]).strip(),
                    "tier": tier,
                    "bank": "fresh_v7_24",
                    "building": str(row["building"]).strip(),
                    "weather": str(row["weather"]).strip(),
                    "station": str(row["station"]).strip(),
                    "scenario_dir": str(row["scenario_dir"]).strip(),
                }
            )
    rows.sort(key=lambda item: item["scenario_id"])
    assert len(rows) == 24, f"Expected 24 fresh_v7 scenarios, got {len(rows)}"
    return rows


def load_longitudinal_holdout_scenarios(
    repo_root: pathlib.Path,
) -> list[dict[str, Any]]:
    """Load the 33 longitudinal holdout scenarios (`conf-15` + `audit-18`).

    Args:
        repo_root: Repository root containing `reports/folds.csv`.

    Returns:
        Deterministically ordered list of 15 `conf` and 18 `audit` scenarios.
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
                "bank": "longitudinal_33",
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
    """Assemble and validate the locked 81-task Stage 7B dual-holdout manifest.

    Args:
        repo_root: Repository root directory.

    Returns:
        Validated Stage 7B manifest dictionary ready to serialize.
    """
    v2_hash = compute_sb_ctrl_hash()
    v3_hash = compute_v3_hash()
    v4_hash = compute_v4_hash()
    v5_hash = compute_v5_hash()
    v6_hash = compute_v6_hash()
    v7_hash = compute_v7_hash()
    assert v2_hash == EXPECTED_V2_HASH, f"V2 hash drift: {v2_hash}"
    assert v3_hash == EXPECTED_V3_HASH, f"V3 hash drift: {v3_hash}"
    assert v4_hash == EXPECTED_V4_HASH, f"V4 hash drift: {v4_hash}"
    assert v5_hash == EXPECTED_V5_HASH, f"V5 hash drift: {v5_hash}"
    assert v6_hash == EXPECTED_V6_HASH, f"V6 hash drift: {v6_hash}"
    assert v7_hash == EXPECTED_V7_HASH, f"V7 hash drift: {v7_hash}"

    v3_summary_path = repo_root / V3_SUMMARY_REF
    assert v3_summary_path.exists(), f"Missing locked V3 summary: {v3_summary_path}"

    fresh_scenarios = load_fresh_holdout_scenarios(repo_root)
    long_scenarios = load_longitudinal_holdout_scenarios(repo_root)

    tasks: list[dict[str, Any]] = []
    for scen in fresh_scenarios:
        tasks.append({"config_id": V7_WINNER_CONFIG_ID, "scenario": scen})
    for scen in fresh_scenarios:
        tasks.append({"config_id": "V3_Anchor", "scenario": scen})
    for scen in long_scenarios:
        tasks.append({"config_id": V7_WINNER_CONFIG_ID, "scenario": scen})

    assert len(tasks) == 81, f"Expected 81 Stage 7B tasks, got {len(tasks)}"

    return {
        "holdout_id": HOLDOUT_ID,
        "holdout_protocol": PROTOCOL_TAG,
        "preregistration_doc": "reports/v7_preregistration.md",
        "attribution_notice_doc": "NOTICE_V7_APACHE_2_0.txt",
        "winner_config_id": V7_WINNER_CONFIG_ID,
        "expected_v2_hash": EXPECTED_V2_HASH,
        "expected_v3_hash": EXPECTED_V3_HASH,
        "expected_v4_hash": EXPECTED_V4_HASH,
        "expected_v5_hash": EXPECTED_V5_HASH,
        "expected_v6_hash": EXPECTED_V6_HASH,
        "expected_v7_hash": EXPECTED_V7_HASH,
        "fresh_bank": {
            "sha_json_path": FRESH_SHA_PATH,
            "folds_csv_path": FRESH_FOLDS_PATH,
            "expected_bank_sha256": EXPECTED_FRESH_BANK_SHA256,
            "expected_folds_csv_sha256": EXPECTED_FRESH_FOLDS_SHA256,
            "n_scenarios": len(fresh_scenarios),
        },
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
            "fresh_min_improve_pct": 2.00,
            "fresh_min_wins": 18,
            "fresh_cliff_floor_k": 3.50,
            "fresh_max_worst_k_delta_k": 0.50,
            "fresh_max_abs_worst_k": 5.00,
            "fresh_max_policy_ms_per_step": 5.0,
            "conf15_min_wins": 9,
            "audit18_min_wins": 11,
            "pooled_min_improve_pct": 0.25,
            "pooled_min_wins": 22,
            "max_gt5k_pct": 0.0,
            "cliff_floor_k": 3.50,
            "max_worst_k_delta_k": 0.50,
            "max_abs_worst_k": 5.00,
            "max_policy_ms_per_step": 5.0,
            "rule_b_max_total_gt5k_steps_floor": 50,
            "rule_b_max_episode_delta_pct": 0.50,
            "rule_b_max_abs_worst_k": 10.00,
            "rule_b_max_persistent_osc_events": 0,
        },
        "configs": {
            V7_WINNER_CONFIG_ID: V7_WINNER_CONFIG,
            "V3_Anchor": V3_ANCHOR_CONFIG,
        },
        "fresh_scenarios": fresh_scenarios,
        "longitudinal_scenarios": long_scenarios,
        "tasks": tasks,
        "n_tasks": len(tasks),
    }


def main() -> None:
    """Write `reports/holdout/v7_stage7b/manifest.json` and `task_count.txt`."""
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
        f"Wrote {manifest_path} "
        f"(24 {V7_WINNER_CONFIG_ID} fresh + 24 V3 fresh + "
        f"33 {V7_WINNER_CONFIG_ID} conf/audit = {manifest['n_tasks']} tasks)"
    )


if __name__ == "__main__":
    main()
