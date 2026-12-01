"""Phase 5 read-only artifact & submission audit script (--write-report opt-in only)."""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.cv import FOLDS_PATH, load_folds
from sb_ctrl.experiment import EXPERIMENT_LOG_PATH, compute_sb_ctrl_hash
from sb_ctrl.io import assert_no_smart_buildings_import, stress_test_policy_topology
from sb_ctrl.policies.supervisory import CalibratedSupervisoryV5Policy, SupervisoryV4TightPolicy

FORBIDDEN_NET_IMPORTS = {"urllib", "requests", "http", "httpx", "aiohttp", "socket", "subprocess"}
SLOT_B_KWARGS = {
    "comfort_margin_k": 0.14,
    "elec_weight_scale": 0.85,
    "gas_weight_scale": 0.90,
    "slab_rec_frac": 0.08,
    "max_cold_lead_h": 3.0,
    "vent_debt_weight": 0.50,
}


def _check_bundle_ast(py_path: pathlib.Path, expected_hash: str) -> dict[str, Any]:
    text = py_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(py_path))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module.split(".")[0])

    bad_net = sorted(set(imports) & FORBIDDEN_NET_IMPORTS)
    bad_sb = [m for m in set(imports) if m == "smart_buildings"]
    assert not bad_net, f"Forbidden network/subprocess import in {py_path}: {bad_net}"
    assert not bad_sb, f"Forbidden smart_buildings import in {py_path}: {bad_sb}"
    assert expected_hash in text, f"Expected code_hash {expected_hash} missing in {py_path}"

    # Extract embedded BUNDLE_FILES dict literal and AST-scan each module
    bundle_dict: dict[str, str] | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "BUNDLE_FILES":
                    bundle_dict = ast.literal_eval(node.value)
    assert isinstance(bundle_dict, dict) and len(bundle_dict) >= 7, f"Invalid BUNDLE_FILES in {py_path}"
    for rel, mod_src in bundle_dict.items():
        mod_tree = ast.parse(mod_src, filename=rel)
        for n in ast.walk(mod_tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    assert not a.name.startswith("smart_buildings"), f"Bundle {rel} imports {a.name}"
                    assert a.name.split(".")[0] not in FORBIDDEN_NET_IMPORTS, f"Bundle {rel} imports {a.name}"
            elif isinstance(n, ast.ImportFrom) and n.module:
                assert not n.module.startswith("smart_buildings"), f"Bundle {rel} imports {n.module}"
                assert n.module.split(".")[0] not in FORBIDDEN_NET_IMPORTS, f"Bundle {rel} imports {n.module}"

    return {"file": str(py_path.name), "modules": len(bundle_dict), "code_hash_match": True, "offline_ast_pass": True}


def run_audit() -> dict[str, Any]:
    cur_hash = compute_sb_ctrl_hash()
    folds = load_folds(FOLDS_PATH, include_locked=True)
    assert len(folds) == 48

    # 1. Core module isolation
    for rel in (
        "topology.py",
        "observer.py",
        "policies/supervisory.py",
        "policies/hedge.py",
        "policies/mpc.py",
    ):
        assert_no_smart_buildings_import(SRC_DIR / "sb_ctrl" / rel)

    # 2. Standalone submission verification
    sub_dir = REPO_ROOT / "submissions"
    slot_a_py = sub_dir / "sub_final_slotA_v4_tight.py"
    slot_b_py = sub_dir / "sub_final_slotB_v5_econp.py"
    slot_a_ipynb = sub_dir / "sub_final_slotA_v4_tight.ipynb"
    slot_b_ipynb = sub_dir / "sub_final_slotB_v5_econp.ipynb"
    for p in (slot_a_py, slot_b_py, slot_a_ipynb, slot_b_ipynb):
        assert p.exists(), f"Missing deliverable: {p}"
        if p.suffix == ".ipynb":
            nb = json.loads(p.read_text(encoding="utf-8"))
            assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 3

    bundle_checks = [
        _check_bundle_ast(slot_a_py, cur_hash),
        _check_bundle_ast(slot_b_py, cur_hash),
    ]

    # 3. Stress tests on exact locked Slot A & Slot B configs
    class _LockedSlotB(CalibratedSupervisoryV5Policy):
        def __init__(self, meta: Any, spec: Any) -> None:
            super().__init__(meta, spec, **SLOT_B_KWARGS)

    stress_a = stress_test_policy_topology(SupervisoryV4TightPolicy, max_active_ms=5.0)
    stress_b = stress_test_policy_topology(_LockedSlotB, max_active_ms=5.0)
    assert stress_a["k12_v120_active_ms_per_step"] <= 2.0
    assert stress_b["k12_v120_active_ms_per_step"] <= 2.0

    # 4. Rollout & ledger integrity
    ledger = pd.read_csv(EXPERIMENT_LOG_PATH, dtype={"run_id": str})
    expected_runs = [
        "v4_tight_fix_tune15",
        "v5_econp_tune15",
        "v4_tight_proc",
        "v5_econp_proc",
        "v4_tight_conf15",
        "v5_econp_conf15",
    ]
    run_summaries: dict[str, Any] = {}
    rollout_dir = REPO_ROOT / "reports" / "rollouts"
    for rid in expected_runs:
        rp = rollout_dir / f"{rid}.json"
        assert rp.exists(), f"Missing rollout artifact: {rp}"
        payload = json.loads(rp.read_text(encoding="utf-8"))
        row = ledger[ledger["run_id"] == rid]
        assert len(row) == 1, f"Missing or duplicate ledger row for {rid}"
        run_summaries[rid] = {
            "policy": payload["policy"],
            "split": payload["split"],
            "mae": round(float(payload["overall"]["mae_vs_zero"]), 6),
            "max_identity_err": float(payload["overall"]["max_identity_err"]),
            "pol_ms": round(float(payload["overall"]["policy_ms_per_step"]), 4),
        }
        assert run_summaries[rid]["max_identity_err"] < 1e-5

    # Check optional audit-18 runs if present
    for rid in ("v4_tight_audit18", "v5_econp_audit18"):
        rp = rollout_dir / f"{rid}.json"
        if rp.exists():
            payload = json.loads(rp.read_text(encoding="utf-8"))
            run_summaries[rid] = {
                "policy": payload["policy"],
                "split": payload["split"],
                "mae": round(float(payload["overall"]["mae_vs_zero"]), 6),
                "max_identity_err": float(payload["overall"]["max_identity_err"]),
                "pol_ms": round(float(payload["overall"]["policy_ms_per_step"]), 4),
            }
            assert run_summaries[rid]["max_identity_err"] < 1e-5

    # 5. Clean repo root check (no stray submission.parquet)
    stray = [p.name for p in (REPO_ROOT / "submission.parquet", REPO_ROOT / "data" / "raw" / "submission.parquet") if p.exists()]
    assert not stray, f"Stray submission.parquet found: {stray}"

    return {
        "verdict": "PASS",
        "code_hash": cur_hash,
        "folds_total": int(len(folds)),
        "bundle_checks": bundle_checks,
        "stress_slotA": stress_a,
        "stress_slotB": stress_b,
        "runs": run_summaries,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only Phase 5 pre-submission audit.")
    ap.add_argument("--write-report", action="store_true", help="Opt-in: write reports/pre_submission_audit/audit_summary.json")
    args = ap.parse_args()

    res = run_audit()
    if args.write_report:
        out_path = REPO_ROOT / "reports" / "pre_submission_audit" / "audit_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
