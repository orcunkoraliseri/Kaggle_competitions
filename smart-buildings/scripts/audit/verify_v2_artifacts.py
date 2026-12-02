"""Version 2 hardened artifact, bundle byte/CRC parity, ledger, and stress audit."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import subprocess
import sys
import zlib
from typing import Any

import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.cv import FOLDS_PATH, load_folds
from sb_ctrl.experiment import EXPERIMENT_LOG_PATH, compute_sb_ctrl_hash
from sb_ctrl.io import SB_ROOT, assert_no_smart_buildings_import, stress_test_policy_topology
from sb_ctrl.policies import get_policy_registry

FORBIDDEN_NET_IMPORTS = {"urllib", "requests", "http", "httpx", "aiohttp", "socket", "subprocess"}
IMMUTABLE_MANIFEST_PATH = REPO_ROOT / "reports" / "v2_immutable_sha256_manifest.json"
PROMOTION_DECISIONS = {"FINAL_CANDIDATE", "PROMOTED", "CONFIRMED", "SLOT_A", "SLOT_B"}
PROMOTION_PREFIXES = ("v6_m4_", "v6_slot", "v6_s1_", "v6_s2_", "v6_s3_", "v6_conf", "v6_audit")
CRITICAL_SB_FILES = (
    "smart_control/simulator/boiler.py",
    "smart_control/simulator/air_handler.py",
    "smart_control/simulator/vav.py",
    "smart_control/simulator/air_source_heat_pump.py",
    "smart_control/reward/setpoint_energy_carbon_regret.py",
)


def _extract_bundle_from_code(src_text: str, origin: str, *, require_bundle: bool = True) -> dict[str, str]:
    tree = ast.parse(src_text, filename=origin)
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module.split(".")[0])

    bad_net = sorted(set(imports) & FORBIDDEN_NET_IMPORTS)
    bad_sb = [m for m in set(imports) if m == "smart_buildings"]
    assert not bad_net, f"Forbidden network/subprocess import in {origin}: {bad_net}"
    assert not bad_sb, f"Forbidden smart_buildings import in {origin}: {bad_sb}"

    if not require_bundle:
        return {}

    bundle_dict: dict[str, str] | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "BUNDLE_FILES":
                    bundle_dict = ast.literal_eval(node.value)
    assert isinstance(bundle_dict, dict) and len(bundle_dict) >= 7, f"Invalid BUNDLE_FILES in {origin}"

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
    return {str(k): str(v) for k, v in bundle_dict.items()}


def verify_submission_pair(py_path: pathlib.Path, ipynb_path: pathlib.Path, expected_hash: str) -> dict[str, Any]:
    assert py_path.exists() and ipynb_path.exists(), f"Missing submission pair: {py_path} / {ipynb_path}"
    py_text = py_path.read_text(encoding="utf-8")
    assert expected_hash in py_text, f"Expected code_hash {expected_hash} missing in {py_path}"
    py_bundle = _extract_bundle_from_code(py_text, str(py_path))

    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 3
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 2, f"Expected >=2 code cells in {ipynb_path}"
    cell1_src = "".join(code_cells[0].get("source", []))
    cell2_src = "".join(code_cells[1].get("source", []))
    nb_bundle = _extract_bundle_from_code(cell1_src, f"{ipynb_path}:cell1", require_bundle=True)
    _extract_bundle_from_code(cell2_src, f"{ipynb_path}:cell2", require_bundle=False)
    assert expected_hash in cell1_src and expected_hash in cell2_src, f"Hash mismatch in {ipynb_path}"

    # Byte-exact and CRC32 verification against src/sb_ctrl/
    pkg_dir = SRC_DIR / "sb_ctrl"
    assert set(py_bundle.keys()) == set(nb_bundle.keys()), ".py and .ipynb BUNDLE_FILES keys differ"
    crc_map: dict[str, str] = {}
    for rel, src_text in py_bundle.items():
        disk_text = (pkg_dir / rel).read_text(encoding="utf-8")
        assert src_text == disk_text, f"Byte diff between {py_path.name}:{rel} and src/sb_ctrl/{rel}"
        assert nb_bundle[rel] == disk_text, f"Byte diff between {ipynb_path.name}:{rel} and src/sb_ctrl/{rel}"
        crc_map[rel] = f"{zlib.crc32(src_text.encode('utf-8')) & 0xffffffff:08x}"

    return {
        "py": py_path.name,
        "ipynb": ipynb_path.name,
        "modules": len(py_bundle),
        "byte_exact_src_match": True,
        "ipynb_bundle_exact": True,
        "offline_ast_pass": True,
        "crc32": crc_map,
    }


def _verify_immutable_manifest() -> dict[str, Any]:
    assert IMMUTABLE_MANIFEST_PATH.exists(), f"Missing immutable SHA-256 manifest: {IMMUTABLE_MANIFEST_PATH}"
    manifest: dict[str, str] = json.loads(IMMUTABLE_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest) >= 100, f"Immutable manifest unexpectedly small: {len(manifest)}"
    mismatches: list[str] = []
    for rel, expected_sha in manifest.items():
        p = REPO_ROOT / rel
        if not p.exists():
            mismatches.append(f"MISSING:{rel}")
            continue
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            mismatches.append(f"SHA_DIFF:{rel}:{actual_sha[:12]}!={expected_sha[:12]}")
    assert not mismatches, f"Immutable file integrity violation: {mismatches[:10]}"
    return {
        "manifest_path": str(IMMUTABLE_MANIFEST_PATH.relative_to(REPO_ROOT).as_posix()),
        "files_verified": len(manifest),
        "all_sha256_exact": True,
    }


def _check_sb_git_clean() -> tuple[bool, list[str]]:
    out = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "."],
        cwd=str(REPO_ROOT),
        text=True,
        timeout=5,
    )
    dirty_lines = [line for line in out.splitlines() if line.strip()]
    return len(dirty_lines) == 0, dirty_lines


def run_v2_audit(
    *,
    candidates: list[tuple[str, pathlib.Path, pathlib.Path]] | None = None,
    require_bundle: bool = False,
    require_clean_git: bool = False,
) -> dict[str, Any]:
    cur_hash = compute_sb_ctrl_hash()
    folds = load_folds(FOLDS_PATH, include_locked=True)
    assert len(folds) == 48

    # 1. Cryptographic SHA-256 manifest check over V1 locked files, kaggle_push/, folds.csv, V1 src, data/raw
    manifest_res = _verify_immutable_manifest()
    for rel in CRITICAL_SB_FILES:
        p = SB_ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing raw simulator file: {p}"

    # 2. Isolate AST check across all Kaggle-bundled sb_ctrl modules
    bundle_paths = [
        SRC_DIR / "sb_ctrl" / "__init__.py",
        SRC_DIR / "sb_ctrl" / "topology.py",
        SRC_DIR / "sb_ctrl" / "observer.py",
        SRC_DIR / "sb_ctrl" / "observer_v2.py",
        *sorted((SRC_DIR / "sb_ctrl" / "policies").glob("*.py")),
    ]
    for py_file in bundle_paths:
        assert_no_smart_buildings_import(py_file)

    # 3. Verify V1 locked files exist cleanly + check any passed V2 bundles
    sub_dir = REPO_ROOT / "submissions"
    for v1_name in ("sub_final_slotA_v4_tight", "sub_final_slotB_v5_econp"):
        assert (sub_dir / f"{v1_name}.py").exists()
        assert (sub_dir / f"{v1_name}.ipynb").exists()

    bundle_checks: list[dict[str, Any]] = []
    if candidates:
        for _key, py_p, nb_p in candidates:
            bundle_checks.append(verify_submission_pair(py_p, nb_p, cur_hash))
    if require_bundle:
        assert len(bundle_checks) >= 1, "--require-bundle passed but no --v2-bundle was verified"

    # 4. Ledger hash consistency for V2 runs (`v6_*`) — strict assertion on promotion / M4 / holdout rows
    ledger = pd.read_csv(EXPERIMENT_LOG_PATH, dtype={"run_id": str})
    v2_rows = ledger[ledger["run_id"].astype(str).str.startswith("v6_")]
    is_promo = (
        v2_rows["run_id"].astype(str).str.startswith(PROMOTION_PREFIXES)
        | v2_rows["split"].astype(str).isin(["conf", "audit"])
        | v2_rows["decision"].astype(str).isin(PROMOTION_DECISIONS)
    )
    promo_rows = v2_rows[is_promo]
    promo_mismatched = promo_rows[promo_rows["code_hash"].astype(str) != cur_hash]["run_id"].tolist()
    assert not promo_mismatched, f"Promotion/M4/holdout ledger hash mismatch: {promo_mismatched}"
    hist_mismatched = v2_rows[~is_promo & (v2_rows["code_hash"].astype(str) != cur_hash)]["run_id"].tolist()

    # 5. Latency & topology stress check on registered v6 policies (when present)
    reg = get_policy_registry()
    stress_results: dict[str, Any] = {}
    for key in ("v6_switched_mpc", "v6_deepsets_dagger"):
        if key in reg:
            stress_results[key] = stress_test_policy_topology(reg[key], max_active_ms=5.0)
            assert stress_results[key]["k12_v120_active_ms_per_step"] <= 2.5

    stray = [p.name for p in (REPO_ROOT / "submission.parquet", REPO_ROOT / "data" / "raw" / "submission.parquet") if p.exists()]
    assert not stray, f"Stray submission.parquet found: {stray}"

    sb_git_clean, sb_dirty = _check_sb_git_clean()
    if require_clean_git:
        assert sb_git_clean, f"smart-buildings/ git tree is dirty: {sb_dirty[:10]}"

    return {
        "verdict": "PASS",
        "code_hash": cur_hash,
        "sb_git_clean": sb_git_clean,
        "folds_total": int(len(folds)),
        "immutable_manifest": manifest_res,
        "raw_files_verified": len(CRITICAL_SB_FILES),
        "bundle_checks": bundle_checks,
        "v2_ledger_rows": int(len(v2_rows)),
        "v2_promotion_rows_verified": int(len(promo_rows)),
        "v2_promotion_hash_mismatches": promo_mismatched,
        "v2_ledger_historical_prelock_runs": hist_mismatched,
        "stress": stress_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Hardened Version 2 submission & artifact audit.")
    ap.add_argument("--v2-bundle", action="append", default=[], help="Optional submission basename under submissions/")
    ap.add_argument("--require-bundle", action="store_true", help="Fail unless >= 1 --v2-bundle is passed and verified.")
    ap.add_argument("--require-clean-git", action="store_true", help="Fail if smart-buildings/ has uncommitted changes.")
    ap.add_argument("--write-report", action="store_true")
    args = ap.parse_args()

    sub_dir = REPO_ROOT / "submissions"
    cands = [("cli", sub_dir / f"{b}.py", sub_dir / f"{b}.ipynb") for b in args.v2_bundle]
    res = run_v2_audit(
        candidates=cands or None,
        require_bundle=args.require_bundle,
        require_clean_git=args.require_clean_git,
    )
    if args.write_report:
        out = REPO_ROOT / "reports" / "v2_audit_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
