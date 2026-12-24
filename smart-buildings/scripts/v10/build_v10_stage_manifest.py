"""Write the locked task list for V10 Stage 10A (dev) or 10B (unseen bank).

10A runs V10 on 74 development scenarios and V10 with its fixes off on 5; V7 and V9
come from saved runs. 10B runs V7, V9 and V10 in one task on one node. If V10 is
closed, 10B runs V7 and V9 only. Rules: `reports/v10_preregistration.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import pathlib
import sys
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl_v9 import compute_v9_hash  # noqa: E402
from scripts.v4_stage4a.scenarios import _read_fold_csv  # noqa: E402
from scripts.v8.build_balanced30 import simulator_hash  # noqa: E402
from scripts.v9.build_v9_stage_manifest import (  # noqa: E402
    SAME_CODE_IDS,
    _record,
    stage9a_scenarios,
    stage9b_scenarios,
)

PROTOCOL: dict[str, str] = {"10a": "v10_stage10a_dev", "10b": "v10_stage10b_holdout"}
OUT_DIR: dict[str, str] = {
    "10a": "reports/v10_stage10a",
    "10b": "reports/holdout/v10_stage10b",
}
V9_HASH: str = "472ff455d94cce8a"
SIM_HASH: str = "ae56f298b71dca1d"
BANK_SHA: str = "17cc73ace17fe614908adbebca4f154d59838b69d74c3ce7ff6d36a9aaa0092f"
CODE_FILES: tuple[str, ...] = (
    "reports/v10_preregistration.md",
    "src/sb_ctrl/io.py",
    "scripts/v8/run_v8_diag_task.py",
    "scripts/v9/run_v9_stage_task.py",
    "scripts/v10/build_v10_stage_manifest.py",
    "scripts/v10/run_v10_stage_task.py",
    "scripts/v10/summarize_v10_stage.py",
)


def _sha(path: pathlib.Path) -> str:
    """Return hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def v10_hash() -> str:
    """Fingerprint of the V10 package. Fails if the package is not built yet."""
    return str(importlib.import_module("sb_ctrl_v10").compute_v10_hash())


def stage10b_scenarios() -> list[dict[str, Any]]:
    """Return `fresh_v10-24`, checked file by file against its locked manifest."""
    bank = json.loads(
        (REPO_ROOT / "reports/fresh_v10_holdout_sha256.json").read_text("utf-8")
    )
    folds = REPO_ROOT / "reports/fresh_v10_holdout_folds.csv"
    if bank["bank_sha256"] != BANK_SHA or _sha(folds) != bank["folds_csv_sha256"]:
        raise RuntimeError("fresh_v10 differs from the pre-registered bank")
    people = {}
    for s in bank["scenarios"]:
        people[s["scenario_id"]] = s["people_per_room"]
        root = REPO_ROOT / "data/generated/fresh_v10_holdout" / s["scenario_id"]
        for name, sha in s["file_sha256"].items():
            if _sha(root / name) != sha:
                raise RuntimeError(f"fresh_v10 file changed: {root / name}")
    out = [
        _record({**r, "people_per_room": people[r["scenario_id"]]}, "fresh10")
        for r in _read_fold_csv(folds)
    ]
    if len(out) != 24:
        raise ValueError(f"expected 24 scenarios, got {len(out)}")
    return out


def main() -> None:
    """Write `manifest.json` for one stage."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=tuple(PROTOCOL), required=True)
    ap.add_argument(
        "--v9-only", action="store_true", help="10B after V10 was closed or never built"
    )
    args = ap.parse_args()
    if compute_v9_hash() != V9_HASH or simulator_hash() != SIM_HASH:
        raise RuntimeError("V9 or the simulator differs from the locked versions")

    v10 = None if args.v9_only else v10_hash()
    if args.stage == "10a":
        if args.v9_only:
            raise ValueError("Stage 10A judges V10 only")
        scens = stage9a_scenarios() + stage9b_scenarios()
        if len(scens) != 74:
            raise ValueError(f"expected 74 scenarios, got {len(scens)}")
    else:
        if not args.v9_only:
            path = REPO_ROOT / OUT_DIR["10a"] / "summary.json"
            done = json.loads(path.read_text("utf-8"))
            if done["verdict"] != "PASS" or done["v10_hash"] != v10:
                raise RuntimeError("Stage 10A has not passed for this V10")
        scens = stage10b_scenarios()

    scens.sort(
        key=lambda s: (
            -(REPO_ROOT / s["scenario_dir"] / "floor_plan.npy").stat().st_size,
            s["scenario_id"],
        )
    )
    tasks = []
    for i, s in enumerate(scens):
        if args.stage == "10a":
            arms = ["V10"] + ["V10_off"] * (s["scenario_id"] in SAME_CODE_IDS)
        else:
            arms = ["V7a", "V9"] + ["V10"] * (not args.v9_only)
        tasks.append({"task_index": i, "arms": arms, "scenario": s})

    files = {rel: _sha(REPO_ROOT / rel) for rel in CODE_FILES}
    for s in scens:
        for name in ("config.gin", "floor_plan.npy", "zone_map.npy"):
            path = REPO_ROOT / s["scenario_dir"] / name
            if path.exists():
                files[f"{s['scenario_dir']}/{name}"] = _sha(path)
    out = REPO_ROOT / OUT_DIR[args.stage]
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        out / "manifest.json",
        {
            "protocol": PROTOCOL[args.stage],
            "stage": args.stage,
            "steps": 8640,
            "v9_hash": V9_HASH,
            "v10_hash": v10,
            "simulator_hash": SIM_HASH,
            "same_code_ids": list(SAME_CODE_IDS) if args.stage == "10a" else [],
            "n_tasks": len(tasks),
            "files_sha256": files,
            "tasks": tasks,
        },
    )
    print(f"stage {args.stage}: {len(tasks)} tasks, V10={v10}")


if __name__ == "__main__":
    main()
