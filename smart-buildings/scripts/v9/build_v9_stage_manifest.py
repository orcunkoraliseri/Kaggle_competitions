"""Write the locked task list for V9 Stage 9A (dev) or Stage 9B (holdout).

Rules: `reports/v9_preregistration.md`. Stage 9B is refused until Stage 9A has a
saved 6/6 PASS for the exact same `V9_HASH`. Both arms of each scenario run in
the same Slurm task on the same `speed1` node.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl_v7 import compute_v7_hash  # noqa: E402
from sb_ctrl_v9 import EXPECTED_V7_HASH, compute_v9_hash  # noqa: E402
from scripts.v4_stage4a.scenarios import (  # noqa: E402
    _read_fold_csv,
    assert_scenarios_safe,
    load_stage4a_scenarios,
)
from scripts.v8.build_balanced30 import load_balanced30, simulator_hash  # noqa: E402

PROTOCOL: dict[str, str] = {
    "9a": "v9_stage9a_dev",
    "9b": "v9_stage9b_holdout",
}
OUT_DIR: dict[str, str] = {
    "9a": "reports/v9_stage9a",
    "9b": "reports/holdout/v9_stage9b",
}
SAME_CODE_IDS: tuple[str, ...] = (
    "c1/building_train_5/singapore_4",
    "c2/building_train_5/singapore_4",
    "c1/building_train_8/phoenix_4",
    "c1/building_train_8/fairbanks_8",
    "v2_stress/v2_light_steel_minn",
)
CODE_FILES: tuple[str, ...] = (
    "reports/v9_preregistration.md",
    "src/sb_ctrl/io.py",
    "scripts/v4_stage4a/scenarios.py",
    "scripts/v5/e1_public_ref/optsplitv4_extracted.py",
    "scripts/v8/build_balanced30.py",
    "scripts/v8/run_v8_diag_task.py",
    "scripts/v9/build_v9_stage_manifest.py",
    "scripts/v9/run_v9_stage_task.py",
    "scripts/v9/summarize_v9_stage.py",
)


def _sha(path: pathlib.Path) -> str:
    """Return hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(row: dict[str, Any], group: str, **extra: Any) -> dict[str, Any]:
    """Build a uniform scenario record for Stage 9A or 9B."""
    return {
        "scenario_id": row["scenario_id"],
        "building": row["building"],
        "tier": row["tier"],
        "is_locked": row["is_locked"],
        "scenario_dir": row["scenario_dir"],
        "group": group,
        "people_per_room": row.get("people_per_room"),
        "strip_floor_plan": False,
        **extra,
    }


def stage9a_scenarios() -> list[dict[str, Any]]:
    """Return `balanced-30`, `stress-14`, and `nofp-6` (50 dev scenarios)."""
    out = [_record(r, "balanced30") for r in load_balanced30(write=False)]
    out += [
        _record(r, "stress14")
        for r in load_stage4a_scenarios("dev_29")
        if r["tier"] != "tune"
    ]
    for r in load_stage4a_scenarios("tune_fast_6"):
        blind = _record(r, "nofp6", strip_floor_plan=True)
        blind["scenario_id"] = f"nofp/{r['scenario_id']}"
        out.append(blind)
    counts = [
        sum(s["group"] == g for s in out) for g in ("balanced30", "stress14", "nofp6")
    ]
    if counts != [30, 14, 6]:
        raise ValueError(f"unexpected Stage 9A scenario counts {counts}")
    assert_scenarios_safe(out)
    return out


def stage9b_scenarios() -> list[dict[str, Any]]:
    """Return untouched `fresh_v8-24` verified against its locked SHA-256 bank."""
    bank = json.loads(
        (REPO_ROOT / "reports/fresh_v8_holdout_sha256.json").read_text("utf-8")
    )
    folds = REPO_ROOT / "reports/fresh_v8_holdout_folds.csv"
    if _sha(folds) != bank["folds_csv_sha256"]:
        raise RuntimeError("fresh_v8 fold table differs from the locked bank")
    people = {s["scenario_id"]: s["people_per_room"] for s in bank["scenarios"]}
    for s in bank["scenarios"]:
        for name, sha in s["file_sha256"].items():
            path = (
                REPO_ROOT / "data/generated/fresh_v8_holdout" / s["scenario_id"] / name
            )
            if _sha(path) != sha:
                raise RuntimeError(f"fresh_v8 file changed: {path}")
    out = [
        _record({**r, "people_per_room": people[r["scenario_id"]]}, "fresh24")
        for r in _read_fold_csv(folds)
    ]
    if len(out) != 24:
        raise ValueError(f"unexpected Stage 9B scenario count {len(out)}")
    return out


def main() -> None:
    """Write `manifest.json` and `task_count.txt` for Stage 9A or 9B."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("9a", "9b"), required=True)
    args = ap.parse_args()

    if compute_v7_hash() != EXPECTED_V7_HASH:
        raise RuntimeError("frozen V7 package has changed")
    v9_hash = compute_v9_hash()
    if args.stage == "9a":
        scens = stage9a_scenarios()
    else:
        done = json.loads(
            (REPO_ROOT / OUT_DIR["9a"] / "summary.json").read_text("utf-8")
        )
        if done.get("verdict") != "PASS" or done.get("v9_hash") != v9_hash:
            raise RuntimeError("Stage 9A has not passed for this V9_HASH")
        scens = stage9b_scenarios()

    # Largest buildings first so the array never ends on a single long tail task.
    def size(s: dict[str, Any]) -> int:
        return -(REPO_ROOT / s["scenario_dir"] / "floor_plan.npy").stat().st_size

    scens.sort(key=lambda s: (size(s), s["scenario_id"]))
    tasks: list[dict[str, Any]] = []
    for i, s in enumerate(scens):
        arms = ["V7a", "V9"]
        if args.stage == "9a" and s["scenario_id"] in SAME_CODE_IDS:
            arms.append("V9_off")
        tasks.append({"task_index": i, "arms": arms, "scenario": s})

    files = {rel: _sha(REPO_ROOT / rel) for rel in CODE_FILES}
    for s in scens:
        for path in sorted((REPO_ROOT / s["scenario_dir"]).iterdir()):
            if path.name in ("config.gin", "floor_plan.npy", "zone_map.npy"):
                files[f"{s['scenario_dir']}/{path.name}"] = _sha(path)

    out = REPO_ROOT / OUT_DIR[args.stage]
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        out / "manifest.json",
        {
            "protocol": PROTOCOL[args.stage],
            "stage": args.stage,
            "steps": 8640,
            "v7_hash": EXPECTED_V7_HASH,
            "v9_hash": v9_hash,
            "simulator_hash": simulator_hash(),
            "same_code_ids": list(SAME_CODE_IDS) if args.stage == "9a" else [],
            "n_tasks": len(tasks),
            "files_sha256": files,
            "tasks": tasks,
        },
    )
    (out / "task_count.txt").write_text(f"{len(tasks)}\n", encoding="utf-8")
    n_eps = sum(len(t["arms"]) for t in tasks)
    print(
        f"stage {args.stage}: {len(scens)} scenarios, {len(tasks)} paired tasks "
        f"({n_eps} episodes), V9_HASH={v9_hash}"
    )


if __name__ == "__main__":
    main()
