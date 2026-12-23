"""Write the locked task list for Stage 8A or Stage 8B.

Rules: `reports/v8_preregistration.md`. Stage 8B is refused until Stage 8A has a
saved 5/5 pass for the same `V8_HASH`.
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
from sb_ctrl_v8 import EXPECTED_V7_HASH, compute_v8_hash  # noqa: E402
from scripts.v4_stage4a.scenarios import (  # noqa: E402
    _read_fold_csv,
    assert_scenarios_safe,
    load_stage4a_scenarios,
)
from scripts.v8.build_balanced30 import load_balanced30, simulator_hash  # noqa: E402

PROTOCOL = {"8a": "v8_stage8a_dev", "8b": "v8_stage8b_holdout"}
OUT_DIR = {"8a": "reports/v8_stage8a", "8b": "reports/holdout/v8_stage8b"}
ARMS = ("V7a", "V8")
CODE_FILES = (
    "reports/v8_preregistration.md",
    "src/sb_ctrl/io.py",
    "scripts/v4_stage4a/scenarios.py",
    "scripts/v5/e1_public_ref/optsplitv4_extracted.py",
    "scripts/v8/v8_candidate.py",
    "scripts/v8/build_balanced30.py",
    "scripts/v8/run_v8_diag_task.py",
    "scripts/v8/build_v8_stage_manifest.py",
    "scripts/v8/run_v8_stage_task.py",
    "scripts/v8/summarize_v8_stage.py",
)


def _sha(path: pathlib.Path) -> str:
    """SHA-256 of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(row: dict[str, Any], group: str, **extra: Any) -> dict[str, Any]:
    """Common scenario record for both stages."""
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


def stage8a_scenarios() -> list[dict[str, Any]]:
    """`balanced-30`, the 14 stress scenarios and the 6 without floor plans."""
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
    counts = [sum(s["group"] == g for s in out) for g in ("balanced30", "stress14", "nofp6")]
    if counts != [30, 14, 6]:
        raise ValueError(f"unexpected Stage 8A scenario counts {counts}")
    assert_scenarios_safe(out)
    return out


def stage8b_scenarios() -> list[dict[str, Any]]:
    """`fresh_v8-24` and `pooled-33`, checked against the locked bank."""
    bank = json.loads(
        (REPO_ROOT / "reports/fresh_v8_holdout_sha256.json").read_text("utf-8")
    )
    folds = REPO_ROOT / "reports/fresh_v8_holdout_folds.csv"
    if _sha(folds) != bank["folds_csv_sha256"]:
        raise RuntimeError("fresh_v8 fold table differs from the locked bank")
    people = {s["scenario_id"]: s["people_per_room"] for s in bank["scenarios"]}
    for s in bank["scenarios"]:
        for name, sha in s["file_sha256"].items():
            path = REPO_ROOT / "data/generated/fresh_v8_holdout" / s["scenario_id"] / name
            if _sha(path) != sha:
                raise RuntimeError(f"fresh_v8 file changed: {path}")
    out = [
        _record({**r, "people_per_room": people[r["scenario_id"]]}, "fresh24")
        for r in _read_fold_csv(folds)
    ]
    out += [
        _record(r, "pooled33")
        for r in _read_fold_csv(REPO_ROOT / "reports/folds.csv")
        if r["tier"] in ("conf", "audit")
    ]
    counts = [sum(s["group"] == g for s in out) for g in ("fresh24", "pooled33")]
    if counts != [24, 33]:
        raise ValueError(f"unexpected Stage 8B scenario counts {counts}")
    return out


def main() -> None:
    """Write `manifest.json` and `task_count.txt` for one stage."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("8a", "8b"), required=True)
    args = ap.parse_args()

    if compute_v7_hash() != EXPECTED_V7_HASH:
        raise RuntimeError("frozen V7 package has changed")
    v8_hash = compute_v8_hash()
    if args.stage == "8a":
        scens = stage8a_scenarios()
    else:
        done = json.loads(
            (REPO_ROOT / OUT_DIR["8a"] / "summary.json").read_text("utf-8")
        )
        if done.get("verdict") != "PASS" or done.get("v8_hash") != v8_hash:
            raise RuntimeError("Stage 8A has not passed for this V8_HASH")
        scens = stage8b_scenarios()

    # Biggest buildings first, so the job array does not end on a long task.
    def size(s: dict[str, Any]) -> int:
        return -(REPO_ROOT / s["scenario_dir"] / "floor_plan.npy").stat().st_size

    scens.sort(key=lambda s: (size(s), s["scenario_id"]))
    tasks = [
        {"task_index": i, "arm": arm, "scenario": s}
        for i, (s, arm) in enumerate((s, a) for s in scens for a in ARMS)
    ]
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
            "v8_hash": v8_hash,
            "simulator_hash": simulator_hash(),
            "n_tasks": len(tasks),
            "files_sha256": files,
            "tasks": tasks,
        },
    )
    (out / "task_count.txt").write_text(f"{len(tasks)}\n", encoding="utf-8")
    print(f"stage {args.stage}: {len(scens)} scenarios, {len(tasks)} tasks, V8_HASH={v8_hash}")


if __name__ == "__main__":
    main()
