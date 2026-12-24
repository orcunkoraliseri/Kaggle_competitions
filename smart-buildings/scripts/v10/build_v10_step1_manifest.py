"""Write the locked task list for V10 Step 1 (prove or kill each fix).

One task is one arm on one 30-day scenario. Scenario lists and drop rules come
from `reports/v10_preregistration.md`, section 3.
"""

from __future__ import annotations

import hashlib
import pathlib
import sys
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl_v9 import compute_v9_hash  # noqa: E402
from scripts.v8.build_balanced30 import load_balanced30, simulator_hash  # noqa: E402
from scripts.v9.build_v9_stage_manifest import (  # noqa: E402
    _record,
    stage9b_scenarios,
)
from scripts.v10.v10_candidate import CODE, compute_step1_hash  # noqa: E402

PROTOCOL: str = "v10_step1"
V9_HASH: str = "472ff455d94cce8a"
SIM_HASH: str = "ae56f298b71dca1d"
OUT_DIR: str = "reports/v10_step1"
COLD_ID: str = "building_fresh_v8_4/fairbanks_0108"
REPEAT_IDS: tuple[str, ...] = (
    COLD_ID,
    "c2/building_train_5/singapore_4",
    "c1/building_train_8/fairbanks_8",
    "c2/building_train_8/denver_6",
    "building_fresh_v8_5/phoenix_1015",
)
FIX_A_IDS: tuple[str, ...] = (
    "building_fresh_v8_1/fairbanks_0108",
    COLD_ID,
    "building_fresh_v8_3/denver_0212",
    "building_fresh_v8_6/denver_0212",
    "c1/building_train_2/fairbanks_2",
    "c2/building_train_2/fairbanks_2",
    "c1/building_train_8/fairbanks_8",
    "c2/building_train_8/fairbanks_8",
    "c1/building_train_2/denver_8",
    "c2/building_train_2/denver_8",
)
FIX_B_HOT_IDS: tuple[str, ...] = (
    "c2/building_train_5/atlanta_6",
    "c2/building_train_5/singapore_4",
    "c2/building_train_2/phoenix_6",
    "c2/building_train_2/singapore_1",
    "c2/building_train_8/phoenix_4",
    "c2/building_train_8/singapore_7",
    "building_fresh_v8_4/singapore_0326",
    "building_fresh_v8_6/singapore_0813",
)
CODE_FILES: tuple[str, ...] = (
    "reports/v10_preregistration.md",
    "src/sb_ctrl/io.py",
    "scripts/v8/run_v8_diag_task.py",
    "scripts/v9/run_v9_stage_task.py",
    "scripts/v10/build_v10_step1_manifest.py",
    "scripts/v10/run_v10_step1_task.py",
    "scripts/v10/summarize_v10_step1.py",
    *(f"scripts/v10/{name}" for name in CODE),
)


def _sha(path: pathlib.Path) -> str:
    """Return hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dev54() -> dict[str, dict[str, Any]]:
    """Return `balanced-30` plus the spent `fresh_v8-24`, by scenario id."""
    rows = [_record(r, "balanced30") for r in load_balanced30(write=False)]
    rows += stage9b_scenarios()
    out = {r["scenario_id"]: r for r in rows}
    if len(out) != 54 or any("fresh_v10" in r["scenario_dir"] for r in rows):
        raise ValueError("Step 1 must use exactly the 54 development scenarios")
    return out


def main() -> None:
    """Write `manifest.json`."""
    if compute_v9_hash() != V9_HASH or simulator_hash() != SIM_HASH:
        raise RuntimeError("V9 or the simulator differs from the saved V9 runs")
    scens = dev54()
    two = [s for s, r in scens.items() if r["people_per_room"] == 2]
    if len(two) != 27 or not set(FIX_B_HOT_IDS) <= set(two):
        raise ValueError("unexpected two-person scenarios")

    def big_first(ids: Any) -> list[str]:
        """Largest buildings first, so no long task is left for the end."""
        plan = {
            s: (REPO_ROOT / scens[s]["scenario_dir"] / "floor_plan.npy").stat().st_size
            for s in ids
        }
        return sorted(ids, key=lambda s: (-plan[s], s))

    jobs = [("V7_trace", COLD_ID), ("V7_forced16", COLD_ID)]
    jobs += [("V9_repeat", s) for s in REPEAT_IDS]
    jobs += [("V10_A", s) for s in big_first(FIX_A_IDS)]
    jobs += [("V10_B", s) for s in big_first(two)]
    jobs += [("V10_C", s) for s in big_first(scens)]
    tasks = [
        {"task_index": i, "arm": a, "scenario": scens[s]}
        for i, (a, s) in enumerate(jobs)
    ]

    files = {rel: _sha(REPO_ROOT / rel) for rel in CODE_FILES}
    for r in scens.values():
        for name in ("config.gin", "floor_plan.npy", "zone_map.npy"):
            path = REPO_ROOT / r["scenario_dir"] / name
            if path.exists():
                files[f"{r['scenario_dir']}/{name}"] = _sha(path)
    out = REPO_ROOT / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        out / "manifest.json",
        {
            "protocol": PROTOCOL,
            "steps": 8640,
            "v9_hash": V9_HASH,
            "step1_hash": compute_step1_hash(),
            "simulator_hash": SIM_HASH,
            "n_tasks": len(tasks),
            "files_sha256": files,
            "tasks": tasks,
        },
    )
    print(f"{len(tasks)} tasks, step1_hash={compute_step1_hash()}")


if __name__ == "__main__":
    main()
