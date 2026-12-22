"""Build `balanced-30` and the V8 diagnostic manifest.

`balanced-30` = the 15 `tune` scenarios (2 people per room, used in place) plus a
copy of each with 1 person per room. Never edits `data/raw/`, never touches a
holdout bank.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import sys
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl_v7 import compute_v7_hash  # noqa: E402
from scripts.v4_stage4a.scenarios import (  # noqa: E402
    _read_fold_csv,
    assert_scenarios_safe,
)
from scripts.v8.v8_candidate import (  # noqa: E402
    ARMS,
    EXPECTED_V7_HASH,
    compute_v8_diag_hash,
)

TWIN_ROOT = pathlib.Path("data/generated/v8_balanced30/c1")
OUT_DIR = pathlib.Path("reports/v8_diag")
# Slowest buildings first, so the job array does not end on a long task.
BUILDING_ORDER = ("building_train_2", "building_train_5", "building_train_8")
PROTOCOL = "v8_balanced30_diagnostic"

# Pre-declared before any run. Source: Section 4 of
# V8_POST_V7_LB_IMP_REVIEW_CLAUDE_OPUS_5_6.md and the manager-prompt handoff.
STOP_RULES: dict[str, Any] = {
    "rule1": "Every detector or notebook run used all V4_CLEAN_COLD_PARAMS.",
    "rule2": {
        "arm": "V7_Detector",
        "versus": "V7a_Base",
        "min_pooled_gain_pct": 1.5,
        "min_wins": 26,
    },
    "rule3": {"arm": "V7_Detector", "max_afternoon_comfort_share_pct": 1.0},
    "rule4": {
        "arm": "V7_Detector",
        "min_person_to_noise": 5.0,
        "max_scenarios_below": 3,
        "max_spike_share_pct": 5.0,
        # The source says only "spikes above 5%". Both readings are reported. If
        # they disagree the verdict is OWNER_DECISION, because one local run seen
        # before launch (V7_Detector, one-person Fairbanks, building 8) had 5.8%.
        "spike_readings": ["all readings pooled", "every single scenario"],
    },
    "rule5": {
        "arm": "V8_DetFlush",
        "versus": "V7_Detector",
        "applies_where": "V7_Detector spent >= 12 steps on night cooling",
        "min_mean_gain_pct": 1.0,
        "max_any_scenario_worse_pct": 0.3,
        "on_fail": "drop night cooling and continue with V8_DetWait",
    },
    "rule6_deadline_utc": "2026-12-24T23:59:00Z",
    "candidate_if_rule5_passes": "V8_Full",
    "candidate_if_rule5_fails": "V8_DetWait",
}


def _sha(path: pathlib.Path) -> str:
    """SHA-256 of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replace_once(text: str, pattern: str, new: str, where: pathlib.Path) -> str:
    """Replace exactly one line, or fail loudly."""
    out, n = re.subn(pattern, new, text, flags=re.MULTILINE)
    if n != 1:
        raise ValueError(f"expected exactly 1 match for {pattern!r} in {where}, got {n}")
    return out


def build_twin(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Copy one scenario and change people per room from 2 to 1.

    Args:
        src: Original scenario directory (read only).
        dst: Destination directory for the one-person copy.
    """
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("floor_plan.npy", "zone_map.npy"):
        shutil.copyfile(src / name, dst / name)
    gin = _replace_once(
        (src / "config.gin").read_text(encoding="utf-8"),
        r"^work_occupancy = 2$",
        "work_occupancy = 1",
        src / "config.gin",
    )
    (dst / "config.gin").write_text(gin, encoding="utf-8")
    meta = _replace_once(
        (src / "config.yaml").read_text(encoding="utf-8"),
        r"^  occupants_per_zone: 2$",
        "  occupants_per_zone: 1",
        src / "config.yaml",
    )
    (dst / "config.yaml").write_text(meta, encoding="utf-8")


def load_balanced30(write: bool) -> list[dict[str, Any]]:
    """Return the 30 scenario records, building the one-person copies if asked.

    Args:
        write: Whether to (re)create the one-person copies on disk.

    Returns:
        Scenario records, slowest building first.
    """
    tune = [
        r
        for r in _read_fold_csv(REPO_ROOT / "reports/folds.csv")
        if r["tier"] == "tune"
    ]
    if len(tune) != 15:
        raise ValueError(f"expected 15 tune scenarios, got {len(tune)}")
    tune.sort(key=lambda r: (BUILDING_ORDER.index(r["building"]), r["scenario_id"]))
    out: list[dict[str, Any]] = []
    for rec in tune:
        base = str(rec["scenario_id"])
        src = REPO_ROOT / str(rec["scenario_dir"])
        if not re.search(
            r"^work_occupancy = 2$",
            (src / "config.gin").read_text(encoding="utf-8"),
            re.MULTILINE,
        ):
            raise ValueError(f"{base} is not a two-person scenario")
        twin = TWIN_ROOT / base
        if write:
            build_twin(src, REPO_ROOT / twin)
        for people, sdir in ((2, str(rec["scenario_dir"])), (1, twin.as_posix())):
            out.append(
                {
                    "scenario_id": f"c{people}/{base}",
                    "base_id": base,
                    "building": rec["building"],
                    "people_per_room": people,
                    "tier": "tune",
                    "is_locked": False,
                    "scenario_dir": sdir,
                }
            )
    assert_scenarios_safe(out)
    return out


def simulator_hash() -> str:
    """Fingerprint of the simulator's Python source (Mac and cluster must match)."""
    root = REPO_ROOT / "data/raw/smart_buildings"
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py"), key=lambda q: q.relative_to(root).as_posix()):
        h.update(p.relative_to(root).as_posix().encode() + b"\x00")
        h.update(p.read_bytes() + b"\x00")
    return h.hexdigest()[:16]


def main() -> None:
    """Build the copies and write `reports/v8_diag/manifest.json`."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=8640)
    args = ap.parse_args()

    if compute_v7_hash() != EXPECTED_V7_HASH:
        raise RuntimeError("frozen V7 package has changed")
    scens = load_balanced30(write=True)
    tasks = [
        {"task_index": 0, "arm": arm, "scenario": s} for s in scens for arm in ARMS
    ]
    tasks.sort(key=lambda t: BUILDING_ORDER.index(t["scenario"]["building"]))
    for i, t in enumerate(tasks):
        t["task_index"] = i

    files: dict[str, str] = {}
    code = [
        "scripts/v5/e1_public_ref/optsplitv4_extracted.py",
        "src/sb_ctrl/io.py",
        "scripts/v4_stage4a/scenarios.py",
        *(f"scripts/v8/{n}" for n in (
            "v8_candidate.py", "build_balanced30.py",
            "run_v8_diag_task.py", "summarize_v8_diag.py",
        )),
    ]
    for rel in code:
        files[rel] = _sha(REPO_ROOT / rel)
    for s in scens:
        for name in ("config.gin", "config.yaml", "floor_plan.npy", "zone_map.npy"):
            rel = f"{s['scenario_dir']}/{name}"
            files[rel] = _sha(REPO_ROOT / rel)

    manifest = {
        "protocol": PROTOCOL,
        "steps": args.steps,
        "v7_hash": EXPECTED_V7_HASH,
        "v8_diag_hash": compute_v8_diag_hash(),
        "simulator_hash": simulator_hash(),
        "arms": ARMS,
        "stop_rules": STOP_RULES,
        "n_scenarios": len(scens),
        "n_tasks": len(tasks),
        "files_sha256": files,
        "tasks": tasks,
    }
    out = REPO_ROOT / OUT_DIR
    atomic_write_json(out / "manifest.json", manifest)
    (out / "task_count.txt").write_text(f"{len(tasks)}\n", encoding="utf-8")
    print(
        f"balanced-30 ready: {len(scens)} scenarios x {len(ARMS)} arms = "
        f"{len(tasks)} tasks, v8_diag_hash={manifest['v8_diag_hash']}, "
        f"simulator_hash={manifest['simulator_hash']}"
    )


if __name__ == "__main__":
    main()
