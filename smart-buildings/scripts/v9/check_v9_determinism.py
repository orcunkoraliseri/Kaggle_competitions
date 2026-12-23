"""Run a 3-day cooling episode (`singapore_4`, 864 steps) to verify determinism.

Runs both `V7a` and `V9` on the current compute node and writes one JSON record
tagged with hostname, CPU model, `OPENBLAS_CORETYPE`, and exact `mae` values.
"""

from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import argparse
import pathlib
import platform
import sys

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl_v9 import compute_v9_hash  # noqa: E402
from scripts.v9.run_v9_stage_task import detect_cpu_model, run_episode  # noqa: E402

SCEN: dict[str, object] = {
    "scenario_id": "c2/building_train_5/singapore_4",
    "building": "building_train_5",
    "group": "balanced30",
    "people_per_room": 2,
    "strip_floor_plan": False,
    "scenario_dir": (
        "data/raw/smart_buildings/training_scenarios/building_train_5/singapore_4"
    ),
}


def main() -> None:
    """Run the 3-day cooling determinism check and save one JSON per replica."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--steps", type=int, default=864)
    args = ap.parse_args()

    r7 = run_episode("V7a", SCEN, args.steps)
    r9 = run_episode("V9", SCEN, args.steps)
    rec = {
        "tag": args.tag,
        "node": platform.node().split(".")[0],
        "cpu_model": detect_cpu_model(),
        "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE", ""),
        "steps": args.steps,
        "v9_hash": compute_v9_hash(),
        "mae_v7": r7["mae"],
        "mae_v9": r9["mae"],
        "ms_v7": r7["policy_ms_mean"],
        "ms_v9": r9["policy_ms_mean"],
        "wall_v7": r7["wall_s"],
        "wall_v9": r9["wall_s"],
        "swallowed_errors": r9["swallowed_sensor_errors"],
        "sensor_failures": r9["sensor_failures"],
        "releases_v9": r9["releases"]["released_room_steps"],
    }
    atomic_write_json(args.out_dir / f"{args.tag}.json", rec)
    print(
        f"DET {args.tag} node={rec['node']} cpu={rec['cpu_model']!r} "
        f"v7={rec['mae_v7']:.15f} v9={rec['mae_v9']:.15f} "
        f"ms={rec['ms_v7']:.2f}/{rec['ms_v9']:.2f} "
        f"wall={rec['wall_v7']:.1f}/{rec['wall_v9']:.1f}s "
        f"rel={rec['releases_v9']}"
    )


if __name__ == "__main__":
    main()
