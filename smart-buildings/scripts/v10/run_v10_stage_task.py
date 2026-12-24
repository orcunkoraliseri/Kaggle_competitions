"""Run one Stage 10A or 10B task: every arm of one scenario on one node."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.v9 import run_v9_stage_task as base  # noqa: E402  (pins math threads)
from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl_v9 import compute_v9_hash, release_sensor_v9  # noqa: E402
from scripts.v8 import run_v8_diag_task as diag  # noqa: E402
from scripts.v8.build_balanced30 import simulator_hash  # noqa: E402
from scripts.v10.build_v10_stage_manifest import PROTOCOL, v10_hash  # noqa: E402

_V9_FACTORY = base.make_policy


def make_policy(arm: str, meta: dict[str, Any], spec: Any) -> Any:
    """Build V7, V9, V10, or V10 with its fixes off (which must equal V9)."""
    if arm in ("V7a", "V9"):
        return _V9_FACTORY(arm, meta, spec)
    from sb_ctrl_v10 import SwitchedMPCV14Policy

    return SwitchedMPCV14Policy(meta, spec, enable_fixes=arm == "V10")


def run(arm: str, scen: dict[str, Any], steps: int) -> dict[str, Any]:
    """Run one arm through the V9 episode loop and return its record."""
    held: dict[str, Any] = {}

    def factory(_label: str, meta: dict[str, Any], spec: Any) -> Any:
        held["policy"] = make_policy(arm, meta, spec)
        return held["policy"]

    # The signal log must wrap the detector class this arm really calls.
    diag.notebook = release_sensor_v9
    if arm == "V10":
        import sb_ctrl_v10

        diag.notebook = getattr(sb_ctrl_v10, "signal_log_target", release_sensor_v9)
    base.make_policy = factory
    # The loop records release telemetry only under the label "V9".
    rec = base.run_episode("V7a" if arm == "V7a" else "V9", scen, steps)
    rec["arm"] = arm
    policy = held["policy"]
    rec["early_latches"] = int(getattr(policy.lead_tuner, "early_latches", 0))
    rec["nights_deep"] = int(getattr(policy.solver, "nights_deep", 0))
    return rec


def main() -> None:
    """Run all arms of the manifest task named on the command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--task-index", type=int, required=True)
    ap.add_argument("--steps", type=int, default=None, help="shorter smoke test")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--open-holdout", action="store_true", help="required for 10B")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    stage = manifest["stage"]
    if manifest["protocol"] != PROTOCOL[stage]:
        raise ValueError(f"unexpected protocol {manifest['protocol']!r}")
    steps = int(args.steps or manifest["steps"])
    if stage == "10b":
        if not args.open_holdout:
            raise RuntimeError("fresh_v10-24 is unseen: pass --open-holdout")
        if steps != manifest["steps"]:
            raise RuntimeError("the unseen bank is opened once, at full length only")

    drift = diag.file_drift(manifest)
    if compute_v9_hash() != manifest["v9_hash"]:
        drift.append("src/sb_ctrl_v9")
    if manifest["v10_hash"] is not None and v10_hash() != manifest["v10_hash"]:
        drift.append("src/sb_ctrl_v10")
    if simulator_hash() != manifest["simulator_hash"]:
        drift.append("simulator source")
    if drift:
        raise RuntimeError(f"files differ from the locked manifest: {drift[:6]}")

    keys = ("v9_hash", "v10_hash", "simulator_hash")
    task = manifest["tasks"][args.task_index]
    scen = task["scenario"]
    out_dir = args.out_dir or args.manifest.resolve().parent / "cache"
    for arm in task["arms"]:
        out = out_dir / arm / f"{scen['scenario_id'].replace('/', '__')}.json"
        if out.exists():
            old = json.loads(out.read_text(encoding="utf-8"))
            if old["num_steps"] == steps and all(old[k] == manifest[k] for k in keys):
                print(f"SKIP {arm} {scen['scenario_id']} already done")
                continue
        rec = run(arm, scen, steps)
        rec.update(stage=stage, **{k: manifest[k] for k in keys})
        atomic_write_json(out, rec)
        print(
            f"DONE {arm:7s} {rec['scenario_id']} node={rec['node']} "
            f"steps={rec['num_steps']} mae={rec['mae']:.10f} "
            f"worst={rec['worst_occupied_k']:.2f}K faults={rec['sensor_failures']} "
            f"ms={rec['policy_ms_mean']:.2f} wall={rec['wall_s']}s"
        )


if __name__ == "__main__":
    main()
