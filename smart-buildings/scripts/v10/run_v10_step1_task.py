"""Run one V10 Step 1 task: one arm on one development scenario.

Reuses the V9 stage runner's episode loop, so scores compare directly with the
saved V9 results. The two cold-check arms also save a step-by-step trace.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import types
from typing import Any

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.v9 import run_v9_stage_task as base  # noqa: E402  (pins math threads)
from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl_v9 import compute_v9_hash, release_sensor_v9  # noqa: E402
from scripts.v8 import run_v8_diag_task as diag  # noqa: E402
from scripts.v8.build_balanced30 import simulator_hash  # noqa: E402
from scripts.v10.build_v10_step1_manifest import PROTOCOL  # noqa: E402
from scripts.v10.release_sensor_v10 import BothDeparturesMixin  # noqa: E402
from scripts.v10.v10_candidate import ARMS, compute_step1_hash, make_arm  # noqa: E402

TRACED: tuple[str, ...] = ("V7_trace", "V7_forced16")


def attach_trace(policy: Any) -> dict[str, list[Any]]:
    """Record V7's heating state after every step.

    Args:
        policy: Policy whose `select_action` is wrapped in place.

    Returns:
        Growing lists, one entry per step.
    """
    rows: dict[str, list[Any]] = {}
    inner = policy.select_action

    def select_action(obs: np.ndarray) -> dict[str, np.ndarray]:
        action = inner(obs)
        st, rec, tuner = policy._last_st, policy.observer.applied[-1], policy.lead_tuner
        for key, value in (
            ("hour", st.cont_hour),
            ("dow", st.dow),
            ("occupied", st.cm_now),
            ("wait_h", st.hours_to_start),
            ("t_out", st.t_out_mean),
            ("t_air", st.t_air_obs.astype(np.float32)),
            ("latched", tuner.ahu_preheat_latched.copy()),
            ("lead_scale", tuner.ahu_lead_scales.max()),
            ("coil_w", rec.coil_w.astype(np.float32)),
            ("conductance", rec.conductance.astype(np.float32)),
            ("supply", rec.supply_temp.astype(np.float32)),
            ("q_max", st.q_max.astype(np.float32)),
            ("t_hw", st.t_hw_obs),
            ("dp_bar", rec.dp_bar),
            ("max_valve", rec.max_reheat),
        ):
            rows.setdefault(key, []).append(value)
        return action

    policy.select_action = select_action
    return rows


def run(arm: str, scen: dict[str, Any], steps: int) -> tuple[dict[str, Any], Any, Any]:
    """Run one arm through the V9 episode loop.

    Args:
        arm: Key of `ARMS`.
        scen: Scenario record from the manifest.
        steps: Number of 5-minute steps.

    Returns:
        `(record, policy, trace)`; `trace` is `None` for untraced arms.
    """
    held: dict[str, Any] = {"trace": None}

    def make_policy(_label: str, meta: dict[str, Any], spec: Any) -> Any:
        policy = make_arm(arm, meta, spec)
        held["policy"] = policy
        if arm in TRACED:
            held["trace"] = attach_trace(policy)
        return policy

    # Fix B overrides the method the signal log wraps, so point the log at it.
    diag.notebook = (
        types.SimpleNamespace(ExactDPMixin=BothDeparturesMixin)
        if ARMS[arm].get("both_departures")
        else release_sensor_v9
    )
    base.make_policy = make_policy
    # The loop records release telemetry only under the label "V9".
    label = "V9" if ARMS[arm].get("additions", True) else "V7a"
    rec = base.run_episode(label, scen, steps)
    rec["arm"] = arm
    return rec, held["policy"], held["trace"]


def main() -> None:
    """Run the manifest task named on the command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--task-index", type=int, required=True)
    ap.add_argument("--steps", type=int, default=None, help="shorter smoke test")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["protocol"] != PROTOCOL:
        raise ValueError(f"unexpected protocol {manifest['protocol']!r}")
    drift = diag.file_drift(manifest)
    if compute_v9_hash() != manifest["v9_hash"]:
        drift.append("src/sb_ctrl_v9")
    if compute_step1_hash() != manifest["step1_hash"]:
        drift.append("scripts/v10")
    if simulator_hash() != manifest["simulator_hash"]:
        drift.append("simulator source")
    if drift:
        raise RuntimeError(f"files differ from the locked manifest: {drift[:6]}")

    task = manifest["tasks"][args.task_index]
    arm, scen = str(task["arm"]), task["scenario"]
    if "fresh_v10" in scen["scenario_dir"]:
        raise RuntimeError("fresh_v10-24 is the unseen bank")
    steps = int(args.steps or manifest["steps"])
    out_dir = args.out_dir or args.manifest.resolve().parent / "cache"
    out = out_dir / arm / f"{scen['scenario_id'].replace('/', '__')}.json"
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        same = old.get("step1_hash") == manifest["step1_hash"]
        if same and old.get("num_steps") == steps:
            print(f"SKIP {arm} {scen['scenario_id']} already done")
            return

    rec, policy, trace = run(arm, scen, steps)
    rec.update(
        step1_hash=manifest["step1_hash"],
        v9_hash=manifest["v9_hash"],
        simulator_hash=manifest["simulator_hash"],
        early_latches=int(getattr(policy.lead_tuner, "early_latches", 0)),
        nights_deep=int(getattr(policy.solver, "nights_deep", 0)),
        nights_default=int(getattr(policy.solver, "nights_default", 0)),
    )
    if trace is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out.with_suffix(".npz"), **{k: np.asarray(v) for k, v in trace.items()}
        )
    atomic_write_json(out, rec)
    print(
        f"DONE {arm} {rec['scenario_id']} node={rec['node']} steps={rec['num_steps']} "
        f"mae={rec['mae']:.10f} worst={rec['worst_occupied_k']:.2f}K "
        f"faults={rec['sensor_failures']} early={rec['early_latches']} "
        f"deep={rec['nights_deep']}/{rec['nights_default']} "
        f"ms={rec['policy_ms_mean']:.2f} wall={rec['wall_s']}s"
    )


if __name__ == "__main__":
    main()
