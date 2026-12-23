"""Run one Stage 8A or 8B episode and write one JSON record.

Everything here is measured outside the controller and never changes an action.
Measuring helpers are shared with the diagnostic (`run_v8_diag_task.py`).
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
import json
import pathlib
import platform
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl.io import load_scenario_env, validate_policy_action  # noqa: E402
from sb_ctrl_v7 import (  # noqa: E402
    SwitchedMPCV11Policy,
    V7A_STABLE_PER_AHU_KWARGS,
    compute_v7_hash,
)
from sb_ctrl_v8 import (  # noqa: E402
    EXPECTED_V7_HASH,
    SwitchedMPCV12Policy,
    compute_v8_hash,
    release_sensor_v8,
)
from scripts.v4_stage4a.scenarios import assert_scenarios_safe  # noqa: E402
from scripts.v8 import run_v8_diag_task as diag  # noqa: E402
from scripts.v8.build_balanced30 import simulator_hash  # noqa: E402
from scripts.v8.build_v8_stage_manifest import PROTOCOL  # noqa: E402

# The shared signal recorder must watch the detector copy inside the V8 package.
diag.notebook = release_sensor_v8


def make_policy(arm: str, meta: dict[str, Any], spec: Any) -> SwitchedMPCV11Policy:
    """Build the frozen V7a baseline or V8."""
    if arm == "V7a":
        return SwitchedMPCV11Policy(meta, spec, **V7A_STABLE_PER_AHU_KWARGS)
    if arm == "V8":
        return SwitchedMPCV12Policy(meta, spec)
    raise KeyError(arm)


def run_episode(arm: str, scen: dict[str, Any], max_steps: int) -> dict[str, Any]:
    """Run one arm on one scenario.

    Args:
        arm: `V7a` or `V8`.
        scen: Scenario record from the manifest.
        max_steps: Steps to simulate (8640 for the full month).

    Returns:
        JSON-ready record.
    """
    t_start = time.perf_counter()
    sdir = (REPO_ROOT / str(scen["scenario_dir"])).resolve()
    env, meta, spec = load_scenario_env(sdir)
    meta = dict(meta)
    if scen["strip_floor_plan"]:
        meta["floor_plan"] = None
        meta["zone_map"] = None

    last: list[Any] = [None, None]
    orig = env.get_reward_info_and_response

    def hook() -> tuple[Any, Any]:
        last[0], last[1] = orig()
        return last[0], last[1]

    env.get_reward_info_and_response = hook
    obs, _ = env.reset()
    policy = make_policy(arm, meta, spec)
    policy.reset()
    rooms = policy.p.zones
    order = [z.room_id for z in rooms]
    is_v8 = arm == "V8"
    log = diag.SignalLog() if is_v8 else None

    hours = (diag.start_hour(sdir) + np.arange(max_steps) / 12.0) % 24.0
    n_z = len(rooms)
    loss = np.zeros((max_steps, 3))
    reward = np.zeros(max_steps)
    temps = np.zeros((max_steps, n_z), dtype=np.float32)
    exc = np.zeros((max_steps, n_z), dtype=np.float32)
    occ = np.zeros((max_steps, n_z), dtype=np.int16)
    released = np.zeros((max_steps, n_z), dtype=bool)
    signals: list[tuple[np.ndarray, float] | None] = []
    pol_s = np.zeros(max_steps)
    slot: np.ndarray | None = None
    identity_err = 0.0
    n = max_steps
    try:
        for k in range(max_steps):
            if log is not None:
                log.current = None
            t0 = time.perf_counter()
            act = policy.select_action(obs)
            pol_s[k] = time.perf_counter() - t0
            validate_policy_action(act, spec)
            if is_v8:
                released[k] = policy.released_now
                cur = log.current
                if slot is None and policy.sensor is not None:
                    pos = {z: i for i, z in enumerate(policy.sensor._inner.zones)}
                    slot = np.array([pos[z.vav_id] for z in rooms], dtype=np.intp)
                signals.append(None if cur is None else (cur[0][slot], cur[1]))

            obs, rew, term, trunc, _ = env.step(act)
            info, resp = last
            reward[k] = float(rew)
            loss[k] = (
                -0.6 * resp.normalized_productivity_regret,
                0.2 * resp.normalized_energy_cost,
                0.2 * resp.normalized_carbon_emission,
            )
            identity_err = max(
                identity_err, abs(float(loss[k].sum()) + float(rew))
            )
            zinfo = info.zone_reward_infos
            if k == 0 and set(order) != set(zinfo):
                raise KeyError("room names do not match the simulator")
            for j, rid in enumerate(order):
                z = zinfo[rid]
                t = float(z.zone_air_temperature)
                temps[k, j] = t
                occ[k, j] = int(round(float(z.average_occupancy)))
                exc[k, j] = max(
                    0.0,
                    float(z.heating_setpoint_temperature) - t,
                    t - float(z.cooling_setpoint_temperature),
                )
            if term or trunc:
                n = k + 1
                break
    finally:
        if log is not None:
            log.close()

    hours, loss, reward = hours[:n], loss[:n], reward[:n]
    temps, exc, occ, released = temps[:n], exc[:n], occ[:n], released[:n]
    worst = np.where(occ > 0, exc, 0.0).max(axis=1)
    pm = (hours >= diag.AFTERNOON[0]) & (hours < diag.AFTERNOON[1])
    return {
        "arm": arm,
        **{key: scen[key] for key in (
            "scenario_id", "building", "group", "people_per_room", "strip_floor_plan",
        )},
        "num_steps": n,
        "rooms": n_z,
        "mae": float(-reward.mean()),
        "comfort_loss": float(loss[:, 0].mean()),
        "cost_loss": float(loss[:, 1].mean()),
        "carbon_loss": float(loss[:, 2].mean()),
        "afternoon_comfort_loss": float(loss[pm, 0].sum() / n),
        "daily_mae": [
            float(-reward[i : i + diag.STEPS_PER_DAY].mean())
            for i in range(0, n, diag.STEPS_PER_DAY)
        ],
        "reward_identity_max_err": identity_err,
        "worst_occupied_k": float(worst.max()),
        "steps_over_3p5k": int((worst > 3.5).sum()),
        "steps_over_5k": int((worst > 5.0).sum()),
        "coldest_room_c": float(temps.min() - 273.15),
        "max_people": int(occ.sum(axis=1).max()),
        "releases": diag.wrong_releases(released, occ, exc, hours),
        "visibility": diag.visibility(signals, occ) if is_v8 else None,
        "swings": diag.swings(temps, hours),
        "work_room_steps_over_1p5k": work_swing_steps(temps, hours),
        "learned_people_per_room": getattr(policy, "people_per_room", None),
        "sensor_failures": getattr(policy, "sensor_failures", 0),
        "sensor_error": getattr(policy, "sensor_error", ""),
        "policy_ms_mean": float(1e3 * pol_s[:n].mean()),
        "policy_ms_p99": float(1e3 * np.percentile(pol_s[:n], 99)),
        "wall_s": round(time.perf_counter() - t_start, 1),
        "platform": f"{platform.system()}-{platform.machine()}",
        "node": platform.node().split(".")[0] if platform.system() == "Linux" else "mac",
    }


def work_swing_steps(temps: np.ndarray, hours: np.ndarray) -> int:
    """Room-steps in working hours inside a 20-minute swing above 1.5 K.

    Same measure as `run_v8_diag_task.swings`, which reports this count for all
    hours only.
    """
    if len(temps) <= 8:
        return 0
    d = [temps[8 - 2 * j : len(temps) - 2 * j] - temps[6 - 2 * j : len(temps) - 2 * j - 2]
         for j in range(4)]
    alternating = (d[0] * d[1] < 0) & (d[1] * d[2] < 0) & (d[2] * d[3] < 0)
    size = np.where(alternating, np.min(np.abs(d), axis=0), 0.0)
    work = (hours[8:] >= 6.5) & (hours[8:] < 18.9)
    return int((size[work] > 1.5).sum())


def main() -> None:
    """Run the manifest task named on the command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--task-index", type=int, required=True)
    ap.add_argument("--steps", type=int, default=None, help="shorter smoke test")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--open-holdout", action="store_true", help="needed for Stage 8B")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    stage = manifest["stage"]
    if manifest["protocol"] != PROTOCOL[stage]:
        raise ValueError(f"unexpected protocol {manifest['protocol']!r}")
    task = manifest["tasks"][args.task_index]
    arm, scen = str(task["arm"]), task["scenario"]
    if stage == "8a":
        assert_scenarios_safe([scen])
    elif not args.open_holdout:
        raise RuntimeError("Stage 8B scenarios are holdout: pass --open-holdout")

    drift = diag.file_drift(manifest)
    if compute_v7_hash() != EXPECTED_V7_HASH:
        drift.append("src/sb_ctrl_v7")
    if compute_v8_hash() != manifest["v8_hash"]:
        drift.append("src/sb_ctrl_v8")
    sim = simulator_hash()
    if sim != manifest["simulator_hash"]:
        drift.append("simulator source")
    if drift:
        raise RuntimeError(f"files differ from the locked manifest: {drift[:6]}")

    steps = int(args.steps or manifest["steps"])
    out_dir = args.out_dir or args.manifest.resolve().parent / "cache"
    out = out_dir / arm / f"{scen['scenario_id'].replace('/', '__')}.json"
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if old["v8_hash"] == manifest["v8_hash"] and old["num_steps"] == steps:
            print(f"SKIP {arm} {scen['scenario_id']} already done")
            return
    rec = run_episode(arm, scen, steps)
    rec.update(stage=stage, v8_hash=manifest["v8_hash"], simulator_hash=sim)
    atomic_write_json(out, rec)
    print(
        f"DONE {arm} {rec['scenario_id']} steps={rec['num_steps']} "
        f"mae={rec['mae']:.10f} worst={rec['worst_occupied_k']:.2f}K "
        f"wrong={rec['releases']['wrong_share']:.4f} "
        f"ms={rec['policy_ms_mean']:.2f} wall={rec['wall_s']}s"
    )


if __name__ == "__main__":
    main()
