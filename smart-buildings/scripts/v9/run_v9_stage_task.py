"""Run one paired Stage 9A or 9B scenario task (all arms on the same node).

Both `V7a` and `V9` (plus `V9_off` on the 5 designated same-code scenarios) run
sequentially inside the same process on the same `speed1` CPU, eliminating
cross-node floating-point drift between paired arms.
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
from sb_ctrl_v9 import (  # noqa: E402
    EXPECTED_V7_HASH,
    SwitchedMPCV13Policy,
    compute_v9_hash,
    release_sensor_v9,
)
from scripts.v4_stage4a.scenarios import assert_scenarios_safe  # noqa: E402
from scripts.v8 import run_v8_diag_task as diag  # noqa: E402
from scripts.v8.build_balanced30 import simulator_hash  # noqa: E402
from scripts.v8.run_v8_stage_task import work_swing_steps  # noqa: E402
from scripts.v9.build_v9_stage_manifest import PROTOCOL  # noqa: E402

# SignalLog must watch the detector copy inside the V9 package.
diag.notebook = release_sensor_v9


def detect_cpu_model() -> str:
    """Return the exact CPU model string for Linux compute nodes or macOS."""
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def make_policy(arm: str, meta: dict[str, Any], spec: Any) -> SwitchedMPCV11Policy:
    """Build frozen `V7a`, `V9`, or `V9_off` (`enable_additions=False`)."""
    if arm == "V7a":
        return SwitchedMPCV11Policy(meta, spec, **V7A_STABLE_PER_AHU_KWARGS)
    if arm == "V9":
        return SwitchedMPCV13Policy(meta, spec, enable_additions=True)
    if arm == "V9_off":
        return SwitchedMPCV13Policy(meta, spec, enable_additions=False)
    raise KeyError(arm)


def run_episode(arm: str, scen: dict[str, Any], max_steps: int) -> dict[str, Any]:
    """Run one arm on one scenario and collect external telemetry.

    Args:
        arm: `V7a`, `V9`, or `V9_off`.
        scen: Scenario record from the locked manifest.
        max_steps: Number of 5-minute steps (8640 for a full 30-day month).

    Returns:
        JSON-serializable telemetry record.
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
    is_v9 = arm == "V9"
    log = diag.SignalLog() if is_v9 else None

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
            if is_v9:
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
        **{
            key: scen[key]
            for key in (
                "scenario_id",
                "building",
                "group",
                "people_per_room",
                "strip_floor_plan",
            )
        },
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
        "visibility": diag.visibility(signals, occ) if is_v9 else None,
        "swings": diag.swings(temps, hours),
        "work_room_steps_over_1p5k": work_swing_steps(temps, hours),
        "learned_people_per_room": getattr(policy, "people_per_room", None),
        "sensor_failures": int(getattr(policy, "sensor_failures", 0)),
        "swallowed_sensor_errors": int(
            getattr(policy, "swallowed_sensor_errors", 0)
        ),
        "sensor_error": str(getattr(policy, "sensor_error", "")),
        "policy_ms_mean": float(1e3 * pol_s[:n].mean()),
        "policy_ms_p99": float(1e3 * np.percentile(pol_s[:n], 99)),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "platform": f"{platform.system()}-{platform.machine()}",
        "node": (
            platform.node().split(".")[0] if platform.system() == "Linux" else "mac"
        ),
        "cpu_model": detect_cpu_model(),
        "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE", ""),
    }


def main() -> None:
    """Run all arms of the paired manifest task on the current compute node."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--task-index", type=int, required=True)
    ap.add_argument("--steps", type=int, default=None, help="shorter smoke test")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument(
        "--open-holdout", action="store_true", help="required for Stage 9B"
    )
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    stage = manifest["stage"]
    if manifest["protocol"] != PROTOCOL[stage]:
        raise ValueError(f"unexpected protocol {manifest['protocol']!r}")
    task = manifest["tasks"][args.task_index]
    arms, scen = list(task["arms"]), task["scenario"]
    if stage == "9a":
        assert_scenarios_safe([scen])
    elif not args.open_holdout:
        raise RuntimeError("Stage 9B scenarios are holdout: pass --open-holdout")

    drift = diag.file_drift(manifest)
    if compute_v7_hash() != EXPECTED_V7_HASH:
        drift.append("src/sb_ctrl_v7")
    if compute_v9_hash() != manifest["v9_hash"]:
        drift.append("src/sb_ctrl_v9")
    sim = simulator_hash()
    if sim != manifest["simulator_hash"]:
        drift.append("simulator source")
    if drift:
        raise RuntimeError(f"files differ from the locked manifest: {drift[:6]}")

    steps = int(args.steps or manifest["steps"])
    out_dir = args.out_dir or args.manifest.resolve().parent / "cache"
    for arm in arms:
        out = out_dir / arm / f"{scen['scenario_id'].replace('/', '__')}.json"
        if out.exists():
            old = json.loads(out.read_text(encoding="utf-8"))
            if (
                old.get("v9_hash") == manifest["v9_hash"]
                and old.get("num_steps") == steps
            ):
                print(f"SKIP {arm} {scen['scenario_id']} already done")
                continue
        rec = run_episode(arm, scen, steps)
        rec.update(
            stage=stage,
            v7_hash=manifest["v7_hash"],
            v9_hash=manifest["v9_hash"],
            simulator_hash=sim,
        )
        atomic_write_json(out, rec)
        print(
            f"DONE {arm:6s} {rec['scenario_id']} node={rec['node']} "
            f"steps={rec['num_steps']} mae={rec['mae']:.10f} "
            f"worst={rec['worst_occupied_k']:.2f}K "
            f"wrong_k={rec['releases']['worst_wrong_k']:.2f}K "
            f"swall={rec['swallowed_sensor_errors']} "
            f"ms={rec['policy_ms_mean']:.2f} wall={rec['wall_s']}s"
        )


if __name__ == "__main__":
    main()
