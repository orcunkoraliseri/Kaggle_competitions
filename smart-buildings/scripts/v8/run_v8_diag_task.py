"""Run one `balanced-30` diagnostic episode and write one JSON record.

Telemetry follows Section 4 of V8_POST_V7_LB_IMP_REVIEW_CLAUDE_OPUS_5_6.md. It is
measured outside the controller and never changes an action.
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
import hashlib
import json
import pathlib
import platform
import re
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
from sb_ctrl_v7 import compute_v7_hash  # noqa: E402
import scripts.v5.e1_public_ref.optsplitv4_extracted as notebook  # noqa: E402
from scripts.v4_stage4a.scenarios import assert_scenarios_safe  # noqa: E402
from scripts.v8.build_balanced30 import PROTOCOL, simulator_hash  # noqa: E402
from scripts.v8.v8_candidate import (  # noqa: E402
    ARMS,
    EXPECTED_V7_HASH,
    NotebookPolicy,
    V8CandidatePolicy,
    compute_v8_diag_hash,
    make_arm,
    read_release_depths,
)

STEPS_PER_DAY = 288
AFTERNOON = (13.0, 19.0)


class SignalLog:
    """Record the detector's per-room "one person" signal at every step.

    Wraps `ExactDPMixin._wb_update`, reads its inputs, and leaves its behaviour
    unchanged. The signal is in units of one 70 W person.
    """

    def __init__(self) -> None:
        """Install the wrapper."""
        self.current: tuple[np.ndarray, float] | None = None
        self._orig = notebook.ExactDPMixin._wb_update
        log = self

        def wrapped(inner: Any, obs: Any, hour: float) -> Any:
            prev = inner.wb_prev.copy()
            result = log._orig(inner, obs, hour)
            if inner.innovation is not None and inner.sensitivity is not None:
                sens = np.where(
                    np.abs(inner.sensitivity) > 1e-12, inner.sensitivity, np.nan
                )
                raw = np.nan_to_num(inner.innovation / (inner.PERSON_W * sens), nan=0.0)
                level = raw - np.median(raw)
                for group in inner.members:
                    if group.size >= 4:
                        level[group] = raw[group] - np.median(raw[group])
                changed = (
                    len(inner.applied) >= 3
                    and inner.applied[-3][3] != inner.applied[-2][3]
                )
                sig = (
                    level
                    if changed
                    else level - (1.0 - inner.DISTURBANCE_RATE) * prev
                )
                log.current = (sig.copy(), float(hour))
            return result

        notebook.ExactDPMixin._wb_update = wrapped

    def close(self) -> None:
        """Remove the wrapper."""
        notebook.ExactDPMixin._wb_update = self._orig


def visibility(
    signals: list[tuple[np.ndarray, float] | None], occ: np.ndarray
) -> dict[str, Any]:
    """How clearly one person shows against ordinary noise.

    Args:
        signals: Per-step `(signal, hour)` in the same room order as `occ`.
        occ: People per room, shape `(steps, rooms)`.

    Returns:
        Person-to-noise ratio, spike share and supporting counts.
    """
    keep = [
        k for k, s in enumerate(signals) if s is not None and 6.2 <= s[1] < 19.0
    ]
    if not keep:
        return {"person_to_noise": None, "spike_share": None, "events": 0}
    sig = np.array([signals[k][0] for k in keep])
    change = np.vstack([np.zeros(occ.shape[1]), np.diff(occ, axis=0)])
    # The detector sees a change one or more steps late; use the best-fitting delay.
    fit = []
    for lag in range(5):
        d = change[[max(0, k - lag) for k in keep]]
        fit.append(float((sig * d).sum() / max(1e-9, float((d**2).sum()))))
    lag = int(np.argmax(fit))
    d = change[[max(0, k - lag) for k in keep]]
    quiet = sig[d == 0]
    one = np.abs(d) == 1
    if quiet.size == 0 or not one.any():
        return {"person_to_noise": None, "spike_share": None, "events": 0}
    noise = float(1.4826 * np.median(np.abs(quiet - np.median(quiet))))
    person = float((sig * np.sign(d))[one].mean())
    return {
        "person_to_noise": person / max(noise, 1e-9),
        "spike_share": float((np.abs(quiet) > 0.5).mean()),
        "quiet_readings": int(quiet.size),
        "person_signal_mean": person,
        "noise": noise,
        "events": int(one.sum()),
        "delay_steps": lag,
    }


def wrong_releases(
    released: np.ndarray, occ: np.ndarray, exc: np.ndarray, hours: np.ndarray
) -> dict[str, Any]:
    """Audit released rooms that still had someone inside.

    Occupancy is taken just before the action, when the decision was made.

    Args:
        released: Rooms released by each action, shape `(steps, rooms)`.
        occ: People per room after each step.
        exc: Degrees outside the comfort band after each step.
        hours: Clock hour of each step.

    Returns:
        Counts, error rate, and the longest individual mistakes.
    """
    before = np.vstack([occ[:1], occ[:-1]])
    busy = before.sum(axis=1) > 0
    rel = released & busy[:, None]
    wrong = rel & (before > 0)
    events: list[dict[str, Any]] = []
    for z in np.flatnonzero(wrong.any(axis=0)):
        steps = np.flatnonzero(wrong[:, z])
        for run in np.split(steps, np.flatnonzero(np.diff(steps) > 1) + 1):
            events.append(
                {
                    "room": int(z),
                    "day": int(run[0] // STEPS_PER_DAY),
                    "start_h": round(float(hours[run[0]]), 2),
                    "steps": int(run.size),
                    "worst_k": round(float(exc[run, z].max()), 2),
                }
            )
    events.sort(key=lambda e: -e["steps"])
    total = int(rel.sum())
    empty_pm = (before == 0) & busy[:, None] & (hours >= 13.0)[:, None]
    return {
        "released_room_steps": total,
        "wrong_room_steps": int(wrong.sum()),
        "wrong_share": float(wrong.sum() / total) if total else 0.0,
        "wrong_events": len(events),
        "longest_wrong_steps": events[0]["steps"] if events else 0,
        "worst_wrong_k": max((e["worst_k"] for e in events), default=0.0),
        "top_events": events[:12],
        "empty_rooms_caught_share": float(
            (rel & empty_pm).sum() / max(1, int(empty_pm.sum()))
        ),
    }


def swings(temps: np.ndarray, hours: np.ndarray) -> dict[str, Any]:
    """Sustained back-and-forth room temperature swings, from temperatures only.

    A swing counts when four half-periods in a row alternate in direction; its size
    is the smallest of the four.

    Args:
        temps: Room temperatures, shape `(steps, rooms)`.
        hours: Clock hour of each step.

    Returns:
        Largest swing and room-steps above 1.5 K, at all hours and working hours.
    """
    out: dict[str, Any] = {}
    n = len(temps)
    work = (hours >= 6.5) & (hours < 18.9)
    for half, label in ((2, "20min"), (1, "10min")):
        if n <= 4 * half:
            continue
        d = [
            temps[4 * half - half * j : n - half * j]
            - temps[4 * half - half * (j + 1) : n - half * (j + 1)]
            for j in range(4)
        ]
        size = np.min(np.abs(d), axis=0)
        alternating = (d[0] * d[1] < 0) & (d[1] * d[2] < 0) & (d[2] * d[3] < 0)
        amp = np.where(alternating, size, 0.0)
        w = work[4 * half :]
        out[label] = {
            "max_k_all_hours": float(amp.max()),
            "max_k_work_hours": float(amp[w].max()) if w.any() else 0.0,
            "room_steps_over_1p5k": int((amp > 1.5).sum()),
            "rooms_over_1p5k": int((amp > 1.5).any(axis=0).sum()),
        }
    return out


def start_hour(scenario_dir: pathlib.Path) -> float:
    """Clock hour at which the scenario starts."""
    m = re.search(
        r"^start_timestamp = '\d{4}-\d{2}-\d{2} (\d{2}):(\d{2})'",
        (scenario_dir / "config.gin").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if m is None:
        raise ValueError(f"no start_timestamp in {scenario_dir}")
    return int(m.group(1)) + int(m.group(2)) / 60.0


def settings_ok(policy: Any) -> bool | None:
    """Whether the detector really runs with the notebook's tuned settings."""
    sensor = getattr(policy, "sensor", None)
    if sensor is None:
        return None
    return dict(sensor._opt_params) == dict(notebook.V4_CLEAN_COLD_PARAMS)


def run_episode(arm: str, scen: dict[str, Any], max_steps: int) -> dict[str, Any]:
    """Run one arm on one scenario.

    Args:
        arm: Key of `ARMS`.
        scen: Scenario record from the manifest.
        max_steps: Steps to simulate (8640 for the full month).

    Returns:
        JSON-ready record.
    """
    assert_scenarios_safe([scen])
    t_start = time.perf_counter()
    sdir = (REPO_ROOT / str(scen["scenario_dir"])).resolve()
    env, meta, spec = load_scenario_env(sdir)

    last: list[Any] = [None, None]
    orig = env.get_reward_info_and_response

    def hook() -> tuple[Any, Any]:
        last[0], last[1] = orig()
        return last[0], last[1]

    env.get_reward_info_and_response = hook
    obs, _ = env.reset()
    policy = make_arm(arm, dict(meta), spec)
    policy.reset()
    # Room names come from V7's parser, also when the notebook is driving.
    rooms = (
        policy if isinstance(policy, V8CandidatePolicy)
        else V8CandidatePolicy(dict(meta), spec)
    ).p.zones
    has_sensor = arm != "V7a_Base"
    log = SignalLog() if has_sensor else None

    h0 = start_hour(sdir)
    hours = (h0 + np.arange(max_steps) / 12.0) % 24.0
    n_z = len(rooms)
    loss = np.zeros((max_steps, 3))
    reward = np.zeros(max_steps)
    temps = np.zeros((max_steps, n_z), dtype=np.float32)
    occ = np.zeros((max_steps, n_z), dtype=np.int16)
    exc = np.zeros((max_steps, n_z), dtype=np.float32)
    released = np.zeros((max_steps, n_z), dtype=bool)
    signals: list[tuple[np.ndarray, float] | None] = []
    gas_w = 0.0
    identity_err = 0.0
    flush_steps = 0
    pol_s = np.zeros(max_steps)
    sim_s = 0.0
    order: list[str] | None = None
    slot: np.ndarray | None = None
    ended = max_steps

    try:
        for k in range(max_steps):
            if log is not None:
                log.current = None
            t0 = time.perf_counter()
            act = policy.select_action(obs)
            pol_s[k] = time.perf_counter() - t0
            validate_policy_action(act, spec)

            if has_sensor and policy.sensor is not None:
                inner = policy.sensor._inner
                if slot is None and inner is not None:
                    pos = {name: i for i, name in enumerate(inner.zones)}
                    slot = np.array([pos[z.vav_id] for z in rooms], dtype=np.intp)
                cur = log.current if log is not None else None
                signals.append(None if cur is None else (cur[0][slot], cur[1]))
                if isinstance(policy, NotebookPolicy):
                    cold, warm = read_release_depths(inner)
                    released[k] = ((cold > 0.0) | (warm > 0.0))[slot]
                else:
                    released[k] = policy.released_now
            else:
                signals.append(None)
            if isinstance(policy, V8CandidatePolicy):
                flush_steps += int(np.any(policy.solver._flushing))

            t0 = time.perf_counter()
            obs, rew, term, trunc, _ = env.step(act)
            sim_s += time.perf_counter() - t0
            info, resp = last
            reward[k] = float(rew)
            loss[k] = (
                -0.6 * resp.normalized_productivity_regret,
                0.2 * resp.normalized_energy_cost,
                0.2 * resp.normalized_carbon_emission,
            )
            identity_err = max(
                identity_err,
                abs(float(loss[k].sum()) + float(resp.agent_reward_value)),
                abs(float(rew) - float(resp.agent_reward_value)),
            )
            zinfo = info.zone_reward_infos
            if order is None:
                order = [z.room_id for z in rooms]
                missing = set(order) ^ set(zinfo)
                if missing:
                    raise KeyError(f"room names do not match: {sorted(missing)[:4]}")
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
            gas_w += sum(
                float(b.natural_gas_heating_energy_rate)
                for b in info.boiler_reward_infos.values()
            )
            if term or trunc:
                ended = k + 1
                break
    finally:
        if log is not None:
            log.close()

    n = ended
    hours, loss, reward = hours[:n], loss[:n], reward[:n]
    temps, occ, exc, released = temps[:n], occ[:n], exc[:n], released[:n]
    worst = np.where(occ > 0, exc, 0.0).max(axis=1)
    pm = (hours >= AFTERNOON[0]) & (hours < AFTERNOON[1])
    days = range(0, n, STEPS_PER_DAY)
    inner_known = getattr(policy, "people_per_room", None)

    return {
        "protocol": PROTOCOL,
        "arm": arm,
        "scenario_id": scen["scenario_id"],
        "base_id": scen["base_id"],
        "building": scen["building"],
        "people_per_room": scen["people_per_room"],
        "num_steps": n,
        "rooms": n_z,
        "mae": float(-reward.mean()),
        "comfort_loss": float(loss[:, 0].mean()),
        "cost_loss": float(loss[:, 1].mean()),
        "carbon_loss": float(loss[:, 2].mean()),
        "afternoon_comfort_loss": float(loss[pm, 0].sum() / n),
        "daily_mae": [float(-reward[i : i + STEPS_PER_DAY].mean()) for i in days],
        "daily_afternoon_comfort": [
            float((loss[i : i + STEPS_PER_DAY, 0] * pm[i : i + STEPS_PER_DAY]).sum())
            for i in days
        ],
        "reward_identity_max_err": identity_err,
        "mean_gas_kw": gas_w / n / 1000.0,
        "worst_occupied_k": float(worst.max()),
        "steps_over_3p5k": int((worst > 3.5).sum()),
        "steps_over_5k": int((worst > 5.0).sum()),
        "coldest_room_c": float(temps.min() - 273.15),
        "max_people": int(occ.sum(axis=1).max()),
        "releases": wrong_releases(released, occ, exc, hours),
        "visibility": visibility(signals, occ) if has_sensor else None,
        "swings": swings(temps, hours),
        "night_cooling_steps": flush_steps,
        "learned_people_per_room": inner_known,
        "early_release_steps": getattr(policy, "early_release_steps", None),
        "sensor_failures": getattr(policy, "sensor_failures", 0),
        "sensor_error": getattr(policy, "sensor_error", ""),
        "notebook_settings_ok": settings_ok(policy),
        "policy_ms_mean": float(1e3 * pol_s[:n].mean()),
        "policy_ms_p99": float(1e3 * np.percentile(pol_s[:n], 99)),
        "sim_ms_mean": float(1e3 * sim_s / n),
        "wall_s": round(time.perf_counter() - t_start, 1),
        "platform": f"{platform.system()}-{platform.machine()}",
    }


def file_drift(manifest: dict[str, Any]) -> list[str]:
    """Files that differ from the ones the manifest locked."""
    bad = []
    for rel, sha in manifest["files_sha256"].items():
        p = REPO_ROOT / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            bad.append(rel)
    return bad


def main() -> None:
    """Run the manifest task named on the command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--task-index", type=int, required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["protocol"] != PROTOCOL:
        raise ValueError(f"unexpected protocol {manifest['protocol']!r}")
    steps = int(args.steps or manifest["steps"])
    task = manifest["tasks"][args.task_index]
    arm, scen = str(task["arm"]), task["scenario"]
    if arm not in ARMS:
        raise KeyError(arm)

    drift = file_drift(manifest)
    if compute_v7_hash() != EXPECTED_V7_HASH:
        drift.append("src/sb_ctrl_v7")
    if compute_v8_diag_hash() != manifest["v8_diag_hash"]:
        drift.append("v8_diag_hash")
    if drift:
        raise RuntimeError(f"files differ from the locked manifest: {drift[:6]}")
    sim_hash = simulator_hash()

    out_dir = args.out_dir or args.manifest.resolve().parent / "cache"
    out = out_dir / arm / f"{scen['scenario_id'].replace('/', '__')}.json"
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if (
            old.get("v8_diag_hash") == manifest["v8_diag_hash"]
            and int(old.get("num_steps", 0)) == steps
        ):
            print(f"SKIP {arm} {scen['scenario_id']} already done")
            return
    rec = run_episode(arm, scen, steps)
    rec["v8_diag_hash"] = manifest["v8_diag_hash"]
    rec["simulator_hash"] = sim_hash
    rec["simulator_matches_manifest"] = sim_hash == manifest["simulator_hash"]
    atomic_write_json(out, rec)
    print(
        f"DONE {arm} {rec['scenario_id']} steps={rec['num_steps']} "
        f"mae={rec['mae']:.7f} worst={rec['worst_occupied_k']:.2f}K "
        f"wrong={rec['releases']['wrong_share']:.4f} wall={rec['wall_s']}s"
    )


if __name__ == "__main__":
    main()
