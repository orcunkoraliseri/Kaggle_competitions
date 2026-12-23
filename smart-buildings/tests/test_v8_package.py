"""Tests for the V8 package (`src/sb_ctrl_v8/`) and its stage runner."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.io import load_scenario_env  # noqa: E402
from sb_ctrl_v7 import (  # noqa: E402
    SwitchedMPCV11Policy,
    V7A_STABLE_PER_AHU_KWARGS,
    compute_v7_hash,
)
from sb_ctrl_v8 import EXPECTED_V7_HASH, SwitchedMPCV12Policy  # noqa: E402
from scripts.v8.run_v8_diag_task import swings  # noqa: E402
from scripts.v8.run_v8_stage_task import work_swing_steps  # noqa: E402
from scripts.v8.v8_candidate import ARMS, V8CandidatePolicy  # noqa: E402

RAW = REPO_ROOT / "data/raw/smart_buildings/training_scenarios"
SCEN = RAW / "building_train_8/phoenix_4"
STEPS = 396  # Sunday 06:00 to Monday 15:00: covers a real afternoon


def _roll(kind: str, *, blind: bool = False, spoil_at: int = -1) -> tuple[np.ndarray, object]:
    """Roll one policy on a freshly loaded simulator."""
    env, meta, spec = load_scenario_env(SCEN)
    meta = dict(meta)
    if blind:
        meta["floor_plan"] = meta["zone_map"] = None
    if kind == "v7":
        policy = SwitchedMPCV11Policy(meta, spec, **V7A_STABLE_PER_AHU_KWARGS)
    elif kind == "prototype":
        policy = V8CandidatePolicy(meta, spec, **ARMS["V8_DetWait"])
    else:
        policy = SwitchedMPCV12Policy(meta, spec)
    obs, _ = env.reset()
    policy.reset()
    acts = []
    for k in range(STEPS):
        if k == spoil_at:
            policy._map = np.array([10**6] * policy.n_zones)
        act = policy.select_action(obs)
        acts.append(np.concatenate([act["continuous_action"], act["discrete_action"]]))
        obs, *_ = env.step(act)
    return np.array(acts), policy


def test_v7_is_untouched() -> None:
    """V8 must sit on the frozen V7 package."""
    assert compute_v7_hash() == EXPECTED_V7_HASH


def test_detector_code_is_unchanged() -> None:
    """Between header and added class, the detector equals the extracted source."""
    mark = "# === Cell 3 ==="
    old = (REPO_ROOT / "scripts/v5/e1_public_ref/optsplitv4_extracted.py").read_text()
    new = (REPO_ROOT / "src/sb_ctrl_v8/release_sensor_v8.py").read_text()
    body = new[new.index(mark) : new.index("class ReleaseSensorV8")]
    assert body.rstrip() == old[old.index(mark) :].rstrip()


def test_package_equals_prototype() -> None:
    """The package takes exactly the prototype's actions, and they differ from V7."""
    v8, policy = _roll("v8")
    assert np.array_equal(v8, _roll("prototype")[0])
    assert policy.sensor_failures == 0
    assert not np.array_equal(v8, _roll("v7")[0])


def test_fault_falls_back_to_v7() -> None:
    """If the detector breaks, V7 carries on exactly as if it were not there."""
    broken_acts, broken = _roll("v8", spoil_at=3)
    assert broken.sensor_failures == 1
    assert np.array_equal(broken_acts, _roll("v7")[0])


def test_runs_without_floor_plan() -> None:
    """No floor plan: the detector keeps working and actions stay valid."""
    acts, policy = _roll("v8", blind=True)
    assert np.isfinite(acts).all() and np.abs(acts).max() <= 1.0
    assert policy.sensor_failures == 0, policy.sensor_error


def test_working_hour_swing_count() -> None:
    """The new count agrees with the shared measure when all hours are work hours."""
    rng = np.random.default_rng(0)
    temps = 295.0 + 2.0 * rng.standard_normal((400, 3))
    hours = np.full(400, 12.0)
    expected = swings(temps, hours)["20min"]["room_steps_over_1p5k"]
    assert expected > 0
    assert work_swing_steps(temps, hours) == expected
    assert work_swing_steps(temps, np.full(400, 2.0)) == 0


if __name__ == "__main__":
    # Optional arguments pick tests by name, so slow ones can run side by side.
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn) and (
            len(sys.argv) == 1 or name in sys.argv[1:]
        ):
            fn()
            print(f"PASS {name}")
