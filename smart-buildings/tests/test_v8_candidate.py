"""Tests for the V8 diagnostic candidates (`scripts/v8/`)."""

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
from scripts.v8 import v8_candidate as v8  # noqa: E402
from scripts.v8.run_v8_diag_task import swings, wrong_releases  # noqa: E402

SCEN = (
    REPO_ROOT
    / "data/raw/smart_buildings/training_scenarios/building_train_8/phoenix_4"
)


def test_v7_is_untouched() -> None:
    """The diagnostic must sit on the frozen V7 package."""
    assert compute_v7_hash() == v8.EXPECTED_V7_HASH


def test_empty_wait_minutes() -> None:
    """Few people means a longer wait before a building is called empty."""
    for rooms, people, minutes in (
        (30, 1, 30), (30, 2, 15), (79, 1, 15), (79, 2, 10), (12, 1, 70),
    ):
        assert abs(v8.empty_wait_hours(rooms, people) * 60 - minutes) < 1e-9


def test_wait_needs_detector() -> None:
    """The head-count is learned from the detector, so it cannot run alone."""
    try:
        v8.V8CandidatePolicy({}, None, adaptive_wait=True)
    except ValueError:
        return
    raise AssertionError("adaptive_wait was accepted without the detector")


STEPS = 396  # Sunday 06:00 to Monday 15:00: covers a real afternoon


def _roll(spoil_at: int = -1, **additions: bool) -> tuple[np.ndarray, object]:
    """Roll one policy; no `additions` key means plain V7.

    Every roll loads a new simulator: `env.reset()` does not restart its random
    arrivals, so a reused one gives different people on the second run.
    """
    env, meta, spec = load_scenario_env(SCEN)
    policy = (
        v8.V8CandidatePolicy(dict(meta), spec, **additions)
        if additions
        else SwitchedMPCV11Policy(dict(meta), spec, **V7A_STABLE_PER_AHU_KWARGS)
    )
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


def test_nothing_switched_on_equals_v7() -> None:
    """Without additions the actions are exactly V7's."""
    ref, _ = _roll()
    plain, _ = _roll(use_detector=False)
    assert np.array_equal(ref, plain)


def test_sensor_fault_falls_back_to_v7() -> None:
    """If the detector breaks, V7 carries on exactly as if it were not there."""
    ref, _ = _roll()
    after_fault, broken = _roll(spoil_at=3, use_detector=True)
    assert broken.sensor_failures == 1
    assert np.array_equal(ref, after_fault)


def test_healthy_detector_changes_afternoon_only() -> None:
    """A working detector acts, and only from 13:00 on the first workday."""
    ref, _ = _roll()
    acts, healthy = _roll(use_detector=True)
    assert healthy.sensor_failures == 0
    # Two people per room is confirmed only on the first night.
    assert healthy.people_per_room is None
    monday_13h = 288 + 7 * 12
    assert np.array_equal(ref[:monday_13h], acts[:monday_13h])
    assert not np.array_equal(ref[monday_13h:], acts[monday_13h:])


def test_wrong_release_audit() -> None:
    """A room released while someone was inside is counted, with its duration."""
    occ = np.array([[1, 1], [1, 1], [1, 0], [1, 0], [0, 0]])
    rel = np.array([[0, 0], [0, 0], [1, 0], [1, 1], [0, 1]], dtype=bool)
    out = wrong_releases(rel, occ, np.zeros(occ.shape), np.full(5, 14.0))
    assert out["released_room_steps"] == 4
    assert out["wrong_room_steps"] == 2
    assert out["longest_wrong_steps"] == 2


def test_swing_detector() -> None:
    """A 20-minute cycle is reported; a steady ramp is not."""
    hours = np.full(200, 12.0)
    cycle = np.tile([0.0, 1.0, 2.0, 1.0], 50)[:, None] + 295.0
    ramp = np.linspace(290.0, 300.0, 200)[:, None]
    assert swings(cycle, hours)["20min"]["max_k_all_hours"] == 2.0
    assert swings(ramp, hours)["20min"]["max_k_all_hours"] == 0.0


if __name__ == "__main__":
    # Optional arguments pick tests by name, so slow ones can run side by side.
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn) and (
            len(sys.argv) == 1 or name in sys.argv[1:]
        ):
            fn()
            print(f"PASS {name}")
