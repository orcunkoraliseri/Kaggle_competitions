"""Unit & invariance tests for `src/sb_ctrl_v5/` (`V5a` / `V5b`)."""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import compute_sb_ctrl_hash
from sb_ctrl.io import ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl_v3 import compute_v3_hash
from sb_ctrl_v4 import SwitchedMPCV8Policy, compute_v4_hash
from sb_ctrl_v5 import (
    SwitchedMPCV9Policy,
    V5A_KWARGS,
    V5B_KWARGS,
    compute_v5_hash,
)
from sb_ctrl_v5.bellman_guard import (
    fast_erf,
    forecast_occ_weight,
    regret_c1_convex,
    regret_jensen_c1,
    regret_jensen_exact,
    regret_sbsim_exact,
)


def test_frozen_hashes_intact() -> None:
    """Verify V2/V3/V4 packages remain 100% immutable."""
    assert compute_sb_ctrl_hash() == "2992711848bcfa11"
    assert compute_v3_hash() == "238f96383688d7e3"
    assert compute_v4_hash() == "d5418871dc2730fc"
    h5 = compute_v5_hash()
    assert len(h5) == 16 and h5 != "d5418871dc2730fc"


def test_fast_erf_and_jensen_identities() -> None:
    """Verify Abramowitz-Stegun `fast_erf` accuracy and Jensen convexity."""
    xs = np.linspace(-5.0, 5.0, 201)
    exact = np.array([math.erf(float(v)) for v in xs])
    assert float(np.max(np.abs(fast_erf(xs) - exact))) < 2e-7

    devs = np.array([0.0, 1.0, 4.5, 5.0, 5.5, 7.5, 10.0])
    tiny = np.full_like(devs, 1e-9)
    np.testing.assert_allclose(regret_jensen_c1(devs, tiny), regret_c1_convex(devs), atol=1e-7)
    np.testing.assert_allclose(
        regret_jensen_exact(devs, tiny), regret_sbsim_exact(devs), atol=1e-7
    )

    # Strict convexity of C^1 shortfall: Jensen expectation > deterministic near 5 K
    sig = np.full_like(devs, 0.25)
    assert np.all(regret_jensen_c1(devs, sig) >= regret_c1_convex(devs) - 1e-12)
    assert float(regret_jensen_c1(np.array([5.0]), np.array([0.25]))[0]) > float(
        regret_c1_convex(np.array([5.0]))[0]
    )


def test_forecast_occ_weight_ramps() -> None:
    """Verify morning arrival ramp rises and afternoon departure ramp decays."""
    w0 = np.array([0.25, 0.0])
    w_am = forecast_occ_weight(w0, cont_hour=6.8, ms=6.0, es=19.0, step_offset=6, is_active_occ=True)
    assert w_am[0] > w0[0] and w_am[0] <= 1.0
    assert w_am[1] == 0.0

    w_pm = forecast_occ_weight(
        np.array([0.8]), cont_hour=17.5, ms=6.0, es=19.0, step_offset=6, is_active_occ=True
    )
    assert 0.0 < w_pm[0] < 0.8

    w_end = forecast_occ_weight(
        np.array([0.8]), cont_hour=18.75, ms=6.0, es=19.0, step_offset=6, is_active_occ=True
    )
    assert w_end[0] == 0.0


def test_bit_exact_v4_fallback_and_v5_smoke() -> None:
    """Verify V9 with V5 flags False is bit-exact vs frozen V8, and V5a/V5b run cleanly."""
    ensure_simulator_paths()
    sdir = (
        REPO_ROOT
        / "data"
        / "raw"
        / "smart_buildings"
        / "training_scenarios"
        / "building_train_8"
        / "fairbanks_8"
    )
    env, meta, spec = load_scenario_env(sdir)
    obs0, _ = env.reset()

    p_v4 = SwitchedMPCV8Policy(dict(meta), spec)
    p_v9_off = SwitchedMPCV9Policy(
        dict(meta),
        spec,
        fix_stale_heat_m=False,
        enable_bellman_defer_guard=False,
        enable_jensen_uncertainty=False,
        eod_max_oob_off_k=0.80,
    )
    p_v5a = SwitchedMPCV9Policy(dict(meta), spec, **V5A_KWARGS)
    p_v5b = SwitchedMPCV9Policy(dict(meta), spec, **V5B_KWARGS)

    for pol in (p_v4, p_v9_off, p_v5a, p_v5b):
        pol.reset()

    obs = obs0
    for _ in range(96):  # 8 hours across morning warmup & occupancy arrival
        a4 = validate_policy_action(p_v4.select_action(obs), spec)
        a9_off = validate_policy_action(p_v9_off.select_action(obs), spec)
        a5a = validate_policy_action(p_v5a.select_action(obs), spec)
        a5b = validate_policy_action(p_v5b.select_action(obs), spec)

        assert np.array_equal(a4["discrete_action"], a9_off["discrete_action"])
        assert np.array_equal(a4["continuous_action"], a9_off["continuous_action"])
        assert np.all(np.isfinite(a5a["continuous_action"]))
        assert np.all(np.isfinite(a5b["continuous_action"]))

        obs, _r, term, trunc, _ = env.step(a4)
        if term or trunc:
            break


if __name__ == "__main__":
    test_frozen_hashes_intact()
    test_fast_erf_and_jensen_identities()
    test_forecast_occ_weight_ramps()
    test_bit_exact_v4_fallback_and_v5_smoke()
    print("ALL_V5_UNIT_TESTS_PASSED", compute_v5_hash())
