"""Tests for the V9 package (`src/sb_ctrl_v9/`) and all five V9 fixes."""

from __future__ import annotations

import pathlib
import sys
from typing import Any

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
from sb_ctrl_v8 import (  # noqa: E402
    ReleaseSensorV8,
    SwitchedMPCV12Policy,
    compute_v8_hash,
)
from sb_ctrl_v9 import (  # noqa: E402
    EXPECTED_V7_HASH,
    RELEASE_DEPTH_CAP_K,
    ReleaseSensorV9,
    SwitchedMPCV13Policy,
    compute_v9_hash,
)
from sb_ctrl_v9.switched_mpc_v13 import read_release_depths  # noqa: E402

RAW = REPO_ROOT / "data/raw/smart_buildings/training_scenarios"
BAL = REPO_ROOT / "data/generated/v8_balanced30"
SCEN_WARM_C2 = RAW / "building_train_5/singapore_4"
SCEN_WARM_C1 = BAL / "c1/building_train_5/singapore_4"
SCEN_COLD_C1 = BAL / "c1/building_train_8/fairbanks_8"
SCEN_PHX_C2 = RAW / "building_train_8/phoenix_4"
STEPS = 396  # Sunday 06:00 to Monday 15:00: covers a full first workday afternoon


def _roll(
    scen: pathlib.Path,
    kind: str,
    *,
    steps: int = STEPS,
    blind: bool = False,
    spoil_mode: str | None = None,
    spoil_at: int = -1,
) -> tuple[np.ndarray, Any, np.ndarray]:
    """Roll one policy on a freshly loaded scenario."""
    env, meta, spec = load_scenario_env(scen)
    meta = dict(meta)
    if blind:
        meta["floor_plan"] = meta["zone_map"] = None
    if kind == "v7":
        policy: Any = SwitchedMPCV11Policy(meta, spec, **V7A_STABLE_PER_AHU_KWARGS)
    elif kind == "v9_off":
        policy = SwitchedMPCV13Policy(meta, spec, enable_additions=False)
    elif kind == "v9":
        policy = SwitchedMPCV13Policy(meta, spec, enable_additions=True)
    elif kind == "v8":
        policy = SwitchedMPCV12Policy(meta, spec)
    else:
        raise ValueError(kind)

    obs, _ = env.reset()
    policy.reset()
    acts = []
    rel_any = []
    for k in range(steps):
        if k == spoil_at and spoil_mode is not None:
            if spoil_mode == "map":
                policy._map = np.array([10**6] * policy.n_zones)
            elif spoil_mode == "decide":
                assert policy.sensor is not None and policy.sensor._inner is not None
                inner = policy.sensor._inner
                # Pre-populate release flags like Opus's forced-fault check.
                inner.wb_rel_cold[:] = 25.0
                inner.wb_rel_warm[:] = 15.0

                def _boom(_obs: Any) -> Any:
                    raise RuntimeError("forced inner _decide fault")

                inner._decide = _boom  # type: ignore[method-assign]
            elif spoil_mode == "wb_update":
                assert policy.sensor is not None and policy.sensor._inner is not None
                inner = policy.sensor._inner

                def _wb_boom(_obs: Any, _hour: float) -> Any:
                    raise RuntimeError("forced _wb_update fault")

                inner._wb_update = _wb_boom  # type: ignore[method-assign]
            elif spoil_mode == "router_get_action":
                assert policy.sensor is not None and policy.sensor._inner is not None
                inner = policy.sensor._inner

                def _ga_boom(_obs: Any) -> Any:
                    raise RuntimeError("forced inner get_action fault")

                inner.get_action = _ga_boom  # type: ignore[method-assign]
            else:
                raise ValueError(spoil_mode)
        act = policy.select_action(obs)
        acts.append(np.concatenate([act["continuous_action"], act["discrete_action"]]))
        rel = getattr(policy, "released_now", np.zeros(policy.n_zones, dtype=bool))
        rel_any.append(bool(np.any(rel)))
        obs, *_ = env.step(act)
    return np.array(acts), policy, np.array(rel_any, dtype=bool)


def test_v7_and_v8_are_untouched() -> None:
    """V9 must sit on frozen V7 and leave V8 bit-for-bit untouched."""
    assert compute_v7_hash() == EXPECTED_V7_HASH
    assert compute_v8_hash() == "d86d73ab834ead80"
    assert len(compute_v9_hash()) == 16


def test_detector_code_is_unchanged() -> None:
    """Between header and added classes, the detector equals the extracted source."""
    mark = "# === Cell 3 ==="
    old = (
        REPO_ROOT / "scripts/v5/e1_public_ref/optsplitv4_extracted.py"
    ).read_text(encoding="utf-8")
    new = (
        REPO_ROOT / "src/sb_ctrl_v9/release_sensor_v9.py"
    ).read_text(encoding="utf-8")
    body = new[new.index(mark) : new.index("def _off_dispatch_plan")]
    assert body.rstrip() == old[old.index(mark) :].rstrip()


def test_additions_off_equals_v7() -> None:
    """`enable_additions=False` reproduces V7 bit-for-bit on warm and cold cases."""
    for scen in (SCEN_WARM_C2, SCEN_COLD_C1):
        v7_acts, _, _ = _roll(scen, "v7", steps=144)
        off_acts, pol, rel = _roll(scen, "v9_off", steps=144)
        assert np.array_equal(off_acts, v7_acts), f"mismatch on {scen.name}"
        assert pol.sensor is None
        assert not rel.any()


def test_skip_dispatch_preserves_release_flags() -> None:
    """Skipping `_dispatch_core` leaves detector release flags bit-identical."""
    for scen in (SCEN_COLD_C1, SCEN_WARM_C1):
        env, meta, spec = load_scenario_env(scen)
        meta = dict(meta)
        v7 = SwitchedMPCV11Policy(meta, spec, **V7A_STABLE_PER_AHU_KWARGS)
        s8 = ReleaseSensorV8(dict(meta), spec)
        s9 = ReleaseSensorV9(dict(meta), spec)
        obs, _ = env.reset()
        v7.reset()
        hc = 10**6
        slot_map: np.ndarray | None = None
        for k in range(STEPS):
            s8.get_action(obs)
            s9.get_action(obs)
            assert s9.check_swallowed_error() is None
            c8, w8 = read_release_depths(s8._inner)
            c9, w9 = read_release_depths(s9._inner)
            assert np.array_equal(c8, c9), f"cold depth mismatch at step {k}"
            assert np.array_equal(w8, w9), f"warm depth mismatch at step {k}"
            assert getattr(s8._inner, "wb_cap_known", None) == getattr(
                s9._inner, "wb_cap_known", None
            )
            assert s8.chosen == s9.chosen
            act = v7.select_action(obs)
            rec = v7.observer.applied[-1]
            if slot_map is None:
                pos = {name: i for i, name in enumerate(s8._inner.zones)}
                slot_map = np.array(
                    [pos[z.vav_id] for z in v7.p.zones], dtype=np.intp
                )
            for sens in (s8, s9):
                inner = sens._inner
                n = int(inner.nz)
                cond = np.zeros(n, dtype=np.float64)
                supply = np.full(n, 290.0, dtype=np.float64)
                coil = np.zeros(n, dtype=np.float64)
                cond[slot_map] = rec.conductance
                supply[slot_map] = rec.supply_temp
                coil[slot_map] = rec.coil_w
                if inner.applied:
                    last = inner.applied[-1]
                    inner.applied[-1] = (cond, supply, coil, last[3], last[4])
                hc_next = 0 if float(coil.sum()) > 1.0 else hc + 1
                inner.heat_clock = hc_next
                flow = cond / inner.AIR_WK
                if np.any(flow > 0.0):
                    inner.last_flow = np.where(flow > 0.0, flow, 1e-3)
            hc = 0 if float(rec.coil_w.sum()) > 1.0 else hc + 1
            obs, *_ = env.step(act)


def test_depth_cap_3k_and_band_widening() -> None:
    """Release depths are capped at 3.0 K and `_read_comfort_bands` widens `zlo_c`."""
    env, meta, spec = load_scenario_env(SCEN_COLD_C1)
    pol = SwitchedMPCV13Policy(dict(meta), spec)
    obs, _ = env.reset()
    pol.reset()
    saw_release = False
    for _ in range(STEPS):
        pol.select_action(obs)
        assert float(pol._cold.max()) <= RELEASE_DEPTH_CAP_K + 1e-12
        assert float(pol._warm.max()) <= RELEASE_DEPTH_CAP_K + 1e-12
        if pol.released_now.any():
            saw_release = True
            zlo, zhi = pol._read_comfort_bands(
                pol.p.sanitize_obs(obs), pol._raw_c_lo, pol._raw_c_hi
            )
            rel_c = pol._eff_cold > 0.0
            if rel_c.any():
                assert np.allclose(zlo[rel_c], pol._raw_c_lo - pol._eff_cold[rel_c])
                assert np.allclose(zlo[~rel_c], pol._raw_c_lo)
            assert np.allclose(zhi, pol._raw_c_hi)
        obs, *_ = env.step(pol.select_action(obs) if False else {
            "continuous_action": np.zeros(pol.p.n_continuous, dtype=np.float32),
            "discrete_action": np.zeros(pol.p.n_discrete, dtype=np.int32),
        })
    assert pol.sensor_failures == 0
    assert pol.swallowed_sensor_errors == 0
    # Verify cap directly on a fresh episode with real closed-loop actions too.
    acts_v9, pol2, rel2 = _roll(SCEN_COLD_C1, "v9", steps=444)
    assert pol2.sensor_failures == 0
    assert pol2.swallowed_sensor_errors == 0
    assert float(pol2._cold.max()) <= RELEASE_DEPTH_CAP_K + 1e-12
    assert float(pol2._warm.max()) <= RELEASE_DEPTH_CAP_K + 1e-12
    assert rel2.any() or saw_release


def test_no_release_in_warm_c2_and_allowed_in_warm_c1() -> None:
    """Edit 2 blocks releases in warm 2-person buildings and keeps them for 1-person."""
    acts_c2, pol_c2, rel_c2 = _roll(SCEN_WARM_C2, "v9", steps=444)
    assert pol_c2.sensor_failures == 0
    assert pol_c2.swallowed_sensor_errors == 0
    assert pol_c2.observer.is_warm_regime is True
    assert pol_c2.people_per_room == 2
    assert not rel_c2.any(), "warm 2-person building must never release rooms"
    assert np.isfinite(acts_c2).all()

    _, pol_c1, rel_c1 = _roll(SCEN_WARM_C1, "v9", steps=444)
    assert pol_c1.sensor_failures == 0
    assert pol_c1.swallowed_sensor_errors == 0
    assert pol_c1.observer.is_warm_regime is True
    assert pol_c1.people_per_room == 1
    assert rel_c1.any(), "warm 1-person building should still release empty rooms"


def test_swallowed_errors_logged_and_drop_to_v7() -> None:
    """Internally swallowed faults at :679, :2698, :1558 immediately drop to V7."""
    # Test 1: inner._decide fault caught at :679 on cold building
    v7_cold, _, _ = _roll(SCEN_COLD_C1, "v7", steps=144)
    acts_dec, pol_dec, rel_dec = _roll(
        SCEN_COLD_C1, "v9", steps=144, spoil_mode="decide", spoil_at=5
    )
    assert pol_dec.sensor_failures == 1
    assert pol_dec.swallowed_sensor_errors == 1
    assert not rel_dec[5:].any()
    assert np.array_equal(acts_dec, v7_cold)

    # Test 2: _wb_update fault caught at :2698 on cold building
    acts_wb, pol_wb, rel_wb = _roll(
        SCEN_COLD_C1, "v9", steps=144, spoil_mode="wb_update", spoil_at=5
    )
    assert pol_wb.sensor_failures == 1
    assert pol_wb.swallowed_sensor_errors == 1
    assert not rel_wb[5:].any()
    assert np.array_equal(acts_wb, v7_cold)

    # Test 3: inner.get_action fault caught at :1558 on warm building (where
    # router stays on warm_v10_fused and returns a dummy action without replacing inner)
    v7_warm, _, _ = _roll(SCEN_WARM_C2, "v7", steps=144)
    acts_ga, pol_ga, rel_ga = _roll(
        SCEN_WARM_C2, "v9", steps=144, spoil_mode="router_get_action", spoil_at=5
    )
    assert pol_ga.sensor_failures == 1
    assert pol_ga.swallowed_sensor_errors == 1
    assert not rel_ga[5:].any()
    assert np.array_equal(acts_ga, v7_warm)


def test_runs_without_floor_plan() -> None:
    """No floor plan: V9 keeps working cleanly with valid bounded actions."""
    acts, pol, _ = _roll(SCEN_PHX_C2, "v9", steps=200, blind=True)
    assert np.isfinite(acts).all() and np.abs(acts).max() <= 1.0
    assert pol.sensor_failures == 0, pol.sensor_error
    assert pol.swallowed_sensor_errors == 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn) and (
            len(sys.argv) == 1 or name in sys.argv[1:]
        ):
            fn()
            print(f"PASS {name}")
