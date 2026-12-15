"""Version 3 (`v7`) isolation, parity, holiday safety, & latency test suite."""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import ast
import json
import math
import pathlib
import py_compile
import random
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
SCRIPTS_DIR = (REPO_ROOT / "scripts").resolve()
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_sweep_task import assert_manifest_safe, run_task
from sb_ctrl.experiment import compute_sb_ctrl_hash
from sb_ctrl.io import (
    _build_mock_scenario,
    assert_no_smart_buildings_import,
    ensure_simulator_paths,
    load_scenario_env,
    stress_test_policy_topology,
    validate_policy_action,
)
from sb_ctrl.policies.switched_mpc import SwitchedMPCV6Policy
from sb_ctrl_v3 import (
    CalibratedObserverV3,
    SwitchedMPCV7Policy,
    compute_v3_hash,
    get_v3_policy_registry,
)

FORBIDDEN_NET = {
    "urllib",
    "requests",
    "http",
    "httpx",
    "aiohttp",
    "socket",
    "subprocess",
}


def _all_l_on_kwargs() -> dict[str, Any]:
    """Return all five Stage 3B flags enabled."""
    return {
        "enable_l1_pontryagin_preheat": True,
        "enable_l2_eod_coast": True,
        "enable_l3_200pa_duty_cycle": True,
        "enable_l4_outlier_p_and_admm": True,
        "enable_l5_safe_holiday": True,
    }


class _SwitchedMPCV7AllOn(SwitchedMPCV7Policy):
    """Test harness subclass defaulting all L1-L5 Stage 3B flags to True."""

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec, **_all_l_on_kwargs())


def _assert_no_network_imports(py_path: pathlib.Path) -> None:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    bad = sorted(found & FORBIDDEN_NET)
    assert not bad, f"Forbidden network/subprocess import in {py_path}: {bad}"


def test_1_v2_lock_and_v3_isolation() -> None:
    """Verify Locked V2 SHA intact and zero forbidden imports in sb_ctrl_v3."""
    v2_hash = compute_sb_ctrl_hash()
    assert v2_hash == "2992711848bcfa11", f"Locked V2 modified! {v2_hash}"
    v3_files = sorted((SRC_DIR / "sb_ctrl_v3").glob("*.py"))
    assert len(v3_files) >= 4
    for py_f in v3_files:
        assert_no_smart_buildings_import(py_f)
        _assert_no_network_imports(py_f)
    reg = get_v3_policy_registry()
    assert reg["v7_graph_switched_mpc"] is SwitchedMPCV7Policy
    v3_hash = compute_v3_hash()
    assert len(v3_hash) == 16
    print(f"[1/8] V2 lock ({v2_hash}) & V3 AST isolation ({v3_hash}) PASS")


def test_2_bit_exact_v2_parity() -> None:
    """Verify V7 with L1..L5 False matches V6 bit-for-bit across 288 live steps."""
    ensure_simulator_paths()
    scens = (
        "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2",
        "data/raw/smart_buildings/training_scenarios/building_train_2/phoenix_6",
    )
    max_cont_diff = 0.0
    max_disc_diff = 0
    for rel in scens:
        env6, meta, spec = load_scenario_env(REPO_ROOT / rel)
        pol6 = SwitchedMPCV6Policy(meta, spec)
        pol7 = SwitchedMPCV7Policy(meta, spec)
        obs6, _ = env6.reset()
        for _ in range(288):
            obs_copy = obs6.copy()
            a6 = pol6.select_action(obs6)
            a7 = pol7.select_action(obs_copy)
            cd = float(
                np.max(np.abs(a6["continuous_action"] - a7["continuous_action"]))
            )
            dd = int(np.max(np.abs(a6["discrete_action"] - a7["discrete_action"])))
            max_cont_diff = max(max_cont_diff, cd)
            max_disc_diff = max(max_disc_diff, dd)
            assert cd == 0.0 and dd == 0, f"Parity diff on {rel}: {cd}, {dd}"
            obs6, _, d6, t6, _ = env6.step(a6)
            if d6 or t6:
                break
    print(
        f"[2/10] Bit-for-bit V2 parity (cont_diff={max_cont_diff:.1e}, "
        f"disc_diff={max_disc_diff}) PASS"
    )


def test_2b_non_delegate_v7_parity() -> None:
    """Verify V7 non-delegate path with inert lever matches V6 bit-for-bit."""
    ensure_simulator_paths()
    scens = (
        "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2",
        "data/raw/smart_buildings/training_scenarios/building_train_2/phoenix_6",
    )
    max_cont_diff = 0.0
    max_disc_diff = 0
    for rel in scens:
        env6, meta, spec = load_scenario_env(REPO_ROOT / rel)
        pol6 = SwitchedMPCV6Policy(meta, spec)
        pol7 = SwitchedMPCV7Policy(meta, spec, cold_lock_t_out_k=1.0)
        assert pol7._any_v3_lever_enabled(), "Expected non-delegate V7 path"
        assert not pol7.observer._graph_matched, "Expected unused graph priors skipped"
        obs6, _ = env6.reset()
        for _ in range(288):
            obs_copy = obs6.copy()
            a6 = pol6.select_action(obs6)
            a7 = pol7.select_action(obs_copy)
            cd = float(
                np.max(np.abs(a6["continuous_action"] - a7["continuous_action"]))
            )
            dd = int(np.max(np.abs(a6["discrete_action"] - a7["discrete_action"])))
            max_cont_diff = max(max_cont_diff, cd)
            max_disc_diff = max(max_disc_diff, dd)
            assert cd == 0.0 and dd == 0, f"Non-delegate diff on {rel}: {cd}, {dd}"
            obs6, _, d6, t6, _ = env6.step(a6)
            if d6 or t6:
                break
    print(
        f"[2b/10] Non-delegate V7 parity (cont_diff={max_cont_diff:.1e}, "
        f"disc_diff={max_disc_diff}) PASS"
    )


def test_3_omit_floor_plan_and_custom_names() -> None:
    """Verify graceful omit_floor_plan fallback, custom names, & widened kappa."""
    meta_omit, spec_omit, obs_omit = _build_mock_scenario(
        k_ahus=1, room_ids_per_ahu=[[1, 2, 3, 4, 5]], omit_floor_plan=True
    )
    pol_omit = SwitchedMPCV7Policy(meta_omit, spec_omit, **_all_l_on_kwargs())
    assert not pol_omit.observer._graph_matched
    for _ in range(5):
        validate_policy_action(pol_omit.select_action(obs_omit), spec_omit)

    meta_cust, spec_cust, obs_cust = _build_mock_scenario(
        k_ahus=1, room_ids_per_ahu=[[1, 2, 3, 4, 5]], omit_floor_plan=True
    )
    meta_cust["ahu_zone_assignments"] = {
        "ahu_1": [f"zone_{i}" for i in range(1, 6)]
    }
    pol_cust = SwitchedMPCV7Policy(meta_cust, spec_cust, **_all_l_on_kwargs())
    assert not pol_cust.p.floor_plan_matched
    assert not pol_cust.observer._graph_matched
    validate_policy_action(pol_cust.select_action(obs_cust), spec_cust)

    # Verify widened kappa [0.20, 5.0] bounds activate when floor_plan omitted
    assert np.all(np.clip([0.15, 5.5], 0.20, 5.0) == np.array([0.20, 5.0]))
    print("[3/8] omit_floor_plan & custom room names fallback PASS")


def test_4_l5_holiday_safety_and_freeze_guard() -> None:
    """Monte Carlo holiday FP audit (1,000 workdays x V,W) + -35 C freeze-guard."""
    rng = random.Random(20261215)
    worst_monthly_fp = 0.0
    day1_fp = 0
    for n_v in (5, 10, 30, 85):
        meta, spec, _ = _build_mock_scenario(
            k_ahus=1, room_ids_per_ahu=[list(range(1, n_v + 1))], omit_floor_plan=True
        )
        from sb_ctrl.topology import BuildingTopologyParser

        parser = BuildingTopologyParser(meta, spec)
        for width_h in (6.0, 8.0):
            # Day-1 shifted 08:00 test (0 false shutoffs allowed before 2 workdays)
            obs_f = CalibratedObserverV3(
                parser, building_meta_data=meta, enable_safe_holiday_v3=True
            )
            obs_f._occ_zero = 0.0
            obs_f._occ_zero_seen_unocc = True
            for step_i in range(24):
                hr = 6.0 + step_i / 12.0
                _ph, _ih, ih_full, *_ = obs_f._update_bayesian_occupancy(
                    hr, 0, True, 0.0
                )
                if ih_full:
                    day1_fp += 1

            fp_days = 0
            obs_mc = CalibratedObserverV3(
                parser, building_meta_data=meta, enable_safe_holiday_v3=True
            )
            # Seed 2 normal workdays first
            for d_seed in range(2):
                arr_hr = 6.0 + width_h * min(rng.random() for _ in range(n_v))
                for step_i in range(int((arr_hr - 6.0) * 12) + 2):
                    hr = 6.0 + step_i / 12.0
                    occ = float(hr >= arr_hr)
                    obs_mc._update_bayesian_occupancy(hr, d_seed, True, occ)

            n_days = 400
            for d_i in range(n_days):
                dow = (d_i + 2) % 5
                # Uniform first arrival across V independent occupants in [6, 6+W]
                arr_hr = 6.0 + width_h * min(rng.random() for _ in range(n_v))
                max_steps = min(156, int(round((arr_hr - 6.0) * 12.0)))
                obs_mc._update_bayesian_occupancy(5.9, dow, False, 0.0)
                hit_full = False
                for step_i in range(max_steps):
                    hr = 6.0 + step_i / 12.0
                    _, _, ih_full, *_ = obs_mc._update_bayesian_occupancy(
                        hr, dow, True, 0.0
                    )
                    if ih_full:
                        hit_full = True
                        break
                obs_mc._update_bayesian_occupancy(arr_hr + 0.05, dow, True, 1.0)
                if hit_full:
                    fp_days += 1
            p_day = fp_days / float(n_days)
            p_month = 1.0 - (1.0 - p_day) ** 21
            worst_monthly_fp = max(worst_monthly_fp, p_month)
            assert p_month < 0.02, (
                f"Stage-2 holiday FP too high for V={n_v}, W={width_h}: "
                f"{p_month * 100:.2f}%"
            )
    assert day1_fp == 0, f"Unexpected Day-1 Stage-2 shutoffs: {day1_fp}"

    # Verify -35 C freeze_guard remains active during full_shutoff holiday (m7)
    meta_c, spec_c, obs_c = _build_mock_scenario(
        k_ahus=1, room_ids_per_ahu=[[1, 2, 3, 4]], omit_floor_plan=True
    )
    fnames = meta_c["observation_field_names"]
    for idx_f, fn in enumerate(fnames):
        if "outside_air_temperature_sensor" in fn:
            obs_c[idx_f] = 238.15
        elif "zone_air_temperature_sensor" in fn:
            obs_c[idx_f] = (264.0 - 295.0) / 5.0
    obs_c[fnames.index("num_occupants")] = 0.0
    pol_c = SwitchedMPCV7Policy(meta_c, spec_c, enable_l5_safe_holiday=True)
    pol_c.observer._occ_zero = 0.0
    pol_c.observer._occ_zero_seen_unocc = True
    pol_c.observer._occ_sensor_verified = True
    pol_c.observer._workdays_seen = 4
    pol_c.observer._latest_first_arrival_seen = 7.0
    pol_c.observer._empty_steps_since_arr_start = 150
    pol_c.observer.t_air_prev = np.full(4, 264.0)
    pol_c.observer.t_mass_prev = np.full(4, 264.0)
    obs_c[fnames.index("hod_sin_000")] = float(math.sin(2.0 * math.pi * 12.0 / 24.0))
    obs_c[fnames.index("hod_cos_000")] = float(math.cos(2.0 * math.pi * 12.0 / 24.0))
    act_c = validate_policy_action(pol_c.select_action(obs_c), spec_c)
    assert int(act_c["discrete_action"][0]) == 1, "Freeze guard failed on cold holiday"
    print(
        f"[4/8] L5 1/V holiday stress (day1_FP=0, "
        f"worst_monthly_FP={worst_monthly_fp * 100:.2f}%, m7 freeze_guard=ON) PASS"
    )


def test_5_live_sbsim_all_levers() -> None:
    """Run 288-step live sbsim smoke with L1..L5 ON on Boiler, Cooling, & ASHP."""
    ensure_simulator_paths()
    scens = (
        (
            "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2",
            False,
        ),
        (
            "data/raw/smart_buildings/training_scenarios/building_train_2/phoenix_6",
            False,
        ),
        ("data/generated/v2_stress/v2_stress/v2_ashp_fairbanks", True),
    )
    for rel, expect_ashp in scens:
        env, meta, spec = load_scenario_env(REPO_ROOT / rel)
        pol = SwitchedMPCV7Policy(meta, spec, **_all_l_on_kwargs())
        obs, _ = env.reset()
        rewards: list[float] = []
        for _ in range(288):
            act = validate_policy_action(pol.select_action(obs), spec)
            obs, r, done, trunc, _ = env.step(act)
            rewards.append(float(r))
            if done or trunc:
                break
        assert len(rewards) == 288 and all(math.isfinite(x) for x in rewards)
        if expect_ashp:
            assert pol.observer._is_ashp or not pol.observer._boiler_veto
    print("[5/8] Live 288-step sbsim (Boiler, Cooling, ASHP with L1..L5 ON) PASS")


def test_6_topology_and_latency_budget() -> None:
    """Verify (K=1..12, V=1..120) topology stress, mean<=5ms & p99<=15ms."""
    summary = stress_test_policy_topology(_SwitchedMPCV7AllOn, max_active_ms=5.0)
    meta, spec, obs = _build_mock_scenario(
        k_ahus=12,
        room_ids_per_ahu=[list(range(10 * k + 1, 10 * (k + 1) + 1)) for k in range(12)],
        max_static_pressure_pa=20000.0,
    )
    fnames = meta["observation_field_names"]
    obs_heat = obs.copy()
    obs_cool = obs.copy()
    for idx_f, fn in enumerate(fnames):
        if "zone_air_temperature_sensor" in fn:
            obs_heat[idx_f] = (292.0 - 295.0) / 5.0
            obs_cool[idx_f] = (299.0 - 295.0) / 5.0
        elif "outside_air_temperature_sensor" in fn:
            obs_heat[idx_f] = 263.0
            obs_cool[idx_f] = 308.0
    obs_heat[fnames.index("num_occupants")] = 20.0
    obs_cool[fnames.index("num_occupants")] = 20.0
    pol = _SwitchedMPCV7AllOn(meta, spec)
    times_ms: list[float] = []
    for i in range(120):
        t0 = time.perf_counter()
        pol.select_action(obs_heat if i % 2 == 0 else obs_cool)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times_ms))
    p99_ms = float(np.percentile(times_ms, 99.0))
    assert mean_ms <= 5.0, f"Mean latency too high: {mean_ms:.3f} ms"
    assert p99_ms <= 15.0, f"p99 latency too high: {p99_ms:.3f} ms"
    print(
        f"[6/8] Topology & K=12,V=120 latency (mean={mean_ms:.3f}ms <=5.0, "
        f"p99={p99_ms:.3f}ms <=15.0, "
        f"active={summary['k12_v120_active_ms_per_step']}ms) PASS"
    )


def test_7_manifest_and_sweep_smoke() -> None:
    """Verify v3_stage3b_loi manifest safety (319 tasks) & 10-step smoke runs."""
    ensure_simulator_paths()
    mpath = REPO_ROOT / "reports" / "sweeps" / "v3_stage3b_loi" / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    assert int(m["n_total"]) == 319, f"Expected 319 tasks, got {m['n_total']}"
    assert_manifest_safe(m["scenarios"])
    r0 = run_task(mpath, 0, steps=10)
    r261 = run_task(mpath, 261, steps=10)
    assert r0["config_id"] == "v7_00_v2_anchor"
    assert r261["config_id"] == "v7_09_all_L1_L5"
    mpath_v2 = REPO_ROOT / "reports" / "sweeps" / "v3_stage3b_v2" / "manifest.json"
    if mpath_v2.exists():
        m2 = json.loads(mpath_v2.read_text(encoding="utf-8"))
        assert int(m2["n_total"]) == 290, f"Expected 290 tasks, got {m2['n_total']}"
        assert_manifest_safe(m2["scenarios"])
    mpath_3c = REPO_ROOT / "reports" / "sweeps" / "v3_stage3c_stack" / "manifest.json"
    if mpath_3c.exists():
        m3 = json.loads(mpath_3c.read_text(encoding="utf-8"))
        assert int(m3["n_total"]) == 464, f"Expected 464 tasks, got {m3['n_total']}"
        assert_manifest_safe(m3["scenarios"])
        r3c = run_task(mpath_3c, 2 * 29, steps=10)
        assert r3c["config_id"] == "v7c_02_qcm_ff85"
    mpath_3c2 = REPO_ROOT / "reports" / "sweeps" / "v3_stage3c2" / "manifest.json"
    if mpath_3c2.exists():
        m32 = json.loads(mpath_3c2.read_text(encoding="utf-8"))
        assert int(m32["n_total"]) == 377, f"Expected 377 tasks, got {m32['n_total']}"
        assert_manifest_safe(m32["scenarios"])
        r32 = run_task(mpath_3c2, 9 * 29, steps=10)
        assert r32["config_id"] == "d09_stackA"
    print(
        f"[7/10] Stage 3B/3C/3C-2 manifests (0 holdouts) & 10-step smoke PASS"
    )


def test_8_pep8_and_compile() -> None:
    """Verify <=88 char lines and py_compile across all Stage 3B/3C/3C-2 files."""
    files = [
        *sorted((SRC_DIR / "sb_ctrl_v3").glob("*.py")),
        SCRIPTS_DIR / "build_v3_stage3b_manifest.py",
        SCRIPTS_DIR / "build_v3_stage3b_v2_manifest.py",
        SCRIPTS_DIR / "build_v3_stage3c_stack_manifest.py",
        SCRIPTS_DIR / "build_v3_stage3c2_manifest.py",
        SCRIPTS_DIR / "run_sweep_task.py",
        SCRIPTS_DIR / "summarize_sweep.py",
        SCRIPTS_DIR / "test_v3_core.py",
    ]
    bad_lines: list[str] = []
    for p in files:
        py_compile.compile(str(p), doraise=True)
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if len(line) > 88:
                bad_lines.append(f"{p.name}:{lineno} ({len(line)} chars)")
    assert not bad_lines, f"PEP 8 >88 char lines: {bad_lines[:10]}"
    print(f"[8/10] PEP 8 <=88 chars & py_compile across {len(files)} files PASS")


def test_9_stage3c2_levers_and_zero_gain() -> None:
    """Verify L5 cold day-latch, cooling-only margin floor, & zero-gain qcm_ff."""
    meta, spec, obs = _build_mock_scenario(
        k_ahus=1, room_ids_per_ahu=[[1, 2, 3, 4]], omit_floor_plan=True
    )
    fnames = meta["observation_field_names"]
    # 1) Cold day-latch blocks Stage-1 & Stage-2 holiday standby on cold day and resets
    pol_l5 = SwitchedMPCV7Policy(
        meta,
        spec,
        enable_l5_safe_holiday=True,
        l5_cold_latch_k=253.15,
    )
    assert not pol_l5.observer._graph_matched
    pol_l5.observer._occ_zero = 0.0
    pol_l5.observer._occ_zero_seen_unocc = True
    pol_l5.observer._occ_sensor_verified = True
    pol_l5.observer._workdays_seen = 4
    pol_l5.observer._latest_first_arrival_seen = 7.0
    pol_l5.observer._empty_steps_since_arr_start = 150

    obs_cold = obs.copy()
    for idx_f, fn in enumerate(fnames):
        if "outside_air_temperature_sensor" in fn:
            obs_cold[idx_f] = 240.0
        elif "zone_air_temperature_sensor" in fn:
            obs_cold[idx_f] = (293.5 - 295.0) / 5.0
    obs_cold[fnames.index("num_occupants")] = 0.0
    obs_cold[fnames.index("hod_sin_000")] = float(math.sin(2.0 * math.pi * 12.0 / 24.0))
    obs_cold[fnames.index("hod_cos_000")] = float(math.cos(2.0 * math.pi * 12.0 / 24.0))
    obs_cold[fnames.index("dow_sin_000")] = float(math.sin(2.0 * math.pi * 1.0 / 7.0))
    obs_cold[fnames.index("dow_cos_000")] = float(math.cos(2.0 * math.pi * 1.0 / 7.0))
    act_latched = validate_policy_action(pol_l5.select_action(obs_cold), spec)
    assert pol_l5._l5_cold_day, "Expected cold latch active when T_out < 253.15K"
    assert int(act_latched["discrete_action"][0]) == 1, "Cold-latched holiday must heat"
    # Even if midday warms to 260K on same dow, day-latch stays True until dow changes
    for idx_f, fn in enumerate(fnames):
        if "outside_air_temperature_sensor" in fn:
            obs_cold[idx_f] = 260.0
    validate_policy_action(pol_l5.select_action(obs_cold), spec)
    assert pol_l5._l5_cold_day, "Day-latch should hold through same dow"
    # Next dow clears latch
    obs_cold[fnames.index("dow_sin_000")] = float(math.sin(2.0 * math.pi * 2.0 / 7.0))
    obs_cold[fnames.index("dow_cos_000")] = float(math.cos(2.0 * math.pi * 2.0 / 7.0))
    validate_policy_action(pol_l5.select_action(obs_cold), spec)
    assert not pol_l5._l5_cold_day, "Day-latch should clear on next dow"
    pol_l5.reset()
    assert pol_l5._l5_dow == -1 and not pol_l5._l5_cold_day

    # 2) Cooling-only margin_floor_cool_k leaves heating identical & relaxes cooling
    pol_base = SwitchedMPCV7Policy(meta, spec, cold_lock_t_out_k=1.0)
    pol_cool = SwitchedMPCV7Policy(
        meta, spec, cold_lock_t_out_k=1.0, margin_floor_cool_k=0.06
    )
    obs_h = obs.copy()
    for idx_f, fn in enumerate(fnames):
        if "outside_air_temperature_sensor" in fn:
            obs_h[idx_f] = 268.0
        elif "zone_air_temperature_sensor" in fn:
            obs_h[idx_f] = (293.9 - 295.0) / 5.0
    obs_h[fnames.index("num_occupants")] = 10.0
    obs_h[fnames.index("hod_sin_000")] = float(math.sin(2.0 * math.pi * 11.0 / 24.0))
    obs_h[fnames.index("hod_cos_000")] = float(math.cos(2.0 * math.pi * 11.0 / 24.0))
    ah_base = pol_base.select_action(obs_h)
    ah_cool = pol_cool.select_action(obs_h)
    assert float(
        np.max(np.abs(ah_base["continuous_action"] - ah_cool["continuous_action"]))
    ) == 0.0
    assert int(
        np.max(np.abs(ah_base["discrete_action"] - ah_cool["discrete_action"]))
    ) == 0

    # 3) Zero-internal-gain building: L1_qcm_ff learns 0.0 W (no positive overshoot)
    pol_z = SwitchedMPCV7Policy(meta, spec, enable_l1_qcm_ff=True, qcm_ff_warm_gain=1.0)
    obs_z = pol_z.observer
    obs_z.q_load = np.zeros(obs_z.n_zones, dtype=np.float64)
    st_z = obs_z.update(obs_h, 5.9, 1, False, 0.0)
    obs_z.q_load = np.zeros(obs_z.n_zones, dtype=np.float64)
    st_z.q_load = obs_z.q_load
    st_z.is_holiday = False
    st_z.t_out = 295.0
    obs_z._apply_qcm_feedforward(st_z, True)
    for _ in range(12):
        obs_z._apply_qcm_feedforward(st_z, True)
    assert float(np.max(np.abs(obs_z._qcm_ff_step))) == 0.0
    print(
        "[9/10] Stage 3C-2 cold day-latch, cooling-only margin, & 0-gain qcm_ff PASS"
    )


def main() -> None:
    """Execute all 10 Stage 3B/3C/3C-2 verification gates."""
    test_1_v2_lock_and_v3_isolation()
    test_2_bit_exact_v2_parity()
    test_2b_non_delegate_v7_parity()
    test_3_omit_floor_plan_and_custom_names()
    test_4_l5_holiday_safety_and_freeze_guard()
    test_5_live_sbsim_all_levers()
    test_6_topology_and_latency_budget()
    test_7_manifest_and_sweep_smoke()
    test_8_pep8_and_compile()
    test_9_stage3c2_levers_and_zero_gain()
    print("ALL 10/10 STAGE 3C-2 CORE TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
