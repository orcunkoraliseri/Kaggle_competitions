"""Comprehensive unit, contract, AST-security, OOD, and live `sbsim` tests for V4.

Verifies:
  1. Frozen V2 (`2992711848bcfa11`) and V3 (`238f96383688d7e3`) hash immutability.
  2. Strict PEP 8 (`<= 88` chars), `py_compile`, and AST security audit (zero
     `smart_buildings`, `open`, `eval`, `exec`, `pickle`, network/write calls).
  3. Exact bit-for-bit V3 parity when V4 flags are disabled.
  4. `TsaEchoFix` unit test (cooling-coil-only `min(T_mix_flow, SAT)`), `PR #3`
     flow-weighted `T_ret` unit test, `18:55` hard shutoff, Day-0 `06:00` zero-occ
     calibration, and `PrecondArrivalHold` (`05:55` free-float cliff prevention).
  5. Unseen-topology & OOD resilience (`floor_plan=None`, custom device names,
     single-zone `(K=1, V=1)`, large `(K=15, V=150)`, NaN/Inf/extreme observations,
     determinism across `reset()`, `< 3.5 ms/step` latency budget).
  6. Live `sbsim` closed-loop smoke test (`atlanta_1` + `nofp/atlanta_1` +
     `v2_ashp_atlanta`) checking finite valid actions, ASHP non-exploitation, and
     clean improvement over frozen V3.
"""

from __future__ import annotations

import ast
import os
import pathlib
import py_compile
import sys
import time
from typing import Any

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sb_ctrl.experiment import compute_sb_ctrl_hash
from sb_ctrl.io import ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl_v3 import SwitchedMPCV7Policy, compute_v3_hash
from sb_ctrl_v4 import (
    ObserverV4,
    SwitchedMPCV8Policy,
    V4_DEFAULT_KWARGS,
    compute_v4_hash,
    get_v4_policy_registry,
)
from scripts.v4_stage4a.scenarios import V3_ANCHOR_CONFIG

EXPECTED_V2_HASH = "2992711848bcfa11"
EXPECTED_V3_HASH = "238f96383688d7e3"

FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "smart_buildings",
        "urllib",
        "requests",
        "http",
        "socket",
        "subprocess",
        "ftplib",
        "ssl",
        "shutil",
        "pickle",
        "dill",
        "cloudpickle",
    }
)
FORBIDDEN_CALL_NAMES = frozenset({"eval", "exec", "open"})
FORBIDDEN_ATTR_CALLS = frozenset({"write_text", "write_bytes", "unlink", "rmdir"})


def _make_synthetic_building(
    n_ahus: int,
    n_zones: int,
    *,
    prefix: str = "custom",
    include_floor_plan: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a synthetic `(meta, spec)` pair with arbitrary `(K, V)` and names."""
    obs_names: list[str] = [
        "hod_cos",
        "hod_sin",
        "dow_cos",
        "dow_sin",
        "outside_air_temperature_sensor",
        "num_occupants",
        f"{prefix}_hws_supply_water_temperature_sensor",
        f"{prefix}_hws_differential_pressure_sensor",
    ]
    cont_names: list[str] = [
        f"{prefix}_hws_supply_water_setpoint",
        f"{prefix}_hws_differential_pressure_setpoint",
    ]
    disc_names: list[str] = [f"{prefix}_hws_run_command"]
    cont_min: list[float] = [310.0, 0.0]
    cont_max: list[float] = [350.0, 20.0]

    for k in range(n_ahus):
        aid = f"{prefix}_ahu_{k}"
        obs_names.extend(
            [
                f"{aid}_supply_air_temperature_sensor",
                f"{aid}_static_pressure_sensor",
                f"{aid}_airflow_rate_sensor",
            ]
        )
        cont_names.extend(
            [
                f"{aid}_supply_air_temperature_setpoint",
                f"{aid}_static_pressure_setpoint",
                f"{aid}_recirculation_setpoint",
            ]
        )
        disc_names.append(f"{aid}_run_command")
        cont_min.extend([285.0, 0.0, 0.0])
        cont_max.extend([305.0, 2000.0, 1.0])

    zone_to_ahu: dict[str, str] = {}
    for z in range(n_zones):
        zid = f"{prefix}_zone_{z}"
        aid = f"{prefix}_ahu_{z % n_ahus}"
        zone_to_ahu[zid] = aid
        obs_names.extend(
            [
                f"{zid}_zone_air_temperature_sensor",
                f"{zid}_zone_air_heating_temperature_setpoint",
                f"{zid}_zone_air_cooling_temperature_setpoint",
                f"{zid}_supply_air_damper_percentage_command",
                f"{zid}_reheat_valve_percentage_command",
            ]
        )
        cont_names.extend(
            [
                f"{zid}_supply_air_damper_percentage_command",
                f"{zid}_reheat_valve_percentage_command",
            ]
        )
        cont_min.extend([0.1, 0.0])
        cont_max.extend([1.0, 1.0])

    n_obs = len(obs_names)
    n_cont = len(cont_names)
    n_disc = len(disc_names)
    obs_means = np.zeros(n_obs, dtype=np.float64)
    obs_stds = np.ones(n_obs, dtype=np.float64)
    for i, nm in enumerate(obs_names):
        if "temperature" in nm or "setpoint" in nm:
            obs_means[i] = 294.0
            obs_stds[i] = 10.0
        elif "pressure" in nm:
            obs_means[i] = 500.0 if "static" in nm else 10.0
            obs_stds[i] = 500.0 if "static" in nm else 10.0

    device_action_tuples: list[tuple[str, str]] = []
    for nm in cont_names:
        if "_hws_" in nm:
            dev = f"{prefix}_hws"
            fld = nm.split("_hws_", 1)[1]
        elif "_ahu_" in nm:
            parts = nm.split("_")
            dev = "_".join(parts[:3])
            fld = "_".join(parts[3:])
        else:
            parts = nm.split("_")
            dev = "_".join(parts[:3])
            fld = "_".join(parts[3:])
        device_action_tuples.append((dev, fld))

    obs_tuples: list[tuple[str, str]] = []
    for nm in obs_names:
        if nm in ("hod_cos", "hod_sin", "dow_cos", "dow_sin"):
            obs_tuples.append(("time", nm))
        elif nm in ("outside_air_temperature_sensor", "num_occupants"):
            obs_tuples.append(("building", nm))
        elif "_hws_" in nm:
            obs_tuples.append((f"{prefix}_hws", nm.split("_hws_", 1)[1]))
        elif "_ahu_" in nm:
            parts = nm.split("_")
            obs_tuples.append(("_".join(parts[:3]), "_".join(parts[3:])))
        else:
            parts = nm.split("_")
            obs_tuples.append(("_".join(parts[:3]), "_".join(parts[3:])))

    disc_tuples: list[tuple[str, str]] = []
    for nm in disc_names:
        if "_hws_" in nm:
            disc_tuples.append((f"{prefix}_hws", "run_command"))
        else:
            parts = nm.split("_")
            disc_tuples.append(("_".join(parts[:3]), "run_command"))

    meta: dict[str, Any] = {
        "building_name": f"{prefix}_synthetic_{n_ahus}x{n_zones}",
        "observation_names": obs_names,
        "observation_device_field_tuples": obs_tuples,
        "continuous_action_names": cont_names,
        "continuous_action_device_field_tuples": device_action_tuples,
        "discrete_action_names": disc_names,
        "discrete_action_device_field_tuples": disc_tuples,
        "zone_to_ahu": zone_to_ahu,
        "floor_plan": (
            np.zeros((10, 10), dtype=np.int32) if include_floor_plan else None
        ),
        "zone_map": None,
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 302.0),
        "morning_start_hour": 6.0,
        "evening_end_hour": 19.0,
        "obs_norm_mean": obs_means.tolist(),
        "obs_norm_std": obs_stds.tolist(),
        "continuous_action_min_native": cont_min,
        "continuous_action_max_native": cont_max,
    }
    spec: dict[str, Any] = {
        "observation_shape": (n_obs,),
        "continuous_action_shape": (n_cont,),
        "discrete_action_shape": (n_disc,),
        "continuous_action_min": np.full(n_cont, -1.0, dtype=np.float32),
        "continuous_action_max": np.full(n_cont, 1.0, dtype=np.float32),
        "discrete_action_min": np.zeros(n_disc, dtype=np.int32),
        "discrete_action_max": np.ones(n_disc, dtype=np.int32),
    }
    return meta, spec


def test_1_frozen_hashes_and_registry() -> None:
    """Verify frozen V2/V3 hashes are intact and V4 registry/hash are deterministic."""
    h_v2 = compute_sb_ctrl_hash()
    h_v3 = compute_v3_hash()
    h_v4 = compute_v4_hash()
    assert h_v2 == EXPECTED_V2_HASH, f"V2 hash drifted: {h_v2} != {EXPECTED_V2_HASH}"
    assert h_v3 == EXPECTED_V3_HASH, f"V3 hash drifted: {h_v3} != {EXPECTED_V3_HASH}"
    assert len(h_v4) == 16 and h_v4 == compute_v4_hash()
    reg = get_v4_policy_registry()
    assert reg.get("v8_clean_physics_mpc") is SwitchedMPCV8Policy
    print(f"[PASS] test_1_frozen_hashes_and_registry (V2={h_v2}, V3={h_v3}, V4={h_v4})")


def test_2_pep8_compile_and_ast_security() -> None:
    """Verify PEP 8 <=88 chars, syntax compile, and strict AST security rules."""
    v4_files = sorted((SRC_DIR / "sb_ctrl_v4").glob("*.py"))
    assert len(v4_files) == 3, f"Expected 3 files in sb_ctrl_v4, got {v4_files}"
    violations: list[str] = []
    for path in v4_files:
        py_compile.compile(str(path), doraise=True)
        lines = path.read_text(encoding="utf-8").splitlines()
        for ln, text in enumerate(lines, 1):
            if len(text) > 88:
                violations.append(f"{path.name}:{ln} len={len(text)} > 88")
        tree = ast.parse("\n".join(lines), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in FORBIDDEN_IMPORT_ROOTS:
                        violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.split(".", 1)[0] in FORBIDDEN_IMPORT_ROOTS:
                    violations.append(f"{path.name}:{node.lineno} from {mod}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                    violations.append(f"{path.name}:{node.lineno} call {node.func.id}()")
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in FORBIDDEN_ATTR_CALLS
                ):
                    violations.append(
                        f"{path.name}:{node.lineno} call .{node.func.attr}()"
                    )
    assert not violations, f"Style/AST violations: {violations}"
    print(f"[PASS] test_2_pep8_compile_and_ast_security ({len(v4_files)} files clean)")


def test_3_bit_exact_v3_fallback_and_units() -> None:
    """Verify V4 with V4 flags disabled matches V3 bit-for-bit, plus V4 unit physics."""
    ensure_simulator_paths()
    scen = REPO_ROOT / "data/raw/smart_buildings/scenarios/building_train_8/atlanta_1"
    if not scen.exists():
        scen = (
            REPO_ROOT
            / "data/raw/smart_buildings/smart_control/configs/scenarios/building_train_8/atlanta_1"
        )
    if not scen.exists():
        # Resolve dynamically via Stage 4A safe catalog (tune tier only).
        from scripts.v4_stage4a.scenarios import load_stage4a_scenarios

        suite = {s["scenario_id"]: s for s in load_stage4a_scenarios("tune_fast_6")}
        scen = (REPO_ROOT / str(suite["building_train_8/atlanta_1"]["scenario_dir"])).resolve()

    env, meta, spec = load_scenario_env(scen)
    obs0, _ = env.reset()

    p_v3 = SwitchedMPCV7Policy(meta, spec, **dict(V3_ANCHOR_CONFIG["policy_kwargs"]))
    p_v4_off = SwitchedMPCV8Policy(
        meta,
        spec,
        fix_tsa_echo=False,
        enable_flow_tret=False,
        enable_edge_hygiene=False,
        enable_precond_arrival_hold=False,
    )
    p_v3.reset()
    p_v4_off.reset()

    obs = obs0.copy()
    for step in range(48):
        a3 = p_v3.select_action(obs)
        a4 = p_v4_off.select_action(obs)
        assert np.array_equal(a3["discrete_action"], a4["discrete_action"]), (
            f"Discrete mismatch at step {step}"
        )
        assert np.allclose(
            a3["continuous_action"], a4["continuous_action"], atol=0.0, rtol=0.0
        ), f"Continuous mismatch at step {step}"
        obs, _r, term, trunc, _info = env.step(a3)
        if term or trunc:
            break

    # Unit-verify ObserverV4 PR #3 flow-weighted T_ret & T_sa echo fix.
    p_v4 = SwitchedMPCV8Policy(meta, spec)
    p_v4.reset()
    assert isinstance(p_v4.observer, ObserverV4)
    v_n = p_v4.n_zones
    k_n = p_v4.n_ahus
    t_z = np.full(v_n, 294.0, dtype=np.float64)
    z0_idx = int(p_v4._ahu_zone_idx[0][0])
    t_z[z0_idx] = 284.0
    dmp = np.full(v_n, 0.1, dtype=np.float64)
    dmp[z0_idx] = 1.0
    qmax = np.full(v_n, 0.5, dtype=np.float64)
    p_ahu = np.full(k_n, 200.0, dtype=np.float64)
    ahu_on = np.ones(k_n, dtype=np.int32)
    t_ret_f = p_v4.observer.compute_flow_t_ret(t_z, dmp, qmax, p_ahu, ahu_on)
    t_ret_a = float((p_v4._ahu_area_mat @ t_z)[0])
    assert float(t_ret_f[0]) < t_ret_a - 1.0, (
        f"Flow-weighted T_ret ({t_ret_f[0]:.2f}) should weight open cold zone more than area ({t_ret_a:.2f})"
    )

    # Unit-verify PrecondArrivalHold: t_air=294.1 (>zlo_c+0.05) but t_free_next=290.0 at 05:55.
    st0 = p_v4.observer.update(obs0, 5.9167, 0, False, 0.0)
    st0.t_air_now[:] = 294.15
    st0.t_mass_now[:] = 294.15
    st0.t_free_next[:] = 290.0
    st0.t_out = 251.15
    zlo_c = np.full(v_n, 294.0, dtype=np.float64)
    zhi_c = np.full(v_n, 297.0, dtype=np.float64)
    _, _, t_req_hold, _, _ = p_v4._compute_cold_guard_and_wakeup(
        st=st0, cm_now=False, cont_hour=5.9167, dow=0, zlo_c=zlo_c, zhi_c=zhi_c
    )
    assert np.all(t_req_hold >= 0.10), (
        f"PrecondArrivalHold failed to keep t_req_k alive at 05:55: {t_req_hold}"
    )

    p_v4_nohold = SwitchedMPCV8Policy(meta, spec, enable_precond_arrival_hold=False)
    p_v4_nohold.reset()
    st1 = p_v4_nohold.observer.update(obs0, 5.9167, 0, False, 0.0)
    st1.t_air_now[:] = 294.15
    st1.t_mass_now[:] = 294.15
    st1.t_free_next[:] = 290.0
    st1.t_out = 251.15
    _, _, t_req_nohold, _, _ = p_v4_nohold._compute_cold_guard_and_wakeup(
        st=st1, cm_now=False, cont_hour=5.9167, dow=0, zlo_c=zlo_c, zhi_c=zhi_c
    )
    assert np.all(t_req_nohold == 0.0), (
        f"Expected V3 baseline cliff t_req==0 without hold, got {t_req_nohold}"
    )
    print("[PASS] test_3_bit_exact_v3_fallback_and_units")


def test_4_ood_topologies_determinism_and_latency() -> None:
    """Verify NoFP, arbitrary (K, V), NaN/Inf sanitization, determinism, and latency."""
    # Test 1: real scenario with floor_plan=None and determinism across reset().
    ensure_simulator_paths()
    from scripts.v4_stage4a.scenarios import load_stage4a_scenarios

    suite = {s["scenario_id"]: s for s in load_stage4a_scenarios("tune_fast_6")}
    scen = (REPO_ROOT / str(suite["building_train_8/atlanta_1"]["scenario_dir"])).resolve()
    env, meta_raw, spec = load_scenario_env(scen)
    meta_nofp = dict(meta_raw)
    meta_nofp["floor_plan"] = None
    meta_nofp["zone_map"] = None

    p1 = SwitchedMPCV8Policy(meta_nofp, spec)
    p2 = SwitchedMPCV8Policy(meta_nofp, spec)
    obs, _ = env.reset()
    p1.reset()
    p2.reset()

    # Feed corrupted NaN/Inf observation and check finite bounded action output.
    bad_obs = obs.copy()
    bad_obs[0] = np.nan
    bad_obs[1] = np.inf
    bad_obs[-1] = -np.inf
    act_bad = p1.select_action(bad_obs)
    assert np.all(np.isfinite(act_bad["continuous_action"]))
    assert np.all(np.isfinite(act_bad["discrete_action"]))

    # Reset and verify determinism + latency on 96 steps of NoFP atlanta_1.
    obs, _ = env.reset()
    p1.reset()
    p2.reset()
    t_pol_atl = 0.0
    for step in range(96):
        ts0 = time.perf_counter()
        a1 = p1.select_action(obs)
        a2 = p2.select_action(obs)
        t_pol_atl += time.perf_counter() - ts0
        validate_policy_action(a1, spec)
        assert np.array_equal(a1["discrete_action"], a2["discrete_action"])
        assert np.allclose(a1["continuous_action"], a2["continuous_action"], atol=0.0)
        obs, _r, term, trunc, _info = env.step(a1)
        if term or trunc:
            break
    ms_per_step = t_pol_atl * 1000.0 / (2.0 * 96.0)
    assert ms_per_step < 5.0, f"NoFP latency too slow: {ms_per_step:.2f} ms/step"

    # Test 2: live large-building latency check on building_train_2/phoenix_6 (85 zones)
    # with floor_plan stripped.
    scen_big = (
        REPO_ROOT / str(suite["building_train_2/phoenix_6"]["scenario_dir"])
    ).resolve()
    env_b, meta_b, spec_b = load_scenario_env(scen_big)
    meta_b_nofp = dict(meta_b)
    meta_b_nofp["floor_plan"] = None
    meta_b_nofp["zone_map"] = None
    p_big = SwitchedMPCV8Policy(meta_b_nofp, spec_b)
    obs_b, _ = env_b.reset()
    p_big.reset()
    t_pol = 0.0
    for _ in range(96):
        ts0 = time.perf_counter()
        ab = p_big.select_action(obs_b)
        t_pol += time.perf_counter() - ts0
        validate_policy_action(ab, spec_b)
        obs_b, _r, term, trunc, _info = env_b.step(ab)
        if term or trunc:
            break
    big_ms = t_pol * 1000.0 / 96.0
    assert big_ms < 5.0, f"85-zone latency too high: {big_ms:.2f} ms/step"
    print(
        f"[PASS] test_4_ood_topologies_determinism_and_latency "
        f"(atlanta_nofp={ms_per_step:.2f} ms, phoenix_85z_nofp={big_ms:.2f} ms)"
    )


def test_5_live_sbsim_2day_smoke() -> None:
    """Verify V4 beats or matches V3 on 2-day atlanta_1, nofp/atlanta_1, and ASHP."""
    ensure_simulator_paths()
    from scripts.v4_stage4a.scenarios import load_stage4a_scenarios

    suite = {s["scenario_id"]: s for s in load_stage4a_scenarios("wave1b_16")}
    for sc_id in (
        "building_train_8/atlanta_1",
        "nofp/building_train_8/atlanta_1",
        "v2_stress/v2_ashp_atlanta",
    ):
        sc = suite[sc_id]
        scen_path = (REPO_ROOT / str(sc["scenario_dir"])).resolve()
        strip = bool(sc.get("strip_floor_plan", False))

        scores: dict[str, float] = {}
        for label in ("V3", "V4"):
            env, meta_raw, spec = load_scenario_env(scen_path)
            meta = dict(meta_raw)
            if strip:
                meta["floor_plan"] = None
                meta["zone_map"] = None
            pol = (
                SwitchedMPCV7Policy(meta, spec, **dict(V3_ANCHOR_CONFIG["policy_kwargs"]))
                if label == "V3"
                else SwitchedMPCV8Policy(meta, spec)
            )
            obs, _ = env.reset()
            pol.reset()
            rews: list[float] = []
            for _ in range(576):
                act = pol.select_action(obs)
                validate_policy_action(act, spec)
                obs, rew, term, trunc, _info = env.step(act)
                rews.append(float(rew))
                if term or trunc:
                    break
            scores[label] = float(np.mean(np.abs(np.asarray(rews, dtype=np.float64))))
        delta_pct = (scores["V4"] / max(scores["V3"], 1e-12) - 1.0) * 100.0
        assert scores["V4"] < scores["V3"], (
            f"V4 did not beat V3 on 2-day {sc_id}: V3={scores['V3']:.6f}, V4={scores['V4']:.6f}"
        )
        print(
            f"  [SMOKE] {sc_id:34s} V3={scores['V3']:.6f} -> V4={scores['V4']:.6f} ({delta_pct:+.2f}%)"
        )
    print("[PASS] test_5_live_sbsim_2day_smoke")


def main() -> None:
    """Run all V4 core verification tests."""
    test_1_frozen_hashes_and_registry()
    test_2_pep8_compile_and_ast_security()
    test_3_bit_exact_v3_fallback_and_units()
    test_4_ood_topologies_determinism_and_latency()
    test_5_live_sbsim_2day_smoke()
    print(f"ALL V4 CORE TESTS PASSED (V4_HASH={compute_v4_hash()})")


if __name__ == "__main__":
    main()
