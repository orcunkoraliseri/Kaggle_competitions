"""I/O, simulator loading, action validation, and topology stress-testing helpers."""

from __future__ import annotations

import ast
import contextlib
import os
import pathlib
import sys
import tempfile
import time
from collections.abc import Mapping
from typing import Any

import numpy as np
from gymnasium import spaces

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_RAW_DIR = (REPO_ROOT / "data" / "raw").resolve()
SB_ROOT = DATA_RAW_DIR / "smart_buildings"
KE_ROOT = DATA_RAW_DIR / "kaggle_evaluation"
REPORTS_DIR = (REPO_ROOT / "reports").resolve()


def configure_runtime_caches(cache_root: pathlib.Path | None = None) -> pathlib.Path:
    """Redirect Numba and Matplotlib caches to writable scratch and enforce Agg."""
    if cache_root is None:
        slurm_tmp = os.getenv("SLURM_TMPDIR")
        if slurm_tmp:
            job = os.getenv("SLURM_JOB_ID", "local")
            tid = os.getenv("SLURM_ARRAY_TASK_ID", "0")
            cache_root = pathlib.Path(slurm_tmp) / f"sb_cache_{job}_{tid}"
        else:
            cache_root = pathlib.Path(tempfile.gettempdir()) / "smart_buildings_cache"
    (cache_root / "numba").mkdir(parents=True, exist_ok=True)
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_root / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    return cache_root


def ensure_simulator_paths(include_kaggle_eval: bool = False) -> None:
    """Configure caches, headless backend, and sys.path for simulator imports."""
    configure_runtime_caches()
    if str(DATA_RAW_DIR) not in sys.path:
        sys.path.insert(0, str(DATA_RAW_DIR))
    if include_kaggle_eval and str(KE_ROOT) not in sys.path:
        sys.path.insert(0, str(KE_ROOT))
    import matplotlib

    matplotlib.use("Agg")


def load_scenario_env(scenario_dir: pathlib.Path) -> tuple[Any, dict[str, Any], spaces.Dict]:
    """Load HybridActionEnvironment, building_meta_data, and action_spec safely."""
    ensure_simulator_paths()
    from smart_buildings import evaluate

    scen_path = pathlib.Path(scenario_dir).resolve()
    with contextlib.chdir(DATA_RAW_DIR):
        env = evaluate.load_hybrid_environment(scen_path / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = evaluate.create_building_meta_data(env, scen_path)
        spec = env.action_spec()
    return env, meta, spec


def validate_policy_action(
    raw_action: Mapping[str, Any], action_spec: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Strictly verify action keys, shapes, dtypes, finiteness, and bounds."""
    if not isinstance(raw_action, Mapping):
        raise TypeError(f"Expected Mapping action, got {type(raw_action)}")
    if "continuous_action" not in raw_action or "discrete_action" not in raw_action:
        raise KeyError(f"Missing action keys: {list(raw_action.keys())}")

    cont = np.asarray(raw_action["continuous_action"], dtype=np.float32)
    disc = np.asarray(raw_action["discrete_action"], dtype=np.int32)

    exp_cont_shape = tuple(action_spec["continuous_action"].shape)
    exp_disc_shape = tuple(action_spec["discrete_action"].shape)
    if cont.shape != exp_cont_shape:
        raise ValueError(f"continuous_action shape {cont.shape} != {exp_cont_shape}")
    if disc.shape != exp_disc_shape:
        raise ValueError(f"discrete_action shape {disc.shape} != {exp_disc_shape}")

    if not np.all(np.isfinite(cont)):
        raise ValueError("continuous_action contains NaN or Inf")
    if not np.all(np.isfinite(disc)):
        raise ValueError("discrete_action contains NaN or Inf")

    if np.any(cont < -1.0) or np.any(cont > 1.0):
        raise ValueError(
            f"continuous_action out of [-1, 1]: min={cont.min()}, max={cont.max()}"
        )
    if not np.all((disc == 0) | (disc == 1)):
        raise ValueError(f"discrete_action must be in {{0, 1}}, got {np.unique(disc)}")

    return {"continuous_action": cont, "discrete_action": disc}


def assert_no_smart_buildings_import(module_path: pathlib.Path) -> None:
    """AST-verify that a policy/topology module has zero `smart_buildings` imports."""
    tree = ast.parse(pathlib.Path(module_path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "smart_buildings" or alias.name.startswith("smart_buildings."):
                    raise AssertionError(f"Forbidden import {alias.name!r} in {module_path}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "smart_buildings" or mod.startswith("smart_buildings."):
                raise AssertionError(f"Forbidden from-import {mod!r} in {module_path}")


def _build_mock_scenario(
    k_ahus: int,
    room_ids_per_ahu: list[list[int]],
    single_ahu_no_ahs_prefix: bool = False,
    omit_floor_plan: bool = False,
    mismatch_zone_map: bool = False,
    max_static_pressure_pa: float = 2000.0,
    ashp_mode: bool = False,
    num_hod: int = 12,
    num_dow: int = 12,
) -> tuple[dict[str, Any], spaces.Dict, np.ndarray]:
    """Construct a synthetic (building_meta_data, action_spec, obs) for stress tests."""
    all_rooms = [rid for grp in room_ids_per_ahu for rid in grp]
    n_v = len(all_rooms)
    n_cont = 3 * k_ahus + 2 + 2 * n_v
    n_disc = k_ahus + 1

    action_spec = spaces.Dict(
        {
            "continuous_action": spaces.Box(
                low=-1.0, high=1.0, shape=(n_cont,), dtype=np.float32
            ),
            "discrete_action": spaces.Box(
                low=0, high=1, shape=(n_disc,), dtype=np.int32
            ),
        }
    )

    temp_indices = [3 * k for k in range(k_ahus)]
    pressure_indices = [3 * k + 1 for k in range(k_ahus)] + [3 * k_ahus + 1]
    recirc_indices = [3 * k + 2 for k in range(k_ahus)]
    water_indices = [3 * k_ahus]

    zone_action_indices: dict[str, dict[str, int]] = {}
    base_z = 3 * k_ahus + 2
    for idx, rid in enumerate(all_rooms):
        zone_action_indices[f"VAV_{rid}"] = {
            "supply_air_damper_percentage_command": base_z + 2 * idx,
            "reheat_valve_percentage_command": base_z + 2 * idx + 1,
        }

    ahu_zone_assignments = {
        f"ahu_{k + 1}": [f"room_{rid}" for rid in room_ids_per_ahu[k]]
        for k in range(k_ahus)
    }

    field_names: list[str] = []
    for k in range(k_ahus):
        prefix = f"ahu_{k + 1}_" if single_ahu_no_ahs_prefix else f"ahs_ahu_{k + 1}_"
        for m in (
            "cooling_request_count",
            "outside_air_temperature_sensor",
            "recirculation_percentage_command",
            "supply_air_flowrate_sensor",
            "supply_air_flowrate_setpoint",
            "supply_air_static_pressure_sensor",
            "supply_air_static_pressure_setpoint",
            "supply_air_temperature_sensor",
            "supply_air_temperature_setpoint",
            "supply_fan_run_command",
        ):
            field_names.append(f"{prefix}{m}")

    for rid in all_rooms:
        for m in (
            "reheat_valve_percentage_command",
            "supply_air_damper_percentage_command",
            "supply_air_flowrate_setpoint",
            "zone_air_cooling_temperature_setpoint_sensor",
            "zone_air_heating_temperature_setpoint_sensor",
            "zone_air_temperature_sensor",
        ):
            field_names.append(f"VAV_{rid}_{m}")

    for m in (
        "hws_differential_pressure_sensor",
        "hws_differential_pressure_setpoint",
        "hws_heating_request_count",
        "hws_run_status",
        "hws_supervisor_run_command",
        "hws_supply_water_temperature_sensor",
        "hws_supply_water_temperature_setpoint",
    ):
        field_names.append(m)

    for i in range(num_hod):
        field_names.append(f"hod_sin_{i:03d}")
        field_names.append(f"hod_cos_{i:03d}")
    for i in range(num_dow):
        field_names.append(f"dow_sin_{i:03d}")
        field_names.append(f"dow_cos_{i:03d}")
    field_names.extend(["comfort_mode_now", "comfort_mode_soon", "num_occupants"])

    obs_norm = {
        "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_variance": 25.0, "sample_std": 5.0},
        "supply_air_damper_percentage_command": {"sample_mean": 0.5, "sample_variance": 0.25, "sample_std": 0.5},
        "reheat_valve_percentage_command": {"sample_mean": 0.5, "sample_variance": 0.25, "sample_std": 0.5},
        "differential_pressure_setpoint": {"sample_mean": 10.0, "sample_variance": 36.0, "sample_std": 6.0},
        "run_status": {"sample_mean": 0.5, "sample_variance": 0.25, "sample_std": 0.5},
        "supervisor_run_command": {"sample_mean": 0.5, "sample_variance": 0.25, "sample_std": 0.5},
    }
    if single_ahu_no_ahs_prefix:
        obs_norm["outside_air_temperature_sensor"] = {
            "sample_mean": 295.0,
            "sample_variance": 100.0,
            "sample_std": 10.0,
        }
        obs_norm["supply_air_temperature_sensor"] = {
            "sample_mean": 290.0,
            "sample_variance": 25.0,
            "sample_std": 5.0,
        }

    act_norm = {
        "supply_water_temperature_setpoint": {
            "min_native_value": 310.0,
            "max_native_value": 335.0 if ashp_mode else 350.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "differential_pressure_setpoint": {
            "min_native_value": 0.0,
            "max_native_value": 20.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "supply_air_damper_percentage_command": {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "reheat_valve_percentage_command": {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
    }
    for k in range(k_ahus):
        act_norm[f"ahu_{k + 1}_supply_air_temperature_setpoint"] = {
            "min_native_value": 285.0,
            "max_native_value": 305.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        }
        act_norm[f"ahu_{k + 1}_supply_air_static_pressure_setpoint"] = {
            "min_native_value": 0.0,
            "max_native_value": max_static_pressure_pa,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        }
        act_norm[f"ahu_{k + 1}_recirculation_percentage_command"] = {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        }

    floor_plan = None
    zone_map = None
    if not omit_floor_plan:
        fp = np.full((30, 30), 0.0, dtype=np.float32)
        fp[[0, -1], :] = 2.0
        fp[:, [0, -1]] = 2.0
        fp[[1, -2], 1:-1] = 1.0
        fp[1:-1, [1, -2]] = 1.0
        floor_plan = fp
        zone_map = np.full((25, 25), 0.0, dtype=np.float32) if mismatch_zone_map else fp.copy()

    meta: dict[str, Any] = {
        "n_discrete_action": n_disc,
        "n_continuous_action": n_cont,
        "temp_indices": temp_indices,
        "pressure_indices": pressure_indices,
        "water_indices": water_indices,
        "recirculation_indices": recirc_indices,
        "zone_action_indices": zone_action_indices,
        "zone_temp_indices": [
            i for i, n in enumerate(field_names) if "zone_air_temperature_sensor" in n
        ],
        "observation_field_names": field_names,
        "floor_plan": floor_plan,
        "zone_map": zone_map,
        "ahu_zone_assignments": ahu_zone_assignments,
        "num_floors": 2,
        "morning_start_hour": 7,
        "evening_start_hour": 18,
        "comfort_temp_window": (294.5, 297.5),
        "eco_temp_window": (289.0, 299.0),
        "time_zone": "US/Pacific",
        "holidays": set(),
        "observation_normalization_metadata": obs_norm,
        "action_normalization_metadata": act_norm,
    }

    obs = np.zeros(len(field_names), dtype=np.float32)
    for i, name in enumerate(field_names):
        if "zone_air_heating_temperature_setpoint_sensor" in name:
            obs[i] = 294.5
        elif "zone_air_cooling_temperature_setpoint_sensor" in name:
            obs[i] = 297.5
        elif "outside_air_temperature_sensor" in name:
            obs[i] = -2.0 if single_ahu_no_ahs_prefix else 275.0
        elif "supply_air_temperature_sensor" in name:
            obs[i] = 0.0 if single_ahu_no_ahs_prefix else 290.0
        elif "supply_water_temperature_sensor" in name:
            obs[i] = 330.0
        elif "supply_air_flowrate_setpoint" in name:
            obs[i] = 2.0
    obs[field_names.index("hod_sin_000")] = float(np.sin(2.0 * np.pi * 8.0 / 24.0))
    obs[field_names.index("hod_cos_000")] = float(np.cos(2.0 * np.pi * 8.0 / 24.0))
    # Monday sin ~ -1e-8 float32 boundary test
    obs[field_names.index("dow_sin_000")] = np.float32(-1e-8)
    obs[field_names.index("dow_cos_000")] = np.float32(1.0)
    obs[field_names.index("comfort_mode_now")] = 1.0
    obs[field_names.index("comfort_mode_soon")] = 1.0
    obs[field_names.index("num_occupants")] = 4.0
    return meta, action_spec, obs


def stress_test_policy_topology(policy_cls: type[Any], *, max_active_ms: float | None = 5.0) -> dict[str, Any]:
    """Run synthetic variable-(K, V), semantic prefix, pure-NumPy, NaN, ASHP, and active latency checks."""
    import sb_ctrl.topology as topo_mod

    BuildingTopologyParser = topo_mod.BuildingTopologyParser
    extract_floor_plan_priors = topo_mod.extract_floor_plan_priors

    cases = [
        ("k1_v1_single_ahu", dict(k_ahus=1, room_ids_per_ahu=[[1]], single_ahu_no_ahs_prefix=True)),
        ("k1_v10_ashp", dict(k_ahus=1, room_ids_per_ahu=[list(range(1, 11))], ashp_mode=True, omit_floor_plan=True)),
        ("non_contig_mismatch_zm", dict(k_ahus=2, room_ids_per_ahu=[[3, 17], [8, 25, 40]], mismatch_zone_map=True, num_hod=1, num_dow=1)),
        ("k12_v120_20kpa", dict(k_ahus=12, room_ids_per_ahu=[list(range(10 * k + 1, 10 * (k + 1) + 1)) for k in range(12)], max_static_pressure_pa=20000.0)),
    ]

    summary: dict[str, Any] = {}
    for label, kw in cases:
        meta, spec, obs = _build_mock_scenario(**kw)
        parser = BuildingTopologyParser(meta, spec)
        if label == "k1_v1_single_ahu":
            oat_val = parser.denorm(obs, parser.ahus[0].obs_oat_idx)
            sat_val = parser.denorm(obs, parser.ahus[0].obs_sat_idx)
            if abs(oat_val - 275.0) >= 1e-3 or abs(sat_val - 290.0) >= 1e-3:
                raise AssertionError(
                    f"Single-AHU prefix norm mismatch (m2): oat={oat_val:.3f} (exp 275), sat={sat_val:.3f} (exp 290)"
                )
        if label == "k12_v120_20kpa":
            areas_fast, exp_fast, ok_fast = extract_floor_plan_priors(
                meta["floor_plan"], meta["zone_map"], ["room_1"]
            )
            orig_cv2, orig_nd = topo_mod.cv2, topo_mod.ndimage
            try:
                topo_mod.cv2 = None
                topo_mod.ndimage = None
                areas_np, exp_np, ok_np = extract_floor_plan_priors(
                    meta["floor_plan"], meta["zone_map"], ["room_1"]
                )
            finally:
                topo_mod.cv2 = orig_cv2
                topo_mod.ndimage = orig_nd
            if not (ok_fast and ok_np and areas_fast == areas_np and exp_fast == exp_np):
                raise AssertionError("Pure-NumPy floor-plan fallback mismatch")

        p1 = policy_cls(meta, spec)
        p2 = policy_cls(meta, spec)
        t0 = time.perf_counter()
        a1 = validate_policy_action(p1.get_action(obs), spec)
        t1 = time.perf_counter()
        a2 = validate_policy_action(p2.get_action(obs), spec)
        if not (
            np.array_equal(a1["continuous_action"], a2["continuous_action"])
            and np.array_equal(a1["discrete_action"], a2["discrete_action"])
        ):
            raise AssertionError(f"Non-determinism detected on mock case {label}")

        # NaN & extreme-value safety test
        bad_obs = obs.copy()
        bad_obs[0] = np.nan
        bad_obs[1] = np.inf
        bad_obs[2] = -1e6
        validate_policy_action(p1.get_action(bad_obs), spec)

        if label == "k12_v120_20kpa":
            n_bench = 200
            tb0 = time.perf_counter()
            for _ in range(n_bench):
                validate_policy_action(p1.get_action(obs), spec)
            ms_per_step = (time.perf_counter() - tb0) / n_bench * 1000.0
            if ms_per_step >= 2.0:
                raise AssertionError(
                    f"Latency on K=12,V=120 exceeded 2.0 ms/step target: {ms_per_step:.3f} ms"
                )
            summary["k12_v120_ms_per_step"] = round(ms_per_step, 4)

            # Realistic alternating active heating & cooling stress latency test
            fnames = meta["observation_field_names"]
            obs_heat = obs.copy()
            obs_cool = obs.copy()
            for idx_f, fname in enumerate(fnames):
                if "zone_air_temperature_sensor" in fname:
                    obs_heat[idx_f] = (292.0 - 295.0) / 5.0
                    obs_cool[idx_f] = (299.0 - 295.0) / 5.0
                elif "outside_air_temperature_sensor" in fname:
                    obs_heat[idx_f] = 263.0
                    obs_cool[idx_f] = 308.0
                elif "supply_water_temperature_sensor" in fname:
                    obs_heat[idx_f] = 335.0
                    obs_cool[idx_f] = 310.0
            obs_heat[fnames.index("num_occupants")] = 20.0
            obs_cool[fnames.index("num_occupants")] = 20.0
            p_act = policy_cls(meta, spec)
            n_act = 100
            ta0 = time.perf_counter()
            for step_i in range(n_act):
                cur_obs = obs_heat if (step_i % 2 == 0) else obs_cool
                validate_policy_action(p_act.get_action(cur_obs), spec)
            active_ms = (time.perf_counter() - ta0) / n_act * 1000.0
            if max_active_ms is not None and active_ms >= max_active_ms:
                raise AssertionError(
                    f"Active heating/cooling latency on K=12,V=120 exceeded {max_active_ms:.1f} ms/step gate: {active_ms:.3f} ms"
                )
            if active_ms >= 5.0:
                print(
                    f"  [OVER_GATE] active K=12,V=120 latency={active_ms:.3f} ms/step (>=5.0ms legacy)",
                    flush=True,
                )
                summary["active_latency_over_5ms"] = True
            elif active_ms >= 3.5:
                print(
                    f"  [warn] active K=12,V=120 latency={active_ms:.3f} ms/step (>=3.5ms)",
                    flush=True,
                )
            summary["k12_v120_active_ms_per_step"] = round(active_ms, 4)
        summary[label] = {"init_plus_step_ms": round((t1 - t0) * 1000.0, 4), "pass": True}
    return summary
