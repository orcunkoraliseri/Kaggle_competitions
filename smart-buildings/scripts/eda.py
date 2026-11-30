"""Phase 0 reproducible EDA and cached parallel baseline benchmark."""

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

import contextlib
import json
import math
import pathlib
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_RAW_DIR = (REPO_ROOT / "data" / "raw").resolve()
SB_ROOT = DATA_RAW_DIR / "smart_buildings"
REPORTS_DIR = (REPO_ROOT / "reports").resolve()
CACHE_DIR = REPORTS_DIR / "eda_cache"

scratch = pathlib.Path(tempfile.gettempdir()) / "smart_buildings_cache"
(scratch / "numba").mkdir(parents=True, exist_ok=True)
(scratch / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(scratch / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(scratch / "matplotlib"))

if str(DATA_RAW_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_RAW_DIR))

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import yaml

from smart_buildings import evaluate
from smart_buildings.smart_control.simulator import constants as sim_constants
from smart_buildings.smart_control.utils import conversion_utils

TRACK_B_SCENARIOS: list[tuple[str, str]] = [
    ("building_train_8", "fairbanks_8"),
    ("building_train_8", "phoenix_4"),
    ("building_train_8", "singapore_7"),
    ("building_train_7", "atlanta_8"),
    ("building_train_7", "denver_5"),
]
TRACK_B_POLICIES: list[str] = [
    "pid",
    "fixed_setpoint",
    "bang_bang",
    "all_off",
    "transfer",
]


def _init_worker() -> None:
    """Configure single-threaded worker environment and cache dirs."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(scratch / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(scratch / "matplotlib"))
    if str(DATA_RAW_DIR) not in sys.path:
        sys.path.insert(0, str(DATA_RAW_DIR))
    import matplotlib as mpl

    mpl.use("Agg")


def _atomic_write_json(path: pathlib.Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _compute_zone_exterior_exposure(env) -> dict[str, float]:
    """Compute fraction of each zone's CVs adjacent to exterior walls or space."""
    bldg = env.building.simulator.building
    ext_mask = (
        (bldg._exterior_walls == sim_constants.EXTERIOR_WALL_VALUE_IN_FUNCTION)
        | (bldg._exterior_space == sim_constants.EXTERIOR_SPACE_VALUE_IN_FUNCTION)
    )
    h, w = ext_mask.shape
    exposures: dict[str, float] = {}
    for zname, coords in bldg.room_dict.items():
        if zname in ("exterior_space", "interior_wall") or not coords:
            continue
        exposed = 0
        for r, c in coords:
            if (
                (r > 0 and ext_mask[r - 1, c])
                or (r + 1 < h and ext_mask[r + 1, c])
                or (c > 0 and ext_mask[r, c - 1])
                or (c + 1 < w and ext_mask[r, c + 1])
            ):
                exposed += 1
        exposures[zname] = exposed / len(coords)
    return exposures


def catalog_buildings_and_obs() -> dict[str, Any]:
    """Inspect all 6 training buildings, topologies, materials, and obs schema."""
    buildings_info: list[dict[str, Any]] = []
    obs_groups: dict[str, int] = {}
    sample_norm_meta: dict[str, Any] = {}

    train_yaml = yaml.safe_load((SB_ROOT / "training_set.yaml").read_text())
    first_weather_by_bldg: dict[str, str] = {}
    for pair in train_yaml["scenarios"]:
        first_weather_by_bldg.setdefault(pair["building"], pair["weather"])

    for b_yaml_path in sorted((SB_ROOT / "buildings").glob("*.yaml")):
        b_cfg = yaml.safe_load(b_yaml_path.read_text())
        b_name = b_cfg["name"]
        w_name = first_weather_by_bldg[b_name]
        scen_dir = SB_ROOT / "training_scenarios" / b_name / w_name

        fp = np.load(scen_dir / "floor_plan.npy")
        scen_cfg = yaml.safe_load((scen_dir / "config.yaml").read_text())

        with contextlib.chdir(DATA_RAW_DIR):
            env = evaluate.load_hybrid_environment(scen_dir / "config.gin")
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = evaluate.create_building_meta_data(env, scen_dir)

        bldg = env.building.simulator.building
        cv_area_m2 = (bldg.cv_size_cm / 100.0) ** 2
        zone_areas = [
            len(coords) * cv_area_m2
            for zname, coords in bldg.room_dict.items()
            if zname not in ("exterior_space", "interior_wall")
        ]
        exposures = list(_compute_zone_exterior_exposure(env).values())
        ahu_sizes = [len(rooms) for rooms in meta["ahu_zone_assignments"].values()]

        mat = b_cfg["materials"]
        k_ext = float(mat["exterior_cv_conductivity"])
        rho_ext = float(mat["exterior_cv_density"])
        cp_ext = float(mat["exterior_cv_heat_capacity"])
        facade_u = 1.0 / (0.1 / k_ext + 0.299)
        env_cap_mj = rho_ext * cp_ext / 1e6

        if not sample_norm_meta:
            sample_norm_meta = {
                k: {
                    "sample_mean": float(v["sample_mean"]),
                    "sample_std": float(v["sample_std"]),
                }
                for k, v in meta["observation_normalization_metadata"].items()
            }
            for fname in meta["observation_field_names"]:
                if fname.startswith("VAV_"):
                    suffix = fname.split("_", 2)[2]
                    obs_groups[f"VAV:{suffix}"] = obs_groups.get(f"VAV:{suffix}", 0) + 1
                elif fname.startswith("ahs_ahu_"):
                    suffix = fname.split("_", 3)[3]
                    obs_groups[f"AHU:{suffix}"] = obs_groups.get(f"AHU:{suffix}", 0) + 1
                elif fname.startswith("hws_"):
                    obs_groups[fname] = obs_groups.get(fname, 0) + 1
                elif fname.startswith("hod_"):
                    obs_groups["time:hod"] = obs_groups.get("time:hod", 0) + 1
                elif fname.startswith("dow_"):
                    obs_groups["time:dow"] = obs_groups.get("time:dow", 0) + 1
                else:
                    obs_groups[f"aux:{fname}"] = obs_groups.get(f"aux:{fname}", 0) + 1

        buildings_info.append(
            {
                "building": b_name,
                "num_floors": int(meta["num_floors"]),
                "grid_shape": [int(fp.shape[0]), int(fp.shape[1])],
                "grid_cells": int(fp.size),
                "interior_cells": int(np.sum(fp == 0)),
                "wall_cells": int(np.sum(fp == 1)),
                "exterior_cells": int(np.sum(fp == 2)),
                "num_ahus_K": int(len(meta["ahu_zone_assignments"])),
                "num_zones_V": int(len(meta["zone_temp_indices"])),
                "zones_per_ahu": ahu_sizes,
                "total_floor_area_m2": round(float(sum(zone_areas)), 2),
                "zone_area_min_m2": round(float(min(zone_areas)), 2),
                "zone_area_median_m2": round(float(np.median(zone_areas)), 2),
                "zone_area_max_m2": round(float(max(zone_areas)), 2),
                "zone_ext_exposure_min": round(float(min(exposures)), 3),
                "zone_ext_exposure_median": round(float(np.median(exposures)), 3),
                "zone_ext_exposure_max": round(float(max(exposures)), 3),
                "occupants_per_zone": int(b_cfg["simulation"]["occupants_per_zone"]),
                "facade_u_w_m2k": round(facade_u, 4),
                "envelope_vol_cap_mj_m3k": round(env_cap_mj, 4),
                "interior_mass_density": float(mat["interior_mass_cv_density"]),
                "interior_wall_conductivity": float(
                    mat["interior_wall_cv_conductivity"]
                ),
                "interior_wall_density": float(mat["interior_wall_cv_density"]),
                "construction_label": scen_cfg.get("construction", "unknown"),
                "morning_start_hour": int(meta["morning_start_hour"]),
                "evening_start_hour": int(meta["evening_start_hour"]),
                "comfort_temp_window_k": list(meta["comfort_temp_window"]),
                "eco_temp_window_k": list(meta["eco_temp_window"]),
                "time_zone": str(meta["time_zone"]),
                "num_holidays": int(len(meta["holidays"])),
                "obs_dim": int(len(meta["observation_field_names"])),
                "discrete_action_dim": int(meta["n_discrete_action"]),
                "continuous_action_dim": int(meta["n_continuous_action"]),
                "obs_0_num_occupants_raw": float(
                    env.reset()[0][meta["observation_field_names"].index("num_occupants")]
                ),
            }
        )

    return {
        "buildings": buildings_info,
        "sample_obs_groups": obs_groups,
        "sample_obs_normalization": sample_norm_meta,
    }


def catalog_weather() -> dict[str, Any]:
    """Inspect all 6 weather CSVs and 48 30-day weather strips."""
    train_yaml = yaml.safe_load((SB_ROOT / "training_set.yaml").read_text())
    used_strips = {s["weather"] for s in train_yaml["scenarios"]}

    csv_summaries: list[dict[str, Any]] = []
    csv_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    epoch = pd.Timestamp("1970-01-01", tz="UTC")

    for csv_path in sorted((SB_ROOT / "weather" / "csv").glob("*.csv")):
        df = pd.read_csv(csv_path)
        ts = pd.to_datetime(df["Time"], utc=True)
        secs = (ts - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
        temp_c = df["TempC"].to_numpy(dtype=np.float64)
        csv_cache[csv_path.name] = (secs, temp_c)
        csv_summaries.append(
            {
                "file": csv_path.name,
                "rows": int(len(df)),
                "start_utc": str(ts.min()),
                "end_utc": str(ts.max()),
                "temp_min_c": round(float(temp_c.min()), 2),
                "temp_mean_c": round(float(temp_c.mean()), 2),
                "temp_max_c": round(float(temp_c.max()), 2),
            }
        )

    strips: list[dict[str, Any]] = []
    for w_yaml_path in sorted((SB_ROOT / "weather").glob("*.yaml")):
        cfg = yaml.safe_load(w_yaml_path.read_text())
        w_name = cfg["name"]
        station = w_name.rsplit("_", 1)[0]
        csv_name = pathlib.Path(cfg["weather_csv"]).name
        secs_grid, temp_grid = csv_cache[csv_name]

        start_ts = pd.Timestamp(cfg["start_timestamp"], tz="UTC")
        t0_s = (start_ts - epoch).total_seconds()
        sample_s = t0_s + np.arange(8640, dtype=np.float64) * 300.0
        temps = np.interp(sample_s, secs_grid, temp_grid)

        daily_temps = temps.reshape(30, 288)
        diurnal = float(np.mean(daily_temps.max(axis=1) - daily_temps.min(axis=1)))

        strips.append(
            {
                "weather": w_name,
                "station": station,
                "start_utc": str(start_ts),
                "end_utc": str(start_ts + pd.Timedelta(days=30)),
                "convection_coeff": float(cfg["convection_coefficient"]),
                "in_training_set": w_name in used_strips,
                "temp_min_c": round(float(temps.min()), 2),
                "temp_p5_c": round(float(np.percentile(temps, 5)), 2),
                "temp_mean_c": round(float(temps.mean()), 2),
                "temp_p95_c": round(float(np.percentile(temps, 95)), 2),
                "temp_max_c": round(float(temps.max()), 2),
                "mean_diurnal_swing_c": round(diurnal, 2),
                "pct_lt_minus_6_8c": round(float(np.mean(temps < -6.8) * 100.0), 2),
                "pct_10_to_21c": round(
                    float(np.mean((temps >= 10.0) & (temps <= 21.0)) * 100.0), 2
                ),
                "pct_gt_24c": round(float(np.mean(temps > 24.0) * 100.0), 2),
            }
        )

    unused_strips = [s["weather"] for s in strips if not s["in_training_set"]]
    return {
        "csv_files": csv_summaries,
        "strips": strips,
        "training_strip_count": int(sum(1 for s in strips if s["in_training_set"])),
        "unused_strip_count": int(len(unused_strips)),
        "unused_strips": unused_strips,
    }


def run_episode(
    policy_key: str,
    building: str,
    weather: str,
    max_steps: int = 8640,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run one episode with zero-overhead reward decomposition & atomic caching."""
    cache_path = CACHE_DIR / f"{policy_key}__{building}__{weather}.json"
    if use_cache and max_steps == 8640 and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    scen_dir = SB_ROOT / "training_scenarios" / building / weather
    policy_cls = evaluate.POLICY_MAP[policy_key]

    t_wall0 = time.perf_counter()
    with contextlib.chdir(DATA_RAW_DIR):
        env = evaluate.load_hybrid_environment(scen_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = evaluate.create_building_meta_data(env, scen_dir)
        spec = env.action_spec()
        policy = evaluate.initialize_policy(policy_cls, meta, spec)

        last_reward_bundle: list[Any] = [None, None]
        orig_get_ri = env.get_reward_info_and_response

        def _hooked_get_ri():
            ri, rr = orig_get_ri()
            last_reward_bundle[0] = ri
            last_reward_bundle[1] = rr
            return ri, rr

        env.get_reward_info_and_response = _hooked_get_ri  # type: ignore[method-assign]

        obs, _ = env.reset()
        t_pol = 0.0
        t_sim = 0.0

        n_steps = 0
        sum_reward = 0.0
        sum_p = 0.0
        sum_c = 0.0
        sum_e = 0.0
        max_id_err = 0.0

        occ_steps = 0
        unocc_steps = 0
        occ_c = 0.0
        unocc_c = 0.0
        occ_e = 0.0
        unocc_e = 0.0

        sum_blower_w = 0.0
        sum_ac_w = 0.0
        sum_pump_w = 0.0
        sum_gas_w = 0.0
        sum_elec_usd = 0.0
        sum_gas_usd = 0.0
        sum_carbon_kg = 0.0

        occ_out_of_band_steps = 0
        occ_gt5k_steps = 0
        worst_occ_excursion_k = 0.0

        buckets: dict[str, list[float]] = {
            "06_09": [0.0, 0],
            "09_12": [0.0, 0],
            "12_16": [0.0, 0],
            "16_19": [0.0, 0],
            "other": [0.0, 0],
        }

        for _ in range(max_steps):
            a0 = time.perf_counter()
            raw_act = evaluate.get_policy_action(policy, obs)
            act = evaluate.validate_action(raw_act, spec)
            a1 = time.perf_counter()
            obs, r, term, trunc, _ = env.step(act)
            a2 = time.perf_counter()

            t_pol += a1 - a0
            t_sim += a2 - a1

            ri, rr = last_reward_bundle[0], last_reward_bundle[1]
            r_val = float(r)
            p_term = 0.6 * float(rr.normalized_productivity_regret)
            c_term = 0.2 * float(rr.normalized_energy_cost)
            e_term = 0.2 * float(rr.normalized_carbon_emission)
            id_err = abs((p_term - c_term - e_term) - r_val)
            if id_err > max_id_err:
                max_id_err = id_err

            n_steps += 1
            sum_reward += r_val
            sum_p += p_term
            sum_c += c_term
            sum_e += e_term

            if float(rr.total_occupancy) > 0.0:
                occ_steps += 1
                occ_c += c_term
                occ_e += e_term
            else:
                unocc_steps += 1
                unocc_c += c_term
                unocc_e += e_term

            for ahu_ri in ri.air_handler_reward_infos.values():
                sum_blower_w += float(ahu_ri.blower_electrical_energy_rate)
                sum_ac_w += abs(float(ahu_ri.air_conditioning_electrical_energy_rate))
            for blr_ri in ri.boiler_reward_infos.values():
                sum_pump_w += float(blr_ri.pump_electrical_energy_rate)
                sum_gas_w += float(blr_ri.natural_gas_heating_energy_rate)

            sum_elec_usd += float(rr.electricity_energy_cost)
            sum_gas_usd += float(rr.natural_gas_energy_cost)
            sum_carbon_kg += float(rr.carbon_emitted)

            if float(rr.total_occupancy) > 0.0:
                max_dev = 0.0
                for zri in ri.zone_reward_infos.values():
                    if zri.average_occupancy <= 0.0:
                        continue
                    dev = max(
                        0.0,
                        float(zri.zone_air_temperature)
                        - float(zri.cooling_setpoint_temperature),
                        float(zri.heating_setpoint_temperature)
                        - float(zri.zone_air_temperature),
                    )
                    if dev > max_dev:
                        max_dev = dev
                if max_dev > 0.0:
                    occ_out_of_band_steps += 1
                if max_dev > 5.0:
                    occ_gt5k_steps += 1
                if max_dev > worst_occ_excursion_k:
                    worst_occ_excursion_k = max_dev

            step_start_ts = conversion_utils.proto_to_pandas_timestamp(
                ri.start_timestamp
            ) - pd.Timedelta(seconds=300)
            # Simulator timestamps are naive wall-clock hours; proto_to_pandas_timestamp tags UTC without shifting.
            hr = int(step_start_ts.hour)
            if 6 <= hr < 9:
                bkey = "06_09"
            elif 9 <= hr < 12:
                bkey = "09_12"
            elif 12 <= hr < 16:
                bkey = "12_16"
            elif 16 <= hr < 19:
                bkey = "16_19"
            else:
                bkey = "other"
            buckets[bkey][0] += float(rr.normalized_productivity_regret)
            buckets[bkey][1] += 1

            if term or trunc:
                break

    wall_s = time.perf_counter() - t_wall0
    mean_reward = sum_reward / n_steps
    pol_ms = t_pol / n_steps * 1000.0
    sim_ms = t_sim / n_steps * 1000.0
    total_c = occ_c + unocc_c
    total_e = occ_e + unocc_e

    result = {
        "policy": policy_key,
        "building": building,
        "weather": weather,
        "station": weather.rsplit("_", 1)[0],
        "num_steps": n_steps,
        "mean_reward": mean_reward,
        "mae_vs_zero": -mean_reward,
        "mean_p_term": sum_p / n_steps,
        "mean_c_term": sum_c / n_steps,
        "mean_e_term": sum_e / n_steps,
        "max_identity_err": max_id_err,
        "occ_steps": occ_steps,
        "unocc_steps": unocc_steps,
        "mean_c_term_occ_only": (occ_c / occ_steps) if occ_steps else 0.0,
        "mean_c_term_unocc_only": (unocc_c / unocc_steps) if unocc_steps else 0.0,
        "occ_energy_share": (occ_c / total_c) if total_c > 0 else 0.0,
        "unocc_energy_share": (unocc_c / total_c) if total_c > 0 else 0.0,
        "occ_carbon_share": (occ_e / total_e) if total_e > 0 else 0.0,
        "unocc_carbon_share": (unocc_e / total_e) if total_e > 0 else 0.0,
        "mean_blower_w": sum_blower_w / n_steps,
        "mean_ac_elec_w": sum_ac_w / n_steps,
        "mean_pump_w": sum_pump_w / n_steps,
        "mean_gas_w": sum_gas_w / n_steps,
        "total_electricity_usd": sum_elec_usd,
        "total_gas_usd": sum_gas_usd,
        "total_carbon_kg": sum_carbon_kg,
        "pct_occ_steps_oob": (occ_out_of_band_steps / occ_steps * 100.0)
        if occ_steps
        else 0.0,
        "pct_occ_steps_gt5k": (occ_gt5k_steps / occ_steps * 100.0)
        if occ_steps
        else 0.0,
        "worst_occ_excursion_k": worst_occ_excursion_k,
        "mean_norm_regret_by_hour": {
            k: (v[0] / v[1] if v[1] > 0 else 0.0) for k, v in buckets.items()
        },
        "policy_ms_per_step": pol_ms,
        "sim_ms_per_step": sim_ms,
        "wall_s": wall_s,
        "projected_259200_h": (pol_ms + sim_ms) * 259200.0 / 1000.0 / 3600.0,
    }
    if use_cache and max_steps == 8640:
        _atomic_write_json(cache_path, result)
    return result


def _run_job(job: tuple[str, str, str]) -> dict[str, Any]:
    return run_episode(*job, max_steps=8640, use_cache=True)


def _format_text_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("SMART BUILDINGS PHASE 0 EDA & BASELINE BENCHMARK SUMMARY")
    lines.append("=" * 80)
    det = summary["determinism_check"]
    lines.append(
        f"Determinism (480 steps x2 on {det['scenario']}): "
        f"r1={det['mean_reward_1']:.8f}, r2={det['mean_reward_2']:.8f}, "
        f"diff={det['abs_diff']:.1e}, max_id_err={det['max_identity_err']:.2e}"
    )
    lines.append("")
    lines.append("BUILDINGS (6 training buildings):")
    lines.append(
        "building           | flrs | grid        | K |  V | area_m2 (min/med/max)    | U_fac | env_MJ | obs | act(d/c)"
    )
    for b in summary["buildings"]["buildings"]:
        lines.append(
            f"{b['building']:18s} | {b['num_floors']:4d} | "
            f"{b['grid_shape'][0]:3d}x{b['grid_shape'][1]:<3d}     | "
            f"{b['num_ahus_K']:1d} | {b['num_zones_V']:2d} | "
            f"{b['zone_area_min_m2']:5.1f}/{b['zone_area_median_m2']:5.1f}/{b['zone_area_max_m2']:6.1f}  | "
            f"{b['facade_u_w_m2k']:5.3f} | {b['envelope_vol_cap_mj_m3k']:6.3f} | "
            f"{b['obs_dim']:3d} | {b['discrete_action_dim']:2d}/{b['continuous_action_dim']:3d}"
        )

    lines.append("")
    lines.append("WEATHER STATIONS (mean across 8 strips per station):")
    w_df = pd.DataFrame(summary["weather"]["strips"])
    for st, grp in w_df.groupby("station"):
        lines.append(
            f"  {st:12s}: min={grp['temp_min_c'].min():6.2f}C, "
            f"mean={grp['temp_mean_c'].mean():6.2f}C, "
            f"max={grp['temp_max_c'].max():6.2f}C, "
            f"<-6.8C={grp['pct_lt_minus_6_8c'].mean():5.1f}%, "
            f"10-21C={grp['pct_10_to_21c'].mean():5.1f}%, "
            f">24C={grp['pct_gt_24c'].mean():5.1f}% "
            f"(in_train={int(grp['in_training_set'].sum())}/8)"
        )

    lines.append("")
    lines.append("TRACK A — pid_water FULL 30-SCENARIO BENCHMARK:")
    ta = summary["track_a_pid_water_30"]
    lines.append(
        f"  Overall MAE vs 0: {ta['overall']['mae_vs_zero']:.6f} "
        f"(mean_r={ta['overall']['mean_reward']:.6f}, "
        f"p={ta['overall']['mean_p_term']:.6f}, "
        f"c={ta['overall']['mean_c_term']:.6f}, "
        f"e={ta['overall']['mean_e_term']:.6f}, "
        f"unocc_c_share={ta['overall']['unocc_energy_share']*100:.1f}%, "
        f">5K_occ={ta['overall']['pct_occ_steps_gt5k']:.2f}%, "
        f"pol_ms={ta['overall']['policy_ms_per_step']:.3f}, "
        f"sim_ms={ta['overall']['sim_ms_per_step']:.2f})"
    )
    lines.append("  By Station (6 buildings each):")
    for st, row in ta["by_station"].items():
        lines.append(
            f"    {st:10s}: MAE={row['mae_vs_zero']:.5f} | p={row['mean_p_term']:.5f} "
            f"c={row['mean_c_term']:.5f} e={row['mean_e_term']:.5f} | "
            f"unocc_c={row['unocc_energy_share']*100:4.1f}% | "
            f"worst_occ={row['worst_occ_excursion_k']:5.2f}K"
        )
    lines.append("  By Building (5 stations each):")
    for bld, row in ta["by_building"].items():
        lines.append(
            f"    {bld:16s}: MAE={row['mae_vs_zero']:.5f} | p={row['mean_p_term']:.5f} "
            f"c={row['mean_c_term']:.5f} e={row['mean_e_term']:.5f} | "
            f">5K={row['pct_occ_steps_gt5k']:5.2f}% | "
            f"worst_occ={row['worst_occ_excursion_k']:5.2f}K"
        )

    lines.append("")
    lines.append("TRACK B — 6-POLICY x 5-STATION MATRIX:")
    for pol, row in summary["track_b_matrix"]["by_policy"].items():
        lines.append(
            f"  {pol:15s}: MAE={row['mae_vs_zero']:.5f} | p={row['mean_p_term']:.5f} "
            f"c={row['mean_c_term']:.5f} e={row['mean_e_term']:.5f} | "
            f"oob={row['pct_occ_steps_oob']:5.1f}% >5K={row['pct_occ_steps_gt5k']:5.2f}% | "
            f"worst={row['worst_occ_excursion_k']:5.2f}K"
        )
    return "\n".join(lines) + "\n"


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    return {
        "count": int(len(df)),
        "mae_vs_zero": float(df["mae_vs_zero"].mean()),
        "mean_reward": float(df["mean_reward"].mean()),
        "mean_p_term": float(df["mean_p_term"].mean()),
        "mean_c_term": float(df["mean_c_term"].mean()),
        "mean_e_term": float(df["mean_e_term"].mean()),
        "max_identity_err": float(df["max_identity_err"].max()),
        "occ_energy_share": float(df["occ_energy_share"].mean()),
        "unocc_energy_share": float(df["unocc_energy_share"].mean()),
        "pct_occ_steps_oob": float(df["pct_occ_steps_oob"].mean()),
        "pct_occ_steps_gt5k": float(df["pct_occ_steps_gt5k"].mean()),
        "worst_occ_excursion_k": float(df["worst_occ_excursion_k"].max()),
        "mean_blower_w": float(df["mean_blower_w"].mean()),
        "mean_ac_elec_w": float(df["mean_ac_elec_w"].mean()),
        "mean_pump_w": float(df["mean_pump_w"].mean()),
        "mean_gas_w": float(df["mean_gas_w"].mean()),
        "total_electricity_usd": float(df["total_electricity_usd"].mean()),
        "total_gas_usd": float(df["total_gas_usd"].mean()),
        "policy_ms_per_step": float(df["policy_ms_per_step"].mean()),
        "sim_ms_per_step": float(df["sim_ms_per_step"].mean()),
        "projected_259200_h": float(df["projected_259200_h"].mean()),
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Cataloging buildings, observations, and weather...", flush=True)
    buildings_catalog = catalog_buildings_and_obs()
    weather_catalog = catalog_weather()

    eval_scenarios = sorted(
        f"{p.parent.parent.name}/{p.parent.name}"
        for p in (SB_ROOT / "evaluation_scenarios").glob("*/*/config.gin")
    )
    train_yaml = yaml.safe_load((SB_ROOT / "training_set.yaml").read_text())
    train_pairs = [(s["building"], s["weather"]) for s in train_yaml["scenarios"]]

    print("[2/4] Running 480-step determinism + Numba JIT warmup check...", flush=True)
    d1 = run_episode(
        "pid_water", "building_train_8", "atlanta_1", max_steps=480, use_cache=False
    )
    d2 = run_episode(
        "pid_water", "building_train_8", "atlanta_1", max_steps=480, use_cache=False
    )
    det_diff = abs(d1["mean_reward"] - d2["mean_reward"])
    max_det_id_err = max(d1["max_identity_err"], d2["max_identity_err"])
    if det_diff != 0.0:
        raise AssertionError(f"Non-deterministic rollout: diff={det_diff}")
    if max_det_id_err >= 1e-5:
        raise AssertionError(f"Reward identity error too large: {max_det_id_err}")
    print(
        f"  Determinism PASS (diff={det_diff}, max_id_err={max_det_id_err:.2e})",
        flush=True,
    )

    grid_sizes = {
        b["building"]: b["grid_cells"] for b in buildings_catalog["buildings"]
    }
    jobs: list[tuple[str, str, str]] = []
    for b, w in train_pairs:
        jobs.append(("pid_water", b, w))
    for pol in TRACK_B_POLICIES:
        for b, w in TRACK_B_SCENARIOS:
            jobs.append((pol, b, w))

    # Separate cached vs uncached so we only spawn workers for uncached jobs
    results_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    pending_jobs: list[tuple[str, str, str]] = []
    for job in jobs:
        cp = CACHE_DIR / f"{job[0]}__{job[1]}__{job[2]}.json"
        if cp.exists():
            results_map[job] = json.loads(cp.read_text(encoding="utf-8"))
        else:
            pending_jobs.append(job)

    # LPT ordering: largest grid first
    pending_jobs.sort(key=lambda j: grid_sizes[j[1]], reverse=True)
    print(
        f"[3/4] Running {len(pending_jobs)} uncached / {len(jobs)} total episodes across 8 workers...",
        flush=True,
    )

    if pending_jobs:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
            futs = {ex.submit(_run_job, job): job for job in pending_jobs}
            done_cnt = 0
            for fut in as_completed(futs):
                job = futs[fut]
                res = fut.result()
                results_map[job] = res
                done_cnt += 1
                print(
                    f"  [{done_cnt:2d}/{len(pending_jobs)}] {job[0]:14s} "
                    f"{job[1]}/{job[2]:12s} MAE={res['mae_vs_zero']:.5f} "
                    f"({res['wall_s']:.1f}s, elapsed={time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )

    print("[4/4] Aggregating reports...", flush=True)
    track_a_rows = [results_map[("pid_water", b, w)] for b, w in train_pairs]
    track_b_rows = [
        results_map[(pol, b, w)]
        for pol in ["pid_water"] + TRACK_B_POLICIES
        for b, w in TRACK_B_SCENARIOS
    ]

    for row in track_a_rows + track_b_rows:
        if row["max_identity_err"] >= 1e-5:
            raise AssertionError(
                f"Identity check failed for {row['policy']} {row['building']}/{row['weather']}: {row['max_identity_err']}"
            )

    ta_df = pd.DataFrame(track_a_rows)
    tb_df = pd.DataFrame(track_b_rows)

    summary = {
        "evaluation_scenarios": eval_scenarios,
        "training_pairs_count": len(train_pairs),
        "buildings": buildings_catalog,
        "weather": weather_catalog,
        "determinism_check": {
            "scenario": "building_train_8/atlanta_1",
            "num_steps": 480,
            "mean_reward_1": d1["mean_reward"],
            "mean_reward_2": d2["mean_reward"],
            "abs_diff": det_diff,
            "max_identity_err": max_det_id_err,
        },
        "track_a_pid_water_30": {
            "overall": _aggregate_rows(track_a_rows),
            "by_station": {
                st: _aggregate_rows(grp.to_dict("records"))
                for st, grp in ta_df.groupby("station")
            },
            "by_building": {
                bld: _aggregate_rows(grp.to_dict("records"))
                for bld, grp in ta_df.groupby("building")
            },
            "episodes": track_a_rows,
        },
        "track_b_matrix": {
            "scenarios": [f"{b}/{w}" for b, w in TRACK_B_SCENARIOS],
            "by_policy": {
                pol: _aggregate_rows(grp.to_dict("records"))
                for pol, grp in tb_df.groupby("policy")
            },
            "episodes": track_b_rows,
        },
    }

    _atomic_write_json(REPORTS_DIR / "eda_summary.json", summary)
    txt = _format_text_report(summary)
    (REPORTS_DIR / "eda_summary.txt").write_text(txt, encoding="utf-8")
    print(txt, flush=True)


if __name__ == "__main__":
    main()
