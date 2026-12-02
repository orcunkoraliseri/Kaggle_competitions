"""Phase 2B: Generate isolated 6-scenario `v2_stress` bank under `data/generated/v2_stress/`.

Covers:
  1. `v2_stress/v2_ashp_fairbanks`   : real AirSourceHeatPump + building_train_8/fairbanks_8
  2. `v2_stress/v2_ashp_atlanta`     : real AirSourceHeatPump + building_train_8/atlanta_1
  3. `v2_stress/v2_hot_riyadh_p10k`  : building_train_8/phoenix_4 shifted +10.0 K
  4. `v2_stress/v2_cold_heavy_m15k`  : procedural heavy_masonry + fairbanks shifted -15.0 K
  5. `v2_stress/v2_shift_sched_0820` : building_train_8/denver_6 with 08:00-20:00 schedule
  6. `v2_stress/v2_light_steel_minn` : procedural light_steel_frame + minneapolis_1

Never modifies `data/raw/` or `reports/folds.csv`. Outputs `reports/v2_stress_folds.csv`.
"""

from __future__ import annotations

import contextlib
import pathlib
import re
import shutil
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.io import DATA_RAW_DIR, REPORTS_DIR, ensure_simulator_paths, load_scenario_env, validate_policy_action

GENERATED_ROOT = (REPO_ROOT / "data" / "generated" / "v2_stress").resolve()
WEATHER_OUT_DIR = GENERATED_ROOT / "weather"
OUT_FOLDS_CSV = REPORTS_DIR / "v2_stress_folds.csv"


def _write_shifted_weather(src_csv: pathlib.Path, dst_csv: pathlib.Path, delta_k: float) -> pathlib.Path:
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src_csv, index_col=0)
    df["TempC"] = df["TempC"].astype(float) + float(delta_k)
    if "DewPointC" in df.columns:
        df["DewPointC"] = (df["DewPointC"].astype(float) + float(delta_k)).clip(upper=df["TempC"])
    if "TempF" in df.columns:
        df["TempF"] = df["TempC"] * 9.0 / 5.0 + 32.0
    df.to_csv(dst_csv)
    return dst_csv


def _clone_scenario(
    src_scen_rel: str,
    dst_scen_id: str,
    *,
    weather_dst_rel_from_raw: str | None = None,
    use_ashp: bool = False,
    shift_schedule_0820: bool = False,
) -> pathlib.Path:
    src_dir = REPO_ROOT / src_scen_rel
    dst_dir = GENERATED_ROOT / dst_scen_id
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("floor_plan.npy", "zone_map.npy", "config.yaml"):
        if (src_dir / fname).exists():
            shutil.copy2(src_dir / fname, dst_dir / fname)

    gin_txt = (src_dir / "config.gin").read_text(encoding="utf-8")
    dst_rel_from_raw = f"../generated/v2_stress/{dst_scen_id}"
    gin_txt = re.sub(
        r'floor_plan_filepath\s*=\s*"[^"]+"',
        f'floor_plan_filepath = "{dst_rel_from_raw}/floor_plan.npy"',
        gin_txt,
    )
    gin_txt = re.sub(
        r'zone_map_filepath\s*=\s*"[^"]+"',
        f'zone_map_filepath = "{dst_rel_from_raw}/zone_map.npy"',
        gin_txt,
    )
    gin_txt = re.sub(
        r"# Scenario: .+",
        f"# Scenario: {dst_scen_id} (derived from {src_scen_rel})",
        gin_txt,
        count=1,
    )
    if weather_dst_rel_from_raw is not None:
        gin_txt = re.sub(
            r"weather_csv_path\s*=\s*'[^']+'",
            f"weather_csv_path = '{weather_dst_rel_from_raw}'",
            gin_txt,
        )

    if use_ashp:
        boiler_block_pat = (
            r"hvac/Boiler:\s*\n"
            r"(?:[ \t]+[^\n]*\n)+"
            r"\s*\n"
            r"hvac/HotWaterSystem:\s*\n"
            r"[ \t]+pump\s*=\s*@hvac/WaterPump\(\)\s*\n"
            r"[ \t]+heat_source\s*=\s*@hvac/Boiler\(\)\s*\n"
            r"[ \t]+device_id\s*=\s*'hws'"
        )
        ashp_repl = (
            "hvac/AirSourceHeatPump:\n"
            "  supply_water_temperature_setpoint = %supply_water_temperature_setpoint\n"
            "  max_heating_capacity_w = 180000.0\n"
            "  nominal_cop = 3.2\n"
            "\n"
            "hvac/HotWaterSystem:\n"
            "  pump = @hvac/WaterPump()\n"
            "  heat_source = @hvac/AirSourceHeatPump()\n"
            "  device_id = 'hws'"
        )
        gin_txt, n_sub = re.subn(boiler_block_pat, ashp_repl, gin_txt, count=1)
        assert n_sub == 1, f"Failed to substitute Boiler -> AirSourceHeatPump in {src_scen_rel}"

    if shift_schedule_0820:
        replacements = [
            (r"morning_start_hour\s*=\s*\d+", "morning_start_hour = 8"),
            (r"evening_start_hour\s*=\s*\d+", "evening_start_hour = 20"),
            (r"earliest_expected_arrival_hour\s*=\s*\d+", "earliest_expected_arrival_hour = 8"),
            (r"latest_expected_arrival_hour\s*=\s*\d+", "latest_expected_arrival_hour = 13"),
            (r"earliest_expected_departure_hour\s*=\s*\d+", "earliest_expected_departure_hour = 14"),
            (r"latest_expected_departure_hour\s*=\s*\d+", "latest_expected_departure_hour = 20"),
        ]
        for pat, rep in replacements:
            gin_txt, n_sub = re.subn(pat, rep, gin_txt, count=1)
            assert n_sub == 1, f"Failed schedule regex {pat} in {src_scen_rel}"

    (dst_dir / "config.gin").write_text(gin_txt, encoding="utf-8")
    return dst_dir


def _generate_procedural(cfg: dict[str, Any], weather_rel_override: str | None = None) -> pathlib.Path:
    ensure_simulator_paths()
    from smart_buildings.smart_control.utils.scenario_generator import generate_scenario_from_dict

    cfg_copy = dict(cfg)
    cfg_copy["output_base_dir"] = str(GENERATED_ROOT)
    with contextlib.chdir(DATA_RAW_DIR):
        res = generate_scenario_from_dict(cfg_copy)
    out_dir = pathlib.Path(res["output_dir"]).resolve()
    gin_path = out_dir / "config.gin"
    gin_txt = gin_path.read_text(encoding="utf-8")
    rel_dir = f"../generated/v2_stress/{cfg['name']}"
    gin_txt = re.sub(
        r'floor_plan_filepath\s*=\s*"[^"]+"',
        f'floor_plan_filepath = "{rel_dir}/floor_plan.npy"',
        gin_txt,
    )
    gin_txt = re.sub(
        r'zone_map_filepath\s*=\s*"[^"]+"',
        f'zone_map_filepath = "{rel_dir}/zone_map.npy"',
        gin_txt,
    )
    if weather_rel_override is not None:
        gin_txt = re.sub(
            r"weather_csv_path\s*=\s*'[^']+'",
            f"weather_csv_path = '{weather_rel_override}'",
            gin_txt,
        )
    gin_path.write_text(gin_txt, encoding="utf-8")
    return out_dir


def build_all() -> pd.DataFrame:
    GENERATED_ROOT.mkdir(parents=True, exist_ok=True)
    weather_dir_raw = DATA_RAW_DIR / "smart_buildings" / "weather" / "csv"

    _write_shifted_weather(weather_dir_raw / "phoenix.csv", WEATHER_OUT_DIR / "phoenix_p10k.csv", +10.0)
    _write_shifted_weather(weather_dir_raw / "fairbanks.csv", WEATHER_OUT_DIR / "fairbanks_m15k.csv", -15.0)

    specs: list[dict[str, Any]] = []

    clone_jobs = [
        {
            "scen_id": "v2_stress/v2_ashp_fairbanks",
            "src_rel": "data/raw/smart_buildings/training_scenarios/building_train_8/fairbanks_8",
            "station": "fairbanks_ashp",
            "weather_override": None,
            "use_ashp": True,
            "shift_0820": False,
        },
        {
            "scen_id": "v2_stress/v2_ashp_atlanta",
            "src_rel": "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1",
            "station": "atlanta_ashp",
            "weather_override": None,
            "use_ashp": True,
            "shift_0820": False,
        },
        {
            "scen_id": "v2_stress/v2_hot_riyadh_p10k",
            "src_rel": "data/raw/smart_buildings/training_scenarios/building_train_8/phoenix_4",
            "station": "phoenix_p10k",
            "weather_override": "../generated/v2_stress/weather/phoenix_p10k.csv",
            "use_ashp": False,
            "shift_0820": False,
        },
        {
            "scen_id": "v2_stress/v2_shift_sched_0820",
            "src_rel": "data/raw/smart_buildings/training_scenarios/building_train_8/denver_6",
            "station": "denver_0820",
            "weather_override": None,
            "use_ashp": False,
            "shift_0820": True,
        },
    ]

    for job in clone_jobs:
        dst = _clone_scenario(
            job["src_rel"],
            job["scen_id"],
            weather_dst_rel_from_raw=job["weather_override"],
            use_ashp=bool(job["use_ashp"]),
            shift_schedule_0820=bool(job["shift_0820"]),
        )
        sid = job["scen_id"]
        specs.append(
            {
                "scenario_id": sid,
                "tier": "v2_stress",
                "is_tune_fast": False,
                "building": sid.split("/")[0],
                "weather": sid.split("/")[1],
                "station": job["station"],
                "scenario_dir": dst.relative_to(REPO_ROOT).as_posix(),
                "is_locked": False,
                "_expect_ashp": bool(job["use_ashp"]),
                "_expect_0820": bool(job["shift_0820"]),
            }
        )

    proc_cfgs = [
        (
            {
                "name": "v2_stress/v2_cold_heavy_m15k",
                "seed": 8201,
                "construction": "heavy_masonry",
                "floor_plan": {
                    "building_shape": "h_shape",
                    "shape_ratio": 0.34,
                    "width": 300,
                    "height": 195,
                    "num_floors": 2,
                    "min_room_size": 27,
                    "max_room_size": 40,
                },
                "ahu": {"num_ahus": 3, "max_zones_per_ahu": 10},
                "weather": {
                    "weather_csv": str((WEATHER_OUT_DIR / "fairbanks_m15k.csv").resolve()),
                    "start_timestamp": "2023-11-12 06:00",
                    "convection_coefficient": 9.0,
                },
                "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
                "write_metrics_dir": False,
            },
            "../generated/v2_stress/weather/fairbanks_m15k.csv",
            "fairbanks_m15k",
        ),
        (
            {
                "name": "v2_stress/v2_light_steel_minn",
                "seed": 8202,
                "construction": "light_steel_frame",
                "floor_plan": {
                    "building_shape": "t_shape",
                    "shape_ratio": 0.35,
                    "width": 290,
                    "height": 190,
                    "num_floors": 2,
                    "min_room_size": 26,
                    "max_room_size": 38,
                },
                "ahu": {"num_ahus": 3, "max_zones_per_ahu": 10},
                "weather": {
                    "weather_csv": "csv/minneapolis.csv",
                    "start_timestamp": "2023-01-08 06:00",
                    "convection_coefficient": 21.5,
                },
                "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
                "write_metrics_dir": False,
            },
            None,
            "minneapolis",
        ),
    ]

    for cfg, w_override, station in proc_cfgs:
        dst = _generate_procedural(cfg, weather_rel_override=w_override)
        sid = cfg["name"]
        specs.append(
            {
                "scenario_id": sid,
                "tier": "v2_stress",
                "is_tune_fast": False,
                "building": sid.split("/")[0],
                "weather": sid.split("/")[1],
                "station": station,
                "scenario_dir": dst.relative_to(REPO_ROOT).as_posix(),
                "is_locked": False,
                "_expect_ashp": False,
                "_expect_0820": False,
            }
        )

    csv_cols = ["scenario_id", "tier", "is_tune_fast", "building", "weather", "station", "scenario_dir", "is_locked"]
    df = pd.DataFrame([{k: row[k] for k in csv_cols} for row in specs], columns=csv_cols)
    OUT_FOLDS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FOLDS_CSV, index=False)
    print(f"Wrote {len(df)} scenarios to {OUT_FOLDS_CSV}", flush=True)

    # Smoke-verify runtime classes, schedules, and 24-step execution
    for row in specs:
        env, meta, spec = load_scenario_env(REPO_ROOT / row["scenario_dir"])
        hs = env.building.simulator.hvac.hot_water_system._heat_source
        hs_name = type(hs).__name__
        expected_hs = "AirSourceHeatPump" if row["_expect_ashp"] else "Boiler"
        assert hs_name == expected_hs, f"{row['scenario_id']}: expected {expected_hs}, got {hs_name}"
        if row["_expect_0820"]:
            assert int(meta["morning_start_hour"]) == 8 and int(meta["evening_start_hour"]) == 20, (
                f"Expected 08:00-20:00 schedule, got {meta['morning_start_hour']}..{meta['evening_start_hour']}"
            )
            occ = env.building.simulator._occupancy
            assert occ.earliest_expected_arrival_hour == 8 and occ.latest_expected_departure_hour == 20

        obs, _ = env.reset()
        cont = np.zeros(spec["continuous_action"].shape, dtype=np.float32)
        disc = np.zeros(spec["discrete_action"].shape, dtype=np.int32)
        act = validate_policy_action({"continuous_action": cont, "discrete_action": disc}, spec)
        for _ in range(24):
            obs, r, term, trunc, _ = env.step(act)
            assert np.isfinite(float(r)), f"Non-finite reward on {row['scenario_id']}"
            if term or trunc:
                break
        print(
            f"  [OK] {row['scenario_id']:32s} heat_source={hs_name:18s} "
            f"sched={meta['morning_start_hour']:02d}-{meta['evening_start_hour']:02d} "
            f"ahus={spec['discrete_action'].shape[0]-1} obs={len(obs)}",
            flush=True,
        )
    return df


if __name__ == "__main__":
    build_all()
