"""Generate the isolated Phase 3D-2 `train_proc` extreme validation bank (M4).

Creates 8 full-length (30-day) scenarios under `data/generated/train_proc/`:
  - 4 weather-shifted clones of tune buildings (`fairbanks` -18/-15 K, `phoenix` +8 K)
  - 4 procedural extreme constructions (`heavy_masonry`, `curtain_wall`, undersized AHU)

Never modifies `data/raw/`. Outputs `reports/train_proc_folds.csv`.
"""

from __future__ import annotations

import contextlib
import pathlib
import re
import shutil
from typing import Any

import pandas as pd

from sb_ctrl.io import DATA_RAW_DIR, REPORTS_DIR, REPO_ROOT, ensure_simulator_paths, load_scenario_env

GENERATED_ROOT = (REPO_ROOT / "data" / "generated" / "train_proc").resolve()
WEATHER_OUT_DIR = GENERATED_ROOT / "weather"
OUT_FOLDS_CSV = REPORTS_DIR / "train_proc_folds.csv"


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


def _clone_with_shifted_weather(
    src_scen_rel: str,
    dst_scen_id: str,
    weather_dst_rel_from_raw: str,
) -> pathlib.Path:
    src_dir = REPO_ROOT / src_scen_rel
    dst_dir = GENERATED_ROOT / dst_scen_id
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("floor_plan.npy", "zone_map.npy", "config.yaml"):
        shutil.copy2(src_dir / fname, dst_dir / fname)

    gin_txt = (src_dir / "config.gin").read_text(encoding="utf-8")
    dst_rel_from_raw = f"../generated/train_proc/{dst_scen_id}"
    gin_txt = re.sub(
        r"weather_csv_path\s*=\s*'[^']+'",
        f"weather_csv_path = '{weather_dst_rel_from_raw}'",
        gin_txt,
    )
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
    rel_dir = f"../generated/train_proc/{cfg['name']}"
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
    w_path = weather_rel_override or "smart_buildings/weather/csv/fairbanks.csv"
    gin_txt = re.sub(
        r"weather_csv_path\s*=\s*'[^']+'",
        f"weather_csv_path = '{w_path}'",
        gin_txt,
    )
    gin_path.write_text(gin_txt, encoding="utf-8")
    return out_dir


def build_all() -> pd.DataFrame:
    GENERATED_ROOT.mkdir(parents=True, exist_ok=True)
    weather_dir_raw = DATA_RAW_DIR / "smart_buildings" / "weather" / "csv"

    _write_shifted_weather(weather_dir_raw / "fairbanks.csv", WEATHER_OUT_DIR / "fairbanks_m15k.csv", -15.0)
    _write_shifted_weather(weather_dir_raw / "fairbanks.csv", WEATHER_OUT_DIR / "fairbanks_m18k.csv", -18.0)
    _write_shifted_weather(weather_dir_raw / "phoenix.csv", WEATHER_OUT_DIR / "phoenix_p8k.csv", +8.0)

    specs: list[dict[str, Any]] = []

    # 1-4: Shifted extreme weather clones of tune buildings
    clones = [
        ("proc_shift/b8_fairbanks_m18k", "data/raw/smart_buildings/training_scenarios/building_train_8/fairbanks_8", "../generated/train_proc/weather/fairbanks_m18k.csv", "fairbanks_m18k"),
        ("proc_shift/b2_fairbanks_m15k", "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2", "../generated/train_proc/weather/fairbanks_m15k.csv", "fairbanks_m15k"),
        ("proc_shift/b5_fairbanks_m15k", "data/raw/smart_buildings/training_scenarios/building_train_5/fairbanks_5", "../generated/train_proc/weather/fairbanks_m15k.csv", "fairbanks_m15k"),
        ("proc_shift/b8_phoenix_p8k", "data/raw/smart_buildings/training_scenarios/building_train_8/phoenix_4", "../generated/train_proc/weather/phoenix_p8k.csv", "phoenix_p8k"),
    ]
    for scen_id, src_rel, w_rel, station in clones:
        dst = _clone_with_shifted_weather(src_rel, scen_id, w_rel)
        specs.append({
            "scenario_id": scen_id,
            "tier": "train_proc",
            "is_tune_fast": False,
            "building": scen_id.split("/")[0],
            "weather": scen_id.split("/")[1],
            "station": station,
            "scenario_dir": dst.relative_to(REPO_ROOT).as_posix(),
            "is_locked": False,
        })

    # 5-8: Procedural extreme constructions & undersized AHU
    proc_cfgs = [
        {
            "name": "proc_heavy/fairbanks_cold",
            "seed": 7101,
            "construction": "heavy_masonry",
            "floor_plan": {
                "building_shape": "composite",
                "composite_style": "architectural",
                "composite_coverage": 0.72,
                "width": 320,
                "height": 200,
                "num_floors": 3,
                "min_room_size": 28,
                "max_room_size": 42,
            },
            "ahu": {"num_ahus": 3, "max_zones_per_ahu": 10},
            "weather": {
                "weather_csv": "csv/fairbanks.csv",
                "start_timestamp": "2023-10-22 06:00",
                "convection_coefficient": 8.8,
            },
            "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
            "write_metrics_dir": False,
        },
        {
            "name": "proc_heavy/fairbanks_m15k",
            "seed": 7102,
            "construction": "heavy_masonry",
            "floor_plan": {
                "building_shape": "h_shape",
                "shape_ratio": 0.34,
                "width": 310,
                "height": 195,
                "num_floors": 2,
                "min_room_size": 27,
                "max_room_size": 40,
            },
            "ahu": {"num_ahus": 3, "max_zones_per_ahu": 10},
            "weather": {
                "weather_csv": str((WEATHER_OUT_DIR / "fairbanks_m15k.csv").resolve()),
                "start_timestamp": "2023-10-22 06:00",
                "convection_coefficient": 9.0,
            },
            "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
            "write_metrics_dir": False,
        },
        {
            "name": "proc_curtain/fairbanks_cold",
            "seed": 7103,
            "construction": "curtain_wall",
            "floor_plan": {
                "building_shape": "t_shape",
                "shape_ratio": 0.35,
                "width": 300,
                "height": 200,
                "num_floors": 2,
                "min_room_size": 27,
                "max_room_size": 40,
            },
            "ahu": {"num_ahus": 3, "max_zones_per_ahu": 10},
            "weather": {
                "weather_csv": "csv/fairbanks.csv",
                "start_timestamp": "2023-10-22 06:00",
                "convection_coefficient": 9.5,
            },
            "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
            "write_metrics_dir": False,
        },
        {
            "name": "proc_tight/fairbanks_cold",
            "seed": 7104,
            "construction": "medium_concrete",
            "floor_plan": {
                "building_shape": "composite",
                "composite_style": "architectural",
                "composite_coverage": 0.70,
                "width": 320,
                "height": 210,
                "num_floors": 2,
                "min_room_size": 27,
                "max_room_size": 39,
            },
            "ahu": {"num_ahus": 2, "max_zones_per_ahu": 12, "max_air_flow_rate": 10.5},
            "weather": {
                "weather_csv": "csv/fairbanks.csv",
                "start_timestamp": "2023-10-22 06:00",
                "convection_coefficient": 9.0,
            },
            "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
            "write_metrics_dir": False,
        },
    ]

    for cfg in proc_cfgs:
        w_override = "../generated/train_proc/weather/fairbanks_m15k.csv" if "m15k" in cfg["name"] else None
        dst = _generate_procedural(cfg, weather_rel_override=w_override)
        scen_id = cfg["name"]
        station = "fairbanks_m15k" if "m15k" in scen_id else "fairbanks"
        specs.append({
            "scenario_id": scen_id,
            "tier": "train_proc",
            "is_tune_fast": False,
            "building": scen_id.split("/")[0],
            "weather": scen_id.split("/")[1],
            "station": station,
            "scenario_dir": dst.relative_to(REPO_ROOT).as_posix(),
            "is_locked": False,
        })

    df = pd.DataFrame(specs)
    OUT_FOLDS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FOLDS_CSV, index=False)
    print(f"Wrote {len(df)} scenarios to {OUT_FOLDS_CSV}", flush=True)

    # Smoke-verify every scenario loads cleanly via load_scenario_env
    for row in specs:
        env, meta, spec = load_scenario_env(REPO_ROOT / row["scenario_dir"])
        obs, _ = env.reset()
        print(
            f"  OK {row['scenario_id']}: meta_keys={len(meta)}, ahus={spec['discrete_action'].shape[0]-1}, obs_keys={len(obs)}",
            flush=True,
        )
    return df


if __name__ == "__main__":
    build_all()
