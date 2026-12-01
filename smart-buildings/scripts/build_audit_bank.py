"""Materialize the locked Phase 5 `audit-18` generalization bank (`data/generated/audit_scenarios/`).

Generates 6 unseen procedural buildings (`building_audit_1..6`, seed-scanned from 9001+
to guarantee all zones >= 20 m^2) paired with the 18 locked unused weather strips in
`reports/folds.csv` (8 `minneapolis_*` + 10 unused strips across all 5 stations).
"""

from __future__ import annotations

import contextlib
import pathlib
import re
import shutil
from typing import Any

import yaml

from sb_ctrl.cv import AUDIT_BUILDING_WEATHER_MAP, FOLDS_PATH, load_folds
from sb_ctrl.io import DATA_RAW_DIR, REPO_ROOT, SB_ROOT, ensure_simulator_paths, load_scenario_env

AUDIT_ROOT = (REPO_ROOT / "data" / "generated" / "audit_scenarios").resolve()

BUILDING_SPECS: dict[str, dict[str, Any]] = {
    "building_audit_1": {
        "seed_start": 9001,
        "construction": "heavy_masonry",
        "floor_plan": {
            "building_shape": "composite",
            "composite_style": "architectural",
            "composite_coverage": 0.70,
            "width": 310,
            "height": 200,
            "num_floors": 3,
            "min_room_size": 27,
            "max_room_size": 42,
        },
        "ahu": {"num_ahus": 3, "max_zones_per_ahu": 10},
    },
    "building_audit_2": {
        "seed_start": 9101,
        "construction": "curtain_wall",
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
    },
    "building_audit_3": {
        "seed_start": 9201,
        "construction": "light_steel_frame",
        "floor_plan": {
            "building_shape": "t_shape",
            "shape_ratio": 0.35,
            "width": 300,
            "height": 200,
            "num_floors": 2,
            "min_room_size": 27,
            "max_room_size": 40,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 8},
    },
    "building_audit_4": {
        "seed_start": 9301,
        "construction": "medium_concrete",
        "floor_plan": {
            "building_shape": "rectangle",
            "width": 290,
            "height": 190,
            "num_floors": 4,
            "min_room_size": 28,
            "max_room_size": 42,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 10},
    },
    "building_audit_5": {
        "seed_start": 9401,
        "construction": "heavy_masonry",
        "floor_plan": {
            "building_shape": "l_shape",
            "shape_ratio": 0.42,
            "width": 310,
            "height": 205,
            "num_floors": 2,
            "min_room_size": 27,
            "max_room_size": 40,
        },
        "ahu": {"num_ahus": 3, "max_zones_per_ahu": 10},
    },
    "building_audit_6": {
        "seed_start": 9501,
        "construction": "curtain_wall",
        "floor_plan": {
            "building_shape": "composite",
            "composite_style": "architectural",
            "composite_coverage": 0.68,
            "width": 315,
            "height": 200,
            "num_floors": 3,
            "min_room_size": 27,
            "max_room_size": 40,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 9},
    },
}


def _rewrite_gin_paths(gin_path: pathlib.Path, scen_rel_id: str, weather_csv_rel: str) -> None:
    gin_txt = gin_path.read_text(encoding="utf-8")
    rel_dir = f"../generated/audit_scenarios/{scen_rel_id}"
    w_path = weather_csv_rel if weather_csv_rel.startswith("smart_buildings/") else f"smart_buildings/weather/{weather_csv_rel}"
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
    gin_txt = re.sub(
        r"weather_csv_path\s*=\s*'[^']+'",
        f"weather_csv_path = '{w_path}'",
        gin_txt,
    )
    gin_path.write_text(gin_txt, encoding="utf-8")


def build_audit_bank() -> None:
    ensure_simulator_paths()
    from smart_buildings.smart_control.utils.scenario_generator import generate_scenario_from_dict

    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    folds = load_folds(FOLDS_PATH, include_locked=True)
    audit_rows = folds[folds["tier"] == "audit"]
    assert len(audit_rows) == 18

    for bld_name, weathers in AUDIT_BUILDING_WEATHER_MAP:
        spec = BUILDING_SPECS[bld_name]
        w0 = weathers[0]
        w0_yaml = yaml.safe_load((SB_ROOT / "weather" / f"{w0}.yaml").read_text(encoding="utf-8"))
        scen0_id = f"{bld_name}/{w0}"

        # Seed-scan until floor plan passes simulator >= 20 m^2 zone check
        seed = int(spec["seed_start"])
        base_dir: pathlib.Path | None = None
        for offset in range(50):
            cand_seed = seed + offset
            cfg = {
                "name": scen0_id,
                "seed": cand_seed,
                "construction": spec["construction"],
                "floor_plan": dict(spec["floor_plan"]),
                "ahu": dict(spec["ahu"]),
                "weather": {
                    "weather_csv": w0_yaml["weather_csv"],
                    "start_timestamp": w0_yaml["start_timestamp"],
                    "convection_coefficient": float(w0_yaml["convection_coefficient"]),
                },
                "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
                "output_base_dir": str(AUDIT_ROOT),
                "write_metrics_dir": False,
            }
            try:
                with contextlib.chdir(DATA_RAW_DIR):
                    res = generate_scenario_from_dict(cfg)
                base_dir = pathlib.Path(res["output_dir"]).resolve()
                _rewrite_gin_paths(base_dir / "config.gin", scen0_id, w0_yaml["weather_csv"])
                print(f"[audit-gen] {bld_name}: seed={cand_seed} ({spec['construction']}) OK", flush=True)
                break
            except ValueError:
                out_cand = AUDIT_ROOT / scen0_id
                if out_cand.exists():
                    shutil.rmtree(out_cand, ignore_errors=True)
        if base_dir is None:
            raise RuntimeError(f"Could not find valid >=20 m^2 seed for {bld_name}")

        # Generate the remaining 2 weather pairings for the SAME building seed
        used_seed = cand_seed
        for w in weathers[1:]:
            wy = yaml.safe_load((SB_ROOT / "weather" / f"{w}.yaml").read_text(encoding="utf-8"))
            scen_id = f"{bld_name}/{w}"
            cfg = {
                "name": scen_id,
                "seed": used_seed,
                "construction": spec["construction"],
                "floor_plan": dict(spec["floor_plan"]),
                "ahu": dict(spec["ahu"]),
                "weather": {
                    "weather_csv": wy["weather_csv"],
                    "start_timestamp": wy["start_timestamp"],
                    "convection_coefficient": float(wy["convection_coefficient"]),
                },
                "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
                "output_base_dir": str(AUDIT_ROOT),
                "write_metrics_dir": False,
            }
            with contextlib.chdir(DATA_RAW_DIR):
                res = generate_scenario_from_dict(cfg)
            dst_dir = pathlib.Path(res["output_dir"]).resolve()
            _rewrite_gin_paths(dst_dir / "config.gin", scen_id, wy["weather_csv"])

    # Smoke-verify every scenario directory in folds.csv loads cleanly
    for _, row in audit_rows.iterrows():
        sdir = REPO_ROOT / str(row["scenario_dir"])
        env, meta, spec = load_scenario_env(sdir)
        obs, _ = env.reset()
        print(
            f"  OK {row['scenario_id']:32s} ahus={spec['discrete_action'].shape[0]-1} obs={len(obs)}",
            flush=True,
        )


if __name__ == "__main__":
    build_audit_bank()
