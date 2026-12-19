"""Generate and SHA-256 lock the pristine `fresh_v5-24` holdout bank.

Creates 24 brand-new unseen procedural scenarios (`6` unseen buildings across all
4 constructions, seeds `10101+..10601+`, paired with `4` unused 30-day weather
windows / cold-hot shifts per building) under `data/generated/fresh_v5_holdout/`.

Zero policy steps are executed during generation (only `env.reset()` load checks).
Outputs:
  - `reports/fresh_v5_holdout_folds.csv` (`tier="fresh_holdout"`, `is_locked=True`)
  - `reports/fresh_v5_holdout_sha256.json` (immutable cryptographic manifest)
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import pathlib
import re
import shutil
import sys
from typing import Any

import pandas as pd

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.io import (
    DATA_RAW_DIR,
    REPORTS_DIR,
    ensure_simulator_paths,
    load_scenario_env,
)

FRESH_ROOT: pathlib.Path = (
    REPO_ROOT / "data" / "generated" / "fresh_v5_holdout"
).resolve()
WEATHER_OUT_DIR: pathlib.Path = FRESH_ROOT / "weather"
OUT_FOLDS_CSV: pathlib.Path = REPORTS_DIR / "fresh_v5_holdout_folds.csv"
OUT_MANIFEST_JSON: pathlib.Path = REPORTS_DIR / "fresh_v5_holdout_sha256.json"

BUILDING_SPECS: dict[str, dict[str, Any]] = {
    "building_fresh_1": {
        "seed_start": 10101,
        "construction": "curtain_wall",
        "floor_plan": {
            "building_shape": "composite",
            "composite_style": "architectural",
            "composite_coverage": 0.70,
            "width": 310,
            "height": 200,
            "num_floors": 3,
            "min_room_size": 27,
            "max_room_size": 41,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 9},
        "weathers": ["fbx_nov19", "minn_jan22", "atl_feb12", "phx_jul02"],
    },
    "building_fresh_2": {
        "seed_start": 10201,
        "construction": "heavy_masonry",
        "floor_plan": {
            "building_shape": "h_shape",
            "shape_ratio": 0.35,
            "width": 305,
            "height": 195,
            "num_floors": 2,
            "min_room_size": 27,
            "max_room_size": 40,
        },
        "ahu": {"num_ahus": 3, "max_zones_per_ahu": 10},
        "weathers": ["fbx_mar05", "minn_nov19_m6k", "den_feb05", "sgp_may14"],
    },
    "building_fresh_3": {
        "seed_start": 10301,
        "construction": "light_steel_frame",
        "floor_plan": {
            "building_shape": "t_shape",
            "shape_ratio": 0.36,
            "width": 300,
            "height": 200,
            "num_floors": 2,
            "min_room_size": 27,
            "max_room_size": 40,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 8},
        "weathers": ["minn_jan22_m8k", "fbx_nov19", "phx_feb19", "phx_jul02_p5k"],
    },
    "building_fresh_4": {
        "seed_start": 10401,
        "construction": "medium_concrete",
        "floor_plan": {
            "building_shape": "l_shape",
            "shape_ratio": 0.42,
            "width": 310,
            "height": 205,
            "num_floors": 3,
            "min_room_size": 27,
            "max_room_size": 41,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 9},
        "weathers": ["fbx_nov19", "minn_jan22", "den_nov26", "atl_jun18"],
    },
    "building_fresh_5": {
        "seed_start": 10501,
        "construction": "curtain_wall",
        "floor_plan": {
            "building_shape": "rectangle",
            "width": 295,
            "height": 190,
            "num_floors": 4,
            "min_room_size": 28,
            "max_room_size": 42,
        },
        "ahu": {"num_ahus": 5, "max_zones_per_ahu": 9},
        "weathers": ["minn_nov19_m6k", "fbx_mar05", "den_feb05", "sgp_may14"],
    },
    "building_fresh_6": {
        "seed_start": 10601,
        "construction": "heavy_masonry",
        "floor_plan": {
            "building_shape": "composite",
            "composite_style": "architectural",
            "composite_coverage": 0.69,
            "width": 315,
            "height": 200,
            "num_floors": 3,
            "min_room_size": 27,
            "max_room_size": 40,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 9},
        "weathers": ["minn_jan22_m8k", "fbx_mar05", "atl_feb12", "phx_jul02_p5k"],
    },
}

WEATHER_SPECS: dict[str, dict[str, Any]] = {
    "fbx_nov19": {
        "src_csv": "fairbanks.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-11-19 06:00",
        "convection_coefficient": 10.5,
        "station": "fairbanks",
        "regime": "cold_arctic",
    },
    "fbx_mar05": {
        "src_csv": "fairbanks.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-03-05 06:00",
        "convection_coefficient": 9.5,
        "station": "fairbanks",
        "regime": "cold_feasible",
    },
    "minn_jan22": {
        "src_csv": "minneapolis.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-01-22 06:00",
        "convection_coefficient": 18.0,
        "station": "minneapolis",
        "regime": "cold_feasible",
    },
    "minn_nov19_m6k": {
        "src_csv": "minneapolis.csv",
        "delta_k": -6.0,
        "shifted_name": "minneapolis_m6k.csv",
        "start_timestamp": "2023-11-19 06:00",
        "convection_coefficient": 17.5,
        "station": "minneapolis_m6k",
        "regime": "cold_shifted",
    },
    "minn_jan22_m8k": {
        "src_csv": "minneapolis.csv",
        "delta_k": -8.0,
        "shifted_name": "minneapolis_m8k.csv",
        "start_timestamp": "2023-01-22 06:00",
        "convection_coefficient": 19.0,
        "station": "minneapolis_m8k",
        "regime": "cold_shifted",
    },
    "den_feb05": {
        "src_csv": "denver.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-02-05 06:00",
        "convection_coefficient": 14.0,
        "station": "denver",
        "regime": "swing_cold",
    },
    "den_nov26": {
        "src_csv": "denver.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-11-26 06:00",
        "convection_coefficient": 13.0,
        "station": "denver",
        "regime": "swing_mild",
    },
    "atl_feb12": {
        "src_csv": "atlanta.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-02-12 06:00",
        "convection_coefficient": 11.0,
        "station": "atlanta",
        "regime": "swing_mild",
    },
    "atl_jun18": {
        "src_csv": "atlanta.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-06-18 06:00",
        "convection_coefficient": 9.5,
        "station": "atlanta",
        "regime": "hot_humid",
    },
    "phx_feb19": {
        "src_csv": "phoenix.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-02-19 06:00",
        "convection_coefficient": 10.0,
        "station": "phoenix",
        "regime": "swing_mild",
    },
    "phx_jul02": {
        "src_csv": "phoenix.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-07-02 06:00",
        "convection_coefficient": 10.0,
        "station": "phoenix",
        "regime": "hot_desert",
    },
    "phx_jul02_p5k": {
        "src_csv": "phoenix.csv",
        "delta_k": 5.0,
        "shifted_name": "phoenix_p5k.csv",
        "start_timestamp": "2023-07-02 06:00",
        "convection_coefficient": 11.0,
        "station": "phoenix_p5k",
        "regime": "hot_shifted",
    },
    "sgp_may14": {
        "src_csv": "singapore.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-05-14 06:00",
        "convection_coefficient": 8.5,
        "station": "singapore",
        "regime": "hot_humid",
    },
}


def _sha256_file(path: pathlib.Path) -> str:
    """Compute hex SHA-256 digest of a file on disk.

    Args:
        path: File path to hash.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _write_shifted_weather(
    src_csv: pathlib.Path, dst_csv: pathlib.Path, delta_k: float
) -> pathlib.Path:
    """Create a temperature-shifted weather CSV preserving schema.

    Args:
        src_csv: Raw source weather CSV path.
        dst_csv: Destination CSV path under `fresh_v5_holdout/weather/`.
        delta_k: Uniform temperature shift in Kelvin/Celsius.

    Returns:
        Path to the written CSV file.
    """
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src_csv, index_col=0)
    df["TempC"] = df["TempC"].astype(float) + float(delta_k)
    if "DewPointC" in df.columns:
        df["DewPointC"] = (
            df["DewPointC"].astype(float) + float(delta_k)
        ).clip(upper=df["TempC"])
    if "TempF" in df.columns:
        df["TempF"] = df["TempC"] * 9.0 / 5.0 + 32.0
    df.to_csv(dst_csv)
    return dst_csv


def _rewrite_gin_paths(
    gin_path: pathlib.Path, scen_id: str, weather_rel_from_raw: str
) -> None:
    """Rewrite relative floor plan, zone map, and weather paths in `config.gin`.

    Args:
        gin_path: Generated `config.gin` path.
        scen_id: Relative scenario ID (`building_fresh_X/weather_Y`).
        weather_rel_from_raw: Weather CSV path relative to `data/raw/`.
    """
    gin_txt = gin_path.read_text(encoding="utf-8")
    rel_dir = f"../generated/fresh_v5_holdout/{scen_id}"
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
        f"weather_csv_path = '{weather_rel_from_raw}'",
        gin_txt,
    )
    gin_path.write_text(gin_txt, encoding="utf-8")


def _weather_paths(w_key: str) -> tuple[str, str]:
    """Return `(generator_weather_csv, gin_weather_rel_from_raw)` for `w_key`.

    Args:
        w_key: Key into `WEATHER_SPECS`.

    Returns:
        Tuple of path passed to scenario generator and relative path for `config.gin`.
    """
    ws = WEATHER_SPECS[w_key]
    if abs(float(ws["delta_k"])) > 0.0:
        shifted_name = str(ws["shifted_name"])
        abs_csv = str((WEATHER_OUT_DIR / shifted_name).resolve())
        gin_rel = f"../generated/fresh_v5_holdout/weather/{shifted_name}"
        return abs_csv, gin_rel
    src_csv = str(ws["src_csv"])
    return f"csv/{src_csv}", f"smart_buildings/weather/csv/{src_csv}"


def build_fresh_v5_holdout() -> dict[str, Any]:
    """Generate all 24 pristine `fresh_v5-24` scenarios and lock SHA-256 manifest.

    Returns:
        Manifest dictionary containing per-scenario hashes and aggregate bank digest.
    """
    ensure_simulator_paths()
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_dict,
    )

    FRESH_ROOT.mkdir(parents=True, exist_ok=True)
    raw_weather_dir = DATA_RAW_DIR / "smart_buildings" / "weather" / "csv"

    # 1. Materialize shifted weather strips deterministically
    weather_hashes: dict[str, str] = {}
    for w_key, ws in sorted(WEATHER_SPECS.items()):
        delta_k = float(ws["delta_k"])
        if abs(delta_k) > 0.0:
            dst = _write_shifted_weather(
                raw_weather_dir / str(ws["src_csv"]),
                WEATHER_OUT_DIR / str(ws["shifted_name"]),
                delta_k,
            )
            weather_hashes[dst.relative_to(REPO_ROOT).as_posix()] = _sha256_file(dst)

    rows: list[dict[str, Any]] = []
    manifest_scenarios: list[dict[str, Any]] = []

    # 2. Seed-scan each of the 6 buildings once, then pair with its 4 weather strips
    for bld_name, bspec in BUILDING_SPECS.items():
        weathers = list(bspec["weathers"])
        w0 = weathers[0]
        ws0 = WEATHER_SPECS[w0]
        gen_w0, gin_w0 = _weather_paths(w0)
        scen0_id = f"{bld_name}/{w0}"

        used_seed: int | None = None
        for offset in range(60):
            cand_seed = int(bspec["seed_start"]) + offset
            cfg: dict[str, Any] = {
                "name": scen0_id,
                "seed": cand_seed,
                "construction": str(bspec["construction"]),
                "floor_plan": dict(bspec["floor_plan"]),
                "ahu": dict(bspec["ahu"]),
                "weather": {
                    "weather_csv": gen_w0,
                    "start_timestamp": str(ws0["start_timestamp"]),
                    "convection_coefficient": float(ws0["convection_coefficient"]),
                },
                "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
                "output_base_dir": str(FRESH_ROOT),
                "write_metrics_dir": False,
            }
            try:
                with contextlib.chdir(DATA_RAW_DIR):
                    res = generate_scenario_from_dict(cfg)
                out_dir = pathlib.Path(res["output_dir"]).resolve()
                _rewrite_gin_paths(out_dir / "config.gin", scen0_id, gin_w0)
                used_seed = cand_seed
                print(
                    f"[fresh-gen] {bld_name}: seed={used_seed} "
                    f"({bspec['construction']}) OK",
                    flush=True,
                )
                break
            except ValueError:
                out_cand = FRESH_ROOT / scen0_id
                if out_cand.exists():
                    shutil.rmtree(out_cand, ignore_errors=True)
        if used_seed is None:
            raise RuntimeError(f"Could not find valid >=20 m^2 seed for {bld_name}")

        # Remaining 3 weather strips on the exact same building seed
        for w_key in weathers[1:]:
            ws = WEATHER_SPECS[w_key]
            gen_w, gin_w = _weather_paths(w_key)
            scen_id = f"{bld_name}/{w_key}"
            cfg_w: dict[str, Any] = {
                "name": scen_id,
                "seed": used_seed,
                "construction": str(bspec["construction"]),
                "floor_plan": dict(bspec["floor_plan"]),
                "ahu": dict(bspec["ahu"]),
                "weather": {
                    "weather_csv": gen_w,
                    "start_timestamp": str(ws["start_timestamp"]),
                    "convection_coefficient": float(ws["convection_coefficient"]),
                },
                "simulation": {"num_days_in_episode": 30, "occupants_per_zone": 2},
                "output_base_dir": str(FRESH_ROOT),
                "write_metrics_dir": False,
            }
            with contextlib.chdir(DATA_RAW_DIR):
                res = generate_scenario_from_dict(cfg_w)
            out_dir = pathlib.Path(res["output_dir"]).resolve()
            _rewrite_gin_paths(out_dir / "config.gin", scen_id, gin_w)

        # Record rows + smoke-check `env.reset()` ONLY (zero policy steps!)
        for w_key in weathers:
            ws = WEATHER_SPECS[w_key]
            scen_id = f"{bld_name}/{w_key}"
            sdir = (FRESH_ROOT / scen_id).resolve()
            env, meta, spec = load_scenario_env(sdir)
            obs, _ = env.reset()
            n_ahus = int(spec["discrete_action"].shape[0] - 1)
            n_zones = int(len(meta["zone_temp_indices"]))

            file_hashes = {
                fname: _sha256_file(sdir / fname)
                for fname in ("config.gin", "floor_plan.npy", "zone_map.npy")
            }
            rows.append(
                {
                    "scenario_id": scen_id,
                    "tier": "fresh_holdout",
                    "is_tune_fast": False,
                    "building": bld_name,
                    "weather": w_key,
                    "station": str(ws["station"]),
                    "scenario_dir": sdir.relative_to(REPO_ROOT).as_posix(),
                    "is_locked": True,
                }
            )
            manifest_scenarios.append(
                {
                    "scenario_id": scen_id,
                    "building": bld_name,
                    "seed": used_seed,
                    "construction": str(bspec["construction"]),
                    "weather": w_key,
                    "station": str(ws["station"]),
                    "regime": str(ws["regime"]),
                    "start_timestamp": str(ws["start_timestamp"]),
                    "delta_k": float(ws["delta_k"]),
                    "n_ahus": n_ahus,
                    "n_zones": n_zones,
                    "obs_dim": int(len(obs)),
                    "file_sha256": file_hashes,
                }
            )
            print(
                f"  [OK reset-only] {scen_id:34s} seed={used_seed} "
                f"ahus={n_ahus} zones={n_zones:2d} obs={len(obs):3d}",
                flush=True,
            )

    assert len(rows) == 24, f"Expected 24 fresh scenarios, got {len(rows)}"
    df = pd.DataFrame(rows)
    OUT_FOLDS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FOLDS_CSV, index=False)

    canonical_payload = json.dumps(
        {
            "bank_id": "fresh_v5-24",
            "n_scenarios": len(manifest_scenarios),
            "weather_sha256": weather_hashes,
            "scenarios": manifest_scenarios,
        },
        sort_keys=True,
        indent=2,
    )
    bank_sha256 = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
    manifest = {
        "bank_id": "fresh_v5-24",
        "bank_sha256": bank_sha256,
        "folds_csv_sha256": _sha256_file(OUT_FOLDS_CSV),
        "n_scenarios": len(manifest_scenarios),
        "weather_sha256": weather_hashes,
        "scenarios": manifest_scenarios,
    }
    OUT_MANIFEST_JSON.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT_FOLDS_CSV} ({len(rows)} scenarios)", flush=True)
    print(f"Wrote {OUT_MANIFEST_JSON}", flush=True)
    print(f"FRESH_V5_24_BANK_SHA256={bank_sha256}", flush=True)
    return manifest


if __name__ == "__main__":
    build_fresh_v5_holdout()
