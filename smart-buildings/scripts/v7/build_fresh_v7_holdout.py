"""Generate and SHA-256 lock the pristine `fresh_v7-24` holdout bank.

Creates 24 brand-new unseen procedural scenarios (`6` unseen buildings across all
4 constructions, seeds `30101+..30601+`, paired with `4` unused 2023 30-day
weather windows / cold-hot shifts per building, 100% interval-disjoint from
`fresh_v5-24` and `fresh_v6-24`, explicitly including mild-week-to-cold-snap
transitions and warm-day-1-to-frost swings) under
`data/generated/fresh_v7_holdout/`.

Zero policy steps are executed during generation (only `env.reset()` load checks).
Outputs:
  - `reports/fresh_v7_holdout_folds.csv` (`tier="fresh_holdout"`, `is_locked=True`)
  - `reports/fresh_v7_holdout_sha256.json` (immutable cryptographic manifest)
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

from sb_ctrl.io import (  # noqa: E402
    DATA_RAW_DIR,
    REPORTS_DIR,
    ensure_simulator_paths,
    load_scenario_env,
)

FRESH_ROOT: pathlib.Path = (
    REPO_ROOT / "data" / "generated" / "fresh_v7_holdout"
).resolve()
WEATHER_OUT_DIR: pathlib.Path = FRESH_ROOT / "weather"
OUT_FOLDS_CSV: pathlib.Path = REPORTS_DIR / "fresh_v7_holdout_folds.csv"
OUT_MANIFEST_JSON: pathlib.Path = REPORTS_DIR / "fresh_v7_holdout_sha256.json"

BUILDING_SPECS: dict[str, dict[str, Any]] = {
    "building_fresh_v7_1": {
        "seed_start": 30101,
        "construction": "medium_concrete",
        "floor_plan": {
            "building_shape": "composite",
            "composite_style": "architectural",
            "composite_coverage": 0.70,
            "width": 310,
            "height": 200,
            "num_floors": 3,
            "min_room_size": 26,
            "max_room_size": 42,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 10},
        "weathers": [
            "fbx_apr06_m14k",
            "fbx_oct06_snap",
            "den_sep08_swing",
            "phx_jun01_hot",
        ],
    },
    "building_fresh_v7_2": {
        "seed_start": 30201,
        "construction": "curtain_wall",
        "floor_plan": {
            "building_shape": "h_shape",
            "shape_ratio": 0.35,
            "width": 310,
            "height": 195,
            "num_floors": 3,
            "min_room_size": 26,
            "max_room_size": 41,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 10},
        "weathers": [
            "fbx_oct19_m10k",
            "minn_mar13_m12k",
            "atl_oct10_swing",
            "sgp_apr12_humid",
        ],
    },
    "building_fresh_v7_3": {
        "seed_start": 30301,
        "construction": "heavy_masonry",
        "floor_plan": {
            "building_shape": "t_shape",
            "shape_ratio": 0.37,
            "width": 305,
            "height": 205,
            "num_floors": 2,
            "min_room_size": 27,
            "max_room_size": 42,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 9},
        "weathers": [
            "fbx_apr06_m14k",
            "fbx_oct06_snap",
            "atl_jan01_mix",
            "phx_jun01_p5k",
        ],
    },
    "building_fresh_v7_4": {
        "seed_start": 30401,
        "construction": "light_steel_frame",
        "floor_plan": {
            "building_shape": "l_shape",
            "shape_ratio": 0.39,
            "width": 305,
            "height": 200,
            "num_floors": 3,
            "min_room_size": 26,
            "max_room_size": 40,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 10},
        "weathers": [
            "fbx_oct19_m10k",
            "den_mar08_m8k",
            "den_sep08_swing",
            "sgp_jan01_humid",
        ],
    },
    "building_fresh_v7_5": {
        "seed_start": 30501,
        "construction": "medium_concrete",
        "floor_plan": {
            "building_shape": "rectangle",
            "width": 300,
            "height": 195,
            "num_floors": 4,
            "min_room_size": 27,
            "max_room_size": 43,
        },
        "ahu": {"num_ahus": 5, "max_zones_per_ahu": 10},
        "weathers": [
            "minn_mar13_m12k",
            "fbx_oct06_snap",
            "atl_jan01_mix",
            "phx_jun01_hot",
        ],
    },
    "building_fresh_v7_6": {
        "seed_start": 30601,
        "construction": "heavy_masonry",
        "floor_plan": {
            "building_shape": "composite",
            "composite_style": "architectural",
            "composite_coverage": 0.69,
            "width": 315,
            "height": 200,
            "num_floors": 3,
            "min_room_size": 27,
            "max_room_size": 41,
        },
        "ahu": {"num_ahus": 4, "max_zones_per_ahu": 10},
        "weathers": [
            "fbx_oct19_m10k",
            "den_mar08_m8k",
            "atl_oct10_swing",
            "phx_jun01_p5k",
        ],
    },
}

WEATHER_SPECS: dict[str, dict[str, Any]] = {
    "fbx_apr06_m14k": {
        "src_csv": "fairbanks.csv",
        "delta_k": -14.0,
        "shifted_name": "fairbanks_v7_m14k.csv",
        "start_timestamp": "2023-04-06 06:00",
        "convection_coefficient": 11.0,
        "station": "fairbanks_m14k",
        "regime": "cold_arctic",
    },
    "fbx_oct19_m10k": {
        "src_csv": "fairbanks.csv",
        "delta_k": -10.0,
        "shifted_name": "fairbanks_v7_m10k.csv",
        "start_timestamp": "2023-10-19 06:00",
        "convection_coefficient": 10.5,
        "station": "fairbanks_m10k",
        "regime": "cold_arctic",
    },
    "fbx_oct06_snap": {
        "src_csv": "fairbanks.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-10-06 06:00",
        "convection_coefficient": 10.0,
        "station": "fairbanks",
        "regime": "cold_snap_transition",
    },
    "minn_mar13_m12k": {
        "src_csv": "minneapolis.csv",
        "delta_k": -12.0,
        "shifted_name": "minneapolis_v7_m12k.csv",
        "start_timestamp": "2023-03-13 06:00",
        "convection_coefficient": 17.5,
        "station": "minneapolis_m12k",
        "regime": "cold_shifted",
    },
    "den_mar08_m8k": {
        "src_csv": "denver.csv",
        "delta_k": -8.0,
        "shifted_name": "denver_v7_m8k.csv",
        "start_timestamp": "2023-03-08 06:00",
        "convection_coefficient": 14.5,
        "station": "denver_m8k",
        "regime": "cold_shifted",
    },
    "den_sep08_swing": {
        "src_csv": "denver.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-09-08 06:00",
        "convection_coefficient": 13.0,
        "station": "denver",
        "regime": "swing_mild",
    },
    "atl_jan01_mix": {
        "src_csv": "atlanta.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-01-01 06:00",
        "convection_coefficient": 11.0,
        "station": "atlanta",
        "regime": "swing_mild",
    },
    "atl_oct10_swing": {
        "src_csv": "atlanta.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-10-10 06:00",
        "convection_coefficient": 10.5,
        "station": "atlanta",
        "regime": "swing_mild",
    },
    "phx_jun01_hot": {
        "src_csv": "phoenix.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-06-01 06:00",
        "convection_coefficient": 10.5,
        "station": "phoenix",
        "regime": "hot_desert",
    },
    "phx_jun01_p5k": {
        "src_csv": "phoenix.csv",
        "delta_k": 5.0,
        "shifted_name": "phoenix_v7_p5k.csv",
        "start_timestamp": "2023-06-01 06:00",
        "convection_coefficient": 11.0,
        "station": "phoenix_p5k",
        "regime": "hot_shifted",
    },
    "sgp_apr12_humid": {
        "src_csv": "singapore.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-04-12 06:00",
        "convection_coefficient": 8.5,
        "station": "singapore",
        "regime": "hot_humid",
    },
    "sgp_jan01_humid": {
        "src_csv": "singapore.csv",
        "delta_k": 0.0,
        "start_timestamp": "2023-01-01 06:00",
        "convection_coefficient": 8.5,
        "station": "singapore",
        "regime": "hot_humid",
    },
}


def _sha256_file(path: pathlib.Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _assert_disjoint_from_prior_fresh() -> None:
    """Assert every `fresh_v7-24` weather interval has 0 overlap with v5/v6."""
    prior: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, str]]] = {}
    for bank in ("fresh_v5_holdout", "fresh_v6_holdout"):
        bdir = REPO_ROOT / "data" / "generated" / bank
        if not bdir.exists():
            continue
        for gin in sorted(bdir.rglob("config.gin")):
            txt = gin.read_text(encoding="utf-8", errors="ignore")
            m_ts = re.search(r"start_timestamp\s*=\s*['\"]([^'\"]+)['\"]", txt)
            m_w = re.search(r"weather_csv_path\s*=\s*['\"]([^'\"]+)['\"]", txt)
            if not m_ts or not m_w:
                continue
            wf = pathlib.Path(m_w.group(1)).name.lower()
            st = next(
                (
                    s
                    for s in (
                        "atlanta",
                        "denver",
                        "fairbanks",
                        "minneapolis",
                        "phoenix",
                        "singapore",
                    )
                    if s in wf
                ),
                None,
            )
            if st is None:
                continue
            t0 = pd.Timestamp(m_ts.group(1))
            t1 = t0 + pd.Timedelta(days=30)
            prior.setdefault(st, []).append((t0, t1, f"{bank}/{gin.parent.name}"))

    for w_key, ws in WEATHER_SPECS.items():
        st = str(ws["src_csv"]).replace(".csv", "").lower()
        t0 = pd.Timestamp(str(ws["start_timestamp"]))
        t1 = t0 + pd.Timedelta(days=30)
        for p0, p1, label in prior.get(st, []):
            assert not (t0 < p1 and p0 < t1), (
                f"Weather overlap for {w_key} ({t0}..{t1}) vs {label} ({p0}..{p1})"
            )


def _write_shifted_weather(
    src_csv: pathlib.Path, dst_csv: pathlib.Path, delta_k: float
) -> pathlib.Path:
    """Create a temperature-shifted weather CSV preserving schema."""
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
    """Rewrite relative floor plan, zone map, and weather paths in `config.gin`."""
    gin_txt = gin_path.read_text(encoding="utf-8")
    rel_dir = f"../generated/fresh_v7_holdout/{scen_id}"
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
    """Return `(generator_weather_csv, gin_weather_rel_from_raw)` for `w_key`."""
    ws = WEATHER_SPECS[w_key]
    if abs(float(ws["delta_k"])) > 0.0:
        shifted_name = str(ws["shifted_name"])
        abs_csv = str((WEATHER_OUT_DIR / shifted_name).resolve())
        gin_rel = f"../generated/fresh_v7_holdout/weather/{shifted_name}"
        return abs_csv, gin_rel
    src_csv = str(ws["src_csv"])
    return f"csv/{src_csv}", f"smart_buildings/weather/csv/{src_csv}"


def build_fresh_v7_holdout() -> dict[str, Any]:
    """Generate all 24 pristine `fresh_v7-24` scenarios and lock SHA-256 manifest."""
    _assert_disjoint_from_prior_fresh()
    ensure_simulator_paths()
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_dict,
    )

    FRESH_ROOT.mkdir(parents=True, exist_ok=True)
    raw_weather_dir = DATA_RAW_DIR / "smart_buildings" / "weather" / "csv"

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
    seen_fp_hashes: dict[str, str] = {}

    for bld_name, bspec in BUILDING_SPECS.items():
        weathers = list(bspec["weathers"])
        w0 = weathers[0]
        ws0 = WEATHER_SPECS[w0]
        gen_w0, gin_w0 = _weather_paths(w0)
        scen0_id = f"{bld_name}/{w0}"

        used_seed: int | None = None
        for offset in range(60):
            cand_seed = int(bspec["seed_start"]) + offset
            cfg0: dict[str, Any] = {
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
                    res = generate_scenario_from_dict(cfg0)
                out_dir = pathlib.Path(res["output_dir"]).resolve()
                _rewrite_gin_paths(out_dir / "config.gin", scen0_id, gin_w0)
                used_seed = cand_seed
                print(
                    f"[fresh-v7] {bld_name}: seed={used_seed} "
                    f"({bspec['construction']}) OK",
                    flush=True,
                )
                break
            except ValueError:
                out_cand = FRESH_ROOT / scen0_id
                if out_cand.exists():
                    shutil.rmtree(out_cand, ignore_errors=True)
        if used_seed is None:
            raise RuntimeError(f"Could not find valid seed for {bld_name}")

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

        bld_fp_hash: str | None = None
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
            if bld_fp_hash is None:
                bld_fp_hash = file_hashes["floor_plan.npy"]
                assert bld_fp_hash not in seen_fp_hashes, (
                    f"Duplicate floor plan hash for {bld_name} and "
                    f"{seen_fp_hashes[bld_fp_hash]}"
                )
                seen_fp_hashes[bld_fp_hash] = bld_name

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
                f"  [OK reset-only] {scen_id:42s} seed={used_seed} "
                f"ahus={n_ahus} zones={n_zones:2d} obs={len(obs):3d}",
                flush=True,
            )

    assert len(rows) == 24, f"Expected 24 fresh_v7 scenarios, got {len(rows)}"
    df = pd.DataFrame(rows)
    OUT_FOLDS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FOLDS_CSV, index=False)

    canonical_payload = json.dumps(
        {
            "bank_id": "fresh_v7-24",
            "n_scenarios": len(manifest_scenarios),
            "weather_sha256": weather_hashes,
            "scenarios": manifest_scenarios,
        },
        sort_keys=True,
        indent=2,
    )
    bank_sha256 = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
    manifest = {
        "bank_id": "fresh_v7-24",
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
    print(f"FRESH_V7_24_BANK_SHA256={bank_sha256}", flush=True)
    return manifest


if __name__ == "__main__":
    build_fresh_v7_holdout()
