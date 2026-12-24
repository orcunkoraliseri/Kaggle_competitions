"""Generate and SHA-256 lock the untouched `fresh_v10-24` holdout bank.

Six new buildings from the organisers' own generator (`run_floor_generator.py`,
unchanged `DEFAULT_RANGES`, composite footprint, stratified materials), each with
four ordinary 30-day weather windows from the organisers' recorded files.

Selection is mechanical, so nobody picks a building by its looks:
  - Seeds are tried in order from `FIRST_SEED`. A seed is skipped only when the
    organisers' own floor-area check rejects it.
  - The first three valid seeds that draw 1 person per room and the first three
    that draw 2 are kept.
  - The k-th one-person and k-th two-person building share the same four windows,
    so weather cannot explain a difference between the two halves.
  - Windows start on a Sunday at 06:00 like every shipped scenario, use the
    station's shipped convection coefficient, and have zero overlap with any
    development window of the same station, apart from the one named window in
    `DEV_OVERLAP_EXCEPTIONS`. No temperature shifts.

No controller step is executed here. Scenarios are only loaded and reset.

Outputs:
  - `reports/fresh_v10_holdout_folds.csv` (`tier="fresh_holdout"`, `is_locked=True`)
  - `reports/fresh_v10_holdout_sha256.json`
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import pathlib
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pandas as pd

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.io import (  # noqa: E402
    DATA_RAW_DIR,
    ensure_simulator_paths,
    load_scenario_env,
)

BANK_ID = "fresh_v10-24"
REL_ROOT = "data/generated/fresh_v10_holdout"
FRESH_ROOT = REPO_ROOT / REL_ROOT
OUT_FOLDS_CSV = REPO_ROOT / "reports/fresh_v10_holdout_folds.csv"
OUT_MANIFEST_JSON = REPO_ROOT / "reports/fresh_v10_holdout_sha256.json"
FIRST_SEED = 101001
PER_HALF = 3
SCENARIO_FILES = ("config.gin", "config.yaml", "floor_plan.npy", "zone_map.npy")
# `fresh_v8-24` was opened by V9 Stage 9B, so it is V10 development data.
DEV_FOLDS = (
    "folds.csv",
    "train_proc_folds.csv",
    "v2_stress_folds.csv",
    "fresh_v8_holdout_folds.csv",
)
# Disclosed in `reports/v10_preregistration.md`: no window that is fully unused has
# a day averaging below -25 C, and Fix A needs one. The buildings are still new.
DEV_OVERLAP_EXCEPTIONS = frozenset({("fairbanks", "2023-01-22")})

# Station -> shipped convection coefficient (identical in all 8 presets of each).
CONVECTION = {
    "atlanta": 19.1,
    "denver": 26.7,
    "fairbanks": 8.8,
    "minneapolis": 21.5,
    "phoenix": 19.5,
    "singapore": 17.6,
}

# Every station appears twice, in opposite halves of the year where possible.
WINDOW_GROUPS: tuple[tuple[tuple[str, str], ...], ...] = (
    (
        ("fairbanks", "2023-01-22"),
        ("phoenix", "2023-07-09"),
        ("atlanta", "2023-09-24"),
        ("singapore", "2023-05-07"),
    ),
    (
        ("minneapolis", "2023-02-12"),
        ("denver", "2023-06-11"),
        ("atlanta", "2023-03-12"),
        ("phoenix", "2023-11-26"),
    ),
    (
        ("denver", "2023-01-01"),
        ("fairbanks", "2023-04-23"),
        ("minneapolis", "2023-07-30"),
        ("singapore", "2023-11-19"),
    ),
)


def _sha(path: pathlib.Path) -> str:
    """SHA-256 of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _window_of(gin: pathlib.Path) -> tuple[str, pd.Timestamp]:
    """Return `(station, start)` of a scenario from its `config.gin`."""
    text = gin.read_text(encoding="utf-8")
    start = re.search(r"^start_timestamp = '([^']+)'", text, re.MULTILINE)
    weather = re.search(r"^weather_csv_path = '([^']+)'", text, re.MULTILINE)
    if start is None or weather is None:
        raise ValueError(f"cannot read the weather window of {gin}")
    station = re.match(r"[a-z]+", pathlib.Path(weather.group(1)).name)
    assert station is not None
    return station.group(0), pd.Timestamp(start.group(1))


def check_windows() -> dict[str, Any]:
    """Assert no overlap with development and no reuse of any earlier start.

    Returns:
        Audit summary, including overlaps with earlier holdout banks, which are
        allowed because the buildings differ, but must be disclosed.
    """
    dev: set[pathlib.Path] = set()
    for name in DEV_FOLDS:
        with (REPO_ROOT / "reports" / name).open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["tier"] not in ("conf", "audit"):
                    dev.add((REPO_ROOT / row["scenario_dir"]).resolve())
    used: list[tuple[str, pd.Timestamp, bool]] = []
    roots = [DATA_RAW_DIR / "smart_buildings", REPO_ROOT / "data/generated"]
    for root in roots:
        for gin in root.rglob("config.gin"):
            if FRESH_ROOT in gin.parents or "v8_balanced30" in gin.parts:
                continue
            station, start = _window_of(gin)
            used.append((station, start, gin.parent.resolve() in dev))
    if sum(is_dev for *_, is_dev in used) != len(dev):
        raise RuntimeError("some development scenarios are missing on disk")

    span = pd.Timedelta(days=30)
    old_holdout_overlap = 0
    dev_overlaps: set[str] = set()
    for station, day in (w for group in WINDOW_GROUPS for w in group):
        start = pd.Timestamp(f"{day} 06:00")
        assert start.day_name() == "Sunday", f"{day} is not a Sunday"
        assert start + span <= pd.Timestamp("2023-12-31 23:00"), day
        same = [u for u in used if u[0] == station]
        for _, other, is_dev in same:
            assert other != start, f"{station} {day} was already used"
            if is_dev and abs(other - start) < span:
                assert (station, day) in DEV_OVERLAP_EXCEPTIONS, (
                    f"{station} {day} overlaps DEV"
                )
                dev_overlaps.add(f"{station} {day}")
        old_holdout_overlap += any(abs(o - start) < span for _, o, d in same if not d)
    return {
        "dev_scenarios_checked": len(dev),
        "all_scenarios_checked": len(used),
        "windows": sum(map(len, WINDOW_GROUPS)),
        "windows_overlapping_dev": sorted(dev_overlaps),
        "windows_partly_overlapping_older_holdout_banks": old_holdout_overlap,
    }


def pick_buildings() -> tuple[list[dict[str, Any]], list[int]]:
    """Draw the six buildings by the fixed rule in the module docstring.

    Returns:
        `(configs, rejected_seeds)`; one-person buildings come first.
    """
    from smart_buildings.run_floor_generator import build_config
    from smart_buildings.smart_control.utils.materials import draw_materials
    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas,
        scenario_config_from_dict,
    )

    halves: dict[int, list[int]] = {1: [], 2: []}
    rejected: list[int] = []
    seed = FIRST_SEED
    while min(map(len, halves.values())) < PER_HALF:
        config = build_config(seed, f"probe_{seed}", "composite")
        people = int(config["simulation"]["occupants_per_zone"])
        if len(halves[people]) < PER_HALF:
            try:
                check_zone_floor_areas(scenario_config_from_dict(config))
                halves[people].append(seed)
            except ValueError:
                rejected.append(seed)
        seed += 1

    seeds = halves[1] + halves[2]
    # Same stratified draw as the organisers' `main()`.
    digest = hashlib.sha256(repr(seeds).encode()).digest()
    materials = draw_materials(
        random.Random(int.from_bytes(digest[:8], "big")), len(seeds)
    )
    configs = [
        build_config(s, f"building_fresh_v10_{i + 1}", "composite", m)
        for i, (s, m) in enumerate(zip(seeds, materials))
    ]
    return configs, rejected


def _rewrite_paths(gin: pathlib.Path, scen_id: str, station: str) -> None:
    """Point `config.gin` at repo-relative files, resolved from `data/raw`."""
    text = gin.read_text(encoding="utf-8")
    base = f"../generated/fresh_v10_holdout/{scen_id}"
    for pattern, new in (
        (
            r'floor_plan_filepath\s*=\s*"[^"]+"',
            f'floor_plan_filepath = "{base}/floor_plan.npy"',
        ),
        (
            r'zone_map_filepath\s*=\s*"[^"]+"',
            f'zone_map_filepath = "{base}/zone_map.npy"',
        ),
        (
            r"weather_csv_path\s*=\s*'[^']+'",
            f"weather_csv_path = 'smart_buildings/weather/csv/{station}.csv'",
        ),
    ):
        text, n = re.subn(pattern, new, text)
        if n != 1:
            raise ValueError(f"expected 1 match for {pattern!r} in {gin}, got {n}")
    gin.write_text(text, encoding="utf-8")


def _build_one(job: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
    """Generate, re-path, load and reset one scenario (no controller step).

    Args:
        job: `(building config, station, first day)`.

    Returns:
        The scenario's manifest record.
    """
    config, station, day = job
    ensure_simulator_paths()
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_dict,
    )

    building = str(config["name"])
    people = int(config["simulation"]["occupants_per_zone"])
    start = f"{day} 06:00"
    scen_id = f"{building}/{station}_{day[5:7]}{day[8:10]}"
    full = json.loads(json.dumps(config))
    full["name"] = scen_id
    full["weather"] = {
        "weather_csv": f"csv/{station}.csv",
        "start_timestamp": start,
        "convection_coefficient": CONVECTION[station],
    }
    full["output_base_dir"] = str(FRESH_ROOT)
    full["write_metrics_dir"] = False
    with contextlib.chdir(DATA_RAW_DIR):
        sdir = pathlib.Path(generate_scenario_from_dict(full)["output_dir"]).resolve()
    assert sdir == (FRESH_ROOT / scen_id).resolve(), sdir
    _rewrite_paths(sdir / "config.gin", scen_id, station)

    gin = (sdir / "config.gin").read_text(encoding="utf-8")
    assert re.search(rf"^work_occupancy = {people}$", gin, re.MULTILINE), sdir
    assert _window_of(sdir / "config.gin") == (station, pd.Timestamp(start))
    env, meta, spec = load_scenario_env(sdir)
    obs, _ = env.reset()
    return {
        "scenario_id": scen_id,
        "building": building,
        "seed": int(config["seed"]),
        "people_per_room": people,
        "station": station,
        "start_timestamp": start,
        "n_ahus": int(spec["discrete_action"].shape[0] - 1),
        "n_zones": int(len(meta["zone_temp_indices"])),
        "obs_dim": int(len(obs)),
        "file_sha256": {n: _sha(sdir / n) for n in SCENARIO_FILES},
    }


def build(workers: int) -> dict[str, Any]:
    """Generate the 24 scenarios, load-check them and write the locked manifest."""
    if OUT_MANIFEST_JSON.exists():
        raise SystemExit(f"{OUT_MANIFEST_JSON.name} exists: the bank is locked")
    ensure_simulator_paths()
    window_audit = check_windows()
    with contextlib.chdir(DATA_RAW_DIR):
        configs, rejected = pick_buildings()
    jobs = [
        (config, station, day)
        for i, config in enumerate(configs)
        for station, day in WINDOW_GROUPS[i % PER_HALF]
    ]
    with ProcessPoolExecutor(workers) as pool:
        scenarios = list(pool.map(_build_one, jobs))
    for s in scenarios:
        print(
            f"  [reset only] {s['scenario_id']:38s} seed={s['seed']} "
            f"people={s['people_per_room']} ahus={s['n_ahus']} rooms={s['n_zones']}"
        )
    rows = [
        {
            "scenario_id": s["scenario_id"],
            "tier": "fresh_holdout",
            "is_tune_fast": False,
            "building": s["building"],
            "weather": s["scenario_id"].split("/")[1],
            "station": s["station"],
            "scenario_dir": f"{REL_ROOT}/{s['scenario_id']}",
            "is_locked": True,
        }
        for s in scenarios
    ]
    assert [s["people_per_room"] for s in scenarios] == [1] * 12 + [2] * 12

    assert len(rows) == 24
    plans = {s["building"]: s["file_sha256"]["floor_plan.npy"] for s in scenarios}
    assert len(set(plans.values())) == 6, "two buildings share a floor plan"
    pd.DataFrame(rows).to_csv(OUT_FOLDS_CSV, index=False)

    locked = {
        "bank_id": BANK_ID,
        "n_scenarios": len(scenarios),
        "first_seed": FIRST_SEED,
        "seeds_rejected_by_organisers_check": rejected,
        "building_configs": configs,
        "window_audit": window_audit,
        "scenarios": scenarios,
    }
    bank_sha = hashlib.sha256(
        json.dumps(locked, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest = {
        **locked,
        "bank_sha256": bank_sha,
        "folds_csv_sha256": _sha(OUT_FOLDS_CSV),
    }
    OUT_MANIFEST_JSON.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(f"window audit: {window_audit}\nrejected seeds: {rejected}")
    print(f"bank_sha256={bank_sha}")
    return manifest


if __name__ == "__main__":
    build(workers=6)
