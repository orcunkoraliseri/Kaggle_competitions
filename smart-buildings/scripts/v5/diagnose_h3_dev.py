"""H3 DEV-only diagnostic for V4 mild/hot `wK` jumps (`denver_3`, `phoenix_1`, etc.).

Classifies every top excursion step on safe DEV scenarios by:
  - side (`COLD` vs `HOT`),
  - time-of-day window (`morning_0600_0730`, `midday_0730_1815`, `eod_1815_1900`),
  - whether the zone's serving AHU was commanded `OFF` on the step producing the peak.
"""

from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import pathlib
import sys
import time
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
for _p in (SRC_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.io import ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl_v4 import SwitchedMPCV8Policy
from scripts.v4_stage4a.scenarios import assert_scenarios_safe, load_stage4a_scenarios

TARGET_SCENARIOS: tuple[str, ...] = (
    "building_train_5/denver_3",
    "building_train_5/phoenix_1",
    "building_train_8/atlanta_1",
    "building_train_8/phoenix_4",
)


def _classify_hour(local_hour: float) -> str:
    """Bucket local hour into morning, midday, or EoD coast-down window.

    Args:
        local_hour: Fractional local hour in `[0, 24)`.

    Returns:
        Window label string.
    """
    if local_hour < 7.5:
        return "morning_0600_0730"
    if local_hour >= 18.25:
        return "eod_1815_1900"
    return "midday_0730_1815"


def _trace_one(scen: dict[str, Any]) -> dict[str, Any]:
    """Run `V4_Clean_Full` on one safe DEV scenario and classify top excursions.

    Args:
        scen: Safe DEV scenario dictionary.

    Returns:
        Summary dict with top-8 peak excursion events and counts by bucket.
    """
    assert_scenarios_safe([scen])
    ensure_simulator_paths()
    t0 = time.perf_counter()

    sdir = (REPO_ROOT / str(scen["scenario_dir"])).resolve()
    env, meta, spec = load_scenario_env(sdir)
    last_ri: list[Any] = [None]
    orig_get_ri = env.get_reward_info_and_response

    def _hook() -> tuple[Any, Any]:
        ri_v, rr_v = orig_get_ri()
        last_ri[0] = ri_v
        return ri_v, rr_v

    env.get_reward_info_and_response = _hook
    obs, _ = env.reset()

    pol = SwitchedMPCV8Policy(
        dict(meta),
        spec,
        fix_tsa_echo=True,
        enable_flow_tret=True,
        enable_edge_hygiene=True,
        enable_precond_arrival_hold=True,
    )
    pol.reset()

    zone_to_ahu: dict[str, int] = {}
    for zspec in pol.p.zones:
        zone_to_ahu[str(zspec.room_id)] = int(zspec.ahu_idx)
        zone_to_ahu[str(zspec.vav_id)] = int(zspec.ahu_idx)

    events: list[dict[str, Any]] = []
    bucket_counts_gt1k: dict[str, int] = {}
    off_prev_gt1k = 0
    total_gt1k = 0

    for step in range(8640):
        act = pol.select_action(obs)
        validate_policy_action(act, spec)
        disc = act["discrete_action"]
        obs, _rew, term, trunc, _info = env.step(act)
        ri = last_ri[0]
        if ri is None:
            continue

        worst_exc = 0.0
        worst_z = ""
        worst_side = ""
        worst_tz = 0.0
        for z_id, zr in ri.zone_reward_infos.items():
            if float(zr.average_occupancy) <= 0.0:
                continue
            tz = float(zr.zone_air_temperature)
            lo = float(zr.heating_setpoint_temperature)
            hi = float(zr.cooling_setpoint_temperature)
            if lo - tz > worst_exc:
                worst_exc = lo - tz
                worst_z = str(z_id)
                worst_side = "COLD"
                worst_tz = tz
            if tz - hi > worst_exc:
                worst_exc = tz - hi
                worst_z = str(z_id)
                worst_side = "HOT"
                worst_tz = tz

        if worst_exc > 1.0:
            total_gt1k += 1
            ahu_k = zone_to_ahu.get(worst_z, -1)
            ahu_on = int(disc[ahu_k]) if 0 <= ahu_k < len(disc) else -1
            if ahu_on == 0:
                off_prev_gt1k += 1
            from smart_buildings.smart_control.utils import conversion_utils

            tz_name = str(meta.get("time_zone", "UTC"))
            ts_utc = conversion_utils.proto_to_pandas_timestamp(ri.start_timestamp)
            if ts_utc.tzinfo is None:
                ts_utc = ts_utc.tz_localize("UTC")
            ts_loc = ts_utc.tz_convert(tz_name)
            local_h = float(ts_loc.hour) + float(ts_loc.minute) / 60.0
            bucket = f"{_classify_hour(local_h)}|{worst_side}|ahu={ahu_on}"
            bucket_counts_gt1k[bucket] = bucket_counts_gt1k.get(bucket, 0) + 1
            events.append(
                {
                    "step": step,
                    "local_ts": ts_loc.strftime("%Y-%m-%d %H:%M"),
                    "zone": worst_z,
                    "ahu": ahu_k,
                    "ahu_on": ahu_on,
                    "side": worst_side,
                    "exc_k": round(worst_exc, 3),
                    "t_z": round(worst_tz, 2),
                    "window": _classify_hour(local_h),
                }
            )
        if term or trunc:
            break

    events.sort(key=lambda e: -float(e["exc_k"]))
    return {
        "scenario_id": scen["scenario_id"],
        "wall_s": round(time.perf_counter() - t0, 1),
        "total_gt1k": total_gt1k,
        "off_prev_gt1k": off_prev_gt1k,
        "buckets_gt1k": dict(sorted(bucket_counts_gt1k.items())),
        "top8": events[:8],
    }


def main() -> None:
    """Run H3 diagnostic across the 4 mild/hot DEV scenarios."""
    dev29 = {sc["scenario_id"]: sc for sc in load_stage4a_scenarios("dev_29")}
    targets = [dev29[sid] for sid in TARGET_SCENARIOS]
    assert_scenarios_safe(targets)

    out: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_trace_one, sc): sc["scenario_id"] for sc in targets}
        for fut in as_completed(futs):
            res = fut.result()
            sid = res["scenario_id"]
            out[sid] = res
            print(
                f"=== {sid} ({res['wall_s']}s) gt1k={res['total_gt1k']} "
                f"ahu_off={res['off_prev_gt1k']} ===",
                flush=True,
            )
            print("  buckets:", res["buckets_gt1k"], flush=True)
            for ev in res["top8"][:4]:
                print("  peak:", ev, flush=True)

    out_path = REPO_ROOT / "reports" / "v5_diag" / "h3_mild_hot_wk.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
