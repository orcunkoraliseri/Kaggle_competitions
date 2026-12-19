"""Single-factor DEV cold-tail ablation and excursion tracer for `sb_ctrl_v4`.

Runs strictly on safe DEV scenarios (`assert_scenarios_safe` rejects all `conf-15`
and `audit-18` holdouts). Isolates which V4 flag (`fix_tsa_echo`,
`enable_flow_tret`, `enable_precond_arrival_hold`, `enable_edge_hygiene`) drives
extreme-cold `>5K` regressions such as `proc_shift/b2_fairbanks_m15k`.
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

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sb_ctrl.experiment import atomic_write_json
from sb_ctrl.io import ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl_v3 import SwitchedMPCV7Policy
from sb_ctrl_v4 import SwitchedMPCV8Policy
from scripts.v4_stage4a.scenarios import (
    V3_ANCHOR_CONFIG,
    assert_scenarios_safe,
    load_stage4a_scenarios,
)

FACTORIAL_CONFIGS: dict[str, dict[str, Any]] = {
    "V3_Anchor": {
        "policy": "v7",
        "kwargs": dict(V3_ANCHOR_CONFIG["policy_kwargs"]),
    },
    "V4_OnlyTsa": {
        "policy": "v8",
        "kwargs": {
            "fix_tsa_echo": True,
            "enable_flow_tret": False,
            "enable_edge_hygiene": False,
            "enable_precond_arrival_hold": False,
        },
    },
    "V4_OnlyFlowTret": {
        "policy": "v8",
        "kwargs": {
            "fix_tsa_echo": False,
            "enable_flow_tret": True,
            "enable_edge_hygiene": False,
            "enable_precond_arrival_hold": False,
        },
    },
    "V4_OnlyArrHold": {
        "policy": "v8",
        "kwargs": {
            "fix_tsa_echo": False,
            "enable_flow_tret": False,
            "enable_edge_hygiene": False,
            "enable_precond_arrival_hold": True,
        },
    },
    "V4_OnlyEdge": {
        "policy": "v8",
        "kwargs": {
            "fix_tsa_echo": False,
            "enable_flow_tret": False,
            "enable_edge_hygiene": True,
            "enable_precond_arrival_hold": False,
        },
    },
    "V4_PurePhysics": {
        "policy": "v8",
        "kwargs": {
            "fix_tsa_echo": True,
            "enable_flow_tret": True,
            "enable_edge_hygiene": False,
            "enable_precond_arrival_hold": True,
        },
    },
    "V4_Clean_Full": {
        "policy": "v8",
        "kwargs": {
            "fix_tsa_echo": True,
            "enable_flow_tret": True,
            "enable_edge_hygiene": True,
            "enable_precond_arrival_hold": True,
        },
    },
    "V4_NoTsa": {
        "policy": "v8",
        "kwargs": {
            "fix_tsa_echo": False,
            "enable_flow_tret": True,
            "enable_edge_hygiene": True,
            "enable_precond_arrival_hold": True,
        },
    },
}


def _find_dev_scenario(scenario_id: str) -> dict[str, Any]:
    """Look up a single scenario strictly inside `dev_29`."""
    dev29 = load_stage4a_scenarios("dev_29")
    for sc in dev29:
        if sc["scenario_id"] == scenario_id:
            assert_scenarios_safe([sc])
            return dict(sc)
    raise ValueError(f"Scenario not found in dev_29: {scenario_id}")


def _extract_zone_excursion(rr: Any) -> tuple[bool, float, str, float, float]:
    """Compute step occupied max excursion (K), worst zone id, and zone/low temp."""
    if rr is None:
        return False, 0.0, "", 0.0, 0.0
    occ = False
    worst_exc = 0.0
    worst_z = ""
    worst_t = 0.0
    worst_lo = 0.0
    for z_id, zr in rr.zone_reward_infos.items():
        if float(zr.average_occupancy) > 0.0:
            occ = True
            t_z = float(zr.zone_air_temperature)
            lo = float(zr.heating_setpoint_temperature)
            hi = float(zr.cooling_setpoint_temperature)
            exc = max(0.0, lo - t_z, t_z - hi)
            if exc > worst_exc:
                worst_exc = exc
                worst_z = str(z_id)
                worst_t = t_z
                worst_lo = lo
    return occ, worst_exc, worst_z, worst_t, worst_lo


def _run_one_config(
    scen: dict[str, Any],
    cfg_id: str,
    max_steps: int,
    save_gt5k_events: bool = True,
) -> dict[str, Any]:
    """Run one config on one safe DEV scenario and capture `>5K` events."""
    assert_scenarios_safe([scen])
    ensure_simulator_paths()
    cfg = FACTORIAL_CONFIGS[cfg_id]
    t0 = time.perf_counter()

    scen_path = (REPO_ROOT / str(scen["scenario_dir"])).resolve()
    env, meta, spec = load_scenario_env(scen_path)

    last_bundle: list[Any] = [None, None]
    orig_get_ri = env.get_reward_info_and_response

    def _hooked_get_ri() -> tuple[Any, Any]:
        ri_v, rr_v = orig_get_ri()
        last_bundle[0] = ri_v
        last_bundle[1] = rr_v
        return ri_v, rr_v

    env.get_reward_info_and_response = _hooked_get_ri
    obs, _ = env.reset()

    if cfg["policy"] == "v7":
        pol: Any = SwitchedMPCV7Policy(dict(meta), spec, **cfg["kwargs"])
    else:
        pol = SwitchedMPCV8Policy(dict(meta), spec, **cfg["kwargs"])
    pol.reset()

    sum_rew = 0.0
    n_occ = 0
    n_oob = 0
    n_gt5k = 0
    worst_k = 0.0
    worst_event: dict[str, Any] = {}
    gt5k_events: list[dict[str, Any]] = []
    gt5k_by_zone: dict[str, int] = {}
    gt5k_by_day: dict[str, int] = {}

    for step in range(max_steps):
        act = pol.select_action(obs)
        validate_policy_action(act, spec)
        obs, rew, term, trunc, _info = env.step(act)
        sum_rew += float(rew)

        ri, _rr = last_bundle[0], last_bundle[1]
        occ, exc, wz, wt, wlo = _extract_zone_excursion(ri)
        if occ:
            n_occ += 1
            if exc > 0.05:
                n_oob += 1
            if exc > 5.0:
                n_gt5k += 1
                gt5k_by_zone[wz] = gt5k_by_zone.get(wz, 0) + 1
                ts_str = str(getattr(ri, "start_timestamp", ""))
                day_key = ts_str[:10] if len(ts_str) >= 10 else str(step // 288)
                gt5k_by_day[day_key] = gt5k_by_day.get(day_key, 0) + 1
                if save_gt5k_events and len(gt5k_events) < 250:
                    gt5k_events.append(
                        {
                            "step": step,
                            "ts": ts_str,
                            "zone": wz,
                            "exc_k": round(exc, 3),
                            "t_z": round(wt, 3),
                            "t_lo": round(wlo, 3),
                        }
                    )
            if exc > worst_k:
                worst_k = exc
                worst_event = {
                    "step": step,
                    "ts": str(getattr(ri, "start_timestamp", "")),
                    "zone": wz,
                    "exc_k": round(exc, 3),
                    "t_z": round(wt, 3),
                    "t_lo": round(wlo, 3),
                }
        if term or trunc:
            break

    n_steps = step + 1
    mae = -sum_rew / max(n_steps, 1)
    return {
        "config_id": cfg_id,
        "scenario_id": scen["scenario_id"],
        "kwargs": cfg["kwargs"],
        "num_steps": n_steps,
        "mae_vs_zero": mae,
        "occ_steps": n_occ,
        "oob_steps": n_oob,
        "gt5k_steps": n_gt5k,
        "pct_gt5k": 100.0 * n_gt5k / max(n_occ, 1),
        "worst_k": worst_k,
        "worst_event": worst_event,
        "gt5k_by_zone": gt5k_by_zone,
        "gt5k_by_day": dict(sorted(gt5k_by_day.items())),
        "gt5k_events_sample": gt5k_events[:25],
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    """Parse CLI args and run single-factor DEV cold-tail ablation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario-id",
        type=str,
        default="proc_shift/b2_fairbanks_m15k",
        help="Safe dev_29 scenario id.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(FACTORIAL_CONFIGS.keys()),
        help="Subset of config ids from FACTORIAL_CONFIGS.",
    )
    parser.add_argument("--max-steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=REPO_ROOT
        / "reports"
        / "v4_coldtail_diag"
        / "b2_fairbanks_m15k_factorial.json",
    )
    args = parser.parse_args()

    scen = _find_dev_scenario(args.scenario_id)
    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(args.configs))) as pool:
        futs = {
            pool.submit(_run_one_config, scen, cid, args.max_steps): cid
            for cid in args.configs
        }
        for fut in as_completed(futs):
            cid = futs[fut]
            res = fut.result()
            results[cid] = res
            print(
                f"{cid:18s} | MAE={res['mae_vs_zero']:.6f} | "
                f">5K={res['pct_gt5k']:.3f}% "
                f"({res['gt5k_steps']:3d}/{res['occ_steps']}) | "
                f"wK={res['worst_k']:.2f} K | wall={res['wall_s']:.1f}s | "
                f"days={res['gt5k_by_day']}",
                flush=True,
            )

    atomic_write_json(
        args.out_json,
        {"scenario_id": args.scenario_id, "results": results},
    )
    print(f"Saved: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
