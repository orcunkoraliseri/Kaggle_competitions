"""Paper Experiment E2: Return-air bias dose-response across 8 cold DEV scenarios.

Sweeps synthetic internal `T_ret` bias `delta_k in {-1.0, -0.5, 0.0, +0.5} K`
for:
  - `V4_CertaintyEquiv` (`fix_stale_heat_m=False`, `enable_bellman_defer_guard=False`)
  - `V5a_BellmanDefer`  (`V5A_KWARGS`)
  - `V5b_BellmanJensen` (`V5B_KWARGS`)

Strictly DEV-only (`assert_scenarios_safe` hard-rejects all holdout tiers).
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

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
for _p in (SRC_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json
from sb_ctrl.io import ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl_v4 import V4_DEFAULT_KWARGS
from sb_ctrl_v5 import SwitchedMPCV9Policy, V5A_KWARGS, V5B_KWARGS, compute_v5_hash
from scripts.v4_stage4a.scenarios import assert_scenarios_safe, load_stage4a_scenarios

E2_SCENARIO_IDS: tuple[str, ...] = (
    "building_train_2/fairbanks_2",
    "building_train_8/fairbanks_8",
    "building_train_5/denver_3",
    "proc_shift/b2_fairbanks_m15k",
    "proc_shift/b5_fairbanks_m15k",
    "proc_shift/b8_fairbanks_m18k",
    "proc_curtain/fairbanks_cold",
    "v2_stress/v2_cold_heavy_m15k",
)

E2_DELTAS_K: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5)

E2_ARMS: dict[str, dict[str, Any]] = {
    "V4_CE": {
        **V4_DEFAULT_KWARGS,
        "fix_stale_heat_m": False,
        "enable_bellman_defer_guard": False,
        "enable_jensen_uncertainty": False,
    },
    "V5a_Bellman": dict(V5A_KWARGS),
    "V5b_Jensen": dict(V5B_KWARGS),
}


def _run_one(
    scen: dict[str, Any],
    arm: str,
    delta_k: float,
    max_steps: int,
    cache_dir: pathlib.Path,
) -> dict[str, Any]:
    """Run one `(scenario, arm, delta_k)` episode with resume cache."""
    assert_scenarios_safe([scen])
    sid = str(scen["scenario_id"])
    tag = f"{arm}__d{delta_k:+.1f}K__{sid.replace('/', '__')}"
    cfile = cache_dir / f"{tag}.json"
    v5_hash = compute_v5_hash()
    if cfile.exists():
        cached = json.loads(cfile.read_text(encoding="utf-8"))
        if cached.get("v5_hash") == v5_hash and int(cached.get("num_steps", 0)) == max_steps:
            return cached

    ensure_simulator_paths()
    t0 = time.perf_counter()
    env, meta, spec = load_scenario_env((REPO_ROOT / scen["scenario_dir"]).resolve())
    last_ri: list[Any] = [None]
    orig_get_ri = env.get_reward_info_and_response

    def _hook() -> tuple[Any, Any]:
        ri_v, rr_v = orig_get_ri()
        last_ri[0] = ri_v
        return ri_v, rr_v

    env.get_reward_info_and_response = _hook
    obs, _ = env.reset()
    kw = dict(E2_ARMS[arm])
    kw["t_ret_bias_k"] = float(delta_k)
    pol = SwitchedMPCV9Policy(dict(meta), spec, **kw)
    pol.reset()

    sum_rew = 0.0
    n_occ = 0
    n_gt5k = 0
    worst_k = 0.0
    for step in range(max_steps):
        act = validate_policy_action(pol.select_action(obs), spec)
        obs, rew, term, trunc, _ = env.step(act)
        sum_rew += float(rew)
        ri = last_ri[0]
        if ri is not None:
            occ = False
            exc = 0.0
            for zr in ri.zone_reward_infos.values():
                if float(zr.average_occupancy) > 0.0:
                    occ = True
                    tz = float(zr.zone_air_temperature)
                    exc = max(
                        exc,
                        float(zr.heating_setpoint_temperature) - tz,
                        tz - float(zr.cooling_setpoint_temperature),
                    )
            if occ:
                n_occ += 1
                if exc > 5.0:
                    n_gt5k += 1
                if exc > worst_k:
                    worst_k = exc
        if term or trunc:
            break

    rec = {
        "arm": arm,
        "delta_k": float(delta_k),
        "scenario_id": sid,
        "num_steps": step + 1,
        "mae_vs_zero": -sum_rew / max(step + 1, 1),
        "occ_steps": n_occ,
        "gt5k_steps": n_gt5k,
        "pct_gt5k": 100.0 * n_gt5k / max(n_occ, 1),
        "worst_k": worst_k,
        "wall_s": round(time.perf_counter() - t0, 1),
        "v5_hash": v5_hash,
    }
    atomic_write_json(cfile, rec)
    return rec


def main() -> None:
    """Run all 96 E2 dose-response episodes on safe cold DEV scenarios."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "reports" / "v5_e2_dose",
    )
    args = ap.parse_args()

    dev29 = {sc["scenario_id"]: sc for sc in load_stage4a_scenarios("dev_29")}
    scens = [dev29[s] for s in E2_SCENARIO_IDS]
    assert_scenarios_safe(scens)

    cache_dir = args.out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (sc, arm, dk)
        for sc in scens
        for arm in E2_ARMS
        for dk in E2_DELTAS_K
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        futs = [
            pool.submit(_run_one, sc, arm, dk, int(args.steps), cache_dir)
            for sc, arm, dk in jobs
        ]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            print(
                f"  [E2 {i:2d}/{len(jobs)}] {r['arm']:12s} d={r['delta_k']:+.1f}K "
                f"{r['scenario_id']:30s} MAE={r['mae_vs_zero']:.6f} "
                f">5K={r['gt5k_steps']:3d} wK={r['worst_k']:.2f}K",
                flush=True,
            )

    atomic_write_json(args.out_dir / "e2_dose_summary.json", {"rows": rows})
    print(f"[E2] Saved {len(rows)} rows to {args.out_dir / 'e2_dose_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
