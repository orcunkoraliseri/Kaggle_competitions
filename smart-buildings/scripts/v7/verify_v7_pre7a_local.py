"""Pre-7A local 30-day (`8,640`-step) cold, NoFP, and jitter parity verifier.

Executes strictly on DEV scenarios (`assert_scenarios_safe` enforced) on local
macOS ARM64 to verify full-horizon cold-tail safety (incl. Day 15 Mon on
`b2_fairbanks_m15k`), zero Period-4/Period-2 oscillations on `nofp/fairbanks_2`
and `v2_cold_heavy_m15k`, unweighted scheduled-comfort deficits, and `1e-9`
observation-jitter invariance BEFORE launching detached GCE Stage 7A.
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

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
for _p in (SRC_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl.io import (  # noqa: E402
    ensure_simulator_paths,
    load_scenario_env,
    validate_policy_action,
)
from sb_ctrl_v7 import (  # noqa: E402
    SwitchedMPCV11Policy,
    V7A_STABLE_PER_AHU_KWARGS,
    compute_v7_hash,
)
from scripts.v4_stage4a.scenarios import assert_scenarios_safe  # noqa: E402
from scripts.v4_stage4c.run_stage4c import load_stage4c_scenarios  # noqa: E402

TARGET_SIDS: tuple[str, ...] = (
    "proc_shift/b2_fairbanks_m15k",
    "nofp/building_train_2/fairbanks_2",
    "v2_stress/v2_cold_heavy_m15k",
    "proc_shift/b8_fairbanks_m18k",
    "proc_curtain/fairbanks_cold",
    "building_train_2/fairbanks_2",
)


def _run_one(
    scen: dict[str, Any],
    label: str,
    jitter_sigma: float = 0.0,
    seed: int = 0,
    steps: int = 8640,
) -> dict[str, Any]:
    """Run one full 8,640-step local macOS verification rollout."""
    assert_scenarios_safe([scen])
    ensure_simulator_paths()
    t0 = time.perf_counter()
    sdir = (REPO_ROOT / str(scen["scenario_dir"])).resolve()
    env, meta, spec = load_scenario_env(sdir)
    meta_use = dict(meta)
    if scen.get("strip_floor_plan"):
        meta_use["floor_plan"] = None
        meta_use["zone_map"] = None

    last_ri: list[Any] = [None]
    orig_get_ri = env.get_reward_info_and_response

    def _hook() -> tuple[Any, Any]:
        ri_v, rr_v = orig_get_ri()
        last_ri[0] = ri_v
        return ri_v, rr_v

    env.get_reward_info_and_response = _hook
    obs, _ = env.reset()
    pol = SwitchedMPCV11Policy(meta_use, spec, **V7A_STABLE_PER_AHU_KWARGS)
    pol.reset()
    rng = np.random.default_rng(seed) if jitter_sigma > 0.0 else None

    sum_rew = 0.0
    n_occ = 0
    n_gt5k = 0
    worst_k = 0.0
    worst_unw_k = 0.0
    worst_step = -1
    pol_s = 0.0

    for step in range(steps):
        obs_in = obs
        if rng is not None:
            obs_in = obs + rng.normal(0.0, jitter_sigma, size=obs.shape)
        tp0 = time.perf_counter()
        act = pol.select_action(obs_in)
        pol_s += time.perf_counter() - tp0
        validate_policy_action(act, spec)
        obs, rew, term, trunc, _ = env.step(act)
        sum_rew += float(rew)

        ri = last_ri[0]
        if ri is not None:
            occ = False
            exc = 0.0
            unw = 0.0
            for zr in ri.zone_reward_infos.values():
                tz = float(zr.zone_air_temperature)
                lo = float(zr.heating_setpoint_temperature)
                hi = float(zr.cooling_setpoint_temperature)
                if float(zr.average_occupancy) > 0.0:
                    occ = True
                    exc = max(exc, lo - tz, tz - hi)
                if lo > 290.0:
                    unw = max(unw, lo - tz)
            if occ:
                n_occ += 1
                if exc > 5.0:
                    n_gt5k += 1
                if exc > worst_k:
                    worst_k = exc
                    worst_step = step
                if unw > worst_unw_k:
                    worst_unw_k = unw
        if term or trunc:
            break

    n_steps = step + 1
    return {
        "label": label,
        "scenario_id": str(scen["scenario_id"]),
        "jitter_sigma": jitter_sigma,
        "v7_hash": compute_v7_hash(),
        "num_steps": n_steps,
        "mae_vs_zero": -sum_rew / max(n_steps, 1),
        "gt5k_steps": n_gt5k,
        "worst_occ_excursion_k": worst_k,
        "worst_step": worst_step,
        "worst_unweighted_cm_cold_k": worst_unw_k,
        "min_gain_ratio": float(pol.observer.min_gain_ratio),
        "max_gain_ratio": float(pol.observer.max_gain_ratio),
        "max_abs_load_kw": float(pol.observer.max_abs_load_kw),
        "max_coupling_ratio": float(pol.observer.max_coupling_ratio),
        "osc_p2_hits": int(pol.observer.osc_p2_hits),
        "osc_p4_hits": int(pol.observer.osc_p4_hits),
        "persistent_osc_events": int(pol.observer.persistent_osc_events),
        "must_run_saves": int(pol.solver.must_run_saves),
        "policy_ms_per_step": 1000.0 * pol_s / max(n_steps, 1),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    """Execute 7 full 8,640-step local macOS pre-7A verification rollouts."""
    all_sc = {
        sc["scenario_id"]: sc for sc in load_stage4c_scenarios(include_nofp6=True)
    }
    jobs: list[tuple[dict[str, Any], str, float, int]] = [
        (all_sc[sid], sid, 0.0, 0) for sid in TARGET_SIDS
    ]
    jobs.append(
        (
            all_sc["nofp/building_train_2/fairbanks_2"],
            "nofp/building_train_2/fairbanks_2[jitter=1e-9]",
            1e-9,
            42,
        )
    )
    jobs.append(
        (
            all_sc["v2_stress/v2_cold_heavy_m15k"],
            "v2_stress/v2_cold_heavy_m15k[jitter=1e-9]",
            1e-9,
            43,
        )
    )

    out_path = (
        REPO_ROOT / "reports" / "v7_diag" / "pre7a_local_macos_8640.json"
    )
    print(
        f"[Pre-7A Local] Running {len(jobs)} full 8,640-step rollouts "
        f"(v7_hash={compute_v7_hash()})...",
        flush=True,
    )
    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(_run_one, sc, lbl, jit, sd): lbl
            for sc, lbl, jit, sd in jobs
        }
        for fut in as_completed(futs):
            rec = fut.result()
            results[rec["label"]] = rec
            print(
                f"  {rec['label']:46s} | MAE={rec['mae_vs_zero']:.6f} | "
                f">5K={rec['gt5k_steps']:2d} wK={rec['worst_occ_excursion_k']:.2f}K "
                f"(s={rec['worst_step']:4d}) unw={rec['worst_unweighted_cm_cold_k']:.2f}K | "
                f"g=[{rec['min_gain_ratio']:.2f},{rec['max_gain_ratio']:.2f}] "
                f"L={rec['max_abs_load_kw']:.1f}kW "
                f"osc={rec['osc_p2_hits']}/{rec['osc_p4_hits']}/{rec['persistent_osc_events']} "
                f"mr={rec['must_run_saves']} | {rec['wall_s']:.0f}s",
                flush=True,
            )

    atomic_write_json(
        out_path,
        {"v7_hash": compute_v7_hash(), "results": results},
    )
    print(f"[Pre-7A Local] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
