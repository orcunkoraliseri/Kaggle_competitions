"""Fast local sanity check: E1 `OptSplitV4` smoke + full 30-day D1 (`b2_fairbanks_m15k`)."""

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

from sb_ctrl.io import ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl_v5 import SwitchedMPCV9Policy, V5A_KWARGS, V5B_KWARGS
from scripts.v4_stage4a.scenarios import assert_scenarios_safe, load_stage4a_scenarios
from scripts.v5.e1_public_ref.optsplitv4_wrapper import OptSplitV4BenchPolicy


def _smoke_e1() -> None:
    """Verify `OptSplitV4` and `OptSplitV4_ReleaseOff` run 96 steps cleanly."""
    ensure_simulator_paths()
    dev29 = {sc["scenario_id"]: sc for sc in load_stage4a_scenarios("dev_29")}
    for sid in ("building_train_8/fairbanks_8", "building_train_8/atlanta_1"):
        sc = dev29[sid]
        assert_scenarios_safe([sc])
        env, meta, spec = load_scenario_env((REPO_ROOT / sc["scenario_dir"]).resolve())
        for rel_off in (False, True):
            obs, _ = env.reset()
            pol = OptSplitV4BenchPolicy(dict(meta), spec, release_off=rel_off)
            pol.reset()
            for _ in range(96):
                act = validate_policy_action(pol.select_action(obs), spec)
                obs, rew, term, trunc, _ = env.step(act)
                assert np.isfinite(float(rew))
                if term or trunc:
                    break
        print(f"[E1_SMOKE_OK] {sid} (full + release_off 96 steps)", flush=True)


def _run_d1_variant(cfg_id: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Run one full 30-day episode of `proc_shift/b2_fairbanks_m15k`."""
    ensure_simulator_paths()
    dev29 = {sc["scenario_id"]: sc for sc in load_stage4a_scenarios("dev_29")}
    sc = dev29["proc_shift/b2_fairbanks_m15k"]
    assert_scenarios_safe([sc])

    t0 = time.perf_counter()
    env, meta, spec = load_scenario_env((REPO_ROOT / sc["scenario_dir"]).resolve())
    last_ri: list[Any] = [None]
    orig_get_ri = env.get_reward_info_and_response

    def _hook() -> tuple[Any, Any]:
        ri_v, rr_v = orig_get_ri()
        last_ri[0] = ri_v
        return ri_v, rr_v

    env.get_reward_info_and_response = _hook
    obs, _ = env.reset()
    pol = SwitchedMPCV9Policy(dict(meta), spec, **kwargs)
    pol.reset()

    sum_rew = 0.0
    n_occ = 0
    n_gt5k = 0
    worst_k = 0.0
    pol_s = 0.0

    for step in range(8640):
        tp0 = time.perf_counter()
        act = pol.select_action(obs)
        pol_s += time.perf_counter() - tp0
        validate_policy_action(act, spec)
        obs, rew, term, trunc, _ = env.step(act)
        sum_rew += float(rew)
        ri = last_ri[0]
        if ri is not None:
            occ = False
            exc_step = 0.0
            for zr in ri.zone_reward_infos.values():
                if float(zr.average_occupancy) > 0.0:
                    occ = True
                    tz = float(zr.zone_air_temperature)
                    lo = float(zr.heating_setpoint_temperature)
                    hi = float(zr.cooling_setpoint_temperature)
                    exc_step = max(exc_step, lo - tz, tz - hi)
            if occ:
                n_occ += 1
                if exc_step > 5.0:
                    n_gt5k += 1
                if exc_step > worst_k:
                    worst_k = exc_step
        if term or trunc:
            break

    n_steps = step + 1
    return {
        "config_id": cfg_id,
        "mae": -sum_rew / max(n_steps, 1),
        "gt5k_steps": n_gt5k,
        "pct_gt5k": 100.0 * n_gt5k / max(n_occ, 1),
        "worst_k": worst_k,
        "pol_ms": 1000.0 * pol_s / max(n_steps, 1),
        "guard_eval": pol.bellman_eval_ahu_steps,
        "guard_over": pol.bellman_override_ahu_steps,
        "occ_ahu_steps": pol.occ_ahu_steps,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    """Run E1 smoke test followed by parallel D1 checks on V5a and V5b."""
    _smoke_e1()
    jobs = [("V5a_BellmanDefer", V5A_KWARGS), ("V5b_BellmanJensen", V5B_KWARGS)]
    print(
        "D1 Reference: V3_Anchor MAE=0.023787 >5K=99 (3.173%) wK=8.06 K | "
        "V4_Clean_Full MAE=0.023490 >5K=196 (6.282%) wK=8.22 K",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(_run_d1_variant, cid, kw): cid for cid, kw in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            fire_pct = 100.0 * r["guard_eval"] / max(r["occ_ahu_steps"], 1)
            over_pct = 100.0 * r["guard_over"] / max(r["occ_ahu_steps"], 1)
            d1_pass = (r["gt5k_steps"] <= 99) and (r["mae"] <= 0.023787)
            print(
                f"[D1 {'PASS' if d1_pass else 'FAIL'}] {r['config_id']:18s} | "
                f"MAE={r['mae']:.6f} | >5K={r['gt5k_steps']:3d} ({r['pct_gt5k']:.3f}%) | "
                f"wK={r['worst_k']:.2f} K | pol={r['pol_ms']:.2f} ms | "
                f"guard eval={r['guard_eval']} ({fire_pct:.2f}%) "
                f"over={r['guard_over']} ({over_pct:.2f}%) | wall={r['wall_s']}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
