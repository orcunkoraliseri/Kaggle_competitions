"""Check that the packaged V8 script scores the same through Kaggle's gateway.

Runs `building_train_8/atlanta_1` twice for the full month (8,641 steps): once in
the simulator directly with the repo's V8, once by starting the packaged script
exactly as Kaggle would. Writes `gateway_parity.json` for gate B5.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v7 import verify_v7_gateway_parity as v7_gw  # noqa: E402

from sb_ctrl_v8 import SwitchedMPCV12Policy, compute_v8_hash  # noqa: E402
from smart_buildings import evaluate  # noqa: E402

SCENARIO = "building_train_8/atlanta_1"
RAW_DIR = f"data/raw/smart_buildings/training_scenarios/{SCENARIO}"


def direct(scen_dir: pathlib.Path, limit: int) -> tuple[float, int]:
    """Mean reward and step count of the repo's V8, straight in the simulator."""
    with contextlib.chdir(v7_gw.DATA_RAW_DIR):
        env = evaluate.load_hybrid_environment(scen_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = evaluate.create_building_meta_data(env, scen_dir)
        spec = env.action_spec()
        policy = SwitchedMPCV12Policy(meta, spec)
        obs, _ = env.reset()
        total, n, done = 0.0, 0, False
        while not done and n < limit:
            obs, reward, term, trunc, _ = env.step(
                evaluate.validate_action(policy.get_action(obs), spec)
            )
            total += float(reward)
            n += 1
            done = bool(term or trunc)
    if policy.sensor_failures:
        raise RuntimeError(f"detector failed: {policy.sensor_error}")
    return total / n, n


def main() -> None:
    """Run both paths side by side and save the difference."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--script", default="submissions/sub_v8_release_mpc.py")
    ap.add_argument("--steps", type=int, default=8640, help="less than 8640: smoke test")
    ap.add_argument("--out", type=pathlib.Path,
                    default=REPO_ROOT / "reports/holdout/v8_stage8b/gateway_parity.json")
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    args = ap.parse_args()
    short = args.steps < 8640
    if short:
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = str(args.steps)
    outer, comp, links = v7_gw._make_multi_scenario_comp_dir(((SCENARIO, RAW_DIR),))
    scen_dir = comp / "smart_buildings/evaluation_scenarios" / SCENARIO
    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(2, mp_context=ctx) as pool:
            ref = pool.submit(direct, scen_dir, args.steps if short else 10_000)
            sub = pool.submit(
                v7_gw._run_standalone_submission,
                REPO_ROOT / args.script, comp, args.work_dir.resolve(), args.steps,
            )
            mean, steps = ref.result()
            rewards, wall = sub.result()
    finally:
        v7_gw._cleanup_comp_dir(outer, links)
    (packaged,) = rewards.values()
    report = {
        "scenario_id": SCENARIO,
        "steps": steps,
        "direct_mean_reward": mean,
        "gateway_mean_reward": packaged,
        "abs_diff": abs(packaged - mean),
        "gateway_wall_s": round(wall, 1),
        "v8_hash": compute_v8_hash(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
