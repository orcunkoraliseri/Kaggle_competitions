"""Full or truncated kaggle_evaluation inference server parity check on tune scenarios."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
DATA_RAW_DIR = (REPO_ROOT / "data" / "raw").resolve()

scratch = pathlib.Path(tempfile.gettempdir()) / "smart_buildings_cache"
(scratch / "numba").mkdir(parents=True, exist_ok=True)
(scratch / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(scratch / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(scratch / "matplotlib"))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(DATA_RAW_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_RAW_DIR))
if str(DATA_RAW_DIR / "kaggle_evaluation") not in sys.path:
    sys.path.insert(0, str(DATA_RAW_DIR / "kaggle_evaluation"))

import matplotlib

matplotlib.use("Agg")
import numpy as np
import polars as pl

from kaggle_evaluation.smart_buildings_inference_server import (
    Policy,
    SmartBuildingsInferenceServer,
)
from sb_ctrl.cv import FOLDS_PATH, load_folds
from sb_ctrl.policies import get_policy_registry
from sb_ctrl_v3 import get_v3_policy_registry
from smart_buildings import evaluate
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


def _make_scratch_competition_dir(scenario_id: str) -> tuple[pathlib.Path, list[pathlib.Path]]:
    """Build temporary `competition_data_folder` exposing ONLY the chosen tune scenario."""
    bld, wth = scenario_id.split("/", 1)
    src_sb = DATA_RAW_DIR / "smart_buildings"
    scen_src = src_sb / "training_scenarios" / bld / wth
    if not (scen_src / "config.gin").exists():
        raise FileNotFoundError(f"Scenario config.gin not found: {scen_src}")

    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="sb_gw_tune_"))
    dst_sb = tmp_root / "smart_buildings"
    dst_sb.mkdir(parents=True, exist_ok=True)
    links: list[pathlib.Path] = []

    for item in src_sb.iterdir():
        if item.name == "evaluation_scenarios":
            continue
        dst = dst_sb / item.name
        if item.is_dir():
            if os.name == "nt":
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(dst), str(item)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            else:
                os.symlink(item, dst, target_is_directory=True)
            links.append(dst)
        else:
            shutil.copy2(item, dst)

    eval_dst = dst_sb / "evaluation_scenarios" / bld / wth
    eval_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(scen_src, eval_dst)
    return tmp_root, links


def _cleanup_scratch_dir(tmp_root: pathlib.Path, links: list[pathlib.Path]) -> None:
    for p in links:
        if p.exists():
            if os.name == "nt":
                os.rmdir(p)
            else:
                p.unlink()
    if tmp_root.exists():
        shutil.rmtree(tmp_root)


def _make_gateway_policy_cls(
    policy_key: str,
    tracker: dict[str, Any],
    policy_kwargs: dict[str, Any] | None = None,
) -> type[Policy]:
    reg = get_policy_registry()
    reg_v3 = get_v3_policy_registry()
    if policy_key in reg:
        inner_cls = reg[policy_key]
    elif policy_key in reg_v3:
        inner_cls = reg_v3[policy_key]
    elif policy_key == "pid_water":
        inner_cls = PIDWaterResetPolicy
    elif policy_key in evaluate.POLICY_MAP:
        inner_cls = evaluate.POLICY_MAP[policy_key]
    else:
        raise KeyError(f"Unknown smoke policy: {policy_key!r}")

    kw = dict(policy_kwargs or {})

    class WrappedGatewayPolicy(Policy):
        """Competition Policy wrapper capturing per-step action hashes."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._inner = inner_cls(building_meta_data, action_spec, **kw) if kw else inner_cls(building_meta_data, action_spec)
            self._cont_shape = tuple(action_spec["continuous_action"].shape)
            self._disc_shape = tuple(action_spec["discrete_action"].shape)
            tracker["hasher"] = hashlib.sha256()
            tracker["steps"] = 0

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            raw = self._inner.get_action(obs)
            cont = np.asarray(raw["continuous_action"], dtype=np.float32).reshape(self._cont_shape)
            disc = np.asarray(raw["discrete_action"], dtype=np.int32).reshape(self._disc_shape)
            tracker["hasher"].update(cont.tobytes())
            tracker["hasher"].update(disc.tobytes())
            tracker["steps"] += 1
            return {"continuous_action": cont, "discrete_action": disc}

    return WrappedGatewayPolicy


def run_direct_rollout(
    policy_cls: type[Policy],
    scenario_dir: pathlib.Path,
    num_steps: int | None,
    tracker: dict[str, Any],
) -> tuple[float, int, str]:
    """Run direct simulator rollout (until `term or trunc` if `num_steps is None`) and return `(mean_reward, steps, action_hash)`."""
    with contextlib.chdir(DATA_RAW_DIR):
        env = evaluate.load_hybrid_environment(scenario_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = evaluate.create_building_meta_data(env, scenario_dir)
        spec = env.action_spec()
        policy = policy_cls(meta, spec)
        obs, _ = env.reset()
        rewards: list[float] = []
        limit = 10000 if num_steps is None else num_steps
        for _ in range(limit):
            act = evaluate.validate_action(policy.get_action(obs), spec)
            obs, r, term, trunc, _ = env.step(act)
            rewards.append(float(r))
            if term or trunc:
                break
        return float(np.mean(rewards)), int(tracker["steps"]), tracker["hasher"].hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gateway parity check on tune scenario.")
    parser.add_argument("--policy", default="supervisory_v4_tight")
    parser.add_argument("--scenario", default="building_train_8/atlanta_1")
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "reports" / "smoke_phase3d"))
    parser.add_argument("--submission-script", default=None)
    parser.add_argument("--kwargs-json", default="{}")
    args = parser.parse_args()
    pol_kwargs = json.loads(args.kwargs_json)

    folds = load_folds(FOLDS_PATH, include_locked=False)
    match = folds[folds["scenario_id"] == args.scenario]
    if len(match) != 1 or match.iloc[0]["tier"] != "tune":
        raise ValueError(f"Scenario {args.scenario!r} must be strictly in tier == 'tune' (m9/B2)")

    if args.steps < 8640:
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = str(args.steps)
        direct_limit: int | None = args.steps
    else:
        os.environ.pop("HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS", None)
        direct_limit = None

    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("submission.parquet", "result.json"):
        target = out_dir / fname
        if target.exists():
            target.unlink()

    bld, wth = args.scenario.split("/", 1)
    tmp_comp_dir, links = _make_scratch_competition_dir(args.scenario)
    try:
        gw_tracker: dict[str, Any] = {}
        wrapped_gw_cls = _make_gateway_policy_cls(args.policy, gw_tracker, pol_kwargs)
        t0 = time.perf_counter()
        with contextlib.chdir(out_dir):
            server = SmartBuildingsInferenceServer(wrapped_gw_cls)
            server.run(competition_data_folder=str(tmp_comp_dir))
        gateway_wall_s = time.perf_counter() - t0
        gateway_steps = int(gw_tracker["steps"])
        gateway_action_hash = gw_tracker["hasher"].hexdigest()

        sub_path = out_dir / "submission.parquet"
        if not sub_path.exists():
            raise RuntimeError(f"Missing submission.parquet at {sub_path}")
        df = pl.read_parquet(sub_path)
        expected_schema = {"row_id": pl.String, "reward": pl.Float32}
        if dict(df.schema) != expected_schema or df.height != 1:
            raise AssertionError(f"Unexpected submission schema/height: {dict(df.schema)}, h={df.height}")
        row_id = df["row_id"][0]
        gateway_reward = float(df["reward"][0])
        if row_id != args.scenario:
            raise AssertionError(f"Unexpected row_id: {row_id!r} != {args.scenario!r}")
        if not np.isfinite(gateway_reward) or gateway_reward >= -1e-4:
            raise AssertionError(
                f"Gateway reward {gateway_reward} is trivial/non-finite (>= -1e-4 rejects 0.0 == 0.0)"
            )

        scen_dir = tmp_comp_dir / "smart_buildings" / "evaluation_scenarios" / bld / wth
        dir_tracker: dict[str, Any] = {}
        wrapped_dir_cls = _make_gateway_policy_cls(args.policy, dir_tracker, pol_kwargs)
        t1 = time.perf_counter()
        direct_reward, direct_steps, direct_action_hash = run_direct_rollout(
            wrapped_dir_cls, scen_dir, num_steps=direct_limit, tracker=dir_tracker
        )
        direct_wall_s = time.perf_counter() - t1

        abs_diff = abs(gateway_reward - direct_reward)
        if abs_diff >= 1e-6:
            raise AssertionError(
                f"Parity mismatch: gateway={gateway_reward:.8f} vs direct={direct_reward:.8f} (diff={abs_diff:.8e})"
            )
        if gateway_action_hash != direct_action_hash or gateway_steps != direct_steps or gateway_steps < args.steps:
            raise AssertionError(
                f"Action/step trace divergence: gw=({gateway_steps},{gateway_action_hash[:12]}) "
                f"vs dir=({direct_steps},{direct_action_hash[:12]}), exp_min_steps={args.steps}"
            )

        sub_test_result: dict[str, Any] | None = None
        if args.submission_script:
            sub_script = pathlib.Path(args.submission_script).resolve()
            sub_run_dir = out_dir / "sub_test"
            sub_run_dir.mkdir(parents=True, exist_ok=True)
            sub_parquet = sub_run_dir / "submission.parquet"
            if sub_parquet.exists():
                sub_parquet.unlink()
            env_sub = os.environ.copy()
            env_sub["SB_COMPETITION_DATA_DIR"] = str(tmp_comp_dir)
            env_sub["PYTHONPATH"] = os.pathsep.join([str(DATA_RAW_DIR), str(DATA_RAW_DIR / "kaggle_evaluation")])
            t_sub0 = time.perf_counter()
            subprocess.run(
                [sys.executable, str(sub_script)],
                cwd=str(sub_run_dir),
                env=env_sub,
                check=True,
            )
            sub_wall_s = time.perf_counter() - t_sub0
            df_sub = pl.read_parquet(sub_parquet)
            assert dict(df_sub.schema) == expected_schema and df_sub.height == 1
            assert df_sub["row_id"][0] == args.scenario
            sub_reward = float(df_sub["reward"][0])
            sub_diff = abs(sub_reward - direct_reward)
            if sub_diff >= 1e-6:
                raise AssertionError(
                    f"Standalone submission mismatch: {sub_reward:.8f} vs direct={direct_reward:.8f}"
                )
            sub_test_result = {
                "script": str(sub_script),
                "reward": sub_reward,
                "abs_diff_vs_direct": sub_diff,
                "wall_s": round(sub_wall_s, 3),
                "pass": True,
            }
    finally:
        _cleanup_scratch_dir(tmp_comp_dir, links)

    for bad in (REPO_ROOT / "submission.parquet", DATA_RAW_DIR / "submission.parquet"):
        if bad.exists():
            raise AssertionError(f"Stray output file created at {bad}")

    relay_overhead_s = max(0.0, gateway_wall_s - direct_wall_s)
    relay_ms_per_step = relay_overhead_s / max(1, gateway_steps) * 1000.0
    report = {
        "status": "PASS",
        "policy": args.policy,
        "scenario": args.scenario,
        "num_steps": args.steps,
        "gateway_steps": gateway_steps,
        "direct_steps": direct_steps,
        "row_id": row_id,
        "schema": {k: str(v) for k, v in df.schema.items()},
        "gateway_reward": gateway_reward,
        "direct_reward": direct_reward,
        "abs_diff": abs_diff,
        "gateway_action_hash": gateway_action_hash,
        "direct_action_hash": direct_action_hash,
        "gateway_wall_s": round(gateway_wall_s, 3),
        "direct_wall_s": round(direct_wall_s, 3),
        "relay_overhead_s": round(relay_overhead_s, 3),
        "relay_ms_per_step": round(relay_ms_per_step, 4),
        "projected_30scen_gateway_h": round(gateway_wall_s * (8640.0 / max(1, gateway_steps)) * 30.0 / 3600.0, 3),
        "submission_parquet": str(sub_path),
        "standalone_submission_check": sub_test_result,
    }
    (out_dir / "parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
