"""Full 8,641-step Boiler + ASHP gateway parity and isolation audit for V7."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import multiprocessing
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
DATA_RAW_DIR = (REPO_ROOT / "data" / "raw").resolve()

_scratch = pathlib.Path(tempfile.gettempdir()) / "smart_buildings_v7_gw_cache"
(_scratch / "numba").mkdir(parents=True, exist_ok=True)
(_scratch / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_scratch / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(_scratch / "matplotlib"))

for _p in (SRC_DIR, DATA_RAW_DIR, DATA_RAW_DIR / "kaggle_evaluation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib

matplotlib.use("Agg")
import numpy as np
import polars as pl

from kaggle_evaluation.smart_buildings_inference_server import (
    Policy,
    SmartBuildingsInferenceServer,
)
from sb_ctrl_v7 import (
    V7A_STABLE_PER_AHU_KWARGS,
    SwitchedMPCV11Policy,
    get_v7_policy_registry,
)
from smart_buildings import evaluate

DEV_SCENARIOS: tuple[tuple[str, str], ...] = (
    (
        "building_train_2/fairbanks_2",
        "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2",
    ),
    (
        "v2_stress/v2_ashp_atlanta",
        "data/generated/v2_stress/v2_stress/v2_ashp_atlanta",
    ),
)


def _make_multi_scenario_comp_dir(
    scenarios: tuple[tuple[str, str], ...],
) -> tuple[pathlib.Path, pathlib.Path, list[pathlib.Path]]:
    """Create temporary competition folder exposing multiple DEV scenarios.

    Args:
        scenarios: Sequence of `(scenario_id, repo_relative_dir)` tuples.

    Returns:
        Tuple of `(tmp_outer, tmp_raw_root, created_symlinks)`.
    """
    src_sb = DATA_RAW_DIR / "smart_buildings"
    tmp_outer = pathlib.Path(tempfile.mkdtemp(prefix="sb_v7_gw_"))
    tmp_root = tmp_outer / "raw"
    dst_sb = tmp_root / "smart_buildings"
    dst_sb.mkdir(parents=True, exist_ok=True)
    links: list[pathlib.Path] = []

    gen_src = REPO_ROOT / "data" / "generated"
    if gen_src.is_dir():
        gen_dst = tmp_outer / "generated"
        os.symlink(gen_src, gen_dst, target_is_directory=True)
        links.append(gen_dst)

    for item in src_sb.iterdir():
        if item.name == "evaluation_scenarios":
            continue
        dst = dst_sb / item.name
        if item.is_dir():
            os.symlink(item, dst, target_is_directory=True)
            links.append(dst)
        else:
            shutil.copy2(item, dst)

    for sid, rel_dir in scenarios:
        bld, wth = sid.split("/", 1)
        scen_src = REPO_ROOT / rel_dir
        assert (scen_src / "config.gin").exists(), f"Missing config.gin: {scen_src}"
        eval_dst = dst_sb / "evaluation_scenarios" / bld / wth
        eval_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(scen_src, eval_dst)
    return tmp_outer, tmp_root, links


def _cleanup_comp_dir(tmp_outer: pathlib.Path, links: list[pathlib.Path]) -> None:
    """Safely remove symlinks and temporary competition directory."""
    for link in links:
        if link.is_symlink() or link.exists():
            link.unlink()
    if tmp_outer.exists():
        shutil.rmtree(tmp_outer)


def _verify_notebook_matches_script(
    ipynb_path: pathlib.Path,
    py_path: pathlib.Path,
) -> dict[str, Any]:
    """Verify `.ipynb` code cells match `.py` and contain verbatim Apache-2.0 credit.

    Args:
        ipynb_path: Path to generated submission notebook.
        py_path: Path to generated submission Python script.

    Returns:
        Dictionary summarizing cell counts and SHA-256 verification.
    """
    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    py_text = py_path.read_text(encoding="utf-8")
    assert len(nb["cells"]) == 3, f"Expected 3 notebook cells, got {len(nb['cells'])}"
    md_text = "".join(nb["cells"][0]["source"])
    cell1 = "".join(nb["cells"][1]["source"]).strip()
    cell2 = "".join(nb["cells"][2]["source"]).strip()
    assert "Apache License, Version 2.0" in md_text, "Missing Apache-2.0 in Cell 0"
    assert "fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916" in md_text
    assert "mors1337/sb26-stop-heating" in md_text
    assert cell1 in py_text, "Notebook Cell 1 code not found verbatim in .py"
    assert cell2 in py_text, "Notebook Cell 2 code not found verbatim in .py"
    return {
        "ipynb_sha256": hashlib.sha256(ipynb_path.read_bytes()).hexdigest()[:16],
        "py_sha256": hashlib.sha256(py_path.read_bytes()).hexdigest()[:16],
        "cells": len(nb["cells"]),
        "notice_verified": True,
    }


def _run_direct_repo_rollout(
    policy_key: str,
    policy_kwargs: dict[str, Any],
    scen_dir: pathlib.Path,
    max_steps: int | None,
) -> dict[str, Any]:
    """Run direct simulator rollout using repo `sb_ctrl_v7` policy and hash actions."""
    inner_cls = get_v7_policy_registry()[policy_key]
    hasher = hashlib.sha256()
    with contextlib.chdir(DATA_RAW_DIR):
        env = evaluate.load_hybrid_environment(scen_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = evaluate.create_building_meta_data(env, scen_dir)
        spec = env.action_spec()
        policy = inner_cls(meta, spec, **policy_kwargs)
        cont_shape = tuple(spec["continuous_action"].shape)
        disc_shape = tuple(spec["discrete_action"].shape)
        obs, _ = env.reset()
        rewards: list[float] = []
        pol_s = 0.0
        limit = 10000 if max_steps is None else max_steps
        for _ in range(limit):
            t0 = time.perf_counter()
            raw = policy.get_action(obs)
            pol_s += time.perf_counter() - t0
            cont = np.asarray(raw["continuous_action"], dtype=np.float32).reshape(
                cont_shape
            )
            disc = np.asarray(raw["discrete_action"], dtype=np.int32).reshape(
                disc_shape
            )
            assert np.all(np.isfinite(cont)), "Non-finite continuous action"
            assert np.all(np.isfinite(disc)), "Non-finite discrete action"
            hasher.update(cont.tobytes())
            hasher.update(disc.tobytes())
            act = evaluate.validate_action(
                {"continuous_action": cont, "discrete_action": disc}, spec
            )
            obs, reward, term, trunc, _ = env.step(act)
            rewards.append(float(reward))
            if term or trunc:
                break
    mean_r = float(np.mean(rewards))
    return {
        "mean_reward": mean_r,
        "mae_vs_zero": -mean_r,
        "steps": len(rewards),
        "policy_ms_per_step": round(1000.0 * pol_s / max(len(rewards), 1), 3),
        "action_hash": hasher.hexdigest(),
    }


def _run_gateway_repo_check(
    policy_key: str,
    policy_kwargs: dict[str, Any],
    tmp_comp_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> tuple[dict[str, float], dict[str, tuple[int, str]], int, float]:
    """Run multi-building `SmartBuildingsInferenceServer` with repo V7 wrapper."""
    inner_cls = get_v7_policy_registry()[policy_key]
    init_traces: list[dict[str, Any]] = []

    class TrackingPolicy(Policy):
        """Competition wrapper recording per-building init count and action hash."""

        def __init__(self, building_meta_data: Any, action_spec: Any) -> None:
            super().__init__(building_meta_data, action_spec)
            self._inner = inner_cls(building_meta_data, action_spec, **policy_kwargs)
            self._cont_shape = tuple(action_spec["continuous_action"].shape)
            self._disc_shape = tuple(action_spec["discrete_action"].shape)
            self._trace: dict[str, Any] = {
                "hasher": hashlib.sha256(),
                "steps": 0,
            }
            init_traces.append(self._trace)

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            raw = self._inner.get_action(obs)
            cont = np.asarray(raw["continuous_action"], dtype=np.float32).reshape(
                self._cont_shape
            )
            disc = np.asarray(raw["discrete_action"], dtype=np.int32).reshape(
                self._disc_shape
            )
            self._trace["hasher"].update(cont.tobytes())
            self._trace["hasher"].update(disc.tobytes())
            self._trace["steps"] += 1
            return {"continuous_action": cont, "discrete_action": disc}

    sub_parquet = out_dir / "submission.parquet"
    if sub_parquet.exists():
        sub_parquet.unlink()
    t0 = time.perf_counter()
    with contextlib.chdir(out_dir):
        SmartBuildingsInferenceServer(TrackingPolicy).run(
            competition_data_folder=str(tmp_comp_dir)
        )
    wall_s = time.perf_counter() - t0
    df = pl.read_parquet(sub_parquet)
    expected_schema = {"row_id": pl.String, "reward": pl.Float32}
    assert dict(df.schema) == expected_schema, f"Schema mismatch: {dict(df.schema)}"
    rewards_by_id = {
        str(row["row_id"]): float(row["reward"]) for row in df.iter_rows(named=True)
    }
    ordered_ids = [str(row["row_id"]) for row in df.iter_rows(named=True)]
    traces_by_id = {
        sid: (int(tr["steps"]), tr["hasher"].hexdigest())
        for sid, tr in zip(ordered_ids, init_traces, strict=True)
    }
    return rewards_by_id, traces_by_id, len(init_traces), wall_s


def _run_standalone_submission(
    submission_script: pathlib.Path,
    tmp_comp_dir: pathlib.Path,
    sub_run_dir: pathlib.Path,
    steps: int,
) -> tuple[dict[str, float], float]:
    """Execute standalone bundled `.py` script under clean subprocess environment."""
    sub_run_dir.mkdir(parents=True, exist_ok=True)
    sub_parquet = sub_run_dir / "submission.parquet"
    if sub_parquet.exists():
        sub_parquet.unlink()
    env_sub = os.environ.copy()
    env_sub["SB_COMPETITION_DATA_DIR"] = str(tmp_comp_dir)
    env_sub["PYTHONPATH"] = os.pathsep.join(
        [str(DATA_RAW_DIR), str(DATA_RAW_DIR / "kaggle_evaluation")]
    )
    if steps < 8640:
        env_sub["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = str(steps)
    else:
        env_sub.pop("HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS", None)

    t0 = time.perf_counter()
    subprocess.run(
        [sys.executable, str(submission_script.resolve())],
        cwd=str(sub_run_dir),
        env=env_sub,
        check=True,
    )
    wall_s = time.perf_counter() - t0
    df = pl.read_parquet(sub_parquet)
    expected_schema = {"row_id": pl.String, "reward": pl.Float32}
    assert dict(df.schema) == expected_schema, f"Schema mismatch: {dict(df.schema)}"
    rewards_by_id = {
        str(row["row_id"]): float(row["reward"]) for row in df.iter_rows(named=True)
    }
    return rewards_by_id, wall_s


def main() -> None:
    """CLI entry point for full V7 Boiler + ASHP gateway parity audit."""
    parser = argparse.ArgumentParser(description="Verify V7 Boiler+ASHP gateway.")
    parser.add_argument("--policy", default=SwitchedMPCV11Policy.name)
    parser.add_argument(
        "--kwargs-json",
        default=json.dumps(V7A_STABLE_PER_AHU_KWARGS, sort_keys=True),
    )
    parser.add_argument(
        "--submission-script",
        default=str(REPO_ROOT / "submissions" / "sub_v7_slotA_stable_physics_mpc.py"),
    )
    parser.add_argument(
        "--submission-ipynb",
        default=str(
            REPO_ROOT
            / "kaggle_push_v7"
            / "slotA"
            / "sub_v7_slotA_stable_physics_mpc.ipynb"
        ),
    )
    parser.add_argument("--stage7a-config-id", default="V7a_StablePerAhu")
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "reports" / "smoke_v7_gateway"),
    )
    args = parser.parse_args()

    pol_kwargs = json.loads(args.kwargs_json)
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_script = pathlib.Path(args.submission_script).resolve()
    sub_ipynb = pathlib.Path(args.submission_ipynb).resolve()
    nb_check = _verify_notebook_matches_script(sub_ipynb, sub_script)

    if args.steps < 8640:
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = str(args.steps)
        direct_limit: int | None = args.steps
    else:
        os.environ.pop("HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS", None)
        direct_limit = None

    s7a_path = REPO_ROOT / "reports" / "v7_stage7a_r3" / "stage7a_summary.json"
    s7a_recs: dict[str, Any] = {}
    if s7a_path.exists():
        s7a_data = json.loads(s7a_path.read_text(encoding="utf-8"))
        s7a_recs = s7a_data.get("records", {}).get(args.stage7a_config_id, {})

    tmp_outer, tmp_comp_dir, links = _make_multi_scenario_comp_dir(DEV_SCENARIOS)
    try:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=4, mp_context=ctx
        ) as pool:
            fut_gw = pool.submit(
                _run_gateway_repo_check,
                args.policy,
                pol_kwargs,
                tmp_comp_dir,
                out_dir,
            )
            fut_sub = pool.submit(
                _run_standalone_submission,
                sub_script,
                tmp_comp_dir,
                out_dir / "standalone_run",
                args.steps,
            )
            fut_dirs = {}
            for sid, _ in DEV_SCENARIOS:
                bld, wth = sid.split("/", 1)
                scen_dir = (
                    tmp_comp_dir
                    / "smart_buildings"
                    / "evaluation_scenarios"
                    / bld
                    / wth
                )
                fut_dirs[sid] = pool.submit(
                    _run_direct_repo_rollout,
                    args.policy,
                    pol_kwargs,
                    scen_dir,
                    direct_limit,
                )

            gw_rewards, gw_traces, init_count, gw_wall_s = fut_gw.result()
            sub_rewards, sub_wall_s = fut_sub.result()
            direct_results = {sid: fut.result() for sid, fut in fut_dirs.items()}

        assert init_count == len(DEV_SCENARIOS), (
            f"Expected fresh policy per building ({len(DEV_SCENARIOS)}), "
            f"got {init_count}"
        )

        per_scenario_report: dict[str, Any] = {}
        for sid, _ in DEV_SCENARIOS:
            direct = direct_results[sid]
            gw_steps, gw_hash = gw_traces[sid]
            gw_r = gw_rewards[sid]
            sub_r = sub_rewards[sid]
            dir_r = direct["mean_reward"]

            assert gw_steps == direct["steps"] and gw_steps >= args.steps, (
                f"{sid}: step mismatch gw={gw_steps} dir={direct['steps']}"
            )
            assert gw_hash == direct["action_hash"], f"{sid}: action hash mismatch!"
            assert abs(gw_r - dir_r) < 1e-6, f"{sid}: gw={gw_r} vs dir={dir_r}"
            assert abs(sub_r - dir_r) < 1e-6, f"{sid}: sub={sub_r} vs dir={dir_r}"
            assert abs(sub_r - gw_r) == 0.0, f"{sid}: sub={sub_r} != gw={gw_r}"
            assert direct["policy_ms_per_step"] < 10.0, (
                f"{sid}: policy too slow ({direct['policy_ms_per_step']} ms/step)"
            )

            s7a_mae = (
                float(s7a_recs[sid]["mae_vs_zero"]) if sid in s7a_recs else None
            )
            mae_diff_vs_cloud = (
                abs((-sub_r) - s7a_mae) if s7a_mae is not None else None
            )
            if args.steps == 8640 and mae_diff_vs_cloud is not None:
                assert mae_diff_vs_cloud < 1e-4, (
                    f"{sid}: MAE {-sub_r:.8f} vs Stage7A-R3 {s7a_mae:.6f}"
                )

            per_scenario_report[sid] = {
                "steps": gw_steps,
                "policy_ms_per_step": direct["policy_ms_per_step"],
                "action_hash": gw_hash,
                "action_hash_exact_match": True,
                "direct_reward": dir_r,
                "gateway_reward": gw_r,
                "standalone_reward": sub_r,
                "abs_diff_sub_vs_gw": abs(sub_r - gw_r),
                "abs_diff_sub_vs_direct": abs(sub_r - dir_r),
                "stage7a_r3_mae": s7a_mae,
                "abs_diff_mae_vs_stage7a_r3": (
                    round(mae_diff_vs_cloud, 8)
                    if mae_diff_vs_cloud is not None
                    else None
                ),
            }
    finally:
        _cleanup_comp_dir(tmp_outer, links)

    report = {
        "status": "PASS",
        "policy": args.policy,
        "policy_kwargs": pol_kwargs,
        "submission_script": str(sub_script),
        "submission_ipynb": str(sub_ipynb),
        "notebook_check": nb_check,
        "steps_requested": args.steps,
        "fresh_policy_instantiations": init_count,
        "gateway_wall_s": round(gw_wall_s, 2),
        "standalone_wall_s": round(sub_wall_s, 2),
        "scenarios": per_scenario_report,
    }
    report_path = out_dir / "v7_gateway_parity_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
