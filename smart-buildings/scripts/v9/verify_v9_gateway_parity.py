"""Full 8,641-step Kaggle gateway parity audit for V9 (`B5` pre-registered gate)."""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import multiprocessing
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
DATA_RAW_DIR: pathlib.Path = (REPO_ROOT / "data" / "raw").resolve()

_scratch = pathlib.Path(tempfile.gettempdir()) / "smart_buildings_v9_gw_cache"
(_scratch / "numba").mkdir(parents=True, exist_ok=True)
(_scratch / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_scratch / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(_scratch / "matplotlib"))

for _p in (SRC_DIR, REPO_ROOT, DATA_RAW_DIR, DATA_RAW_DIR / "kaggle_evaluation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from kaggle_evaluation.smart_buildings_inference_server import (  # noqa: E402
    Policy,
    SmartBuildingsInferenceServer,
)
from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl_v9 import SwitchedMPCV13Policy, compute_v9_hash  # noqa: E402
from smart_buildings import evaluate  # noqa: E402

GATEWAY_SCENARIO_ID: str = "building_train_8/atlanta_1"
GATEWAY_SCENARIO_REL: str = (
    "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1"
)
PARITY_TOL: float = 1e-9


def _make_single_scenario_comp_dir(
    scenario_id: str,
    rel_dir: str,
) -> tuple[pathlib.Path, pathlib.Path, list[pathlib.Path]]:
    """Create a temporary competition folder exposing one DEV scenario.

    Args:
        scenario_id: Scenario identifier (`<building>/<weather>`).
        rel_dir: Repo-relative directory containing `config.gin`.

    Returns:
        Tuple `(tmp_outer, tmp_raw_root, created_symlinks)`.
    """
    src_sb = DATA_RAW_DIR / "smart_buildings"
    tmp_outer = pathlib.Path(tempfile.mkdtemp(prefix="sb_v9_gw_"))
    tmp_root = tmp_outer / "raw"
    dst_sb = tmp_root / "smart_buildings"
    dst_sb.mkdir(parents=True, exist_ok=True)
    links: list[pathlib.Path] = []

    for item in src_sb.iterdir():
        if item.name == "evaluation_scenarios":
            continue
        dst = dst_sb / item.name
        if item.is_dir():
            os.symlink(item, dst, target_is_directory=True)
            links.append(dst)
        else:
            shutil.copy2(item, dst)

    bld, wth = scenario_id.split("/", 1)
    scen_src = REPO_ROOT / rel_dir
    if not (scen_src / "config.gin").is_file():
        raise FileNotFoundError(f"Missing config.gin: {scen_src}")
    eval_dst = dst_sb / "evaluation_scenarios" / bld / wth
    eval_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(scen_src, eval_dst)
    return tmp_outer, tmp_root, links


def _cleanup_comp_dir(tmp_outer: pathlib.Path, links: list[pathlib.Path]) -> None:
    """Safely remove symlinks and temporary competition directory.

    Args:
        tmp_outer: Outer temporary directory to remove.
        links: Symlinks created inside `tmp_outer`.
    """
    for link in links:
        if link.is_symlink() or link.exists():
            link.unlink()
    if tmp_outer.exists():
        shutil.rmtree(tmp_outer)


def _verify_notebook_matches_script(
    ipynb_path: pathlib.Path,
    py_path: pathlib.Path,
) -> dict[str, Any]:
    """Verify `.ipynb` matches `.py` and bundles V9/V7 notices and Apache-2.0.

    Args:
        ipynb_path: Path to generated V9 submission notebook.
        py_path: Path to generated V9 submission Python script.

    Returns:
        Dictionary summarizing cell count, hashes, and legal-text checks.
    """
    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    py_text = py_path.read_text(encoding="utf-8")
    assert len(nb["cells"]) == 3, f"Expected 3 notebook cells, got {len(nb['cells'])}"
    md_text = "".join(nb["cells"][0]["source"])
    cell1 = "".join(nb["cells"][1]["source"]).strip()
    cell2 = "".join(nb["cells"][2]["source"]).strip()
    for token in (
        "Apache License, Version 2.0",
        "Version 2.0, January 2004",
        "END OF TERMS AND CONDITIONS",
        "fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916",
        "https://www.kaggle.com/datasets/mors1337/sb26-stop-heating",
        "NOT a clean-room implementation",
    ):
        assert token in md_text, f"Missing required legal token in Cell 0: {token}"
    assert cell1 in py_text, "Notebook Cell 1 code not found verbatim in .py"
    assert cell2 in py_text, "Notebook Cell 2 code not found verbatim in .py"
    return {
        "ipynb_sha256": hashlib.sha256(ipynb_path.read_bytes()).hexdigest()[:16],
        "py_sha256": hashlib.sha256(py_path.read_bytes()).hexdigest()[:16],
        "cells": len(nb["cells"]),
        "notice_and_license_verified": True,
    }


def _run_direct_repo_rollout(
    scen_dir: pathlib.Path,
    max_steps: int | None,
) -> dict[str, Any]:
    """Run direct simulator rollout using repo `SwitchedMPCV13Policy`.

    Args:
        scen_dir: Scenario directory containing `config.gin`.
        max_steps: Optional step limit (`None` runs full episode).

    Returns:
        Dictionary with reward, steps, action hash, fault counts, and latency.
    """
    hasher = hashlib.sha256()
    with contextlib.chdir(DATA_RAW_DIR):
        env = evaluate.load_hybrid_environment(scen_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = evaluate.create_building_meta_data(env, scen_dir)
        spec = env.action_spec()
        policy = SwitchedMPCV13Policy(meta, spec, enable_additions=True)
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
        "sensor_failures": int(policy.sensor_failures),
        "swallowed_sensor_errors": int(policy.swallowed_sensor_errors),
    }


def _run_gateway_repo_check(
    tmp_comp_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> tuple[dict[str, float], dict[str, dict[str, Any]], int, float]:
    """Run `SmartBuildingsInferenceServer` with repo `SwitchedMPCV13Policy`.

    Args:
        tmp_comp_dir: Temporary competition root containing the scenario.
        out_dir: Output directory for `submission.parquet`.

    Returns:
        Tuple `(rewards_by_id, traces_by_id, init_count, wall_s)`.
    """
    init_traces: list[dict[str, Any]] = []

    class TrackingPolicy(Policy):
        """Competition wrapper recording per-building init count and hashes."""

        def __init__(self, building_meta_data: Any, action_spec: Any) -> None:
            """Initialize repo V9 policy and trace collector."""
            super().__init__(building_meta_data, action_spec)
            self._inner = SwitchedMPCV13Policy(
                building_meta_data, action_spec, enable_additions=True
            )
            self._cont_shape = tuple(action_spec["continuous_action"].shape)
            self._disc_shape = tuple(action_spec["discrete_action"].shape)
            self._trace: dict[str, Any] = {
                "hasher": hashlib.sha256(),
                "steps": 0,
                "inner": self._inner,
            }
            init_traces.append(self._trace)

        def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
            """Select and hash one step's action."""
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
        sid: {
            "steps": int(tr["steps"]),
            "action_hash": tr["hasher"].hexdigest(),
            "sensor_failures": int(tr["inner"].sensor_failures),
            "swallowed_sensor_errors": int(tr["inner"].swallowed_sensor_errors),
        }
        for sid, tr in zip(ordered_ids, init_traces, strict=True)
    }
    return rewards_by_id, traces_by_id, len(init_traces), wall_s


def _run_standalone_submission(
    submission_script: pathlib.Path,
    tmp_comp_dir: pathlib.Path,
    sub_run_dir: pathlib.Path,
    steps: int,
) -> tuple[dict[str, float], float]:
    """Execute bundled `.py` script in a clean isolated subprocess (no `src/`).

    Args:
        submission_script: Bundled submission `.py` path.
        tmp_comp_dir: Temporary competition data root.
        sub_run_dir: Isolated working directory for the subprocess.
        steps: Step cap (`>= 8640` runs the full episode without cap).

    Returns:
        Tuple `(rewards_by_id, wall_s)`.
    """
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
    """CLI entry point for full 8,641-step V9 Kaggle gateway parity audit."""
    parser = argparse.ArgumentParser(description="Verify V9 Kaggle gateway parity.")
    parser.add_argument(
        "--submission-script",
        default=str(REPO_ROOT / "submissions" / "sub_v9_slotA_bounded_release_mpc.py"),
    )
    parser.add_argument(
        "--submission-ipynb",
        default=str(
            REPO_ROOT
            / "kaggle_push_v9"
            / "slotA"
            / "sub_v9_slotA_bounded_release_mpc.ipynb"
        ),
    )
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "reports" / "smoke_v9_gateway"),
    )
    parser.add_argument(
        "--stage9b-parity-out",
        default=str(
            REPO_ROOT / "reports" / "holdout" / "v9_stage9b" / "gateway_parity.json"
        ),
    )
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_script = pathlib.Path(args.submission_script).resolve()
    sub_ipynb = pathlib.Path(args.submission_ipynb).resolve()
    nb_check = _verify_notebook_matches_script(sub_ipynb, sub_script)
    v9_hash = compute_v9_hash()

    if args.steps < 8640:
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = str(args.steps)
        direct_limit: int | None = args.steps
    else:
        os.environ.pop("HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS", None)
        direct_limit = None

    tmp_outer, tmp_comp_dir, links = _make_single_scenario_comp_dir(
        GATEWAY_SCENARIO_ID, GATEWAY_SCENARIO_REL
    )
    try:
        bld, wth = GATEWAY_SCENARIO_ID.split("/", 1)
        scen_dir = (
            tmp_comp_dir / "smart_buildings" / "evaluation_scenarios" / bld / wth
        )
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=3, mp_context=ctx
        ) as pool:
            fut_gw = pool.submit(_run_gateway_repo_check, tmp_comp_dir, out_dir)
            fut_sub = pool.submit(
                _run_standalone_submission,
                sub_script,
                tmp_comp_dir,
                out_dir / "standalone_run",
                args.steps,
            )
            fut_dir = pool.submit(_run_direct_repo_rollout, scen_dir, direct_limit)
            gw_rewards, gw_traces, init_count, gw_wall_s = fut_gw.result()
            sub_rewards, sub_wall_s = fut_sub.result()
            direct = fut_dir.result()

        assert init_count == 1, f"Expected 1 policy instantiation, got {init_count}"
        trace = gw_traces[GATEWAY_SCENARIO_ID]
        gw_steps = int(trace["steps"])
        gw_hash = str(trace["action_hash"])
        gw_r = float(gw_rewards[GATEWAY_SCENARIO_ID])
        sub_r = float(sub_rewards[GATEWAY_SCENARIO_ID])
        dir_r = float(direct["mean_reward"])
        diff_sub_vs_gw = abs(sub_r - gw_r)
        diff_sub_vs_dir = abs(sub_r - dir_r)
        abs_diff = max(diff_sub_vs_gw, diff_sub_vs_dir)

        assert gw_steps == direct["steps"] and gw_steps >= args.steps, (
            f"step mismatch gw={gw_steps} dir={direct['steps']}"
        )
        assert gw_hash == direct["action_hash"], "action hash mismatch!"
        assert trace["sensor_failures"] == 0, "gateway sensor failure!"
        assert trace["swallowed_sensor_errors"] == 0, "gateway swallowed error!"
        assert direct["sensor_failures"] == 0, "direct sensor failure!"
        assert direct["swallowed_sensor_errors"] == 0, "direct swallowed error!"
        assert diff_sub_vs_gw == 0.0, f"sub={sub_r} != gw={gw_r}"
        assert abs_diff <= PARITY_TOL, (
            f"parity diff {abs_diff} exceeds tol {PARITY_TOL}"
        )
    finally:
        _cleanup_comp_dir(tmp_outer, links)

    report = {
        "status": "PASS",
        "scenario_id": GATEWAY_SCENARIO_ID,
        "steps": gw_steps,
        "abs_diff": abs_diff,
        "abs_diff_sub_vs_gw": diff_sub_vs_gw,
        "abs_diff_sub_vs_direct": diff_sub_vs_dir,
        "policy": SwitchedMPCV13Policy.name,
        "v9_hash": v9_hash,
        "submission_script": str(sub_script),
        "submission_ipynb": str(sub_ipynb),
        "notebook_check": nb_check,
        "fresh_policy_instantiations": init_count,
        "action_hash": gw_hash,
        "action_hash_exact_match": True,
        "direct_reward": dir_r,
        "gateway_reward": gw_r,
        "standalone_reward": sub_r,
        "policy_ms_per_step": direct["policy_ms_per_step"],
        "gateway_wall_s": round(gw_wall_s, 2),
        "standalone_wall_s": round(sub_wall_s, 2),
        "sensor_failures": 0,
        "swallowed_sensor_errors": 0,
        "node": platform.node().split(".")[0],
        "platform": f"{platform.system()}-{platform.machine()}",
    }
    atomic_write_json(out_dir / "v9_gateway_parity_report.json", report)
    if args.steps >= 8640 and args.stage9b_parity_out:
        atomic_write_json(pathlib.Path(args.stage9b_parity_out).resolve(), report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
