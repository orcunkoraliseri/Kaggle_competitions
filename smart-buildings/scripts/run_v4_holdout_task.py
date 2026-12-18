"""Execute one locked Stage 4D one-shot holdout task (`config x holdout_scenario`)."""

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
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.env_utils import run_rollout
from sb_ctrl.experiment import (
    atomic_write_json,
    compute_sb_ctrl_hash,
    get_git_revision,
)
from sb_ctrl.io import configure_runtime_caches, ensure_simulator_paths
from sb_ctrl_v3 import compute_v3_hash
from sb_ctrl_v4 import compute_v4_hash, get_v4_policy_registry

REQUIRED_PROTOCOL = "v4_stage4d_preregistered_oneshot"
ALLOWED_HOLDOUT_TIERS = {"conf", "audit"}


def assert_holdout_manifest_valid(manifest: dict[str, Any]) -> None:
    """Validate Stage 4D holdout protocol tag, locked code hashes, and scenario tiers.

    Args:
        manifest: Loaded Stage 4D holdout manifest dictionary.
    """
    protocol = str(manifest.get("holdout_protocol", ""))
    assert protocol == REQUIRED_PROTOCOL, f"Unexpected holdout_protocol: {protocol!r}"

    cur_v2 = compute_sb_ctrl_hash()
    cur_v3 = compute_v3_hash()
    cur_v4 = compute_v4_hash()
    exp_v2 = str(manifest["expected_v2_hash"])
    exp_v3 = str(manifest["expected_v3_hash"])
    exp_v4 = str(manifest["expected_v4_hash"])
    assert cur_v2 == exp_v2, f"V2 hash mismatch: {cur_v2} != {exp_v2}"
    assert cur_v3 == exp_v3, f"V3 hash mismatch: {cur_v3} != {exp_v3}"
    assert cur_v4 == exp_v4, f"V4 hash mismatch: {cur_v4} != {exp_v4}"

    scenarios: list[dict[str, Any]] = manifest["scenarios"]
    seen: set[str] = set()
    for scen in scenarios:
        sid = str(scen["scenario_id"])
        tier = str(scen["tier"])
        assert sid not in seen, f"Duplicate holdout scenario: {sid}"
        seen.add(sid)
        assert tier in ALLOWED_HOLDOUT_TIERS, f"Non-holdout tier in Stage 4D: {sid}"


def run_holdout_task(
    manifest_path: pathlib.Path,
    task_index: int,
    steps: int = 8640,
) -> dict[str, Any]:
    """Run or load cached rollout for one linear index in the Stage 4D holdout manifest.

    Args:
        manifest_path: Path to `reports/holdout/v4_stage4d/manifest.json`.
        task_index: Linear 0-based index (`cfg_idx * n_scenarios + scen_idx`).
        steps: Rollout horizon steps (only `8640` reads/writes persistent cache).

    Returns:
        Completed holdout rollout summary dictionary for the `(config, scenario)` pair.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert_holdout_manifest_valid(manifest)

    configs: list[dict[str, Any]] = manifest["configs"]
    scenarios: list[dict[str, Any]] = manifest["scenarios"]
    n_total = len(configs) * len(scenarios)
    if task_index < 0 or task_index >= n_total:
        raise IndexError(f"task_index {task_index} out of range [0, {n_total})")

    cfg = configs[task_index // len(scenarios)]
    scen = scenarios[task_index % len(scenarios)]

    config_id = str(cfg["config_id"])
    policy_key = str(cfg["policy"])
    pol_kwargs = dict(cfg.get("policy_kwargs", {}))
    sid = str(scen["scenario_id"])
    cur_v4 = compute_v4_hash()

    v4_reg = get_v4_policy_registry()
    if policy_key not in v4_reg:
        raise KeyError(f"Stage 4D expects a registered V4 policy, got {policy_key!r}")

    cache_path = (
        manifest_path.parent / "cache" / config_id / f"{sid.replace('/', '__')}.json"
    )
    if steps == 8640 and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("code_hash") == cur_v4
            and cached.get("policy_kwargs") == pol_kwargs
            and cached.get("policy") == policy_key
            and cached.get("config_id") == config_id
        ):
            return cached

    res = run_rollout(
        v4_reg[policy_key],
        REPO_ROOT / str(scen["scenario_dir"]),
        max_steps=steps,
        policy_kwargs=pol_kwargs,
        policy_label=policy_key,
    )
    res["config_id"] = config_id
    res["role"] = str(cfg["role"])
    res["tier"] = str(scen["tier"])
    res["station"] = str(scen["station"])
    res["code_hash"] = cur_v4
    res["v3_code_hash"] = compute_v3_hash()
    res["v2_code_hash"] = compute_sb_ctrl_hash()
    res["git_sha"] = get_git_revision()
    res["policy_kwargs"] = pol_kwargs

    if steps == 8640:
        atomic_write_json(cache_path, res)
    return res


def main() -> None:
    """CLI entry point for SLURM Stage 4D holdout array execution."""
    parser = argparse.ArgumentParser(description="Run single Stage 4D holdout task.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8640)
    args = parser.parse_args()

    configure_runtime_caches()
    ensure_simulator_paths()
    res = run_holdout_task(
        pathlib.Path(args.manifest),
        args.task_index,
        steps=args.steps,
    )
    print(
        f"[v4 holdout task {args.task_index}] {res['config_id']} | {res['tier']} | "
        f"{res['scenario_id']}: MAE={res['mae_vs_zero']:.6f} "
        f"(>5K={res['pct_occ_steps_gt5k']:.3f}%, "
        f"wK={res['worst_occ_excursion_k']:.2f}, "
        f"pol={res['policy_ms_per_step']:.3f}ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
