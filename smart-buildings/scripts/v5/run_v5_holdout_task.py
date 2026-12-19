"""Execute one locked Stage 5B dual-holdout task (`fresh_v5-24` or `conf/audit`)."""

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
import hashlib
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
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
from sb_ctrl_v3 import compute_v3_hash, get_v3_policy_registry
from sb_ctrl_v4 import compute_v4_hash
from sb_ctrl_v5 import compute_v5_hash, get_v5_policy_registry

REQUIRED_PROTOCOL = "v5_stage5b_preregistered_dual_oneshot"
ALLOWED_HOLDOUT_TIERS = {"fresh_holdout", "conf", "audit"}


def assert_stage5b_manifest_valid(
    manifest: dict[str, Any],
    repo_root: pathlib.Path = REPO_ROOT,
) -> None:
    """Validate Stage 5B protocol tag, locked code hashes, and fresh bank SHA-256.

    Args:
        manifest: Loaded Stage 5B manifest dictionary.
        repo_root: Repository root directory.
    """
    protocol = str(manifest.get("holdout_protocol", ""))
    assert protocol == REQUIRED_PROTOCOL, f"Unexpected holdout_protocol: {protocol!r}"

    assert compute_sb_ctrl_hash() == str(manifest["expected_v2_hash"]), "V2 hash drift"
    assert compute_v3_hash() == str(manifest["expected_v3_hash"]), "V3 hash drift"
    assert compute_v4_hash() == str(manifest["expected_v4_hash"]), "V4 hash drift"
    assert compute_v5_hash() == str(manifest["expected_v5_hash"]), "V5 hash drift"

    fb = manifest["fresh_bank"]
    folds_path = repo_root / str(fb["folds_csv_path"])
    sha_path = repo_root / str(fb["sha_json_path"])
    folds_sha = hashlib.sha256(folds_path.read_bytes()).hexdigest()
    assert folds_sha == str(fb["expected_folds_csv_sha256"]), (
        f"fresh folds CSV SHA drift: {folds_sha}"
    )
    sha_doc = json.loads(sha_path.read_text(encoding="utf-8"))
    assert sha_doc.get("bank_sha256") == str(fb["expected_bank_sha256"]), (
        "fresh bank SHA-256 drift"
    )

    for task in manifest["tasks"]:
        scen = task["scenario"]
        tier = str(scen["tier"])
        assert tier in ALLOWED_HOLDOUT_TIERS, (
            f"Non-holdout tier in Stage 5B: {scen['scenario_id']} ({tier})"
        )


def _resolve_policy(policy_key: str) -> tuple[type[Any], str]:
    """Resolve Stage 5B policy class and corresponding code hash.

    Args:
        policy_key: Policy identifier (`v9_bellman_defer_mpc` or
            `v7_graph_switched_mpc`).

    Returns:
        Tuple `(policy_class, active_code_hash)`.
    """
    v5_reg = get_v5_policy_registry()
    if policy_key in v5_reg:
        return v5_reg[policy_key], compute_v5_hash()
    v3_reg = get_v3_policy_registry()
    if policy_key in v3_reg:
        return v3_reg[policy_key], compute_v3_hash()
    raise KeyError(f"Unsupported Stage 5B policy key: {policy_key!r}")


def run_holdout_task(
    manifest_path: pathlib.Path,
    task_index: int,
    steps: int = 8640,
) -> dict[str, Any]:
    """Run or load cached rollout for one linear index in Stage 5B manifest.

    Args:
        manifest_path: Path to `reports/holdout/v5_stage5b/manifest.json`.
        task_index: Linear 0-based index into `manifest["tasks"]` (`0..80`).
        steps: Rollout horizon steps (only `8640` reads/writes persistent cache).

    Returns:
        Completed holdout rollout summary dictionary.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert_stage5b_manifest_valid(manifest, REPO_ROOT)

    tasks: list[dict[str, Any]] = manifest["tasks"]
    if task_index < 0 or task_index >= len(tasks):
        raise IndexError(f"task_index {task_index} out of range [0, {len(tasks)})")

    task = tasks[task_index]
    config_id = str(task["config_id"])
    scen = task["scenario"]
    cfg = manifest["configs"][config_id]
    policy_key = str(cfg["policy"])
    pol_kwargs = dict(cfg.get("policy_kwargs", {}))
    sid = str(scen["scenario_id"])
    bank = str(scen["bank"])

    policy_cls, active_hash = _resolve_policy(policy_key)
    assert active_hash == str(cfg["expected_code_hash"]), (
        f"Code hash drift for {config_id}: {active_hash} != {cfg['expected_code_hash']}"
    )

    cache_path = (
        manifest_path.parent
        / "cache"
        / bank
        / config_id
        / f"{sid.replace('/', '__')}.json"
    )
    if steps == 8640 and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("code_hash") == active_hash
            and cached.get("policy_kwargs") == pol_kwargs
            and cached.get("policy") == policy_key
            and cached.get("config_id") == config_id
            and int(cached.get("num_steps", 0)) == steps
        ):
            return cached

    res = run_rollout(
        policy_cls,
        REPO_ROOT / str(scen["scenario_dir"]),
        max_steps=steps,
        policy_kwargs=pol_kwargs,
        policy_label=policy_key,
    )
    occ_steps = int(res.get("occ_steps", 0))
    gt5k_steps = int(round(float(res["pct_occ_steps_gt5k"]) * occ_steps / 100.0))

    res["config_id"] = config_id
    res["role"] = str(cfg["role"])
    res["bank"] = bank
    res["tier"] = str(scen["tier"])
    res["station"] = str(scen["station"])
    res["gt5k_steps"] = gt5k_steps
    res["code_hash"] = active_hash
    res["v5_code_hash"] = compute_v5_hash()
    res["v4_code_hash"] = compute_v4_hash()
    res["v3_code_hash"] = compute_v3_hash()
    res["v2_code_hash"] = compute_sb_ctrl_hash()
    res["git_sha"] = get_git_revision()
    res["policy_kwargs"] = pol_kwargs

    if steps == 8640:
        atomic_write_json(cache_path, res)
    return res


def main() -> None:
    """CLI entry point for SLURM Stage 5B dual-holdout array execution."""
    parser = argparse.ArgumentParser(description="Run single Stage 5B holdout task.")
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
        f"[v5 holdout task {args.task_index}] {res['bank']} | {res['config_id']} | "
        f"{res['tier']} | {res['scenario_id']}: MAE={res['mae_vs_zero']:.6f} "
        f"(>5K={res['gt5k_steps']} [{res['pct_occ_steps_gt5k']:.3f}%], "
        f"wK={res['worst_occ_excursion_k']:.2f}, "
        f"pol={res['policy_ms_per_step']:.3f}ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
