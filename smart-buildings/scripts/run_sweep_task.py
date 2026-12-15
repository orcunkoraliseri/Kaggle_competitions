"""Execute a single `(config_idx x scenario_idx)` task from a sweep manifest."""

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
from sb_ctrl.experiment import atomic_write_json, compute_sb_ctrl_hash, get_git_revision
from sb_ctrl.io import configure_runtime_caches, ensure_simulator_paths
from sb_ctrl.policies import get_policy_registry
from sb_ctrl_v3 import compute_v3_hash, get_v3_policy_registry

FORBIDDEN_TIERS = {"conf", "audit"}
FORBIDDEN_PREFIXES = ("building_train_1", "building_train_4", "building_train_7")


def assert_manifest_safe(scenarios: list[dict[str, Any]]) -> None:
    """Assert loaded manifest scenarios contain zero holdouts or duplicates.

    Args:
        scenarios: Scenario list from the sweep manifest.
    """
    seen: set[str] = set()
    for s in scenarios:
        sid = str(s["scenario_id"])
        tier = str(s["tier"])
        assert sid not in seen, f"Duplicate scenario {sid}"
        seen.add(sid)
        assert not bool(s.get("is_locked", False)), f"Locked scenario: {sid}"
        assert tier not in FORBIDDEN_TIERS, f"Holdout tier not allowed: {sid}"
        assert "building_audit_" not in sid, f"Audit scenario not allowed: {sid}"
        for pref in FORBIDDEN_PREFIXES:
            assert not sid.startswith(f"{pref}/"), f"Conf scenario not allowed: {sid}"


def _resolve_policy_class(policy_key: str) -> type[Any]:
    reg = get_policy_registry()
    if policy_key in reg:
        return reg[policy_key]
    v3_reg = get_v3_policy_registry()
    if policy_key in v3_reg:
        return v3_reg[policy_key]
    ensure_simulator_paths()
    from smart_buildings import evaluate

    if policy_key in evaluate.POLICY_MAP:
        return evaluate.POLICY_MAP[policy_key]
    raise KeyError(f"Unknown policy {policy_key!r}")


def _compute_policy_code_hash(policy_key: str) -> str:
    if policy_key in get_v3_policy_registry():
        return compute_v3_hash()
    return compute_sb_ctrl_hash()


def run_task(
    manifest_path: pathlib.Path,
    task_index: int,
    steps: int = 8640,
) -> dict[str, Any]:
    """Run or load cached rollout for one linear index in the sweep manifest.

    Args:
        manifest_path: Path to `manifest.json`.
        task_index: Linear 0-based index (`cfg_idx * n_scenarios + scen_idx`).
        steps: Rollout horizon steps (only `8640` reads/writes persistent cache).

    Returns:
        Completed rollout summary dictionary for the `(config, scenario)` pair.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    configs: list[dict[str, Any]] = manifest["configs"]
    scenarios: list[dict[str, Any]] = manifest["scenarios"]
    assert_manifest_safe(scenarios)

    n_total = len(configs) * len(scenarios)
    if task_index < 0 or task_index >= n_total:
        raise IndexError(f"task_index {task_index} out of range [0, {n_total})")

    cfg_idx = task_index // len(scenarios)
    scen_idx = task_index % len(scenarios)
    cfg = configs[cfg_idx]
    scen = scenarios[scen_idx]

    config_id = str(cfg["config_id"])
    policy_key = str(cfg["policy"])
    pol_kwargs = dict(cfg.get("policy_kwargs", {}))
    sid = str(scen["scenario_id"])
    cache_path = (
        manifest_path.parent / "cache" / config_id / f"{sid.replace('/', '__')}.json"
    )
    cur_hash = _compute_policy_code_hash(policy_key)

    if steps == 8640 and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("code_hash") == cur_hash
            and cached.get("policy_kwargs") == pol_kwargs
            and cached.get("policy") == policy_key
            and cached.get("config_id") == config_id
        ):
            return cached

    policy_cls = _resolve_policy_class(policy_key)
    res = run_rollout(
        policy_cls,
        REPO_ROOT / str(scen["scenario_dir"]),
        max_steps=steps,
        policy_kwargs=pol_kwargs,
        policy_label=policy_key,
    )
    res["config_id"] = config_id
    res["regime"] = str(scen["regime"])
    res["tier"] = str(scen["tier"])
    res["station"] = str(scen["station"])
    res["code_hash"] = cur_hash
    res["git_sha"] = get_git_revision()
    res["policy_kwargs"] = pol_kwargs

    if steps == 8640:
        atomic_write_json(cache_path, res)
    return res


def main() -> None:
    """CLI entry point for SLURM sweep array execution."""
    parser = argparse.ArgumentParser(description="Run single sweep task.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8640)
    args = parser.parse_args()

    configure_runtime_caches()
    ensure_simulator_paths()
    res = run_task(pathlib.Path(args.manifest), args.task_index, steps=args.steps)
    print(
        f"[task {args.task_index}] {res['config_id']} | {res['scenario_id']}: "
        f"MAE={res['mae_vs_zero']:.5f} (>5K={res['pct_occ_steps_gt5k']:.2f}%, "
        f"wK={res['worst_occ_excursion_k']:.2f}, "
        f"pol={res['policy_ms_per_step']:.3f}ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
