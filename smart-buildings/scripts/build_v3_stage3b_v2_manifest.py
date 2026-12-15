"""Build the Stage 3B-v2 surgical ablation Speed HPC sweep manifest."""

from __future__ import annotations

import inspect
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
SCRIPTS_DIR = (REPO_ROOT / "scripts").resolve()
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v3_night1_manifest import collect_dev_scenarios
from sb_ctrl.experiment import atomic_write_json
from sb_ctrl.io import REPORTS_DIR
from sb_ctrl.policies.switched_mpc import SwitchedMPCV6Policy
from sb_ctrl_v3 import SwitchedMPCV7Policy, compute_v3_hash

SWEEP_ID = "v3_stage3b_v2"
SWEEP_DIR = REPORTS_DIR / "sweeps" / SWEEP_ID


def build_stage3b_v2_configs() -> list[dict[str, Any]]:
    """Return 10 Stage 3B-v2 configs validated against V7/V6 signatures.

    Returns:
        List of config specification dictionaries.
    """
    valid_params = set(inspect.signature(SwitchedMPCV7Policy.__init__).parameters)
    valid_params |= set(inspect.signature(SwitchedMPCV6Policy.__init__).parameters)
    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("v7b_00_v2_anchor", "V7 parity anchor (all V3 flags False)", {}),
        (
            "v7b_01_L5_fixed",
            "L5 fixed: 1/V Two-Stage + polar t_out<263.15 guard",
            {"enable_l5_safe_holiday": True},
        ),
        (
            "v7b_02_L1_obs_only",
            "L1 obs only: zero-bias UA+q_int+h6 graph, V2 wakeup",
            {"enable_l1_obs_decomp": True},
        ),
        (
            "v7b_03_L1_wake_only",
            "L1 wake only: V2-bounded Pontryagin Bang-On on V2 obs",
            {"enable_l1_pontryagin_wake": True},
        ),
        (
            "v7b_04_L1_both",
            "L1 both: zero-bias obs decomp + V2-bounded Bang-On wake",
            {"enable_l1_obs_decomp": True, "enable_l1_pontryagin_wake": True},
        ),
        (
            "v7b_05_L1_lock1step",
            "L1 obs + 1-step (5 min) arrival lock instead of 15 min",
            {"enable_l1_obs_decomp": True, "precond_arrival_lock_h": 0.085},
        ),
        (
            "v7b_06_L2_eod_only",
            "L2 clean EoD coast-down (ALL-OFF vs trim in last 25m)",
            {"enable_l2_eod_coast": True},
        ),
        (
            "v7b_07_L4_L5",
            "L4 soft outlier P/ADMM + L5 polar-guarded holiday",
            {"enable_l4_outlier_p_and_admm": True, "enable_l5_safe_holiday": True},
        ),
        (
            "v7b_08_L1obs_L2eod_L4_L5",
            "L1 obs + clean L2 EoD + L4 + L5 (without Bang-On wake)",
            {
                "enable_l1_obs_decomp": True,
                "enable_l2_eod_coast": True,
                "enable_l4_outlier_p_and_admm": True,
                "enable_l5_safe_holiday": True,
            },
        ),
        (
            "v7b_09_full_v7b",
            "Full Stage 3B-v2: L1 obs+wake + L2 EoD + L4 + L5",
            {
                "enable_l1_obs_decomp": True,
                "enable_l1_pontryagin_wake": True,
                "enable_l2_eod_coast": True,
                "enable_l4_outlier_p_and_admm": True,
                "enable_l5_safe_holiday": True,
            },
        ),
    ]

    configs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for cid, desc, kwargs in specs:
        assert cid not in seen_ids, f"Duplicate config_id {cid}"
        seen_ids.add(cid)
        bad = sorted(set(kwargs) - valid_params)
        assert not bad, f"Invalid SwitchedMPCV7Policy kwargs in {cid}: {bad}"
        configs.append(
            {
                "config_id": cid,
                "policy": "v7_graph_switched_mpc",
                "description": desc,
                "policy_kwargs": dict(kwargs),
            }
        )
    return configs


def build_manifest(sweep_dir: pathlib.Path = SWEEP_DIR) -> dict[str, Any]:
    """Build and atomically save the Stage 3B-v2 manifest and task count.

    Args:
        sweep_dir: Target sweep directory path.

    Returns:
        Written manifest dictionary.
    """
    scenarios = collect_dev_scenarios()
    configs = build_stage3b_v2_configs()
    n_total = len(configs) * len(scenarios)
    manifest: dict[str, Any] = {
        "sweep_id": SWEEP_ID,
        "anchor_config_id": "v7b_00_v2_anchor",
        "expected_code_hash": compute_v3_hash(),
        "n_configs": len(configs),
        "n_scenarios": len(scenarios),
        "n_total": n_total,
        "configs": configs,
        "scenarios": scenarios,
    }
    sweep_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(sweep_dir / "manifest.json", manifest)
    tmp_cnt = sweep_dir / "task_count.txt.tmp"
    tmp_cnt.write_text(f"{n_total}\n", encoding="utf-8")
    tmp_cnt.replace(sweep_dir / "task_count.txt")
    return manifest


def main() -> None:
    """Entry point to generate the Stage 3B-v2 sweep manifest."""
    manifest = build_manifest()
    print(
        f"Built {manifest['sweep_id']}: "
        f"{manifest['n_configs']} configs x {manifest['n_scenarios']} scenarios "
        f"= {manifest['n_total']} tasks",
        flush=True,
    )


if __name__ == "__main__":
    main()
