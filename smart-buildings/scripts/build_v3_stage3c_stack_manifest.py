"""Build the Stage 3C clean-stack & knob exploration Speed HPC sweep manifest."""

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

SWEEP_ID = "v3_stage3c_stack"
SWEEP_DIR = REPORTS_DIR / "sweeps" / SWEEP_ID


def build_stage3c_stack_configs() -> list[dict[str, Any]]:
    """Return 16 Stage 3C clean-stack configs validated against V7/V6 signatures.

    Returns:
        List of config specification dictionaries.
    """
    valid_params = set(inspect.signature(SwitchedMPCV7Policy.__init__).parameters)
    valid_params |= set(inspect.signature(SwitchedMPCV6Policy.__init__).parameters)
    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("v7c_00_v2_anchor", "V7 parity anchor (all V3 flags False)", {}),
        (
            "v7c_01_L5_238K",
            "L5 1/V Two-Stage holiday with polar standby <238.15K (-35C)",
            {"enable_l5_safe_holiday": True},
        ),
        (
            "v7c_02_qcm_ff85",
            "Pure V2 EMA + 1-step-aligned Q_int step FF (warm=0.85, cold=0)",
            {"enable_l1_qcm_ff": True},
        ),
        (
            "v7c_03_qcm_ff100",
            "Pure V2 EMA + 1-step-aligned Q_int step FF (warm=1.00, cold=0)",
            {"enable_l1_qcm_ff": True, "qcm_ff_warm_gain": 1.0},
        ),
        (
            "v7c_04_decomp_coldsafe",
            "L1 explicit obs decomp with cold-heating solar-bleed gate",
            {"enable_l1_obs_decomp": True, "l1_decomp_cold_safe": True},
        ),
        (
            "v7c_05_decomp_cl268_lock1",
            "L1 cold-safe decomp + lock=5m + cold_lock <268.15K (-5C)",
            {
                "enable_l1_obs_decomp": True,
                "l1_decomp_cold_safe": True,
                "precond_arrival_lock_h": 0.085,
                "cold_lock_t_out_k": 268.15,
            },
        ),
        (
            "v7c_06_decomp_cl273_lock1",
            "L1 cold-safe decomp + lock=5m + cold_lock <273.15K (0C)",
            {
                "enable_l1_obs_decomp": True,
                "l1_decomp_cold_safe": True,
                "precond_arrival_lock_h": 0.085,
                "cold_lock_t_out_k": 273.15,
            },
        ),
        (
            "v7c_07_qcm_cl273_lock1",
            "L1 Q_int FF + lock=5m + cold_lock <273.15K (0C)",
            {
                "enable_l1_qcm_ff": True,
                "precond_arrival_lock_h": 0.085,
                "cold_lock_t_out_k": 273.15,
            },
        ),
        (
            "v7c_08_qcm_cl273_lock0",
            "L1 Q_int FF + lock=0m + cold_lock <273.15K (0C)",
            {
                "enable_l1_qcm_ff": True,
                "precond_arrival_lock_h": 0.0,
                "cold_lock_t_out_k": 273.15,
            },
        ),
        (
            "v7c_09_stack_decomp_L5",
            "Stack A: L1 cold-safe decomp + lock=5m/273K + L5(238K)",
            {
                "enable_l1_obs_decomp": True,
                "l1_decomp_cold_safe": True,
                "precond_arrival_lock_h": 0.085,
                "cold_lock_t_out_k": 273.15,
                "enable_l5_safe_holiday": True,
            },
        ),
        (
            "v7c_10_stack_qcm_L5",
            "Stack B: L1 Q_int FF + lock=5m/273K + L5(238K)",
            {
                "enable_l1_qcm_ff": True,
                "precond_arrival_lock_h": 0.085,
                "cold_lock_t_out_k": 273.15,
                "enable_l5_safe_holiday": True,
            },
        ),
        (
            "v7c_11_stack_qcm_L4_L5",
            "Stack B + L4 soft outlier P/ADMM",
            {
                "enable_l1_qcm_ff": True,
                "precond_arrival_lock_h": 0.085,
                "cold_lock_t_out_k": 273.15,
                "enable_l4_outlier_p_and_admm": True,
                "enable_l5_safe_holiday": True,
            },
        ),
        (
            "v7c_12_stack_decomp_L4_L5",
            "Stack A + L4 soft outlier P/ADMM",
            {
                "enable_l1_obs_decomp": True,
                "l1_decomp_cold_safe": True,
                "precond_arrival_lock_h": 0.085,
                "cold_lock_t_out_k": 273.15,
                "enable_l4_outlier_p_and_admm": True,
                "enable_l5_safe_holiday": True,
            },
        ),
        (
            "v7c_13_stack_qcm_mfloor08",
            "Stack B + tighter margin_floor_k=0.08K (hot cooling unlock)",
            {
                "enable_l1_qcm_ff": True,
                "precond_arrival_lock_h": 0.085,
                "cold_lock_t_out_k": 273.15,
                "enable_l5_safe_holiday": True,
                "margin_floor_k": 0.08,
            },
        ),
        (
            "v7c_14_stack_decomp_mfloor08",
            "Stack A + tighter margin_floor_k=0.08K (hot cooling unlock)",
            {
                "enable_l1_obs_decomp": True,
                "l1_decomp_cold_safe": True,
                "precond_arrival_lock_h": 0.085,
                "cold_lock_t_out_k": 273.15,
                "enable_l5_safe_holiday": True,
                "margin_floor_k": 0.08,
            },
        ),
        (
            "v7c_15_stack_decomp_lock0_buf25",
            "Stack A + lock=0m/273K + precond_buffer_h=0.25 + mfloor=0.08K",
            {
                "enable_l1_obs_decomp": True,
                "l1_decomp_cold_safe": True,
                "precond_arrival_lock_h": 0.0,
                "cold_lock_t_out_k": 273.15,
                "precond_buffer_h": 0.25,
                "enable_l5_safe_holiday": True,
                "margin_floor_k": 0.08,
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
    """Build and atomically save the Stage 3C manifest and task count.

    Args:
        sweep_dir: Target sweep directory path.

    Returns:
        Written manifest dictionary.
    """
    scenarios = collect_dev_scenarios()
    configs = build_stage3c_stack_configs()
    n_total = len(configs) * len(scenarios)
    manifest: dict[str, Any] = {
        "sweep_id": SWEEP_ID,
        "anchor_config_id": "v7c_00_v2_anchor",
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
    """Entry point to generate the Stage 3C stack sweep manifest."""
    manifest = build_manifest()
    print(
        f"Built {manifest['sweep_id']}: "
        f"{manifest['n_configs']} configs x {manifest['n_scenarios']} scenarios "
        f"= {manifest['n_total']} tasks",
        flush=True,
    )


if __name__ == "__main__":
    main()
