"""Build the Stage 3B causal leave-one-in Speed HPC sweep manifest."""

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

SWEEP_ID = "v3_stage3b_loi"
SWEEP_DIR = REPORTS_DIR / "sweeps" / SWEEP_ID


def _all_l_on(**overrides: Any) -> dict[str, Any]:
    """Return kwargs with all five L1-L5 Stage 3B levers enabled."""
    base: dict[str, Any] = {
        "enable_l1_pontryagin_preheat": True,
        "enable_l2_eod_coast": True,
        "enable_l3_200pa_duty_cycle": True,
        "enable_l4_outlier_p_and_admm": True,
        "enable_l5_safe_holiday": True,
    }
    base.update(overrides)
    return base


def build_stage3b_configs() -> list[dict[str, Any]]:
    """Return the 11 Stage 3B leave-one-in configs validated against V7/V6 signatures.

    Returns:
        List of config specification dictionaries.
    """
    valid_params = set(inspect.signature(SwitchedMPCV7Policy.__init__).parameters)
    valid_params |= set(inspect.signature(SwitchedMPCV6Policy.__init__).parameters)
    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("v7_00_v2_anchor", "V7 with L1..L5 False (V2 parity anchor)", {}),
        (
            "v7_01_L1_only",
            "L1 only: Pontryagin Graph-2R2C preheat + ObserverV3 load",
            {"enable_l1_pontryagin_preheat": True},
        ),
        (
            "v7_02_L2_only",
            "L2 only: EoD coast-down + boiler drain + ASHP cap fix",
            {"enable_l2_eod_coast": True},
        ),
        (
            "v7_03_L3_only",
            "L3 only: Strictly-200Pa regime-gated shallow duty-cycle",
            {"enable_l3_200pa_duty_cycle": True},
        ),
        (
            "v7_04_L4_only",
            "L4 only: Soft outlier P_static trim + symmetric ADMM",
            {"enable_l4_outlier_p_and_admm": True},
        ),
        (
            "v7_05_L5_only",
            "L5 only: 1/V Two-Stage holiday gate + freeze-guard m7",
            {"enable_l5_safe_holiday": True},
        ),
        (
            "v7_06_L1_L2",
            "L1 + L2 cumulative (Pontryagin preheat + EoD coast)",
            {
                "enable_l1_pontryagin_preheat": True,
                "enable_l2_eod_coast": True,
            },
        ),
        (
            "v7_07_L1_L2_L3",
            "L1 + L2 + L3 cumulative (+ 200Pa duty-cycle)",
            {
                "enable_l1_pontryagin_preheat": True,
                "enable_l2_eod_coast": True,
                "enable_l3_200pa_duty_cycle": True,
            },
        ),
        (
            "v7_08_L1_L2_L3_L4",
            "L1 + L2 + L3 + L4 cumulative (+ soft outlier P & ADMM)",
            {
                "enable_l1_pontryagin_preheat": True,
                "enable_l2_eod_coast": True,
                "enable_l3_200pa_duty_cycle": True,
                "enable_l4_outlier_p_and_admm": True,
            },
        ),
        ("v7_09_all_L1_L5", "All L1..L5 enabled (default knobs)", _all_l_on()),
        (
            "v7_10_all_L1_L5_tight",
            "All L1..L5 + lead_steps=0.0, eod_coast_horizon_h=1.5",
            _all_l_on(precond_safety_lead_steps=0.0, eod_coast_horizon_h=1.5),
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
    """Build and atomically save the Stage 3B manifest and task count file.

    Args:
        sweep_dir: Target sweep directory path.

    Returns:
        Written manifest dictionary.
    """
    scenarios = collect_dev_scenarios()
    configs = build_stage3b_configs()
    n_total = len(configs) * len(scenarios)
    manifest: dict[str, Any] = {
        "sweep_id": SWEEP_ID,
        "anchor_config_id": "v7_00_v2_anchor",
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
    """Entry point to generate the Stage 3B causal LOI sweep manifest."""
    manifest = build_manifest()
    regimes: dict[str, int] = {}
    for s in manifest["scenarios"]:
        reg = str(s["regime"])
        regimes[reg] = regimes.get(reg, 0) + 1
    print(
        f"Built {manifest['sweep_id']}: "
        f"{manifest['n_configs']} configs x {manifest['n_scenarios']} scenarios "
        f"= {manifest['n_total']} tasks | regimes={regimes}",
        flush=True,
    )


if __name__ == "__main__":
    main()
