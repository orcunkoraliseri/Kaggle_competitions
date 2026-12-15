"""Build the Stage 3C-2 final refinement Speed HPC sweep manifest (13 configs)."""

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

SWEEP_ID = "v3_stage3c2"
SWEEP_DIR = REPORTS_DIR / "sweeps" / SWEEP_ID


def build_stage3c2_configs() -> list[dict[str, Any]]:
    """Return 13 pre-registered Stage 3C-2 configs validated against V7/V6 signatures.

    Returns:
        List of config specification dictionaries.
    """
    valid_params = set(inspect.signature(SwitchedMPCV7Policy.__init__).parameters)
    valid_params |= set(inspect.signature(SwitchedMPCV6Policy.__init__).parameters)

    qff: dict[str, Any] = {
        "enable_l1_qcm_ff": True,
        "precond_arrival_lock_h": 0.085,
        "cold_lock_t_out_k": 273.15,
    }
    g100: dict[str, Any] = {**qff, "qcm_ff_warm_gain": 1.0}
    l5_raw: dict[str, Any] = {**g100, "enable_l5_safe_holiday": True}

    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("d00_anchor", "V2 parity anchor (all V3 flags False)", {}),
        ("d01_v7c07_replica", "Locked fallback F: exact v7c_07 replica", dict(qff)),
        ("d02_g100", "QFF + warm gain 1.00", dict(g100)),
        (
            "d03_g100_cool08",
            "d02 + cooling-only margin_floor_cool_k=0.08K",
            {**g100, "margin_floor_cool_k": 0.08},
        ),
        (
            "d04_g100_cool06",
            "d02 + cooling-only margin_floor_cool_k=0.06K (dose-response)",
            {**g100, "margin_floor_cool_k": 0.06},
        ),
        (
            "d05_g100_L5raw",
            "Reference unlatched L5 (not promotable; cost-of-gating control)",
            dict(l5_raw),
        ),
        (
            "d06_g100_L5latch238",
            "d05 + day-latched cold guard <238.15K (-35C)",
            {**l5_raw, "l5_cold_latch_k": 238.15},
        ),
        (
            "d07_g100_L5latch253",
            "d05 + day-latched cold guard <253.15K (-20C)",
            {**l5_raw, "l5_cold_latch_k": 253.15},
        ),
        (
            "d08_g100_L5s2_253",
            "d05 + cold latch <253.15K with Stage-2-only warm standby",
            {**l5_raw, "l5_cold_latch_k": 253.15, "l5_cold_stage2_only": True},
        ),
        (
            "d09_stackA",
            "Full conservative stack: d07 + margin_floor_cool_k=0.08K",
            {**l5_raw, "l5_cold_latch_k": 253.15, "margin_floor_cool_k": 0.08},
        ),
        (
            "d10_stackB",
            "Full minimal-latch stack: d06 + margin_floor_cool_k=0.08K",
            {**l5_raw, "l5_cold_latch_k": 238.15, "margin_floor_cool_k": 0.08},
        ),
        (
            "d11_g100_cl278",
            "Diagnostic only: d02 + cold_lock_t_out_k=278.15K (5C)",
            {**g100, "cold_lock_t_out_k": 278.15},
        ),
        (
            "d12_g115",
            "Diagnostic only: QFF + qcm_ff_warm_gain=1.15",
            {**qff, "qcm_ff_warm_gain": 1.15},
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
    """Build and atomically save the Stage 3C-2 manifest and task count.

    Args:
        sweep_dir: Target sweep directory path.

    Returns:
        Written manifest dictionary.
    """
    scenarios = collect_dev_scenarios()
    configs = build_stage3c2_configs()
    n_total = len(configs) * len(scenarios)
    manifest: dict[str, Any] = {
        "sweep_id": SWEEP_ID,
        "anchor_config_id": "d00_anchor",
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
    """Entry point to generate the Stage 3C-2 sweep manifest."""
    manifest = build_manifest()
    print(
        f"Built {manifest['sweep_id']}: "
        f"{manifest['n_configs']} configs x {manifest['n_scenarios']} scenarios "
        f"= {manifest['n_total']} tasks (hash={manifest['expected_code_hash']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
