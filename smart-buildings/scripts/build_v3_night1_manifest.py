"""Build the Stage 3C Night-1 exact V2 kwarg ablation sweep manifest."""

from __future__ import annotations

import inspect
import json
import pathlib
import sys
from typing import Any

import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.cv import FOLDS_PATH, load_folds
from sb_ctrl.experiment import atomic_write_json, compute_sb_ctrl_hash
from sb_ctrl.io import REPORTS_DIR
from sb_ctrl.policies.switched_mpc import SwitchedMPCV6Policy

SWEEP_ID = "v3_night1_v2_kwargs"
SWEEP_DIR = REPORTS_DIR / "sweeps" / SWEEP_ID
FORBIDDEN_TIERS = {"conf", "audit"}
FORBIDDEN_PREFIXES = ("building_train_1", "building_train_4", "building_train_7")


def classify_regime(scenario_id: str, tier: str, station: str) -> str:
    """Assign each unlocked dev scenario to one of the four balanced regimes.

    Args:
        scenario_id: Canonical `<building>/<weather>` scenario identifier.
        tier: Split tier (`tune`, `train_proc`, or `v2_stress`).
        station: Weather station string from the fold table.

    Returns:
        One of `hot_cooling`, `mild_shoulder`, `cold_boiler`, or `ashp_ood`.
    """
    if scenario_id in {
        "v2_stress/v2_ashp_fairbanks",
        "v2_stress/v2_ashp_atlanta",
        "v2_stress/v2_light_steel_minn",
    }:
        return "ashp_ood"
    if scenario_id in {
        "proc_shift/b8_phoenix_p8k",
        "v2_stress/v2_hot_riyadh_p10k",
    } or station in {"phoenix", "singapore"}:
        return "hot_cooling"
    if (
        scenario_id == "v2_stress/v2_shift_sched_0820"
        or station in {"atlanta", "denver"}
    ):
        return "mild_shoulder"
    if "fairbanks" in station or "fairbanks" in scenario_id:
        return "cold_boiler"
    raise ValueError(
        f"Unclassified scenario regime: id={scenario_id!r}, "
        f"tier={tier!r}, station={station!r}"
    )


def assert_dev_only_scenarios(scenarios: list[dict[str, Any]]) -> None:
    """Assert strict zero-leakage and uniqueness across unlocked dev scenarios.

    Args:
        scenarios: List of scenario metadata dictionaries to validate.
    """
    assert len(scenarios) == 29, f"Expected 29 dev scenarios, got {len(scenarios)}"
    seen: set[str] = set()
    for s in scenarios:
        sid = str(s["scenario_id"])
        tier = str(s["tier"])
        assert sid not in seen, f"Duplicate scenario_id {sid}"
        seen.add(sid)
        assert not bool(s.get("is_locked", False)), f"Locked scenario in dev: {sid}"
        assert tier not in FORBIDDEN_TIERS, f"Forbidden holdout tier in dev: {sid}"
        assert "building_audit_" not in sid, f"Audit scenario leaked: {sid}"
        for pref in FORBIDDEN_PREFIXES:
            assert not sid.startswith(f"{pref}/"), f"Conf scenario leaked: {sid}"


def collect_dev_scenarios() -> list[dict[str, Any]]:
    """Collect the 29 unlocked dev scenarios across tune, train_proc, and v2_stress.

    Returns:
        Sorted list of 29 dev scenario metadata dictionaries.
    """
    folds = load_folds(FOLDS_PATH, include_locked=False)
    tune_df = folds[folds["tier"] == "tune"].copy()
    proc_df = pd.read_csv(REPORTS_DIR / "train_proc_folds.csv")
    stress_df = pd.read_csv(REPORTS_DIR / "v2_stress_folds.csv")
    combined = pd.concat([tune_df, proc_df, stress_df], ignore_index=True)

    scenarios: list[dict[str, Any]] = []
    for _, row in combined.iterrows():
        sid = str(row["scenario_id"])
        tier = str(row["tier"])
        station = str(row["station"])
        scenarios.append(
            {
                "scenario_id": sid,
                "tier": tier,
                "building": str(row["building"]),
                "weather": str(row["weather"]),
                "station": station,
                "regime": classify_regime(sid, tier, station),
                "scenario_dir": str(row["scenario_dir"]),
                "is_locked": bool(row.get("is_locked", False)),
            }
        )
    assert_dev_only_scenarios(scenarios)
    return scenarios


def build_night1_configs() -> list[dict[str, Any]]:
    """Return the 21 zero-code `v6_switched_mpc` Night-1 ablation configs.

    Returns:
        List of validated config specification dictionaries.
    """
    raw_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("c00_v2_anchor", "Locked V2 baseline CRN anchor", {}),
        ("c01_elec_085", "elec_weight_scale=0.85", {"elec_weight_scale": 0.85}),
        ("c02_elec_100", "elec_weight_scale=1.0", {"elec_weight_scale": 1.0}),
        ("c03_gas_080", "gas_weight_scale=0.80", {"gas_weight_scale": 0.80}),
        ("c04_gas_100", "gas_weight_scale=1.0", {"gas_weight_scale": 1.0}),
        ("c05_rec_080", "recovery_weight_scale=0.80", {"recovery_weight_scale": 0.80}),
        ("c06_rec_100", "recovery_weight_scale=1.0", {"recovery_weight_scale": 1.0}),
        ("c07_mfloor_004", "margin_floor_k=0.04", {"margin_floor_k": 0.04}),
        ("c08_mfloor_008", "margin_floor_k=0.08", {"margin_floor_k": 0.08}),
        ("c09_mfloor_018", "margin_floor_k=0.18", {"margin_floor_k": 0.18}),
        ("c10_ksig_045", "k_sigma_margin=0.45", {"k_sigma_margin": 0.45}),
        ("c11_ksig_085", "k_sigma_margin=0.85", {"k_sigma_margin": 0.85}),
        ("c12_pexp_140", "precond_convex_exp=1.4", {"precond_convex_exp": 1.4}),
        ("c13_pexp_240", "precond_convex_exp=2.4", {"precond_convex_exp": 2.4}),
        ("c14_pslack_070", "precond_init_slack=0.70", {"precond_init_slack": 0.70}),
        (
            "c15_plock_000",
            "precond_arrival_lock_h=0.0",
            {"precond_arrival_lock_h": 0.0},
        ),
        (
            "c16_pbuf_lock_000",
            "precond_buffer_h=0.0 & precond_arrival_lock_h=0.0",
            {"precond_buffer_h": 0.0, "precond_arrival_lock_h": 0.0},
        ),
        ("c17_hstep_12", "horizon_steps=12", {"horizon_steps": 12}),
        ("c18_admm_3", "admm_refresh_steps=3", {"admm_refresh_steps": 3}),
        (
            "c19_all_weights_100",
            "All weight scales=1.0",
            {
                "elec_weight_scale": 1.0,
                "gas_weight_scale": 1.0,
                "recovery_weight_scale": 1.0,
            },
        ),
        (
            "c20_pulse_negctrl",
            "enable_pulse_coast=True (neg ctrl)",
            {"enable_pulse_coast": True},
        ),
    ]

    valid_params = set(inspect.signature(SwitchedMPCV6Policy.__init__).parameters)
    valid_params -= {"self", "building_meta_data", "action_spec"}
    configs: list[dict[str, Any]] = []
    for cid, desc, kwargs in raw_specs:
        bad_keys = sorted(set(kwargs) - valid_params)
        assert not bad_keys, f"Invalid kwargs for {cid}: {bad_keys}"
        configs.append(
            {
                "config_id": cid,
                "policy": "v6_switched_mpc",
                "description": desc,
                "policy_kwargs": dict(kwargs),
            }
        )
    return configs


def build_manifest(sweep_dir: pathlib.Path = SWEEP_DIR) -> dict[str, Any]:
    """Build and atomically save the Night-1 manifest and task count file.

    Args:
        sweep_dir: Target sweep directory path.

    Returns:
        The written manifest dictionary.
    """
    scenarios = collect_dev_scenarios()
    configs = build_night1_configs()
    n_total = len(configs) * len(scenarios)
    manifest: dict[str, Any] = {
        "sweep_id": SWEEP_ID,
        "anchor_config_id": "c00_v2_anchor",
        "expected_code_hash": compute_sb_ctrl_hash(),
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
    """Entry point to generate the Stage 3C Night-1 sweep manifest."""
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
