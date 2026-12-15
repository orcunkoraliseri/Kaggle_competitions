"""Unit tests for Speed HPC CPU quota enforcement and Night-1 sweep scripts."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = (REPO_ROOT / "scripts").resolve()
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_v3_night1_manifest import build_manifest
from summarize_sweep import summarize_manifest

CPU_CAP_SH = REPO_ROOT / "scripts" / "speed" / "_cpu_cap.sh"


def _run_parse_squeue(mock_lines: str) -> int:
    cmd = f'source "{CPU_CAP_SH}" && parse_squeue_peak_cpus'
    proc = subprocess.run(
        ["bash", "-c", cmd],
        input=mock_lines,
        text=True,
        capture_output=True,
        check=True,
    )
    return int(proc.stdout.strip())


def _run_safe_cap(
    n_tasks: int, req_max: int, reserve: int, used: int
) -> tuple[int, str]:
    cmd = (
        f'source "{CPU_CAP_SH}" && '
        f"compute_safe_array_cap {n_tasks} {req_max} {reserve} {used}"
    )
    proc = subprocess.run(["bash", "-c", cmd], text=True, capture_output=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def test_cpu_cap_fixtures() -> None:
    """Verify POSIX awk SLURM parser and gather-reserve CAP bounds across 8 fixtures."""
    assert _run_parse_squeue("") == 0
    assert _run_parse_squeue("999|R|4\n") == 4
    assert _run_parse_squeue("100_[0-14%15]|PD|1\n") == 15
    assert _run_parse_squeue("100_0|R|1\n100_[1-492%28]|PD|1\n") == 28
    assert _run_parse_squeue("200_[0-5,8,10-12]|PD|1\n") == 10
    assert _run_parse_squeue("300|PD|4\n100_[0-27%28]|PD|1\n") == 32
    assert _run_parse_squeue("100_0|R|1\n100_[1-5%28]|PD|1\n") == 6

    rc, out = _run_safe_cap(609, 28, 1, 0)
    assert rc == 0 and out == "28", (rc, out)

    rc, out = _run_safe_cap(609, 28, 1, 30)
    assert rc == 0 and out == "1", (rc, out)

    rc, out = _run_safe_cap(609, 28, 1, 31)
    assert rc != 0 and "Refusing" in out, (rc, out)

    rc, out = _run_safe_cap(609, 28, 1, 32)
    assert rc != 0 and "Refusing" in out, (rc, out)


def test_night1_manifest() -> None:
    """Verify Night-1 manifest builds 21 x 29 = 609 valid, zero-leakage dev tasks."""
    with tempfile.TemporaryDirectory() as td:
        sdir = pathlib.Path(td)
        m = build_manifest(sweep_dir=sdir)
        assert m["n_configs"] == 21
        assert m["n_scenarios"] == 29
        assert m["n_total"] == 609
        assert (sdir / "task_count.txt").read_text(encoding="utf-8").strip() == "609"
        sids = {s["scenario_id"] for s in m["scenarios"]}
        assert all(not sid.startswith("building_train_1/") for sid in sids)
        assert all(not sid.startswith("building_audit_") for sid in sids)


def _make_ep(
    cfg_id: str,
    kw: dict[str, object],
    scen: dict[str, str],
    mae: float,
    *,
    c_term: float = 0.004,
    e_term: float = 0.002,
    gt5k: float = 0.0,
    worst_k: float = 1.0,
    pol_ms: float = 1.2,
) -> dict[str, object]:
    return {
        "config_id": cfg_id,
        "policy": "v6_switched_mpc",
        "policy_kwargs": kw,
        "scenario_id": scen["scenario_id"],
        "regime": scen["regime"],
        "tier": scen["tier"],
        "station": scen["station"],
        "code_hash": "2992711848bcfa11",
        "mae_vs_zero": mae,
        "mean_c_term": c_term,
        "mean_e_term": e_term,
        "unocc_energy_share": 0.20,
        "unocc_carbon_share": 0.20,
        "pct_occ_steps_gt5k": gt5k,
        "worst_occ_excursion_k": worst_k,
        "mean_norm_regret_by_hour": {"06_09": 0.01},
        "policy_ms_per_step": pol_ms,
        "projected_259200_h": 6.5,
    }


def test_summarize_gates() -> None:
    """Verify climate-balanced ranking and all 5 fail-closed gate rejections."""
    scenarios = [
        {
            "scenario_id": "building_train_2/phoenix_6",
            "regime": "hot_cooling",
            "tier": "tune",
            "station": "phoenix",
        },
        {
            "scenario_id": "building_train_5/singapore_4",
            "regime": "hot_cooling",
            "tier": "tune",
            "station": "singapore",
        },
        {
            "scenario_id": "building_train_8/atlanta_1",
            "regime": "mild_shoulder",
            "tier": "tune",
            "station": "atlanta",
        },
        {
            "scenario_id": "building_train_5/denver_3",
            "regime": "mild_shoulder",
            "tier": "tune",
            "station": "denver",
        },
        {
            "scenario_id": "building_train_2/fairbanks_2",
            "regime": "cold_boiler",
            "tier": "tune",
            "station": "fairbanks",
        },
        {
            "scenario_id": "v2_stress/v2_ashp_atlanta",
            "regime": "ashp_ood",
            "tier": "v2_stress",
            "station": "atlanta_ashp",
        },
    ]
    configs = [
        {"config_id": "c0_anchor", "policy": "v6_switched_mpc", "policy_kwargs": {}},
        {
            "config_id": "c1_pass",
            "policy": "v6_switched_mpc",
            "policy_kwargs": {"gas_weight_scale": 0.9},
        },
        {
            "config_id": "c2_hotce",
            "policy": "v6_switched_mpc",
            "policy_kwargs": {"elec_weight_scale": 0.5},
        },
        {
            "config_id": "c3_gt5k",
            "policy": "v6_switched_mpc",
            "policy_kwargs": {"margin_floor_k": 0.01},
        },
        {
            "config_id": "c4_worstk",
            "policy": "v6_switched_mpc",
            "policy_kwargs": {"margin_floor_k": 0.02},
        },
        {
            "config_id": "c5_slow",
            "policy": "v6_switched_mpc",
            "policy_kwargs": {"horizon_steps": 99},
        },
    ]
    with tempfile.TemporaryDirectory() as td:
        sdir = pathlib.Path(td)
        manifest = {
            "sweep_id": "test_sweep",
            "anchor_config_id": "c0_anchor",
            "configs": configs,
            "scenarios": scenarios,
        }
        (sdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        for cfg in configs:
            cid = str(cfg["config_id"])
            cdir = sdir / "cache" / cid
            cdir.mkdir(parents=True, exist_ok=True)
            for s in scenarios:
                mae = 0.010 if cid == "c0_anchor" else 0.0095
                kw_ep: dict[str, object] = {}
                if cid == "c2_hotce" and s["regime"] == "hot_cooling":
                    kw_ep["c_term"] = 0.0045
                if cid == "c3_gt5k" and s["station"] == "fairbanks":
                    kw_ep["gt5k"] = 0.05
                if cid == "c4_worstk" and s["station"] == "denver":
                    kw_ep["worst_k"] = 1.65
                if cid == "c5_slow":
                    kw_ep["pol_ms"] = 5.5
                ep = _make_ep(
                    cid,
                    dict(cfg["policy_kwargs"]),
                    s,
                    mae,
                    **kw_ep,  # type: ignore[arg-type]
                )
                ep_path = cdir / f"{s['scenario_id'].replace('/', '__')}.json"
                ep_path.write_text(json.dumps(ep), encoding="utf-8")

        summary = summarize_manifest(
            sdir / "manifest.json", rollout_dir=sdir / "none", strict=True
        )
        status_by_id = {r["config_id"]: r["status"] for r in summary["rows"]}
        assert status_by_id["c1_pass"] == "PASS", status_by_id
        assert "HOT_CE_REGRESS" in status_by_id["c2_hotce"], status_by_id
        assert "NEW_GT5K" in status_by_id["c3_gt5k"], status_by_id
        assert "WORSTK_TAIL" in status_by_id["c4_worstk"], status_by_id
        assert "LATENCY" in status_by_id["c5_slow"], status_by_id


def main() -> None:
    """Run all harness unit tests."""
    test_cpu_cap_fixtures()
    test_night1_manifest()
    test_summarize_gates()
    print("SPEED SWEEP HARNESS TESTS: 3/3 PASS")


if __name__ == "__main__":
    main()
