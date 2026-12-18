"""Synthetic unit tests for Stage 4D holdout harness (zero live holdout reads)."""

from __future__ import annotations

import copy
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = (REPO_ROOT / "scripts").resolve()
SRC_DIR = (REPO_ROOT / "src").resolve()
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_v4_stage4d_holdout_manifest as builder
import run_v4_holdout_task as runner
import summarize_v4_holdout as summarizer
from v4_stage4c.run_stage4c import STAGE4C_CONFIGS


def _make_synthetic_v3(scenarios: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build purely synthetic V3 reference episodes without reading holdout files.

    Args:
        scenarios: Ordered list of 33 holdout scenario metadata dictionaries.

    Returns:
        Synthetic V3 episode mapping indexed by `scenario_id`.
    """
    out: dict[str, dict[str, Any]] = {}
    for idx, scen in enumerate(scenarios):
        sid = str(scen["scenario_id"])
        base_mae = 0.0079 if scen["tier"] == "conf" else 0.0062
        base_wk = 4.40 if idx == 0 else 1.20
        out[sid] = {
            "scenario_id": sid,
            "mae_vs_zero": base_mae + 1e-4 * (idx % 5),
            "pct_occ_steps_gt5k": 0.0,
            "worst_occ_excursion_k": base_wk,
            "policy_ms_per_step": 2.54,
            "code_hash": builder.EXPECTED_V3_HASH,
        }
    return out


def _make_mock_cand(
    v3_ep: dict[str, Any],
    *,
    mae_scale: float,
    gt5k: float = 0.0,
    dwk: float = 0.0,
    pol_ms: float = 2.60,
    code_hash: str = builder.EXPECTED_V4_HASH,
) -> dict[str, Any]:
    return {
        "scenario_id": v3_ep["scenario_id"],
        "mae_vs_zero": float(v3_ep["mae_vs_zero"]) * mae_scale,
        "pct_occ_steps_gt5k": gt5k,
        "worst_occ_excursion_k": float(v3_ep["worst_occ_excursion_k"]) + dwk,
        "policy_ms_per_step": pol_ms,
        "code_hash": code_hash,
    }


def test_1_manifest_and_stage4c_kwargs_parity() -> None:
    """Verify Stage 4D manifest hashes, counts, and exact kwargs vs Stage 4C."""
    manifest = builder.build_manifest(REPO_ROOT)
    assert manifest["n_tasks"] == 66
    assert len(manifest["configs"]) == 2
    assert len(manifest["scenarios"]) == 33
    assert sum(1 for s in manifest["scenarios"] if s["tier"] == "conf") == 15
    assert sum(1 for s in manifest["scenarios"] if s["tier"] == "audit") == 18

    for cfg in manifest["configs"]:
        src_cfg = STAGE4C_CONFIGS[cfg["source_stage4c_config_id"]]
        assert cfg["policy_kwargs"] == src_cfg["kwargs"], (
            f"Kwargs drift on {cfg['config_id']}"
        )

    runner.assert_holdout_manifest_valid(manifest)
    print("[PASS] test_1_manifest_and_stage4c_kwargs_parity")


def test_2_runner_guardrails() -> None:
    """Verify runner rejects bad protocol, hash drift, or non-holdout tiers."""
    manifest = builder.build_manifest(REPO_ROOT)

    bad_proto = copy.deepcopy(manifest)
    bad_proto["holdout_protocol"] = "wrong"
    try:
        runner.assert_holdout_manifest_valid(bad_proto)
        raise AssertionError("Should fail bad protocol")
    except AssertionError as exc:
        assert "holdout_protocol" in str(exc)

    bad_hash = copy.deepcopy(manifest)
    bad_hash["expected_v4_hash"] = "0000000000000000"
    try:
        runner.assert_holdout_manifest_valid(bad_hash)
        raise AssertionError("Should fail bad V4 hash")
    except AssertionError as exc:
        assert "V4 hash mismatch" in str(exc)

    bad_tier = copy.deepcopy(manifest)
    bad_tier["scenarios"][0]["tier"] = "tune"
    try:
        runner.assert_holdout_manifest_valid(bad_tier)
        raise AssertionError("Should fail tune tier")
    except AssertionError as exc:
        assert "Non-holdout tier" in str(exc)

    print("[PASS] test_2_runner_guardrails")


def test_3_six_gates_cliff_aware_and_hierarchy() -> None:
    """Verify all 6 Stage 4D gates, cliff-aware Gate 5, and hierarchical selection."""
    manifest = builder.build_manifest(REPO_ROOT)
    scenarios = manifest["scenarios"]
    gates = manifest["gates"]
    p_cfg, f_cfg = manifest["configs"]
    v3_eps = _make_synthetic_v3(scenarios)

    # Low-excursion shift (1.20 K -> 1.90 K, +0.70 K) MUST PASS cliff-aware Gate 5.
    good_p = {
        sid: _make_mock_cand(ep, mae_scale=0.990) for sid, ep in v3_eps.items()
    }
    second_sid = scenarios[1]["scenario_id"]
    good_p[second_sid]["worst_occ_excursion_k"] = 1.90
    better_f = {
        sid: _make_mock_cand(ep, mae_scale=0.970) for sid, ep in v3_eps.items()
    }
    ev_p = summarizer.evaluate_candidate_against_v3(
        p_cfg, good_p, v3_eps, scenarios, gates, builder.EXPECTED_V4_HASH
    )
    ev_f = summarizer.evaluate_candidate_against_v3(
        f_cfg, better_f, v3_eps, scenarios, gates, builder.EXPECTED_V4_HASH
    )
    assert ev_p["status"] == "PASS", f"Expected PASS: {ev_p['failed_gates']}"
    assert ev_f["status"] == "PASS"

    # Strict hierarchy: P passing MUST select P even if mock F has lower MAE.
    dec_p = summarizer.select_hierarchical_slot_a([ev_p, ev_f])
    assert dec_p["decision_code"] == "SELECT_PRIMARY_P"
    assert dec_p["selected_slot_a"] == p_cfg["config_id"]
    assert dec_p["portfolio"] == [p_cfg["config_id"], "Locked_V3_59971136"]

    # Near-cliff scenario (idx 0: V3=4.40 K -> 4.95 K, +0.55 K) MUST FAIL Gate 5.
    cliff_p = copy.deepcopy(good_p)
    first_sid = scenarios[0]["scenario_id"]
    cliff_p[first_sid]["worst_occ_excursion_k"] = 4.95
    ev_p_cliff = summarizer.evaluate_candidate_against_v3(
        p_cfg, cliff_p, v3_eps, scenarios, gates, builder.EXPECTED_V4_HASH
    )
    assert ev_p_cliff["status"] == "FAIL"
    assert "g5_cliff_aware_peak_excursion" in ev_p_cliff["failed_gates"]
    dec_f = summarizer.select_hierarchical_slot_a([ev_p_cliff, ev_f])
    assert dec_f["decision_code"] == "SELECT_FALLBACK_F"
    assert dec_f["selected_slot_a"] == f_cfg["config_id"]

    # Any >5K violation on F too -> NO_V4_SUBMISSION.
    bad_f = copy.deepcopy(better_f)
    bad_f[first_sid]["pct_occ_steps_gt5k"] = 0.032
    ev_f_fail = summarizer.evaluate_candidate_against_v3(
        f_cfg, bad_f, v3_eps, scenarios, gates, builder.EXPECTED_V4_HASH
    )
    assert "g4_zero_gt5k_all33" in ev_f_fail["failed_gates"]
    dec_none = summarizer.select_hierarchical_slot_a([ev_p_cliff, ev_f_fail])
    assert dec_none["decision_code"] == "NO_V4_SUBMISSION"
    assert dec_none["portfolio"] == ["Locked_V3_59971136", "Locked_V2_59272988"]

    # Pooled improvement < 0.25% fails Gate 3.
    tiny_p = {
        sid: _make_mock_cand(ep, mae_scale=0.9985) for sid, ep in v3_eps.items()
    }
    ev_tiny = summarizer.evaluate_candidate_against_v3(
        p_cfg, tiny_p, v3_eps, scenarios, gates, builder.EXPECTED_V4_HASH
    )
    assert "g3_pooled33_improve_and_wins" in ev_tiny["failed_gates"]
    print("[PASS] test_3_six_gates_cliff_aware_and_hierarchy")


def test_4_pep8_new_scripts() -> None:
    """Enforce max line length <= 88 chars on all Stage 4D Python files."""
    files = [
        REPO_ROOT / "scripts/build_v4_stage4d_holdout_manifest.py",
        REPO_ROOT / "scripts/run_v4_holdout_task.py",
        REPO_ROOT / "scripts/summarize_v4_holdout.py",
        REPO_ROOT / "scripts/test_v4_holdout_harness.py",
    ]
    violations: list[str] = []
    for path in files:
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if len(line) > 88:
                violations.append(f"{path.name}:{lineno} len={len(line)}")
    assert not violations, f"PEP 8 line-length violations: {violations}"
    print("[PASS] test_4_pep8_new_scripts")


def main() -> None:
    """Run all synthetic Stage 4D harness tests."""
    test_1_manifest_and_stage4c_kwargs_parity()
    test_2_runner_guardrails()
    test_3_six_gates_cliff_aware_and_hierarchy()
    test_4_pep8_new_scripts()
    print("ALL 4/4 STAGE 4D HOLDOUT HARNESS TESTS PASSED")


if __name__ == "__main__":
    main()
