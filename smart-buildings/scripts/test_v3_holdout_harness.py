"""Synthetic unit tests for Stage 3E holdout harness (zero live holdout runs)."""

from __future__ import annotations

import copy
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = (REPO_ROOT / "scripts").resolve()
SRC_DIR = (REPO_ROOT / "src").resolve()
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_v3_stage3e_holdout_manifest as builder
import run_v3_holdout_task as runner
import summarize_v3_holdout as summarizer


def _make_mock_episode(
    v2_ep: dict[str, Any],
    *,
    mae_scale: float,
    gt5k: float = 0.0,
    dwk: float = 0.0,
    pol_ms: float = 2.4,
    code_hash: str = builder.EXPECTED_V3_HASH,
) -> dict[str, Any]:
    return {
        "scenario_id": v2_ep["scenario_id"],
        "mae_vs_zero": float(v2_ep["mae_vs_zero"]) * mae_scale,
        "pct_occ_steps_gt5k": gt5k,
        "worst_occ_excursion_k": float(v2_ep["worst_occ_excursion_k"]) + dwk,
        "policy_ms_per_step": pol_ms,
        "code_hash": code_hash,
    }


def test_1_manifest_and_preregistered_kwargs() -> None:
    """Verify Stage 3E manifest hashes, counts, and exact kwargs vs v3_stage3c2."""
    manifest = builder.build_manifest(REPO_ROOT)
    assert manifest["n_tasks"] == 66
    assert len(manifest["configs"]) == 2
    assert len(manifest["scenarios"]) == 33
    assert sum(1 for s in manifest["scenarios"] if s["tier"] == "conf") == 15
    assert sum(1 for s in manifest["scenarios"] if s["tier"] == "audit") == 18

    s3c2 = json.loads(
        (REPO_ROOT / "reports/sweeps/v3_stage3c2/summary.json").read_text(
            encoding="utf-8"
        )
    )
    by_id = {row["config_id"]: row for row in s3c2["rows"]}
    for cfg in manifest["configs"]:
        src_row = by_id[cfg["source_sweep_config_id"]]
        assert cfg["policy"] == src_row["policy"]
        assert cfg["policy_kwargs"] == src_row["policy_kwargs"]

    runner.assert_holdout_manifest_valid(manifest)
    print("[PASS] test_1_manifest_and_preregistered_kwargs")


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
    bad_hash["expected_v3_hash"] = "0000000000000000"
    try:
        runner.assert_holdout_manifest_valid(bad_hash)
        raise AssertionError("Should fail bad hash")
    except AssertionError as exc:
        assert "V3 hash mismatch" in str(exc)

    bad_tier = copy.deepcopy(manifest)
    bad_tier["scenarios"][0]["tier"] = "tune"
    try:
        runner.assert_holdout_manifest_valid(bad_tier)
        raise AssertionError("Should fail tune tier")
    except AssertionError as exc:
        assert "Non-holdout tier" in str(exc)

    print("[PASS] test_2_runner_guardrails")


def test_3_six_gates_and_hierarchical_selection() -> None:
    """Verify all 6 holdout gates and strict hierarchical selection on mock data."""
    manifest = builder.build_manifest(REPO_ROOT)
    v2_eps = summarizer._load_v2_episodes(REPO_ROOT, manifest["v2_reference"])
    scenarios = manifest["scenarios"]
    gates = manifest["gates"]
    p_cfg, f_cfg = manifest["configs"]

    good_p = {
        sid: _make_mock_episode(ep, mae_scale=0.985) for sid, ep in v2_eps.items()
    }
    better_f = {
        sid: _make_mock_episode(ep, mae_scale=0.960) for sid, ep in v2_eps.items()
    }
    ev_p = summarizer.evaluate_candidate_against_v2(
        p_cfg, good_p, v2_eps, scenarios, gates, builder.EXPECTED_V3_HASH
    )
    ev_f = summarizer.evaluate_candidate_against_v2(
        f_cfg, better_f, v2_eps, scenarios, gates, builder.EXPECTED_V3_HASH
    )
    assert ev_p["status"] == "PASS"
    assert ev_f["status"] == "PASS"

    # Hierarchical rule: even if F had lower mock MAE, P passing MUST select P!
    dec_p = summarizer.select_hierarchical_slot_a([ev_p, ev_f])
    assert dec_p["decision_code"] == "SELECT_PRIMARY_P"
    assert dec_p["selected_slot_a"] == p_cfg["config_id"]

    # If P fails >5K gate on 1 scenario and F passes -> select F.
    bad_p = copy.deepcopy(good_p)
    first_sid = scenarios[0]["scenario_id"]
    bad_p[first_sid]["pct_occ_steps_gt5k"] = 0.01
    ev_p_fail = summarizer.evaluate_candidate_against_v2(
        p_cfg, bad_p, v2_eps, scenarios, gates, builder.EXPECTED_V3_HASH
    )
    assert ev_p_fail["status"] == "FAIL"
    assert "g4_zero_gt5k_all33" in ev_p_fail["failed_gates"]
    dec_f = summarizer.select_hierarchical_slot_a([ev_p_fail, ev_f])
    assert dec_f["decision_code"] == "SELECT_FALLBACK_F"
    assert dec_f["selected_slot_a"] == f_cfg["config_id"]

    # If F fails peak excursion gate (+0.55K) too -> NO_V7_SUBMISSION.
    bad_f = copy.deepcopy(better_f)
    bad_f[first_sid]["worst_occ_excursion_k"] += 0.55
    ev_f_fail = summarizer.evaluate_candidate_against_v2(
        f_cfg, bad_f, v2_eps, scenarios, gates, builder.EXPECTED_V3_HASH
    )
    assert ev_f_fail["status"] == "FAIL"
    assert "g5_worst_k_delta_le_050k" in ev_f_fail["failed_gates"]
    dec_none = summarizer.select_hierarchical_slot_a([ev_p_fail, ev_f_fail])
    assert dec_none["decision_code"] == "NO_V7_SUBMISSION"
    assert dec_none["selected_slot_a"] is None

    # Verify pooled < 0.30% fails Gate 3.
    tiny_p = {
        sid: _make_mock_episode(ep, mae_scale=0.998) for sid, ep in v2_eps.items()
    }
    ev_tiny = summarizer.evaluate_candidate_against_v2(
        p_cfg, tiny_p, v2_eps, scenarios, gates, builder.EXPECTED_V3_HASH
    )
    assert "g3_pooled33_improve_ge_030pct" in ev_tiny["failed_gates"]
    print("[PASS] test_3_six_gates_and_hierarchical_selection")


def test_4_pep8_new_scripts() -> None:
    """Enforce max line length <= 88 chars on all Stage 3E Python files."""
    files = [
        REPO_ROOT / "scripts/build_v3_stage3e_holdout_manifest.py",
        REPO_ROOT / "scripts/run_v3_holdout_task.py",
        REPO_ROOT / "scripts/summarize_v3_holdout.py",
        REPO_ROOT / "scripts/test_v3_holdout_harness.py",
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
    """Run all synthetic Stage 3E harness tests."""
    test_1_manifest_and_preregistered_kwargs()
    test_2_runner_guardrails()
    test_3_six_gates_and_hierarchical_selection()
    test_4_pep8_new_scripts()
    print("ALL 4/4 STAGE 3E HOLDOUT HARNESS TESTS PASSED")


if __name__ == "__main__":
    main()
