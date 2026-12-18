"""Evaluate Stage 4D one-shot holdout gates and apply hierarchical selection."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import atomic_write_json


def load_v3_reference_episodes(
    repo_root: pathlib.Path,
    v3_ref_meta: dict[str, Any],
    scenarios: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Load Locked Stage 3E V3 Slot A holdout episodes indexed by `scenario_id`.

    Prefers exact cached JSONs when present (e.g. on Speed HPC) and cross-checks
    every episode against `reports/holdout/v3_stage3e/summary.json`; falls back to
    the exact locked summary table when the raw V3 cache directory is absent locally.

    Args:
        repo_root: Repository root directory.
        v3_ref_meta: `manifest["v3_reference"]` metadata dictionary.
        scenarios: Ordered list of 33 holdout scenario descriptors.

    Returns:
        Mapping from `scenario_id` to Locked V3 reference episode metrics.
    """
    expected_v3 = str(v3_ref_meta["v3_code_hash"])
    ref_cid = str(v3_ref_meta["config_id"])
    summary_path = repo_root / str(v3_ref_meta["summary_ref_path"])
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_payload.get("expected_v3_hash") == expected_v3, (
        f"V3 summary hash drift: {summary_path}"
    )

    cand_matches = [
        c
        for c in summary_payload.get("candidates", [])
        if c.get("config_id") == ref_cid
    ]
    assert len(cand_matches) == 1, f"Missing V3 ref candidate {ref_cid} in summary"
    v3_cand = cand_matches[0]
    assert v3_cand.get("code_hash") == expected_v3, "V3 ref candidate hash drift"
    per_scen = v3_cand["per_scenario"]

    cache_dir = repo_root / str(v3_ref_meta["cache_dir_path"])
    episodes: dict[str, dict[str, Any]] = {}
    for scen in scenarios:
        sid = str(scen["scenario_id"])
        assert sid in per_scen, f"Missing V3 summary scenario: {sid}"
        row = per_scen[sid]
        cpath = cache_dir / f"{sid.replace('/', '__')}.json"
        if cpath.exists():
            ep = json.loads(cpath.read_text(encoding="utf-8"))
            assert ep.get("code_hash") == expected_v3, f"V3 cache hash drift: {cpath}"
            assert abs(float(ep["mae_vs_zero"]) - float(row[0])) < 1e-7, (
                f"V3 cache vs summary MAE drift on {sid}"
            )
            episodes[sid] = {
                "scenario_id": sid,
                "mae_vs_zero": float(ep["mae_vs_zero"]),
                "pct_occ_steps_gt5k": float(ep["pct_occ_steps_gt5k"]),
                "worst_occ_excursion_k": float(ep["worst_occ_excursion_k"]),
                "policy_ms_per_step": float(ep["policy_ms_per_step"]),
                "code_hash": expected_v3,
            }
        else:
            episodes[sid] = {
                "scenario_id": sid,
                "mae_vs_zero": float(row[0]),
                "pct_occ_steps_gt5k": float(row[3]),
                "worst_occ_excursion_k": float(row[4]),
                "policy_ms_per_step": float(v3_cand["mean_policy_ms_per_step"]),
                "code_hash": expected_v3,
            }

    assert len(episodes) == 33, f"Expected 33 V3 holdout episodes, got {len(episodes)}"
    return episodes


def evaluate_candidate_against_v3(
    cfg: dict[str, Any],
    cand_episodes: dict[str, dict[str, Any]],
    v3_episodes: dict[str, dict[str, Any]],
    scenarios: list[dict[str, Any]],
    gates_cfg: dict[str, Any],
    expected_v4_hash: str,
) -> dict[str, Any]:
    """Evaluate one pre-registered V4 candidate independently against Locked V3.

    Args:
        cfg: Candidate configuration dictionary from the Stage 4D manifest.
        cand_episodes: Mapping from `scenario_id` to candidate episode JSON.
        v3_episodes: Mapping from `scenario_id` to Locked V3 episode dictionary.
        scenarios: Ordered list of 33 holdout scenario descriptors.
        gates_cfg: Pre-registered gate thresholds from the Stage 4D manifest.
        expected_v4_hash: Locked V4 source code hash.

    Returns:
        Complete per-candidate gate evaluation dictionary.
    """
    conf_cand: list[float] = []
    conf_v3: list[float] = []
    audit_cand: list[float] = []
    audit_v3: list[float] = []
    conf_wins = 0
    audit_wins = 0
    max_gt5k = 0.0
    gt5k_scenarios: list[str] = []
    max_dwk = float("-inf")
    worst_dwk_scenario = ""
    max_wk = 0.0
    worst_wk_scenario = ""
    cliff_floor_k = float(gates_cfg["cliff_floor_k"])
    max_dwk_cap = float(gates_cfg["max_worst_k_delta_k"])
    max_abs_wk_cap = float(gates_cfg["max_abs_worst_k"])
    cliff_violations: list[str] = []
    pol_ms_vals: list[float] = []
    per_scenario: dict[str, list[float]] = {}
    by_station: dict[str, list[float]] = {}

    for scen in scenarios:
        sid = str(scen["scenario_id"])
        tier = str(scen["tier"])
        station = str(scen["station"])
        ep = cand_episodes[sid]
        v3 = v3_episodes[sid]

        assert ep.get("code_hash") == expected_v4_hash, (
            f"Candidate {cfg['config_id']} {sid} hash drift: {ep.get('code_hash')}"
        )

        c_mae = float(ep["mae_vs_zero"])
        v_mae = float(v3["mae_vs_zero"])
        rel_pct = 100.0 * (c_mae - v_mae) / max(v_mae, 1e-12)
        c_gt5k = float(ep["pct_occ_steps_gt5k"])
        c_wk = float(ep["worst_occ_excursion_k"])
        v_wk = float(v3["worst_occ_excursion_k"])
        dwk = c_wk - v_wk
        p_ms = float(ep["policy_ms_per_step"])

        if tier == "conf":
            conf_cand.append(c_mae)
            conf_v3.append(v_mae)
            if c_mae < v_mae:
                conf_wins += 1
        else:
            audit_cand.append(c_mae)
            audit_v3.append(v_mae)
            if c_mae < v_mae:
                audit_wins += 1

        if c_gt5k > max_gt5k:
            max_gt5k = c_gt5k
        if c_gt5k > float(gates_cfg["max_gt5k_pct"]):
            gt5k_scenarios.append(sid)

        if dwk > max_dwk:
            max_dwk = dwk
            worst_dwk_scenario = sid
        if c_wk > max_wk:
            max_wk = c_wk
            worst_wk_scenario = sid

        allowed_wk = min(max_abs_wk_cap, max(cliff_floor_k, v_wk + max_dwk_cap))
        if c_wk > allowed_wk:
            cliff_violations.append(
                f"{sid} ({c_wk:.3f}K > {allowed_wk:.3f}K, V3={v_wk:.3f}K)"
            )

        pol_ms_vals.append(p_ms)
        by_station.setdefault(station, []).append(rel_pct)
        per_scenario[sid] = [
            round(c_mae, 8),
            round(v_mae, 8),
            round(rel_pct, 4),
            round(c_gt5k, 5),
            round(c_wk, 4),
            round(v_wk, 4),
            round(dwk, 4),
        ]

    conf_mean = sum(conf_cand) / len(conf_cand)
    v3_conf_mean = sum(conf_v3) / len(conf_v3)
    audit_mean = sum(audit_cand) / len(audit_cand)
    v3_audit_mean = sum(audit_v3) / len(audit_v3)
    pooled_mean = (sum(conf_cand) + sum(audit_cand)) / 33.0
    v3_pooled_mean = (sum(conf_v3) + sum(audit_v3)) / 33.0

    conf_delta_pct = 100.0 * (conf_mean - v3_conf_mean) / v3_conf_mean
    audit_delta_pct = 100.0 * (audit_mean - v3_audit_mean) / v3_audit_mean
    pooled_delta_pct = 100.0 * (pooled_mean - v3_pooled_mean) / v3_pooled_mean
    pooled_wins = conf_wins + audit_wins
    mean_pol_ms = sum(pol_ms_vals) / len(pol_ms_vals)

    gate_results = {
        "g1_conf15_mean_and_wins": (
            conf_mean <= v3_conf_mean
            and conf_wins >= int(gates_cfg["conf15_min_wins"])
        ),
        "g2_audit18_mean_and_wins": (
            audit_mean <= v3_audit_mean
            and audit_wins >= int(gates_cfg["audit18_min_wins"])
        ),
        "g3_pooled33_improve_and_wins": (
            pooled_delta_pct <= -float(gates_cfg["pooled_min_improve_pct"])
            and pooled_wins >= int(gates_cfg["pooled_min_wins"])
        ),
        "g4_zero_gt5k_all33": max_gt5k <= float(gates_cfg["max_gt5k_pct"]),
        "g5_cliff_aware_peak_excursion": len(cliff_violations) == 0,
        "g6_policy_ms_le_5ms": (
            mean_pol_ms <= float(gates_cfg["max_policy_ms_per_step"])
        ),
    }
    failed_gates = [name for name, passed in gate_results.items() if not passed]
    station_rel_pct = {
        st: round(sum(vals) / len(vals), 4) for st, vals in sorted(by_station.items())
    }

    return {
        "config_id": str(cfg["config_id"]),
        "role": str(cfg["role"]),
        "policy": str(cfg["policy"]),
        "policy_kwargs": dict(cfg.get("policy_kwargs", {})),
        "code_hash": expected_v4_hash,
        "status": "PASS" if not failed_gates else "FAIL",
        "failed_gates": failed_gates,
        "gates": gate_results,
        "conf15_mean_mae": conf_mean,
        "v3_conf15_mean_mae": v3_conf_mean,
        "conf15_delta_pct": conf_delta_pct,
        "conf15_wins": conf_wins,
        "audit18_mean_mae": audit_mean,
        "v3_audit18_mean_mae": v3_audit_mean,
        "audit18_delta_pct": audit_delta_pct,
        "audit18_wins": audit_wins,
        "pooled33_mean_mae": pooled_mean,
        "v3_pooled33_mean_mae": v3_pooled_mean,
        "pooled33_delta_pct": pooled_delta_pct,
        "pooled33_wins": pooled_wins,
        "max_gt5k_pct": max_gt5k,
        "gt5k_scenarios": gt5k_scenarios,
        "max_worst_k": max_wk,
        "worst_wk_scenario": worst_wk_scenario,
        "max_worst_k_delta_k": max_dwk,
        "worst_dwk_scenario": worst_dwk_scenario,
        "cliff_violations": cliff_violations,
        "mean_policy_ms_per_step": mean_pol_ms,
        "station_mean_rel_delta_pct": station_rel_pct,
        "per_scenario": per_scenario,
    }


def select_hierarchical_slot_a(
    evaluations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply strict hierarchical decision (`P` first, else `F`, else none).

    Never compares `P` vs `F` on holdout metrics.

    Args:
        evaluations: Candidate evaluation dictionaries containing `role == "primary"`
            and optionally `role == "fallback"`.

    Returns:
        Decision dictionary naming `selected_slot_a`, `decision_code`, and `portfolio`.
    """
    by_role = {str(ev["role"]): ev for ev in evaluations}
    primary = by_role["primary"]
    fallback = by_role.get("fallback")

    if primary["status"] == "PASS":
        return {
            "decision_code": "SELECT_PRIMARY_P",
            "selected_slot_a": primary["config_id"],
            "selected_policy_kwargs": primary["policy_kwargs"],
            "portfolio": [primary["config_id"], "Locked_V3_59971136"],
            "rationale": "Primary P passed all 6 pre-registered Stage 4D gates.",
        }
    if fallback is not None and fallback["status"] == "PASS":
        return {
            "decision_code": "SELECT_FALLBACK_F",
            "selected_slot_a": fallback["config_id"],
            "selected_policy_kwargs": fallback["policy_kwargs"],
            "portfolio": [fallback["config_id"], "Locked_V3_59971136"],
            "rationale": (
                "Primary P failed >=1 holdout gate; Fallback F passed all 6 gates."
            ),
        }
    return {
        "decision_code": "NO_V4_SUBMISSION",
        "selected_slot_a": None,
        "selected_policy_kwargs": None,
        "portfolio": ["Locked_V3_59971136", "Locked_V2_59272988"],
        "rationale": "Neither Primary P nor Fallback F passed all 6 holdout gates.",
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render concise Markdown report for Stage 4D one-shot holdout results.

    Args:
        summary: Complete Stage 4D summary dictionary.

    Returns:
        Markdown text table and hierarchical selection decision.
    """
    dec = summary["decision"]
    lines = [
        f"# Stage 4D One-Shot Holdout Summary: `{summary['holdout_id']}`",
        "",
        f"- **Decision:** `{dec['decision_code']}` -> "
        f"Slot A = `{dec['selected_slot_a']}`",
        f"- **Final 2-Slot Portfolio:** `{dec['portfolio']}`",
        f"- **Locked V4 Hash:** `{summary['expected_v4_hash']}` | "
        f"**V3 Ref Hash:** `{summary['expected_v3_hash']}` | "
        f"**V2 Hash:** `{summary['expected_v2_hash']}`",
        f"- **Complete Tasks:** `{summary['complete_tasks']}/{summary['total_tasks']}`",
        "",
        "| Candidate | Role | Status | `conf-15` MAE (`%`, wins) | "
        "`audit-18` MAE (`%`, wins) | Pooled-33 (`%`, wins) | Max `>5K` | "
        "Max `wK` (`dWK`) | `pol_ms` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ev in summary["candidates"]:
        lines.append(
            f"| `{ev['config_id']}` | `{ev['role']}` | `{ev['status']}` | "
            f"{ev['conf15_mean_mae']:.6f} ({ev['conf15_delta_pct']:+.2f}%, "
            f"{ev['conf15_wins']}/15) | "
            f"{ev['audit18_mean_mae']:.6f} ({ev['audit18_delta_pct']:+.2f}%, "
            f"{ev['audit18_wins']}/18) | "
            f"{ev['pooled33_mean_mae']:.6f} ({ev['pooled33_delta_pct']:+.2f}%, "
            f"{ev['pooled33_wins']}/33) | "
            f"{ev['max_gt5k_pct']:.3f}% | "
            f"{ev['max_worst_k']:.2f} K ({ev['max_worst_k_delta_k']:+.2f} K) | "
            f"{ev['mean_policy_ms_per_step']:.2f} |"
        )
    lines.append("")
    for ev in summary["candidates"]:
        lines.append(
            f"- `{ev['config_id']}` failed_gates=`{ev['failed_gates']}` "
            f"cliff_violations=`{ev['cliff_violations']}` "
            f"worst_wk=`{ev['worst_wk_scenario']}` "
            f"worst_dwk=`{ev['worst_dwk_scenario']}` "
            f"stations=`{ev['station_mean_rel_delta_pct']}`"
        )
    return "\n".join(lines) + "\n"


def summarize_holdout(
    manifest_path: pathlib.Path,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """Aggregate cached Stage 4D rollouts and write `summary.json` & `summary.md`.

    Args:
        manifest_path: Path to `reports/holdout/v4_stage4d/manifest.json`.
        repo_root: Repository root directory.

    Returns:
        Complete Stage 4D summary dictionary.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenarios: list[dict[str, Any]] = manifest["scenarios"]
    v3_episodes = load_v3_reference_episodes(
        repo_root, manifest["v3_reference"], scenarios
    )
    configs: list[dict[str, Any]] = manifest["configs"]
    exp_v4 = str(manifest["expected_v4_hash"])

    missing: list[str] = []
    evaluations: list[dict[str, Any]] = []
    complete_tasks = 0

    for cfg in configs:
        cid = str(cfg["config_id"])
        cand_eps: dict[str, dict[str, Any]] = {}
        for scen in scenarios:
            sid = str(scen["scenario_id"])
            cpath = (
                manifest_path.parent / "cache" / cid / f"{sid.replace('/', '__')}.json"
            )
            if not cpath.exists():
                missing.append(f"{cid}:{sid}")
                continue
            cand_eps[sid] = json.loads(cpath.read_text(encoding="utf-8"))
            complete_tasks += 1

        if len(cand_eps) == len(scenarios):
            evaluations.append(
                evaluate_candidate_against_v3(
                    cfg=cfg,
                    cand_episodes=cand_eps,
                    v3_episodes=v3_episodes,
                    scenarios=scenarios,
                    gates_cfg=manifest["gates"],
                    expected_v4_hash=exp_v4,
                )
            )

    if missing:
        raise RuntimeError(
            f"Stage 4D incomplete: missing {len(missing)} cached tasks "
            f"(first 5: {missing[:5]})"
        )

    decision = select_hierarchical_slot_a(evaluations)
    summary = {
        "holdout_id": str(manifest["holdout_id"]),
        "holdout_protocol": str(manifest["holdout_protocol"]),
        "expected_v2_hash": str(manifest["expected_v2_hash"]),
        "expected_v3_hash": str(manifest["expected_v3_hash"]),
        "expected_v4_hash": exp_v4,
        "total_tasks": int(manifest["n_tasks"]),
        "complete_tasks": complete_tasks,
        "v3_reference": manifest["v3_reference"],
        "gates": manifest["gates"],
        "candidates": evaluations,
        "decision": decision,
    }
    out_json = manifest_path.parent / "summary.json"
    out_md = manifest_path.parent / "summary.md"
    atomic_write_json(out_json, summary)
    out_md.write_text(render_markdown(summary), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entry point for SLURM Stage 4D holdout gather job."""
    parser = argparse.ArgumentParser(description="Summarize Stage 4D holdout results.")
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    summary = summarize_holdout(pathlib.Path(args.manifest), repo_root=REPO_ROOT)
    print(render_markdown(summary))


if __name__ == "__main__":
    main()
