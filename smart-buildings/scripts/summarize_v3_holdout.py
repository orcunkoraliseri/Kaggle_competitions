"""Evaluate Stage 3E one-shot holdout gates and apply hierarchical selection."""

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


def _load_v2_episodes(
    repo_root: pathlib.Path,
    v2_ref_meta: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Load Locked Phase 2E V2 per-scenario episodes indexed by `scenario_id`.

    Args:
        repo_root: Repository root directory.
        v2_ref_meta: `manifest["v2_reference"]` metadata dictionary.

    Returns:
        Mapping from `scenario_id` to Phase 2E V2 episode dictionary.
    """
    expected_v2 = str(v2_ref_meta["v2_code_hash"])
    episodes: dict[str, dict[str, Any]] = {}
    for key in ("conf15_ref_path", "audit18_ref_path"):
        ref_path = repo_root / str(v2_ref_meta[key])
        payload = json.loads(ref_path.read_text(encoding="utf-8"))
        assert payload.get("code_hash") == expected_v2, f"V2 ref hash drift: {ref_path}"
        for ep in payload["episodes"]:
            sid = str(ep["scenario_id"])
            assert sid not in episodes, f"Duplicate V2 episode: {sid}"
            episodes[sid] = ep
    assert len(episodes) == 33, f"Expected 33 V2 holdout episodes, got {len(episodes)}"
    return episodes


def evaluate_candidate_against_v2(
    cfg: dict[str, Any],
    cand_episodes: dict[str, dict[str, Any]],
    v2_episodes: dict[str, dict[str, Any]],
    scenarios: list[dict[str, Any]],
    gates_cfg: dict[str, Any],
    expected_v3_hash: str,
) -> dict[str, Any]:
    """Evaluate one pre-registered candidate independently against Locked V2.

    Args:
        cfg: Candidate configuration dictionary from the manifest.
        cand_episodes: Mapping from `scenario_id` to candidate episode JSON.
        v2_episodes: Mapping from `scenario_id` to Locked V2 episode JSON.
        scenarios: Ordered list of 33 holdout scenario descriptors.
        gates_cfg: Pre-registered gate thresholds from the manifest.
        expected_v3_hash: Locked V3 source code hash.

    Returns:
        Complete per-candidate gate evaluation dictionary.
    """
    conf_cand: list[float] = []
    conf_v2: list[float] = []
    audit_cand: list[float] = []
    audit_v2: list[float] = []
    conf_wins = 0
    audit_wins = 0
    max_gt5k = 0.0
    gt5k_scenarios: list[str] = []
    max_dwk = float("-inf")
    worst_dwk_scenario = ""
    pol_ms_vals: list[float] = []
    per_scenario: dict[str, list[float]] = {}
    by_station: dict[str, list[float]] = {}

    for scen in scenarios:
        sid = str(scen["scenario_id"])
        tier = str(scen["tier"])
        station = str(scen["station"])
        ep = cand_episodes[sid]
        v2 = v2_episodes[sid]

        assert ep.get("code_hash") == expected_v3_hash, (
            f"Candidate {cfg['config_id']} {sid} hash drift: {ep.get('code_hash')}"
        )

        c_mae = float(ep["mae_vs_zero"])
        v_mae = float(v2["mae_vs_zero"])
        rel_pct = 100.0 * (c_mae - v_mae) / max(v_mae, 1e-12)
        c_gt5k = float(ep["pct_occ_steps_gt5k"])
        c_wk = float(ep["worst_occ_excursion_k"])
        v_wk = float(v2["worst_occ_excursion_k"])
        dwk = c_wk - v_wk
        p_ms = float(ep["policy_ms_per_step"])

        if tier == "conf":
            conf_cand.append(c_mae)
            conf_v2.append(v_mae)
            if c_mae < v_mae:
                conf_wins += 1
        else:
            audit_cand.append(c_mae)
            audit_v2.append(v_mae)
            if c_mae < v_mae:
                audit_wins += 1

        if c_gt5k > max_gt5k:
            max_gt5k = c_gt5k
        if c_gt5k > float(gates_cfg["max_gt5k_pct"]):
            gt5k_scenarios.append(sid)

        if dwk > max_dwk:
            max_dwk = dwk
            worst_dwk_scenario = sid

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
    v2_conf_mean = sum(conf_v2) / len(conf_v2)
    audit_mean = sum(audit_cand) / len(audit_cand)
    v2_audit_mean = sum(audit_v2) / len(audit_v2)
    pooled_mean = (sum(conf_cand) + sum(audit_cand)) / 33.0
    v2_pooled_mean = (sum(conf_v2) + sum(audit_v2)) / 33.0

    conf_delta_pct = 100.0 * (conf_mean - v2_conf_mean) / v2_conf_mean
    audit_delta_pct = 100.0 * (audit_mean - v2_audit_mean) / v2_audit_mean
    pooled_delta_pct = 100.0 * (pooled_mean - v2_pooled_mean) / v2_pooled_mean
    mean_pol_ms = sum(pol_ms_vals) / len(pol_ms_vals)

    gate_results = {
        "g1_conf15_mean_and_wins": (
            conf_mean <= v2_conf_mean
            and conf_wins >= int(gates_cfg["conf15_min_wins"])
        ),
        "g2_audit18_mean_and_wins": (
            audit_mean <= v2_audit18_mean_val(v2_audit_mean)
            and audit_wins >= int(gates_cfg["audit18_min_wins"])
        ),
        "g3_pooled33_improve_ge_030pct": (
            pooled_delta_pct <= -float(gates_cfg["pooled_min_improve_pct"])
        ),
        "g4_zero_gt5k_all33": max_gt5k <= float(gates_cfg["max_gt5k_pct"]),
        "g5_worst_k_delta_le_050k": (
            max_dwk <= float(gates_cfg["max_worst_k_delta_k"])
        ),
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
        "code_hash": expected_v3_hash,
        "status": "PASS" if not failed_gates else "FAIL",
        "failed_gates": failed_gates,
        "gates": gate_results,
        "conf15_mean_mae": conf_mean,
        "v2_conf15_mean_mae": v2_conf_mean,
        "conf15_delta_pct": conf_delta_pct,
        "conf15_wins": conf_wins,
        "audit18_mean_mae": audit_mean,
        "v2_audit18_mean_mae": v2_audit_mean,
        "audit18_delta_pct": audit_delta_pct,
        "audit18_wins": audit_wins,
        "pooled33_mean_mae": pooled_mean,
        "v2_pooled33_mean_mae": v2_pooled_mean,
        "pooled33_delta_pct": pooled_delta_pct,
        "pooled33_wins": conf_wins + audit_wins,
        "max_gt5k_pct": max_gt5k,
        "gt5k_scenarios": gt5k_scenarios,
        "max_worst_k_delta_k": max_dwk,
        "worst_dwk_scenario": worst_dwk_scenario,
        "mean_policy_ms_per_step": mean_pol_ms,
        "station_mean_rel_delta_pct": station_rel_pct,
        "per_scenario": per_scenario,
    }


def v2_audit18_mean_val(value: float) -> float:
    """Return exact Locked V2 `audit-18` mean threshold (helper for clarity).

    Args:
        value: Exact mean MAE computed from `v6_slotA_audit18.json`.

    Returns:
        Unmodified floating-point threshold.
    """
    return value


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
            "portfolio": [primary["config_id"], "Locked_V2_59272988"],
            "rationale": "Primary P passed all 6 pre-registered holdout gates.",
        }
    if fallback is not None and fallback["status"] == "PASS":
        return {
            "decision_code": "SELECT_FALLBACK_F",
            "selected_slot_a": fallback["config_id"],
            "selected_policy_kwargs": fallback["policy_kwargs"],
            "portfolio": [fallback["config_id"], "Locked_V2_59272988"],
            "rationale": (
                "Primary P failed >=1 holdout gate; Fallback F passed all 6 gates."
            ),
        }
    return {
        "decision_code": "NO_V7_SUBMISSION",
        "selected_slot_a": None,
        "selected_policy_kwargs": None,
        "portfolio": ["Locked_V2_59272988", "Locked_V1_59216721"],
        "rationale": "Neither Primary P nor Fallback F passed all 6 holdout gates.",
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render concise Markdown report for Stage 3E one-shot holdout results.

    Args:
        summary: Complete Stage 3E summary dictionary.

    Returns:
        Markdown text table and hierarchical selection decision.
    """
    dec = summary["decision"]
    lines = [
        f"# Stage 3E One-Shot Holdout Summary: `{summary['holdout_id']}`",
        "",
        f"- **Decision:** `{dec['decision_code']}` -> "
        f"Slot A = `{dec['selected_slot_a']}`",
        f"- **Final 2-Slot Portfolio:** `{dec['portfolio']}`",
        f"- **Locked V3 Hash:** `{summary['expected_v3_hash']}` | "
        f"**Locked V2 Hash:** `{summary['expected_v2_hash']}`",
        f"- **Complete Tasks:** `{summary['complete_tasks']}/{summary['total_tasks']}`",
        "",
        "| Candidate | Role | Status | `conf-15` MAE (`%`, wins) | "
        "`audit-18` MAE (`%`, wins) | Pooled-33 (`%`) | Max `>5K` | Max `dWK` | "
        "`pol_ms` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ev in summary["candidates"]:
        lines.append(
            f"| `{ev['config_id']}` | `{ev['role']}` | `{ev['status']}` | "
            f"{ev['conf15_mean_mae']:.6f} ({ev['conf15_delta_pct']:+.2f}%, "
            f"{ev['conf15_wins']}/15) | "
            f"{ev['audit18_mean_mae']:.6f} ({ev['audit18_delta_pct']:+.2f}%, "
            f"{ev['audit18_wins']}/18) | "
            f"{ev['pooled33_delta_pct']:+.2f}% ({ev['pooled33_wins']}/33) | "
            f"{ev['max_gt5k_pct']:.3f}% | {ev['max_worst_k_delta_k']:+.3f} K | "
            f"{ev['mean_policy_ms_per_step']:.2f} |"
        )
    lines.append("")
    for ev in summary["candidates"]:
        lines.append(
            f"- `{ev['config_id']}` failed_gates=`{ev['failed_gates']}` "
            f"worst_dwk=`{ev['worst_dwk_scenario']}` "
            f"stations=`{ev['station_mean_rel_delta_pct']}`"
        )
    return "\n".join(lines) + "\n"


def summarize_holdout(
    manifest_path: pathlib.Path,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """Aggregate cached Stage 3E rollouts and write `summary.json` & `summary.md`.

    Args:
        manifest_path: Path to `reports/holdout/v3_stage3e/manifest.json`.
        repo_root: Repository root directory.

    Returns:
        Complete Stage 3E summary dictionary.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    v2_episodes = _load_v2_episodes(repo_root, manifest["v2_reference"])
    scenarios: list[dict[str, Any]] = manifest["scenarios"]
    configs: list[dict[str, Any]] = manifest["configs"]
    exp_v3 = str(manifest["expected_v3_hash"])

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
                evaluate_candidate_against_v2(
                    cfg=cfg,
                    cand_episodes=cand_eps,
                    v2_episodes=v2_episodes,
                    scenarios=scenarios,
                    gates_cfg=manifest["gates"],
                    expected_v3_hash=exp_v3,
                )
            )

    if missing:
        raise RuntimeError(
            f"Stage 3E incomplete: missing {len(missing)} cached tasks "
            f"(first 5: {missing[:5]})"
        )

    decision = select_hierarchical_slot_a(evaluations)
    summary = {
        "holdout_id": str(manifest["holdout_id"]),
        "holdout_protocol": str(manifest["holdout_protocol"]),
        "expected_v2_hash": str(manifest["expected_v2_hash"]),
        "expected_v3_hash": exp_v3,
        "total_tasks": int(manifest["n_tasks"]),
        "complete_tasks": complete_tasks,
        "v2_reference": manifest["v2_reference"],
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
    """CLI entry point for SLURM Stage 3E holdout gather job."""
    parser = argparse.ArgumentParser(description="Summarize Stage 3E holdout results.")
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    summary = summarize_holdout(pathlib.Path(args.manifest), repo_root=REPO_ROOT)
    print(render_markdown(summary))


if __name__ == "__main__":
    main()
