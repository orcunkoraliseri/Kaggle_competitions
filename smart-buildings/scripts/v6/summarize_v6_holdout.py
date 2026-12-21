"""Evaluate Stage 6B one-shot dual-holdout gates (`F1a–F1d` and `G1–G6`)."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import atomic_write_json


def _episode_gt5k_steps(ep: dict[str, Any]) -> int:
    """Return exact integer `>5K` occupied step count for an episode record.

    Args:
        ep: Episode rollout dictionary.

    Returns:
        Integer number of occupied steps exceeding 5.0 K.
    """
    if "gt5k_steps" in ep:
        return int(ep["gt5k_steps"])
    occ = int(ep.get("occ_steps", 0))
    return int(round(float(ep["pct_occ_steps_gt5k"]) * occ / 100.0))


def load_v3_longitudinal_reference(
    repo_root: pathlib.Path,
    v3_ref_meta: dict[str, Any],
    scenarios: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Load Locked Stage 3E V3 Slot A episodes for `conf-15 + audit-18`.

    Args:
        repo_root: Repository root directory.
        v3_ref_meta: `manifest["v3_reference"]` metadata dictionary.
        scenarios: Ordered list of 33 longitudinal holdout scenario records.

    Returns:
        Mapping from `scenario_id` to Locked V3 reference metrics.
    """
    expected_v3 = str(v3_ref_meta["v3_code_hash"])
    ref_cid = str(v3_ref_meta["config_id"])
    summary_path = repo_root / str(v3_ref_meta["summary_ref_path"])
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_payload.get("expected_v3_hash") == expected_v3, (
        f"V3 summary hash drift: {summary_path}"
    )

    matches = [
        c
        for c in summary_payload.get("candidates", [])
        if c.get("config_id") == ref_cid
    ]
    assert len(matches) == 1, f"Missing V3 ref candidate {ref_cid}"
    v3_cand = matches[0]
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
                "occ_steps": int(ep.get("occ_steps", 0)),
                "gt5k_steps": _episode_gt5k_steps(ep),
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


def evaluate_fresh_bank(
    v6_eps: dict[str, dict[str, Any]],
    v3_eps: dict[str, dict[str, Any]],
    scenarios: list[dict[str, Any]],
    gates_cfg: dict[str, Any],
    expected_v6_hash: str,
    expected_v3_hash: str,
) -> dict[str, Any]:
    """Evaluate primary `fresh_v6-24` gates `F1a–F1d` (first-touch `k = 1`).

    Args:
        v6_eps: Cached V6 winner episodes on `fresh_v6-24`.
        v3_eps: Cached `V3_Anchor` episodes on `fresh_v6-24`.
        scenarios: Ordered list of 24 `fresh_v6-24` scenarios.
        gates_cfg: Pre-registered gate thresholds.
        expected_v6_hash: Locked V6 code hash.
        expected_v3_hash: Locked V3 code hash.

    Returns:
        Complete `fresh_v6-24` gate evaluation dictionary.
    """
    v6_maes: list[float] = []
    v3_maes: list[float] = []
    wins = 0
    pol_ms_vals: list[float] = []
    tail_violations: list[str] = []
    new_5k_breaches: list[str] = []
    peak_violations: list[str] = []
    max_wk = 0.0
    worst_wk_sid = ""
    max_dwk = float("-inf")
    worst_dwk_sid = ""
    total_v6_gt5k = 0
    total_v3_gt5k = 0
    per_scenario: dict[str, dict[str, Any]] = {}

    floor_k = float(gates_cfg["fresh_cliff_floor_k"])
    dwk_cap = float(gates_cfg["fresh_max_worst_k_delta_k"])
    abs_wk_cap = float(gates_cfg["fresh_max_abs_worst_k"])

    for scen in scenarios:
        sid = str(scen["scenario_id"])
        ep6 = v6_eps[sid]
        ep3 = v3_eps[sid]
        assert ep6.get("code_hash") == expected_v6_hash, f"V6 hash drift on {sid}"
        assert ep3.get("code_hash") == expected_v3_hash, f"V3 hash drift on {sid}"

        m6 = float(ep6["mae_vs_zero"])
        m3 = float(ep3["mae_vs_zero"])
        rel = 100.0 * (m6 - m3) / max(m3, 1e-12)
        g6 = _episode_gt5k_steps(ep6)
        g3 = _episode_gt5k_steps(ep3)
        w6 = float(ep6["worst_occ_excursion_k"])
        w3 = float(ep3["worst_occ_excursion_k"])
        dwk = w6 - w3
        pms = float(ep6["policy_ms_per_step"])

        v6_maes.append(m6)
        v3_maes.append(m3)
        pol_ms_vals.append(pms)
        total_v6_gt5k += g6
        total_v3_gt5k += g3
        if m6 < m3:
            wins += 1

        if w6 > max_wk:
            max_wk = w6
            worst_wk_sid = sid
        if dwk > max_dwk:
            max_dwk = dwk
            worst_dwk_sid = sid

        if g6 > g3:
            tail_violations.append(f"{sid} (V6={g6} > V3={g3})")
        if (w3 < 5.00 and w6 >= 5.00) or (g3 == 0 and g6 > 0):
            new_5k_breaches.append(
                f"{sid} (V3={w3:.3f}K/{g3} -> V6={w6:.3f}K/{g6})"
            )
        if w3 < 5.00:
            allowed = min(abs_wk_cap, max(floor_k, w3 + dwk_cap))
            if w6 > allowed:
                peak_violations.append(
                    f"{sid} (V6={w6:.3f}K > {allowed:.3f}K, V3={w3:.3f}K)"
                )

        per_scenario[sid] = {
            "v6_mae": round(m6, 8),
            "v3_mae": round(m3, 8),
            "delta_pct": round(rel, 4),
            "v6_gt5k_steps": g6,
            "v3_gt5k_steps": g3,
            "v6_worst_k": round(w6, 4),
            "v3_worst_k": round(w3, 4),
            "dwk": round(dwk, 4),
            "v6_pol_ms": round(pms, 3),
        }

    v6_mean = sum(v6_maes) / len(v6_maes)
    v3_mean = sum(v3_maes) / len(v3_maes)
    delta_pct = 100.0 * (v6_mean - v3_mean) / v3_mean
    mean_pol_ms = sum(pol_ms_vals) / len(pol_ms_vals)

    gates = {
        "F1a_fresh24_improve_and_wins": (
            delta_pct <= -float(gates_cfg["fresh_min_improve_pct"])
            and wins >= int(gates_cfg["fresh_min_wins"])
        ),
        "F1b_fresh24_tail_and_zero_new_5k": (
            len(tail_violations) == 0 and len(new_5k_breaches) == 0
        ),
        "F1c_fresh24_peak_excursion": len(peak_violations) == 0,
        "F1d_fresh24_policy_ms_le_5ms": (
            mean_pol_ms <= float(gates_cfg["fresh_max_policy_ms_per_step"])
        ),
    }
    failed = [name for name, ok in gates.items() if not ok]
    return {
        "status": "PASS" if not failed else "FAIL",
        "gates": gates,
        "failed_gates": failed,
        "v6_mean_mae": v6_mean,
        "v3_mean_mae": v3_mean,
        "delta_pct": delta_pct,
        "wins": wins,
        "n_scenarios": len(scenarios),
        "total_v6_gt5k_steps": total_v6_gt5k,
        "total_v3_gt5k_steps": total_v3_gt5k,
        "tail_violations": tail_violations,
        "new_5k_breaches": new_5k_breaches,
        "peak_violations": peak_violations,
        "max_worst_k": max_wk,
        "worst_wk_scenario": worst_wk_sid,
        "max_worst_k_delta_k": max_dwk,
        "worst_dwk_scenario": worst_dwk_sid,
        "mean_policy_ms_per_step": mean_pol_ms,
        "per_scenario": per_scenario,
    }


def evaluate_longitudinal_bank(
    v6_eps: dict[str, dict[str, Any]],
    v3_eps: dict[str, dict[str, Any]],
    scenarios: list[dict[str, Any]],
    gates_cfg: dict[str, Any],
    expected_v6_hash: str,
) -> dict[str, Any]:
    """Evaluate longitudinal `conf-15 + audit-18` non-regression gates `G1–G6`.

    Args:
        v6_eps: Cached V6 winner episodes on `conf-15 + audit-18`.
        v3_eps: Locked Stage 3E `V3_Anchor` episodes on `conf-15 + audit-18`.
        scenarios: Ordered list of 33 longitudinal scenarios.
        gates_cfg: Pre-registered gate thresholds.
        expected_v6_hash: Locked V6 code hash.

    Returns:
        Complete longitudinal `G1–G6` gate evaluation dictionary.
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
    worst_dwk_sid = ""
    max_wk = 0.0
    worst_wk_sid = ""
    cliff_violations: list[str] = []
    pol_ms_vals: list[float] = []
    per_scenario: dict[str, dict[str, Any]] = {}
    by_station: dict[str, list[float]] = {}

    floor_k = float(gates_cfg["cliff_floor_k"])
    dwk_cap = float(gates_cfg["max_worst_k_delta_k"])
    abs_wk_cap = float(gates_cfg["max_abs_worst_k"])

    for scen in scenarios:
        sid = str(scen["scenario_id"])
        tier = str(scen["tier"])
        station = str(scen["station"])
        ep = v6_eps[sid]
        v3 = v3_eps[sid]
        assert ep.get("code_hash") == expected_v6_hash, f"V6 hash drift on {sid}"

        c_mae = float(ep["mae_vs_zero"])
        v_mae = float(v3["mae_vs_zero"])
        rel = 100.0 * (c_mae - v_mae) / max(v_mae, 1e-12)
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
            worst_dwk_sid = sid
        if c_wk > max_wk:
            max_wk = c_wk
            worst_wk_sid = sid

        allowed_wk = min(abs_wk_cap, max(floor_k, v_wk + dwk_cap))
        if c_wk > allowed_wk:
            cliff_violations.append(
                f"{sid} ({c_wk:.3f}K > {allowed_wk:.3f}K, V3={v_wk:.3f}K)"
            )

        pol_ms_vals.append(p_ms)
        by_station.setdefault(station, []).append(rel)
        per_scenario[sid] = {
            "v6_mae": round(c_mae, 8),
            "v3_mae": round(v_mae, 8),
            "delta_pct": round(rel, 4),
            "v6_gt5k_pct": round(c_gt5k, 5),
            "v6_worst_k": round(c_wk, 4),
            "v3_worst_k": round(v_wk, 4),
            "dwk": round(dwk, 4),
            "v6_pol_ms": round(p_ms, 3),
        }

    conf_mean = sum(conf_cand) / len(conf_cand)
    v3_conf_mean = sum(conf_v3) / len(conf_v3)
    audit_mean = sum(audit_cand) / len(audit_cand)
    v3_audit_mean = sum(audit_v3) / len(audit_v3)
    pooled_mean = (sum(conf_cand) + sum(audit_cand)) / 33.0
    v3_pooled_mean = (sum(conf_v3) + sum(audit_v3)) / 33.0

    conf_delta = 100.0 * (conf_mean - v3_conf_mean) / v3_conf_mean
    audit_delta = 100.0 * (audit_mean - v3_audit_mean) / v3_audit_mean
    pooled_delta = 100.0 * (pooled_mean - v3_pooled_mean) / v3_pooled_mean
    pooled_wins = conf_wins + audit_wins
    mean_pol_ms = sum(pol_ms_vals) / len(pol_ms_vals)

    gates = {
        "G1_conf15_mean_and_wins": (
            conf_mean <= v3_conf_mean
            and conf_wins >= int(gates_cfg["conf15_min_wins"])
        ),
        "G2_audit18_mean_and_wins": (
            audit_mean <= v3_audit_mean
            and audit_wins >= int(gates_cfg["audit18_min_wins"])
        ),
        "G3_pooled33_improve_and_wins": (
            pooled_delta <= -float(gates_cfg["pooled_min_improve_pct"])
            and pooled_wins >= int(gates_cfg["pooled_min_wins"])
        ),
        "G4_zero_gt5k_all33": max_gt5k <= float(gates_cfg["max_gt5k_pct"]),
        "G5_cliff_aware_peak_excursion": len(cliff_violations) == 0,
        "G6_policy_ms_le_5ms": (
            mean_pol_ms <= float(gates_cfg["max_policy_ms_per_step"])
        ),
    }
    failed = [name for name, ok in gates.items() if not ok]
    station_rel = {
        st: round(sum(vals) / len(vals), 4) for st, vals in sorted(by_station.items())
    }
    return {
        "status": "PASS" if not failed else "FAIL",
        "gates": gates,
        "failed_gates": failed,
        "conf15_mean_mae": conf_mean,
        "v3_conf15_mean_mae": v3_conf_mean,
        "conf15_delta_pct": conf_delta,
        "conf15_wins": conf_wins,
        "audit18_mean_mae": audit_mean,
        "v3_audit18_mean_mae": v3_audit_mean,
        "audit18_delta_pct": audit_delta,
        "audit18_wins": audit_wins,
        "pooled33_mean_mae": pooled_mean,
        "v3_pooled33_mean_mae": v3_pooled_mean,
        "pooled33_delta_pct": pooled_delta,
        "pooled33_wins": pooled_wins,
        "max_gt5k_pct": max_gt5k,
        "gt5k_scenarios": gt5k_scenarios,
        "max_worst_k": max_wk,
        "worst_wk_scenario": worst_wk_sid,
        "max_worst_k_delta_k": max_dwk,
        "worst_dwk_scenario": worst_dwk_sid,
        "cliff_violations": cliff_violations,
        "mean_policy_ms_per_step": mean_pol_ms,
        "station_mean_rel_delta_pct": station_rel,
        "per_scenario": per_scenario,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render concise Markdown report for Stage 6B dual-holdout results.

    Args:
        summary: Complete Stage 6B summary dictionary.

    Returns:
        Markdown report string.
    """
    dec = summary["decision"]
    fr = summary["fresh_v6_24"]
    lg = summary["longitudinal_33"]
    winner = summary["winner_config_id"]
    lines = [
        f"# Stage 6B One-Shot Dual-Holdout Summary: `{summary['holdout_id']}`",
        "",
        f"- **Decision:** `{dec['decision_code']}` -> "
        f"Slot A = `{dec['selected_slot_a']}`",
        f"- **Final 2-Slot Portfolio:** `{dec['portfolio']}`",
        f"- **Candidate Evaluated:** `{winner}` (`V6={summary['expected_v6_hash']}`)",
        f"- **Frozen Hashes:** `V5={summary['expected_v5_hash']}` | "
        f"`V4={summary['expected_v4_hash']}` | "
        f"`V3={summary['expected_v3_hash']}` | `V2={summary['expected_v2_hash']}`",
        f"- **Complete Tasks:** `{summary['complete_tasks']}/{summary['total_tasks']}`",
        "",
        "## 1. Primary Unseen Bank: `fresh_v6-24` (`k = 1`, Gates `F1a–F1d`)",
        f"- **Status:** **`{fr['status']}`** | Failed: `{fr['failed_gates']}`",
        f"- **MAE:** {winner} `{fr['v6_mean_mae']:.6f}` vs "
        f"V3 `{fr['v3_mean_mae']:.6f}` "
        f"(`{fr['delta_pct']:+.2f}%`, `{fr['wins']}/{fr['n_scenarios']}` wins)",
        f"- **Tail (`>5K`):** {winner} total `{fr['total_v6_gt5k_steps']}` vs "
        f"V3 `{fr['total_v3_gt5k_steps']}` | "
        f"tail_violations=`{fr['tail_violations']}` | "
        f"new_5k=`{fr['new_5k_breaches']}`",
        f"- **Peak (`wK`):** max `{fr['max_worst_k']:.2f} K` "
        f"(`{fr['worst_wk_scenario']}`), "
        f"max dWK `{fr['max_worst_k_delta_k']:+.2f} K` "
        f"(`{fr['worst_dwk_scenario']}`), "
        f"peak_violations=`{fr['peak_violations']}` | "
        f"`pol_ms={fr['mean_policy_ms_per_step']:.2f}`",
        "",
        "## 2. Longitudinal Bank: `conf-15 + audit-18` (5th touch, Gates `G1–G6`)",
        f"- **Status:** **`{lg['status']}`** | Failed: `{lg['failed_gates']}`",
        f"- **`conf-15`:** `{lg['conf15_mean_mae']:.6f}` "
        f"(`{lg['conf15_delta_pct']:+.2f}%`, `{lg['conf15_wins']}/15` wins)",
        f"- **`audit-18`:** `{lg['audit18_mean_mae']:.6f}` "
        f"(`{lg['audit18_delta_pct']:+.2f}%`, `{lg['audit18_wins']}/18` wins)",
        f"- **`pooled-33`:** `{lg['pooled33_mean_mae']:.6f}` "
        f"(`{lg['pooled33_delta_pct']:+.2f}%`, `{lg['pooled33_wins']}/33` wins)",
        f"- **Safety & Latency:** max `>5K` `{lg['max_gt5k_pct']:.3f}%`, "
        f"max `wK` `{lg['max_worst_k']:.2f} K` (`{lg['worst_wk_scenario']}`), "
        f"max `dWK` `{lg['max_worst_k_delta_k']:+.2f} K` "
        f"(`{lg['worst_dwk_scenario']}`), "
        f"cliff_violations=`{lg['cliff_violations']}`, "
        f"`pol_ms={lg['mean_policy_ms_per_step']:.2f}`",
        f"- **Stations:** `{lg['station_mean_rel_delta_pct']}`",
    ]
    return "\n".join(lines) + "\n"


def summarize_holdout(
    manifest_path: pathlib.Path,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """Aggregate all 81 cached Stage 6B rollouts and emit `summary.{json,md}`.

    Args:
        manifest_path: Path to `reports/holdout/v6_stage6b/manifest.json`.
        repo_root: Repository root directory.

    Returns:
        Complete Stage 6B summary dictionary.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    winner_cid = str(manifest["winner_config_id"])
    fresh_scens = manifest["fresh_scenarios"]
    long_scens = manifest["longitudinal_scenarios"]
    v3_long_eps = load_v3_longitudinal_reference(
        repo_root, manifest["v3_reference"], long_scens
    )

    missing: list[str] = []
    v6_fresh: dict[str, dict[str, Any]] = {}
    v3_fresh: dict[str, dict[str, Any]] = {}
    v6_long: dict[str, dict[str, Any]] = {}
    complete_tasks = 0

    for task in manifest["tasks"]:
        cid = str(task["config_id"])
        scen = task["scenario"]
        sid = str(scen["scenario_id"])
        bank = str(scen["bank"])
        cpath = (
            manifest_path.parent
            / "cache"
            / bank
            / cid
            / f"{sid.replace('/', '__')}.json"
        )
        if not cpath.exists():
            missing.append(f"{bank}:{cid}:{sid}")
            continue
        ep = json.loads(cpath.read_text(encoding="utf-8"))
        complete_tasks += 1
        if bank == "fresh_v6_24" and cid == winner_cid:
            v6_fresh[sid] = ep
        elif bank == "fresh_v6_24" and cid == "V3_Anchor":
            v3_fresh[sid] = ep
        elif bank == "longitudinal_33" and cid == winner_cid:
            v6_long[sid] = ep

    if missing:
        raise RuntimeError(
            f"Stage 6B incomplete: missing {len(missing)} tasks "
            f"(first 5: {missing[:5]})"
        )

    fresh_eval = evaluate_fresh_bank(
        v6_eps=v6_fresh,
        v3_eps=v3_fresh,
        scenarios=fresh_scens,
        gates_cfg=manifest["gates"],
        expected_v6_hash=str(manifest["expected_v6_hash"]),
        expected_v3_hash=str(manifest["expected_v3_hash"]),
    )
    long_eval = evaluate_longitudinal_bank(
        v6_eps=v6_long,
        v3_eps=v3_long_eps,
        scenarios=long_scens,
        gates_cfg=manifest["gates"],
        expected_v6_hash=str(manifest["expected_v6_hash"]),
    )

    all_passed = fresh_eval["status"] == "PASS" and long_eval["status"] == "PASS"
    if all_passed:
        decision = {
            "decision_code": "PROMOTE_V6_SLOT_A",
            "selected_slot_a": winner_cid,
            "selected_policy_kwargs": manifest["configs"][winner_cid]["policy_kwargs"],
            "portfolio": [winner_cid, "Locked_V3_59971136"],
            "rationale": (
                f"{winner_cid} passed all 10 pre-registered gates (F1a–F1d & G1–G6)."
            ),
        }
    else:
        decision = {
            "decision_code": "NO_V6_SUBMISSION",
            "selected_slot_a": None,
            "selected_policy_kwargs": None,
            "portfolio": ["Locked_V3_59971136", "Locked_V2_59272988"],
            "rationale": (
                f"Zero-waiver reject: fresh failed={fresh_eval['failed_gates']}, "
                f"longitudinal failed={long_eval['failed_gates']}."
            ),
        }

    summary = {
        "holdout_id": str(manifest["holdout_id"]),
        "holdout_protocol": str(manifest["holdout_protocol"]),
        "winner_config_id": winner_cid,
        "expected_v2_hash": str(manifest["expected_v2_hash"]),
        "expected_v3_hash": str(manifest["expected_v3_hash"]),
        "expected_v4_hash": str(manifest["expected_v4_hash"]),
        "expected_v5_hash": str(manifest["expected_v5_hash"]),
        "expected_v6_hash": str(manifest["expected_v6_hash"]),
        "total_tasks": int(manifest["n_tasks"]),
        "complete_tasks": complete_tasks,
        "fresh_v6_24": fresh_eval,
        "longitudinal_33": long_eval,
        "decision": decision,
    }
    atomic_write_json(manifest_path.parent / "summary.json", summary)
    (manifest_path.parent / "summary.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )
    return summary


def main() -> None:
    """CLI entry point for SLURM Stage 6B dual-holdout gather job."""
    parser = argparse.ArgumentParser(description="Summarize Stage 6B holdout results.")
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    summary = summarize_holdout(pathlib.Path(args.manifest), repo_root=REPO_ROOT)
    print(render_markdown(summary))


if __name__ == "__main__":
    main()
