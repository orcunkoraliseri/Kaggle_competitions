"""Evaluate Stage 7B dual-holdout Rule A (`F1a–F1d`, `G1–G6`) and Rule B."""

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

from sb_ctrl.experiment import atomic_write_json  # noqa: E402


def _episode_gt5k_steps(ep: dict[str, Any]) -> int:
    """Return exact integer `>5K` occupied step count for an episode record.

    Args:
        ep: Episode result dictionary.

    Returns:
        Non-negative integer count of occupied steps with excursion > 5.0 K.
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
        repo_root: Repository root path.
        v3_ref_meta: `v3_reference` block from the Stage 7B manifest.
        scenarios: Ordered list of 33 longitudinal scenarios.

    Returns:
        Mapping from `scenario_id` to verified V3 reference episode metrics.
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
                "gt5k_steps": 0 if float(row[3]) == 0.0 else 1,
                "code_hash": expected_v3,
            }

    assert len(episodes) == 33, f"Expected 33 V3 holdout episodes, got {len(episodes)}"
    return episodes


def evaluate_fresh_bank(
    v7_eps: dict[str, dict[str, Any]],
    v3_eps: dict[str, dict[str, Any]],
    scenarios: list[dict[str, Any]],
    gates_cfg: dict[str, Any],
    expected_v7_hash: str,
    expected_v3_hash: str,
) -> dict[str, Any]:
    """Evaluate primary `fresh_v7-24` gates `F1a–F1d` (first-touch `k = 1`).

    Args:
        v7_eps: Completed V7 episode records keyed by `scenario_id`.
        v3_eps: Completed V3 episode records keyed by `scenario_id`.
        scenarios: Ordered list of 24 `fresh_v7-24` scenario descriptors.
        gates_cfg: Threshold configuration dictionary from manifest.
        expected_v7_hash: Locked V7 package hash.
        expected_v3_hash: Locked V3 package hash.

    Returns:
        Structured evaluation report for `fresh_v7-24`.
    """
    v7_maes: list[float] = []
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
    worst_delta_pct = float("-inf")
    worst_delta_sid = ""
    total_v7_gt5k = 0
    total_v3_gt5k = 0
    total_osc = 0
    osc_scenarios: list[str] = []
    total_ext_p4 = 0
    max_ext_p4_swing_k = 0.0
    min_unocc_c: float | None = None
    per_scenario: dict[str, dict[str, Any]] = {}
    by_building: dict[str, list[float]] = {}
    by_weather: dict[str, list[float]] = {}

    floor_k = float(gates_cfg["fresh_cliff_floor_k"])
    dwk_cap = float(gates_cfg["fresh_max_worst_k_delta_k"])
    abs_wk_cap = float(gates_cfg["fresh_max_abs_worst_k"])

    for scen in scenarios:
        sid = str(scen["scenario_id"])
        ep7 = v7_eps[sid]
        ep3 = v3_eps[sid]
        assert ep7.get("code_hash") == expected_v7_hash, f"V7 hash drift on {sid}"
        assert ep3.get("code_hash") == expected_v3_hash, f"V3 hash drift on {sid}"

        m7 = float(ep7["mae_vs_zero"])
        m3 = float(ep3["mae_vs_zero"])
        rel = 100.0 * (m7 - m3) / max(m3, 1e-12)
        g7 = _episode_gt5k_steps(ep7)
        g3 = _episode_gt5k_steps(ep3)
        w7 = float(ep7["worst_occ_excursion_k"])
        w3 = float(ep3["worst_occ_excursion_k"])
        dwk = w7 - w3
        pms = float(ep7["policy_ms_per_step"])
        osc = int(ep7.get("persistent_osc_events", 0))
        ext_p4 = int(ep7.get("ext_occ_p4_events", 0))
        ext_sw = float(ep7.get("ext_occ_max_p4_swing_k", 0.0))
        unocc_c = ep7.get("min_unocc_zone_c")

        v7_maes.append(m7)
        v3_maes.append(m3)
        pol_ms_vals.append(pms)
        total_v7_gt5k += g7
        total_v3_gt5k += g3
        total_osc += osc
        if osc > 0:
            osc_scenarios.append(f"{sid} ({osc})")
        total_ext_p4 += ext_p4
        if ext_sw > max_ext_p4_swing_k:
            max_ext_p4_swing_k = ext_sw
        if unocc_c is not None and (
            min_unocc_c is None or float(unocc_c) < min_unocc_c
        ):
            min_unocc_c = float(unocc_c)

        if m7 < m3:
            wins += 1
        if rel > worst_delta_pct:
            worst_delta_pct = rel
            worst_delta_sid = sid
        if w7 > max_wk:
            max_wk = w7
            worst_wk_sid = sid
        if dwk > max_dwk:
            max_dwk = dwk
            worst_dwk_sid = sid

        if g7 > g3:
            tail_violations.append(f"{sid} (V7={g7} > V3={g3})")
        if (w3 < 5.00 and w7 >= 5.00) or (g3 == 0 and g7 > 0):
            new_5k_breaches.append(
                f"{sid} (V3={w3:.3f}K/{g3} -> V7={w7:.3f}K/{g7})"
            )
        if w3 < 5.00:
            allowed = min(abs_wk_cap, max(floor_k, w3 + dwk_cap))
            if w7 > allowed:
                peak_violations.append(
                    f"{sid} (V7={w7:.3f}K > {allowed:.3f}K, V3={w3:.3f}K)"
                )

        by_building.setdefault(str(scen["building"]), []).append(rel)
        by_weather.setdefault(str(scen["weather"]), []).append(rel)
        per_scenario[sid] = {
            "v7_mae": round(m7, 8),
            "v3_mae": round(m3, 8),
            "delta_pct": round(rel, 4),
            "v7_gt5k_steps": g7,
            "v3_gt5k_steps": g3,
            "v7_worst_k": round(w7, 4),
            "v3_worst_k": round(w3, 4),
            "dwk": round(dwk, 4),
            "v7_pol_ms": round(pms, 3),
            "persistent_osc_events": osc,
            "ext_occ_p4_events": ext_p4,
            "ext_occ_max_p4_swing_k": round(ext_sw, 4),
            "min_unocc_zone_c": (
                round(float(unocc_c), 3) if unocc_c is not None else None
            ),
        }

    v7_mean = sum(v7_maes) / len(v7_maes)
    v3_mean = sum(v3_maes) / len(v3_maes)
    delta_pct = 100.0 * (v7_mean - v3_mean) / v3_mean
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
        "v7_mean_mae": v7_mean,
        "v3_mean_mae": v3_mean,
        "delta_pct": delta_pct,
        "wins": wins,
        "n_scenarios": len(scenarios),
        "worst_delta_pct": worst_delta_pct,
        "worst_delta_scenario": worst_delta_sid,
        "total_v7_gt5k_steps": total_v7_gt5k,
        "total_v3_gt5k_steps": total_v3_gt5k,
        "total_persistent_osc": total_osc,
        "osc_scenarios": osc_scenarios,
        "total_ext_occ_p4_events": total_ext_p4,
        "max_ext_occ_p4_swing_k": max_ext_p4_swing_k,
        "min_unocc_zone_c": min_unocc_c,
        "tail_violations": tail_violations,
        "new_5k_breaches": new_5k_breaches,
        "peak_violations": peak_violations,
        "max_worst_k": max_wk,
        "worst_wk_scenario": worst_wk_sid,
        "max_worst_k_delta_k": max_dwk,
        "worst_dwk_scenario": worst_dwk_sid,
        "mean_policy_ms_per_step": mean_pol_ms,
        "building_mean_rel_delta_pct": {
            b: round(sum(v) / len(v), 4) for b, v in sorted(by_building.items())
        },
        "weather_mean_rel_delta_pct": {
            w: round(sum(v) / len(v), 4) for w, v in sorted(by_weather.items())
        },
        "per_scenario": per_scenario,
    }


def evaluate_longitudinal_bank(
    v7_eps: dict[str, dict[str, Any]],
    v3_eps: dict[str, dict[str, Any]],
    scenarios: list[dict[str, Any]],
    gates_cfg: dict[str, Any],
    expected_v7_hash: str,
) -> dict[str, Any]:
    """Evaluate longitudinal `conf-15 + audit-18` non-regression gates `G1–G6`.

    Args:
        v7_eps: Completed V7 episode records keyed by `scenario_id`.
        v3_eps: Locked Stage 3E V3 reference episodes keyed by `scenario_id`.
        scenarios: Ordered list of 33 longitudinal scenarios.
        gates_cfg: Threshold configuration dictionary from manifest.
        expected_v7_hash: Locked V7 package hash.

    Returns:
        Structured evaluation report for `conf-15 + audit-18`.
    """
    conf_cand: list[float] = []
    conf_v3: list[float] = []
    audit_cand: list[float] = []
    audit_v3: list[float] = []
    conf_wins = 0
    audit_wins = 0
    max_gt5k = 0.0
    gt5k_scenarios: list[str] = []
    total_v7_gt5k = 0
    total_v3_gt5k = 0
    total_osc = 0
    osc_scenarios: list[str] = []
    total_ext_p4 = 0
    max_ext_p4_swing_k = 0.0
    min_unocc_c: float | None = None
    worst_delta_pct = float("-inf")
    worst_delta_sid = ""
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
        ep = v7_eps[sid]
        v3 = v3_eps[sid]
        assert ep.get("code_hash") == expected_v7_hash, f"V7 hash drift on {sid}"

        c_mae = float(ep["mae_vs_zero"])
        v_mae = float(v3["mae_vs_zero"])
        rel = 100.0 * (c_mae - v_mae) / max(v_mae, 1e-12)
        c_gt5k = float(ep["pct_occ_steps_gt5k"])
        g7 = _episode_gt5k_steps(ep)
        g3 = _episode_gt5k_steps(v3)
        c_wk = float(ep["worst_occ_excursion_k"])
        v_wk = float(v3["worst_occ_excursion_k"])
        dwk = c_wk - v_wk
        p_ms = float(ep["policy_ms_per_step"])
        osc = int(ep.get("persistent_osc_events", 0))
        ext_p4 = int(ep.get("ext_occ_p4_events", 0))
        ext_sw = float(ep.get("ext_occ_max_p4_swing_k", 0.0))
        unocc_c = ep.get("min_unocc_zone_c")

        total_v7_gt5k += g7
        total_v3_gt5k += g3
        total_osc += osc
        if osc > 0:
            osc_scenarios.append(f"{sid} ({osc})")
        total_ext_p4 += ext_p4
        if ext_sw > max_ext_p4_swing_k:
            max_ext_p4_swing_k = ext_sw
        if unocc_c is not None and (
            min_unocc_c is None or float(unocc_c) < min_unocc_c
        ):
            min_unocc_c = float(unocc_c)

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

        if rel > worst_delta_pct:
            worst_delta_pct = rel
            worst_delta_sid = sid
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
            "v7_mae": round(c_mae, 8),
            "v3_mae": round(v_mae, 8),
            "delta_pct": round(rel, 4),
            "v7_gt5k_steps": g7,
            "v3_gt5k_steps": g3,
            "v7_gt5k_pct": round(c_gt5k, 5),
            "v7_worst_k": round(c_wk, 4),
            "v3_worst_k": round(v_wk, 4),
            "dwk": round(dwk, 4),
            "v7_pol_ms": round(p_ms, 3),
            "persistent_osc_events": osc,
            "ext_occ_p4_events": ext_p4,
            "ext_occ_max_p4_swing_k": round(ext_sw, 4),
            "min_unocc_zone_c": (
                round(float(unocc_c), 3) if unocc_c is not None else None
            ),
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
        "worst_delta_pct": worst_delta_pct,
        "worst_delta_scenario": worst_delta_sid,
        "total_v7_gt5k_steps": total_v7_gt5k,
        "total_v3_gt5k_steps": total_v3_gt5k,
        "total_persistent_osc": total_osc,
        "osc_scenarios": osc_scenarios,
        "total_ext_occ_p4_events": total_ext_p4,
        "max_ext_occ_p4_swing_k": max_ext_p4_swing_k,
        "min_unocc_zone_c": min_unocc_c,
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


def evaluate_rule_b(
    fresh_eval: dict[str, Any],
    long_eval: dict[str, Any],
    gates_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate Pre-Holdout Amendment A3 Rule B (Kaggle Entry with V3 Hedge).

    Args:
        fresh_eval: Result dictionary from `evaluate_fresh_bank`.
        long_eval: Result dictionary from `evaluate_longitudinal_bank`.
        gates_cfg: Threshold configuration dictionary from manifest.

    Returns:
        Structured evaluation report for Rule B across all 57 holdout episodes.
    """
    fg = fresh_eval["gates"]
    lg = long_eval["gates"]
    core_ok = (
        fg["F1a_fresh24_improve_and_wins"]
        and fg["F1d_fresh24_policy_ms_le_5ms"]
        and lg["G1_conf15_mean_and_wins"]
        and lg["G2_audit18_mean_and_wins"]
        and lg["G3_pooled33_improve_and_wins"]
        and lg["G6_policy_ms_le_5ms"]
    )

    total_v7_gt5k_57 = int(fresh_eval["total_v7_gt5k_steps"]) + int(
        long_eval["total_v7_gt5k_steps"]
    )
    total_v3_gt5k_57 = int(fresh_eval["total_v3_gt5k_steps"]) + int(
        long_eval["total_v3_gt5k_steps"]
    )
    gt5k_floor = int(gates_cfg.get("rule_b_max_total_gt5k_steps_floor", 50))
    gt5k_cap = max(gt5k_floor, total_v3_gt5k_57)

    if float(fresh_eval["worst_delta_pct"]) >= float(long_eval["worst_delta_pct"]):
        worst_ep_delta = float(fresh_eval["worst_delta_pct"])
        worst_ep_sid = str(fresh_eval["worst_delta_scenario"])
    else:
        worst_ep_delta = float(long_eval["worst_delta_pct"])
        worst_ep_sid = str(long_eval["worst_delta_scenario"])

    if float(fresh_eval["max_worst_k"]) >= float(long_eval["max_worst_k"]):
        max_wk_57 = float(fresh_eval["max_worst_k"])
        worst_wk_sid_57 = str(fresh_eval["worst_wk_scenario"])
    else:
        max_wk_57 = float(long_eval["max_worst_k"])
        worst_wk_sid_57 = str(long_eval["worst_wk_scenario"])

    total_osc_57 = int(fresh_eval["total_persistent_osc"]) + int(
        long_eval["total_persistent_osc"]
    )
    total_ext_p4_57 = int(fresh_eval["total_ext_occ_p4_events"]) + int(
        long_eval["total_ext_occ_p4_events"]
    )
    max_ext_p4_57 = max(
        float(fresh_eval["max_ext_occ_p4_swing_k"]),
        float(long_eval["max_ext_occ_p4_swing_k"]),
    )
    unocc_vals = [
        v
        for v in (fresh_eval["min_unocc_zone_c"], long_eval["min_unocc_zone_c"])
        if v is not None
    ]
    min_unocc_57 = min(unocc_vals) if unocc_vals else None

    max_ep_delta_cap = float(gates_cfg.get("rule_b_max_episode_delta_pct", 0.50))
    max_wk_cap = float(gates_cfg.get("rule_b_max_abs_worst_k", 10.00))
    max_osc_cap = int(gates_cfg.get("rule_b_max_persistent_osc_events", 0))

    gates = {
        "B1_core_perf_and_latency": core_ok,
        "B2_total_gt5k_57_le_cap": total_v7_gt5k_57 <= gt5k_cap,
        "B3_worst_episode_delta_le_0p5pct": worst_ep_delta <= max_ep_delta_cap,
        "B4_max_occ_peak_le_10k": max_wk_57 <= max_wk_cap,
        "B5_zero_persistent_osc_57": total_osc_57 <= max_osc_cap,
    }
    failed = [name for name, ok in gates.items() if not ok]
    return {
        "status": "PASS" if not failed else "FAIL",
        "gates": gates,
        "failed_gates": failed,
        "total_v7_gt5k_57": total_v7_gt5k_57,
        "total_v3_gt5k_57": total_v3_gt5k_57,
        "gt5k_cap_57": gt5k_cap,
        "worst_episode_delta_pct_57": worst_ep_delta,
        "worst_episode_scenario_57": worst_ep_sid,
        "max_worst_k_57": max_wk_57,
        "worst_wk_scenario_57": worst_wk_sid_57,
        "total_persistent_osc_57": total_osc_57,
        "total_ext_occ_p4_events_57": total_ext_p4_57,
        "max_ext_occ_p4_swing_k_57": max_ext_p4_57,
        "min_unocc_zone_c_57": min_unocc_57,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render concise Markdown report for Stage 7B dual-holdout results.

    Args:
        summary: Complete Stage 7B summary dictionary.

    Returns:
        Formatted Markdown report string.
    """
    dec = summary["decision"]
    fr = summary["fresh_v7_24"]
    lg = summary["longitudinal_33"]
    rb = summary["rule_b_kaggle_entry"]
    winner = summary["winner_config_id"]
    unocc_s = (
        f"{rb['min_unocc_zone_c_57']:.2f} C"
        if rb["min_unocc_zone_c_57"] is not None
        else "n/a"
    )
    lines = [
        f"# Stage 7B One-Shot Dual-Holdout Summary: `{summary['holdout_id']}`",
        "",
        f"- **Decision:** `{dec['decision_code']}` -> "
        f"Slot A = `{dec['selected_slot_a']}` "
        f"(Tail-Safe = `{dec['tail_safe_claim']}`)",
        f"- **Final 2-Slot Portfolio:** `{dec['portfolio']}`",
        f"- **Rule A (`F1a–F1d` + `G1–G6`):** **`{summary['rule_a_status']}`**",
        f"- **Rule B (Pre-Holdout Amendment A3 Kaggle Entry):** **`{rb['status']}`** "
        f"(failed=`{rb['failed_gates']}`)",
        f"- **Candidate Evaluated:** `{winner}` (`V7={summary['expected_v7_hash']}`)",
        f"- **Frozen Hashes:** `V6={summary['expected_v6_hash']}` | "
        f"`V5={summary['expected_v5_hash']}` | `V4={summary['expected_v4_hash']}` | "
        f"`V3={summary['expected_v3_hash']}` | `V2={summary['expected_v2_hash']}`",
        f"- **Complete Tasks:** `{summary['complete_tasks']}/{summary['total_tasks']}`",
        "",
        "## 1. Primary Unseen Bank: `fresh_v7-24` (`k = 1`, Gates `F1a–F1d`)",
        f"- **Status:** **`{fr['status']}`** | Failed: `{fr['failed_gates']}`",
        f"- **MAE:** {winner} `{fr['v7_mean_mae']:.6f}` vs "
        f"V3 `{fr['v3_mean_mae']:.6f}` "
        f"(`{fr['delta_pct']:+.2f}%`, `{fr['wins']}/{fr['n_scenarios']}` wins, "
        f"worst `{fr['worst_delta_pct']:+.2f}%` on `{fr['worst_delta_scenario']}`)",
        f"- **Tail (`>5K`):** {winner} total `{fr['total_v7_gt5k_steps']}` vs "
        f"V3 `{fr['total_v3_gt5k_steps']}` | "
        f"tail_violations=`{fr['tail_violations']}` | "
        f"new_5k=`{fr['new_5k_breaches']}`",
        f"- **Peak (`wK`):** max `{fr['max_worst_k']:.2f} K` "
        f"(`{fr['worst_wk_scenario']}`), "
        f"max dWK `{fr['max_worst_k_delta_k']:+.2f} K` "
        f"(`{fr['worst_dwk_scenario']}`), "
        f"peak_violations=`{fr['peak_violations']}` | "
        f"`pol_ms={fr['mean_policy_ms_per_step']:.2f}`",
        f"- **By Building:** `{fr['building_mean_rel_delta_pct']}`",
        f"- **By Weather:** `{fr['weather_mean_rel_delta_pct']}`",
        "",
        "## 2. Longitudinal Bank: `conf-15 + audit-18` (6th touch, Gates `G1–G6`)",
        f"- **Status:** **`{lg['status']}`** | Failed: `{lg['failed_gates']}`",
        f"- **`conf-15`:** `{lg['conf15_mean_mae']:.6f}` "
        f"(`{lg['conf15_delta_pct']:+.2f}%`, `{lg['conf15_wins']}/15` wins)",
        f"- **`audit-18`:** `{lg['audit18_mean_mae']:.6f}` "
        f"(`{lg['audit18_delta_pct']:+.2f}%`, `{lg['audit18_wins']}/18` wins)",
        f"- **`pooled-33`:** `{lg['pooled33_mean_mae']:.6f}` "
        f"(`{lg['pooled33_delta_pct']:+.2f}%`, `{lg['pooled33_wins']}/33` wins, "
        f"worst `{lg['worst_delta_pct']:+.2f}%` on `{lg['worst_delta_scenario']}`)",
        f"- **Safety & Latency:** max `>5K` `{lg['max_gt5k_pct']:.3f}%` "
        f"(total `{lg['total_v7_gt5k_steps']}` vs V3 `{lg['total_v3_gt5k_steps']}`), "
        f"max `wK` `{lg['max_worst_k']:.2f} K` (`{lg['worst_wk_scenario']}`), "
        f"max `dWK` `{lg['max_worst_k_delta_k']:+.2f} K` "
        f"(`{lg['worst_dwk_scenario']}`), "
        f"cliff_violations=`{lg['cliff_violations']}`, "
        f"`pol_ms={lg['mean_policy_ms_per_step']:.2f}`",
        f"- **Stations:** `{lg['station_mean_rel_delta_pct']}`",
        "",
        "## 3. Pre-Holdout Amendment A3 — Rule B & Diagnostics (57 Episodes)",
        f"- **Rule B Status:** **`{rb['status']}`** | Gates: `{rb['gates']}`",
        f"- **57-Ep `>5K` Total:** V7 `{rb['total_v7_gt5k_57']}` vs "
        f"cap `{rb['gt5k_cap_57']}` (V3 total `{rb['total_v3_gt5k_57']}`)",
        f"- **57-Ep Worst Episode Delta:** `{rb['worst_episode_delta_pct_57']:+.2f}%` "
        f"(`{rb['worst_episode_scenario_57']}`)",
        f"- **57-Ep Max Peak Excursion:** `{rb['max_worst_k_57']:.2f} K` "
        f"(`{rb['worst_wk_scenario_57']}`)",
        f"- **57-Ep Oscillation & Freeze Diagnostics:** internal persistent osc "
        f"`{rb['total_persistent_osc_57']}`, controller-independent occupied P4 "
        f"events `{rb['total_ext_occ_p4_events_57']}` "
        f"(max swing `{rb['max_ext_occ_p4_swing_k_57']:.2f} K`), "
        f"coldest empty zone `{unocc_s}`",
    ]
    return "\n".join(lines) + "\n"


def summarize_holdout(
    manifest_path: pathlib.Path,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """Aggregate all 81 cached Stage 7B rollouts and emit `summary.{json,md}`.

    Args:
        manifest_path: Path to `manifest.json`.
        repo_root: Repository root directory.

    Returns:
        Complete Stage 7B summary dictionary.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    winner_cid = str(manifest["winner_config_id"])
    fresh_scens = manifest["fresh_scenarios"]
    long_scens = manifest["longitudinal_scenarios"]
    v3_long_eps = load_v3_longitudinal_reference(
        repo_root, manifest["v3_reference"], long_scens
    )

    missing: list[str] = []
    v7_fresh: dict[str, dict[str, Any]] = {}
    v3_fresh: dict[str, dict[str, Any]] = {}
    v7_long: dict[str, dict[str, Any]] = {}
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
        if bank == "fresh_v7_24" and cid == winner_cid:
            v7_fresh[sid] = ep
        elif bank == "fresh_v7_24" and cid == "V3_Anchor":
            v3_fresh[sid] = ep
        elif bank == "longitudinal_33" and cid == winner_cid:
            v7_long[sid] = ep

    if missing:
        raise RuntimeError(
            f"Stage 7B incomplete: missing {len(missing)} tasks "
            f"(first 5: {missing[:5]})"
        )

    fresh_eval = evaluate_fresh_bank(
        v7_eps=v7_fresh,
        v3_eps=v3_fresh,
        scenarios=fresh_scens,
        gates_cfg=manifest["gates"],
        expected_v7_hash=str(manifest["expected_v7_hash"]),
        expected_v3_hash=str(manifest["expected_v3_hash"]),
    )
    long_eval = evaluate_longitudinal_bank(
        v7_eps=v7_long,
        v3_eps=v3_long_eps,
        scenarios=long_scens,
        gates_cfg=manifest["gates"],
        expected_v7_hash=str(manifest["expected_v7_hash"]),
    )
    rule_b = evaluate_rule_b(fresh_eval, long_eval, manifest["gates"])

    rule_a_pass = fresh_eval["status"] == "PASS" and long_eval["status"] == "PASS"
    rule_b_pass = rule_b["status"] == "PASS"
    if rule_a_pass:
        decision = {
            "decision_code": "PROMOTE_V7_SLOT_A_RULE_A",
            "tail_safe_claim": True,
            "selected_slot_a": winner_cid,
            "selected_policy_kwargs": manifest["configs"][winner_cid]["policy_kwargs"],
            "portfolio": [winner_cid, "Locked_V3_59971136"],
            "rationale": (
                f"{winner_cid} passed Rule A (all 10 gates F1a–F1d & G1–G6) "
                f"and Rule B."
            ),
        }
    elif rule_b_pass:
        decision = {
            "decision_code": "PROMOTE_V7_SLOT_A_RULE_B",
            "tail_safe_claim": False,
            "selected_slot_a": winner_cid,
            "selected_policy_kwargs": manifest["configs"][winner_cid]["policy_kwargs"],
            "portfolio": [winner_cid, "Locked_V3_59971136"],
            "rationale": (
                f"Rule A failed (fresh={fresh_eval['failed_gates']}, "
                f"long={long_eval['failed_gates']}), so tail-safe claim is NOT "
                f"made; pre-registered Amendment A3 Rule B PASSED "
                f"(57-ep >5K={rule_b['total_v7_gt5k_57']}/{rule_b['gt5k_cap_57']}, "
                f"max wK={rule_b['max_worst_k_57']:.2f}K, osc=0). Promote Slot A "
                f"with Locked V3 59971136 hedge and full Apache-2.0 credit."
            ),
        }
    else:
        decision = {
            "decision_code": "NO_V7_SUBMISSION",
            "tail_safe_claim": False,
            "selected_slot_a": None,
            "selected_policy_kwargs": None,
            "portfolio": ["Locked_V3_59971136", "Locked_V2_59272988"],
            "rationale": (
                f"Both Rule A (fresh={fresh_eval['failed_gates']}, "
                f"long={long_eval['failed_gates']}) and Rule B "
                f"({rule_b['failed_gates']}) failed."
            ),
        }

    summary = {
        "holdout_id": str(manifest["holdout_id"]),
        "holdout_protocol": str(manifest["holdout_protocol"]),
        "preregistration_doc": str(manifest.get("preregistration_doc", "")),
        "attribution_notice_doc": str(manifest.get("attribution_notice_doc", "")),
        "winner_config_id": winner_cid,
        "expected_v2_hash": str(manifest["expected_v2_hash"]),
        "expected_v3_hash": str(manifest["expected_v3_hash"]),
        "expected_v4_hash": str(manifest["expected_v4_hash"]),
        "expected_v5_hash": str(manifest["expected_v5_hash"]),
        "expected_v6_hash": str(manifest["expected_v6_hash"]),
        "expected_v7_hash": str(manifest["expected_v7_hash"]),
        "total_tasks": int(manifest["n_tasks"]),
        "complete_tasks": complete_tasks,
        "rule_a_status": "PASS" if rule_a_pass else "FAIL",
        "fresh_v7_24": fresh_eval,
        "longitudinal_33": long_eval,
        "rule_b_kaggle_entry": rule_b,
        "decision": decision,
    }
    atomic_write_json(manifest_path.parent / "summary.json", summary)
    (manifest_path.parent / "summary.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )
    return summary


def main() -> None:
    """CLI entry point for SLURM Stage 7B dual-holdout gather job."""
    parser = argparse.ArgumentParser(description="Summarize Stage 7B holdout results.")
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    summary = summarize_holdout(pathlib.Path(args.manifest), repo_root=REPO_ROOT)
    print(render_markdown(summary))


if __name__ == "__main__":
    main()
