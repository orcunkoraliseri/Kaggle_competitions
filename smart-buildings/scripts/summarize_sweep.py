"""Summarize completed sweep cache with climate-balanced & fail-closed gates."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import atomic_write_json
from sb_ctrl.io import REPORTS_DIR

REGIMES = ("hot_cooling", "mild_shoulder", "cold_boiler", "ashp_ood")
TUNE_STATIONS = ("atlanta", "denver", "fairbanks", "phoenix", "singapore")


def _rel_delta_pct(cand: float, anchor: float) -> float:
    if abs(anchor) < 1e-12:
        return 0.0
    return (cand - anchor) / abs(anchor) * 100.0


def _unocc_ce(ep: dict[str, Any]) -> float:
    return float(ep["mean_c_term"]) * float(ep["unocc_energy_share"]) + float(
        ep["mean_e_term"]
    ) * float(ep["unocc_carbon_share"])


def _paired_bootstrap(
    anchor_vals: np.ndarray,
    cand_vals: np.ndarray,
    n_draws: int = 10000,
    seed: int = 20261215,
) -> dict[str, float]:
    diffs = cand_vals - anchor_vals
    n = len(diffs)
    if n == 0:
        return {
            "prob_beats_anchor": 0.0,
            "delta_p05": 0.0,
            "delta_p50": 0.0,
            "delta_p95": 0.0,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    boot_cand = cand_vals[idx].mean(axis=1)
    boot_anc = anchor_vals[idx].mean(axis=1)
    boot_pct = (boot_cand - boot_anc) / np.maximum(1e-12, np.abs(boot_anc)) * 100.0
    return {
        "prob_beats_anchor": float(np.mean(boot_cand < boot_anc)),
        "delta_p05": float(np.percentile(boot_pct, 5.0)),
        "delta_p50": float(np.percentile(boot_pct, 50.0)),
        "delta_p95": float(np.percentile(boot_pct, 95.0)),
    }


def _check_anchor_parity(
    anchor_eps: dict[str, dict[str, Any]],
    rollout_files: list[pathlib.Path],
) -> dict[str, Any]:
    ref_map: dict[str, float] = {}
    for p in rollout_files:
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for ep in data.get("episodes", []):
            ref_map[str(ep["scenario_id"])] = float(ep["mae_vs_zero"])
    common = sorted(set(anchor_eps) & set(ref_map))
    if not common:
        return {"checked_scenarios": 0, "max_abs_mae_diff": None}
    diffs = [abs(float(anchor_eps[s]["mae_vs_zero"]) - ref_map[s]) for s in common]
    return {"checked_scenarios": len(common), "max_abs_mae_diff": max(diffs)}


def evaluate_config_against_anchor(
    cfg: dict[str, Any],
    cand_eps: dict[str, dict[str, Any]],
    anchor_eps: dict[str, dict[str, Any]],
    scenarios: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute regime-balanced metrics and fail-closed gates for one complete config.

    Args:
        cfg: Config metadata dictionary from manifest.
        cand_eps: Map from `scenario_id` to episode metrics for this candidate.
        anchor_eps: Map from `scenario_id` to episode metrics for the anchor.
        scenarios: Ordered scenario metadata list from manifest.

    Returns:
        Aggregated comparison dictionary with pass/reject status.
    """
    sids = [str(s["scenario_id"]) for s in scenarios]
    anc_arr = np.array([float(anchor_eps[sid]["mae_vs_zero"]) for sid in sids])
    cnd_arr = np.array([float(cand_eps[sid]["mae_vs_zero"]) for sid in sids])

    regime_deltas: dict[str, float] = {}
    regime_maes: dict[str, float] = {}
    anc_regime_maes: dict[str, float] = {}
    for reg in REGIMES:
        rs = [str(s["scenario_id"]) for s in scenarios if s["regime"] == reg]
        c_m = float(np.mean([float(cand_eps[sid]["mae_vs_zero"]) for sid in rs]))
        a_m = float(np.mean([float(anchor_eps[sid]["mae_vs_zero"]) for sid in rs]))
        regime_maes[reg] = c_m
        anc_regime_maes[reg] = a_m
        regime_deltas[reg] = _rel_delta_pct(c_m, a_m)

    j_bal_abs_mae = float(np.mean([regime_maes[r] for r in REGIMES]))
    anc_j_bal_abs_mae = float(np.mean([anc_regime_maes[r] for r in REGIMES]))
    j_bal_abs_delta_pct = _rel_delta_pct(j_bal_abs_mae, anc_j_bal_abs_mae)
    j_bal_rel_delta_pct = float(np.mean([regime_deltas[r] for r in REGIMES]))

    tune_sids = [str(s["scenario_id"]) for s in scenarios if s["tier"] == "tune"]
    tune15_mae = float(
        np.mean([float(cand_eps[sid]["mae_vs_zero"]) for sid in tune_sids])
    )
    anc_tune15 = float(
        np.mean([float(anchor_eps[sid]["mae_vs_zero"]) for sid in tune_sids])
    )
    tune15_delta_pct = _rel_delta_pct(tune15_mae, anc_tune15)

    station_deltas: dict[str, float] = {}
    for st in TUNE_STATIONS:
        sts = [
            str(s["scenario_id"])
            for s in scenarios
            if s["tier"] == "tune" and s["station"] == st
        ]
        c_m = float(np.mean([float(cand_eps[sid]["mae_vs_zero"]) for sid in sts]))
        a_m = float(np.mean([float(anchor_eps[sid]["mae_vs_zero"]) for sid in sts]))
        station_deltas[st] = _rel_delta_pct(c_m, a_m)

    hot_sids = [
        str(s["scenario_id"]) for s in scenarios if s["regime"] == "hot_cooling"
    ]
    hot_ce_c = float(
        np.mean(
            [
                float(cand_eps[sid]["mean_c_term"])
                + float(cand_eps[sid]["mean_e_term"])
                for sid in hot_sids
            ]
        )
    )
    hot_ce_a = float(
        np.mean(
            [
                float(anchor_eps[sid]["mean_c_term"])
                + float(anchor_eps[sid]["mean_e_term"])
                for sid in hot_sids
            ]
        )
    )
    hot_ce_delta_pct = _rel_delta_pct(hot_ce_c, hot_ce_a)

    unocc_c = float(np.mean([_unocc_ce(cand_eps[sid]) for sid in sids]))
    unocc_a = float(np.mean([_unocc_ce(anchor_eps[sid]) for sid in sids]))
    r0609_c = float(
        np.mean(
            [
                float(cand_eps[sid]["mean_norm_regret_by_hour"]["06_09"])
                for sid in sids
            ]
        )
    )
    r0609_a = float(
        np.mean(
            [
                float(anchor_eps[sid]["mean_norm_regret_by_hour"]["06_09"])
                for sid in sids
            ]
        )
    )

    new_gt5k = sum(
        1
        for sid in sids
        if float(anchor_eps[sid]["pct_occ_steps_gt5k"]) == 0.0
        and float(cand_eps[sid]["pct_occ_steps_gt5k"]) > 0.0
    )
    worse_gt5k = sum(
        1
        for sid in sids
        if float(cand_eps[sid]["pct_occ_steps_gt5k"])
        > float(anchor_eps[sid]["pct_occ_steps_gt5k"]) + 1e-6
    )
    wk_deltas = [
        float(cand_eps[sid]["worst_occ_excursion_k"])
        - float(anchor_eps[sid]["worst_occ_excursion_k"])
        for sid in sids
    ]
    worst_k_delta_max = max(wk_deltas)
    max_worst_k = max(float(cand_eps[sid]["worst_occ_excursion_k"]) for sid in sids)

    pol_ms = float(
        np.mean([float(cand_eps[sid]["policy_ms_per_step"]) for sid in sids])
    )
    proj_h = float(
        np.mean([float(cand_eps[sid]["projected_259200_h"]) for sid in sids])
    )

    reasons: list[str] = []
    if any(v > 0.50 for v in station_deltas.values()) or any(
        v > 0.50 for v in regime_deltas.values()
    ):
        reasons.append("REGIME_REGRESS")
    if hot_ce_delta_pct > 0.0:
        reasons.append("HOT_CE_REGRESS")
    if new_gt5k > 0 or worse_gt5k > 0:
        reasons.append("NEW_GT5K")
    if worst_k_delta_max > 0.50:
        reasons.append("WORSTK_TAIL")
    if pol_ms > 5.0:
        reasons.append("LATENCY")

    boot = _paired_bootstrap(anc_arr, cnd_arr)
    return {
        "config_id": str(cfg["config_id"]),
        "description": str(cfg.get("description", "")),
        "policy": str(cfg["policy"]),
        "policy_kwargs": dict(cfg.get("policy_kwargs", {})),
        "n_scenarios": len(sids),
        "status": "PASS" if not reasons else f"REJECT:{','.join(reasons)}",
        "reject_reasons": reasons,
        "j_bal_abs_mae": j_bal_abs_mae,
        "j_bal_abs_delta_pct": j_bal_abs_delta_pct,
        "j_bal_rel_delta_pct": j_bal_rel_delta_pct,
        "tune15_mae": tune15_mae,
        "tune15_delta_pct": tune15_delta_pct,
        "regime_deltas_pct": regime_deltas,
        "tune_station_deltas_pct": station_deltas,
        "hot_ce_delta_pct": hot_ce_delta_pct,
        "unocc_ce_delta_pct": _rel_delta_pct(unocc_c, unocc_a),
        "regret_06_09_delta_pct": _rel_delta_pct(r0609_c, r0609_a),
        "new_gt5k_scenarios": new_gt5k,
        "worse_gt5k_scenarios": worse_gt5k,
        "worst_k_delta_max": worst_k_delta_max,
        "max_worst_k": max_worst_k,
        "wins_29": int(np.sum(cnd_arr < anc_arr)),
        "wins_tune15": sum(
            1
            for sid in tune_sids
            if float(cand_eps[sid]["mae_vs_zero"])
            < float(anchor_eps[sid]["mae_vs_zero"])
        ),
        "policy_ms_per_step": pol_ms,
        "projected_259200_h": proj_h,
        "per_scenario": {
            sid: [
                round(float(cand_eps[sid]["mae_vs_zero"]), 6),
                round(float(cand_eps[sid]["pct_occ_steps_gt5k"]), 4),
                round(float(cand_eps[sid]["worst_occ_excursion_k"]), 3),
            ]
            for sid in sids
        },
        **boot,
    }


def _load_config_episodes(
    cache_dir: pathlib.Path,
    cfg: dict[str, Any],
    scenarios: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    cid = str(cfg["config_id"])
    pol = str(cfg["policy"])
    kw = dict(cfg.get("policy_kwargs", {}))
    found: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    hashes: set[str] = set()

    for s in scenarios:
        sid = str(s["scenario_id"])
        ep_path = cache_dir / cid / f"{sid.replace('/', '__')}.json"
        if not ep_path.exists():
            missing.append(sid)
            continue
        ep = json.loads(ep_path.read_text(encoding="utf-8"))
        if ep.get("policy") != pol or ep.get("policy_kwargs") != kw:
            raise ValueError(f"Mismatched metadata in {ep_path}")
        if "code_hash" in ep:
            hashes.add(str(ep["code_hash"]))
        found[sid] = ep
    if len(hashes) > 1:
        raise ValueError(f"Mixed code_hash values in {cid}: {sorted(hashes)}")
    return found, missing


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Sweep Summary: `{summary['sweep_id']}`",
        "",
        f"- **Anchor parity:** `{summary['anchor_parity']}`",
        (
            f"- **Complete configs:** "
            f"`{summary['complete_configs']}/{summary['total_configs']}`"
        ),
        "",
        "| Config | Status | `J_rel%` | `J_abs%` | `tune15%` | `hotCE%` | "
        "`new>5K` | `max_dWK` | `wins29` | `pol_ms` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["rows"]:
        lines.append(
            f"| `{r['config_id']}` | `{r['status']}` | "
            f"{r['j_bal_rel_delta_pct']:+.2f}% | {r['j_bal_abs_delta_pct']:+.2f}% | "
            f"{r['tune15_delta_pct']:+.2f}% | {r['hot_ce_delta_pct']:+.2f}% | "
            f"{r['new_gt5k_scenarios']} | {r['worst_k_delta_max']:+.2f} | "
            f"{r['wins_29']}/{r['n_scenarios']} | {r['policy_ms_per_step']:.2f} |"
        )
    if summary["incomplete"]:
        lines.extend(["", f"Incomplete configs: `{summary['incomplete']}`"])
    return "\n".join(lines) + "\n"


def summarize_manifest(
    manifest_path: pathlib.Path,
    rollout_dir: pathlib.Path = REPORTS_DIR / "rollouts",
    strict: bool = False,
) -> dict[str, Any]:
    """Summarize all completed configs in a sweep manifest and write reports.

    Args:
        manifest_path: Path to `manifest.json`.
        rollout_dir: Directory containing locked `v6_m4_*` reference JSONs.
        strict: If True, raise RuntimeError when any config has missing tasks.

    Returns:
        Summary payload dictionary written to `summary.json`.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sweep_dir = manifest_path.parent
    cache_dir = sweep_dir / "cache"
    scenarios: list[dict[str, Any]] = manifest["scenarios"]
    configs: list[dict[str, Any]] = manifest["configs"]
    anchor_id = str(manifest["anchor_config_id"])

    by_cfg: dict[str, dict[str, dict[str, Any]]] = {}
    incomplete: dict[str, int] = {}
    for cfg in configs:
        cid = str(cfg["config_id"])
        eps, missing = _load_config_episodes(cache_dir, cfg, scenarios)
        if missing:
            incomplete[cid] = len(missing)
        else:
            by_cfg[cid] = eps

    if strict and incomplete:
        raise RuntimeError(f"Incomplete sweep configs: {incomplete}")
    if anchor_id not in by_cfg:
        raise RuntimeError(f"Anchor config {anchor_id!r} incomplete or missing")

    anchor_eps = by_cfg[anchor_id]
    parity = _check_anchor_parity(
        anchor_eps,
        [
            rollout_dir / "v6_m4_tune15.json",
            rollout_dir / "v6_m4_train_proc.json",
            rollout_dir / "v6_m4_v2stress.json",
        ],
    )

    rows = [
        evaluate_config_against_anchor(
            cfg, by_cfg[str(cfg["config_id"])], anchor_eps, scenarios
        )
        for cfg in configs
        if str(cfg["config_id"]) in by_cfg
    ]
    rows.sort(
        key=lambda r: (
            0 if r["status"] == "PASS" else 1,
            r["j_bal_rel_delta_pct"],
            r["j_bal_abs_delta_pct"],
        )
    )

    summary: dict[str, Any] = {
        "sweep_id": str(manifest["sweep_id"]),
        "anchor_config_id": anchor_id,
        "total_configs": len(configs),
        "complete_configs": len(rows),
        "incomplete": incomplete,
        "anchor_parity": parity,
        "rows": rows,
    }
    atomic_write_json(sweep_dir / "summary.json", summary)
    md_tmp = sweep_dir / "summary.md.tmp"
    md_tmp.write_text(_render_markdown(summary), encoding="utf-8")
    md_tmp.replace(sweep_dir / "summary.md")
    return summary


def main() -> None:
    """CLI entry point for SLURM sweep gather."""
    parser = argparse.ArgumentParser(description="Summarize completed sweep.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    summary = summarize_manifest(pathlib.Path(args.manifest), strict=args.strict)
    print(
        f"SWEEP {summary['sweep_id']} "
        f"({summary['complete_configs']}/{summary['total_configs']} complete) | "
        f"parity={summary['anchor_parity']}",
        flush=True,
    )
    for row in summary["rows"][:15]:
        print(
            f"  {row['config_id']:22s} {row['status']:24s} "
            f"J_rel={row['j_bal_rel_delta_pct']:+6.2f}% "
            f"hotCE={row['hot_ce_delta_pct']:+6.2f}% "
            f"dWK={row['worst_k_delta_max']:+5.2f} "
            f"w29={row['wins_29']:2d}",
            flush=True,
        )


if __name__ == "__main__":
    main()
