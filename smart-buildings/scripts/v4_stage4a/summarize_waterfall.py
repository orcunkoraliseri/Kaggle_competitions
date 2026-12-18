"""Gather Stage 4A.1 waterfall rollouts and evaluate pre-registered kill gates."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sb_ctrl.experiment import atomic_write_json
from scripts.v4_stage4a.scenarios import load_stage4a_scenarios
from scripts.v4_stage4a.waterfall_policy import WAVE1_RUNG_ORDER

COOL_MORNING_SCENS: frozenset[str] = frozenset(
    {
        "building_train_5/denver_3",
        "building_train_8/atlanta_1",
        "building_train_2/phoenix_3",
    }
)


def _paired_pct_delta(
    cur_map: dict[str, dict[str, Any]],
    ref_map: dict[str, dict[str, Any]],
    sids: list[str],
) -> tuple[float, int, float, int]:
    """Compute paired mean ratio change (%), wins, max regression (%), new >5K.

    Args:
        cur_map: Scenario ID -> rollout result dict for candidate rung.
        ref_map: Scenario ID -> rollout result dict for reference rung.
        sids: Ordered list of common scenario IDs.

    Returns:
        Tuple `(paired_pct_delta, n_wins, worst_scen_delta_pct, new_gt5k_scens)`.
    """
    deltas = []
    wins = 0
    new_gt5k = 0
    for sid in sids:
        c_mae = float(cur_map[sid]["mae_vs_zero"])
        r_mae = float(ref_map[sid]["mae_vs_zero"])
        d_pct = (c_mae / r_mae - 1.0) * 100.0 if r_mae > 0.0 else 0.0
        deltas.append(d_pct)
        if c_mae < r_mae:
            wins += 1
        if (
            float(cur_map[sid]["pct_occ_steps_gt5k"]) > 0.0
            and float(ref_map[sid]["pct_occ_steps_gt5k"]) == 0.0
        ):
            new_gt5k += 1
    return float(np.mean(deltas)), wins, float(np.max(deltas)), new_gt5k


def gather_waterfall(
    *,
    suite: str,
    rungs: list[str],
    cache_dir: pathlib.Path,
    out_root: pathlib.Path,
) -> tuple[dict[str, Any], str]:
    """Aggregate Stage 4A.1 waterfall cache into `oracle_bound.{json,md}`."""
    scenarios = load_stage4a_scenarios(suite)
    sids = [str(s["scenario_id"]) for s in scenarios]

    by_rung: dict[str, dict[str, dict[str, Any]]] = {}
    for rung_id in rungs:
        rmap: dict[str, dict[str, Any]] = {}
        for sid in sids:
            fp = cache_dir / rung_id / f"{sid.replace('/', '__')}.json"
            if not fp.exists():
                raise FileNotFoundError(f"Missing waterfall task: {fp}")
            rmap[sid] = json.loads(fp.read_text(encoding="utf-8"))
        by_rung[rung_id] = rmap

    ref_l0 = by_rung["L0_V3"]
    rung_summaries: list[dict[str, Any]] = []
    for rung_id in rungs:
        rmap = by_rung[rung_id]
        mean_mae = float(np.mean([float(rmap[s]["mae_vs_zero"]) for s in sids]))
        d_vs_l0, wins_l0, worst_l0, new_gt5k_l0 = _paired_pct_delta(
            rmap, ref_l0, sids
        )
        max_gt5k = max(float(rmap[s]["pct_occ_steps_gt5k"]) for s in sids)
        max_wk = max(float(rmap[s]["worst_occ_excursion_k"]) for s in sids)
        mean_o_off = float(np.mean([float(rmap[s]["o_off_pct"]) for s in sids]))
        mean_pol_ms = float(
            np.mean([float(rmap[s]["policy_ms_per_step"]) for s in sids])
        )
        tot_hp_gt180 = sum(int(rmap[s]["ashp_gt180_steps"]) for s in sids)
        rung_summaries.append(
            {
                "rung_id": rung_id,
                "mean_mae": mean_mae,
                "paired_delta_vs_l0_pct": d_vs_l0,
                "wins_vs_l0": wins_l0,
                "worst_delta_vs_l0_pct": worst_l0,
                "new_gt5k_vs_l0": new_gt5k_l0,
                "max_gt5k_pct": max_gt5k,
                "max_worst_k": max_wk,
                "mean_o_off_pct": mean_o_off,
                "mean_pol_ms": mean_pol_ms,
                "tot_ashp_gt180_steps": tot_hp_gt180,
            }
        )

    # Evaluate pre-registered Stage 4A kill rules (`reports/v4_stage4a_preregistration.md`).
    kill_checks: dict[str, dict[str, Any]] = {}

    def _add_check(
        name: str, cur_id: str, prev_id: str, min_save_pct: float, max_reg_pct: float = 999.0
    ) -> None:
        if cur_id not in by_rung or prev_id not in by_rung:
            return
        d_pct, wins, worst_d, new_5k = _paired_pct_delta(
            by_rung[cur_id], by_rung[prev_id], sids
        )
        save_pct = -d_pct
        verdict = (
            "KEEP"
            if (save_pct >= min_save_pct and new_5k == 0 and worst_d <= max_reg_pct)
            else "KILL"
        )
        kill_checks[name] = {
            "candidate": cur_id,
            "baseline": prev_id,
            "paired_delta_pct": d_pct,
            "paired_save_pct": save_pct,
            "wins": wins,
            "n_scenarios": len(sids),
            "worst_scen_delta_pct": worst_d,
            "new_gt5k": new_5k,
            "threshold_save_pct": min_save_pct,
            "verdict": verdict,
        }

    _add_check("L1_StartLate_vs_L1a", "L1_StartLate_Full", "L1a_Hygiene_TankDrain", 1.5)
    _add_check("L1b_CausalDep_vs_L1", "L1b_CausalDep", "L1_StartLate_Full", 1.5, max_reg_pct=0.3)
    _add_check("L2b_PWM_vs_L2a", "L2b_Occupied_AHU_PWM", "L2a_HighTdis_200Pa", 2.0)
    _add_check("L4_SoftL1_vs_L3", "L4_SoftL1_MicroShed", "L3_Econ_ASHP_Arbitrage", 0.5)

    # L3 economizer + ASHP special dual gate (<0.8% overall AND <5.0% cool-morning).
    if "L3_Econ_ASHP_Arbitrage" in by_rung and "L2b_Occupied_AHU_PWM" in by_rung:
        d_all, wins_all, worst_all, new5k_all = _paired_pct_delta(
            by_rung["L3_Econ_ASHP_Arbitrage"], by_rung["L2b_Occupied_AHU_PWM"], sids
        )
        cool_sids = [s for s in sids if s in COOL_MORNING_SCENS]
        d_cool = (
            _paired_pct_delta(
                by_rung["L3_Econ_ASHP_Arbitrage"],
                by_rung["L2b_Occupied_AHU_PWM"],
                cool_sids,
            )[0]
            if cool_sids
            else 0.0
        )
        verdict_l3 = (
            "KEEP"
            if (new5k_all == 0 and ((-d_all >= 0.8) or (-d_cool >= 5.0)))
            else "KILL"
        )
        kill_checks["L3_EconASHP_vs_L2b"] = {
            "candidate": "L3_Econ_ASHP_Arbitrage",
            "baseline": "L2b_Occupied_AHU_PWM",
            "paired_delta_pct": d_all,
            "paired_save_pct": -d_all,
            "cool_morning_save_pct": -d_cool,
            "wins": wins_all,
            "n_scenarios": len(sids),
            "worst_scen_delta_pct": worst_all,
            "new_gt5k": new5k_all,
            "verdict": verdict_l3,
        }

    # L2 x L3 Shapley interaction check.
    interaction: dict[str, float] = {}
    if all(
        k in by_rung
        for k in (
            "L2a_HighTdis_200Pa",
            "L2b_Occupied_AHU_PWM",
            "L3_NoPWM_LOO",
            "L3_Econ_ASHP_Arbitrage",
        )
    ):
        d_l2 = _paired_pct_delta(
            by_rung["L2b_Occupied_AHU_PWM"], by_rung["L2a_HighTdis_200Pa"], sids
        )[0]
        d_l3_alone = _paired_pct_delta(
            by_rung["L3_NoPWM_LOO"], by_rung["L2a_HighTdis_200Pa"], sids
        )[0]
        d_both = _paired_pct_delta(
            by_rung["L3_Econ_ASHP_Arbitrage"], by_rung["L2a_HighTdis_200Pa"], sids
        )[0]
        interaction = {
            "d_l2_alone_pct": d_l2,
            "d_l3_alone_pct": d_l3_alone,
            "d_both_pct": d_both,
            "overlap_pct": d_both - (d_l2 + d_l3_alone),
        }

    doc: dict[str, Any] = {
        "suite": suite,
        "scenarios": sids,
        "rungs": rung_summaries,
        "kill_checks": kill_checks,
        "l2_l3_interaction": interaction,
        "per_scenario": {
            sid: {
                r: {
                    "mae_vs_zero": by_rung[r][sid]["mae_vs_zero"],
                    "pct_occ_steps_gt5k": by_rung[r][sid]["pct_occ_steps_gt5k"],
                    "worst_occ_excursion_k": by_rung[r][sid]["worst_occ_excursion_k"],
                    "o_off_pct": by_rung[r][sid]["o_off_pct"],
                    "ashp_gt180_steps": by_rung[r][sid]["ashp_gt180_steps"],
                }
                for r in rungs
            }
            for sid in sids
        },
    }

    lines = [
        f"# Stage 4A.1 Real-`sbsim` Physical Waterfall Oracle Bound (`{suite}`)",
        "",
        "## 1. Cumulative Waterfall Summary (Paired vs `L0_V3`)",
        "",
        "| Rung | Mean MAE | Paired Δ vs `L0_V3` | Wins | Worst Scen Δ | "
        "Max `>5K` | Max `wK` | Mean `O_off` | `pol_ms` | ASHP `>180kW` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rs in rung_summaries:
        lines.append(
            f"| `{rs['rung_id']}` | {rs['mean_mae']:.6f} | "
            f"{rs['paired_delta_vs_l0_pct']:+.2f}% | "
            f"{rs['wins_vs_l0']}/{len(sids)} | "
            f"{rs['worst_delta_vs_l0_pct']:+.2f}% | "
            f"{rs['max_gt5k_pct']:.2f}% | {rs['max_worst_k']:.2f} K | "
            f"{rs['mean_o_off_pct']:.1f}% | {rs['mean_pol_ms']:.2f} ms | "
            f"{rs['tot_ashp_gt180_steps']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Pre-Registered Kill Gate Verdicts",
            "",
            "| Gate | Candidate vs Baseline | Incremental Δ | Wins | Worst Δ | "
            "New `>5K` | Verdict |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for gname, g in kill_checks.items():
        extra = (
            f" (cool-AM: {-g['cool_morning_save_pct']:+.2f}%)"
            if "cool_morning_save_pct" in g
            else ""
        )
        lines.append(
            f"| `{gname}` | `{g['candidate']}` vs `{g['baseline']}` | "
            f"{g['paired_delta_pct']:+.2f}%{extra} | "
            f"{g['wins']}/{g['n_scenarios']} | "
            f"{g['worst_scen_delta_pct']:+.2f}% | "
            f"{g['new_gt5k']} | **`{g['verdict']}`** |"
        )

    if interaction:
        lines.extend(
            [
                "",
                "## 3. `L2 × L3` Sub-Additivity / Shapley Interaction Check",
                "",
                f"- `L2b` alone vs `L2a`: `{interaction['d_l2_alone_pct']:+.2f}%`",
                f"- `L3_NoPWM_LOO` alone vs `L2a`: `{interaction['d_l3_alone_pct']:+.2f}%`",
                f"- `L2b + L3` combined vs `L2a`: `{interaction['d_both_pct']:+.2f}%`",
                f"- Interaction (`combined - sum`): `{interaction['overlap_pct']:+.2f}%`",
            ]
        )

    lines.extend(
        [
            "",
            "## 4. Per-Scenario MAE Matrix (`%` vs `L0_V3`)",
            "",
            "| Scenario | `L0_V3` MAE | "
            + " | ".join(f"`{r}`" for r in rungs[1:])
            + " |",
            "|---|---:|" + "|".join("---:" for _ in rungs[1:]) + "|",
        ]
    )
    for sid in sids:
        l0_m = float(by_rung["L0_V3"][sid]["mae_vs_zero"])
        row = [f"`{sid}`", f"{l0_m:.6f}"]
        for r in rungs[1:]:
            m = float(by_rung[r][sid]["mae_vs_zero"])
            d_pct = (m / l0_m - 1.0) * 100.0 if l0_m > 0.0 else 0.0
            gt5 = float(by_rung[r][sid]["pct_occ_steps_gt5k"])
            flag = " !" if gt5 > 0.0 else ""
            row.append(f"{d_pct:+.2f}%{flag}")
        lines.append("| " + " | ".join(row) + " |")

    md_text = "\n".join(lines) + "\n"
    out_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_root / "oracle_bound.json", doc)
    (out_root / "oracle_bound.md").write_text(md_text, encoding="utf-8")
    return doc, md_text


def main() -> None:
    """CLI entry point to summarize Stage 4A.1 waterfall results."""
    parser = argparse.ArgumentParser(description="Summarize Stage 4A.1 waterfall.")
    parser.add_argument(
        "--suite",
        default="tier1_8",
        choices=("tune_fast_6", "tier1_8", "dev_29"),
    )
    parser.add_argument("--rungs", default=",".join(WAVE1_RUNG_ORDER))
    parser.add_argument("--cache-dir", default="reports/v4_stage4a/waterfall_cache")
    parser.add_argument("--out-root", default="reports/v4_stage4a")
    args = parser.parse_args()

    rungs = [r.strip() for r in args.rungs.split(",") if r.strip()]
    doc, _ = gather_waterfall(
        suite=args.suite,
        rungs=rungs,
        cache_dir=(REPO_ROOT / args.cache_dir).resolve(),
        out_root=(REPO_ROOT / args.out_root).resolve(),
    )
    for rs in doc["rungs"]:
        print(
            f"{rs['rung_id']:24s} MAE={rs['mean_mae']:.6f} "
            f"dL0={rs['paired_delta_vs_l0_pct']:+.2f}% "
            f">5K={rs['max_gt5k_pct']:.2f}% O_off={rs['mean_o_off_pct']:.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
