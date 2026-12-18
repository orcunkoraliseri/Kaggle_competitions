"""Summarize Stage 4A.1 Wave 1b isolated rollouts into paired Markdown & JSON."""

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
from scripts.v4_stage4a.wave1b_policy import WAVE1B_RUNG_ORDER, WAVE1B_RUNGS


def _pct(new_val: float, base_val: float) -> float:
    return (new_val - base_val) / max(abs(base_val), 1e-12) * 100.0


def summarize_wave1b(
    *,
    suite: str,
    rungs: list[str],
    cache_dir: pathlib.Path,
    out_root: pathlib.Path,
) -> dict[str, Any]:
    """Load cached Wave 1b JSONs and render paired delta tables vs `W1b_R0_V3`."""
    scenarios = load_stage4a_scenarios(suite)
    by_tag: dict[str, list[dict[str, Any]]] = {"T8": [], "NF4": [], "TAIL4": []}
    for sc in scenarios:
        by_tag.setdefault(str(sc.get("subset_tag", "T8")), []).append(sc)

    records: dict[str, dict[str, dict[str, Any]]] = {}
    for rung_id in rungs:
        r_dir = cache_dir / rung_id
        records[rung_id] = {}
        if not r_dir.exists():
            continue
        for jp in sorted(r_dir.glob("*.json")):
            data = json.loads(jp.read_text(encoding="utf-8"))
            records[rung_id][str(data["scenario_id"])] = data

    anchor = records.get("W1b_R0_V3", {})
    r1_ref = records.get("W1b_R1_TsaEchoFix", {})
    r2_ref = records.get("W1b_R2_PlantParity", {})

    summary: dict[str, Any] = {
        "suite": suite,
        "rungs": rungs,
        "rung_summaries": {},
        "records": records,
    }

    lines: list[str] = [
        "# Stage 4A.1 Wave 1b — Strictly Isolated Real-`sbsim` Evaluation Report",
        "",
        f"- **Suite:** `{suite}` (`T8`={len(by_tag['T8'])}, "
        f"`NF4`={len(by_tag['NF4'])}, `TAIL4`={len(by_tag['TAIL4'])})",
        f"- **Rungs requested:** {len(rungs)}",
        "",
        "## 1. Subset Paired Summary vs `W1b_R0_V3` (and Immediate Baseline)",
        "",
        "| Rung | Subset | N | Mean MAE | Δ vs R0 | Δ vs Base | Wins vs R0 | Worst Δ | New >5K | Max wK | Mean pol_ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for rung_id in rungs:
        rec_r = records.get(rung_id, {})
        if not rec_r:
            continue
        cfg = WAVE1B_RUNGS[rung_id]
        # Immediate parent baseline for pure single-lever incremental reading.
        if rung_id in {"W1b_R2_PlantParity", "W1b_R4_EdgeDrain", "W1b_R5_ColdStartLate", "W1b_R6_CoolSAT17_Flush"}:
            parent_ref = r1_ref
            parent_lbl = "R1"
        elif rung_id in {"W1b_R3_BlindFastID", "W1b_D2_OmniPM_Lagged", "W1b_R7_CausalBayesPM"}:
            parent_ref = r2_ref
            parent_lbl = "R2"
        else:
            parent_ref = anchor
            parent_lbl = "R0"

        summary["rung_summaries"][rung_id] = {}
        for tag in cfg.subsets:
            sids = [str(s["scenario_id"]) for s in by_tag.get(tag, []) if str(s["scenario_id"]) in rec_r]
            if not sids:
                continue
            maes = [float(rec_r[s]["mae_vs_zero"]) for s in sids]
            mean_mae = float(np.mean(maes))
            pol_ms = float(np.mean([float(rec_r[s]["policy_ms_per_step"]) for s in sids]))
            max_wk = float(np.max([float(rec_r[s]["worst_occ_excursion_k"]) for s in sids]))

            a_maes = [float(anchor[s]["mae_vs_zero"]) for s in sids if s in anchor]
            p_maes = [float(parent_ref[s]["mae_vs_zero"]) for s in sids if s in parent_ref]
            if len(a_maes) == len(sids):
                d_r0 = _pct(mean_mae, float(np.mean(a_maes)))
                per_d = [_pct(float(rec_r[s]["mae_vs_zero"]), float(anchor[s]["mae_vs_zero"])) for s in sids]
                wins = sum(1 for d in per_d if d < -1e-6)
                worst_d = float(np.max(per_d))
                new_gt5 = sum(
                    1
                    for s in sids
                    if float(rec_r[s]["pct_occ_steps_gt5k"])
                    > float(anchor[s]["pct_occ_steps_gt5k"]) + 1e-6
                )
            else:
                d_r0, wins, worst_d, new_gt5 = 0.0, 0, 0.0, 0

            d_base = (
                _pct(mean_mae, float(np.mean(p_maes)))
                if len(p_maes) == len(sids)
                else 0.0
            )
            summary["rung_summaries"][rung_id][tag] = {
                "n": len(sids),
                "mean_mae": mean_mae,
                "delta_vs_r0_pct": d_r0,
                "delta_vs_parent_pct": d_base,
                "parent": parent_lbl,
                "wins_vs_r0": wins,
                "worst_delta_pct": worst_d,
                "new_gt5k_scenarios": new_gt5,
                "max_wk": max_wk,
                "mean_pol_ms": pol_ms,
            }
            lines.append(
                f"| `{rung_id}` | `{tag}` | {len(sids)} | `{mean_mae:.6f}` | "
                f"`{d_r0:+.2f}%` | `{d_base:+.2f}%` ({parent_lbl}) | "
                f"`{wins}/{len(sids)}` | `{worst_d:+.2f}%` | `{new_gt5}` | "
                f"`{max_wk:.2f} K` | `{pol_ms:.2f}` |"
            )

    lines.extend(["", "## 2. Per-Scenario Breakdown (Δ vs `W1b_R0_V3`)", ""])
    for tag in ("T8", "NF4", "TAIL4"):
        tag_scens = [str(s["scenario_id"]) for s in by_tag.get(tag, [])]
        tag_rungs = [r for r in rungs if any(s in records.get(r, {}) for s in tag_scens)]
        if not tag_scens or not tag_rungs:
            continue
        lines.append(f"### Subset `{tag}`")
        lines.append("")
        hdr = "| Scenario | `W1b_R0_V3` | " + " | ".join(f"`{r}`" for r in tag_rungs if r != "W1b_R0_V3") + " |"
        sep = "|---|---:|" + "---:|" * sum(1 for r in tag_rungs if r != "W1b_R0_V3")
        lines.append(hdr)
        lines.append(sep)
        for sid in tag_scens:
            a_rec = anchor.get(sid)
            a_str = f"`{a_rec['mae_vs_zero']:.5f}`" if a_rec else "—"
            row = [f"`{sid}`", a_str]
            for r in tag_rungs:
                if r == "W1b_R0_V3":
                    continue
                rr = records.get(r, {}).get(sid)
                if rr is None:
                    row.append("—")
                elif a_rec is None:
                    row.append(f"`{rr['mae_vs_zero']:.5f}`")
                else:
                    dp = _pct(float(rr["mae_vs_zero"]), float(a_rec["mae_vs_zero"]))
                    extra = ""
                    if float(rr["pct_occ_steps_gt5k"]) > 0.0:
                        extra = f" (>{rr['pct_occ_steps_gt5k']:.1f}%)"
                    row.append(f"`{dp:+.2f}%`{extra}")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # Tomography telemetry table if present.
    tom_rungs = [r for r in rungs if any("tom_precision" in v for v in records.get(r, {}).values())]
    if tom_rungs:
        lines.extend(
            [
                "## 3. Causal Tomography Offline Accuracy Telemetry",
                "",
                "| Rung | Scenario | Released PM% | Precision | Recall | FPR | FP Steps | Rebounds Revoked | Δ MAE vs R0 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tom_rungs:
            for sid, rr in sorted(records.get(r, {}).items()):
                if "tom_precision" not in rr:
                    continue
                a_rec = anchor.get(sid)
                dp_s = (
                    f"{_pct(float(rr['mae_vs_zero']), float(a_rec['mae_vs_zero'])):+.2f}%"
                    if a_rec
                    else "—"
                )
                lines.append(
                    f"| `{r}` | `{sid}` | `{rr['tom_released_frac']*100:.1f}%` | "
                    f"`{rr['tom_precision']*100:.2f}%` | `{rr['tom_recall']*100:.1f}%` | "
                    f"`{rr['tom_fpr']*100:.2f}%` | `{rr['tom_false_pos_steps']}` | "
                    f"`{rr['tom_revoked_rebounds']}` | `{dp_s}` |"
                )
        lines.append("")

    # Diagnostic D1 TAIL4 comfort feasibility table.
    d1_rec = records.get("W1b_D1_TailFeas", {})
    if d1_rec:
        lines.extend(
            [
                "## 4. Diagnostic `W1b_D1_TailFeas` (`TAIL4` Physical Comfort Lower Bound)",
                "",
                "| Scenario | R0 P-term | D1 P-term | P Reduction | R0 >5K% | D1 >5K% | R0 wK | D1 wK |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sid, rr in sorted(d1_rec.items()):
            a_rec = anchor.get(sid)
            if not a_rec:
                continue
            p_red = _pct(float(rr["mean_p_term"]), float(a_rec["mean_p_term"]))
            lines.append(
                f"| `{sid}` | `{a_rec['mean_p_term']:.5f}` | `{rr['mean_p_term']:.5f}` | "
                f"`{p_red:+.1f}%` | `{a_rec['pct_occ_steps_gt5k']:.2f}%` | "
                f"`{rr['pct_occ_steps_gt5k']:.2f}%` | `{a_rec['worst_occ_excursion_k']:.2f} K` | "
                f"`{rr['worst_occ_excursion_k']:.2f} K` |"
            )
        lines.append("")

    out_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_root / "wave1b_summary.json", summary)
    (out_root / "wave1b_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entry point for Wave 1b summary."""
    parser = argparse.ArgumentParser(description="Summarize Wave 1b results.")
    parser.add_argument("--suite", default="wave1b_16")
    parser.add_argument("--rungs", default=",".join(WAVE1B_RUNG_ORDER))
    parser.add_argument("--cache-dir", default="reports/v4_stage4a/wave1b_cache")
    parser.add_argument("--out-root", default="reports/v4_stage4a")
    args = parser.parse_args()

    rungs = [r.strip() for r in args.rungs.split(",") if r.strip()]
    summarize_wave1b(
        suite=args.suite,
        rungs=rungs,
        cache_dir=(REPO_ROOT / args.cache_dir).resolve(),
        out_root=(REPO_ROOT / args.out_root).resolve(),
    )
    print(f"[Wave1b] Wrote {args.out_root}/wave1b_summary.md and .json", flush=True)


if __name__ == "__main__":
    main()
