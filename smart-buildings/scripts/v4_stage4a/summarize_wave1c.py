"""Summarize Stage 4A.1 Wave 1c rollouts paired against Wave 1b `W1b_R0_V3`."""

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
from scripts.v4_stage4a.wave1c_policy import WAVE1C_RUNG_ORDER, WAVE1C_RUNGS


def _pct(new_val: float, base_val: float) -> float:
    return (new_val - base_val) / max(abs(base_val), 1e-12) * 100.0


def _load_rung_dir(rung_dir: pathlib.Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not rung_dir.exists():
        return out
    for jp in sorted(rung_dir.glob("*.json")):
        data = json.loads(jp.read_text(encoding="utf-8"))
        out[str(data["scenario_id"])] = data
    return out


def summarize_wave1c(
    *,
    suite: str,
    rungs: list[str],
    cache_dir: pathlib.Path,
    wave1b_cache_dir: pathlib.Path,
    out_root: pathlib.Path,
) -> dict[str, Any]:
    """Generate paired Wave 1c Markdown & JSON summaries vs `W1b_R0_V3`."""
    scenarios = load_stage4a_scenarios(suite)
    by_tag: dict[str, list[dict[str, Any]]] = {"T8": [], "NF4": [], "TAIL4": []}
    for sc in scenarios:
        by_tag.setdefault(str(sc.get("subset_tag", "T8")), []).append(sc)

    records: dict[str, dict[str, dict[str, Any]]] = {}
    for ref_id in ("W1b_R0_V3", "W1b_R1_TsaEchoFix", "W1b_D2_OmniPM_Lagged"):
        ref_rec = _load_rung_dir(wave1b_cache_dir / ref_id)
        if ref_rec:
            records[ref_id] = ref_rec
    for rung_id in rungs:
        records[rung_id] = _load_rung_dir(cache_dir / rung_id)

    anchor = records.get("W1b_R0_V3", {})
    r2a_ref = records.get("W1c_R2a_FlowTret", {})
    r4_ref = records.get("W1c_R4_CleanSlotB", {})
    r10_ref = records.get("W1c_R10_SlotB_TailGuard", {})

    summary: dict[str, Any] = {
        "suite": suite,
        "rungs": rungs,
        "rung_summaries": {},
        "records": records,
    }

    lines: list[str] = [
        "# Stage 4A.1 Wave 1c — Surgical Clean Core + Zero-FP Impulse PM Report",
        "",
        f"- **Suite:** `{suite}` (`T8`={len(by_tag['T8'])}, "
        f"`NF4`={len(by_tag['NF4'])}, `TAIL4`={len(by_tag['TAIL4'])})",
        f"- **Wave 1c rungs:** {len(rungs)}",
        "",
        "## 1. Subset Paired Summary vs `W1b_R0_V3` (and Immediate Baseline)",
        "",
        "| Rung | Subset | N | Mean MAE | Δ vs R0 | Δ vs Base | Wins vs R0 | Worst Δ | New >5K | Max wK | Mean pol_ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    display_order = ["W1b_R0_V3", *rungs, "W1b_D2_OmniPM_Lagged"]
    for rung_id in display_order:
        rec_r = records.get(rung_id, {})
        if not rec_r:
            continue
        if rung_id == "W1b_R0_V3":
            subsets: tuple[str, ...] = ("T8", "NF4", "TAIL4")
            parent_ref, parent_lbl = anchor, "R0"
        elif rung_id == "W1b_D2_OmniPM_Lagged":
            subsets = ("T8",)
            parent_ref, parent_lbl = r2a_ref, "R2a"
        else:
            subsets = WAVE1C_RUNGS[rung_id].subsets
            if rung_id in {"W1c_R2b_SafeCkink", "W1c_R7b_ZeroFPImpulsePM"}:
                parent_ref, parent_lbl = r2a_ref, "R2a"
            elif rung_id == "W1c_R10_SlotB_TailGuard":
                parent_ref, parent_lbl = r4_ref, "R4_Clean"
            elif rung_id == "W1c_R11_SlotA_Full":
                parent_ref, parent_lbl = r10_ref, "R10_SlotB"
            else:
                parent_ref, parent_lbl = anchor, "R0"

        summary["rung_summaries"][rung_id] = {}
        for tag in subsets:
            sids = [
                str(s["scenario_id"])
                for s in by_tag.get(tag, [])
                if str(s["scenario_id"]) in rec_r
            ]
            if not sids:
                continue
            maes = [float(rec_r[s]["mae_vs_zero"]) for s in sids]
            mean_mae = float(np.mean(maes))
            pol_ms = float(
                np.mean([float(rec_r[s]["policy_ms_per_step"]) for s in sids])
            )
            max_wk = float(
                np.max([float(rec_r[s]["worst_occ_excursion_k"]) for s in sids])
            )
            a_maes = [float(anchor[s]["mae_vs_zero"]) for s in sids if s in anchor]
            p_maes = [
                float(parent_ref[s]["mae_vs_zero"]) for s in sids if s in parent_ref
            ]
            if len(a_maes) == len(sids):
                d_r0 = _pct(mean_mae, float(np.mean(a_maes)))
                per_d = [
                    _pct(
                        float(rec_r[s]["mae_vs_zero"]),
                        float(anchor[s]["mae_vs_zero"]),
                    )
                    for s in sids
                ]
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
                "max_worst_k": max_wk,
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
        sids = [str(s["scenario_id"]) for s in by_tag.get(tag, [])]
        tag_rungs = [
            r for r in [*rungs, "W1b_D2_OmniPM_Lagged"]
            if r in records and any(s in records[r] for s in sids)
        ]
        if not sids or not tag_rungs:
            continue
        lines.append(f"### Subset `{tag}`")
        lines.append("")
        hdr = "| Scenario | `W1b_R0_V3` | " + " | ".join(f"`{r}`" for r in tag_rungs) + " |"
        sep = "|---|---:|" + "---:|" * len(tag_rungs)
        lines.extend([hdr, sep])
        for sid in sids:
            r0 = anchor.get(sid)
            r0_s = f"`{float(r0['mae_vs_zero']):.5f}`" if r0 else "—"
            cells = [f"`{sid}`", r0_s]
            for rg in tag_rungs:
                rr = records[rg].get(sid)
                if rr is None or r0 is None:
                    cells.append("—")
                else:
                    d = _pct(float(rr["mae_vs_zero"]), float(r0["mae_vs_zero"]))
                    gt5 = float(rr["pct_occ_steps_gt5k"])
                    flag = f" (>{gt5:.1f}%)" if gt5 > 1e-6 else ""
                    cells.append(f"`{d:+.2f}%`{flag}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    # Tomography telemetry table.
    tom_rows: list[str] = []
    for rg in ("W1c_R7b_ZeroFPImpulsePM", "W1c_R11_SlotA_Full"):
        for sid, rr in sorted(records.get(rg, {}).items()):
            if "tom_precision" not in rr or rr.get("strip_floor_plan"):
                continue
            r0 = anchor.get(sid)
            d_s = (
                f"`{_pct(float(rr['mae_vs_zero']), float(r0['mae_vs_zero'])):+.2f}%`"
                if r0
                else "—"
            )
            tom_rows.append(
                f"| `{rg}` | `{sid}` | `{rr['tom_released_frac'] * 100.0:.1f}%` | "
                f"`{rr['tom_precision'] * 100.0:.2f}%` | "
                f"`{rr['tom_recall'] * 100.0:.1f}%` | "
                f"`{rr['tom_fpr'] * 100.0:.2f}%` | "
                f"`{int(rr['tom_false_pos_steps'])}` | "
                f"`{int(rr['tom_revoked_rebounds'])}` | {d_s} |"
            )
    if tom_rows:
        lines.extend(
            [
                "## 3. Zero-FP Impulse Tomography Offline Accuracy Telemetry",
                "",
                "| Rung | Scenario | Released PM% | Precision | Recall | FPR | FP Steps | Rebounds Revoked | Δ MAE vs R0 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *tom_rows,
                "",
            ]
        )

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "wave1c_summary.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_write_json(out_root / "wave1c_summary.json", summary)
    print(f"[Wave1c] Wrote {out_root / 'wave1c_summary.md'} and .json", flush=True)
    return summary


def main() -> None:
    """CLI entry point for Wave 1c summary generation."""
    ap = argparse.ArgumentParser(description="Summarize Stage 4A.1 Wave 1c results.")
    ap.add_argument("--suite", default="wave1b_16")
    ap.add_argument("--rungs", default=",".join(WAVE1C_RUNG_ORDER))
    ap.add_argument(
        "--cache-dir",
        default=str(REPO_ROOT / "reports" / "v4_stage4a" / "wave1c_cache"),
    )
    ap.add_argument(
        "--wave1b-cache-dir",
        default=str(REPO_ROOT / "reports" / "v4_stage4a" / "wave1b_cache"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "reports" / "v4_stage4a"),
    )
    args = ap.parse_args()
    rungs = [r.strip() for r in args.rungs.split(",") if r.strip()]
    summarize_wave1c(
        suite=args.suite,
        rungs=rungs,
        cache_dir=pathlib.Path(args.cache_dir).resolve(),
        wave1b_cache_dir=pathlib.Path(args.wave1b_cache_dir).resolve(),
        out_root=pathlib.Path(args.out_dir).resolve(),
    )


if __name__ == "__main__":
    main()
