"""Mechanical evaluator for Phase 2D pre-registered Slot B Go/No-Go criteria."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ROLLOUTS_DIR = REPO_ROOT / "reports" / "rollouts"

COLD_SCENARIOS = {
    # train_proc (7)
    "proc_curtain/fairbanks_cold",
    "proc_heavy/fairbanks_cold",
    "proc_heavy/fairbanks_m15k",
    "proc_shift/b2_fairbanks_m15k",
    "proc_shift/b5_fairbanks_m15k",
    "proc_shift/b8_fairbanks_m18k",
    "proc_tight/fairbanks_cold",
    # v2_stress (3)
    "v2_stress/v2_ashp_fairbanks",
    "v2_stress/v2_cold_heavy_m15k",
    "v2_stress/v2_light_steel_minn",
    # tune_heldout (3)
    "building_train_2/denver_8",
    "building_train_5/fairbanks_5",
    "building_train_8/denver_6",
}

SATURATED_SCENARIO = "proc_shift/b2_fairbanks_m15k"


def _load_eps(fname: str) -> dict[str, dict[str, Any]]:
    d = json.loads((ROLLOUTS_DIR / fname).read_text(encoding="utf-8"))
    return {e["scenario_id"]: e for e in d["episodes"]}


def main() -> None:
    folds = pd.read_csv(REPO_ROOT / "reports" / "folds.csv")
    t9_ids = set(folds[(folds["tier"] == "tune") & (~folds["is_tune_fast"])]["scenario_id"])

    # Reference Slot A and locked V1 across the 23 scenarios
    v1_tune_file = "v4_tight_locked_tune15.json" if (ROLLOUTS_DIR / "v4_tight_locked_tune15.json").exists() else "v4_tight_fix_tune15.json"
    v1_t9 = {k: v for k, v in _load_eps(v1_tune_file).items() if k in t9_ids}
    v1_proc = _load_eps("v4_tight_proc.json")
    v1_stress = _load_eps("v4_tight_v2stress.json")

    sa_t9 = {k: v for k, v in _load_eps("v6_m4_tune15.json").items() if k in t9_ids}
    sa_proc = _load_eps("v6_m4_train_proc.json")
    sa_stress = _load_eps("v6_m4_v2stress.json")
    sa_all = {**sa_t9, **sa_proc, **sa_stress}

    sa_cold_0609 = float(np.mean([abs(sa_all[s]["mean_norm_regret_by_hour"]["06_09"]) for s in sorted(COLD_SCENARIOS)]))
    sa_t9_mae = float(np.mean([e["mae_vs_zero"] for e in sa_t9.values()]))
    v1_t9_mae = float(np.mean([e["mae_vs_zero"] for e in v1_t9.values()]))
    v1_proc_mae = float(np.mean([e["mae_vs_zero"] for e in v1_proc.values()]))
    v1_stress_mae = float(np.mean([e["mae_vs_zero"] for e in v1_stress.values()]))

    summary: dict[str, Any] = {
        "v1_tune_source": v1_tune_file,
        "slotA_cold_0609_abs_mean": round(sa_cold_0609, 6),
        "slotA_tune9_mae": round(sa_t9_mae, 6),
        "v1_tune9_mae": round(v1_t9_mae, 6),
        "v1_train_proc_mae": round(v1_proc_mae, 6),
        "v1_v2_stress_mae": round(v1_stress_mae, 6),
        "candidates": {},
    }

    passing: list[tuple[float, float, str]] = []
    for label, prefix in (("S1", "v6_s1"), ("S2", "v6_s2"), ("S3", "v6_s3")):
        f_t9 = f"{prefix}_tune9.json"
        f_proc = f"{prefix}_train_proc.json"
        f_stress = f"{prefix}_v2stress.json"
        if not all((ROLLOUTS_DIR / f).exists() for f in (f_t9, f_proc, f_stress)):
            summary["candidates"][label] = {"status": "MISSING"}
            continue
        c_t9 = _load_eps(f_t9)
        c_proc = _load_eps(f_proc)
        c_stress = _load_eps(f_stress)
        c_all = {**c_t9, **c_proc, **c_stress}

        cold_0609 = float(np.mean([abs(c_all[s]["mean_norm_regret_by_hour"]["06_09"]) for s in sorted(COLD_SCENARIOS)]))
        red_pct = (1.0 - cold_0609 / max(1e-12, sa_cold_0609)) * 100.0

        non_sat = {k: v for k, v in c_all.items() if k != SATURATED_SCENARIO}
        max_wk_22 = max(float(v["worst_occ_excursion_k"]) for v in non_sat.values())
        max_gt5k_22 = max(float(v["pct_occ_steps_gt5k"]) for v in non_sat.values())
        max_wk_23 = max(float(v["worst_occ_excursion_k"]) for v in c_all.values())
        max_gt5k_23 = max(float(v["pct_occ_steps_gt5k"]) for v in c_all.values())

        sat_ep = c_all[SATURATED_SCENARIO]
        sat_sa = sa_all[SATURATED_SCENARIO]
        sat_improved = (
            float(sat_ep["pct_occ_steps_gt5k"]) < float(sat_sa["pct_occ_steps_gt5k"])
            and abs(float(sat_ep["mean_norm_regret_by_hour"]["06_09"])) < abs(float(sat_sa["mean_norm_regret_by_hour"]["06_09"]))
        )

        t9_mae = float(np.mean([e["mae_vs_zero"] for e in c_t9.values()]))
        proc_mae = float(np.mean([e["mae_vs_zero"] for e in c_proc.values()]))
        stress_mae = float(np.mean([e["mae_vs_zero"] for e in c_stress.values()]))

        c1_pass = red_pct >= 40.0
        c2_pass = (max_wk_22 <= 4.0) and (max_gt5k_22 == 0.0) and sat_improved
        c2_literal23 = (max_wk_23 <= 4.0) and (max_gt5k_23 == 0.0)
        c3_pass = (t9_mae <= 1.02 * sa_t9_mae) and (proc_mae <= v1_proc_mae) and (stress_mae <= v1_stress_mae)
        all_pass = c1_pass and c2_pass and c3_pass

        offenders_22 = {
            k: {"wK": round(float(v["worst_occ_excursion_k"]), 2), ">5K%": round(float(v["pct_occ_steps_gt5k"]), 3)}
            for k, v in sorted(non_sat.items())
            if float(v["worst_occ_excursion_k"]) > 4.0 or float(v["pct_occ_steps_gt5k"]) > 0.0
        }

        summary["candidates"][label] = {
            "cold_0609_abs_mean": round(cold_0609, 6),
            "cold_0609_reduction_pct": round(red_pct, 2),
            "c1_pass_ge40pct": c1_pass,
            "max_wk_22_nonsat": round(max_wk_22, 2),
            "max_gt5k_22_nonsat": round(max_gt5k_22, 4),
            "offenders_22": offenders_22,
            "sat_b2_gt5k_pct": round(float(sat_ep["pct_occ_steps_gt5k"]), 3),
            "sat_b2_0609": round(float(sat_ep["mean_norm_regret_by_hour"]["06_09"]), 5),
            "sat_b2_wk": round(float(sat_ep["worst_occ_excursion_k"]), 2),
            "sat_improved_vs_slotA": sat_improved,
            "c2_pass_nonsat_plus_sat": c2_pass,
            "c2_literal_23of23": c2_literal23,
            "tune9_mae": round(t9_mae, 6),
            "tune9_ratio_vs_slotA": round(t9_mae / sa_t9_mae, 4),
            "train_proc_mae": round(proc_mae, 6),
            "v2_stress_mae": round(stress_mae, 6),
            "c3_pass_energy": c3_pass,
            "GO": all_pass,
        }
        if all_pass:
            passing.append((round(t9_mae, 5), proc_mae, label))

    if passing:
        passing.sort()
        summary["decision"] = f"GO:{passing[0][2]}"
    else:
        summary["decision"] = "NO_GO:KEEP_V1_SLOTB"

    out_path = REPO_ROOT / "reports" / "v2_slotB_prereg_eval.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
