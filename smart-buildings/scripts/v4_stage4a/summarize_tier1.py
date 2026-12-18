"""Gather Stage 4A.0 per-scenario Tier-1 parity and V3 census reports."""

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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sb_ctrl.experiment import atomic_write_json
from scripts.v4_stage4a.scenarios import load_stage4a_scenarios


def gather_tier1(
    *,
    suite: str = "tier1_8",
    tasks_dir: pathlib.Path,
    out_root: pathlib.Path,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Assemble `tier1_parity.json`, `v3_census.json`, and `tier1_summary.md`.

    Args:
        suite: Scenario suite name (`"tune_fast_6"`, `"tier1_8"`, `"dev_29"`).
        tasks_dir: Directory containing per-scenario JSON files.
        out_root: Destination directory (`reports/v4_stage4a/`).

    Returns:
        Tuple `(parity_doc, census_doc, markdown_text)`.

    Raises:
        FileNotFoundError: If any expected scenario task JSON is missing.
    """
    scenarios = load_stage4a_scenarios(suite)
    records: list[dict[str, Any]] = []
    for scen in scenarios:
        fpath = tasks_dir / f"{scen['scenario_id'].replace('/', '__')}.json"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing Stage 4A.0 task output: {fpath}")
        records.append(json.loads(fpath.read_text(encoding="utf-8")))

    all_pass = all(bool(r["parity"]["tier1_pass"]) for r in records)
    parity_doc: dict[str, Any] = {
        "suite": suite,
        "n_scenarios": len(records),
        "n_pass": sum(1 for r in records if r["parity"]["tier1_pass"]),
        "all_pass": all_pass,
        "max_abs_reward_err": max(
            float(r["parity"]["max_abs_reward_err"]) for r in records
        ),
        "max_abs_nmbe_elec_pct": max(
            abs(float(r["parity"]["elec"]["nmbe_pct"])) for r in records
        ),
        "max_abs_nmbe_gas_pct": max(
            abs(float(r["parity"]["gas"]["nmbe_pct"])) for r in records
        ),
        "scenarios": [
            {
                "scenario_id": r["scenario_id"],
                "is_ashp": r["is_ashp"],
                "num_steps": r["num_steps"],
                "mae_vs_zero": r["mae_vs_zero"],
                "pct_occ_steps_gt5k": r["pct_occ_steps_gt5k"],
                "worst_occ_excursion_k": r["worst_occ_excursion_k"],
                "parity": r["parity"],
            }
            for r in records
        ],
    }

    census_doc: dict[str, Any] = {
        "suite": suite,
        "v3_code_hash": records[0]["v3_code_hash"],
        "n_scenarios": len(records),
        "scenarios": [
            {
                "scenario_id": r["scenario_id"],
                "is_ashp": r["is_ashp"],
                "n_ahus": r["n_ahus"],
                "n_vavs": r["n_vavs"],
                "n_zones": r["n_zones"],
                "mae_vs_zero": r["mae_vs_zero"],
                "mean_p_term": r["mean_p_term"],
                "mean_c_term": r["mean_c_term"],
                "mean_e_term": r["mean_e_term"],
                "census": r["census"],
            }
            for r in records
        ],
    }

    lines = [
        f"# Stage 4A.0 Tier-1 Exact Parity & V3 Census (`{suite}`)",
        "",
        f"- **Gate Status:** `{'PASS' if all_pass else 'FAIL'}` "
        f"({parity_doc['n_pass']}/{parity_doc['n_scenarios']})",
        f"- **Max `|Δr_t|`:** `{parity_doc['max_abs_reward_err']:.3e}` "
        f"(limit `< 1e-6`)",
        f"- **Max `|NMBE_elec|`:** `{parity_doc['max_abs_nmbe_elec_pct']:.6f}%` "
        f"(limit `< 0.05%`)",
        f"- **Max `|NMBE_gas|`:** `{parity_doc['max_abs_nmbe_gas_pct']:.6f}%` "
        f"(limit `< 0.05%`)",
        "",
        "## 1. Tier-1 Exact Parity Table",
        "",
        "| Scenario | Plant | Steps | V3 MAE | `NMBE_e` | `NMBE_g` | "
        "`CV_e` | `CV_g` | `max|Δr|` | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in records:
        p = r["parity"]
        plant = "ASHP" if r["is_ashp"] else "Boiler"
        lines.append(
            f"| `{r['scenario_id']}` | {plant} | {r['num_steps']} | "
            f"{r['mae_vs_zero']:.6f} | {p['elec']['nmbe_pct']:+.5f}% | "
            f"{p['gas']['nmbe_pct']:+.5f}% | {p['elec']['cv_rmse_pct']:.5f}% | "
            f"{p['gas']['cv_rmse_pct']:.5f}% | {p['max_abs_reward_err']:.2e} | "
            f"{'PASS' if p['tier1_pass'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## 2. V3 Diagnostic Census (Regret Decomposition & Plant Waste)",
            "",
            "| Scenario | Comfort | Occ E | `U_pre` | Day0 | Holiday | `18:55` | "
            "Tail | `O_off` | `T_dis<305K` | `C_kink` | `19:00` Tank MJ | ASHP `>180kW` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in records:
        c = r["census"]
        rs = c["regret_shares"]
        vh = c["vav_heating"]
        oa = c["oa_and_off_leaks"]
        bt = c["boiler_tank"]
        ag = c["ashp_guard"]
        lines.append(
            f"| `{r['scenario_id']}` | {rs['comfort_share']*100:.1f}% | "
            f"{rs['occ_energy_share']*100:.1f}% | "
            f"{rs['u_precond_share']*100:.1f}% | "
            f"{rs['c_empty_on_day0_share']*100:.2f}% | "
            f"{rs['c_empty_on_holiday_share']*100:.2f}% | "
            f"{rs['c_empty_on_1855_share']*100:.2f}% | "
            f"{rs['c_empty_on_weekday_tail_share']*100:.2f}% | "
            f"{oa['occ_ahu_off_frac']*100:.1f}% | "
            f"{vh['frac_t_dis_lt_305k']*100:.1f}% | "
            f"{vh['c_kink_sat_frac']*100:.1f}% | "
            f"{bt['total_stranded_1900_above_310k_mj']:.0f} | "
            f"{ag['steps_gt_180kw']} ({ag['max_req_th_kw']:.0f}kW) |"
        )

    lines.extend(
        [
            "",
            "## 3. Omniscient Empty-Zone / Empty-AHU While Building Occupied",
            "",
            "| Scenario | `06–09` Z-Empty / AHU-Empty-ON | "
            "`09–13` Z-Empty / AHU-Empty-ON | `13–19` Z-Empty / AHU-Empty-ON | "
            "`v_rh` OFF Leaks (MJ) | `U_off` Precharge (MJ) |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for r in records:
        c = r["census"]
        ow = c["omniscient_empty_while_occ"]
        oa = c["oa_and_off_leaks"]
        bt = c["boiler_tank"]
        lines.append(
            f"| `{r['scenario_id']}` | "
            f"{ow['06_09']['empty_zone_frac']*100:.1f}% / "
            f"{ow['06_09']['empty_ahu_on_frac']*100:.1f}% | "
            f"{ow['09_13']['empty_zone_frac']*100:.1f}% / "
            f"{ow['09_13']['empty_ahu_on_frac']*100:.1f}% | "
            f"{ow['13_19']['empty_zone_frac']*100:.1f}% / "
            f"{ow['13_19']['empty_ahu_on_frac']*100:.1f}% | "
            f"{oa['vrh_leak_ahu_off_reheat_mj']:.1f} | "
            f"{bt['aborted_u_off_precharge_mj']:.1f} |"
        )

    md_text = "\n".join(lines) + "\n"
    out_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_root / "tier1_parity.json", parity_doc)
    atomic_write_json(out_root / "v3_census.json", census_doc)
    (out_root / "tier1_summary.md").write_text(md_text, encoding="utf-8")
    return parity_doc, census_doc, md_text


def main() -> None:
    """CLI entry point to gather Tier-1 parity and V3 census outputs."""
    parser = argparse.ArgumentParser(description="Gather Stage 4A.0 Tier-1 results.")
    parser.add_argument(
        "--suite",
        default="tier1_8",
        choices=("tune_fast_6", "tier1_8", "dev_29"),
    )
    parser.add_argument("--tasks-dir", default="reports/v4_stage4a/tier1_tasks")
    parser.add_argument("--out-root", default="reports/v4_stage4a")
    args = parser.parse_args()

    parity_doc, _, _ = gather_tier1(
        suite=args.suite,
        tasks_dir=(REPO_ROOT / args.tasks_dir).resolve(),
        out_root=(REPO_ROOT / args.out_root).resolve(),
    )
    print(
        f"Gathered {parity_doc['n_scenarios']} scenarios: "
        f"all_pass={parity_doc['all_pass']} "
        f"max_dR={parity_doc['max_abs_reward_err']:.3e} "
        f"max_NMBE_e={parity_doc['max_abs_nmbe_elec_pct']:.6f}% "
        f"max_NMBE_g={parity_doc['max_abs_nmbe_gas_pct']:.6f}%",
        flush=True,
    )
    if not parity_doc["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
