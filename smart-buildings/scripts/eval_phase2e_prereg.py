"""Mechanical evaluator for Phase 2E one-shot conf-15 and audit-18 promotion rules."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ROLLOUTS_DIR = REPO_ROOT / "reports" / "rollouts"


def _load(fname: str) -> dict[str, Any]:
    return json.loads((ROLLOUTS_DIR / fname).read_text(encoding="utf-8"))


def _ep_map(d: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {e["scenario_id"]: e for e in d["episodes"]}


def _mean_abs_0609(d: dict[str, Any]) -> float:
    return float(np.mean([abs(float(e["mean_norm_regret_by_hour"]["06_09"])) for e in d["episodes"]]))


def main() -> None:
    v1_conf = _load("v4_tight_conf15.json")
    v1_audit = _load("v4_tight_audit18.json")
    v1_conf_eps = _ep_map(v1_conf)
    v1_audit_eps = _ep_map(v1_audit)

    v1_conf_mae = float(v1_conf["overall"]["mae_vs_zero"])
    v1_audit_mae = float(v1_audit["overall"]["mae_vs_zero"])
    v1_fb1_gt5k = float(v1_conf_eps["building_train_1/fairbanks_1"]["pct_occ_steps_gt5k"])

    out: dict[str, Any] = {
        "v1_reference": {
            "conf15_mae": round(v1_conf_mae, 6),
            "conf15_gt5k_pct": round(float(v1_conf["overall"]["pct_occ_steps_gt5k"]), 4),
            "conf15_wk": round(float(v1_conf["overall"]["worst_occ_excursion_k"]), 2),
            "conf15_0609_abs_mean": round(_mean_abs_0609(v1_conf), 6),
            "conf15_b1_fairbanks1_gt5k_pct": round(v1_fb1_gt5k, 4),
            "audit18_mae": round(v1_audit_mae, 6),
            "audit18_gt5k_pct": round(float(v1_audit["overall"]["pct_occ_steps_gt5k"]), 4),
            "audit18_wk": round(float(v1_audit["overall"]["worst_occ_excursion_k"]), 2),
        },
        "slotA": None,
        "slotB": None,
    }

    sa_conf_path = ROLLOUTS_DIR / "v6_slotA_conf15.json"
    sa_audit_path = ROLLOUTS_DIR / "v6_slotA_audit18.json"
    if sa_conf_path.exists() and sa_audit_path.exists():
        sa_conf = _load("v6_slotA_conf15.json")
        sa_audit = _load("v6_slotA_audit18.json")
        sa_conf_eps = _ep_map(sa_conf)
        sa_audit_eps = _ep_map(sa_audit)

        sa_conf_mae = float(sa_conf["overall"]["mae_vs_zero"])
        sa_audit_mae = float(sa_audit["overall"]["mae_vs_zero"])
        sa_conf_wins = sum(
            1 for k in v1_conf_eps if float(sa_conf_eps[k]["mae_vs_zero"]) < float(v1_conf_eps[k]["mae_vs_zero"])
        )
        sa_audit_wins = sum(
            1 for k in v1_audit_eps if float(sa_audit_eps[k]["mae_vs_zero"]) < float(v1_audit_eps[k]["mae_vs_zero"])
        )
        sa_fb1_gt5k = float(sa_conf_eps["building_train_1/fairbanks_1"]["pct_occ_steps_gt5k"])
        sa_audit_gt5k = float(sa_audit["overall"]["pct_occ_steps_gt5k"])
        sa_conf_0609 = _mean_abs_0609(sa_conf)

        g1 = (sa_conf_mae <= 0.008289) and (sa_conf_wins >= 10)
        g2 = sa_fb1_gt5k <= 3.14
        g3 = (sa_audit_mae <= 0.006668) and (sa_audit_gt5k == 0.0)
        out["slotA"] = {
            "conf15_mae": round(sa_conf_mae, 6),
            "conf15_delta_vs_v1_pct": round((sa_conf_mae / v1_conf_mae - 1.0) * 100.0, 2),
            "conf15_wins_vs_v1": f"{sa_conf_wins}/15",
            "conf15_gt5k_pct": round(float(sa_conf["overall"]["pct_occ_steps_gt5k"]), 4),
            "conf15_wk": round(float(sa_conf["overall"]["worst_occ_excursion_k"]), 2),
            "conf15_0609_abs_mean": round(sa_conf_0609, 6),
            "conf15_b1_fairbanks1_gt5k_pct": round(sa_fb1_gt5k, 4),
            "conf15_b1_fairbanks1_mae": round(float(sa_conf_eps["building_train_1/fairbanks_1"]["mae_vs_zero"]), 6),
            "audit18_mae": round(sa_audit_mae, 6),
            "audit18_delta_vs_v1_pct": round((sa_audit_mae / v1_audit_mae - 1.0) * 100.0, 2),
            "audit18_wins_vs_v1": f"{sa_audit_wins}/18",
            "audit18_gt5k_pct": round(sa_audit_gt5k, 4),
            "audit18_wk": round(float(sa_audit["overall"]["worst_occ_excursion_k"]), 2),
            "gate_conf_mae_and_wins": g1,
            "gate_fb1_gt5k": g2,
            "gate_audit_mae_and_zero_gt5k": g3,
            "PROMOTE": g1 and g2 and g3,
        }

        sb_conf_path = ROLLOUTS_DIR / "v6_slotB_conf15.json"
        sb_audit_path = ROLLOUTS_DIR / "v6_slotB_audit18.json"
        if sb_conf_path.exists() and sb_audit_path.exists():
            sb_conf = _load("v6_slotB_conf15.json")
            sb_audit = _load("v6_slotB_audit18.json")
            sb_conf_eps = _ep_map(sb_conf)
            sb_audit_eps = _ep_map(sb_audit)

            sb_conf_mae = float(sb_conf["overall"]["mae_vs_zero"])
            sb_audit_mae = float(sb_audit["overall"]["mae_vs_zero"])
            sb_conf_wins = sum(
                1 for k in v1_conf_eps if float(sb_conf_eps[k]["mae_vs_zero"]) < float(v1_conf_eps[k]["mae_vs_zero"])
            )
            sb_audit_wins = sum(
                1 for k in v1_audit_eps if float(sb_audit_eps[k]["mae_vs_zero"]) < float(v1_audit_eps[k]["mae_vs_zero"])
            )
            sb_conf_gt5k = float(sb_conf["overall"]["pct_occ_steps_gt5k"])
            sb_conf_wk = float(sb_conf["overall"]["worst_occ_excursion_k"])
            sb_conf_0609 = _mean_abs_0609(sb_conf)
            sb_audit_gt5k = float(sb_audit["overall"]["pct_occ_steps_gt5k"])

            safer_than_sa = (
                (sb_conf_0609 < sa_conf_0609)
                or (sb_conf_gt5k < float(sa_conf["overall"]["pct_occ_steps_gt5k"]))
                or (sb_conf_wk < float(sa_conf["overall"]["worst_occ_excursion_k"]))
            )
            bg1 = (sb_conf_mae <= 0.008289) and safer_than_sa
            bg2 = (sb_audit_mae <= 0.006668) and (sb_audit_gt5k == 0.0)
            out["slotB"] = {
                "policy_kwargs": sb_conf.get("policy_kwargs", {}),
                "conf15_mae": round(sb_conf_mae, 6),
                "conf15_delta_vs_v1_pct": round((sb_conf_mae / v1_conf_mae - 1.0) * 100.0, 2),
                "conf15_wins_vs_v1": f"{sb_conf_wins}/15",
                "conf15_gt5k_pct": round(sb_conf_gt5k, 4),
                "conf15_wk": round(sb_conf_wk, 2),
                "conf15_0609_abs_mean": round(sb_conf_0609, 6),
                "conf15_b1_fairbanks1_gt5k_pct": round(float(sb_conf_eps["building_train_1/fairbanks_1"]["pct_occ_steps_gt5k"]), 4),
                "audit18_mae": round(sb_audit_mae, 6),
                "audit18_delta_vs_v1_pct": round((sb_audit_mae / v1_audit_mae - 1.0) * 100.0, 2),
                "audit18_wins_vs_v1": f"{sb_audit_wins}/18",
                "audit18_gt5k_pct": round(sb_audit_gt5k, 4),
                "audit18_wk": round(float(sb_audit["overall"]["worst_occ_excursion_k"]), 2),
                "safer_than_slotA_on_conf15": safer_than_sa,
                "gate_conf_and_safer": bg1,
                "gate_audit_mae_and_zero_gt5k": bg2,
                "PROMOTE": bg1 and bg2,
            }

    out_path = REPO_ROOT / "reports" / "v2_phase2e_prereg_eval.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
