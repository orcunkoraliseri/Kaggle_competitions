"""Read-only step trace of V2 (v6_switched_mpc) on proc_shift/b2_fairbanks_m15k (m7)."""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import compute_sb_ctrl_hash
from sb_ctrl.io import configure_runtime_caches, ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl.policies.switched_mpc import SwitchedMPCV6Policy


def main() -> None:
    configure_runtime_caches()
    ensure_simulator_paths()
    from smart_buildings.smart_control.utils import conversion_utils

    scen_dir = REPO_ROOT / "data/generated/train_proc/proc_shift/b2_fairbanks_m15k"
    env, meta, spec = load_scenario_env(scen_dir)
    pol = SwitchedMPCV6Policy(meta, spec)
    p = pol.p

    last_bundle: list[Any] = [None, None]
    orig_get_ri = env.get_reward_info_and_response

    def _hooked_get_ri():
        ri, rr = orig_get_ri()
        last_bundle[0] = ri
        last_bundle[1] = rr
        return ri, rr

    env.get_reward_info_and_response = _hooked_get_ri

    obs, _ = env.reset()
    gt5k_steps: list[dict[str, Any]] = []
    gt5k_by_date: dict[str, int] = {}
    holiday_window: list[dict[str, Any]] = []
    worst_exc_all = 0.0
    worst_rec: dict[str, Any] | None = None

    for step_i in range(8640):
        act = validate_policy_action(pol.get_action(obs), spec)
        obs_next, rew, term, trunc, _ = env.step(act)
        ri, rr = last_bundle[0], last_bundle[1]

        ts = conversion_utils.proto_to_pandas_timestamp(ri.start_timestamp) - pd.Timedelta(seconds=300)
        date_str = ts.strftime("%Y-%m-%d")
        t_str = ts.strftime("%H:%M")
        dow = int(ts.weekday())

        occ_total = float(rr.total_occupancy)
        max_exc = 0.0
        min_z = 999.0
        for z_info in ri.zone_reward_infos.values():
            zt = float(z_info.zone_air_temperature)
            if zt < min_z:
                min_z = zt
            if float(z_info.average_occupancy) > 0.0:
                exc = max(
                    0.0,
                    float(z_info.heating_setpoint_temperature) - zt,
                    zt - float(z_info.cooling_setpoint_temperature),
                )
                if exc > max_exc:
                    max_exc = exc

        st_obs = pol.observer
        oat_k = float(st_obs._oat_24h[(st_obs._oat_24h_ptr - 1) % st_obs._oat_24h.size])
        rec = {
            "step": step_i,
            "ts": f"{date_str} {t_str}",
            "dow": dow,
            "oat_c": round(oat_k - 273.15, 2),
            "min_tz_c": round(min_z - 273.15, 2),
            "occ_total": round(occ_total, 2),
            "max_occ_exc_k": round(max_exc, 3),
            "empty_steps_arr": int(getattr(st_obs, "_empty_steps_since_arr_start", 0)),
            "occ_seen_today": bool(getattr(st_obs, "_occ_seen_today", False)),
            "ahu_on_cnt": int(np.sum(act["discrete_action"][: len(p.ahus)])) if len(p.ahus) > 0 else 0,
            "hws_on": int(act["discrete_action"][p.water_discrete_idx]) if 0 <= p.water_discrete_idx < p.n_discrete else -1,
            "p_term": round(0.6 * float(rr.normalized_productivity_regret), 5),
            "c_term": round(0.2 * float(rr.normalized_energy_cost), 5),
            "e_term": round(0.2 * float(rr.normalized_carbon_emission), 5),
            "reward": round(float(rew), 5),
        }

        if occ_total > 0.0 and max_exc > worst_exc_all:
            worst_exc_all = max_exc
            worst_rec = rec

        if occ_total > 0.0 and max_exc > 5.0:
            gt5k_steps.append(rec)
            gt5k_by_date[date_str] = gt5k_by_date.get(date_str, 0) + 1

        # Capture full 2023-02-19 .. 2023-02-22 around Presidents' Day Mon 2023-02-20
        if date_str in ("2023-02-19", "2023-02-20", "2023-02-21", "2023-02-22") and (step_i % 6 == 0 or max_exc > 2.0):
            holiday_window.append(rec)

        obs = obs_next
        if term or trunc:
            break

    out = {
        "scenario": "proc_shift/b2_fairbanks_m15k",
        "code_hash": compute_sb_ctrl_hash(),
        "total_gt5k_occ_steps": len(gt5k_steps),
        "worst_occ_excursion_k": round(worst_exc_all, 3),
        "worst_rec": worst_rec,
        "gt5k_by_date": gt5k_by_date,
        "first_15_gt5k": gt5k_steps[:15],
        "holiday_window_count": len(holiday_window),
        "holiday_window_samples": holiday_window,
    }
    out_path = REPO_ROOT / "reports/v2_diagnostics/b2_fairbanks_m15k_holiday_trace.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "total_gt5k_occ_steps": len(gt5k_steps),
        "worst_occ_excursion_k": round(worst_exc_all, 3),
        "gt5k_by_date": gt5k_by_date,
        "worst_rec": worst_rec,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
