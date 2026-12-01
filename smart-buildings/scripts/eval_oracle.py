"""O5 offline oracle bound benchmark (`tune` scenarios only, never bundled).

Compares causal `supervisory_v4_econ`, causal `supervisory_v5`, and a privileged
`OracleSupervisoryV5` that has:
  1. True unlagged zone air temperatures (`sim.building.get_zone_average_temps()`)
  2. True exact current/future occupancy arrivals & holiday state (`sim._occupancy`)
  3. True 6-hour future outdoor temperature preview (`sim.weather_controller`)

Runs in parallel across `tune_fast` (or `tune`) and saves `reports/oracle_bound.json`.
"""

from __future__ import annotations

import argparse
import os
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from sb_ctrl.cv import FOLDS_PATH, load_folds
from sb_ctrl.experiment import atomic_write_json
from sb_ctrl.io import REPORTS_DIR, REPO_ROOT, configure_runtime_caches, ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl.policies import get_policy_registry
from sb_ctrl.policies.supervisory import CalibratedSupervisoryV5Policy


class OracleSupervisoryV5(CalibratedSupervisoryV5Policy):
    """Privileged offline oracle wrapping v5 with exact building/weather/occupancy truth."""

    name = "v5_oracle"

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any, env: Any, **kwargs: Any) -> None:
        super().__init__(building_meta_data, action_spec, **kwargs)
        self._env = env
        self._z_names = [z.room_id for z in self.p.zones]
        self._holiday_cache: dict[Any, bool] = {}
        orig_update = self.observer.update

        def _oracle_update(*args: Any, **ukwargs: Any) -> Any:
            st = orig_update(*args, **ukwargs)
            sim = self._env.building.simulator
            true_temps = sim.building.get_zone_average_temps()
            t_true = np.array([float(true_temps.get(z, st.t_air_now[i])) for i, z in enumerate(self._z_names)], dtype=np.float64)
            st.t_air_now = t_true
            st.t_free_next = (st.alpha * t_true + st.g_mass * st.t_mass_now + st.q_load) / np.maximum(st.alpha + st.g_mass, 1e-6)

            ts_utc = self._env.current_simulation_timestamp
            ts_loc = self._env.current_local_timestamp
            wc = sim.weather_controller
            fut_oats = [float(wc.get_current_temp(ts_utc + pd.Timedelta(hours=k))) for k in range(0, 7, 2)]
            st.t_out = min(float(wc.get_current_temp(ts_utc)), min(fut_oats)) if fut_oats else float(wc.get_current_temp(ts_utc))

            occ_mod = sim._occupancy
            day_key = ts_loc.date()
            is_hol = self._holiday_cache.get(day_key)
            if is_hol is None:
                t_mid_utc = (ts_loc.normalize() + pd.Timedelta(hours=12)).tz_convert("UTC")
                occ_mid = sum(float(occ_mod.average_zone_occupancy(z, t_mid_utc, t_mid_utc + pd.Timedelta(minutes=15))) for z in self._z_names)
                is_hol = occ_mid <= 0.1
                self._holiday_cache[day_key] = is_hol
            st.is_holiday = is_hol

            occ_now = float(self._env.building.num_occupants)
            if occ_now <= 0.1 and float(ts_loc.hour) >= 13.0:
                t_ev_utc = (ts_loc.normalize() + pd.Timedelta(hours=17)).tz_convert("UTC")
                occ_ev = sum(float(occ_mod.average_zone_occupancy(z, t_ev_utc, t_ev_utc + pd.Timedelta(minutes=15))) for z in self._z_names)
                st.all_departed = occ_ev <= 0.1
            else:
                st.all_departed = False
            return st

        self.observer.update = _oracle_update  # type: ignore[method-assign]


def _eval_one(task: tuple[str, str, str, int]) -> dict[str, Any]:
    policy_key, scen_id, scen_dir_rel, max_steps = task
    configure_runtime_caches()
    ensure_simulator_paths()

    scen_path = REPO_ROOT / scen_dir_rel
    env, meta, spec = load_scenario_env(scen_path)
    if policy_key == "v5_oracle":
        policy = OracleSupervisoryV5(meta, spec, env)
    else:
        policy = get_policy_registry()[policy_key](meta, spec)

    last_bundle = [None, None]
    orig = env.get_reward_info_and_response

    def _hook():
        ri, rr = orig()
        last_bundle[0], last_bundle[1] = ri, rr
        return ri, rr

    env.get_reward_info_and_response = _hook
    obs, _ = env.reset()

    sum_r = sum_p = sum_c = sum_e = 0.0
    occ_steps = unocc_steps = occ_gt5k = 0
    occ_ce = unocc_ce = 0.0
    for _ in range(max_steps):
        act = validate_policy_action(policy.get_action(obs), spec)
        obs, r, term, trunc, _ = env.step(act)
        _, rr = last_bundle
        sum_r += float(r)
        sum_p += 0.6 * float(rr.normalized_productivity_regret)
        c_t = 0.2 * float(rr.normalized_energy_cost)
        e_t = 0.2 * float(rr.normalized_carbon_emission)
        sum_c += c_t
        sum_e += e_t
        occ = float(env.building.num_occupants)
        if occ > 0.0:
            occ_steps += 1
            occ_ce += c_t + e_t
            if float(rr.normalized_productivity_regret) < -1.0:
                occ_gt5k += 1
        else:
            unocc_steps += 1
            unocc_ce += c_t + e_t
        if term or trunc:
            break

    n = max(1, occ_steps + unocc_steps)
    tot_ce = max(1e-12, sum_c + sum_e)
    return {
        "policy": policy_key,
        "scenario_id": scen_id,
        "mae": -sum_r / n,
        "p_term": sum_p / n,
        "c_term": sum_c / n,
        "e_term": sum_e / n,
        "gt5k_pct": 100.0 * occ_gt5k / max(1, occ_steps),
        "unocc_energy_share": unocc_ce / tot_ce,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="O5 privileged offline oracle bound on tune_fast/tune.")
    ap.add_argument("--split", choices=("tune_fast", "tune"), default="tune_fast")
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(REPORTS_DIR / "oracle_bound.json"))
    args = ap.parse_args()

    folds = load_folds(FOLDS_PATH, include_locked=False)
    sub = folds[folds["is_tune_fast"]] if args.split == "tune_fast" else folds[folds["tier"] == "tune"]
    policies = ("supervisory_v4_econ", "supervisory_v5", "v5_oracle")
    tasks = [(p, r["scenario_id"], r["scenario_dir"], args.steps) for p in policies for _, r in sub.iterrows()]

    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_eval_one, t) for t in tasks]
        for f in as_completed(futs):
            rows.append(f.result())

    df = pd.DataFrame(rows)
    summary = {}
    for p in policies:
        sub_df = df[df["policy"] == p]
        summary[p] = {
            "mean_mae": float(sub_df["mae"].mean()),
            "mean_p": float(sub_df["p_term"].mean()),
            "mean_c_plus_e": float((sub_df["c_term"] + sub_df["e_term"]).mean()),
            "mean_gt5k_pct": float(sub_df["gt5k_pct"].mean()),
            "mean_unocc_share": float(sub_df["unocc_energy_share"].mean()),
        }
        print(
            f"{p:20s}: MAE={summary[p]['mean_mae']:.6f} p={summary[p]['mean_p']:.6f} "
            f"c+e={summary[p]['mean_c_plus_e']:.6f} >5K={summary[p]['mean_gt5k_pct']:.2f}% unocc={summary[p]['mean_unocc_share']:.3f}",
            flush=True,
        )

    v5_mae = summary["supervisory_v5"]["mean_mae"]
    ora_mae = summary["v5_oracle"]["mean_mae"]
    gap_pct = 100.0 * (v5_mae - ora_mae) / max(1e-9, v5_mae)
    print(f"Oracle headroom vs causal supervisory_v5: {gap_pct:+.2f}%", flush=True)
    atomic_write_json(pathlib.Path(args.out), {"split": args.split, "steps": args.steps, "summary": summary, "oracle_headroom_pct": gap_pct, "episodes": rows})


if __name__ == "__main__":
    main()
