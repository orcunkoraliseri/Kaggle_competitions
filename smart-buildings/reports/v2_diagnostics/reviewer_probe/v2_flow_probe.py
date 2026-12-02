"""Read-only reviewer probe: is occupied-heating airflow above the discharge-cap optimum? (locked v6_switched_mpc)."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = pathlib.Path(r"C:\Users\o_iseri\Desktop\kaggle\smart-buildings")
OUT = pathlib.Path(__file__).resolve().parent / "v2_flow_probe.json"
sys.path.insert(0, str(REPO / "src"))
RHO_CP = 1.2 * 1006.0
T_CAP = 308.15
SCEN = [
    "data/raw/smart_buildings/training_scenarios/building_train_8/fairbanks_8",
    "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1",
    "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2",
]


def _one(rel: str) -> dict:
    from sb_ctrl.io import configure_runtime_caches, ensure_simulator_paths, load_scenario_env, validate_policy_action

    configure_runtime_caches()
    ensure_simulator_paths()
    from sb_ctrl.policies.switched_mpc import SwitchedMPCV6Policy

    env, meta, spec = load_scenario_env(REPO / rel)
    pol = SwitchedMPCV6Policy(meta, spec)
    sim = env.building.simulator
    hv = sim._hvac
    hws = hv._hot_water_system
    bundle = [None, None]
    orig = env.get_reward_info_and_response

    def hooked():
        ri, rr = orig()
        bundle[0], bundle[1] = ri, rr
        return ri, rr

    env.get_reward_info_and_response = hooked
    obs, _ = env.reset()
    acc = dict(n_heat=0, gas=0.0, reheat_coils=0.0, excess_flow_reheat=0.0, excess_vs_200pa=0.0, oa_load=0.0, oa_load_min200=0.0,
               frac_vav_min_damper=0.0, mean_p_on=0.0, n_heat_vav=0, mean_discharge_c=0.0)
    for _ in range(8640):
        s = pol.p.sanitize_obs(obs)
        hour, dow, cm_now, _cs, _o = pol.p.decode_time(s)
        act = validate_policy_action(pol.get_action(obs), spec)
        obs, *_ = env.step(act)
        ri, rr = bundle
        if not (cm_now and float(rr.total_occupancy) > 0.0):
            continue
        gas = sum(float(x.natural_gas_heating_energy_rate) for x in ri.boiler_reward_infos.values())
        if gas < 1000.0:
            continue
        t_amb = float(sim._weather_controller.get_current_temp(sim._current_timestamp))
        zt = sim.building.get_zone_average_temps()
        try:
            rts = sim._recirculation_temps(zt)
        except Exception:
            rts = {}
        t_w = float(hws.supply_water_temperature_sensor)
        acc["n_heat"] += 1
        acc["gas"] += gas
        ahu_p = []
        n_vav = 0
        n_min = 0
        for vav_id, vav in hv._vavs.items():
            ahu = vav.air_handler
            if float(ahu.air_flow_rate) <= 0.0:
                continue
            rt = rts.get(ahu.device_id(), rts.get(ahu, None)) if isinstance(rts, dict) else None
            zones = hv._vav_id_to_zones.get(vav_id, []) if hasattr(hv, "_vav_id_to_zones") else []
            tz_list = [float(zt[z]) for z in zones if z in zt]
            t_z = sum(tz_list) / len(tz_list) if tz_list else 294.0
            if rt is None:
                rt = t_z
            t_sa = float(ahu.get_supply_air_temp(float(rt), t_amb))
            g = RHO_CP * float(vav.flow_rate_demand)
            p_ahu = float(ahu.supply_air_static_pressure_setpoint)
            g_min_now = RHO_CP * 0.1 * vav.max_air_flow_rate * math.sqrt(p_ahu / 2000.0) * float(vav.supply_air_flow_ratio)
            g_min_200 = RHO_CP * 0.1 * vav.max_air_flow_rate * math.sqrt(200.0 / 2000.0)
            ahu_p.append(p_ahu)
            n_vav += 1
            n_min += int(float(vav.damper_setting) <= 0.105)
            acc["oa_load"] += (1.0 - float(ahu.recirculation)) * g * max(0.0, float(rt) - t_amb) / max(1, 1)
            acc["oa_load_min200"] += 0.3 * g_min_200 * max(0.0, float(rt) - t_amb)
            if float(vav.reheat_valve_setting) <= 0.0:
                continue
            q_rh = float(vav.compute_reheat_energy_rate(t_sa, t_w))
            if q_rh <= 0.0:
                continue
            t_d = float(vav.compute_zone_supply_temp(t_sa, t_w))
            q_z = g * (t_d - t_z)
            acc["reheat_coils"] += q_rh
            acc["n_heat_vav"] += 1
            acc["mean_discharge_c"] += t_d - 273.15
            if q_z > 0.0 and t_z < T_CAP - 1.0:
                g_star = max(g_min_now, q_z / (T_CAP - t_z))
                g_star200 = max(g_min_200, q_z / (T_CAP - t_z))
                acc["excess_flow_reheat"] += max(0.0, g - g_star) * max(0.0, t_z - t_sa)
                acc["excess_vs_200pa"] += max(0.0, g - g_star200) * max(0.0, t_z - t_sa)
        if n_vav:
            acc["frac_vav_min_damper"] += n_min / n_vav
        if ahu_p:
            acc["mean_p_on"] += sum(ahu_p) / len(ahu_p)
    n = max(1, acc["n_heat"])
    out = {k: (v / n if k not in ("n_heat", "n_heat_vav", "mean_discharge_c") else v) for k, v in acc.items()}
    out["mean_discharge_c"] = acc["mean_discharge_c"] / max(1, acc["n_heat_vav"])
    out["scenario"] = rel.split("/")[-2] + "/" + rel.split("/")[-1]
    return out


def main() -> None:
    res = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for f in as_completed([ex.submit(_one, s) for s in SCEN]):
            res.append(f.result())
            print(json.dumps(res[-1]), flush=True)
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
