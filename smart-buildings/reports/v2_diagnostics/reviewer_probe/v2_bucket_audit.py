"""Read-only reviewer audit: step-level energy/regret buckets for locked v6_switched_mpc (code_hash 2992711848bcfa11).

Writes only to the scratchpad. Does not touch reports/, caches, or the experiment log.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

REPO = pathlib.Path(r"C:\Users\o_iseri\Desktop\kaggle\smart-buildings")
OUT = pathlib.Path(__file__).resolve().parent / "v2_bucket_audit.json"
sys.path.insert(0, str(REPO / "src"))

SCENARIOS = [
    "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2",
    "data/raw/smart_buildings/training_scenarios/building_train_2/phoenix_6",
    "data/raw/smart_buildings/training_scenarios/building_train_5/denver_3",
    "data/raw/smart_buildings/training_scenarios/building_train_5/singapore_4",
    "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1",
    "data/raw/smart_buildings/training_scenarios/building_train_8/fairbanks_8",
    "data/generated/train_proc/proc_tight/fairbanks_cold",
    "data/generated/train_proc/proc_shift/b8_fairbanks_m18k",
]
RHO_CP = 1.2 * 1006.0
BUCKETS = ("U_off", "U_precond", "U_freeze", "C_empty_off", "C_empty_on", "O_off", "O_on_heat", "O_on_cool", "O_on_vent")


def _one(rel: str) -> dict:
    from sb_ctrl.io import configure_runtime_caches, ensure_simulator_paths, load_scenario_env, validate_policy_action

    configure_runtime_caches()
    ensure_simulator_paths()
    from sb_ctrl.experiment import compute_sb_ctrl_hash
    from sb_ctrl.policies.switched_mpc import SwitchedMPCV6Policy

    t0 = time.perf_counter()
    env, meta, spec = load_scenario_env(REPO / rel)
    pol = SwitchedMPCV6Policy(meta, spec)
    sim = env.building.simulator
    ahs = sim._hvac.air_handler.ahus
    bundle = [None, None]
    orig = env.get_reward_info_and_response

    def hooked():
        ri, rr = orig()
        bundle[0], bundle[1] = ri, rr
        return ri, rr

    env.get_reward_info_and_response = hooked
    obs, _ = env.reset()

    acc = {b: dict(n=0, p=0.0, c=0.0, e=0.0, gas=0.0, ac=0.0, fan=0.0, pump=0.0, tout=0.0, oa_heat=0.0, minflow=0) for b in BUCKETS}
    morning = dict(n=0, p=0.0, gt2k=0, gt5k=0)
    for _ in range(8640):
        s = pol.p.sanitize_obs(obs)
        hour, dow, cm_now, _cs, _occ = pol.p.decode_time(s)
        h_to = float(pol.p.hours_to_next_comfort(hour, dow, cm_now))
        act = validate_policy_action(pol.get_action(obs), spec)
        disc = act["discrete_action"]
        ahu_on = [int(disc[a.act_discrete_idx]) for a in pol.p.ahus]
        any_on = any(ahu_on)
        obs, r, *_ = env.step(act)
        ri, rr = bundle
        p = 0.6 * float(rr.normalized_productivity_regret)
        c = 0.2 * float(rr.normalized_energy_cost)
        e = 0.2 * float(rr.normalized_carbon_emission)
        occ = float(rr.total_occupancy) > 0.0
        gas = sum(float(x.natural_gas_heating_energy_rate) for x in ri.boiler_reward_infos.values())
        hp = sum(abs(float(x.electricity_heating_energy_rate)) for x in ri.heat_pump_reward_infos.values())
        pump = sum(float(x.pump_electrical_energy_rate) for x in ri.boiler_reward_infos.values()) + sum(
            float(x.pump_electrical_energy_rate) for x in ri.heat_pump_reward_infos.values()
        )
        ac = sum(abs(float(x.air_conditioning_electrical_energy_rate)) for x in ri.air_handler_reward_infos.values()) + hp
        fan = sum(float(x.blower_electrical_energy_rate) for x in ri.air_handler_reward_infos.values())

        t_out = float(sim._weather_controller.get_current_temp(sim._current_timestamp))
        zt = [float(z.zone_air_temperature) for z in ri.zone_reward_infos.values()]
        t_ret = float(np.mean(zt)) if zt else 294.0
        oa_heat = 0.0
        minflow = 0
        for ahu in ahs:
            q = float(ahu.air_flow_rate)
            if q > 0.0:
                oa_heat += (1.0 - float(ahu.recirculation)) * q * RHO_CP * max(0.0, t_ret - t_out)
        if not cm_now:
            b = "U_off" if not any_on else ("U_precond" if h_to <= 9.0 else "U_freeze")
        elif not occ:
            b = "C_empty_on" if any_on else "C_empty_off"
        elif not any_on:
            b = "O_off"
        elif gas + hp > 1000.0 and (gas + hp) > 3.0 * ac:
            b = "O_on_heat"
        elif ac > 200.0:
            b = "O_on_cool"
        else:
            b = "O_on_vent"
        a = acc[b]
        a["n"] += 1
        a["p"] += p
        a["c"] += c
        a["e"] += e
        a["gas"] += gas + hp
        a["ac"] += ac - hp
        a["fan"] += fan
        a["pump"] += pump
        a["tout"] += t_out
        a["oa_heat"] += oa_heat if (gas + hp) > 0.0 else 0.0
        if occ and 6.0 <= hour < 9.0:
            morning["n"] += 1
            morning["p"] += p
            dev = 0.0
            for z in ri.zone_reward_infos.values():
                if z.average_occupancy > 0:
                    dev = max(dev, float(z.heating_setpoint_temperature) - float(z.zone_air_temperature), float(z.zone_air_temperature) - float(z.cooling_setpoint_temperature))
            morning["gt2k"] += int(dev > 2.0)
            morning["gt5k"] += int(dev > 5.0)
    return dict(scenario=rel.split("/", 3)[-1], code_hash=compute_sb_ctrl_hash(), buckets=acc, morning=morning, wall_s=time.perf_counter() - t0)


def main() -> None:
    res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_one, s): s for s in SCENARIOS}
        for f in as_completed(futs):
            out = f.result()
            res.append(out)
            print(f"done {out['scenario']} {out['wall_s']:.0f}s", flush=True)
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
