"""Zero-overhead closed-loop rollout harness and exact reward decomposer."""

from __future__ import annotations

import pathlib
import time
from typing import Any

import numpy as np
import pandas as pd

from sb_ctrl.io import load_scenario_env, validate_policy_action


def run_rollout(
    policy_cls: type[Any],
    scenario_dir: pathlib.Path,
    max_steps: int = 8640,
    policy_kwargs: dict[str, Any] | None = None,
    policy_label: str | None = None,
) -> dict[str, Any]:
    """Run one deterministic rollout with hooked zero-overhead reward decomposition."""
    from smart_buildings.smart_control.utils import conversion_utils

    scen_path = pathlib.Path(scenario_dir).resolve()
    building = scen_path.parent.name
    weather = scen_path.name

    t_wall0 = time.perf_counter()
    env, meta, spec = load_scenario_env(scen_path)
    kwargs = policy_kwargs or {}
    policy = policy_cls(meta, spec, **kwargs) if kwargs else policy_cls(meta, spec)

    last_bundle: list[Any] = [None, None]
    orig_get_ri = env.get_reward_info_and_response

    def _hooked_get_ri():
        ri, rr = orig_get_ri()
        last_bundle[0] = ri
        last_bundle[1] = rr
        return ri, rr

    env.get_reward_info_and_response = _hooked_get_ri

    obs, _ = env.reset()
    t_pol = 0.0
    t_sim = 0.0

    n_steps = 0
    sum_reward = 0.0
    sum_p = 0.0
    sum_c = 0.0
    sum_e = 0.0
    max_id_err = 0.0

    occ_steps = 0
    unocc_steps = 0
    occ_c = 0.0
    unocc_c = 0.0
    occ_e = 0.0
    unocc_e = 0.0

    sum_blower_w = 0.0
    sum_ac_w = 0.0
    sum_pump_w = 0.0
    sum_gas_w = 0.0
    sum_elec_usd = 0.0
    sum_gas_usd = 0.0
    sum_carbon_kg = 0.0

    occ_oob_steps = 0
    occ_gt5k_steps = 0
    worst_occ_excursion_k = 0.0

    buckets: dict[str, list[float]] = {
        "06_09": [0.0, 0],
        "09_12": [0.0, 0],
        "12_16": [0.0, 0],
        "16_19": [0.0, 0],
        "other": [0.0, 0],
    }

    for _ in range(max_steps):
        a0 = time.perf_counter()
        raw_act = policy.get_action(obs)
        act = validate_policy_action(raw_act, spec)
        a1 = time.perf_counter()
        obs, r, term, trunc, _ = env.step(act)
        a2 = time.perf_counter()

        t_pol += a1 - a0
        t_sim += a2 - a1

        ri, rr = last_bundle[0], last_bundle[1]
        r_val = float(r)
        if not np.isfinite(r_val):
            raise RuntimeError(f"Non-finite / rejected step reward {r_val} at step {n_steps} in {building}/{weather}")

        p_term = 0.6 * float(rr.normalized_productivity_regret)
        c_term = 0.2 * float(rr.normalized_energy_cost)
        e_term = 0.2 * float(rr.normalized_carbon_emission)
        id_err = abs((p_term - c_term - e_term) - r_val)
        if id_err > max_id_err:
            max_id_err = id_err

        n_steps += 1
        sum_reward += r_val
        sum_p += p_term
        sum_c += c_term
        sum_e += e_term

        if float(rr.total_occupancy) > 0.0:
            occ_steps += 1
            occ_c += c_term
            occ_e += e_term
            max_dev = 0.0
            for zri in ri.zone_reward_infos.values():
                if zri.average_occupancy <= 0.0:
                    continue
                dev = max(
                    0.0,
                    float(zri.zone_air_temperature) - float(zri.cooling_setpoint_temperature),
                    float(zri.heating_setpoint_temperature) - float(zri.zone_air_temperature),
                )
                if dev > max_dev:
                    max_dev = dev
            if max_dev > 0.0:
                occ_oob_steps += 1
            if max_dev > 5.0:
                occ_gt5k_steps += 1
            if max_dev > worst_occ_excursion_k:
                worst_occ_excursion_k = max_dev
        else:
            unocc_steps += 1
            unocc_c += c_term
            unocc_e += e_term

        for ahu_ri in ri.air_handler_reward_infos.values():
            sum_blower_w += float(ahu_ri.blower_electrical_energy_rate)
            sum_ac_w += abs(float(ahu_ri.air_conditioning_electrical_energy_rate))
        for blr_ri in ri.boiler_reward_infos.values():
            sum_pump_w += float(blr_ri.pump_electrical_energy_rate)
            sum_gas_w += float(blr_ri.natural_gas_heating_energy_rate)
        for hp_ri in ri.heat_pump_reward_infos.values():
            sum_pump_w += float(hp_ri.pump_electrical_energy_rate)
            sum_ac_w += abs(float(hp_ri.electricity_heating_energy_rate))

        sum_elec_usd += float(rr.electricity_energy_cost)
        sum_gas_usd += float(rr.natural_gas_energy_cost)
        sum_carbon_kg += float(rr.carbon_emitted)

        step_start_ts = conversion_utils.proto_to_pandas_timestamp(ri.start_timestamp) - pd.Timedelta(seconds=300)
        hr = int(step_start_ts.hour)
        if 6 <= hr < 9:
            bkey = "06_09"
        elif 9 <= hr < 12:
            bkey = "09_12"
        elif 12 <= hr < 16:
            bkey = "12_16"
        elif 16 <= hr < 19:
            bkey = "16_19"
        else:
            bkey = "other"
        buckets[bkey][0] += float(rr.normalized_productivity_regret)
        buckets[bkey][1] += 1

        if term or trunc:
            break

    if max_id_err >= 1e-5:
        raise AssertionError(f"Reward identity error {max_id_err} >= 1e-5 on {building}/{weather}")

    wall_s = time.perf_counter() - t_wall0
    mean_reward = sum_reward / n_steps
    pol_ms = t_pol / n_steps * 1000.0
    sim_ms = t_sim / n_steps * 1000.0
    total_c = occ_c + unocc_c
    total_e = occ_e + unocc_e

    return {
        "policy": policy_label or getattr(policy, "name", policy_cls.__name__),
        "policy_kwargs": dict(kwargs),
        "scenario_id": f"{building}/{weather}",
        "building": building,
        "weather": weather,
        "station": weather.rsplit("_", 1)[0],
        "num_steps": n_steps,
        "mean_reward": mean_reward,
        "mae_vs_zero": -mean_reward,
        "mean_p_term": sum_p / n_steps,
        "mean_c_term": sum_c / n_steps,
        "mean_e_term": sum_e / n_steps,
        "max_identity_err": max_id_err,
        "occ_steps": occ_steps,
        "unocc_steps": unocc_steps,
        "occ_energy_share": (occ_c / total_c) if total_c > 0 else 0.0,
        "unocc_energy_share": (unocc_c / total_c) if total_c > 0 else 0.0,
        "occ_carbon_share": (occ_e / total_e) if total_e > 0 else 0.0,
        "unocc_carbon_share": (unocc_e / total_e) if total_e > 0 else 0.0,
        "mean_blower_w": sum_blower_w / n_steps,
        "mean_ac_elec_w": sum_ac_w / n_steps,
        "mean_pump_w": sum_pump_w / n_steps,
        "mean_gas_w": sum_gas_w / n_steps,
        "total_electricity_usd": sum_elec_usd,
        "total_gas_usd": sum_gas_usd,
        "total_carbon_kg": sum_carbon_kg,
        "pct_occ_steps_oob": (occ_oob_steps / occ_steps * 100.0) if occ_steps else 0.0,
        "pct_occ_steps_gt5k": (occ_gt5k_steps / occ_steps * 100.0) if occ_steps else 0.0,
        "worst_occ_excursion_k": worst_occ_excursion_k,
        "mean_norm_regret_by_hour": {
            k: (v[0] / v[1] if v[1] > 0 else 0.0) for k, v in buckets.items()
        },
        "policy_ms_per_step": pol_ms,
        "sim_ms_per_step": sim_ms,
        "wall_s": wall_s,
        "projected_259200_h": (pol_ms + sim_ms) * 259200.0 / 1000.0 / 3600.0,
    }
