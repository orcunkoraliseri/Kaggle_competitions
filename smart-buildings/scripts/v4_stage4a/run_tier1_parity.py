"""Execute Stage 4A.0 Tier-1 exact billing/reward parity and V3 census."""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sb_ctrl.experiment import atomic_write_json, get_git_revision
from sb_ctrl.io import (
    configure_runtime_caches,
    ensure_simulator_paths,
    load_scenario_env,
    validate_policy_action,
)
from sb_ctrl_v3 import compute_v3_hash, get_v3_policy_registry
from scripts.v4_stage4a.exact_billing import (
    WATER_CP,
    WATER_DENSITY,
    compute_nmbe_cvrmse,
    extract_plant_static_config,
    extract_step_commands,
    tier1_reconstruct_step,
)
from scripts.v4_stage4a.scenarios import (
    EXPECTED_V3_HASH,
    V3_ANCHOR_CONFIG,
    assert_scenarios_safe,
    load_stage4a_scenarios,
)

GATE_MAX_ID_ERR: float = 1.0e-6
GATE_MAX_NMBE_PCT: float = 0.05
GATE_MAX_CVRMSE_PCT: float = 0.25
GATE_MAX_REWARD_ERR: float = 1.0e-6


def _extract_zone_temps_vec(sim: Any, zone_ids: tuple[str, ...]) -> np.ndarray:
    """Return ordered per-zone mean temperatures in K matching `zone_ids`.

    Args:
        sim: Active `SimulatorFlexibleGeometries` instance.
        zone_ids: Ordered tuple of zone ID strings.

    Returns:
        1-D float64 vector of zone air temperatures in K.
    """
    avg_temps = sim.building.get_zone_average_temps()
    return np.array([float(avg_temps[zid]) for zid in zone_ids], dtype=np.float64)


def run_tier1_scenario(
    scen: dict[str, Any],
    *,
    max_steps: int = 8640,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """Replay frozen V3 on one scenario, verifying Tier-1 parity and V3 census.

    Args:
        scen: Scenario dictionary from `load_stage4a_scenarios`.
        max_steps: Episode horizon in 5-minute steps (default 8640 = 30 days).
        repo_root: Repository root directory.

    Returns:
        Dictionary containing exact Tier-1 parity metrics, pass/fail boolean,
        and all 6 required V3 diagnostic census metrics.
    """
    assert_scenarios_safe([scen])
    ensure_simulator_paths()
    from smart_buildings.smart_control.utils import conversion_utils

    v3_hash = compute_v3_hash()
    assert v3_hash == EXPECTED_V3_HASH, (
        f"Frozen V3 hash drift: {v3_hash} != {EXPECTED_V3_HASH}"
    )

    t0 = time.perf_counter()
    scen_path = (repo_root / str(scen["scenario_dir"])).resolve()
    env, meta, spec = load_scenario_env(scen_path)

    policy_cls = get_v3_policy_registry()[V3_ANCHOR_CONFIG["policy"]]
    policy = policy_cls(meta, spec, **V3_ANCHOR_CONFIG["policy_kwargs"])

    last_bundle: list[Any] = [None, None]
    orig_get_ri = env.get_reward_info_and_response

    def _hooked_get_ri() -> tuple[Any, Any]:
        ri_val, rr_val = orig_get_ri()
        last_bundle[0] = ri_val
        last_bundle[1] = rr_val
        return ri_val, rr_val

    env.get_reward_info_and_response = _hooked_get_ri

    obs, _ = env.reset()
    cfg = extract_plant_static_config(env)
    sim = env.building.simulator
    hws = sim.hvac.hot_water_system
    n_k = len(cfg.ahu_ids)
    n_z = len(cfg.zone_ids)
    dt_sec = cfg.dt_sec
    cap_tank_jk = WATER_DENSITY * WATER_CP * cfg.boiler_water_cap_m3

    pred_elec = np.zeros(max_steps, dtype=np.float64)
    act_elec = np.zeros(max_steps, dtype=np.float64)
    pred_gas = np.zeros(max_steps, dtype=np.float64)
    act_gas = np.zeros(max_steps, dtype=np.float64)
    pred_rew = np.zeros(max_steps, dtype=np.float64)
    act_rew = np.zeros(max_steps, dtype=np.float64)

    max_err_fan = 0.0
    max_err_ac = 0.0
    max_err_pump = 0.0
    max_err_gas = 0.0
    max_err_hp = 0.0
    max_err_tw = 0.0
    max_id_err = 0.0

    # Baseline regret accounting.
    sum_p_term = 0.0
    sum_c_term = 0.0
    sum_e_term = 0.0
    occ_steps = 0
    occ_gt5k_steps = 0
    worst_occ_excursion_k = 0.0

    # Census 1: VAV discharge temp histogram & C_kink during occupied heating.
    t_dis_bins = {"lt_300": 0, "300_305": 0, "305_307p5": 0, "ge_307p5": 0}
    t_dis_q_num = 0.0
    t_dis_q_den = 0.0
    c_kink_sat_vav_steps = 0
    occ_heat_vav_steps = 0

    # Census 2: r < r_max excess OA heating waste & v_rh > 0 while AHU OFF.
    oa_total_heat_mj = 0.0
    oa_excess_heat_mj = 0.0
    vrh_leak_ahu_off_vav_steps = 0
    vrh_leak_ahu_off_reheat_mj = 0.0
    occ_ahu_on_steps = 0
    occ_ahu_total_steps = 0

    # Census 3: C_empty_on exact decomposition (regret = c_term + e_term).
    c_empty_on_day0_regret = 0.0
    c_empty_on_day0_steps = 0
    c_empty_on_holiday_regret = 0.0
    c_empty_on_holiday_steps = 0
    c_empty_on_1855_regret = 0.0
    c_empty_on_1855_steps = 0
    c_empty_on_post19_regret = 0.0
    c_empty_on_post19_steps = 0
    c_empty_on_weekday_tail_regret = 0.0
    c_empty_on_weekday_tail_steps = 0
    u_precond_regret = 0.0
    u_precond_steps = 0
    occ_energy_regret = 0.0
    other_unocc_regret = 0.0

    # Census 4: Boiler standing loss, aborted U_off precharge, stranded 19:00 tank.
    boiler_standing_loss_mj = 0.0
    boiler_u_off_precharge_mj = 0.0
    stranded_1900_mj_list: list[float] = []
    stranded_1900_t_list: list[float] = []

    # Census 5: ASHP delivered vs billed kW (>180 kW guard telemetry).
    ashp_gt180_steps = 0
    ashp_max_req_kw = 0.0
    ashp_unbilled_kwh = 0.0
    ashp_billed_kwh = 0.0

    # Census 6: Omniscient empty-zone & empty-AHU occupied-window fractions.
    occ_win_stats: dict[str, dict[str, int]] = {
        "06_09": {"z_empty": 0, "z_tot": 0, "ahu_empty_on": 0, "ahu_tot": 0},
        "09_13": {"z_empty": 0, "z_tot": 0, "ahu_empty_on": 0, "ahu_tot": 0},
        "13_19": {"z_empty": 0, "z_tot": 0, "ahu_empty_on": 0, "ahu_tot": 0},
        "other": {"z_empty": 0, "z_tot": 0, "ahu_empty_on": 0, "ahu_tot": 0},
    }

    start_date = sim.current_timestamp.date()
    day0_seen_occ = False
    n_steps = 0

    for step_idx in range(max_steps):
        step_ts = sim.current_timestamp
        t_zones_start = _extract_zone_temps_vec(sim, cfg.zone_ids)
        t_out_step = float(sim._weather_controller.get_current_temp(step_ts))
        t_water_start = float(hws.supply_water_temperature_sensor)
        t_return_prev = float(hws.return_water_temperature_sensor)

        raw_act = policy.get_action(obs)
        act = validate_policy_action(raw_act, spec)
        cmds = extract_step_commands(env, act, cfg)

        obs, r, term, trunc, _ = env.step(act)
        ri, rr = last_bundle[0], last_bundle[1]
        r_val = float(r)
        if not np.isfinite(r_val):
            raise RuntimeError(f"Non-finite reward {r_val} at step {step_idx}")

        reward_ts = conversion_utils.proto_to_pandas_timestamp(ri.start_timestamp)
        t_zones_end = _extract_zone_temps_vec(sim, cfg.zone_ids)
        t_out_reward = float(sim._weather_controller.get_current_temp(reward_ts))
        is_work_day_flag = bool(conversion_utils.is_work_day(reward_ts))

        occ_zones = np.array(
            [float(ri.zone_reward_infos[z].average_occupancy) for z in cfg.zone_ids],
            dtype=np.float64,
        )
        c_lo = np.array(
            [
                float(ri.zone_reward_infos[z].heating_setpoint_temperature)
                for z in cfg.zone_ids
            ],
            dtype=np.float64,
        )
        c_hi = np.array(
            [
                float(ri.zone_reward_infos[z].cooling_setpoint_temperature)
                for z in cfg.zone_ids
            ],
            dtype=np.float64,
        )

        rec = tier1_reconstruct_step(
            cfg=cfg,
            t_zones_start=t_zones_start,
            t_zones_end=t_zones_end,
            t_out_step=t_out_step,
            t_out_reward=t_out_reward,
            t_water_start=t_water_start,
            t_return_prev=t_return_prev,
            ahu_on=cmds["ahu_on"],
            ahu_sat_sp=cmds["ahu_sat_sp"],
            ahu_p_sp=cmds["ahu_p_sp"],
            ahu_recirc=cmds["ahu_recirc"],
            hws_on=cmds["hws_on"],
            hws_t_sp=cmds["hws_t_sp"],
            hws_dp_bar=cmds["hws_dp_bar"],
            vav_damper=cmds["vav_damper"],
            vav_reheat=cmds["vav_reheat"],
            occ_zones_reward=occ_zones,
            c_lo_reward=c_lo,
            c_hi_reward=c_hi,
            reward_start_ts=reward_ts,
            is_work_day_flag=is_work_day_flag,
        )

        # Actual simulator metered values from RewardInfo.
        act_fan_w = sum(
            float(a.blower_electrical_energy_rate)
            for a in ri.air_handler_reward_infos.values()
        )
        act_ac_w = sum(
            abs(float(a.air_conditioning_electrical_energy_rate))
            for a in ri.air_handler_reward_infos.values()
        )
        act_pump_w = sum(
            float(b.pump_electrical_energy_rate)
            for b in ri.boiler_reward_infos.values()
        ) + sum(
            float(h.pump_electrical_energy_rate)
            for h in ri.heat_pump_reward_infos.values()
        )
        act_gas_w = sum(
            float(b.natural_gas_heating_energy_rate)
            for b in ri.boiler_reward_infos.values()
        )
        act_hp_w = sum(
            abs(float(h.electricity_heating_energy_rate))
            for h in ri.heat_pump_reward_infos.values()
        )
        act_elec_w = act_fan_w + act_ac_w + act_pump_w + act_hp_w
        act_tw_next = float(hws.supply_water_temperature_sensor)

        pred_elec[n_steps] = rec["elec_w"]
        act_elec[n_steps] = act_elec_w
        pred_gas[n_steps] = rec["gas_w"]
        act_gas[n_steps] = act_gas_w
        pred_rew[n_steps] = rec["agent_reward"]
        act_rew[n_steps] = r_val

        max_err_fan = max(max_err_fan, abs(rec["fan_w"] - act_fan_w))
        max_err_ac = max(max_err_ac, abs(rec["ac_elec_w"] - act_ac_w))
        max_err_pump = max(max_err_pump, abs(rec["pump_w"] - act_pump_w))
        max_err_gas = max(max_err_gas, abs(rec["gas_w"] - act_gas_w))
        max_err_hp = max(max_err_hp, abs(abs(rec["hp_elec_w"]) - act_hp_w))
        max_err_tw = max(max_err_tw, abs(rec["t_water_next"] - act_tw_next))

        p_term = 0.6 * float(rr.normalized_productivity_regret)
        c_term = 0.2 * float(rr.normalized_energy_cost)
        e_term = 0.2 * float(rr.normalized_carbon_emission)
        max_id_err = max(max_id_err, abs((p_term - c_term - e_term) - r_val))
        sum_p_term += p_term
        sum_c_term += c_term
        sum_e_term += e_term

        energy_regret = c_term + e_term
        tot_occ = float(np.sum(occ_zones))
        is_cm_step = bool(sim.hvac.is_comfort_mode(step_ts))
        is_cm_rew = bool(sim.hvac.is_comfort_mode(reward_ts))
        any_ahu_on = bool(np.any(cmds["ahu_on"] > 0))
        ahu_on_v = cmds["ahu_on"][cfg.vav_ahu_indices] > 0

        # Census 1 & 2: VAV heating discharge temps, C_kink, OA waste, OFF leaks.
        reheat_w_v = rec["vav_reheat_w"]
        t_dis_v = rec["vav_t_dis_k"]
        q_air_v = rec["vav_q_air"]
        c_kink_v = rec["vav_c_kink_sat"]

        off_leak_mask = (~ahu_on_v) & (cmds["vav_reheat"] > 1.0e-6)
        vrh_leak_ahu_off_vav_steps += int(np.sum(off_leak_mask))
        vrh_leak_ahu_off_reheat_mj += (
            float(np.sum(reheat_w_v[off_leak_mask])) * dt_sec / 1.0e6
        )

        if tot_occ > 0.0:
            occ_steps += 1
            if step_ts.date() == start_date:
                day0_seen_occ = True
            occ_energy_regret += energy_regret
            occ_ahu_on_steps += int(np.sum(cmds["ahu_on"] > 0))
            occ_ahu_total_steps += n_k

            dev = np.maximum(0.0, np.maximum(c_lo - t_zones_end, t_zones_end - c_hi))
            occ_dev = dev[occ_zones > 0.0]
            step_max_dev = float(np.max(occ_dev)) if occ_dev.size > 0 else 0.0
            if step_max_dev > 5.0:
                occ_gt5k_steps += 1
            if step_max_dev > worst_occ_excursion_k:
                worst_occ_excursion_k = step_max_dev

            heat_mask = ahu_on_v & (reheat_w_v > 50.0)
            if np.any(heat_mask):
                occ_heat_vav_steps += int(np.sum(heat_mask))
                c_kink_sat_vav_steps += int(np.sum(heat_mask & c_kink_v))
                td_h = t_dis_v[heat_mask]
                qa_h = q_air_v[heat_mask]
                t_dis_q_num += float(np.sum(td_h * qa_h))
                t_dis_q_den += float(np.sum(qa_h))
                t_dis_bins["lt_300"] += int(np.sum(td_h < 300.0))
                t_dis_bins["300_305"] += int(np.sum((td_h >= 300.0) & (td_h < 305.0)))
                t_dis_bins["305_307p5"] += int(
                    np.sum((td_h >= 305.0) & (td_h < 307.5))
                )
                t_dis_bins["ge_307p5"] += int(np.sum(td_h >= 307.5))

            oa_total_heat_mj += float(np.sum(rec["ahu_oa_heat_w"])) * dt_sec / 1.0e6
            oa_excess_heat_mj += (
                float(np.sum(rec["ahu_oa_excess_w"])) * dt_sec / 1.0e6
            )

            # Census 6: Omniscient empty-zone & empty-AHU breakdown while occupied.
            hr_s = int(step_ts.hour)
            if 6 <= hr_s < 9:
                wkey = "06_09"
            elif 9 <= hr_s < 13:
                wkey = "09_13"
            elif 13 <= hr_s < 19:
                wkey = "13_19"
            else:
                wkey = "other"
            wdict = occ_win_stats[wkey]
            wdict["z_empty"] += int(np.sum(occ_zones <= 0.0))
            wdict["z_tot"] += n_z
            for k_idx in range(n_k):
                wdict["ahu_tot"] += 1
                z_mask_k = cfg.ahu_zone_mask[k_idx]
                if cmds["ahu_on"][k_idx] > 0 and float(np.sum(occ_zones[z_mask_k])) <= 0.0:
                    wdict["ahu_empty_on"] += 1
        else:
            # Unoccupied regret decomposition (Census 3).
            is_day0_before_occ = (step_ts.date() == start_date) and (not day0_seen_occ)
            is_1855_step = (
                int(step_ts.hour) == 18 and int(step_ts.minute) == 55 and not is_cm_rew
            )
            is_post19_step = (
                (int(step_ts.hour) == 19 and int(step_ts.minute) < 30) and any_ahu_on
            )
            is_holiday_cm = is_cm_rew and (not is_work_day_flag)

            if is_cm_step and any_ahu_on:
                if is_day0_before_occ:
                    c_empty_on_day0_regret += energy_regret
                    c_empty_on_day0_steps += 1
                elif is_holiday_cm:
                    c_empty_on_holiday_regret += energy_regret
                    c_empty_on_holiday_steps += 1
                elif is_1855_step:
                    c_empty_on_1855_regret += energy_regret
                    c_empty_on_1855_steps += 1
                else:
                    c_empty_on_weekday_tail_regret += energy_regret
                    c_empty_on_weekday_tail_steps += 1
            elif is_post19_step:
                c_empty_on_post19_regret += energy_regret
                c_empty_on_post19_steps += 1
            elif (not is_cm_step) and (any_ahu_on or rec["gas_w"] > 100.0):
                u_precond_regret += energy_regret
                u_precond_steps += 1
            else:
                other_unocc_regret += energy_regret

        # Census 4: Boiler tank loss, aborted U_off precharge, stranded 19:00 enthalpy.
        if not cfg.is_ashp:
            boiler_standing_loss_mj += rec["boiler_loss_w"] * dt_sec / 1.0e6
            if (not is_cm_step) and (tot_occ <= 0.0) and (rec["q_hws_m3s"] <= 0.0):
                boiler_u_off_precharge_mj += rec["gas_w"] * dt_sec / 1.0e6
            if (
                int(reward_ts.hour) == 19
                and int(reward_ts.minute) == 0
                and is_work_day_flag
            ):
                tw_1900 = rec["t_water_next"]
                stranded_1900_t_list.append(tw_1900)
                stranded_1900_mj_list.append(
                    max(0.0, tw_1900 - 310.0) * cap_tank_jk / 1.0e6
                )
        else:
            req_kw = rec["ashp_req_th_w"] / 1000.0
            if req_kw > ashp_max_req_kw:
                ashp_max_req_kw = req_kw
            if rec["ashp_req_th_w"] > cfg.ashp_max_cap_w + 1.0e-6:
                ashp_gt180_steps += 1
            ashp_unbilled_kwh += rec["ashp_unbilled_th_w"] * dt_sec / 3.6e6
            ashp_billed_kwh += (
                min(rec["ashp_req_th_w"], cfg.ashp_max_cap_w) * dt_sec / 3.6e6
            )

        n_steps += 1
        if term or trunc:
            break

    pred_elec = pred_elec[:n_steps]
    act_elec = act_elec[:n_steps]
    pred_gas = pred_gas[:n_steps]
    act_gas = act_gas[:n_steps]
    pred_rew = pred_rew[:n_steps]
    act_rew = act_rew[:n_steps]

    elec_stats = compute_nmbe_cvrmse(pred_elec, act_elec)
    gas_stats = compute_nmbe_cvrmse(pred_gas, act_gas)
    max_rew_err = float(np.max(np.abs(pred_rew - act_rew))) if n_steps > 0 else 0.0
    mean_reward = float(np.mean(act_rew))
    ep_score_id_err = abs(float(np.sum(act_rew)) / float(n_steps) - mean_reward)

    gates = {
        "episode_score_id_pass": (
            ep_score_id_err <= GATE_MAX_ID_ERR and max_id_err <= GATE_MAX_ID_ERR
        ),
        "nmbe_elec_pass": abs(elec_stats["nmbe_pct"]) < GATE_MAX_NMBE_PCT,
        "nmbe_gas_pass": abs(gas_stats["nmbe_pct"]) < GATE_MAX_NMBE_PCT,
        "cvrmse_elec_pass": elec_stats["cv_rmse_pct"] < GATE_MAX_CVRMSE_PCT,
        "cvrmse_gas_pass": gas_stats["cv_rmse_pct"] < GATE_MAX_CVRMSE_PCT,
        "max_reward_err_pass": max_rew_err < GATE_MAX_REWARD_ERR,
    }
    tier1_pass = all(gates.values())

    tot_mae = -mean_reward
    tot_regret_sum = max(1.0e-12, -float(np.sum(act_rew)))

    occ_win_summary: dict[str, dict[str, float]] = {}
    for wkey, wd in occ_win_stats.items():
        occ_win_summary[wkey] = {
            "empty_zone_frac": wd["z_empty"] / wd["z_tot"] if wd["z_tot"] else 0.0,
            "empty_ahu_on_frac": (
                wd["ahu_empty_on"] / wd["ahu_tot"] if wd["ahu_tot"] else 0.0
            ),
            "z_tot": float(wd["z_tot"]),
            "ahu_tot": float(wd["ahu_tot"]),
        }

    return {
        "scenario_id": str(scen["scenario_id"]),
        "tier": str(scen["tier"]),
        "station": str(scen["station"]),
        "is_ashp": cfg.is_ashp,
        "n_ahus": n_k,
        "n_vavs": len(cfg.vav_ids),
        "n_zones": n_z,
        "num_steps": n_steps,
        "v3_code_hash": v3_hash,
        "git_sha": get_git_revision(),
        "wall_s": time.perf_counter() - t0,
        "mae_vs_zero": tot_mae,
        "mean_p_term": sum_p_term / n_steps,
        "mean_c_term": sum_c_term / n_steps,
        "mean_e_term": sum_e_term / n_steps,
        "pct_occ_steps_gt5k": (occ_gt5k_steps / occ_steps * 100.0) if occ_steps else 0.0,
        "worst_occ_excursion_k": worst_occ_excursion_k,
        "parity": {
            "tier1_pass": tier1_pass,
            "gates": gates,
            "episode_score_id_err": ep_score_id_err,
            "max_step_reward_id_err": max_id_err,
            "max_abs_reward_err": max_rew_err,
            "elec": elec_stats,
            "gas": gas_stats,
            "max_abs_fan_w_err": max_err_fan,
            "max_abs_ac_w_err": max_err_ac,
            "max_abs_pump_w_err": max_err_pump,
            "max_abs_gas_w_err": max_err_gas,
            "max_abs_hp_w_err": max_err_hp,
            "max_abs_t_water_k_err": max_err_tw,
        },
        "census": {
            "vav_heating": {
                "occ_heat_vav_steps": occ_heat_vav_steps,
                "mean_t_dis_k_flow_weighted": (
                    t_dis_q_num / t_dis_q_den if t_dis_q_den > 0.0 else None
                ),
                "t_dis_bins": t_dis_bins,
                "frac_t_dis_lt_305k": (
                    (t_dis_bins["lt_300"] + t_dis_bins["300_305"]) / occ_heat_vav_steps
                    if occ_heat_vav_steps > 0
                    else 0.0
                ),
                "c_kink_sat_vav_steps": c_kink_sat_vav_steps,
                "c_kink_sat_frac": (
                    c_kink_sat_vav_steps / occ_heat_vav_steps
                    if occ_heat_vav_steps > 0
                    else 0.0
                ),
            },
            "oa_and_off_leaks": {
                "occ_ahu_on_frac": (
                    occ_ahu_on_steps / occ_ahu_total_steps
                    if occ_ahu_total_steps > 0
                    else 0.0
                ),
                "occ_ahu_off_frac": (
                    1.0 - occ_ahu_on_steps / occ_ahu_total_steps
                    if occ_ahu_total_steps > 0
                    else 0.0
                ),
                "oa_total_heat_mj": oa_total_heat_mj,
                "oa_excess_lt_rmax_heat_mj": oa_excess_heat_mj,
                "vrh_leak_ahu_off_vav_steps": vrh_leak_ahu_off_vav_steps,
                "vrh_leak_ahu_off_reheat_mj": vrh_leak_ahu_off_reheat_mj,
            },
            "regret_shares": {
                "comfort_share": -sum_p_term / tot_regret_sum,
                "occ_energy_share": occ_energy_regret / tot_regret_sum,
                "u_precond_share": u_precond_regret / tot_regret_sum,
                "u_precond_steps": u_precond_steps,
                "c_empty_on_day0_share": c_empty_on_day0_regret / tot_regret_sum,
                "c_empty_on_day0_steps": c_empty_on_day0_steps,
                "c_empty_on_holiday_share": c_empty_on_holiday_regret / tot_regret_sum,
                "c_empty_on_holiday_steps": c_empty_on_holiday_steps,
                "c_empty_on_1855_share": c_empty_on_1855_regret / tot_regret_sum,
                "c_empty_on_1855_steps": c_empty_on_1855_steps,
                "c_empty_on_post19_share": c_empty_on_post19_regret / tot_regret_sum,
                "c_empty_on_post19_steps": c_empty_on_post19_steps,
                "c_empty_on_weekday_tail_share": (
                    c_empty_on_weekday_tail_regret / tot_regret_sum
                ),
                "c_empty_on_weekday_tail_steps": c_empty_on_weekday_tail_steps,
                "other_unocc_share": other_unocc_regret / tot_regret_sum,
            },
            "boiler_tank": {
                "standing_loss_mj": boiler_standing_loss_mj,
                "aborted_u_off_precharge_mj": boiler_u_off_precharge_mj,
                "workdays_1900_sampled": len(stranded_1900_mj_list),
                "mean_t_tank_1900_k": (
                    float(np.mean(stranded_1900_t_list))
                    if stranded_1900_t_list
                    else None
                ),
                "total_stranded_1900_above_310k_mj": float(
                    np.sum(stranded_1900_mj_list)
                ),
                "mean_stranded_1900_above_310k_mj": (
                    float(np.mean(stranded_1900_mj_list))
                    if stranded_1900_mj_list
                    else 0.0
                ),
            },
            "ashp_guard": {
                "steps_gt_180kw": ashp_gt180_steps,
                "max_req_th_kw": ashp_max_req_kw,
                "unbilled_th_kwh": ashp_unbilled_kwh,
                "billed_th_kwh": ashp_billed_kwh,
            },
            "omniscient_empty_while_occ": occ_win_summary,
        },
    }


def _worker_run(args_tuple: tuple[dict[str, Any], int, pathlib.Path]) -> dict[str, Any]:
    """Subprocess wrapper for multi-worker Tier-1 execution.

    Args:
        args_tuple: Tuple of `(scen, max_steps, out_dir)`.

    Returns:
        Completed scenario Tier-1 dictionary.
    """
    scen, max_steps, out_dir = args_tuple
    configure_runtime_caches()
    res = run_tier1_scenario(scen, max_steps=max_steps)
    out_file = out_dir / f"{scen['scenario_id'].replace('/', '__')}.json"
    atomic_write_json(out_file, res)
    return res


def main() -> None:
    """CLI entry point for Stage 4A.0 Tier-1 parity & V3 census."""
    parser = argparse.ArgumentParser(
        description="Run Stage 4A.0 Tier-1 exact parity gate & V3 census."
    )
    parser.add_argument(
        "--suite",
        default="tier1_8",
        choices=("tune_fast_6", "tier1_8", "dev_29"),
        help="Allowed Stage 4A scenario suite (conf/audit forbidden).",
    )
    parser.add_argument(
        "--task-index",
        type=int,
        default=None,
        help="Optional 0-based SLURM array task index (runs single scenario).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=8640,
        help="Simulation horizon steps (8640 = full 30-day episode).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel workers when running full suite without --task-index.",
    )
    parser.add_argument(
        "--out-dir",
        default="reports/v4_stage4a/tier1_tasks",
        help="Directory for per-scenario JSON results.",
    )
    args = parser.parse_args()

    configure_runtime_caches()
    scenarios = load_stage4a_scenarios(args.suite)
    out_dir = (REPO_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task_index is not None:
        if args.task_index < 0 or args.task_index >= len(scenarios):
            raise IndexError(
                f"task-index {args.task_index} out of range [0, {len(scenarios)})"
            )
        scen = scenarios[args.task_index]
        res = run_tier1_scenario(scen, max_steps=args.steps)
        out_file = out_dir / f"{scen['scenario_id'].replace('/', '__')}.json"
        atomic_write_json(out_file, res)
        p = res["parity"]
        print(
            f"[4A.0 task {args.task_index}] {res['scenario_id']} "
            f"PASS={p['tier1_pass']} MAE={res['mae_vs_zero']:.6f} "
            f"NMBE_e={p['elec']['nmbe_pct']:+.6f}% "
            f"NMBE_g={p['gas']['nmbe_pct']:+.6f}% "
            f"max_dR={p['max_abs_reward_err']:.2e} "
            f"wall={res['wall_s']:.1f}s",
            flush=True,
        )
        if not p["tier1_pass"]:
            sys.exit(1)
        return

    jobs = [(s, args.steps, out_dir) for s in scenarios]
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            results = list(pool.map(_worker_run, jobs))
    else:
        results = [_worker_run(j) for j in jobs]

    n_pass = sum(1 for r in results if r["parity"]["tier1_pass"])
    for r in results:
        p = r["parity"]
        print(
            f"[4A.0] {r['scenario_id']:32s} PASS={str(p['tier1_pass']):5s} "
            f"MAE={r['mae_vs_zero']:.6f} "
            f"NMBE_e={p['elec']['nmbe_pct']:+.6f}% "
            f"NMBE_g={p['gas']['nmbe_pct']:+.6f}% "
            f"max_dR={p['max_abs_reward_err']:.2e} ({r['wall_s']:.1f}s)",
            flush=True,
        )
    print(f"Tier-1 Parity Summary: {n_pass}/{len(results)} PASS", flush=True)
    if n_pass != len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
