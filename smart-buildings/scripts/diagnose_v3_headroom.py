"""Stage 3A V2 diagnostic: cooling/OA breakdown, lone-zone trigger, & J14 residual audit.

Runs locked `v6_switched_mpc` on `tune_fast` scenarios (read-only on `src/sb_ctrl/`
and `reports/experiment_log.csv`), decomposing heating/cooling OA waste, lone-zone
AHU triggers, and CalibratedObserverV2 1-step residuals against inter-zone `E_wall`
adjacency extracted from `floor_plan`/`zone_map`. Also saves compact `.npz` traces
for `scripts/oracle_v3_surrogate.py`.
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_env_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import pathlib
import re
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

AIR_RHO_CP = 1.2 * 1006.0
COOLING_COP = 3.5
MIN_DAMPER = 0.10
MIN_P_PA = 200.0
DESIGN_P_PA = 2000.0
MAX_RECIRC = 0.70
BUCKETS = (
    "U_off",
    "U_precond",
    "U_freeze",
    "C_empty_off",
    "C_empty_on",
    "O_off",
    "O_on_heat",
    "O_on_cool",
    "O_on_vent",
)


def _extract_wall_adjacency(
    floor_plan: np.ndarray | None,
    zone_map: np.ndarray | None,
    room_ids: list[str],
    pad_fn: Any,
) -> np.ndarray:
    """Build symmetric `(V, V)` shared interior-wall contact count matrix.

    Args:
        floor_plan: Raw 2D floor plan array (`0` air, `1` wall, `2` exterior).
        zone_map: Raw 2D zone map array (`0` interior air, `1` wall, `2` exterior).
        room_ids: Ordered policy room IDs (e.g. `['room_1', ...]`).
        pad_fn: Simulator-compatible edge-padding helper from `sb_ctrl.topology`.

    Returns:
        Symmetric float32 matrix of shared interior-wall boundary pixels `(V, V)`.
    """
    n_v = len(room_ids)
    w_wall = np.zeros((n_v, n_v), dtype=np.float32)
    if floor_plan is None or zone_map is None or n_v == 0:
        return w_wall

    fp = np.asarray(floor_plan)
    zm = np.asarray(zone_map)
    if fp.ndim != 2 or zm.ndim != 2 or fp.shape != zm.shape:
        return w_wall

    padded_zm = pad_fn(zm)
    interior_mask = (padded_zm == 0).astype(np.uint8)
    try:
        import cv2  # type: ignore

        _, labels = cv2.connectedComponents(interior_mask, connectivity=4)
    except ImportError:
        from scipy import ndimage  # type: ignore

        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        labels, _ = ndimage.label(interior_mask, structure=struct)

    labels = labels.astype(np.int32, copy=False)
    labels[padded_zm == 2] = 0

    lbl_to_idx: dict[int, int] = {}
    for z_idx, rname in enumerate(room_ids):
        m = re.fullmatch(r"room_(\d+)", rname)
        if not m:
            return w_wall
        lbl_to_idx[int(m.group(1))] = z_idx

    max_lbl = int(labels.max())
    remap = np.full(max_lbl + 1, -1, dtype=np.int32)
    for lbl, z_idx in lbl_to_idx.items():
        if 0 < lbl <= max_lbl:
            remap[lbl] = z_idx

    mapped = remap[labels]
    wall_mask = padded_zm == 1

    # Direct touching (step=1) and 1-CV interior-wall bridging (step=2)
    for axis in (0, 1):
        if axis == 0:
            a1, b1 = mapped[:-1, :], mapped[1:, :]
            a2, mid2, b2 = mapped[:-2, :], wall_mask[1:-1, :], mapped[2:, :]
        else:
            a1, b1 = mapped[:, :-1], mapped[:, 1:]
            a2, mid2, b2 = mapped[:, :-2], wall_mask[:, 1:-1], mapped[:, 2:]

        m1 = (a1 >= 0) & (b1 >= 0) & (a1 != b1)
        if np.any(m1):
            np.add.at(w_wall, (a1[m1], b1[m1]), 1.0)
            np.add.at(w_wall, (b1[m1], a1[m1]), 1.0)

        m2 = (a2 >= 0) & (b2 >= 0) & (a2 != b2) & mid2
        if np.any(m2):
            np.add.at(w_wall, (a2[m2], b2[m2]), 1.0)
            np.add.at(w_wall, (b2[m2], a2[m2]), 1.0)

    return w_wall


def _compute_observer_pred_fast(obs_v2: Any) -> np.ndarray | None:
    """Compute CalibratedObserverV2's exact pre-assimilation 1-step air forecast."""
    if obs_v2.step < 2 or obs_v2._prev2 is None:
        return None
    from sb_ctrl.observer import compute_hvac_terms_vec

    prev2 = obs_v2._prev2
    g_2, t_sa_2, q_rht_2, _ = compute_hvac_terms_vec(
        ahu_on=prev2.ahu_on,
        t_sa_by_ahu=prev2.t_sa,
        p_ahu=prev2.p_ahu,
        hws_on=prev2.hws_on,
        t_hw=prev2.t_hw,
        dp_bar=prev2.dp_bar,
        damper=prev2.damper,
        reheat=prev2.reheat,
        q_max=prev2.q_max,
        ahu_max_flow=obs_v2.ahu_max_flow_est,
        z_ahu_idx=obs_v2.z_ahu_idx,
        n_ahus=obs_v2.n_ahus,
    )
    denom = np.maximum(obs_v2.alpha + obs_v2.g_mass + g_2, 1e-6)
    return (
        obs_v2.alpha * obs_v2.t_air_prev
        + obs_v2.g_mass * obs_v2.t_mass_prev
        + g_2 * t_sa_2
        + q_rht_2
        + obs_v2.q_load
    ) / denom


def _diagnose_one(
    repo_root_str: str,
    scen_id: str,
    scen_dir_rel: str,
    out_dir_str: str,
    steps: int,
) -> dict[str, Any]:
    """Run one scenario with locked `v6_switched_mpc` and collect all diagnostics.

    Args:
        repo_root_str: Absolute path to repository root.
        scen_id: Canonical scenario identifier.
        scen_dir_rel: Relative path to scenario directory from repo root.
        out_dir_str: Output directory for trace `.npz` files.
        steps: Number of 5-minute steps to roll out (`8640` = 30 days).

    Returns:
        Dictionary of aggregated diagnostic metrics for this scenario.
    """
    repo_root = pathlib.Path(repo_root_str)
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from sb_ctrl.io import (
        configure_runtime_caches,
        ensure_simulator_paths,
        load_scenario_env,
        validate_policy_action,
    )
    from sb_ctrl.policies.supervisory import exact_combined_marginal_weights
    from sb_ctrl.policies.switched_mpc import SwitchedMPCV6Policy
    from sb_ctrl.topology import _pad_floor_plan_like_simulator

    configure_runtime_caches()
    ensure_simulator_paths()

    t0 = time.perf_counter()
    env, meta, spec = load_scenario_env(repo_root / scen_dir_rel)
    pol = SwitchedMPCV6Policy(meta, spec)
    sim = env.building.simulator
    hv = sim._hvac
    ahs = hv.air_handler.ahus

    n_v = pol.n_zones
    n_k = pol.n_ahus
    room_ids = [z.room_id for z in pol.p.zones]
    vav_ids = [z.vav_id for z in pol.p.zones]
    w_wall = _extract_wall_adjacency(
        meta.get("floor_plan"),
        meta.get("zone_map"),
        room_ids,
        _pad_floor_plan_like_simulator,
    )
    ext_exp = np.array([z.ext_exposure for z in pol.p.zones], dtype=np.float32)
    area_cvs = np.array([z.area_cvs for z in pol.p.zones], dtype=np.float32)
    is_perim = ext_exp > 0.0

    # Map each policy zone to its simulator zone IDs (typically 1-to-1)
    vav_to_sim_zones: list[list[str]] = []
    for vid, rid in zip(vav_ids, room_ids):
        zlist = (
            hv._vav_id_to_zones.get(vid, []) if hasattr(hv, "_vav_id_to_zones") else []
        )
        vav_to_sim_zones.append(list(zlist) if zlist else [rid])

    bundle: list[Any] = [None, None]
    orig_reward_fn = env.get_reward_info_and_response

    def _hooked_reward() -> tuple[Any, Any]:
        ri, rr = orig_reward_fn()
        bundle[0], bundle[1] = ri, rr
        return ri, rr

    env.get_reward_info_and_response = _hooked_reward
    obs, _ = env.reset()

    buckets: dict[str, dict[str, float]] = {
        b: {
            "n": 0,
            "p": 0.0,
            "c": 0.0,
            "e": 0.0,
            "gas_w": 0.0,
            "ac_w": 0.0,
            "fan_w": 0.0,
            "pump_w": 0.0,
        }
        for b in BUCKETS
    }

    flow_heat = {
        "n_steps": 0,
        "gas_w_sum": 0.0,
        "oa_heat_w_sum": 0.0,
        "oa_heat_min200_w_sum": 0.0,
        "frac_min_damper_sum": 0.0,
        "mean_p_pa_sum": 0.0,
        "mean_dis_c_sum": 0.0,
        "n_vav_heat": 0,
    }
    flow_cool = {
        "n_steps": 0,
        "ac_w_sum": 0.0,
        "fan_w_sum": 0.0,
        "oa_cool_th_w_sum": 0.0,
        "oa_cool_min200_th_w_sum": 0.0,
        "oa_cool_elec_eq_w_sum": 0.0,
        "frac_min_damper_sum": 0.0,
        "mean_p_pa_sum": 0.0,
        "mean_sat_c_sum": 0.0,
        "econ_frac_sum": 0.0,
    }
    lone_zone = {
        "occ_ahu_on_steps": 0,
        "trig_0_oob": 0,
        "trig_1_oob": 0,
        "trig_le2_oob": 0,
        "ce_sum_occ_ahu_on": 0.0,
        "ce_sum_0_oob": 0.0,
        "ce_sum_1_oob": 0.0,
        "ce_sum_le2_oob": 0.0,
        "ce_sum_0_oob_all_ahus": 0.0,
        "ce_sum_1_oob_all_ahus": 0.0,
    }

    # Accumulators for J14 2R2C-vs-sbsim residual audit
    res_sq_all = 0.0
    res_sum_all = 0.0
    res_n_all = 0
    res_sq_perim = 0.0
    res_sum_perim = 0.0
    res_n_perim = 0
    res_sq_core = 0.0
    res_sum_core = 0.0
    res_n_core = 0
    regime_stats: dict[str, list[float]] = {
        "morning_06_09": [0.0, 0.0, 0.0],
        "occ_day": [0.0, 0.0, 0.0],
        "unocc_precond": [0.0, 0.0, 0.0],
        "unocc_off": [0.0, 0.0, 0.0],
    }
    # Wall gradient correlation accumulators (sum x, sum y, sum x^2, sum y^2, sum xy, n)
    wall_corr = [0.0, 0.0, 0.0, 0.0, 0.0, 0]
    row_sums_w = np.maximum(1.0, np.sum(w_wall, axis=1))
    w_norm = w_wall / row_sums_w[:, None]

    # Compact trace buffers for oracle_v3_surrogate.py
    t_air_tr = np.zeros((steps, n_v), dtype=np.float32)
    t_out_tr = np.zeros(steps, dtype=np.float32)
    occ_zone_tr = np.zeros((steps, n_v), dtype=np.float32)
    cm_now_tr = np.zeros(steps, dtype=np.uint8)
    hour_tr = np.zeros(steps, dtype=np.float32)
    dow_tr = np.zeros(steps, dtype=np.int16)
    ahu_on_tr = np.zeros((steps, n_k), dtype=np.uint8)
    hws_on_tr = np.zeros(steps, dtype=np.uint8)
    t_hw_tr = np.zeros(steps, dtype=np.float32)
    dp_tr = np.zeros(steps, dtype=np.float32)
    p_ahu_tr = np.zeros((steps, n_k), dtype=np.float32)
    t_sa_tr = np.zeros((steps, n_k), dtype=np.float32)
    t_sat_sp_tr = np.zeros((steps, n_k), dtype=np.float32)
    rec_tr = np.zeros((steps, n_k), dtype=np.float32)
    damper_tr = np.zeros((steps, n_v), dtype=np.float32)
    reheat_tr = np.zeros((steps, n_v), dtype=np.float32)
    q_hvac_tr = np.zeros((steps, n_v), dtype=np.float32)
    p_term_tr = np.zeros(steps, dtype=np.float32)
    c_term_tr = np.zeros(steps, dtype=np.float32)
    e_term_tr = np.zeros(steps, dtype=np.float32)
    lam_e_tr = np.zeros(steps, dtype=np.float32)
    lam_g_tr = np.zeros(steps, dtype=np.float32)

    occ_steps = 0
    occ_gt5k = 0
    worst_occ_k = 0.0
    q_max_vec = np.zeros(n_v, dtype=np.float32)

    for step_idx in range(steps):
        s_obs = pol.p.sanitize_obs(obs)
        hour, dow, cm_now, _cm_soon, _occ_raw = pol.p.decode_time(s_obs)
        h_to = float(pol.p.hours_to_next_comfort(hour, dow, cm_now))

        # Exact 1-step observer forecast before update() assimilates y_obs(t)
        t_pred_fast = _compute_observer_pred_fast(pol.observer)
        y_obs_cur, q_max_cur = pol.observer._read_zones_obs(s_obs)
        if step_idx == 0:
            q_max_vec = q_max_cur.astype(np.float32)

        act = validate_policy_action(pol.get_action(obs), spec)
        disc = act["discrete_action"]
        cont = act["continuous_action"]
        ahu_on_arr = np.array(
            [int(disc[a.act_discrete_idx]) for a in pol.p.ahus], dtype=np.int32
        )
        t_sat_sp_tr[step_idx] = np.array(
            [a.sat_range.to_native(float(cont[a.act_temp_idx])) for a in pol.p.ahus],
            dtype=np.float32,
        )
        any_on = bool(np.any(ahu_on_arr > 0))

        # Extract commanded native values recorded on observer._prev1
        prev1 = pol.observer._prev1
        if prev1 is not None:
            hws_on_tr[step_idx] = 1 if prev1.hws_on else 0
            t_hw_tr[step_idx] = float(prev1.t_hw)
            dp_tr[step_idx] = float(prev1.dp_bar)
            p_ahu_tr[step_idx] = prev1.p_ahu.astype(np.float32)
            t_sa_tr[step_idx] = prev1.t_sa.astype(np.float32)
            damper_tr[step_idx] = prev1.damper.astype(np.float32)
            reheat_tr[step_idx] = prev1.reheat.astype(np.float32)

        obs, _r, _term, _trunc, _info = env.step(act)
        ri, rr = bundle

        p_val = 0.6 * float(rr.normalized_productivity_regret)
        c_val = 0.2 * float(rr.normalized_energy_cost)
        e_val = 0.2 * float(rr.normalized_carbon_emission)
        tot_occ = float(rr.total_occupancy)
        is_occ = tot_occ > 0.0

        gas_w = sum(
            float(x.natural_gas_heating_energy_rate)
            for x in ri.boiler_reward_infos.values()
        )
        hp_w = sum(
            abs(float(x.electricity_heating_energy_rate))
            for x in ri.heat_pump_reward_infos.values()
        )
        pump_w = sum(
            float(x.pump_electrical_energy_rate)
            for x in ri.boiler_reward_infos.values()
        ) + sum(
            float(x.pump_electrical_energy_rate)
            for x in ri.heat_pump_reward_infos.values()
        )
        ac_raw_w = sum(
            abs(float(x.air_conditioning_electrical_energy_rate))
            for x in ri.air_handler_reward_infos.values()
        )
        fan_w = sum(
            float(x.blower_electrical_energy_rate)
            for x in ri.air_handler_reward_infos.values()
        )

        t_out = float(sim._weather_controller.get_current_temp(sim._current_timestamp))
        t_hw_sens = float(hv._hot_water_system.supply_water_temperature_sensor)
        zt_map = sim.building.get_zone_average_temps()
        try:
            rts = sim._recirculation_temps(zt_map)
        except Exception:
            rts = {}

        # Record true end-of-step zone temps, occupancy, and realized HVAC heat per zone
        t_z_end = np.zeros(n_v, dtype=np.float32)
        occ_z_end = np.zeros(n_v, dtype=np.float32)
        q_z_hvac = np.zeros(n_v, dtype=np.float32)
        c_lo, c_hi = pol.p.comfort_temp_window

        for z_idx, (vid, sim_zs) in enumerate(zip(vav_ids, vav_to_sim_zones)):
            tz_vals = [float(zt_map[sz]) for sz in sim_zs if sz in zt_map]
            t_z = float(np.mean(tz_vals)) if tz_vals else float(y_obs_cur[z_idx])
            t_z_end[z_idx] = t_z

            occ_sum = 0.0
            for sz in sim_zs:
                if sz in ri.zone_reward_infos:
                    occ_sum += float(ri.zone_reward_infos[sz].average_occupancy)
            occ_z_end[z_idx] = occ_sum

            vav = hv._vavs.get(vid)
            if vav is not None and float(vav.air_handler.air_flow_rate) > 0.0:
                ahu = vav.air_handler
                rt = (
                    rts.get(ahu.device_id(), rts.get(ahu, t_z))
                    if isinstance(rts, dict)
                    else t_z
                )
                t_sa_real = float(ahu.get_supply_air_temp(float(rt), t_out))
                g_air = AIR_RHO_CP * float(vav.flow_rate_demand)
                q_rh = (
                    float(vav.compute_reheat_energy_rate(t_sa_real, t_hw_sens))
                    if float(vav.reheat_valve_setting) > 0.0
                    else 0.0
                )
                q_z_hvac[z_idx] = g_air * (t_sa_real - t_z) + q_rh

        for k_idx, ahu in enumerate(ahs):
            if k_idx < n_k:
                rec_tr[step_idx, k_idx] = float(ahu.recirculation)

        # Comfort excursion tracking
        if is_occ:
            occ_steps += 1
            max_dev = 0.0
            for z_info in ri.zone_reward_infos.values():
                if z_info.average_occupancy > 0.0:
                    dev = max(
                        0.0,
                        float(z_info.heating_setpoint_temperature)
                        - float(z_info.zone_air_temperature),
                        float(z_info.zone_air_temperature)
                        - float(z_info.cooling_setpoint_temperature),
                    )
                    if dev > max_dev:
                        max_dev = dev
            if max_dev > 5.0:
                occ_gt5k += 1
            if max_dev > worst_occ_k:
                worst_occ_k = max_dev

        # Bucket assignment
        if not cm_now:
            b_name = (
                "U_off" if not any_on else ("U_precond" if h_to <= 9.0 else "U_freeze")
            )
        elif not is_occ:
            b_name = "C_empty_on" if any_on else "C_empty_off"
        elif not any_on:
            b_name = "O_off"
        elif (gas_w + hp_w) > 1000.0 and (gas_w + hp_w) > 3.0 * ac_raw_w:
            b_name = "O_on_heat"
        elif ac_raw_w > 200.0:
            b_name = "O_on_cool"
        else:
            b_name = "O_on_vent"

        b_acc = buckets[b_name]
        b_acc["n"] += 1
        b_acc["p"] += p_val
        b_acc["c"] += c_val
        b_acc["e"] += e_val
        b_acc["gas_w"] += gas_w + hp_w
        b_acc["ac_w"] += ac_raw_w
        b_acc["fan_w"] += fan_w
        b_acc["pump_w"] += pump_w

        # J14 2R2C-vs-sbsim 1-step residual attribution
        if t_pred_fast is not None and n_v > 0:
            err = y_obs_cur - t_pred_fast
            sq = err * err
            res_sq_all += float(np.sum(sq))
            res_sum_all += float(np.sum(err))
            res_n_all += n_v
            if np.any(is_perim):
                res_sq_perim += float(np.sum(sq[is_perim]))
                res_sum_perim += float(np.sum(err[is_perim]))
                res_n_perim += int(np.sum(is_perim))
            if np.any(~is_perim):
                res_sq_core += float(np.sum(sq[~is_perim]))
                res_sum_core += float(np.sum(err[~is_perim]))
                res_n_core += int(np.sum(~is_perim))

            if cm_now and 6.0 <= hour < 9.0:
                reg = "morning_06_09"
            elif cm_now:
                reg = "occ_day"
            elif any_on:
                reg = "unocc_precond"
            else:
                reg = "unocc_off"
            regime_stats[reg][0] += float(np.sum(err))
            regime_stats[reg][1] += float(np.sum(sq))
            regime_stats[reg][2] += n_v

            has_nbr = np.sum(w_wall, axis=1) > 0.0
            if np.any(has_nbr):
                grad_nbr = (w_norm @ y_obs_cur) - y_obs_cur
                gx = grad_nbr[has_nbr]
                ey = err[has_nbr]
                wall_corr[0] += float(np.sum(gx))
                wall_corr[1] += float(np.sum(ey))
                wall_corr[2] += float(np.sum(gx * gx))
                wall_corr[3] += float(np.sum(ey * ey))
                wall_corr[4] += float(np.sum(gx * ey))
                wall_corr[5] += int(np.sum(has_nbr))

        # Unified Heating + Cooling Flow/OA/Min-Damper Probe on occupied steps
        if is_occ and (gas_w + hp_w) >= 1000.0:
            flow_heat["n_steps"] += 1
            flow_heat["gas_w_sum"] += gas_w + hp_w
            oa_h = 0.0
            oa_h_min = 0.0
            p_list: list[float] = []
            n_v_on = 0
            n_v_min = 0
            for z_idx, vid in enumerate(vav_ids):
                vav = hv._vavs.get(vid)
                if vav is None or float(vav.air_handler.air_flow_rate) <= 0.0:
                    continue
                ahu = vav.air_handler
                sim_zs = vav_to_sim_zones[z_idx]
                t_z = float(
                    np.mean([zt_map[sz] for sz in sim_zs if sz in zt_map] or [294.0])
                )
                rt = float(
                    rts.get(ahu.device_id(), rts.get(ahu, t_z))
                    if isinstance(rts, dict)
                    else t_z
                )
                g_now = AIR_RHO_CP * float(vav.flow_rate_demand)
                p_ahu = float(ahu.supply_air_static_pressure_setpoint)
                g_min200 = (
                    AIR_RHO_CP
                    * MIN_DAMPER
                    * float(vav.max_air_flow_rate)
                    * math.sqrt(MIN_P_PA / DESIGN_P_PA)
                )
                p_list.append(p_ahu)
                n_v_on += 1
                if float(vav.damper_setting) <= 0.105:
                    n_v_min += 1
                oa_h += (1.0 - float(ahu.recirculation)) * g_now * max(0.0, rt - t_out)
                oa_h_min += (1.0 - MAX_RECIRC) * g_min200 * max(0.0, rt - t_out)
                if float(vav.reheat_valve_setting) > 0.0:
                    t_sa_real = float(ahu.get_supply_air_temp(rt, t_out))
                    if (
                        float(vav.compute_reheat_energy_rate(t_sa_real, t_hw_sens))
                        > 0.0
                    ):
                        flow_heat["n_vav_heat"] += 1
                        flow_heat["mean_dis_c_sum"] += (
                            float(vav.compute_zone_supply_temp(t_sa_real, t_hw_sens))
                            - 273.15
                        )
            flow_heat["oa_heat_w_sum"] += oa_h
            flow_heat["oa_heat_min200_w_sum"] += oa_h_min
            if n_v_on > 0:
                flow_heat["frac_min_damper_sum"] += n_v_min / n_v_on
            if p_list:
                flow_heat["mean_p_pa_sum"] += float(np.mean(p_list))

        if is_occ and ac_raw_w >= 200.0:
            flow_cool["n_steps"] += 1
            flow_cool["ac_w_sum"] += ac_raw_w
            flow_cool["fan_w_sum"] += fan_w
            oa_c = 0.0
            oa_c_min = 0.0
            p_list_c: list[float] = []
            sat_list: list[float] = []
            econ_cnt = 0
            ahu_on_cnt = 0
            for ahu in ahs:
                if float(ahu.air_flow_rate) <= 0.0:
                    continue
                ahu_on_cnt += 1
                rt = float(
                    rts.get(ahu.device_id(), rts.get(ahu, float(np.mean(t_z_end))))
                    if isinstance(rts, dict)
                    else float(np.mean(t_z_end))
                )
                p_list_c.append(float(ahu.supply_air_static_pressure_setpoint))
                sat_list.append(float(ahu.get_supply_air_temp(rt, t_out)) - 273.15)
                if float(ahu.recirculation) < MAX_RECIRC - 0.01:
                    econ_cnt += 1
            n_vc_on = 0
            n_vc_min = 0
            for vid in vav_ids:
                vav = hv._vavs.get(vid)
                if vav is None or float(vav.air_handler.air_flow_rate) <= 0.0:
                    continue
                ahu = vav.air_handler
                rt = float(
                    rts.get(ahu.device_id(), rts.get(ahu, float(np.mean(t_z_end))))
                    if isinstance(rts, dict)
                    else float(np.mean(t_z_end))
                )
                g_now = AIR_RHO_CP * float(vav.flow_rate_demand)
                g_min200 = (
                    AIR_RHO_CP
                    * MIN_DAMPER
                    * float(vav.max_air_flow_rate)
                    * math.sqrt(MIN_P_PA / DESIGN_P_PA)
                )
                n_vc_on += 1
                if float(vav.damper_setting) <= 0.105:
                    n_vc_min += 1
                # Cooling penalty of bringing in warm outdoor air vs return air
                oa_c += (1.0 - float(ahu.recirculation)) * g_now * max(0.0, t_out - rt)
                oa_c_min += (1.0 - MAX_RECIRC) * g_min200 * max(0.0, t_out - rt)
            flow_cool["oa_cool_th_w_sum"] += oa_c
            flow_cool["oa_cool_min200_th_w_sum"] += oa_c_min
            flow_cool["oa_cool_elec_eq_w_sum"] += oa_c / COOLING_COP
            if n_vc_on > 0:
                flow_cool["frac_min_damper_sum"] += n_vc_min / n_vc_on
            if p_list_c:
                flow_cool["mean_p_pa_sum"] += float(np.mean(p_list_c))
            if sat_list:
                flow_cool["mean_sat_c_sum"] += float(np.mean(sat_list))
            if ahu_on_cnt > 0:
                flow_cool["econ_frac_sum"] += econ_cnt / ahu_on_cnt

        # Lone-Zone AHU Trigger Audit on occupied steps with >=1 AHU ON
        if is_occ and any_on:
            ce_step = c_val + e_val
            oob_v = (t_z_end < c_lo) | (t_z_end > c_hi)
            n_oob_per_ahu = [
                int(np.sum(oob_v[idx])) for idx in pol.observer.ahu_zone_indices
            ]
            on_ahus = [k for k in range(n_k) if ahu_on_arr[k] > 0]
            lone_zone["ce_sum_occ_ahu_on"] += ce_step
            if on_ahus:
                max_oob_on = max(n_oob_per_ahu[k] for k in on_ahus)
                if max_oob_on == 0:
                    lone_zone["ce_sum_0_oob_all_ahus"] += ce_step
                elif max_oob_on == 1:
                    lone_zone["ce_sum_1_oob_all_ahus"] += ce_step
            for k in on_ahus:
                lone_zone["occ_ahu_on_steps"] += 1
                cnt = n_oob_per_ahu[k]
                if cnt == 0:
                    lone_zone["trig_0_oob"] += 1
                elif cnt == 1:
                    lone_zone["trig_1_oob"] += 1
                if cnt <= 2:
                    lone_zone["trig_le2_oob"] += 1

        # Save step trace
        le_step, lg_step = exact_combined_marginal_weights(
            hour, dow, n_k, is_holiday=False
        )
        t_air_tr[step_idx] = t_z_end
        t_out_tr[step_idx] = t_out
        occ_zone_tr[step_idx] = occ_z_end
        cm_now_tr[step_idx] = 1 if cm_now else 0
        hour_tr[step_idx] = hour
        dow_tr[step_idx] = dow
        ahu_on_tr[step_idx] = ahu_on_arr.astype(np.uint8)
        q_hvac_tr[step_idx] = q_z_hvac
        p_term_tr[step_idx] = p_val
        c_term_tr[step_idx] = c_val
        e_term_tr[step_idx] = e_val
        lam_e_tr[step_idx] = le_step
        lam_g_tr[step_idx] = lg_step

    # Save .npz trace
    slug = scen_id.replace("/", "__")
    traces_dir = pathlib.Path(out_dir_str) / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    trace_path = traces_dir / f"{slug}.npz"
    np.savez_compressed(
        trace_path,
        t_air=t_air_tr,
        t_out=t_out_tr,
        occ_zone=occ_zone_tr,
        cm_now=cm_now_tr,
        hour=hour_tr,
        dow=dow_tr,
        ahu_on=ahu_on_tr,
        hws_on=hws_on_tr,
        t_hw=t_hw_tr,
        dp_bar=dp_tr,
        p_ahu=p_ahu_tr,
        t_sa=t_sa_tr,
        t_sat_sp=t_sat_sp_tr,
        recirc=rec_tr,
        damper=damper_tr,
        reheat=reheat_tr,
        q_hvac=q_hvac_tr,
        p_term=p_term_tr,
        c_term=c_term_tr,
        e_term=e_term_tr,
        lam_e=lam_e_tr,
        lam_g=lam_g_tr,
        w_wall=w_wall,
        z_ahu_idx=pol.observer.z_ahu_idx.astype(np.int16),
        area_cvs=area_cvs,
        ext_exposure=ext_exp,
        q_max=q_max_vec,
        c_lo=np.array([pol.p.comfort_temp_window[0]], dtype=np.float32),
        c_hi=np.array([pol.p.comfort_temp_window[1]], dtype=np.float32),
        ahu_sat_min=pol._ahu_sat_mins.astype(np.float32),
        ahu_sat_max=pol._ahu_sat_maxs.astype(np.float32),
        ahu_p_max=pol._ahu_p_maxs.astype(np.float32),
    )

    total_p = sum(b["p"] for b in buckets.values()) / steps
    total_c = sum(b["c"] for b in buckets.values()) / steps
    total_e = sum(b["e"] for b in buckets.values()) / steps
    mae_vs_zero = total_c + total_e - total_p

    # Finalize residual correlation metrics
    def _rmse_mbe(sq: float, sm: float, cnt: int) -> dict[str, float]:
        if cnt <= 0:
            return {"mbe_k": 0.0, "rmse_k": 0.0, "n": 0}
        return {"mbe_k": sm / cnt, "rmse_k": math.sqrt(sq / cnt), "n": cnt}

    sx, sy, sxx, syy, sxy, wn = wall_corr
    if wn > 10:
        vx = max(1e-12, sxx - sx * sx / wn)
        vy = max(1e-12, syy - sy * sy / wn)
        cov = sxy - sx * sy / wn
        r_wall = cov / math.sqrt(vx * vy)
        slope_wall = cov / vx
    else:
        r_wall = 0.0
        slope_wall = 0.0

    nh = max(1, flow_heat["n_steps"])
    nc = max(1, flow_cool["n_steps"])
    naon = max(1, lone_zone["occ_ahu_on_steps"])
    tot_ce = max(1e-12, total_c + total_e)

    return {
        "scenario_id": scen_id,
        "steps": steps,
        "n_ahus": n_k,
        "n_zones": n_v,
        "wall_edges": int(np.sum(w_wall > 0) // 2),
        "mae_vs_zero": mae_vs_zero,
        "p_term": total_p,
        "c_term": total_c,
        "e_term": total_e,
        "gt5k_pct": 100.0 * occ_gt5k / max(1, occ_steps),
        "worst_occ_k": worst_occ_k,
        "wall_s": time.perf_counter() - t0,
        "trace_path": str(trace_path),
        "bucket_mae_share_pct": {
            k: 100.0 * (v["c"] + v["e"] - v["p"]) / max(1e-12, mae_vs_zero * steps)
            for k, v in buckets.items()
        },
        "bucket_steps_pct": {k: 100.0 * v["n"] / steps for k, v in buckets.items()},
        "heating_probe": {
            "n_steps": flow_heat["n_steps"],
            "mean_gas_w": flow_heat["gas_w_sum"] / nh,
            "mean_oa_heat_w": flow_heat["oa_heat_w_sum"] / nh,
            "oa_share_of_gas_pct": 100.0
            * flow_heat["oa_heat_w_sum"]
            / max(1.0, flow_heat["gas_w_sum"]),
            "min200_oa_share_of_gas_pct": 100.0
            * flow_heat["oa_heat_min200_w_sum"]
            / max(1.0, flow_heat["gas_w_sum"]),
            "frac_min_damper_pct": 100.0 * flow_heat["frac_min_damper_sum"] / nh,
            "mean_p_pa": flow_heat["mean_p_pa_sum"] / nh,
            "mean_discharge_c": flow_heat["mean_dis_c_sum"]
            / max(1, flow_heat["n_vav_heat"]),
        },
        "cooling_probe": {
            "n_steps": flow_cool["n_steps"],
            "mean_ac_w": flow_cool["ac_w_sum"] / nc,
            "mean_fan_w": flow_cool["fan_w_sum"] / nc,
            "mean_oa_cool_elec_eq_w": flow_cool["oa_cool_elec_eq_w_sum"] / nc,
            "oa_cool_share_of_ac_pct": 100.0
            * flow_cool["oa_cool_elec_eq_w_sum"]
            / max(1.0, flow_cool["ac_w_sum"]),
            "min200_oa_cool_share_of_ac_pct": 100.0
            * (flow_cool["oa_cool_min200_th_w_sum"] / COOLING_COP)
            / max(1.0, flow_cool["ac_w_sum"]),
            "frac_min_damper_pct": 100.0 * flow_cool["frac_min_damper_sum"] / nc,
            "mean_p_pa": flow_cool["mean_p_pa_sum"] / nc,
            "mean_sat_c": flow_cool["mean_sat_c_sum"] / nc,
            "econ_active_pct": 100.0 * flow_cool["econ_frac_sum"] / nc,
        },
        "lone_zone_trigger": {
            "occ_ahu_on_steps": lone_zone["occ_ahu_on_steps"],
            "frac_0_oob_pct": 100.0 * lone_zone["trig_0_oob"] / naon,
            "frac_1_oob_pct": 100.0 * lone_zone["trig_1_oob"] / naon,
            "frac_le2_oob_pct": 100.0 * lone_zone["trig_le2_oob"] / naon,
            "ce_share_0_oob_all_ahus_pct": 100.0
            * (lone_zone["ce_sum_0_oob_all_ahus"] / steps)
            / tot_ce,
            "ce_share_1_oob_all_ahus_pct": 100.0
            * (lone_zone["ce_sum_1_oob_all_ahus"] / steps)
            / tot_ce,
        },
        "observer_residual_k": {
            "all": _rmse_mbe(res_sq_all, res_sum_all, res_n_all),
            "perimeter": _rmse_mbe(res_sq_perim, res_sum_perim, res_n_perim),
            "core": _rmse_mbe(res_sq_core, res_sum_core, res_n_core),
            "by_regime": {
                k: _rmse_mbe(v[1], v[0], int(v[2])) for k, v in regime_stats.items()
            },
            "wall_grad_pearson_r": r_wall,
            "wall_grad_slope": slope_wall,
        },
    }


def _write_markdown(results: list[dict[str, Any]], md_path: pathlib.Path) -> None:
    """Write concise Markdown diagnostic summary."""
    lines = [
        "# Stage 3A Diagnostic — V2 Cooling/OA, Lone-Zone Trigger & J14 Residual Audit",
        "",
        f"- **Scenarios:** `{len(results)}` (`tune_fast`)",
        f"- **Mean MAE vs 0:** `{np.mean([r['mae_vs_zero'] for r in results]):.6f}`",
        "",
        "## 1. Per-Scenario Score, Cooling/Heating OA & Lone-Zone Triggers",
        "",
        "| Scenario | MAE | >5K (%) | wK | Heat OA% (Min200%) | Cool OA% (Min200%) | Cool MinDmp% | 0-OOB AHU% | <=2-OOB AHU% | 0-OOB CE% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        hp = r["heating_probe"]
        cp = r["cooling_probe"]
        lz = r["lone_zone_trigger"]
        h_str = (
            f"{hp['oa_share_of_gas_pct']:.1f} ({hp['min200_oa_share_of_gas_pct']:.1f})"
            if hp["n_steps"] > 0
            else "—"
        )
        c_str = (
            f"{cp['oa_cool_share_of_ac_pct']:.1f} ({cp['min200_oa_cool_share_of_ac_pct']:.1f})"
            if cp["n_steps"] > 0
            else "—"
        )
        cd_str = f"{cp['frac_min_damper_pct']:.1f}%" if cp["n_steps"] > 0 else "—"
        lines.append(
            f"| `{r['scenario_id']}` | `{r['mae_vs_zero']:.5f}` | {r['gt5k_pct']:.2f}% | "
            f"{r['worst_occ_k']:.2f} | {h_str} | {c_str} | {cd_str} | "
            f"{lz['frac_0_oob_pct']:.1f}% | {lz['frac_le2_oob_pct']:.1f}% | {lz['ce_share_0_oob_all_ahus_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. `CalibratedObserverV2` 1-Step Prediction Residuals (K) & `E_wall` Coupling",
            "",
            "| Scenario | V | Edges | All RMSE (MBE) [K] | Perim RMSE [K] | Core RMSE [K] | Morning 06-09 RMSE [K] | `E_wall` Corr `r` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in results:
        rk = r["observer_residual_k"]
        lines.append(
            f"| `{r['scenario_id']}` | {r['n_zones']} | {r['wall_edges']} | "
            f"{rk['all']['rmse_k']:.3f} ({rk['all']['mbe_k']:+.3f}) | "
            f"{rk['perimeter']['rmse_k']:.3f} | {rk['core']['rmse_k']:.3f} | "
            f"{rk['by_regime']['morning_06_09']['rmse_k']:.3f} | "
            f"{rk['wall_grad_pearson_r']:+.3f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """CLI entrypoint for Stage 3A `v6_switched_mpc` headroom diagnostics."""
    default_repo = pathlib.Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Stage 3A V2 headroom & residual audit."
    )
    parser.add_argument("--repo-root", default=str(default_repo))
    parser.add_argument("--out-dir", default="reports/v3_diagnostics")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 2))
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument(
        "--scenarios", default="", help="Comma-separated scenario_ids filter."
    )
    args = parser.parse_args()

    repo_root = pathlib.Path(args.repo_root).resolve()
    out_dir = pathlib.Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    folds = pd.read_csv(repo_root / "reports" / "folds.csv")
    tf = folds[folds["is_tune_fast"] == 1].copy()
    if args.scenarios:
        wanted = {s.strip() for s in args.scenarios.split(",") if s.strip()}
        tf = tf[tf["scenario_id"].isin(wanted)]
    if tf.empty:
        raise ValueError("No matching tune_fast scenarios found.")

    tasks = [
        (str(repo_root), r["scenario_id"], r["scenario_dir"], str(out_dir), args.steps)
        for _, r in tf.iterrows()
    ]
    results: list[dict[str, Any]] = []
    n_workers = max(1, min(args.workers, len(tasks)))
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_diagnose_one, *t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"[Stage3A] {res['scenario_id']}: mae={res['mae_vs_zero']:.6f} "
                f"rmse_k={res['observer_residual_k']['all']['rmse_k']:.3f} "
                f"r_wall={res['observer_residual_k']['wall_grad_pearson_r']:+.3f} "
                f"({res['wall_s']:.1f}s)",
                flush=True,
            )

    results.sort(key=lambda x: x["scenario_id"])
    payload = {
        "split": "tune_fast",
        "steps": args.steps,
        "wall_total_s": time.perf_counter() - t_start,
        "mean_mae": float(np.mean([r["mae_vs_zero"] for r in results])),
        "scenarios": results,
    }
    json_path = out_dir / "v2_cooling_and_residual_audit.json"
    md_path = out_dir / "v2_cooling_and_residual_audit.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(results, md_path)
    print(
        f"[Stage3A] Wrote {json_path} and {md_path} in {payload['wall_total_s']:.1f}s"
    )


if __name__ == "__main__":
    main()
