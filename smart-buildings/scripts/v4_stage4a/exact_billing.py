"""Stage 4A Tier-1 exact actuator-energy and reward parity module for `sbsim`."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

AIR_DENSITY: float = 1.2
AIR_CP: float = 1006.0
WATER_DENSITY: float = 1000.0
WATER_CP: float = 4180.0
PASCALS_PER_BAR: float = 100_000.0
SEC_PER_HOUR: float = 3600.0
MIN_VAV_FLOW_M3S: float = 1.0e-5


@dataclass(frozen=True)
class PlantStaticConfig:
    """Exact static physical and reward parameters extracted from an `sbsim` env.

    Attributes:
        is_ashp: True when the HWS heat source is an `AirSourceHeatPump`.
        boiler_energy_balance: True when Boiler uses `apply_heat_draw` tank balance.
        is_ahu_system: True when HVAC wraps multiple AHUs in `AirHandlerSystem`.
        ahu_device_id: Top-level AHU or AirHandlerSystem device ID string.
        hws_device_id: HotWaterSystem device ID string.
        zone_ids: Ordered tuple of room zone IDs matching `env.building.zones`.
        vav_ids: Ordered tuple of coupled VAV device IDs (`sim._coupled_vavs`).
        ahu_ids: Ordered tuple of individual AHU device IDs.
        header_resistance: Hydronic header resistance in bar/(m^3/h)^2.
        pump_efficiency: Water pump electrical efficiency in (0, 1].
        ahu_max_flows: Per-AHU max airflow caps in m^3/s, shape `(K,)`.
        ahu_min_pressures: Per-AHU static pressure floors in Pa, shape `(K,)`.
        ahu_max_recircs: Per-AHU recirculation ceilings in [0, 1], shape `(K,)`.
        ahu_fan_effs: Per-AHU fan efficiencies in (0, 1], shape `(K,)`.
        ahu_cooling_cops: Per-AHU chiller COPs, shape `(K,)`.
        vav_max_flows: Per-VAV design max airflows in m^3/s, shape `(V,)`.
        vav_design_pressures: Per-VAV design static pressures in Pa, shape `(V,)`.
        vav_min_dampers: Per-VAV minimum damper floors in [0, 1], shape `(V,)`.
        vav_reheat_kvs: Per-VAV max water flow factors in m^3/h, shape `(V,)`.
        vav_max_discharges: Per-VAV discharge temperature caps in K, shape `(V,)`.
        vav_ahu_indices: AHU index `k in [0, K)` for each VAV, shape `(V,)`.
        vav_zone_area_weights: Matrix `(V, Z)` mapping room temps to VAVs.
        ahu_zone_mask: Boolean matrix `(K, Z)` indicating zones served by each AHU.
        zone_areas_cv: Control-volume counts per zone, shape `(Z,)`.
        boiler_water_cap_m3: Boiler tank volume in m^3.
        boiler_heating_rate_k_min: Max boiler temperature rise rate in K/min.
        boiler_tank_length_m: Boiler cylindrical tank length in m.
        boiler_tank_radius_m: Boiler interior radius in m.
        boiler_insul_k: Boiler insulation conductivity in W/(m*K).
        boiler_insul_thick_m: Boiler insulation thickness in m.
        boiler_conv_h: Boiler exterior convection coefficient in W/(m^2*K).
        ashp_max_cap_w: ASHP maximum thermal heating capacity in W.
        ashp_nominal_cop: ASHP nominal COP at 7 C ambient temperature.
        max_elec_rate_w: Reward normalization denominator for electricity (W).
        max_gas_rate_w: Reward normalization denominator for natural gas (W).
        w_prod: Productivity weight in regret objective.
        w_cost: Energy cost weight in regret objective.
        w_carb: Carbon emission weight in regret objective.
        prod_dev_ref_k: Comfort deviation reference knee in K (default 5.0 K).
        dt_sec: Simulation timestep duration in seconds.
    """

    is_ashp: bool
    boiler_energy_balance: bool
    is_ahu_system: bool
    ahu_device_id: str
    hws_device_id: str
    zone_ids: tuple[str, ...]
    vav_ids: tuple[str, ...]
    ahu_ids: tuple[str, ...]
    header_resistance: float
    pump_efficiency: float
    ahu_max_flows: np.ndarray
    ahu_min_pressures: np.ndarray
    ahu_max_recircs: np.ndarray
    ahu_fan_effs: np.ndarray
    ahu_cooling_cops: np.ndarray
    vav_max_flows: np.ndarray
    vav_design_pressures: np.ndarray
    vav_min_dampers: np.ndarray
    vav_reheat_kvs: np.ndarray
    vav_max_discharges: np.ndarray
    vav_ahu_indices: np.ndarray
    vav_zone_area_weights: np.ndarray
    ahu_zone_mask: np.ndarray
    zone_areas_cv: np.ndarray
    boiler_water_cap_m3: float
    boiler_heating_rate_k_min: float
    boiler_tank_length_m: float
    boiler_tank_radius_m: float
    boiler_insul_k: float
    boiler_insul_thick_m: float
    boiler_conv_h: float
    ashp_max_cap_w: float
    ashp_nominal_cop: float
    max_elec_rate_w: float
    max_gas_rate_w: float
    w_prod: float
    w_cost: float
    w_carb: float
    prod_dev_ref_k: float
    dt_sec: float


def extract_plant_static_config(env: Any) -> PlantStaticConfig:
    """Extract exact static plant and reward parameters from a live `sbsim` env.

    Args:
        env: Reset `HybridActionEnvironment` wrapping `SimulatorBuilding`.

    Returns:
        Frozen `PlantStaticConfig` matching every plant and reward constant.
    """
    from smart_buildings.smart_control.proto import smart_control_building_pb2
    from smart_buildings.smart_control.simulator import air_handler as ahu_py

    sim = env.building.simulator
    hvac = sim.hvac
    hws = hvac.hot_water_system
    heat_src = hws._heat_source
    pump = hws._pump
    rf = env.reward_function

    dev_types = smart_control_building_pb2.DeviceInfo.DeviceType
    is_ashp = hws.heat_source_device_type == dev_types.ASHP
    boiler_eb = bool(getattr(heat_src, "energy_balance", False))

    is_ahu_sys = isinstance(hvac.air_handler, ahu_py.AirHandlerSystem)
    ahus = list(hvac.air_handler.ahus) if is_ahu_sys else [hvac.air_handler]
    ahu_ids = tuple(a.device_id() for a in ahus)
    ahu_id_to_idx = {aid: idx for idx, aid in enumerate(ahu_ids)}

    room_dict = sim.building.room_dict
    zone_ids = tuple(z.zone_id for z in env.building.zones)
    zone_id_to_idx = {zid: idx for idx, zid in enumerate(zone_ids)}
    zone_areas_cv = np.array(
        [float(len(room_dict[zid])) for zid in zone_ids], dtype=np.float64
    )

    coupled_vavs = tuple(
        v_id for v_id in sim._coupled_vavs if v_id in hvac.vavs
    )
    n_k = len(ahus)
    n_v = len(coupled_vavs)
    n_z = len(zone_ids)

    vav_max_flows = np.zeros(n_v, dtype=np.float64)
    vav_design_p = np.zeros(n_v, dtype=np.float64)
    vav_min_dmp = np.zeros(n_v, dtype=np.float64)
    vav_reheat_kv = np.zeros(n_v, dtype=np.float64)
    vav_max_dis = np.zeros(n_v, dtype=np.float64)
    vav_ahu_idx = np.zeros(n_v, dtype=np.int64)
    vav_zone_w = np.zeros((n_v, n_z), dtype=np.float64)
    ahu_zone_mask = np.zeros((n_k, n_z), dtype=bool)

    for v_idx, v_id in enumerate(coupled_vavs):
        vav = hvac.vavs[v_id]
        k_idx = ahu_id_to_idx[vav.air_handler.device_id()]
        vav_max_flows[v_idx] = float(vav.max_air_flow_rate)
        vav_design_p[v_idx] = float(vav._max_air_flow_static_pressure)
        vav_min_dmp[v_idx] = float(vav._min_damper_setting)
        vav_reheat_kv[v_idx] = float(vav._reheat_max_water_flow_factor)
        vav_max_dis[v_idx] = float(vav._max_discharge_air_temperature)
        vav_ahu_idx[v_idx] = k_idx

        assigned = [z for z in hvac.get_zones_for_vav(v_id) if z in zone_id_to_idx]
        tot_area = sum(len(room_dict[z]) for z in assigned)
        for zid in assigned:
            z_idx = zone_id_to_idx[zid]
            vav_zone_w[v_idx, z_idx] = float(len(room_dict[zid])) / float(tot_area)
            ahu_zone_mask[k_idx, z_idx] = True

    return PlantStaticConfig(
        is_ashp=is_ashp,
        boiler_energy_balance=boiler_eb,
        is_ahu_system=is_ahu_sys,
        ahu_device_id=hvac.air_handler.device_id(),
        hws_device_id=hws.device_id(),
        zone_ids=zone_ids,
        vav_ids=coupled_vavs,
        ahu_ids=ahu_ids,
        header_resistance=float(hws._header_resistance),
        pump_efficiency=float(pump._water_pump_efficiency),
        ahu_max_flows=np.array([float(a.max_air_flow_rate) for a in ahus]),
        ahu_min_pressures=np.array(
            [float(a._min_supply_air_static_pressure) for a in ahus]
        ),
        ahu_max_recircs=np.array([float(a._max_recirculation) for a in ahus]),
        ahu_fan_effs=np.array([float(a.fan_efficiency) for a in ahus]),
        ahu_cooling_cops=np.array([float(a._cooling_cop) for a in ahus]),
        vav_max_flows=vav_max_flows,
        vav_design_pressures=vav_design_p,
        vav_min_dampers=vav_min_dmp,
        vav_reheat_kvs=vav_reheat_kv,
        vav_max_discharges=vav_max_dis,
        vav_ahu_indices=vav_ahu_idx,
        vav_zone_area_weights=vav_zone_w,
        ahu_zone_mask=ahu_zone_mask,
        zone_areas_cv=zone_areas_cv,
        boiler_water_cap_m3=float(getattr(heat_src, "_water_capacity", 1.5)),
        boiler_heating_rate_k_min=float(getattr(heat_src, "_heating_rate", 0.0)),
        boiler_tank_length_m=float(getattr(heat_src, "_tank_length", 2.0)),
        boiler_tank_radius_m=float(getattr(heat_src, "_tank_radius", 0.5)),
        boiler_insul_k=float(getattr(heat_src, "_insulation_conductivity", 0.067)),
        boiler_insul_thick_m=float(getattr(heat_src, "_insulation_thickness", 0.06)),
        boiler_conv_h=float(getattr(heat_src, "_convection_coefficient", 5.6)),
        ashp_max_cap_w=float(getattr(heat_src, "_max_capacity_w", 180_000.0)),
        ashp_nominal_cop=float(getattr(heat_src, "_nominal_cop", 3.2)),
        max_elec_rate_w=float(rf._max_electricity_rate),
        max_gas_rate_w=float(rf._max_natural_gas_rate),
        w_prod=float(rf.productivity_weight),
        w_cost=float(rf.energy_cost_weight),
        w_carb=float(rf.carbon_emission_weight),
        prod_dev_ref_k=float(rf._productivity_deviation_ref),
        dt_sec=float(sim.time_step_sec),
    )


def extract_step_commands(
    env: Any,
    action: dict[str, np.ndarray],
    cfg: PlantStaticConfig,
) -> dict[str, Any]:
    """Decode normalized hybrid action into native physical commands (pure read-only).

    Args:
        env: Active `HybridActionEnvironment`.
        action: Validated policy action dict (`continuous_action`, `discrete_action`).
        cfg: Extracted `PlantStaticConfig`.

    Returns:
        Dictionary of native commands (`ahu_on`, `ahu_sat_sp`, `ahu_p_sp`,
        `ahu_recirc`, `hws_on`, `hws_t_sp`, `hws_dp_bar`, `vav_damper`,
        `vav_reheat`).
    """
    from smart_buildings.smart_control.simulator import smart_device

    sim = env.building.simulator
    hvac = sim.hvac
    ahus = list(hvac.air_handler.ahus) if cfg.is_ahu_system else [hvac.air_handler]
    n_k = len(ahus)
    n_v = len(cfg.vav_ids)
    vav_id_to_idx = {vid: idx for idx, vid in enumerate(cfg.vav_ids)}

    ahu_on = np.array(
        [1 if a.run_command == smart_device.RunStatus.ON else 0 for a in ahus],
        dtype=np.int64,
    )
    ahu_sat_sp = np.array(
        [float(a.supply_air_temperature_setpoint) for a in ahus], dtype=np.float64
    )
    ahu_p_sp = np.array(
        [float(a._fan_static_pressure) for a in ahus], dtype=np.float64
    )
    ahu_recirc = np.array([float(a._recirculation) for a in ahus], dtype=np.float64)

    hws = hvac.hot_water_system
    hws_on = 1 if hws.run_command == smart_device.RunStatus.ON else 0
    hws_t_sp = float(hws.supply_water_temperature_setpoint)
    hws_dp_bar = float(
        hws._pump._convert_differential_head_to_pressure(
            hws._pump._water_pump_differential_head
        )
    )
    vav_damper = np.array(
        [float(hvac.vavs[vid]._damper_setting) for vid in cfg.vav_ids],
        dtype=np.float64,
    )
    vav_reheat = np.array(
        [float(hvac.vavs[vid]._reheat_valve_setting) for vid in cfg.vav_ids],
        dtype=np.float64,
    )

    formatted = env._format_action(action, env._action_names)
    req = env._create_action_request(formatted)
    for item in req.single_action_requests:
        dev_id = item.device_id
        sp_name = item.setpoint_name
        val = float(item.continuous_value)
        if dev_id == cfg.ahu_device_id:
            if cfg.is_ahu_system:
                parts = sp_name.split("_", 2)
                k_idx = int(parts[1]) - 1
                field = parts[2]
            else:
                k_idx = 0
                field = sp_name
            if field == "supervisor_run_command":
                ahu_on[k_idx] = 1 if int(round(val)) == 1 else 0
            elif field == "supply_air_temperature_setpoint":
                ahu_sat_sp[k_idx] = val
            elif field == "supply_air_static_pressure_setpoint":
                ahu_p_sp[k_idx] = val
            elif field == "recirculation_percentage_command":
                ahu_recirc[k_idx] = val
        elif dev_id == cfg.hws_device_id:
            if sp_name == "supervisor_run_command":
                hws_on = 1 if int(round(val)) == 1 else 0
            elif sp_name == "supply_water_temperature_setpoint":
                hws_t_sp = val
            elif sp_name == "differential_pressure_setpoint":
                hws_dp_bar = val
        elif dev_id in vav_id_to_idx:
            v_idx = vav_id_to_idx[dev_id]
            if sp_name == "supply_air_damper_percentage_command":
                vav_damper[v_idx] = val
            elif sp_name == "reheat_valve_percentage_command":
                vav_reheat[v_idx] = val

    return {
        "ahu_on": ahu_on,
        "ahu_sat_sp": ahu_sat_sp,
        "ahu_p_sp": ahu_p_sp,
        "ahu_recirc": ahu_recirc,
        "hws_on": hws_on,
        "hws_t_sp": hws_t_sp,
        "hws_dp_bar": hws_dp_bar,
        "vav_damper": vav_damper,
        "vav_reheat": vav_reheat,
    }


def compute_boiler_dissipation_w(
    water_temp_k: float,
    outside_temp_k: float,
    cfg: PlantStaticConfig,
) -> float:
    """Compute cylindrical annulus standing loss matching `Boiler` (`boiler.py`).

    Args:
        water_temp_k: Current tank water temperature in K.
        outside_temp_k: Ambient outside air temperature in K.
        cfg: Static plant configuration.

    Returns:
        Standing thermal dissipation rate in Watts (`0.0` if `T_w < T_out`).
    """
    if water_temp_k < outside_temp_k:
        return 0.0
    num = cfg.boiler_tank_length_m * 2.0 * math.pi * (water_temp_k - outside_temp_k)
    r_in = cfg.boiler_tank_radius_m
    r_out = r_in + cfg.boiler_insul_thick_m
    cond = math.log(r_out / r_in) / cfg.boiler_insul_k
    conv = 1.0 / cfg.boiler_conv_h / r_out
    return num / (cond + conv)


def _flow_weighted_return_temps(
    v_temps: np.ndarray,
    q_unrest_v: np.ndarray,
    active_v: np.ndarray,
    vav_ahu_indices: np.ndarray,
    n_k: int,
) -> np.ndarray:
    """Compute exact flow-weighted AHU return air temperatures in K (`PR #3`).

    Args:
        v_temps: Per-VAV area-weighted room temperatures in K, shape `(V,)`.
        q_unrest_v: Per-VAV unrestricted airflow demands in m^3/s, shape `(V,)`.
        active_v: Boolean mask of VAVs with positive damper and max flow.
        vav_ahu_indices: AHU index per VAV, shape `(V,)`.
        n_k: Number of AHUs `K`.

    Returns:
        Per-AHU return air temperature vector in K, shape `(K,)`.
    """
    t_ret = np.zeros(n_k, dtype=np.float64)
    for k in range(n_k):
        mask_k = (vav_ahu_indices == k) & active_v
        f_sum = float(np.sum(q_unrest_v[mask_k]))
        if f_sum > 0.0:
            t_ret[k] = float(np.sum(v_temps[mask_k] * q_unrest_v[mask_k]) / f_sum)
        else:
            t_ret[k] = float(np.mean(v_temps[vav_ahu_indices == k]))
    return t_ret


def tier1_reconstruct_step(
    *,
    cfg: PlantStaticConfig,
    t_zones_start: np.ndarray,
    t_zones_end: np.ndarray,
    t_out_step: float,
    t_out_reward: float,
    t_water_start: float,
    t_return_prev: float,
    ahu_on: np.ndarray,
    ahu_sat_sp: np.ndarray,
    ahu_p_sp: np.ndarray,
    ahu_recirc: np.ndarray,
    hws_on: int,
    hws_t_sp: float,
    hws_dp_bar: float,
    vav_damper: np.ndarray,
    vav_reheat: np.ndarray,
    occ_zones_reward: np.ndarray,
    c_lo_reward: np.ndarray,
    c_hi_reward: np.ndarray,
    reward_start_ts: pd.Timestamp,
    is_work_day_flag: bool,
    dt_sec: float | None = None,
) -> dict[str, Any]:
    """Reconstruct exact 1-step `sbsim` equipment powers, tank state, and reward.

    Args:
        cfg: Static plant and reward configuration.
        t_zones_start: Start-of-step zone temperatures in K, shape `(Z,)`.
        t_zones_end: End-of-step zone temperatures in K, shape `(Z,)`.
        t_out_step: Ambient temperature at start of `execute_step_sim` in K.
        t_out_reward: Ambient temperature at `reward_info` evaluation in K.
        t_water_start: Start-of-step `supply_water_temperature_sensor` in K.
        t_return_prev: Previous step `return_water_temperature_sensor` in K.
        ahu_on: Binary AHU run commands `{0, 1}`, shape `(K,)`.
        ahu_sat_sp: Commanded AHU supply air setpoints in K, shape `(K,)`.
        ahu_p_sp: Commanded AHU static pressure setpoints in Pa, shape `(K,)`.
        ahu_recirc: Commanded AHU recirculation fractions, shape `(K,)`.
        hws_on: Binary HWS run command `{0, 1}`.
        hws_t_sp: Commanded HWS supply water setpoint in K.
        hws_dp_bar: Commanded HWS differential pressure setpoint in bar.
        vav_damper: Commanded VAV damper positions, shape `(V,)`.
        vav_reheat: Commanded VAV reheat valve positions, shape `(V,)`.
        occ_zones_reward: Per-zone occupancy during reward window, shape `(Z,)`.
        c_lo_reward: Per-zone heating comfort bound in K, shape `(Z,)`.
        c_hi_reward: Per-zone cooling comfort bound in K, shape `(Z,)`.
        reward_start_ts: Timestamp `t + dt` of reward evaluation.
        is_work_day_flag: Holiday-aware work-day boolean at `reward_start_ts`.
        dt_sec: Optional timestep override in seconds (defaults to `cfg.dt_sec`).

    Returns:
        Dictionary of reconstructed powers, tank state, reward terms, and V3 census
        diagnostics.
    """
    from smart_buildings.smart_control.reward import (
        electricity_energy_cost,
        natural_gas_energy_cost,
    )
    from smart_buildings.smart_control.utils import constants as util_constants

    step_dt = cfg.dt_sec if dt_sec is None else float(dt_sec)
    n_k = cfg.ahu_max_flows.size

    p_eff_k = np.where(ahu_on > 0, np.maximum(ahu_p_sp, cfg.ahu_min_pressures), 0.0)
    rec_eff_k = np.clip(ahu_recirc, 0.0, cfg.ahu_max_recircs)
    dmp_eff_v = np.maximum(np.clip(vav_damper, 0.0, 1.0), cfg.vav_min_dampers)

    q_unrest_v = np.maximum(
        dmp_eff_v
        * cfg.vav_max_flows
        * np.sqrt(p_eff_k[cfg.vav_ahu_indices] / cfg.vav_design_pressures),
        MIN_VAV_FLOW_M3S,
    )
    active_v = (dmp_eff_v > 0.0) & (cfg.vav_max_flows > 0.0)
    t_ret_start = _flow_weighted_return_temps(
        cfg.vav_zone_area_weights @ t_zones_start,
        q_unrest_v,
        active_v,
        cfg.vav_ahu_indices,
        n_k,
    )
    t_mix_start = rec_eff_k * t_ret_start + (1.0 - rec_eff_k) * t_out_step
    t_sa_start = np.where(
        (t_mix_start > ahu_sat_sp) & (ahu_on > 0), ahu_sat_sp, t_mix_start
    )

    dem_k = np.bincount(cfg.vav_ahu_indices, weights=q_unrest_v, minlength=n_k)
    ratio_k = np.where(dem_k > 0.0, np.minimum(1.0, cfg.ahu_max_flows / dem_k), 1.0)
    q_vav = q_unrest_v * ratio_k[cfg.vav_ahu_indices]
    q_ahu_accum = np.minimum(
        cfg.ahu_max_flows,
        np.bincount(cfg.vav_ahu_indices, weights=q_vav, minlength=n_k),
    )
    q_ahu_eff = np.where(ahu_on > 0, q_ahu_accum, 0.0)

    dp_eff_bar = hws_dp_bar if hws_on > 0 else 0.0
    ff_v = np.clip(vav_reheat, 0.0, 1.0) * cfg.vav_reheat_kvs
    ff_sum = float(np.sum(ff_v))
    if ff_sum > 0.0 and dp_eff_bar > 0.0:
        denom_hdr = 1.0 + (ff_sum**2) * cfg.header_resistance
        q_hws_m3s = ff_sum * math.sqrt(dp_eff_bar / denom_hdr) / SEC_PER_HOUR
        q_w_v = q_hws_m3s * (ff_v / ff_sum)
    else:
        q_hws_m3s = 0.0
        q_w_v = np.zeros_like(ff_v)

    t_in_water = hws_t_sp if cfg.is_ashp else t_water_start
    g_air_v = AIR_DENSITY * AIR_CP * q_vav
    c_water_v = WATER_DENSITY * WATER_CP * q_w_v
    t_sa_v = t_sa_start[cfg.vav_ahu_indices]

    base_eff = np.where(
        g_air_v > 0.0,
        np.minimum(1.0, c_water_v / np.maximum(g_air_v, 1.0e-15)),
        0.0,
    )
    gap_v = t_in_water - t_sa_v
    hr_v = cfg.vav_max_discharges - t_sa_v
    eff_v = np.where(
        gap_v <= 0.0,
        base_eff,
        np.where(hr_v <= 0.0, 0.0, np.minimum(base_eff, hr_v / gap_v)),
    )
    vav_reheat_w = eff_v * g_air_v * gap_v
    tot_reheat_w = float(np.sum(vav_reheat_w))
    vav_t_dis_k = t_sa_v + eff_v * gap_v
    vav_c_kink_sat = (
        (vav_reheat > 1.0e-6)
        & (gap_v > 0.0)
        & (hr_v > 0.0)
        & (c_water_v / np.maximum(g_air_v, 1.0e-15) > hr_v / gap_v + 1.0e-6)
    )

    c_water_tot = WATER_DENSITY * WATER_CP * q_hws_m3s
    if c_water_tot <= 0.0:
        t_ret_water = t_return_prev
    else:
        raw_ret = t_in_water - tot_reheat_w / c_water_tot
        ext_air = (
            float(np.min(t_sa_v)) if tot_reheat_w >= 0.0 else float(np.max(t_sa_v))
        )
        lo_w, hi_w = min(t_in_water, ext_air), max(t_in_water, ext_air)
        t_ret_water = min(hi_w, max(lo_w, raw_ret))

    ashp_req_th_w = 0.0
    ashp_unbilled_th_w = 0.0
    boiler_loss_w = 0.0
    if cfg.is_ashp:
        t_water_next = hws_t_sp
        gas_w = 0.0
        if hws_on <= 0 or q_hws_m3s <= 0.0:
            hp_elec_w = 0.0
        else:
            ashp_req_th_w = c_water_tot * max(0.0, hws_t_sp - t_ret_water)
            cop = max(
                1.0,
                min(
                    5.0,
                    cfg.ashp_nominal_cop + ((t_out_reward - 273.15) - 7.0) * 0.05,
                ),
            )
            billed_th_w = min(ashp_req_th_w, cfg.ashp_max_cap_w)
            ashp_unbilled_th_w = max(0.0, ashp_req_th_w - cfg.ashp_max_cap_w)
            hp_elec_w = billed_th_w / cop
    else:
        hp_elec_w = 0.0
        cap_jk = WATER_DENSITY * WATER_CP * cfg.boiler_water_cap_m3
        q_coils = c_water_tot * (t_in_water - t_ret_water)
        boiler_loss_w = compute_boiler_dissipation_w(t_water_start, t_out_step, cfg)
        if cfg.boiler_energy_balance:
            needed = (
                cap_jk * (hws_t_sp - t_water_start) / step_dt
                + q_coils
                + boiler_loss_w
            )
            max_rate = (
                max(q_coils, 0.0)
                + boiler_loss_w
                + cap_jk * cfg.boiler_heating_rate_k_min / 60.0
            )
            gas_w = min(max(needed, 0.0), max_rate)
            t_water_next = (
                t_water_start + (gas_w - q_coils - boiler_loss_w) * step_dt / cap_jk
            )
        else:
            t_water_next = hws_t_sp
            sup_t = max(hws_t_sp, t_ret_water)
            gas_w = max(
                0.0,
                c_water_tot * (sup_t - t_ret_water)
                + compute_boiler_dissipation_w(sup_t, t_out_reward, cfg),
            )

    t_ret_end = _flow_weighted_return_temps(
        cfg.vav_zone_area_weights @ t_zones_end,
        q_unrest_v,
        active_v,
        cfg.vav_ahu_indices,
        n_k,
    )
    t_mix_end = rec_eff_k * t_ret_end + (1.0 - rec_eff_k) * t_out_reward
    t_sa_end = np.where(
        (t_mix_end > ahu_sat_sp) & (ahu_on > 0), ahu_sat_sp, t_mix_end
    )
    ac_elec_w = float(
        np.sum(
            q_ahu_accum
            * AIR_DENSITY
            * AIR_CP
            * np.abs(t_sa_end - t_mix_end)
            / cfg.ahu_cooling_cops
        )
    )
    fan_w = float(np.sum(q_ahu_eff * (2.0 - rec_eff_k) * p_eff_k / cfg.ahu_fan_effs))
    pump_w = q_hws_m3s * (dp_eff_bar * PASCALS_PER_BAR) / cfg.pump_efficiency

    tot_occ = float(np.sum(occ_zones_reward))
    if tot_occ > 0.0:
        # Match protobuf `float32` wire precision of `RewardInfo.zone_air_temperature`.
        tz_proto = t_zones_end.astype(np.float32).astype(np.float64)
        dev = np.maximum(
            0.0,
            np.maximum(c_lo_reward - tz_proto, tz_proto - c_hi_reward),
        )
        w_ref = cfg.prod_dev_ref_k
        sf = np.where(dev <= w_ref, dev / w_ref, 1.0 + ((dev - w_ref) / w_ref) ** 2)
        norm_prod = -float(np.sum(occ_zones_reward * sf)) / tot_occ
    else:
        norm_prod = 0.0

    hr = int(reward_start_ts.hour)
    p_e_c = (
        electricity_energy_cost.WEEKDAY_PRICE_BY_HOUR[hr]
        if is_work_day_flag
        else electricity_energy_cost.WEEKEND_PRICE_BY_HOUR[hr]
    )
    p_e = p_e_c / 100.0 / 1000.0 / 3600.0
    c_e = electricity_energy_cost.CARBON_EMISSION_BY_HOUR[hr] / 1.0e6 / 3600.0
    p_g = (
        natural_gas_energy_cost.GAS_PRICE_BY_MONTH_SOURCE[
            int(reward_start_ts.month) - 1
        ]
        / util_constants.KWH_PER_KFT3_GAS
        / util_constants.JOULES_PER_KWH
    )
    c_g = (
        util_constants.GAS_CO2
        / util_constants.KWH_PER_KFT3_GAS
        / util_constants.JOULES_PER_KWH
    )

    elec_w = fan_w + ac_elec_w + pump_w + abs(hp_elec_w)
    cost_denom = p_e * cfg.max_elec_rate_w + p_g * cfg.max_gas_rate_w
    norm_cost = (p_e * elec_w + p_g * gas_w) / cost_denom if cost_denom > 0.0 else 0.0
    carb_denom = c_e * cfg.max_elec_rate_w + c_g * cfg.max_gas_rate_w
    norm_carb = (c_e * elec_w + c_g * gas_w) / carb_denom if carb_denom > 0.0 else 0.0
    w_sum = cfg.w_prod + cfg.w_cost + cfg.w_carb
    reward = (
        cfg.w_prod * norm_prod - cfg.w_cost * norm_cost - cfg.w_carb * norm_carb
    ) / w_sum

    oa_heat_w_k = (
        q_ahu_eff
        * AIR_DENSITY
        * AIR_CP
        * (1.0 - rec_eff_k)
        * np.maximum(0.0, t_ret_start - t_out_step)
    )
    oa_excess_w_k = (
        q_ahu_eff
        * AIR_DENSITY
        * AIR_CP
        * np.maximum(0.0, cfg.ahu_max_recircs - rec_eff_k)
        * np.maximum(0.0, t_ret_start - t_out_step)
    )

    return {
        "fan_w": fan_w,
        "ac_elec_w": ac_elec_w,
        "pump_w": pump_w,
        "gas_w": gas_w,
        "hp_elec_w": hp_elec_w,
        "elec_w": elec_w,
        "t_water_next": t_water_next,
        "t_ret_water": t_ret_water,
        "agent_reward": reward,
        "norm_prod": norm_prod,
        "norm_cost": norm_cost,
        "norm_carb": norm_carb,
        "tot_reheat_w": tot_reheat_w,
        "ashp_req_th_w": ashp_req_th_w,
        "ashp_unbilled_th_w": ashp_unbilled_th_w,
        "boiler_loss_w": boiler_loss_w,
        "q_hws_m3s": q_hws_m3s,
        "vav_t_dis_k": vav_t_dis_k,
        "vav_q_air": q_vav,
        "vav_reheat_w": vav_reheat_w,
        "vav_c_kink_sat": vav_c_kink_sat,
        "ahu_oa_heat_w": oa_heat_w_k,
        "ahu_oa_excess_w": oa_excess_w_k,
    }


def compute_nmbe_cvrmse(
    pred: np.ndarray,
    actual: np.ndarray,
) -> dict[str, float]:
    """Compute ASHRAE Guideline 14 NMBE (%), CV(RMSE) (%), and max abs error.

    Args:
        pred: Predicted 1-D series.
        actual: Ground-truth 1-D series of equal length.

    Returns:
        Dictionary with `nmbe_pct`, `cv_rmse_pct`, `max_abs_err`, `mean_actual`,
        `sum_pred`, and `sum_actual`.
    """
    diff = pred - actual
    max_abs = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
    mean_act = float(np.mean(actual)) if actual.size > 0 else 0.0
    sum_pred = float(np.sum(pred))
    sum_act = float(np.sum(actual))
    if abs(mean_act) < 1.0e-12:
        nmbe = 0.0 if max_abs < 1.0e-9 else float("inf")
        cv_rmse = 0.0 if max_abs < 1.0e-9 else float("inf")
    else:
        nmbe = float(np.mean(diff) / mean_act * 100.0)
        rmse = float(np.sqrt(np.mean(diff * diff)))
        cv_rmse = float(rmse / abs(mean_act) * 100.0)
    return {
        "nmbe_pct": nmbe,
        "cv_rmse_pct": cv_rmse,
        "max_abs_err": max_abs,
        "mean_actual": mean_act,
        "sum_pred": sum_pred,
        "sum_actual": sum_act,
    }
