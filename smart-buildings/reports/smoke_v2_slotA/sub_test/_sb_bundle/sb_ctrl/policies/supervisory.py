"""Branch A: Physics-exact, topology-invariant supervisory HVAC controller.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sb_ctrl.topology import BuildingTopologyParser

AIR_RHO_CP = 1.2 * 1006.0
WATER_RHO_CP = 1000.0 * 4180.0
MAX_DISCHARGE_AIR_K = 308.15
VAV_REHEAT_KV_SI = 0.108 / 3600.0
MIN_DAMPER = 0.10
MIN_STATIC_PRESSURE_PA = 200.0
DESIGN_STATIC_PRESSURE_PA = 2000.0
ECON_K_PER_PA = 3.5 / (0.9 * AIR_RHO_CP)
PRODUCTIVITY_KNEE_K = 5.0

# Exact TOU electricity & hourly grid carbon schedules (`electricity_energy_cost.py`)
WEEKDAY_PRICE_USD_KWH: tuple[float, ...] = tuple(
    c / 100.0
    for c in (
        16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
        18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
        20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
        16.0, 16.0, 16.0, 16.0, 16.0,
    )
)
WEEKEND_PRICE_USD_KWH: tuple[float, ...] = (0.16,) * 24
ELEC_CARBON_KG_KWH: tuple[float, ...] = tuple(
    v / 1000.0
    for v in (
        88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
        89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
        102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
        93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
    )
)


GAS_MEAN_PRICE_USD_KWH: float = 7.55 / 293.07107
GAS_CARBON_KG_KWH: float = 53.12 / 293.07107
MAX_ELEC_KW_PER_AHU: float = 80.0
MAX_GAS_KW_PER_AHU: float = 205.0


def exact_marginal_weights(cont_hour: float, dow: int, n_ahus: int) -> tuple[float, float]:
    """Approximate fixed-denominator step-reward sensitivity `(lam_elec, lam_rht)` per W per AHU.

    Retained for backward compatibility with v3/v4; v5 uses `exact_combined_marginal_weights` (m1).
    """
    h_idx = int(cont_hour) % 24
    price = WEEKDAY_PRICE_USD_KWH[h_idx] if dow < 5 else WEEKEND_PRICE_USD_KWH[h_idx]
    carb = ELEC_CARBON_KG_KWH[h_idx]
    k = max(1, n_ahus)
    lam_elec = (0.2 * (price / 21.45) + 0.2 * (carb / 45.1)) / (1000.0 * k)
    lam_rht = 1.31e-6 / k
    return lam_elec, lam_rht


def exact_combined_marginal_weights(
    cont_hour: float, dow: int, n_ahus: int, *, is_holiday: bool = False
) -> tuple[float, float]:
    """Exact combined-denominator reward sensitivity `(lam_elec, lam_gas)` per W per AHU (m1)."""
    h_idx = int(cont_hour) % 24
    p_e = WEEKEND_PRICE_USD_KWH[h_idx] if (dow >= 5 or is_holiday) else WEEKDAY_PRICE_USD_KWH[h_idx]
    c_e = ELEC_CARBON_KG_KWH[h_idx]
    p_g = GAS_MEAN_PRICE_USD_KWH
    c_g = GAS_CARBON_KG_KWH
    denom_cost_kw = MAX_ELEC_KW_PER_AHU * p_e + MAX_GAS_KW_PER_AHU * p_g
    denom_carb_kw = MAX_ELEC_KW_PER_AHU * c_e + MAX_GAS_KW_PER_AHU * c_g
    k = max(1, n_ahus)
    lam_elec = (0.2 * (p_e / denom_cost_kw) + 0.2 * (c_e / denom_carb_kw)) / (1000.0 * k)
    lam_gas = (0.2 * (p_g / denom_cost_kw) + 0.2 * (c_g / denom_carb_kw)) / (1000.0 * k)
    return lam_elec, lam_gas


class PhysicsSupervisoryPolicy:
    """Decoupled, coil-coupled, occupancy- and boiler-aware supervisory controller."""

    name = "supervisory_v1"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        cold_floor_thresh_k: float = 278.15,
        pre_cool_bias_k: float = 0.5,
        damper_cool_full_k: float = 1.5,
        ahu_cool_full_k: float = 4.0,
    ) -> None:
        self.p = BuildingTopologyParser(building_meta_data, action_spec)
        self.cold_floor_thresh_k = cold_floor_thresh_k
        self.pre_cool_bias_k = pre_cool_bias_k
        self.damper_cool_full_k = damper_cool_full_k
        self.ahu_cool_full_k = ahu_cool_full_k
        self._last_t_out: float | None = None

    def _marginal_slope(self, err: float) -> float:
        if err <= 0.0:
            return 0.0
        if err <= PRODUCTIVITY_KNEE_K:
            return 1.0
        return 1.0 + 2.0 * (err - PRODUCTIVITY_KNEE_K) / PRODUCTIVITY_KNEE_K

    def _max_heating_airflow(
        self, t_sa_est: float, t_hw_est: float, dp_bar: float, q_vav_max: float
    ) -> float:
        """Exact coil-coupled airflow limit keeping discharge temp >= 308.15 K (or >= T_z)."""
        if t_sa_est >= MAX_DISCHARGE_AIR_K - 0.5:
            return q_vav_max
        if t_hw_est <= t_sa_est + 1.0:
            return MIN_DAMPER * q_vav_max * math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
        cw = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.5))
        ca_star = cw * (t_hw_est - t_sa_est) / (MAX_DISCHARGE_AIR_K - t_sa_est)
        q_star = ca_star / AIR_RHO_CP
        return min(q_vav_max, max(0.05, 0.92 * q_star))

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        p = self.p
        s_obs = p.sanitize_obs(obs)
        cont_hour, dow, cm_now, cm_soon, _num_occ = p.decode_time(s_obs)
        hours_to_comfort = p.hours_to_next_comfort(cont_hour, dow, cm_now)

        c_lo, c_hi = p.comfort_temp_window
        e_lo, e_hi = p.eco_temp_window

        # Aggregate outdoor temp across AHUs
        oat_vals = [
            p.denorm(s_obs, ahu.obs_oat_idx, 290.0)
            for ahu in p.ahus
            if ahu.obs_oat_idx is not None
        ]
        t_out = float(np.mean(oat_vals)) if oat_vals else (self._last_t_out or 290.0)
        self._last_t_out = t_out

        cold_frac = float(np.clip((self.cold_floor_thresh_k - t_out) / 25.0, 0.0, 1.0))
        hot_frac = float(np.clip((t_out - 299.15) / 15.0, 0.0, 1.0))

        # Adaptive overnight/weekend thermal floors & pre-conditioning ramp
        night_lo = max(e_lo, c_lo - 4.0 + 3.0 * cold_frac)
        night_hi = min(e_hi, c_hi + 2.0 - 1.5 * hot_frac)
        precond_lead_h = max(1.0, 1.0 + 2.5 * cold_frac + 1.0 * hot_frac)

        # Target band computation
        if cm_now:
            base_lo, base_hi = c_lo, c_hi
            # Gentle TOU/carbon pre-cooling bias inside comfort band before noon on hot days
            if cont_hour < 12.0 and t_out > 296.0 and self.pre_cool_bias_k > 0.0:
                base_hi = max(base_lo + 1.0, base_hi - self.pre_cool_bias_k)
        elif cm_soon or hours_to_comfort <= precond_lead_h:
            ramp = 1.0 - float(np.clip(hours_to_comfort / precond_lead_h, 0.0, 1.0))
            base_lo = night_lo + ramp * (c_lo + 0.15 - night_lo)
            base_hi = night_hi - ramp * (night_hi - (c_hi - 0.25))
        else:
            base_lo, base_hi = night_lo, night_hi

        continuous = np.zeros(p.n_continuous, dtype=np.float32)
        discrete = np.zeros(p.n_discrete, dtype=np.int32)

        t_hw_sensor = p.denorm(s_obs, p.obs_hws_temp_idx, 330.0)

        # First pass: inspect global heating demand to choose HWS target dP & T_hw
        all_heat_errs: list[float] = []
        all_temps: list[float] = []
        zone_targets: dict[str, tuple[float, float, float]] = {}

        for ahu in p.ahus:
            for z in ahu.zones:
                tz = p.denorm(s_obs, z.obs_temp_idx, 294.0)
                if cm_now:
                    zlo, zhi = p.zone_band(s_obs, z, base_lo, base_hi)
                    if cont_hour < 12.0 and t_out > 296.0:
                        zhi = max(zlo + 1.0, zhi - self.pre_cool_bias_k)
                else:
                    zlo, zhi = base_lo, base_hi
                zone_targets[z.vav_id] = (tz, zlo, zhi)
                all_temps.append(tz)
                all_heat_errs.append(max(0.0, zlo - tz))

        max_global_heat = max(all_heat_errs) if all_heat_errs else 0.0
        mean_global_heat = float(np.mean(all_heat_errs)) if all_heat_errs else 0.0
        min_zone_temp = min(all_temps) if all_temps else 294.0

        any_heating = max_global_heat > 0.02
        cold_regime = t_out < 287.15
        upcoming_boiler_charge = (
            (not cm_now)
            and (hours_to_comfort <= 1.45)
            and (cold_regime or min_zone_temp < c_lo + 1.0)
        )

        if any_heating:
            dp_cmd_bar = float(np.clip(4.0 + 16.0 * max(max_global_heat / 2.0, mean_global_heat / 0.8), 4.0, 20.0))
            t_hw_target = float(np.clip(322.0 + 28.0 * max(max_global_heat / 2.5, mean_global_heat / 0.8), 322.0, 350.0))
            if cold_regime:
                t_hw_target = max(t_hw_target, 342.0)
            discrete[p.water_discrete_idx] = 1
        else:
            dp_cmd_bar = p.water_dp_range.min_native
            discrete[p.water_discrete_idx] = 0
            if upcoming_boiler_charge:
                t_hw_target = 348.0 if cold_regime else 338.0
            elif cold_regime and cm_now:
                t_hw_target = 335.0
            else:
                t_hw_target = p.water_temp_range.min_native

        if p.water_temp_idx is not None:
            continuous[p.water_temp_idx] = np.float32(p.water_temp_range.to_normalized(t_hw_target))
        if p.water_pressure_idx is not None:
            continuous[p.water_pressure_idx] = np.float32(p.water_dp_range.to_normalized(dp_cmd_bar))

        t_hw_eff = max(t_hw_sensor, 310.0)

        # Second pass: per-AHU & per-VAV decoupled control
        for ahu in p.ahus:
            if not ahu.zones:
                continue

            z_states: list[tuple[Any, float, float, float, float, float]] = []
            for z in ahu.zones:
                tz, zlo, zhi = zone_targets[z.vav_id]
                h_err = max(0.0, zlo - tz)
                c_err = max(0.0, tz - zhi)
                z_states.append((z, tz, zlo, zhi, h_err, c_err))

            max_h = max(s[4] for s in z_states)
            max_c = max(s[5] for s in z_states)

            # Idle AHU completely if every zone is strictly within target band
            if max_h <= 0.01 and max_c <= 0.01:
                discrete[ahu.act_discrete_idx] = 0
                continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.min_norm)
                if ahu.act_pressure_idx is not None:
                    continuous[ahu.act_pressure_idx] = np.float32(ahu.pressure_range.min_norm)
                if ahu.act_recirc_idx is not None:
                    continuous[ahu.act_recirc_idx] = np.float32(ahu.recirc_range.max_norm)
                for z, *_ in z_states:
                    if z.act_damper_idx is not None:
                        continuous[z.act_damper_idx] = np.float32(p.damper_range.min_norm)
                    if z.act_reheat_idx is not None:
                        continuous[z.act_reheat_idx] = np.float32(p.reheat_range.min_norm)
                continue

            discrete[ahu.act_discrete_idx] = 1
            t_ret = float(
                sum(s[1] * s[0].area_share_ahu for s in z_states)
            )
            t_mixed_cap = 0.70 * t_ret + 0.30 * t_out

            # Risk-weighted cooling & heating errors
            cool_num = sum(s[5] * self._marginal_slope(s[5]) for s in z_states if s[5] > 0.0)
            cool_den = sum(self._marginal_slope(s[5]) for s in z_states if s[5] > 0.0)
            risk_cool = (cool_num / cool_den) if cool_den > 0.0 else 0.0
            eff_cool = 0.65 * max_c + 0.35 * risk_cool

            heat_num = sum(s[4] * self._marginal_slope(s[4]) for s in z_states if s[4] > 0.0)
            heat_den = sum(self._marginal_slope(s[4]) for s in z_states if s[4] > 0.0)
            risk_heat = (heat_num / heat_den) if heat_den > 0.0 else 0.0
            eff_heat = 0.70 * max_h + 0.30 * risk_heat

            if max_c > 0.01:
                # Cooling or mixed-load AHU
                sat_target = t_ret - (2.0 + 10.0 * min(1.0, eff_cool / 2.5))
                if max_h > 0.2 and max_c < 2.5:
                    # Mixed-load guard: avoid extreme over-cooling that starves cold sibling zones
                    sat_target = max(sat_target, t_ret - 8.0)
                sat_target = float(np.clip(sat_target, ahu.sat_range.min_native, ahu.sat_range.max_native))
                t_sa_est = min(t_mixed_cap, sat_target)
            else:
                # Pure heating AHU: keep cooling coil off
                sat_target = ahu.sat_range.max_native
                t_sa_est = t_mixed_cap

            continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.to_normalized(sat_target))

            # Determine AHU static pressure (Pa)
            # First compute cooling static pressure demand
            if max_c > 0.01:
                cool_p_frac = max(0.0, (eff_cool - 0.8) / max(0.5, self.ahu_cool_full_k - 0.8))
                p_cool_pa = MIN_STATIC_PRESSURE_PA + cool_p_frac * (
                    min(DESIGN_STATIC_PRESSURE_PA, ahu.pressure_range.max_native) - MIN_STATIC_PRESSURE_PA
                )
            else:
                p_cool_pa = MIN_STATIC_PRESSURE_PA

            # Heating static pressure demand: ONLY raise above 200 Pa if damper saturates AND Q_vav* allows it
            p_heat_pa = MIN_STATIC_PRESSURE_PA
            if max_h > 0.02:
                q_max_vav = max(
                    (p.denorm(s_obs, s[0].obs_flow_sp_idx, 2.0) for s in z_states if s[4] > 0.02),
                    default=2.0,
                )
                q_star = self._max_heating_airflow(t_sa_est, t_hw_eff, dp_cmd_bar, q_max_vav)
                q_at_200 = q_max_vav * math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
                if eff_heat > 1.5 and q_star > q_at_200 * 1.05:
                    desired_q = min(q_star, q_at_200 + (q_star - q_at_200) * min(1.0, (eff_heat - 1.5) / 3.0))
                    p_heat_pa = DESIGN_STATIC_PRESSURE_PA * (desired_q / max(q_max_vav, 0.1)) ** 2

            p_ahu_pa = float(
                np.clip(
                    max(p_cool_pa, p_heat_pa),
                    MIN_STATIC_PRESSURE_PA,
                    ahu.pressure_range.max_native,
                )
            )
            if ahu.act_pressure_idx is not None:
                continuous[ahu.act_pressure_idx] = np.float32(ahu.pressure_range.to_normalized(p_ahu_pa))

            # Economizer recirculation (only when cooling & outside air beats breakeven)
            recirc_cmd = 1.0
            if max_c > 0.01 and t_out < t_ret:
                breakeven_k = p_ahu_pa * ECON_K_PER_PA
                if (t_ret - t_out) > breakeven_k:
                    econ_target = max(sat_target, base_lo)
                    if t_ret > econ_target and (t_ret - t_out) > 1e-3:
                        f_oa = (t_ret - econ_target) / (t_ret - t_out)
                        recirc_cmd = float(np.clip(1.0 - f_oa, 0.0, 1.0))
            if ahu.act_recirc_idx is not None:
                continuous[ahu.act_recirc_idx] = np.float32(ahu.recirc_range.to_normalized(recirc_cmd))

            # Per-VAV dampers & coil-coupled reheat valves
            sqrt_p_ratio = math.sqrt(p_ahu_pa / DESIGN_STATIC_PRESSURE_PA)
            for z, tz, zlo, zhi, h_err, c_err in z_states:
                q_max_z = p.denorm(s_obs, z.obs_flow_sp_idx, 2.0)
                q_full_damper = max(1e-3, q_max_z * sqrt_p_ratio)

                if c_err > 0.0:
                    # Cooling zone: proportional damper, strictly zero reheat (M1)
                    damper_cmd = float(np.clip(MIN_DAMPER + (1.0 - MIN_DAMPER) * (c_err / self.damper_cool_full_k), MIN_DAMPER, 1.0))
                    reheat_cmd = 0.0
                elif h_err > 0.02:
                    # Heating zone: enforce Q_vav <= Q_vav* (B2) so discharge never cools the zone
                    q_star_z = self._max_heating_airflow(t_sa_est, t_hw_eff, dp_cmd_bar, q_max_z)
                    max_safe_damper = float(np.clip(q_star_z / q_full_damper, MIN_DAMPER, 1.0))
                    # Modulate reheat valve smoothly for tiny deficits at min damper; ramp damper up to safe limit for larger deficits
                    if h_err <= 0.6:
                        damper_cmd = MIN_DAMPER
                        reheat_cmd = float(np.clip(h_err / 0.6, 0.0, 1.0))
                    else:
                        heat_ramp = min(1.0, (h_err - 0.6) / 2.5)
                        damper_cmd = float(np.clip(MIN_DAMPER + heat_ramp * (max_safe_damper - MIN_DAMPER), MIN_DAMPER, max_safe_damper))
                        reheat_cmd = 1.0
                else:
                    # In-band zone: ventilation floor, zero reheat
                    damper_cmd = MIN_DAMPER
                    reheat_cmd = 0.0

                if z.act_damper_idx is not None:
                    continuous[z.act_damper_idx] = np.float32(p.damper_range.to_normalized(damper_cmd))
                if z.act_reheat_idx is not None:
                    continuous[z.act_reheat_idx] = np.float32(p.reheat_range.to_normalized(reheat_cmd))

        return {"continuous_action": continuous, "discrete_action": discrete}


class DelayCompensatedSupervisoryPolicy:
    """Exact 1-step delay-compensated 2R2C physics-optimal supervisory controller."""

    name = "supervisory_v2"
    _sat_grid_base: tuple[float, ...] = (285.0, 287.5, 290.0, 292.5, 295.0)
    _p_cool_grid_base: tuple[float, ...] = (200.0, 500.0, 1000.0, 2000.0)
    _p_heat_grid_base: tuple[float, ...] = (200.0, 400.0, 800.0, 1400.0, 2000.0)
    _boiler_reset_floor_k: float = 318.0
    _precharge_lead_h: float = 1.5

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        comfort_margin_k: float = 0.20,
        pre_cool_bias_k: float = 0.35,
        freeze_guard_oat_k: float = 263.15,
        freeze_guard_drop_k: float = 6.0,
        elec_weight_scale: float = 1.0,
        gas_weight_scale: float = 1.0,
        precond_base_h: float = 0.75,
        precond_cold_extra_h: float = 2.5,
        precond_hot_extra_h: float = 1.0,
        calibrated_observer: bool = False,
        default_tau_h: float = 4.0,
        mass_g_per_m2: float = 10.0,
        vent_debt_weight: float = 0.0,
        include_pump_power: bool = False,
        observer_beta_mass: float = 0.08,
        disable_occ_shutoff: bool = False,
    ) -> None:
        from sb_ctrl.observer import ZoneThermalObserver, _build_vec_reader

        self.p = BuildingTopologyParser(building_meta_data, action_spec)
        self.observer = ZoneThermalObserver(
            self.p,
            beta_mass=observer_beta_mass,
            calibrated_mode=calibrated_observer,
            default_tau_h=default_tau_h,
            mass_g_per_m2=mass_g_per_m2,
        )
        self.disable_occ_shutoff = bool(disable_occ_shutoff)
        self.comfort_margin_k = comfort_margin_k
        self.pre_cool_bias_k = pre_cool_bias_k
        self.freeze_guard_oat_k = freeze_guard_oat_k
        self.freeze_guard_drop_k = freeze_guard_drop_k
        self.elec_weight_scale = elec_weight_scale
        self.gas_weight_scale = gas_weight_scale
        self.precond_base_h = precond_base_h
        self.precond_cold_extra_h = precond_cold_extra_h
        self.precond_hot_extra_h = precond_hot_extra_h
        self.vent_debt_weight = float(vent_debt_weight)
        self.include_pump_power = bool(include_pump_power)

        # Precompute vectorized setpoint readers, action scatter indices, & AHU grids
        p = self.p
        self._hsp_pos, self._hsp_obs, self._hsp_mean, self._hsp_std = _build_vec_reader(
            p, [z.obs_heat_sp_idx for z in p.zones], p.comfort_temp_window[0]
        )
        self._csp_pos, self._csp_obs, self._csp_mean, self._csp_std = _build_vec_reader(
            p, [z.obs_cool_sp_idx for z in p.zones], p.comfort_temp_window[1]
        )

        dmp_pairs = [(i, z.act_damper_idx) for i, z in enumerate(p.zones) if z.act_damper_idx is not None]
        self._act_dmp_pos = np.array([x[0] for x in dmp_pairs], dtype=np.intp)
        self._act_dmp_idx = np.array([x[1] for x in dmp_pairs], dtype=np.intp)
        rht_pairs = [(i, z.act_reheat_idx) for i, z in enumerate(p.zones) if z.act_reheat_idx is not None]
        self._act_rht_pos = np.array([x[0] for x in rht_pairs], dtype=np.intp)
        self._act_rht_idx = np.array([x[1] for x in rht_pairs], dtype=np.intp)

        self._ahu_area_weights: list[np.ndarray] = []
        self._ahu_cool_sats: list[np.ndarray] = []
        self._ahu_cool_ps: list[np.ndarray] = []
        self._ahu_heat_ps: list[np.ndarray] = []
        for ahu in p.ahus:
            self._ahu_area_weights.append(np.array([z.area_share_ahu for z in ahu.zones], dtype=np.float64))
            p_max = ahu.pressure_range.max_native
            s_min, s_max = ahu.sat_range.min_native, ahu.sat_range.max_native
            sats = np.array(
                sorted({float(np.clip(sv, s_min, s_max)) for sv in self._sat_grid_base}),
                dtype=np.float64,
            )
            p_c = np.array(
                sorted({float(np.clip(pv, MIN_STATIC_PRESSURE_PA, p_max)) for pv in self._p_cool_grid_base}),
                dtype=np.float64,
            )
            p_h = np.array(
                sorted({float(np.clip(pv, MIN_STATIC_PRESSURE_PA, p_max)) for pv in self._p_heat_grid_base}),
                dtype=np.float64,
            )
            self._ahu_cool_sats.append(np.repeat(sats, p_c.size))
            self._ahu_cool_ps.append(np.tile(p_c, sats.size))
            self._ahu_heat_ps.append(p_h)

    def _step_energy_weights(self, cont_hour: float, dow: int, n_ahus: int) -> tuple[float, float]:
        tou_mult = 1.35 if (dow < 5 and 14.0 <= cont_hour < 20.0) else (0.85 if (cont_hour < 7.0 or cont_hour >= 22.0) else 1.0)
        lam_elec = self.elec_weight_scale * (2.8e-6 / max(1, n_ahus)) * tou_mult
        lam_gas = self.gas_weight_scale * (0.85e-6 / max(1, n_ahus))
        return lam_elec, lam_gas

    def _step_energy_weights_for_state(
        self, cont_hour: float, dow: int, n_ahus: int, st: Any
    ) -> tuple[float, float]:
        return self._step_energy_weights(cont_hour, dow, n_ahus)

    def _freeze_guard_drop(self, st: Any, t_out: float) -> tuple[bool, float]:
        return (t_out < self.freeze_guard_oat_k), self.freeze_guard_drop_k

    def _effective_margin_and_cool_bias(self, cont_hour: float, dow: int, t_out: float) -> tuple[float, float]:
        cool_bias = self.pre_cool_bias_k if (cont_hour < 13.0 and t_out > 298.15) else 0.0
        return self.comfort_margin_k, cool_bias

    def _compute_precond_window(
        self, st: Any, c_lo: float, c_hi: float, cold_frac: float, hot_frac: float
    ) -> tuple[float, float]:
        precond_lead_h = self.precond_base_h + self.precond_cold_extra_h * cold_frac + self.precond_hot_extra_h * hot_frac
        return precond_lead_h, self._precharge_lead_h

    def _precond_profile(
        self, ramp: float, max_cold_def: float, max_hot_def: float, c_lo: float, c_hi: float, cold_frac: float, hot_frac: float
    ) -> tuple[float, float, float]:
        zlo_p = c_lo - (1.0 - ramp) * (2.5 + 2.5 * cold_frac)
        zhi_p = c_hi + (1.0 - ramp) * (2.0 + 1.5 * hot_frac)
        return zlo_p, zhi_p, 0.25 + 0.75 * ramp

    def reset(self) -> None:
        self.observer.reset()

    def _solve_ahu_candidates(
        self,
        *,
        ahu_idx: int,
        t_free_k: np.ndarray,
        d_k: np.ndarray,
        q_max_k: np.ndarray,
        zlo_k: np.ndarray,
        zhi_k: np.ndarray,
        zlo_t_k: np.ndarray,
        zhi_t_k: np.ndarray,
        t_ret: float,
        t_out: float,
        c_lo: float,
        hws_on: int,
        t_hw_eff: float,
        dp_bar: float,
        ahu_max_flow: float,
        sat_min: float,
        sat_max: float,
        regret_scale: float,
        lam_elec: float,
        lam_gas: float,
    ) -> tuple[int, float, float, float, np.ndarray, np.ndarray]:
        """Vectorized batch evaluation of OFF + Heating-P + Cooling/Mixed (SAT, P) candidates."""
        need_cool = bool(np.any(t_free_k > zhi_k - 0.05))
        need_heat = bool(np.any(t_free_k < zlo_k + 0.05)) and (hws_on != 0)
        if not need_cool and not need_heat:
            return (
                0,
                float(sat_min),
                0.0,
                1.0,
                np.full(t_free_k.size, MIN_DAMPER, dtype=np.float64),
                np.zeros(t_free_k.size, dtype=np.float64),
            )

        sats_parts = [np.array([sat_min], dtype=np.float64)]
        ps_parts = [np.array([0.0], dtype=np.float64)]
        on_parts = [np.array([0], dtype=np.int32)]
        rec_parts = [np.array([1.0], dtype=np.float64)]
        tsa_parts = [np.array([t_ret], dtype=np.float64)]
        tmix_parts = [np.array([t_ret], dtype=np.float64)]

        if need_cool:
            sat_c = self._ahu_cool_sats[ahu_idx]
            p_c = self._ahu_cool_ps[ahu_idx]
            nc = sat_c.size
            if t_out < t_ret and (t_ret - t_out) > 1e-3:
                econ_tgt = np.maximum(sat_c, c_lo - 1.0)
                mask = ((t_ret - t_out) > p_c * ECON_K_PER_PA) & (t_ret > econ_tgt)
                f_oa = np.clip((t_ret - econ_tgt) / max(t_ret - t_out, 1e-3), 0.30, 1.0)
                rec_c = np.where(mask, np.clip(1.0 - f_oa, 0.0, 1.0), 1.0)
            else:
                rec_c = np.ones(nc, dtype=np.float64)
            rec_eff_c = np.minimum(rec_c, 0.70)
            tmix_c = rec_eff_c * t_ret + (1.0 - rec_eff_c) * t_out
            tsa_c = np.minimum(tmix_c, sat_c)
            sats_parts.append(sat_c)
            ps_parts.append(p_c)
            on_parts.append(np.ones(nc, dtype=np.int32))
            rec_parts.append(rec_c)
            tsa_parts.append(tsa_c)
            tmix_parts.append(tmix_c)

        if need_heat:
            p_h = self._ahu_heat_ps[ahu_idx]
            nh = p_h.size
            tmix_h = 0.70 * t_ret + 0.30 * t_out
            tsa_h = min(tmix_h, sat_max)
            sats_parts.append(np.full(nh, sat_max, dtype=np.float64))
            ps_parts.append(p_h)
            on_parts.append(np.ones(nh, dtype=np.int32))
            rec_parts.append(np.ones(nh, dtype=np.float64))
            tsa_parts.append(np.full(nh, tsa_h, dtype=np.float64))
            tmix_parts.append(np.full(nh, tmix_h, dtype=np.float64))

        cands_ahu_on = np.concatenate(on_parts)
        cands_sat = np.concatenate(sats_parts)
        cands_p = np.concatenate(ps_parts)
        cands_rec_cmd = np.concatenate(rec_parts)
        cands_tsa = np.concatenate(tsa_parts)
        cands_tmix = np.concatenate(tmix_parts)

        ahu_on_arr = cands_ahu_on[:, None]
        t_sa_arr = cands_tsa[:, None]
        p_arr = cands_p[:, None]
        rec_eff_arr = np.minimum(cands_rec_cmd, 0.70)[:, None]
        t_mix_arr = cands_tmix[:, None]

        tf = t_free_k[None, :]
        dk = d_k[None, :]
        qm = q_max_k[None, :]
        zlo_b = zlo_k[None, :]
        zhi_b = zhi_k[None, :]
        zlo_t = zlo_t_k[None, :]
        zhi_t = zhi_t_k[None, :]

        p_eff = np.maximum(p_arr, MIN_STATIC_PRESSURE_PA)
        g_full = AIR_RHO_CP * qm * np.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
        g_min = MIN_DAMPER * g_full

        cool_mask = (tf > zhi_t) & (t_sa_arr < (zhi_t - 0.1))
        d_cool = np.clip(
            dk * (tf - zhi_t) / np.maximum((zhi_t - t_sa_arr) * g_full, 1e-6),
            MIN_DAMPER,
            1.0,
        )

        t_vent = (dk * tf + g_min * t_sa_arr) / np.maximum(dk + g_min, 1e-6)
        heat_mask = (~cool_mask) & (hws_on != 0) & (t_vent < zlo_t) & (t_hw_eff > t_sa_arr + 1.0)

        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.1))
        q_net_req = dk * (zlo_t - tf)
        g_peak = cw_max * np.maximum(0.0, t_hw_eff - t_sa_arr) / np.maximum(0.5, MAX_DISCHARGE_AIR_K - t_sa_arr)
        denom_35 = MAX_DISCHARGE_AIR_K - zlo_t
        g_req_35 = np.where(denom_35 > 0.5, np.maximum(g_min, q_net_req / np.maximum(denom_35, 0.5)), g_min)
        g_heat = np.minimum(g_full, np.maximum(g_min, np.minimum(g_req_35, 0.98 * g_peak)))
        d_heat = np.clip(g_heat / np.maximum(g_full, 1e-6), MIN_DAMPER, 1.0)
        q_rht_req = np.maximum(0.0, q_net_req + g_heat * (zlo_t - t_sa_arr))
        r_heat = np.clip(q_rht_req / np.maximum(cw_max * np.maximum(1.0, t_hw_eff - t_sa_arr), 1e-6), 0.0, 1.0)

        damper_mat = np.where(cool_mask, d_cool, np.where(heat_mask, d_heat, MIN_DAMPER))
        reheat_mat = np.where(heat_mask, r_heat, 0.0)
        damper_mat[0, :] = MIN_DAMPER
        reheat_mat[0, :] = 0.0

        q_unrest = damper_mat * qm * np.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
        q_sum = np.sum(q_unrest, axis=1, keepdims=True)
        cap = max(float(ahu_max_flow), 1e-3)
        flow_ratio = np.minimum(1.0, cap / np.maximum(q_sum, 1e-9))
        q_actual = np.where(ahu_on_arr == 1, q_unrest * flow_ratio, 0.0)
        q_tot_air = np.where(cands_ahu_on == 1, np.minimum(cap, q_sum[:, 0]), 0.0)
        g_air = AIR_RHO_CP * q_actual

        if hws_on != 0 and dp_bar > 0.0:
            gap = np.maximum(0.0, t_hw_eff - t_sa_arr)
            headroom = np.maximum(0.0, MAX_DISCHARGE_AIR_K - t_sa_arr)
            cw = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.0)) * reheat_mat
            eff = np.where(
                (ahu_on_arr == 1) & (gap > 1e-6) & (headroom > 0.0),
                np.minimum(1.0, np.minimum(cw / np.maximum(g_air, 1e-6), headroom / np.maximum(gap, 1e-6))),
                0.0,
            )
            q_rht = eff * g_air * gap
            if self.include_pump_power:
                p_pump = np.where(
                    cands_ahu_on == 1,
                    (np.sum(cw, axis=1) / WATER_RHO_CP) * (dp_bar * 1.0e5) / 0.98,
                    0.0,
                )
            else:
                p_pump = 0.0
        else:
            q_rht = np.zeros_like(g_air)
            p_pump = 0.0

        t_pred = (dk * tf + g_air * t_sa_arr + q_rht) / np.maximum(dk + g_air, 1e-6)
        p_fan = np.where(
            cands_ahu_on == 1,
            q_tot_air * (1.0 + (1.0 - rec_eff_arr[:, 0])) * p_eff[:, 0] / 0.9,
            0.0,
        )
        p_ac = np.where(
            cands_ahu_on == 1,
            q_tot_air * AIR_RHO_CP * np.maximum(0.0, t_mix_arr[:, 0] - t_sa_arr[:, 0]) / 3.5,
            0.0,
        )

        dev = np.maximum(0.0, np.maximum(zlo_b - t_pred, t_pred - zhi_b))
        regret = np.where(
            dev <= PRODUCTIVITY_KNEE_K,
            dev / PRODUCTIVITY_KNEE_K,
            1.0 + ((dev - PRODUCTIVITY_KNEE_K) / PRODUCTIVITY_KNEE_K) ** 2,
        )
        q_vent_debt = 0.0
        if self.vent_debt_weight > 0.0 and t_out < (c_lo - 2.0):
            inband_cold_vent = (ahu_on_arr == 1) & (reheat_mat < 0.01) & (tf < (zhi_b - 0.5)) & (t_sa_arr < tf)
            q_vent_debt = self.vent_debt_weight * np.sum(
                np.where(inband_cold_vent, g_air * np.maximum(0.0, tf - t_sa_arr), 0.0),
                axis=1,
            )
        losses = (
            regret_scale * np.sum(regret, axis=1)
            + lam_elec * (p_fan + p_ac + p_pump)
            + lam_gas * (np.sum(q_rht, axis=1) + q_vent_debt)
        )

        best_idx = int(np.argmin(losses))
        return (
            int(cands_ahu_on[best_idx]),
            float(cands_sat[best_idx]),
            float(cands_p[best_idx]),
            float(cands_rec_cmd[best_idx]),
            damper_mat[best_idx],
            reheat_mat[best_idx],
        )

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        p = self.p
        s_obs = p.sanitize_obs(obs)
        cont_hour, dow, cm_now, _cm_soon, num_occ = p.decode_time(s_obs)
        hours_to_comfort = p.hours_to_next_comfort(cont_hour, dow, cm_now)

        st = self.observer.update(s_obs, cont_hour, dow, cm_now, num_occ)
        c_lo, c_hi = p.comfort_temp_window
        e_lo, e_hi = p.eco_temp_window

        n_zones = len(p.zones)
        n_ahus = len(p.ahus)
        continuous = np.zeros(p.n_continuous, dtype=np.float32)
        discrete = np.zeros(p.n_discrete, dtype=np.int32)

        ahu_on_arr = np.zeros(n_ahus, dtype=np.int32)
        t_sa_est_arr = np.full(n_ahus, st.t_out, dtype=np.float64)
        p_cmd_arr = np.zeros(n_ahus, dtype=np.float64)
        damper_all = np.full(n_zones, MIN_DAMPER, dtype=np.float64)
        reheat_all = np.zeros(n_zones, dtype=np.float64)

        t_out = st.t_out
        cold_frac = float(np.clip((283.15 - t_out) / 30.0, 0.0, 1.0))
        hot_frac = float(np.clip((t_out - 299.15) / 15.0, 0.0, 1.0))
        precond_lead_h, precharge_lead_h = self._compute_precond_window(st, c_lo, c_hi, cold_frac, hot_frac)

        if self.disable_occ_shutoff:
            active_occupied = cm_now
            warm_standby = False
        else:
            active_occupied = cm_now and (not st.is_holiday) and (not st.all_departed)
            warm_standby = cm_now and (st.is_holiday or st.all_departed)
        fg_cold_ok, fg_drop_k = self._freeze_guard_drop(st, t_out)
        freeze_guard = (
            (not active_occupied)
            and (not warm_standby)
            and fg_cold_ok
            and (n_zones > 0 and float(np.min(st.t_air_now)) < (c_lo - fg_drop_k))
        )

        min_zone_now = float(np.min(st.t_air_now)) if n_zones > 0 else 294.0
        max_cold_def = max(0.0, c_lo - min_zone_now) if n_zones > 0 else 0.0
        max_hot_def = max(0.0, float(np.max(st.t_air_now)) - c_hi) if n_zones > 0 else 0.0
        upcoming_precharge = (
            (not cm_now)
            and (hours_to_comfort <= precharge_lead_h)
            and (t_out < 285.15 or min_zone_now < c_lo + 0.5)
        )
        precharge_temp = (345.0 if t_out < 273.15 else 335.0) if upcoming_precharge else p.water_temp_range.min_native

        is_precond = (not cm_now) and (hours_to_comfort <= precond_lead_h)
        if not active_occupied and not warm_standby and not is_precond and not freeze_guard:
            for ahu in p.ahus:
                discrete[ahu.act_discrete_idx] = 0
                continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.min_norm)
                if ahu.act_pressure_idx is not None:
                    continuous[ahu.act_pressure_idx] = np.float32(ahu.pressure_range.min_norm)
                if ahu.act_recirc_idx is not None:
                    continuous[ahu.act_recirc_idx] = np.float32(ahu.recirc_range.max_norm)
            if self._act_dmp_idx.size > 0:
                continuous[self._act_dmp_idx] = np.float32(p.damper_range.min_norm)
            if self._act_rht_idx.size > 0:
                continuous[self._act_rht_idx] = np.float32(p.reheat_range.min_norm)

            if 0 <= p.water_discrete_idx < p.n_discrete:
                discrete[p.water_discrete_idx] = 0
            if p.water_temp_idx is not None:
                continuous[p.water_temp_idx] = np.float32(p.water_temp_range.to_normalized(precharge_temp))
            if p.water_pressure_idx is not None:
                continuous[p.water_pressure_idx] = np.float32(p.water_dp_range.min_norm)

            self.observer.record_action(
                ahu_on=ahu_on_arr,
                t_sa=t_sa_est_arr,
                p_ahu=p_cmd_arr,
                hws_on=0,
                t_hw=precharge_temp,
                dp_bar=0.0,
                damper=damper_all,
                reheat=reheat_all,
                q_max=st.q_max,
            )
            return {"continuous_action": continuous, "discrete_action": discrete}

        eff_margin, cool_bias = self._effective_margin_and_cool_bias(cont_hour, dow, t_out)
        if active_occupied:
            occ_weight = 1.0
            zlo_arr = np.full(n_zones, c_lo, dtype=np.float64)
            zhi_arr = np.full(n_zones, c_hi, dtype=np.float64)
            if self._hsp_obs.size > 0 and self._csp_obs.size > 0 and self._hsp_obs.size == n_zones:
                hsp_vals = s_obs[self._hsp_obs].astype(np.float64) * self._hsp_std + self._hsp_mean
                csp_vals = s_obs[self._csp_obs].astype(np.float64) * self._csp_std + self._csp_mean
                lo_c = np.maximum(hsp_vals, c_lo)
                hi_c = np.minimum(csp_vals, c_hi)
                valid = np.isfinite(lo_c) & np.isfinite(hi_c) & (hi_c > lo_c)
                zlo_arr[self._hsp_pos[valid]] = lo_c[valid]
                zhi_arr[self._csp_pos[valid]] = hi_c[valid]
            if cool_bias > 0.0:
                zhi_t_arr = np.maximum(zlo_arr + 1.0, zhi_arr - cool_bias)
            else:
                zhi_t_arr = zhi_arr.copy()
        elif warm_standby:
            occ_weight = 0.30
            zlo_arr = np.full(n_zones, c_lo - 2.0, dtype=np.float64)
            zhi_arr = np.full(n_zones, c_hi + 2.0, dtype=np.float64)
            zhi_t_arr = zhi_arr.copy()
            eff_margin = 0.0
        elif is_precond:
            ramp = 1.0 - float(np.clip(hours_to_comfort / max(precond_lead_h, 0.1), 0.0, 1.0))
            zlo_p, zhi_p, occ_weight = self._precond_profile(
                ramp, max_cold_def, max_hot_def, c_lo, c_hi, cold_frac, hot_frac
            )
            zlo_arr = np.full(n_zones, zlo_p, dtype=np.float64)
            zhi_arr = np.full(n_zones, zhi_p, dtype=np.float64)
            zhi_t_arr = zhi_arr
        else:
            zlo_fg = c_lo - fg_drop_k
            zhi_fg = e_hi + 10.0
            zlo_arr = np.full(n_zones, zlo_fg, dtype=np.float64)
            zhi_arr = np.full(n_zones, zhi_fg, dtype=np.float64)
            zhi_t_arr = zhi_arr
            occ_weight = 0.30

        zlo_t_arr = np.minimum(zhi_t_arr - 0.5, zlo_arr + eff_margin)
        if active_occupied:
            zhi_t_arr = np.maximum(zlo_t_arr + 0.5, zhi_t_arr - eff_margin)

        d_total = st.alpha + st.g_mass
        q_heat_need = d_total * np.maximum(0.0, zlo_t_arr - st.t_free_next)
        t_hw_eff = float(np.clip(max(st.t_hw_obs, 312.0), 310.0, 350.0))

        if n_zones == 0 or float(np.max(q_heat_need)) <= 10.0:
            hws_on = 0
            dp_cmd = 0.0
            t_hw_target = precharge_temp
        else:
            cold_vent_heat = np.where(
                (t_out < 288.15) & (zlo_t_arr > st.t_free_next - 1.5),
                0.10 * AIR_RHO_CP * st.q_max * math.sqrt(0.10) * np.maximum(0.0, c_lo - (0.7 * c_lo + 0.3 * t_out)),
                0.0,
            )
            q_heat_plan = q_heat_need + cold_vent_heat
            hws_on = 1
            peak_q = float(np.max(q_heat_plan))
            mean_q = float(np.mean(q_heat_plan))
            cw_req = (1.35 * peak_q + 2000.0) / max(12.0, t_hw_eff - 290.0)
            dp_cmd = float(
                np.clip(
                    (cw_req / (WATER_RHO_CP * VAV_REHEAT_KV_SI)) ** 2,
                    max(1.5, p.water_dp_range.min_native),
                    min(20.0, p.water_dp_range.max_native),
                )
            )
            t_hw_target = float(
                np.clip(
                    self._boiler_reset_floor_k + (350.0 - self._boiler_reset_floor_k) * max(mean_q / 6000.0, peak_q / 18000.0),
                    self._boiler_reset_floor_k,
                    350.0,
                )
            )
            if st.is_ashp:
                t_hw_target = p.water_temp_range.max_native
            elif t_out < 268.15:
                t_hw_target = max(t_hw_target, 344.0)

        lam_elec, lam_gas = self._step_energy_weights_for_state(cont_hour, dow, n_ahus, st)
        regret_scale = 0.6 * occ_weight / max(1, n_zones)

        any_reheat_cmd = False
        for k, ahu in enumerate(p.ahus):
            z_idx = self.observer.ahu_zone_indices[k]
            if z_idx.size == 0:
                discrete[ahu.act_discrete_idx] = 0
                continue

            t_ret = float(np.dot(self._ahu_area_weights[k], st.t_air_now[z_idx]))
            ahu_on_k, sat_k, p_k, rec_cmd_k, d_k_vec, r_k_vec = self._solve_ahu_candidates(
                ahu_idx=k,
                t_free_k=st.t_free_next[z_idx],
                d_k=d_total[z_idx],
                q_max_k=st.q_max[z_idx],
                zlo_k=zlo_arr[z_idx],
                zhi_k=zhi_arr[z_idx],
                zlo_t_k=zlo_t_arr[z_idx],
                zhi_t_k=zhi_t_arr[z_idx],
                t_ret=t_ret,
                t_out=t_out,
                c_lo=c_lo,
                hws_on=hws_on,
                t_hw_eff=t_hw_eff,
                dp_bar=dp_cmd,
                ahu_max_flow=float(st.ahu_max_flow[k]),
                sat_min=ahu.sat_range.min_native,
                sat_max=ahu.sat_range.max_native,
                regret_scale=regret_scale,
                lam_elec=lam_elec,
                lam_gas=lam_gas,
            )

            ahu_on_arr[k] = ahu_on_k
            p_cmd_arr[k] = p_k
            rec_eff_k = min(rec_cmd_k, 0.70)
            t_mix_k = rec_eff_k * t_ret + (1.0 - rec_eff_k) * t_out
            t_sa_est_arr[k] = min(t_mix_k, sat_k)
            damper_all[z_idx] = d_k_vec
            reheat_all[z_idx] = r_k_vec
            if ahu_on_k == 1 and float(np.max(r_k_vec)) > 0.0:
                any_reheat_cmd = True

            discrete[ahu.act_discrete_idx] = ahu_on_k
            continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.to_normalized(sat_k))
            if ahu.act_pressure_idx is not None:
                continuous[ahu.act_pressure_idx] = np.float32(ahu.pressure_range.to_normalized(p_k))
            if ahu.act_recirc_idx is not None:
                continuous[ahu.act_recirc_idx] = np.float32(ahu.recirc_range.to_normalized(rec_cmd_k))

        # Vectorized zone damper & reheat writes
        if self._act_dmp_idx.size > 0:
            dr = p.damper_range
            d_span = max(dr.max_native - dr.min_native, 1e-9)
            d_norm = ((damper_all[self._act_dmp_pos] - dr.min_native) / d_span) * (dr.max_norm - dr.min_norm) + dr.min_norm
            continuous[self._act_dmp_idx] = np.clip(d_norm, dr.min_norm, dr.max_norm).astype(np.float32)
        if self._act_rht_idx.size > 0:
            rr = p.reheat_range
            r_span = max(rr.max_native - rr.min_native, 1e-9)
            r_norm = ((reheat_all[self._act_rht_pos] - rr.min_native) / r_span) * (rr.max_norm - rr.min_norm) + rr.min_norm
            continuous[self._act_rht_idx] = np.clip(r_norm, rr.min_norm, rr.max_norm).astype(np.float32)

        if not any_reheat_cmd:
            hws_on = 0
            dp_cmd = p.water_dp_range.min_native
            t_hw_target = precharge_temp

        if 0 <= p.water_discrete_idx < p.n_discrete:
            discrete[p.water_discrete_idx] = hws_on
        if p.water_temp_idx is not None:
            continuous[p.water_temp_idx] = np.float32(p.water_temp_range.to_normalized(t_hw_target))
        if p.water_pressure_idx is not None:
            continuous[p.water_pressure_idx] = np.float32(p.water_dp_range.to_normalized(dp_cmd))

        self.observer.record_action(
            ahu_on=ahu_on_arr,
            t_sa=t_sa_est_arr,
            p_ahu=p_cmd_arr,
            hws_on=hws_on,
            t_hw=t_hw_target,
            dp_bar=dp_cmd,
            damper=damper_all,
            reheat=reheat_all,
            q_max=st.q_max,
        )
        return {"continuous_action": continuous, "discrete_action": discrete}


class ExactEconomicsSupervisoryPolicy(DelayCompensatedSupervisoryPolicy):
    """Branch A v3: exact TOU/carbon weights, compact AHU precond, separate boiler pre-charge."""

    name = "supervisory_v3"
    _sat_grid_base: tuple[float, ...] = (285.0, 288.0, 291.0, 294.0, 296.5)
    _p_cool_grid_base: tuple[float, ...] = (200.0, 350.0, 700.0, 1300.0, 2000.0)
    _p_heat_grid_base: tuple[float, ...] = (200.0, 350.0, 700.0, 1300.0, 2000.0)
    _boiler_reset_floor_k: float = 314.0
    _precharge_lead_h: float = 1.35

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        comfort_margin_k: float = 0.05,
        pre_cool_bias_k: float = 0.0,
        tou_precool_k: float = 0.15,
        freeze_guard_oat_k: float = 263.15,
        freeze_guard_drop_k: float = 12.0,
        elec_weight_scale: float = 1.0,
        gas_weight_scale: float = 1.0,
        precond_base_h: float = 0.20,
        precond_cold_extra_h: float = 0.45,
        precond_hot_extra_h: float = 0.25,
        **kwargs: Any,
    ) -> None:
        self.tou_precool_k = tou_precool_k
        super().__init__(
            building_meta_data,
            action_spec,
            comfort_margin_k=comfort_margin_k,
            pre_cool_bias_k=pre_cool_bias_k,
            freeze_guard_oat_k=freeze_guard_oat_k,
            freeze_guard_drop_k=freeze_guard_drop_k,
            elec_weight_scale=elec_weight_scale,
            gas_weight_scale=gas_weight_scale,
            precond_base_h=precond_base_h,
            precond_cold_extra_h=precond_cold_extra_h,
            precond_hot_extra_h=precond_hot_extra_h,
            **kwargs,
        )

    def _step_energy_weights(self, cont_hour: float, dow: int, n_ahus: int) -> tuple[float, float]:
        lam_e, lam_r = exact_marginal_weights(cont_hour, dow, n_ahus)
        return self.elec_weight_scale * lam_e, self.gas_weight_scale * lam_r

    def _effective_margin_and_cool_bias(self, cont_hour: float, dow: int, t_out: float) -> tuple[float, float]:
        ev_h = float(self.p.evening_start_hour)
        if cont_hour >= ev_h - 0.5:
            eff_margin = self.comfort_margin_k * max(0.0, (ev_h - cont_hour) / 0.5)
        else:
            eff_margin = self.comfort_margin_k

        # Only pre-cool gently just before the 12:00 weekday 18c -> 20c TOU jump
        cool_bias = self.pre_cool_bias_k
        if dow < 5 and 11.0 <= cont_hour < 12.0 and t_out > 298.0:
            cool_bias = max(cool_bias, self.tou_precool_k)
        return eff_margin, cool_bias


class AdaptiveRecoverySupervisoryPolicy(ExactEconomicsSupervisoryPolicy):
    """Branch A v4: dynamic deficit-driven precond wake-up + multi-step amortized economics."""

    name = "supervisory_v4"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        comfort_margin_k: float = 0.12,
        pre_cool_bias_k: float = 0.0,
        tou_precool_k: float = 0.20,
        freeze_guard_oat_k: float = 263.15,
        freeze_guard_drop_k: float = 11.0,
        elec_weight_scale: float = 0.75,
        gas_weight_scale: float = 0.65,
        heat_lead_per_k: float = 0.12,
        cool_lead_per_k: float = 0.18,
        max_precond_lead_h: float = 2.5,
        **kwargs: Any,
    ) -> None:
        self.heat_lead_per_k = heat_lead_per_k
        self.cool_lead_per_k = cool_lead_per_k
        self.max_precond_lead_h = max_precond_lead_h
        super().__init__(
            building_meta_data,
            action_spec,
            comfort_margin_k=comfort_margin_k,
            pre_cool_bias_k=pre_cool_bias_k,
            tou_precool_k=tou_precool_k,
            freeze_guard_oat_k=freeze_guard_oat_k,
            freeze_guard_drop_k=freeze_guard_drop_k,
            elec_weight_scale=elec_weight_scale,
            gas_weight_scale=gas_weight_scale,
            **kwargs,
        )

    def _effective_margin_and_cool_bias(self, cont_hour: float, dow: int, t_out: float) -> tuple[float, float]:
        ev_h = float(self.p.evening_start_hour)
        if cont_hour >= ev_h - 0.5:
            eff_margin = self.comfort_margin_k * max(0.0, (ev_h - cont_hour) / 0.5)
        else:
            eff_margin = self.comfort_margin_k
        cool_bias = self.pre_cool_bias_k
        if dow < 5 and 11.0 <= cont_hour < 12.0 and t_out > 297.5:
            cool_bias = max(cool_bias, self.tou_precool_k)
        return eff_margin, cool_bias

    def _compute_precond_window(
        self, st: Any, c_lo: float, c_hi: float, cold_frac: float, hot_frac: float
    ) -> tuple[float, float]:
        if st.t_air_now.size == 0:
            return 0.20, 1.35
        max_cold_def = max(0.0, c_lo - float(np.min(st.t_air_now)))
        mean_cold_def = max(0.0, c_lo - float(np.mean(st.t_air_now)))
        max_hot_def = max(0.0, float(np.max(st.t_air_now)) - c_hi)

        if max_cold_def > 0.3:
            heat_lead_h = float(
                np.clip(
                    0.20 + self.heat_lead_per_k * max_cold_def + 0.08 * mean_cold_def + 0.45 * cold_frac,
                    0.20,
                    self.max_precond_lead_h,
                )
            )
        else:
            heat_lead_h = 0.15

        if max_hot_def > 0.3:
            cool_lead_h = float(
                np.clip(0.15 + self.cool_lead_per_k * max_hot_def + 0.35 * hot_frac, 0.15, 1.25)
            )
        else:
            cool_lead_h = 0.15

        precond_lead_h = max(heat_lead_h, cool_lead_h)
        precharge_lead_h = min(3.0, precond_lead_h + 1.0)
        return precond_lead_h, precharge_lead_h

    def _precond_profile(
        self, ramp: float, max_cold_def: float, max_hot_def: float, c_lo: float, c_hi: float, cold_frac: float, hot_frac: float
    ) -> tuple[float, float, float]:
        zlo_p = c_lo - (1.0 - ramp) * max(0.8, 0.55 * max_cold_def)
        zhi_p = c_hi + (1.0 - ramp) * max(0.8, 0.55 * max_hot_def)
        return zlo_p, zhi_p, 0.45 + 0.55 * ramp


class SupervisoryV4TightPolicy(AdaptiveRecoverySupervisoryPolicy):
    """Named preset matching Phase 3C-2 `supervisory_v4_tight`."""

    name = "supervisory_v4_tight"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        **kwargs: Any,
    ) -> None:
        defaults: dict[str, Any] = {
            "gas_weight_scale": 0.55,
            "elec_weight_scale": 0.65,
            "comfort_margin_k": 0.16,
            "freeze_guard_drop_k": 14.0,
        }
        defaults.update(kwargs)
        super().__init__(building_meta_data, action_spec, **defaults)


class SupervisoryV4EconPolicy(AdaptiveRecoverySupervisoryPolicy):
    """Named preset matching Phase 3C-2 `supervisory_v4_econ`."""

    name = "supervisory_v4_econ"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        **kwargs: Any,
    ) -> None:
        defaults: dict[str, Any] = {
            "gas_weight_scale": 0.85,
            "elec_weight_scale": 0.90,
            "comfort_margin_k": 0.10,
            "freeze_guard_drop_k": 14.0,
        }
        defaults.update(kwargs)
        super().__init__(building_meta_data, action_spec, **defaults)


class CalibratedSupervisoryV5Policy(AdaptiveRecoverySupervisoryPolicy):
    """Branch A v5 (Phase 3D-2): calibrated energy-balance tau-bank observer, exact combined weights,
    ventilation-debt costing (O1), pump power (m5), ASHP COP pricing (m6), and capacity-aware recovery (O3).
    """

    name = "supervisory_v5"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        comfort_margin_k: float = 0.16,
        pre_cool_bias_k: float = 0.0,
        tou_precool_k: float = 0.15,
        elec_weight_scale: float = 0.78,
        gas_weight_scale: float = 0.78,
        vent_debt_weight: float = 0.45,
        slab_rec_frac: float = 0.06,
        lead_safety_mult: float = 1.05,
        night_drop_mild_k: float = 13.0,
        night_drop_extreme_k: float = 12.5,
        max_cold_lead_h: float = 3.2,
        default_tau_h: float = 4.0,
        mass_g_per_m2: float = 10.0,
        **kwargs: Any,
    ) -> None:
        self.slab_rec_frac = float(slab_rec_frac)
        self.lead_safety_mult = float(lead_safety_mult)
        self.night_drop_mild_k = float(night_drop_mild_k)
        self.night_drop_extreme_k = float(night_drop_extreme_k)
        self.max_cold_lead_h = float(max_cold_lead_h)
        super().__init__(
            building_meta_data,
            action_spec,
            comfort_margin_k=comfort_margin_k,
            pre_cool_bias_k=pre_cool_bias_k,
            tou_precool_k=tou_precool_k,
            elec_weight_scale=elec_weight_scale,
            gas_weight_scale=gas_weight_scale,
            calibrated_observer=True,
            default_tau_h=default_tau_h,
            mass_g_per_m2=mass_g_per_m2,
            vent_debt_weight=vent_debt_weight,
            include_pump_power=True,
            **kwargs,
        )

    def _step_energy_weights_for_state(
        self, cont_hour: float, dow: int, n_ahus: int, st: Any
    ) -> tuple[float, float]:
        lam_e, lam_g = exact_combined_marginal_weights(
            cont_hour, dow, n_ahus, is_holiday=bool(st.is_holiday)
        )
        lam_e_scaled = self.elec_weight_scale * lam_e
        if getattr(st, "is_ashp", False):
            cop = float(np.clip(3.2 + 0.05 * (st.t_out - 280.15), 1.0, 5.0))
            lam_rht_scaled = lam_e_scaled / cop
        else:
            lam_rht_scaled = self.gas_weight_scale * lam_g
        return lam_e_scaled, lam_rht_scaled

    def _freeze_guard_drop(self, st: Any, t_out: float) -> tuple[bool, float]:
        """Ambient- and thermal-mass-dependent overnight/weekend floor (M4/A2)."""
        if t_out >= 275.15:
            return False, self.night_drop_mild_k
        cold_sev = float(np.clip((273.15 - t_out) / 35.0, 0.0, 1.0))
        tau_h = float(getattr(st, "tau_est_h", 4.0))
        tau_tighten = float(np.clip((tau_h - 2.0) / 4.0, 0.0, 1.0))
        drop_k = (
            self.night_drop_mild_k
            - cold_sev * (self.night_drop_mild_k - self.night_drop_extreme_k)
            - 1.5 * cold_sev * tau_tighten
        )
        return True, float(np.clip(drop_k, 3.0, self.night_drop_mild_k))

    def _compute_precond_window(
        self, st: Any, c_lo: float, c_hi: float, cold_frac: float, hot_frac: float
    ) -> tuple[float, float]:
        """Capacity-aware morning recovery lead using identified tau, UA, and exact coil ceiling (O3/M4)."""
        if st.t_air_now.size == 0:
            return 0.25, 1.35

        t_out = float(st.t_out)
        max_cold_def = max(0.0, c_lo - float(np.min(st.t_air_now)))
        max_hot_def = max(0.0, float(np.max(st.t_air_now)) - c_hi)

        if max_cold_def > 0.25:
            # Exact max net coil heating power per VAV at 20 bar, 346 K HWS, 30% mandatory OA
            t_mix_20 = 0.70 * c_lo + 0.30 * t_out
            cw_20 = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(20.0)
            ca_star = cw_20 * max(0.0, 346.0 - t_mix_20) / max(1.0, MAX_DISCHARGE_AIR_K - t_mix_20)
            ca_cap = np.minimum(ca_star, AIR_RHO_CP * st.q_max)
            q_net_max = ca_cap * max(1.0, MAX_DISCHARGE_AIR_K - c_lo)

            ua = st.ua_est if st.ua_est is not None else np.zeros_like(st.alpha)
            q_loss = np.maximum(0.0, ua * max(0.0, c_lo - t_out))
            q_rec_net = np.maximum(1500.0, 0.78 * q_net_max - q_loss)

            c_air = st.alpha * 300.0
            tau_h = float(getattr(st, "tau_est_h", 4.0))
            g_raw = st.g_mass_raw if getattr(st, "g_mass_raw", None) is not None else st.g_mass
            c_mass = g_raw * (tau_h * 3600.0)
            def_air = np.maximum(0.0, c_lo - st.t_air_now)
            def_mass = np.maximum(0.0, c_lo - st.t_mass_now)
            e_req = c_air * def_air + self.slab_rec_frac * c_mass * def_mass
            t_rec_h = e_req / (q_rec_net * 3600.0)

            lead_cap = self.max_cold_lead_h if t_out < 268.15 else min(self.max_cold_lead_h, 3.5)
            # Combine physics capacity recovery time with a floor covering boiler/slab warm-up transient
            phys_lead_h = 0.35 + float(np.max(t_rec_h)) * self.lead_safety_mult
            floor_lead_h = 0.45 + 0.09 * max_cold_def + 0.30 * cold_frac
            heat_lead_h = float(np.clip(max(phys_lead_h, floor_lead_h), 0.35, lead_cap))
        else:
            heat_lead_h = 0.15

        if max_hot_def > 0.3:
            cool_lead_h = float(
                np.clip(0.15 + self.cool_lead_per_k * max_hot_def + 0.35 * hot_frac, 0.15, 1.25)
            )
        else:
            cool_lead_h = 0.15

        precond_lead_h = max(heat_lead_h, cool_lead_h)
        precharge_lead_h = min(3.5, precond_lead_h + 1.0)
        return precond_lead_h, precharge_lead_h


class SupervisoryV5EconPolicy(CalibratedSupervisoryV5Policy):
    """Higher energy-weight & ventilation-debt variant of Branch A v5."""

    name = "supervisory_v5_econ"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        **kwargs: Any,
    ) -> None:
        defaults: dict[str, Any] = {
            "comfort_margin_k": 0.10,
            "elec_weight_scale": 0.95,
            "gas_weight_scale": 0.95,
            "vent_debt_weight": 0.85,
            "slab_rec_frac": 0.30,
        }
        defaults.update(kwargs)
        super().__init__(building_meta_data, action_spec, **defaults)


class OrthogonalLegacyHedgePolicy(AdaptiveRecoverySupervisoryPolicy):
    """Slot B orthogonal hedge (CLAUDE_PLAN_REVIEW §5.3 fallback):
    Uses legacy fixed-beta observer (no tau-bank/UA), schedule-only comfort hours
    (no occupancy-driven shutoff), extended cold recovery lead, and legacy marginal weights.
    """

    name = "supervisory_hedge"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        **kwargs: Any,
    ) -> None:
        defaults: dict[str, Any] = {
            "comfort_margin_k": 0.16,
            "elec_weight_scale": 0.65,
            "gas_weight_scale": 0.55,
            "freeze_guard_oat_k": 263.15,
            "freeze_guard_drop_k": 13.5,
            "heat_lead_per_k": 0.16,
            "max_precond_lead_h": 3.5,
            "observer_beta_mass": 0.08,
            "disable_occ_shutoff": True,
        }
        defaults.update(kwargs)
        super().__init__(building_meta_data, action_spec, **defaults)



