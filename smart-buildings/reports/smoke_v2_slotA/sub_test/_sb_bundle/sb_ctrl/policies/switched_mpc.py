"""Version 2 Slot A: Switched Pulse-Coast + 12-block ADMM 2R2C MPC + KKT HWS + Cold Guard.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sb_ctrl.observer import (
    AIR_RHO_CP,
    DESIGN_STATIC_PRESSURE_PA,
    DT_SEC,
    MAX_DISCHARGE_AIR_K,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    VAV_REHEAT_KV_SI,
    WATER_RHO_CP,
    _build_vec_reader,
)
from sb_ctrl.observer_v2 import CalibratedObserverV2, ObserverStateV2
from sb_ctrl.policies.supervisory import (
    ECON_K_PER_PA,
    PRODUCTIVITY_KNEE_K,
    exact_combined_marginal_weights,
)
from sb_ctrl.topology import BuildingTopologyParser

STEP_HOURS = DT_SEC / 3600.0
ADMM_BLOCK_STEPS = np.array([1, 1, 1, 2, 3, 4, 6, 12, 18, 24, 36, 36], dtype=np.int32)
ADMM_N_BLOCKS = int(ADMM_BLOCK_STEPS.size)  # 12 blocks = 144 steps = 12 hours
ADMM_BLOCK_STARTS = np.concatenate(([0], np.cumsum(ADMM_BLOCK_STEPS[:-1])))
ADMM_BLOCK_MIDS = ADMM_BLOCK_STARTS + (ADMM_BLOCK_STEPS // 2)


class SwitchedMPCV6Policy:
    """V2 Slot A: Calibrated 2R2C Switched Pulse-Coast + 12h ADMM MPC + KKT HWS + Cold Guard."""

    name = "v6_switched_mpc"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        enable_full_unocc_shutoff: bool = True,
        enable_kkt_hws: bool = True,
        enable_pulse_coast: bool = False,
        enable_admm_mpc: bool = True,
        enable_cold_capacity_guard: bool = True,
        enable_adaptive_margin: bool = True,
        enable_boiler_drain: bool = True,
        enable_full_economizer: bool = True,
        default_tau_h: float = 4.0,
        horizon_steps: int = 7,
        pre_cool_bias_k: float = 0.0,
        k_sigma_margin: float = 0.65,
        margin_floor_k: float = 0.12,
        pulse_cost_factor: float = 1.0,
        terminal_retention: float = 0.0,
        precond_convex_exp: float = 1.90,
        precond_slab_frac: float = 0.28,
        precond_buffer_h: float = 0.35,
        precond_arrival_lock_h: float = 0.25,
        precond_init_slack: float = 0.88,
        ua_obs_weight: float = 0.0,
        fg_hours_mult: float = 4.8,
        weekend_free_float: bool = True,
        eod_exact_weights: bool = True,
        boiler_drain_hours: float = 1.5,
        hws_tank_loss_w_per_k: float = 6.25,
        vent_debt_weight: float = 0.0,
        admm_iters: int = 6,
        admm_refresh_steps: int = 6,
        elec_weight_scale: float = 0.72,
        gas_weight_scale: float = 0.65,
        recovery_weight_scale: float = 0.65,
    ) -> None:
        self.p = BuildingTopologyParser(building_meta_data, action_spec)
        self.observer = CalibratedObserverV2(self.p, default_tau_h=default_tau_h)

        self.enable_full_unocc_shutoff = bool(enable_full_unocc_shutoff)
        self.enable_kkt_hws = bool(enable_kkt_hws)
        self.enable_pulse_coast = bool(enable_pulse_coast)
        self.enable_admm_mpc = bool(enable_admm_mpc)
        self.enable_cold_capacity_guard = bool(enable_cold_capacity_guard)
        self.enable_adaptive_margin = bool(enable_adaptive_margin)
        self.enable_boiler_drain = bool(enable_boiler_drain)
        self.enable_full_economizer = bool(enable_full_economizer)

        self.horizon_steps = max(2, int(horizon_steps))
        self.pre_cool_bias_k = float(pre_cool_bias_k)
        self.k_sigma_margin = float(k_sigma_margin)
        self.margin_floor_k = float(margin_floor_k)
        self.pulse_cost_factor = float(pulse_cost_factor)
        self.terminal_retention = float(terminal_retention)
        self.precond_convex_exp = float(precond_convex_exp)
        self.precond_slab_frac = float(precond_slab_frac)
        self.precond_buffer_h = float(precond_buffer_h)
        self.precond_arrival_lock_h = float(precond_arrival_lock_h)
        self.precond_init_slack = float(precond_init_slack)
        self.ua_obs_weight = float(ua_obs_weight)
        self.fg_hours_mult = float(fg_hours_mult)
        self.weekend_free_float = bool(weekend_free_float)
        self.eod_exact_weights = bool(eod_exact_weights)
        self.boiler_drain_hours = float(boiler_drain_hours)
        self.hws_tank_loss_w_per_k = float(hws_tank_loss_w_per_k)
        self.vent_debt_weight = float(vent_debt_weight)
        self.admm_iters = max(2, int(admm_iters))
        self.admm_refresh_steps = max(1, int(admm_refresh_steps))
        self.elec_weight_scale = float(elec_weight_scale)
        self.gas_weight_scale = float(gas_weight_scale)
        self.recovery_weight_scale = float(recovery_weight_scale)

        self.n_zones = len(self.p.zones)
        self.n_ahus = len(self.p.ahus)
        self._ahu_zone_idx = self.observer.ahu_zone_indices
        self._z_ahu_idx = self.observer.z_ahu_idx

        self._ahu_area_weights: list[np.ndarray] = []
        self._ahu_zone_mask = np.zeros((self.n_ahus, self.n_zones), dtype=np.float64)
        self._ahu_area_mat = np.zeros((self.n_ahus, self.n_zones), dtype=np.float64)
        self._ahu_sat_mins = np.zeros(self.n_ahus, dtype=np.float64)
        self._ahu_sat_maxs = np.zeros(self.n_ahus, dtype=np.float64)
        self._ahu_p_mins = np.zeros(self.n_ahus, dtype=np.float64)
        self._ahu_p_maxs = np.zeros(self.n_ahus, dtype=np.float64)
        for k, ahu in enumerate(self.p.ahus):
            w = np.array([z.area_share_ahu for z in ahu.zones], dtype=np.float64)
            w_sum = float(np.sum(w))
            if w_sum > 0.0:
                w = w / w_sum
            elif w.size > 0:
                w = np.full(w.size, 1.0 / w.size, dtype=np.float64)
            self._ahu_area_weights.append(w)
            z_idx = self._ahu_zone_idx[k]
            if z_idx.size > 0:
                self._ahu_zone_mask[k, z_idx] = 1.0
                self._ahu_area_mat[k, z_idx] = w
            self._ahu_sat_mins[k] = float(ahu.sat_range.min_native)
            self._ahu_sat_maxs[k] = float(ahu.sat_range.max_native)
            self._ahu_p_mins[k] = float(ahu.pressure_range.min_native)
            self._ahu_p_maxs[k] = float(ahu.pressure_range.max_native)

        # Precompute vectorized observation readers for zone setpoints
        self._z_cool_pos, self._z_cool_obs, self._z_cool_mean, self._z_cool_std = _build_vec_reader(
            self.p, [z.obs_cool_sp_idx for z in self.p.zones], 296.15
        )
        self._z_heat_pos, self._z_heat_obs, self._z_heat_mean, self._z_heat_std = _build_vec_reader(
            self.p, [z.obs_heat_sp_idx for z in self.p.zones], 294.15
        )

        # Precompute vectorized actuator maps for dampers & reheat valves
        dmp_pairs = [(i, z.act_damper_idx) for i, z in enumerate(self.p.zones) if z.act_damper_idx is not None]
        rht_pairs = [(i, z.act_reheat_idx) for i, z in enumerate(self.p.zones) if z.act_reheat_idx is not None]
        self._act_dmp_pos = np.array([x[0] for x in dmp_pairs], dtype=np.intp)
        self._act_dmp_idx = np.array([x[1] for x in dmp_pairs], dtype=np.intp)
        self._act_rht_pos = np.array([x[0] for x in rht_pairs], dtype=np.intp)
        self._act_rht_idx = np.array([x[1] for x in rht_pairs], dtype=np.intp)

        # Cached ADMM outputs across refresh steps & causal multi-day soak tracker
        self._last_admm_step = -999
        self._last_admm_shift = np.zeros(self.n_zones, dtype=np.float64)
        self._last_admm_lambda_m = np.zeros(self.n_zones, dtype=np.float64)
        self._unocc_off_hours = 0.0

    def reset(self) -> None:
        self.observer.reset()
        self._last_admm_step = -999
        self._last_admm_shift.fill(0.0)
        self._last_admm_lambda_m.fill(0.0)
        self._unocc_off_hours = 0.0

    def _read_zone_bands(self, s_obs: np.ndarray, base_lo: float, base_hi: float) -> tuple[np.ndarray, np.ndarray]:
        zlo = np.full(self.n_zones, base_lo, dtype=np.float64)
        zhi = np.full(self.n_zones, base_hi, dtype=np.float64)
        if self.n_zones == 0:
            return zlo, zhi
        if self._z_heat_obs.size > 0 and self._z_cool_obs.size > 0 and self._z_heat_obs.size == self.n_zones:
            hsp = s_obs[self._z_heat_obs].astype(np.float64) * self._z_heat_std + self._z_heat_mean
            csp = s_obs[self._z_cool_obs].astype(np.float64) * self._z_cool_std + self._z_cool_mean
            lo_c = np.maximum(hsp, base_lo)
            hi_c = np.minimum(csp, base_hi)
            valid = np.isfinite(lo_c) & np.isfinite(hi_c) & (hi_c > lo_c)
            zlo[self._z_heat_pos[valid]] = lo_c[valid]
            zhi[self._z_cool_pos[valid]] = hi_c[valid]
        return zlo, zhi

    @staticmethod
    def _regret_vec(dev_k: np.ndarray) -> np.ndarray:
        return np.where(
            dev_k <= PRODUCTIVITY_KNEE_K,
            dev_k / PRODUCTIVITY_KNEE_K,
            1.0 + ((dev_k - PRODUCTIVITY_KNEE_K) / PRODUCTIVITY_KNEE_K) ** 2,
        )

    def _ahu_simultaneous_share(self, st: ObserverStateV2) -> np.ndarray:
        """Per-zone simultaneous airflow fraction limited by parent AHU max flow cap."""
        if self.n_zones == 0 or self.n_ahus == 0:
            return np.ones(self.n_zones, dtype=np.float64)
        q_sum_k = self._ahu_zone_mask @ st.q_max
        share_k = np.minimum(1.0, np.maximum(st.ahu_max_flow, 1e-3) / np.maximum(q_sum_k, 1e-6))
        return share_k[self._z_ahu_idx]

    def _compute_plant_heat_cap_z(
        self,
        st: ObserverStateV2,
        zlo_c: np.ndarray,
        *,
        t_out_ref: float | None = None,
        t_hw_plan: float | None = None,
        dp_plan: float = 16.0,
    ) -> np.ndarray:
        """Estimate realistic simultaneous deliverable net heating power per zone (W) incl. 30% OA penalty."""
        if self.n_zones == 0:
            return np.zeros(0, dtype=np.float64)
        t_out_r = float(st.t_out) if t_out_ref is None else float(t_out_ref)
        t_hw_p = float(self.p.water_temp_range.max_native) if st.is_ashp else (344.0 if t_hw_plan is None else t_hw_plan)
        dp_p = min(float(self.p.water_dp_range.max_native), max(1.0, dp_plan))
        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(dp_p)
        ahu_share = self._ahu_simultaneous_share(st)
        # Exact VAV net room heating capacity at 30% mandatory OA (matches vav.py / supervisory_v5)
        t_mix = 0.70 * zlo_c + 0.30 * t_out_r
        ca_star = cw_max * np.maximum(0.0, t_hw_p - t_mix) / np.maximum(1.0, MAX_DISCHARGE_AIR_K - t_mix)
        g_full = AIR_RHO_CP * st.q_max * ahu_share * math.sqrt(0.75)
        ca_cap = np.minimum(ca_star, g_full)
        q_zone_raw = ca_cap * np.maximum(1.0, MAX_DISCHARGE_AIR_K - zlo_c)
        if st.is_ashp:
            # Simultaneous diversity factor (~0.45 of peak zone sum draws max heat at once)
            eff_tot = 0.45 * float(np.sum(q_zone_raw))
            if eff_tot > 180_000.0:
                q_zone_raw = q_zone_raw * (180_000.0 / eff_tot)
        return np.maximum(80.0, q_zone_raw)

    def _compute_cold_guard_and_wakeup(
        self,
        *,
        st: ObserverStateV2,
        cm_now: bool,
        cont_hour: float,
        dow: int,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Compute per-AHU capacity-aware freeze-guard floor, per-AHU wake-up lead time, and JIT boiler precharge."""
        K = self.n_ahus
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))
        t_out = float(st.t_out)
        c_lo = float(np.mean(zlo_c)) if zlo_c.size > 0 else float(self.p.comfort_temp_window[0])
        cold_frac = float(np.clip((283.15 - t_out) / 30.0, 0.0, 1.0))
        hot_frac = float(np.clip((t_out - 299.15) / 15.0, 0.0, 1.0))

        if self.n_zones == 0 or K == 0:
            return (
                np.zeros(K, dtype=bool),
                np.full(K, c_lo - 10.0, dtype=np.float64),
                np.zeros(K, dtype=np.float64),
                0.0,
                310.0,
            )

        c_hi = float(np.mean(zhi_c)) if zhi_c.size > 0 else float(self.p.comfort_temp_window[1])
        max_cold_def_v4 = max(0.0, c_lo - float(np.min(st.t_air_now)))
        mean_cold_def_v4 = max(0.0, c_lo - float(np.mean(st.t_air_now)))
        max_hot_def_v4 = max(0.0, float(np.max(st.t_air_now)) - c_hi)
        v4_heat_lead_h = (
            float(np.clip(0.20 + 0.12 * max_cold_def_v4 + 0.08 * mean_cold_def_v4 + 0.45 * cold_frac, 0.20, 2.5))
            if max_cold_def_v4 > 0.3
            else 0.15
        )
        v4_cool_lead_h = (
            float(np.clip(0.15 + 0.18 * max_hot_def_v4 + 0.35 * hot_frac, 0.15, 1.25))
            if max_hot_def_v4 > 0.3
            else 0.15
        )
        if not self.enable_cold_capacity_guard:
            fg_any = (t_out < 263.15) and (float(np.min(st.t_air_now)) < (c_lo - 14.0))
            t_req_s = max(v4_heat_lead_h, v4_cool_lead_h)
            t_pre_tgt = 345.0 if t_out < 273.15 else (336.0 if t_out < 283.15 else 326.0)
            t_precharge_h = 0.0 if st.is_ashp else min(3.0, t_req_s + 1.0)
            return (
                np.full(K, fg_any, dtype=bool),
                np.full(K, c_lo - 14.0, dtype=np.float64),
                np.full(K, t_req_s, dtype=np.float64),
                t_precharge_h,
                t_pre_tgt,
            )

        z_ahu = self._z_ahu_idx
        ahu_share = self._ahu_simultaneous_share(st)
        arr_step_idx = min(st.t_out_forecast_12h.size - 1, max(0, int(round(h_to * 12.0))))
        t_out_arr = float(st.t_out_forecast_12h[arr_step_idx]) if h_to <= 12.0 else t_out
        t_out_worst = min(t_out, t_out_arr)

        q_cap_z = self._compute_plant_heat_cap_z(st, zlo_c, t_out_ref=t_out_worst, dp_plan=16.0)

        # Combine slow IV-RLS UA with damped steady-cooldown heat loss from fast Dual-KF q_load
        # (only activates in deep sub-comfort cool-down to catch leaky corner zones without inflating mild nights!)
        if self.ua_obs_weight > 0.0:
            deep_cool_m = ((zlo_c - st.t_air_now) > 3.5) & ((st.t_air_now - t_out) > 12.0)
            dt_env_now = np.maximum(12.0, st.t_air_now - t_out)
            ua_from_qload = np.where(deep_cool_m, self.ua_obs_weight * np.maximum(0.0, -st.q_load) / dt_env_now, 0.0)
            ua_cap = 0.85 * q_cap_z / np.maximum(10.0, zlo_c - t_out_worst)
            ua_live = np.maximum(st.ua_est, np.minimum(ua_cap, ua_from_qload))
        else:
            ua_live = st.ua_est

        q_env_loss = np.maximum(0.0, ua_live * (zlo_c - t_out_worst) - np.minimum(0.0, st.q_int_est))
        q_surplus_z = np.maximum(120.0, 0.85 * q_cap_z - q_env_loss)

        c_air = st.alpha * DT_SEC
        # Gentle multi-day weekend/holiday soak factor (1.0x on weekdays & Day 0; up to 1.95x after 56-80h off)
        soak_mult = 1.0 + float(np.clip((self._unocc_off_hours - 20.0) / 36.0, 0.0, 0.95))
        tau_norm = 4.0 / max(1.5, st.tau_est_h)
        slab_frac_base = float(np.clip(self.precond_slab_frac * tau_norm, 0.12, 0.85))
        slab_frac_rec = float(np.clip(slab_frac_base * soak_mult, 0.12, 1.75))
        c_eff_z = c_air + slab_frac_base * st.c_mass_est
        r_warm_z = (q_surplus_z * 3600.0) / np.maximum(1.0, c_eff_z)

        # Per-zone recovery hours from current (T_air, T_mass), aggregated per AHU!
        def_air = np.maximum(0.0, (zlo_c + 0.10) - st.t_air_now)
        def_mass = np.maximum(0.0, (zlo_c - 0.60) - st.t_mass_now)
        e_req_base = c_air * def_air + slab_frac_base * st.c_mass_est * def_mass
        e_req_soak = c_air * def_air + slab_frac_rec * st.c_mass_est * def_mass
        t_heat_base_z = np.where(def_air > 0.05, e_req_base / np.maximum(1.0, q_surplus_z * 3600.0), 0.0)
        t_heat_z = np.where(def_air > 0.05, e_req_soak / np.maximum(1.0, q_surplus_z * 3600.0), 0.0)

        t_heat_base_k = np.zeros(K, dtype=np.float64)
        np.maximum.at(t_heat_base_k, z_ahu, t_heat_base_z)
        t_heat_k = np.zeros(K, dtype=np.float64)
        np.maximum.at(t_heat_k, z_ahu, t_heat_z)

        # Per-AHU slowest warm-up rate & coldest zone air temp
        r_warm_k = np.full(K, 99.0, dtype=np.float64)
        np.minimum.at(r_warm_k, z_ahu, r_warm_z)
        r_warm_k = np.maximum(0.25, r_warm_k)

        min_t_k = np.full(K, 350.0, dtype=np.float64)
        np.minimum.at(min_t_k, z_ahu, st.t_air_now)

        # Per-AHU thermodynamically optimal freeze-guard (uses base un-soaked recovery time so weekends stay free-float!)
        if self.weekend_free_float:
            max_drop_k = np.clip(self.fg_hours_mult * r_warm_k, 5.0, 26.0)
            fg_floor_k = np.maximum(266.15, c_lo - max_drop_k)
            fg_cold_ok = (t_out < 258.15) | (t_heat_base_k >= 6.0)
            fg_active_k = fg_cold_ok & ((min_t_k < fg_floor_k) | (t_heat_base_k >= 6.5))
        else:
            max_drop_k = np.clip(0.70 * 6.5 * r_warm_k, 4.0, 14.0)
            fg_floor_k = c_lo - max_drop_k
            fg_cold_ok = t_out < 263.15
            fg_active_k = fg_cold_ok & (min_t_k < fg_floor_k)

        # Per-AHU slab-aware cooling pull-down lead time in hot weather (tau-normalized + soak-aware!)
        def_cool_air = np.maximum(0.0, st.t_air_now - (zhi_c - 0.12))
        def_cool_mass = np.maximum(0.0, st.t_mass_now - (zhi_c + 0.10))
        t_cool_k = np.zeros(K, dtype=np.float64)
        if float(np.max(def_cool_air)) > 0.05 or float(np.max(def_cool_mass)) > 0.25:
            q_cool_cap = AIR_RHO_CP * st.q_max * ahu_share * math.sqrt(0.65) * 9.5
            q_cool_gain = np.maximum(0.0, st.ua_est * (max(t_out, t_out_arr) - zhi_c) + np.maximum(0.0, st.q_int_est))
            q_cool_surplus = np.maximum(120.0, q_cool_cap - q_cool_gain)
            cool_slab_rec = float(np.clip(0.35 * tau_norm * soak_mult, 0.18, 2.0))
            e_cool_z = c_air * def_cool_air + cool_slab_rec * st.c_mass_est * def_cool_mass
            t_cool_z = np.where((def_cool_air > 0.05) | (def_cool_mass > 0.25), e_cool_z / np.maximum(1.0, q_cool_surplus * 3600.0), 0.0)
            np.maximum.at(t_cool_k, z_ahu, t_cool_z)
            if t_out > 301.15 and max_hot_def_v4 > 0.35:
                ahu_hot_def = np.zeros(K, dtype=np.float64)
                np.maximum.at(ahu_hot_def, z_ahu, def_cool_air)
                t_cool_k = np.where(ahu_hot_def > 0.35, np.maximum(t_cool_k, v4_cool_lead_h * (0.75 + 0.25 * soak_mult)), t_cool_k)

        t_req_raw_k = np.maximum(t_heat_k, t_cool_k)
        need_any_def_k = np.zeros(K, dtype=bool)
        np.logical_or.at(need_any_def_k, z_ahu, (def_air > 0.05) | (def_cool_air > 0.05))
        t_req_k = np.where(
            (t_req_raw_k > 0.01) | need_any_def_k,
            np.clip(t_req_raw_k + self.precond_buffer_h, self.precond_buffer_h, 8.5),
            0.0,
        )

        # Just-in-time boiler precharge lead timed to the earliest-waking heating AHU
        max_t_heat_h = float(np.max(t_heat_k))
        t_pre_tgt = 344.0 if t_out < 268.15 else (334.0 if t_out < 278.15 else 324.0)
        if st.is_ashp or (max_t_heat_h <= 0.01 and max_cold_def_v4 < 0.25):
            t_precharge_h = 0.0
        else:
            slew_h = max(0.0, (t_pre_tgt - st.t_hw_obs) / 28.0) + 0.10
            max_heat_req_h = float(np.max(np.where(t_heat_k > 0.02, t_req_k, 0.0)))
            t_precharge_h = float(np.clip(max(max_heat_req_h, 0.20) + slew_h, 0.25, 9.0))

        return fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt

    def _build_admm_schedule(
        self,
        *,
        st: ObserverStateV2,
        cont_hour: float,
        dow: int,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build 12-block (12 h) occupancy, pricing, OAT, and band schedules."""
        B = ADMM_N_BLOCKS
        ms = float(self.p.morning_start_hour)
        es = float(self.p.evening_start_hour)

        occ_b = np.zeros(B, dtype=np.float64)
        c_cool_b = np.zeros(B, dtype=np.float64)
        c_heat_b = np.zeros(B, dtype=np.float64)
        t_out_b = np.zeros(B, dtype=np.float64)
        zlo_b = np.repeat(zlo_c[:, None], B, axis=1)
        zhi_b = np.repeat(zhi_c[:, None], B, axis=1)

        fc = st.t_out_forecast_12h
        for b in range(B):
            m_b = float(ADMM_BLOCK_STEPS[b])
            mid_step = min(fc.size - 1, int(ADMM_BLOCK_MIDS[b]))
            tout_here = float(fc[mid_step])
            t_out_b[b] = tout_here

            t_hr = cont_hour + (float(ADMM_BLOCK_MIDS[b]) + 0.5) * STEP_HOURS
            day_off = int(t_hr // 24.0)
            d_b = (dow + day_off) % 7
            hr_b = t_hr % 24.0
            in_work = (d_b < 5) and (ms <= hr_b < es)
            w_o = 0.0
            if in_work:
                if day_off == 0 and (st.is_holiday_full or st.all_departed_full):
                    w_o = 0.0 if self.enable_full_unocc_shutoff else 0.30
                else:
                    w_o = 1.0
            occ_b[b] = w_o

            le, lg = exact_combined_marginal_weights(hr_b, d_b, self.n_ahus)
            le *= self.elec_weight_scale
            lg *= self.gas_weight_scale
            mean_zhi = float(np.mean(zhi_c))
            if tout_here < mean_zhi - 2.0:
                econ_disc = 0.06
            else:
                # Exact DX COP + 30% hot outdoor-air intake cooling overhead
                econ_disc = (1.0 + 0.30 * max(0.0, tout_here - mean_zhi) / 10.0) / 3.5
            c_cool_b[b] = m_b * le * econ_disc
            if st.is_ashp:
                cop = float(np.clip(3.2 + 0.05 * ((tout_here - 273.15) - 7.0), 1.0, 5.0))
                c_heat_b[b] = m_b * (le / cop)
            else:
                c_heat_b[b] = m_b * (lg / 0.90)

        return occ_b, c_cool_b, c_heat_b, t_out_b, zlo_b, zhi_b

    def _solve_12block_admm(
        self,
        *,
        st: ObserverStateV2,
        cont_hour: float,
        dow: int,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized batched (V, 12, 12) 2R2C ADMM Economic MPC over 12 hours."""
        V = self.n_zones
        if V == 0:
            return np.zeros(0), np.zeros(0)

        B = ADMM_N_BLOCKS
        occ_b, c_cool_b, c_heat_b, t_out_b, zlo_b, zhi_b = self._build_admm_schedule(
            st=st, cont_hour=cont_hour, dow=dow, zlo_c=zlo_c, zhi_c=zhi_c
        )
        if not np.any(occ_b > 0.0):
            return np.zeros(V, dtype=np.float64), np.zeros(V, dtype=np.float64)

        denom = np.maximum(st.alpha + st.g_mass, 1e-6)
        b_a = 1.0 / denom
        beta = float(st.beta_eff)
        m00_1 = (st.alpha - st.ua_est) * b_a
        m01_1 = st.g_mass * b_a
        m10_1 = beta * m00_1
        m11_1 = (1.0 - beta) + beta * m01_1
        c0_1 = b_a
        c1_1 = beta * b_a

        def _compose(p1, p2):
            a00_1, a01_1, a10_1, a11_1, cc0_1, cc1_1, w0_1, w1_1, q_1 = p1
            a00_2, a01_2, a10_2, a11_2, cc0_2, cc1_2, w0_2, w1_2, q_2 = p2
            return (
                a00_2 * a00_1 + a01_2 * a10_1,
                a00_2 * a01_1 + a01_2 * a11_1,
                a10_2 * a00_1 + a11_2 * a10_1,
                a10_2 * a01_1 + a11_2 * a11_1,
                a00_2 * cc0_1 + a01_2 * cc1_1 + cc0_2,
                a10_2 * cc0_1 + a11_2 * cc1_1 + cc1_2,
                w0_1 + w0_2 * a00_1 + w1_2 * a10_1,
                w1_1 + w0_2 * a01_1 + w1_2 * a11_1,
                q_1 + w0_2 * cc0_1 + w1_2 * cc1_1 + q_2,
            )

        p1 = (m00_1, m01_1, m10_1, m11_1, c0_1, c1_1, m00_1, m01_1, b_a)
        p2 = _compose(p1, p1)
        p3 = _compose(p2, p1)
        p4 = _compose(p2, p2)
        p6 = _compose(p4, p2)
        p12 = _compose(p6, p6)
        p18 = _compose(p12, p6)
        p24 = _compose(p12, p12)
        p36 = _compose(p24, p12)
        block_ops = (p1, p1, p1, p2, p3, p4, p6, p12, p18, p24, p36, p36)

        u_scale = np.maximum(500.0, st.alpha)
        G_a = np.zeros((V, B, B), dtype=np.float64)
        x_a = np.zeros((V, B), dtype=np.float64)
        x_m = np.zeros((V, B), dtype=np.float64)

        ta_free = np.zeros((V, B), dtype=np.float64)
        tf_a = st.t_air_now.copy()
        tf_m = st.t_mass_now.copy()
        q_int_base = st.q_load - st.ua_est * (st.t_out - st.t_air_now)

        for b in range(B):
            n_st_f = float(ADMM_BLOCK_STEPS[b])
            a00, a01, a10, a11, cc0, cc1, w0, w1, qb = block_ops[b]
            f_b = st.ua_est * float(t_out_b[b]) + q_int_base
            ta_free[:, b] = (w0 * tf_a + w1 * tf_m + qb * f_b) / n_st_f
            tf_a_next = a00 * tf_a + a01 * tf_m + cc0 * f_b
            tf_m_next = a10 * tf_a + a11 * tf_m + cc1 * f_b
            tf_a, tf_m = tf_a_next, tf_m_next

            if b > 0:
                G_a[:, b, :b] = (w0[:, None] * x_a[:, :b] + w1[:, None] * x_m[:, :b]) / n_st_f
                xa_n = a00[:, None] * x_a[:, :b] + a01[:, None] * x_m[:, :b]
                xm_n = a10[:, None] * x_a[:, :b] + a11[:, None] * x_m[:, :b]
                x_a[:, :b] = xa_n
                x_m[:, :b] = xm_n
            G_a[:, b, b] = (qb * u_scale) / n_st_f
            x_a[:, b] = cc0 * u_scale
            x_m[:, b] = cc1 * u_scale

        q_heat_max = self._compute_plant_heat_cap_z(st, zlo_c)
        q_cool_max = np.maximum(500.0, AIR_RHO_CP * st.q_max * 12.0)
        u_max = q_heat_max / u_scale
        u_min = -q_cool_max / u_scale
        c_h = c_heat_b[None, :] * u_scale[:, None]
        c_c = c_cool_b[None, :] * u_scale[:, None]

        m_f = ADMM_BLOCK_STEPS.astype(np.float64)[None, :]
        occ_mask_b = (occ_b > 0.0)[None, :]
        s_b = 0.6 * occ_b[None, :] * m_f / (max(1, V) * PRODUCTIVITY_KNEE_K)
        rho_T = 0.05
        rho_u = 0.02

        GtG = np.einsum("vbi,vbj->vij", G_a, G_a)
        eye_B = np.eye(B, dtype=np.float64)[None, :, :]
        H_inv = np.linalg.inv(rho_T * GtG + rho_u * eye_B)

        z_T = np.where(occ_mask_b, np.clip(ta_free, zlo_b, zhi_b), ta_free)
        z_u = np.zeros((V, B), dtype=np.float64)
        y_T = np.zeros((V, B), dtype=np.float64)
        y_u = np.zeros((V, B), dtype=np.float64)

        for _ in range(self.admm_iters):
            rhs_T = z_T - ta_free - y_T
            rhs = rho_T * np.einsum("vbi,vb->vi", G_a, rhs_T) + rho_u * (z_u - y_u)
            u = np.einsum("vij,vj->vi", H_inv, rhs)

            T_hat = ta_free + np.einsum("vbi,vb->vi", G_a, u)

            r_T = T_hat + y_T
            step_T = s_b / rho_T
            z_occ = np.where(
                r_T > zhi_b + step_T,
                r_T - step_T,
                np.where(
                    r_T > zhi_b,
                    zhi_b,
                    np.where(
                        r_T < zlo_b - step_T,
                        r_T + step_T,
                        np.where(r_T < zlo_b, zlo_b, r_T),
                    ),
                ),
            )
            z_T = np.where(occ_mask_b, z_occ, r_T)

            a_u = u + y_u
            z_pos = np.clip(a_u - c_h / rho_u, 0.0, u_max[:, None])
            z_neg = np.clip(a_u + c_c / rho_u, u_min[:, None], 0.0)
            z_u = np.where(a_u > c_h / rho_u, z_pos, np.where(a_u < -c_c / rho_u, z_neg, 0.0))

            y_T += T_hat - z_T
            y_u += u - z_u

        shift_0 = np.clip(z_T[:, 0] - np.clip(st.t_air_now, zlo_c, zhi_c), -0.35, 0.35)

        # Signed TOU price-arbitrage delta on thermal mass (reward / K)
        # Positive price increase ahead in cooling -> reward cooler slab now (positive lam_m)
        lam_m_out = np.zeros(V, dtype=np.float64)
        c_cool_now = c_cool_b[0] / max(1.0, float(ADMM_BLOCK_STEPS[0]))
        c_cool_fut = float(np.mean(c_cool_b[6:10] / ADMM_BLOCK_STEPS[6:10]))
        c_heat_now = c_heat_b[0] / max(1.0, float(ADMM_BLOCK_STEPS[0]))
        c_heat_fut = float(np.mean(c_heat_b[6:10] / ADMM_BLOCK_STEPS[6:10]))
        dc_cool = max(0.0, c_cool_fut - c_cool_now)
        dc_heat = max(0.0, c_heat_fut - c_heat_now)
        fut_heat = np.sum(np.maximum(0.0, z_u[:, 1:9] * u_scale[:, None]), axis=1)
        fut_cool = np.sum(np.maximum(0.0, -z_u[:, 1:9] * u_scale[:, None]), axis=1)
        c_m_step = st.c_mass_est / DT_SEC
        lam_m_out = np.where(
            fut_cool > fut_heat + 300.0,
            c_m_step * dc_cool * 0.5,
            np.where(fut_heat > fut_cool + 300.0, -c_m_step * dc_heat * 0.5, 0.0),
        )
        return shift_0, np.clip(lam_m_out, -0.001, 0.001)

    @staticmethod
    def _solve_kkt_hws(
        *,
        q_rht_req_z: np.ndarray,
        t_sa_z: np.ndarray,
        t_hw_obs: float,
        t_hw_min: float,
        t_hw_max: float,
        dp_min: float,
        dp_max: float,
        is_ashp: bool,
        lam_e: float,
        lam_g: float,
        tank_loss_w_per_k: float,
    ) -> tuple[float, float]:
        """Vectorized exact-physics KKT optimal (T_hw*, dp*) balancing pump power vs tank loss."""
        mask = q_rht_req_z > 1.0
        if not np.any(mask):
            return (t_hw_min if is_ashp else 310.0), max(dp_min, 0.0)

        q_req = q_rht_req_z[mask][None, :]
        t_sa_m = t_sa_z[mask][None, :]
        kv_cap = WATER_RHO_CP * VAV_REHEAT_KV_SI

        if is_ashp:
            gap_max = np.maximum(1.0, t_hw_max - t_sa_m)
            sqrt_dp = float(np.max(q_req / np.maximum(1.0, kv_cap * gap_max)))
            dp_opt = float(np.clip(1.05 * (sqrt_dp * sqrt_dp), max(dp_min, 1.0), dp_max))
            return float(t_hw_max), dp_opt

        t_cand = np.linspace(max(316.0, t_hw_min), t_hw_max, 11, dtype=np.float64)[:, None]
        gap = np.maximum(1.0, t_cand - t_sa_m)
        cw_need = q_req / gap
        sqrt_dp_req = np.max(cw_need / max(kv_cap, 1e-6), axis=1)
        dp_req = 1.05 * (sqrt_dp_req * sqrt_dp_req)
        infeas = np.maximum(0.0, dp_req - dp_max)
        dp_clamped = np.minimum(dp_max, np.maximum(max(dp_min, 1.0), dp_req))

        total_flow_m3s = np.sum(cw_need, axis=1) / WATER_RHO_CP
        p_pump = total_flow_m3s * (dp_clamped * 1.0e5) / 0.98
        thw_1d = t_cand[:, 0]
        p_loss = tank_loss_w_per_k * np.maximum(0.0, thw_1d - 293.15)
        costs = lam_e * p_pump + lam_g * p_loss + 1e3 * lam_e * infeas
        idx = int(np.argmin(costs))
        best_thw = float(thw_1d[idx])
        best_dp = float(dp_clamped[idx])
        return float(np.clip(best_thw, t_hw_min, t_hw_max)), float(np.clip(best_dp, dp_min, dp_max))

    def _evaluate_all_ahus_switched(
        self,
        *,
        st: ObserverStateV2,
        zlo: np.ndarray,
        zhi: np.ndarray,
        zlo_t: np.ndarray,
        zhi_t: np.ndarray,
        c_lo: float,
        occ_w_now: float | np.ndarray,
        occ_w_fut: float,
        end_taper: float,
        hws_on: int,
        t_hw_eff: float,
        dp_bar: float,
        lam_e: float,
        lam_rht: float,
        lam_e_rec: float,
        lam_rht_rec: float,
        is_active_occ: bool,
        lambda_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass (C, K, V) vectorized Trim + Optional Synchronized Bi-Directional Pulse-Coast."""
        K = self.n_ahus
        V = self.n_zones
        z_zero = np.zeros(V, dtype=np.float64)
        z_min_d = np.full(V, MIN_DAMPER, dtype=np.float64)
        k_zero_i = np.zeros(K, dtype=np.int32)
        k_zero_f = np.zeros(K, dtype=np.float64)
        k_one_f = np.ones(K, dtype=np.float64)
        occ_w_k = np.broadcast_to(np.asarray(occ_w_now, dtype=np.float64), (K,))
        if K == 0 or V == 0 or not np.any(occ_w_k > 0.0):
            t_ret = self._ahu_area_mat @ st.t_air_now if (K > 0 and V > 0) else np.full(K, 294.0)
            return k_zero_i, self._ahu_sat_mins.copy(), k_zero_f, k_one_f, t_ret, z_min_d, z_zero, z_zero

        tf = np.where(np.isfinite(st.t_free_next), st.t_free_next, st.t_air_now)
        c_err0 = np.maximum(0.0, tf - (zhi - 0.05))
        h_err0 = np.maximum(0.0, (zlo + 0.05) - tf)
        c_err_in = np.maximum(0.0, tf - zhi_t)
        h_err_in = np.maximum(0.0, zlo_t - tf)

        if not (np.any(c_err0 > 0.0) or np.any(h_err0 > 0.0) or np.any(c_err_in > 0.0) or np.any(h_err_in > 0.0)):
            t_ret = self._ahu_area_mat @ st.t_air_now
            return k_zero_i, self._ahu_sat_mins.copy(), k_zero_f, k_one_f, t_ret, z_min_d, z_zero, z_zero

        eff_c = np.zeros(K, dtype=np.float64)
        eff_h = np.zeros(K, dtype=np.float64)
        np.maximum.at(eff_c, self._z_ahu_idx, np.maximum(c_err0, c_err_in))
        np.maximum.at(eff_h, self._z_ahu_idx, np.maximum(h_err0, h_err_in))
        need_cool = (eff_c > 0.0) & (occ_w_k > 0.0)
        need_heat = (eff_h > 0.0) & (hws_on != 0) & (occ_w_k > 0.0)
        need_any = need_cool | need_heat

        t_ret = self._ahu_area_mat @ st.t_air_now  # (K,)
        t_out = float(st.t_out)
        sat_min = self._ahu_sat_mins
        sat_max = self._ahu_sat_maxs
        p_max = self._ahu_p_maxs

        # Analytical exact minimum continuous static pressure P_req (Pa) per AHU for EACH of the
        # 5 mixed-mode cooling SAT levels (sat_min, 288, 291, 294, 296.5 K) + heating trim.
        # Eliminates discrete pressure-grid quantization waste while preserving warm mixed-mode SATs.
        z_ahu = self._z_ahu_idx
        dk_z = st.alpha + st.g_mass
        q_max_safe = np.maximum(st.q_max, 1e-4)

        sat_levels_5 = np.vstack(
            [
                sat_min,
                np.full(K, 288.0, dtype=np.float64),
                np.full(K, 291.0, dtype=np.float64),
                np.full(K, 294.0, dtype=np.float64),
                np.full(K, 296.5, dtype=np.float64),
            ]
        )
        sat_levels_5 = np.minimum(sat_max[None, :], np.maximum(sat_min[None, :], sat_levels_5))

        dt_out = t_ret - t_out
        if np.any(dt_out > 1e-3):
            econ_t5 = sat_levels_5 if self.enable_full_economizer else np.maximum(sat_levels_5, c_lo - 1.0)
            econ_ok5 = (dt_out[None, :] > max(1e-3, MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)) & (t_ret[None, :] > econ_t5)
            f_oa5 = np.minimum(1.0, np.maximum(0.30, (t_ret[None, :] - econ_t5) / np.maximum(dt_out[None, :], 1e-3)))
            rec5_eff = np.minimum(np.where(econ_ok5, np.minimum(1.0, np.maximum(0.0, 1.0 - f_oa5)), 1.0), 0.70)
        else:
            rec5_eff = np.full((5, K), 0.70, dtype=np.float64)
        tsa_5_k = np.minimum(rec5_eff * t_ret[None, :] + (1.0 - rec5_eff) * t_out, sat_levels_5)

        tsa_5_v = tsa_5_k[:, z_ahu]
        coolable_5 = (tf[None, :] > zhi_t[None, :]) & (tsa_5_v < (zhi_t[None, :] - 0.1))
        q_req_c5 = np.where(
            coolable_5,
            dk_z[None, :] * np.maximum(0.0, tf[None, :] - zhi_t[None, :])
            / np.maximum(1.0, AIR_RHO_CP * np.maximum(0.5, zhi_t[None, :] - tsa_5_v)),
            0.0,
        )
        p_req_c5_v = DESIGN_STATIC_PRESSURE_PA * ((q_req_c5 / q_max_safe[None, :]) ** 2)
        p_req_cool_5 = np.full((5, K), MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        for j in range(5):
            np.maximum.at(p_req_cool_5[j], z_ahu, p_req_c5_v[j])
        p_req_cool_5 = np.clip(p_req_cool_5 * 1.04, MIN_STATIC_PRESSURE_PA, p_max[None, :])

        t_dis_cap_z = np.minimum(MAX_DISCHARGE_AIR_K, np.maximum(zlo_t + 2.0, t_hw_eff - 2.0))
        q_req_h_z = dk_z * np.maximum(0.0, zlo_t - tf) / np.maximum(1.0, AIR_RHO_CP * np.maximum(1.0, t_dis_cap_z - zlo_t))
        p_req_h_z = DESIGN_STATIC_PRESSURE_PA * ((q_req_h_z / q_max_safe) ** 2)
        p_req_heat_k = np.full(K, MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        np.maximum.at(p_req_heat_k, z_ahu, p_req_h_z)
        p_req_heat_k = np.clip(p_req_heat_k * 1.04, MIN_STATIC_PRESSURE_PA, p_max)

        # Candidate templates broadcast to (C, K):
        #   0      : ALL_OFF
        #   1..5   : Cooling Trim at P = 200 Pa across 5 SAT levels (sat_min, 288, 291, 294, 296.5 K)
        #   6..10  : Cooling Trim at exact continuous P_req(SAT_j) across all 5 SAT levels
        #   11     : Cooling Trim high-capacity fallback (sat_min, p_max)
        #   12..15 : Heating Trim (P=200, exact P_req_heat, mid, p_max)
        #   16..19 : Optional Pulse-Coast templates (only allocated when enable_pulse_coast=True)
        C = 20 if self.enable_pulse_coast else 16
        c_on = np.ones((C, K), dtype=np.int32)
        c_on[0, :] = 0
        # mode: 0=OFF, 1=Cool, 2=Heat, 3=SyncBiPulse
        mode_base = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2]
        depth_base = [0.0] * 16
        if self.enable_pulse_coast:
            mode_base += [1, 1, 2, 3]
            depth_base += [0.35, 0.55, 0.45, 0.45]
        c_mode = np.array(mode_base, dtype=np.int32)[:, None] * np.ones((1, K), dtype=np.int32)
        c_depth = np.array(depth_base, dtype=np.float64)[:, None] * np.ones((1, K))

        c_sat = np.empty((C, K), dtype=np.float64)
        c_sat[0] = sat_min
        c_sat[1:6] = sat_levels_5
        c_sat[6:11] = sat_levels_5
        c_sat[11] = sat_min
        c_sat[12:16] = sat_max
        if self.enable_pulse_coast:
            c_sat[16] = sat_min
            c_sat[17] = np.maximum(sat_min, c_lo - 1.0)
            c_sat[18] = sat_max
            c_sat[19] = np.where(need_cool, np.maximum(sat_min, t_ret - 8.0), sat_max)
        c_sat = np.minimum(sat_max[None, :], np.maximum(sat_min[None, :], c_sat))

        c_p = np.full((C, K), MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        c_p[0, :] = 0.0
        c_p[6:11, :] = p_req_cool_5
        c_p[11, :] = p_max
        c_p[13, :] = p_req_heat_k
        c_p[14, :] = np.minimum(p_max, np.maximum(MIN_STATIC_PRESSURE_PA, 0.5 * (p_req_heat_k + p_max)))
        c_p[15, :] = p_max
        if self.enable_pulse_coast:
            c_p[16, :] = np.minimum(p_max, 350.0)
            c_p[18, :] = np.minimum(p_max, 250.0)
            c_p[19, :] = np.minimum(p_max, 350.0)
        c_p[1:, :] = np.minimum(p_max[None, :], np.maximum(MIN_STATIC_PRESSURE_PA, c_p[1:, :]))

        # Exact economizer recirculation across (C, K) + warm-OA free heating when t_out > t_ret
        c_rec = np.ones((C, K), dtype=np.float64)
        cool_econ_ck = (c_mode == 1) | ((c_mode == 3) & need_cool[None, :])
        if np.any(dt_out > 1e-3):
            econ_t = c_sat if self.enable_full_economizer else np.maximum(c_sat, c_lo - 1.0)
            econ_ok = cool_econ_ck & (dt_out[None, :] > np.maximum(1e-3, c_p * ECON_K_PER_PA)) & (t_ret[None, :] > econ_t)
            f_oa = np.minimum(1.0, np.maximum(0.30, (t_ret[None, :] - econ_t) / np.maximum(dt_out[None, :], 1e-3)))
            c_rec = np.where(econ_ok, np.minimum(1.0, np.maximum(0.0, 1.0 - f_oa)), 1.0)
        if self.enable_full_economizer and np.any(-dt_out > 0.5):
            heat_econ_ok = (c_mode == 2) & ((lam_rht * AIR_RHO_CP * (-dt_out[None, :])) > (lam_e * c_p / 0.9))
            c_rec = np.where(heat_econ_ok, 0.0, c_rec)
        c_rec_eff = np.minimum(c_rec, 0.70)
        c_tmix = c_rec_eff * t_ret[None, :] + (1.0 - c_rec_eff) * t_out
        c_tsa = np.minimum(c_tmix, c_sat)

        # Broadcast AHU quantities -> (C, V)
        zv_on = c_on[:, z_ahu]
        zv_mode = c_mode[:, z_ahu]
        zv_depth = c_depth[:, z_ahu]
        zv_tsa = c_tsa[:, z_ahu]
        zv_p_eff = np.maximum(c_p[:, z_ahu], MIN_STATIC_PRESSURE_PA)

        ak = st.alpha
        gm = st.g_mass
        ua = st.ua_est
        dk = ak + gm
        qm = st.q_max
        beta = float(st.beta_eff)
        q_int_cur = st.q_load - ua * (t_out - st.t_air_now)
        drift_z = tf - st.t_air_now  # >0 warming zone, <0 cooling zone

        band_w = np.maximum(0.4, zhi - zlo)[None, :]
        zlo_b = zlo[None, :]
        zhi_b = zhi[None, :]
        zlo_t_b = zlo_t[None, :]
        zhi_t_b = zhi_t[None, :]

        is_cool_p = (zv_mode == 1) & (zv_depth > 0.0)
        is_heat_p = (zv_mode == 2) & (zv_depth > 0.0)
        is_bi_p = (zv_mode == 3) & (zv_depth > 0.0)
        warm_drift = drift_z[None, :] >= -0.01
        cool_drift = drift_z[None, :] <= 0.01

        # Synchronized pulse targets: push zones to the far side of the 3.0 K deadband AGAINST their drift!
        zhi_t0 = np.where(
            is_cool_p | (is_bi_p & warm_drift),
            np.maximum(zlo_t_b + 0.15, zhi_t_b - zv_depth * band_w),
            zhi_t_b,
        )
        zlo_t0 = np.where(
            is_heat_p | (is_bi_p & cool_drift),
            np.minimum(zhi_t_b - 0.15, zlo_t_b + zv_depth * band_w),
            zlo_t_b,
        )
        # Prevent contradictory overlap on any individual zone
        zhi_t0 = np.maximum(zlo_t0 + 0.10, zhi_t0)

        g_full = AIR_RHO_CP * qm[None, :] * np.sqrt(zv_p_eff / DESIGN_STATIC_PRESSURE_PA)
        g_min = MIN_DAMPER * g_full

        cool_m = (zv_on == 1) & (tf[None, :] > zhi_t0) & (zv_tsa < (zhi_t0 - 0.1))
        d_cool = np.minimum(
            1.0,
            np.maximum(MIN_DAMPER, dk[None, :] * (tf[None, :] - zhi_t0) / np.maximum((zhi_t0 - zv_tsa) * g_full, 1e-6)),
        )

        t_vent = (dk[None, :] * tf[None, :] + g_min * zv_tsa) / np.maximum(dk[None, :] + g_min, 1e-6)
        heat_m = (~cool_m) & (zv_on == 1) & (hws_on != 0) & (t_vent < zlo_t0) & (t_hw_eff > zv_tsa + 1.0)

        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.1))
        q_net_req = dk[None, :] * (zlo_t0 - tf[None, :])
        g_peak = cw_max * np.maximum(0.0, t_hw_eff - zv_tsa) / np.maximum(0.5, MAX_DISCHARGE_AIR_K - zv_tsa)
        denom_35 = MAX_DISCHARGE_AIR_K - zlo_t0
        g_req_35 = np.where(denom_35 > 0.5, np.maximum(g_min, q_net_req / np.maximum(denom_35, 0.5)), g_min)
        g_heat = np.minimum(g_full, np.maximum(g_min, np.minimum(g_req_35, 0.98 * g_peak)))
        d_heat = np.minimum(1.0, np.maximum(MIN_DAMPER, g_heat / np.maximum(g_full, 1e-6)))
        q_rht_req = np.maximum(0.0, q_net_req + g_heat * (zlo_t0 - zv_tsa))
        r_heat = np.minimum(1.0, np.maximum(0.0, q_rht_req / np.maximum(cw_max * np.maximum(1.0, t_hw_eff - zv_tsa), 1e-6)))

        damper_0 = np.where(zv_on == 1, np.where(cool_m, d_cool, np.where(heat_m, d_heat, MIN_DAMPER)), MIN_DAMPER)
        reheat_0 = np.where((zv_on == 1) & heat_m, r_heat, 0.0)

        # Forward implicit step 0 physics batched across (C, V) -> project to (C, K)
        zone_mask_T = self._ahu_zone_mask.T  # (V, K)
        q_unrest = damper_0 * qm[None, :] * np.sqrt(zv_p_eff / DESIGN_STATIC_PRESSURE_PA)
        q_sum_ck = q_unrest @ zone_mask_T
        caps = np.maximum(st.ahu_max_flow, 1e-3)[None, :]
        flow_ratio_ck = np.minimum(1.0, caps / np.maximum(q_sum_ck, 1e-9))
        q_actual = np.where(zv_on == 1, q_unrest * flow_ratio_ck[:, z_ahu], 0.0)
        q_tot_ck = np.where(c_on == 1, np.minimum(caps, q_sum_ck), 0.0)
        g_air_0 = AIR_RHO_CP * q_actual

        if hws_on != 0 and dp_bar > 0.0:
            gap_0 = np.maximum(0.0, t_hw_eff - zv_tsa)
            hr_0 = np.maximum(0.0, MAX_DISCHARGE_AIR_K - zv_tsa)
            cw_0 = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.0)) * reheat_0
            eff_0 = np.where(
                (zv_on == 1) & (gap_0 > 1e-6) & (hr_0 > 0.0),
                np.minimum(1.0, np.minimum(cw_0 / np.maximum(g_air_0, 1e-6), hr_0 / np.maximum(gap_0, 1e-6))),
                0.0,
            )
            q_rht_0 = eff_0 * g_air_0 * gap_0
            p_pump_ck = np.where(c_on == 1, ((cw_0 @ zone_mask_T) / WATER_RHO_CP) * (dp_bar * 1.0e5) / 0.98, 0.0)
        else:
            q_rht_0 = np.zeros_like(g_air_0)
            p_pump_ck = np.zeros((C, K), dtype=np.float64)

        ta = (dk[None, :] * tf[None, :] + g_air_0 * zv_tsa + q_rht_0) / np.maximum(dk[None, :] + g_air_0, 1e-6)
        tm = (1.0 - beta) * st.t_mass_now[None, :] + beta * ta

        p_fan_ck = np.where(c_on == 1, q_tot_ck * (1.0 + (1.0 - c_rec_eff)) * c_p / 0.9, 0.0)
        p_ac_ck = np.where(c_on == 1, q_tot_ck * AIR_RHO_CP * np.maximum(0.0, c_tmix - c_tsa) / 3.5, 0.0)
        q_rht_ck = q_rht_0 @ zone_mask_T

        # Per-AHU deficit-aware energy weights: near-exact competition weights when in-band (enables
        # intermittent coasting & minimal parasitic OA), dropping to recovery weights if any zone is >0.6 K OOB!
        max_oob_k = np.zeros(K, dtype=np.float64)
        np.maximum.at(max_oob_k, z_ahu, np.maximum(np.maximum(0.0, zlo - tf), np.maximum(0.0, tf - zhi)))
        in_recovery_k = (not is_active_occ) | (max_oob_k >= 0.60)
        lam_e_k = np.where(in_recovery_k, lam_e_rec, lam_e)[None, :]
        lam_rht_k = np.where(in_recovery_k, lam_rht_rec, lam_rht)[None, :]

        if self.vent_debt_weight > 0.0 and is_active_occ and t_out < (c_lo - 3.0):
            # Only charge cold-ventilation debt on AHUs operating smoothly in-band (never during recovery!)
            inband_cold_vent = (zv_on == 1) & (reheat_0 < 0.01) & (tf[None, :] < (zhi_b - 0.5)) & (zv_tsa < tf[None, :])
            q_vd_raw = np.where(inband_cold_vent, g_air_0 * np.maximum(0.0, tf[None, :] - zv_tsa), 0.0) @ zone_mask_T
            q_vd_ck = np.where(in_recovery_k[None, :], 0.0, self.vent_debt_weight * q_vd_raw)
        else:
            q_vd_ck = 0.0

        reg_scale_now_k = (0.6 * occ_w_k / V)[None, :]
        dev_0 = np.maximum(0.0, np.maximum(zlo_b - ta, ta - zhi_b))
        reg_ck = self._regret_vec(dev_0) @ zone_mask_T
        total_loss_ck = reg_scale_now_k * reg_ck + lam_e_k * (p_fan_ck + p_ac_ck + p_pump_ck) + lam_rht_k * (q_rht_ck + q_vd_ck)

        # Multi-step exact-physics coasting rollout + Energy-Conservation Terminal Value across (C, V) -> (C, K)
        if self.enable_pulse_coast and occ_w_fut > 0.0:
            area_mat_T = self._ahu_area_mat.T  # (V, K)
            q_min_tot_k = (qm @ zone_mask_T) * MIN_DAMPER * math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
            zlo_fut = zlo_b + 0.03
            zhi_fut = zhi_b - 0.03
            reg_scale_fut = 0.6 * occ_w_fut / V
            inv_dk = 1.0 / np.maximum(dk, 1e-6)
            c_ta_h = ((ak - ua) * inv_dk)[None, :]
            c_tm_h = (gm * inv_dk)[None, :]
            c_const_h = ((q_int_cur + ua * t_out) * inv_dk)[None, :]
            for _h in range(1, self.horizon_steps):
                tf_h = c_ta_h * ta + c_tm_h * tm + c_const_h
                h_err = np.maximum(0.0, zlo_fut - tf_h)
                c_err = np.maximum(0.0, tf_h - zhi_fut)
                q_z_h = (dk[None, :] * h_err) @ zone_mask_T
                q_z_c = (dk[None, :] * c_err) @ zone_mask_T
                need_h_ck = (q_z_h > 1.0) | (q_z_c > 1.0)

                t_ret_h = ta @ area_mat_T  # (C, K)
                is_c_h = (q_z_c >= q_z_h) | (hws_on == 0)

                can_econ_h = (t_out < t_ret_h) & ((t_ret_h - t_out) > MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
                t_mix_h = 0.70 * t_ret_h + 0.30 * t_out
                t_sa_c_h = np.maximum(sat_min[None, :], t_ret_h - 10.0)
                q_air_c = np.minimum(
                    caps,
                    np.maximum(q_min_tot_k[None, :], q_z_c / np.maximum(1.0, AIR_RHO_CP * np.maximum(1.5, t_ret_h - t_sa_c_h))),
                )
                p_ac_h = np.where(can_econ_h, 0.0, AIR_RHO_CP * q_air_c * np.maximum(0.0, t_mix_h - t_sa_c_h) / 3.5)
                p_fan_c = q_air_c * np.where(can_econ_h, 1.80, 1.30) * MIN_STATIC_PRESSURE_PA / 0.9
                cost_c_h = lam_e * (p_fan_c + p_ac_h)

                t_sa_h = np.minimum(sat_max[None, :], t_mix_h)
                q_air_h = np.minimum(
                    caps,
                    np.maximum(q_min_tot_k[None, :], q_z_h / np.maximum(1.0, AIR_RHO_CP * np.maximum(2.0, MAX_DISCHARGE_AIR_K - t_ret_h))),
                )
                q_rht_h = q_z_h + AIR_RHO_CP * q_air_h * np.maximum(0.0, t_ret_h - t_sa_h)
                p_fan_h = q_air_h * 1.30 * MIN_STATIC_PRESSURE_PA / 0.9
                cost_h_h = lam_e * p_fan_h + lam_rht * q_rht_h

                dev_h = np.maximum(0.0, np.maximum(zlo_b - tf_h, tf_h - zhi_b))
                reg_h_ck = reg_scale_fut * np.where(need_h_ck, 0.0, self._regret_vec(dev_h) @ zone_mask_T)
                total_loss_ck += (
                    self.pulse_cost_factor * np.where(need_h_ck, np.where(is_c_h, cost_c_h, cost_h_h), 0.0) + reg_h_ck
                )

                need_h_cv = need_h_ck[:, z_ahu]
                ta = np.where(need_h_cv, np.minimum(zhi_fut, np.maximum(zlo_fut, tf_h)), tf_h)
                tm = (1.0 - beta) * tm + beta * ta

            # Exact energy-conservation terminal credit for useful thermal charge in (ta, tm) at step H!
            # Prevents finite-horizon truncation from penalizing slab charging during Pulse-Coast.
            if self.terminal_retention > 0.0 and end_taper > 0.0:
                t_mix_k = 0.70 * t_ret + 0.30 * t_out
                can_econ_k = (t_out < t_ret) & ((t_ret - t_out) > MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
                c_th_cool_k = np.where(
                    can_econ_k,
                    lam_e * (1.80 * MIN_STATIC_PRESSURE_PA / 0.9) / (AIR_RHO_CP * np.maximum(2.0, t_ret - t_out)),
                    lam_e
                    * (
                        np.maximum(0.0, t_mix_k - sat_min) / (3.5 * np.maximum(2.0, t_ret - sat_min))
                        + (1.30 * MIN_STATIC_PRESSURE_PA / 0.9) / (AIR_RHO_CP * np.maximum(2.0, t_ret - sat_min))
                    ),
                )
                t_sa_hk = np.minimum(sat_max, t_mix_k)
                c_th_heat_k = lam_rht * (
                    1.0 + np.maximum(0.0, t_ret - t_sa_hk) / np.maximum(2.0, MAX_DISCHARGE_AIR_K - t_ret)
                ) + lam_e * (1.30 * MIN_STATIC_PRESSURE_PA / 0.9) / (AIR_RHO_CP * np.maximum(2.0, MAX_DISCHARGE_AIR_K - t_ret))

                c_th_cool_z = c_th_cool_k[z_ahu]
                c_th_heat_z = c_th_heat_k[z_ahu]
                c_air_step = ak  # = C_air / DT_SEC (W/K)
                c_mass_step = st.c_mass_est / DT_SEC  # (W/K)
                # Only credit thermal charge aligned with each zone's natural drift direction (warming -> cooler is useful; cooling -> warmer is useful)
                q_stored_w = c_air_step[None, :] * (ta - st.t_air_now[None, :]) + c_mass_step[None, :] * (tm - st.t_mass_now[None, :])
                ret_w = self.terminal_retention * end_taper
                # Cooling-dominated zones (q_load > 50 W): cooler (q_stored_w < 0) saves c_th_cool
                # Heating-dominated zones (q_load < -50 W): warmer (q_stored_w > 0) saves c_th_heat
                term_credit_cv = np.where(
                    st.q_load[None, :] > 50.0,
                    ret_w * c_th_cool_z[None, :] * q_stored_w,
                    np.where(st.q_load[None, :] < -50.0, -ret_w * c_th_heat_z[None, :] * q_stored_w, 0.0),
                )
                total_loss_ck += term_credit_cv @ zone_mask_T

        if self.enable_admm_mpc and occ_w_fut > 0.0:
            term_m = (lambda_m[None, :] * (tm - st.t_mass_now[None, :])) @ zone_mask_T
            total_loss_ck += term_m

        invalid = np.zeros((C, K), dtype=bool)
        invalid[1:12, ~need_cool] = True
        invalid[12:16, ~need_heat] = True
        if self.enable_pulse_coast:
            invalid[16:18, ~need_cool] = True
            invalid[17, t_out >= (t_ret - 2.0)] = True
            invalid[18, ~need_heat] = True
            invalid[19, ~need_any] = True

        total_loss_ck = np.where(invalid, 1e30, total_loss_ck)
        total_loss_ck[0, :] -= 1e-8
        best_c = np.argmin(total_loss_ck, axis=0)  # (K,)
        k_arange = np.arange(K, dtype=np.intp)
        win_zv = best_c[z_ahu]
        v_arange = np.arange(V, dtype=np.intp)

        return (
            c_on[best_c, k_arange],
            c_sat[best_c, k_arange],
            c_p[best_c, k_arange],
            c_rec[best_c, k_arange],
            c_tsa[best_c, k_arange],
            damper_0[win_zv, v_arange],
            reheat_0[win_zv, v_arange],
            q_rht_0[win_zv, v_arange],
        )

    def get_action(self, s_obs: np.ndarray) -> dict[str, np.ndarray]:
        """Standard policy action entrypoint matching V1/submission runner contract."""
        return self.select_action(s_obs)

    def select_action(self, s_obs: np.ndarray) -> dict[str, np.ndarray]:
        s_obs = self.p.sanitize_obs(s_obs)
        cont_hour, dow, cm_now, _cm_soon, raw_num_occ = self.p.decode_time(s_obs)
        st = self.observer.update(s_obs, cont_hour, dow, cm_now, raw_num_occ)

        c_lo, c_hi = self.p.comfort_temp_window
        e_lo, e_hi = self.p.eco_temp_window
        zlo_c, zhi_c = self._read_zone_bands(s_obs, c_lo, c_hi)

        t_out = float(st.t_out)
        cold_frac = float(np.clip((283.15 - t_out) / 30.0, 0.0, 1.0))
        hot_frac = float(np.clip((t_out - 299.15) / 15.0, 0.0, 1.0))
        es = float(self.p.evening_start_hour)
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))

        # Lever 1: Exact occupancy / holiday / post-departure classification
        if self.enable_full_unocc_shutoff:
            full_shutoff = cm_now and (st.is_holiday_full or st.all_departed_full)
            warm_standby = cm_now and (not full_shutoff) and (st.p_holiday >= 0.90)
            active_occupied = cm_now and (not full_shutoff) and (not warm_standby)
        else:
            full_shutoff = False
            warm_standby = cm_now and (st.is_holiday or st.all_departed)
            active_occupied = cm_now and (not warm_standby)

        if active_occupied:
            self._unocc_off_hours = 0.0
        else:
            self._unocc_off_hours = min(120.0, self._unocc_off_hours + STEP_HOURS)

        # Lever 4: Per-AHU capacity-aware freeze-guard, unbounded wakeup lead, and JIT boiler precharge
        fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt = self._compute_cold_guard_and_wakeup(
            st=st, cm_now=cm_now, cont_hour=cont_hour, dow=dow, zlo_c=zlo_c, zhi_c=zhi_c
        )

        is_precond_k = (not cm_now) & (t_req_k > 0.01) & (h_to <= t_req_k)
        freeze_guard_k = (not cm_now) & (~is_precond_k) & fg_active_k
        any_unocc_active = bool(np.any(is_precond_k | freeze_guard_k))

        t_hw_min = float(self.p.water_temp_range.min_native)
        t_hw_max = float(self.p.water_temp_range.max_native)
        dp_min = float(self.p.water_dp_range.min_native)
        dp_max = float(self.p.water_dp_range.max_native)

        upcoming_precharge = (not cm_now) and (t_precharge_h > 0.01) and (h_to <= t_precharge_h)
        idle_t_hw = float(np.clip(t_pre_tgt if upcoming_precharge else (310.0 if self.enable_kkt_hws else t_hw_min), t_hw_min, t_hw_max))

        continuous = np.zeros(self.p.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.p.n_discrete, dtype=np.int32)

        # Zero-compute / zero-energy fast OFF path (nights, weekends, verified holidays, post-departure)
        if not active_occupied and not warm_standby and not any_unocc_active:
            ahu_on_arr = np.zeros(self.n_ahus, dtype=np.int32)
            t_sa_est_arr = np.full(self.n_ahus, t_out, dtype=np.float64)
            p_cmd_arr = np.zeros(self.n_ahus, dtype=np.float64)
            damper_all = np.full(self.n_zones, MIN_DAMPER, dtype=np.float64)
            reheat_all = np.zeros(self.n_zones, dtype=np.float64)
            for ahu in self.p.ahus:
                discrete[ahu.act_discrete_idx] = 0
                continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.min_norm)
                if ahu.act_pressure_idx is not None:
                    continuous[ahu.act_pressure_idx] = np.float32(ahu.pressure_range.min_norm)
                if ahu.act_recirc_idx is not None:
                    continuous[ahu.act_recirc_idx] = np.float32(ahu.recirc_range.max_norm)
            if self._act_dmp_idx.size > 0:
                continuous[self._act_dmp_idx] = np.float32(self.p.damper_range.min_norm)
            if self._act_rht_idx.size > 0:
                continuous[self._act_rht_idx] = np.float32(self.p.reheat_range.min_norm)
            if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
                discrete[self.p.water_discrete_idx] = 0
            if self.p.water_temp_idx is not None:
                continuous[self.p.water_temp_idx] = np.float32(self.p.water_temp_range.to_normalized(idle_t_hw))
            if self.p.water_pressure_idx is not None:
                continuous[self.p.water_pressure_idx] = np.float32(self.p.water_dp_range.min_norm)
            self.observer.record_action(
                ahu_on=ahu_on_arr,
                t_sa=t_sa_est_arr,
                p_ahu=p_cmd_arr,
                hws_on=0,
                t_hw=idle_t_hw,
                dp_bar=0.0,
                damper=damper_all,
                reheat=reheat_all,
                q_max=st.q_max,
            )
            return {"continuous_action": continuous, "discrete_action": discrete}

        # Lever 5: Adaptive per-zone Newsvendor margin tapering cleanly to 0 in last 30 min
        taper_occ = float(np.clip((es - cont_hour) / 0.5, 0.0, 1.0)) if active_occupied else 1.0
        if self.enable_adaptive_margin and self.n_zones > 0:
            margin_v = np.clip(self.k_sigma_margin * st.sigma_innov, self.margin_floor_k, 0.22) * taper_occ
        else:
            margin_v = np.full(self.n_zones, self.margin_floor_k * taper_occ, dtype=np.float64)

        end_taper = 0.0
        if active_occupied:
            occ_w_now: float | np.ndarray = 1.0
            hours_left = max(0.0, es - cont_hour)
            occ_w_fut = 1.0 if hours_left >= 2.0 * STEP_HOURS else 0.0
            end_taper = float(np.clip((hours_left - 0.5) / 1.5, 0.0, 1.0))
            zlo_now = zlo_c.copy()
            zhi_now = zhi_c.copy()
            if self.pre_cool_bias_k > 0.0 and cont_hour < 12.0 and t_out > 298.15:
                zhi_now = np.maximum(zlo_now + 1.0, zhi_now - self.pre_cool_bias_k)
        elif warm_standby:
            occ_w_now = 0.30
            occ_w_fut = 0.0
            zlo_now = np.full(self.n_zones, c_lo - 2.0, dtype=np.float64)
            zhi_now = np.full(self.n_zones, c_hi + 2.0, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)
        else:
            # Per-AHU unoccupied preconditioning + per-AHU capacity freeze-guard!
            occ_w_fut = 0.0
            K = self.n_ahus
            z_ahu = self._z_ahu_idx
            occ_w_k = np.zeros(K, dtype=np.float64)
            zlo_now = np.full(self.n_zones, 200.0, dtype=np.float64)
            zhi_now = np.full(self.n_zones, 350.0, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)

            # Lock ramp to 1.00 during the final arrival_lock_h (15 min) so the 05:55 AM action
            # reaches full comfort band right as occupants arrive at 06:00 AM!
            lock_h = self.precond_arrival_lock_h
            h_to_eff = max(0.0, h_to - lock_h)
            span_k = np.maximum(t_req_k - lock_h, 0.10)
            ramp_lin_k = 1.0 - np.clip(h_to_eff / span_k, 0.0, 1.0)

            for k in range(K):
                z_idx = self._ahu_zone_idx[k]
                if z_idx.size == 0:
                    continue
                if is_precond_k[k]:
                    # Capacity-adaptive convex ramp: fast AHUs stay off longer (sharp late push),
                    # while genuinely capacity-limited AHUs (t_req_k > 2h) ramp steadily to prevent >5K!
                    cap_lim_frac = float(np.clip((float(t_req_k[k]) - 2.0) / 3.0, 0.0, 1.0))
                    exp_k = self.precond_convex_exp * (1.0 - cap_lim_frac) + 1.15 * cap_lim_frac
                    slack_k = self.precond_init_slack * (1.0 - cap_lim_frac) + 0.55 * cap_lim_frac
                    rk = float(ramp_lin_k[k]) ** max(1.0, exp_k)
                    max_cd_k = float(np.max(np.maximum(0.0, zlo_c[z_idx] - st.t_air_now[z_idx])))
                    max_hd_k = float(np.max(np.maximum(0.0, st.t_air_now[z_idx] - zhi_c[z_idx])))
                    zlo_now[z_idx] = zlo_c[z_idx] - (1.0 - rk) * max(0.8, slack_k * max_cd_k)
                    zhi_now[z_idx] = zhi_c[z_idx] + (1.0 - rk) * max(0.8, slack_k * max_hd_k)
                    occ_w_k[k] = 0.45 + 0.55 * rk
                    margin_v[z_idx] = self.margin_floor_k
                elif freeze_guard_k[k]:
                    fg_lo = float(fg_floor_k[k])
                    deep_breach = float(np.min(st.t_air_now[z_idx])) < (fg_lo - 2.5)
                    occ_w_k[k] = 0.55 if deep_breach else 0.30
                    zlo_now[z_idx] = fg_lo
                    zhi_now[z_idx] = e_hi + 10.0
                    margin_v[z_idx] = 0.0
            occ_w_now = occ_w_k

        # Lever 3: 12-block ADMM 2R2C Economic MPC (active occupied hours only)
        if self.enable_admm_mpc and active_occupied and self.n_zones > 0:
            if self._last_admm_step < 0 or (st.step - self._last_admm_step) >= self.admm_refresh_steps:
                shift_0, lam_m = self._solve_12block_admm(
                    st=st, cont_hour=cont_hour, dow=dow, zlo_c=zlo_c, zhi_c=zhi_c
                )
                self._last_admm_step = st.step
                self._last_admm_shift = shift_0
                self._last_admm_lambda_m = lam_m
            admm_shift = self._last_admm_shift
            lambda_m = self._last_admm_lambda_m
        else:
            admm_shift = np.zeros(self.n_zones, dtype=np.float64)
            lambda_m = np.zeros(self.n_zones, dtype=np.float64)

        zlo_t = np.minimum(zhi_now - 0.4, zlo_now + margin_v)
        zhi_t = np.maximum(zlo_t + 0.4, zhi_now - margin_v)
        if active_occupied and self.enable_admm_mpc:
            zhi_t = np.maximum(zlo_t + 0.35, zhi_t + np.minimum(0.0, 0.35 * admm_shift))

        # Exact TOU / carbon economic weights (ramping toward 1.0x exact 1-step weights in final 25 min)
        lam_e_raw, lam_g_raw = exact_combined_marginal_weights(cont_hour, dow, self.n_ahus, is_holiday=st.is_holiday)
        if self.eod_exact_weights and active_occupied and cont_hour >= es - 0.40:
            eod_alpha = float(np.clip((cont_hour - (es - 0.40)) / 0.40, 0.0, 1.0))
            eff_e_scale = self.elec_weight_scale + eod_alpha * max(0.0, 0.96 - self.elec_weight_scale)
            eff_g_scale = self.gas_weight_scale + eod_alpha * max(0.0, 0.96 - self.gas_weight_scale)
        else:
            eff_e_scale = self.elec_weight_scale
            eff_g_scale = self.gas_weight_scale
        lam_e = eff_e_scale * lam_e_raw
        lam_g = eff_g_scale * lam_g_raw
        lam_e_rec = min(eff_e_scale, self.recovery_weight_scale) * lam_e_raw
        lam_g_rec = min(eff_g_scale, self.recovery_weight_scale) * lam_g_raw
        if st.is_ashp:
            cop_now = float(np.clip(3.2 + 0.05 * ((t_out - 273.15) - 7.0), 1.0, 5.0))
            lam_rht = lam_e / cop_now
            lam_rht_rec = lam_e_rec / cop_now
        else:
            # Exact energy-balanced Boiler efficiency in `boiler.py` is 1.0 (burner_heat_rate == thermal W)
            lam_rht = lam_g
            lam_rht_rec = lam_g_rec

        # Coupled HWS planning BEFORE AHU candidate optimization (guarantees exact dp consistency!)
        d_total = st.alpha + st.g_mass
        q_heat_need = d_total * np.maximum(0.0, zlo_t - st.t_free_next)
        # During Pulse-Coast on heating AHUs, allow HWS planning for full-deadband heating bursts
        if self.enable_pulse_coast and active_occupied and float(np.max(q_heat_need)) > 10.0:
            q_pulse_est = d_total * np.where(st.t_free_next < st.t_air_now, np.maximum(0.0, (zhi_t - 0.4) - st.t_free_next), 0.0)
            q_heat_plan_base = np.maximum(q_heat_need, 0.75 * q_pulse_est)
        else:
            q_heat_plan_base = q_heat_need
        t_hw_eff = float(t_hw_max) if st.is_ashp else float(np.clip(max(st.t_hw_obs, 312.0), 310.0, t_hw_max))

        if self.n_zones == 0 or float(np.max(q_heat_need)) <= 10.0:
            hws_on_pre = 0
            dp_pre = 0.0
            t_hw_pre = idle_t_hw
        else:
            cold_vent_heat = np.where(
                (t_out < 288.15) & (zlo_t > st.t_free_next - 1.5),
                0.10 * AIR_RHO_CP * st.q_max * math.sqrt(0.10) * np.maximum(0.0, c_lo - (0.7 * c_lo + 0.3 * t_out)),
                0.0,
            )
            q_heat_plan = q_heat_plan_base + cold_vent_heat
            hws_on_pre = 1
            peak_q = float(np.max(q_heat_plan))
            mean_q = float(np.mean(q_heat_plan))
            cw_req = (1.35 * peak_q + 2000.0) / max(12.0, t_hw_eff - 290.0)
            dp_pre = float(
                np.clip(
                    (cw_req / (WATER_RHO_CP * VAV_REHEAT_KV_SI)) ** 2,
                    max(1.5, dp_min),
                    min(20.0, dp_max),
                )
            )
            t_hw_pre = float(
                np.clip(
                    318.0 + (350.0 - 318.0) * max(mean_q / 6000.0, peak_q / 18000.0),
                    318.0,
                    t_hw_max,
                )
            )
            if st.is_ashp:
                t_hw_pre = t_hw_max
            elif t_out < 268.15:
                t_hw_pre = max(t_hw_pre, 344.0)

        ahu_on_arr, sat_cmd_arr, p_cmd_arr, rec_cmd_arr, t_sa_est_arr, damper_all, reheat_all, q_rht_all = self._evaluate_all_ahus_switched(
            st=st,
            zlo=zlo_now,
            zhi=zhi_now,
            zlo_t=zlo_t,
            zhi_t=zhi_t,
            c_lo=c_lo,
            occ_w_now=occ_w_now,
            occ_w_fut=occ_w_fut,
            end_taper=end_taper,
            hws_on=hws_on_pre,
            t_hw_eff=t_hw_eff,
            dp_bar=dp_pre,
            lam_e=lam_e,
            lam_rht=lam_rht,
            lam_e_rec=lam_e_rec,
            lam_rht_rec=lam_rht_rec,
            is_active_occ=active_occupied,
            lambda_m=lambda_m,
        )

        # Finalize exact HWS command (with inverse-sqrt valve rescaling + Boiler Tank Thermal Drain!)
        active_rht = (ahu_on_arr[self._z_ahu_idx] != 0) & (reheat_all > 1e-4)
        if np.any(active_rht):
            hws_on = 1
            if self.enable_kkt_hws:
                t_hw_cmd, dp_kkt = self._solve_kkt_hws(
                    q_rht_req_z=q_rht_all,
                    t_sa_z=t_sa_est_arr[self._z_ahu_idx],
                    t_hw_obs=st.t_hw_obs,
                    t_hw_min=t_hw_min,
                    t_hw_max=t_hw_max,
                    dp_min=dp_min,
                    dp_max=dp_max,
                    is_ashp=st.is_ashp,
                    lam_e=lam_e,
                    lam_g=lam_g,
                    tank_loss_w_per_k=self.hws_tank_loss_w_per_k,
                )
                max_r = float(np.max(reheat_all[active_rht]))
                dp_floor_exact = dp_pre * ((max_r / 0.98) ** 2)
                dp_cmd = float(np.clip(max(dp_kkt, dp_floor_exact), max(dp_min, 1.0), dp_max))
                if dp_pre > 1e-6 and dp_cmd != dp_pre:
                    scale_r = math.sqrt(dp_pre / max(dp_cmd, 1e-6))
                    reheat_all = np.where(active_rht, np.clip(reheat_all * scale_r, 0.0, 1.0), 0.0)
                if (not st.is_ashp) and t_out < 263.15:
                    t_hw_cmd = max(t_hw_cmd, 336.0)

                # Exact Boiler Tank Thermal Drain (harvest 6.27 MJ/K stored hot water at 0 W burner without starving coils!)
                if self.enable_boiler_drain and (not st.is_ashp):
                    max_h_def = float(np.max(np.maximum(0.0, zlo_now - st.t_air_now))) if self.n_zones > 0 else 0.0
                    hours_left = max(0.0, es - cont_hour) if active_occupied else 99.0
                    in_late_drain = active_occupied and (hours_left <= self.boiler_drain_hours)
                    if in_late_drain:
                        cw_drain = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(1.0, 0.60 * dp_max))
                        t_sa_z_cur = t_sa_est_arr[self._z_ahu_idx]
                        t_hw_need_z = np.where(active_rht, t_sa_z_cur + q_rht_all / max(cw_drain, 1e-6), 310.0)
                        base_floor = 324.0 if t_out < 268.15 else 318.0
                        drain_floor = max(base_floor, float(np.max(t_hw_need_z)) + 6.0)
                        if st.t_hw_obs > drain_floor and max_h_def < 0.5:
                            t_hw_cmd = float(np.clip(310.0, t_hw_min, t_hw_max))
                    elif st.t_hw_obs > t_hw_cmd + 3.5 and max_h_def < 0.25:
                        t_hw_cmd = float(np.clip(310.0, t_hw_min, t_hw_max))
            else:
                t_hw_cmd, dp_cmd = t_hw_pre, dp_pre
        else:
            hws_on = 0
            dp_cmd = dp_min
            t_hw_cmd = idle_t_hw

        for k, ahu in enumerate(self.p.ahus):
            discrete[ahu.act_discrete_idx] = int(ahu_on_arr[k])
            continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.to_normalized(float(sat_cmd_arr[k])))
            if ahu.act_pressure_idx is not None:
                continuous[ahu.act_pressure_idx] = np.float32(ahu.pressure_range.to_normalized(float(p_cmd_arr[k])))
            if ahu.act_recirc_idx is not None:
                continuous[ahu.act_recirc_idx] = np.float32(ahu.recirc_range.to_normalized(float(rec_cmd_arr[k])))

        if self._act_dmp_idx.size > 0:
            dr = self.p.damper_range
            d_span = max(dr.max_native - dr.min_native, 1e-9)
            d_norm = ((damper_all[self._act_dmp_pos] - dr.min_native) / d_span) * (dr.max_norm - dr.min_norm) + dr.min_norm
            continuous[self._act_dmp_idx] = np.clip(d_norm, dr.min_norm, dr.max_norm).astype(np.float32)
        if self._act_rht_idx.size > 0:
            rr = self.p.reheat_range
            r_span = max(rr.max_native - rr.min_native, 1e-9)
            r_norm = ((reheat_all[self._act_rht_pos] - rr.min_native) / r_span) * (rr.max_norm - rr.min_norm) + rr.min_norm
            continuous[self._act_rht_idx] = np.clip(r_norm, rr.min_norm, rr.max_norm).astype(np.float32)

        if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
            discrete[self.p.water_discrete_idx] = hws_on
        if self.p.water_temp_idx is not None:
            continuous[self.p.water_temp_idx] = np.float32(self.p.water_temp_range.to_normalized(t_hw_cmd))
        if self.p.water_pressure_idx is not None:
            continuous[self.p.water_pressure_idx] = np.float32(self.p.water_dp_range.to_normalized(dp_cmd))

        self.observer.record_action(
            ahu_on=ahu_on_arr,
            t_sa=t_sa_est_arr,
            p_ahu=p_cmd_arr,
            hws_on=hws_on,
            t_hw=t_hw_cmd,
            dp_bar=dp_cmd,
            damper=damper_all,
            reheat=reheat_all,
            q_max=st.q_max,
        )
        return {"continuous_action": continuous, "discrete_action": discrete}
