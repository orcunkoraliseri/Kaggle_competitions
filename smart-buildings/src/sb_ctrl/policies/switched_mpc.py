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
from sb_ctrl.policies.supervisory import ECON_K_PER_PA, exact_combined_marginal_weights
from sb_ctrl.topology import BuildingTopologyParser

PRODUCTIVITY_KNEE_K = 0.5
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
        enable_pulse_coast: bool = True,
        enable_admm_mpc: bool = True,
        enable_cold_capacity_guard: bool = True,
        enable_adaptive_margin: bool = True,
        default_tau_h: float = 4.0,
        horizon_steps: int = 6,
        pre_cool_bias_k: float = 0.0,
        k_sigma_margin: float = 0.55,
        pulse_cost_factor: float = 1.0,
        hws_tank_loss_w_per_k: float = 135.0,
        hws_pump_design_w: float = 4500.0,
        admm_iters: int = 6,
        admm_refresh_steps: int = 6,
        elec_weight_scale: float = 1.0,
        gas_weight_scale: float = 1.0,
    ) -> None:
        self.p = BuildingTopologyParser(building_meta_data, action_spec)
        self.observer = CalibratedObserverV2(self.p, default_tau_h=default_tau_h)

        self.enable_full_unocc_shutoff = bool(enable_full_unocc_shutoff)
        self.enable_kkt_hws = bool(enable_kkt_hws)
        self.enable_pulse_coast = bool(enable_pulse_coast)
        self.enable_admm_mpc = bool(enable_admm_mpc)
        self.enable_cold_capacity_guard = bool(enable_cold_capacity_guard)
        self.enable_adaptive_margin = bool(enable_adaptive_margin)

        self.horizon_steps = max(2, int(horizon_steps))
        self.pre_cool_bias_k = float(pre_cool_bias_k)
        self.k_sigma_margin = float(k_sigma_margin)
        self.pulse_cost_factor = float(pulse_cost_factor)
        self.hws_tank_loss_w_per_k = float(hws_tank_loss_w_per_k)
        self.hws_pump_design_w = float(hws_pump_design_w)
        self.admm_iters = max(2, int(admm_iters))
        self.admm_refresh_steps = max(1, int(admm_refresh_steps))
        self.elec_weight_scale = float(elec_weight_scale)
        self.gas_weight_scale = float(gas_weight_scale)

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

        # Cached ADMM outputs across steps if re-solved periodically (or every step in <0.5 ms)
        self._last_admm_step = -999
        self._last_admm_shift = np.zeros(self.n_zones, dtype=np.float64)
        self._last_admm_lambda_m = np.zeros(self.n_zones, dtype=np.float64)
        self._last_admm_wake_u = np.zeros(self.n_zones, dtype=np.float64)

    def reset(self) -> None:
        self.observer.reset()
        self._last_admm_step = -999
        self._last_admm_shift.fill(0.0)
        self._last_admm_lambda_m.fill(0.0)
        self._last_admm_wake_u.fill(0.0)

    def _read_zone_bands(self, s_obs: np.ndarray, base_lo: float, base_hi: float) -> tuple[np.ndarray, np.ndarray]:
        zlo = np.full(self.n_zones, base_lo, dtype=np.float64)
        zhi = np.full(self.n_zones, base_hi, dtype=np.float64)
        if self.n_zones == 0:
            return zlo, zhi
        if self._z_heat_obs.size > 0:
            vals = s_obs[self._z_heat_obs].astype(np.float64) * self._z_heat_std + self._z_heat_mean
            valid = np.isfinite(vals) & (vals >= 270.0) & (vals <= 320.0)
            pos = self._z_heat_pos[valid]
            zlo[pos] = vals[valid]
        if self._z_cool_obs.size > 0:
            vals = s_obs[self._z_cool_obs].astype(np.float64) * self._z_cool_std + self._z_cool_mean
            valid = np.isfinite(vals) & (vals >= 270.0) & (vals <= 320.0)
            pos = self._z_cool_pos[valid]
            zhi[pos] = np.maximum(zlo[pos] + 0.5, vals[valid])
        return zlo, zhi

    @staticmethod
    def _marginal_slope(dev_k: np.ndarray | float) -> np.ndarray | float:
        return np.where(
            dev_k <= PRODUCTIVITY_KNEE_K,
            1.0 / PRODUCTIVITY_KNEE_K,
            2.0 * np.maximum(0.0, dev_k - PRODUCTIVITY_KNEE_K) / (PRODUCTIVITY_KNEE_K ** 2),
        )

    @staticmethod
    def _regret_vec(dev_k: np.ndarray) -> np.ndarray:
        return np.where(
            dev_k <= PRODUCTIVITY_KNEE_K,
            dev_k / PRODUCTIVITY_KNEE_K,
            1.0 + ((dev_k - PRODUCTIVITY_KNEE_K) / PRODUCTIVITY_KNEE_K) ** 2,
        )

    def _compute_plant_heat_cap_z(self, st: ObserverStateV2, zlo_c: np.ndarray) -> np.ndarray:
        """Estimate maximum deliverable net heating power per zone (W) at comfort target."""
        if self.n_zones == 0:
            return np.zeros(0, dtype=np.float64)
        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(self.p.water_dp_range.max_native, 1.0))
        t_hw_max = float(self.p.water_temp_range.max_native)
        g_full = AIR_RHO_CP * st.q_max
        q_coil = cw_max * np.maximum(0.0, t_hw_max - zlo_c)
        q_air_cap = g_full * np.maximum(0.0, MAX_DISCHARGE_AIR_K - zlo_c)
        q_zone_raw = np.minimum(q_coil, q_air_cap)
        if st.is_ashp:
            tot = float(np.sum(q_zone_raw))
            if tot > 180_000.0:
                q_zone_raw = q_zone_raw * (180_000.0 / tot)
        return np.maximum(50.0, q_zone_raw)

    def _compute_cold_guard_and_wakeup(
        self,
        *,
        st: ObserverStateV2,
        cm_now: bool,
        cont_hour: float,
        dow: int,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
        night_lo: float,
        night_hi: float,
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Compute dynamic cold-start setback floor, wake-up lead time, and ramp [zlo, zhi]."""
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))
        if self.n_zones == 0:
            return night_lo, 0.0, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

        if not self.enable_cold_capacity_guard:
            # Conservative fixed-horizon fallback
            cold_drop = 11.0 if st.t_out >= 263.15 else 8.0
            floor_lo = max(night_lo, float(np.mean(zlo_c)) - cold_drop)
            t_req_h = min(2.5, max(0.25, 0.12 * float(np.max(np.maximum(0.0, zlo_c - st.t_air_now)))))
            ramp = 0.0
            if (not cm_now) and (not st.all_departed) and (h_to <= t_req_h) and t_req_h > 1e-3:
                ramp = float(np.clip(1.0 - h_to / t_req_h, 0.0, 1.0))
            base_lo_v = floor_lo + ramp * np.maximum(0.0, zlo_c - floor_lo)
            base_hi_v = np.full(self.n_zones, night_hi, dtype=np.float64)
            return floor_lo, t_req_h, base_lo_v, base_hi_v

        q_cap_z = self._compute_plant_heat_cap_z(st, zlo_c)
        # Future outdoor air temperature around arrival (from causal diurnal forecast)
        arr_step_idx = min(st.t_out_forecast_12h.size - 1, max(0, int(round(h_to * 12.0))))
        t_out_arr = float(st.t_out_forecast_12h[arr_step_idx]) if h_to <= 12.0 else st.t_out
        q_env_loss = np.maximum(0.0, st.ua_est * (zlo_c - min(st.t_out, t_out_arr)) - st.q_int_est)
        p_surplus_total = max(500.0, float(np.sum(q_cap_z - q_env_loss)))

        c_air = st.alpha * DT_SEC
        # Slab thermal inertia fraction coupled over the recovery window (scales with tau_h)
        mass_couple_frac = float(np.clip(2.0 / max(1.0, st.tau_est_h), 0.15, 0.55))
        c_eff = c_air + mass_couple_frac * st.c_mass_est
        r_warm_k_per_h = (p_surplus_total * 3600.0) / max(1.0, float(np.sum(c_eff)))

        # Dynamic overnight floor guarantees full recovery within <= 7.0 h without -42C collapse
        max_rec_k = float(np.clip(0.75 * 7.0 * r_warm_k_per_h, 2.0, 14.0))
        floor_v = np.maximum(night_lo, zlo_c - max_rec_k)
        floor_lo = float(np.min(floor_v))

        # Unbounded (up to 8.0 h) capacity-aware recovery time from current (T_air, T_mass)
        def_air = np.maximum(0.0, (zlo_c + 0.10) - st.t_air_now)
        def_mass = np.maximum(0.0, (zlo_c - 0.60) - st.t_mass_now)
        energy_req_j = float(np.sum(c_air * def_air + mass_couple_frac * st.c_mass_est * def_mass))
        t_req_h = energy_req_j / (p_surplus_total * 3600.0) if energy_req_j > 0.0 else 0.0

        # Add cooling pre-arrival lead if hot weather requires morning pull-down
        max_cool_def = float(np.max(np.maximum(0.0, st.t_air_now - zhi_c)))
        if max_cool_def > 0.05:
            q_cool_cap = np.maximum(200.0, AIR_RHO_CP * st.q_max * 10.0 - np.maximum(0.0, st.ua_est * (t_out_arr - zhi_c) + st.q_int_est))
            t_cool_h = float(np.sum(c_air * np.maximum(0.0, st.t_air_now - zhi_c))) / max(1.0, float(np.sum(q_cool_cap)) * 3600.0)
            t_req_h = max(t_req_h, t_cool_h)

        # Just-in-time safety margin (+0.25 h once non-zero) capped cleanly at 8.0 h (NOT 3.0 h)
        if t_req_h > 0.01:
            t_req_h = float(np.clip(t_req_h + 0.25, 0.25, 8.0))

        # Suppress morning preconditioning if tomorrow is predicted holiday or weekend
        day_future = (dow + (1 if cont_hour >= self.p.evening_start_hour else 0)) % 7
        is_work_arrival = day_future < 5
        ramp = 0.0
        if (not cm_now) and is_work_arrival and h_to <= t_req_h and t_req_h > 1e-3:
            ramp = float(np.clip(1.0 - h_to / t_req_h, 0.0, 1.0))

        base_lo_v = floor_v + ramp * np.maximum(0.0, zlo_c - floor_v)
        cool_ceil = float(night_hi)
        cool_ceil_v = cool_ceil - ramp * max(0.0, cool_ceil - float(np.mean(zhi_c)))
        base_hi_v = np.maximum(base_lo_v + 0.5, np.where(ramp > 0.0, zhi_c * ramp + cool_ceil * (1.0 - ramp), cool_ceil_v))
        return floor_lo, t_req_h, base_lo_v, base_hi_v

    def _build_admm_schedule(
        self,
        *,
        st: ObserverStateV2,
        cont_hour: float,
        dow: int,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
        night_lo: float,
        night_hi: float,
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
                elif day_off == 0 and self.enable_full_unocc_shutoff:
                    w_o = max(0.0, 1.0 - st.p_holiday)
                else:
                    w_o = 1.0
            occ_b[b] = w_o

            if w_o <= 0.0:
                zlo_b[:, b] = night_lo
                zhi_b[:, b] = night_hi

            le, lg = exact_combined_marginal_weights(hr_b, d_b, self.n_ahus)
            le *= self.elec_weight_scale
            lg *= self.gas_weight_scale
            # Cooling price per W thermal (discounted for economizer when cold outside)
            econ_disc = 0.08 if tout_here < float(np.mean(zhi_c)) - 2.0 else 0.34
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
        night_lo: float,
        night_hi: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batched (V, 12, 12) 2R2C ADMM solver over 12 hours."""
        V = self.n_zones
        if V == 0:
            return np.zeros(0), np.zeros(0), np.zeros(0)

        B = ADMM_N_BLOCKS
        occ_b, c_cool_b, c_heat_b, t_out_b, zlo_b, zhi_b = self._build_admm_schedule(
            st=st, cont_hour=cont_hour, dow=dow, zlo_c=zlo_c, zhi_c=zhi_c, night_lo=night_lo, night_hi=night_hi
        )

        # Build exact 2R2C step-response matrix G_a (V, B, B) and free drift T_a_free (V, B) via 2x2 LTI composition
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

        # Dimensionless power bounds u_tilde in [u_min, u_max]
        q_heat_max = self._compute_plant_heat_cap_z(st, zlo_c)
        q_cool_max = np.maximum(500.0, AIR_RHO_CP * st.q_max * 12.0)
        u_max = q_heat_max / u_scale
        u_min = -q_cool_max / u_scale
        c_h = (c_heat_b[None, :] * u_scale[:, None])
        c_c = (c_cool_b[None, :] * u_scale[:, None])

        # Exact linear comfort regret slope per block (reward / K)
        m_f = ADMM_BLOCK_STEPS.astype(np.float64)[None, :]
        s_b = 0.6 * occ_b[None, :] * m_f / (max(1, V) * PRODUCTIVITY_KNEE_K)
        # Small anchor weight so KKT matrix is well conditioned on deadband blocks
        rho_T = 0.08
        rho_u = 0.03
        # Add block-level soft tracking toward band mid when occupied to eliminate drift ambiguity
        rho_track = 0.002 * occ_b[None, :] * m_f / max(1, V)

        # Form (V, B, B) SPD matrix H = G_a^T (rho_T I) G_a + rho_u I
        GtG = np.einsum("vbi,vbj->vij", G_a, G_a)
        eye_B = np.eye(B, dtype=np.float64)[None, :, :]
        H_mat = rho_T * GtG + rho_u * eye_B
        # Solve inverse once via batched Cholesky or inv (tiny 12x12 per zone)
        H_inv = np.linalg.inv(H_mat)

        # Target & dual variables
        z_T = np.clip(ta_free, zlo_b, zhi_b)
        z_u = np.zeros((V, B), dtype=np.float64)
        y_T = np.zeros((V, B), dtype=np.float64)
        y_u = np.zeros((V, B), dtype=np.float64)
        u = np.zeros((V, B), dtype=np.float64)

        for _ in range(self.admm_iters):
            # 1) u-update (exact batched linear solve)
            rhs_T = z_T - ta_free - y_T
            rhs = rho_T * np.einsum("vbi,vb->vi", G_a, rhs_T) + rho_u * (z_u - y_u)
            u = np.einsum("vij,vj->vi", H_inv, rhs)

            # Forward temperature evaluation
            T_hat = ta_free + np.einsum("vbi,vb->vi", G_a, u)

            # 2) z_T-update (closed-form piecewise-linear comfort deadband prox + weak center tie-break)
            r_T = T_hat + y_T
            step_T = s_b / rho_T
            z_T = np.where(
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
            # Nudge gently away from band edge ONLY during active occupancy proportional to rho_track
            mid_T = 0.5 * (zlo_b + zhi_b)
            z_T = (rho_T * z_T + rho_track * mid_T) / (rho_T + rho_track)

            # 3) z_u-update (closed-form asymmetric energy L1 shrinkage clipped to plant bounds)
            a_u = u + y_u
            z_pos = np.clip(a_u - c_h / rho_u, 0.0, u_max[:, None])
            z_neg = np.clip(a_u + c_c / rho_u, u_min[:, None], 0.0)
            z_u = np.where(a_u > c_h / rho_u, z_pos, np.where(a_u < -c_c / rho_u, z_neg, 0.0))

            # 4) Dual updates
            y_T += T_hat - z_T
            y_u += u - z_u

        # Intra-band air shift suggested at step 0 vs raw comfort center
        shift_0 = np.clip(z_T[:, 0] - np.clip(st.t_air_now, zlo_c, zhi_c), -0.35, 0.35)
        # Marginal terminal value of 1 K warmer thermal mass (reward / K): negative means warmer mass reduces future cost
        # d(future_heat) / d(T_mass) < 0 when cold (warmer slab reduces future heating cost!)
        lam_m_out = np.zeros(V, dtype=np.float64)
        mean_u = float(np.mean(z_u[:, 0] * u_scale))
        if np.any(occ_b > 0.0):
            # Approximate thermal mass value from residual dual slope weighted by g_mass
            mean_future_heat = float(np.mean(np.sum(np.maximum(0.0, z_u[:, 1:] * u_scale[:, None]), axis=1)))
            mean_future_cool = float(np.mean(np.sum(np.maximum(0.0, -z_u[:, 1:] * u_scale[:, None]), axis=1)))
            if mean_future_heat > mean_future_cool + 200.0:
                lam_m_out = st.c_mass_est / DT_SEC * float(np.mean(c_heat_b[1:4]) / 3.0) * 1e-4
            elif mean_future_cool > mean_future_heat + 200.0:
                lam_m_out = -st.c_mass_est / DT_SEC * float(np.mean(c_cool_b[1:4]) / 3.0) * 1e-4
        return shift_0, np.clip(lam_m_out, -0.005, 0.005), z_u[:, 0] * u_scale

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
        pump_design_w: float,
        max_h_err: float,
    ) -> tuple[float, float]:
        """Vectorized closed-form KKT optimal (T_hw*, dp*) balancing pump power vs tank standing loss."""
        mask = q_rht_req_z > 1.0
        if not np.any(mask):
            return 310.0 if not is_ashp else t_hw_min, max(dp_min, 1.0)

        q_req = q_rht_req_z[mask][None, :]
        t_sa_m = t_sa_z[mask][None, :]
        kv_cap = WATER_RHO_CP * VAV_REHEAT_KV_SI
        t_cand = np.linspace(max(316.0, t_hw_min), t_hw_max, 11, dtype=np.float64)[:, None]

        gap = np.maximum(0.5, t_cand - t_sa_m)
        sqrt_dp_req = np.max(q_req / np.maximum(1.0, kv_cap * gap), axis=1)
        dp_req = sqrt_dp_req * sqrt_dp_req
        infeas = np.maximum(0.0, dp_req - dp_max)
        dp_clamped = np.minimum(dp_max, np.maximum(max(dp_min, 1.0), dp_req))

        thw_1d = t_cand[:, 0]
        p_pump = pump_design_w * ((dp_clamped / 20.0) ** 1.5)
        p_loss = 0.0 if is_ashp else tank_loss_w_per_k * np.maximum(0.0, thw_1d - 293.15)
        slew_bias = 0.0 if is_ashp else 25.0 * np.maximum(0.0, thw_1d - (t_hw_obs + 8.0))
        costs = lam_e * p_pump + lam_g * (p_loss + slew_bias) + 1e3 * lam_e * infeas
        idx = int(np.argmin(costs))
        best_thw = float(thw_1d[idx])
        best_dp = float(dp_clamped[idx])

        if (not is_ashp) and max_h_err < 1.0:
            best_thw = min(best_thw, max(t_hw_min, t_hw_obs + 10.0))
        return float(np.clip(best_thw, t_hw_min, t_hw_max)), float(np.clip(best_dp, dp_min, dp_max))

    def _evaluate_all_ahus_switched(
        self,
        *,
        st: ObserverStateV2,
        zlo: np.ndarray,
        zhi: np.ndarray,
        c_lo: float,
        occ_w_now: float,
        occ_w_fut: float,
        hws_on: int,
        t_hw_eff: float,
        dp_bar: float,
        lam_e: float,
        lam_rht: float,
        margin_v: np.ndarray,
        lambda_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass (C=12, K, V) vectorized Pulse-Coast + Trim evaluator across all AHUs."""
        K = self.n_ahus
        V = self.n_zones
        z_zero = np.zeros(V, dtype=np.float64)
        k_zero_i = np.zeros(K, dtype=np.int32)
        k_zero_f = np.zeros(K, dtype=np.float64)
        k_one_f = np.ones(K, dtype=np.float64)
        if K == 0 or V == 0 or occ_w_now <= 0.0:
            t_ret = self._ahu_area_mat @ st.t_air_now if (K > 0 and V > 0) else np.full(K, 294.0)
            return k_zero_i, self._ahu_sat_mins.copy(), k_zero_f, k_one_f, t_ret, z_zero, z_zero, z_zero

        zlo_in = np.minimum(zhi - 0.15, zlo + margin_v)
        zhi_in = np.maximum(zlo + 0.15, zhi - margin_v)
        tf = st.t_free_next
        c_err0 = np.maximum(0.0, tf - zhi_in)
        h_err0 = np.maximum(0.0, zlo_in - tf)

        if not (np.any(c_err0 > 0.0) or np.any(h_err0 > 0.0)):
            t_ret = self._ahu_area_mat @ st.t_air_now
            return k_zero_i, self._ahu_sat_mins.copy(), k_zero_f, k_one_f, t_ret, z_zero, z_zero, z_zero

        eff_c = np.zeros(K, dtype=np.float64)
        eff_h = np.zeros(K, dtype=np.float64)
        np.maximum.at(eff_c, self._z_ahu_idx, c_err0)
        np.maximum.at(eff_h, self._z_ahu_idx, h_err0)
        need_cool = eff_c > 0.0
        need_heat = (eff_h > 0.0) & (hws_on != 0)

        t_ret = self._ahu_area_mat @ st.t_air_now  # (K,)
        t_out = float(st.t_out)
        sat_min = self._ahu_sat_mins
        sat_max = self._ahu_sat_maxs
        p_max = self._ahu_p_maxs

        # 12 candidate templates broadcast to shape (C=12, K)
        C = 12
        c_on = np.ones((C, K), dtype=np.int32)
        c_on[0, :] = 0
        c_mode = np.array([0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int32)[:, None] * np.ones((1, K), dtype=np.int32)
        c_depth = np.array([0.0, 0.02, 0.05, 0.05, 0.05, 0.28, 0.55, 0.40, 0.02, 0.05, 0.35, 0.55], dtype=np.float64)[:, None] * np.ones((1, K))

        sat_trim = np.maximum(sat_min, t_ret - (2.5 + 8.0 * np.minimum(1.0, eff_c / 2.0)))
        c_sat = np.empty((C, K), dtype=np.float64)
        c_sat[0] = sat_min
        c_sat[1] = sat_trim
        c_sat[2] = np.maximum(sat_min, t_ret - 9.0)
        c_sat[3] = np.maximum(sat_min, t_ret - 12.0)
        c_sat[4] = sat_min
        c_sat[5] = np.maximum(sat_min, t_ret - 11.0)
        c_sat[6] = c_sat[5]
        c_sat[7] = np.maximum(sat_min, c_lo - 1.5)
        c_sat[8:12] = sat_max
        c_sat = np.minimum(sat_max[None, :], np.maximum(sat_min[None, :], c_sat))

        c_p = np.full((C, K), MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        c_p[0] = 0.0
        c_p[3] = np.minimum(p_max, 900.0)
        c_p[4] = np.minimum(p_max, 1800.0)
        c_p[9] = np.minimum(p_max, 1200.0)
        c_p[1:] = np.minimum(p_max[None, :], np.maximum(MIN_STATIC_PRESSURE_PA, c_p[1:]))

        # Economizer recirculation across (C, K)
        c_rec = np.ones((C, K), dtype=np.float64)
        dt_out = t_ret - t_out
        cool_mask_ck = c_mode == 1
        if np.any(dt_out > 1e-3):
            econ_t = np.maximum(c_sat, c_lo - 1.0)
            econ_ok = cool_mask_ck & (dt_out[None, :] > np.maximum(1e-3, c_p * ECON_K_PER_PA)) & (t_ret[None, :] > econ_t)
            f_oa = np.minimum(1.0, np.maximum(0.30, (t_ret[None, :] - econ_t) / np.maximum(dt_out[None, :], 1e-3)))
            c_rec = np.where(econ_ok, np.minimum(1.0, np.maximum(0.0, 1.0 - f_oa)), 1.0)
        c_rec_eff = np.minimum(c_rec, 0.70)
        c_tmix = c_rec_eff * t_ret[None, :] + (1.0 - c_rec_eff) * t_out
        c_tsa = np.where(cool_mask_ck, np.minimum(c_tmix, c_sat), c_tmix)

        # Broadcast AHU quantities -> (C, V)
        z_ahu = self._z_ahu_idx
        zv_on = c_on[:, z_ahu]
        zv_mode = c_mode[:, z_ahu]
        zv_depth = c_depth[:, z_ahu]
        zv_tsa = c_tsa[:, z_ahu]
        zv_p_eff = np.maximum(c_p[:, z_ahu], MIN_STATIC_PRESSURE_PA)

        ak = st.alpha
        gm = st.g_mass
        ql = st.q_load
        dk = ak + gm
        qm = st.q_max
        beta = float(st.beta_eff)

        band_w = np.maximum(0.4, zhi - zlo)[None, :]
        zlo_b = zlo[None, :]
        zhi_b = zhi[None, :]
        zlo_in_b = zlo_in[None, :]
        zhi_in_b = zhi_in[None, :]

        is_cool_zv = zv_mode == 1
        is_heat_zv = zv_mode == 2
        zhi_t0 = np.where(is_cool_zv, np.maximum(zlo_in_b + 0.10, zhi_in_b - zv_depth * band_w), zhi_in_b)
        zlo_t0 = np.where(is_heat_zv, np.minimum(zhi_in_b - 0.10, zlo_in_b + zv_depth * band_w), zlo_in_b)

        g_full = AIR_RHO_CP * qm[None, :] * np.sqrt(zv_p_eff / DESIGN_STATIC_PRESSURE_PA)
        g_min = MIN_DAMPER * g_full

        cool_m = is_cool_zv & (tf[None, :] > zhi_t0) & (zv_tsa < (zhi_t0 - 0.1))
        d_cool = np.minimum(1.0, np.maximum(MIN_DAMPER, dk[None, :] * (tf[None, :] - zhi_t0) / np.maximum((zhi_t0 - zv_tsa) * g_full, 1e-6)))

        t_vent = (dk[None, :] * tf[None, :] + g_min * zv_tsa) / np.maximum(dk[None, :] + g_min, 1e-6)
        heat_m = (hws_on != 0) & (zv_on == 1) & (t_vent < zlo_t0) & (t_hw_eff > zv_tsa + 1.0)
        heat_m = heat_m & (~cool_m) & (is_heat_zv | (tf[None, :] < zlo_b))

        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.1))
        q_net_req = dk[None, :] * (zlo_t0 - tf[None, :])
        g_peak = cw_max * np.maximum(0.0, t_hw_eff - zv_tsa) / np.maximum(0.5, MAX_DISCHARGE_AIR_K - zv_tsa)
        denom_35 = MAX_DISCHARGE_AIR_K - zlo_t0
        g_req_35 = np.where(denom_35 > 0.5, np.maximum(g_min, q_net_req / np.maximum(denom_35, 0.5)), g_min)
        g_heat = np.minimum(g_full, np.maximum(g_min, np.minimum(g_req_35, 0.98 * g_peak)))
        d_heat = np.minimum(1.0, np.maximum(MIN_DAMPER, g_heat / np.maximum(g_full, 1e-6)))
        q_rht_req = np.maximum(0.0, q_net_req + g_heat * (zlo_t0 - zv_tsa))
        r_heat = np.minimum(1.0, np.maximum(0.0, q_rht_req / np.maximum(cw_max * np.maximum(1.0, t_hw_eff - zv_tsa), 1e-6)))

        damper_0 = np.where(zv_on == 1, np.where(cool_m, d_cool, np.where(heat_m, d_heat, MIN_DAMPER)), 0.0)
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
        else:
            q_rht_0 = np.zeros_like(g_air_0)

        ta = (ak[None, :] * st.t_air_now[None, :] + gm[None, :] * st.t_mass_now[None, :] + ql[None, :] + g_air_0 * zv_tsa + q_rht_0) / np.maximum(dk[None, :] + g_air_0, 1e-6)
        tm = (1.0 - beta) * st.t_mass_now[None, :] + beta * ta

        p_fan_ck = np.where(c_on == 1, q_tot_ck * (1.0 + (1.0 - c_rec_eff)) * c_p / 0.9, 0.0)
        p_ac_ck = np.where(c_on == 1, q_tot_ck * AIR_RHO_CP * np.maximum(0.0, c_tmix - c_tsa) / 3.5, 0.0)
        q_rht_ck = q_rht_0 @ zone_mask_T

        reg_scale_now = 0.6 * occ_w_now / V
        dev_0 = np.maximum(0.0, np.maximum(zlo_b - ta, ta - zhi_b))
        reg_ck = self._regret_vec(dev_0) @ zone_mask_T
        total_loss_ck = reg_scale_now * reg_ck + lam_e * (p_fan_ck + p_ac_ck) + lam_rht * q_rht_ck

        # Multi-step coasting rollout across (C, V) -> (C, K) ONCE for all AHUs!
        if self.enable_pulse_coast and occ_w_fut > 0.0:
            area_mat_T = self._ahu_area_mat.T  # (V, K)
            q_min_tot_k = (qm @ zone_mask_T) * MIN_DAMPER * math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
            reg_scale_fut = 0.6 * occ_w_fut / V
            for _h in range(1, self.horizon_steps):
                tf_h = (ak[None, :] * ta + gm[None, :] * tm + ql[None, :]) / np.maximum(dk[None, :], 1e-6)
                h_err = np.maximum(0.0, zlo_in_b - tf_h)
                c_err = np.maximum(0.0, tf_h - zhi_in_b)
                need_h_ck = ((h_err @ zone_mask_T) > 1e-6) | ((c_err @ zone_mask_T) > 1e-6)

                t_ret_h = ta @ area_mat_T  # (C, K)
                q_z_c = (dk[None, :] * c_err) @ zone_mask_T
                q_z_h = (dk[None, :] * h_err) @ zone_mask_T
                is_c_h = (q_z_c >= q_z_h) | (hws_on == 0)

                can_econ_h = (t_out < t_ret_h) & ((t_ret_h - t_out) > MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
                q_oa_c = AIR_RHO_CP * q_min_tot_k[None, :] * np.maximum(0.0, 0.30 * (t_out - t_ret_h))
                p_ac_h = np.where(can_econ_h, 0.0, (q_z_c + q_oa_c) / 3.5)
                q_air_c = np.minimum(caps, np.maximum(q_min_tot_k[None, :], q_z_c / (AIR_RHO_CP * 8.0)))
                p_fan_c = q_air_c * np.where(can_econ_h, 1.80, 1.30) * MIN_STATIC_PRESSURE_PA / 0.9
                cost_c_h = lam_e * (p_fan_c + p_ac_h)

                q_oa_h = AIR_RHO_CP * q_min_tot_k[None, :] * np.maximum(0.0, 0.30 * (t_ret_h - t_out))
                q_air_h = np.minimum(caps, np.maximum(q_min_tot_k[None, :], q_z_h / (AIR_RHO_CP * 12.0)))
                cost_h_h = lam_e * (q_air_h * 1.30 * MIN_STATIC_PRESSURE_PA / 0.9) + lam_rht * (q_z_h + q_oa_h)

                dev_h = np.maximum(0.0, np.maximum(zlo_b - tf_h, tf_h - zhi_b))
                reg_h_ck = reg_scale_fut * np.where(need_h_ck, 0.0, self._regret_vec(dev_h) @ zone_mask_T)
                total_loss_ck += self.pulse_cost_factor * np.where(need_h_ck, np.where(is_c_h, cost_c_h, cost_h_h), 0.0) + reg_h_ck

                need_h_cv = need_h_ck[:, z_ahu]
                ta = np.where(need_h_cv, np.minimum(zhi_in_b, np.maximum(zlo_in_b, tf_h)), tf_h)
                tm = (1.0 - beta) * tm + beta * ta

            if self.enable_admm_mpc:
                term_m = (lambda_m[None, :] * (tm - st.t_mass_now[None, :])) @ zone_mask_T
                total_loss_ck += term_m

        # Mask out disabled candidates cleanly per AHU
        invalid = np.zeros((C, K), dtype=bool)
        invalid[1:8, ~need_cool] = True
        invalid[8:12, ~need_heat] = True
        if not self.enable_pulse_coast:
            invalid[[5, 6, 7, 10, 11], :] = True
        else:
            invalid[7, t_out >= (t_ret - 2.0)] = True
        invalid[3:5, eff_c <= 1.2] = True
        invalid[9, eff_h <= 1.2] = True

        total_loss_ck = np.where(invalid, 1e30, total_loss_ck)
        total_loss_ck[0, :] -= 1e-7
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
        night_lo, night_hi = self.p.eco_temp_window
        zlo_c, zhi_c = self._read_zone_bands(s_obs, c_lo, c_hi)

        # Pre-cool bias only in hot weather if configured
        if self.pre_cool_bias_k > 0.0 and cont_hour < 12.0 and st.t_out > 296.0:
            zhi_c = np.maximum(zlo_c + 1.0, zhi_c - self.pre_cool_bias_k)

        # Lever 4: Capacity-aware setback floor & wake-up preconditioning window
        floor_lo, t_req_h, base_lo_v, base_hi_v = self._compute_cold_guard_and_wakeup(
            st=st, cm_now=cm_now, cont_hour=cont_hour, dow=dow,
            zlo_c=zlo_c, zhi_c=zhi_c, night_lo=night_lo, night_hi=night_hi,
        )

        # Lever 1: Exact effective occupancy weights (0 on verified holiday/post-depart; smooth ramp early)
        es = float(self.p.evening_start_hour)
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))
        if not cm_now:
            # Active only inside capacity-aware morning wake-up ramp OR freeze protection floor breach
            precond_active = bool(np.any(base_lo_v > floor_lo + 0.05))
            freeze_breach = bool(np.any(st.t_air_now < floor_lo - 0.1))
            occ_w_now = 1.0 if (precond_active or freeze_breach) else 0.0
            occ_w_fut = 0.0
            zlo_now = base_lo_v
            zhi_now = base_hi_v
        else:
            if self.enable_full_unocc_shutoff and (st.is_holiday_full or st.all_departed_full):
                occ_w_now = 0.0
                occ_w_fut = 0.0
                zlo_now = np.full(self.n_zones, night_lo, dtype=np.float64)
                zhi_now = np.full(self.n_zones, night_hi, dtype=np.float64)
            elif (not self.enable_full_unocc_shutoff) and (st.is_holiday or st.all_departed):
                occ_w_now = 0.30
                occ_w_fut = 0.30
                zlo_now, zhi_now = zlo_c, zhi_c
            else:
                # Smooth morning Bayesian holiday fade when empty before confirmation
                ramp_hol = max(0.0, 1.0 - st.p_holiday) if self.enable_full_unocc_shutoff else 1.0
                occ_w_now = ramp_hol
                # Future horizon occupancy ends cleanly at evening_start_hour
                steps_left = max(0.0, (es - cont_hour) / STEP_HOURS)
                occ_w_fut = occ_w_now * (1.0 if steps_left >= 2.0 else 0.0)
                zlo_now, zhi_now = zlo_c, zhi_c

        # Lever 3: 12-block ADMM 2R2C Economic MPC (refreshed periodically, warm-start cached)
        if self.enable_admm_mpc and self.n_zones > 0:
            if self._last_admm_step < 0 or (st.step - self._last_admm_step) >= self.admm_refresh_steps:
                shift_0, lam_m, wake_u = self._solve_12block_admm(
                    st=st, cont_hour=cont_hour, dow=dow,
                    zlo_c=zlo_c, zhi_c=zhi_c, night_lo=night_lo, night_hi=night_hi,
                )
                self._last_admm_step = st.step
                self._last_admm_shift = shift_0
                self._last_admm_lambda_m = lam_m
                self._last_admm_wake_u = wake_u
            admm_shift = self._last_admm_shift
            lambda_m = self._last_admm_lambda_m
            # Combine ADMM early morning wake-up signal when plant needs > 2.5 h in extreme cold
            if (not cm_now) and np.any(self._last_admm_wake_u > 250.0) and self.enable_cold_capacity_guard:
                occ_w_now = 1.0
                zlo_now = np.maximum(zlo_now, np.where(self._last_admm_wake_u > 250.0, np.minimum(zlo_c, st.t_air_now + 0.5), zlo_now))
        else:
            admm_shift = np.zeros(self.n_zones, dtype=np.float64)
            lambda_m = np.zeros(self.n_zones, dtype=np.float64)

        # Lever 5: Adaptive per-zone Newsvendor margin tapering smoothly to 0 in last 30 min
        if self.enable_adaptive_margin and self.n_zones > 0:
            taper = float(np.clip((es - cont_hour) / 0.5, 0.0, 1.0)) if cm_now else 1.0
            margin_v = np.clip(self.k_sigma_margin * st.sigma_innov, 0.05, 0.22) * taper
        else:
            margin_v = np.full(self.n_zones, 0.14 if cm_now else 0.02, dtype=np.float64)

        # Economic marginal weights
        lam_e_raw, lam_g_raw = exact_combined_marginal_weights(cont_hour, dow, self.n_ahus)
        lam_e = self.elec_weight_scale * lam_e_raw
        lam_g = self.gas_weight_scale * lam_g_raw
        if st.is_ashp:
            cop_now = float(np.clip(3.2 + 0.05 * ((st.t_out - 273.15) - 7.0), 1.0, 5.0))
            lam_rht = lam_e / cop_now
        else:
            lam_rht = lam_g / 0.90

        # Apply subtle economic shift inside comfort band when actively occupied
        zlo_eff = zlo_now + np.where((occ_w_now > 0.0) & (admm_shift > 0.0), 0.5 * admm_shift, 0.0)
        zhi_eff = zhi_now + np.where((occ_w_now > 0.0) & (admm_shift < 0.0), 0.5 * admm_shift, 0.0)
        zhi_eff = np.maximum(zlo_eff + 0.4, zhi_eff)

        # Preliminary HWS need assessment (heating zones)
        heat_err = np.maximum(0.0, (zlo_eff + margin_v) - st.t_free_next) if occ_w_now > 0.0 else np.zeros(self.n_zones)
        max_h_err = float(np.max(heat_err)) if heat_err.size > 0 else 0.0
        any_heat_req = max_h_err > 0.01

        t_hw_min = float(self.p.water_temp_range.min_native)
        t_hw_max = float(self.p.water_temp_range.max_native)
        dp_min = float(self.p.water_dp_range.min_native)
        dp_max = float(self.p.water_dp_range.max_native)

        # Preliminary HWS target before solving per-AHU actuation
        if any_heat_req:
            hws_on_pre = 1
            if self.enable_kkt_hws:
                t_hw_pre = float(np.clip(st.t_hw_obs, 322.0, t_hw_max))
                dp_pre = float(np.clip(6.0 + 10.0 * min(1.0, max_h_err / 2.5), dp_min, dp_max))
            else:
                t_hw_pre = 342.0 if st.t_out < 287.15 else 330.0
                dp_pre = float(np.clip(6.0 + 14.0 * min(1.0, max_h_err / 2.0), dp_min, dp_max))
            t_hw_eff = max(t_hw_pre if st.is_ashp else max(st.t_hw_obs, 315.0), 312.0)
        else:
            hws_on_pre = 0
            dp_pre = dp_min
            t_hw_eff = max(st.t_hw_obs, 310.0)

        continuous = np.zeros(self.p.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.p.n_discrete, dtype=np.int32)

        ahu_on_arr, sat_cmd_arr, p_cmd_arr, rec_cmd_arr, t_sa_est_arr, damper_all, reheat_all, q_rht_all = self._evaluate_all_ahus_switched(
            st=st,
            zlo=zlo_eff,
            zhi=zhi_eff,
            c_lo=c_lo,
            occ_w_now=occ_w_now,
            occ_w_fut=occ_w_fut,
            hws_on=hws_on_pre,
            t_hw_eff=t_hw_eff,
            dp_bar=dp_pre,
            lam_e=lam_e,
            lam_rht=lam_rht,
            margin_v=margin_v,
            lambda_m=lambda_m,
        )

        for k, ahu in enumerate(self.p.ahus):
            discrete[ahu.act_discrete_idx] = int(ahu_on_arr[k])
            continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.to_normalized(float(sat_cmd_arr[k])))
            if ahu.act_pressure_idx is not None:
                continuous[ahu.act_pressure_idx] = np.float32(ahu.pressure_range.to_normalized(float(p_cmd_arr[k])))
            if ahu.act_recirc_idx is not None:
                continuous[ahu.act_recirc_idx] = np.float32(ahu.recirc_range.to_normalized(float(rec_cmd_arr[k])))

        # Vectorized damper & reheat actuation fill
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

        # Finalize exact KKT HWS command based on realized AHU heat requests
        active_rht = (ahu_on_arr[self._z_ahu_idx] != 0) & (reheat_all > 1e-4)
        if np.any(active_rht):
            hws_on = 1
            if self.enable_kkt_hws:
                t_hw_cmd, dp_cmd = self._solve_kkt_hws(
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
                    pump_design_w=self.hws_pump_design_w,
                    max_h_err=max_h_err,
                )
            else:
                t_hw_cmd, dp_cmd = t_hw_pre, dp_pre
        else:
            hws_on = 0
            dp_cmd = dp_min
            if self.enable_kkt_hws:
                # CRITICAL boiler discovery: shut off gas burner via 310 K unless within tight JIT boiler pre-ramp
                if (not st.is_ashp) and (not cm_now) and (dow < 5) and (st.t_out < 285.0):
                    # Only precharge boiler tank 25-45 min before required heating wake-up
                    jit_boiler_h = max(0.35, min(0.75, t_req_h + 0.35)) if t_req_h > 0.05 else 0.50
                    if h_to <= jit_boiler_h and float(np.min(st.t_air_now - zlo_c)) < 1.5:
                        t_hw_cmd = float(np.clip(336.0 if st.t_out < 273.15 else 326.0, t_hw_min, t_hw_max))
                    else:
                        t_hw_cmd = float(np.clip(310.0, t_hw_min, t_hw_max))
                else:
                    t_hw_cmd = float(np.clip(310.0, t_hw_min, t_hw_max))
            else:
                t_hw_cmd = float(np.clip(335.0 if st.t_out < 287.15 else t_hw_min, t_hw_min, t_hw_max))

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
