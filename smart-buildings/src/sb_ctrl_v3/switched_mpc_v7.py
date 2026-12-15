"""Version 3 SwitchedMPCV7Policy implementing modular L1-L5 upgrades.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`
or use any network/subprocess modules.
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
)
from sb_ctrl.policies.supervisory import (
    ECON_K_PER_PA,
    exact_combined_marginal_weights,
)
from sb_ctrl.policies.switched_mpc import (
    STEP_HOURS,
    SwitchedMPCV6Policy,
)
from sb_ctrl_v3.observer_v3 import CalibratedObserverV3, ObserverStateV3


class SwitchedMPCV7Policy(SwitchedMPCV6Policy):
    """V3 Track B policy adding L1-L5 modular physics & observer upgrades."""

    name = "v7_graph_switched_mpc"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        enable_l1_pontryagin_preheat: bool = False,
        enable_l1_obs_decomp: bool = False,
        enable_l1_qcm_ff: bool = False,
        qcm_ff_warm_gain: float = 0.85,
        qcm_ff_cold_gain: float = 0.0,
        l1_decomp_cold_safe: bool = False,
        enable_l1_pontryagin_wake: bool = False,
        enable_l2_eod_coast: bool = False,
        enable_l3_200pa_duty_cycle: bool = False,
        enable_l4_outlier_p_and_admm: bool = False,
        enable_l5_safe_holiday: bool = False,
        cold_lock_t_out_k: float = 0.0,
        l5_polar_standby_k: float = 238.15,
        l5_cold_latch_k: float = 0.0,
        l5_cold_stage2_only: bool = False,
        margin_floor_cool_k: float = -1.0,
        precond_safety_lead_steps: float = 1.0,
        eod_coast_horizon_h: float = 1.00,
        pulse_200pa_depth_k: float = 0.25,
        boiler_drain_floor_margin_k: float = 2.5,
        soft_p_max_oob_k: float = 0.35,
        **v6_kwargs: Any,
    ) -> None:
        """Initialize V3 switched MPC with modular L1-L5 flags and tunable knobs.

        Args:
            building_meta_data: Scenario metadata from inference server / simulator.
            action_spec: Gym space specification for continuous & discrete actions.
            enable_l1_pontryagin_preheat: Enable both L1 obs decomp and wakeup.
            enable_l1_obs_decomp: Enable zero-bias ObserverV3 explicit load decomp.
            enable_l1_qcm_ff: Enable transition-measured internal-gain feed-forward.
            qcm_ff_warm_gain: Warm/cooling gain for cm_now internal-gain step.
            qcm_ff_cold_gain: Cold-heating gain for cm_now internal-gain step.
            l1_decomp_cold_safe: Gate positive q_cm jump off during cold heating.
            enable_l1_pontryagin_wake: Enable bounded Pontryagin Bang-On wakeup.
            enable_l2_eod_coast: Enable clean ALL-OFF EoD coast-down check.
            enable_l3_200pa_duty_cycle: Enable 200 Pa regime-gated duty-cycling.
            enable_l4_outlier_p_and_admm: Enable soft outlier P_static & ADMM relax.
            enable_l5_safe_holiday: Enable 1/V Two-Stage holiday & holiday freeze guard.
            cold_lock_t_out_k: OAT threshold (K) below which arrival lock >= 0.25 h.
            l5_polar_standby_k: OAT threshold (K) below which L5 holiday stays standby.
            l5_cold_latch_k: Daily OAT threshold (K) latching L5 holiday cold guard.
            l5_cold_stage2_only: Allow Stage-2 warm standby (no shutoff) on cold latch.
            margin_floor_cool_k: Cooling-only margin floor (K) on zhi_t; <0 disables.
            precond_safety_lead_steps: Safety lead steps before Bang-On preheat.
            eod_coast_horizon_h: Pre-departure coast-down window in hours.
            pulse_200pa_depth_k: Deadband step depth (K) for 200 Pa duty cycles.
            boiler_drain_floor_margin_k: Reserved V3 drain floor knob.
            soft_p_max_oob_k: Post-step-0 max excursion veto (K) for outlier P trim.
            **v6_kwargs: Keyword arguments forwarded to `SwitchedMPCV6Policy`.
        """
        default_tau_h = float(v6_kwargs.get("default_tau_h", 4.0))
        super().__init__(building_meta_data, action_spec, **v6_kwargs)

        self.enable_l1_pontryagin_preheat = bool(enable_l1_pontryagin_preheat)
        self.enable_l1_obs_decomp = bool(
            enable_l1_obs_decomp or enable_l1_pontryagin_preheat
        )
        self.enable_l1_qcm_ff = bool(enable_l1_qcm_ff)
        self.qcm_ff_warm_gain = float(qcm_ff_warm_gain)
        self.qcm_ff_cold_gain = float(qcm_ff_cold_gain)
        self.l1_decomp_cold_safe = bool(l1_decomp_cold_safe)
        self.enable_l1_pontryagin_wake = bool(
            enable_l1_pontryagin_wake or enable_l1_pontryagin_preheat
        )
        self.enable_l2_eod_coast = bool(enable_l2_eod_coast)
        self.enable_l3_200pa_duty_cycle = bool(enable_l3_200pa_duty_cycle)
        self.enable_l4_outlier_p_and_admm = bool(enable_l4_outlier_p_and_admm)
        self.enable_l5_safe_holiday = bool(enable_l5_safe_holiday)
        self.cold_lock_t_out_k = float(cold_lock_t_out_k)
        self.l5_polar_standby_k = float(l5_polar_standby_k)
        self.l5_cold_latch_k = float(l5_cold_latch_k)
        self.l5_cold_stage2_only = bool(l5_cold_stage2_only)
        self.margin_floor_cool_k = float(margin_floor_cool_k)
        self._l5_dow: int = -1
        self._l5_cold_day: bool = False

        self.precond_safety_lead_steps = float(precond_safety_lead_steps)
        self.eod_coast_horizon_h = float(eod_coast_horizon_h)
        self.pulse_200pa_depth_k = float(pulse_200pa_depth_k)
        self.boiler_drain_floor_margin_k = float(boiler_drain_floor_margin_k)
        self.soft_p_max_oob_k = float(soft_p_max_oob_k)

        self.observer = CalibratedObserverV3(
            self.p,
            building_meta_data=building_meta_data,
            default_tau_h=default_tau_h,
            enable_explicit_load_decomp=self.enable_l1_obs_decomp,
            enable_safe_holiday_v3=self.enable_l5_safe_holiday,
            enable_qcm_ff=self.enable_l1_qcm_ff,
            qcm_ff_warm_gain=self.qcm_ff_warm_gain,
            qcm_ff_cold_gain=self.qcm_ff_cold_gain,
            l1_decomp_cold_safe=self.l1_decomp_cold_safe,
            need_graph_priors=(
                self.enable_l1_obs_decomp or self.enable_l1_pontryagin_wake
            ),
        )
        self._ahu_zone_idx = self.observer.ahu_zone_indices
        self._z_ahu_idx = self.observer.z_ahu_idx

    def reset(self) -> None:
        """Reset V6/V7 policy and day-latched cold holiday state cleanly."""
        super().reset()
        self._l5_dow = -1
        self._l5_cold_day = False

    def _any_v3_lever_enabled(self) -> bool:
        """Return True if any V3 modular lever L1..L5 is active."""
        return (
            self.enable_l1_obs_decomp
            or self.enable_l1_qcm_ff
            or self.enable_l1_pontryagin_wake
            or self.enable_l2_eod_coast
            or self.enable_l3_200pa_duty_cycle
            or self.enable_l4_outlier_p_and_admm
            or self.enable_l5_safe_holiday
            or (self.cold_lock_t_out_k > 0.0)
            or (self.margin_floor_cool_k >= 0.0)
        )

    def _compute_pontryagin_wakeup_k(
        self,
        *,
        st: ObserverStateV3,
        cm_now: bool,
        cont_hour: float,
        dow: int,
        h_to: float,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Compute V2-bounded Bang-On wakeup reachability via Graph-2R2C."""
        fg_active_k, fg_floor_k, t_req_v2, t_pre_v2, t_pre_tgt = (
            super()._compute_cold_guard_and_wakeup(
                st=st,
                cm_now=cm_now,
                cont_hour=cont_hour,
                dow=dow,
                zlo_c=zlo_c,
                zhi_c=zhi_c,
            )
        )
        k_ahus = self.n_ahus
        if cm_now or k_ahus == 0 or self.n_zones == 0 or h_to <= 0.0 or h_to > 8.5:
            return fg_active_k, fg_floor_k, t_req_v2, t_pre_v2, t_pre_tgt

        n_rem = max(1, int(round(h_to * 12.0)))
        z_ahu = self._z_ahu_idx
        t_out = float(st.t_out)
        v2_due_k = (t_req_v2 > 0.01) & (h_to <= t_req_v2)

        if not np.any(v2_due_k):
            return (
                fg_active_k,
                fg_floor_k,
                np.zeros(k_ahus, dtype=np.float64),
                t_pre_v2,
                t_pre_tgt,
            )

        if n_rem == 1:
            miss = (st.t_free_next < zlo_c + 0.06) | (st.t_free_next > zhi_c - 0.06)
            bang_k = np.zeros(k_ahus, dtype=bool)
            np.logical_or.at(bang_k, z_ahu, miss)
            bang_k = bang_k & v2_due_k
        elif n_rem <= 48:
            idx_end = min(st.t_out_forecast_12h.size - 1, n_rem - 1)
            t_out_end = float(st.t_out_forecast_12h[idx_end])
            q_heat_cap = self._compute_plant_heat_cap_z(
                st, zlo_c, t_out_ref=min(t_out, t_out_end), dp_plan=18.0
            )
            ahu_share = self._ahu_simultaneous_share(st)
            q_cool_cap = np.maximum(
                500.0,
                AIR_RHO_CP
                * st.q_max
                * ahu_share
                * math.sqrt(0.75)
                * np.maximum(2.0, st.t_air_now - self._ahu_sat_mins[z_ahu]),
            )
            ta = st.t_air_now.copy()
            tm = st.t_mass_now.copy()
            ak = st.alpha
            gm = st.g_mass
            ua = st.ua_est
            beta = float(st.beta_eff)
            inv_d = 1.0 / np.maximum(ak + gm + ua, 1e-6)
            gw = st.g_wall_eff
            w_norm = st.w_wall_norm
            use_g = bool(st.use_graph_multistep)
            q_base = st.q_load - ua * (t_out - st.t_air_now)
            wait_steps = min(
                n_rem - 1, 1 + int(round(max(0.0, self.precond_safety_lead_steps)))
            )

            for s_idx in range(n_rem):
                fc_idx = min(st.t_out_forecast_12h.size - 1, s_idx)
                to_s = float(st.t_out_forecast_12h[fc_idx])
                grad_w = ((w_norm @ ta) - ta) if use_g else 0.0
                ta_free = (
                    ak * ta + gm * tm + ua * to_s + gw * grad_w + q_base
                ) * inv_d
                if s_idx < wait_steps:
                    ta = ta_free
                else:
                    q_h = np.minimum(
                        q_heat_cap,
                        np.maximum(0.0, (zlo_c + 0.10 - ta_free) / inv_d),
                    )
                    q_c = np.minimum(
                        q_cool_cap,
                        np.maximum(0.0, (ta_free - (zhi_c - 0.10)) / inv_d),
                    )
                    ta = ta_free + (q_h - q_c) * inv_d
                tm = (1.0 - beta) * tm + beta * ta

            miss_w = (ta < zlo_c + 0.05) | (ta > zhi_c - 0.05)
            bang_k = np.zeros(k_ahus, dtype=bool)
            np.logical_or.at(bang_k, z_ahu, miss_w)
            if t_out < 258.15:
                bang_k = v2_due_k
            else:
                bang_k = bang_k & v2_due_k
        else:
            bang_k = v2_due_k

        t_req_eff = np.where(bang_k, h_to + 0.05, 0.0)
        return fg_active_k, fg_floor_k, t_req_eff, t_pre_v2, t_pre_tgt

    def _compute_admm_schedule_v3(
        self,
        *,
        st: ObserverStateV3,
        cont_hour: float,
        dow: int,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run 12-block ADMM with eta_storage-discounted thermal-mass value."""
        shift_0, _lam_v2 = super()._solve_12block_admm(
            st=st, cont_hour=cont_hour, dow=dow, zlo_c=zlo_c, zhi_c=zhi_c
        )
        eta = np.exp(
            -6.0
            * 3600.0
            * st.ua_est
            / np.maximum(st.c_mass_est, 1.0)
        )
        # Re-scale storage arbitrage gently by 6h retention factor
        lam_scaled = np.clip(_lam_v2 * 2.5 * eta, -0.0025, 0.0025)
        return shift_0, lam_scaled

    def _evaluate_all_ahus_v3(
        self,
        *,
        st: ObserverStateV3,
        zlo: np.ndarray,
        zhi: np.ndarray,
        zlo_t: np.ndarray,
        zhi_t: np.ndarray,
        c_lo: float,
        occ_w_now: float | np.ndarray,
        occ_w_fut: float,
        end_taper: float,
        hours_left: float,
        ms: float,
        cont_hour: float,
        hws_on: int,
        t_hw_eff: float,
        dp_bar: float,
        lam_e: float,
        lam_rht: float,
        lam_e_rec: float,
        lam_rht_rec: float,
        is_active_occ: bool,
        lambda_m: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Vectorized `(C, K, V)` evaluation supporting L2 EoD, L3 200Pa, L4 soft P."""
        K = self.n_ahus
        V = self.n_zones
        z_zero = np.zeros(V, dtype=np.float64)
        z_min_d = np.full(V, MIN_DAMPER, dtype=np.float64)
        k_zero_i = np.zeros(K, dtype=np.int32)
        k_zero_f = np.zeros(K, dtype=np.float64)
        k_one_f = np.ones(K, dtype=np.float64)
        occ_w_k = np.broadcast_to(np.asarray(occ_w_now, dtype=np.float64), (K,))
        if K == 0 or V == 0 or not np.any(occ_w_k > 0.0):
            t_ret = (
                self._ahu_area_mat @ st.t_air_now
                if (K > 0 and V > 0)
                else np.full(K, 294.0)
            )
            return (
                k_zero_i,
                self._ahu_sat_mins.copy(),
                k_zero_f,
                k_one_f,
                t_ret,
                z_min_d,
                z_zero,
                z_zero,
            )

        tf = np.where(np.isfinite(st.t_free_next), st.t_free_next, st.t_air_now)
        c_err0 = np.maximum(0.0, tf - (zhi - 0.05))
        h_err0 = np.maximum(0.0, (zlo + 0.05) - tf)
        c_err_in = np.maximum(0.0, tf - zhi_t)
        h_err_in = np.maximum(0.0, zlo_t - tf)
        if not (
            np.any(c_err0 > 0.0)
            or np.any(h_err0 > 0.0)
            or np.any(c_err_in > 0.0)
            or np.any(h_err_in > 0.0)
        ):
            t_ret = self._ahu_area_mat @ st.t_air_now
            return (
                k_zero_i,
                self._ahu_sat_mins.copy(),
                k_zero_f,
                k_one_f,
                t_ret,
                z_min_d,
                z_zero,
                z_zero,
            )

        eff_c = np.zeros(K, dtype=np.float64)
        eff_h = np.zeros(K, dtype=np.float64)
        np.maximum.at(eff_c, self._z_ahu_idx, np.maximum(c_err0, c_err_in))
        np.maximum.at(eff_h, self._z_ahu_idx, np.maximum(h_err0, h_err_in))
        need_cool = (eff_c > 0.0) & (occ_w_k > 0.0)
        need_heat = (eff_h > 0.0) & (hws_on != 0) & (occ_w_k > 0.0)

        t_ret = self._ahu_area_mat @ st.t_air_now
        t_out = float(st.t_out)
        sat_min = self._ahu_sat_mins
        sat_max = self._ahu_sat_maxs
        p_max = self._ahu_p_maxs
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
        sat_levels_5 = np.minimum(
            sat_max[None, :], np.maximum(sat_min[None, :], sat_levels_5)
        )
        dt_out = t_ret - t_out
        if np.any(dt_out > 1e-3):
            econ_t5 = (
                sat_levels_5
                if self.enable_full_economizer
                else np.maximum(sat_levels_5, c_lo - 1.0)
            )
            econ_ok5 = (
                dt_out[None, :] > max(1e-3, MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
            ) & (t_ret[None, :] > econ_t5)
            f_oa5 = np.minimum(
                1.0,
                np.maximum(
                    0.30, (t_ret[None, :] - econ_t5) / np.maximum(dt_out[None, :], 1e-3)
                ),
            )
            rec5_eff = np.minimum(
                np.where(econ_ok5, np.minimum(1.0, np.maximum(0.0, 1.0 - f_oa5)), 1.0),
                0.70,
            )
        else:
            rec5_eff = np.full((5, K), 0.70, dtype=np.float64)
        tsa_5_k = np.minimum(
            rec5_eff * t_ret[None, :] + (1.0 - rec5_eff) * t_out, sat_levels_5
        )
        tsa_5_v = tsa_5_k[:, z_ahu]
        coolable_5 = (tf[None, :] > zhi_t[None, :]) & (tsa_5_v < (zhi_t[None, :] - 0.1))
        q_req_c5 = np.where(
            coolable_5,
            dk_z[None, :]
            * np.maximum(0.0, tf[None, :] - zhi_t[None, :])
            / np.maximum(1.0, AIR_RHO_CP * np.maximum(0.5, zhi_t[None, :] - tsa_5_v)),
            0.0,
        )
        p_req_c5_v = DESIGN_STATIC_PRESSURE_PA * ((q_req_c5 / q_max_safe[None, :]) ** 2)
        p_req_cool_5 = np.full((5, K), MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        for j in range(5):
            np.maximum.at(p_req_cool_5[j], z_ahu, p_req_c5_v[j])
        p_req_cool_5 = np.clip(
            p_req_cool_5 * 1.04, MIN_STATIC_PRESSURE_PA, p_max[None, :]
        )

        t_dis_cap_z = np.minimum(
            MAX_DISCHARGE_AIR_K, np.maximum(zlo_t + 2.0, t_hw_eff - 2.0)
        )
        q_req_h_z = (
            dk_z
            * np.maximum(0.0, zlo_t - tf)
            / np.maximum(1.0, AIR_RHO_CP * np.maximum(1.0, t_dis_cap_z - zlo_t))
        )
        p_req_h_z = DESIGN_STATIC_PRESSURE_PA * ((q_req_h_z / q_max_safe) ** 2)
        p_req_heat_k = np.full(K, MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        np.maximum.at(p_req_heat_k, z_ahu, p_req_h_z)
        p_req_heat_k = np.clip(p_req_heat_k * 1.04, MIN_STATIC_PRESSURE_PA, p_max)

        c_l3_on = self.enable_l3_200pa_duty_cycle
        c_l4_on = self.enable_l4_outlier_p_and_admm
        n_base = 16
        idx_l3 = n_base
        idx_l4 = n_base + (2 if c_l3_on else 0)
        C = n_base + (2 if c_l3_on else 0) + (2 if c_l4_on else 0)

        c_on = np.ones((C, K), dtype=np.int32)
        c_on[0, :] = 0
        mode_l = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2]
        depth_l = [0.0] * n_base
        if c_l3_on:
            mode_l += [2, 1]
            depth_l += [self.pulse_200pa_depth_k, self.pulse_200pa_depth_k]
        if c_l4_on:
            mode_l += [1, 2]
            depth_l += [0.0, 0.0]
        c_mode = np.array(mode_l, dtype=np.int32)[:, None] * np.ones(
            (1, K), dtype=np.int32
        )
        c_depth = np.array(depth_l, dtype=np.float64)[:, None] * np.ones((1, K))

        c_sat = np.empty((C, K), dtype=np.float64)
        c_sat[0] = sat_min
        c_sat[1:6] = sat_levels_5
        c_sat[6:11] = sat_levels_5
        c_sat[11] = sat_min
        c_sat[12:16] = sat_max
        if c_l3_on:
            c_sat[idx_l3] = np.minimum(sat_max, 305.15)
            c_sat[idx_l3 + 1] = sat_min
        if c_l4_on:
            c_sat[idx_l4] = sat_min
            c_sat[idx_l4 + 1] = sat_max
        c_sat = np.minimum(sat_max[None, :], np.maximum(sat_min[None, :], c_sat))

        c_p = np.full((C, K), MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        c_p[0, :] = 0.0
        c_p[6:11, :] = p_req_cool_5
        c_p[11, :] = p_max
        c_p[13, :] = p_req_heat_k
        c_p[14, :] = np.minimum(
            p_max, np.maximum(MIN_STATIC_PRESSURE_PA, 0.5 * (p_req_heat_k + p_max))
        )
        c_p[15, :] = p_max

        p_cool_2nd = p_req_cool_5[0].copy()
        p_heat_2nd = p_req_heat_k.copy()
        if c_l4_on:
            for k in range(K):
                zi = self._ahu_zone_idx[k]
                if zi.size >= 2:
                    p_cool_2nd[k] = float(
                        np.clip(
                            float(np.partition(p_req_c5_v[0, zi], -2)[-2]) * 1.04,
                            MIN_STATIC_PRESSURE_PA,
                            p_max[k],
                        )
                    )
                    p_heat_2nd[k] = float(
                        np.clip(
                            float(np.partition(p_req_h_z[zi], -2)[-2]) * 1.04,
                            MIN_STATIC_PRESSURE_PA,
                            p_max[k],
                        )
                    )
            c_p[idx_l4, :] = p_cool_2nd
            c_p[idx_l4 + 1, :] = p_heat_2nd
        c_p[1:, :] = np.minimum(
            p_max[None, :], np.maximum(MIN_STATIC_PRESSURE_PA, c_p[1:, :])
        )

        c_rec = np.ones((C, K), dtype=np.float64)
        cool_econ_ck = c_mode == 1
        if np.any(dt_out > 1e-3):
            econ_t = (
                c_sat if self.enable_full_economizer else np.maximum(c_sat, c_lo - 1.0)
            )
            econ_ok = (
                cool_econ_ck
                & (dt_out[None, :] > np.maximum(1e-3, c_p * ECON_K_PER_PA))
                & (t_ret[None, :] > econ_t)
            )
            f_oa = np.minimum(
                1.0,
                np.maximum(
                    0.30, (t_ret[None, :] - econ_t) / np.maximum(dt_out[None, :], 1e-3)
                ),
            )
            c_rec = np.where(
                econ_ok, np.minimum(1.0, np.maximum(0.0, 1.0 - f_oa)), 1.0
            )
        if self.enable_full_economizer and np.any(-dt_out > 0.5):
            heat_econ_ok = (c_mode == 2) & (
                (lam_rht * AIR_RHO_CP * (-dt_out[None, :])) > (lam_e * c_p / 0.9)
            )
            c_rec = np.where(heat_econ_ok, 0.0, c_rec)
        c_rec_eff = np.minimum(c_rec, 0.70)
        c_tmix = c_rec_eff * t_ret[None, :] + (1.0 - c_rec_eff) * t_out
        c_tsa = np.minimum(c_tmix, c_sat)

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
        # Always use zero-bias non-envelope load matching st.t_free_next
        q_int_cur = st.q_load - ua * (t_out - st.t_air_now)

        zlo_b = zlo[None, :]
        zhi_b = zhi[None, :]
        zlo_t_b = zlo_t[None, :]
        zhi_t_b = zhi_t[None, :]

        # L3 uses Kelvin depth directly (0.25 K shallow step inside deadband)
        zhi_t0 = np.where(
            (zv_mode == 1) & (zv_depth > 0.0),
            np.maximum(zlo_t_b + 0.15, zhi_t_b - zv_depth),
            zhi_t_b,
        )
        zlo_t0 = np.where(
            (zv_mode == 2) & (zv_depth > 0.0),
            np.minimum(zhi_t_b - 0.15, zlo_t_b + zv_depth),
            zlo_t_b,
        )
        zhi_t0 = np.maximum(zlo_t0 + 0.10, zhi_t0)

        g_full = (
            AIR_RHO_CP * qm[None, :] * np.sqrt(zv_p_eff / DESIGN_STATIC_PRESSURE_PA)
        )
        g_min = MIN_DAMPER * g_full

        cool_m = (zv_on == 1) & (tf[None, :] > zhi_t0) & (zv_tsa < (zhi_t0 - 0.1))
        d_cool = np.minimum(
            1.0,
            np.maximum(
                MIN_DAMPER,
                dk[None, :]
                * (tf[None, :] - zhi_t0)
                / np.maximum((zhi_t0 - zv_tsa) * g_full, 1e-6),
            ),
        )
        t_vent = (dk[None, :] * tf[None, :] + g_min * zv_tsa) / np.maximum(
            dk[None, :] + g_min, 1e-6
        )
        heat_m = (
            (~cool_m)
            & (zv_on == 1)
            & (hws_on != 0)
            & (t_vent < zlo_t0)
            & (t_hw_eff > zv_tsa + 1.0)
        )
        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.1))
        q_net_req = dk[None, :] * (zlo_t0 - tf[None, :])
        g_peak = (
            cw_max
            * np.maximum(0.0, t_hw_eff - zv_tsa)
            / np.maximum(0.5, MAX_DISCHARGE_AIR_K - zv_tsa)
        )
        denom_35 = MAX_DISCHARGE_AIR_K - zlo_t0
        g_req_35 = np.where(
            denom_35 > 0.5,
            np.maximum(g_min, q_net_req / np.maximum(denom_35, 0.5)),
            g_min,
        )
        g_heat = np.minimum(
            g_full, np.maximum(g_min, np.minimum(g_req_35, 0.98 * g_peak))
        )
        d_heat = np.minimum(
            1.0, np.maximum(MIN_DAMPER, g_heat / np.maximum(g_full, 1e-6))
        )
        q_rht_req = np.maximum(0.0, q_net_req + g_heat * (zlo_t0 - zv_tsa))
        r_heat = np.minimum(
            1.0,
            np.maximum(
                0.0,
                q_rht_req
                / np.maximum(cw_max * np.maximum(1.0, t_hw_eff - zv_tsa), 1e-6),
            ),
        )

        damper_0 = np.where(
            zv_on == 1,
            np.where(cool_m, d_cool, np.where(heat_m, d_heat, MIN_DAMPER)),
            MIN_DAMPER,
        )
        reheat_0 = np.where((zv_on == 1) & heat_m, r_heat, 0.0)

        zone_mask_T = self._ahu_zone_mask.T
        q_unrest = (
            damper_0 * qm[None, :] * np.sqrt(zv_p_eff / DESIGN_STATIC_PRESSURE_PA)
        )
        q_sum_ck = q_unrest @ zone_mask_T
        caps = np.maximum(st.ahu_max_flow, 1e-3)[None, :]
        flow_ratio_ck = np.minimum(1.0, caps / np.maximum(q_sum_ck, 1e-9))
        q_actual = np.where(zv_on == 1, q_unrest * flow_ratio_ck[:, z_ahu], 0.0)
        q_tot_ck = np.where(c_on == 1, np.minimum(caps, q_sum_ck), 0.0)
        g_air_0 = AIR_RHO_CP * q_actual

        if hws_on != 0 and dp_bar > 0.0:
            gap_0 = np.maximum(0.0, t_hw_eff - zv_tsa)
            hr_0 = np.maximum(0.0, MAX_DISCHARGE_AIR_K - zv_tsa)
            cw_0 = (
                WATER_RHO_CP
                * VAV_REHEAT_KV_SI
                * math.sqrt(max(dp_bar, 0.0))
                * reheat_0
            )
            eff_0 = np.where(
                (zv_on == 1) & (gap_0 > 1e-6) & (hr_0 > 0.0),
                np.minimum(
                    1.0,
                    np.minimum(
                        cw_0 / np.maximum(g_air_0, 1e-6), hr_0 / np.maximum(gap_0, 1e-6)
                    ),
                ),
                0.0,
            )
            q_rht_0 = eff_0 * g_air_0 * gap_0
            p_pump_ck = np.where(
                c_on == 1,
                ((cw_0 @ zone_mask_T) / WATER_RHO_CP) * (dp_bar * 1.0e5) / 0.98,
                0.0,
            )
        else:
            q_rht_0 = np.zeros_like(g_air_0)
            p_pump_ck = np.zeros((C, K), dtype=np.float64)

        ta = (dk[None, :] * tf[None, :] + g_air_0 * zv_tsa + q_rht_0) / np.maximum(
            dk[None, :] + g_air_0, 1e-6
        )
        tm = (1.0 - beta) * st.t_mass_now[None, :] + beta * ta

        p_fan_ck = np.where(
            c_on == 1, q_tot_ck * (1.0 + (1.0 - c_rec_eff)) * c_p / 0.9, 0.0
        )
        p_ac_ck = np.where(
            c_on == 1,
            q_tot_ck * AIR_RHO_CP * np.maximum(0.0, c_tmix - c_tsa) / 3.5,
            0.0,
        )
        q_rht_ck = q_rht_0 @ zone_mask_T

        max_oob_k = np.zeros(K, dtype=np.float64)
        np.maximum.at(
            max_oob_k,
            z_ahu,
            np.maximum(np.maximum(0.0, zlo - tf), np.maximum(0.0, tf - zhi)),
        )
        in_recovery_k = (not is_active_occ) | (max_oob_k >= 0.60)
        lam_e_k = np.where(in_recovery_k, lam_e_rec, lam_e)[None, :]
        lam_rht_k = np.where(in_recovery_k, lam_rht_rec, lam_rht)[None, :]

        reg_scale_now_k = (0.6 * occ_w_k / V)[None, :]
        dev_0 = np.maximum(0.0, np.maximum(zlo_b - ta, ta - zhi_b))
        reg_ck = self._regret_vec(dev_0) @ zone_mask_T
        total_loss_ck = (
            reg_scale_now_k * reg_ck
            + lam_e_k * (p_fan_ck + p_ac_ck + p_pump_ck)
            + lam_rht_k * q_rht_ck
        )

        # Build validity mask early so L3 rollout knows which AHUs qualify
        invalid = np.zeros((C, K), dtype=bool)
        invalid[1:12, ~need_cool] = True
        invalid[12:16, ~need_heat] = True

        if c_l3_on:
            # Regime gating for strictly-200 Pa duty cycles
            min_d_cool_k = np.zeros(K, dtype=np.float64)
            min_d_heat_k = np.zeros(K, dtype=np.float64)
            for k in range(K):
                zi = self._ahu_zone_idx[k]
                if zi.size > 0:
                    min_d_cool_k[k] = float(
                        np.mean(damper_0[1, zi] <= MIN_DAMPER + 0.02)
                    )
                    min_d_heat_k[k] = float(
                        np.mean(damper_0[12, zi] <= MIN_DAMPER + 0.02)
                    )

            cool_trim_costs = np.where(
                need_cool[None, :], total_loss_ck[1:12], 1e30
            )
            best_trim_idx = np.argmin(cool_trim_costs, axis=0) + 1
            best_trim_sat = c_sat[best_trim_idx, np.arange(K)]
            l3_ok_base = (
                is_active_occ
                & (cont_hour >= ms + 1.0)
                & (hours_left >= 0.75)
                & (max_oob_k < 0.05)
            )
            invalid[idx_l3] = ~(
                l3_ok_base
                & need_heat
                & (~need_cool)
                & (t_out < c_lo - 4.0)
                & (min_d_heat_k >= 0.35)
            )
            invalid[idx_l3 + 1] = ~(
                l3_ok_base
                & need_cool
                & (~need_heat)
                & ((best_trim_sat > sat_min + 2.5) | (min_d_cool_k >= 0.45))
            )

        if c_l4_on:
            l4_base = is_active_occ & (max_oob_k < 0.25)
            max_dev0_k = np.zeros((C, K), dtype=np.float64)
            for c_i in (idx_l4, idx_l4 + 1):
                np.maximum.at(max_dev0_k[c_i], z_ahu, dev_0[c_i])
            invalid[idx_l4] = ~(
                l4_base
                & need_cool
                & (p_req_cool_5[0] > p_cool_2nd + 80.0)
                & (max_dev0_k[idx_l4] <= self.soft_p_max_oob_k)
            )
            invalid[idx_l4 + 1] = ~(
                l4_base
                & need_heat
                & (p_req_heat_k > p_heat_2nd + 80.0)
                & (max_dev0_k[idx_l4 + 1] <= self.soft_p_max_oob_k)
            )

        # L3 H=8 Graph-2R2C coasting rollout ONLY when at least one AHU has valid L3
        if (
            c_l3_on
            and occ_w_fut > 0.0
            and not (self.enable_l2_eod_coast and hours_left <= 0.42)
            and (np.any(~invalid[idx_l3]) or np.any(~invalid[idx_l3 + 1]))
        ):
            l3_ahu_active = (~invalid[idx_l3]) | (~invalid[idx_l3 + 1])
            ta_c = ta.copy()
            tm_c = tm.copy()
            area_mat_T = self._ahu_area_mat.T
            q_min_k = (
                (qm @ zone_mask_T)
                * MIN_DAMPER
                * math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
            )
            zlo_fut = zlo_b + 0.03
            zhi_fut = zhi_b - 0.03
            reg_scale_fut = 0.6 * occ_w_fut / V
            inv_dk = 1.0 / np.maximum(dk + ua, 1e-6)
            use_g = bool(st.use_graph_multistep)
            roll_loss = np.zeros((C, K), dtype=np.float64)

            for _h in range(1, 8):
                grad_w = (
                    ((ta_c @ st.w_wall_norm.T) - ta_c) * st.g_wall_eff[None, :]
                    if use_g
                    else 0.0
                )
                tf_h = (
                    ak[None, :] * ta_c
                    + gm[None, :] * tm_c
                    + (ua * t_out + q_int_cur)[None, :]
                    + grad_w
                ) * inv_dk[None, :]
                h_err = np.maximum(0.0, zlo_fut - tf_h)
                c_err = np.maximum(0.0, tf_h - zhi_fut)
                q_z_h = (dk[None, :] * h_err) @ zone_mask_T
                q_z_c = (dk[None, :] * c_err) @ zone_mask_T
                need_h_ck = (q_z_h > 1.0) | (q_z_c > 1.0)
                t_ret_h = ta_c @ area_mat_T
                is_c_h = (q_z_c >= q_z_h) | (hws_on == 0)

                can_econ_h = (t_out < t_ret_h) & (
                    (t_ret_h - t_out) > MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA
                )
                t_mix_h = 0.70 * t_ret_h + 0.30 * t_out
                t_sa_c_h = np.maximum(sat_min[None, :], t_ret_h - 10.0)
                q_air_c = np.minimum(
                    caps,
                    np.maximum(
                        q_min_k[None, :],
                        q_z_c
                        / np.maximum(
                            1.0, AIR_RHO_CP * np.maximum(1.5, t_ret_h - t_sa_c_h)
                        ),
                    ),
                )
                p_ac_h = np.where(
                    can_econ_h,
                    0.0,
                    AIR_RHO_CP * q_air_c * np.maximum(0.0, t_mix_h - t_sa_c_h) / 3.5,
                )
                p_fan_c = (
                    q_air_c
                    * np.where(can_econ_h, 1.80, 1.30)
                    * MIN_STATIC_PRESSURE_PA
                    / 0.9
                )
                cost_c_h = lam_e * (p_fan_c + p_ac_h)

                t_sa_h = np.minimum(sat_max[None, :], t_mix_h)
                q_air_h = np.minimum(
                    caps,
                    np.maximum(
                        q_min_k[None, :],
                        q_z_h
                        / np.maximum(
                            1.0,
                            AIR_RHO_CP * np.maximum(2.0, MAX_DISCHARGE_AIR_K - t_ret_h),
                        ),
                    ),
                )
                q_rht_h = q_z_h + AIR_RHO_CP * q_air_h * np.maximum(
                    0.0, t_ret_h - t_sa_h
                )
                p_fan_h = q_air_h * 1.30 * MIN_STATIC_PRESSURE_PA / 0.9
                cost_h_h = lam_e * p_fan_h + lam_rht * q_rht_h

                dev_h = np.maximum(0.0, np.maximum(zlo_b - tf_h, tf_h - zhi_b))
                reg_h_ck = reg_scale_fut * np.where(
                    need_h_ck, 0.0, self._regret_vec(dev_h) @ zone_mask_T
                )
                roll_loss += (
                    np.where(need_h_ck, np.where(is_c_h, cost_c_h, cost_h_h), 0.0)
                    + reg_h_ck
                )
                need_h_cv = need_h_ck[:, z_ahu]
                ta_c = np.where(
                    need_h_cv, np.minimum(zhi_fut, np.maximum(zlo_fut, tf_h)), tf_h
                )
                tm_c = (1.0 - beta) * tm_c + beta * ta_c

            eta_st = np.exp(-8.0 * DT_SEC * ua / np.maximum(st.c_mass_est, 1.0))
            ret_w = 0.65 * eta_st * end_taper
            t_mix_k = 0.70 * t_ret + 0.30 * t_out
            can_econ_k = (t_out < t_ret) & (
                (t_ret - t_out) > MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA
            )
            c_th_c = np.where(
                can_econ_k,
                lam_e
                * (1.80 * MIN_STATIC_PRESSURE_PA / 0.9)
                / (AIR_RHO_CP * np.maximum(2.0, t_ret - t_out)),
                lam_e
                * (
                    np.maximum(0.0, t_mix_k - sat_min)
                    / (3.5 * np.maximum(2.0, t_ret - sat_min))
                    + (1.30 * MIN_STATIC_PRESSURE_PA / 0.9)
                    / (AIR_RHO_CP * np.maximum(2.0, t_ret - sat_min))
                ),
            )
            t_sa_hk = np.minimum(sat_max, t_mix_k)
            c_th_h = lam_rht * (
                1.0
                + np.maximum(0.0, t_ret - t_sa_hk)
                / np.maximum(2.0, MAX_DISCHARGE_AIR_K - t_ret)
            ) + lam_e * (1.30 * MIN_STATIC_PRESSURE_PA / 0.9) / (
                AIR_RHO_CP * np.maximum(2.0, MAX_DISCHARGE_AIR_K - t_ret)
            )
            q_stored = ak[None, :] * (ta_c - st.t_air_now[None, :]) + (
                st.c_mass_est / DT_SEC
            )[None, :] * (tm_c - st.t_mass_now[None, :])
            term_cv = np.where(
                st.q_load[None, :] > 50.0,
                ret_w[None, :] * c_th_c[z_ahu][None, :] * q_stored,
                np.where(
                    st.q_load[None, :] < -50.0,
                    -ret_w[None, :] * c_th_h[z_ahu][None, :] * q_stored,
                    0.0,
                ),
            )
            roll_loss += term_cv @ zone_mask_T
            total_loss_ck += np.where(l3_ahu_active[None, :], roll_loss, 0.0)

        if self.enable_admm_mpc and occ_w_fut > 0.0:
            if not (self.enable_l2_eod_coast and hours_left <= 0.50):
                term_m = (
                    lambda_m[None, :] * (tm - st.t_mass_now[None, :])
                ) @ zone_mask_T
                total_loss_ck += term_m

        total_loss_ck = np.where(invalid, 1e30, total_loss_ck)
        total_loss_ck[0, :] -= 1e-8
        best_c = np.argmin(total_loss_ck, axis=0)
        k_arange = np.arange(K, dtype=np.intp)

        # L2 Clean EoD Coast-Down: compare ONLY c=0 (ALL-OFF) vs best_c[k] in last 25m
        if (
            self.enable_l2_eod_coast
            and is_active_occ
            and 0.0 < hours_left <= 0.42
            and np.any(best_c != 0)
        ):
            n_left = max(1, min(5, int(round(hours_left * 12.0))))
            if n_left > 1:
                best_zv = best_c[z_ahu]
                v_ar = np.arange(V, dtype=np.intp)
                ta_p = np.stack([ta[0], ta[best_zv, v_ar]], axis=0)
                tm_p = np.stack([tm[0], tm[best_zv, v_ar]], axis=0)
                inv_dp = 1.0 / np.maximum(dk + ua, 1e-6)
                reg_pair = np.zeros((2, K), dtype=np.float64)
                max_oob_off = np.zeros(K, dtype=np.float64)
                use_g = bool(st.use_graph_multistep)
                for _h in range(1, n_left):
                    grad_w = (
                        ((ta_p @ st.w_wall_norm.T) - ta_p) * st.g_wall_eff[None, :]
                        if use_g
                        else 0.0
                    )
                    ta_p = (
                        ak[None, :] * ta_p
                        + gm[None, :] * tm_p
                        + (ua * t_out + q_int_cur)[None, :]
                        + grad_w
                    ) * inv_dp[None, :]
                    tm_p = (1.0 - beta) * tm_p + beta * ta_p
                    dev_p = np.maximum(
                        0.0, np.maximum(zlo_b - ta_p, ta_p - zhi_b)
                    )
                    reg_pair += (0.6 / V) * (self._regret_vec(dev_p) @ zone_mask_T)
                    np.maximum.at(max_oob_off, z_ahu, dev_p[0])
                off_better = (
                    (best_c != 0)
                    & (max_oob_off <= 0.80)
                    & (
                        (total_loss_ck[0] + reg_pair[0])
                        < (total_loss_ck[best_c, k_arange] + reg_pair[1])
                    )
                )
                best_c = np.where(off_better, 0, best_c)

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

    def select_action(self, s_obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute exact discrete and continuous control action for current step.

        Args:
            s_obs: Raw observation vector matching `observation_field_names`.

        Returns:
            Dictionary containing `continuous_action` (`float32`) and
            `discrete_action` (`int32`) arrays within action bounds.
        """
        if not self._any_v3_lever_enabled():
            return super().select_action(s_obs)

        s_obs = self.p.sanitize_obs(s_obs)
        cont_hour, dow, cm_now, _cm_soon, raw_num_occ = self.p.decode_time(s_obs)
        st = self.observer.update(s_obs, cont_hour, dow, cm_now, raw_num_occ)
        assert isinstance(st, ObserverStateV3)

        c_lo, c_hi = self.p.comfort_temp_window
        e_lo, e_hi = self.p.eco_temp_window
        _ = e_lo
        zlo_c, zhi_c = self._read_zone_bands(s_obs, c_lo, c_hi)

        t_out = float(st.t_out)
        ms = float(self.p.morning_start_hour)
        es = float(self.p.evening_start_hour)
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))

        if self.enable_l5_safe_holiday:
            if dow != self._l5_dow:
                self._l5_dow = dow
                self._l5_cold_day = False
            if t_out < self.l5_cold_latch_k:
                self._l5_cold_day = True
            cold = self._l5_cold_day
            s1 = st.stage1_holiday and (not cold)
            s2 = st.is_holiday_full and ((not cold) or self.l5_cold_stage2_only)
            full_shutoff = cm_now and (
                st.all_departed_full
                or (s2 and (not cold) and t_out >= self.l5_polar_standby_k)
            )
            warm_standby = (
                cm_now
                and (not full_shutoff)
                and (s1 or s2 or st.all_departed)
            )
            active_occupied = cm_now and (not full_shutoff) and (not warm_standby)
        elif self.enable_full_unocc_shutoff:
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

        if self.enable_l1_pontryagin_wake:
            fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt = (
                self._compute_pontryagin_wakeup_k(
                    st=st,
                    cm_now=cm_now,
                    cont_hour=cont_hour,
                    dow=dow,
                    h_to=h_to,
                    zlo_c=zlo_c,
                    zhi_c=zhi_c,
                )
            )
        else:
            fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt = (
                self._compute_cold_guard_and_wakeup(
                    st=st,
                    cm_now=cm_now,
                    cont_hour=cont_hour,
                    dow=dow,
                    zlo_c=zlo_c,
                    zhi_c=zhi_c,
                )
            )

        is_precond_k = (not cm_now) & (t_req_k > 0.01) & (h_to <= t_req_k)
        if self.enable_l5_safe_holiday:
            freeze_guard_k = (
                ((not cm_now) | full_shutoff | warm_standby)
                & (~is_precond_k)
                & fg_active_k
            )
        else:
            freeze_guard_k = (not cm_now) & (~is_precond_k) & fg_active_k
        any_unocc_active = bool(np.any(is_precond_k | freeze_guard_k))

        t_hw_min = float(self.p.water_temp_range.min_native)
        t_hw_max = float(self.p.water_temp_range.max_native)
        dp_min = float(self.p.water_dp_range.min_native)
        dp_max = float(self.p.water_dp_range.max_native)

        upcoming_precharge = (
            (not cm_now) and (t_precharge_h > 0.01) and (h_to <= t_precharge_h)
        )
        idle_t_hw = float(
            np.clip(
                t_pre_tgt
                if upcoming_precharge
                else (310.0 if self.enable_kkt_hws else t_hw_min),
                t_hw_min,
                t_hw_max,
            )
        )

        continuous = np.zeros(self.p.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.p.n_discrete, dtype=np.int32)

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
                    continuous[ahu.act_pressure_idx] = np.float32(
                        ahu.pressure_range.min_norm
                    )
                if ahu.act_recirc_idx is not None:
                    continuous[ahu.act_recirc_idx] = np.float32(
                        ahu.recirc_range.max_norm
                    )
            if self._act_dmp_idx.size > 0:
                continuous[self._act_dmp_idx] = np.float32(self.p.damper_range.min_norm)
            if self._act_rht_idx.size > 0:
                continuous[self._act_rht_idx] = np.float32(self.p.reheat_range.min_norm)
            if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
                discrete[self.p.water_discrete_idx] = 0
            if self.p.water_temp_idx is not None:
                continuous[self.p.water_temp_idx] = np.float32(
                    self.p.water_temp_range.to_normalized(idle_t_hw)
                )
            if self.p.water_pressure_idx is not None:
                continuous[self.p.water_pressure_idx] = np.float32(
                    self.p.water_dp_range.min_norm
                )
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

        if self.enable_l2_eod_coast and active_occupied:
            hours_left_m = max(0.0, es - cont_hour)
            if hours_left_m <= self.eod_coast_horizon_h:
                taper_occ = float(
                    np.clip(
                        (hours_left_m - 0.15)
                        / max(0.1, self.eod_coast_horizon_h - 0.15),
                        0.0,
                        1.0,
                    )
                )
            else:
                taper_occ = 1.0
        else:
            taper_occ = (
                float(np.clip((es - cont_hour) / 0.5, 0.0, 1.0))
                if active_occupied
                else 1.0
            )

        if self.enable_adaptive_margin and self.n_zones > 0:
            margin_v = (
                np.clip(
                    self.k_sigma_margin * st.sigma_innov, self.margin_floor_k, 0.22
                )
                * taper_occ
            )
        else:
            margin_v = np.full(
                self.n_zones, self.margin_floor_k * taper_occ, dtype=np.float64
            )

        end_taper = 0.0
        hours_left = max(0.0, es - cont_hour) if active_occupied else 99.0
        if active_occupied:
            occ_w_now: float | np.ndarray = 1.0
            occ_w_fut = 1.0 if hours_left >= 2.0 * STEP_HOURS else 0.0
            end_taper = float(np.clip((hours_left - 0.5) / 1.5, 0.0, 1.0))
            zlo_now = zlo_c.copy()
            zhi_now = zhi_c.copy()
            if self.pre_cool_bias_k > 0.0 and cont_hour < 12.0 and t_out > 298.15:
                zhi_now = np.maximum(zlo_now + 1.0, zhi_now - self.pre_cool_bias_k)
        elif warm_standby:
            sb_pad = 1.8 if self.enable_l5_safe_holiday else 2.0
            occ_w_now = 0.25 if self.enable_l5_safe_holiday else 0.30
            occ_w_fut = 0.0
            zlo_now = np.full(self.n_zones, c_lo - sb_pad, dtype=np.float64)
            zhi_now = np.full(self.n_zones, c_hi + sb_pad, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)
        else:
            occ_w_fut = 0.0
            K = self.n_ahus
            occ_w_k = np.zeros(K, dtype=np.float64)
            zlo_now = np.full(self.n_zones, 200.0, dtype=np.float64)
            zhi_now = np.full(self.n_zones, 350.0, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)

            lock_h = self.precond_arrival_lock_h
            if self.cold_lock_t_out_k > 0.0 and t_out < self.cold_lock_t_out_k:
                lock_h = max(lock_h, 0.25)
            h_to_eff = max(0.0, h_to - lock_h)
            span_k = np.maximum(t_req_k - lock_h, 0.10)
            ramp_lin_k = 1.0 - np.clip(h_to_eff / span_k, 0.0, 1.0)

            for k in range(K):
                z_idx = self._ahu_zone_idx[k]
                if z_idx.size == 0:
                    continue
                if is_precond_k[k]:
                    if self.enable_l1_pontryagin_wake:
                        zlo_now[z_idx] = zlo_c[z_idx]
                        zhi_now[z_idx] = zhi_c[z_idx]
                        occ_w_k[k] = 1.0
                        margin_v[z_idx] = 0.06
                    else:
                        cap_lim = float(
                            np.clip((float(t_req_k[k]) - 2.0) / 3.0, 0.0, 1.0)
                        )
                        exp_k = (
                            self.precond_convex_exp * (1.0 - cap_lim)
                            + 1.15 * cap_lim
                        )
                        slack_k = (
                            self.precond_init_slack * (1.0 - cap_lim) + 0.55 * cap_lim
                        )
                        rk = float(ramp_lin_k[k]) ** max(1.0, exp_k)
                        max_cd_k = float(
                            np.max(np.maximum(0.0, zlo_c[z_idx] - st.t_air_now[z_idx]))
                        )
                        max_hd_k = float(
                            np.max(np.maximum(0.0, st.t_air_now[z_idx] - zhi_c[z_idx]))
                        )
                        zlo_now[z_idx] = zlo_c[z_idx] - (1.0 - rk) * max(
                            0.8, slack_k * max_cd_k
                        )
                        zhi_now[z_idx] = zhi_c[z_idx] + (1.0 - rk) * max(
                            0.8, slack_k * max_hd_k
                        )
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

        refresh_n = 4 if self.enable_l4_outlier_p_and_admm else self.admm_refresh_steps
        if self.enable_admm_mpc and active_occupied and self.n_zones > 0:
            if (
                self._last_admm_step < 0
                or (st.step - self._last_admm_step) >= refresh_n
            ):
                if self.enable_l4_outlier_p_and_admm:
                    shift_0, lam_m = self._compute_admm_schedule_v3(
                        st=st,
                        cont_hour=cont_hour,
                        dow=dow,
                        zlo_c=zlo_c,
                        zhi_c=zhi_c,
                    )
                else:
                    shift_0, lam_m = self._solve_12block_admm(
                        st=st,
                        cont_hour=cont_hour,
                        dow=dow,
                        zlo_c=zlo_c,
                        zhi_c=zhi_c,
                    )
                self._last_admm_step = st.step
                self._last_admm_shift = shift_0
                self._last_admm_lambda_m = lam_m
            admm_shift = self._last_admm_shift
            lambda_m = self._last_admm_lambda_m
        else:
            admm_shift = np.zeros(self.n_zones, dtype=np.float64)
            lambda_m = np.zeros(self.n_zones, dtype=np.float64)

        margin_hi = margin_v
        if active_occupied and self.margin_floor_cool_k >= 0.0 and self.n_zones > 0:
            if self.enable_adaptive_margin:
                base_hi = np.clip(
                    self.k_sigma_margin * st.sigma_innov,
                    self.margin_floor_cool_k,
                    0.22,
                )
            else:
                base_hi = np.full(
                    self.n_zones, self.margin_floor_cool_k, dtype=np.float64
                )
            margin_hi = base_hi * taper_occ

        zlo_t = np.minimum(zhi_now - 0.4, zlo_now + margin_v)
        zhi_t = np.maximum(zlo_t + 0.4, zhi_now - margin_hi)
        if (
            active_occupied
            and self.enable_admm_mpc
            and not (self.enable_l2_eod_coast and hours_left <= 0.75)
        ):
            if self.enable_l4_outlier_p_and_admm:
                delta_hi = np.where(
                    admm_shift >= 0.0, 0.15 * admm_shift, 0.35 * admm_shift
                )
                zhi_t = np.clip(
                    zhi_t + delta_hi,
                    zlo_t + 0.35,
                    np.maximum(zlo_t + 0.35, zhi_now - 0.04),
                )
                zlo_t = np.clip(
                    zlo_t, np.minimum(zhi_t - 0.35, zlo_now + 0.04), zhi_t - 0.35
                )
            else:
                zhi_t = np.maximum(
                    zlo_t + 0.35, zhi_t + np.minimum(0.0, 0.35 * admm_shift)
                )

        lam_e_raw, lam_g_raw = exact_combined_marginal_weights(
            cont_hour, dow, self.n_ahus, is_holiday=st.is_holiday
        )
        if self.enable_l2_eod_coast and active_occupied and hours_left <= 0.75:
            w_ramp = float(np.clip((0.75 - hours_left) / 0.75, 0.0, 1.0))
            eff_e_scale = self.elec_weight_scale + w_ramp * max(
                0.0, 1.00 - self.elec_weight_scale
            )
            eff_g_scale = self.gas_weight_scale + w_ramp * max(
                0.0, 1.00 - self.gas_weight_scale
            )
        elif self.eod_exact_weights and active_occupied and cont_hour >= es - 0.40:
            eod_alpha = float(np.clip((cont_hour - (es - 0.40)) / 0.40, 0.0, 1.0))
            eff_e_scale = self.elec_weight_scale + eod_alpha * max(
                0.0, 0.96 - self.elec_weight_scale
            )
            eff_g_scale = self.gas_weight_scale + eod_alpha * max(
                0.0, 0.96 - self.gas_weight_scale
            )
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
            lam_rht = lam_g
            lam_rht_rec = lam_g_rec

        d_total = st.alpha + st.g_mass
        q_heat_need = d_total * np.maximum(0.0, zlo_t - st.t_free_next)
        q_heat_plan_base = q_heat_need
        t_hw_eff = (
            float(t_hw_max)
            if st.is_ashp
            else float(np.clip(max(st.t_hw_obs, 312.0), 310.0, t_hw_max))
        )

        if self.n_zones == 0 or float(np.max(q_heat_need)) <= 10.0:
            hws_on_pre = 0
            dp_pre = 0.0
        else:
            cold_vent_heat = np.where(
                (t_out < 288.15) & (zlo_t > st.t_free_next - 1.5),
                0.10
                * AIR_RHO_CP
                * st.q_max
                * math.sqrt(0.10)
                * np.maximum(0.0, c_lo - (0.7 * c_lo + 0.3 * t_out)),
                0.0,
            )
            q_heat_plan = q_heat_plan_base + cold_vent_heat
            hws_on_pre = 1
            peak_q = float(np.max(q_heat_plan))
            cw_req = (1.35 * peak_q + 2000.0) / max(12.0, t_hw_eff - 290.0)
            dp_pre = float(
                np.clip(
                    (cw_req / (WATER_RHO_CP * VAV_REHEAT_KV_SI)) ** 2,
                    max(1.5, dp_min),
                    min(20.0, dp_max),
                )
            )

        (
            ahu_on_arr,
            sat_cmd_arr,
            p_cmd_arr,
            rec_cmd_arr,
            t_sa_est_arr,
            damper_all,
            reheat_all,
            q_rht_all,
        ) = self._evaluate_all_ahus_v3(
            st=st,
            zlo=zlo_now,
            zhi=zhi_now,
            zlo_t=zlo_t,
            zhi_t=zhi_t,
            c_lo=c_lo,
            occ_w_now=occ_w_now,
            occ_w_fut=occ_w_fut,
            end_taper=end_taper,
            hours_left=hours_left,
            ms=ms,
            cont_hour=cont_hour,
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
                dp_cmd = float(
                    np.clip(max(dp_kkt, dp_floor_exact), max(dp_min, 1.0), dp_max)
                )
                if dp_pre > 1e-6 and dp_cmd != dp_pre:
                    scale_r = math.sqrt(dp_pre / max(dp_cmd, 1e-6))
                    reheat_all = np.where(
                        active_rht, np.clip(reheat_all * scale_r, 0.0, 1.0), 0.0
                    )
                if (not st.is_ashp) and t_out < 263.15:
                    t_hw_cmd = max(t_hw_cmd, 336.0)

                if self.enable_boiler_drain and (not st.is_ashp):
                    max_h_def = (
                        float(np.max(np.maximum(0.0, zlo_now - st.t_air_now)))
                        if self.n_zones > 0
                        else 0.0
                    )
                    drain_win_h = self.boiler_drain_hours
                    in_late_drain = active_occupied and (hours_left <= drain_win_h)
                    if in_late_drain:
                        cw_drain = (
                            WATER_RHO_CP
                            * VAV_REHEAT_KV_SI
                            * math.sqrt(max(1.0, 0.60 * dp_max))
                        )
                        t_sa_z_cur = t_sa_est_arr[self._z_ahu_idx]
                        t_hw_need_z = np.where(
                            active_rht,
                            t_sa_z_cur + q_rht_all / max(cw_drain, 1e-6),
                            t_hw_min,
                        )
                        base_fl = 324.0 if t_out < 268.15 else 318.0
                        drain_floor = max(base_fl, float(np.max(t_hw_need_z)) + 6.0)
                        def_lim = 0.50
                        if st.t_hw_obs > drain_floor and max_h_def < def_lim:
                            t_hw_cmd = float(np.clip(t_hw_min, t_hw_min, t_hw_max))
                    elif st.t_hw_obs > t_hw_cmd + 3.5 and max_h_def < 0.25:
                        t_hw_cmd = float(np.clip(t_hw_min, t_hw_min, t_hw_max))
            else:
                t_hw_cmd, dp_cmd = t_hw_eff, dp_pre
        else:
            hws_on = 0
            dp_cmd = dp_min
            t_hw_cmd = idle_t_hw

        for k, ahu in enumerate(self.p.ahus):
            discrete[ahu.act_discrete_idx] = int(ahu_on_arr[k])
            continuous[ahu.act_temp_idx] = np.float32(
                ahu.sat_range.to_normalized(float(sat_cmd_arr[k]))
            )
            if ahu.act_pressure_idx is not None:
                continuous[ahu.act_pressure_idx] = np.float32(
                    ahu.pressure_range.to_normalized(float(p_cmd_arr[k]))
                )
            if ahu.act_recirc_idx is not None:
                continuous[ahu.act_recirc_idx] = np.float32(
                    ahu.recirc_range.to_normalized(float(rec_cmd_arr[k]))
                )

        if self._act_dmp_idx.size > 0:
            dr = self.p.damper_range
            d_span = max(dr.max_native - dr.min_native, 1e-9)
            d_norm = ((damper_all[self._act_dmp_pos] - dr.min_native) / d_span) * (
                dr.max_norm - dr.min_norm
            ) + dr.min_norm
            continuous[self._act_dmp_idx] = np.clip(
                d_norm, dr.min_norm, dr.max_norm
            ).astype(np.float32)
        if self._act_rht_idx.size > 0:
            rr = self.p.reheat_range
            r_span = max(rr.max_native - rr.min_native, 1e-9)
            r_norm = ((reheat_all[self._act_rht_pos] - rr.min_native) / r_span) * (
                rr.max_norm - rr.min_norm
            ) + rr.min_norm
            continuous[self._act_rht_idx] = np.clip(
                r_norm, rr.min_norm, rr.max_norm
            ).astype(np.float32)

        if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
            discrete[self.p.water_discrete_idx] = hws_on
        if self.p.water_temp_idx is not None:
            continuous[self.p.water_temp_idx] = np.float32(
                self.p.water_temp_range.to_normalized(t_hw_cmd)
            )
        if self.p.water_pressure_idx is not None:
            continuous[self.p.water_pressure_idx] = np.float32(
                self.p.water_dp_range.to_normalized(dp_cmd)
            )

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
