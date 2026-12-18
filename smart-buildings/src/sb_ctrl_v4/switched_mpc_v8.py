"""Version 4 (`v8`) Clean Physics-Exact Switched MPC Policy (`SwitchedMPCV8Policy`).

Thin, V3-shielded pure-NumPy overlay over frozen `SwitchedMPCV7Policy` (`sb_ctrl_v3/`)
incorporating strictly the levers that passed Stage 4A Wave 1b/1c pre-registered gates:
  1. `fix_tsa_echo` (`W1b_R1`): Exact cooling-coil-only `T_sa = min(T_mix_flow, SAT)`
     fixing `observer_v2.py:265` heating sensor echo.
  2. `enable_flow_tret` (`W1c_R2a`): Exact PR #3 airflow-weighted return temperature
     `T_ret` per AHU and per candidate `(C, K)` with consistent reheat solve.
  3. `enable_edge_hygiene` (`W1c_R4`): Day-0 `06:00` zero-occupancy calibration,
     `N_max`-scaled Bayesian holiday posterior, exact `18:55` zero-comfort shutoff,
     clean 25-min EoD coast-down, `310 K` idle boiler setpoint, and tight `2.0 h`
     afternoon boiler tank drain.
  4. `enable_precond_arrival_hold`: Eliminates V2/V3's `05:55` pre-conditioning handoff
     shutoff cliff (`def_air > 0.05` snapping `is_precond_k -> False` right before
     `06:00` while free-float would plunge below comfort).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sb_ctrl.observer import (
    AIR_RHO_CP,
    DESIGN_STATIC_PRESSURE_PA,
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
from sb_ctrl.policies.switched_mpc import STEP_HOURS
from sb_ctrl_v3.observer_v3 import ObserverStateV3
from sb_ctrl_v3.switched_mpc_v7 import SwitchedMPCV7Policy
from sb_ctrl_v4.observer_v4 import ObserverV4

V4_DEFAULT_KWARGS: dict[str, Any] = {
    # Frozen V3 Slot A anchor parameters (`d08_g100_L5s2_253`, LB 0.01000).
    "enable_l1_qcm_ff": True,
    "precond_arrival_lock_h": 0.085,
    "cold_lock_t_out_k": 273.15,
    "qcm_ff_warm_gain": 1.0,
    "enable_l5_safe_holiday": True,
    "l5_cold_latch_k": 253.15,
    "l5_cold_stage2_only": True,
    # Verified Stage 4A Wave 1b/1c V4 winners.
    "enable_l2_eod_coast": True,
    "enable_boiler_drain": True,
    "boiler_drain_hours": 2.0,
    "fix_tsa_echo": True,
    "enable_flow_tret": True,
    "enable_edge_hygiene": True,
    "enable_precond_arrival_hold": True,
}


class SwitchedMPCV8Policy(SwitchedMPCV7Policy):
    """Version 4 (`v8`) clean physics-exact switched MPC controller.

    All four V4 flags default to `True` alongside the locked V3 anchor parameters.
    Setting all four V4 flags to `False` (plus `enable_l2_eod_coast=False` and
    `enable_boiler_drain=False`) recovers bit-for-bit frozen V3 behavior.

    Attributes:
        fix_tsa_echo: Correct `supply_air_temperature` heating echo in observer.
        enable_flow_tret: Use exact PR #3 airflow-weighted `T_ret` in candidate eval.
        enable_edge_hygiene: Enable Day-0 occ zero, `N_max` holiday, `18:55` shutoff,
            `310 K` idle boiler setpoint, and tight `2.0 h` tank drain.
        enable_precond_arrival_hold: Hold pre-conditioning in the final 20 min before
            comfort start whenever `t_free_next` would breach the comfort band.
    """

    def __init__(
        self,
        meta: dict[str, Any],
        spec: dict[str, Any],
        *,
        fix_tsa_echo: bool = True,
        enable_flow_tret: bool = True,
        enable_edge_hygiene: bool = True,
        enable_precond_arrival_hold: bool = True,
        **v3_kwargs: Any,
    ) -> None:
        """Initialize `SwitchedMPCV8Policy` for an arbitrary unseen building.

        Args:
            meta: Building metadata dictionary (works when `floor_plan` is None).
            spec: Observation/action tensor specification dictionary.
            fix_tsa_echo: Fix `305 K` `supply_air_temperature` heating echo.
            enable_flow_tret: Enable exact PR #3 airflow-weighted `T_ret`.
            enable_edge_hygiene: Enable Day-0 occ, `N_max` holiday, `18:55` shutoff,
                and tight `310 K` tank drain.
            enable_precond_arrival_hold: Prevent `05:40-05:55` precond shutoff cliff.
            **v3_kwargs: Optional overrides for `SwitchedMPCV7Policy` parameters.
                Unspecified V3 anchor parameters inherit from `V4_DEFAULT_KWARGS`.
        """
        merged: dict[str, Any] = {
            k: v
            for k, v in V4_DEFAULT_KWARGS.items()
            if k
            not in (
                "fix_tsa_echo",
                "enable_flow_tret",
                "enable_edge_hygiene",
                "enable_precond_arrival_hold",
            )
        }
        if not enable_edge_hygiene:
            merged["enable_l2_eod_coast"] = False
            merged["enable_boiler_drain"] = False
        merged.update(v3_kwargs)
        super().__init__(meta, spec, **merged)

        self.fix_tsa_echo: bool = bool(fix_tsa_echo)
        self.enable_flow_tret: bool = bool(enable_flow_tret)
        self.enable_edge_hygiene: bool = bool(enable_edge_hygiene)
        self.enable_precond_arrival_hold: bool = bool(enable_precond_arrival_hold)

        self._use_v4_path: bool = (
            self.fix_tsa_echo
            or self.enable_flow_tret
            or self.enable_edge_hygiene
            or self.enable_precond_arrival_hold
        )

        # Swap in ObserverV4 without mutating frozen V3 classes.
        self.observer: ObserverV4 = ObserverV4(
            self.p,
            fix_tsa_echo=self.fix_tsa_echo,
            enable_edge_hygiene=self.enable_edge_hygiene,
            building_meta_data=meta,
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

    def _compute_cold_guard_and_wakeup(
        self,
        *,
        st: ObserverStateV3,
        cm_now: bool,
        cont_hour: float,
        dow: int,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Compute per-AHU freeze-guard & wake lead time with arrival-handoff hold.

        Fixes the V2/V3 `05:55` pre-conditioning handoff cliff where `t_air_now`
        barely crossing `zlo_c + 0.05` snapped `t_req_k -> 0` and shut off an AHU
        for one step while free-float temperature `t_free_next` plunged below comfort.

        Args:
            st: Current `ObserverStateV3` snapshot.
            cm_now: Whether comfort mode is currently active.
            cont_hour: Continuous local hour in `[0, 24)`.
            dow: Day of week (`0 = Mon .. 6 = Sun`).
            zlo_c: Per-zone comfort lower temperature bounds (K).
            zhi_c: Per-zone comfort upper temperature bounds (K).

        Returns:
            Tuple `(fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt)`.
        """
        fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt = (
            super()._compute_cold_guard_and_wakeup(
                st=st,
                cm_now=cm_now,
                cont_hour=cont_hour,
                dow=dow,
                zlo_c=zlo_c,
                zhi_c=zhi_c,
            )
        )
        if (
            self.enable_precond_arrival_hold
            and (not cm_now)
            and self.n_ahus > 0
            and self.n_zones > 0
        ):
            h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))
            if 0.0 < h_to <= 0.35:
                t_free = np.where(
                    np.isfinite(st.t_free_next), st.t_free_next, st.t_air_now
                )
                need_hold_z = (t_free < (zlo_c + 0.05)) | (t_free > (zhi_c - 0.05))
                if np.any(need_hold_z):
                    hold_k = np.zeros(self.n_ahus, dtype=bool)
                    np.logical_or.at(hold_k, self._z_ahu_idx, need_hold_z)
                    t_req_k = np.where(
                        hold_k, np.maximum(t_req_k, h_to + 0.05), t_req_k
                    )
        return fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt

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
        """Vectorized `(C, K, V)` AHU candidate evaluator with PR #3 flow-`T_ret`.

        Delegates directly to frozen `SwitchedMPCV7Policy._evaluate_all_ahus_v3` when
        `enable_flow_tret` is False.

        Args:
            st: Current observer state snapshot.
            zlo: Effective comfort lower band per zone (K).
            zhi: Effective comfort upper band per zone (K).
            zlo_t: Margin-adjusted heating target per zone (K).
            zhi_t: Margin-adjusted cooling target per zone (K).
            c_lo: Nominal building lower comfort bound (K).
            occ_w_now: Current step occupancy weight scalar or per-AHU vector.
            occ_w_fut: Future horizon occupancy weight scalar.
            end_taper: End-of-day tapering factor in `[0, 1]`.
            hours_left: Hours remaining until scheduled comfort end.
            ms: Morning comfort start hour.
            cont_hour: Continuous local hour in `[0, 24)`.
            hws_on: Planned hot-water plant binary run state `{0, 1}`.
            t_hw_eff: Effective hot-water supply temperature (K).
            dp_bar: Planned hot-water differential pressure (bar).
            lam_e: Marginal electricity cost weight (`W^-1`).
            lam_rht: Marginal reheat thermal cost weight (`W^-1`).
            lam_e_rec: Recovery-mode electricity cost weight (`W^-1`).
            lam_rht_rec: Recovery-mode reheat cost weight (`W^-1`).
            is_active_occ: Whether building is in active occupied mode.
            lambda_m: Per-zone ADMM slab shadow prices.

        Returns:
            Tuple `(ahu_on, sat_cmd, p_cmd, rec_cmd, t_sa_est, damper, reheat, q_rht)`.
        """
        if not self.enable_flow_tret:
            return super()._evaluate_all_ahus_v3(
                st=st,
                zlo=zlo,
                zhi=zhi,
                zlo_t=zlo_t,
                zhi_t=zhi_t,
                c_lo=c_lo,
                occ_w_now=occ_w_now,
                occ_w_fut=occ_w_fut,
                end_taper=end_taper,
                hours_left=hours_left,
                ms=ms,
                cont_hour=cont_hour,
                hws_on=hws_on,
                t_hw_eff=t_hw_eff,
                dp_bar=dp_bar,
                lam_e=lam_e,
                lam_rht=lam_rht,
                lam_e_rec=lam_e_rec,
                lam_rht_rec=lam_rht_rec,
                is_active_occ=is_active_occ,
                lambda_m=lambda_m,
            )

        k_n = self.n_ahus
        v_n = self.n_zones
        z_zero = np.zeros(v_n, dtype=np.float64)
        z_min_d = np.full(v_n, MIN_DAMPER, dtype=np.float64)
        k_zero_i = np.zeros(k_n, dtype=np.int32)
        k_zero_f = np.zeros(k_n, dtype=np.float64)
        k_one_f = np.ones(k_n, dtype=np.float64)
        occ_w_k = np.broadcast_to(np.asarray(occ_w_now, dtype=np.float64), (k_n,))
        t_ret_init = (
            self.observer.last_t_ret_flow.copy()
            if (k_n > 0 and v_n > 0)
            else np.full(k_n, 294.0, dtype=np.float64)
        )
        if k_n == 0 or v_n == 0 or not np.any(occ_w_k > 0.0):
            return (
                k_zero_i,
                self._ahu_sat_mins.copy(),
                k_zero_f,
                k_one_f,
                t_ret_init,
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
            return (
                k_zero_i,
                self._ahu_sat_mins.copy(),
                k_zero_f,
                k_one_f,
                t_ret_init,
                z_min_d,
                z_zero,
                z_zero,
            )

        eff_c = np.zeros(k_n, dtype=np.float64)
        eff_h = np.zeros(k_n, dtype=np.float64)
        np.maximum.at(eff_c, self._z_ahu_idx, np.maximum(c_err0, c_err_in))
        np.maximum.at(eff_h, self._z_ahu_idx, np.maximum(h_err0, h_err_in))
        need_cool = (eff_c > 0.0) & (occ_w_k > 0.0)
        need_heat = (eff_h > 0.0) & (hws_on != 0) & (occ_w_k > 0.0)

        t_ret = t_ret_init
        t_out = float(st.t_out)
        sat_min = self._ahu_sat_mins
        sat_max = self._ahu_sat_maxs
        p_max = self._ahu_p_maxs
        z_ahu = self._z_ahu_idx
        dk_z = st.alpha + st.g_mass
        q_max_safe = np.maximum(st.q_max, 1e-4)

        sat_levels = np.vstack(
            [
                sat_min,
                np.full(k_n, 288.0, dtype=np.float64),
                np.full(k_n, 291.0, dtype=np.float64),
                np.full(k_n, 294.0, dtype=np.float64),
                np.full(k_n, 296.5, dtype=np.float64),
            ]
        )
        sat_levels = np.minimum(
            sat_max[None, :], np.maximum(sat_min[None, :], sat_levels)
        )
        n_sat = int(sat_levels.shape[0])

        dt_out = t_ret - t_out
        if np.any(dt_out > 1e-3):
            econ_t = (
                sat_levels
                if self.enable_full_economizer
                else np.maximum(sat_levels, c_lo - 1.0)
            )
            econ_ok = (
                dt_out[None, :] > max(1e-3, MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
            ) & (t_ret[None, :] > econ_t)
            f_oa = np.minimum(
                1.0,
                np.maximum(
                    0.30,
                    (t_ret[None, :] - econ_t) / np.maximum(dt_out[None, :], 1e-3),
                ),
            )
            rec_s_eff = np.minimum(
                np.where(econ_ok, np.minimum(1.0, np.maximum(0.0, 1.0 - f_oa)), 1.0),
                0.70,
            )
        else:
            rec_s_eff = np.full((n_sat, k_n), 0.70, dtype=np.float64)

        tsa_s_k = np.minimum(
            rec_s_eff * t_ret[None, :] + (1.0 - rec_s_eff) * t_out, sat_levels
        )
        tsa_s_v = tsa_s_k[:, z_ahu]
        coolable_s = (tf[None, :] > zhi_t[None, :]) & (tsa_s_v < (zhi_t[None, :] - 0.1))
        q_req_cs = np.where(
            coolable_s,
            dk_z[None, :]
            * np.maximum(0.0, tf[None, :] - zhi_t[None, :])
            / np.maximum(1.0, AIR_RHO_CP * np.maximum(0.5, zhi_t[None, :] - tsa_s_v)),
            0.0,
        )
        p_req_cs_v = DESIGN_STATIC_PRESSURE_PA * ((q_req_cs / q_max_safe[None, :]) ** 2)
        p_req_cool_s = np.full((n_sat, k_n), MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        for j in range(n_sat):
            np.maximum.at(p_req_cool_s[j], z_ahu, p_req_cs_v[j])
        p_req_cool_s = np.clip(
            p_req_cool_s * 1.04, MIN_STATIC_PRESSURE_PA, p_max[None, :]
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
        p_req_heat_k = np.full(k_n, MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        np.maximum.at(p_req_heat_k, z_ahu, p_req_h_z)
        p_req_heat_k = np.clip(p_req_heat_k * 1.04, MIN_STATIC_PRESSURE_PA, p_max)

        idx_cool_p200_end = 1 + n_sat
        idx_cool_preq_end = 1 + 2 * n_sat
        idx_cool_pmax = idx_cool_preq_end
        idx_heat_start = idx_cool_pmax + 1
        n_cand = idx_heat_start + 4

        c_on = np.ones((n_cand, k_n), dtype=np.int32)
        c_on[0, :] = 0
        c_sat = np.empty((n_cand, k_n), dtype=np.float64)
        c_p = np.empty((n_cand, k_n), dtype=np.float64)
        c_rec = np.empty((n_cand, k_n), dtype=np.float64)

        c_sat[0] = sat_min
        c_p[0] = 0.0
        c_rec[0] = 1.0

        c_sat[1:idx_cool_p200_end] = sat_levels
        c_p[1:idx_cool_p200_end] = MIN_STATIC_PRESSURE_PA
        c_rec[1:idx_cool_p200_end] = np.where(rec_s_eff >= 0.70, 1.0, rec_s_eff)

        c_sat[idx_cool_p200_end:idx_cool_preq_end] = sat_levels
        c_p[idx_cool_p200_end:idx_cool_preq_end] = p_req_cool_s
        c_rec[idx_cool_p200_end:idx_cool_preq_end] = np.where(
            rec_s_eff >= 0.70, 1.0, rec_s_eff
        )

        c_sat[idx_cool_pmax] = sat_min
        c_p[idx_cool_pmax] = p_max
        c_rec[idx_cool_pmax] = np.where(rec_s_eff[0] >= 0.70, 1.0, rec_s_eff[0])

        c_sat[idx_heat_start:] = sat_max[None, :]
        c_p[idx_heat_start] = MIN_STATIC_PRESSURE_PA
        c_p[idx_heat_start + 1] = np.clip(
            0.5 * (MIN_STATIC_PRESSURE_PA + p_req_heat_k),
            MIN_STATIC_PRESSURE_PA,
            p_max,
        )
        c_p[idx_heat_start + 2] = p_req_heat_k
        c_p[idx_heat_start + 3] = p_max
        c_rec[idx_heat_start:] = 1.0

        c_rec_eff = np.minimum(c_rec, 0.70)
        c_tmix = c_rec_eff * t_ret[None, :] + (1.0 - c_rec_eff) * t_out
        c_tsa = np.where(c_on == 1, np.minimum(c_tmix, c_sat), t_out)

        zv_on = c_on[:, z_ahu]
        zv_tsa = c_tsa[:, z_ahu]
        zv_p_eff = np.maximum(c_p[:, z_ahu], MIN_STATIC_PRESSURE_PA)

        ak = st.alpha
        gm = st.g_mass
        dk = dk_z
        qm = st.q_max
        ua = st.ua_est
        beta = float(st.beta_eff)
        q_int_cur = st.q_int_est

        g_full = AIR_RHO_CP * qm[None, :] * np.sqrt(
            zv_p_eff / DESIGN_STATIC_PRESSURE_PA
        )
        g_min = MIN_DAMPER * g_full
        t_vent = (dk[None, :] * tf[None, :] + g_min * zv_tsa) / np.maximum(
            dk[None, :] + g_min, 1e-6
        )

        zhi_t0 = zhi_t[None, :]
        zlo_t0 = zlo_t[None, :]
        zhi_b = zhi[None, :]
        zlo_b = zlo[None, :]

        cool_m = (zv_on == 1) & (t_vent > zhi_t0) & (zv_tsa < zhi_t0 - 0.1)
        g_req_c = (
            dk[None, :]
            * np.maximum(0.0, tf[None, :] - zhi_t0)
            / np.maximum(0.5, zhi_t0 - zv_tsa)
        )
        d_cool = np.minimum(
            1.0, np.maximum(MIN_DAMPER, g_req_c / np.maximum(g_full, 1e-6))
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

        damper_0 = np.where(
            zv_on == 1,
            np.where(cool_m, d_cool, np.where(heat_m, d_heat, MIN_DAMPER)),
            MIN_DAMPER,
        )

        zone_mask_t = self._ahu_zone_mask.T
        q_unrest = damper_0 * qm[None, :] * np.sqrt(
            zv_p_eff / DESIGN_STATIC_PRESSURE_PA
        )
        q_sum_ck = q_unrest @ zone_mask_t
        caps = np.maximum(st.ahu_max_flow, 1e-3)[None, :]
        flow_ratio_ck = np.minimum(1.0, caps / np.maximum(q_sum_ck, 1e-9))
        q_actual = np.where(zv_on == 1, q_unrest * flow_ratio_ck[:, z_ahu], 0.0)
        q_tot_ck = np.where(c_on == 1, np.minimum(caps, q_sum_ck), 0.0)
        g_air_0 = AIR_RHO_CP * q_actual

        # Exact PR #3 per-candidate airflow-weighted return air temperature & reheat.
        q_t_ck = (q_actual * st.t_air_now[None, :]) @ zone_mask_t
        t_ret_ck = np.where(
            q_tot_ck > 1e-6, q_t_ck / np.maximum(q_tot_ck, 1e-6), t_ret[None, :]
        )
        c_tmix = c_rec_eff * t_ret_ck + (1.0 - c_rec_eff) * t_out
        c_tsa = np.where(c_on == 1, np.minimum(c_tmix, c_sat), t_out)
        zv_tsa = c_tsa[:, z_ahu]
        q_rht_req_2 = np.maximum(0.0, q_net_req + g_air_0 * (zlo_t0 - zv_tsa))
        reheat_0 = np.where(
            (zv_on == 1) & heat_m,
            np.minimum(
                1.0,
                q_rht_req_2
                / np.maximum(cw_max * np.maximum(1.0, t_hw_eff - zv_tsa), 1e-6),
            ),
            0.0,
        )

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
                        cw_0 / np.maximum(g_air_0, 1e-6),
                        hr_0 / np.maximum(gap_0, 1e-6),
                    ),
                ),
                0.0,
            )
            q_rht_0 = eff_0 * g_air_0 * gap_0
            p_pump_ck = np.where(
                c_on == 1,
                ((cw_0 @ zone_mask_t) / WATER_RHO_CP) * (dp_bar * 1.0e5) / 0.98,
                0.0,
            )
        else:
            q_rht_0 = np.zeros_like(g_air_0)
            p_pump_ck = np.zeros((n_cand, k_n), dtype=np.float64)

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
        q_rht_ck = q_rht_0 @ zone_mask_t

        max_oob_k = np.zeros(k_n, dtype=np.float64)
        np.maximum.at(
            max_oob_k,
            z_ahu,
            np.maximum(np.maximum(0.0, zlo - tf), np.maximum(0.0, tf - zhi)),
        )
        in_recovery_k = (not is_active_occ) | (max_oob_k >= 0.60)
        lam_e_k = np.where(in_recovery_k, lam_e_rec, lam_e)[None, :]
        lam_rht_k = np.where(in_recovery_k, lam_rht_rec, lam_rht)[None, :]

        dev_0 = np.maximum(0.0, np.maximum(zlo_b - ta, ta - zhi_b))
        reg_ck = self._regret_vec(dev_0) @ zone_mask_t
        reg_scale_now_k = (0.6 * occ_w_k / v_n)[None, :]

        total_loss_ck = (
            reg_scale_now_k * reg_ck
            + lam_e_k * (p_fan_ck + p_ac_ck + p_pump_ck)
            + lam_rht_k * q_rht_ck
        )

        invalid = np.zeros((n_cand, k_n), dtype=bool)
        invalid[1:idx_heat_start, ~need_cool] = True
        invalid[idx_heat_start:, ~need_heat] = True

        if self.enable_admm_mpc and occ_w_fut > 0.0:
            if not (self.enable_l2_eod_coast and hours_left <= 0.50):
                term_m = (
                    lambda_m[None, :] * (tm - st.t_mass_now[None, :])
                ) @ zone_mask_t
                total_loss_ck += term_m

        total_loss_ck = np.where(invalid, 1e30, total_loss_ck)
        total_loss_ck[0, :] -= 1e-8
        best_c = np.argmin(total_loss_ck, axis=0)
        k_arange = np.arange(k_n, dtype=np.intp)

        # Clean L2 EoD Coast-Down (last 25 min before comfort end).
        if (
            self.enable_l2_eod_coast
            and is_active_occ
            and 0.0 < hours_left <= 0.42
            and np.any(best_c != 0)
        ):
            n_left = max(1, min(5, int(round(hours_left * 12.0))))
            if n_left > 1:
                best_zv = best_c[z_ahu]
                v_ar = np.arange(v_n, dtype=np.intp)
                ta_p = np.stack([ta[0], ta[best_zv, v_ar]], axis=0)
                tm_p = np.stack([tm[0], tm[best_zv, v_ar]], axis=0)
                inv_dp = 1.0 / np.maximum(dk + ua, 1e-6)
                reg_pair = np.zeros((2, k_n), dtype=np.float64)
                max_oob_off = np.zeros(k_n, dtype=np.float64)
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
                    reg_pair += (0.6 / v_n) * (
                        self._regret_vec(dev_p) @ zone_mask_t
                    )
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
        v_arange = np.arange(v_n, dtype=np.intp)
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
        """Compute clean V4 (`v8`) action dictionary for the current 5-min step.

        Args:
            s_obs: Raw normalized observation vector from environment/gateway.

        Returns:
            Action dictionary with finite `continuous_action` (`float32`) and
            `discrete_action` (`int32`) arrays.
        """
        if not self._use_v4_path:
            return super().select_action(s_obs)

        s_obs = self.p.sanitize_obs(s_obs)
        cont_hour, dow, cm_now, _cm_soon, raw_num_occ = self.p.decode_time(s_obs)
        st = self.observer.update(s_obs, cont_hour, dow, cm_now, raw_num_occ)

        c_lo, c_hi = self.p.comfort_temp_window
        e_lo, e_hi = self.p.eco_temp_window
        zlo_c, zhi_c = self._read_zone_bands(s_obs, c_lo, c_hi)

        t_out = float(st.t_out)
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))
        es = float(self.p.evening_start_hour)
        ms = float(self.p.morning_start_hour)
        hours_left = max(0.0, es - cont_hour) if cm_now else 0.0

        # L5 Safe Holiday & Departure Shutoff (matching locked V3 Slot A).
        if self.enable_l5_safe_holiday:
            s1 = st.p_holiday >= 0.90
            s2 = st.is_holiday_full
            cold_latch = (
                self.l5_cold_latch_k > 0.0 and t_out < self.l5_cold_latch_k
            )
            cold_s2_only = cold_latch and self.l5_cold_stage2_only
            full_shutoff = cm_now and (
                (s2 and (not cold_latch or cold_s2_only))
                or st.all_departed_full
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

        # R4 Edge Hygiene: exact 18:55 zero-comfort hard shutoff (sbsim t+1 shift).
        if (
            self.enable_edge_hygiene
            and cm_now
            and (es - cont_hour) <= STEP_HOURS + 1e-4
        ):
            active_occupied = False
            warm_standby = False
            full_shutoff = True

        if active_occupied:
            self._unocc_off_hours = 0.0
        else:
            self._unocc_off_hours = min(120.0, self._unocc_off_hours + STEP_HOURS)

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
        if self.enable_edge_hygiene:
            idle_t_hw = float(
                np.clip(
                    t_pre_tgt if upcoming_precharge else t_hw_min,
                    t_hw_min,
                    t_hw_max,
                )
            )
        else:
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
            rec_cmd_arr = np.ones(self.n_ahus, dtype=np.float64)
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
                continuous[self._act_dmp_idx] = np.float32(
                    self.p.damper_range.min_norm
                )
            if self._act_rht_idx.size > 0:
                continuous[self._act_rht_idx] = np.float32(
                    self.p.reheat_range.min_norm
                )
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
            self.observer.record_recirc_and_oat(rec_cmd_arr, t_out)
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

        end_taper = (
            float(np.clip((es - cont_hour) / 1.5, 0.0, 1.0)) if cm_now else 0.0
        )
        taper_occ = (
            float(np.clip(hours_left / 0.75, 0.0, 1.0))
            if (self.enable_l2_eod_coast and active_occupied)
            else 1.0
        )
        if self.enable_adaptive_margin and self.n_zones > 0:
            margin_v = (
                np.clip(
                    self.k_sigma_margin * st.sigma_innov,
                    self.margin_floor_k,
                    0.22,
                )
                * taper_occ
            )
        else:
            margin_v = np.full(
                self.n_zones, self.margin_floor_k * taper_occ, dtype=np.float64
            )

        if active_occupied:
            occ_w_now: float | np.ndarray = 1.0
            occ_w_fut = float(end_taper)
            zlo_now = zlo_c
            zhi_now = zhi_c
        elif warm_standby:
            occ_w_now = 0.25 if self.enable_l5_safe_holiday else 0.30
            occ_w_fut = 0.0
            sb_pad = 1.80 if (self.enable_l5_safe_holiday and st.is_holiday) else 1.25
            zlo_now = np.full(self.n_zones, c_lo - sb_pad, dtype=np.float64)
            zhi_now = np.full(self.n_zones, c_hi + sb_pad, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)
        else:
            occ_w_fut = 0.0
            k_n = self.n_ahus
            occ_w_k = np.zeros(k_n, dtype=np.float64)
            zlo_now = np.full(self.n_zones, 200.0, dtype=np.float64)
            zhi_now = np.full(self.n_zones, 350.0, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)

            lock_h = self.precond_arrival_lock_h
            if self.cold_lock_t_out_k > 0.0 and t_out < self.cold_lock_t_out_k:
                lock_h = max(lock_h, 0.25)
            h_to_eff = max(0.0, h_to - lock_h)
            span_k = np.maximum(t_req_k - lock_h, 0.10)
            ramp_lin_k = 1.0 - np.clip(h_to_eff / span_k, 0.0, 1.0)

            for k in range(k_n):
                z_idx = self._ahu_zone_idx[k]
                if z_idx.size == 0:
                    continue
                if is_precond_k[k]:
                    cap_lim = float(
                        np.clip((float(t_req_k[k]) - 2.0) / 3.0, 0.0, 1.0)
                    )
                    exp_k = (
                        self.precond_convex_exp * (1.0 - cap_lim) + 1.15 * cap_lim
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

        if self.enable_admm_mpc and active_occupied and self.n_zones > 0:
            if (
                self._last_admm_step < 0
                or (st.step - self._last_admm_step) >= self.admm_refresh_steps
            ):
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
            eod_alpha = float(
                np.clip((cont_hour - (es - 0.40)) / 0.40, 0.0, 1.0)
            )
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
            cop_now = float(
                np.clip(3.2 + 0.05 * ((t_out - 273.15) - 7.0), 1.0, 5.0)
            )
            lam_rht = lam_e / cop_now
            lam_rht_rec = lam_e_rec / cop_now
        else:
            lam_rht = lam_g
            lam_rht_rec = lam_g_rec

        d_total = st.alpha + st.g_mass
        q_heat_need = d_total * np.maximum(0.0, zlo_t - st.t_free_next)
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
            q_heat_plan = q_heat_need + cold_vent_heat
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
                        if self.enable_edge_hygiene:
                            drain_floor = max(
                                t_hw_min, float(np.max(t_hw_need_z)) + 2.5
                            )
                            def_lim = 0.40
                        else:
                            base_fl = 324.0 if t_out < 268.15 else 318.0
                            drain_floor = max(
                                base_fl, float(np.max(t_hw_need_z)) + 6.0
                            )
                            def_lim = 0.50
                        if st.t_hw_obs > drain_floor and max_h_def < def_lim:
                            t_hw_cmd = float(
                                np.clip(t_hw_min, t_hw_min, t_hw_max)
                            )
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

        if not np.all(np.isfinite(continuous)):
            continuous = np.nan_to_num(
                continuous, nan=0.0, posinf=1.0, neginf=-1.0
            ).astype(np.float32)

        self.observer.record_recirc_and_oat(rec_cmd_arr, t_out)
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
