"""Version 5 (`v9`) Bellman-Deferment Switched MPC Policy (`SwitchedMPCV9Policy`).

Thin, V4-shielded pure-NumPy overlay over frozen `SwitchedMPCV8Policy`
(`src/sb_ctrl_v4/`) implementing strictly the two pre-registered Stage 5A
candidates in `reports/v5_preregistration.md`:
  - `V5a_BellmanDefer`: Post-`FlowTret` stale `heat_m` consistency fix +
    symmetric cold & hot 1-step Bellman deferment switch guard (`H1'`).
  - `V5b_BellmanJensen`: `V5a_BellmanDefer` + zero-parameter Gaussian Jensen
    expectation (`H2'`) inside the Bellman guard using `st.sigma_innov`.

Setting all V5 flags to `False` (with `eod_max_oob_off_k=0.80`) delegates
directly to `SwitchedMPCV8Policy` for bit-exact V4 fallback.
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
from sb_ctrl.policies.supervisory import ECON_K_PER_PA
from sb_ctrl_v3.observer_v3 import ObserverStateV3
from sb_ctrl_v4.switched_mpc_v8 import V4_DEFAULT_KWARGS, SwitchedMPCV8Policy
from sb_ctrl_v5.bellman_guard import evaluate_bellman_deferment_guard

V5A_KWARGS: dict[str, Any] = {
    **V4_DEFAULT_KWARGS,
    "fix_stale_heat_m": True,
    "enable_bellman_defer_guard": True,
    "enable_jensen_uncertainty": False,
    "bellman_horizon_steps": 12,
    "bellman_trigger_def_k": 0.30,
    "eod_max_oob_off_k": 0.80,
}

V5B_KWARGS: dict[str, Any] = {
    **V5A_KWARGS,
    "enable_jensen_uncertainty": True,
}

V5_DEFAULT_KWARGS: dict[str, Any] = dict(V5A_KWARGS)


class SwitchedMPCV9Policy(SwitchedMPCV8Policy):
    """Version 5 (`v9`) Bellman-deferment switched MPC controller.

    Attributes:
        fix_stale_heat_m: Re-evaluate zone heating eligibility after `FlowTret`
            recomputes per-candidate `t_ret_ck` and `zv_tsa`.
        enable_bellman_defer_guard: Enable symmetric cold/hot 1-step Bellman
            deferment switch guard when `best_c == 0` under a comfort deficit.
        enable_jensen_uncertainty: Enable zero-parameter Gaussian Jensen regret
            expectation inside the Bellman guard using `st.sigma_innov`.
        bellman_horizon_steps: Maximum multi-step rollout horizon `H` (steps).
        bellman_trigger_def_k: Minimum OFF-row deficit (K) to trigger guard.
        eod_max_oob_off_k: Max allowed OFF-row deviation during EoD coast-down.
    """

    def __init__(
        self,
        meta: dict[str, Any],
        spec: dict[str, Any],
        *,
        fix_stale_heat_m: bool = True,
        enable_bellman_defer_guard: bool = True,
        enable_jensen_uncertainty: bool = False,
        bellman_horizon_steps: int = 12,
        bellman_trigger_def_k: float = 0.30,
        eod_max_oob_off_k: float = 0.80,
        t_ret_bias_k: float = 0.0,
        **v4_kwargs: Any,
    ) -> None:
        """Initialize `SwitchedMPCV9Policy` over frozen V4 (`SwitchedMPCV8Policy`).

        Args:
            meta: Building metadata dictionary.
            spec: Observation/action tensor specification dictionary.
            fix_stale_heat_m: Re-evaluate `heat_m` after `FlowTret` recompute.
            enable_bellman_defer_guard: Enable symmetric Bellman deferment guard.
            enable_jensen_uncertainty: Enable Gaussian Jensen expectation in guard.
            bellman_horizon_steps: Rollout horizon `H` in 5-min steps (default 12).
            bellman_trigger_def_k: Minimum OFF-row deficit (K) to trigger guard.
            eod_max_oob_off_k: EoD coast-down `max_oob_off` threshold (K).
            t_ret_bias_k: Optional synthetic return-air bias (K) strictly for
                Paper Experiment `E2` dose-response (`0.0` in all control runs).
            **v4_kwargs: Overrides forwarded to `SwitchedMPCV8Policy`.
        """
        super().__init__(meta, spec, **v4_kwargs)
        self.fix_stale_heat_m: bool = bool(fix_stale_heat_m)
        self.enable_bellman_defer_guard: bool = bool(enable_bellman_defer_guard)
        self.enable_jensen_uncertainty: bool = bool(enable_jensen_uncertainty)
        self.bellman_horizon_steps: int = int(bellman_horizon_steps)
        self.bellman_trigger_def_k: float = float(bellman_trigger_def_k)
        self.eod_max_oob_off_k: float = float(eod_max_oob_off_k)
        self.t_ret_bias_k: float = float(t_ret_bias_k)

        self._use_v5_path: bool = (
            self.fix_stale_heat_m
            or self.enable_bellman_defer_guard
            or abs(self.eod_max_oob_off_k - 0.80) > 1e-9
            or abs(self.t_ret_bias_k) > 1e-9
        )
        self.bellman_eval_ahu_steps: int = 0
        self.bellman_override_ahu_steps: int = 0
        self.occ_ahu_steps: int = 0

    def reset(self) -> None:
        """Reset episode observer state and V5 guard telemetry counters."""
        super().reset()
        self.bellman_eval_ahu_steps = 0
        self.bellman_override_ahu_steps = 0
        self.occ_ahu_steps = 0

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
        """Evaluate AHU candidates with V5 `heat_m` consistency & Bellman guard.

        Delegates directly to `SwitchedMPCV8Policy._evaluate_all_ahus_v3` when
        all V5 features are disabled (`self._use_v5_path` is False) or when
        `enable_flow_tret` is False.

        Returns:
            Tuple `(ahu_on, sat_cmd, p_cmd, rec_cmd, t_sa_est, damper, reheat, q_rht)`.
        """
        if (not self._use_v5_path) or (not self.enable_flow_tret):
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
        if is_active_occ:
            self.occ_ahu_steps += int(np.sum(occ_w_k > 0.0))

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

        t_ret = t_ret_init + self.t_ret_bias_k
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
            q_tot_ck > 1e-6, q_t_ck / np.maximum(q_tot_ck, 1e-6), t_ret_init[None, :]
        )
        if abs(self.t_ret_bias_k) > 1e-9:
            t_ret_ck = t_ret_ck + self.t_ret_bias_k
        c_tmix = c_rec_eff * t_ret_ck + (1.0 - c_rec_eff) * t_out
        c_tsa = np.where(c_on == 1, np.minimum(c_tmix, c_sat), t_out)
        zv_tsa = c_tsa[:, z_ahu]
        q_rht_req_2 = np.maximum(0.0, q_net_req + g_air_0 * (zlo_t0 - zv_tsa))

        if self.fix_stale_heat_m:
            # Re-evaluate heating eligibility using updated FlowTret zv_tsa.
            heat_m_eff = (
                (~cool_m)
                & (zv_on == 1)
                & (hws_on != 0)
                & (t_hw_eff > zv_tsa + 1.0)
                & (q_rht_req_2 > 0.0)
            )
        else:
            heat_m_eff = heat_m

        reheat_0 = np.where(
            (zv_on == 1) & heat_m_eff,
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

        # V5 Symmetric 1-Step Bellman Deferment Switch Guard (H1' / H2')
        if self.enable_bellman_defer_guard and np.any(best_c == 0):
            # Recover true 1.0x marginal prices cleanly from discounted weights
            if self.eod_exact_weights and is_active_occ and hours_left <= 1.25:
                eod_alpha = float(np.clip((1.25 - hours_left) / 1.25, 0.0, 1.0))
                eff_e_scale = self.elec_weight_scale + eod_alpha * max(
                    0.0, 0.96 - self.elec_weight_scale
                )
                eff_g_scale = self.gas_weight_scale + eod_alpha * max(
                    0.0, 0.96 - self.gas_weight_scale
                )
            else:
                eff_e_scale = self.elec_weight_scale
                eff_g_scale = self.gas_weight_scale
            lam_e_raw = lam_e / max(eff_e_scale, 1e-6)
            lam_rht_raw = (
                lam_rht / max(eff_e_scale, 1e-6)
                if st.is_ashp
                else lam_rht / max(eff_g_scale, 1e-6)
            )
            es = float(self.p.evening_start_hour)
            best_c, n_eval, n_over = evaluate_bellman_deferment_guard(
                best_c=best_c,
                total_loss_ck=total_loss_ck,
                invalid=invalid,
                ta_ck=ta,
                tm_ck=tm,
                c_sat=c_sat,
                c_p=c_p,
                c_rec_eff=c_rec_eff,
                p_fan_ck=p_fan_ck,
                p_ac_ck=p_ac_ck,
                p_pump_ck=p_pump_ck,
                q_rht_ck=q_rht_ck,
                st=st,
                z_ahu=z_ahu,
                zone_mask_t=zone_mask_t,
                zlo=zlo,
                zhi=zhi,
                zlo_t=zlo_t,
                zhi_t=zhi_t,
                occ_w_k=occ_w_k,
                cont_hour=cont_hour,
                ms=ms,
                es=es,
                hours_left=hours_left,
                is_active_occ=is_active_occ,
                hws_on=hws_on,
                t_hw_eff=t_hw_eff,
                dp_bar=dp_bar,
                t_ret_init=t_ret_init,
                lam_e_raw=lam_e_raw,
                lam_rht_raw=lam_rht_raw,
                horizon_steps=self.bellman_horizon_steps,
                trigger_def_k=self.bellman_trigger_def_k,
                enable_jensen=self.enable_jensen_uncertainty,
            )
            self.bellman_eval_ahu_steps += n_eval
            self.bellman_override_ahu_steps += n_over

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
                    & (max_oob_off <= self.eod_max_oob_off_k)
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
