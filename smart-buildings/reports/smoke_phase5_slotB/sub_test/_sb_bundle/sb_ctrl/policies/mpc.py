"""Branch B: Multi-step pulse-coasting 2R2C MPC controller (`mpc_pulse_v1`).

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sb_ctrl.observer import ZoneThermalObserver, _build_vec_reader
from sb_ctrl.policies.supervisory import (
    AIR_RHO_CP,
    DESIGN_STATIC_PRESSURE_PA,
    ECON_K_PER_PA,
    MAX_DISCHARGE_AIR_K,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    PRODUCTIVITY_KNEE_K,
    VAV_REHEAT_KV_SI,
    WATER_RHO_CP,
    exact_marginal_weights,
)
from sb_ctrl.topology import BuildingTopologyParser

STEP_HOURS = 5.0 / 60.0


class PulseCoastMPCPolicy:
    """Receding-horizon multi-step MPC exploiting 3 K comfort band for pulse-coasting."""

    name = "mpc_pulse_v1"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        horizon_steps: int = 6,
        cool_depths: tuple[float, ...] = (0.03, 0.40, 0.78),
        heat_depths: tuple[float, ...] = (0.03, 0.45, 0.82),
        terminal_mass_weight: float = 0.35,
        freeze_guard_oat_k: float = 263.15,
        freeze_guard_drop_k: float = 12.0,
        elec_weight_scale: float = 1.0,
        gas_weight_scale: float = 1.0,
    ) -> None:
        self.p = BuildingTopologyParser(building_meta_data, action_spec)
        self.observer = ZoneThermalObserver(self.p)
        self.horizon_steps = int(max(2, horizon_steps))
        self.cool_depths = tuple(float(d) for d in cool_depths)
        self.heat_depths = tuple(float(d) for d in heat_depths)
        self.terminal_mass_weight = float(terminal_mass_weight)
        self.freeze_guard_oat_k = float(freeze_guard_oat_k)
        self.freeze_guard_drop_k = float(freeze_guard_drop_k)
        self.elec_weight_scale = float(elec_weight_scale)
        self.gas_weight_scale = float(gas_weight_scale)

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
        self._ahu_shallow_sats: list[np.ndarray] = []
        self._ahu_shallow_ps: list[np.ndarray] = []
        self._ahu_deep_sats: list[np.ndarray] = []
        self._ahu_deep_ps: list[np.ndarray] = []
        self._ahu_deep_ds: list[np.ndarray] = []
        self._ahu_heat_ps: list[np.ndarray] = []
        self._ahu_heat_ds: list[np.ndarray] = []

        deep_cool_depths = [d for d in self.cool_depths[1:]]
        for ahu in p.ahus:
            self._ahu_area_weights.append(np.array([z.area_share_ahu for z in ahu.zones], dtype=np.float64))
            p_max = ahu.pressure_range.max_native
            s_min, s_max = ahu.sat_range.min_native, ahu.sat_range.max_native

            sats_s = np.array(
                sorted({float(np.clip(sv, s_min, s_max)) for sv in (285.0, 290.0, 295.0)}),
                dtype=np.float64,
            )
            ps_s = np.array(
                sorted({float(np.clip(pv, MIN_STATIC_PRESSURE_PA, p_max)) for pv in (200.0, 700.0, 2000.0)}),
                dtype=np.float64,
            )
            self._ahu_shallow_sats.append(np.repeat(sats_s, ps_s.size))
            self._ahu_shallow_ps.append(np.tile(ps_s, sats_s.size))

            if deep_cool_depths:
                sats_d = np.array(
                    sorted({float(np.clip(sv, s_min, s_max)) for sv in (285.0, 289.0)}),
                    dtype=np.float64,
                )
                ps_d = np.array(
                    sorted({float(np.clip(pv, MIN_STATIC_PRESSURE_PA, p_max)) for pv in (200.0, 900.0)}),
                    dtype=np.float64,
                )
                ds_d = np.array(deep_cool_depths, dtype=np.float64)
                n_sp = sats_d.size * ps_d.size
                self._ahu_deep_ds.append(np.repeat(ds_d, n_sp))
                self._ahu_deep_sats.append(np.tile(np.repeat(sats_d, ps_d.size), ds_d.size))
                self._ahu_deep_ps.append(np.tile(ps_d, ds_d.size * sats_d.size))
            else:
                empty = np.empty(0, dtype=np.float64)
                self._ahu_deep_ds.append(empty)
                self._ahu_deep_sats.append(empty)
                self._ahu_deep_ps.append(empty)

            ps_h = np.array(
                sorted({float(np.clip(pv, MIN_STATIC_PRESSURE_PA, p_max)) for pv in (200.0, 600.0, 2000.0)}),
                dtype=np.float64,
            )
            ds_h = np.array(self.heat_depths, dtype=np.float64)
            self._ahu_heat_ds.append(np.repeat(ds_h, ps_h.size))
            self._ahu_heat_ps.append(np.tile(ps_h, ds_h.size))

    def reset(self) -> None:
        self.observer.reset()

    @staticmethod
    def _solve_inverse_step(
        *,
        tf: np.ndarray,
        dk: np.ndarray,
        qm: np.ndarray,
        t_sa_arr: np.ndarray,
        p_arr: np.ndarray,
        zlo_t: np.ndarray,
        zhi_t: np.ndarray,
        hws_on: int,
        t_hw_eff: float,
        dp_bar: float,
        ahu_on_mask: np.ndarray,
        cool_active: np.ndarray,
        heat_active: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        p_eff = np.maximum(p_arr, MIN_STATIC_PRESSURE_PA)
        g_full = AIR_RHO_CP * qm * np.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
        g_min = MIN_DAMPER * g_full

        cool_mask = cool_active & (tf > zhi_t) & (t_sa_arr < (zhi_t - 0.1))
        d_cool = np.clip(
            dk * (tf - zhi_t) / np.maximum((zhi_t - t_sa_arr) * g_full, 1e-6),
            MIN_DAMPER,
            1.0,
        )

        t_vent = (dk * tf + g_min * t_sa_arr) / np.maximum(dk + g_min, 1e-6)
        heat_mask = heat_active & (~cool_mask) & (hws_on != 0) & (t_vent < zlo_t) & (t_hw_eff > t_sa_arr + 1.0)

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
        damper_mat = np.where(ahu_on_mask[:, None], damper_mat, MIN_DAMPER)
        reheat_mat = np.where(ahu_on_mask[:, None], reheat_mat, 0.0)
        return damper_mat, reheat_mat

    @staticmethod
    def _forward_implicit_step(
        *,
        t_air: np.ndarray,
        t_mass: np.ndarray,
        alpha_k: np.ndarray,
        g_mass_k: np.ndarray,
        q_load_k: np.ndarray,
        dk: np.ndarray,
        qm: np.ndarray,
        ahu_on_mask: np.ndarray,
        t_sa_arr: np.ndarray,
        p_arr: np.ndarray,
        rec_eff_arr: np.ndarray,
        t_mix_arr: np.ndarray,
        damper_mat: np.ndarray,
        reheat_mat: np.ndarray,
        hws_on: int,
        t_hw_eff: float,
        dp_bar: float,
        ahu_max_flow: float,
        beta_mass: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_eff = np.maximum(p_arr, MIN_STATIC_PRESSURE_PA)
        q_unrest = damper_mat * qm * np.sqrt(p_eff / DESIGN_STATIC_PRESSURE_PA)
        q_sum = np.sum(q_unrest, axis=1, keepdims=True)
        cap = max(float(ahu_max_flow), 1e-3)
        flow_ratio = np.minimum(1.0, cap / np.maximum(q_sum, 1e-9))
        q_actual = np.where(ahu_on_mask[:, None], q_unrest * flow_ratio, 0.0)
        q_tot_air = np.where(ahu_on_mask, np.minimum(cap, q_sum[:, 0]), 0.0)
        g_air = AIR_RHO_CP * q_actual

        if hws_on != 0 and dp_bar > 0.0:
            gap = np.maximum(0.0, t_hw_eff - t_sa_arr)
            headroom = np.maximum(0.0, MAX_DISCHARGE_AIR_K - t_sa_arr)
            cw = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.0)) * reheat_mat
            eff = np.where(
                ahu_on_mask[:, None] & (gap > 1e-6) & (headroom > 0.0),
                np.minimum(1.0, np.minimum(cw / np.maximum(g_air, 1e-6), headroom / np.maximum(gap, 1e-6))),
                0.0,
            )
            q_rht = eff * g_air * gap
        else:
            q_rht = np.zeros_like(g_air)

        t_air_next = (
            alpha_k * t_air + g_mass_k * t_mass + q_load_k + g_air * t_sa_arr + q_rht
        ) / np.maximum(dk + g_air, 1e-6)
        t_mass_next = (1.0 - beta_mass) * t_mass + beta_mass * t_air_next

        p_fan = np.where(
            ahu_on_mask,
            q_tot_air * (1.0 + (1.0 - rec_eff_arr[:, 0])) * p_eff[:, 0] / 0.9,
            0.0,
        )
        p_ac = np.where(
            ahu_on_mask,
            q_tot_air * AIR_RHO_CP * np.maximum(0.0, t_mix_arr[:, 0] - t_sa_arr[:, 0]) / 3.5,
            0.0,
        )
        return t_air_next, t_mass_next, p_fan, p_ac, np.sum(q_rht, axis=1)

    def _solve_ahu_mpc(
        self,
        *,
        ahu_idx: int,
        t_air_k: np.ndarray,
        t_mass_k: np.ndarray,
        t_free_k: np.ndarray,
        alpha_k: np.ndarray,
        g_mass_k: np.ndarray,
        q_load_k: np.ndarray,
        d_k: np.ndarray,
        q_max_k: np.ndarray,
        zlo_k: np.ndarray,
        zhi_k: np.ndarray,
        c_lo: float,
        c_hi: float,
        t_ret: float,
        t_out: float,
        hws_on: int,
        t_hw_eff: float,
        dp_bar: float,
        ahu_max_flow: float,
        sat_min: float,
        sat_max: float,
        p_max: float,
        n_zones_total: int,
        occ_w: np.ndarray,
        lam_e: np.ndarray,
        lam_r: np.ndarray,
        occ_after_h: float,
        max_drift_k: np.ndarray,
        min_drift_k: np.ndarray,
    ) -> tuple[int, float, float, float, np.ndarray, np.ndarray]:
        H = occ_w.size
        beta = self.observer.beta_mass
        area_w = self._ahu_area_weights[ahu_idx]

        # Check projected H-step free drift to see if cooling or heating is needed over horizon
        max_drift = max_drift_k
        min_drift = min_drift_k

        need_cool = bool(np.any(t_free_k > zhi_k - 0.25) or np.any(max_drift > zhi_k - 0.05))
        need_heat = bool(
            (hws_on != 0) and (np.any(t_free_k < zlo_k + 0.25) or np.any(min_drift < zlo_k + 0.05))
        )
        if not need_cool and not need_heat:
            return (
                0,
                float(sat_min),
                0.0,
                1.0,
                np.full(t_air_k.size, MIN_DAMPER, dtype=np.float64),
                np.zeros(t_air_k.size, dtype=np.float64),
            )

        # Build step-0 candidate list (C candidates)
        sats_parts = [np.array([sat_min], dtype=np.float64)]
        ps_parts = [np.array([0.0], dtype=np.float64)]
        on_parts = [np.array([0], dtype=np.int32)]
        rec_parts = [np.array([1.0], dtype=np.float64)]
        tsa_parts = [np.array([t_ret], dtype=np.float64)]
        tmix_parts = [np.array([t_ret], dtype=np.float64)]
        depth_parts = [np.array([0.0], dtype=np.float64)]
        mode_parts = [np.array([0], dtype=np.int32)]  # 0=off, 1=cool, 2=heat

        def _econ_vectors(sat_vec: np.ndarray, p_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            n_c = sat_vec.size
            if t_out < t_ret and (t_ret - t_out) > 1e-3:
                econ_tgt = np.maximum(sat_vec, c_lo - 1.0)
                mask = ((t_ret - t_out) > p_vec * ECON_K_PER_PA) & (t_ret > econ_tgt)
                f_oa = np.clip((t_ret - econ_tgt) / max(t_ret - t_out, 1e-3), 0.30, 1.0)
                rec_cmd = np.where(mask, np.clip(1.0 - f_oa, 0.0, 1.0), 1.0)
            else:
                rec_cmd = np.ones(n_c, dtype=np.float64)
            rec_eff = np.minimum(rec_cmd, 0.70)
            t_mix = rec_eff * t_ret + (1.0 - rec_eff) * t_out
            t_sa = np.minimum(t_mix, sat_vec)
            return rec_cmd, t_mix, t_sa

        if need_cool:
            s_sat = self._ahu_shallow_sats[ahu_idx]
            s_p = self._ahu_shallow_ps[ahu_idx]
            rec_s, tmix_s, tsa_s = _econ_vectors(s_sat, s_p)
            n_sc = s_sat.size
            sats_parts.append(s_sat)
            ps_parts.append(s_p)
            on_parts.append(np.ones(n_sc, dtype=np.int32))
            rec_parts.append(rec_s)
            tsa_parts.append(tsa_s)
            tmix_parts.append(tmix_s)
            depth_parts.append(np.full(n_sc, self.cool_depths[0], dtype=np.float64))
            mode_parts.append(np.ones(n_sc, dtype=np.int32))

            d_sat = self._ahu_deep_sats[ahu_idx]
            if d_sat.size > 0:
                d_p = self._ahu_deep_ps[ahu_idx]
                rec_d, tmix_d, tsa_d = _econ_vectors(d_sat, d_p)
                n_dc = d_sat.size
                sats_parts.append(d_sat)
                ps_parts.append(d_p)
                on_parts.append(np.ones(n_dc, dtype=np.int32))
                rec_parts.append(rec_d)
                tsa_parts.append(tsa_d)
                tmix_parts.append(tmix_d)
                depth_parts.append(self._ahu_deep_ds[ahu_idx])
                mode_parts.append(np.ones(n_dc, dtype=np.int32))

        if need_heat:
            h_p = self._ahu_heat_ps[ahu_idx]
            h_d = self._ahu_heat_ds[ahu_idx]
            n_h = h_p.size
            tmix_h = 0.70 * t_ret + 0.30 * t_out
            tsa_h = min(tmix_h, sat_max)
            sats_parts.append(np.full(n_h, sat_max, dtype=np.float64))
            ps_parts.append(h_p)
            on_parts.append(np.ones(n_h, dtype=np.int32))
            rec_parts.append(np.ones(n_h, dtype=np.float64))
            tsa_parts.append(np.full(n_h, tsa_h, dtype=np.float64))
            tmix_parts.append(np.full(n_h, tmix_h, dtype=np.float64))
            depth_parts.append(h_d)
            mode_parts.append(np.full(n_h, 2, dtype=np.int32))

        c_on = np.concatenate(on_parts)
        c_sat = np.concatenate(sats_parts)
        c_p = np.concatenate(ps_parts)
        c_rec = np.concatenate(rec_parts)
        c_tsa = np.concatenate(tsa_parts)
        c_tmix = np.concatenate(tmix_parts)
        c_depth = np.concatenate(depth_parts)
        c_mode = np.concatenate(mode_parts)

        n_c = c_on.size
        band_w = np.maximum(0.5, zhi_k - zlo_k)[None, :]
        zlo_b = zlo_k[None, :]
        zhi_b = zhi_k[None, :]
        depth_2d = c_depth[:, None]

        is_cool_cand = c_mode[:, None] == 1
        is_heat_cand = c_mode[:, None] == 2
        zhi_t_0 = np.where(is_cool_cand, np.maximum(zlo_b + 0.20, zhi_b - depth_2d * band_w), zhi_b - 0.02)
        zlo_t_0 = np.where(is_heat_cand, np.minimum(zhi_b - 0.20, zlo_b + depth_2d * band_w), zlo_b + 0.02)

        ahu_on_mask_0 = c_on == 1
        cool_active_0 = np.where(c_depth[:, None] > 0.1, is_cool_cand, True)
        heat_active_0 = np.where(c_depth[:, None] > 0.1, is_heat_cand, True)

        damper_0, reheat_0 = self._solve_inverse_step(
            tf=t_free_k[None, :],
            dk=d_k[None, :],
            qm=q_max_k[None, :],
            t_sa_arr=c_tsa[:, None],
            p_arr=c_p[:, None],
            zlo_t=zlo_t_0,
            zhi_t=zhi_t_0,
            hws_on=hws_on,
            t_hw_eff=t_hw_eff,
            dp_bar=dp_bar,
            ahu_on_mask=ahu_on_mask_0,
            cool_active=cool_active_0,
            heat_active=heat_active_0,
        )

        ak_2d = alpha_k[None, :]
        gm_2d = g_mass_k[None, :]
        ql_2d = q_load_k[None, :]
        dk_2d = d_k[None, :]
        qm_2d = q_max_k[None, :]

        ta = np.broadcast_to(t_air_k[None, :], (n_c, t_air_k.size))
        tm = np.broadcast_to(t_mass_k[None, :], (n_c, t_mass_k.size))

        ta, tm, p_fan_0, p_ac_0, q_rht_sum_0 = self._forward_implicit_step(
            t_air=ta,
            t_mass=tm,
            alpha_k=ak_2d,
            g_mass_k=gm_2d,
            q_load_k=ql_2d,
            dk=dk_2d,
            qm=qm_2d,
            ahu_on_mask=ahu_on_mask_0,
            t_sa_arr=c_tsa[:, None],
            p_arr=c_p[:, None],
            rec_eff_arr=np.minimum(c_rec, 0.70)[:, None],
            t_mix_arr=c_tmix[:, None],
            damper_mat=damper_0,
            reheat_mat=reheat_0,
            hws_on=hws_on,
            t_hw_eff=t_hw_eff,
            dp_bar=dp_bar,
            ahu_max_flow=ahu_max_flow,
            beta_mass=beta,
        )

        regret_scale_0 = 0.6 * float(occ_w[0]) / max(1, n_zones_total)
        dev_0 = np.maximum(0.0, np.maximum(zlo_b - ta, ta - zhi_b))
        reg_0 = np.where(dev_0 <= PRODUCTIVITY_KNEE_K, dev_0 / PRODUCTIVITY_KNEE_K, 1.0 + ((dev_0 - PRODUCTIVITY_KNEE_K) / PRODUCTIVITY_KNEE_K) ** 2)
        total_loss = (
            regret_scale_0 * np.sum(reg_0, axis=1)
            + float(lam_e[0]) * (p_fan_0 + p_ac_0)
            + float(lam_r[0]) * q_rht_sum_0
        )

        # Closed-form vectorized rollout over h = 1 .. H - 1 across all C candidates simultaneously
        q_max_sum = float(np.sum(q_max_k))
        sqrt_p_factor = q_max_sum * 0.10 / math.sqrt(DESIGN_STATIC_PRESSURE_PA)
        for h in range(1, H):
            tf_h = (ak_2d * ta + gm_2d * tm + ql_2d) / np.maximum(dk_2d, 1e-6)
            if occ_w[h] <= 0.0:
                ta = tf_h
                tm = (1.0 - beta) * tm + beta * ta
                continue

            h_err = np.maximum(0.0, zlo_b - tf_h)
            c_err = np.maximum(0.0, tf_h - zhi_b)
            max_h = np.max(h_err, axis=1)
            max_c = np.max(c_err, axis=1)
            need_on = (max_h > 0.02) | (max_c > 0.02)
            if not np.any(need_on):
                ta = tf_h
                tm = (1.0 - beta) * tm + beta * ta
                continue

            is_cool = (max_c >= max_h) | (hws_on == 0)
            t_ret_c = ta @ area_w
            p_m = np.clip(
                200.0 + 300.0 * np.minimum(1.0, np.maximum(max_c, max_h) / 1.5),
                MIN_STATIC_PRESSURE_PA,
                p_max,
            )
            q_min_tot = sqrt_p_factor * np.sqrt(p_m)

            # Heating maintenance cost
            q_z_heat = np.sum(dk_2d * h_err, axis=1)
            q_oa_heat = AIR_RHO_CP * q_min_tot * np.maximum(0.0, 0.30 * (t_ret_c - t_out))
            q_air_h = np.minimum(ahu_max_flow, np.maximum(q_min_tot, q_z_heat / (AIR_RHO_CP * 12.0)))
            cost_h = float(lam_e[h]) * (q_air_h * 1.30 * p_m / 0.9) + float(lam_r[h]) * (q_z_heat + q_oa_heat)

            # Cooling maintenance cost
            q_z_cool = np.sum(dk_2d * c_err, axis=1)
            can_econ = (t_out < t_ret_c) & ((t_ret_c - t_out) > p_m * ECON_K_PER_PA)
            q_oa_cool = AIR_RHO_CP * q_min_tot * np.maximum(0.0, 0.30 * (t_out - t_ret_c))
            p_ac_c = np.where(can_econ, 0.0, (q_z_cool + q_oa_cool) / 3.5)
            q_air_c = np.minimum(ahu_max_flow, np.maximum(q_min_tot, q_z_cool / (AIR_RHO_CP * 8.0)))
            p_fan_c = q_air_c * np.where(can_econ, 1.80, 1.30) * p_m / 0.9
            cost_c = float(lam_e[h]) * (p_fan_c + p_ac_c)

            total_loss += np.where(need_on, np.where(is_cool, cost_c, cost_h), 0.0)
            ta, tm, reg_h = self._rollout_advance_and_regret(
                tf_h, need_on, ta, tm, beta, zlo_b, zhi_b, float(occ_w[h]), n_zones_total
            )
            if reg_h is not None:
                total_loss += reg_h

        # Terminal thermal-charge value ONLY when occupancy continues after horizon H
        if occ_after_h > 0.0 and self.terminal_mass_weight > 0.0:
            mean_ql = float(np.mean(q_load_k))
            if mean_ql < -50.0 or t_out < c_lo - 2.0:
                charge_heat = ak_2d * np.clip(ta - zlo_b, 0.0, band_w) + gm_2d * np.clip(tm - zlo_b, 0.0, band_w)
                total_loss -= self.terminal_mass_weight * float(lam_r[-1]) * np.sum(charge_heat, axis=1)
            elif mean_ql > 50.0 or t_out > c_hi + 2.0:
                charge_cool = ak_2d * np.clip(zhi_b - ta, 0.0, band_w) + gm_2d * np.clip(zhi_b - tm, 0.0, band_w)
                total_loss -= self.terminal_mass_weight * (float(lam_e[-1]) / 3.5) * np.sum(charge_cool, axis=1)

        best_idx = int(np.argmin(total_loss))
        return (
            int(c_on[best_idx]),
            float(c_sat[best_idx]),
            float(c_p[best_idx]),
            float(c_rec[best_idx]),
            damper_0[best_idx],
            reheat_0[best_idx],
        )

    def _build_horizon_schedule(
        self, cont_hour: float, dow: int, is_holiday: bool, all_departed: bool, H: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        n_ahus = max(1, len(self.p.ahus))
        ms = float(self.p.morning_start_hour)
        es = float(self.p.evening_start_hour)
        occ_w = np.zeros(H + 1, dtype=np.float64)
        lam_e = np.zeros(H, dtype=np.float64)
        lam_r = np.zeros(H, dtype=np.float64)

        for h in range(H + 1):
            t_hr = cont_hour + h * STEP_HOURS
            day_off = int(t_hr // 24.0)
            d_h = (dow + day_off) % 7
            hr_h = t_hr % 24.0
            in_work = (d_h < 5) and (ms <= hr_h < es)
            if in_work:
                if day_off == 0 and (is_holiday or all_departed):
                    occ_w[h] = 0.30
                else:
                    occ_w[h] = 1.0
            if h < H:
                le, lr = exact_marginal_weights(hr_h, d_h, n_ahus)
                lam_e[h] = self.elec_weight_scale * le
                lam_r[h] = self.gas_weight_scale * lr

        return occ_w[:H], lam_e, lam_r, float(occ_w[H])

    def _rollout_advance_and_regret(
        self,
        tf_h: np.ndarray,
        need_on: np.ndarray,
        ta: np.ndarray,
        tm: np.ndarray,
        beta: float,
        zlo_b: np.ndarray,
        zhi_b: np.ndarray,
        occ_w_h: float,
        n_zones_total: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        ta_next = np.where(need_on[:, None], np.clip(tf_h, zlo_b + 0.05, zhi_b - 0.05), tf_h)
        tm_next = (1.0 - beta) * tm + beta * ta_next
        return ta_next, tm_next, None

    def _build_precond_window_and_profile(
        self,
        st: Any,
        cm_now: bool,
        hours_to_comfort: float,
        c_lo: float,
        c_hi: float,
        H: int,
    ) -> tuple[bool, float, float, float, float]:
        return False, 1.35, c_lo, c_hi, 0.0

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
        H = self.horizon_steps
        if (not cm_now) and (dow < 5) and ((p.morning_start_hour - 0.70) <= cont_hour < p.morning_start_hour):
            H = max(H, 8)

        occ_w, lam_e, lam_r, occ_after_h = self._build_horizon_schedule(
            cont_hour, dow, st.is_holiday, st.all_departed, H
        )

        is_precond, precharge_lead_h, zlo_p, zhi_p, precond_occ_w = self._build_precond_window_and_profile(
            st, cm_now, hours_to_comfort, c_lo, c_hi, H
        )
        if is_precond:
            occ_w = np.maximum(occ_w, precond_occ_w)
            occ_after_h = max(occ_after_h, precond_occ_w)

        warm_standby = cm_now and (st.is_holiday or st.all_departed)
        freeze_guard = (
            (not cm_now)
            and (not warm_standby)
            and (t_out < self.freeze_guard_oat_k)
            and (n_zones > 0 and float(np.min(st.t_air_now)) < (c_lo - self.freeze_guard_drop_k))
        )

        min_zone_now = float(np.min(st.t_air_now)) if n_zones > 0 else 294.0
        upcoming_precharge = (
            (not cm_now)
            and (hours_to_comfort <= precharge_lead_h)
            and (t_out < 285.15 or min_zone_now < c_lo + 0.5)
        )
        precharge_temp = (345.0 if t_out < 273.15 else 335.0) if upcoming_precharge else p.water_temp_range.min_native

        if (not np.any(occ_w > 0.0)) and (not freeze_guard):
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

        # Comfort bounds (clamp lagged VAV setpoint sensors during comfort mode)
        if warm_standby and not is_precond:
            zlo_arr = np.full(n_zones, c_lo - 2.0, dtype=np.float64)
            zhi_arr = np.full(n_zones, c_hi + 2.0, dtype=np.float64)
        elif freeze_guard and not np.any(occ_w > 0.0):
            zlo_arr = np.full(n_zones, c_lo - self.freeze_guard_drop_k, dtype=np.float64)
            zhi_arr = np.full(n_zones, e_hi + 10.0, dtype=np.float64)
            occ_w = np.full(H, 0.30, dtype=np.float64)
            occ_after_h = 0.0
        elif is_precond and not cm_now:
            zlo_arr = np.full(n_zones, zlo_p, dtype=np.float64)
            zhi_arr = np.full(n_zones, zhi_p, dtype=np.float64)
        else:
            zlo_arr = np.full(n_zones, c_lo, dtype=np.float64)
            zhi_arr = np.full(n_zones, c_hi, dtype=np.float64)
            if cm_now and self._hsp_obs.size > 0 and self._csp_obs.size > 0 and self._hsp_obs.size == n_zones:
                hsp_vals = s_obs[self._hsp_obs].astype(np.float64) * self._hsp_std + self._hsp_mean
                csp_vals = s_obs[self._csp_obs].astype(np.float64) * self._csp_std + self._csp_mean
                lo_c = np.maximum(hsp_vals, c_lo)
                hi_c = np.minimum(csp_vals, c_hi)
                valid = np.isfinite(lo_c) & np.isfinite(hi_c) & (hi_c > lo_c)
                zlo_arr[self._hsp_pos[valid]] = lo_c[valid]
                zhi_arr[self._csp_pos[valid]] = hi_c[valid]

        d_total = st.alpha + st.g_mass
        q_heat_need = d_total * np.maximum(0.0, (zlo_arr + 0.25) - st.t_free_next)
        # Single vectorized H-step free-drift sweep across all zones (reused by HWS + all AHUs)
        min_free_h = st.t_free_next.copy()
        max_free_h = st.t_free_next.copy()
        ta_f = st.t_air_now.copy()
        tm_f = st.t_mass_now.copy()
        for h in range(H):
            ta_f = (st.alpha * ta_f + st.g_mass * tm_f + st.q_load) / np.maximum(d_total, 1e-6)
            tm_f = (1.0 - self.observer.beta_mass) * tm_f + self.observer.beta_mass * ta_f
            max_free_h = np.maximum(max_free_h, ta_f)
            min_free_h = np.minimum(min_free_h, ta_f)
        q_heat_horizon = np.maximum(q_heat_need, d_total * np.maximum(0.0, (zlo_arr + 0.15) - min_free_h))

        t_hw_eff = float(np.clip(max(st.t_hw_obs, 312.0), 310.0, 350.0))
        if n_zones == 0 or float(np.max(q_heat_horizon)) <= 10.0:
            hws_on = 0
            dp_cmd = 0.0
            t_hw_target = precharge_temp
        else:
            cold_vent_heat = np.where(
                (t_out < 288.15) & (zlo_arr + 0.3 > st.t_free_next - 1.5),
                0.10 * AIR_RHO_CP * st.q_max * math.sqrt(0.10) * np.maximum(0.0, c_lo - (0.7 * c_lo + 0.3 * t_out)),
                0.0,
            )
            q_heat_plan = q_heat_horizon + cold_vent_heat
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
            t_hw_target = float(np.clip(316.0 + 34.0 * max(mean_q / 6000.0, peak_q / 18000.0), 316.0, 350.0))
            if t_out < 268.15:
                t_hw_target = max(t_hw_target, 344.0)

        any_reheat_cmd = False
        for k, ahu in enumerate(p.ahus):
            z_idx = self.observer.ahu_zone_indices[k]
            if z_idx.size == 0:
                discrete[ahu.act_discrete_idx] = 0
                continue

            t_ret = float(np.dot(self._ahu_area_weights[k], st.t_air_now[z_idx]))
            ahu_on_k, sat_k, p_k, rec_cmd_k, d_k_vec, r_k_vec = self._solve_ahu_mpc(
                ahu_idx=k,
                t_air_k=st.t_air_now[z_idx],
                t_mass_k=st.t_mass_now[z_idx],
                t_free_k=st.t_free_next[z_idx],
                alpha_k=st.alpha[z_idx],
                g_mass_k=st.g_mass[z_idx],
                q_load_k=st.q_load[z_idx],
                d_k=d_total[z_idx],
                q_max_k=st.q_max[z_idx],
                zlo_k=zlo_arr[z_idx],
                zhi_k=zhi_arr[z_idx],
                c_lo=c_lo,
                c_hi=c_hi,
                t_ret=t_ret,
                t_out=t_out,
                hws_on=hws_on,
                t_hw_eff=t_hw_eff,
                dp_bar=dp_cmd,
                ahu_max_flow=float(st.ahu_max_flow[k]),
                sat_min=ahu.sat_range.min_native,
                sat_max=ahu.sat_range.max_native,
                p_max=ahu.pressure_range.max_native,
                n_zones_total=n_zones,
                occ_w=occ_w,
                lam_e=lam_e,
                lam_r=lam_r,
                occ_after_h=occ_after_h,
                max_drift_k=max_free_h[z_idx],
                min_drift_k=min_free_h[z_idx],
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


class BoundedHorizonMPCPolicy(PulseCoastMPCPolicy):
    """Branch B v2: bounded single-step future recovery, real future regret, & deficit wake-up."""

    name = "mpc_pulse_v2"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        horizon_steps: int = 6,
        cool_depths: tuple[float, ...] = (0.06, 0.25, 0.50),
        heat_depths: tuple[float, ...] = (0.06, 0.28, 0.55),
        terminal_mass_weight: float = 0.40,
        freeze_guard_oat_k: float = 263.15,
        freeze_guard_drop_k: float = 11.0,
        elec_weight_scale: float = 0.80,
        gas_weight_scale: float = 0.70,
        max_future_heat_step_k: float = 2.8,
        max_future_cool_step_k: float = 3.5,
        heat_lead_per_k: float = 0.12,
        cool_lead_per_k: float = 0.18,
        max_precond_lead_h: float = 2.5,
    ) -> None:
        self.max_future_heat_step_k = float(max_future_heat_step_k)
        self.max_future_cool_step_k = float(max_future_cool_step_k)
        self.heat_lead_per_k = float(heat_lead_per_k)
        self.cool_lead_per_k = float(cool_lead_per_k)
        self.max_precond_lead_h = float(max_precond_lead_h)
        super().__init__(
            building_meta_data,
            action_spec,
            horizon_steps=horizon_steps,
            cool_depths=cool_depths,
            heat_depths=heat_depths,
            terminal_mass_weight=terminal_mass_weight,
            freeze_guard_oat_k=freeze_guard_oat_k,
            freeze_guard_drop_k=freeze_guard_drop_k,
            elec_weight_scale=elec_weight_scale,
            gas_weight_scale=gas_weight_scale,
        )

    def _rollout_advance_and_regret(
        self,
        tf_h: np.ndarray,
        need_on: np.ndarray,
        ta: np.ndarray,
        tm: np.ndarray,
        beta: float,
        zlo_b: np.ndarray,
        zhi_b: np.ndarray,
        occ_w_h: float,
        n_zones_total: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        ta_rec_lo = np.minimum(zlo_b + 0.08, tf_h + self.max_future_heat_step_k)
        ta_rec_hi = np.maximum(zhi_b - 0.08, tf_h - self.max_future_cool_step_k)
        ta_next_on = np.clip(tf_h, ta_rec_lo, ta_rec_hi)
        ta_next = np.where(need_on[:, None], ta_next_on, tf_h)
        tm_next = (1.0 - beta) * tm + beta * ta_next

        dev_h = np.maximum(0.0, np.maximum(zlo_b - ta_next, ta_next - zhi_b))
        reg_h = np.where(
            dev_h <= PRODUCTIVITY_KNEE_K,
            dev_h / PRODUCTIVITY_KNEE_K,
            1.0 + ((dev_h - PRODUCTIVITY_KNEE_K) / PRODUCTIVITY_KNEE_K) ** 2,
        )
        rscale_h = 0.6 * occ_w_h / max(1, n_zones_total)
        return ta_next, tm_next, rscale_h * np.sum(reg_h, axis=1)

    def _build_precond_window_and_profile(
        self,
        st: Any,
        cm_now: bool,
        hours_to_comfort: float,
        c_lo: float,
        c_hi: float,
        H: int,
    ) -> tuple[bool, float, float, float, float]:
        if cm_now or st.t_air_now.size == 0:
            return False, 1.35, c_lo, c_hi, 0.0

        t_out = st.t_out
        cold_frac = float(np.clip((283.15 - t_out) / 30.0, 0.0, 1.0))
        hot_frac = float(np.clip((t_out - 299.15) / 15.0, 0.0, 1.0))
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
        if hours_to_comfort > precond_lead_h:
            return False, precharge_lead_h, c_lo, c_hi, 0.0

        ramp = 1.0 - float(np.clip(hours_to_comfort / max(precond_lead_h, 0.1), 0.0, 1.0))
        zlo_p = c_lo - (1.0 - ramp) * max(0.8, 0.55 * max_cold_def)
        zhi_p = c_hi + (1.0 - ramp) * max(0.8, 0.55 * max_hot_def)
        return True, precharge_lead_h, zlo_p, zhi_p, 0.45 + 0.55 * ramp

