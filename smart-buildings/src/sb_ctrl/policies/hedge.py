"""Slot B: Deliberately decorrelated conservative schedule-only PI HVAC hedge controller.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`
and intentionally does NOT import `sb_ctrl.observer` or `sb_ctrl.policies.supervisory`
so its failure modes are decorrelated from Slot A (`CLAUDE_PLAN_REVIEW.md` §5.3).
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
AIR_ALPHA_PER_M2 = AIR_RHO_CP * 3.0 / 300.0


def _build_vec_reader(
    p: BuildingTopologyParser, indices: list[int | None], fallback: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute vectorized observation denormalization gather arrays."""
    pos_list: list[int] = []
    obs_list: list[int] = []
    mean_list: list[float] = []
    std_list: list[float] = []
    for pos, idx in enumerate(indices):
        if idx is not None:
            ns = p._obs_norms[idx]
            pos_list.append(pos)
            obs_list.append(idx)
            mean_list.append(ns.mean)
            std_list.append(ns.std)
    if not pos_list:
        return (
            np.empty(0, dtype=np.intp),
            np.empty(0, dtype=np.intp),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.array(pos_list, dtype=np.intp),
        np.array(obs_list, dtype=np.intp),
        np.array(mean_list, dtype=np.float64),
        np.array(std_list, dtype=np.float64),
    )


class ConservativeHedgePolicy:
    """Schedule-only, area-scaled vectorized PI controller with generous pre-heat & warm night floor.

    Does NOT share with Slot A:
    - 2R2C model nowcast (`observer.py`)
    - Occupancy-driven holiday / early-departure shutoffs during comfort hours
    - 2.5 h pre-conditioning lead cap
    - Conditional 283 K freeze guard
    """

    name = "hedge_v1"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        *,
        comfort_margin_k: float = 0.40,
        night_floor_cold_k: float = 287.65,
        night_floor_mild_k: float = 284.65,
        cold_preheat_h: float = 4.5,
        cool_preheat_h: float = 2.75,
        mild_preheat_h: float = 1.75,
        ki_gain: float = 0.24,
        cmd_smooth: float = 0.10,
    ) -> None:
        self.p = BuildingTopologyParser(building_meta_data, action_spec)
        self.comfort_margin_k = float(comfort_margin_k)
        self.night_floor_cold_k = float(night_floor_cold_k)
        self.night_floor_mild_k = float(night_floor_mild_k)
        self.cold_preheat_h = float(cold_preheat_h)
        self.cool_preheat_h = float(cool_preheat_h)
        self.mild_preheat_h = float(mild_preheat_h)
        self.ki_gain = float(ki_gain)
        self.cmd_smooth = float(cmd_smooth)

        p = self.p
        self.n_zones = len(p.zones)
        self.n_ahus = len(p.ahus)
        if p.floor_plan_matched and self.n_zones > 0:
            self._zone_area_m2 = np.array(
                [float(np.clip(z.area_cvs * 0.04, 20.0, 500.0)) for z in p.zones],
                dtype=np.float64,
            )
        else:
            self._zone_area_m2 = np.full(self.n_zones, 100.0, dtype=np.float64)
        self._zone_alpha = AIR_ALPHA_PER_M2 * self._zone_area_m2

        zone_to_pos = {z.vav_id: i for i, z in enumerate(p.zones)}
        self._ahu_zone_idx: list[np.ndarray] = [
            np.array([zone_to_pos[z.vav_id] for z in ahu.zones], dtype=np.intp) for ahu in p.ahus
        ]
        self._ahu_area_w: list[np.ndarray] = [
            np.array([z.area_share_ahu for z in ahu.zones], dtype=np.float64) for ahu in p.ahus
        ]

        # Precompute vectorized observation readers & action scatter indices
        self._t_pos, self._t_obs, self._t_mean, self._t_std = _build_vec_reader(
            p, [z.obs_temp_idx for z in p.zones], 294.0
        )
        self._q_pos, self._q_obs, self._q_mean, self._q_std = _build_vec_reader(
            p, [z.obs_flow_sp_idx for z in p.zones], 2.0
        )
        self._hsp_pos, self._hsp_obs, self._hsp_mean, self._hsp_std = _build_vec_reader(
            p, [z.obs_heat_sp_idx for z in p.zones], p.comfort_temp_window[0]
        )
        self._csp_pos, self._csp_obs, self._csp_mean, self._csp_std = _build_vec_reader(
            p, [z.obs_cool_sp_idx for z in p.zones], p.comfort_temp_window[1]
        )
        self._oat_obs = [ahu.obs_oat_idx for ahu in p.ahus if ahu.obs_oat_idx is not None]
        self._oat_means = np.array([p._obs_norms[i].mean for i in self._oat_obs], dtype=np.float64)
        self._oat_stds = np.array([p._obs_norms[i].std for i in self._oat_obs], dtype=np.float64)

        dmp_pairs = [(i, z.act_damper_idx) for i, z in enumerate(p.zones) if z.act_damper_idx is not None]
        self._act_dmp_pos = np.array([x[0] for x in dmp_pairs], dtype=np.intp)
        self._act_dmp_idx = np.array([x[1] for x in dmp_pairs], dtype=np.intp)
        rht_pairs = [(i, z.act_reheat_idx) for i, z in enumerate(p.zones) if z.act_reheat_idx is not None]
        self._act_rht_pos = np.array([x[0] for x in rht_pairs], dtype=np.intp)
        self._act_rht_idx = np.array([x[1] for x in rht_pairs], dtype=np.intp)

        self.reset()

    def reset(self) -> None:
        self._last_t_out: float = 290.0
        self._i_heat = np.zeros(self.n_zones, dtype=np.float64)
        self._i_cool = np.zeros(self.n_zones, dtype=np.float64)
        self._prev_damper = np.full(self.n_zones, MIN_DAMPER, dtype=np.float64)
        self._prev_reheat = np.zeros(self.n_zones, dtype=np.float64)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        p = self.p
        s_obs = p.sanitize_obs(obs)
        cont_hour, dow, cm_now, _cm_soon, _num_occ = p.decode_time(s_obs)
        hours_to_comfort = p.hours_to_next_comfort(cont_hour, dow, cm_now)

        c_lo, c_hi = p.comfort_temp_window
        e_lo, e_hi = p.eco_temp_window

        if self._oat_obs:
            oat_vals = s_obs[self._oat_obs].astype(np.float64) * self._oat_stds + self._oat_means
            t_out = float(np.mean(np.clip(oat_vals, 200.0, 340.0)))
        else:
            t_out = self._last_t_out
        self._last_t_out = t_out

        t_hw_obs = float(np.clip(p.denorm(s_obs, p.obs_hws_temp_idx, 330.0), 250.0, 360.0))
        t_hw_eff = max(t_hw_obs, 312.0)

        # Schedule-only target bands (zero occupancy-based shutoff during comfort hours)
        if t_out < 268.15:
            preheat_h = self.cold_preheat_h
            night_lo = max(e_lo, self.night_floor_cold_k + (1.0 if t_out < 258.15 else 0.0))
        elif t_out < 276.15:
            preheat_h = self.cool_preheat_h
            night_lo = max(e_lo, self.night_floor_mild_k + 1.0)
        else:
            preheat_h = self.mild_preheat_h
            night_lo = max(e_lo, self.night_floor_mild_k)
        night_hi = min(e_hi, c_hi + 2.5)

        is_precond = (not cm_now) and (hours_to_comfort <= preheat_h)
        if cm_now:
            base_lo = c_lo + self.comfort_margin_k
            base_hi = c_hi - self.comfort_margin_k
        elif is_precond:
            ramp = 1.0 - float(np.clip(hours_to_comfort / max(preheat_h, 0.25), 0.0, 1.0))
            base_lo = night_lo + ramp * (c_lo + self.comfort_margin_k - night_lo)
            base_hi = night_hi - ramp * (night_hi - (c_hi - self.comfort_margin_k))
        else:
            base_lo = night_lo
            base_hi = night_hi

        continuous = np.zeros(p.n_continuous, dtype=np.float32)
        discrete = np.zeros(p.n_discrete, dtype=np.int32)

        t_zones = np.full(self.n_zones, 294.0, dtype=np.float64)
        if self._t_obs.size > 0:
            t_zones[self._t_pos] = np.clip(
                s_obs[self._t_obs].astype(np.float64) * self._t_std + self._t_mean, 180.0, 350.0
            )
        q_max = np.full(self.n_zones, 2.0, dtype=np.float64)
        if self._q_obs.size > 0:
            q_max[self._q_pos] = np.clip(
                s_obs[self._q_obs].astype(np.float64) * self._q_std + self._q_mean, 0.05, 25.0
            )

        zlo = np.full(self.n_zones, base_lo, dtype=np.float64)
        zhi = np.full(self.n_zones, base_hi, dtype=np.float64)
        if cm_now:
            z_l = np.full(self.n_zones, c_lo, dtype=np.float64)
            z_h = np.full(self.n_zones, c_hi, dtype=np.float64)
            if self._hsp_obs.size > 0:
                z_l[self._hsp_pos] = s_obs[self._hsp_obs].astype(np.float64) * self._hsp_std + self._hsp_mean
            if self._csp_obs.size > 0:
                z_h[self._csp_pos] = s_obs[self._csp_obs].astype(np.float64) * self._csp_std + self._csp_mean
            valid = np.isfinite(z_l) & np.isfinite(z_h) & (z_h > z_l)
            z_l = np.where(valid, z_l, c_lo)
            z_h = np.where(valid, z_h, c_hi)
            zlo = np.minimum(z_h - 0.5, z_l + self.comfort_margin_k)
            zhi = np.maximum(zlo + 0.5, z_h - self.comfort_margin_k)

        h_err = np.maximum(0.0, zlo - t_zones)
        c_err = np.maximum(0.0, t_zones - zhi)

        # Anti-windup high-retention PI state (0.985 retention eliminates steady-state offset under load)
        self._i_heat = np.where(
            c_err > 0.05,
            0.0,
            np.where(h_err > 0.0, np.clip(0.985 * self._i_heat + self.ki_gain * h_err, 0.0, 6.0), 0.55 * self._i_heat),
        )
        self._i_cool = np.where(
            h_err > 0.05,
            0.0,
            np.where(c_err > 0.0, np.clip(0.985 * self._i_cool + self.ki_gain * c_err, 0.0, 6.0), 0.55 * self._i_cool),
        )

        eff_h = h_err + self._i_heat
        eff_c = c_err + self._i_cool

        # HWS planning: generous boiler pre-charge & high supply water in cold weather
        max_h = float(np.max(eff_h)) if self.n_zones > 0 else 0.0
        any_heat = max_h > 0.05
        upcoming_charge = (not cm_now) and (hours_to_comfort <= preheat_h + 1.0) and (t_out < 285.15)

        if any_heat:
            hws_on = 1
            dp_cmd = float(
                np.clip(
                    4.0 + 16.0 * min(1.0, max_h / 1.5),
                    max(2.0, p.water_dp_range.min_native),
                    min(20.0, p.water_dp_range.max_native),
                )
            )
            t_hw_target = float(np.clip(334.0 + 16.0 * min(1.0, max_h / 1.5), 334.0, p.water_temp_range.max_native))
            if t_out < 273.15:
                t_hw_target = max(t_hw_target, min(350.0, p.water_temp_range.max_native))
        else:
            hws_on = 0
            dp_cmd = p.water_dp_range.min_native
            t_hw_target = (
                (min(348.0, p.water_temp_range.max_native) if t_out < 273.15 else 338.0)
                if upcoming_charge
                else p.water_temp_range.min_native
            )

        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_cmd, 0.5))
        damper_all = np.full(self.n_zones, MIN_DAMPER, dtype=np.float64)
        reheat_all = np.zeros(self.n_zones, dtype=np.float64)
        any_reheat = False

        for k, ahu in enumerate(p.ahus):
            z_idx = self._ahu_zone_idx[k]
            if z_idx.size == 0:
                discrete[ahu.act_discrete_idx] = 0
                continue

            ahu_h = eff_h[z_idx]
            ahu_c = eff_c[z_idx]
            max_ahu_h = float(np.max(ahu_h))
            max_ahu_c = float(np.max(ahu_c))

            if max_ahu_h <= 0.05 and max_ahu_c <= 0.05:
                discrete[ahu.act_discrete_idx] = 0
                continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.min_norm)
                if ahu.act_pressure_idx is not None:
                    continuous[ahu.act_pressure_idx] = np.float32(ahu.pressure_range.min_norm)
                if ahu.act_recirc_idx is not None:
                    continuous[ahu.act_recirc_idx] = np.float32(ahu.recirc_range.max_norm)
                self._prev_damper[z_idx] = MIN_DAMPER
                self._prev_reheat[z_idx] = 0.0
                continue

            discrete[ahu.act_discrete_idx] = 1
            t_ret = float(np.dot(self._ahu_area_w[k], t_zones[z_idx]))
            t_mix_cap = 0.70 * t_ret + 0.30 * t_out

            if max_ahu_c > 0.05:
                sat_cmd = float(
                    np.clip(
                        t_ret - (5.0 + 9.0 * min(1.0, max_ahu_c / 1.5)),
                        ahu.sat_range.min_native,
                        ahu.sat_range.max_native,
                    )
                )
                if max_ahu_h > 0.35 and max_ahu_c < 1.8:
                    sat_cmd = max(sat_cmd, t_ret - 6.0)
                t_sa_est = min(t_mix_cap, sat_cmd)
            else:
                sat_cmd = ahu.sat_range.max_native
                t_sa_est = t_mix_cap

            p_max_ahu = min(DESIGN_STATIC_PRESSURE_PA, ahu.pressure_range.max_native)
            p_cool = MIN_STATIC_PRESSURE_PA + (p_max_ahu - MIN_STATIC_PRESSURE_PA) * min(
                1.0, max(0.0, (max_ahu_c - 0.20) / 2.2)
            )
            p_heat = MIN_STATIC_PRESSURE_PA + (p_max_ahu - MIN_STATIC_PRESSURE_PA) * min(
                1.0, max(0.0, (max_ahu_h - 0.45) / 2.2)
            )
            p_cmd = float(np.clip(max(p_cool, p_heat), MIN_STATIC_PRESSURE_PA, ahu.pressure_range.max_native))

            # Economizer recirculation
            rec_cmd = 1.0
            if max_ahu_c > 0.05 and t_out < t_ret and (t_ret - t_out) > p_cmd * ECON_K_PER_PA:
                econ_tgt = max(sat_cmd, c_lo - 0.5)
                if t_ret > econ_tgt:
                    f_oa = (t_ret - econ_tgt) / max(t_ret - t_out, 1e-3)
                    rec_cmd = float(np.clip(1.0 - f_oa, 0.0, 1.0))

            continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.to_normalized(sat_cmd))
            if ahu.act_pressure_idx is not None:
                continuous[ahu.act_pressure_idx] = np.float32(ahu.pressure_range.to_normalized(p_cmd))
            if ahu.act_recirc_idx is not None:
                continuous[ahu.act_recirc_idx] = np.float32(ahu.recirc_range.to_normalized(rec_cmd))

            sqrt_p = math.sqrt(p_cmd / DESIGN_STATIC_PRESSURE_PA)
            g_peak = cw_max * max(0.0, t_hw_eff - t_sa_est) / max(0.5, MAX_DISCHARGE_AIR_K - t_sa_est)

            tz_k = t_zones[z_idx]
            qm_k = q_max[z_idx]
            alpha_k = self._zone_alpha[z_idx]
            ec_k = eff_c[z_idx]
            eh_k = eff_h[z_idx]
            g_full = np.maximum(1e-3, AIR_RHO_CP * qm_k * sqrt_p)

            cool_m = (ec_k > 0.05) & (t_sa_est < tz_k - 0.3)
            d_cool = np.clip(
                1.25 * alpha_k * ec_k / np.maximum(g_full * (tz_k - t_sa_est), 1e-3),
                MIN_DAMPER,
                1.0,
            )

            heat_m = (~cool_m) & (eh_k > 0.05) & (hws_on != 0) & (t_hw_eff > t_sa_est + 1.0)
            q_net_req = 1.85 * alpha_k * eh_k
            g_req = q_net_req / np.maximum(1.0, MAX_DISCHARGE_AIR_K - tz_k)
            g_safe = np.minimum(g_full, np.maximum(MIN_DAMPER * g_full, np.minimum(g_req, 0.96 * g_peak)))
            d_heat = np.clip(g_safe / g_full, MIN_DAMPER, 1.0)
            q_rht_req = np.maximum(0.0, q_net_req + g_safe * np.maximum(0.0, tz_k - t_sa_est))
            r_heat = np.clip(q_rht_req / max(cw_max * (t_hw_eff - t_sa_est), 1e-3), 0.0, 1.0)

            temper_m = (
                (~cool_m)
                & (~heat_m)
                & (hws_on != 0)
                & (t_hw_eff > t_sa_est + 1.0)
                & (t_sa_est < tz_k - 1.0)
                & (tz_k < c_lo + 0.15)
            )
            q_temper = (MIN_DAMPER * g_full) * max(0.0, c_lo - t_sa_est)
            r_temper = np.clip(q_temper / max(cw_max * (t_hw_eff - t_sa_est), 1e-3), 0.0, 1.0)

            d_tgt = np.where(cool_m, d_cool, np.where(heat_m, d_heat, MIN_DAMPER))
            r_tgt = np.where(heat_m, r_heat, np.where(temper_m, r_temper, 0.0))

            s = self.cmd_smooth
            d_cmd = np.clip(s * self._prev_damper[z_idx] + (1.0 - s) * d_tgt, MIN_DAMPER, 1.0)
            r_cmd = np.clip(s * self._prev_reheat[z_idx] + (1.0 - s) * r_tgt, 0.0, 1.0)
            r_cmd = np.where((r_tgt == 0.0) & (eh_k <= 0.02), 0.0, r_cmd)

            self._prev_damper[z_idx] = d_cmd
            self._prev_reheat[z_idx] = r_cmd
            damper_all[z_idx] = d_cmd
            reheat_all[z_idx] = r_cmd
            if np.any(r_cmd > 0.0):
                any_reheat = True

        # Vectorized damper & reheat writes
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

        if not any_reheat:
            hws_on = 0
            dp_cmd = p.water_dp_range.min_native
            t_hw_target = (
                (min(348.0, p.water_temp_range.max_native) if t_out < 273.15 else 338.0)
                if upcoming_charge
                else p.water_temp_range.min_native
            )

        if 0 <= p.water_discrete_idx < p.n_discrete:
            discrete[p.water_discrete_idx] = hws_on
        if p.water_temp_idx is not None:
            continuous[p.water_temp_idx] = np.float32(p.water_temp_range.to_normalized(t_hw_target))
        if p.water_pressure_idx is not None:
            continuous[p.water_pressure_idx] = np.float32(p.water_dp_range.to_normalized(dp_cmd))

        return {"continuous_action": continuous, "discrete_action": discrete}
