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


class ConservativeHedgePolicy:
    """Schedule-only, area-scaled damped PI controller with generous pre-heat & warm night floor.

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
        comfort_margin_k: float = 0.45,
        night_floor_cold_k: float = 288.15,
        night_floor_mild_k: float = 286.15,
        cold_preheat_h: float = 4.0,
        mild_preheat_h: float = 2.0,
        ki_gain: float = 0.22,
        cmd_smooth: float = 0.15,
    ) -> None:
        self.p = BuildingTopologyParser(building_meta_data, action_spec)
        self.comfort_margin_k = float(comfort_margin_k)
        self.night_floor_cold_k = float(night_floor_cold_k)
        self.night_floor_mild_k = float(night_floor_mild_k)
        self.cold_preheat_h = float(cold_preheat_h)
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

        oat_vals = [
            p.denorm(s_obs, ahu.obs_oat_idx, 290.0)
            for ahu in p.ahus
            if ahu.obs_oat_idx is not None
        ]
        t_out = float(np.mean(np.clip(oat_vals, 200.0, 340.0))) if oat_vals else self._last_t_out
        self._last_t_out = t_out

        t_hw_obs = float(np.clip(p.denorm(s_obs, p.obs_hws_temp_idx, 330.0), 250.0, 360.0))
        t_hw_eff = max(t_hw_obs, 312.0)

        # Schedule-only target bands (zero occupancy-based shutoff during comfort hours)
        preheat_h = self.cold_preheat_h if t_out < 273.15 else self.mild_preheat_h
        night_lo = max(e_lo, self.night_floor_cold_k if t_out < 278.15 else self.night_floor_mild_k)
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
        q_max = np.full(self.n_zones, 2.0, dtype=np.float64)
        zlo = np.full(self.n_zones, base_lo, dtype=np.float64)
        zhi = np.full(self.n_zones, base_hi, dtype=np.float64)

        for i, z in enumerate(p.zones):
            t_zones[i] = float(np.clip(p.denorm(s_obs, z.obs_temp_idx, 294.0), 180.0, 350.0))
            q_max[i] = float(np.clip(p.denorm(s_obs, z.obs_flow_sp_idx, 2.0), 0.05, 25.0))
            if cm_now:
                z_l, z_h = p.zone_band(s_obs, z, c_lo, c_hi)
                zlo[i] = min(z_h - 0.5, z_l + self.comfort_margin_k)
                zhi[i] = max(zlo[i] + 0.5, z_h - self.comfort_margin_k)

        h_err = np.maximum(0.0, zlo - t_zones)
        c_err = np.maximum(0.0, t_zones - zhi)

        # Anti-windup leaky PI state (prevents Nyquist oscillation under 1-step sensor lag)
        self._i_heat = np.where(h_err > 0.0, np.clip(0.85 * self._i_heat + self.ki_gain * h_err, 0.0, 4.0), 0.5 * self._i_heat)
        self._i_cool = np.where(c_err > 0.0, np.clip(0.85 * self._i_cool + self.ki_gain * c_err, 0.0, 4.0), 0.5 * self._i_cool)

        eff_h = h_err + self._i_heat
        eff_c = c_err + self._i_cool

        # HWS planning: generous boiler pre-charge & high supply water in cold weather
        max_h = float(np.max(eff_h)) if self.n_zones > 0 else 0.0
        any_heat = max_h > 0.05
        upcoming_charge = (not cm_now) and (hours_to_comfort <= preheat_h + 1.0) and (t_out < 285.15)

        if any_heat:
            hws_on = 1
            dp_cmd = float(np.clip(4.0 + 16.0 * min(1.0, max_h / 3.0), max(2.0, p.water_dp_range.min_native), min(20.0, p.water_dp_range.max_native)))
            t_hw_target = float(np.clip(332.0 + 18.0 * min(1.0, max_h / 2.5), 332.0, p.water_temp_range.max_native))
            if t_out < 273.15:
                t_hw_target = max(t_hw_target, min(348.0, p.water_temp_range.max_native))
        else:
            hws_on = 0
            dp_cmd = p.water_dp_range.min_native
            t_hw_target = (min(348.0, p.water_temp_range.max_native) if t_out < 273.15 else 338.0) if upcoming_charge else p.water_temp_range.min_native

        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_cmd, 0.5))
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
                for zi in z_idx:
                    z = p.zones[int(zi)]
                    if z.act_damper_idx is not None:
                        continuous[z.act_damper_idx] = np.float32(p.damper_range.min_norm)
                    if z.act_reheat_idx is not None:
                        continuous[z.act_reheat_idx] = np.float32(p.reheat_range.min_norm)
                continue

            discrete[ahu.act_discrete_idx] = 1
            t_ret = float(np.dot(self._ahu_area_w[k], t_zones[z_idx]))
            t_mix_cap = 0.70 * t_ret + 0.30 * t_out

            if max_ahu_c > 0.05:
                sat_cmd = float(np.clip(t_ret - (3.0 + 7.0 * min(1.0, max_ahu_c / 3.0)), ahu.sat_range.min_native, ahu.sat_range.max_native))
                if max_ahu_h > 0.3 and max_ahu_c < 2.0:
                    sat_cmd = max(sat_cmd, t_ret - 6.0)
                t_sa_est = min(t_mix_cap, sat_cmd)
            else:
                sat_cmd = ahu.sat_range.max_native
                t_sa_est = t_mix_cap

            p_cool = MIN_STATIC_PRESSURE_PA + (
                min(DESIGN_STATIC_PRESSURE_PA, ahu.pressure_range.max_native) - MIN_STATIC_PRESSURE_PA
            ) * min(1.0, max(0.0, (max_ahu_c - 0.8) / 3.5))
            # Keep heating static pressure low (200 Pa) unless heating deficit is severe (>1.8 K)
            p_heat = MIN_STATIC_PRESSURE_PA + (
                min(800.0, ahu.pressure_range.max_native) - MIN_STATIC_PRESSURE_PA
            ) * min(1.0, max(0.0, (max_ahu_h - 1.8) / 3.5))
            p_cmd = float(np.clip(max(p_cool, p_heat), MIN_STATIC_PRESSURE_PA, ahu.pressure_range.max_native))

            # Economizer recirculation
            rec_cmd = 1.0
            if max_ahu_c > 0.05 and t_out < t_ret and (t_ret - t_out) > p_cmd * ECON_K_PER_PA:
                econ_tgt = max(sat_cmd, c_lo)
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

            for zi in z_idx:
                zi_int = int(zi)
                z = p.zones[zi_int]
                g_full = max(1e-3, AIR_RHO_CP * q_max[zi_int] * sqrt_p)
                alpha_z = self._zone_alpha[zi_int]

                if eff_c[zi_int] > 0.05 and t_sa_est < t_zones[zi_int] - 0.5:
                    # Area-scaled damped cooling demand
                    q_cool_req = 0.90 * alpha_z * eff_c[zi_int]
                    d_tgt = float(np.clip(q_cool_req / max(g_full * (t_zones[zi_int] - t_sa_est), 1e-3), MIN_DAMPER, 1.0))
                    r_tgt = 0.0
                elif eff_h[zi_int] > 0.05 and hws_on != 0 and t_hw_eff > t_sa_est + 1.0:
                    # Area-scaled damped heating demand capped by exact 308.15 K discharge limit
                    q_net_req = 1.65 * alpha_z * eff_h[zi_int]
                    g_req = q_net_req / max(1.0, MAX_DISCHARGE_AIR_K - t_zones[zi_int])
                    g_safe = min(g_full, max(MIN_DAMPER * g_full, min(g_req, 0.95 * g_peak)))
                    d_tgt = float(np.clip(g_safe / g_full, MIN_DAMPER, 1.0))
                    q_rht_req = max(0.0, q_net_req + g_safe * max(0.0, t_zones[zi_int] - t_sa_est))
                    r_tgt = float(np.clip(q_rht_req / max(cw_max * (t_hw_eff - t_sa_est), 1e-3), 0.0, 1.0))
                elif (
                    hws_on != 0
                    and t_hw_eff > t_sa_est + 1.0
                    and t_sa_est < t_zones[zi_int] - 1.0
                    and t_zones[zi_int] < zlo[zi_int] + 0.5
                ):
                    # Temper minimum-damper cold air on near-band zones so sibling heating doesn't chill them
                    d_tgt = MIN_DAMPER
                    g_min = MIN_DAMPER * g_full
                    q_temper = g_min * max(0.0, zlo[zi_int] - t_sa_est)
                    r_tgt = float(np.clip(q_temper / max(cw_max * (t_hw_eff - t_sa_est), 1e-3), 0.0, 1.0))
                else:
                    d_tgt = MIN_DAMPER
                    r_tgt = 0.0

                # Smooth command transitions to eliminate period-4 lag oscillations
                s = self.cmd_smooth
                d_cmd = float(np.clip(s * self._prev_damper[zi_int] + (1.0 - s) * d_tgt, MIN_DAMPER, 1.0))
                r_cmd = float(np.clip(s * self._prev_reheat[zi_int] + (1.0 - s) * r_tgt, 0.0, 1.0))
                if r_tgt == 0.0 and eff_h[zi_int] <= 0.02:
                    r_cmd = 0.0
                self._prev_damper[zi_int] = d_cmd
                self._prev_reheat[zi_int] = r_cmd
                if r_cmd > 0.0:
                    any_reheat = True

                if z.act_damper_idx is not None:
                    continuous[z.act_damper_idx] = np.float32(p.damper_range.to_normalized(d_cmd))
                if z.act_reheat_idx is not None:
                    continuous[z.act_reheat_idx] = np.float32(p.reheat_range.to_normalized(r_cmd))

        if not any_reheat:
            hws_on = 0
            dp_cmd = p.water_dp_range.min_native
            t_hw_target = (min(348.0, p.water_temp_range.max_native) if t_out < 273.15 else 338.0) if upcoming_charge else p.water_temp_range.min_native

        if 0 <= p.water_discrete_idx < p.n_discrete:
            discrete[p.water_discrete_idx] = hws_on
        if p.water_temp_idx is not None:
            continuous[p.water_temp_idx] = np.float32(p.water_temp_range.to_normalized(t_hw_target))
        if p.water_pressure_idx is not None:
            continuous[p.water_pressure_idx] = np.float32(p.water_dp_range.to_normalized(dp_cmd))

        return {"continuous_action": continuous, "discrete_action": discrete}
