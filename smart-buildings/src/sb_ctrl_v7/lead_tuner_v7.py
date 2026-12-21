"""Version 7 (`v11`) hysteresis-latched, exact-arrival morning preconditioning.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from
`smart_buildings` or use any network/subprocess modules.
"""

from __future__ import annotations

import numpy as np

from sb_ctrl_v7.observer_v7 import ObserverV7, ObserverV7State


class MorningLeadTunerV7:
    """Self-tuning morning preconditioning with heating latch & smooth cold floor.

    Resolves all V6 preconditioning failure modes verified by the 7-LLM IMP:
      1. Exact 1-step-aligned arrival evaluation (`06:05` `st.t_air_obs` = true
         `06:00` scored arrival temp), eliminating `t_air_now` shrinkage bias.
      2. Heating-only outer + per-AHU hysteresis latch (preserving warm free
         night flush) with unconditional reset at comfort entry & anchored ramp.
      3. Smooth `C^0` area-scaled cold-start floor (`max_h = 8.0 h`), cold-snap
         scale floor, Monday/84h-holiday coupling, and Day-0 weekday transfer.
    """

    def __init__(
        self,
        *,
        n_zones: int,
        n_ahus: int,
        ahu_zone_indices: list[np.ndarray],
        morning_start_hour: float,
        evening_start_hour: float,
        per_ahu_lead_scale: bool = False,
        cold_lead_base_h: float = 0.0,
        cold_lead_h_per_k: float = 0.08,
        cold_lead_min_h: float = 0.50,
        cold_lead_max_h: float = 8.0,
        warm_lead_base_h: float = 0.20,
        warm_lead_h_per_k: float = 0.11,
        warm_lead_min_h: float = 0.50,
        warm_lead_max_h: float = 3.0,
        ramp_slack_steps: float = 3.0,
        late_tol_k: float = 0.25,
        slack_tol_k: float = 0.50,
        cold_lead_down_normal: float = 0.92,
        warm_lead_down_normal: float = 0.96,
        lead_down_slack: float = 0.90,
        cold_ahu_gate_k: float = 283.15,
        cold_base_margin_k: float = 0.06,
        warm_margin_low_k: float = 0.01,
        warm_sigma_low: float = 1.0,
        warm_margin_high_k: float = 0.03,
        warm_sigma_high: float = 1.5,
        max_margin_k: float = 0.45,
        eos_skip_steps: int = 1,
        setback_cold_k: float = 12.0,
        setback_warm_k: float = 10.0,
        sc_cold_floor: float = 0.50,
        phys_floor_scale: float = 1.0,
        cold_late_tol_k: float = 1.00,
        enable_polar_freeze_guard: bool = False,
    ) -> None:
        """Initialize `MorningLeadTunerV7`.

        Args:
            n_zones: Number of zones `V`.
            n_ahus: Number of AHUs `K`.
            ahu_zone_indices: List of zone index arrays per AHU.
            morning_start_hour: Scheduled comfort start hour.
            evening_start_hour: Scheduled comfort end hour.
            per_ahu_lead_scale: Maintain independent lead integrators per AHU.
            cold_lead_base_h: Cold/mild base lead hours.
            cold_lead_h_per_k: Cold/mild lead hours per Kelvin deficit.
            cold_lead_min_h: Minimum cold/mild lead hours.
            cold_lead_max_h: Maximum cold/mild lead hours (`8.0` h default).
            warm_lead_base_h: Warm base lead hours.
            warm_lead_h_per_k: Warm lead hours per Kelvin deficit.
            warm_lead_min_h: Minimum warm lead hours.
            warm_lead_max_h: Maximum warm lead hours.
            ramp_slack_steps: Arrival buffer steps inside preconditioning ramp.
            late_tol_k: Arrival lateness threshold (K) triggering lead increase.
            slack_tol_k: Arrival comfort slack threshold (K) for faster decay.
            cold_lead_down_normal: Cold/mild multiplicative lead decay on time.
            warm_lead_down_normal: Warm multiplicative lead decay on time.
            lead_down_slack: Multiplicative lead decay when arriving with slack.
            cold_ahu_gate_k: 24h OAT EMA below which cold per-AHU gating activates.
            cold_base_margin_k: Cold/mild comfort band interior margin (K).
            warm_margin_low_k: Warm heating-side base margin (K).
            warm_sigma_low: Warm heating-side noise-margin slope.
            warm_margin_high_k: Warm cooling-side base margin (K).
            warm_sigma_high: Warm cooling-side noise-margin slope.
            max_margin_k: Upper cap on per-zone comfort margin (K).
            eos_skip_steps: Number of 5-min steps before closing to release band.
            setback_cold_k: Unoccupied lower setback offset (K).
            setback_warm_k: Unoccupied upper setback offset (K).
            sc_cold_floor: Minimum effective cold lead scale during cool weather.
            phys_floor_scale: Multiplier on smooth `C^0` cold-start lead floor.
            enable_polar_freeze_guard: Optional polar setback floor (disabled).
        """
        self.n_zones = int(n_zones)
        self.n_ahus = int(n_ahus)
        self.ahu_zone_indices = ahu_zone_indices
        self.morning_start_hour = float(morning_start_hour)
        self.evening_start_hour = float(evening_start_hour)
        self.per_ahu_lead_scale = bool(per_ahu_lead_scale)

        self.cold_lead_base_h = float(cold_lead_base_h)
        self.cold_lead_h_per_k = float(cold_lead_h_per_k)
        self.cold_lead_min_h = float(cold_lead_min_h)
        self.cold_lead_max_h = float(cold_lead_max_h)
        self.warm_lead_base_h = float(warm_lead_base_h)
        self.warm_lead_h_per_k = float(warm_lead_h_per_k)
        self.warm_lead_min_h = float(warm_lead_min_h)
        self.warm_lead_max_h = float(warm_lead_max_h)

        self.ramp_slack_steps = float(ramp_slack_steps)
        self.late_tol_k = float(late_tol_k)
        self.slack_tol_k = float(slack_tol_k)
        self.cold_lead_down_normal = float(cold_lead_down_normal)
        self.warm_lead_down_normal = float(warm_lead_down_normal)
        self.lead_down_slack = float(lead_down_slack)
        self.cold_ahu_gate_k = float(cold_ahu_gate_k)

        self.cold_base_margin_k = float(cold_base_margin_k)
        self.warm_margin_low_k = float(warm_margin_low_k)
        self.warm_sigma_low = float(warm_sigma_low)
        self.warm_margin_high_k = float(warm_margin_high_k)
        self.warm_sigma_high = float(warm_sigma_high)
        self.max_margin_k = float(max_margin_k)

        self.eos_skip_steps = int(eos_skip_steps)
        self.setback_cold_k = float(setback_cold_k)
        self.setback_warm_k = float(setback_warm_k)
        self.sc_cold_floor = float(sc_cold_floor)
        self.phys_floor_scale = float(phys_floor_scale)
        self.cold_late_tol_k = float(cold_late_tol_k)
        self.enable_polar_freeze_guard = bool(enable_polar_freeze_guard)
        self.reset()

    def reset(self) -> None:
        """Reset weekday/Monday lead scales, preheat latches, & soak timers."""
        n_k = max(1, self.n_ahus)
        self.lead_scales = np.ones(2, dtype=np.float64)
        self.ahu_lead_scales = np.ones((2, n_k), dtype=np.float64)
        self.lead_class: int = 0
        self.lead_saturated: bool = False
        self.ahu_lead_sat = np.zeros(n_k, dtype=bool)
        self.morning_checked: bool = True
        self.ahu_preheat_latched = np.zeros(n_k, dtype=bool)
        self.ramp_t0 = np.full(max(1, self.n_zones), 290.0, dtype=np.float64)
        self.ramp_w0 = np.ones(n_k, dtype=np.float64)
        self._prev_wait: float = 24.0
        self.unocc_off_hours: float = 0.0
        self._day0_transferred: bool = False

    def _lead_class_for(self, cont_hour: float, dow: int, morning_start: float) -> int:
        """Return `1` for post-weekend Monday or `>= 36 h` holiday soak, else `0`."""
        is_post_wknd = (
            (dow == 6)
            or (dow == 0 and cont_hour < morning_start)
            or (self.unocc_off_hours >= 36.0)
        )
        return 1 if is_post_wknd else 0

    def _update_arrival_scales(
        self,
        t_obs: np.ndarray,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
        is_warm: bool,
    ) -> None:
        """Update morning lead scale(s) from exact first-scored arrival obs."""
        down_norm = (
            self.warm_lead_down_normal if is_warm else self.cold_lead_down_normal
        )
        tol_k = self.late_tol_k if is_warm else self.cold_late_tol_k
        lc = self.lead_class
        if self.per_ahu_lead_scale and self.n_ahus > 0:
            for k, z_idx in enumerate(self.ahu_zone_indices):
                if z_idx.size == 0:
                    continue
                eg = t_obs[z_idx]
                if is_warm:
                    late = float(
                        np.max(np.maximum(zlo_c[z_idx] - eg, eg - zhi_c[z_idx]))
                    )
                else:
                    late = float(np.max(np.maximum(zlo_c[z_idx] - eg, 0.0)))
                slack = float(
                    np.min(np.minimum(eg - zlo_c[z_idx], zhi_c[z_idx] - eg))
                )
                sc = float(self.ahu_lead_scales[lc, k])
                if late > tol_k:
                    if not self.ahu_lead_sat[k]:
                        mult = float(
                            np.clip(1.0 + 0.30 * max(late - 0.50, 0.50), 1.20, 2.20)
                        )
                        sc *= mult
                else:
                    sc *= (
                        self.lead_down_slack
                        if slack > self.slack_tol_k
                        else down_norm
                    )
                self.ahu_lead_scales[lc, k] = float(np.clip(sc, 0.50, 4.0))

            self.ahu_lead_scales[1] = np.maximum(
                self.ahu_lead_scales[1], self.ahu_lead_scales[0]
            )
            self.lead_scales[0] = float(np.max(self.ahu_lead_scales[0]))
            self.lead_scales[1] = float(np.max(self.ahu_lead_scales[1]))
        else:
            if is_warm:
                late = float(np.max(np.maximum(zlo_c - t_obs, t_obs - zhi_c)))
            else:
                late = float(np.max(np.maximum(zlo_c - t_obs, 0.0)))
            slack = float(np.min(np.minimum(t_obs - zlo_c, zhi_c - t_obs)))
            sc = float(self.lead_scales[lc])
            if late > tol_k:
                if not self.lead_saturated:
                    mult = float(
                        np.clip(1.0 + 0.30 * max(late - 0.50, 0.50), 1.20, 2.20)
                    )
                    sc *= mult
            else:
                sc *= (
                    self.lead_down_slack if slack > self.slack_tol_k else down_norm
                )
            self.lead_scales[lc] = float(np.clip(sc, 0.50, 4.0))
            self.lead_scales[1] = max(
                float(self.lead_scales[1]), float(self.lead_scales[0])
            )
        self.morning_checked = True

    def compute_targets(
        self,
        *,
        st: ObserverV7State,
        observer: ObserverV7,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Compute per-zone target bands `(low, high)` and per-AHU engagement.

        Args:
            st: Current `ObserverV7State`.
            observer: Parent `ObserverV7` (for diurnal OAT lead factor).
            zlo_c: Per-zone comfort lower bounds (K).
            zhi_c: Per-zone comfort upper bounds (K).

        Returns:
            Tuple `(low, high, ahu_engaged, is_active_occ)` where `low`/`high`
            have shape `(V,)`, `ahu_engaged` is a bool mask of shape `(K,)`,
            and `is_active_occ` indicates active occupied comfort mode.
        """
        n_v = self.n_zones
        n_k = self.n_ahus
        idle_lo = zlo_c - self.setback_cold_k
        idle_hi = zhi_c + self.setback_warm_k
        all_off = np.zeros(n_k, dtype=bool)
        if n_v == 0 or n_k == 0:
            return idle_lo, idle_hi, all_off, False

        if st.is_warm_regime:
            m_lo = np.clip(
                self.warm_margin_low_k + self.warm_sigma_low * st.sigma_noise,
                self.warm_margin_low_k,
                self.max_margin_k,
            )
            m_hi = np.clip(
                self.warm_margin_high_k + self.warm_sigma_high * st.sigma_noise,
                self.warm_margin_high_k,
                self.max_margin_k,
            )
        else:
            m_lo = np.full(n_v, self.cold_base_margin_k, dtype=np.float64)
            m_hi = np.full(n_v, self.cold_base_margin_k, dtype=np.float64)

        c_lo = zlo_c + m_lo
        c_hi = zhi_c - m_hi

        if st.cm_now:
            # Unconditional preheat latch reset upon comfort entry (safe for >=16h)
            self.ahu_preheat_latched[:] = False
            self._prev_wait = 24.0

            elapsed = (st.cont_hour - self.morning_start_hour) % 24.0
            if elapsed > 23.5:
                elapsed = 0.0
            if (
                (not self.morning_checked)
                and (0.06 <= elapsed < 0.50)
                and (not st.is_empty_confirmed)
                and (st.step >= 2)
            ):
                self._update_arrival_scales(
                    st.t_air_obs, zlo_c, zhi_c, st.is_warm_regime
                )

            if st.is_empty_confirmed:
                self.unocc_off_hours += 1.0 / 12.0
                return idle_lo, idle_hi, all_off, False

            self.unocc_off_hours = 0.0
            rem_h = (self.evening_start_hour - st.cont_hour) % 24.0
            if (
                self.eos_skip_steps > 0
                and rem_h <= (self.eos_skip_steps / 12.0 + 1e-3)
            ):
                return idle_lo, idle_hi, all_off, False

            return c_lo, c_hi, np.ones(n_k, dtype=bool), True

        # Unoccupied: accumulate soak timer and compute smooth preheat leads
        self.unocc_off_hours += 1.0 / 12.0
        wait = st.hours_to_start
        cold_override = (not st.is_warm_regime) or (st.t_out_mean < 272.15)
        use_warm = st.is_warm_regime and (not cold_override)

        f_fc = (
            1.0
            if use_warm
            else observer.forecast_lead_factor(st.t_out_mean, st.cont_hour, wait)
        )
        lc = self._lead_class_for(st.cont_hour, st.dow, self.morning_start_hour)

        base_h = self.warm_lead_base_h if use_warm else self.cold_lead_base_h
        h_per_k = self.warm_lead_h_per_k if use_warm else self.cold_lead_h_per_k
        min_h = self.warm_lead_min_h if use_warm else self.cold_lead_min_h
        max_h = self.warm_lead_max_h if use_warm else self.cold_lead_max_h

        # Reset stale latches on window rollover, far wait, or warm mode
        if (
            use_warm
            or (wait > max_h + 0.5)
            or (wait > self._prev_wait + 0.25)
        ):
            self.ahu_preheat_latched[:] = False
        self._prev_wait = wait

        t_est = st.t_air_now
        t_eff = np.minimum(st.t_air_now, st.t_mass_now)
        cold_gate = float(np.clip((263.15 - st.t_out_mean) / 8.0, 0.0, 1.0))
        cold_sev = float(np.clip((273.15 - st.t_out_mean) / 35.0, 0.0, 1.0))
        sc_floor = (
            self.sc_cold_floor if st.t_out_ema_24h < 278.15 else 0.50
        )

        ahu_leads = np.zeros(n_k, dtype=np.float64)
        ahu_raw = np.zeros(n_k, dtype=np.float64)
        ahu_heat_gap = np.zeros(n_k, dtype=np.float64)
        for k, z_idx in enumerate(self.ahu_zone_indices):
            if z_idx.size == 0:
                continue
            h_gap_z = np.maximum(c_lo[z_idx] - t_est[z_idx], 0.0)
            c_gap_z = np.maximum(t_est[z_idx] - c_hi[z_idx], 0.0)
            ahu_heat_gap[k] = float(np.max(h_gap_z))
            g_gap = float(np.max(np.maximum(h_gap_z, c_gap_z)))

            sc_raw = (
                float(self.ahu_lead_scales[lc, k])
                if self.per_ahu_lead_scale
                else float(self.lead_scales[lc])
            )
            sc = sc_raw if use_warm else max(sc_raw, sc_floor)
            raw_l = (base_h + h_per_k * max(g_gap, 0.0)) * sc * f_fc

            if cold_gate > 0.0:
                gap_eff_z = np.maximum(c_lo[z_idx] - t_eff[z_idx], 0.0)
                gap_gate_z = np.clip((gap_eff_z - 14.0) / 5.0, 0.0, 1.0)
                if st.has_floor_plan:
                    kappa_z = np.clip(st.area_m2[z_idx] / 180.0, 0.70, 1.45)
                else:
                    kappa_z = 1.0
                phys_z = (
                    self.phys_floor_scale
                    * cold_gate
                    * gap_gate_z
                    * kappa_z
                    * (0.075 + 0.115 * cold_sev)
                    * gap_eff_z
                )
                raw_l = max(raw_l, float(np.max(phys_z)))

            ahu_raw[k] = raw_l
            ahu_leads[k] = float(np.clip(raw_l, min_h, max_h))

            # Arm heating-only latch on deep-cold preheat (preserves night flush)
            if (
                (not use_warm)
                and (st.t_out_mean < 268.15)
                and (not self.ahu_preheat_latched[k])
                and (wait <= ahu_leads[k])
                and (ahu_heat_gap[k] > 3.0)
            ):
                self.ahu_preheat_latched[k] = True
                self.ramp_t0[z_idx] = t_est[z_idx]
                self.ramp_w0[k] = max(wait, 1.0 / 12.0)

        global_lead = float(np.max(ahu_leads)) if n_k > 0 else 0.0
        any_latched = bool(np.any(self.ahu_preheat_latched[:n_k]))
        if (wait <= global_lead) or any_latched:
            if self.morning_checked:
                self.lead_class = lc
                self.lead_saturated = False
                self.ahu_lead_sat[:] = False
            self.morning_checked = False
            self.lead_saturated = self.lead_saturated or bool(
                np.any(ahu_raw >= max_h - 1e-6)
            )
            self.ahu_lead_sat[:n_k] |= ahu_raw >= (max_h - 1e-6)

            steps_left = max(1.0, wait * 12.0 - self.ramp_slack_steps)
            low = np.minimum(
                np.where(
                    t_est < c_lo, t_est + (c_lo - t_est) / steps_left, c_lo
                ),
                c_lo,
            )
            high = np.maximum(
                np.where(
                    t_est > c_hi, t_est - (t_est - c_hi) / steps_left, c_hi
                ),
                c_hi,
            )

            use_per_ahu_gate = self.per_ahu_lead_scale or (
                (not use_warm) and (st.t_out_ema_24h < self.cold_ahu_gate_k)
            )
            if use_per_ahu_gate:
                engaged = np.ones(n_k, dtype=bool)
                for k, z_idx in enumerate(self.ahu_zone_indices):
                    if z_idx.size == 0:
                        continue
                    if (wait > ahu_leads[k]) and (not self.ahu_preheat_latched[k]):
                        low[z_idx] = idle_lo[z_idx]
                        high[z_idx] = idle_hi[z_idx]
                        engaged[k] = False
                return low, high, engaged, False
            return low, high, np.ones(n_k, dtype=bool), False

        if self.enable_polar_freeze_guard and st.t_out_mean < 255.15:
            floor_z = zlo_c - 15.0
            breach_k = np.zeros(n_k, dtype=bool)
            for k, z_idx in enumerate(self.ahu_zone_indices):
                if z_idx.size > 0 and float(np.min(t_est[z_idx])) < float(
                    np.min(floor_z[z_idx])
                ):
                    breach_k[k] = True
            if np.any(breach_k):
                lo_fg = idle_lo.copy()
                for k, z_idx in enumerate(self.ahu_zone_indices):
                    if breach_k[k] and z_idx.size > 0:
                        lo_fg[z_idx] = floor_z[z_idx]
                return lo_fg, idle_hi, breach_k, False

        return idle_lo, idle_hi, all_off, False
