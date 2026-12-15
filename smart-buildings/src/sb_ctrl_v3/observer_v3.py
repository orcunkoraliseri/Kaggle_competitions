"""Version 3 explicit-load ObserverV3, 1/V safe holiday gate, & h6 Graph-2R2C gate.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`
or use any network/subprocess modules.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from sb_ctrl.observer import (
    BETA_BANK,
    TAU_BANK_H,
    compute_hvac_terms_vec,
)
from sb_ctrl.observer_v2 import (
    OAT_HIST_LEN,
    CalibratedObserverV2,
    ObserverStateV2,
)
from sb_ctrl.topology import BuildingTopologyParser
from sb_ctrl_v3.graph_priors import extract_wall_adjacency_and_priors

H6_WINDOW = 6


@dataclass
class ObserverStateV3(ObserverStateV2):
    """Extended observer state with V3 Graph-2R2C, explicit load, & holiday."""

    w_wall_norm: np.ndarray
    g_wall_eff: np.ndarray
    use_graph_multistep: bool
    q_occ_ema: np.ndarray
    q_unocc_ema: np.ndarray
    stage1_holiday: bool


class CalibratedObserverV3(CalibratedObserverV2):
    """V3 observer adding explicit UA+q_int, h6 Graph gate, & 1/V holiday."""

    def __init__(
        self,
        parser: BuildingTopologyParser,
        *,
        building_meta_data: Mapping[str, Any] | None = None,
        default_tau_h: float = 4.0,
        enable_explicit_load_decomp: bool = False,
        enable_safe_holiday_v3: bool = False,
        enable_qcm_ff: bool = False,
        qcm_ff_warm_gain: float = 0.85,
        qcm_ff_cold_gain: float = 0.0,
        l1_decomp_cold_safe: bool = False,
        need_graph_priors: bool | None = None,
    ) -> None:
        """Initialize V3 observer with optional explicit decomp & safe holiday gate.

        Args:
            parser: Dynamically parsed building topology object.
            building_meta_data: Optional metadata dictionary containing floor plans.
            default_tau_h: Initial slab time-constant prior in hours.
            enable_explicit_load_decomp: Enable explicit UA + q_int + h6 graph gate.
            enable_safe_holiday_v3: Enable 1/V Two-Stage holiday filter.
            enable_qcm_ff: Enable transition-measured internal-gain feed-forward.
            qcm_ff_warm_gain: Feed-forward gain on warm/cooling cm_now transitions.
            qcm_ff_cold_gain: Feed-forward gain on cold heating cm_now transitions.
            l1_decomp_cold_safe: Gate positive q_cm jump off during cold heating.
            need_graph_priors: Extract floor-plan wall-adjacency priors when True;
                defaults to `enable_explicit_load_decomp`.
        """
        self.enable_explicit_load_decomp = bool(enable_explicit_load_decomp)
        self.enable_safe_holiday_v3 = bool(enable_safe_holiday_v3)
        self.enable_qcm_ff = bool(enable_qcm_ff)
        self.qcm_ff_warm_gain = float(qcm_ff_warm_gain)
        self.qcm_ff_cold_gain = float(qcm_ff_cold_gain)
        self.l1_decomp_cold_safe = bool(l1_decomp_cold_safe)
        use_graph = (
            self.enable_explicit_load_decomp
            if need_graph_priors is None
            else bool(need_graph_priors)
        )
        if use_graph:
            fp = building_meta_data.get("floor_plan") if building_meta_data else None
            zm = building_meta_data.get("zone_map") if building_meta_data else None
            room_names = [z.room_id for z in parser.zones]
            w_norm, has_nbr, graph_ok = extract_wall_adjacency_and_priors(
                fp, zm, room_names
            )
            self._w_wall_norm = w_norm
            self._has_nbr = has_nbr
            self._graph_matched = graph_ok
        else:
            n_z = len(parser.zones)
            self._w_wall_norm = np.zeros((n_z, n_z), dtype=np.float64)
            self._has_nbr = np.zeros(n_z, dtype=bool)
            self._graph_matched = False
        super().__init__(parser, default_tau_h=default_tau_h)

    def reset(self) -> None:
        """Reset V2 and V3 internal filter buffers cleanly for a new episode."""
        super().reset()
        n_z = self.n_zones
        self._q_occ_ema = np.zeros(n_z, dtype=np.float64)
        self._q_unocc_ema = np.zeros(n_z, dtype=np.float64)
        self._q_res = np.zeros(n_z, dtype=np.float64)
        self._last_q_cm_used = np.zeros(n_z, dtype=np.float64)
        self._prev_cm_now = False
        self._last_t_out_step = 290.0

        self._qcm_ff_prev_cm: bool | None = None
        self._qcm_ff_step = np.zeros(n_z, dtype=np.float64)
        self._qcm_ff_applied = np.zeros(n_z, dtype=np.float64)
        self._qcm_ff_pending_dq = np.zeros(n_z, dtype=np.float64)
        self._qcm_ff_has_pending = False
        self._qcm_ff_before_on = np.zeros(n_z, dtype=np.float64)
        self._qcm_ff_before_off = np.zeros(n_z, dtype=np.float64)
        self._qcm_ff_tout_on = 290.0
        self._qcm_ff_tout_off = 290.0
        self._qcm_ff_steps_on = -1
        self._qcm_ff_steps_off = -1

        self._g_wall_est = np.zeros(n_z, dtype=np.float64)
        self._ema_h6_dec = 0.25
        self._ema_h6_graph = 0.25
        self._use_graph_multistep = False

        buf = H6_WINDOW + 1
        self._h6_ta = np.full((buf, n_z), 294.0, dtype=np.float64)
        self._h6_tm = np.full((buf, n_z), 294.0, dtype=np.float64)
        self._h6_qh = np.zeros((buf, n_z), dtype=np.float64)
        self._h6_to = np.full(buf, 290.0, dtype=np.float64)
        self._h6_cm = np.zeros(buf, dtype=bool)
        self._h6_ptr = 0
        self._h6_count = 0

        self._latest_first_arrival_seen: float | None = None
        self._stage1_holiday = False

    def _wrap_v2_state(self, st2: ObserverStateV2) -> ObserverStateV3:
        """Promote an `ObserverStateV2` snapshot into `ObserverStateV3`."""
        g_eff = (
            self._g_wall_est
            if (self.enable_explicit_load_decomp and self._use_graph_multistep)
            else np.zeros(self.n_zones, dtype=np.float64)
        )
        return ObserverStateV3(
            step=st2.step,
            t_air_now=st2.t_air_now,
            t_mass_now=st2.t_mass_now,
            t_free_next=st2.t_free_next,
            alpha=st2.alpha,
            g_mass=st2.g_mass,
            q_load=st2.q_load,
            kappa=st2.kappa,
            q_max=st2.q_max,
            ahu_max_flow=st2.ahu_max_flow,
            t_out=st2.t_out,
            t_hw_obs=st2.t_hw_obs,
            is_holiday=st2.is_holiday,
            all_departed=st2.all_departed,
            last_innov_mae=st2.last_innov_mae,
            tau_est_h=st2.tau_est_h,
            ua_est=st2.ua_est,
            is_ashp=st2.is_ashp,
            beta_eff=st2.beta_eff,
            g_mass_raw=st2.g_mass_raw,
            c_mass_est=st2.c_mass_est,
            q_int_est=st2.q_int_est,
            sigma_innov=st2.sigma_innov,
            t_out_forecast_12h=st2.t_out_forecast_12h,
            p_holiday=st2.p_holiday,
            is_holiday_full=st2.is_holiday_full,
            all_departed_full=st2.all_departed_full,
            occ_sensor_verified=st2.occ_sensor_verified,
            n_tot_est=st2.n_tot_est,
            max_occ_today=st2.max_occ_today,
            num_occ_est=st2.num_occ_est,
            w_wall_norm=self._w_wall_norm,
            g_wall_eff=g_eff,
            use_graph_multistep=bool(
                self.enable_explicit_load_decomp and self._use_graph_multistep
            ),
            q_occ_ema=self._q_occ_ema.copy(),
            q_unocc_ema=self._q_unocc_ema.copy(),
            stage1_holiday=bool(self._stage1_holiday),
        )

    def _update_bayesian_occupancy(
        self, cont_hour: float, dow: int, cm_now: bool, num_occ: float
    ) -> tuple[float, bool, bool, bool, bool, float, float]:
        """Update occupancy state with inverse-V safe Two-Stage holiday filtering."""
        if not self.enable_safe_holiday_v3:
            self._stage1_holiday = False
            return super()._update_bayesian_occupancy(cont_hour, dow, cm_now, num_occ)

        raw_occ = float(num_occ) if math.isfinite(num_occ) else 0.0
        if self.step == 0:
            if not cm_now:
                self._occ_zero = raw_occ
                self._occ_zero_seen_unocc = True
            else:
                self._occ_zero = min(0.0, raw_occ)
                self._occ_zero_seen_unocc = False
        else:
            if not cm_now:
                if (not self._occ_zero_seen_unocc) or (raw_occ < self._occ_zero):
                    self._occ_zero = raw_occ
                self._occ_zero_seen_unocc = True
            elif raw_occ < self._occ_zero:
                self._occ_zero = raw_occ

        z0 = self._occ_zero
        occ_margin = 1e-4 * max(1.0, abs(z0))
        is_occ_present = bool(
            self._occ_zero_seen_unocc and (raw_occ > z0 + occ_margin)
        )
        occ_delta_raw = max(0.0, raw_occ - z0) if is_occ_present else 0.0

        if dow != self._last_dow or (cont_hour < 4.0 and self._last_hour > 20.0):
            if self._occ_seen_today:
                self._workdays_seen += 1
            self._max_occ_today = 0.0
            self._occ_seen_today = False
            self._empty_steps_since_arr_start = 0

        self._last_dow = dow
        self._last_hour = cont_hour

        if is_occ_present:
            if (not self._occ_seen_today) and dow < 5:
                if self._latest_first_arrival_seen is None:
                    self._latest_first_arrival_seen = float(cont_hour)
                else:
                    self._latest_first_arrival_seen = max(
                        self._latest_first_arrival_seen, float(cont_hour)
                    )
            self._occ_seen_today = True
            self._max_occ_today = max(self._max_occ_today, occ_delta_raw)
            self._max_occ_episode = max(self._max_occ_episode, occ_delta_raw)
            self._occ_sensor_verified = True
            if dow < 5 and (
                self._earliest_arrival_seen is None
                or cont_hour < self._earliest_arrival_seen
            ):
                self._earliest_arrival_seen = float(cont_hour)

        ms = float(self.p.morning_start_hour)
        es = float(self.p.evening_start_hour)
        n_tot_est = float(max(8, self.n_zones))

        depart_check_h = max(ms + 7.0, es - 6.0)
        if (
            self._earliest_arrival_seen is not None
            and self._earliest_arrival_seen > ms + 1.0
        ):
            depart_check_h = max(depart_check_h, self._earliest_arrival_seen + 6.0)

        all_departed = (
            self._occ_zero_seen_unocc
            and (cont_hour >= depart_check_h)
            and self._occ_seen_today
            and (not is_occ_present)
        )
        all_departed_full = all_departed and self._occ_sensor_verified

        p_arr = 1.0 / 48.0
        n_v = max(1, self.n_zones)
        m_est = (
            max(2.0, 0.70 * n_v) if self._workdays_seen >= 2 else max(2.0, 0.35 * n_v)
        )
        n_stage1 = max(6, math.ceil(5.5 / (p_arr * m_est)))
        n_stage2 = max(n_stage1 + 6, math.ceil(9.5 / (p_arr * m_est)))

        stage1_hol = False
        is_holiday_full = False
        p_holiday = 0.0

        if not cm_now or dow >= 5 or self._occ_seen_today or is_occ_present:
            self._empty_steps_since_arr_start = 0
        else:
            if (
                self._occ_sensor_verified
                and self._workdays_seen >= 2
                and self._earliest_arrival_seen is not None
            ):
                arr_gate_h = max(ms + 0.15, self._earliest_arrival_seen + 0.15)
            else:
                arr_gate_h = ms + 2.00

            if cont_hour >= arr_gate_h:
                self._empty_steps_since_arr_start += 1
            else:
                self._empty_steps_since_arr_start = 0

            empty_st = self._empty_steps_since_arr_start
            if self._occ_sensor_verified and self._workdays_seen >= 2:
                if empty_st >= n_stage1:
                    stage1_hol = True
                    p_holiday = 0.95
                latest_first = (
                    self._latest_first_arrival_seen
                    if self._latest_first_arrival_seen is not None
                    else ms + 1.0
                )
                late_gate_h = max(ms + 1.5, latest_first + 1.0)
                if empty_st >= n_stage2 and cont_hour >= late_gate_h:
                    is_holiday_full = True
                    p_holiday = 1.0
            elif self._occ_sensor_verified and self._workdays_seen >= 1:
                if empty_st >= n_stage1:
                    stage1_hol = True
                    p_holiday = 0.92

        self._stage1_holiday = stage1_hol
        is_holiday = stage1_hol or is_holiday_full
        num_occ_est = 1.0 if is_occ_present else 0.0
        return (
            p_holiday,
            is_holiday,
            is_holiday_full,
            all_departed,
            all_departed_full,
            num_occ_est,
            n_tot_est,
        )

    def _push_h6_and_eval_graph(
        self,
        *,
        y_obs: np.ndarray,
        t_mass_at_y: np.ndarray,
        q_hvac: np.ndarray,
        t_out: float,
        cm_now: bool,
    ) -> None:
        """Track 6-step replay to adapt `g_wall_est` and gate `use_graph_multistep`."""
        if self.n_zones == 0 or not self._graph_matched:
            return
        buf = H6_WINDOW + 1
        ptr = self._h6_ptr
        self._h6_ta[ptr] = y_obs
        self._h6_tm[ptr] = t_mass_at_y
        self._h6_qh[ptr] = q_hvac
        self._h6_to[ptr] = t_out
        self._h6_cm[ptr] = cm_now
        self._h6_ptr = (ptr + 1) % buf
        self._h6_count = min(buf, self._h6_count + 1)

        if self._h6_count < buf or (self.step % H6_WINDOW != 0):
            return

        # Slot `_h6_ptr` is the oldest state (6 steps prior).
        idx0 = self._h6_ptr
        ta_d = self._h6_ta[idx0].copy()
        tm_d = self._h6_tm[idx0].copy()
        ta_g = ta_d.copy()
        tm_g = tm_d.copy()
        beta = float(self.beta_fast)
        denom_d = np.maximum(self.alpha + self.g_mass + self.ua_est, 1e-6)
        w_norm = self._w_wall_norm
        gw = self._g_wall_est
        last_grad = np.zeros(self.n_zones, dtype=np.float64)

        for off in range(1, H6_WINDOW + 1):
            idx_k = (idx0 + off) % buf
            to_k = float(self._h6_to[idx_k])
            qh_k = self._h6_qh[idx_k]
            q_cm_k = (
                self._q_occ_ema if bool(self._h6_cm[idx_k]) else self._q_unocc_ema
            )
            base_k = self.ua_est * to_k + q_cm_k + self._q_res + qh_k

            ta_d = (self.alpha * ta_d + self.g_mass * tm_d + base_k) / denom_d
            tm_d = (1.0 - beta) * tm_d + beta * ta_d

            grad_w = (w_norm @ ta_g) - ta_g
            last_grad = grad_w
            ta_g = (
                self.alpha * ta_g
                + self.g_mass * tm_g
                + gw * grad_w
                + base_k
            ) / denom_d
            tm_g = (1.0 - beta) * tm_g + beta * ta_g

        rmse_dec = float(np.sqrt(np.mean((y_obs - ta_d) ** 2)))
        rmse_graph = float(np.sqrt(np.mean((y_obs - ta_g) ** 2)))
        self._ema_h6_dec = 0.92 * self._ema_h6_dec + 0.08 * min(5.0, rmse_dec)
        self._ema_h6_graph = 0.92 * self._ema_h6_graph + 0.08 * min(5.0, rmse_graph)

        err_g = np.clip(y_obs - ta_g, -2.0, 2.0)
        upd = self._has_nbr & (np.abs(last_grad) > 0.3)
        if np.any(upd):
            step_gw = 0.05 * self.alpha * (err_g * last_grad) / np.maximum(
                last_grad * last_grad, 1.0
            )
            gw_next = np.where(upd, gw + step_gw, gw)
            self._g_wall_est = np.where(
                self._has_nbr,
                np.clip(gw_next, 0.0, 0.8 * self.alpha),
                0.0,
            )

        self._use_graph_multistep = bool(
            self._graph_matched
            and self.step >= 144
            and (self._ema_h6_graph < 0.97 * self._ema_h6_dec)
        )

    def _apply_qcm_feedforward(
        self, st2: ObserverStateV2, cm_now: bool
    ) -> None:
        """Apply 1-step-delay-aligned cm_now internal-gain step feed-forward.

        Args:
            st2: Mutated in-place V2 observer state for the current step.
            cm_now: True when inside the scheduled occupied comfort window.
        """
        if self._qcm_ff_has_pending:
            self.q_load = np.clip(
                self.q_load + self._qcm_ff_pending_dq, -30000.0, 30000.0
            )
            self._qcm_ff_has_pending = False
            self._qcm_ff_pending_dq[:] = 0.0
            st2.q_load = self.q_load
            st2.t_free_next = (
                st2.alpha * st2.t_air_now
                + st2.g_mass * st2.t_mass_now
                + self.q_load
            ) / np.maximum(st2.alpha + st2.g_mass, 1e-6)

        prev_cm = self._qcm_ff_prev_cm
        if prev_cm is not None:
            if self._qcm_ff_steps_on >= 0:
                self._qcm_ff_steps_on += 1
                if self._qcm_ff_steps_on == 12:
                    if (not st2.is_holiday) and (
                        abs(st2.t_out - self._qcm_ff_tout_on) < 5.0
                    ):
                        d_on = np.clip(
                            self.q_load - self._qcm_ff_before_on, 0.0, 4000.0
                        )
                        w = 0.50 if float(np.max(self._qcm_ff_step)) < 1.0 else 0.30
                        self._qcm_ff_step = (1.0 - w) * self._qcm_ff_step + w * d_on
                    self._qcm_ff_steps_on = -1
            if self._qcm_ff_steps_off >= 0:
                self._qcm_ff_steps_off += 1
                if self._qcm_ff_steps_off == 12:
                    if (not st2.is_holiday) and (
                        abs(st2.t_out - self._qcm_ff_tout_off) < 5.0
                    ):
                        d_off = np.clip(
                            self._qcm_ff_before_off - self.q_load, 0.0, 4000.0
                        )
                        w = 0.50 if float(np.max(self._qcm_ff_step)) < 1.0 else 0.30
                        self._qcm_ff_step = (
                            (1.0 - w) * self._qcm_ff_step + w * d_off
                        )
                    self._qcm_ff_steps_off = -1

            if (not prev_cm) and cm_now:
                self._qcm_ff_before_on = self.q_load.copy()
                self._qcm_ff_tout_on = float(st2.t_out)
                self._qcm_ff_steps_on = 0
                c_lo, _ = self.p.comfort_temp_window
                is_warm = (st2.t_air_now > (c_lo + 0.6)) | (st2.t_out > 288.15)
                g_vec = np.where(
                    is_warm, self.qcm_ff_warm_gain, self.qcm_ff_cold_gain
                )
                dq = g_vec * self._qcm_ff_step
                self._qcm_ff_applied = dq.copy()
                self._qcm_ff_pending_dq = dq.copy()
                self._qcm_ff_has_pending = True
                q_eff = np.clip(self.q_load + dq, -30000.0, 30000.0)
                st2.q_load = q_eff
                st2.t_free_next = (
                    st2.alpha * st2.t_air_now
                    + st2.g_mass * st2.t_mass_now
                    + q_eff
                ) / np.maximum(st2.alpha + st2.g_mass, 1e-6)
            elif prev_cm and (not cm_now):
                self._qcm_ff_before_off = self.q_load.copy()
                self._qcm_ff_tout_off = float(st2.t_out)
                self._qcm_ff_steps_off = 0
                dq_off = -self._qcm_ff_applied
                self._qcm_ff_applied[:] = 0.0
                self._qcm_ff_pending_dq = dq_off.copy()
                self._qcm_ff_has_pending = True
                q_eff = np.clip(self.q_load + dq_off, -30000.0, 30000.0)
                st2.q_load = q_eff
                st2.t_free_next = (
                    st2.alpha * st2.t_air_now
                    + st2.g_mass * st2.t_mass_now
                    + q_eff
                ) / np.maximum(st2.alpha + st2.g_mass, 1e-6)
        self._qcm_ff_prev_cm = bool(cm_now)

    def update(
        self,
        s_obs: np.ndarray,
        cont_hour: float,
        dow: int,
        cm_now: bool,
        num_occ: float,
    ) -> ObserverStateV3:
        """Assimilate delayed observation and produce V3 nowcast state."""
        if not self.enable_explicit_load_decomp:
            st2 = super().update(s_obs, cont_hour, dow, cm_now, num_occ)
            if self.enable_qcm_ff and self.n_zones > 0:
                self._apply_qcm_feedforward(st2, bool(cm_now))
            return self._wrap_v2_state(st2)

        y_obs, q_max = self._read_zones_obs(s_obs)
        if not self._flow_cap_initialized:
            if self.n_zones > 0 and self.n_ahus > 0:
                q_sum_ahu = np.bincount(
                    self.z_ahu_idx, weights=q_max, minlength=self.n_ahus
                )
                self.ahu_max_flow_est = np.maximum(8.67, 0.75 * q_sum_ahu)
            self._flow_cap_initialized = True

        if self._oat_obs.size > 0:
            oat_vals = (
                s_obs[self._oat_obs].astype(np.float64) * self._oat_std
                + self._oat_mean
            )
            t_out = float(np.mean(np.clip(oat_vals, 200.0, 340.0)))
            self._last_t_out = t_out
        else:
            t_out = self._last_t_out

        hw_raw = self.p.denorm(s_obs, self.p.obs_hws_temp_idx, 330.0)
        t_hw_obs = float(
            np.clip(hw_raw if math.isfinite(hw_raw) else 330.0, 250.0, 360.0)
        )

        (
            p_holiday,
            is_holiday,
            is_holiday_full,
            all_departed,
            all_departed_full,
            num_occ_est,
            n_tot_est,
        ) = self._update_bayesian_occupancy(cont_hour, dow, cm_now, num_occ)
        t_out_forecast_12h = self._update_oat_forecast(t_out)

        beta_col = BETA_BANK[:, None]
        g_eff_bank = (1.0 - beta_col) * (self.kappa * self._slab_g_raw * 2.0)[None, :]

        if self.step == 0 or self._prev1 is None:
            self.t_air_prev = y_obs.copy()
            self._tm_bank[:] = y_obs[None, :]
            self._qb_bank[:] = 0.0
            self.t_mass_prev = y_obs.copy()
            self._q_res = -self.ua_est * (t_out - y_obs)
            self.q_load = np.zeros(self.n_zones, dtype=np.float64)
            t_air_now = y_obs.copy()
            t_mass_now = y_obs.copy()
            self._last_innov_mae = 0.0
        elif self.step == 1 or self._prev2 is None:
            self._refresh_prev1_from_obs(s_obs)
            self.t_air_prev = y_obs.copy()
            g_1, t_sa_1, q_rht_1, _ = compute_hvac_terms_vec(
                ahu_on=self._prev1.ahu_on,
                t_sa_by_ahu=self._prev1.t_sa,
                p_ahu=self._prev1.p_ahu,
                hws_on=self._prev1.hws_on,
                t_hw=self._prev1.t_hw,
                dp_bar=self._prev1.dp_bar,
                damper=self._prev1.damper,
                reheat=self._prev1.reheat,
                q_max=self._prev1.q_max,
                ahu_max_flow=self.ahu_max_flow_est,
                z_ahu_idx=self.z_ahu_idx,
                n_ahus=self.n_ahus,
            )
            self._update_plant_detector(t_hw_obs, float(np.sum(q_rht_1)))
            t_air_now = (
                self.alpha * self.t_air_prev
                + self.g_mass * self.t_mass_prev
                + g_1 * t_sa_1
                + q_rht_1
                + self.q_load
            ) / np.maximum(self.alpha + self.g_mass + g_1, 1e-6)
            t_mass_now = (
                1.0 - self.beta_fast
            ) * self.t_mass_prev + self.beta_fast * t_air_now
            self._last_innov_mae = 0.0
        else:
            self._refresh_prev1_from_obs(s_obs)
            prev2 = self._prev2
            g_2, t_sa_2, q_rht_2, _ = compute_hvac_terms_vec(
                ahu_on=prev2.ahu_on,
                t_sa_by_ahu=prev2.t_sa,
                p_ahu=prev2.p_ahu,
                hws_on=prev2.hws_on,
                t_hw=prev2.t_hw,
                dp_bar=prev2.dp_bar,
                damper=prev2.damper,
                reheat=prev2.reheat,
                q_max=prev2.q_max,
                ahu_max_flow=self.ahu_max_flow_est,
                z_ahu_idx=self.z_ahu_idx,
                n_ahus=self.n_ahus,
            )

            if self.l1_decomp_cold_safe:
                q_cm_prev = self._last_q_cm_used
            else:
                q_cm_prev = (
                    self._q_occ_ema if self._prev_cm_now else self._q_unocc_ema
                )
            q_load_step = (
                self.ua_est * (self._last_t_out_step - self.t_air_prev)
                + q_cm_prev
                + self._q_res
            )
            t_pred_fast = (
                self.alpha * self.t_air_prev
                + self.g_mass * self.t_mass_prev
                + g_2 * t_sa_2
                + q_rht_2
                + q_load_step
            ) / np.maximum(self.alpha + self.g_mass + g_2, 1e-6)
            err_fast = y_obs - t_pred_fast
            self._last_innov_mae = (
                float(np.mean(np.abs(err_fast))) if self.n_zones > 0 else 0.0
            )

            kap_lo, kap_hi = (
                (0.35, 3.0) if self.p.floor_plan_matched else (0.20, 5.0)
            )
            if self.n_zones > 0:
                t_free_prev = (
                    self.alpha * self.t_air_prev
                    + self.g_mass * self.t_mass_prev
                    + q_load_step
                ) / np.maximum(self.alpha + self.g_mass, 1e-6)
                hvac_shift = t_pred_fast - t_free_prev
                kap_mask = (np.abs(hvac_shift) > 0.8) & (np.abs(err_fast) < 8.0)
                if np.any(kap_mask):
                    rel = np.clip(-err_fast[kap_mask] / hvac_shift[kap_mask], -0.5, 0.5)
                    self.kappa[kap_mask] = np.clip(
                        self.kappa[kap_mask] * (1.0 + 0.08 * rel), kap_lo, kap_hi
                    )
                    self.alpha = self.kappa * self.alpha0
                    self.g_mass = self.kappa * self.g_mass0

                res_w = (self.alpha + self.g_mass + g_2) * np.clip(err_fast, -6.0, 6.0)
                upd_cm = np.abs(err_fast) < 2.0
                dq_cm = np.where(
                    upd_cm,
                    0.05 * np.clip(0.25 * res_w, -400.0, 400.0),
                    0.0,
                )
                if self._prev_cm_now:
                    q_cm_new = np.clip(self._q_occ_ema + dq_cm, -8000.0, 12000.0)
                    actual_dq = q_cm_new - self._q_occ_ema
                    self._q_occ_ema = q_cm_new
                else:
                    q_cm_new = np.clip(self._q_unocc_ema + dq_cm, -8000.0, 12000.0)
                    actual_dq = q_cm_new - self._q_unocc_ema
                    self._q_unocc_ema = q_cm_new
                self._q_res = np.clip(
                    self._q_res + 0.35 * res_w - actual_dq, -25000.0, 25000.0
                )
                self._sigma_innov = np.clip(
                    0.96 * self._sigma_innov
                    + 0.04 * np.clip(np.abs(err_fast), 0.02, 1.5),
                    0.03,
                    0.25,
                )

            q_load_bank = (
                self.ua_est[None, :] * (t_out - self.t_air_prev)[None, :]
                + self._qb_bank
            )
            denom_bank = self.alpha[None, :] + g_eff_bank + g_2[None, :]
            t_pred_bank = (
                self.alpha[None, :] * self.t_air_prev[None, :]
                + g_eff_bank * self._tm_bank
                + g_2[None, :] * t_sa_2[None, :]
                + q_rht_2[None, :]
                + q_load_bank
            ) / np.maximum(denom_bank, 1e-6)
            err_bank = y_obs[None, :] - t_pred_bank
            if self.n_zones > 0:
                mae_step = np.mean(np.abs(err_bank), axis=1)
                ema_w = max(1.0 / 288.0, 1.0 / float(self.step + 1))
                self._bank_mae_ema = (
                    (1.0 - ema_w) * self._bank_mae_ema + ema_w * mae_step
                )

            ta_hat = 0.55 * t_pred_fast + 0.45 * y_obs
            q_hvac_iv = g_2 * (t_sa_2 - ta_hat) + q_rht_2
            tm_hat_cur = (
                1.0 - self.beta_fast
            ) * self.t_mass_prev + self.beta_fast * ta_hat
            self._push_iv_sample(y_obs, ta_hat, tm_hat_cur, q_hvac_iv, t_out)

            if self.p.floor_plan_matched:
                ua_lo = np.maximum(2.0, 0.45 * self._ua_prior)
                ua_hi = np.minimum(4.5 * self.area_m2_prior, 2.2 * self._ua_prior)
                dt_min = 6.0
            else:
                ua_lo = np.maximum(2.0, 0.30 * self._ua_prior)
                ua_hi = np.minimum(6.5 * self.area_m2_prior, 4.5 * self._ua_prior)
                dt_min = 4.0

            if (not cm_now or is_holiday) and self.n_zones > 0:
                q_env_obs = (
                    self.alpha * (y_obs - self.t_air_prev)
                    + self.g_mass * (y_obs - self.t_mass_prev)
                    - g_2 * (t_sa_2 - y_obs)
                    - q_rht_2
                )
                dt_out = t_out - y_obs
                ua_mask = (np.abs(dt_out) > dt_min) & (
                    np.abs(y_obs - self.t_air_prev) < 2.5
                )
                if np.any(ua_mask):
                    safe_dt = np.where(ua_mask, dt_out, 1.0)
                    ua_sample = np.clip(q_env_obs / safe_dt, ua_lo, ua_hi)
                    self.ua_est = np.where(
                        ua_mask, 0.99 * self.ua_est + 0.01 * ua_sample, self.ua_est
                    )
            if self.step >= 48 and self.n_zones > 0:
                alpha_rls = 1000.0 / np.maximum(self._theta_rls[:, 0], 1e-6)
                qint_rls = np.clip(self._theta_rls[:, 3] * alpha_rls, -8000.0, 12000.0)
                fin_rls = np.isfinite(qint_rls)
                self.q_int_est = np.where(
                    fin_rls,
                    np.clip(0.97 * self.q_int_est + 0.03 * qint_rls, -8000.0, 12000.0),
                    self.q_int_est,
                )

            res_w_bank = denom_bank * np.clip(err_bank, -6.0, 6.0)
            self._qb_bank = np.clip(
                self._qb_bank + 0.35 * res_w_bank, -25000.0, 25000.0
            )
            self._tm_bank = (1.0 - beta_col) * self._tm_bank + beta_col * y_obs[None, :]
            if self.step >= 96 and self.n_zones > 0:
                self._best_tau_idx = int(np.argmin(self._bank_mae_ema))

            self.t_mass_prev = (
                1.0 - self.beta_fast
            ) * self.t_mass_prev + self.beta_fast * y_obs
            self.t_air_prev = y_obs
            q_hvac_obs = g_2 * (t_sa_2 - y_obs) + q_rht_2
            self._push_h6_and_eval_graph(
                y_obs=y_obs,
                t_mass_at_y=self.t_mass_prev,
                q_hvac=q_hvac_obs,
                t_out=self._last_t_out_step,
                cm_now=self._prev_cm_now,
            )

            if self.l1_decomp_cold_safe:
                c_lo, _ = self.p.comfort_temp_window
                warm_mask = (y_obs > (c_lo + 0.6)) | (t_out > 283.15)
                q_occ_eff = np.where(
                    warm_mask,
                    np.maximum(0.0, self._q_occ_ema),
                    np.minimum(0.0, self._q_occ_ema),
                )
                q_cm_now = q_occ_eff if cm_now else self._q_unocc_ema
                self._last_q_cm_used = q_cm_now.copy()
            else:
                q_cm_now = self._q_occ_ema if cm_now else self._q_unocc_ema
                self._last_q_cm_used = q_cm_now.copy()
            self.q_load = np.clip(
                self.ua_est * (t_out - y_obs) + q_cm_now + self._q_res,
                -30000.0,
                30000.0,
            )

            prev1 = self._prev1
            g_1, t_sa_1, q_rht_1, _ = compute_hvac_terms_vec(
                ahu_on=prev1.ahu_on,
                t_sa_by_ahu=prev1.t_sa,
                p_ahu=prev1.p_ahu,
                hws_on=prev1.hws_on,
                t_hw=prev1.t_hw,
                dp_bar=prev1.dp_bar,
                damper=prev1.damper,
                reheat=prev1.reheat,
                q_max=prev1.q_max,
                ahu_max_flow=self.ahu_max_flow_est,
                z_ahu_idx=self.z_ahu_idx,
                n_ahus=self.n_ahus,
            )
            self._update_plant_detector(t_hw_obs, float(np.sum(q_rht_1)))
            t_air_now = (
                self.alpha * self.t_air_prev
                + self.g_mass * self.t_mass_prev
                + g_1 * t_sa_1
                + q_rht_1
                + self.q_load
            ) / np.maximum(self.alpha + self.g_mass + g_1, 1e-6)
            t_mass_now = (
                1.0 - self.beta_fast
            ) * self.t_mass_prev + self.beta_fast * t_air_now

        self._prev_cm_now = bool(cm_now)
        self._last_t_out_step = float(t_out)
        self._last_t_hw_obs = t_hw_obs
        m = self._best_tau_idx
        tau_h = float(TAU_BANK_H[m])
        t_free_next = (
            self.alpha * t_air_now + self.g_mass * t_mass_now + self.q_load
        ) / np.maximum(self.alpha + self.g_mass, 1e-6)
        g_m_raw = self._slab_g_raw * self.kappa
        c_mass_est = g_m_raw * (tau_h * 3600.0)

        st2 = ObserverStateV2(
            step=self.step,
            t_air_now=t_air_now,
            t_mass_now=t_mass_now,
            t_free_next=t_free_next,
            alpha=self.alpha,
            g_mass=self.g_mass,
            q_load=self.q_load,
            kappa=self.kappa,
            q_max=q_max,
            ahu_max_flow=self.ahu_max_flow_est,
            t_out=t_out,
            t_hw_obs=t_hw_obs,
            is_holiday=is_holiday,
            all_departed=all_departed,
            last_innov_mae=self._last_innov_mae,
            tau_est_h=tau_h,
            ua_est=self.ua_est,
            is_ashp=self._is_ashp,
            beta_eff=float(self.beta_fast),
            g_mass_raw=g_m_raw,
            c_mass_est=c_mass_est,
            q_int_est=self.q_int_est,
            sigma_innov=self._sigma_innov.copy(),
            t_out_forecast_12h=t_out_forecast_12h,
            p_holiday=p_holiday,
            is_holiday_full=is_holiday_full,
            all_departed_full=all_departed_full,
            occ_sensor_verified=self._occ_sensor_verified,
            n_tot_est=n_tot_est,
            max_occ_today=self._max_occ_today,
            num_occ_est=num_occ_est,
        )
        return self._wrap_v2_state(st2)
