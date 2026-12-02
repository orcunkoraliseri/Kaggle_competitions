"""Version 2 calibrated 2R2C Dual-KF + 30-min Integral IV-RLS observer, zero-FP ASHP detector, & Bayes occupancy.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sb_ctrl.observer import (
    AIR_ALPHA_PER_M2,
    BETA_BANK,
    CV_AREA_M2_DEFAULT,
    DEFAULT_CALIBRATED_G_PER_M2,
    DESIGN_STATIC_PRESSURE_PA,
    DT_SEC,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    SIM_SLAB_G_PER_M2,
    TAU_BANK_H,
    StepActionContext,
    _build_vec_reader,
    compute_hvac_terms_vec,
)
from sb_ctrl.topology import BuildingTopologyParser

RLS_WINDOW_W = 6  # 30 minutes = 6 x 5-min steps
OAT_HIST_LEN = 288  # 24 hours = 288 x 5-min steps
FORECAST_STEPS = 144  # 12 hours = 144 x 5-min steps


@dataclass
class ObserverStateV2:
    """Delay-compensated Version 2 zone state, IV-RLS estimates, forecast & Bayesian occupancy."""

    step: int
    t_air_now: np.ndarray
    t_mass_now: np.ndarray
    t_free_next: np.ndarray
    alpha: np.ndarray
    g_mass: np.ndarray
    q_load: np.ndarray
    kappa: np.ndarray
    q_max: np.ndarray
    ahu_max_flow: np.ndarray
    t_out: float
    t_hw_obs: float
    is_holiday: bool
    all_departed: bool
    last_innov_mae: float
    tau_est_h: float
    ua_est: np.ndarray
    is_ashp: bool
    beta_eff: float
    g_mass_raw: np.ndarray
    # V2 additions
    c_mass_est: np.ndarray
    q_int_est: np.ndarray
    sigma_innov: np.ndarray
    t_out_forecast_12h: np.ndarray
    p_holiday: float
    is_holiday_full: bool
    all_departed_full: bool
    occ_sensor_verified: bool
    n_tot_est: float
    max_occ_today: float
    num_occ_est: float


class CalibratedObserverV2:
    """Delay-compensated 2R2C Dual-KF + 30-min Integral IV-RLS observer with exact ASHP & Bayes occupancy."""

    def __init__(
        self,
        parser: BuildingTopologyParser,
        *,
        default_tau_h: float = 4.0,
        mass_g_per_m2: float = DEFAULT_CALIBRATED_G_PER_M2,
        rls_forgetting: float = 0.992,
    ) -> None:
        self.p = parser
        self.default_tau_h = float(default_tau_h)
        self.mass_g_per_m2 = float(mass_g_per_m2)
        self.rls_lambda = float(rls_forgetting)
        self.n_zones = len(parser.zones)
        self.n_ahus = len(parser.ahus)
        self.ahu_zone_indices: list[np.ndarray] = []
        self.z_ahu_idx = np.zeros(self.n_zones, dtype=np.intp)

        zone_to_pos = {z.vav_id: idx for idx, z in enumerate(parser.zones)}
        for k, ahu in enumerate(parser.ahus):
            idxs = np.array([zone_to_pos[z.vav_id] for z in ahu.zones], dtype=np.intp)
            self.ahu_zone_indices.append(idxs)
            if idxs.size > 0:
                self.z_ahu_idx[idxs] = k

        self._temp_pos, self._temp_obs, self._temp_mean, self._temp_std = _build_vec_reader(
            parser, [z.obs_temp_idx for z in parser.zones], 294.0
        )
        self._flow_sp_pos, self._flow_sp_obs, self._flow_sp_mean, self._flow_sp_std = _build_vec_reader(
            parser, [z.obs_flow_sp_idx for z in parser.zones], 2.0
        )
        self._dmp_pos, self._dmp_obs, self._dmp_mean, self._dmp_std = _build_vec_reader(
            parser, [z.obs_damper_idx for z in parser.zones], MIN_DAMPER
        )
        self._rht_pos, self._rht_obs, self._rht_mean, self._rht_std = _build_vec_reader(
            parser, [z.obs_reheat_idx for z in parser.zones], 0.0
        )

        self._oat_pos, self._oat_obs, self._oat_mean, self._oat_std = _build_vec_reader(
            parser, [a.obs_oat_idx for a in parser.ahus], 290.0
        )
        self._p_pos, self._p_obs, self._p_mean, self._p_std = _build_vec_reader(
            parser, [a.obs_pressure_idx for a in parser.ahus], 200.0
        )
        self._sat_pos, self._sat_obs, self._sat_mean, self._sat_std = _build_vec_reader(
            parser, [a.obs_sat_idx for a in parser.ahus], 290.0
        )
        self._aflow_pos, self._aflow_obs, self._aflow_mean, self._aflow_std = _build_vec_reader(
            parser, [a.obs_flow_idx for a in parser.ahus], -1.0
        )

        if parser.floor_plan_matched and self.n_zones > 0:
            areas = np.array(
                [float(np.clip(z.area_cvs * CV_AREA_M2_DEFAULT, 20.0, 500.0)) for z in parser.zones],
                dtype=np.float64,
            )
            exposures = np.array([float(np.clip(z.ext_exposure, 0.0, 1.0)) for z in parser.zones], dtype=np.float64)
        else:
            areas = np.full(self.n_zones, 100.0, dtype=np.float64)
            exposures = np.full(self.n_zones, 0.35, dtype=np.float64)

        self.area_m2_prior = areas
        self._ext_exposure = exposures
        self._slab_g_raw = SIM_SLAB_G_PER_M2 * areas
        # Exact V1-proven 1-step fast thermal parameters (eliminates 1-step nowcast drift!)
        self.alpha0 = 12.06 * areas
        self.g_mass0 = 1.0 * self.alpha0
        self.beta_fast = 0.08
        self._ua_prior = np.clip(0.85 * areas * (0.20 + 0.80 * exposures), 4.0, 600.0)
        self._default_tau_idx = int(np.argmin(np.abs(TAU_BANK_H - self.default_tau_h)))
        self.reset()

    def reset(self) -> None:
        n_z = self.n_zones
        n_m = TAU_BANK_H.size
        self.step = 0
        self.kappa = np.ones(n_z, dtype=np.float64)
        self.alpha = self.alpha0.copy()
        self.g_mass = self.g_mass0.copy()
        self.ua_est = self._ua_prior.copy()
        self.q_int_est = np.zeros(n_z, dtype=np.float64)
        self.q_load = np.zeros(n_z, dtype=np.float64)
        self.t_air_prev = np.full(n_z, 294.0, dtype=np.float64)
        self.t_mass_prev = np.full(n_z, 294.0, dtype=np.float64)
        self.ahu_max_flow_est = np.full(self.n_ahus, 8.67, dtype=np.float64)
        self._flow_cap_hits = np.zeros(self.n_ahus, dtype=np.int32)
        self._flow_cap_initialized = False
        self._prev1: StepActionContext | None = None
        self._prev2: StepActionContext | None = None
        self._last_t_out: float = 290.0
        self._last_t_hw_obs: float = 330.0

        # Dual-KF & tau-bank state
        self._tm_bank = np.full((n_m, n_z), 294.0, dtype=np.float64)
        self._qb_bank = np.zeros((n_m, n_z), dtype=np.float64)
        self._bank_mae_ema = np.full(n_m, 0.25, dtype=np.float64)
        self._best_tau_idx = self._default_tau_idx
        self._last_innov_mae: float = 0.0
        self._sigma_innov = np.full(n_z, 0.08, dtype=np.float64)

        # 30-min Integral IV-RLS ring buffer over Kalman-filtered trajectories
        self._y_hist = np.full((RLS_WINDOW_W + 1, n_z), 294.0, dtype=np.float64)
        self._ta_hat_hist = np.full((RLS_WINDOW_W + 1, n_z), 294.0, dtype=np.float64)
        self._tm_hat_hist = np.full((RLS_WINDOW_W + 1, n_z), 294.0, dtype=np.float64)
        self._qh_hist = np.zeros((RLS_WINDOW_W + 1, n_z), dtype=np.float64)
        self._to_hist = np.full(RLS_WINDOW_W + 1, 290.0, dtype=np.float64)
        self._hist_ptr = 0
        self._hist_count = 0

        if n_z > 0:
            self._theta_rls = np.stack(
                [
                    1000.0 / np.maximum(self.alpha0, 1.0),
                    self._ua_prior / np.maximum(self.alpha0, 1.0),
                    self.g_mass0 / np.maximum(self.alpha0, 1.0),
                    np.zeros(n_z, dtype=np.float64),
                ],
                axis=1,
            )
            self._theta0 = self._theta_rls.copy()
            p0 = np.diag([0.5, 0.05, 0.10, 0.10]).astype(np.float64)
            self._p_rls = np.broadcast_to(p0, (n_z, 4, 4)).copy()
        else:
            self._theta_rls = np.zeros((0, 4), dtype=np.float64)
            self._theta0 = np.zeros((0, 4), dtype=np.float64)
            self._p_rls = np.zeros((0, 4, 4), dtype=np.float64)

        # Causal 24h OAT ring buffer for diurnal forecast
        self._oat_24h = np.full(OAT_HIST_LEN, 290.0, dtype=np.float64)
        self._oat_24h_ptr = 0
        self._oat_24h_count = 0

        # Zero-FP ASHP vs Boiler detector
        self._ashp_evidence: int = 0
        self._boiler_veto: bool = False
        self._is_ashp: bool = False

        # B1-invariant Bayesian occupancy tracking
        self._last_dow: int = -1
        self._last_hour: float = -1.0
        self._max_occ_today: float = 0.0
        self._max_occ_episode: float = 0.0
        self._occ_sensor_verified: bool = False
        self._workdays_seen: int = 0
        self._occ_seen_today: bool = False
        self._earliest_arrival_seen: float | None = None
        self._empty_steps_since_arr_start: int = 0
        self._occ_zero: float = 0.0
        self._occ_zero_seen_unocc: bool = False

    def _read_zones_obs(self, s_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y_obs = np.full(self.n_zones, 294.0, dtype=np.float64)
        if self._temp_obs.size > 0:
            vals = s_obs[self._temp_obs].astype(np.float64) * self._temp_std + self._temp_mean
            y_obs[self._temp_pos] = np.clip(np.where(np.isfinite(vals), vals, 294.0), 180.0, 350.0)

        q_max = np.full(self.n_zones, 2.0, dtype=np.float64)
        if self._flow_sp_obs.size > 0:
            q_vals = s_obs[self._flow_sp_obs].astype(np.float64) * self._flow_sp_std + self._flow_sp_mean
            q_max[self._flow_sp_pos] = np.clip(np.where(np.isfinite(q_vals), q_vals, 2.0), 0.05, 25.0)
        return y_obs, q_max

    def _refresh_prev1_from_obs(self, s_obs: np.ndarray) -> None:
        prev1 = self._prev1
        if prev1 is None:
            return
        if self._dmp_obs.size > 0:
            d_vals = s_obs[self._dmp_obs].astype(np.float64) * self._dmp_std + self._dmp_mean
            prev1.damper[self._dmp_pos] = np.clip(d_vals, 0.0, 1.0)
        if self._rht_obs.size > 0:
            r_vals = s_obs[self._rht_obs].astype(np.float64) * self._rht_std + self._rht_mean
            prev1.reheat[self._rht_pos] = np.clip(r_vals, 0.0, 1.0)

        if self.p.obs_hws_temp_idx is not None:
            hw_obs = self.p.denorm(s_obs, self.p.obs_hws_temp_idx, prev1.t_hw)
            if math.isfinite(hw_obs) and 250.0 <= hw_obs <= 360.0:
                prev1.t_hw = float(hw_obs)
        if self.p.obs_hws_dp_idx is not None:
            dp_obs = self.p.denorm(s_obs, self.p.obs_hws_dp_idx, prev1.dp_bar)
            if math.isfinite(dp_obs) and 0.0 <= dp_obs <= 25.0:
                prev1.dp_bar = float(np.clip(dp_obs, 0.0, 20.0))

        on_mask = prev1.ahu_on != 0
        if self._p_obs.size > 0:
            p_vals = s_obs[self._p_obs].astype(np.float64) * self._p_std + self._p_mean
            m = on_mask[self._p_pos] & (p_vals >= 0.0)
            prev1.p_ahu[self._p_pos[m]] = np.clip(np.maximum(p_vals[m], MIN_STATIC_PRESSURE_PA), 0.0, 2500.0)
        if self._sat_obs.size > 0:
            sat_vals = s_obs[self._sat_obs].astype(np.float64) * self._sat_std + self._sat_mean
            m = on_mask[self._sat_pos] & (sat_vals >= 230.0) & (sat_vals <= 340.0)
            prev1.t_sa[self._sat_pos[m]] = sat_vals[m]
        if self._aflow_obs.size > 0:
            flow_vals = s_obs[self._aflow_obs].astype(np.float64) * self._aflow_std + self._aflow_mean
            m = on_mask[self._aflow_pos] & (flow_vals > 0.1)
            if np.any(m):
                p_eff_ahu = np.maximum(prev1.p_ahu, MIN_STATIC_PRESSURE_PA)
                q_unrest = (
                    np.clip(prev1.damper, MIN_DAMPER, 1.0)
                    * prev1.q_max
                    * np.sqrt(p_eff_ahu[self.z_ahu_idx] / DESIGN_STATIC_PRESSURE_PA)
                )
                q_unrest_ahu = np.bincount(self.z_ahu_idx, weights=q_unrest, minlength=self.n_ahus)
                for idx_k, f_obs in zip(self._aflow_pos[m], flow_vals[m]):
                    k = int(idx_k)
                    if f_obs > self.ahu_max_flow_est[k]:
                        self.ahu_max_flow_est[k] = float(f_obs)
                        self._flow_cap_hits[k] = 0
                    elif q_unrest_ahu[k] > f_obs * 1.03 and f_obs >= 2.0:
                        self.ahu_max_flow_est[k] = float(0.7 * self.ahu_max_flow_est[k] + 0.3 * f_obs)
                    else:
                        self._flow_cap_hits[k] = 0

    def _update_plant_detector(self, t_hw_obs: float, est_q_rht_tot: float) -> None:
        """Zero-false-positive Boiler vs ASHP discrimination grounded in `boiler.py` vs `air_source_heat_pump.py`."""
        prev1 = self._prev1
        if prev1 is None or self.step < 1:
            return
        max_rht_prev = float(np.max(prev1.reheat)) if prev1.reheat.size > 0 else 0.0
        d_cmd_up = prev1.t_hw_cmd - prev1.t_hw_obs_at_cmd
        d_obs_up = t_hw_obs - prev1.t_hw_obs_at_cmd
        d_cmd_down = prev1.t_hw_obs_at_cmd - prev1.t_hw_cmd
        track_err = abs(t_hw_obs - prev1.t_hw_cmd)

        # Negative veto: Boiler tank slews <= 2.5 K/step and lags setpoint; ASHP returns setpoint identically
        if est_q_rht_tot < 150_000.0 and (prev1.hws_on == 1 or prev1.t_hw_cmd <= 310.5):
            if track_err > 0.40:
                self._boiler_veto = True
                self._is_ashp = False
                self._ashp_evidence = 0
                return

        # Test A: Super-slew upward jump (> 3.2 K in 1 step, impossible for 0.5 K/min = 2.5 K/step boiler)
        if prev1.hws_on == 1 and d_cmd_up >= 3.5 and d_obs_up >= 3.2 and track_err < 0.15:
            self._ashp_evidence += 1

        # Test B: Instantaneous downward snap under zero/negligible coil draw (boiler cools < 0.03 K/step)
        zero_draw = (prev1.hws_on == 0) or (prev1.dp_bar < 0.05) or (max_rht_prev < 1e-3)
        if zero_draw and d_cmd_down >= 2.5 and track_err < 0.15:
            self._ashp_evidence += 2

        if (not self._boiler_veto) and self._ashp_evidence >= 2:
            self._is_ashp = True

    def _update_bayesian_occupancy(
        self, cont_hour: float, dow: int, cm_now: bool, num_occ: float
    ) -> tuple[float, bool, bool, bool, bool, float, float]:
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
        is_occ_present = bool(self._occ_zero_seen_unocc and (raw_occ > z0 + occ_margin))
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
            self._occ_seen_today = True
            if occ_delta_raw > self._max_occ_today:
                self._max_occ_today = occ_delta_raw
            if occ_delta_raw > self._max_occ_episode:
                self._max_occ_episode = occ_delta_raw
            self._occ_sensor_verified = True
            if dow < 5 and (self._earliest_arrival_seen is None or cont_hour < self._earliest_arrival_seen):
                self._earliest_arrival_seen = float(cont_hour)

        ms = float(self.p.morning_start_hour)
        es = float(self.p.evening_start_hour)
        # Scale-invariant zone-based arrival rate proxy (immune to occupancy_normalization_constant in {0, 125})
        n_tot_est = float(max(8, self.n_zones))

        depart_check_h = max(ms + 7.0, es - 6.0)
        if self._earliest_arrival_seen is not None and self._earliest_arrival_seen > ms + 1.0:
            depart_check_h = max(depart_check_h, self._earliest_arrival_seen + 6.0)

        all_departed = (
            self._occ_zero_seen_unocc
            and (cont_hour >= depart_check_h)
            and self._occ_seen_today
            and (not is_occ_present)
        )
        all_departed_full = all_departed and self._occ_sensor_verified

        if not cm_now or dow >= 5 or self._occ_seen_today or is_occ_present:
            p_holiday = 0.0
            self._empty_steps_since_arr_start = 0
        else:
            if self._occ_sensor_verified and self._workdays_seen >= 1 and self._earliest_arrival_seen is not None:
                arr_gate_h = max(ms + 0.08, self._earliest_arrival_seen + 0.08)
            else:
                arr_gate_h = ms + 1.50

            if cont_hour >= arr_gate_h:
                self._empty_steps_since_arr_start += 1
            else:
                self._empty_steps_since_arr_start = 0

            if self._occ_sensor_verified and self._empty_steps_since_arr_start > 0:
                eff_arr_rate = min(8.0, max(2.0, 0.35 * n_tot_est))
                logit = math.log(0.042 / 0.958) - self._empty_steps_since_arr_start * eff_arr_rate * math.log(35.0 / 36.0)
                logit = float(np.clip(logit, -30.0, 30.0))
                p_holiday = 1.0 / (1.0 + math.exp(-logit))
            else:
                p_holiday = 1.0 if (self._occ_zero_seen_unocc and cont_hour >= ms + 1.75) else 0.0

        is_holiday = p_holiday >= 0.995
        is_holiday_full = is_holiday and self._occ_sensor_verified and (self._empty_steps_since_arr_start >= 4)
        num_occ_est = 1.0 if is_occ_present else 0.0
        return p_holiday, is_holiday, is_holiday_full, all_departed, all_departed_full, num_occ_est, n_tot_est

    def _update_oat_forecast(self, t_out: float) -> np.ndarray:
        self._oat_24h[self._oat_24h_ptr] = t_out
        self._oat_24h_ptr = (self._oat_24h_ptr + 1) % OAT_HIST_LEN
        self._oat_24h_count = min(OAT_HIST_LEN, self._oat_24h_count + 1)

        if self._oat_24h_count < OAT_HIST_LEN:
            return np.full(FORECAST_STEPS, t_out, dtype=np.float64)

        # Latest value sits at (ptr - 1) mod OAT_HIST_LEN; 24h ago sits at ptr
        t_out_24h_ago = self._oat_24h[self._oat_24h_ptr]
        idx_fut = (self._oat_24h_ptr + 1 + np.arange(FORECAST_STEPS)) % OAT_HIST_LEN
        diurnal_delta = self._oat_24h[idx_fut] - t_out_24h_ago
        decay = np.exp(-np.arange(1, FORECAST_STEPS + 1, dtype=np.float64) / 144.0)
        return np.clip(t_out + decay * diurnal_delta, 200.0, 340.0)

    def _push_iv_sample(
        self, y_obs: np.ndarray, ta_hat: np.ndarray, tm_hat: np.ndarray, q_hvac: np.ndarray, t_out: float
    ) -> None:
        n_z = self.n_zones
        if n_z == 0:
            return
        buf_len = RLS_WINDOW_W + 1
        ptr = self._hist_ptr
        self._y_hist[ptr] = y_obs
        self._ta_hat_hist[ptr] = ta_hat
        self._tm_hat_hist[ptr] = tm_hat
        self._qh_hist[ptr] = q_hvac
        self._to_hist[ptr] = t_out
        self._hist_ptr = (ptr + 1) % buf_len
        self._hist_count = min(buf_len, self._hist_count + 1)

        if self._hist_count < buf_len or self.step < RLS_WINDOW_W + 3:
            return

        # Oldest index in 7-slot ring is current self._hist_ptr; window sums use the last W entries
        old_idx = self._hist_ptr
        w_idxs = (old_idx + 1 + np.arange(RLS_WINDOW_W)) % buf_len
        dy_w = y_obs - self._y_hist[old_idx]

        sum_qh_kw = np.sum(self._qh_hist[w_idxs], axis=0) / 1000.0
        sum_dt_out = np.sum(self._to_hist[w_idxs, None] - self._ta_hat_hist[w_idxs], axis=0)
        prev_m_idxs = (w_idxs - 1) % buf_len
        sum_dt_mass = np.sum(self._tm_hat_hist[prev_m_idxs] - self._ta_hat_hist[w_idxs], axis=0)
        w_col = np.full(n_z, float(RLS_WINDOW_W), dtype=np.float64)

        phi = np.stack([sum_qh_kw, sum_dt_out, sum_dt_mass, w_col], axis=1)  # (V, 4)
        mean_abs_qh = np.abs(np.sum(self._qh_hist[w_idxs], axis=0)) / float(RLS_WINDOW_W)
        exc_mask = (
            ((np.abs(dy_w) > 0.25) | (mean_abs_qh > 300.0))
            & (np.abs(dy_w) < 10.0)
            & np.all(np.isfinite(phi), axis=1)
        )
        if not np.any(exc_mask):
            return

        p_mat = self._p_rls[exc_mask]  # (Ve, 4, 4)
        ph = np.clip(phi[exc_mask], -1e3, 1e3)  # (Ve, 4)
        th = self._theta_rls[exc_mask]  # (Ve, 4)
        dy = dy_w[exc_mask]

        p_ph = np.einsum("vij,vj->vi", p_mat, ph)
        quad = np.einsum("vi,vi->v", ph, p_ph)
        good_q = np.isfinite(quad) & (quad >= 0.0) & (quad < 1e7) & np.all(np.isfinite(p_ph), axis=1)
        if not np.any(good_q):
            eye4 = np.eye(4, dtype=np.float64)[None, :, :]
            self._p_rls[exc_mask] = 0.5 * eye4
            return

        # Reset any numerically drifted covariance slot cleanly to 0.5 * I
        if not np.all(good_q):
            p_mat = p_mat.copy()
            p_mat[~good_q] = 0.5 * np.eye(4, dtype=np.float64)
            p_ph = np.einsum("vij,vj->vi", p_mat, ph)
            quad = np.maximum(0.0, np.einsum("vi,vi->v", ph, p_ph))

        lam = max(0.995, float(self.rls_lambda))
        denom = np.maximum(lam + quad, 1e-6)
        k_gain = p_ph / denom[:, None]
        innov = np.clip(dy - np.einsum("vi,vi->v", th, ph), -1.5, 1.5)
        th_new = th + k_gain * innov[:, None] + 0.02 * (self._theta0[exc_mask] - th)

        # Physical parameter clamps to guarantee stability
        a_min = 1000.0 / (2.4 * np.maximum(self.alpha0[exc_mask], 1.0))
        a_max = 1000.0 / (0.50 * np.maximum(self.alpha0[exc_mask], 1.0))
        th_new[:, 0] = np.clip(th_new[:, 0], a_min, a_max)
        alpha_cand = np.clip(1000.0 / np.maximum(th_new[:, 0], 1e-6), 0.50 * self.alpha0[exc_mask], 2.4 * self.alpha0[exc_mask])
        th_new[:, 1] = np.clip(
            th_new[:, 1],
            2.0 / np.maximum(alpha_cand, 1.0),
            (4.5 * self.area_m2_prior[exc_mask]) / np.maximum(alpha_cand, 1.0),
        )
        th_new[:, 2] = np.clip(
            th_new[:, 2],
            (0.35 * self.g_mass0[exc_mask]) / np.maximum(alpha_cand, 1.0),
            (2.50 * self.g_mass0[exc_mask]) / np.maximum(alpha_cand, 1.0),
        )
        th_new[:, 3] = np.clip(
            th_new[:, 3],
            -8000.0 / np.maximum(alpha_cand, 1.0),
            12000.0 / np.maximum(alpha_cand, 1.0),
        )

        # Exact Joseph-form symmetrized SPD covariance update (immune to indefinite blowup over 10k+ steps!)
        eye4 = np.eye(4, dtype=np.float64)[None, :, :]
        ik = eye4 - np.einsum("vi,vj->vij", k_gain, ph)
        p_new = (
            np.einsum("vik,vkl,vjl->vij", ik, p_mat, ik)
            + lam * np.einsum("vi,vj->vij", k_gain, k_gain)
        ) / lam
        p_new = 0.5 * (p_new + np.swapaxes(p_new, 1, 2)) + 1e-6 * eye4
        # Strict finite + infinity-norm clamp guarantees bounded positive-definite covariance forever
        max_abs = np.max(np.abs(p_new), axis=(1, 2))
        bad_p = (~np.all(np.isfinite(p_new), axis=(1, 2))) | (max_abs > 1e4)
        if np.any(bad_p):
            p_new[bad_p] = 0.5 * eye4
            max_abs = np.max(np.abs(p_new), axis=(1, 2))
        over = max_abs > 5.0
        if np.any(over):
            p_new[over] *= (5.0 / max_abs[over])[:, None, None]

        fin_th = np.all(np.isfinite(th_new), axis=1)
        if not np.all(fin_th):
            th_new = np.where(fin_th[:, None], th_new, self._theta0[exc_mask])

        self._theta_rls[exc_mask] = th_new
        self._p_rls[exc_mask] = p_new

    def update(
        self,
        s_obs: np.ndarray,
        cont_hour: float,
        dow: int,
        cm_now: bool,
        num_occ: float,
    ) -> ObserverStateV2:
        """Assimilate delayed telemetry `y_obs(t) = T_true(t-1)` and nowcast `T_true(t)`."""
        y_obs, q_max = self._read_zones_obs(s_obs)

        if not self._flow_cap_initialized:
            if self.n_zones > 0 and self.n_ahus > 0:
                q_sum_ahu = np.bincount(self.z_ahu_idx, weights=q_max, minlength=self.n_ahus)
                self.ahu_max_flow_est = np.maximum(8.67, 0.75 * q_sum_ahu)
            self._flow_cap_initialized = True

        if self._oat_obs.size > 0:
            oat_vals = s_obs[self._oat_obs].astype(np.float64) * self._oat_std + self._oat_mean
            t_out = float(np.mean(np.clip(oat_vals, 200.0, 340.0)))
            self._last_t_out = t_out
        else:
            t_out = self._last_t_out

        hw_raw = self.p.denorm(s_obs, self.p.obs_hws_temp_idx, 330.0)
        t_hw_obs = float(np.clip(hw_raw if math.isfinite(hw_raw) else 330.0, 250.0, 360.0))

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
                self.alpha * self.t_air_prev + self.g_mass * self.t_mass_prev + g_1 * t_sa_1 + q_rht_1 + self.q_load
            ) / np.maximum(self.alpha + self.g_mass + g_1, 1e-6)
            t_mass_now = (1.0 - self.beta_fast) * self.t_mass_prev + self.beta_fast * t_air_now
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

            # 1) Fast, bias-free V1-exact Dual-KF 1-step nowcast (immune to slow-manifold UA/tau jitter!)
            t_pred_fast = (
                self.alpha * self.t_air_prev + self.g_mass * self.t_mass_prev + g_2 * t_sa_2 + q_rht_2 + self.q_load
            ) / np.maximum(self.alpha + self.g_mass + g_2, 1e-6)
            err_fast = y_obs - t_pred_fast
            self._last_innov_mae = float(np.mean(np.abs(err_fast))) if self.n_zones > 0 else 0.0

            if self.n_zones > 0:
                t_free_prev = (self.alpha * self.t_air_prev + self.g_mass * self.t_mass_prev + self.q_load) / np.maximum(
                    self.alpha + self.g_mass, 1e-6
                )
                hvac_shift = t_pred_fast - t_free_prev
                kap_mask = (np.abs(hvac_shift) > 0.8) & (np.abs(err_fast) < 8.0)
                if np.any(kap_mask):
                    rel = np.clip(-err_fast[kap_mask] / hvac_shift[kap_mask], -0.5, 0.5)
                    self.kappa[kap_mask] = np.clip(self.kappa[kap_mask] * (1.0 + 0.08 * rel), 0.35, 3.0)
                    self.alpha = self.kappa * self.alpha0
                    self.g_mass = self.kappa * self.g_mass0

                res_w = (self.alpha + self.g_mass + g_2) * np.clip(err_fast, -6.0, 6.0)
                self.q_load = np.clip(self.q_load + 0.35 * res_w, -30000.0, 30000.0)
                self._sigma_innov = np.clip(
                    0.96 * self._sigma_innov + 0.04 * np.clip(np.abs(err_fast), 0.02, 1.5),
                    0.03,
                    0.25,
                )

            # 2) Parallel slow-manifold tau-bank + Joseph-form IV-RLS for multi-hour ADMM & cold-guard
            q_load_bank = self.ua_est[None, :] * (t_out - self.t_air_prev)[None, :] + self._qb_bank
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
                self._bank_mae_ema = (1.0 - ema_w) * self._bank_mae_ema + ema_w * mae_step

            ta_hat = 0.55 * t_pred_fast + 0.45 * y_obs
            q_hvac_iv = g_2 * (t_sa_2 - ta_hat) + q_rht_2
            tm_hat_cur = (1.0 - self.beta_fast) * self.t_mass_prev + self.beta_fast * ta_hat
            self._push_iv_sample(y_obs, ta_hat, tm_hat_cur, q_hvac_iv, t_out)

            ua_lo = np.maximum(2.0, 0.45 * self._ua_prior)
            ua_hi = np.minimum(4.5 * self.area_m2_prior, 2.2 * self._ua_prior)
            if (not cm_now or is_holiday) and self.n_zones > 0:
                q_env_obs = (
                    self.alpha * (y_obs - self.t_air_prev)
                    + self.g_mass * (y_obs - self.t_mass_prev)
                    - g_2 * (t_sa_2 - y_obs)
                    - q_rht_2
                )
                dt_out = t_out - y_obs
                ua_mask = (np.abs(dt_out) > 6.0) & (np.abs(y_obs - self.t_air_prev) < 2.5)
                if np.any(ua_mask):
                    safe_dt = np.where(ua_mask, dt_out, 1.0)
                    ua_sample = np.clip(q_env_obs / safe_dt, ua_lo, ua_hi)
                    self.ua_est = np.where(ua_mask, 0.99 * self.ua_est + 0.01 * ua_sample, self.ua_est)
            if self.step >= 48 and self.n_zones > 0:
                alpha_rls = 1000.0 / np.maximum(self._theta_rls[:, 0], 1e-6)
                qint_rls = np.clip(self._theta_rls[:, 3] * alpha_rls, -8000.0, 12000.0)
                fin_rls = np.isfinite(qint_rls)
                self.q_int_est = np.where(fin_rls, np.clip(0.97 * self.q_int_est + 0.03 * qint_rls, -8000.0, 12000.0), self.q_int_est)

            res_w_bank = denom_bank * np.clip(err_bank, -6.0, 6.0)
            self._qb_bank = np.clip(self._qb_bank + 0.35 * res_w_bank, -25000.0, 25000.0)
            self._tm_bank = (1.0 - beta_col) * self._tm_bank + beta_col * y_obs[None, :]
            if self.step >= 96 and self.n_zones > 0:
                self._best_tau_idx = int(np.argmin(self._bank_mae_ema))

            # Advance fast 1-step state on observed y_obs(t) = T_true(t-1), then nowcast t -> T_true(t)
            self.t_mass_prev = (1.0 - self.beta_fast) * self.t_mass_prev + self.beta_fast * y_obs
            self.t_air_prev = y_obs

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
                self.alpha * self.t_air_prev + self.g_mass * self.t_mass_prev + g_1 * t_sa_1 + q_rht_1 + self.q_load
            ) / np.maximum(self.alpha + self.g_mass + g_1, 1e-6)
            t_mass_now = (1.0 - self.beta_fast) * self.t_mass_prev + self.beta_fast * t_air_now

        self._last_t_hw_obs = t_hw_obs
        m = self._best_tau_idx
        tau_h = float(TAU_BANK_H[m])
        t_free_next = (self.alpha * t_air_now + self.g_mass * t_mass_now + self.q_load) / np.maximum(
            self.alpha + self.g_mass, 1e-6
        )
        g_m_raw = self._slab_g_raw * self.kappa
        c_mass_est = g_m_raw * (tau_h * 3600.0)

        return ObserverStateV2(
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

    def record_action(
        self,
        *,
        ahu_on: np.ndarray,
        t_sa: np.ndarray,
        p_ahu: np.ndarray,
        hws_on: int,
        t_hw: float,
        dp_bar: float,
        damper: np.ndarray,
        reheat: np.ndarray,
        q_max: np.ndarray,
    ) -> None:
        self._prev2 = self._prev1
        self._prev1 = StepActionContext(
            ahu_on=ahu_on.copy(),
            t_sa=t_sa.copy(),
            p_ahu=p_ahu.copy(),
            hws_on=int(hws_on),
            t_hw=float(t_hw),
            dp_bar=float(dp_bar),
            damper=damper.copy(),
            reheat=reheat.copy(),
            q_max=q_max.copy(),
            t_hw_cmd=float(t_hw),
            t_hw_obs_at_cmd=float(self._last_t_hw_obs),
        )
        self.step += 1
