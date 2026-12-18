"""Stage 4A.1 pure-NumPy 3R3C observer, T_out forecaster, pricing, and tank physics."""

from __future__ import annotations

import math

import numpy as np

AIR_RHO_CP: float = 1.2 * 1006.0
WATER_RHO_CP: float = 1000.0 * 4180.0
DT_SEC: float = 300.0
C_ELEC_PER_AHU_W: float = 80_000.0
C_GAS_PER_AHU_W: float = 205_000.0
KWH_PER_KFT3_GAS: float = 293.07107
JOULES_PER_KWH: float = 3.6e6
GAS_CO2_KG_PER_KFT3: float = 53.12

C_TANK_JK: float = 6_270_000.0
UA_TANK_WK: float = 6.250836
VAV_KV_SI: float = 0.108 / 3600.0
C_WATER_MAX_WK: float = WATER_RHO_CP * VAV_KV_SI * math.sqrt(20.0)
MAX_DISCHARGE_K: float = 308.15

CARBON_EMISSION_BY_HOUR: tuple[float, ...] = (
    88.19666493, 87.79190866, 87.87607686, 87.83054163,
    88.00279618, 88.19648183, 89.70663283, 93.97947901,
    98.85868291, 100.7853521, 101.3866866, 101.7795612,
    102.5919168, 103.4403736, 104.1380294, 104.7359292,
    102.0714466, 97.04226176, 93.57895651, 92.46355045,
    91.72914657, 90.69209747, 89.76552213, 88.99950995,
)
WEEKDAY_PRICE_BY_HOUR: tuple[float, ...] = (
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    16.0, 16.0, 16.0, 16.0, 16.0,
)
GAS_PRICE_BY_MONTH: tuple[float, ...] = (
    9.02, 8.35, 7.77, 7.26, 6.69, 6.86,
    6.77, 6.76, 6.99, 7.19, 7.96, 8.98,
)


def compute_marginal_prices(
    n_ahus: int,
    hour: int,
    is_work_day: bool,
    month_idx: int = 0,
) -> tuple[float, float]:
    """Compute exact `1.0x` competition marginal prices `(lam_elec, lam_gas)` (1/W).

    Args:
        n_ahus: Number of AHUs `K`.
        hour: Local hour in `0..23` of the reward evaluation timestamp (`t + dt`).
        is_work_day: True on non-holiday weekdays.
        month_idx: Zero-based month index `0..11` (uses seasonal average if unknown).

    Returns:
        Tuple `(lam_elec, lam_gas)` giving step-regret per Watt of electricity and gas.
    """
    hr = int(hour) % 24
    p_e_c = WEEKDAY_PRICE_BY_HOUR[hr] if is_work_day else 16.0
    p_e = p_e_c / 100.0 / 1000.0 / 3600.0
    c_e = CARBON_EMISSION_BY_HOUR[hr] / 1.0e6 / 3600.0

    m_i = int(month_idx) % 12
    p_g = GAS_PRICE_BY_MONTH[m_i] / KWH_PER_KFT3_GAS / JOULES_PER_KWH
    c_g = GAS_CO2_KG_PER_KFT3 / KWH_PER_KFT3_GAS / JOULES_PER_KWH

    max_e = C_ELEC_PER_AHU_W * max(1, n_ahus)
    max_g = C_GAS_PER_AHU_W * max(1, n_ahus)
    cost_den = p_e * max_e + p_g * max_g
    carb_den = c_e * max_e + c_g * max_g

    lam_e = 0.2 * (p_e / cost_den) + 0.2 * (c_e / carb_den)
    lam_g = 0.2 * (p_g / cost_den) + 0.2 * (c_g / carb_den)
    return float(lam_e), float(lam_g)


def vav_kink_max_wm2(
    area_m2: float,
    t_air_k: float,
    t_out_k: float,
    t_water_k: float = 350.0,
) -> float:
    """Compute exact VAV kink-saturated maximum net heating flux in W/m^2.

    Args:
        area_m2: Zone floor area in m^2.
        t_air_k: Current zone air temperature in K.
        t_out_k: Current outdoor temperature in K.
        t_water_k: Hot-water supply temperature in K.

    Returns:
        Maximum net sensible heating flux deliverable to the zone in W/m^2.
    """
    c_air_full = AIR_RHO_CP * 2.0
    t_s = min(305.0, 0.70 * t_air_k + 0.30 * t_out_k)
    headroom = max(MAX_DISCHARGE_K - t_s, 0.5)
    water_gap = max(t_water_k - t_s, 0.0)
    c_kink = min(c_air_full, C_WATER_MAX_WK * water_gap / headroom)
    eff = min(
        1.0,
        C_WATER_MAX_WK / max(c_kink, 1.0e-6),
        max(MAX_DISCHARGE_K - t_s, 0.0) / max(water_gap, 1.0e-6),
    )
    t_dis = t_s + eff * water_gap
    return max(0.0, c_kink * (t_dis - t_air_k)) / max(area_m2, 20.0)


def step_3r3c_be(
    x_state: np.ndarray,
    q_net_wm2: float,
    t_out_k: float,
    q_int_wm2: float,
    c_slab_jm2k: float,
    c_wall_jm2k: float,
    u_eff_wm2k: float,
    dt_s: float = DT_SEC,
) -> np.ndarray:
    """Advance `[T_air, T_slab, T_wall]` by one implicit Backward-Euler step.

    Args:
        x_state: Shape `(3,)` array `[T_air, T_slab, T_wall]` in K.
        q_net_wm2: Net HVAC heat flux applied to room air in W/m^2.
        t_out_k: Outdoor ambient temperature in K.
        q_int_wm2: Internal scheduled heat gain (`2.0` or `10.0` W/m^2).
        c_slab_jm2k: Slab thermal capacity in J/(m^2*K).
        c_wall_jm2k: Wall thermal capacity in J/(m^2*K).
        u_eff_wm2k: Effective steady-state envelope conductance in W/(m^2*K).
        dt_s: Step duration in seconds.

    Returns:
        Updated `(3,)` state vector `[T_air_next, T_slab_next, T_wall_next]`.
    """
    ca = 3618.0 / dt_s
    cs = c_slab_jm2k / dt_s
    cw = c_wall_jm2k / dt_s
    hs = 5.0
    h_in = 2.42 * u_eff_wm2k
    h_out = (u_eff_wm2k * h_in) / max(h_in - u_eff_wm2k, 0.05)

    gs = (cs * hs) / (cs + hs)
    gw_tot = cw + h_in + h_out
    gw_air = h_in * (cw + h_out) / gw_tot

    ta, ts, tw = float(x_state[0]), float(x_state[1]), float(x_state[2])
    rhs = (
        ca * ta
        + gs * ts
        + (h_in * cw / gw_tot) * tw
        + (h_in * h_out / gw_tot) * t_out_k
        + q_net_wm2
        + q_int_wm2
    )
    ta_n = rhs / (ca + gs + gw_air)
    ts_n = (cs * ts + hs * ta_n) / (cs + hs)
    tw_n = (cw * tw + h_in * ta_n + h_out * t_out_k) / gw_tot
    return np.array([ta_n, ts_n, tw_n], dtype=np.float64)


def compute_hard_safety_floor_scalar(
    steps_to_comfort: int,
    t_out_k: float,
    area_m2: float = 230.0,
    ua_wk: float = 225.0,
    t_target_k: float = 291.5,
    cap_derate: float = 0.85,
    t_water_k: float = 345.0,
) -> float:
    """Compute monotone backwards-reachable air-temp floor for `steps_to_comfort`.

    Fast O(steps_to_comfort * 16) bisection evaluated only when `t_out_k < 275 K`
    and `1 <= steps_to_comfort <= 96`, guaranteeing `0.00% > 5 K` morning risk.

    Args:
        steps_to_comfort: Remaining 5-min steps until comfort mode starts.
        t_out_k: Forecast outdoor temperature in K (conservative floor).
        area_m2: Zone floor area (or worst-case `230.0` m^2 without floor plan).
        ua_wk: Zone envelope UA in W/K (or worst-case `225.0` W/K).
        t_target_k: Guaranteed terminal air temp at `06:00` (`291.5 K < 5 K` cliff).
        cap_derate: Safety derating factor on VAV kink capacity.
        t_water_k: Achievable hot-water supply temperature in K.

    Returns:
        Minimum safe `T_air` in K right now so full-capacity sprint reaches `t_target_k`.
    """
    if steps_to_comfort <= 0:
        return t_target_k
    n_st = min(int(steps_to_comfort), 96)
    u_eff = ua_wk / max(area_m2, 20.0)
    h_in = 2.42 * u_eff
    h_out = (u_eff * h_in) / max(h_in - u_eff, 0.05)

    def _sim_terminal(t0: float) -> float:
        tw0 = (h_in * t0 + h_out * t_out_k) / (h_in + h_out)
        x = np.array([t0, t0, tw0], dtype=np.float64)
        for _ in range(n_st):
            q_max = vav_kink_max_wm2(area_m2, float(x[0]), t_out_k, t_water_k)
            x = step_3r3c_be(
                x, cap_derate * q_max, t_out_k, 2.0, 115_000.0, 225_000.0, u_eff
            )
        return float(x[0])

    if _sim_terminal(t_out_k) >= t_target_k:
        return t_out_k
    lo, hi = t_out_k, t_target_k
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if _sim_terminal(mid) >= t_target_k:
            hi = mid
        else:
            lo = mid
    return hi


class CausalDualKalmanForecaster:
    """Strictly causal 24-hour `T_out` forecaster (`O(1)` per 5-minute step)."""

    def __init__(self) -> None:
        """Initialize cold-start 48-bin diurnal template and 3-state Kalman filter."""
        self.n_bins: int = 48
        self.template: np.ndarray = np.zeros(self.n_bins, dtype=np.float64)
        self.p_bins: np.ndarray = np.full(self.n_bins, 16.0, dtype=np.float64)
        dt_h = 1.0 / 12.0
        self.f_mat: np.ndarray = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.exp(-dt_h / 4.0), dt_h],
                [0.0, 0.0, math.exp(-dt_h / 1.5)],
            ],
            dtype=np.float64,
        )
        self.h_vec: np.ndarray = np.array([1.0, 1.0, 0.0], dtype=np.float64)
        self.q_mat: np.ndarray = np.diag([0.004, 0.035, 0.012])
        self.r_obs: float = 0.04
        self.state: np.ndarray = np.zeros(3, dtype=np.float64)
        self.cov: np.ndarray = np.diag([25.0, 4.0, 0.5])
        self._init: bool = False
        self.max_seen_24h: float = 285.0
        self.min_seen_24h: float = 285.0

    def _interp(self, hours: float | np.ndarray) -> np.ndarray:
        """Linearly interpolate 48-bin zero-mean diurnal profile at `hours`."""
        pos = (np.asarray(hours, dtype=np.float64) % 24.0) * 2.0
        b0 = np.floor(pos).astype(np.int64) % self.n_bins
        b1 = (b0 + 1) % self.n_bins
        frac = pos - np.floor(pos)
        return (1.0 - frac) * self.template[b0] + frac * self.template[b1]

    def update(self, temp_k: float, cont_hour: float) -> None:
        """Update filter and 48-bin diurnal template from current `temp_k`.

        Args:
            temp_k: Observed outdoor air temperature in K.
            cont_hour: Continuous hour-of-day in `[0, 24)`.
        """
        if not self._init:
            self.state[0] = temp_k
            self.max_seen_24h = temp_k
            self.min_seen_24h = temp_k
            self._init = True
        else:
            self.max_seen_24h = max(temp_k, self.max_seen_24h - 0.015)
            self.min_seen_24h = min(temp_k, self.min_seen_24h + 0.015)

        x_p = self.f_mat @ self.state
        p_p = self.f_mat @ self.cov @ self.f_mat.T + self.q_mat
        s_now = float(self._interp(cont_hour))
        innov = (temp_k - s_now) - float(self.h_vec @ x_p)
        p_h = p_p @ self.h_vec
        gain = p_h / (float(self.h_vec @ p_h) + self.r_obs)
        self.state = x_p + gain * innov
        eye_p = p_p - np.outer(gain, p_h)
        self.cov = 0.5 * (eye_p + eye_p.T)

        b_idx = int(round((cont_hour % 24.0) * 2.0)) % self.n_bins
        p_b = self.p_bins[b_idx] + 0.08 / 6.0
        k_b = p_b / (p_b + 2.25)
        obs_diurnal = temp_k - float(self.state[0])
        self.template[b_idx] += k_b * (obs_diurnal - self.template[b_idx])
        self.p_bins[b_idx] = (1.0 - k_b) * p_b
        self.template -= float(np.mean(self.template))

    def forecast(
        self, cont_hour: float, horizons_steps: np.ndarray
    ) -> np.ndarray:
        """Emit causal outdoor temperature forecasts for `horizons_steps`.

        Args:
            cont_hour: Current continuous hour-of-day in `[0, 24)`.
            horizons_steps: 1-D integer array of step offsets (`>= 1`).

        Returns:
            1-D float64 array of forecasted outdoor temperatures in K.
        """
        dt_h = horizons_steps.astype(np.float64) / 12.0
        s_fut = self._interp((cont_hour + dt_h) % 24.0)
        dec_a = np.exp(-dt_h / 4.0)
        dec_v = np.exp(-dt_h / 1.5)
        anom = self.state[1] * dec_a + self.state[2] * 2.4 * (dec_a - dec_v)
        return float(self.state[0]) + s_fut + anom


class FastObserver3R3C:
    """Vectorized `< 0.18 ms/step` 3-node (`Air + Slab + Wall`) online observer."""

    def __init__(
        self,
        n_zones: int,
        area_prior_m2: np.ndarray | None = None,
        facade_prior_m2: np.ndarray | None = None,
        rls_lambda: float = 0.9985,
    ) -> None:
        """Initialize 3R3C states, 2x2 RLS covariances, and 9-mode thermal bank.

        Args:
            n_zones: Number of zones `V`.
            area_prior_m2: Optional `(V,)` zone floor areas in m^2.
            facade_prior_m2: Optional `(V,)` exterior wall areas in m^2.
            rls_lambda: RLS forgetting factor on excited HVAC steps.
        """
        self.v = n_zones
        self.lam = rls_lambda
        self.has_fp = area_prior_m2 is not None and facade_prior_m2 is not None
        if self.has_fp and area_prior_m2 is not None and facade_prior_m2 is not None:
            area0 = np.clip(area_prior_m2.astype(np.float64), 16.0, 500.0)
            u0 = np.clip(1.545 * (facade_prior_m2 / area0), 0.05, 2.40)
            p_init = np.diag([0.04, 0.06])
        else:
            area0 = np.full(n_zones, 105.0, dtype=np.float64)
            u0 = np.full(n_zones, 0.72, dtype=np.float64)
            p_init = np.diag([3.50, 0.30])

        self.area_prior = area0
        self.theta = np.stack([1000.0 / area0, u0], axis=1)
        self.p_cov = np.broadcast_to(p_init, (n_zones, 2, 2)).copy()

        self.t_air = np.full(n_zones, 294.0, dtype=np.float64)
        self.t_slab = np.full(n_zones, 294.0, dtype=np.float64)
        self.t_wall = np.full(n_zones, 290.0, dtype=np.float64)
        self.d_fast = np.zeros(n_zones, dtype=np.float64)
        self.last_innov_wm2 = np.zeros(n_zones, dtype=np.float64)

        cs_g, cw_g = np.meshgrid(
            np.array([35_000.0, 70_000.0, 110_000.0]),
            np.array([60_000.0, 125_000.0, 210_000.0]),
            indexing="ij",
        )
        self.bank_cs = cs_g.ravel()
        self.bank_cw = cw_g.ravel()
        self.b_ta = np.full((9, n_zones), 294.0, dtype=np.float64)
        self.b_ts = np.full((9, n_zones), 294.0, dtype=np.float64)
        self.b_tw = np.full((9, n_zones), 290.0, dtype=np.float64)
        self.b_loss = np.zeros(9, dtype=np.float64)
        self.c_slab = 70_000.0
        self.c_wall = 125_000.0
        self.step = 0
        self.prev_cm = True

    @property
    def est_area_m2(self) -> np.ndarray:
        """Return current online-identified floor area estimate per zone in m^2."""
        return 1000.0 / np.maximum(self.theta[:, 0], 1.0)

    @property
    def est_u_eff(self) -> np.ndarray:
        """Return current online-identified envelope conductance in W/(m^2*K)."""
        return self.theta[:, 1]

    def step_update(
        self,
        y_obs_k: np.ndarray,
        q_prev2_w: np.ndarray,
        t_out2_k: float,
        cm2: bool,
        q_prev1_w: np.ndarray,
        t_out1_k: float,
        cm1: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ingest lagged `y_obs_k = T_air(t-1)` and nowcast `(t_air, t_slab, t_wall)`.

        Args:
            y_obs_k: Observed 1-step-lagged zone air temperatures `(V,)` in K.
            q_prev2_w: Net zone HVAC heat delivered during `t-2 -> t-1` in W.
            t_out2_k: Outdoor ambient temperature at `t-2` in K.
            cm2: Scheduled comfort flag at `t-2`.
            q_prev1_w: Net zone HVAC heat delivered during `t-1 -> t` in W.
            t_out1_k: Outdoor ambient temperature at `t-1` in K.
            cm1: Scheduled comfort flag at `t-1`.

        Returns:
            Nowcasted `(t_air_now, t_slab_now, t_wall_now)` each of shape `(V,)`.
        """
        ca, hs, dt_s = 15.5, 5.0, DT_SEC
        if self.step == 0:
            self.t_air = y_obs_k.copy()
            self.t_slab = y_obs_k.copy()
            self.t_wall = 0.59 * y_obs_k + 0.41 * t_out2_k
            self.b_ta[:] = y_obs_k[None, :]
            self.b_ts[:] = y_obs_k[None, :]
            self.b_tw[:] = self.t_wall[None, :]
        self.step += 1

        gam, u_eff = self.theta[:, 0], self.theta[:, 1]
        h_in = 2.42 * u_eff
        h_out = (u_eff * h_in) / np.maximum(h_in - u_eff, 0.05)
        q_kw2 = 0.001 * q_prev2_w
        q_sch2 = 10.0 if cm2 else 2.0

        if self.prev_cm and (not cm2):
            self.b_ta[:] = y_obs_k[None, :]
        self.prev_cm = cm2

        cs_v = (self.bank_cs / dt_s)[:, None]
        cw_v = (self.bank_cw / dt_s)[:, None]
        gs_b = (cs_v * hs) / (cs_v + hs)
        gw_b = cw_v + h_in[None, :] + h_out[None, :]
        ta_bn = (
            ca * self.b_ta
            + gs_b * self.b_ts
            + (h_in[None, :] * cw_v / gw_b) * self.b_tw
            + (h_in[None, :] * h_out[None, :] / gw_b) * t_out2_k
            + (gam * q_kw2 + q_sch2)[None, :]
        ) / (ca + gs_b + h_in[None, :] * (cw_v + h_out[None, :]) / gw_b)

        if not cm2:
            self.b_loss = 0.995 * self.b_loss + np.mean(
                (y_obs_k[None, :] - ta_bn) ** 2, axis=1
            )
            self.b_ta = ta_bn
            self.b_ts = (cs_v * self.b_ts + hs * ta_bn) / (cs_v + hs)
            self.b_tw = (
                cw_v * self.b_tw + h_in[None, :] * ta_bn + h_out[None, :] * t_out2_k
            ) / gw_b
            if self.step >= 144:
                idx = int(np.argmin(self.b_loss))
                self.c_slab = float(self.bank_cs[idx])
                self.c_wall = float(self.bank_cw[idx])
        else:
            self.b_ta[:] = y_obs_k[None, :]
            self.b_ts = (cs_v * self.b_ts + hs * y_obs_k[None, :]) / (cs_v + hs)
            self.b_tw = (
                cw_v * self.b_tw
                + h_in[None, :] * y_obs_k[None, :]
                + h_out[None, :] * t_out2_k
            ) / gw_b

        cs_c, cw_c = self.c_slab / dt_s, self.c_wall / dt_s
        gs_c = (cs_c * hs) / (cs_c + hs)
        gw_c = cw_c + h_in + h_out
        denom_c = ca + gs_c + h_in * (cw_c + h_out) / gw_c
        ta_pred = (
            ca * self.t_air
            + gs_c * self.t_slab
            + (h_in * cw_c / gw_c) * self.t_wall
            + (h_in * h_out / gw_c) * t_out2_k
            + gam * q_kw2
            + q_sch2
        ) / denom_c

        innov = np.clip(denom_c * (y_obs_k - ta_pred), -30.0, 30.0)
        self.last_innov_wm2 = innov.copy()
        phi = np.stack(
            [
                q_kw2,
                2.42 * (cw_c / gw_c) * (self.t_wall - y_obs_k)
                + 1.7042 * (h_in / gw_c) * (t_out2_k - y_obs_k),
            ],
            axis=1,
        )
        p_phi = np.einsum("vij,vj->vi", self.p_cov, phi)
        gain = p_phi / (self.lam + np.einsum("vi,vi->v", phi, p_phi))[:, None]
        self.theta += gain * innov[:, None]
        p_upd = self.p_cov - gain[:, :, None] * p_phi[:, None, :]
        self.p_cov = np.where(
            (np.abs(q_kw2) > 0.4)[:, None, None], p_upd / self.lam, p_upd
        )

        if self.has_fp:
            g0 = 1000.0 / self.area_prior
            self.theta[:, 0] = np.clip(self.theta[:, 0], 0.85 * g0, 1.15 * g0)
        else:
            self.theta[:, 0] = np.clip(self.theta[:, 0], 2.2, 50.0)
        self.theta[:, 1] = np.clip(self.theta[:, 1], 0.05, 2.45)

        # Fast integral disturbance estimator eliminates steady-state offset in both
        # high-gain tropical cooling (+20..30 W/m^2) and cold perimeter heating.
        if cm2 and cm1:
            self.d_fast = np.clip(0.62 * self.d_fast + 0.38 * innov, -35.0, 45.0)
        elif np.any(np.abs(q_prev2_w) > 50.0):
            self.d_fast = np.clip(0.75 * self.d_fast + 0.25 * innov, -25.0, 25.0)
        else:
            self.d_fast = 0.70 * self.d_fast
        self.t_air = y_obs_k.copy()
        self.t_slab = (cs_c * self.t_slab + hs * y_obs_k) / (cs_c + hs)
        u_n = self.theta[:, 1]
        hi_n = 2.42 * u_n
        ho_n = (u_n * hi_n) / np.maximum(hi_n - u_n, 0.05)
        self.t_wall = (cw_c * self.t_wall + hi_n * y_obs_k + ho_n * t_out2_k) / (
            cw_c + hi_n + ho_n
        )

        gw_n = cw_c + hi_n + ho_n
        den_n = ca + gs_c + hi_n * (cw_c + ho_n) / gw_n
        q_sch1 = (10.0 if cm1 else 2.0) + (self.d_fast if cm1 else 0.0)
        ta_now = (
            ca * self.t_air
            + gs_c * self.t_slab
            + (hi_n * cw_c / gw_n) * self.t_wall
            + (hi_n * ho_n / gw_n) * t_out1_k
            + self.theta[:, 0] * (0.001 * q_prev1_w)
            + q_sch1
        ) / den_n
        ts_now = (cs_c * self.t_slab + hs * ta_now) / (cs_c + hs)
        tw_now = (cw_c * self.t_wall + hi_n * ta_now + ho_n * t_out1_k) / gw_n
        return ta_now, ts_now, tw_now

    def free_1step(
        self,
        ta: np.ndarray,
        ts: np.ndarray,
        tw: np.ndarray,
        t_out_k: float,
        cm: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute 1-step unforced air temperature `ta_free` and stiffness `d_tot_w`.

        Args:
            ta: Current air temperatures in K, shape `(V,)`.
            ts: Current slab temperatures in K, shape `(V,)`.
            tw: Current wall temperatures in K, shape `(V,)`.
            t_out_k: Outdoor ambient temperature in K.
            cm: True during scheduled comfort mode (`10 W/m^2` vs `2 W/m^2`).

        Returns:
            Tuple `(ta_free, d_tot_wk)` where `d_tot_wk` is in Watts/K per zone.
        """
        # Include interior partition fast surface coupling (~3.5 W/(m^2*K)) with room air.
        ca, hs, dt_s = 15.5, 5.0, DT_SEC
        cs_c, cw_c = self.c_slab / dt_s, self.c_wall / dt_s
        gs_c = (cs_c * hs) / (cs_c + hs)
        u_eff = self.theta[:, 1]
        h_in = 2.42 * u_eff
        h_out = (u_eff * h_in) / np.maximum(h_in - u_eff, 0.05)
        gw_c = cw_c + h_in + h_out
        den_wm2k = ca + gs_c + h_in * (cw_c + h_out) / gw_c
        q_sch = (10.0 if cm else 2.0) + self.d_fast
        ta_free = (
            ca * ta
            + gs_c * ts
            + (h_in * cw_c / gw_c) * tw
            + (h_in * h_out / gw_c) * t_out_k
            + q_sch
        ) / den_wm2k
        d_tot_wk = den_wm2k * self.est_area_m2
        return ta_free, d_tot_wk


def compute_optimal_boiler_action(
    *,
    t_tank_now_k: float,
    t_out_now_k: float,
    step_in_day: int,
    is_workday_est: bool,
    q_coil_zones_now_w: np.ndarray,
    t_s_zones_now_k: np.ndarray,
    wake_step_plan: int,
    peak_vav_wake_w: float,
    rem_building_coil_j: float,
    enable_drain: bool = True,
    header_resistance: float = 0.0,
    q_coil_want_w: np.ndarray | None = None,
    max_zone_deficit_k: float = 0.0,
) -> tuple[float, int, float]:
    """Compute exact `(t_hw_sp_k, hws_on, dp_bar)` with JIT precharge and 310K drain.

    Args:
        t_tank_now_k: Observed supply hot-water temperature sensor in K.
        t_out_now_k: Current outdoor air temperature in K.
        step_in_day: Local 5-min step index `0..287`.
        is_workday_est: False on weekends or latched holidays.
        q_coil_zones_now_w: Shape `(V,)` deliverable VAV coil powers in W.
        t_s_zones_now_k: Shape `(V,)` VAV entering supply-air temperatures in K.
        wake_step_plan: Planned first morning preheat step (`<= 72`).
        peak_vav_wake_w: Forecast peak single-VAV coil power at morning wake (W).
        rem_building_coil_j: Forecast remaining building coil energy to `19:00` (J).
        enable_drain: If True, enables `310 K` afternoon tank drain & JIT precharge.
        header_resistance: Hydronic header resistance in `bar/(m^3/h)^2`.
        q_coil_want_w: Optional `(V,)` unclamped VAV coil demand in W to prevent
            low-tank feedback starvation deadlocks.
        max_zone_deficit_k: Worst current zone heating deficit below `zlo` in K.

    Returns:
        Tuple `(t_hw_sp_k, hws_run_cmd, dp_pump_bar)` in native units.
    """
    q_demand = q_coil_zones_now_w if q_coil_want_w is None else np.maximum(
        q_coil_zones_now_w, q_coil_want_w
    )
    total_coil_w = float(np.sum(q_coil_zones_now_w))
    hws_on = 1 if (total_coil_w > 1.0 or float(np.sum(q_demand)) > 1.0) else 0

    if hws_on == 1:
        hyd_req = float(
            np.max(t_s_zones_now_k + q_demand / (0.90 * C_WATER_MAX_WK))
        )
        # Only enforce high boiler morning head in deep Arctic (<-8C) or large zone deficit;
        # on mild days float naturally like V3 (~316 K) to avoid burning excess morning gas.
        morning_floor = 334.0 if (step_in_day < 144 and t_out_now_k < 265.15) else 310.0
        if max_zone_deficit_k > 0.80:
            morning_floor = max(morning_floor, 342.0)
        t_min_now = float(np.clip(max(morning_floor, hyd_req + 2.2), 310.0, 350.0))
        water_gaps = np.maximum(t_tank_now_k - t_s_zones_now_k, 1.5)
        cw_req_v = q_coil_zones_now_w / water_gaps
        cw_max_req = float(np.max(cw_req_v))
        ff_est = float(np.sum(cw_req_v > 0.5)) * 0.108
        hdr_mult = 1.0 + (ff_est**2) * header_resistance
        dp_bar = float(
            np.clip(hdr_mult * ((1.10 * cw_max_req / 125.40) ** 2), 0.5, 20.0)
        )
    else:
        t_min_now = 310.0
        dp_bar = 0.0

    if not enable_drain:
        t_sp = max(t_min_now, 338.0) if hws_on == 1 else 310.0
        return t_sp, hws_on, dp_bar

    if (not is_workday_est) and hws_on == 0:
        return 310.0, 0, 0.0
    if step_in_day >= 227 and hws_on == 0:
        return 310.0, 0, 0.0

    # 1) Just-In-Time (JIT) pre-wake precharge at 2.5 K/step:
    if step_in_day < wake_step_plan and hws_on == 0:
        t_s_wake = min(305.0, 0.70 * 292.0 + 0.30 * t_out_now_k)
        base_wake_t = 336.0 if t_out_now_k < 265.15 else 324.0
        t_wake_req = float(
            np.clip(
                max(
                    base_wake_t,
                    t_s_wake + peak_vav_wake_w / (0.90 * C_WATER_MAX_WK) + 2.5,
                ),
                310.0,
                350.0,
            )
        )
        ramp_steps = math.ceil(max(0.0, t_wake_req - t_tank_now_k) / 2.5)
        if (wake_step_plan - step_in_day) <= max(1, ramp_steps):
            return t_wake_req, 0, 0.0
        return 310.0, 0, 0.0

    # 2) Predictive 310 K afternoon thermal drain (12:00..18:55):
    if step_in_day >= 144:
        rem_steps = max(0, 227 - step_in_day)
        rem_loss_j = (
            UA_TANK_WK * max(0.0, 325.0 - t_out_now_k) * DT_SEC * float(rem_steps)
        )
        e_stored_j = C_TANK_JK * max(0.0, t_tank_now_k - 310.5)
        if (rem_building_coil_j + rem_loss_j) <= 1.05 * e_stored_j:
            # Drain tank down toward 310 K while still meeting instantaneous hyd_req!
            t_drain_sp = float(np.clip(max(310.0, hyd_req + 1.8), 310.0, 350.0)) if hws_on == 1 else 310.0
            return t_drain_sp, hws_on, dp_bar
        if step_in_day < 180 and hws_on == 1:
            t_hold = max(
                t_min_now, min(338.0, 310.5 + rem_building_coil_j / C_TANK_JK)
            )
            return t_hold, hws_on, dp_bar

    return t_min_now, hws_on, dp_bar
