"""Delay-compensated 2R2C per-zone thermal observer & online system calibrator.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sb_ctrl.topology import BuildingTopologyParser

AIR_RHO_CP = 1.2 * 1006.0
WATER_RHO_CP = 4.18e6
VAV_REHEAT_KV_SI = 0.108 / 3600.0
MAX_DISCHARGE_AIR_K = 308.15
MIN_DAMPER = 0.10
MIN_STATIC_PRESSURE_PA = 200.0
DESIGN_STATIC_PRESSURE_PA = 2000.0
CV_AREA_M2_DEFAULT = 0.04
FLOOR_HEIGHT_M_DEFAULT = 3.0
DT_SEC = 300.0
AIR_ALPHA_PER_M2 = AIR_RHO_CP * FLOOR_HEIGHT_M_DEFAULT / DT_SEC
SIM_SLAB_G_PER_M2 = 5.0
DEFAULT_CALIBRATED_G_PER_M2 = 10.0
TAU_BANK_H = np.array([1.5, 2.5, 4.0, 6.0, 8.0], dtype=np.float64)
BETA_BANK = 1.0 / (1.0 + 12.0 * TAU_BANK_H)


@dataclass
class StepActionContext:
    """Realized or commanded plant/VAV inputs for a single 5-min step."""

    ahu_on: np.ndarray
    t_sa: np.ndarray
    p_ahu: np.ndarray
    hws_on: int
    t_hw: float
    dp_bar: float
    damper: np.ndarray
    reheat: np.ndarray
    q_max: np.ndarray
    t_hw_cmd: float = 330.0
    t_hw_obs_at_cmd: float = 330.0


@dataclass
class ObserverState:
    """Delay-compensated zone state and calibrated thermal parameters at step t."""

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
    tau_est_h: float = 1.0
    ua_est: np.ndarray | None = None
    is_ashp: bool = False
    beta_eff: float = 0.08
    g_mass_raw: np.ndarray | None = None


def compute_hvac_terms_vec(
    *,
    ahu_on: np.ndarray,
    t_sa_by_ahu: np.ndarray,
    p_ahu: np.ndarray,
    hws_on: int,
    t_hw: float,
    dp_bar: float,
    damper: np.ndarray,
    reheat: np.ndarray,
    q_max: np.ndarray,
    ahu_max_flow: np.ndarray,
    z_ahu_idx: np.ndarray,
    n_ahus: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fully vectorized per-zone `(g_air, t_sa_zone, q_rht, q_air_ahu)`.

    Zero Python loops over zones or AHUs; matches `Vav._compute_flow_rate_demand`,
    `Vav._reheat_effectiveness`, and AHU total flow capping.
    """
    n_zones = damper.shape[0]
    if n_zones == 0 or n_ahus == 0:
        return (
            np.zeros(n_zones, dtype=np.float64),
            np.full(n_zones, 294.0, dtype=np.float64),
            np.zeros(n_zones, dtype=np.float64),
            np.zeros(n_ahus, dtype=np.float64),
        )

    on_ahu = ahu_on != 0
    on_zone = on_ahu[z_ahu_idx]
    p_eff_ahu = np.where(on_ahu, np.maximum(p_ahu, MIN_STATIC_PRESSURE_PA), 0.0)
    sqrt_p_z = np.sqrt(np.maximum(p_eff_ahu[z_ahu_idx], 0.0) / DESIGN_STATIC_PRESSURE_PA)
    d_eff = np.clip(damper, MIN_DAMPER, 1.0)
    q_unrest = np.where(on_zone, d_eff * q_max * sqrt_p_z, 0.0)

    q_sum_ahu = np.bincount(z_ahu_idx, weights=q_unrest, minlength=n_ahus)
    cap_ahu = np.maximum(ahu_max_flow, 1e-3)
    ratio_ahu = np.minimum(1.0, cap_ahu / np.maximum(q_sum_ahu, 1e-9))
    q_air_ahu = np.where(on_ahu, np.minimum(cap_ahu, q_sum_ahu), 0.0)

    q_actual = q_unrest * ratio_ahu[z_ahu_idx]
    g_air = AIR_RHO_CP * q_actual
    t_sa_zone = np.where(on_zone, t_sa_by_ahu[z_ahu_idx], 294.0)

    if int(hws_on) != 0 and dp_bar > 0.0:
        gap = np.maximum(0.0, t_hw - t_sa_zone)
        headroom = np.maximum(0.0, MAX_DISCHARGE_AIR_K - t_sa_zone)
        c_w = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(float(dp_bar), 0.0)) * np.clip(reheat, 0.0, 1.0)
        eff = np.where(
            on_zone & (gap > 1e-6) & (headroom > 0.0),
            np.minimum(1.0, np.minimum(c_w / np.maximum(g_air, 1e-6), headroom / np.maximum(gap, 1e-6))),
            0.0,
        )
        q_rht = eff * g_air * gap
    else:
        q_rht = np.zeros(n_zones, dtype=np.float64)

    return g_air, t_sa_zone, q_rht, q_air_ahu


def compute_hvac_terms(
    *,
    ahu_on: np.ndarray,
    t_sa_by_ahu: np.ndarray,
    p_ahu: np.ndarray,
    hws_on: int,
    t_hw: float,
    dp_bar: float,
    damper: np.ndarray,
    reheat: np.ndarray,
    q_max: np.ndarray,
    ahu_max_flow: np.ndarray,
    ahu_zone_indices: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compatibility wrapper building `z_ahu_idx` from `ahu_zone_indices`."""
    n_zones = damper.shape[0]
    n_ahus = len(ahu_zone_indices)
    z_ahu_idx = np.zeros(n_zones, dtype=np.intp)
    for k, idx in enumerate(ahu_zone_indices):
        if idx.size > 0:
            z_ahu_idx[idx] = k
    return compute_hvac_terms_vec(
        ahu_on=ahu_on,
        t_sa_by_ahu=t_sa_by_ahu,
        p_ahu=p_ahu,
        hws_on=hws_on,
        t_hw=t_hw,
        dp_bar=dp_bar,
        damper=damper,
        reheat=reheat,
        q_max=q_max,
        ahu_max_flow=ahu_max_flow,
        z_ahu_idx=z_ahu_idx,
        n_ahus=n_ahus,
    )


def predict_1step(
    t_air: np.ndarray,
    t_mass: np.ndarray,
    alpha: np.ndarray,
    g_mass: np.ndarray,
    q_load: np.ndarray,
    g_air: np.ndarray,
    t_sa_zone: np.ndarray,
    q_rht: np.ndarray,
    beta_mass: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """1-step delay-compensated 2R2C thermal transition (fixed-beta slab filter; Phase 3D-2 upgrades to energy-balance slab)."""
    denom = alpha + g_mass + g_air
    t_air_next = (
        alpha * t_air + g_mass * t_mass + g_air * t_sa_zone + q_rht + q_load
    ) / np.maximum(denom, 1e-6)
    t_mass_next = (1.0 - beta_mass) * t_mass + beta_mass * t_air_next
    return t_air_next, t_mass_next


def _build_vec_reader(
    parser: BuildingTopologyParser,
    indices: list[int | None],
    default: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid_pos = [i for i, idx in enumerate(indices) if idx is not None]
    obs_idx = np.array([indices[i] for i in valid_pos], dtype=np.intp)
    pos_arr = np.array(valid_pos, dtype=np.intp)
    means = np.array([parser._obs_norms[indices[i]].mean for i in valid_pos], dtype=np.float64)
    stds = np.array([parser._obs_norms[indices[i]].std for i in valid_pos], dtype=np.float64)
    return pos_arr, obs_idx, means, stds


class ZoneThermalObserver:
    """1-step delay-compensated 2R2C zone thermal observer (legacy fixed-beta or calibrated energy-balance tau-bank)."""

    def __init__(
        self,
        parser: BuildingTopologyParser,
        beta_mass: float = 0.08,
        *,
        calibrated_mode: bool = False,
        default_tau_h: float = 4.0,
        mass_g_per_m2: float = DEFAULT_CALIBRATED_G_PER_M2,
    ) -> None:
        self.p = parser
        self.beta_mass = beta_mass
        self.calibrated_mode = bool(calibrated_mode)
        self.default_tau_h = float(default_tau_h)
        self.mass_g_per_m2 = float(mass_g_per_m2)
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

        # Precompute vectorized observation extractors (zero Python zone loops per step)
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
        if self.calibrated_mode:
            self.alpha0 = AIR_ALPHA_PER_M2 * areas
            self.g_mass0 = self.mass_g_per_m2 * areas
        else:
            self.alpha0 = 12.06 * areas
            self.g_mass0 = 1.0 * self.alpha0
        self._ua_prior = np.clip(0.85 * areas * (0.20 + 0.80 * exposures), 4.0, 600.0)
        self._default_tau_idx = int(np.argmin(np.abs(TAU_BANK_H - self.default_tau_h)))

        self.reset()

    def reset(self) -> None:
        self.step = 0
        self.kappa = np.ones(self.n_zones, dtype=np.float64)
        self.alpha = self.alpha0.copy()
        self.g_mass = self.g_mass0.copy()
        self.q_load = np.zeros(self.n_zones, dtype=np.float64)
        self.t_air_prev = np.full(self.n_zones, 294.0, dtype=np.float64)
        self.t_mass_prev = np.full(self.n_zones, 294.0, dtype=np.float64)
        self.ahu_max_flow_est = np.full(self.n_ahus, 20.0 if self.calibrated_mode else 8.67, dtype=np.float64)
        self._flow_cap_hits = np.zeros(self.n_ahus, dtype=np.int32)
        self._flow_cap_initialized = False
        self._prev1: StepActionContext | None = None
        self._prev2: StepActionContext | None = None
        self._last_t_out: float = 290.0
        self._last_t_hw_obs: float = 330.0
        self._last_dow: int = -1
        self._last_hour: float = -1.0
        self._max_occ_today: float = 0.0
        self._occ_zero: float = 0.0
        self._occ_zero_seen_unocc: bool = False
        self._last_innov_mae: float = 0.0
        # Calibrated tau-bank + UA + ASHP detection state
        n_m = TAU_BANK_H.size
        self._tm_bank = np.full((n_m, self.n_zones), 294.0, dtype=np.float64)
        self._qb_bank = np.zeros((n_m, self.n_zones), dtype=np.float64)
        self._bank_mae_ema = np.full(n_m, 0.25, dtype=np.float64)
        self._best_tau_idx = self._default_tau_idx
        self.ua_est = self._ua_prior.copy()
        self._ashp_hits = 0
        self._is_ashp = False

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
        """Replace prev1 actuator/sensor placeholders with actual telemetry from step t-1."""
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
                    elif self.calibrated_mode:
                        if q_unrest_ahu[k] > f_obs * 1.05 and f_obs >= 2.0:
                            self._flow_cap_hits[k] += 1
                            if self._flow_cap_hits[k] >= 3:
                                self.ahu_max_flow_est[k] = float(0.8 * self.ahu_max_flow_est[k] + 0.2 * f_obs)
                        else:
                            self._flow_cap_hits[k] = 0
                    elif q_unrest_ahu[k] > f_obs * 1.03 and f_obs >= 2.0:
                        self.ahu_max_flow_est[k] = float(0.7 * self.ahu_max_flow_est[k] + 0.3 * f_obs)

    def update(
        self,
        s_obs: np.ndarray,
        cont_hour: float,
        dow: int,
        cm_now: bool,
        num_occ: float,
    ) -> ObserverState:
        """Assimilate delayed telemetry `y_obs(t) = T_true(t-1)` and nowcast `T_true(t)`."""
        y_obs, q_max = self._read_zones_obs(s_obs)

        if not self._flow_cap_initialized:
            if self.n_zones > 0 and self.n_ahus > 0:
                q_sum_ahu = np.bincount(self.z_ahu_idx, weights=q_max, minlength=self.n_ahus)
                if self.calibrated_mode:
                    self.ahu_max_flow_est = np.maximum(20.0, q_sum_ahu)
                else:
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

        # Causal zero-lag ASHP detection (m6): boiler tank has large thermal inertia, ASHP snaps to setpoint
        if self.calibrated_mode and self._prev1 is not None and self._prev1.hws_on != 0:
            if abs(self._prev1.t_hw_cmd - self._prev1.t_hw_obs_at_cmd) > 2.0:
                if abs(t_hw_obs - self._prev1.t_hw_cmd) < 0.15:
                    self._ashp_hits += 1
                    if self._ashp_hits >= 3:
                        self._is_ashp = True
                else:
                    self._ashp_hits = max(0, self._ashp_hits - 1)
        self._last_t_hw_obs = t_hw_obs

        # Self-calibrate zero-occupancy level & track daily occupancy (invariant to c >= 0)
        raw_occ = float(num_occ) if math.isfinite(num_occ) else 0.0
        if self.step == 0:
            if (not cm_now) or (raw_occ <= 0.0):
                self._occ_zero = min(0.0, raw_occ)
                self._occ_zero_seen_unocc = True
            else:
                self._occ_zero = 0.0
                self._occ_zero_seen_unocc = False
        else:
            if not cm_now:
                self._occ_zero = min(self._occ_zero, raw_occ)
                self._occ_zero_seen_unocc = True
            elif raw_occ < self._occ_zero:
                self._occ_zero = raw_occ

        z0 = self._occ_zero
        if -0.99999 < z0 < -1e-6:
            c_est = -z0 / (1.0 + z0)
            num_occ_est = max(0.0, raw_occ * (c_est + 1.0) + c_est)
        else:
            num_occ_est = max(0.0, raw_occ - z0)
        is_occ_present = (raw_occ > z0 + 1e-5) and (num_occ_est > 0.05)

        if dow != self._last_dow or (cont_hour < 4.0 and self._last_hour > 20.0):
            self._max_occ_today = 0.0
        self._last_dow = dow
        self._last_hour = cont_hour
        if is_occ_present and num_occ_est > self._max_occ_today:
            self._max_occ_today = num_occ_est

        ms = float(self.p.morning_start_hour)
        es = float(self.p.evening_start_hour)
        holiday_check_h = ms + 1.75
        depart_check_h = max(ms + 7.5, es - 5.5)

        is_holiday = (
            self._occ_zero_seen_unocc
            and (dow < 5)
            and (cont_hour >= holiday_check_h)
            and (self._max_occ_today <= 0.0)
            and (not is_occ_present)
        )
        all_departed = (
            self._occ_zero_seen_unocc
            and (cont_hour >= depart_check_h)
            and (self._max_occ_today > 0.0)
            and (not is_occ_present)
        )

        if self.calibrated_mode:
            return self._update_calibrated(
                s_obs=s_obs,
                y_obs=y_obs,
                q_max=q_max,
                t_out=t_out,
                t_hw_obs=t_hw_obs,
                cm_now=cm_now,
                is_holiday=is_holiday,
                all_departed=all_departed,
            )

        if self.step == 0 or self._prev1 is None:
            self.t_air_prev = y_obs.copy()
            self.t_mass_prev = y_obs.copy()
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
            t_air_now, t_mass_now = predict_1step(
                self.t_air_prev,
                self.t_mass_prev,
                self.alpha,
                self.g_mass,
                self.q_load,
                g_1,
                t_sa_1,
                q_rht_1,
                beta_mass=self.beta_mass,
            )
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
            t_pred_1, _ = predict_1step(
                self.t_air_prev,
                self.t_mass_prev,
                self.alpha,
                self.g_mass,
                self.q_load,
                g_2,
                t_sa_2,
                q_rht_2,
                beta_mass=self.beta_mass,
            )
            err = y_obs - t_pred_1
            self._last_innov_mae = float(np.mean(np.abs(err))) if self.n_zones > 0 else 0.0

            t_free_prev = (self.alpha * self.t_air_prev + self.g_mass * self.t_mass_prev + self.q_load) / np.maximum(
                self.alpha + self.g_mass, 1e-6
            )
            hvac_shift = t_pred_1 - t_free_prev
            kap_mask = (np.abs(hvac_shift) > 0.8) & (np.abs(err) < 8.0)
            if np.any(kap_mask):
                rel = np.clip(-err[kap_mask] / hvac_shift[kap_mask], -0.5, 0.5)
                self.kappa[kap_mask] = np.clip(self.kappa[kap_mask] * (1.0 + 0.08 * rel), 0.35, 3.0)
                self.alpha = self.kappa * self.alpha0
                self.g_mass = self.kappa * self.g_mass0

            res_w = (self.alpha + self.g_mass + g_2) * np.clip(err, -6.0, 6.0)
            self.q_load = np.clip(self.q_load + 0.35 * res_w, -30000.0, 30000.0)

            t_mass_1 = (1.0 - self.beta_mass) * self.t_mass_prev + self.beta_mass * y_obs
            self.t_air_prev = y_obs
            self.t_mass_prev = t_mass_1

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
            t_air_now, t_mass_now = predict_1step(
                self.t_air_prev,
                self.t_mass_prev,
                self.alpha,
                self.g_mass,
                self.q_load,
                g_1,
                t_sa_1,
                q_rht_1,
                beta_mass=self.beta_mass,
            )

        t_free_next = (self.alpha * t_air_now + self.g_mass * t_mass_now + self.q_load) / np.maximum(
            self.alpha + self.g_mass, 1e-6
        )

        return ObserverState(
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
            tau_est_h=1.0,
            ua_est=self.ua_est,
            is_ashp=False,
            beta_eff=self.beta_mass,
            g_mass_raw=self.g_mass,
        )

    def _update_calibrated(
        self,
        *,
        s_obs: np.ndarray,
        y_obs: np.ndarray,
        q_max: np.ndarray,
        t_out: float,
        t_hw_obs: float,
        cm_now: bool,
        is_holiday: bool,
        all_departed: bool,
    ) -> ObserverState:
        """Exact coupled energy-balance 2R2C observer with vectorized online tau-bank and causal UA."""
        beta_col = BETA_BANK[:, None]
        g_eff_bank = (1.0 - beta_col) * (self.kappa * self.g_mass0)[None, :]

        if self.step == 0 or self._prev1 is None:
            self.t_air_prev = y_obs.copy()
            self._tm_bank[:] = y_obs[None, :]
            self._qb_bank[:] = 0.0
            self.t_mass_prev = y_obs.copy()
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
            m = self._best_tau_idx
            g_m_eff = g_eff_bank[m]
            q_load_1 = self.ua_est * (t_out - self.t_air_prev) + self._qb_bank[m]
            t_air_now = (
                self.alpha * self.t_air_prev + g_m_eff * self._tm_bank[m] + g_1 * t_sa_1 + q_rht_1 + q_load_1
            ) / np.maximum(self.alpha + g_m_eff + g_1, 1e-6)
            t_mass_now = (1.0 - BETA_BANK[m]) * self._tm_bank[m] + BETA_BANK[m] * t_air_now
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
            else:
                mae_step = np.zeros(TAU_BANK_H.size, dtype=np.float64)

            cur_m = self._best_tau_idx
            # Adapt effective thermal capacitance scale kappa (captures slab/partition/masonry coupling)
            if self.n_zones > 0:
                g_m_cur = g_eff_bank[cur_m]
                t_free_prev = (self.alpha * self.t_air_prev + g_m_cur * self._tm_bank[cur_m] + q_load_bank[cur_m]) / np.maximum(
                    self.alpha + g_m_cur, 1e-6
                )
                hvac_shift = t_pred_bank[cur_m] - t_free_prev
                err_cur = err_bank[cur_m]
                kap_mask = (np.abs(hvac_shift) > 0.8) & (np.abs(err_cur) < 8.0)
                if np.any(kap_mask):
                    rel = np.clip(-err_cur[kap_mask] / hvac_shift[kap_mask], -0.5, 0.5)
                    kap_lo, kap_hi = (0.55, 2.2) if self.p.floor_plan_matched else (0.35, 3.0)
                    self.kappa[kap_mask] = np.clip(self.kappa[kap_mask] * (1.0 + 0.06 * rel), kap_lo, kap_hi)
                    self.alpha = self.kappa * self.alpha0
                    g_eff_bank = (1.0 - beta_col) * (self.kappa * self.g_mass0)[None, :]

            # Causal per-zone UA estimation during unoccupied steady/cool-down periods
            if (not cm_now or is_holiday) and self.n_zones > 0:
                g_m_cur = g_eff_bank[cur_m]
                q_env_obs = (
                    self.alpha * (y_obs - self.t_air_prev)
                    + g_m_cur * (y_obs - self._tm_bank[cur_m])
                    - g_2 * (t_sa_2 - y_obs)
                    - q_rht_2
                )
                dt_out = t_out - y_obs
                ua_mask = (np.abs(dt_out) > 5.0) & (np.abs(y_obs - self.t_air_prev) < 3.0)
                if np.any(ua_mask):
                    safe_dt = np.where(ua_mask, dt_out, 1.0)
                    ua_sample = np.clip(q_env_obs / safe_dt, 2.0, 4.0 * self.area_m2_prior)
                    self.ua_est = np.where(ua_mask, 0.98 * self.ua_est + 0.02 * ua_sample, self.ua_est)

            # Update disturbance bias and exact energy-balance slab posterior for all tau hypotheses
            res_w_bank = denom_bank * np.clip(err_bank, -6.0, 6.0)
            self._qb_bank = np.clip(self._qb_bank + 0.35 * res_w_bank, -25000.0, 25000.0)
            self._tm_bank = (1.0 - beta_col) * self._tm_bank + beta_col * y_obs[None, :]

            if self.step >= 48 and self.n_zones > 0:
                self._best_tau_idx = int(np.argmin(self._bank_mae_ema))
            m = self._best_tau_idx
            self._last_innov_mae = float(mae_step[m]) if self.n_zones > 0 else 0.0

            self.t_air_prev = y_obs
            self.t_mass_prev = self._tm_bank[m]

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
            g_m_eff = g_eff_bank[m]
            q_load_1 = self.ua_est * (t_out - self.t_air_prev) + self._qb_bank[m]
            t_air_now = (
                self.alpha * self.t_air_prev + g_m_eff * self.t_mass_prev + g_1 * t_sa_1 + q_rht_1 + q_load_1
            ) / np.maximum(self.alpha + g_m_eff + g_1, 1e-6)
            t_mass_now = (1.0 - BETA_BANK[m]) * self.t_mass_prev + BETA_BANK[m] * t_air_now

        m = self._best_tau_idx
        g_m_eff = g_eff_bank[m]
        q_load_next = self.ua_est * (t_out - t_air_now) + self._qb_bank[m]
        self.g_mass = g_m_eff
        self.q_load = q_load_next
        t_free_next = (self.alpha * t_air_now + g_m_eff * t_mass_now + q_load_next) / np.maximum(
            self.alpha + g_m_eff, 1e-6
        )

        return ObserverState(
            step=self.step,
            t_air_now=t_air_now,
            t_mass_now=t_mass_now,
            t_free_next=t_free_next,
            alpha=self.alpha,
            g_mass=g_m_eff,
            q_load=q_load_next,
            kappa=self.kappa,
            q_max=q_max,
            ahu_max_flow=self.ahu_max_flow_est,
            t_out=t_out,
            t_hw_obs=t_hw_obs,
            is_holiday=is_holiday,
            all_departed=all_departed,
            last_innov_mae=self._last_innov_mae,
            tau_est_h=float(TAU_BANK_H[m]),
            ua_est=self.ua_est,
            is_ashp=self._is_ashp,
            beta_eff=float(BETA_BANK[m]),
            g_mass_raw=self._slab_g_raw * self.kappa,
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
