"""Version 4 (`v8`) physics-exact observer overlay over frozen `CalibratedObserverV3`.

Implements three verified Stage 4A improvements without modifying frozen `src/sb_ctrl/`
or `src/sb_ctrl_v3/`:
  1. `fix_tsa_echo`: Replaces the cooling-coil-only `305.0 K` `supply_air_temperature`
     setpoint echo (`observer_v2.py:265`) with exact `min(T_mix_flow, SAT_obs)`.
  2. `PR #3` flow-weighted return air temperature (`last_t_ret_flow`) per AHU.
  3. `enable_edge_hygiene`: Day-0 `06:00` `obs_0` zero-occupancy baseline calibration
     and observed-headcount (`N_max`)-scaled Bayesian holiday posterior.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sb_ctrl.observer import (
    DESIGN_STATIC_PRESSURE_PA,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
)
from sb_ctrl.topology import BuildingTopologyParser
from sb_ctrl_v3.observer_v3 import CalibratedObserverV3, ObserverStateV3


class ObserverV4(CalibratedObserverV3):
    """Thin physics-exact V4 observer subclassing frozen `CalibratedObserverV3`.

    Attributes:
        fix_tsa_echo: When True, corrects the `305 K` heating supply-air sensor echo.
        enable_edge_hygiene: When True, enables Day-0 zero-occupancy calibration and
            `N_max`-scaled Bayesian holiday posterior.
        last_t_ret_flow: Latest per-AHU airflow-weighted return air temperature (K).
    """

    def __init__(
        self,
        topology: BuildingTopologyParser,
        *,
        fix_tsa_echo: bool = True,
        enable_edge_hygiene: bool = True,
        **v3_kwargs: Any,
    ) -> None:
        """Initialize `ObserverV4` over a parsed `BuildingTopologyParser`.

        Args:
            topology: Parsed building topology (works with or without `floor_plan`).
            fix_tsa_echo: Correct `supply_air_temperature_sensor` heating echo.
            enable_edge_hygiene: Enable Day-0 zero-occ baseline & `N_max` holiday law.
            **v3_kwargs: Keyword arguments forwarded to `CalibratedObserverV3`.
        """
        super().__init__(topology, **v3_kwargs)
        self.fix_tsa_echo: bool = bool(fix_tsa_echo)
        self.enable_edge_hygiene: bool = bool(enable_edge_hygiene)
        self._rec_prev1: np.ndarray = np.full(self.n_ahus, 0.70, dtype=np.float64)
        self._rec_prev2: np.ndarray = np.full(self.n_ahus, 0.70, dtype=np.float64)
        self._t_out_prev1: float = 290.0
        self._t_out_prev2: float = 290.0
        self._y_obs_cur: np.ndarray = np.full(self.n_zones, 294.0, dtype=np.float64)
        self.last_t_ret_flow: np.ndarray = np.full(
            self.n_ahus, 294.0, dtype=np.float64
        )

    def reset(self) -> None:
        """Reset observer state for a new episode."""
        super().reset()
        self._rec_prev1 = np.full(self.n_ahus, 0.70, dtype=np.float64)
        self._rec_prev2 = np.full(self.n_ahus, 0.70, dtype=np.float64)
        self._t_out_prev1 = 290.0
        self._t_out_prev2 = 290.0
        self._y_obs_cur = np.full(self.n_zones, 294.0, dtype=np.float64)
        self.last_t_ret_flow = np.full(self.n_ahus, 294.0, dtype=np.float64)

    def record_recirc_and_oat(self, rec_cmd: np.ndarray, t_out: float) -> None:
        """Record commanded recirculation ratios and ambient temperature for lag-1.

        Args:
            rec_cmd: Per-AHU commanded recirculation ratios in `[0, 1]`.
            t_out: Observed outdoor air temperature (K).
        """
        self._rec_prev2 = self._rec_prev1.copy()
        self._rec_prev1 = np.clip(np.asarray(rec_cmd, dtype=np.float64), 0.0, 0.70)
        self._t_out_prev2 = float(self._t_out_prev1)
        self._t_out_prev1 = float(t_out) if math.isfinite(t_out) else self._t_out_prev1

    def compute_flow_t_ret(
        self,
        t_zones: np.ndarray,
        damper: np.ndarray,
        q_max: np.ndarray,
        p_ahu: np.ndarray,
        ahu_on: np.ndarray,
    ) -> np.ndarray:
        """Compute exact PR #3 airflow-weighted return air temperature per AHU.

        Args:
            t_zones: Per-zone air temperatures (K), shape `(V,)`.
            damper: Per-zone VAV damper positions in `[0, 1]`, shape `(V,)`.
            q_max: Per-zone VAV maximum airflows (m^3/s), shape `(V,)`.
            p_ahu: Per-AHU static pressures (Pa), shape `(K,)`.
            ahu_on: Per-AHU binary run status `{0, 1}`, shape `(K,)`.

        Returns:
            Per-AHU return air temperatures (K), shape `(K,)`, falling back to
            area-weighted averages when an AHU is OFF or has negligible total flow.
        """
        k_n = self.n_ahus
        if k_n == 0 or self.n_zones == 0:
            return np.full(k_n, 294.0, dtype=np.float64)
        p_eff = np.maximum(p_ahu, MIN_STATIC_PRESSURE_PA)
        q_z = (
            np.clip(damper, MIN_DAMPER, 1.0)
            * np.maximum(q_max, 1e-4)
            * np.sqrt(p_eff[self.z_ahu_idx] / DESIGN_STATIC_PRESSURE_PA)
        )
        q_z = np.where(ahu_on[self.z_ahu_idx] != 0, q_z, 0.0)
        num = np.bincount(self.z_ahu_idx, weights=q_z * t_zones, minlength=k_n)
        den = np.bincount(self.z_ahu_idx, weights=q_z, minlength=k_n)
        area_num = np.bincount(
            self.z_ahu_idx, weights=self.area_m2_prior * t_zones, minlength=k_n
        )
        area_den = np.bincount(
            self.z_ahu_idx, weights=self.area_m2_prior, minlength=k_n
        )
        t_area = area_num / np.maximum(area_den, 1e-6)
        return np.where(den > 1e-6, num / np.maximum(den, 1e-6), t_area)

    def _refresh_prev1_from_obs(self, s_obs: np.ndarray) -> None:
        """Refresh `prev1` telemetry while correcting the `305 K` `T_sa` echo bug.

        Args:
            s_obs: Sanitized normalized observation vector.
        """
        if not self.fix_tsa_echo:
            super()._refresh_prev1_from_obs(s_obs)
            return

        prev1 = self._prev1
        if prev1 is None:
            return
        t_sa_saved = prev1.t_sa.copy()
        super()._refresh_prev1_from_obs(s_obs)
        on_mask = prev1.ahu_on != 0
        if self._sat_obs.size > 0 and self.n_ahus > 0:
            sat_vals = (
                s_obs[self._sat_obs].astype(np.float64) * self._sat_std
                + self._sat_mean
            )
            m = on_mask[self._sat_pos] & (sat_vals >= 230.0) & (sat_vals <= 340.0)
            if np.any(m):
                t_ret_flow = self.compute_flow_t_ret(
                    self._y_obs_cur,
                    prev1.damper,
                    prev1.q_max,
                    prev1.p_ahu,
                    prev1.ahu_on,
                )
                self.last_t_ret_flow = t_ret_flow.copy()
                rec_eff = np.clip(self._rec_prev1, 0.0, 0.70)
                t_mix_true = (
                    rec_eff * t_ret_flow + (1.0 - rec_eff) * self._t_out_prev1
                )
                pos = self._sat_pos[m]
                # AirHandler has a cooling coil only: T_sa_true = min(T_mix, SAT_sp).
                t_sa_phys = np.minimum(t_mix_true[pos], sat_vals[m])
                t_sa_phys = np.where(
                    np.isfinite(t_sa_phys), t_sa_phys, t_sa_saved[pos]
                )
                prev1.t_sa[pos] = t_sa_phys

    def _update_bayesian_occupancy(
        self, cont_hour: float, dow: int, cm_now: bool, num_occ: float
    ) -> tuple[float, bool, bool, bool, bool, float, float]:
        """Update occupancy state with Day-0 zero calibration and `N_max` holiday law.

        Args:
            cont_hour: Continuous local hour in `[0, 24)`.
            dow: Day of week (`0 = Mon .. 6 = Sun`).
            cm_now: Whether current timestamp is in scheduled comfort mode.
            num_occ: Observed raw building-wide occupancy signal.

        Returns:
            Tuple `(p_holiday, is_holiday, is_holiday_full, all_departed,
            all_departed_full, num_occ_est, n_tot_est)`.
        """
        if not self.enable_edge_hygiene:
            return super()._update_bayesian_occupancy(cont_hour, dow, cm_now, num_occ)

        raw_occ = float(num_occ) if math.isfinite(num_occ) else 0.0
        ms = float(self.p.morning_start_hour)
        step_was_zero = self.step == 0
        res = super()._update_bayesian_occupancy(cont_hour, dow, cm_now, num_occ)
        if (
            step_was_zero
            and cm_now
            and abs(cont_hour - ms) <= 0.12
            and raw_occ <= 1e-3
        ):
            # obs_0 at 06:00 reset queries [05:55, 06:00) == 0 identically in sbsim.
            self._occ_zero = raw_occ
            self._occ_zero_seen_unocc = True

        (
            p_holiday,
            is_holiday,
            is_holiday_full,
            all_departed,
            all_departed_full,
            num_occ_est,
            n_tot_est,
        ) = res

        # Replace V3's artificial min(8.0, ...) cap with observed headcount scale.
        if (
            cm_now
            and dow < 5
            and (not self._occ_seen_today)
            and self._occ_sensor_verified
            and self._empty_steps_since_arr_start > 0
        ):
            if self._workdays_seen >= 1 and self._max_occ_episode >= 8.0:
                eff_n = min(
                    60.0, max(float(self.n_zones), 0.70 * self._max_occ_episode)
                )
            else:
                eff_n = min(30.0, max(8.0, 0.80 * float(self.n_zones)))
            logit = math.log(0.042 / 0.958) - (
                float(self._empty_steps_since_arr_start)
                * eff_n
                * math.log(35.0 / 36.0)
            )
            p_holiday = 1.0 / (1.0 + math.exp(-float(np.clip(logit, -30.0, 30.0))))
            is_holiday = bool(p_holiday >= 0.90)
            is_holiday_full = bool(p_holiday >= 0.992)

        return (
            p_holiday,
            is_holiday,
            is_holiday_full,
            all_departed,
            all_departed_full,
            num_occ_est,
            n_tot_est,
        )

    def update(
        self,
        s_obs: np.ndarray,
        cont_hour: float,
        dow: int,
        cm_now: bool,
        num_occ: float,
    ) -> ObserverStateV3:
        """Assimilate current observation and refresh flow-weighted `T_ret`.

        Args:
            s_obs: Sanitized normalized observation vector.
            cont_hour: Continuous local hour in `[0, 24)`.
            dow: Day of week (`0 = Mon .. 6 = Sun`).
            cm_now: Whether current timestamp is in scheduled comfort mode.
            num_occ: Observed building-wide occupancy count.

        Returns:
            Updated `ObserverStateV3` snapshot.
        """
        y_obs, _ = self._read_zones_obs(s_obs)
        self._y_obs_cur = y_obs.copy()
        st = super().update(s_obs, cont_hour, dow, cm_now, num_occ)
        if self._prev1 is not None and self.n_ahus > 0:
            self.last_t_ret_flow = self.compute_flow_t_ret(
                st.t_air_now,
                self._prev1.damper,
                self._prev1.q_max,
                self._prev1.p_ahu,
                self._prev1.ahu_on,
            )
        elif self.n_ahus > 0 and self.n_zones > 0:
            area_num = np.bincount(
                self.z_ahu_idx,
                weights=self.area_m2_prior * st.t_air_now,
                minlength=self.n_ahus,
            )
            area_den = np.bincount(
                self.z_ahu_idx, weights=self.area_m2_prior, minlength=self.n_ahus
            )
            self.last_t_ret_flow = area_num / np.maximum(area_den, 1e-6)
        return st
