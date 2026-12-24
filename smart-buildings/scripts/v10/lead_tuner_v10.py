"""Fix A: start morning heating early enough before extreme cold.

On nights below -5 C the observer's room model predicts how long full heating
needs to bring each air handler's rooms to the comfort minimum. Heating starts
once that time, with a 10% margin, equals the time left. It can only start
earlier than V7, never later. Rules: `reports/v10_preregistration.md`, section 2.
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
)
from sb_ctrl_v7.lead_tuner_v7 import MorningLeadTunerV7
from sb_ctrl_v7.plant_solver_v7 import COIL_WK, RECIRC_CAP

COLD_GATE_K: float = 268.15
MAX_LEAD_H: float = 16.0
LEAD_MARGIN: float = 1.1
FULL_PRESSURE_PA: float = 2000.0


def outdoor_path(observer: Any, t_now: float, cont_hour: float, n: int) -> np.ndarray:
    """Outdoor temperature for the next `n` steps from the observer's past days.

    Args:
        observer: `ObserverV7`, whose buffer row 0 is today and 1-3 are past days.
        t_now: Current outdoor temperature (K).
        cont_hour: Current hour of day.
        n: Number of 5-minute steps ahead.

    Returns:
        Array of shape `(n,)`. Slots without history keep `t_now`.
    """
    past = observer._fc_buf[1:]
    seen = np.isfinite(past)
    count = seen.sum(axis=0)
    clim = np.where(seen, past, 0.0).sum(axis=0) / np.maximum(count, 1)
    slot = int(round(cont_hour * 12.0)) % 288
    if count[slot] == 0:
        return np.full(n, t_now, dtype=np.float64)
    ahead = (slot + 1 + np.arange(n)) % 288
    return np.where(count[ahead] > 0, t_now + clim[ahead] - clim[slot], t_now)


class MorningLeadTunerV10(MorningLeadTunerV7):
    """V7's morning start with a predicted full-heating lead on very cold nights."""

    dp_max: float = 12.0
    water_k: float = 320.0
    force_max_lead: bool = False

    @classmethod
    def from_v7(
        cls,
        tuner: MorningLeadTunerV7,
        *,
        dp_max: float,
        boiler_k: float,
        water_max_k: float,
        force_max_lead: bool = False,
    ) -> "MorningLeadTunerV10":
        """Copy a configured V7 tuner and add the predictor.

        Args:
            tuner: Tuner built by V7 with its frozen settings.
            dp_max: Highest hot-water pump pressure (bar).
            boiler_k: Hot-water temperature V7 uses while heating with a boiler.
            water_max_k: Hot-water temperature used with a heat pump.
            force_max_lead: Diagnostic only. Always start `MAX_LEAD_H` early.

        Returns:
            The new tuner, reset.
        """
        new = cls.__new__(cls)
        state = {k: v for k, v in tuner.__dict__.items() if k != "compute_targets"}
        new.__dict__.update(state)
        new._v7_cap_h = float(tuner.cold_lead_max_h)
        new.dp_max = float(dp_max)
        new.boiler_k = float(boiler_k)
        new.water_max_k = float(water_max_k)
        new.force_max_lead = bool(force_max_lead)
        new.reset()
        return new

    def reset(self) -> None:
        """Reset V7's state and the predictor's."""
        super().reset()
        self.cold_lead_max_h = self._v7_cap_h
        self.predicted_h = np.zeros(max(1, self.n_ahus), dtype=np.float64)
        self.early_latches: int = 0

    def predict_heating_hours(
        self, st: Any, observer: Any, target: np.ndarray, limit_h: float
    ) -> np.ndarray:
        """Hours of full heating each air handler needs to reach `target`.

        Args:
            st: Current `ObserverV7State`.
            observer: `ObserverV7` (wall links, slab rate, outdoor history).
            target: Per-room comfort minimum (K).
            limit_h: Longest time simulated.

        Returns:
            Hours per air handler, `limit_h` if the target is not reached.
        """
        n = max(1, int(math.ceil(limit_h * 12.0)))
        out = outdoor_path(observer, st.t_out_mean, st.cont_hour, n)
        ahu = observer.z_ahu_idx
        n_k = self.n_ahus
        size = np.maximum(np.bincount(ahu, minlength=n_k), 1)
        full = AIR_RHO_CP * st.q_max * math.sqrt(
            FULL_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA
        )
        least = MIN_DAMPER * full
        water = self.water_max_k if st.is_ashp else max(self.boiler_k, st.t_hw_obs)
        hot = min(MAX_DISCHARGE_AIR_K, water)
        coil_k = COIL_WK * math.sqrt(max(self.dp_max, 1.0))
        nb_d = observer.nb_kw * observer.nb_deg if observer.nb_mat is not None else 0.0
        tie = st.coupling + nb_d

        temp = st.t_air_now.copy()
        mass = st.t_mass_now.copy()
        hours = np.full(n_k, float(limit_h), dtype=np.float64)
        reached = np.bincount(ahu, minlength=n_k) == 0
        hours[reached] = 0.0
        for i in range(n + 1):
            cold = np.bincount(ahu, weights=(temp < target), minlength=n_k) > 0
            now = ~cold & ~reached
            hours[now] = i / 12.0
            reached |= now
            if i == n or reached.all():
                break
            back = np.bincount(ahu, weights=temp, minlength=n_k) / size
            supply = (RECIRC_CAP * back + (1.0 - RECIRC_CAP) * out[i])[ahu]
            water_cap = coil_k * np.maximum(water - supply, 0.0)
            lift = np.maximum(hot - supply, 0.5)
            cond = np.clip(water_cap / lift, least, full)
            coil = np.minimum(cond * lift, water_cap)
            nb_in = (
                observer.nb_kw * (observer.nb_mat @ temp)
                if observer.nb_mat is not None
                else 0.0
            )
            temp = (
                temp
                + st.gain
                * (coil + cond * supply + st.coupling * mass + st.load_now + nb_in)
            ) / (1.0 + st.gain * (cond + tie))
            mass = mass + observer.mass_rate * (temp - mass)
        return hours

    def compute_targets(
        self, *, st: Any, observer: Any, zlo_c: np.ndarray, zhi_c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Latch air handlers that must start now, then run V7's own logic."""
        self.cold_lead_max_h = self._v7_cap_h
        if self.n_zones > 0 and self.n_ahus > 0 and not st.cm_now:
            wait = float(st.hours_to_start)
            latched = self.ahu_preheat_latched[: self.n_ahus]
            very_cold = (not st.is_warm_regime) and st.t_out_mean < COLD_GATE_K
            # Keep the longer cap while latched, or V7 would drop a long preheat
            # as soon as the night warms a little.
            if wait <= MAX_LEAD_H and (very_cold or latched.any()):
                self.cold_lead_max_h = MAX_LEAD_H
            if very_cold and 0.0 < wait <= MAX_LEAD_H and not latched.all():
                if self.force_max_lead:
                    hours = np.full(self.n_ahus, MAX_LEAD_H)
                else:
                    hours = self.predict_heating_hours(
                        st, observer, zlo_c, wait / LEAD_MARGIN
                    )
                self.predicted_h[: self.n_ahus] = hours
                start = (wait <= LEAD_MARGIN * hours + 1e-9) & ~latched
                self.early_latches += int(start.sum())
                latched |= start
        return super().compute_targets(
            st=st, observer=observer, zlo_c=zlo_c, zhi_c=zhi_c
        )
