"""Fix C: deep night cooling only when it is predicted to pay.

Each night, per air handler, the observer's room model compares V7's night cooling
with a later, deeper setting. The deep one is used only if next-day cooling saved
is worth at least 1.5 times the extra fan energy. Once a room reaches its night
target its damper stays shut until morning.
Rules: `reports/v10_preregistration.md`, section 2.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sb_ctrl.observer import AIR_RHO_CP, DESIGN_STATIC_PRESSURE_PA, MIN_DAMPER
from sb_ctrl.policies.supervisory import (
    ELEC_CARBON_KG_KWH,
    GAS_CARBON_KG_KWH,
    MAX_ELEC_KW_PER_AHU,
    MAX_GAS_KW_PER_AHU,
    WEEKDAY_PRICE_USD_KWH,
    WEEKEND_PRICE_USD_KWH,
)
from sb_ctrl_v7.plant_solver_v7 import (
    COOLING_COP,
    FAN_EFFICIENCY,
    RECIRC_CAP,
    AhuPlanV7,
    PlantSolverV7,
)
from scripts.v10.lead_tuner_v10 import outdoor_path

DEEP_WINDOW_H: float = 6.0
DEEP_FLOOR_K: float = 0.5
MIN_PAYBACK: float = 1.5
STEP_S: float = 300.0


def electric_weight(hour: float, dow: int, t_out_ema: float) -> float:
    """Score cost of one electric kW at a given hour (V7's cost and carbon terms).

    Args:
        hour: Hour of day.
        dow: Day of week, Monday = 0.
        t_out_ema: 24-hour mean outdoor temperature (K), which sets the gas price.

    Returns:
        Relative electric weight; only ratios between hours matter.
    """
    h = int(math.floor(hour)) % 24
    p_e = (WEEKEND_PRICE_USD_KWH if dow >= 5 else WEEKDAY_PRICE_USD_KWH)[h]
    c_e = ELEC_CARBON_KG_KWH[h]
    gas = 8.90 if t_out_ema < 280.0 else (6.90 if t_out_ema > 295.0 else 7.72)
    p_g = gas / 293.07107
    cost_den = MAX_ELEC_KW_PER_AHU * p_e + MAX_GAS_KW_PER_AHU * p_g
    carb_den = MAX_ELEC_KW_PER_AHU * c_e + MAX_GAS_KW_PER_AHU * GAS_CARBON_KG_KWH
    return float(p_e / cost_den + c_e / carb_den)


class PlantSolverV10(PlantSolverV7):
    """V7's plant solver with a nightly choice of cooling depth."""

    @classmethod
    def from_v7(cls, solver: PlantSolverV7) -> "PlantSolverV10":
        """Copy a configured V7 solver and add the nightly choice."""
        new = cls.__new__(cls)
        new.__dict__.update(solver.__dict__)
        new._v7_window_h = float(solver.flush_window_h)
        new._v7_floor_k = float(solver.flush_floor_k)
        new.reset()
        return new

    def reset(self) -> None:
        """Reset V7's state and the nightly choices."""
        super().reset()
        n = self.n_ahus
        self._deep: list[bool | None] = [None] * n
        self._shut: list[np.ndarray | None] = [None] * n
        self._cool_wh = np.zeros(n, dtype=np.float64)
        self._cool_value = np.zeros(n, dtype=np.float64)
        self._last_occ_step = np.full(n, -(10**9), dtype=np.int64)
        self.nights_deep: int = 0
        self.nights_default: int = 0

    def _simulate_night(
        self,
        z_idx: np.ndarray,
        st: Any,
        observer: Any,
        out: np.ndarray,
        c_lo: np.ndarray,
        window_h: float,
        floor_k: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Roll the room model to opening time under one night-cooling setting.

        Args:
            z_idx: Rooms of this air handler.
            st: Current `ObserverV7State`.
            observer: `ObserverV7`.
            out: Outdoor temperature per step until opening.
            c_lo: Comfort minimum of these rooms (K).
            window_h: Hours before opening when cooling may start.
            floor_k: Night target above the comfort minimum (K).

        Returns:
            Room and slab temperatures at opening, and weighted fan energy (Wh).
        """
        temp = st.t_air_now[z_idx].copy()
        mass = st.t_mass_now[z_idx].copy()
        gain, coup = st.gain[z_idx], st.coupling[z_idx]
        load = st.load_now[z_idx]
        flow = (
            AIR_RHO_CP
            * st.q_max[z_idx]
            * math.sqrt(self.flush_pressure_pa / DESIGN_STATIC_PRESSURE_PA)
        )
        fan_w = self.flush_pressure_pa / FAN_EFFICIENCY * 2.0 / AIR_RHO_CP
        # Neighbouring rooms are held at their present temperature.
        if observer.nb_mat is not None:
            nb_in = observer.nb_kw * (observer.nb_mat[z_idx] @ st.t_air_now)
            nb_d = observer.nb_kw * observer.nb_deg[z_idx]
        else:
            nb_in, nb_d = 0.0, 0.0
        shut = np.zeros(z_idx.size, dtype=bool)
        running = False
        fan_cost = 0.0
        n = out.size
        for i in range(n):
            cond = np.zeros(z_idx.size, dtype=np.float64)
            if (n - i) / 12.0 <= window_h:
                shut |= temp <= c_lo + floor_k
                need = self.flush_delta_k + (0.0 if running else 1.5)
                running = bool(
                    np.any(~shut) and out[i] <= float(np.mean(temp[~shut])) - need
                )
                if running:
                    cond = flow * np.where(shut, MIN_DAMPER, 1.0)
                    hour = st.cont_hour + i / 12.0
                    day = (st.dow + int(hour // 24)) % 7
                    fan_cost += (
                        float(cond.sum())
                        * fan_w
                        * electric_weight(hour % 24.0, day, st.t_out_ema_24h)
                        / 12.0
                    )
            temp = (temp + gain * (cond * out[i] + coup * mass + load + nb_in)) / (
                1.0 + gain * (cond + coup + nb_d)
            )
            mass = mass + observer.mass_rate * (temp - mass)
        return temp, mass, fan_cost

    def _choose_deep(
        self, k: int, z_idx: np.ndarray, st: Any, observer: Any, c_lo: np.ndarray
    ) -> bool:
        """Decide whether late, deep night cooling pays for this air handler.

        The saving cannot exceed the mechanical cooling the air handler used on its
        last working day, so buildings that barely cool gain nothing.
        """
        if self._cool_wh[k] <= 0.0:
            return False
        n = max(1, int(round(float(st.hours_to_start) * 12.0)))
        out = outdoor_path(observer, st.t_out_mean, st.cont_hour, n)
        base = self._simulate_night(
            z_idx, st, observer, out, c_lo, self._v7_window_h, self._v7_floor_k
        )
        deep = self._simulate_night(
            z_idx, st, observer, out, c_lo, DEEP_WINDOW_H, DEEP_FLOOR_K
        )
        air_j = STEP_S / np.maximum(st.gain[z_idx], 1e-12)
        slab_j = st.coupling[z_idx] * STEP_S / max(observer.mass_rate, 1e-9)
        stored_wh = (
            float(np.sum(air_j * (base[0] - deep[0]) + slab_j * (base[1] - deep[1])))
            / 3600.0
        )
        saved_wh = min(max(stored_wh, 0.0), float(self._cool_wh[k]))
        day_weight = float(self._cool_value[k] / self._cool_wh[k])
        value = saved_wh / COOLING_COP * day_weight
        return value > 0.0 and value >= MIN_PAYBACK * (deep[2] - base[2])

    def dispatch_ahu(self, **kw: Any) -> AhuPlanV7:
        """Run V7's dispatch with tonight's cooling setting for this air handler."""
        st, k, z_idx = kw["st"], int(kw.get("ahu_idx", 0)), kw["z_idx"]
        self.flush_window_h = self._v7_window_h
        self.flush_floor_k = self._v7_floor_k
        if st.cm_now or kw["engaged"]:
            if st.cm_now:
                self._deep[k], self._shut[k] = None, None
            plan = super().dispatch_ahu(**kw)
            self._record_cooling(k, z_idx, st, float(kw["outside"]), plan)
            return plan

        c_lo = kw["c_lo_band"][z_idx]
        may_flush = (
            self.enable_night_flush
            and st.step - self.last_cool_step <= 288 * 4
            and st.step - self.last_heat_step > 288
            and 0.0 < st.hours_to_start <= self._v7_window_h
        )
        if may_flush and self._deep[k] is None:
            deep = self._choose_deep(k, z_idx, st, kw["observer"], c_lo)
            self._deep[k] = deep
            self.nights_deep += int(deep)
            self.nights_default += int(not deep)
        if self._deep[k]:
            self.flush_window_h = DEEP_WINDOW_H
            self.flush_floor_k = DEEP_FLOOR_K
        plan = super().dispatch_ahu(**kw)
        if plan.run != 1:
            return plan
        return self._keep_shut(k, z_idx, st, c_lo, kw, plan)

    def _keep_shut(
        self,
        k: int,
        z_idx: np.ndarray,
        st: Any,
        c_lo: np.ndarray,
        kw: dict[str, Any],
        plan: AhuPlanV7,
    ) -> AhuPlanV7:
        """Hold dampers shut for rooms that already reached tonight's target."""
        done = st.t_air_now[z_idx] <= c_lo + self.flush_floor_k
        shut = self._shut[k]
        shut = done if shut is None else (shut | done)
        self._shut[k] = shut
        if shut.all():
            self._flushing[k] = False
            n = z_idx.size
            return AhuPlanV7(
                run=0,
                pressure=0.0,
                setpoint=float(kw["sat_max"]),
                recirc=RECIRC_CAP,
                damper=np.full(n, MIN_DAMPER, dtype=np.float64),
                conductance=np.zeros(n, dtype=np.float64),
                supply=np.full(n, float(kw["outside"]), dtype=np.float64),
                coil=np.zeros(n, dtype=np.float64),
                miss_k=0.0,
            )
        damper = np.where(shut, MIN_DAMPER, plan.damper)
        plan.conductance = plan.conductance * damper / plan.damper
        plan.damper = damper
        return plan

    def _record_cooling(
        self, k: int, z_idx: np.ndarray, st: Any, outside: float, plan: AhuPlanV7
    ) -> None:
        """Add up the last working day's mechanical cooling and its value."""
        if not st.cm_now:
            return
        # A gap of over an hour since the last occupied step means a new day.
        if st.step - self._last_occ_step[k] > 12:
            self._cool_wh[k] = 0.0
            self._cool_value[k] = 0.0
        self._last_occ_step[k] = st.step
        if plan.run != 1:
            return
        flow = plan.conductance
        back = float(np.sum(flow * st.t_air_now[z_idx]) / max(float(flow.sum()), 1e-9))
        mixed = plan.recirc * back + (1.0 - plan.recirc) * outside
        cooling_wh = float(np.sum(flow * np.maximum(mixed - plan.supply, 0.0))) / 12.0
        self._cool_wh[k] += cooling_wh
        self._cool_value[k] += cooling_wh * electric_weight(
            st.cont_hour, st.dow, st.t_out_ema_24h
        )
