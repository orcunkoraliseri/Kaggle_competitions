"""V9 controller: frozen V7a plus bounded empty-room releases.

ADAPTED FILE (Apache-2.0 Section 4(b)). `read_release_depths` follows the release
rule of the public notebook credited in `release_sensor_v9.py`. Everything else in
this file is original to this repository. Changes relative to that notebook:
  1. Its controller never acts; its unused plant grid search is skipped.
  2. Its record of the last action is overwritten with what V7 really applied, so
     its room-by-room heat balance stays correct.
  3. Its release flags only widen V7's temperature targets in occupied mode from
     13:00, capped at 3.0 K for both heating and cooling.
  4. Releases are suppressed in V7's warm cooling regime when learned occupancy
     capacity is at least two people per room.
  5. Widened lower comfort bounds are passed through `_read_comfort_bands` so
     released cold rooms do not falsely trigger V7's must-run or boiler checks.
  6. The head-count it learns sets how long V7 waits before calling an unvisited
     building empty.
  7. Any raised or internally swallowed detector fault is logged and immediately
     returns the building to plain V7 for that step and the rest of the episode.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sb_ctrl_v7 import V7A_STABLE_PER_AHU_KWARGS, SwitchedMPCV11Policy
from sb_ctrl_v9.release_sensor_v9 import ReleaseSensorV9

RELEASE_START_H: float = 13.0
# Steps x people after which "nobody came yet" has under a 1% chance on a workday.
EMPTY_WAIT_PERSON_STEPS: float = 163.0
# Hard depth cap (K) on heating and cooling empty-room releases.
RELEASE_DEPTH_CAP_K: float = 3.0


def empty_wait_hours(rooms: int, people_per_room: int) -> float:
    """Hours to wait before an unvisited building is called empty.

    Args:
        rooms: Number of rooms in the building.
        people_per_room: Learned number of people assigned to each room.

    Returns:
        Wait duration in hours, quantized to whole 5-minute steps.
    """
    people = max(1, int(rooms) * int(people_per_room))
    return math.ceil(EMPTY_WAIT_PERSON_STEPS / people) / 12.0


def read_release_depths(inner: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the detector's per-room heating and cooling release depths (K).

    Args:
        inner: Active sub-policy of the detector, or its plain fallback.

    Returns:
        `(cold, warm)` arrays in the detector's room order; zero means "keep".
    """
    n = int(inner.nz)
    cold = np.zeros(n, dtype=np.float64)
    warm = np.zeros(n, dtype=np.float64)
    if not hasattr(inner, "wb_rel_cold"):
        return cold, warm
    if not inner.wb_dead:
        cold = inner.wb_rel_cold.astype(np.float64).copy()
        warm = inner.wb_rel_warm.astype(np.float64).copy()
    if (not inner.sense_dead) and (not inner.day_off) and inner.leaving:
        gone = np.asarray(inner.released, dtype=bool)
        cold = np.where(gone, np.maximum(cold, inner.WB_DET_COLD), cold)
        warm = np.where(gone, np.maximum(warm, inner.WB_DET_WARM), warm)
    return cold, warm


class SwitchedMPCV13Policy(SwitchedMPCV11Policy):
    """Frozen V7a with bounded empty-room releases and strict fault fallback."""

    name: str = "v13_bounded_release_mpc"

    def __init__(
        self,
        meta: dict[str, Any],
        spec: Any,
        *,
        enable_additions: bool = True,
    ) -> None:
        """Build frozen V7a and attach the V9 silent release detector.

        Args:
            meta: Building metadata dictionary.
            spec: Action specification dictionary from environment/gateway.
            enable_additions: If `False`, disables all V9 additions so the
                policy executes bit-for-bit identical V7a.
        """
        super().__init__(meta, spec, **V7A_STABLE_PER_AHU_KWARGS)
        self._enable_additions: bool = bool(enable_additions)
        self._meta: dict[str, Any] = dict(meta)
        self._spec: Any = spec
        self._v7_wait_warm_h: float = float(self.observer.empty_confirm_warm_h)
        self._v7_wait_cold_h: float = float(self.observer.empty_confirm_cold_h)
        self._v7_observer_update = self.observer.update
        self.observer.update = self._observer_update
        self._v7_compute_targets = self.lead_tuner.compute_targets
        self.lead_tuner.compute_targets = self._compute_targets
        self._start_episode()

    def _start_episode(self) -> None:
        """Clear all V9 episode state and restore V7 empty-wait defaults."""
        self.sensor: ReleaseSensorV9 | None = None
        self.sensor_failures: int = 0
        self.swallowed_sensor_errors: int = 0
        self.sensor_error: str = ""
        self.people_per_room: int | None = None
        self._map: np.ndarray | None = None
        self._cold = np.zeros(self.n_zones, dtype=np.float64)
        self._warm = np.zeros(self.n_zones, dtype=np.float64)
        self._eff_cold = np.zeros(self.n_zones, dtype=np.float64)
        self._eff_warm = np.zeros(self.n_zones, dtype=np.float64)
        self._raw_c_lo: float = 294.15
        self._raw_c_hi: float = 297.15
        self._last_st: Any = None
        self._heat_clock: int = 10**6
        self.released_now = np.zeros(self.n_zones, dtype=bool)
        self.observer.empty_confirm_warm_h = self._v7_wait_warm_h
        self.observer.empty_confirm_cold_h = self._v7_wait_cold_h

    def reset(self) -> None:
        """Reset V7 and the V9 detector for a new episode."""
        super().reset()
        self._start_episode()

    def _observer_update(self, s_obs: np.ndarray) -> Any:
        """Run V7's observer update and cache the step state for band checks.

        Args:
            s_obs: Sanitized observation array.

        Returns:
            Current `ObserverV7State`.
        """
        st = self._v7_observer_update(s_obs)
        self._last_st = st
        return st

    def _active_release_depths(self, st: Any) -> tuple[np.ndarray, np.ndarray]:
        """Compute gated release depths for the current V7 observer state.

        Args:
            st: Current `ObserverV7State` or `None`.

        Returns:
            Tuple `(eff_cold, eff_warm)` of non-negative depths in Kelvin.
        """
        zeros = np.zeros(self.n_zones, dtype=np.float64)
        if (
            (not self._enable_additions)
            or self.sensor_failures > 0
            or st is None
            or (not st.cm_now)
            or st.is_empty_confirmed
            or float(st.cont_hour) < RELEASE_START_H
        ):
            return zeros, zeros

        rem_h = (self.lead_tuner.evening_start_hour - float(st.cont_hour)) % 24.0
        if (
            self.lead_tuner.eos_skip_steps > 0
            and rem_h <= (self.lead_tuner.eos_skip_steps / 12.0 + 1e-3)
        ):
            return zeros, zeros

        # Edit 2: no release in cooling weather when rooms hold >= 2 people.
        if (
            bool(st.is_warm_regime)
            and self.people_per_room is not None
            and self.people_per_room >= 2
        ):
            return zeros, zeros

        return self._cold, self._warm

    def _read_comfort_bands(
        self, s_obs: np.ndarray, c_lo: float, c_hi: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return comfort bounds, widening `zlo_c` for released cold rooms.

        Repair 2: passing widened `zlo_c` prevents released cold rooms from
        falsely triggering V7's `must_run` rule or inflating HWS `max_cold_gap`.
        `zhi_c` stays unshifted so V7's `last_cool_step` night-flush memory is
        unaffected.

        Args:
            s_obs: Sanitized observation array.
            c_lo: Scalar comfort lower bound (K).
            c_hi: Scalar comfort upper bound (K).

        Returns:
            Per-zone `(zlo, zhi)` comfort arrays (K).
        """
        _ = s_obs
        self._raw_c_lo = float(c_lo)
        self._raw_c_hi = float(c_hi)
        eff_cold, eff_warm = self._active_release_depths(self._last_st)
        self._eff_cold = eff_cold
        self._eff_warm = eff_warm
        zlo = np.full(self.n_zones, c_lo, dtype=np.float64)
        zhi = np.full(self.n_zones, c_hi, dtype=np.float64)
        if np.any(eff_cold > 0.0):
            zlo = zlo - eff_cold
        return zlo, zhi

    def _compute_targets(
        self, *, st: Any, observer: Any, zlo_c: np.ndarray, zhi_c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Compute V7 targets and apply bounded afternoon room releases.

        Args:
            st: Current `ObserverV7State`.
            observer: Parent `ObserverV7`.
            zlo_c: Per-zone comfort lower bounds (K), already widened on release.
            zhi_c: Per-zone comfort upper bounds (K).

        Returns:
            Tuple `(low, high, engaged, occupied)`.
        """
        low, high, engaged, occupied = self._v7_compute_targets(
            st=st, observer=observer, zlo_c=zlo_c, zhi_c=zhi_c
        )
        self.released_now = np.zeros(self.n_zones, dtype=bool)
        if occupied and float(st.cont_hour) >= RELEASE_START_H:
            if np.any(self._eff_cold > 0.0):
                low = np.where(
                    self._eff_cold > 0.0,
                    self._raw_c_lo - self._eff_cold,
                    low,
                )
            if np.any(self._eff_warm > 0.0):
                high = np.where(
                    self._eff_warm > 0.0,
                    self._raw_c_hi + self._eff_warm,
                    high,
                )
            self.released_now = (self._eff_cold > 0.0) | (self._eff_warm > 0.0)
        return low, high, engaged, occupied

    def _sense(self, obs: np.ndarray) -> bool:
        """Step the silent detector, check for swallowed faults, and read depths.

        Args:
            obs: Raw normalized observation vector.

        Returns:
            `True` if sensing succeeded cleanly; `False` if dropped to plain V7.
        """
        if self.sensor is None:
            self.sensor = ReleaseSensorV9(dict(self._meta), self._spec)
        self.sensor.get_action(obs)
        swallowed = self.sensor.check_swallowed_error()
        if swallowed is not None:
            self.swallowed_sensor_errors += 1
            self._drop_sensor(RuntimeError(swallowed))
            return False

        inner = self.sensor._inner
        if self._map is None or self._map.size != int(inner.nz):
            slot = {name: i for i, name in enumerate(inner.zones)}
            self._map = np.array(
                [slot[z.vav_id] for z in self.p.zones], dtype=np.intp
            )

        cold, warm = read_release_depths(inner)
        # Edit 1: cap both heating and cooling release depths at 3.0 K.
        cold = np.clip(cold, 0.0, RELEASE_DEPTH_CAP_K)
        warm = np.clip(warm, 0.0, RELEASE_DEPTH_CAP_K)
        self._cold = cold[self._map]
        self._warm = warm[self._map]

        # Latch learned occupancy capacity across branch switches and on Day 1.
        known = getattr(inner, "wb_cap_known", None)
        if known is not None:
            self.people_per_room = max(int(known), self.people_per_room or 1)
        else:
            wb_peak = float(getattr(inner, "wb_peak", 0.0))
            if wb_peak > float(inner.nz) + 1e-6:
                inferred = int(
                    math.ceil(wb_peak / max(1, int(inner.nz)) - 1e-9)
                )
                self.people_per_room = max(inferred, self.people_per_room or 1)

        if self.people_per_room is not None:
            wait = empty_wait_hours(self.n_zones, self.people_per_room)
            self.observer.empty_confirm_warm_h = max(self._v7_wait_warm_h, wait)
            self.observer.empty_confirm_cold_h = max(self._v7_wait_cold_h, wait)
        return True

    def _feed_back(self) -> None:
        """Overwrite the detector's last action record with V7's real action."""
        assert self.sensor is not None and self._map is not None
        inner = self.sensor._inner
        rec = self.observer.applied[-1]
        n = int(inner.nz)
        cond = np.zeros(n, dtype=np.float64)
        supply = np.full(n, 290.0, dtype=np.float64)
        coil = np.zeros(n, dtype=np.float64)
        cond[self._map] = rec.conductance
        supply[self._map] = rec.supply_temp
        coil[self._map] = rec.coil_w
        if inner.applied:
            last = inner.applied[-1]
            inner.applied[-1] = (cond, supply, coil, last[3], last[4])
        self._heat_clock = 0 if float(coil.sum()) > 1.0 else self._heat_clock + 1
        inner.heat_clock = self._heat_clock
        flow = cond / inner.AIR_WK
        if np.any(flow > 0.0):
            inner.last_flow = np.where(flow > 0.0, flow, 1e-3)

    def _drop_sensor(self, err: Exception) -> None:
        """Fall back to plain V7 immediately and for the rest of the episode.

        Args:
            err: Exception or wrapped swallowed-error description.
        """
        self.sensor_failures += 1
        self.sensor_error = f"{type(err).__name__}: {err}"[:300]
        self._cold = np.zeros(self.n_zones, dtype=np.float64)
        self._warm = np.zeros(self.n_zones, dtype=np.float64)
        self._eff_cold = np.zeros(self.n_zones, dtype=np.float64)
        self._eff_warm = np.zeros(self.n_zones, dtype=np.float64)
        self.released_now = np.zeros(self.n_zones, dtype=bool)
        self.observer.empty_confirm_warm_h = self._v7_wait_warm_h
        self.observer.empty_confirm_cold_h = self._v7_wait_cold_h

    def select_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Sense, run V7, and feed V7's applied action back to the detector.

        Args:
            obs: Raw normalized observation vector.

        Returns:
            V7's action dictionary.
        """
        sensing = self._enable_additions and (self.sensor_failures == 0)
        if sensing:
            try:
                sensing = self._sense(obs)
            except Exception as err:  # noqa: BLE001 - sensor fault must not stop V7
                self._drop_sensor(err)
                sensing = False
        action = super().select_action(obs)
        if sensing:
            try:
                self._feed_back()
            except Exception as err:  # noqa: BLE001
                self._drop_sensor(err)
        return action
