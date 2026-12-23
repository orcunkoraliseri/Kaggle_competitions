"""V8 controller: frozen V7a plus an empty-room detector and a longer empty wait.

ADAPTED FILE (Apache-2.0 Section 4(b)). `read_release_depths` follows the release
rule of the public notebook credited in `release_sensor_v8.py`. Everything else in
this file is original to this repository. Changes relative to that notebook:
  1. Its controller never acts. Its actions are computed and discarded.
  2. Its record of the last action is overwritten with what V7 really applied, so
     its room-by-room heat balance stays correct.
  3. Its release flags only widen V7's temperature targets, only in occupied mode
     and only from 13:00.
  4. The head-count it learns on the first workday also sets how long V7 waits
     before calling an unvisited building empty.

Any detector fault returns the building to plain V7 for the rest of the episode.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sb_ctrl_v7 import V7A_STABLE_PER_AHU_KWARGS, SwitchedMPCV11Policy
from sb_ctrl_v8.release_sensor_v8 import ReleaseSensorV8

RELEASE_START_H: float = 13.0
# Steps x people after which "nobody came yet" has under a 1% chance on a workday.
EMPTY_WAIT_PERSON_STEPS: float = 163.0


def empty_wait_hours(rooms: int, people_per_room: int) -> float:
    """Hours to wait before an unvisited building is called empty.

    Args:
        rooms: Number of rooms in the building.
        people_per_room: Learned number of people assigned to each room.

    Returns:
        Wait in hours, a whole number of 5-minute steps.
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
    # If the detector fell back to its base policy, these fields do not exist.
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


class SwitchedMPCV12Policy(SwitchedMPCV11Policy):
    """Frozen V7a with empty-room releases and a head-count-aware empty wait."""

    name: str = "v12_release_mpc"

    def __init__(self, meta: dict[str, Any], spec: Any) -> None:
        """Build V7a and attach the detector.

        Args:
            meta: Building metadata dictionary.
            spec: Action specification.
        """
        super().__init__(meta, spec, **V7A_STABLE_PER_AHU_KWARGS)
        self._meta: dict[str, Any] = dict(meta)
        self._spec: Any = spec
        self._v7_wait_warm_h = float(self.observer.empty_confirm_warm_h)
        self._v7_wait_cold_h = float(self.observer.empty_confirm_cold_h)
        self._v7_compute_targets = self.lead_tuner.compute_targets
        self.lead_tuner.compute_targets = self._compute_targets
        self._start_episode()

    def _start_episode(self) -> None:
        """Clear everything V8 remembers between steps."""
        self.sensor: ReleaseSensorV8 | None = None
        self.sensor_failures: int = 0
        self.sensor_error: str = ""
        self.people_per_room: int | None = None
        self._map: np.ndarray | None = None
        self._cold = np.zeros(self.n_zones, dtype=np.float64)
        self._warm = np.zeros(self.n_zones, dtype=np.float64)
        self._heat_clock: int = 10**6
        self.released_now = np.zeros(self.n_zones, dtype=bool)
        self.observer.empty_confirm_warm_h = self._v7_wait_warm_h
        self.observer.empty_confirm_cold_h = self._v7_wait_cold_h

    def reset(self) -> None:
        """Reset V7 and the detector for a new episode."""
        super().reset()
        self._start_episode()

    def _compute_targets(
        self, *, st: Any, observer: Any, zlo_c: np.ndarray, zhi_c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """V7's targets, widened for rooms the detector marks empty."""
        low, high, engaged, occupied = self._v7_compute_targets(
            st=st, observer=observer, zlo_c=zlo_c, zhi_c=zhi_c
        )
        self.released_now = np.zeros(self.n_zones, dtype=bool)
        if occupied and float(st.cont_hour) >= RELEASE_START_H:
            low = np.where(self._cold > 0.0, zlo_c - self._cold, low)
            high = np.where(self._warm > 0.0, zhi_c + self._warm, high)
            self.released_now = (self._cold > 0.0) | (self._warm > 0.0)
        return low, high, engaged, occupied

    def _sense(self, obs: np.ndarray) -> None:
        """Show the detector this observation and read which rooms are empty."""
        if self.sensor is None:
            self.sensor = ReleaseSensorV8(dict(self._meta), self._spec)
        self.sensor.get_action(obs)
        inner = self.sensor._inner
        if self._map is None or self._map.size != int(inner.nz):
            slot = {name: i for i, name in enumerate(inner.zones)}
            self._map = np.array([slot[z.vav_id] for z in self.p.zones], dtype=np.intp)
        cold, warm = read_release_depths(inner)
        self._cold, self._warm = cold[self._map], warm[self._map]

        # Latched here because the detector rebuilds `inner` when it changes branch.
        known = getattr(inner, "wb_cap_known", None)
        if known is not None:
            self.people_per_room = max(int(known), self.people_per_room or 1)
        if self.people_per_room is not None:
            wait = empty_wait_hours(self.n_zones, self.people_per_room)
            self.observer.empty_confirm_warm_h = max(self._v7_wait_warm_h, wait)
            self.observer.empty_confirm_cold_h = max(self._v7_wait_cold_h, wait)

    def _feed_back(self) -> None:
        """Replace the detector's record of its last action with V7's real one."""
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
        """Fall back to plain V7 for the rest of the episode."""
        self.sensor_failures += 1
        self.sensor_error = f"{type(err).__name__}: {err}"[:300]
        self._cold = np.zeros(self.n_zones, dtype=np.float64)
        self._warm = np.zeros(self.n_zones, dtype=np.float64)
        self.observer.empty_confirm_warm_h = self._v7_wait_warm_h
        self.observer.empty_confirm_cold_h = self._v7_wait_cold_h

    def select_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Sense, let V7 act, then tell the detector what V7 did.

        Args:
            obs: Raw normalized observation vector.

        Returns:
            V7's action dictionary.
        """
        sensing = self.sensor_failures == 0
        if sensing:
            try:
                self._sense(obs)
            except Exception as err:  # noqa: BLE001 - a sensor fault must not stop V7
                self._drop_sensor(err)
                sensing = False
        action = super().select_action(obs)
        if sensing:
            try:
                self._feed_back()
            except Exception as err:  # noqa: BLE001
                self._drop_sensor(err)
        return action
