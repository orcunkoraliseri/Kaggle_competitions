"""V8 diagnostic candidates: frozen V7 plus up to three additions.

DIAGNOSTIC ONLY. Nothing here is a submission package. `src/sb_ctrl_v8/` may be
written only after the pre-registered stop rules pass on `balanced-30`.

Additions, each switchable so its effect can be read separately:
  1. Detector (`use_detector`): the public notebook's empty-room detector runs
     beside V7 as a silent sensor. V7 widens the temperature targets of rooms it
     marks empty, only in occupied mode and only from 13:00.
  2. Night cooling (`late_deep_flush`): starts at most 6 h before opening instead
     of 10 h, and cools to 0.5 K above the comfort minimum instead of 2.0 K.
  3. Empty-building wait (`adaptive_wait`): waits longer before calling a building
     empty when few people work there. People per room is learned from the first
     workday's peak head-count, never read from the scenario.

Third-party notice (Apache License 2.0): the detector is `OptSplitV4` from
https://www.kaggle.com/code/fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916
(base: zhk567/smart-buildings-fused-heat-balance-controller, with
vitorhugobarbedo/round-2-v9, nmindui/smartbuildingbynmindui and
mors1337/sb26-stop-heating). It is imported unmodified from
`scripts/v5/e1_public_ref/optsplitv4_extracted.py`. Changes made here: its actions
are discarded, its release flags drive V7's targets, and its record of the last
action is overwritten with what V7 actually applied.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
import sys
from typing import Any

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl_v7 import (  # noqa: E402
    SwitchedMPCV11Policy,
    V7A_STABLE_PER_AHU_KWARGS,
    compute_v7_hash,
)
from scripts.v5.e1_public_ref.optsplitv4_extracted import (  # noqa: E402
    OptSplitV4,
    V4_CLEAN_COLD_PARAMS,
)

EXPECTED_V7_HASH: str = "ec3490f849fe6378"

RELEASE_START_H: float = 13.0
LATE_FLUSH_WINDOW_H: float = 6.0
DEEP_FLUSH_FLOOR_K: float = 0.5
# Steps x people after which "nobody came yet" has under a 1% chance on a workday.
EMPTY_WAIT_PERSON_STEPS: float = 163.0


class RealOptSplitV4(OptSplitV4):
    """Public notebook with the tuned settings its last cell applies.

    The repo's earlier `OptSplitV4BenchPolicy` left `PARAMS` empty, so older
    `OptSplitV4` numbers do not describe the public 0.00916 entry.
    """

    PARAMS: dict[str, Any] = dict(V4_CLEAN_COLD_PARAMS)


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
        inner: Active sub-policy of `OptSplitV4`, or its plain fallback.

    Returns:
        `(cold, warm)` arrays in the detector's room order; zero means "keep".
    """
    n = int(inner.nz)
    cold = np.zeros(n, dtype=np.float64)
    warm = np.zeros(n, dtype=np.float64)
    # If the notebook fell back to its base policy, these fields do not exist.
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


class V8CandidatePolicy(SwitchedMPCV11Policy):
    """Frozen V7a plus the switchable V8 additions."""

    name: str = "v8_diag_candidate"

    def __init__(
        self,
        meta: dict[str, Any],
        spec: Any,
        *,
        use_detector: bool = False,
        late_deep_flush: bool = False,
        adaptive_wait: bool = False,
    ) -> None:
        """Build V7a and attach the requested additions.

        Args:
            meta: Building metadata dictionary.
            spec: Action specification.
            use_detector: Release rooms the public detector marks empty.
            late_deep_flush: Use the later and deeper night cooling.
            adaptive_wait: Scale the empty-building wait to the head-count.
        """
        if adaptive_wait and not use_detector:
            raise ValueError("adaptive_wait learns the head-count from the detector")
        super().__init__(meta, spec, **V7A_STABLE_PER_AHU_KWARGS)
        self._meta: dict[str, Any] = dict(meta)
        self._spec: Any = spec
        self.use_detector = bool(use_detector)
        self.late_deep_flush = bool(late_deep_flush)
        self.adaptive_wait = bool(adaptive_wait)
        if self.late_deep_flush:
            self.solver.flush_window_h = LATE_FLUSH_WINDOW_H
            self.solver.flush_floor_k = DEEP_FLUSH_FLOOR_K
        self._v7_wait_warm_h = float(self.observer.empty_confirm_warm_h)
        self._v7_wait_cold_h = float(self.observer.empty_confirm_cold_h)
        self._v7_compute_targets = self.lead_tuner.compute_targets
        self.lead_tuner.compute_targets = self._compute_targets
        self._start_episode()

    def _start_episode(self) -> None:
        """Clear everything the additions remember between steps."""
        self.sensor: OptSplitV4 | None = None
        self.sensor_failures: int = 0
        self.sensor_error: str = ""
        self.people_per_room: int | None = None
        self._map: np.ndarray | None = None
        self._cold = np.zeros(self.n_zones, dtype=np.float64)
        self._warm = np.zeros(self.n_zones, dtype=np.float64)
        self._heat_clock: int = 10**6
        self.released_now = np.zeros(self.n_zones, dtype=bool)
        self.early_release_steps: int = 0
        self.observer.empty_confirm_warm_h = self._v7_wait_warm_h
        self.observer.empty_confirm_cold_h = self._v7_wait_cold_h

    def reset(self) -> None:
        """Reset V7 and the additions for a new episode."""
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
        if occupied:
            marked = (self._cold > 0.0) | (self._warm > 0.0)
            if float(st.cont_hour) >= RELEASE_START_H:
                low = np.where(self._cold > 0.0, zlo_c - self._cold, low)
                high = np.where(self._warm > 0.0, zhi_c + self._warm, high)
                self.released_now = marked
            else:
                self.early_release_steps += int(np.sum(marked))
        return low, high, engaged, occupied

    def _sense(self, obs: np.ndarray) -> None:
        """Show the detector this observation and read which rooms are empty."""
        if self.sensor is None:
            self.sensor = RealOptSplitV4(dict(self._meta), self._spec)
        self.sensor.get_action(obs)
        inner = self.sensor._inner
        if self._map is None or self._map.size != int(inner.nz):
            slot = {name: i for i, name in enumerate(inner.zones)}
            self._map = np.array(
                [slot[z.vav_id] for z in self.p.zones], dtype=np.intp
            )
        cold, warm = read_release_depths(inner)
        self._cold, self._warm = cold[self._map], warm[self._map]

        # Latched here because the notebook rebuilds `inner` when it changes branch.
        known = getattr(inner, "wb_cap_known", None)
        if known is not None:
            self.people_per_room = max(int(known), self.people_per_room or 1)
        if self.adaptive_wait and self.people_per_room is not None:
            wait = empty_wait_hours(self.n_zones, self.people_per_room)
            self.observer.empty_confirm_warm_h = max(self._v7_wait_warm_h, wait)
            self.observer.empty_confirm_cold_h = max(self._v7_wait_cold_h, wait)

    def _feed_back(self) -> None:
        """Replace the detector's record of its last action with V7's real one."""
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
        """Fall back to plain V7 releases for the rest of the episode."""
        self.sensor_failures += 1
        self.sensor_error = f"{type(err).__name__}: {err}"[:300]
        self._cold = np.zeros(self.n_zones, dtype=np.float64)
        self._warm = np.zeros(self.n_zones, dtype=np.float64)

    def select_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Sense, let V7 act, then tell the detector what V7 did.

        Args:
            obs: Raw normalized observation vector.

        Returns:
            V7's action dictionary.
        """
        sensing = self.use_detector and self.sensor_failures == 0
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


class NotebookPolicy:
    """Public notebook with its real settings, driven through our runner API."""

    name: str = "optsplitv4_real_settings"

    def __init__(self, meta: dict[str, Any], spec: Any) -> None:
        """Store what is needed to rebuild the notebook each episode."""
        self._meta = dict(meta)
        self._spec = spec
        self.reset()

    def reset(self) -> None:
        """Start a fresh notebook controller."""
        self.sensor: OptSplitV4 = RealOptSplitV4(dict(self._meta), self._spec)

    def select_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Return the notebook's own action."""
        act = self.sensor.get_action(obs)
        return {
            "continuous_action": np.asarray(act["continuous_action"], np.float32),
            "discrete_action": np.asarray(act["discrete_action"], np.int32),
        }


ARMS: dict[str, dict[str, Any] | None] = {
    "V7a_Base": {},
    "Notebook_Real": None,
    "V7_Detector": {"use_detector": True},
    "V8_DetFlush": {"use_detector": True, "late_deep_flush": True},
    "V8_DetWait": {"use_detector": True, "adaptive_wait": True},
    "V8_Full": {
        "use_detector": True,
        "late_deep_flush": True,
        "adaptive_wait": True,
    },
}


def make_arm(arm: str, meta: dict[str, Any], spec: Any) -> Any:
    """Build one diagnostic arm.

    Args:
        arm: Key of `ARMS`.
        meta: Building metadata dictionary.
        spec: Action specification.

    Returns:
        Policy exposing `reset()` and `select_action(obs)`.
    """
    kwargs = ARMS[arm]
    if kwargs is None:
        return NotebookPolicy(meta, spec)
    return V8CandidatePolicy(meta, spec, **kwargs)


def compute_v8_diag_hash() -> str:
    """Fingerprint of everything that decides an arm's actions."""
    h = hashlib.sha256()
    h.update(compute_v7_hash().encode())
    for rel in (
        "scripts/v5/e1_public_ref/optsplitv4_extracted.py",
        "scripts/v8/v8_candidate.py",
    ):
        h.update(rel.encode() + b"\x00")
        h.update((REPO_ROOT / rel).read_bytes() + b"\x00")
    return h.hexdigest()[:16]
