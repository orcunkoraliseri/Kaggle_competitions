"""V10 candidate: frozen V9 plus three switchable fixes (Step 1 only).

With every switch off this is V9, bit for bit. The submission package
`src/sb_ctrl_v10/` is written only after Step 1, with the fixes that survive.
Rules: `reports/v10_preregistration.md`.
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any

import numpy as np

from sb_ctrl_v9 import SwitchedMPCV13Policy, compute_v9_hash
from scripts.v10.lead_tuner_v10 import MorningLeadTunerV10
from scripts.v10.plant_solver_v10 import PlantSolverV10
from scripts.v10.release_sensor_v10 import ReleaseSensorV10

HERE: pathlib.Path = pathlib.Path(__file__).resolve().parent
CODE: tuple[str, ...] = (
    "lead_tuner_v10.py",
    "plant_solver_v10.py",
    "release_sensor_v10.py",
    "v10_candidate.py",
)

# `additions=False` turns V9's own releases off, which leaves plain V7.
ARMS: dict[str, dict[str, Any]] = {
    "V9_repeat": {},
    "V10_A": {"early_heat": True},
    "V10_B": {"both_departures": True},
    "V10_C": {"paid_flush": True},
    "V7_trace": {"additions": False},
    "V7_forced16": {"additions": False, "force_max_lead": True},
}


class V10CandidatePolicy(SwitchedMPCV13Policy):
    """V9 with Fix A, B and C behind separate switches."""

    name: str = "v10_step1_candidate"

    def __init__(
        self,
        meta: dict[str, Any],
        spec: Any,
        *,
        early_heat: bool = False,
        both_departures: bool = False,
        paid_flush: bool = False,
        additions: bool = True,
        force_max_lead: bool = False,
    ) -> None:
        """Build V9 and swap in the requested parts.

        Args:
            meta: Building metadata.
            spec: Action specification.
            early_heat: Fix A.
            both_departures: Fix B.
            paid_flush: Fix C.
            additions: `False` disables V9's releases, leaving V7.
            force_max_lead: Cold check only. Start heating 16 h before opening.
        """
        self.both_departures = bool(both_departures)
        super().__init__(meta, spec, enable_additions=additions)
        if early_heat or force_max_lead:
            tuner = MorningLeadTunerV10.from_v7(
                self.lead_tuner,
                dp_max=float(self.p.water_dp_range.max_native),
                boiler_k=float(self.solver.cold_hw_active_k),
                water_max_k=float(self.p.water_temp_range.max_native),
                force_max_lead=force_max_lead,
            )
            self._v7_compute_targets = tuner.compute_targets
            tuner.compute_targets = self._compute_targets
            self.lead_tuner = tuner
        if paid_flush:
            self.solver = PlantSolverV10.from_v7(self.solver)

    def _sense(self, obs: np.ndarray) -> bool:
        """Create the two-person detector on the first step, then sense as V9."""
        if self.sensor is None and self.both_departures:
            self.sensor = ReleaseSensorV10(dict(self._meta), self._spec)
        return super()._sense(obs)

    def _active_release_depths(self, st: Any) -> tuple[np.ndarray, np.ndarray]:
        """V9's release gate, without its hot-weather block when Fix B is on."""
        if not self.both_departures:
            return super()._active_release_depths(st)
        learned = self.people_per_room
        # V9's block reads only this field, so hiding it lifts only that block.
        self.people_per_room = None
        try:
            return super()._active_release_depths(st)
        finally:
            self.people_per_room = learned


def make_arm(arm: str, meta: dict[str, Any], spec: Any) -> V10CandidatePolicy:
    """Build one Step 1 arm by its name in `ARMS`."""
    return V10CandidatePolicy(meta, spec, **ARMS[arm])


def compute_step1_hash() -> str:
    """Fingerprint of everything that decides an arm's actions."""
    h = hashlib.sha256(compute_v9_hash().encode())
    for name in CODE:
        h.update(name.encode() + b"\x00" + (HERE / name).read_bytes() + b"\x00")
    return h.hexdigest()[:16]
