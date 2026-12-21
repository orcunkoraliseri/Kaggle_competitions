"""Version 6 (`v10`) pure-physics switched MPC package (`src/sb_ctrl_v6/`).

Leaves frozen `src/sb_ctrl/` (`V2`), `src/sb_ctrl_v3/` (`V3`),
`src/sb_ctrl_v4/` (`V4`), and `src/sb_ctrl_v5/` (`V5`) completely untouched.
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any

from sb_ctrl_v6.lead_tuner_v6 import MorningLeadTunerV6
from sb_ctrl_v6.observer_v6 import ObserverV6, ObserverV6State
from sb_ctrl_v6.plant_solver_v6 import PlantSolverV6
from sb_ctrl_v6.switched_mpc_v10 import SwitchedMPCV10Policy

V6A_PHYSICS_KWARGS: dict[str, Any] = {
    "use_neighbors": True,
    "nb_kw": 3.0,
    "nofp_coupled_slab": True,
    "per_ahu_lead_scale": False,
    "fine_grid": False,
    "comfort_w_per_k": 30_000.0,
    "cliff_knee_k": 3.5,
    "cliff_quad_w": 60_000.0,
    "use_flow_tret_fixed_point": False,
    "enable_night_flush": True,
    "enable_polar_freeze_guard": False,
    "cold_base_margin_k": 0.06,
    "eos_skip_steps": 1,
}

V6B_PER_AHU_LEAD_KWARGS: dict[str, Any] = {
    **V6A_PHYSICS_KWARGS,
    "per_ahu_lead_scale": True,
    "use_flow_tret_fixed_point": True,
}

V6C_FINE_GRID_KWARGS: dict[str, Any] = {
    **V6A_PHYSICS_KWARGS,
    "fine_grid": True,
    "use_flow_tret_fixed_point": True,
}


def get_v6_policy_registry() -> dict[str, type[Any]]:
    """Return registry mapping V6 policy keys to isolated policy classes."""
    return {SwitchedMPCV10Policy.name: SwitchedMPCV10Policy}


def compute_v6_hash() -> str:
    """Compute a deterministic 16-hex SHA-256 fingerprint of `src/sb_ctrl_v6/`.

    Returns:
        16-character lowercase hex digest over all Python modules in
        `src/sb_ctrl_v6/` in sorted relative-path order.
    """
    pkg_dir = pathlib.Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(pkg_dir.rglob("*.py")):
        rel = p.relative_to(pkg_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


__all__ = [
    "MorningLeadTunerV6",
    "ObserverV6",
    "ObserverV6State",
    "PlantSolverV6",
    "SwitchedMPCV10Policy",
    "V6A_PHYSICS_KWARGS",
    "V6B_PER_AHU_LEAD_KWARGS",
    "V6C_FINE_GRID_KWARGS",
    "compute_v6_hash",
    "get_v6_policy_registry",
]
