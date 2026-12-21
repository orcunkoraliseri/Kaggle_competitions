"""Version 7 (`v11`) Schur-stable pure-physics switched MPC (`src/sb_ctrl_v7/`).

Leaves frozen `src/sb_ctrl/` (`V2`), `src/sb_ctrl_v3/` (`V3`),
`src/sb_ctrl_v4/` (`V4`), `src/sb_ctrl_v5/` (`V5`), and `src/sb_ctrl_v6/` (`V6`)
completely untouched.
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any

from sb_ctrl_v7.lead_tuner_v7 import MorningLeadTunerV7
from sb_ctrl_v7.observer_v7 import ObserverV7, ObserverV7State
from sb_ctrl_v7.plant_solver_v7 import PlantSolverV7
from sb_ctrl_v7.switched_mpc_v11 import SwitchedMPCV11Policy

V7_BASE_KWARGS: dict[str, Any] = {
    "use_neighbors": True,
    "nb_kw": 3.0,
    "nofp_coupled_slab": True,
    "cold_disturbance_rate": 0.50,
    "warm_disturbance_rate": 0.50,
    "nofp_disturbance_rate": 0.40,
    "fp_g_lo_mult": 0.75,
    "fp_g_hi_mult": 1.35,
    "nofp_g_lo_mult": 0.55,
    "nofp_g_hi_mult": 3.00,
    "nofp_coup_floor": 0.65,
    "enable_osc_damper": True,
    "cold_lead_max_h": 8.0,
    "sc_cold_floor": 0.50,
    "phys_floor_scale": 1.0,
    "fine_grid": False,
    "comfort_w_per_k": 30_000.0,
    "cliff_knee_k": 3.5,
    "cliff_quad_w": 60_000.0,
    "enable_night_flush": True,
    "enable_polar_freeze_guard": False,
    "cold_base_margin_k": 0.06,
    "eos_skip_steps": 1,
}

V7A_STABLE_PER_AHU_KWARGS: dict[str, Any] = {
    **V7_BASE_KWARGS,
    "per_ahu_lead_scale": True,
    "use_flow_tret_fixed_point": True,
    "enable_cold_preheat_boost": False,
}

V7B_STABLE_SHARED_KWARGS: dict[str, Any] = {
    **V7_BASE_KWARGS,
    "per_ahu_lead_scale": False,
    "use_flow_tret_fixed_point": False,
    "enable_cold_preheat_boost": False,
}

V7C_STABLE_PER_AHU_BOOST_KWARGS: dict[str, Any] = {
    **V7A_STABLE_PER_AHU_KWARGS,
    "enable_cold_preheat_boost": True,
}


def get_v7_policy_registry() -> dict[str, type[Any]]:
    """Return registry mapping V7 policy keys to isolated policy classes."""
    return {SwitchedMPCV11Policy.name: SwitchedMPCV11Policy}


def compute_v7_hash() -> str:
    """Compute a deterministic 16-hex SHA-256 fingerprint of `src/sb_ctrl_v7/`.

    Returns:
        16-character lowercase hex digest over all Python modules in
        `src/sb_ctrl_v7/` in sorted relative-path order.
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
    "MorningLeadTunerV7",
    "ObserverV7",
    "ObserverV7State",
    "PlantSolverV7",
    "SwitchedMPCV11Policy",
    "V7A_STABLE_PER_AHU_KWARGS",
    "V7B_STABLE_SHARED_KWARGS",
    "V7C_STABLE_PER_AHU_BOOST_KWARGS",
    "V7_BASE_KWARGS",
    "compute_v7_hash",
    "get_v7_policy_registry",
]
