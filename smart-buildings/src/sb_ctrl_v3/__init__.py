"""Version 3 (`v7`) modular sibling package keeping `src/sb_ctrl/` locked."""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any

from sb_ctrl_v3.observer_v3 import CalibratedObserverV3, ObserverStateV3
from sb_ctrl_v3.switched_mpc_v7 import SwitchedMPCV7Policy

__all__ = [
    "CalibratedObserverV3",
    "ObserverStateV3",
    "SwitchedMPCV7Policy",
    "compute_v3_hash",
    "get_v3_policy_registry",
]


def get_v3_policy_registry() -> dict[str, type[Any]]:
    """Return registry mapping Version 3 policy keys to policy classes."""
    return {"v7_graph_switched_mpc": SwitchedMPCV7Policy}


def compute_v3_hash() -> str:
    """Return deterministic 16-hex SHA-256 over `src/sb_ctrl` and `src/sb_ctrl_v3`."""
    src_root = pathlib.Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for pkg_name in ("sb_ctrl", "sb_ctrl_v3"):
        pkg_dir = src_root / pkg_name
        for py_path in sorted(pkg_dir.rglob("*.py")):
            rel = f"{pkg_name}/{py_path.relative_to(pkg_dir).as_posix()}"
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(py_path.read_bytes())
            h.update(b"\0")
    return h.hexdigest()[:16]
