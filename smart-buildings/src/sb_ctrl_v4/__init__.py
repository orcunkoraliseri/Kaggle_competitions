"""Version 4 (`v8`) package keeping frozen V2 (`sb_ctrl`) & V3 (`sb_ctrl_v3`) locked."""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any

from sb_ctrl_v4.observer_v4 import ObserverV4
from sb_ctrl_v4.switched_mpc_v8 import V4_DEFAULT_KWARGS, SwitchedMPCV8Policy

__all__ = [
    "ObserverV4",
    "SwitchedMPCV8Policy",
    "V4_DEFAULT_KWARGS",
    "compute_v4_hash",
    "get_v4_policy_registry",
]


def get_v4_policy_registry() -> dict[str, type[Any]]:
    """Return registry mapping Version 4 policy keys to policy classes."""
    return {"v8_clean_physics_mpc": SwitchedMPCV8Policy}


def compute_v4_hash() -> str:
    """Return 16-hex SHA-256 over `sb_ctrl`, `sb_ctrl_v3`, and `sb_ctrl_v4`.

    Returns:
        First 16 hexadecimal characters of the combined SHA-256 digest.
    """
    src_root = pathlib.Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for pkg_name in ("sb_ctrl", "sb_ctrl_v3", "sb_ctrl_v4"):
        pkg_dir = src_root / pkg_name
        for py_path in sorted(pkg_dir.rglob("*.py")):
            rel = f"{pkg_name}/{py_path.relative_to(pkg_dir).as_posix()}"
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(py_path.read_bytes())
            h.update(b"\0")
    return h.hexdigest()[:16]
