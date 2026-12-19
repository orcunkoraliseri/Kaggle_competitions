"""Version 5 (`v9`) Bellman-Deferment Switched MPC keeping V2/V3/V4 locked."""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any

from sb_ctrl_v5.switched_mpc_v9 import (
    V5_DEFAULT_KWARGS,
    V5A_KWARGS,
    V5B_KWARGS,
    SwitchedMPCV9Policy,
)

__all__ = [
    "SwitchedMPCV9Policy",
    "V5_DEFAULT_KWARGS",
    "V5A_KWARGS",
    "V5B_KWARGS",
    "compute_v5_hash",
    "get_v5_policy_registry",
]


def get_v5_policy_registry() -> dict[str, type[Any]]:
    """Return registry mapping Version 5 policy keys to policy classes.

    Returns:
        Dictionary mapping `"v9_bellman_defer_mpc"` to `SwitchedMPCV9Policy`.
    """
    return {"v9_bellman_defer_mpc": SwitchedMPCV9Policy}


def compute_v5_hash() -> str:
    """Return 16-hex SHA-256 over `sb_ctrl`, `sb_ctrl_v3`, `sb_ctrl_v4`, `sb_ctrl_v5`.

    Returns:
        First 16 hexadecimal characters of the combined SHA-256 digest.
    """
    src_root = pathlib.Path(__file__).resolve().parents[1]
    hasher = hashlib.sha256()
    for pkg_name in ("sb_ctrl", "sb_ctrl_v3", "sb_ctrl_v4", "sb_ctrl_v5"):
        pkg_dir = src_root / pkg_name
        for py_path in sorted(pkg_dir.rglob("*.py")):
            rel = f"{pkg_name}/{py_path.relative_to(pkg_dir).as_posix()}"
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(py_path.read_bytes())
            hasher.update(b"\0")
    return hasher.hexdigest()[:16]
