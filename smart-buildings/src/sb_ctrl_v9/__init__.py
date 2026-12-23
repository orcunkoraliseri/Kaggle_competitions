"""Version 9: frozen V7a plus bounded empty-room releases and fast sensor mode.

Imports `src/sb_ctrl_v7/` (`V7_HASH=ec3490f849fe6378`) and never edits V7 or V8.
Rules, gates, and holdout locks: `reports/v9_preregistration.md`. Third-party
Apache-2.0 code: `release_sensor_v9.py` and `NOTICE_V9_APACHE_2_0.txt`.
"""

from __future__ import annotations

import hashlib
import pathlib

from sb_ctrl_v7 import compute_v7_hash
from sb_ctrl_v9.release_sensor_v9 import (
    ReleaseSensorV9,
    SensorOptColdV4,
    SensorOptWarmV4,
)
from sb_ctrl_v9.switched_mpc_v13 import (
    RELEASE_DEPTH_CAP_K,
    SwitchedMPCV13Policy,
)

EXPECTED_V7_HASH: str = "ec3490f849fe6378"


def compute_v9_hash() -> str:
    """Compute a deterministic fingerprint of V9, including frozen V7.

    Returns:
        First 16 hex digits of SHA-256 over the V7 hash and every `.py` module
        in `src/sb_ctrl_v9/`.
    """
    pkg = pathlib.Path(__file__).resolve().parent
    h = hashlib.sha256(compute_v7_hash().encode())
    for p in sorted(pkg.rglob("*.py")):
        h.update(p.relative_to(pkg).as_posix().encode() + b"\x00")
        h.update(p.read_bytes() + b"\x00")
    return h.hexdigest()[:16]


__all__ = [
    "EXPECTED_V7_HASH",
    "RELEASE_DEPTH_CAP_K",
    "ReleaseSensorV9",
    "SensorOptColdV4",
    "SensorOptWarmV4",
    "SwitchedMPCV13Policy",
    "compute_v9_hash",
]
