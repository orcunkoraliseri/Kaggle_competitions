"""Version 8: frozen V7a plus empty-room releases and a longer empty wait.

Imports `src/sb_ctrl_v7/` (`V7_HASH=ec3490f849fe6378`) and never edits it. Rules,
gates and holdout locks: `reports/v8_preregistration.md`. Third-party Apache-2.0
code: `release_sensor_v8.py` and `NOTICE_V8_APACHE_2_0.txt`.
"""

from __future__ import annotations

import hashlib
import pathlib

from sb_ctrl_v7 import compute_v7_hash
from sb_ctrl_v8.release_sensor_v8 import ReleaseSensorV8
from sb_ctrl_v8.switched_mpc_v12 import SwitchedMPCV12Policy

EXPECTED_V7_HASH: str = "ec3490f849fe6378"


def compute_v8_hash() -> str:
    """Fingerprint of V8, including the V7 package it runs on.

    Returns:
        16 hex digits over the V7 hash and every module in `src/sb_ctrl_v8/`.
    """
    pkg = pathlib.Path(__file__).resolve().parent
    h = hashlib.sha256(compute_v7_hash().encode())
    for p in sorted(pkg.rglob("*.py")):
        h.update(p.relative_to(pkg).as_posix().encode() + b"\x00")
        h.update(p.read_bytes() + b"\x00")
    return h.hexdigest()[:16]


__all__ = [
    "EXPECTED_V7_HASH",
    "ReleaseSensorV8",
    "SwitchedMPCV12Policy",
    "compute_v8_hash",
]
