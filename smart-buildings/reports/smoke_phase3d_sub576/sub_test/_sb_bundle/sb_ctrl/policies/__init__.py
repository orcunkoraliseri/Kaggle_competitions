"""Policy registry for sb_ctrl controllers."""

from __future__ import annotations

from typing import Any


def get_policy_registry() -> dict[str, type[Any]]:
    """Lazy-import policy classes to keep module imports fast and clean."""
    from sb_ctrl.policies.mpc import BoundedHorizonMPCPolicy, PulseCoastMPCPolicy
    from sb_ctrl.policies.supervisory import (
        AdaptiveRecoverySupervisoryPolicy,
        DelayCompensatedSupervisoryPolicy,
        ExactEconomicsSupervisoryPolicy,
        PhysicsSupervisoryPolicy,
        SupervisoryV4EconPolicy,
        SupervisoryV4TightPolicy,
    )

    return {
        "supervisory_v1": PhysicsSupervisoryPolicy,
        "supervisory_v2": DelayCompensatedSupervisoryPolicy,
        "supervisory_v3": ExactEconomicsSupervisoryPolicy,
        "supervisory_v4": AdaptiveRecoverySupervisoryPolicy,
        "supervisory_v4_tight": SupervisoryV4TightPolicy,
        "supervisory_v4_econ": SupervisoryV4EconPolicy,
        "mpc_pulse_v1": PulseCoastMPCPolicy,
        "mpc_pulse_v2": BoundedHorizonMPCPolicy,
    }
