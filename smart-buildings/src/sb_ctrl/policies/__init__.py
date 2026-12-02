"""Policy registry for sb_ctrl controllers."""

from __future__ import annotations

from typing import Any


def get_policy_registry() -> dict[str, type[Any]]:
    """Lazy-import policy classes to keep module imports fast and clean."""
    from sb_ctrl.policies.hedge import ConservativeHedgePolicy
    from sb_ctrl.policies.mpc import BoundedHorizonMPCPolicy, PulseCoastMPCPolicy
    from sb_ctrl.policies.switched_mpc import SwitchedMPCV6Policy
    from sb_ctrl.policies.supervisory import (
        AdaptiveRecoverySupervisoryPolicy,
        CalibratedSupervisoryV5Policy,
        DelayCompensatedSupervisoryPolicy,
        ExactEconomicsSupervisoryPolicy,
        OrthogonalLegacyHedgePolicy,
        PhysicsSupervisoryPolicy,
        SupervisoryV4EconPolicy,
        SupervisoryV4TightPolicy,
        SupervisoryV5EconPolicy,
    )

    return {
        "supervisory_v1": PhysicsSupervisoryPolicy,
        "supervisory_v2": DelayCompensatedSupervisoryPolicy,
        "supervisory_v3": ExactEconomicsSupervisoryPolicy,
        "supervisory_v4": AdaptiveRecoverySupervisoryPolicy,
        "supervisory_v4_tight": SupervisoryV4TightPolicy,
        "supervisory_v4_econ": SupervisoryV4EconPolicy,
        "supervisory_v5": CalibratedSupervisoryV5Policy,
        "supervisory_v5_econ": SupervisoryV5EconPolicy,
        "supervisory_hedge": OrthogonalLegacyHedgePolicy,
        "hedge_v1": ConservativeHedgePolicy,
        "mpc_pulse_v1": PulseCoastMPCPolicy,
        "mpc_pulse_v2": BoundedHorizonMPCPolicy,
        "v6_switched_mpc": SwitchedMPCV6Policy,
    }
