"""Benchmark-only wrapper around Apache-2.0 public Kaggle `OptSplitV4` (`E1`).

Attribution (Apache-2.0, Kaggle public code):
  - Source: https://www.kaggle.com/code/fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916
  - Base:   https://www.kaggle.com/code/zhk567/smart-buildings-fused-heat-balance-controller

STRICT BENCHMARK-ONLY NOTICE: Used exclusively for local DEV Experiment `E1`
(local-to-hidden transfer & per-zone vacancy-release ablation). NEVER submitted
to Kaggle from our account.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scripts.v5.e1_public_ref.optsplitv4_extracted import (
    OptColdV4,
    OptSplitV4,
    OptWarmV4,
)


class _OptColdV4NoPerZoneRelease(OptColdV4):
    """`OptColdV4` ablation with per-zone vacancy release disabled."""

    def _sense_hook(self, obs: Any) -> None:
        """Disable per-zone vacancy release outputs while retaining climate logic."""
        super()._sense_hook(obs)
        if hasattr(self, "wb_rel_cold"):
            self.wb_rel_cold[:] = 0.0
        if hasattr(self, "wb_rel_warm"):
            self.wb_rel_warm[:] = 0.0
        if hasattr(self, "released"):
            self.released[:] = False


class _OptWarmV4NoPerZoneRelease(OptWarmV4):
    """`OptWarmV4` ablation with per-zone vacancy release disabled."""

    def _track(self, obs: Any) -> None:
        """Disable per-zone vacancy release outputs while retaining climate logic."""
        super()._track(obs)
        if hasattr(self, "wb_rel_cold"):
            self.wb_rel_cold[:] = 0.0
        if hasattr(self, "wb_rel_warm"):
            self.wb_rel_warm[:] = 0.0
        if hasattr(self, "released"):
            self.released[:] = False


class _OptSplitV4ReleaseOff(OptSplitV4):
    """`OptSplitV4` subclass instantiating per-zone-release-off sub-policies."""

    def _instantiate(self, target: str) -> Any:
        """Instantiate warm or cold sub-policy with per-zone release disabled."""
        p = self._opt_params
        shared = {k: v for k, v in p.items() if not k.startswith(("warm_", "cold_"))}
        if target == "warm_v10_fused":
            sub = {
                **shared,
                **{k[5:]: v for k, v in p.items() if k.startswith("warm_")},
            }
            return _OptWarmV4NoPerZoneRelease(self._meta, self._spec, sub)
        sub = {
            **shared,
            **{k[5:]: v for k, v in p.items() if k.startswith("cold_")},
        }
        return _OptColdV4NoPerZoneRelease(self._meta, self._spec, sub)


class OptSplitV4BenchPolicy:
    """Adapter exposing `OptSplitV4` with the repo's `reset()`/`select_action()` API.

    Attributes:
        release_off: When True, disables per-zone partial vacancy release.
    """

    def __init__(
        self,
        meta: dict[str, Any],
        spec: dict[str, Any],
        *,
        release_off: bool = False,
    ) -> None:
        """Initialize public `OptSplitV4` benchmark policy.

        Args:
            meta: Building metadata dictionary from `load_scenario_env`.
            spec: Action specification dictionary from `load_scenario_env`.
            release_off: When True, run the per-zone vacancy-release-off ablation.
        """
        self.release_off: bool = bool(release_off)
        cls = _OptSplitV4ReleaseOff if self.release_off else OptSplitV4
        self._inner: Any = cls(dict(meta), spec)

    def reset(self) -> None:
        """Reset internal episode state."""
        if hasattr(self._inner, "reset"):
            self._inner.reset()

    def select_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute action dictionary via `OptSplitV4.get_action(obs)`.

        Args:
            obs: Raw normalized observation vector.

        Returns:
            Action dictionary with `continuous_action` and `discrete_action`.
        """
        act = self._inner.get_action(obs)
        return {
            "continuous_action": np.asarray(act["continuous_action"], dtype=np.float32),
            "discrete_action": np.asarray(act["discrete_action"], dtype=np.int32),
        }
