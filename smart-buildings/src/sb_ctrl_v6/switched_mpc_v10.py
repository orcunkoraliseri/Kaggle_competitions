"""Version 6 (`v10`) pure-physics switched MPC controller (`SwitchedMPCV10Policy`).

CRITICAL ISOLATION INVARIANT: This module must NEVER import from
`smart_buildings` or use any network/subprocess modules.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sb_ctrl.observer import MIN_DAMPER
from sb_ctrl.topology import BuildingTopologyParser
from sb_ctrl_v6.lead_tuner_v6 import MorningLeadTunerV6
from sb_ctrl_v6.observer_v6 import ObserverV6, compute_delivered_coil
from sb_ctrl_v6.plant_solver_v6 import PlantSolverV6


class SwitchedMPCV10Policy:
    """Clean pure-physics Version 6 supervisory controller (zero occ tomography).

    Combines:
      1. `ObserverV6`: exact 1-step delay-compensated Graph-2R2C observer with
         neighbor conduction, online thermal capacitance & mode-step learning,
         NoFP coupled-slab scaling, Boiler-vs-ASHP detection, and climate router.
      2. `MorningLeadTunerV6`: self-tuning weekday/post-weekend morning lead
         integrator with linear arrival ramp & per-AHU cold-weather gating.
      3. `PlantSolverV6`: dense vectorized `(P, SAT, Rec)` joint dispatch with
         Bellman-scaled comfort pricing, `C^1` cliff barrier, gated free night
         flush, zero-floor pump pressure, and demand-following HWS targets.
    """

    name: str = "v10_pure_physics_mpc"

    def __init__(
        self,
        meta: dict[str, Any],
        spec: Any,
        *,
        use_neighbors: bool = True,
        nb_kw: float = 3.0,
        nofp_coupled_slab: bool = True,
        per_ahu_lead_scale: bool = False,
        fine_grid: bool = False,
        comfort_w_per_k: float = 30_000.0,
        cliff_knee_k: float = 3.5,
        cliff_quad_w: float = 60_000.0,
        use_flow_tret_fixed_point: bool = False,
        enable_night_flush: bool = True,
        enable_polar_freeze_guard: bool = False,
        cold_base_margin_k: float = 0.06,
        eos_skip_steps: int = 1,
    ) -> None:
        """Initialize `SwitchedMPCV10Policy` for an arbitrary unseen building.

        Args:
            meta: Building metadata dictionary (works with or without floor plan).
            spec: Action specification dictionary from environment/gateway.
            use_neighbors: Enable inter-zone shared-wall conduction when available.
            nb_kw: Shared-wall conductance per meter (W/(m*K)).
            nofp_coupled_slab: Scale slab coupling inversely with learned `gain`
                when floor plan is absent.
            per_ahu_lead_scale: Maintain independent lead integrators per AHU.
            fine_grid: Use denser `12x12x5` operating-point grid.
            comfort_w_per_k: Multi-step comfort shadow price (W/K per zone).
            cliff_knee_k: Excursion knee (K) for quadratic cliff barrier.
            cliff_quad_w: Quadratic cliff barrier weight (W/K^2).
            use_flow_tret_fixed_point: Run 1 fixed-point `FlowTret` pass per step.
            enable_night_flush: Enable gated free night flush in cooling regimes.
            enable_polar_freeze_guard: Enable polar weekend setback floor.
            cold_base_margin_k: Cold/mild comfort interior margin (K).
            eos_skip_steps: End-of-shift release steps before comfort end.
        """
        self.meta = dict(meta)
        self.spec = spec
        self.p = BuildingTopologyParser(self.meta, spec)
        self.n_zones = len(self.p.zones)
        self.n_ahus = len(self.p.ahus)

        self.observer = ObserverV6(
            self.p,
            self.meta,
            use_neighbors=use_neighbors,
            nb_kw=nb_kw,
            nofp_coupled_slab=nofp_coupled_slab,
        )
        self.lead_tuner = MorningLeadTunerV6(
            n_zones=self.n_zones,
            n_ahus=self.n_ahus,
            ahu_zone_indices=self.observer.ahu_zone_indices,
            morning_start_hour=float(self.p.morning_start_hour),
            evening_start_hour=float(self.p.evening_start_hour),
            per_ahu_lead_scale=per_ahu_lead_scale,
            cold_base_margin_k=cold_base_margin_k,
            eos_skip_steps=eos_skip_steps,
            enable_polar_freeze_guard=enable_polar_freeze_guard,
        )
        self.solver = PlantSolverV6(
            n_ahus=self.n_ahus,
            fine_grid=fine_grid,
            comfort_w_per_k=comfort_w_per_k,
            cliff_knee_k=cliff_knee_k,
            cliff_quad_w=cliff_quad_w,
            use_flow_tret_fixed_point=use_flow_tret_fixed_point,
            enable_night_flush=enable_night_flush,
        )

        # Precompute vectorized action indices
        dmp_pairs = [
            (i, z.act_damper_idx)
            for i, z in enumerate(self.p.zones)
            if z.act_damper_idx is not None
        ]
        self._dmp_pos = np.array([p[0] for p in dmp_pairs], dtype=np.intp)
        self._dmp_act = np.array([int(p[1]) for p in dmp_pairs], dtype=np.intp)

        rht_pairs = [
            (i, z.act_reheat_idx)
            for i, z in enumerate(self.p.zones)
            if z.act_reheat_idx is not None
        ]
        self._rht_pos = np.array([p[0] for p in rht_pairs], dtype=np.intp)
        self._rht_act = np.array([int(p[1]) for p in rht_pairs], dtype=np.intp)

        self._hsp_pos = np.array(
            [i for i, z in enumerate(self.p.zones) if z.obs_heat_sp_idx is not None],
            dtype=np.intp,
        )
        self._hsp_obs = np.array(
            [
                int(self.p.zones[i].obs_heat_sp_idx)
                for i in self._hsp_pos.tolist()
            ],
            dtype=np.intp,
        )
        self._hsp_mean = np.array(
            [self.p._obs_norms[idx].mean for idx in self._hsp_obs.tolist()],
            dtype=np.float64,
        )
        self._hsp_std = np.array(
            [self.p._obs_norms[idx].std for idx in self._hsp_obs.tolist()],
            dtype=np.float64,
        )

        self._csp_pos = np.array(
            [i for i, z in enumerate(self.p.zones) if z.obs_cool_sp_idx is not None],
            dtype=np.intp,
        )
        self._csp_obs = np.array(
            [
                int(self.p.zones[i].obs_cool_sp_idx)
                for i in self._csp_pos.tolist()
            ],
            dtype=np.intp,
        )
        self._csp_mean = np.array(
            [self.p._obs_norms[idx].mean for idx in self._csp_obs.tolist()],
            dtype=np.float64,
        )
        self._csp_std = np.array(
            [self.p._obs_norms[idx].std for idx in self._csp_obs.tolist()],
            dtype=np.float64,
        )

    def reset(self) -> None:
        """Reset observer, morning lead tuner, and plant solver for a new episode."""
        self.observer.reset()
        self.lead_tuner.reset()
        self.solver.reset()

    def _read_comfort_bands(
        self, s_obs: np.ndarray, c_lo: float, c_hi: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return occupied per-zone comfort bounds `(c_lo, c_hi)` cleanly.

        Note: In `sbsim`, per-zone setpoint sensors switch to the unoccupied
        eco setback (`-5 K` / `+5 K`) outside comfort hours and exhibit 1-step
        lag at comfort-mode transitions; therefore the building's true occupied
        comfort window `(c_lo, c_hi)` is always the authoritative target band.
        """
        _ = s_obs
        zlo = np.full(self.n_zones, c_lo, dtype=np.float64)
        zhi = np.full(self.n_zones, c_hi, dtype=np.float64)
        return zlo, zhi

    def select_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute clean V6 (`v10`) action dictionary for the current 5-min step.

        Args:
            obs: Raw normalized observation vector from environment/gateway.

        Returns:
            Action dictionary with finite `continuous_action` (`float32`) and
            `discrete_action` (`int32`) arrays.
        """
        s_obs = self.p.sanitize_obs(obs)
        st = self.observer.update(s_obs)
        c_lo, c_hi = self.p.comfort_temp_window
        zlo_c, zhi_c = self._read_comfort_bands(s_obs, float(c_lo), float(c_hi))

        low, high, ahu_engaged, _is_occ = self.lead_tuner.compute_targets(
            st=st, observer=self.observer, zlo_c=zlo_c, zhi_c=zhi_c
        )

        t_hw_min = float(self.p.water_temp_range.min_native)
        t_hw_max = float(self.p.water_temp_range.max_native)
        dp_min = float(self.p.water_dp_range.min_native)
        dp_max = float(self.p.water_dp_range.max_native)
        water_eff = t_hw_max if st.is_ashp else st.t_hw_obs

        continuous = np.full(self.p.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.p.n_discrete, dtype=np.int32)

        damper_all = np.full(self.n_zones, MIN_DAMPER, dtype=np.float64)
        cond_all = np.zeros(self.n_zones, dtype=np.float64)
        supply_all = np.full(self.n_zones, st.t_out_mean, dtype=np.float64)
        coil_req = np.zeros(self.n_zones, dtype=np.float64)

        for k, ahu in enumerate(self.p.ahus):
            z_idx = self.observer.ahu_zone_indices[k]
            if z_idx.size == 0:
                discrete[ahu.act_discrete_idx] = 0
                continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.max_norm)
                if ahu.act_pressure_idx is not None:
                    continuous[ahu.act_pressure_idx] = np.float32(
                        ahu.pressure_range.min_norm
                    )
                if ahu.act_recirc_idx is not None:
                    continuous[ahu.act_recirc_idx] = np.float32(
                        ahu.recirc_range.to_normalized(0.70)
                    )
                continue

            plan = self.solver.dispatch_ahu(
                z_idx=z_idx,
                st=st,
                observer=self.observer,
                low=low,
                high=high,
                c_lo_band=zlo_c,
                c_hi_band=zhi_c,
                outside=float(st.t_out_by_ahu[k]),
                water=water_eff,
                engaged=bool(ahu_engaged[k]),
                dp_max=dp_max,
                sat_max=float(ahu.sat_range.max_native),
            )
            discrete[ahu.act_discrete_idx] = int(plan.run)
            continuous[ahu.act_temp_idx] = np.float32(
                ahu.sat_range.to_normalized(plan.setpoint)
            )
            if ahu.act_pressure_idx is not None:
                continuous[ahu.act_pressure_idx] = np.float32(
                    ahu.pressure_range.to_normalized(plan.pressure)
                )
            if ahu.act_recirc_idx is not None:
                continuous[ahu.act_recirc_idx] = np.float32(
                    ahu.recirc_range.to_normalized(plan.recirc)
                )
            damper_all[z_idx] = plan.damper
            cond_all[z_idx] = plan.conductance
            supply_all[z_idx] = plan.supply
            coil_req[z_idx] = plan.coil

        hws_on, t_hw_cmd, dp_cmd, valve_all = self.solver.solve_hws(
            coil=coil_req,
            supply=supply_all,
            st=st,
            t_hw_min=t_hw_min,
            t_hw_max=t_hw_max,
            dp_min=dp_min,
            dp_max=dp_max,
        )

        if self._dmp_act.size > 0:
            dr = self.p.damper_range
            span = max(dr.max_native - dr.min_native, 1e-9)
            norm = ((damper_all[self._dmp_pos] - dr.min_native) / span) * (
                dr.max_norm - dr.min_norm
            ) + dr.min_norm
            continuous[self._dmp_act] = np.clip(
                norm, dr.min_norm, dr.max_norm
            ).astype(np.float32)

        if self._rht_act.size > 0:
            rr = self.p.reheat_range
            span = max(rr.max_native - rr.min_native, 1e-9)
            norm = ((valve_all[self._rht_pos] - rr.min_native) / span) * (
                rr.max_norm - rr.min_norm
            ) + rr.min_norm
            continuous[self._rht_act] = np.clip(
                norm, rr.min_norm, rr.max_norm
            ).astype(np.float32)

        if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
            discrete[self.p.water_discrete_idx] = int(hws_on)
        if self.p.water_temp_idx is not None:
            continuous[self.p.water_temp_idx] = np.float32(
                self.p.water_temp_range.to_normalized(t_hw_cmd)
            )
        if self.p.water_pressure_idx is not None:
            continuous[self.p.water_pressure_idx] = np.float32(
                self.p.water_dp_range.to_normalized(dp_cmd)
            )

        if not np.all(np.isfinite(continuous)):
            continuous = np.nan_to_num(
                continuous, nan=-1.0, posinf=1.0, neginf=-1.0
            ).astype(np.float32)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)

        delivered = compute_delivered_coil(
            dp_bar=dp_cmd,
            valve=valve_all,
            t_hw=water_eff,
            supply_temp=supply_all,
            conductance=cond_all,
        )
        self.observer.record_action(
            conductance=cond_all,
            supply_temp=supply_all,
            coil_w=delivered,
            cm_now=st.cm_now,
            mass_temp=st.t_mass_now,
            hws_on=hws_on,
            t_hw_cmd=t_hw_cmd,
            t_hw_obs_at_cmd=st.t_hw_obs,
            dp_bar=dp_cmd,
            max_reheat=float(np.max(valve_all)) if valve_all.size > 0 else 0.0,
        )
        return {"continuous_action": continuous, "discrete_action": discrete}

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Alias for `select_action` matching the Kaggle inference server API."""
        return self.select_action(obs)
