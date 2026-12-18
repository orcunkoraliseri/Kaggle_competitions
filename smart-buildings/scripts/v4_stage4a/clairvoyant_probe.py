"""Stage 4A Tier-2 isolated clairvoyant probe and `SbsimFastSnapshot` utilities.

Satisfies all three `sbsim` state-cloning safety invariants:
1. Never calls `copy.deepcopy(env)` after step 0 (avoids unpicklable `SuperLU`).
2. Never calls `eval_env.building.occupancy` for future steps (uses disposable
   `probe_env` stepping `[t, t+dt)` then `[t+dt, t+2*dt)` in exact lockstep).
3. Never steps `eval_env` inside lookahead (syncs an isolated `shadow_sim` via
   `SbsimFastSnapshot` with zero shared solver, occupancy, or Numba PRNG state).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ClairvoyantTrace:
    """Exact precomputed disturbances over `[0, T)` from a disposable `probe_env`.

    Attributes:
        start_ts: Episode start timestamp at step 0.
        dt_sec: Timestep duration in seconds (300.0).
        zone_ids: Ordered tuple of room zone IDs `(Z,)`.
        t_out_k: Ambient air temperatures at step start `t`, shape `(T,)`.
        t_out_reward_k: Ambient temperatures at `t + dt`, shape `(T,)`.
        occ_zones: Deterministic zone occupancies on `[t+dt, t+2*dt)`, `(T, Z)`.
        occ_zones_step: Deterministic zone occupancies on `[t, t+dt)`, `(T, Z)`.
        c_lo_k: Heating comfort setpoints at `t + dt`, shape `(T, Z)`.
        c_hi_k: Cooling comfort setpoints at `t + dt`, shape `(T, Z)`.
        is_comfort_mode: Comfort schedule boolean at `t`, shape `(T,)`.
        is_comfort_mode_reward: Comfort schedule boolean at `t + dt`, shape `(T,)`.
        is_work_day: Holiday-aware work-day flag at `t + dt`, shape `(T,)`.
    """

    start_ts: pd.Timestamp
    dt_sec: float
    zone_ids: tuple[str, ...]
    t_out_k: np.ndarray
    t_out_reward_k: np.ndarray
    occ_zones: np.ndarray
    occ_zones_step: np.ndarray
    c_lo_k: np.ndarray
    c_hi_k: np.ndarray
    is_comfort_mode: np.ndarray
    is_comfort_mode_reward: np.ndarray
    is_work_day: np.ndarray


def precompute_clairvoyant_trace(
    probe_env: Any,
    zone_ids: tuple[str, ...],
    n_steps: int,
) -> ClairvoyantTrace:
    """Extract exact `(T_out, N_zone)` trajectory without solving any PDE steps.

    Ticks `probe_env.building.occupancy` on `[t0 - dt, t0)` (matching `reset()`'s
    `obs_0`), then `[t, t+dt)` and `[t+dt, t+2*dt)` in chronological lockstep to
    mirror `execute_step_sim` + `reward_info` Markov chain transitions bit-for-bit.

    Args:
        probe_env: Disposable scenario environment instance.
        zone_ids: Ordered tuple of physical room IDs of length `Z`.
        n_steps: Episode length (`8640` for 30 days).

    Returns:
        Populated `ClairvoyantTrace` matching `eval_env` bit-identically.
    """
    from smart_buildings.smart_control.utils import conversion_utils

    probe_env.reset()
    sim = probe_env.building.simulator
    occ_model = probe_env.building.occupancy
    wc = sim._weather_controller
    dt_sec = float(sim.time_step_sec)
    dt = pd.Timedelta(dt_sec, unit="s")
    ts0 = sim.current_timestamp

    n_z = len(zone_ids)
    t_out = np.zeros(n_steps, dtype=np.float64)
    t_out_rew = np.zeros(n_steps, dtype=np.float64)
    occ_step = np.zeros((n_steps, n_z), dtype=np.float64)
    occ_rew = np.zeros((n_steps, n_z), dtype=np.float64)
    c_lo = np.zeros((n_steps, n_z), dtype=np.float64)
    c_hi = np.zeros((n_steps, n_z), dtype=np.float64)
    cm_step = np.zeros(n_steps, dtype=bool)
    cm_rew = np.zeros(n_steps, dtype=bool)
    work_flags = np.zeros(n_steps, dtype=bool)

    z_scheds = [
        sim.hvac.vavs[sim.hvac.get_vav_ids_for_zone(zid)[0]]
        .thermostat.get_setpoint_schedule()
        for zid in zone_ids
    ]

    for t in range(n_steps):
        ts_step = ts0 + t * dt
        ts_rew = ts_step + dt
        ts_end = ts_step + 2 * dt

        t_out[t] = float(wc.get_current_temp(ts_step))
        t_out_rew[t] = float(wc.get_current_temp(ts_rew))
        cm_step[t] = bool(sim.hvac.is_comfort_mode(ts_step))
        cm_rew[t] = bool(sim.hvac.is_comfort_mode(ts_rew))
        work_flags[t] = bool(conversion_utils.is_work_day(ts_rew))

        # Mirror execute_step_sim() occupancy query on [t, t+dt):
        for z_idx, zid in enumerate(zone_ids):
            occ_step[t, z_idx] = float(
                occ_model.average_zone_occupancy(zid, ts_step, ts_rew)
            )
        # Mirror reward_info() occupancy query on [t+dt, t+2*dt):
        for z_idx, zid in enumerate(zone_ids):
            occ_rew[t, z_idx] = float(
                occ_model.average_zone_occupancy(zid, ts_rew, ts_end)
            )
            lo_k, hi_k = z_scheds[z_idx].get_temperature_window(ts_rew)
            c_lo[t, z_idx] = float(lo_k)
            c_hi[t, z_idx] = float(hi_k)

    return ClairvoyantTrace(
        start_ts=ts0,
        dt_sec=dt_sec,
        zone_ids=zone_ids,
        t_out_k=t_out,
        t_out_reward_k=t_out_rew,
        occ_zones=occ_rew,
        occ_zones_step=occ_step,
        c_lo_k=c_lo,
        c_hi_k=c_hi,
        is_comfort_mode=cm_step,
        is_comfort_mode_reward=cm_rew,
        is_work_day=work_flags,
    )


class FixedTraceOccupancy:
    """Deterministic zero-PRNG occupancy adapter backed by `ClairvoyantTrace`."""

    def __init__(self, trace: ClairvoyantTrace) -> None:
        """Initialize timestamp-indexed occupancy lookup from `trace`.

        Args:
            trace: Precomputed `ClairvoyantTrace`.
        """
        self._start_ts = trace.start_ts
        self._dt_sec = trace.dt_sec
        self._n_steps = int(trace.occ_zones.shape[0])
        self._zone_to_idx = {z: i for i, z in enumerate(trace.zone_ids)}
        self._occ_step = trace.occ_zones_step
        self._occ_rew = trace.occ_zones

    def average_zone_occupancy(
        self,
        zone_id: str,
        start_time: pd.Timestamp,
        end_time: pd.Timestamp,
    ) -> float:
        """Return precomputed zone occupancy for `[start_time, end_time)`.

        Args:
            zone_id: Room identifier string.
            start_time: Interval start timestamp.
            end_time: Interval end timestamp.

        Returns:
            Deterministic average occupancy count.
        """
        _ = end_time
        z_idx = self._zone_to_idx.get(zone_id)
        if z_idx is None:
            return 0.0
        step_idx = int(
            round((start_time - self._start_ts).total_seconds() / self._dt_sec)
        )
        if 0 <= step_idx < self._n_steps:
            return float(self._occ_step[step_idx, z_idx])
        if step_idx == self._n_steps:
            return float(self._occ_rew[self._n_steps - 1, z_idx])
        return 0.0


@dataclass
class SbsimFastSnapshot:
    """Lightweight mutable thermal & plant state snapshot (`~350 us` copy).

    Attributes:
        current_timestamp: Current simulation timestamp.
        temp: Copy of `sim.building.temp` 2D CV temperature grid.
        input_q: Copy of `sim.building.input_q` 2D CV thermal input grid.
        mass_temp: Copy of `sim._solver._mass_temp` 1D interior slab array (or None).
        hws_supply_temp: Boiler `_current_temperature` or ASHP supply setpoint.
        hws_return_temp: HWS return water temperature sensor reading.
        hws_burner_rate: Boiler `_burner_heat_rate` in W (`0.0` for ASHP).
        hws_run_cmd: HWS run command enum value.
        hws_t_sp: HWS supply water temperature setpoint.
        hws_pump_head: Water pump differential head in meters.
        ahu_states: Tuple of per-AHU mutable tuples `(run, sat, p, rec, q)`.
        vav_states: Tuple of per-VAV mutable tuples `(vid, dmp, rht, zt)`.
    """

    current_timestamp: pd.Timestamp
    temp: np.ndarray
    input_q: np.ndarray
    mass_temp: np.ndarray | None
    hws_supply_temp: float
    hws_return_temp: float
    hws_burner_rate: float
    hws_run_cmd: Any
    hws_t_sp: float
    hws_pump_head: float
    ahu_states: tuple[tuple[Any, float, float, float, float], ...]
    vav_states: tuple[tuple[str, float, float, float], ...]


def capture_sbsim_snapshot(sim: Any) -> SbsimFastSnapshot:
    """Capture mutable thermal and plant state from `sim` without touching SuperLU.

    Args:
        sim: Active `SimulatorFlexibleGeometries` instance.

    Returns:
        `SbsimFastSnapshot` ready to restore into an isolated `shadow_sim`.
    """
    from smart_buildings.smart_control.simulator import air_handler as ahu_py

    hvac = sim.hvac
    hws = hvac.hot_water_system
    hs = hws._heat_source
    is_ahu_sys = isinstance(hvac.air_handler, ahu_py.AirHandlerSystem)
    ahus = list(hvac.air_handler.ahus) if is_ahu_sys else [hvac.air_handler]

    solver = getattr(sim, "_solver", None)
    mass_t = (
        solver._mass_temp.copy()
        if solver is not None and hasattr(solver, "_mass_temp")
        else None
    )
    hws_sup = float(
        getattr(hs, "_current_temperature", hs.supply_water_temperature_setpoint)
    )
    hws_ret = float(hws.return_water_temperature_sensor)
    hws_burn = float(getattr(hs, "_burner_heat_rate", 0.0))

    ahu_states = tuple(
        (
            a._run_command,
            float(a._supply_air_temperature_setpoint),
            float(a._fan_static_pressure),
            float(a._recirculation),
            float(a._air_flow_rate),
        )
        for a in ahus
    )
    vav_states = tuple(
        (
            vid,
            float(v._damper_setting),
            float(v._reheat_valve_setting),
            float(v._zone_air_temperature),
        )
        for vid, v in hvac.vavs.items()
    )
    return SbsimFastSnapshot(
        current_timestamp=sim._current_timestamp,
        temp=sim.building.temp.copy(),
        input_q=sim.building.input_q.copy(),
        mass_temp=mass_t,
        hws_supply_temp=hws_sup,
        hws_return_temp=hws_ret,
        hws_burner_rate=hws_burn,
        hws_run_cmd=hws._run_command,
        hws_t_sp=float(hws.supply_water_temperature_setpoint),
        hws_pump_head=float(hws._pump._water_pump_differential_head),
        ahu_states=ahu_states,
        vav_states=vav_states,
    )


def restore_sbsim_snapshot(shadow_sim: Any, snap: SbsimFastSnapshot) -> None:
    """Restore `snap` into an isolated `shadow_sim` in `~350 us` (zero SuperLU copy).

    Args:
        shadow_sim: Isolated `SimulatorFlexibleGeometries` (never `eval_env`).
        snap: Previously captured `SbsimFastSnapshot`.
    """
    from smart_buildings.smart_control.simulator import air_handler as ahu_py

    shadow_sim._current_timestamp = snap.current_timestamp
    np.copyto(shadow_sim.building.temp, snap.temp)
    np.copyto(shadow_sim.building.input_q, snap.input_q)
    solver = getattr(shadow_sim, "_solver", None)
    if (
        snap.mass_temp is not None
        and solver is not None
        and hasattr(solver, "_mass_temp")
    ):
        np.copyto(solver._mass_temp, snap.mass_temp)

    hvac = shadow_sim.hvac
    hws = hvac.hot_water_system
    hs = hws._heat_source
    if hasattr(hs, "_current_temperature"):
        hs._current_temperature = snap.hws_supply_temp
    if hasattr(hs, "_burner_heat_rate"):
        hs._burner_heat_rate = snap.hws_burner_rate
    hws.supply_water_temperature_setpoint = snap.hws_t_sp
    hws.return_water_temperature_sensor = snap.hws_return_temp
    hws.run_command = snap.hws_run_cmd
    hws._pump._water_pump_differential_head = snap.hws_pump_head

    is_ahu_sys = isinstance(hvac.air_handler, ahu_py.AirHandlerSystem)
    ahus = list(hvac.air_handler.ahus) if is_ahu_sys else [hvac.air_handler]
    for ahu, (rc, sat, p_sp, rec, q_air) in zip(ahus, snap.ahu_states, strict=True):
        ahu._run_command = rc
        ahu._supply_air_temperature_setpoint = sat
        ahu._fan_static_pressure = p_sp
        ahu._recirculation = rec
        ahu._air_flow_rate = q_air

    for vid, dmp, rht, zt in snap.vav_states:
        v = hvac.vavs[vid]
        v._damper_setting = dmp
        v._reheat_valve_setting = rht
        v._zone_air_temperature = zt
