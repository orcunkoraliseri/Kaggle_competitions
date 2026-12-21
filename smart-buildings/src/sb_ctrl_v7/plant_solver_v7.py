"""Version 7 (`v11`) deterministic joint (P, SAT, Rec) plant & HWS solver.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from
`smart_buildings` or use any network/subprocess modules.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from sb_ctrl.observer import (
    AIR_RHO_CP,
    DESIGN_STATIC_PRESSURE_PA,
    MAX_DISCHARGE_AIR_K,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    VAV_REHEAT_KV_SI,
    WATER_RHO_CP,
)
from sb_ctrl.policies.supervisory import (
    ELEC_CARBON_KG_KWH,
    GAS_CARBON_KG_KWH,
    MAX_ELEC_KW_PER_AHU,
    MAX_GAS_KW_PER_AHU,
    WEEKDAY_PRICE_USD_KWH,
    WEEKEND_PRICE_USD_KWH,
)
from sb_ctrl_v7.observer_v7 import ObserverV7, ObserverV7State

FAN_EFFICIENCY: float = 0.90
COOLING_COP: float = 3.50
COIL_WK: float = WATER_RHO_CP * VAV_REHEAT_KV_SI
RECIRC_CAP: float = 0.70

STD_PRESSURES: tuple[float, ...] = (
    200.0,
    260.0,
    340.0,
    450.0,
    600.0,
    800.0,
    1100.0,
    1500.0,
    2000.0,
)
STD_SETPOINTS: tuple[float, ...] = (
    285.0,
    286.5,
    288.0,
    290.0,
    292.0,
    294.0,
    296.0,
    298.0,
    301.0,
    305.0,
)
STD_RECIRCS: tuple[float, ...] = (0.70, 0.50, 0.25, 0.0)

FINE_PRESSURES: tuple[float, ...] = (
    200.0,
    230.0,
    270.0,
    320.0,
    390.0,
    480.0,
    600.0,
    760.0,
    960.0,
    1220.0,
    1560.0,
    2000.0,
)
FINE_SETPOINTS: tuple[float, ...] = (
    285.0,
    286.0,
    287.0,
    288.5,
    290.0,
    291.5,
    293.0,
    294.5,
    296.0,
    298.0,
    301.0,
    305.0,
)
FINE_RECIRCS: tuple[float, ...] = (0.70, 0.55, 0.35, 0.15, 0.0)


@dataclass
class AhuPlanV7:
    """Winning operating point for a single AHU."""

    run: int
    pressure: float
    setpoint: float
    recirc: float
    damper: np.ndarray
    conductance: np.ndarray
    supply: np.ndarray
    coil: np.ndarray
    miss_k: float


class PlantSolverV7:
    """Deterministic joint AHU dispatch, non-shutoff guard, & zero-floor HWS.

    Upgrades `PlantSolverV6` with IMP Pillar 4 fixes:
      1. `P4a` non-shutoff safety guard preventing false `run=0` shutoffs when
         an engaged AHU has material cold deficit and running reduces miss.
      2. `P4c` cross-platform determinism: BLAS-free `FlowTretFP` reduction and
         canonical `(SAT, Rec, P)` tie-breaking before `argmin`.
      3. Optional `P4b` decoupled pure cold-preheat `350 K` boiler pre-boost
         (isolated in candidate `V7c_StablePerAhuBoost`).
    """

    def __init__(
        self,
        *,
        n_ahus: int,
        fine_grid: bool = False,
        comfort_w_per_k: float = 30_000.0,
        cliff_knee_k: float = 3.5,
        cliff_quad_w: float = 60_000.0,
        use_flow_tret_fixed_point: bool = False,
        enable_night_flush: bool = True,
        flush_delta_k: float = 2.0,
        flush_floor_k: float = 2.0,
        flush_pressure_pa: float = 200.0,
        flush_window_h: float = 10.0,
        pressure_headroom: float = 1.03,
        boost_pressure_bar: float = 9.0,
        boost_steps: int = 36,
        cold_hw_active_k: float = 320.0,
        cold_hw_idle_k: float = 313.5,
        warm_hw_active_k: float = 332.0,
        warm_hw_low_k: float = 322.0,
        warm_hw_low_dp_bar: float = 6.0,
        warm_hw_idle_k: float = 310.0,
        hw_boost_k: float = 350.0,
        enable_cold_preheat_boost: bool = False,
    ) -> None:
        """Initialize `PlantSolverV7` grid and hydraulic/thermal parameters.

        Args:
            n_ahus: Number of AHUs `K`.
            fine_grid: Use denser `12x12x5` grid instead of `9x10x4`.
            comfort_w_per_k: Multi-step comfort shadow weight (W/K per zone).
            cliff_knee_k: Zone excursion knee (K) where quadratic barrier begins.
            cliff_quad_w: Quadratic cliff barrier weight (W/K^2) above knee.
            use_flow_tret_fixed_point: Run 1 vectorized fixed-point `FlowTret` pass.
            enable_night_flush: Enable gated free night flush in cooling regimes.
            flush_delta_k: Minimum `(T_zone - T_out)` (K) for free night flush.
            flush_floor_k: Minimum margin above `c_lo` (K) to flush a zone.
            flush_pressure_pa: Static pressure (Pa) during free night flush.
            flush_window_h: Maximum hours before start allowing night flush.
            pressure_headroom: Pump differential pressure safety multiplier.
            boost_pressure_bar: Pump pressure (bar) triggering boiler boost.
            boost_steps: Boiler boost hold duration in 5-min steps.
            cold_hw_active_k: Cold/mild active boiler setpoint (K).
            cold_hw_idle_k: Cold/mild idle boiler setpoint (K).
            warm_hw_active_k: Warm active boiler setpoint (K).
            warm_hw_low_k: Warm low-load active boiler setpoint (K).
            warm_hw_low_dp_bar: Peak pressure threshold for warm low-load setpoint.
            warm_hw_idle_k: Warm idle boiler setpoint (K).
            hw_boost_k: Boiler boost setpoint (K).
            enable_cold_preheat_boost: Enable decoupled `<= 1.5 h` deep-cold
                preheat `350 K` boiler pre-boost when heating is active.
        """
        self.n_ahus = max(1, int(n_ahus))
        self.comfort_w_per_k = float(comfort_w_per_k)
        self.cliff_knee_k = float(cliff_knee_k)
        self.cliff_quad_w = float(cliff_quad_w)
        self.use_flow_tret_fixed_point = bool(use_flow_tret_fixed_point)
        self.enable_night_flush = bool(enable_night_flush)
        self.flush_delta_k = float(flush_delta_k)
        self.flush_floor_k = float(flush_floor_k)
        self.flush_pressure_pa = float(flush_pressure_pa)
        self.flush_window_h = float(flush_window_h)
        self.pressure_headroom = float(pressure_headroom)
        self.boost_pressure_bar = float(boost_pressure_bar)
        self.boost_steps = int(boost_steps)
        self.cold_hw_active_k = float(cold_hw_active_k)
        self.cold_hw_idle_k = float(cold_hw_idle_k)
        self.warm_hw_active_k = float(warm_hw_active_k)
        self.warm_hw_low_k = float(warm_hw_low_k)
        self.warm_hw_low_dp_bar = float(warm_hw_low_dp_bar)
        self.warm_hw_idle_k = float(warm_hw_idle_k)
        self.hw_boost_k = float(hw_boost_k)
        self.enable_cold_preheat_boost = bool(enable_cold_preheat_boost)

        ps = np.array(
            FINE_PRESSURES if fine_grid else STD_PRESSURES, dtype=np.float64
        )
        ss = np.array(
            FINE_SETPOINTS if fine_grid else STD_SETPOINTS, dtype=np.float64
        )
        rs = np.array(FINE_RECIRCS if fine_grid else STD_RECIRCS, dtype=np.float64)
        gp, gs, gr = np.meshgrid(ps, ss, rs, indexing="ij")
        self.grid_p = gp.ravel()
        self.grid_s = gs.ravel()
        self.grid_r = gr.ravel()
        self.grid_sqrt_p = np.sqrt(
            self.grid_p / DESIGN_STATIC_PRESSURE_PA
        )[:, None]
        self.grid_fan_factor = (
            np.maximum(self.grid_p, MIN_STATIC_PRESSURE_PA)
            / FAN_EFFICIENCY
            * (2.0 - self.grid_r)
            / AIR_RHO_CP
        )
        self._grid_tie_break = (
            1e-6 * self.grid_s - 1e-6 * self.grid_r + 1e-9 * self.grid_p
        )
        self.reset()

    def reset(self) -> None:
        """Reset boiler boost, heat-clock, night-flush, & telemetry counters."""
        self.heat_clock: int = 10**6
        self.boost_until: int = -1
        self.pressure_peak: float = 0.0
        self.last_cool_step: int = -(10**9)
        self.last_heat_step: int = -(10**9)
        self.must_run_saves: int = 0
        self._flushing = np.zeros(self.n_ahus, dtype=bool)

    def _electric_to_thermal_weight(self, st: ObserverV7State) -> float:
        """Return exact marginal electric-to-thermal cost/carbon ratio `ew`."""
        if st.is_ashp:
            cop = float(
                np.clip(3.2 + 0.05 * ((st.t_out_mean - 273.15) - 7.0), 1.0, 5.0)
            )
            return cop
        h_idx = int(math.floor(st.cont_hour)) % 24
        p_e = (
            WEEKEND_PRICE_USD_KWH[h_idx]
            if st.dow >= 5
            else WEEKDAY_PRICE_USD_KWH[h_idx]
        )
        c_e = ELEC_CARBON_KG_KWH[h_idx]
        gas_usd = (
            8.90
            if st.t_out_ema_24h < 280.0
            else (6.90 if st.t_out_ema_24h > 295.0 else 7.72)
        )
        p_g = gas_usd / 293.07107
        c_g = GAS_CARBON_KG_KWH
        cost_den = MAX_ELEC_KW_PER_AHU * p_e + MAX_GAS_KW_PER_AHU * p_g
        carb_den = MAX_ELEC_KW_PER_AHU * c_e + MAX_GAS_KW_PER_AHU * c_g
        de = p_e / cost_den + c_e / carb_den
        dg = p_g / cost_den + c_g / carb_den
        return float(de / max(dg, 1e-12))

    def _comfort_penalty(self, miss: np.ndarray) -> np.ndarray:
        """Compute Bellman-scaled comfort loss plus `C^1` cliff barrier."""
        base = self.comfort_w_per_k * np.sum(miss, axis=-1)
        if self.cliff_quad_w > 0.0:
            excess = np.maximum(0.0, miss - self.cliff_knee_k)
            base = base + self.cliff_quad_w * np.sum(excess * excess, axis=-1)
        return base

    def _eval_grid(
        self,
        *,
        temp: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        gain: np.ndarray,
        tie: np.ndarray,
        pull: np.ndarray,
        outside: float,
        water: float,
        max_flow: np.ndarray,
        back: float | np.ndarray,
        ew: float,
        dp_max: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate every `(P, SAT, Rec)` candidate analytically for one AHU."""
        r = self.grid_r
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(self.grid_s, mixed)[:, None]
        full = (AIR_RHO_CP * max_flow[None, :]) * self.grid_sqrt_p
        least = MIN_DAMPER * full
        hot = min(MAX_DISCHARGE_AIR_K, water)

        need_low = (low - temp) / np.maximum(gain, 1e-12) + tie * low - pull
        need_high = (high - temp) / np.maximum(gain, 1e-12) + tie * high - pull
        lo_b = low[None, :]
        hi_b = high[None, :]
        nl = need_low[None, :]
        nh = need_high[None, :]

        heat = least * (supply - lo_b) < nl
        span = np.maximum(hot - lo_b, 0.5)
        water_cap = COIL_WK * math.sqrt(max(dp_max, 1.0)) * np.maximum(
            water - supply, 0.0
        )
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(
            np.maximum(least, nl / span), least, np.minimum(full, useful)
        )
        warm_air = supply > (lo_b + 0.5)
        g_warm = np.clip(nl / np.maximum(supply - lo_b, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(
            nl + g_heat * (lo_b - supply),
            0.0,
            np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap),
        )

        cool = least * (supply - hi_b) > nh
        g_cool = np.where(
            supply < (hi_b - 0.3),
            np.clip(-nh / np.maximum(hi_b - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )

        cond = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (
            temp[None, :] + gain[None, :] * (coil + cond * supply + pull[None, :])
        ) / np.maximum(1.0 + gain[None, :] * (cond + tie[None, :]), 1e-6)
        miss = np.maximum(lo_b - after, 0.0) + np.maximum(after - hi_b, 0.0)

        air = np.sum(cond, axis=1)
        fan = air * self.grid_fan_factor
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / COOLING_COP
        cost = (
            ew * (fan + chiller)
            + np.sum(coil, axis=1)
            + self._comfort_penalty(miss)
        )
        return full, supply, cond, coil, miss, cost

    def dispatch_ahu(
        self,
        *,
        z_idx: np.ndarray,
        st: ObserverV7State,
        observer: ObserverV7,
        low: np.ndarray,
        high: np.ndarray,
        c_lo_band: np.ndarray,
        c_hi_band: np.ndarray,
        outside: float,
        water: float,
        engaged: bool,
        dp_max: float,
        sat_max: float,
        ahu_idx: int = 0,
    ) -> AhuPlanV7:
        """Select optimal operating mode and VAV damper/reheat commands for one AHU.

        Args:
            z_idx: Zone indices belonging to this AHU.
            st: Current `ObserverV7State`.
            observer: Parent `ObserverV7` (for shared-wall neighbor conduction).
            low: Target lower bounds for all zones (K).
            high: Target upper bounds for all zones (K).
            c_lo_band: Occupied comfort lower bounds for all zones (K).
            c_hi_band: Occupied comfort upper bounds for all zones (K).
            outside: Outdoor air temperature for this AHU (K).
            water: Effective supply water temperature (K).
            engaged: Whether this AHU is active (occupied or preconditioning).
            dp_max: Plant maximum differential pressure (bar).
            sat_max: AHU maximum supply air temperature setpoint (K).

        Returns:
            Winning `AhuPlanV7`.
        """
        n_g = int(z_idx.size)
        temp = st.t_air_now[z_idx]
        lo_g = low[z_idx]
        hi_g = high[z_idx]
        gain = st.gain[z_idx]
        mass = st.t_mass_now[z_idx]
        load = st.load_now[z_idx]
        q_max = st.q_max[z_idx]

        if observer.nb_mat is not None:
            nb_in = observer.nb_kw * (observer.nb_mat[z_idx] @ st.t_air_now)
            nb_d = observer.nb_kw * observer.nb_deg[z_idx]
        else:
            nb_in = 0.0
            nb_d = 0.0

        tie = st.coupling[z_idx] + nb_d
        pull = load + st.coupling[z_idx] * mass + nb_in

        floating = (temp + gain * pull) / np.maximum(1.0 + gain * tie, 1e-6)
        miss_off = np.maximum(lo_g - floating, 0.0) + np.maximum(floating - hi_g, 0.0)
        sum_miss_off = float(np.sum(miss_off))
        cost_off = float(self._comfort_penalty(miss_off))

        off_plan = AhuPlanV7(
            run=0,
            pressure=0.0,
            setpoint=sat_max,
            recirc=RECIRC_CAP,
            damper=np.full(n_g, MIN_DAMPER, dtype=np.float64),
            conductance=np.zeros(n_g, dtype=np.float64),
            supply=np.full(n_g, outside, dtype=np.float64),
            coil=np.zeros(n_g, dtype=np.float64),
            miss_k=sum_miss_off,
        )

        if engaged and cost_off > 0.0:
            weights = st.last_flow[z_idx]
            back: float | np.ndarray = float(
                np.sum(weights * temp) / max(float(np.sum(weights)), 1e-9)
            )
            ew = self._electric_to_thermal_weight(st)
            full, supply, cond, coil, miss, cost = self._eval_grid(
                temp=temp,
                low=lo_g,
                high=hi_g,
                gain=gain,
                tie=tie,
                pull=pull,
                outside=outside,
                water=water,
                max_flow=q_max,
                back=back,
                ew=ew,
                dp_max=dp_max,
            )
            if self.use_flow_tret_fixed_point:
                gsum = np.maximum(np.sum(cond, axis=1), 1e-9)
                back1 = np.sum(cond * temp[None, :], axis=1) / gsum
                full, supply, cond, coil, miss, cost = self._eval_grid(
                    temp=temp,
                    low=lo_g,
                    high=hi_g,
                    gain=gain,
                    tie=tie,
                    pull=pull,
                    outside=outside,
                    water=water,
                    max_flow=q_max,
                    back=back1,
                    ew=ew,
                    dp_max=dp_max,
                )
            best = int(np.argmin(cost + self._grid_tie_break))
            best_miss_sum = float(np.sum(miss[best]))

            band_def = float(np.max(np.maximum(c_lo_band[z_idx] - temp, 0.0)))
            ramp_def = float(np.max(np.maximum(lo_g - floating, 0.0)))
            must_run = (st.cm_now and band_def > 0.35) or (
                (not st.cm_now)
                and (not st.is_warm_regime)
                and band_def > 2.0
                and ramp_def > 0.25
            )
            improves_miss = (best_miss_sum + 1e-3) < sum_miss_off
            choose_on = float(cost[best]) < cost_off
            if (not choose_on) and must_run and improves_miss:
                choose_on = True
                self.must_run_saves += 1

            if choose_on:
                plan = AhuPlanV7(
                    run=1,
                    pressure=float(self.grid_p[best]),
                    setpoint=float(self.grid_s[best]),
                    recirc=float(self.grid_r[best]),
                    damper=np.clip(
                        cond[best] / np.maximum(full[best], 1e-9),
                        MIN_DAMPER,
                        1.0,
                    ),
                    conductance=cond[best],
                    supply=np.full(n_g, float(supply[best, 0]), dtype=np.float64),
                    coil=coil[best],
                    miss_k=best_miss_sum,
                )
                if float(np.sum(plan.coil)) > 1.0:
                    self.last_heat_step = st.step
                if float(np.max(temp)) > float(np.max(c_hi_band[z_idx])) - 1.0:
                    self.last_cool_step = st.step
                return plan

        # Gated free night flush in cooling-dominated regimes (with hysteresis)
        if engaged:
            if 0 <= ahu_idx < self.n_ahus:
                self._flushing[ahu_idx] = False
        elif (
            self.enable_night_flush
            and (st.step - self.last_cool_step <= 288 * 4)
            and (st.step - self.last_heat_step > 288)
            and (0.0 < st.hours_to_start <= self.flush_window_h)
        ):
            warm_z = temp > (c_lo_band[z_idx] + self.flush_floor_k)
            is_fl = (
                bool(self._flushing[ahu_idx])
                if 0 <= ahu_idx < self.n_ahus
                else False
            )
            req_delta = self.flush_delta_k if is_fl else (self.flush_delta_k + 1.5)
            if np.any(warm_z) and outside <= (
                float(np.mean(temp[warm_z])) - req_delta
            ):
                if 0 <= ahu_idx < self.n_ahus:
                    self._flushing[ahu_idx] = True
                p_fl = self.flush_pressure_pa
                dmp = np.where(warm_z, 1.0, MIN_DAMPER)
                cond_fl = (
                    AIR_RHO_CP
                    * q_max
                    * math.sqrt(p_fl / DESIGN_STATIC_PRESSURE_PA)
                    * dmp
                )
                return AhuPlanV7(
                    run=1,
                    pressure=p_fl,
                    setpoint=sat_max,
                    recirc=0.0,
                    damper=dmp,
                    conductance=cond_fl,
                    supply=np.full(n_g, outside, dtype=np.float64),
                    coil=np.zeros(n_g, dtype=np.float64),
                    miss_k=0.0,
                )
            if 0 <= ahu_idx < self.n_ahus:
                self._flushing[ahu_idx] = False
        elif 0 <= ahu_idx < self.n_ahus:
            self._flushing[ahu_idx] = False

        return off_plan

    def solve_hws(
        self,
        *,
        coil: np.ndarray,
        supply: np.ndarray,
        st: ObserverV7State,
        t_hw_min: float,
        t_hw_max: float,
        dp_min: float,
        dp_max: float,
        max_cold_gap: float = 0.0,
    ) -> tuple[int, float, float, np.ndarray]:
        """Solve zero-floor pump pressure, valves, and demand-following HWS target.

        Args:
            coil: Requested per-zone reheat coil power (W).
            supply: Per-zone AHU supply air temperatures (K).
            st: Current `ObserverV7State`.
            t_hw_min: Minimum allowed supply water setpoint (K).
            t_hw_max: Maximum allowed supply water setpoint (K).
            dp_min: Minimum allowed pump differential pressure (bar).
            dp_max: Maximum allowed pump differential pressure (bar).
            max_cold_gap: Max zone cold deficit below occupied comfort lower bound.

        Returns:
            Tuple `(hws_on, t_hw_cmd, dp_cmd, valve_all)`.
        """
        n_v = int(coil.size)
        water_eff = t_hw_max if st.is_ashp else st.t_hw_obs
        if n_v > 0 and bool(np.any(coil > 1.0)):
            lift = np.maximum(water_eff - supply, 1.0)
            want = coil / (COIL_WK * lift)
            raw_dp = (float(np.max(want)) ** 2) * self.pressure_headroom
            dp_cmd = float(np.clip(raw_dp, max(0.0, dp_min), dp_max))
            if dp_cmd > 1e-9:
                valve = np.clip(want / math.sqrt(dp_cmd), 0.0, 1.0)
                hws_on = 1
                self.heat_clock = 0
            else:
                valve = np.zeros(n_v, dtype=np.float64)
                hws_on = 0
                self.heat_clock += 1
        else:
            dp_cmd = float(max(0.0, dp_min))
            valve = np.zeros(n_v, dtype=np.float64)
            hws_on = 0
            self.heat_clock += 1

        if st.is_ashp:
            t_hw_cmd = float(t_hw_max if hws_on == 1 else t_hw_min)
            return hws_on, t_hw_cmd, dp_cmd, valve

        if dp_cmd > self.boost_pressure_bar:
            self.boost_until = max(self.boost_until, st.step + self.boost_steps)
        elif (
            self.enable_cold_preheat_boost
            and (not st.cm_now)
            and (hws_on == 1)
            and (0.0 < st.hours_to_start <= 1.50)
            and (st.t_out_mean < 268.15)
            and (max_cold_gap > 6.0)
        ):
            self.boost_until = max(self.boost_until, st.step + 6)

        if self.heat_clock < 24:
            if st.is_warm_regime:
                self.pressure_peak = max(dp_cmd, 0.97 * self.pressure_peak)
                active = (
                    self.warm_hw_low_k
                    if self.pressure_peak < self.warm_hw_low_dp_bar
                    else self.warm_hw_active_k
                )
            else:
                active = self.cold_hw_active_k
            target = self.hw_boost_k if st.step < self.boost_until else active
        else:
            target = self.warm_hw_idle_k if st.is_warm_regime else self.cold_hw_idle_k

        t_hw_cmd = float(np.clip(target, t_hw_min, t_hw_max))
        return hws_on, t_hw_cmd, dp_cmd, valve
