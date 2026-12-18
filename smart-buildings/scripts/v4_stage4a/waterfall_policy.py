"""Stage 4A.1 strictly cumulative V3-anchored real-`sbsim` waterfall policies.

Every rung `L1a..L5` subclasses read-only `SwitchedMPCV7Policy` (leaving
`src/sb_ctrl_v3/` 100% immutable) so `L0_V3` starts at exact `0.000000%` parity
with frozen V3 (`238f96383688d7e3`) and each cumulative rung measures the pure,
uncontaminated marginal physics gain of its added V4 lever(s).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from sb_ctrl.observer import (
    AIR_RHO_CP,
    DESIGN_STATIC_PRESSURE_PA,
    DT_SEC,
    MAX_DISCHARGE_AIR_K,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    VAV_REHEAT_KV_SI,
    WATER_RHO_CP,
)
from sb_ctrl.policies.supervisory import exact_combined_marginal_weights
from sb_ctrl.policies.switched_mpc import STEP_HOURS
from sb_ctrl_v3.observer_v3 import ObserverStateV3
from sb_ctrl_v3.switched_mpc_v7 import SwitchedMPCV7Policy
from scripts.v4_stage4a.clairvoyant_probe import (
    ClairvoyantTrace,
    capture_sbsim_snapshot,
    restore_sbsim_snapshot,
)
from scripts.v4_stage4a.observer_3r3c import (
    C_TANK_JK,
    C_WATER_MAX_WK,
    UA_TANK_WK,
    CausalDualKalmanForecaster,
    FastObserver3R3C,
    compute_hard_safety_floor_scalar,
    step_3r3c_be,
    vav_kink_max_wm2,
)
from scripts.v4_stage4a.scenarios import V3_ANCHOR_CONFIG

ASHP_HARD_CAP_W: float = 165_000.0  # Strictly < 180 kW anti-reward-hacking guard
MAX_RECIRC: float = 0.70


@dataclass(frozen=True)
class WaterfallRungConfig:
    """Feature flags defining one cumulative rung in the Stage 4A.1 waterfall."""

    rung_id: str
    is_v3_anchor: bool = False
    enable_hygiene_drain: bool = False
    enable_start_late: bool = False
    enable_omni_dep: bool = False
    enable_causal_dep: bool = False
    enable_high_tdis: bool = False
    enable_occupied_pwm: bool = False
    enable_econ_ashp_arb: bool = False
    enable_softl1_microshed: bool = False
    enable_clairvoyance: bool = False


WATERFALL_RUNGS: dict[str, WaterfallRungConfig] = {
    "L0_V3": WaterfallRungConfig(rung_id="L0_V3", is_v3_anchor=True),
    "L1a_Hygiene_TankDrain": WaterfallRungConfig(
        rung_id="L1a_Hygiene_TankDrain",
        enable_hygiene_drain=True,
    ),
    "L1_StartLate_Full": WaterfallRungConfig(
        rung_id="L1_StartLate_Full",
        enable_hygiene_drain=True,
        enable_start_late=True,
    ),
    "L1b_OmniDep": WaterfallRungConfig(
        rung_id="L1b_OmniDep",
        enable_hygiene_drain=True,
        enable_start_late=True,
        enable_omni_dep=True,
    ),
    "L1b_CausalDep": WaterfallRungConfig(
        rung_id="L1b_CausalDep",
        enable_hygiene_drain=True,
        enable_start_late=True,
        enable_causal_dep=True,
    ),
    "L2a_HighTdis_200Pa": WaterfallRungConfig(
        rung_id="L2a_HighTdis_200Pa",
        enable_hygiene_drain=True,
        enable_start_late=True,
        enable_high_tdis=True,
    ),
    "L2b_Occupied_AHU_PWM": WaterfallRungConfig(
        rung_id="L2b_Occupied_AHU_PWM",
        enable_hygiene_drain=True,
        enable_start_late=True,
        enable_high_tdis=True,
        enable_occupied_pwm=True,
    ),
    "L3_Econ_ASHP_Arbitrage": WaterfallRungConfig(
        rung_id="L3_Econ_ASHP_Arbitrage",
        enable_hygiene_drain=True,
        enable_start_late=True,
        enable_high_tdis=True,
        enable_occupied_pwm=True,
        enable_econ_ashp_arb=True,
    ),
    "L3_NoPWM_LOO": WaterfallRungConfig(
        rung_id="L3_NoPWM_LOO",
        enable_hygiene_drain=True,
        enable_start_late=True,
        enable_high_tdis=True,
        enable_occupied_pwm=False,
        enable_econ_ashp_arb=True,
    ),
    "L4_SoftL1_MicroShed": WaterfallRungConfig(
        rung_id="L4_SoftL1_MicroShed",
        enable_hygiene_drain=True,
        enable_start_late=True,
        enable_high_tdis=True,
        enable_occupied_pwm=True,
        enable_econ_ashp_arb=True,
        enable_softl1_microshed=True,
    ),
    "L5_Clairvoyance": WaterfallRungConfig(
        rung_id="L5_Clairvoyance",
        enable_hygiene_drain=True,
        enable_start_late=True,
        enable_omni_dep=True,
        enable_high_tdis=True,
        enable_occupied_pwm=True,
        enable_econ_ashp_arb=True,
        enable_softl1_microshed=True,
        enable_clairvoyance=True,
    ),
}

WAVE1_RUNG_ORDER: tuple[str, ...] = (
    "L0_V3",
    "L1a_Hygiene_TankDrain",
    "L1_StartLate_Full",
    "L1b_OmniDep",
    "L1b_CausalDep",
    "L2a_HighTdis_200Pa",
    "L2b_Occupied_AHU_PWM",
    "L3_Econ_ASHP_Arbitrage",
    "L3_NoPWM_LOO",
    "L4_SoftL1_MicroShed",
    "L5_Clairvoyance",
)


class Stage4AWaterfallPolicy(SwitchedMPCV7Policy):
    """V3-anchored cumulative waterfall policy for Stage 4A.1 falsification."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        rung_cfg: WaterfallRungConfig,
        *,
        is_ashp: bool = False,
        header_resistance: float = 0.0,
        month_idx: int = 0,
        trace: ClairvoyantTrace | None = None,
        eval_sim_ref: Any | None = None,
        shadow_sim: Any | None = None,
    ) -> None:
        """Initialize frozen V3 base + cumulative Stage 4A.1 lever overlays.

        Args:
            building_meta_data: Environment metadata dictionary.
            action_spec: Gymnasium Dict action space.
            rung_cfg: Cumulative Stage 4A.1 rung configuration.
            is_ashp: True if plant uses ASHP instead of gas Boiler.
            header_resistance: Hydronic header resistance in `bar/(m^3/h)^2`.
            month_idx: Zero-based month index `0..11`.
            trace: Optional `ClairvoyantTrace` (used ONLY in `L1b_OmniDep`/`L5`).
            eval_sim_ref: Read-only simulator ref for `L5` snapshot check.
            shadow_sim: Isolated shadow simulator for `L5` boundary check.
        """
        kw = dict(V3_ANCHOR_CONFIG["policy_kwargs"])
        if rung_cfg.enable_occupied_pwm:
            kw["enable_l3_200pa_duty_cycle"] = True
            kw["pulse_200pa_depth_k"] = 0.22
        if rung_cfg.enable_softl1_microshed:
            kw["enable_l4_outlier_p_and_admm"] = True
            kw["enable_l2_eod_coast"] = True
            kw["eod_coast_horizon_h"] = 0.65
            kw["elec_weight_scale"] = 0.94
            kw["gas_weight_scale"] = 0.94
            kw["margin_floor_k"] = 0.13
            kw["margin_floor_cool_k"] = 0.04
            kw["soft_p_max_oob_k"] = 0.35

        super().__init__(building_meta_data, action_spec, **kw)
        self.cfg = rung_cfg
        self.is_ashp_flag = bool(is_ashp)
        self.header_resistance = float(header_resistance)
        self.month_idx = int(month_idx)
        self.trace = trace
        self.eval_sim_ref = eval_sim_ref
        self.shadow_sim = shadow_sim

        # Build floor-plan geometric priors (`cv = 0.20 m -> 0.04 m^2, H = 3 m`).
        if self.p.floor_plan_matched:
            area_m2 = np.array(
                [max(16.0, z.area_cvs * 0.04) for z in self.p.zones],
                dtype=np.float64,
            )
            facade_m2 = np.array(
                [z.ext_exposure * z.area_cvs * 0.60 for z in self.p.zones],
                dtype=np.float64,
            )
        else:
            area_m2 = None
            facade_m2 = None

        self.obs3r3c = FastObserver3R3C(
            n_zones=self.n_zones,
            area_prior_m2=area_m2,
            facade_prior_m2=facade_m2,
        )
        self.forecaster = CausalDualKalmanForecaster()

        self._trace_z_perm: np.ndarray | None = None
        if self.trace is not None:
            t_map = {zid: i for i, zid in enumerate(self.trace.zone_ids)}
            self._trace_z_perm = np.array(
                [t_map[z.room_id] for z in self.p.zones], dtype=np.int64
            )

        self._safety_floor_cache: dict[tuple[int, int, int, int], float] = {}
        self._init_v4_state()

    def _init_v4_state(self) -> None:
        """Reset all V4 overlay memories."""
        self.step_idx: int = 0
        self.prev_q_net_2: np.ndarray = np.zeros(self.n_zones, dtype=np.float64)
        self.prev_q_net_1: np.ndarray = np.zeros(self.n_zones, dtype=np.float64)
        self.prev_t_out_2: float = 285.0
        self.prev_t_out_1: float = 285.0
        self.prev_cm_2: bool = False
        self.prev_cm_1: bool = False

        self.cur_dow: int = -1
        self.n_max_hist: float = max(12.0, float(self.n_zones))
        self.today_n_max: float = 0.0
        self.today_seen_occ: bool = False
        self.zero_occ_streak_pm: int = 0
        self.prev_raw_occ: float = 0.0
        self.holiday_fast_latch: bool = False
        self.eod_fast_departed: bool = False
        self.cold_day_v4: bool = False
        self.rem_coil_w_ema: float = 15_000.0

        self.z_believed_occ: np.ndarray = np.ones(self.n_zones, dtype=bool)
        self.prev_innov_w: np.ndarray = np.zeros(self.n_zones, dtype=np.float64)
        self.occ_ahu_on_cnt: int = 0
        self.occ_ahu_tot_cnt: int = 0
        self.econ_precool_steps: int = 0

    def reset(self) -> None:
        """Reset V3 parent state and V4 overlay memories."""
        super().reset()
        self._init_v4_state()

    def _read_obs_t_zones(self, s_obs: np.ndarray) -> tuple[np.ndarray, float]:
        """Extract raw observed zone temperatures and outdoor temperature."""
        tz = np.empty(self.n_zones, dtype=np.float64)
        for zi, z in enumerate(self.p.zones):
            tz[zi] = self.p.denorm(s_obs, z.obs_temp_idx, 294.0)
        oat = [
            self.p.denorm(s_obs, a.obs_oat_idx, float("nan"))
            for a in self.p.ahus
            if a.obs_oat_idx is not None
        ]
        valid = [v for v in oat if math.isfinite(v)]
        t_out = float(np.mean(valid)) if valid else self.prev_t_out_1
        return tz, t_out

    def _update_v4_occupancy(
        self,
        *,
        cont_hour: float,
        dow: int,
        cm_now: bool,
        raw_occ: float,
        t_out: float,
        q_delta_abs: np.ndarray,
    ) -> tuple[bool, bool, np.ndarray]:
        """Compute V4 holiday, `18:55`, EOD, and per-zone occupancy beliefs."""
        step_in_day = int(round((cont_hour % 24.0) * 12.0)) % 288
        ms_h = float(self.p.morning_start_hour)
        es_h = float(self.p.evening_start_hour)

        if dow != self.cur_dow:
            if self.today_n_max >= 5.0:
                self.n_max_hist = 0.7 * self.n_max_hist + 0.3 * self.today_n_max
            self.cur_dow = dow
            self.today_n_max = 0.0
            self.today_seen_occ = False
            self.zero_occ_streak_pm = 0
            self.holiday_fast_latch = False
            self.eod_fast_departed = False
            self.cold_day_v4 = False
            self.z_believed_occ[:] = True

        if t_out < 253.15:
            self.cold_day_v4 = True

        # Clairvoyant L5: exact future occupancy & holiday truth.
        if self.cfg.enable_clairvoyance and self.trace is not None:
            idx = min(self.step_idx, self.trace.occ_zones.shape[0] - 1)
            occ_z = self.trace.occ_zones[idx][self._trace_z_perm]
            is_wd = bool(self.trace.is_work_day[idx])
            return bool(np.sum(occ_z) > 0.0), is_wd, (occ_z > 0.0)

        # Day-0 reset() guard: step 0 reads [05:55, 06:00) == 0.
        eff_occ = raw_occ if self.step_idx > 0 else 0.0
        if cm_now and eff_occ > 0.5:
            self.today_seen_occ = True
            if eff_occ > self.today_n_max:
                self.today_n_max = eff_occ

        # Hard 18:55 shutoff (reward evaluates at 19:00 where occ == 0 identically).
        if step_in_day == (int(es_h) * 12 - 1) or not cm_now:
            self.prev_raw_occ = eff_occ
            return (
                False,
                (dow < 5) and (not self.holiday_fast_latch),
                np.zeros(self.n_zones, dtype=bool),
            )

        # Post-14:00 empty building fast shutoff (2 consecutive zero readings).
        if self.today_seen_occ and cont_hour >= 14.0:
            if eff_occ <= 0.5:
                self.zero_occ_streak_pm += 1
            else:
                self.zero_occ_streak_pm = 0
            if self.zero_occ_streak_pm >= 2:
                self.eod_fast_departed = True

        # N_max-adaptive Bayesian US holiday latch (p_hol >= 0.999).
        if (not self.today_seen_occ) and self.step_idx > 2 and cont_hour >= ms_h + 1.4:
            z_arr = (cont_hour - (ms_h + 1.5)) / 1.0
            p_not_arr = 0.5 * math.erfc(z_arr / math.sqrt(2.0))
            n_eff = max(8.0, min(self.n_max_hist, 40.0))
            p_zero_wd = max(1.0e-18, p_not_arr**n_eff)
            p_hol = 0.0385 / (0.0385 + 0.9615 * p_zero_wd)
            if p_hol >= 0.999 and (not self.cold_day_v4 or cont_hour >= ms_h + 2.5):
                self.holiday_fast_latch = True

        active_occ = (
            cm_now and (not self.holiday_fast_latch) and (not self.eod_fast_departed)
        )
        is_wd_est = (dow < 5) and (not self.holiday_fast_latch)

        if not active_occ:
            z_mask = np.zeros(self.n_zones, dtype=bool)
        elif self.cfg.enable_omni_dep and self.trace is not None:
            idx = min(self.step_idx, self.trace.occ_zones.shape[0] - 1)
            occ_z = self.trace.occ_zones[idx][self._trace_z_perm]
            z_mask = occ_z > 0.0
        elif self.cfg.enable_causal_dep:
            delta_n = eff_occ - self.prev_raw_occ
            innov_w = self.obs3r3c.last_innov_wm2 * self.obs3r3c.est_area_m2
            if (
                self.today_seen_occ
                and cont_hour >= 14.5
                and delta_n <= -0.5
                and eff_occ < 0.75 * self.today_n_max
            ):
                k_dep = min(int(round(-delta_n)), int(np.sum(self.z_believed_occ)))
                # Restrict to quiescent small/medium rooms where 70W/area has high SNR.
                quiescent = (
                    self.z_believed_occ
                    & (q_delta_abs < 80.0)
                    & (self.obs3r3c.est_area_m2 <= 85.0)
                )
                q_idxs = np.flatnonzero(quiescent)
                if q_idxs.size > 0 and k_dep > 0:
                    drop_w = innov_w[q_idxs] - self.prev_innov_w[q_idxs]
                    order = np.argsort(drop_w)
                    n_mark = 0
                    for oi in order:
                        if n_mark >= k_dep:
                            break
                        if drop_w[oi] < -55.0 and innov_w[q_idxs[oi]] < -30.0:
                            self.z_believed_occ[q_idxs[oi]] = False
                            n_mark += 1
            elif delta_n >= 0.5 and cont_hour < 13.0:
                self.z_believed_occ[:] = True
            self.prev_innov_w = 0.5 * self.prev_innov_w + 0.5 * innov_w
            # Never believe fewer rooms are occupied than half of reported occupants.
            if eff_occ > 0.5 and int(np.sum(self.z_believed_occ)) < max(
                1, int(math.ceil(eff_occ * 0.50))
            ):
                self.z_believed_occ[:] = True
            z_mask = self.z_believed_occ.copy()
        else:
            z_mask = np.ones(self.n_zones, dtype=bool)

        self.prev_raw_occ = eff_occ
        return active_occ, is_wd_est, z_mask

    def _compute_start_late_wakeup(
        self,
        *,
        st: ObserverStateV3,
        ta3: np.ndarray,
        ts3: np.ndarray,
        tw3: np.ndarray,
        cm_now: bool,
        cont_hour: float,
        dow: int,
        h_to: float,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Compute V4 3-node Start-Late wakeup + JIT precharge + Arctic safety floor."""
        fg_active_k, fg_floor_k, t_req_v2, t_pre_v2, t_pre_tgt = (
            self._compute_cold_guard_and_wakeup(
                st=st,
                cm_now=cm_now,
                cont_hour=cont_hour,
                dow=dow,
                zlo_c=zlo_c,
                zhi_c=zhi_c,
            )
        )
        k_ahus = self.n_ahus
        steps_to = int(round(h_to * 12.0))

        # Clairvoyant L5: skip morning preheat/precharge completely on US holidays!
        if self.cfg.enable_clairvoyance and self.trace is not None and steps_to > 0:
            fut_idx = min(self.step_idx + steps_to, self.trace.occ_zones.shape[0] - 1)
            fut_end = min(fut_idx + 144, self.trace.occ_zones.shape[0])
            if float(np.sum(self.trace.occ_zones[fut_idx:fut_end])) <= 0.0:
                return (
                    np.zeros(k_ahus, dtype=bool),
                    fg_floor_k,
                    np.zeros(k_ahus, dtype=np.float64),
                    0.0,
                    310.0,
                )

        if cm_now or k_ahus == 0 or self.n_zones == 0 or h_to <= 0.0 or h_to > 8.5:
            return fg_active_k, fg_floor_k, t_req_v2, 0.0, 310.0

        t_out = float(st.t_out)
        t_hw = float(st.t_hw_obs)

        # Eliminate V3's premature `U_off` midnight precharge (`1,945-2,834 MJ` waste!):
        # Only precharge right before actual wake (`t_req_eff`) at 2.5 K/step!
        if not self.cfg.enable_start_late:
            max_t_req = float(np.max(t_req_v2)) if k_ahus > 0 else 0.0
            if max_t_req <= 0.01 or t_out > 286.0 or st.is_ashp:
                t_pre_jit = 0.0
                t_pre_sp = 310.0
            else:
                t_pre_sp = float(np.clip(min(t_pre_tgt, 342.0), 322.0, 345.0))
                ramp_h = math.ceil(max(0.0, t_pre_sp - t_hw) / 2.5) * STEP_HOURS
                t_pre_jit = max_t_req + ramp_h + STEP_HOURS
            return fg_active_k, fg_floor_k, t_req_v2, t_pre_jit, t_pre_sp

        # L1+ Graph-2R2C "Start Late" sprint (bounded by V2 due, preserving cooling wake!).
        areas = self.obs3r3c.est_area_m2
        u_eff = self.obs3r3c.est_u_eff
        t_out_cons = t_out - (1.5 if not self.cfg.enable_clairvoyance else 0.0)

        # Arctic monotone safety floor (0.00% >5K guarantee).
        if t_out_cons < 274.0 and steps_to <= 96:
            area_ref = float(np.max(areas)) if self.p.floor_plan_matched else 230.0
            ua_ref = (
                float(np.max(areas * u_eff)) * 1.15
                if self.p.floor_plan_matched
                else 225.0
            )
            cache_key = (
                steps_to,
                int(round(t_out_cons * 2.0)),
                int(round(area_ref / 5.0)),
                1 if st.is_ashp else 0,
            )
            t_safe = self._safety_floor_cache.get(cache_key)
            if t_safe is None:
                t_safe = compute_hard_safety_floor_scalar(
                    steps_to_comfort=steps_to,
                    t_out_k=t_out_cons,
                    area_m2=area_ref,
                    ua_wk=max(80.0, min(225.0, ua_ref)),
                    t_target_k=290.8,
                    cap_derate=0.45 if st.is_ashp else 0.78,
                    t_water_k=min(346.0, max(t_hw, 338.0)),
                )
                self._safety_floor_cache[cache_key] = t_safe
            if st.is_ashp and t_out_cons < 263.15:
                est_loss = float(np.sum(areas * u_eff)) * max(0.0, 294.0 - t_out_cons)
                net_w = max(15_000.0, ASHP_HARD_CAP_W - 0.85 * est_loss)
                rec_kh = net_w / max(1.0, float(np.sum(areas)) * 18.0) * 12.0
                t_safe = max(t_safe, min(292.2, 293.0 - rec_kh * h_to))
            fg_floor_k = np.maximum(fg_floor_k, t_safe)
            for k in range(k_ahus):
                zi = self._ahu_zone_idx[k]
                if zi.size > 0 and float(np.min(st.t_air_now[zi])) < fg_floor_k[k]:
                    fg_active_k[k] = True

        v2_due_k = (t_req_v2 > 0.01) & (h_to <= t_req_v2)
        if not np.any(v2_due_k):
            return (
                fg_active_k,
                fg_floor_k,
                np.zeros(k_ahus, dtype=np.float64),
                0.0,
                310.0,
            )

        # Use V3's online-identified Graph-2R2C model for exact Start-Late reachability
        # (preserves cooling pre-conditioning verbatim; delays ONLY avoidable early heating).
        z_ahu = self._z_ahu_idx
        need_k = np.zeros(k_ahus, dtype=bool)
        if steps_to <= 1:
            miss = (st.t_free_next < zlo_c + 0.08) | (st.t_free_next > zhi_c - 0.08)
            np.logical_or.at(need_k, z_ahu, miss)
            need_k = need_k & v2_due_k
        elif steps_to <= 48:
            idx_end = min(st.t_out_forecast_12h.size - 1, steps_to - 1)
            t_out_end = (
                float(
                    self.trace.t_out_k[
                        min(self.step_idx + steps_to - 1, self.trace.t_out_k.size - 1)
                    ]
                )
                if (self.cfg.enable_clairvoyance and self.trace is not None)
                else float(st.t_out_forecast_12h[idx_end])
            )
            q_heat_cap = self._compute_plant_heat_cap_z(
                st, zlo_c, t_out_ref=min(t_out, t_out_end), dp_plan=18.0
            )
            if st.is_ashp:
                cold_cnt = max(1.0, float(np.sum(st.t_air_now < zlo_c - 0.3)))
                q_heat_cap = np.minimum(q_heat_cap, 0.85 * ASHP_HARD_CAP_W / cold_cnt)
            ta = st.t_air_now.copy()
            tm = st.t_mass_now.copy()
            ak = st.alpha
            gm = st.g_mass
            ua = st.ua_est
            beta = float(st.beta_eff)
            inv_d = 1.0 / np.maximum(ak + gm + ua, 1e-6)
            gw = st.g_wall_eff
            w_norm = st.w_wall_norm
            use_g = bool(st.use_graph_multistep)
            q_base = st.q_load - ua * (t_out - st.t_air_now)
            # Reserve 2 safety lead steps so 06:00 arrives cleanly inside [zlo, zhi].
            wait_steps = min(steps_to - 1, 3)

            for s_i in range(steps_to):
                if self.cfg.enable_clairvoyance and self.trace is not None:
                    to_s = float(
                        self.trace.t_out_k[
                            min(self.step_idx + s_i, self.trace.t_out_k.size - 1)
                        ]
                    )
                else:
                    to_s = float(
                        st.t_out_forecast_12h[
                            min(st.t_out_forecast_12h.size - 1, s_i)
                        ]
                    )
                grad_w = ((w_norm @ ta) - ta) if use_g else 0.0
                ta_free = (ak * ta + gm * tm + ua * to_s + gw * grad_w + q_base) * inv_d
                if s_i < wait_steps:
                    ta = ta_free
                else:
                    q_h = np.minimum(
                        0.85 * q_heat_cap,
                        np.maximum(0.0, (zlo_c + 0.14 - ta_free) / inv_d),
                    )
                    ta = ta_free + q_h * inv_d
                tm = (1.0 - beta) * tm + beta * ta

            miss_h = ta < (zlo_c + 0.08)
            np.logical_or.at(need_k, z_ahu, miss_h)
            # Always preserve V2 cooling pre-conditioning verbatim (never delay Phoenix/SG).
            for k in range(k_ahus):
                zi_arr = self._ahu_zone_idx[k]
                if v2_due_k[k] and zi_arr.size > 0:
                    if float(np.max(st.t_air_now[zi_arr] - zhi_c[zi_arr])) > -0.30:
                        need_k[k] = True
            need_k = need_k & v2_due_k
        else:
            need_k = v2_due_k

        # L5 shadow_sim real-PDE boundary check right near wake.
        if (
            self.cfg.enable_clairvoyance
            and self.eval_sim_ref is not None
            and self.shadow_sim is not None
            and 3 <= steps_to <= 10
            and np.any(need_k)
        ):
            snap = capture_sbsim_snapshot(self.eval_sim_ref)
            restore_sbsim_snapshot(self.shadow_sim, snap)
            avg_t = self.shadow_sim.building.get_zone_average_temps()
            for k in range(k_ahus):
                if need_k[k]:
                    zi_arr = self._ahu_zone_idx[k]
                    if zi_arr.size > 0:
                        real_min = min(
                            float(avg_t[self.p.zones[z_i].room_id]) for z_i in zi_arr
                        )
                        real_max = max(
                            float(avg_t[self.p.zones[z_i].room_id]) for z_i in zi_arr
                        )
                        if (
                            real_min > float(np.min(zlo_c[zi_arr])) + 0.30
                            and real_max < float(np.max(zhi_c[zi_arr])) - 0.30
                        ):
                            need_k[k] = False

        est_max_wake_h = h_to if np.any(need_k) else 0.0
        t_req_eff = np.where(need_k, h_to + 0.05, 0.0)
        if t_out > 286.0 or st.is_ashp:
            t_pre_jit = 0.0
            t_pre_sp = 310.0
        else:
            t_pre_sp = float(
                np.clip(336.0 if t_out < 265.15 else 326.0, 315.0, 345.0)
            )
            ramp_h = math.ceil(max(0.0, t_pre_sp - t_hw) / 2.5) * STEP_HOURS
            proj_wake_h = (
                max(est_max_wake_h, min(float(np.max(t_req_v2)), 1.5))
                if np.any(need_k)
                else min(float(np.max(t_req_v2)) * 0.55, 1.0)
            )
            t_pre_jit = proj_wake_h + ramp_h + STEP_HOURS
        return fg_active_k, fg_floor_k, t_req_eff, t_pre_jit, t_pre_sp

    def select_action(self, s_obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute hybrid action with exact Stage 4A.1 cumulative lever overlays."""
        if self.cfg.is_v3_anchor:
            act = super().select_action(s_obs)
            self.step_idx += 1
            return act

        s_obs = self.p.sanitize_obs(s_obs)
        cont_hour, dow, cm_now, _cm_soon, raw_num_occ = self.p.decode_time(s_obs)
        step_in_day = int(round((cont_hour % 24.0) * 12.0)) % 288

        # Update V3 observer & shadow 3R3C observer + causal T_out forecaster.
        st = self.observer.update(s_obs, cont_hour, dow, cm_now, raw_num_occ)
        assert isinstance(st, ObserverStateV3)
        tz_obs, t_out_obs = self._read_obs_t_zones(s_obs)
        ta3, ts3, tw3 = self.obs3r3c.step_update(
            y_obs_k=tz_obs,
            q_prev2_w=self.prev_q_net_2,
            t_out2_k=self.prev_t_out_2,
            cm2=self.prev_cm_2,
            q_prev1_w=self.prev_q_net_1,
            t_out1_k=self.prev_t_out_1,
            cm1=self.prev_cm_1,
        )
        self.forecaster.update(float(st.t_out), cont_hour)
        q_delta_abs = np.abs(self.prev_q_net_1 - self.prev_q_net_2)

        c_lo, c_hi = self.p.comfort_temp_window
        e_lo, e_hi = self.p.eco_temp_window
        _ = e_lo
        zlo_c, zhi_c = self._read_zone_bands(s_obs, c_lo, c_hi)

        t_out = float(st.t_out)
        ms = float(self.p.morning_start_hour)
        es = float(self.p.evening_start_hour)
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))

        # V4 Hygiene occupancy / holiday / 18:55 / per-zone departure belief.
        v4_occ, is_wd_est, z_occ_mask = self._update_v4_occupancy(
            cont_hour=cont_hour,
            dow=dow,
            cm_now=cm_now,
            raw_occ=raw_num_occ,
            t_out=t_out,
            q_delta_abs=q_delta_abs,
        )

        # Combine V3 safe-holiday logic with V4 fast 18:55 / holiday / EOD shutoff.
        if dow != self._l5_dow:
            self._l5_dow = dow
            self._l5_cold_day = False
        if t_out < self.l5_cold_latch_k:
            self._l5_cold_day = True
        cold = self._l5_cold_day
        s1 = st.stage1_holiday and (not cold)
        s2 = st.is_holiday_full and ((not cold) or self.l5_cold_stage2_only)
        is_1855 = cm_now and (step_in_day == int(es) * 12 - 1)
        full_shutoff = cm_now and (
            is_1855
            or (not v4_occ)
            or st.all_departed_full
            or (s2 and (not cold) and t_out >= self.l5_polar_standby_k)
        )
        warm_standby = (
            cm_now
            and (not full_shutoff)
            and (s1 or s2 or st.all_departed)
        )
        active_occupied = cm_now and (not full_shutoff) and (not warm_standby)

        if active_occupied:
            self._unocc_off_hours = 0.0
        else:
            self._unocc_off_hours = min(120.0, self._unocc_off_hours + STEP_HOURS)

        # Morning pre-conditioning & JIT boiler precharge.
        fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt = (
            self._compute_start_late_wakeup(
                st=st,
                ta3=ta3,
                ts3=ts3,
                tw3=tw3,
                cm_now=cm_now,
                cont_hour=cont_hour,
                dow=dow,
                h_to=h_to,
                zlo_c=zlo_c,
                zhi_c=zhi_c,
            )
        )

        is_precond_k = (not cm_now) & (t_req_k > 0.01) & (h_to <= t_req_k)
        freeze_guard_k = (
            ((not cm_now) | full_shutoff | warm_standby)
            & (~is_precond_k)
            & fg_active_k
        )
        any_unocc_active = bool(np.any(is_precond_k | freeze_guard_k))

        # L3: Strictly P_AC == 0 Free-Economizer morning slab pre-cool + ASHP diurnal.
        econ_precool_active = False
        ashp_preheat_boost_k = 0.0
        if self.cfg.enable_econ_ashp_arb and is_wd_est:
            if self.cfg.enable_clairvoyance and self.trace is not None:
                i0 = min(self.step_idx + 12, self.trace.t_out_k.size - 1)
                i1 = min(self.step_idx + 144, self.trace.t_out_k.size)
                fut_t = self.trace.t_out_k[i0:i1]
            else:
                fut_t = self.forecaster.forecast(
                    cont_hour, np.arange(12, 144, 6, dtype=np.int64)
                )
            fut_max = float(np.max(fut_t)) if fut_t.size > 0 else t_out
            fut_min = float(np.min(fut_t)) if fut_t.size > 0 else t_out

            if (
                4.0 <= cont_hour <= 11.5
                and t_out < min(float(np.mean(st.t_air_now)) - 0.8, 292.5)
                and (fut_max > 289.5 or self.forecaster.max_seen_24h > 290.5)
            ):
                econ_precool_active = True
                self.econ_precool_steps += 1
            if (
                st.is_ashp
                and active_occupied
                and (t_out - fut_min) >= 2.0
                and t_out < 285.0
            ):
                ashp_preheat_boost_k = min(1.2, 0.22 * (t_out - fut_min))

        # Allow strictly-free economizer pre-cool before 06:00 if rooms > 294.5 K.
        econ_unocc_k = np.zeros(self.n_ahus, dtype=bool)
        if (not active_occupied) and (not any_unocc_active) and econ_precool_active:
            for k in range(self.n_ahus):
                zi = self._ahu_zone_idx[k]
                if zi.size > 0 and float(np.mean(st.t_air_now[zi])) > c_lo + 0.5:
                    econ_unocc_k[k] = True
            if np.any(econ_unocc_k):
                any_unocc_active = True

        t_hw_min = float(self.p.water_temp_range.min_native)
        t_hw_max = float(self.p.water_temp_range.max_native)
        dp_min = float(self.p.water_dp_range.min_native)
        dp_max = float(self.p.water_dp_range.max_native)

        upcoming_precharge = (
            (not cm_now) and (t_precharge_h > 0.01) and (h_to <= t_precharge_h)
        )
        idle_t_hw = float(
            np.clip(
                t_pre_tgt if upcoming_precharge else 310.0,
                t_hw_min,
                t_hw_max,
            )
        )

        continuous = np.zeros(self.p.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.p.n_discrete, dtype=np.int32)

        if not active_occupied and not warm_standby and not any_unocc_active:
            ahu_on_arr = np.zeros(self.n_ahus, dtype=np.int32)
            t_sa_est_arr = np.full(self.n_ahus, t_out, dtype=np.float64)
            p_cmd_arr = np.zeros(self.n_ahus, dtype=np.float64)
            damper_all = np.full(self.n_zones, MIN_DAMPER, dtype=np.float64)
            reheat_all = np.zeros(self.n_zones, dtype=np.float64)
            for ahu in self.p.ahus:
                discrete[ahu.act_discrete_idx] = 0
                continuous[ahu.act_temp_idx] = np.float32(ahu.sat_range.min_norm)
                if ahu.act_pressure_idx is not None:
                    continuous[ahu.act_pressure_idx] = np.float32(
                        ahu.pressure_range.min_norm
                    )
                if ahu.act_recirc_idx is not None:
                    continuous[ahu.act_recirc_idx] = np.float32(
                        ahu.recirc_range.max_norm
                    )
            if self._act_dmp_idx.size > 0:
                continuous[self._act_dmp_idx] = np.float32(self.p.damper_range.min_norm)
            if self._act_rht_idx.size > 0:
                continuous[self._act_rht_idx] = np.float32(self.p.reheat_range.min_norm)
            if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
                discrete[self.p.water_discrete_idx] = 0
            if self.p.water_temp_idx is not None:
                continuous[self.p.water_temp_idx] = np.float32(
                    self.p.water_temp_range.to_normalized(idle_t_hw)
                )
            if self.p.water_pressure_idx is not None:
                continuous[self.p.water_pressure_idx] = np.float32(
                    self.p.water_dp_range.min_norm
                )
            self.observer.record_action(
                ahu_on=ahu_on_arr,
                t_sa=t_sa_est_arr,
                p_ahu=p_cmd_arr,
                hws_on=0,
                t_hw=idle_t_hw,
                dp_bar=0.0,
                damper=damper_all,
                reheat=reheat_all,
                q_max=st.q_max,
            )
            self._shift_v4_memory(np.zeros(self.n_zones), t_out_obs, cm_now)
            return {"continuous_action": continuous, "discrete_action": discrete}

        # End-of-day margin taper.
        if self.enable_l2_eod_coast and active_occupied:
            hours_left_m = max(0.0, es - cont_hour)
            if hours_left_m <= self.eod_coast_horizon_h:
                taper_occ = float(
                    np.clip(
                        (hours_left_m - 0.15)
                        / max(0.1, self.eod_coast_horizon_h - 0.15),
                        0.0,
                        1.0,
                    )
                )
            else:
                taper_occ = 1.0
        else:
            taper_occ = (
                float(np.clip((es - cont_hour) / 0.5, 0.0, 1.0))
                if active_occupied
                else 1.0
            )

        if self.enable_adaptive_margin and self.n_zones > 0:
            margin_v = (
                np.clip(
                    self.k_sigma_margin * st.sigma_innov, self.margin_floor_k, 0.22
                )
                * taper_occ
            )
        else:
            margin_v = np.full(
                self.n_zones, self.margin_floor_k * taper_occ, dtype=np.float64
            )

        end_taper = 0.0
        hours_left = max(0.0, es - cont_hour) if active_occupied else 99.0
        empty_ahu_k = np.zeros(self.n_ahus, dtype=bool)
        if active_occupied:
            occ_w_now: float | np.ndarray = 1.0
            occ_w_fut = 1.0 if hours_left >= 2.0 * STEP_HOURS else 0.0
            end_taper = float(np.clip((hours_left - 0.5) / 1.5, 0.0, 1.0))
            zlo_now = zlo_c.copy() + ashp_preheat_boost_k
            zhi_now = zhi_c.copy()
            if econ_precool_active:
                zhi_now = np.minimum(zhi_now, zlo_c + 0.40)
            if self.cfg.enable_omni_dep or self.cfg.enable_causal_dep:
                dep_pad = 2.1 if self.cfg.enable_omni_dep else 0.9
                zlo_now = np.where(z_occ_mask, zlo_now, zlo_c - dep_pad)
                zhi_now = np.where(z_occ_mask, zhi_now, zhi_c + dep_pad)
                margin_v = np.where(z_occ_mask, margin_v, 0.0)
                for k in range(self.n_ahus):
                    zi = self._ahu_zone_idx[k]
                    if zi.size > 0 and (not np.any(z_occ_mask[zi])):
                        empty_ahu_k[k] = True
        elif warm_standby:
            sb_pad = 1.8
            occ_w_now = 0.25
            occ_w_fut = 0.0
            zlo_now = np.full(self.n_zones, c_lo - sb_pad, dtype=np.float64)
            zhi_now = np.full(self.n_zones, c_hi + sb_pad, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)
        else:
            occ_w_fut = 0.0
            k_ahus = self.n_ahus
            occ_w_k = np.zeros(k_ahus, dtype=np.float64)
            zlo_now = np.full(self.n_zones, 200.0, dtype=np.float64)
            zhi_now = np.full(self.n_zones, 350.0, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)

            lock_h = self.precond_arrival_lock_h
            if self.cold_lock_t_out_k > 0.0 and t_out < self.cold_lock_t_out_k:
                lock_h = max(lock_h, 0.25)
            h_to_eff = max(0.0, h_to - lock_h)
            span_k = np.maximum(t_req_k - lock_h, 0.10)
            ramp_lin_k = 1.0 - np.clip(h_to_eff / span_k, 0.0, 1.0)

            for k in range(k_ahus):
                z_idx = self._ahu_zone_idx[k]
                if z_idx.size == 0:
                    continue
                if is_precond_k[k]:
                    if self.cfg.enable_start_late:
                        # Late sprint: full target immediately when triggered!
                        zlo_now[z_idx] = zlo_c[z_idx]
                        zhi_now[z_idx] = zhi_c[z_idx]
                        occ_w_k[k] = 1.0
                        margin_v[z_idx] = 0.08
                    else:
                        cap_lim = float(np.clip((float(t_req_k[k]) - 2.0) / 3.0, 0.0, 1.0))
                        exp_k = self.precond_convex_exp * (1.0 - cap_lim) + 1.15 * cap_lim
                        slack_k = self.precond_init_slack * (1.0 - cap_lim) + 0.55 * cap_lim
                        rk = float(ramp_lin_k[k]) ** max(1.0, exp_k)
                        max_cd_k = float(
                            np.max(np.maximum(0.0, zlo_c[z_idx] - st.t_air_now[z_idx]))
                        )
                        max_hd_k = float(
                            np.max(np.maximum(0.0, st.t_air_now[z_idx] - zhi_c[z_idx]))
                        )
                        zlo_now[z_idx] = zlo_c[z_idx] - (1.0 - rk) * max(
                            0.8, slack_k * max_cd_k
                        )
                        zhi_now[z_idx] = zhi_c[z_idx] + (1.0 - rk) * max(
                            0.8, slack_k * max_hd_k
                        )
                        occ_w_k[k] = 0.45 + 0.55 * rk
                        margin_v[z_idx] = self.margin_floor_k
                elif freeze_guard_k[k]:
                    fg_lo = float(fg_floor_k[k])
                    deep_breach = float(np.min(st.t_air_now[z_idx])) < (fg_lo - 2.5)
                    occ_w_k[k] = 0.55 if deep_breach else 0.30
                    zlo_now[z_idx] = fg_lo
                    zhi_now[z_idx] = e_hi + 10.0
                    margin_v[z_idx] = 0.0
                elif econ_unocc_k[k]:
                    occ_w_k[k] = 0.35
                    zlo_now[z_idx] = c_lo - 0.5
                    zhi_now[z_idx] = c_lo + 0.20
                    margin_v[z_idx] = 0.0
            occ_w_now = occ_w_k

        # ADMM schedule (exact V3 call).
        refresh_n = 4 if self.enable_l4_outlier_p_and_admm else self.admm_refresh_steps
        if self.enable_admm_mpc and active_occupied and self.n_zones > 0:
            if self._last_admm_step < 0 or (st.step - self._last_admm_step) >= refresh_n:
                if self.enable_l4_outlier_p_and_admm:
                    shift_0, lam_m = self._compute_admm_schedule_v3(
                        st=st, cont_hour=cont_hour, dow=dow, zlo_c=zlo_c, zhi_c=zhi_c
                    )
                else:
                    shift_0, lam_m = self._solve_12block_admm(
                        st=st, cont_hour=cont_hour, dow=dow, zlo_c=zlo_c, zhi_c=zhi_c
                    )
                self._last_admm_step = st.step
                self._last_admm_shift = shift_0
                self._last_admm_lambda_m = lam_m
            admm_shift = self._last_admm_shift
            lambda_m = self._last_admm_lambda_m
        else:
            admm_shift = np.zeros(self.n_zones, dtype=np.float64)
            lambda_m = np.zeros(self.n_zones, dtype=np.float64)

        margin_hi = margin_v
        if active_occupied and self.margin_floor_cool_k >= 0.0 and self.n_zones > 0:
            if self.enable_adaptive_margin:
                base_hi = np.clip(
                    self.k_sigma_margin * st.sigma_innov,
                    self.margin_floor_cool_k,
                    0.22,
                )
            else:
                base_hi = np.full(self.n_zones, self.margin_floor_cool_k, dtype=np.float64)
            margin_hi = base_hi * taper_occ
            if self.cfg.enable_omni_dep or self.cfg.enable_causal_dep:
                margin_hi = np.where(z_occ_mask, margin_hi, 0.0)

        zlo_t = np.minimum(zhi_now - 0.4, zlo_now + margin_v)
        zhi_t = np.maximum(zlo_t + 0.4, zhi_now - margin_hi)
        if (
            active_occupied
            and self.enable_admm_mpc
            and not (self.enable_l2_eod_coast and hours_left <= 0.75)
        ):
            if self.enable_l4_outlier_p_and_admm:
                delta_hi = np.where(
                    admm_shift >= 0.0, 0.15 * admm_shift, 0.35 * admm_shift
                )
                zhi_t = np.clip(
                    zhi_t + delta_hi,
                    zlo_t + 0.35,
                    np.maximum(zlo_t + 0.35, zhi_now - 0.04),
                )
                zlo_t = np.clip(
                    zlo_t, np.minimum(zhi_t - 0.35, zlo_now + 0.04), zhi_t - 0.35
                )
            else:
                zhi_t = np.maximum(
                    zlo_t + 0.35, zhi_t + np.minimum(0.0, 0.35 * admm_shift)
                )

        # Reward evaluates at t + 5 min.
        rew_hour = (cont_hour + STEP_HOURS) % 24.0
        lam_e_raw, lam_g_raw = exact_combined_marginal_weights(
            rew_hour, dow, self.n_ahus, is_holiday=(not is_wd_est)
        )
        if self.enable_l2_eod_coast and active_occupied and hours_left <= 0.75:
            w_ramp = float(np.clip((0.75 - hours_left) / 0.75, 0.0, 1.0))
            eff_e_scale = self.elec_weight_scale + w_ramp * max(
                0.0, 1.00 - self.elec_weight_scale
            )
            eff_g_scale = self.gas_weight_scale + w_ramp * max(
                0.0, 1.00 - self.gas_weight_scale
            )
        else:
            eff_e_scale = self.elec_weight_scale
            eff_g_scale = self.gas_weight_scale

        lam_e = eff_e_scale * lam_e_raw
        lam_g = eff_g_scale * lam_g_raw
        lam_e_rec = min(eff_e_scale, self.recovery_weight_scale) * lam_e_raw
        lam_g_rec = min(eff_g_scale, self.recovery_weight_scale) * lam_g_raw
        if st.is_ashp:
            cop_now = float(np.clip(3.2 + 0.05 * ((t_out - 273.15) - 7.0), 1.0, 5.0))
            lam_rht = lam_e / cop_now
            lam_rht_rec = lam_e_rec / cop_now
        else:
            lam_rht = lam_g
            lam_rht_rec = lam_g_rec

        d_total = st.alpha + st.g_mass
        q_heat_need = d_total * np.maximum(0.0, zlo_t - st.t_free_next)
        t_hw_eff = (
            float(t_hw_max)
            if st.is_ashp
            else float(np.clip(max(st.t_hw_obs, 312.0), 310.0, t_hw_max))
        )

        if self.n_zones == 0 or float(np.max(q_heat_need)) <= 10.0:
            hws_on_pre = 0
            dp_pre = 0.0
        else:
            cold_vent_heat = np.where(
                (t_out < 288.15) & (zlo_t > st.t_free_next - 1.5),
                0.10
                * AIR_RHO_CP
                * st.q_max
                * math.sqrt(0.10)
                * np.maximum(0.0, c_lo - (0.7 * c_lo + 0.3 * t_out)),
                0.0,
            )
            q_heat_plan = q_heat_need + cold_vent_heat
            hws_on_pre = 1
            peak_q = float(np.max(q_heat_plan))
            cw_req = (1.35 * peak_q + 2000.0) / max(12.0, t_hw_eff - 290.0)
            dp_pre = float(
                np.clip(
                    (cw_req / (WATER_RHO_CP * VAV_REHEAT_KV_SI)) ** 2,
                    max(1.5, dp_min),
                    min(20.0, dp_max),
                )
            )

        (
            ahu_on_arr,
            sat_cmd_arr,
            p_cmd_arr,
            rec_cmd_arr,
            t_sa_est_arr,
            damper_all,
            reheat_all,
            q_rht_all,
        ) = self._evaluate_all_ahus_v3(
            st=st,
            zlo=zlo_now,
            zhi=zhi_now,
            zlo_t=zlo_t,
            zhi_t=zhi_t,
            c_lo=c_lo,
            occ_w_now=occ_w_now,
            occ_w_fut=occ_w_fut,
            end_taper=end_taper,
            hours_left=hours_left,
            ms=ms,
            cont_hour=cont_hour,
            hws_on=hws_on_pre,
            t_hw_eff=t_hw_eff,
            dp_bar=dp_pre,
            lam_e=lam_e,
            lam_rht=lam_rht,
            lam_e_rec=lam_e_rec,
            lam_rht_rec=lam_rht_rec,
            is_active_occ=active_occupied,
            lambda_m=lambda_m,
        )

        # L1b: Shut completely empty AHUs OFF (`0 W` OA & fan).
        if active_occupied and np.any(empty_ahu_k):
            for k in range(self.n_ahus):
                if empty_ahu_k[k]:
                    zi = self._ahu_zone_idx[k]
                    if zi.size > 0 and float(np.min(st.t_air_now[zi])) >= c_lo - 2.0:
                        ahu_on_arr[k] = 0
                        p_cmd_arr[k] = 0.0
                        reheat_all[zi] = 0.0
                        q_rht_all[zi] = 0.0
                        damper_all[zi] = MIN_DAMPER

        # L3: Strictly enforce `P_AC == 0` on free-economizer morning pre-cool AHUs.
        if econ_precool_active:
            for k in range(self.n_ahus):
                if ahu_on_arr[k] == 1 and (econ_unocc_k[k] or active_occupied):
                    zi = self._ahu_zone_idx[k]
                    if zi.size > 0 and float(np.sum(q_rht_all[zi])) < 100.0:
                        rec_cmd_arr[k] = 0.0
                        sat_cmd_arr[k] = max(sat_cmd_arr[k], t_out + 0.35)

        # L2a: Exact PR #3 flow-weighted T_ret & C_kink-safe reheat refinement.
        if self.cfg.enable_high_tdis:
            for k in range(self.n_ahus):
                if ahu_on_arr[k] != 1:
                    continue
                zi = self._ahu_zone_idx[k]
                if zi.size == 0:
                    continue
                s_p = math.sqrt(max(p_cmd_arr[k], MIN_STATIC_PRESSURE_PA) / DESIGN_STATIC_PRESSURE_PA)
                q_u = damper_all[zi] * st.q_max[zi] * s_p
                q_s = float(np.sum(q_u))
                if q_s > 1.0e-6:
                    t_ret_fw = float(np.sum(q_u * st.t_air_now[zi]) / q_s)
                    rec_e = min(float(rec_cmd_arr[k]), MAX_RECIRC)
                    t_mix_fw = rec_e * t_ret_fw + (1.0 - rec_e) * t_out
                    t_sa_fw = min(t_mix_fw, float(sat_cmd_arr[k]))
                    t_sa_est_arr[k] = t_sa_fw
                    # Prevent C_kink saturation overflow (clamp damper <= 0.94 * g_peak).
                    if hws_on_pre != 0 and dp_pre > 0.0:
                        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_pre, 0.1))
                        g_peak = cw_max * max(0.0, t_hw_eff - t_sa_fw) / max(
                            0.5, MAX_DISCHARGE_AIR_K - t_sa_fw
                        )
                        g_full = AIR_RHO_CP * st.q_max[zi] * s_p
                        d_kink_cap = np.clip(0.94 * g_peak / np.maximum(g_full, 1.0e-6), MIN_DAMPER, 1.0)
                        heating_z = reheat_all[zi] > 1.0e-4
                        damper_all[zi] = np.where(
                            heating_z, np.minimum(damper_all[zi], d_kink_cap), damper_all[zi]
                        )

        # HARD ANTI-REWARD-HACKING CO-REDUCED ASHP CAP (<= 165 kW < 180 kW).
        if st.is_ashp:
            tot_q_rht = float(np.sum(q_rht_all))
            if tot_q_rht > ASHP_HARD_CAP_W:
                def_z = np.maximum(0.05, zlo_c - st.t_air_now)
                w_p = np.where(q_rht_all > 1.0, def_z * np.sqrt(q_rht_all), 0.0)
                w_s = float(np.sum(w_p))
                if w_s > 0.0:
                    alloc = np.minimum(q_rht_all, ASHP_HARD_CAP_W * (w_p / w_s))
                    rem = ASHP_HARD_CAP_W - float(np.sum(alloc))
                    if rem > 10.0:
                        hd = np.maximum(0.0, q_rht_all - alloc)
                        hs = float(np.sum(hd))
                        if hs > 0.0:
                            alloc += rem * (hd / hs)
                    q_rht_all = alloc
                else:
                    q_rht_all *= ASHP_HARD_CAP_W / tot_q_rht

                for k in range(self.n_ahus):
                    zi = self._ahu_zone_idx[k]
                    if ahu_on_arr[k] == 1 and zi.size > 0 and float(np.sum(q_rht_all[zi])) > 1.0:
                        p_cmd_arr[k] = MIN_STATIC_PRESSURE_PA
                        s_p = math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
                        g_full = AIR_RHO_CP * st.q_max[zi] * s_p
                        t_sa_k = float(t_sa_est_arr[k])
                        g_need = q_rht_all[zi] / max(1.0, MAX_DISCHARGE_AIR_K - t_sa_k)
                        damper_all[zi] = np.clip(
                            g_need / np.maximum(g_full, 1.0e-6), MIN_DAMPER, 1.0
                        )
                        g_air = damper_all[zi] * g_full
                        q_rht_all[zi] = np.minimum(
                            q_rht_all[zi],
                            g_air * max(0.0, MAX_DISCHARGE_AIR_K - t_sa_k),
                        )
                        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_pre, 1.0))
                        reheat_all[zi] = np.clip(
                            q_rht_all[zi] / max(1.0, cw_max * max(1.0, t_hw_eff - t_sa_k)),
                            0.0,
                            1.0,
                        )

        if active_occupied:
            self.occ_ahu_tot_cnt += self.n_ahus
            self.occ_ahu_on_cnt += int(np.sum(ahu_on_arr > 0))
            tot_r = float(np.sum(q_rht_all))
            if tot_r > 100.0:
                self.rem_coil_w_ema = 0.92 * self.rem_coil_w_ema + 0.08 * tot_r

        # Hydronic KKT + TRUE 310 K afternoon boiler tank drain (`L1a+`).
        active_rht = (ahu_on_arr[self._z_ahu_idx] != 0) & (reheat_all > 1e-4)
        if np.any(active_rht):
            hws_on = 1
            t_hw_cmd, dp_kkt = self._solve_kkt_hws(
                q_rht_req_z=q_rht_all,
                t_sa_z=t_sa_est_arr[self._z_ahu_idx],
                t_hw_obs=st.t_hw_obs,
                t_hw_min=t_hw_min,
                t_hw_max=t_hw_max,
                dp_min=dp_min,
                dp_max=dp_max,
                is_ashp=st.is_ashp,
                lam_e=lam_e,
                lam_g=lam_g,
                tank_loss_w_per_k=self.hws_tank_loss_w_per_k,
            )
            max_r = float(np.max(reheat_all[active_rht]))
            dp_floor_exact = dp_pre * ((max_r / 0.98) ** 2)
            dp_cmd = float(
                np.clip(max(dp_kkt, dp_floor_exact), max(dp_min, 1.0), dp_max)
            )
            if dp_pre > 1e-6 and dp_cmd != dp_pre:
                scale_r = math.sqrt(dp_pre / max(dp_cmd, 1e-6))
                reheat_all = np.where(
                    active_rht, np.clip(reheat_all * scale_r, 0.0, 1.0), 0.0
                )
            if (not st.is_ashp) and t_out < 263.15:
                t_hw_cmd = max(t_hw_cmd, 336.0)

            # True 310 K predictive afternoon tank drain (removes V3's 324K/318K floor!).
            if self.cfg.enable_hygiene_drain and (not st.is_ashp) and active_occupied:
                rem_steps = max(0, int(es) * 12 - 1 - step_in_day)
                rem_coil_j = self.rem_coil_w_ema * DT_SEC * float(rem_steps)
                rem_loss_j = (
                    UA_TANK_WK * max(0.0, 322.0 - t_out) * DT_SEC * float(rem_steps)
                )
                e_stored_j = C_TANK_JK * max(0.0, float(st.t_hw_obs) - 310.3)
                t_sa_z_cur = t_sa_est_arr[self._z_ahu_idx]
                hyd_req_z = np.where(
                    active_rht,
                    t_sa_z_cur + q_rht_all / (0.92 * C_WATER_MAX_WK),
                    310.0,
                )
                t_hyd_min = float(np.max(hyd_req_z)) + 1.8
                max_h_def = float(np.max(np.maximum(0.0, zlo_now - st.t_air_now)))
                if (
                    step_in_day >= 138
                    and (rem_coil_j + rem_loss_j) <= 1.08 * e_stored_j
                    and float(st.t_hw_obs) > max(310.5, t_hyd_min)
                    and max_h_def < 0.45
                ):
                    t_hw_cmd = float(np.clip(t_hw_min, t_hw_min, t_hw_max))
                elif float(st.t_hw_obs) > max(t_hw_cmd + 2.5, t_hyd_min) and max_h_def < 0.25:
                    t_hw_cmd = float(np.clip(t_hw_min, t_hw_min, t_hw_max))
        else:
            hws_on = 0
            dp_cmd = dp_min
            t_hw_cmd = idle_t_hw

        # Encode normalized Gym action dictionary.
        for k, ahu in enumerate(self.p.ahus):
            discrete[ahu.act_discrete_idx] = int(ahu_on_arr[k])
            continuous[ahu.act_temp_idx] = np.float32(
                ahu.sat_range.to_normalized(float(sat_cmd_arr[k]))
            )
            if ahu.act_pressure_idx is not None:
                continuous[ahu.act_pressure_idx] = np.float32(
                    ahu.pressure_range.to_normalized(float(p_cmd_arr[k]))
                )
            if ahu.act_recirc_idx is not None:
                continuous[ahu.act_recirc_idx] = np.float32(
                    ahu.recirc_range.to_normalized(float(rec_cmd_arr[k]))
                )

        if self._act_dmp_idx.size > 0:
            dr = self.p.damper_range
            d_span = max(dr.max_native - dr.min_native, 1e-9)
            d_norm = dr.min_norm + (
                np.clip(damper_all, dr.min_native, dr.max_native) - dr.min_native
            ) / d_span * (dr.max_norm - dr.min_norm)
            continuous[self._act_dmp_idx] = d_norm.astype(np.float32)

        if self._act_rht_idx.size > 0:
            rr = self.p.reheat_range
            r_span = max(rr.max_native - rr.min_native, 1e-9)
            r_norm = rr.min_norm + (
                np.clip(reheat_all, rr.min_native, rr.max_native) - rr.min_native
            ) / r_span * (rr.max_norm - rr.min_norm)
            continuous[self._act_rht_idx] = r_norm.astype(np.float32)

        if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
            discrete[self.p.water_discrete_idx] = int(hws_on)
        if self.p.water_temp_idx is not None:
            continuous[self.p.water_temp_idx] = np.float32(
                self.p.water_temp_range.to_normalized(float(t_hw_cmd))
            )
        if self.p.water_pressure_idx is not None:
            continuous[self.p.water_pressure_idx] = np.float32(
                self.p.water_dp_range.to_normalized(float(dp_cmd))
            )

        self.observer.record_action(
            ahu_on=ahu_on_arr,
            t_sa=t_sa_est_arr,
            p_ahu=p_cmd_arr,
            hws_on=hws_on,
            t_hw=t_hw_cmd if st.is_ashp else st.t_hw_obs,
            dp_bar=dp_cmd,
            damper=damper_all,
            reheat=reheat_all,
            q_max=st.q_max,
        )

        # Estimate net sensible heat per zone for shadow 3R3C observer.
        s_p_z = np.sqrt(
            np.maximum(p_cmd_arr[self._z_ahu_idx], MIN_STATIC_PRESSURE_PA)
            / DESIGN_STATIC_PRESSURE_PA
        )
        g_air_z = np.where(
            ahu_on_arr[self._z_ahu_idx] > 0,
            AIR_RHO_CP * damper_all * st.q_max * s_p_z,
            0.0,
        )
        q_net_est = g_air_z * (t_sa_est_arr[self._z_ahu_idx] - st.t_air_now) + np.where(
            active_rht, q_rht_all, 0.0
        )
        self._shift_v4_memory(q_net_est, t_out_obs, cm_now)

        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        return {"continuous_action": continuous, "discrete_action": discrete}

    def _shift_v4_memory(
        self, q_net_w: np.ndarray, t_out_k: float, cm_now: bool
    ) -> None:
        """Shift 1-step-lagged heat memory for shadow `FastObserver3R3C`."""
        self.prev_q_net_2 = self.prev_q_net_1
        self.prev_q_net_1 = q_net_w.copy()
        self.prev_t_out_2 = self.prev_t_out_1
        self.prev_t_out_1 = float(t_out_k)
        self.prev_cm_2 = self.prev_cm_1
        self.prev_cm_1 = bool(cm_now)
        self.step_idx += 1

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Alias `get_action` -> `select_action` matching `run_waterfall.py`."""
        return self.select_action(obs)
