"""Clean, strictly isolated Stage 4A.1 Wave 1b policies & rungs.

Imports frozen `src/sb_ctrl/` and `src/sb_ctrl_v3/` READ-ONLY (zero mutations).
Each rung isolates a single verified physics, observer, edge-hygiene, cooling,
or occupancy-tomography lever with zero Wave-1 cross-contamination:
  - `W1b_R0_V3`: Frozen V3 anchor (`238f96383688d7e3`), zero ASHP 165 kW clamp.
  - `W1b_D1_TailFeas`: Max-heat comfort-feasibility diagnostic on `TAIL4`.
  - `W1b_R1_TsaEchoFix`: Pure `observer_v2.py:265` 305 K `T_sa` echo fix.
  - `W1b_R2_PlantParity`: `R1` + PR #3 flow-weighted `T_ret` + post-KKT `C_kink`/R_hdr.
  - `W1b_R3_BlindFastID`: `R2` + unlocked `kappa`/wide `UA`/adaptive `beta_fast` ID.
  - `W1b_R4_EdgeDrain`: `R1` + Day-0 occ + adaptive `k*` holiday + `18:55` + `310 K` drain.
  - `W1b_R5_ColdStartLate`: `R1` + deep-cold excess-buffer Start-Late + landing feedback.
  - `W1b_R6_CoolSAT17_Flush`: `R1` + no mech-ADMM + 17-pt SAT + `0.06 K` + P_AC=0 flush.
  - `W1b_D2_OmniPM_Lagged`: Lag-honest PM-only oracle (`occ_zones_step`, `>= 13:00`).
  - `W1b_R7_CausalBayesPM`: `R2` + full-day Bayes tomography (PM-only release).
  - `W1b_R8_Combo_NoTom`: `R1 + R2 + R3 + R4 + R5 + R6` (Slot B candidate).
  - `W1b_R9_Combo_Full`: `R1 + R2 + R3 + R4 + R5 + R6 + R7` (Slot A candidate).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from sb_ctrl.observer import (
    AIR_RHO_CP,
    DESIGN_STATIC_PRESSURE_PA,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    VAV_REHEAT_KV_SI,
    WATER_RHO_CP,
    compute_hvac_terms_vec,
)
from sb_ctrl.observer_v2 import BETA_BANK, TAU_BANK_H
from sb_ctrl.policies.switched_mpc import (
    ECON_K_PER_PA,
    MAX_DISCHARGE_AIR_K,
    STEP_HOURS,
    exact_combined_marginal_weights,
)
from sb_ctrl_v3.observer_v3 import CalibratedObserverV3, ObserverStateV3
from sb_ctrl_v3.switched_mpc_v7 import SwitchedMPCV7Policy
from scripts.v4_stage4a.clairvoyant_probe import ClairvoyantTrace
from scripts.v4_stage4a.scenarios import V3_ANCHOR_CONFIG
from scripts.v4_stage4a.wave1b_tomography import BayesOccupancyTomography


@dataclass(frozen=True)
class Wave1bRungConfig:
    """Declarative specification for one isolated Stage 4A.1 Wave 1b rung."""

    rung_id: str
    description: str
    subsets: tuple[str, ...]
    is_v3_anchor: bool = False
    enable_tail_feas_oracle: bool = False
    fix_tsa_echo: bool = False
    enable_plant_parity: bool = False
    enable_blind_fast_id: bool = False
    enable_edge_hygiene: bool = False
    enable_cold_start_late: bool = False
    enable_cool_sat17_flush: bool = False
    enable_omni_pm_lagged: bool = False
    enable_causal_bayes_pm: bool = False


WAVE1B_RUNGS: dict[str, Wave1bRungConfig] = {
    "W1b_R0_V3": Wave1bRungConfig(
        rung_id="W1b_R0_V3",
        description="Frozen L0_V3 anchor (238f96383688d7e3), zero ASHP clamp",
        subsets=("T8", "NF4", "TAIL4"),
        is_v3_anchor=True,
    ),
    "W1b_D1_TailFeas": Wave1bRungConfig(
        rung_id="W1b_D1_TailFeas",
        description="Diagnostic: max-heat C_kink-optimal comfort feasibility on TAIL4",
        subsets=("TAIL4",),
        enable_tail_feas_oracle=True,
        fix_tsa_echo=True,
        enable_plant_parity=True,
    ),
    "W1b_R1_TsaEchoFix": Wave1bRungConfig(
        rung_id="W1b_R1_TsaEchoFix",
        description="Isolated: fix observer_v2.py:265 305K T_sa sensor echo bug",
        subsets=("T8", "NF4", "TAIL4"),
        fix_tsa_echo=True,
    ),
    "W1b_R2_PlantParity": Wave1bRungConfig(
        rung_id="W1b_R2_PlantParity",
        description="R1 + PR#3 flow-weighted T_ret + post-KKT C_kink & R_hdr re-clamp",
        subsets=("T8", "NF4", "TAIL4"),
        fix_tsa_echo=True,
        enable_plant_parity=True,
    ),
    "W1b_R3_BlindFastID": Wave1bRungConfig(
        rung_id="W1b_R3_BlindFastID",
        description="R2 + unlocked kappa/wide UA/adaptive beta_fast online ID",
        subsets=("T8", "NF4", "TAIL4"),
        fix_tsa_echo=True,
        enable_plant_parity=True,
        enable_blind_fast_id=True,
    ),
    "W1b_R4_EdgeDrain": Wave1bRungConfig(
        rung_id="W1b_R4_EdgeDrain",
        description="R1 + Day-0 occ + adaptive k* holiday + 18:55 + EoD + 310K drain",
        subsets=("T8",),
        fix_tsa_echo=True,
        enable_edge_hygiene=True,
    ),
    "W1b_R5_ColdStartLate": Wave1bRungConfig(
        rung_id="W1b_R5_ColdStartLate",
        description="R1 + deep-cold excess-buffer Start-Late + 06:00 landing feedback",
        subsets=("T8",),
        fix_tsa_echo=True,
        enable_cold_start_late=True,
    ),
    "W1b_R6_CoolSAT17_Flush": Wave1bRungConfig(
        rung_id="W1b_R6_CoolSAT17_Flush",
        description="R1 + kill mech-ADMM + 17-pt SAT + 0.06K warm margin + P_AC=0 flush",
        subsets=("T8",),
        fix_tsa_echo=True,
        enable_cool_sat17_flush=True,
    ),
    "W1b_D2_OmniPM_Lagged": Wave1bRungConfig(
        rung_id="W1b_D2_OmniPM_Lagged",
        description="Diagnostic: lag-honest PM-only occupancy oracle (>=13:00, step occ)",
        subsets=("T8",),
        fix_tsa_echo=True,
        enable_plant_parity=True,
        enable_omni_pm_lagged=True,
    ),
    "W1b_R7_CausalBayesPM": Wave1bRungConfig(
        rung_id="W1b_R7_CausalBayesPM",
        description="R2 + causal AM-tracked/PM-released N_t-gated Bayes tomography",
        subsets=("T8",),
        fix_tsa_echo=True,
        enable_plant_parity=True,
        enable_causal_bayes_pm=True,
    ),
    "W1b_R8_Combo_NoTom": Wave1bRungConfig(
        rung_id="W1b_R8_Combo_NoTom",
        description="Slot B candidate: R1 + R2 + R3 + R4 + R5 + R6 (zero tomography)",
        subsets=("T8", "NF4", "TAIL4"),
        fix_tsa_echo=True,
        enable_plant_parity=True,
        enable_blind_fast_id=True,
        enable_edge_hygiene=True,
        enable_cold_start_late=True,
        enable_cool_sat17_flush=True,
    ),
    "W1b_R9_Combo_Full": Wave1bRungConfig(
        rung_id="W1b_R9_Combo_Full",
        description="Slot A candidate: R1 + R2 + R3 + R4 + R5 + R6 + R7 (with Bayes PM)",
        subsets=("T8", "NF4"),
        fix_tsa_echo=True,
        enable_plant_parity=True,
        enable_blind_fast_id=True,
        enable_edge_hygiene=True,
        enable_cold_start_late=True,
        enable_cool_sat17_flush=True,
        enable_causal_bayes_pm=True,
    ),
}

WAVE1B_RUNG_ORDER: tuple[str, ...] = tuple(WAVE1B_RUNGS.keys())


class ObserverV4Wave1b(CalibratedObserverV3):
    """Surgical Wave 1b observer overlay over `CalibratedObserverV3`.

    Preserves V3 exact behavior unless specific flags (`fix_tsa_echo`,
    `enable_blind_fast_id`, `enable_edge_hygiene`) are enabled.
    """

    def __init__(
        self,
        parser: Any,
        *,
        fix_tsa_echo: bool = False,
        enable_blind_fast_id: bool = False,
        enable_edge_hygiene: bool = False,
        **kwargs: Any,
    ) -> None:
        self.fix_tsa_echo = bool(fix_tsa_echo)
        self.enable_blind_fast_id = bool(enable_blind_fast_id)
        self.enable_edge_hygiene = bool(enable_edge_hygiene)
        super().__init__(parser, **kwargs)
        self._rec_prev1: np.ndarray = np.full(self.n_ahus, 0.70, dtype=np.float64)
        self._rec_prev2: np.ndarray = np.full(self.n_ahus, 0.70, dtype=np.float64)
        self._t_out_prev1: float = 290.0
        self._t_out_prev2: float = 290.0
        self._y_obs_cur: np.ndarray = np.full(self.n_zones, 294.0, dtype=np.float64)
        self.last_q_bal_w: np.ndarray = np.zeros(self.n_zones, dtype=np.float64)
        self.last_q_hvac_w: np.ndarray = np.zeros(self.n_zones, dtype=np.float64)
        self.last_ahu_on_prev2: np.ndarray = np.zeros(self.n_ahus, dtype=np.int32)
        self.last_t_ret_flow: np.ndarray = np.full(
            self.n_ahus, 294.0, dtype=np.float64
        )
        self.last_n_obs_int: int = 0

    def reset(self) -> None:
        """Reset observer state and Wave 1b diagnostic buffers."""
        super().reset()
        self._rec_prev1 = np.full(self.n_ahus, 0.70, dtype=np.float64)
        self._rec_prev2 = np.full(self.n_ahus, 0.70, dtype=np.float64)
        self._t_out_prev1 = 290.0
        self._t_out_prev2 = 290.0
        self._y_obs_cur = np.full(self.n_zones, 294.0, dtype=np.float64)
        self.last_q_bal_w = np.zeros(self.n_zones, dtype=np.float64)
        self.last_q_hvac_w = np.zeros(self.n_zones, dtype=np.float64)
        self.last_ahu_on_prev2 = np.zeros(self.n_ahus, dtype=np.int32)
        self.last_t_ret_flow = np.full(self.n_ahus, 294.0, dtype=np.float64)
        self.last_n_obs_int = 0

    def record_recirc_and_oat(self, rec_cmd: np.ndarray, t_out: float) -> None:
        """Store step `k` recirculation setpoint & ambient temperature."""
        self._rec_prev2 = self._rec_prev1.copy()
        self._rec_prev1 = np.clip(np.asarray(rec_cmd, dtype=np.float64), 0.0, 0.70)
        self._t_out_prev2 = float(self._t_out_prev1)
        self._t_out_prev1 = float(t_out)

    def _compute_flow_t_ret(
        self,
        t_zones: np.ndarray,
        damper: np.ndarray,
        q_max: np.ndarray,
        p_ahu: np.ndarray,
        ahu_on: np.ndarray,
    ) -> np.ndarray:
        """Compute exact PR #3 airflow-weighted return air temperature per AHU."""
        k_n = self.n_ahus
        if k_n == 0 or self.n_zones == 0:
            return np.full(k_n, 294.0, dtype=np.float64)
        p_eff = np.maximum(p_ahu, MIN_STATIC_PRESSURE_PA)
        q_z = (
            np.clip(damper, MIN_DAMPER, 1.0)
            * np.maximum(q_max, 1e-4)
            * np.sqrt(p_eff[self.z_ahu_idx] / DESIGN_STATIC_PRESSURE_PA)
        )
        q_z = np.where(ahu_on[self.z_ahu_idx] != 0, q_z, 0.0)
        num = np.bincount(self.z_ahu_idx, weights=q_z * t_zones, minlength=k_n)
        den = np.bincount(self.z_ahu_idx, weights=q_z, minlength=k_n)
        area_num = np.bincount(
            self.z_ahu_idx, weights=self.area_m2_prior * t_zones, minlength=k_n
        )
        area_den = np.bincount(
            self.z_ahu_idx, weights=self.area_m2_prior, minlength=k_n
        )
        t_area = area_num / np.maximum(area_den, 1e-6)
        return np.where(den > 1e-6, num / np.maximum(den, 1e-6), t_area)

    def _refresh_prev1_from_obs(self, s_obs: np.ndarray) -> None:
        """Refresh `prev1` telemetry while fixing `observer_v2.py:265` T_sa echo."""
        if not self.fix_tsa_echo:
            super()._refresh_prev1_from_obs(s_obs)
            return

        prev1 = self._prev1
        if prev1 is None:
            return
        t_sa_saved = prev1.t_sa.copy()
        super()._refresh_prev1_from_obs(s_obs)
        on_mask = prev1.ahu_on != 0
        if self._sat_obs.size > 0 and self.n_ahus > 0:
            sat_vals = (
                s_obs[self._sat_obs].astype(np.float64) * self._sat_std
                + self._sat_mean
            )
            m = on_mask[self._sat_pos] & (sat_vals >= 230.0) & (sat_vals <= 340.0)
            if np.any(m):
                t_ret_flow = self._compute_flow_t_ret(
                    self._y_obs_cur,
                    prev1.damper,
                    prev1.q_max,
                    prev1.p_ahu,
                    prev1.ahu_on,
                )
                self.last_t_ret_flow = t_ret_flow.copy()
                rec_eff = np.clip(self._rec_prev1, 0.0, 0.70)
                t_mix_true = (
                    rec_eff * t_ret_flow + (1.0 - rec_eff) * self._t_out_prev1
                )
                pos = self._sat_pos[m]
                # AirHandler has cooling coil only: T_sa_true = min(T_mix, SAT_sp).
                t_sa_phys = np.minimum(t_mix_true[pos], sat_vals[m])
                t_sa_phys = np.where(np.isfinite(t_sa_phys), t_sa_phys, t_sa_saved[pos])
                prev1.t_sa[pos] = t_sa_phys

    def _update_bayesian_occupancy(
        self, cont_hour: float, dow: int, cm_now: bool, num_occ: float
    ) -> tuple[float, bool, bool, bool, bool, float, float]:
        """Optional Day-0 `06:00` zero-occ calibration & true `N_max` holiday rate."""
        if not self.enable_edge_hygiene:
            res = super()._update_bayesian_occupancy(cont_hour, dow, cm_now, num_occ)
            z0 = self._occ_zero
            raw = float(num_occ) if math.isfinite(num_occ) else 0.0
            self.last_n_obs_int = int(round(max(0.0, raw - z0)))
            return res

        raw_occ = float(num_occ) if math.isfinite(num_occ) else 0.0
        ms = float(self.p.morning_start_hour)
        step_was_zero = self.step == 0
        res = super()._update_bayesian_occupancy(cont_hour, dow, cm_now, num_occ)
        if step_was_zero and cm_now and abs(cont_hour - ms) <= 0.12 and raw_occ <= 1e-3:
            # obs_0 at 06:00 reset queries [05:55, 06:00) == 0 identically in sbsim.
            self._occ_zero = raw_occ
            self._occ_zero_seen_unocc = True
        (
            p_holiday,
            is_holiday,
            is_holiday_full,
            all_departed,
            all_departed_full,
            num_occ_est,
            n_tot_est,
        ) = res
        z0 = self._occ_zero
        self.last_n_obs_int = int(round(max(0.0, raw_occ - z0)))

        # Replace V3's artificial min(8.0, ...) cap with observed headcount scale.
        if (
            cm_now
            and dow < 5
            and (not self._occ_seen_today)
            and self._occ_sensor_verified
            and self._empty_steps_since_arr_start > 0
        ):
            if self._workdays_seen >= 1 and self._max_occ_episode >= 8.0:
                eff_n = min(60.0, max(float(self.n_zones), 0.70 * self._max_occ_episode))
            else:
                eff_n = min(30.0, max(8.0, 0.80 * float(self.n_zones)))
            logit = math.log(0.042 / 0.958) - (
                float(self._empty_steps_since_arr_start) * eff_n * math.log(35.0 / 36.0)
            )
            p_holiday = 1.0 / (1.0 + math.exp(-float(np.clip(logit, -30.0, 30.0))))
            is_holiday = bool(p_holiday >= 0.90)
            is_holiday_full = bool(p_holiday >= 0.992)

        return (
            p_holiday,
            is_holiday,
            is_holiday_full,
            all_departed,
            all_departed_full,
            num_occ_est,
            n_tot_est,
        )

    def update(
        self,
        s_obs: np.ndarray,
        cont_hour: float,
        dow: int,
        cm_now: bool,
        num_occ: float,
    ) -> ObserverStateV3:
        """Assimilate observation with optional `R1` echo fix & `R3` fast blind ID."""
        y_obs, _ = self._read_zones_obs(s_obs)
        self._y_obs_cur = y_obs.copy()

        # Snapshot pre-update state for exact unadapted tomography heat-balance residual
        # and optional R3 fast blind identification.
        t_air_before = self.t_air_prev.copy()
        t_mass_before = self.t_mass_prev.copy()
        prev2_ref = self._prev2
        step_before = int(self.step)

        st = super().update(s_obs, cont_hour, dow, cm_now, num_occ)

        # Compute clean unadapted heat-balance residual q_bal_w (W) at step k.
        if step_before >= 2 and prev2_ref is not None and self.n_zones > 0:
            g_2, t_sa_2, q_rht_2, _ = compute_hvac_terms_vec(
                ahu_on=prev2_ref.ahu_on,
                t_sa_by_ahu=prev2_ref.t_sa,
                p_ahu=prev2_ref.p_ahu,
                hws_on=prev2_ref.hws_on,
                t_hw=prev2_ref.t_hw,
                dp_bar=prev2_ref.dp_bar,
                damper=prev2_ref.damper,
                reheat=prev2_ref.reheat,
                q_max=prev2_ref.q_max,
                ahu_max_flow=self.ahu_max_flow_est,
                z_ahu_idx=self.z_ahu_idx,
                n_ahus=self.n_ahus,
            )
            q_hvac_2 = g_2 * (t_sa_2 - y_obs) + q_rht_2
            self.last_q_hvac_w = q_hvac_2.copy()
            self.last_ahu_on_prev2 = prev2_ref.ahu_on.copy()
            self.last_q_bal_w = (
                self.alpha * (y_obs - t_air_before)
                + self.g_mass * (y_obs - t_mass_before)
                - q_hvac_2
                - self.ua_est * (self._t_out_prev2 - y_obs)
            )

            if self.enable_blind_fast_id:
                self._apply_blind_fast_id_step(
                    y_obs=y_obs,
                    t_air_before=t_air_before,
                    t_mass_before=t_mass_before,
                    g_2=g_2,
                    t_sa_2=t_sa_2,
                    q_rht_2=q_rht_2,
                    t_out=st.t_out,
                    cm_now=cm_now,
                    is_holiday=st.is_holiday,
                    st=st,
                )
        else:
            self.last_q_bal_w[:] = 0.0
            self.last_q_hvac_w[:] = 0.0
            self.last_ahu_on_prev2[:] = 0

        if self._prev1 is not None and self.n_ahus > 0:
            self.last_t_ret_flow = self._compute_flow_t_ret(
                st.t_air_now,
                self._prev1.damper,
                self._prev1.q_max,
                self._prev1.p_ahu,
                self._prev1.ahu_on,
            )
        return st

    def _apply_blind_fast_id_step(
        self,
        *,
        y_obs: np.ndarray,
        t_air_before: np.ndarray,
        t_mass_before: np.ndarray,
        g_2: np.ndarray,
        t_sa_2: np.ndarray,
        q_rht_2: np.ndarray,
        t_out: float,
        cm_now: bool,
        is_holiday: bool,
        st: ObserverStateV3,
    ) -> None:
        """Cleanly unlock `kappa` & wide unoccupied `UA` while preserving `q_load` balance."""
        # 1) Unlocked kappa adaptation (breaks 0.8 K deadzone & 0.35 floor on NoFP).
        #    Keep beta_fast=0.08 intact and re-center q_load whenever kappa shifts.
        t_free_prev = (
            self.alpha * t_air_before + self.g_mass * t_mass_before + self.q_load
        ) / np.maximum(self.alpha + self.g_mass, 1e-6)
        t_pred_cur = (
            self.alpha * t_air_before
            + self.g_mass * t_mass_before
            + g_2 * t_sa_2
            + q_rht_2
            + self.q_load
        ) / np.maximum(self.alpha + self.g_mass + g_2, 1e-6)
        err_cur = y_obs - t_pred_cur
        hvac_shift = t_pred_cur - t_free_prev

        if not self.p.floor_plan_matched:
            kap_lo, kap_hi = 0.20, 3.80
            kap_mask = (np.abs(hvac_shift) > 0.20) & (np.abs(err_cur) < 6.0)
            lr_k = 0.06
        else:
            # With floor_plan, only gently adapt on clear >0.35 K excitation for unseen materials.
            kap_lo, kap_hi = 0.45, 2.80
            kap_mask = (
                (np.abs(hvac_shift) > 0.35)
                & (np.abs(hvac_shift) <= 0.80)
                & (np.abs(err_cur) < 4.0)
            )
            lr_k = 0.025

        if np.any(kap_mask):
            old_alpha = self.alpha.copy()
            old_gm = self.g_mass.copy()
            rel = np.clip(-err_cur[kap_mask] / hvac_shift[kap_mask], -0.35, 0.35)
            self.kappa[kap_mask] = np.clip(
                self.kappa[kap_mask] * (1.0 + lr_k * rel), kap_lo, kap_hi
            )
            self.alpha = self.kappa * self.alpha0
            self.g_mass = self.kappa * self.g_mass0
            # Re-center q_load for exact continuity so 1-step nowcast never jumps!
            dq_recenter = (self.alpha - old_alpha) * (y_obs - t_air_before) + (
                self.g_mass - old_gm
            ) * (y_obs - t_mass_before)
            self.q_load = np.clip(self.q_load + dq_recenter, -30000.0, 30000.0)
            st.alpha = self.alpha.copy()
            st.g_mass = self.g_mass.copy()

        # 2) Wide unoccupied/holiday UA bounds (interior -> 0 W/K, curtain-wall -> 350+ W/K).
        if not cm_now or is_holiday:
            ua_hi_mult = 5.5 if not self.p.floor_plan_matched else 4.5
            ua_hi = ua_hi_mult * self.area_m2_prior * np.maximum(self.kappa, 0.5)
            dt_out = t_out - y_obs
            q_env_raw = (
                self.alpha * (y_obs - t_air_before)
                + self.g_mass * (y_obs - t_mass_before)
                - g_2 * (t_sa_2 - y_obs)
                - q_rht_2
            )
            ua_mask = (np.abs(dt_out) > 4.0) & (np.abs(y_obs - t_air_before) < 2.5)
            lr_ua = 0.03 if not self.p.floor_plan_matched else 0.015
            if np.any(ua_mask):
                safe_dt = np.where(ua_mask, dt_out, 1.0)
                ua_sample = np.clip(q_env_raw / safe_dt, 0.0, ua_hi)
                self.ua_est = np.where(
                    ua_mask,
                    (1.0 - lr_ua) * self.ua_est + lr_ua * ua_sample,
                    self.ua_est,
                )
                st.ua_est = self.ua_est.copy()

    def _rebuild_nowcast_after_fast_id(
        self, st: ObserverStateV3, y_obs: np.ndarray
    ) -> ObserverStateV3:
        """Re-project 1-step nowcast with freshly updated `(alpha, g_mass, ua)`."""
        if self._prev1 is None or self.n_zones == 0:
            return st
        g_1, t_sa_1, q_rht_1, _ = compute_hvac_terms_vec(
            ahu_on=self._prev1.ahu_on,
            t_sa_by_ahu=self._prev1.t_sa,
            p_ahu=self._prev1.p_ahu,
            hws_on=self._prev1.hws_on,
            t_hw=self._prev1.t_hw,
            dp_bar=self._prev1.dp_bar,
            damper=self._prev1.damper,
            reheat=self._prev1.reheat,
            q_max=self._prev1.q_max,
            ahu_max_flow=self.ahu_max_flow_est,
            z_ahu_idx=self.z_ahu_idx,
            n_ahus=self.n_ahus,
        )
        t_air_now = (
            self.alpha * y_obs
            + self.g_mass * self.t_mass_prev
            + g_1 * t_sa_1
            + q_rht_1
            + self.q_load
        ) / np.maximum(self.alpha + self.g_mass + g_1, 1e-6)
        t_mass_now = (
            (1.0 - self.beta_fast) * self.t_mass_prev + self.beta_fast * t_air_now
        )
        t_free_next = (
            self.alpha * t_air_now + self.g_mass * t_mass_now + self.q_load
        ) / np.maximum(self.alpha + self.g_mass, 1e-6)
        st.alpha = self.alpha.copy()
        st.g_mass = self.g_mass.copy()
        st.ua_est = self.ua_est.copy()
        st.beta_eff = float(self.beta_fast)
        st.t_air_now = t_air_now
        st.t_mass_now = t_mass_now
        st.t_free_next = t_free_next
        return st


class Stage4AWave1bPolicy(SwitchedMPCV7Policy):
    """Clean, strictly isolated Wave 1b policy built over frozen `SwitchedMPCV7Policy`."""

    def __init__(
        self,
        meta: dict[str, Any],
        spec: dict[str, Any],
        rung: Wave1bRungConfig,
        *,
        header_resistance: float = 0.0,
        trace: ClairvoyantTrace | None = None,
    ) -> None:
        v3_kw = dict(V3_ANCHOR_CONFIG["policy_kwargs"])
        if rung.enable_edge_hygiene:
            v3_kw["enable_l2_eod_coast"] = True
            v3_kw["enable_boiler_drain"] = True
            v3_kw["boiler_drain_hours"] = 2.0
        if rung.enable_cool_sat17_flush:
            v3_kw["margin_floor_cool_k"] = 0.06
        super().__init__(meta, spec, **v3_kw)

        self.rung = rung
        self.header_resistance = float(max(0.0, header_resistance))
        self.trace = trace

        # Swap in Wave 1b observer overlay without touching frozen V3 files.
        self.observer: ObserverV4Wave1b = ObserverV4Wave1b(
            self.p,
            fix_tsa_echo=rung.fix_tsa_echo,
            enable_blind_fast_id=rung.enable_blind_fast_id,
            enable_edge_hygiene=rung.enable_edge_hygiene,
            building_meta_data=meta,
            enable_explicit_load_decomp=self.enable_l1_obs_decomp,
            enable_safe_holiday_v3=self.enable_l5_safe_holiday,
            enable_qcm_ff=self.enable_l1_qcm_ff,
            qcm_ff_warm_gain=self.qcm_ff_warm_gain,
            qcm_ff_cold_gain=self.qcm_ff_cold_gain,
            l1_decomp_cold_safe=self.l1_decomp_cold_safe,
            need_graph_priors=False,
        )

        # Zone-index mapping from ClairvoyantTrace (only used for D2 oracle or
        # offline precision/recall telemetry in R7).
        self._trace_z_idx: np.ndarray | None = None
        if trace is not None and self.n_zones > 0:
            t_map = {zid: i for i, zid in enumerate(trace.zone_ids)}
            idx_list = [t_map.get(z.room_id, -1) for z in self.p.zones]
            if all(i >= 0 for i in idx_list):
                self._trace_z_idx = np.array(idx_list, dtype=np.int32)

        self.tomography: BayesOccupancyTomography | None = None
        if rung.enable_causal_bayes_pm and self.n_zones > 0:
            self.tomography = BayesOccupancyTomography(
                n_zones=self.n_zones,
                z_ahu_idx=self._z_ahu_idx,
                area_m2=self.observer.area_m2_prior,
            )

        self._step_idx: int = 0
        self._cur_dow: int = -1
        self._land_scale_k: np.ndarray = np.ones(self.n_ahus, dtype=np.float64)
        self._precond_steps_today_k: np.ndarray = np.zeros(
            self.n_ahus, dtype=np.int32
        )
        self._land_checked_today: bool = False
        self._rht_steps_today: int = 0
        self._cool_steps_today: int = 0
        self._prev_day_rht_steps: int = 1
        self._prev_day_cool_steps: int = 0
        self._zone_reg_weights: np.ndarray | None = None
        self.night_flush_steps: int = 0
        self.c_kink_clamped_steps: int = 0

    def reset(self) -> None:
        """Reset policy and overlay states."""
        super().reset()
        self._step_idx = 0
        self._cur_dow = -1
        self._land_scale_k = np.ones(self.n_ahus, dtype=np.float64)
        self._precond_steps_today_k = np.zeros(self.n_ahus, dtype=np.int32)
        self._land_checked_today = False
        self._rht_steps_today = 0
        self._cool_steps_today = 0
        self._prev_day_rht_steps = 1
        self._prev_day_cool_steps = 0
        self._zone_reg_weights = None
        self.night_flush_steps = 0
        self.c_kink_clamped_steps = 0
        if self.tomography is not None:
            self.tomography.reset()

    def _select_action_tail_feas(
        self,
        *,
        st: ObserverStateV3,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
        c_lo: float,
        t_out: float,
        ms: float,
        cont_hour: float,
        t_hw_max: float,
        dp_max: float,
    ) -> dict[str, np.ndarray]:
        """Diagnostic D1: zero-energy-weight, full-head, 24/7 comfort feasibility."""
        continuous = np.zeros(self.p.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.p.n_discrete, dtype=np.int32)
        zlo_t = zlo_c + 0.45
        zhi_t = np.maximum(zlo_t + 0.4, zhi_c - 0.15)
        t_hw_eff = t_hw_max if st.is_ashp else max(st.t_hw_obs, 312.0)
        self._zone_reg_weights = None
        (
            ahu_on_arr,
            sat_cmd_arr,
            p_cmd_arr,
            rec_cmd_arr,
            t_sa_est_arr,
            damper_all,
            reheat_all,
            _q_rht_all,
        ) = self._evaluate_all_ahus_v3(
            st=st,
            zlo=zlo_c,
            zhi=zhi_c,
            zlo_t=zlo_t,
            zhi_t=zhi_t,
            c_lo=c_lo,
            occ_w_now=1.0,
            occ_w_fut=0.0,
            end_taper=0.0,
            hours_left=99.0,
            ms=ms,
            cont_hour=cont_hour,
            hws_on=1,
            t_hw_eff=t_hw_eff,
            dp_bar=dp_max,
            lam_e=1e-12,
            lam_rht=1e-12,
            lam_e_rec=1e-12,
            lam_rht_rec=1e-12,
            is_active_occ=True,
            lambda_m=np.zeros(self.n_zones, dtype=np.float64),
        )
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
            d_norm = ((damper_all[self._act_dmp_pos] - dr.min_native) / d_span) * (
                dr.max_norm - dr.min_norm
            ) + dr.min_norm
            continuous[self._act_dmp_idx] = np.clip(
                d_norm, dr.min_norm, dr.max_norm
            ).astype(np.float32)
        if self._act_rht_idx.size > 0:
            rr = self.p.reheat_range
            r_span = max(rr.max_native - rr.min_native, 1e-9)
            r_norm = ((reheat_all[self._act_rht_pos] - rr.min_native) / r_span) * (
                rr.max_norm - rr.min_norm
            ) + rr.min_norm
            continuous[self._act_rht_idx] = np.clip(
                r_norm, rr.min_norm, rr.max_norm
            ).astype(np.float32)
        if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
            discrete[self.p.water_discrete_idx] = 1
        if self.p.water_temp_idx is not None:
            continuous[self.p.water_temp_idx] = np.float32(
                self.p.water_temp_range.to_normalized(t_hw_max)
            )
        if self.p.water_pressure_idx is not None:
            continuous[self.p.water_pressure_idx] = np.float32(
                self.p.water_dp_range.to_normalized(dp_max)
            )
        self.observer.record_recirc_and_oat(rec_cmd_arr, t_out)
        self.observer.record_action(
            ahu_on=ahu_on_arr,
            t_sa=t_sa_est_arr,
            p_ahu=p_cmd_arr,
            hws_on=1,
            t_hw=t_hw_max,
            dp_bar=dp_max,
            damper=damper_all,
            reheat=reheat_all,
            q_max=st.q_max,
        )
        return {"continuous_action": continuous, "discrete_action": discrete}

    def _build_tail_feas_action(
        self,
        st: ObserverStateV3,
        zlo_c: np.ndarray,
        cm_now: bool,
        t_hw_max: float,
        dp_max: float,
    ) -> dict[str, np.ndarray]:
        """Diagnostic D1: max-heat C_kink-optimal comfort feasibility action."""
        continuous = np.zeros(self.p.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.p.n_discrete, dtype=np.int32)
        k_n = self.n_ahus
        v_n = self.n_zones
        z_ahu = self._z_ahu_idx

        need_k = np.zeros(k_n, dtype=bool)
        for k in range(k_n):
            z_idx = self._ahu_zone_idx[k]
            if z_idx.size > 0:
                if cm_now or float(np.min(st.t_air_now[z_idx])) < float(
                    np.max(zlo_c[z_idx]) + 1.0
                ):
                    need_k[k] = True

        ahu_on_arr = np.where(need_k, 1, 0).astype(np.int32)
        t_ret_k = self.observer.last_t_ret_flow
        rec_arr = np.full(k_n, 0.70, dtype=np.float64)
        sat_arr = self._ahu_sat_maxs.copy()
        t_sa_k = np.minimum(rec_arr * t_ret_k + 0.30 * st.t_out, sat_arr)

        # Max water capacity at full head and actual tank/ASHP water temp.
        t_hw_eff = t_hw_max if st.is_ashp else max(st.t_hw_obs, 312.0)
        # Only open valves/dampers on zones actually needing heat so warm zones
        # never steal AHU flow cap (8.67 m^3/s) or dump cold OA!
        cold_need = st.t_air_now < (zlo_c + 0.20)
        reheat_all = np.where(cold_need, 1.0, 0.0)
        kv_sum = float(np.sum(VAV_REHEAT_KV_SI * reheat_all))
        hdr_fac = 1.0 / math.sqrt(1.0 + (kv_sum * kv_sum) * self.header_resistance)
        cw_max = (
            WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_max, 0.1)) * hdr_fac
        )

        # Compute C_kink-optimal airflow ONLY for cold zones; keep warm zones at min flow.
        t_sa_z = t_sa_k[z_ahu]
        g_peak_z = (
            cw_max
            * np.maximum(0.0, t_hw_eff - t_sa_z)
            / np.maximum(0.5, MAX_DISCHARGE_AIR_K - t_sa_z)
        )
        # Scale airflow smoothly with deficit so slightly cool zones don't saturate cap.
        def_z = np.maximum(0.0, zlo_c + 0.20 - st.t_air_now)
        q_need_z = (
            (st.alpha + st.g_mass)
            * def_z
            / np.maximum(1.0, AIR_RHO_CP * np.maximum(1.0, MAX_DISCHARGE_AIR_K - zlo_c))
        )
        q_opt_z = np.where(
            cold_need,
            np.minimum(st.q_max, np.minimum(0.98 * g_peak_z / AIR_RHO_CP, np.maximum(0.25, q_need_z))),
            MIN_DAMPER * st.q_max * math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA),
        )
        # Respect AHU flow cap so cold zones share cleanly without starving worst zone.
        p_req_z = DESIGN_STATIC_PRESSURE_PA * (
            (q_opt_z / np.maximum(st.q_max, 1e-4)) ** 2
        )
        p_cmd_arr = np.full(k_n, MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        np.maximum.at(p_cmd_arr, z_ahu, np.where(cold_need, p_req_z, MIN_STATIC_PRESSURE_PA))
        p_cmd_arr = np.clip(p_cmd_arr * 1.05, MIN_STATIC_PRESSURE_PA, self._ahu_p_maxs)
        p_cmd_arr = np.where(ahu_on_arr != 0, p_cmd_arr, 0.0)

        q_full_z = st.q_max * np.sqrt(
            np.maximum(p_cmd_arr[z_ahu], MIN_STATIC_PRESSURE_PA)
            / DESIGN_STATIC_PRESSURE_PA
        )
        damper_all = np.where(
            cold_need,
            np.clip(q_opt_z / np.maximum(q_full_z, 1e-6), MIN_DAMPER, 1.0),
            MIN_DAMPER,
        )
        damper_all = np.where(ahu_on_arr[z_ahu] != 0, damper_all, MIN_DAMPER)

        for k, ahu in enumerate(self.p.ahus):
            discrete[ahu.act_discrete_idx] = int(ahu_on_arr[k])
            continuous[ahu.act_temp_idx] = np.float32(
                ahu.sat_range.to_normalized(float(sat_arr[k]))
            )
            if ahu.act_pressure_idx is not None:
                continuous[ahu.act_pressure_idx] = np.float32(
                    ahu.pressure_range.to_normalized(float(p_cmd_arr[k]))
                )
            if ahu.act_recirc_idx is not None:
                continuous[ahu.act_recirc_idx] = np.float32(
                    ahu.recirc_range.to_normalized(float(rec_arr[k]))
                )
        if self._act_dmp_idx.size > 0:
            dr = self.p.damper_range
            d_span = max(dr.max_native - dr.min_native, 1e-9)
            d_norm = ((damper_all[self._act_dmp_pos] - dr.min_native) / d_span) * (
                dr.max_norm - dr.min_norm
            ) + dr.min_norm
            continuous[self._act_dmp_idx] = np.clip(
                d_norm, dr.min_norm, dr.max_norm
            ).astype(np.float32)
        if self._act_rht_idx.size > 0:
            rr = self.p.reheat_range
            r_span = max(rr.max_native - rr.min_native, 1e-9)
            r_norm = ((reheat_all[self._act_rht_pos] - rr.min_native) / r_span) * (
                rr.max_norm - rr.min_norm
            ) + rr.min_norm
            continuous[self._act_rht_idx] = np.clip(
                r_norm, rr.min_norm, rr.max_norm
            ).astype(np.float32)
        hws_on = 1 if int(np.sum(reheat_all > 0.5)) > 0 else 0
        if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
            discrete[self.p.water_discrete_idx] = hws_on
        if self.p.water_temp_idx is not None:
            continuous[self.p.water_temp_idx] = np.float32(
                self.p.water_temp_range.to_normalized(t_hw_max)
            )
        if self.p.water_pressure_idx is not None:
            continuous[self.p.water_pressure_idx] = np.float32(
                self.p.water_dp_range.to_normalized(dp_max)
            )
        self.observer.record_recirc_and_oat(rec_arr, st.t_out)
        self.observer.record_action(
            ahu_on=ahu_on_arr,
            t_sa=t_sa_k,
            p_ahu=p_cmd_arr,
            hws_on=hws_on,
            t_hw=t_hw_max,
            dp_bar=dp_max,
            damper=damper_all,
            reheat=reheat_all,
            q_max=st.q_max,
        )
        return {"continuous_action": continuous, "discrete_action": discrete}

    def _evaluate_all_ahus_v3(
        self,
        *,
        st: ObserverStateV3,
        zlo: np.ndarray,
        zhi: np.ndarray,
        zlo_t: np.ndarray,
        zhi_t: np.ndarray,
        c_lo: float,
        occ_w_now: float | np.ndarray,
        occ_w_fut: float,
        end_taper: float,
        hours_left: float,
        ms: float,
        cont_hour: float,
        hws_on: int,
        t_hw_eff: float,
        dp_bar: float,
        lam_e: float,
        lam_rht: float,
        lam_e_rec: float,
        lam_rht_rec: float,
        is_active_occ: bool,
        lambda_m: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Wave 1b vectorized `(C, K, V)` evaluator with flow-`T_ret` & 17-pt SAT."""
        use_flow_tret = self.rung.enable_plant_parity
        use_sat17 = self.rung.enable_cool_sat17_flush
        use_zone_w = self._zone_reg_weights is not None
        if not (use_flow_tret or use_sat17 or use_zone_w):
            return super()._evaluate_all_ahus_v3(
                st=st,
                zlo=zlo,
                zhi=zhi,
                zlo_t=zlo_t,
                zhi_t=zhi_t,
                c_lo=c_lo,
                occ_w_now=occ_w_now,
                occ_w_fut=occ_w_fut,
                end_taper=end_taper,
                hours_left=hours_left,
                ms=ms,
                cont_hour=cont_hour,
                hws_on=hws_on,
                t_hw_eff=t_hw_eff,
                dp_bar=dp_bar,
                lam_e=lam_e,
                lam_rht=lam_rht,
                lam_e_rec=lam_e_rec,
                lam_rht_rec=lam_rht_rec,
                is_active_occ=is_active_occ,
                lambda_m=lambda_m,
            )

        K = self.n_ahus
        V = self.n_zones
        z_zero = np.zeros(V, dtype=np.float64)
        z_min_d = np.full(V, MIN_DAMPER, dtype=np.float64)
        k_zero_i = np.zeros(K, dtype=np.int32)
        k_zero_f = np.zeros(K, dtype=np.float64)
        k_one_f = np.ones(K, dtype=np.float64)
        occ_w_k = np.broadcast_to(np.asarray(occ_w_now, dtype=np.float64), (K,))
        t_ret_init = (
            self.observer.last_t_ret_flow.copy()
            if (use_flow_tret and K > 0 and V > 0)
            else (
                self._ahu_area_mat @ st.t_air_now
                if (K > 0 and V > 0)
                else np.full(K, 294.0)
            )
        )
        if K == 0 or V == 0 or not np.any(occ_w_k > 0.0):
            return (
                k_zero_i,
                self._ahu_sat_mins.copy(),
                k_zero_f,
                k_one_f,
                t_ret_init,
                z_min_d,
                z_zero,
                z_zero,
            )

        tf = np.where(np.isfinite(st.t_free_next), st.t_free_next, st.t_air_now)
        c_err0 = np.maximum(0.0, tf - (zhi - 0.05))
        h_err0 = np.maximum(0.0, (zlo + 0.05) - tf)
        c_err_in = np.maximum(0.0, tf - zhi_t)
        h_err_in = np.maximum(0.0, zlo_t - tf)
        if not (
            np.any(c_err0 > 0.0)
            or np.any(h_err0 > 0.0)
            or np.any(c_err_in > 0.0)
            or np.any(h_err_in > 0.0)
        ):
            return (
                k_zero_i,
                self._ahu_sat_mins.copy(),
                k_zero_f,
                k_one_f,
                t_ret_init,
                z_min_d,
                z_zero,
                z_zero,
            )

        eff_c = np.zeros(K, dtype=np.float64)
        eff_h = np.zeros(K, dtype=np.float64)
        np.maximum.at(eff_c, self._z_ahu_idx, np.maximum(c_err0, c_err_in))
        np.maximum.at(eff_h, self._z_ahu_idx, np.maximum(h_err0, h_err_in))
        need_cool = (eff_c > 0.0) & (occ_w_k > 0.0)
        need_heat = (eff_h > 0.0) & (hws_on != 0) & (occ_w_k > 0.0)

        t_ret = t_ret_init
        t_out = float(st.t_out)
        sat_min = self._ahu_sat_mins
        sat_max = self._ahu_sat_maxs
        p_max = self._ahu_p_maxs
        z_ahu = self._z_ahu_idx
        dk_z = st.alpha + st.g_mass
        q_max_safe = np.maximum(st.q_max, 1e-4)

        if use_sat17:
            # 16 evenly spaced SAT levels from sat_min to 296.5 + exact P_AC=0 breakpoint.
            lin_fracs = np.linspace(0.0, 1.0, 16, dtype=np.float64)[:, None]
            top_sat = np.minimum(sat_max, 296.5)[None, :]
            sat_base = sat_min[None, :] + lin_fracs * np.maximum(
                0.0, top_sat - sat_min[None, :]
            )
            sat_econ = np.clip(
                np.full((1, K), t_out + 0.05, dtype=np.float64),
                sat_min[None, :],
                sat_max[None, :],
            )
            sat_levels = np.vstack([sat_base, sat_econ])
        else:
            sat_levels = np.vstack(
                [
                    sat_min,
                    np.full(K, 288.0, dtype=np.float64),
                    np.full(K, 291.0, dtype=np.float64),
                    np.full(K, 294.0, dtype=np.float64),
                    np.full(K, 296.5, dtype=np.float64),
                ]
            )
        sat_levels = np.minimum(
            sat_max[None, :], np.maximum(sat_min[None, :], sat_levels)
        )
        n_sat = int(sat_levels.shape[0])

        dt_out = t_ret - t_out
        if np.any(dt_out > 1e-3):
            econ_t = (
                sat_levels
                if self.enable_full_economizer
                else np.maximum(sat_levels, c_lo - 1.0)
            )
            econ_ok = (
                dt_out[None, :] > max(1e-3, MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA)
            ) & (t_ret[None, :] > econ_t)
            f_oa = np.minimum(
                1.0,
                np.maximum(
                    0.30, (t_ret[None, :] - econ_t) / np.maximum(dt_out[None, :], 1e-3)
                ),
            )
            rec_s_eff = np.minimum(
                np.where(econ_ok, np.minimum(1.0, np.maximum(0.0, 1.0 - f_oa)), 1.0),
                0.70,
            )
        else:
            rec_s_eff = np.full((n_sat, K), 0.70, dtype=np.float64)

        tsa_s_k = np.minimum(
            rec_s_eff * t_ret[None, :] + (1.0 - rec_s_eff) * t_out, sat_levels
        )
        tsa_s_v = tsa_s_k[:, z_ahu]
        coolable_s = (tf[None, :] > zhi_t[None, :]) & (tsa_s_v < (zhi_t[None, :] - 0.1))
        q_req_cs = np.where(
            coolable_s,
            dk_z[None, :]
            * np.maximum(0.0, tf[None, :] - zhi_t[None, :])
            / np.maximum(1.0, AIR_RHO_CP * np.maximum(0.5, zhi_t[None, :] - tsa_s_v)),
            0.0,
        )
        p_req_cs_v = DESIGN_STATIC_PRESSURE_PA * ((q_req_cs / q_max_safe[None, :]) ** 2)
        p_req_cool_s = np.full((n_sat, K), MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        for j in range(n_sat):
            np.maximum.at(p_req_cool_s[j], z_ahu, p_req_cs_v[j])
        p_req_cool_s = np.clip(
            p_req_cool_s * 1.04, MIN_STATIC_PRESSURE_PA, p_max[None, :]
        )

        t_dis_cap_z = np.minimum(
            MAX_DISCHARGE_AIR_K, np.maximum(zlo_t + 2.0, t_hw_eff - 2.0)
        )
        q_req_h_z = (
            dk_z
            * np.maximum(0.0, zlo_t - tf)
            / np.maximum(1.0, AIR_RHO_CP * np.maximum(1.0, t_dis_cap_z - zlo_t))
        )
        p_req_h_z = DESIGN_STATIC_PRESSURE_PA * ((q_req_h_z / q_max_safe) ** 2)
        p_req_heat_k = np.full(K, MIN_STATIC_PRESSURE_PA, dtype=np.float64)
        np.maximum.at(p_req_heat_k, z_ahu, p_req_h_z)
        p_req_heat_k = np.clip(p_req_heat_k * 1.04, MIN_STATIC_PRESSURE_PA, p_max)

        idx_cool_p200_end = 1 + n_sat
        idx_cool_preq_end = 1 + 2 * n_sat
        idx_cool_pmax = idx_cool_preq_end
        idx_heat_start = idx_cool_pmax + 1
        C = idx_heat_start + 4

        c_on = np.ones((C, K), dtype=np.int32)
        c_on[0, :] = 0
        c_sat = np.empty((C, K), dtype=np.float64)
        c_p = np.empty((C, K), dtype=np.float64)
        c_rec = np.empty((C, K), dtype=np.float64)

        c_sat[0] = sat_min
        c_p[0] = 0.0
        c_rec[0] = 1.0

        c_sat[1:idx_cool_p200_end] = sat_levels
        c_p[1:idx_cool_p200_end] = MIN_STATIC_PRESSURE_PA
        c_rec[1:idx_cool_p200_end] = np.where(rec_s_eff >= 0.70, 1.0, rec_s_eff)

        c_sat[idx_cool_p200_end:idx_cool_preq_end] = sat_levels
        c_p[idx_cool_p200_end:idx_cool_preq_end] = p_req_cool_s
        c_rec[idx_cool_p200_end:idx_cool_preq_end] = np.where(
            rec_s_eff >= 0.70, 1.0, rec_s_eff
        )

        c_sat[idx_cool_pmax] = sat_min
        c_p[idx_cool_pmax] = p_max
        c_rec[idx_cool_pmax] = np.where(rec_s_eff[0] >= 0.70, 1.0, rec_s_eff[0])

        c_sat[idx_heat_start:] = sat_max[None, :]
        c_p[idx_heat_start] = MIN_STATIC_PRESSURE_PA
        c_p[idx_heat_start + 1] = np.clip(
            0.5 * (MIN_STATIC_PRESSURE_PA + p_req_heat_k),
            MIN_STATIC_PRESSURE_PA,
            p_max,
        )
        c_p[idx_heat_start + 2] = p_req_heat_k
        c_p[idx_heat_start + 3] = p_max
        c_rec[idx_heat_start:] = 1.0

        c_rec_eff = np.minimum(c_rec, 0.70)
        c_tmix = c_rec_eff * t_ret[None, :] + (1.0 - c_rec_eff) * t_out
        c_tsa = np.where(c_on == 1, np.minimum(c_tmix, c_sat), t_out)

        zv_on = c_on[:, z_ahu]
        zv_tsa = c_tsa[:, z_ahu]
        zv_p_eff = np.maximum(c_p[:, z_ahu], MIN_STATIC_PRESSURE_PA)

        ak = st.alpha
        gm = st.g_mass
        dk = dk_z
        qm = st.q_max
        ua = st.ua_est
        beta = float(st.beta_eff)
        q_int_cur = st.q_int_est

        g_full = AIR_RHO_CP * qm[None, :] * np.sqrt(zv_p_eff / DESIGN_STATIC_PRESSURE_PA)
        g_min = MIN_DAMPER * g_full
        t_vent = (dk[None, :] * tf[None, :] + g_min * zv_tsa) / np.maximum(
            dk[None, :] + g_min, 1e-6
        )

        zhi_t0 = zhi_t[None, :]
        zlo_t0 = zlo_t[None, :]
        zhi_b = zhi[None, :]
        zlo_b = zlo[None, :]

        cool_m = (zv_on == 1) & (t_vent > zhi_t0) & (zv_tsa < zhi_t0 - 0.1)
        g_req_c = (
            dk[None, :]
            * np.maximum(0.0, tf[None, :] - zhi_t0)
            / np.maximum(0.5, zhi_t0 - zv_tsa)
        )
        d_cool = np.minimum(
            1.0, np.maximum(MIN_DAMPER, g_req_c / np.maximum(g_full, 1e-6))
        )

        heat_m = (
            (~cool_m)
            & (zv_on == 1)
            & (hws_on != 0)
            & (t_vent < zlo_t0)
            & (t_hw_eff > zv_tsa + 1.0)
        )
        cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.1))
        q_net_req = dk[None, :] * (zlo_t0 - tf[None, :])
        g_peak = (
            cw_max
            * np.maximum(0.0, t_hw_eff - zv_tsa)
            / np.maximum(0.5, MAX_DISCHARGE_AIR_K - zv_tsa)
        )
        denom_35 = MAX_DISCHARGE_AIR_K - zlo_t0
        g_req_35 = np.where(
            denom_35 > 0.5,
            np.maximum(g_min, q_net_req / np.maximum(denom_35, 0.5)),
            g_min,
        )
        g_heat = np.minimum(
            g_full, np.maximum(g_min, np.minimum(g_req_35, 0.98 * g_peak))
        )
        d_heat = np.minimum(
            1.0, np.maximum(MIN_DAMPER, g_heat / np.maximum(g_full, 1e-6))
        )
        q_rht_req = np.maximum(0.0, q_net_req + g_heat * (zlo_t0 - zv_tsa))
        r_heat = np.minimum(
            1.0,
            np.maximum(
                0.0,
                q_rht_req
                / np.maximum(cw_max * np.maximum(1.0, t_hw_eff - zv_tsa), 1e-6),
            ),
        )

        damper_0 = np.where(
            zv_on == 1,
            np.where(cool_m, d_cool, np.where(heat_m, d_heat, MIN_DAMPER)),
            MIN_DAMPER,
        )
        reheat_0 = np.where((zv_on == 1) & heat_m, r_heat, 0.0)

        zone_mask_T = self._ahu_zone_mask.T
        q_unrest = (
            damper_0 * qm[None, :] * np.sqrt(zv_p_eff / DESIGN_STATIC_PRESSURE_PA)
        )
        q_sum_ck = q_unrest @ zone_mask_T
        caps = np.maximum(st.ahu_max_flow, 1e-3)[None, :]
        flow_ratio_ck = np.minimum(1.0, caps / np.maximum(q_sum_ck, 1e-9))
        q_actual = np.where(zv_on == 1, q_unrest * flow_ratio_ck[:, z_ahu], 0.0)
        q_tot_ck = np.where(c_on == 1, np.minimum(caps, q_sum_ck), 0.0)
        g_air_0 = AIR_RHO_CP * q_actual

        # PR #3 exact candidate flow-weighted return air temperature + reheat parity!
        if use_flow_tret:
            q_t_ck = (q_actual * st.t_air_now[None, :]) @ zone_mask_T
            t_ret_ck = np.where(
                q_tot_ck > 1e-6, q_t_ck / np.maximum(q_tot_ck, 1e-6), t_ret[None, :]
            )
            c_tmix = c_rec_eff * t_ret_ck + (1.0 - c_rec_eff) * t_out
            c_tsa = np.where(c_on == 1, np.minimum(c_tmix, c_sat), t_out)
            zv_tsa = c_tsa[:, z_ahu]
            # Re-solve exact reheat valve for updated flow-weighted zv_tsa!
            q_rht_req_2 = np.maximum(0.0, q_net_req + g_air_0 * (zlo_t0 - zv_tsa))
            reheat_0 = np.where(
                (zv_on == 1) & heat_m,
                np.minimum(
                    1.0,
                    q_rht_req_2
                    / np.maximum(cw_max * np.maximum(1.0, t_hw_eff - zv_tsa), 1e-6),
                ),
                0.0,
            )

        if hws_on != 0 and dp_bar > 0.0:
            gap_0 = np.maximum(0.0, t_hw_eff - zv_tsa)
            hr_0 = np.maximum(0.0, MAX_DISCHARGE_AIR_K - zv_tsa)
            cw_0 = (
                WATER_RHO_CP
                * VAV_REHEAT_KV_SI
                * math.sqrt(max(dp_bar, 0.0))
                * reheat_0
            )
            eff_0 = np.where(
                (zv_on == 1) & (gap_0 > 1e-6) & (hr_0 > 0.0),
                np.minimum(
                    1.0,
                    np.minimum(
                        cw_0 / np.maximum(g_air_0, 1e-6), hr_0 / np.maximum(gap_0, 1e-6)
                    ),
                ),
                0.0,
            )
            q_rht_0 = eff_0 * g_air_0 * gap_0
            p_pump_ck = np.where(
                c_on == 1,
                ((cw_0 @ zone_mask_T) / WATER_RHO_CP) * (dp_bar * 1.0e5) / 0.98,
                0.0,
            )
        else:
            q_rht_0 = np.zeros_like(g_air_0)
            p_pump_ck = np.zeros((C, K), dtype=np.float64)

        ta = (dk[None, :] * tf[None, :] + g_air_0 * zv_tsa + q_rht_0) / np.maximum(
            dk[None, :] + g_air_0, 1e-6
        )
        tm = (1.0 - beta) * st.t_mass_now[None, :] + beta * ta

        p_fan_ck = np.where(
            c_on == 1, q_tot_ck * (1.0 + (1.0 - c_rec_eff)) * c_p / 0.9, 0.0
        )
        p_ac_ck = np.where(
            c_on == 1,
            q_tot_ck * AIR_RHO_CP * np.maximum(0.0, c_tmix - c_tsa) / 3.5,
            0.0,
        )
        q_rht_ck = q_rht_0 @ zone_mask_T

        max_oob_k = np.zeros(K, dtype=np.float64)
        np.maximum.at(
            max_oob_k,
            z_ahu,
            np.maximum(np.maximum(0.0, zlo - tf), np.maximum(0.0, tf - zhi)),
        )
        in_recovery_k = (not is_active_occ) | (max_oob_k >= 0.60)
        lam_e_k = np.where(in_recovery_k, lam_e_rec, lam_e)[None, :]
        lam_rht_k = np.where(in_recovery_k, lam_rht_rec, lam_rht)[None, :]

        dev_0 = np.maximum(0.0, np.maximum(zlo_b - ta, ta - zhi_b))
        if use_zone_w and self._zone_reg_weights is not None:
            zw = self._zone_reg_weights[None, :]
            reg_ck = (self._regret_vec(dev_0) * zw) @ zone_mask_T
            reg_scale_now_k = (0.6 * occ_w_k)[None, :]
        else:
            reg_ck = self._regret_vec(dev_0) @ zone_mask_T
            reg_scale_now_k = (0.6 * occ_w_k / V)[None, :]

        total_loss_ck = (
            reg_scale_now_k * reg_ck
            + lam_e_k * (p_fan_ck + p_ac_ck + p_pump_ck)
            + lam_rht_k * q_rht_ck
        )

        invalid = np.zeros((C, K), dtype=bool)
        invalid[1:idx_heat_start, ~need_cool] = True
        invalid[idx_heat_start:, ~need_heat] = True

        if self.enable_admm_mpc and occ_w_fut > 0.0:
            if not (self.enable_l2_eod_coast and hours_left <= 0.50):
                term_m = (
                    lambda_m[None, :] * (tm - st.t_mass_now[None, :])
                ) @ zone_mask_T
                total_loss_ck += term_m

        total_loss_ck = np.where(invalid, 1e30, total_loss_ck)
        total_loss_ck[0, :] -= 1e-8
        best_c = np.argmin(total_loss_ck, axis=0)
        k_arange = np.arange(K, dtype=np.intp)

        # Clean L2 EoD Coast-Down (last 25 min).
        if (
            self.enable_l2_eod_coast
            and is_active_occ
            and 0.0 < hours_left <= 0.42
            and np.any(best_c != 0)
        ):
            n_left = max(1, min(5, int(round(hours_left * 12.0))))
            if n_left > 1:
                best_zv = best_c[z_ahu]
                v_ar = np.arange(V, dtype=np.intp)
                ta_p = np.stack([ta[0], ta[best_zv, v_ar]], axis=0)
                tm_p = np.stack([tm[0], tm[best_zv, v_ar]], axis=0)
                inv_dp = 1.0 / np.maximum(dk + ua, 1e-6)
                reg_pair = np.zeros((2, K), dtype=np.float64)
                max_oob_off = np.zeros(K, dtype=np.float64)
                use_g = bool(st.use_graph_multistep)
                for _h in range(1, n_left):
                    grad_w = (
                        ((ta_p @ st.w_wall_norm.T) - ta_p) * st.g_wall_eff[None, :]
                        if use_g
                        else 0.0
                    )
                    ta_p = (
                        ak[None, :] * ta_p
                        + gm[None, :] * tm_p
                        + (ua * t_out + q_int_cur)[None, :]
                        + grad_w
                    ) * inv_dp[None, :]
                    tm_p = (1.0 - beta) * tm_p + beta * ta_p
                    dev_p = np.maximum(
                        0.0, np.maximum(zlo_b - ta_p, ta_p - zhi_b)
                    )
                    reg_pair += (0.6 / V) * (self._regret_vec(dev_p) @ zone_mask_T)
                    np.maximum.at(max_oob_off, z_ahu, dev_p[0])
                off_better = (
                    (best_c != 0)
                    & (max_oob_off <= 0.80)
                    & (
                        (total_loss_ck[0] + reg_pair[0])
                        < (total_loss_ck[best_c, k_arange] + reg_pair[1])
                    )
                )
                best_c = np.where(off_better, 0, best_c)

        win_zv = best_c[z_ahu]
        v_arange = np.arange(V, dtype=np.intp)
        return (
            c_on[best_c, k_arange],
            c_sat[best_c, k_arange],
            c_p[best_c, k_arange],
            c_rec[best_c, k_arange],
            c_tsa[best_c, k_arange],
            damper_0[win_zv, v_arange],
            reheat_0[win_zv, v_arange],
            q_rht_0[win_zv, v_arange],
        )

    def select_action(self, s_obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute clean Wave 1b action for current step."""
        s_obs = self.p.sanitize_obs(s_obs)
        cont_hour, dow, cm_now, _cm_soon, raw_num_occ = self.p.decode_time(s_obs)
        st = self.observer.update(s_obs, cont_hour, dow, cm_now, raw_num_occ)
        assert isinstance(st, ObserverStateV3)

        step_idx = self._step_idx
        self._step_idx += 1

        c_lo, c_hi = self.p.comfort_temp_window
        e_lo, e_hi = self.p.eco_temp_window
        _ = e_lo
        zlo_c, zhi_c = self._read_zone_bands(s_obs, c_lo, c_hi)

        t_out = float(st.t_out)
        ms = float(self.p.morning_start_hour)
        es = float(self.p.evening_start_hour)
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))
        t_hw_min = float(self.p.water_temp_range.min_native)
        t_hw_max = float(self.p.water_temp_range.max_native)
        dp_min = float(self.p.water_dp_range.min_native)
        dp_max = float(self.p.water_dp_range.max_native)

        # Daily rollover for landing feedback and night-flush counters.
        if dow != self._cur_dow:
            if self._cur_dow >= 0:
                self._prev_day_rht_steps = int(self._rht_steps_today)
                self._prev_day_cool_steps = int(self._cool_steps_today)
            self._cur_dow = dow
            self._rht_steps_today = 0
            self._cool_steps_today = 0
            self._precond_steps_today_k[:] = 0
            self._land_checked_today = False

        # Diagnostic D1: TAIL4 true comfort-feasibility oracle (zero energy cost,
        # full boiler T_hw_max + dp_max, C_kink-optimal MPC heating 24/7).
        if self.rung.enable_tail_feas_oracle:
            return self._select_action_tail_feas(
                st=st,
                zlo_c=zlo_c,
                zhi_c=zhi_c,
                c_lo=c_lo,
                t_out=t_out,
                ms=ms,
                cont_hour=cont_hour,
                t_hw_max=t_hw_max,
                dp_max=dp_max,
            )

        # Standard V3 holiday/occupancy regime classification.
        if self.enable_l5_safe_holiday:
            if dow != self._l5_dow:
                self._l5_dow = dow
                self._l5_cold_day = False
            if t_out < self.l5_cold_latch_k:
                self._l5_cold_day = True
            cold = self._l5_cold_day
            s1 = st.stage1_holiday and (not cold)
            s2 = st.is_holiday_full and ((not cold) or self.l5_cold_stage2_only)
            full_shutoff = cm_now and (
                st.all_departed_full
                or (s2 and (not cold) and t_out >= self.l5_polar_standby_k)
            )
            warm_standby = (
                cm_now
                and (not full_shutoff)
                and (s1 or s2 or st.all_departed)
            )
            active_occupied = cm_now and (not full_shutoff) and (not warm_standby)
        else:
            full_shutoff = False
            warm_standby = cm_now and (st.is_holiday or st.all_departed)
            active_occupied = cm_now and (not warm_standby)

        # R4 Edge Hygiene: exact 18:55 zero-comfort hard shutoff.
        if (
            self.rung.enable_edge_hygiene
            and cm_now
            and (es - cont_hour) <= STEP_HOURS + 1e-4
        ):
            active_occupied = False
            warm_standby = False
            full_shutoff = True

        # R5 Morning Landing Feedback: inspect 06:00 landing error once per workday.
        if (
            self.rung.enable_cold_start_late
            and active_occupied
            and (not self._land_checked_today)
            and abs(cont_hour - ms) <= 0.12
            and self.n_ahus > 0
        ):
            self._land_checked_today = True
            for k in range(self.n_ahus):
                z_idx = self._ahu_zone_idx[k]
                if z_idx.size == 0 or self._precond_steps_today_k[k] < 6:
                    continue
                def_06 = float(
                    np.max(np.maximum(0.0, zlo_c[z_idx] - st.t_air_now[z_idx]))
                )
                surplus_06 = float(np.min(st.t_air_now[z_idx] - zlo_c[z_idx]))
                if def_06 > 0.10:
                    self._land_scale_k[k] = min(1.25, self._land_scale_k[k] + 0.12)
                elif surplus_06 > 0.12 and self._precond_steps_today_k[k] >= 16:
                    self._land_scale_k[k] = max(0.65, self._land_scale_k[k] - 0.04)

        if active_occupied:
            self._unocc_off_hours = 0.0
        else:
            self._unocc_off_hours = min(120.0, self._unocc_off_hours + STEP_HOURS)

        fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt = (
            self._compute_cold_guard_and_wakeup(
                st=st,
                cm_now=cm_now,
                cont_hour=cont_hour,
                dow=dow,
                zlo_c=zlo_c,
                zhi_c=zhi_c,
            )
        )

        # R5 Deep-Cold Excess-Buffer Start-Late (heating only, preserves V3 convex ramp).
        if self.rung.enable_cold_start_late and (not cm_now) and self.n_ahus > 0:
            t_req_mod = t_req_k.copy()
            for k in range(self.n_ahus):
                z_idx = self._ahu_zone_idx[k]
                if z_idx.size == 0:
                    continue
                max_cd_k = float(
                    np.max(np.maximum(0.0, zlo_c[z_idx] - st.t_air_now[z_idx]))
                )
                if max_cd_k > 0.25 and t_out < c_lo - 4.0 and t_req_k[k] > 1.15:
                    t_trim = 1.15 + 0.45 * (float(t_req_k[k]) - 1.15)
                    t_scaled = float(
                        np.clip(t_trim * self._land_scale_k[k], 0.90, float(t_req_k[k]))
                    )
                    # Monotone Arctic safety floor: never wait past 82% of peak warm rate.
                    min_t_k = float(np.min(st.t_air_now[z_idx]))
                    t_floor_h = max(0.0, (c_lo - min_t_k) / 4.2)
                    t_req_mod[k] = max(t_scaled, min(float(t_req_k[k]), t_floor_h))
            t_req_k = t_req_mod
            if t_precharge_h > 0.01:
                max_req = float(np.max(t_req_k))
                t_precharge_h = min(t_precharge_h, max_req + 0.35)

        is_precond_k = (not cm_now) & (t_req_k > 0.01) & (h_to <= t_req_k)
        if np.any(is_precond_k):
            self._precond_steps_today_k += is_precond_k.astype(np.int32)

        if self.enable_l5_safe_holiday:
            freeze_guard_k = (
                ((not cm_now) | full_shutoff | warm_standby)
                & (~is_precond_k)
                & fg_active_k
            )
        else:
            freeze_guard_k = (not cm_now) & (~is_precond_k) & fg_active_k

        # R6 Cooling-only pre-dawn P_AC=0 free night-flush.
        night_flush_k = np.zeros(self.n_ahus, dtype=bool)
        if (
            self.rung.enable_cool_sat17_flush
            and (not cm_now)
            and (0.0 < h_to <= 3.5)
            and (self._prev_day_rht_steps == 0)
            and (self._prev_day_cool_steps >= 12)
            and self.n_ahus > 0
        ):
            t_ret_k = self.observer.last_t_ret_flow
            for k in range(self.n_ahus):
                z_idx = self._ahu_zone_idx[k]
                if z_idx.size == 0 or is_precond_k[k] or freeze_guard_k[k]:
                    continue
                if (
                    (t_out <= float(t_ret_k[k]) - 3.5)
                    and (float(np.min(st.t_air_now[z_idx])) >= c_lo + 1.0)
                    and (float(np.max(st.t_air_now[z_idx])) >= c_hi - 2.0)
                ):
                    night_flush_k[k] = True

        any_unocc_active = bool(
            np.any(is_precond_k | freeze_guard_k | night_flush_k)
        )

        upcoming_precharge = (
            (not cm_now) and (t_precharge_h > 0.01) and (h_to <= t_precharge_h)
        )
        if self.rung.enable_edge_hygiene:
            idle_t_hw = float(
                np.clip(
                    t_pre_tgt if upcoming_precharge else t_hw_min,
                    t_hw_min,
                    t_hw_max,
                )
            )
        else:
            idle_t_hw = float(
                np.clip(
                    t_pre_tgt
                    if upcoming_precharge
                    else (310.0 if self.enable_kkt_hws else t_hw_min),
                    t_hw_min,
                    t_hw_max,
                )
            )

        continuous = np.zeros(self.p.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.p.n_discrete, dtype=np.int32)

        # Always tick tomography so morning/off-hours buffers stay in exact sync.
        lam_e_raw, lam_g_raw = exact_combined_marginal_weights(
            cont_hour, dow, self.n_ahus, is_holiday=st.is_holiday
        )
        cop_now = (
            float(np.clip(3.2 + 0.05 * ((t_out - 273.15) - 7.0), 1.0, 5.0))
            if st.is_ashp
            else 1.0
        )
        lam_fuel_raw = (lam_e_raw / cop_now) if st.is_ashp else lam_g_raw
        g_min_200 = (
            MIN_DAMPER
            * AIR_RHO_CP
            * st.q_max
            * math.sqrt(MIN_STATIC_PRESSURE_PA / DESIGN_STATIC_PRESSURE_PA)
        )

        diag_occ_step: np.ndarray | None = None
        if (
            self.trace is not None
            and self._trace_z_idx is not None
            and step_idx < self.trace.occ_zones_step.shape[0]
        ):
            diag_occ_step = self.trace.occ_zones_step[step_idx, self._trace_z_idx]

        tom_released = np.zeros(self.n_zones, dtype=bool)
        tom_pad_k = np.zeros(self.n_zones, dtype=np.float64)
        tom_e_occ = np.ones(self.n_zones, dtype=np.float64)
        if self.tomography is not None:
            tom_released, tom_pad_k, tom_e_occ = self.tomography.update_and_gate(
                cont_hour=cont_hour,
                dow=dow,
                cm_now=cm_now,
                active_occupied=active_occupied,
                n_obs_int=self.observer.last_n_obs_int,
                q_bal_w=self.observer.last_q_bal_w,
                q_hvac_w=self.observer.last_q_hvac_w,
                ahu_on_prev2=self.observer.last_ahu_on_prev2,
                g_min_w_per_k=g_min_200,
                ua_est_w_per_k=st.ua_est,
                lam_fuel_per_w=lam_fuel_raw,
                diag_true_occ_step=diag_occ_step,
            )

        if not active_occupied and not warm_standby and not any_unocc_active:
            ahu_on_arr = np.zeros(self.n_ahus, dtype=np.int32)
            t_sa_est_arr = np.full(self.n_ahus, t_out, dtype=np.float64)
            p_cmd_arr = np.zeros(self.n_ahus, dtype=np.float64)
            rec_cmd_arr = np.ones(self.n_ahus, dtype=np.float64)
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
            self.observer.record_recirc_and_oat(rec_cmd_arr, t_out)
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
            return {"continuous_action": continuous, "discrete_action": discrete}

        # Pure P_AC=0 pre-dawn night-flush shortcut if ONLY night-flush is active.
        if (
            not active_occupied
            and not warm_standby
            and np.any(night_flush_k)
            and (not np.any(is_precond_k | freeze_guard_k))
        ):
            ahu_on_arr = night_flush_k.astype(np.int32)
            sat_cmd_arr = np.clip(
                np.full(self.n_ahus, t_out + 0.10, dtype=np.float64),
                self._ahu_sat_mins,
                self._ahu_sat_maxs,
            )
            p_cmd_arr = np.where(night_flush_k, MIN_STATIC_PRESSURE_PA, 0.0)
            rec_cmd_arr = np.where(night_flush_k, 0.0, 1.0)
            t_sa_est_arr = np.full(self.n_ahus, t_out, dtype=np.float64)
            z_nf = night_flush_k[self._z_ahu_idx]
            damper_all = np.where(
                z_nf & (st.t_air_now > c_lo + 1.2), 1.0, MIN_DAMPER
            )
            reheat_all = np.zeros(self.n_zones, dtype=np.float64)
            self.night_flush_steps += 1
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
                d_norm = ((damper_all[self._act_dmp_pos] - dr.min_native) / d_span) * (
                    dr.max_norm - dr.min_norm
                ) + dr.min_norm
                continuous[self._act_dmp_idx] = np.clip(
                    d_norm, dr.min_norm, dr.max_norm
                ).astype(np.float32)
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
            self.observer.record_recirc_and_oat(rec_cmd_arr, t_out)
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
            return {"continuous_action": continuous, "discrete_action": discrete}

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

        self._zone_reg_weights = None
        end_taper = 0.0
        hours_left = max(0.0, es - cont_hour) if active_occupied else 99.0
        if active_occupied:
            occ_w_now: float | np.ndarray = np.ones(self.n_ahus, dtype=np.float64)
            occ_w_fut = 1.0 if hours_left >= 2.0 * STEP_HOURS else 0.0
            end_taper = float(np.clip((hours_left - 0.5) / 1.5, 0.0, 1.0))
            zlo_now = zlo_c.copy()
            zhi_now = zhi_c.copy()

            # D2 Lag-honest PM oracle (`occ_zones_step`, `>= 13:00`).
            if (
                self.rung.enable_omni_pm_lagged
                and cont_hour >= 13.0
                and diag_occ_step is not None
            ):
                empty_m = diag_occ_step <= 0.0
                if np.any(empty_m):
                    zlo_now = np.where(empty_m, zlo_c - 2.0, zlo_now)
                    zhi_now = np.where(empty_m, zhi_c + 2.0, zhi_now)
                    margin_v = np.where(empty_m, 0.0, margin_v)
                    n_tot_o = float(np.sum(diag_occ_step))
                    if n_tot_o > 0.0:
                        self._zone_reg_weights = diag_occ_step / n_tot_o
                    else:
                        self._zone_reg_weights = np.zeros(
                            self.n_zones, dtype=np.float64
                        )
                    for k in range(self.n_ahus):
                        z_idx = self._ahu_zone_idx[k]
                        if (
                            z_idx.size > 0
                            and bool(np.all(empty_m[z_idx]))
                            and float(np.min(st.t_air_now[z_idx])) >= c_lo - 1.8
                            and float(np.max(st.t_air_now[z_idx])) <= c_hi + 1.8
                        ):
                            occ_w_now[k] = 0.0
            # R7 Causal Bayes PM tomography (`P(n_z=0) >= 0.997` + `N_t` break-even).
            elif self.rung.enable_causal_bayes_pm and np.any(tom_released):
                zlo_now = np.where(tom_released, zlo_c - tom_pad_k, zlo_now)
                zhi_now = np.where(tom_released, zhi_c + tom_pad_k, zhi_now)
                margin_v = np.where(tom_released, 0.0, margin_v)
                rem_w = np.where(tom_released, 0.0, np.maximum(tom_e_occ, 0.05))
                s_rem = float(np.sum(rem_w))
                if s_rem > 1e-6:
                    self._zone_reg_weights = rem_w / s_rem
                for k in range(self.n_ahus):
                    z_idx = self._ahu_zone_idx[k]
                    if (
                        z_idx.size > 0
                        and bool(np.all(tom_released[z_idx]))
                        and float(np.min(st.t_air_now[z_idx])) >= c_lo - 1.6
                        and float(np.max(st.t_air_now[z_idx])) <= c_hi + 1.6
                    ):
                        occ_w_now[k] = 0.0
        elif warm_standby:
            sb_pad = 1.8 if self.enable_l5_safe_holiday else 2.0
            occ_w_now = 0.25 if self.enable_l5_safe_holiday else 0.30
            occ_w_fut = 0.0
            zlo_now = np.full(self.n_zones, c_lo - sb_pad, dtype=np.float64)
            zhi_now = np.full(self.n_zones, c_hi + sb_pad, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)
        else:
            occ_w_fut = 0.0
            K = self.n_ahus
            occ_w_k = np.zeros(K, dtype=np.float64)
            zlo_now = np.full(self.n_zones, 200.0, dtype=np.float64)
            zhi_now = np.full(self.n_zones, 350.0, dtype=np.float64)
            margin_v = np.zeros(self.n_zones, dtype=np.float64)

            lock_h = self.precond_arrival_lock_h
            if self.cold_lock_t_out_k > 0.0 and t_out < self.cold_lock_t_out_k:
                lock_h = max(lock_h, 0.25)
            h_to_eff = max(0.0, h_to - lock_h)
            span_k = np.maximum(t_req_k - lock_h, 0.10)
            ramp_lin_k = 1.0 - np.clip(h_to_eff / span_k, 0.0, 1.0)

            for k in range(K):
                z_idx = self._ahu_zone_idx[k]
                if z_idx.size == 0:
                    continue
                if is_precond_k[k]:
                    cap_lim = float(np.clip((float(t_req_k[k]) - 2.0) / 3.0, 0.0, 1.0))
                    exp_k = (
                        self.precond_convex_exp * (1.0 - cap_lim) + 1.15 * cap_lim
                    )
                    slack_k = (
                        self.precond_init_slack * (1.0 - cap_lim) + 0.55 * cap_lim
                    )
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
            occ_w_now = occ_w_k

        if self.enable_admm_mpc and active_occupied and self.n_zones > 0:
            if (
                self._last_admm_step < 0
                or (st.step - self._last_admm_step) >= self.admm_refresh_steps
            ):
                shift_0, lam_m = self._solve_12block_admm(
                    st=st,
                    cont_hour=cont_hour,
                    dow=dow,
                    zlo_c=zlo_c,
                    zhi_c=zhi_c,
                )
                self._last_admm_step = st.step
                self._last_admm_shift = shift_0
                self._last_admm_lambda_m = lam_m
            admm_shift = self._last_admm_shift.copy()
            lambda_m = self._last_admm_lambda_m.copy()
        else:
            admm_shift = np.zeros(self.n_zones, dtype=np.float64)
            lambda_m = np.zeros(self.n_zones, dtype=np.float64)

        # R6: Kill mechanical TOU pre-cooling when P_AC > 0 (T_out >= T_ret).
        if self.rung.enable_cool_sat17_flush and active_occupied:
            t_ret_mean = float(np.mean(self.observer.last_t_ret_flow))
            if t_out >= t_ret_mean - 0.5:
                admm_shift = np.maximum(0.0, admm_shift)
                lambda_m = np.maximum(0.0, lambda_m)

        margin_hi = margin_v
        if active_occupied and self.margin_floor_cool_k >= 0.0 and self.n_zones > 0:
            if self.enable_adaptive_margin:
                base_hi = np.clip(
                    self.k_sigma_margin * st.sigma_innov,
                    self.margin_floor_cool_k,
                    0.22,
                )
            else:
                base_hi = np.full(
                    self.n_zones, self.margin_floor_cool_k, dtype=np.float64
                )
            margin_hi = base_hi * taper_occ
            if self.rung.enable_causal_bayes_pm and np.any(tom_released):
                margin_hi = np.where(tom_released, 0.0, margin_hi)
            if (
                self.rung.enable_omni_pm_lagged
                and cont_hour >= 13.0
                and diag_occ_step is not None
            ):
                margin_hi = np.where(diag_occ_step <= 0.0, 0.0, margin_hi)

        zlo_t = np.minimum(zhi_now - 0.4, zlo_now + margin_v)
        zhi_t = np.maximum(zlo_t + 0.4, zhi_now - margin_hi)
        if (
            active_occupied
            and self.enable_admm_mpc
            and not (self.enable_l2_eod_coast and hours_left <= 0.75)
        ):
            zhi_t = np.maximum(
                zlo_t + 0.35, zhi_t + np.minimum(0.0, 0.35 * admm_shift)
            )

        if self.enable_l2_eod_coast and active_occupied and hours_left <= 0.75:
            w_ramp = float(np.clip((0.75 - hours_left) / 0.75, 0.0, 1.0))
            eff_e_scale = self.elec_weight_scale + w_ramp * max(
                0.0, 1.00 - self.elec_weight_scale
            )
            eff_g_scale = self.gas_weight_scale + w_ramp * max(
                0.0, 1.00 - self.gas_weight_scale
            )
        elif self.eod_exact_weights and active_occupied and cont_hour >= es - 0.40:
            eod_alpha = float(np.clip((cont_hour - (es - 0.40)) / 0.40, 0.0, 1.0))
            eff_e_scale = self.elec_weight_scale + eod_alpha * max(
                0.0, 0.96 - self.elec_weight_scale
            )
            eff_g_scale = self.gas_weight_scale + eod_alpha * max(
                0.0, 0.96 - self.gas_weight_scale
            )
        else:
            eff_e_scale = self.elec_weight_scale
            eff_g_scale = self.gas_weight_scale

        lam_e = eff_e_scale * lam_e_raw
        lam_g = eff_g_scale * lam_g_raw
        lam_e_rec = min(eff_e_scale, self.recovery_weight_scale) * lam_e_raw
        lam_g_rec = min(eff_g_scale, self.recovery_weight_scale) * lam_g_raw
        if st.is_ashp:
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

        active_rht = (ahu_on_arr[self._z_ahu_idx] != 0) & (reheat_all > 1e-4)
        if np.any(active_rht):
            hws_on = 1
            self._rht_steps_today += 1
            if self.enable_kkt_hws:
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

                if self.enable_boiler_drain and (not st.is_ashp):
                    max_h_def = (
                        float(np.max(np.maximum(0.0, zlo_now - st.t_air_now)))
                        if self.n_zones > 0
                        else 0.0
                    )
                    drain_win_h = self.boiler_drain_hours
                    in_late_drain = active_occupied and (hours_left <= drain_win_h)
                    if in_late_drain:
                        cw_drain = (
                            WATER_RHO_CP
                            * VAV_REHEAT_KV_SI
                            * math.sqrt(max(1.0, 0.60 * dp_max))
                        )
                        t_sa_z_cur = t_sa_est_arr[self._z_ahu_idx]
                        t_hw_need_z = np.where(
                            active_rht,
                            t_sa_z_cur + q_rht_all / max(cw_drain, 1e-6),
                            t_hw_min,
                        )
                        if self.rung.enable_edge_hygiene:
                            drain_floor = max(
                                t_hw_min, float(np.max(t_hw_need_z)) + 2.5
                            )
                            def_lim = 0.40
                        else:
                            base_fl = 324.0 if t_out < 268.15 else 318.0
                            drain_floor = max(
                                base_fl, float(np.max(t_hw_need_z)) + 6.0
                            )
                            def_lim = 0.50
                        if st.t_hw_obs > drain_floor and max_h_def < def_lim:
                            t_hw_cmd = float(np.clip(t_hw_min, t_hw_min, t_hw_max))
                    elif st.t_hw_obs > t_hw_cmd + 3.5 and max_h_def < 0.25:
                        t_hw_cmd = float(np.clip(t_hw_min, t_hw_min, t_hw_max))
            else:
                t_hw_cmd, dp_cmd = t_hw_eff, dp_pre

            # R2 Plant Parity: post-KKT C_kink + header_resistance damper projection
            # ONLY on valve-saturated / kinked zones (never starve partially-open valves!).
            if self.rung.enable_plant_parity:
                t_hw_act = t_hw_cmd if st.is_ashp else max(st.t_hw_obs, 310.0)
                t_sa_z = t_sa_est_arr[self._z_ahu_idx]
                kv_sum = float(np.sum(VAV_REHEAT_KV_SI * reheat_all[active_rht]))
                hdr_fac = 1.0 / math.sqrt(
                    1.0 + (kv_sum * kv_sum) * self.header_resistance
                )
                if self.header_resistance > 0.0:
                    reheat_all = np.where(
                        active_rht, np.clip(reheat_all / max(hdr_fac, 1e-3), 0.0, 1.0), 0.0
                    )
                cw_max_act = (
                    WATER_RHO_CP
                    * VAV_REHEAT_KV_SI
                    * math.sqrt(max(dp_cmd, 0.0))
                    * hdr_fac
                )
                cw_act = cw_max_act * reheat_all
                g_peak_act = (
                    cw_act
                    * np.maximum(0.0, t_hw_act - t_sa_z)
                    / np.maximum(0.5, MAX_DISCHARGE_AIR_K - t_sa_z)
                )
                p_eff_z = np.maximum(
                    p_cmd_arr[self._z_ahu_idx], MIN_STATIC_PRESSURE_PA
                )
                g_full_z = (
                    AIR_RHO_CP
                    * st.q_max
                    * np.sqrt(p_eff_z / DESIGN_STATIC_PRESSURE_PA)
                )
                d_cap = np.clip(
                    0.99 * g_peak_act / np.maximum(g_full_z, 1e-6), MIN_DAMPER, 1.0
                )
                # Only clamp damper down when valve is saturated (>=0.98) and damper > MIN_DAMPER.
                over_kink = (
                    active_rht
                    & (reheat_all >= 0.98)
                    & (damper_all > MIN_DAMPER + 1e-3)
                    & (damper_all > d_cap + 1e-3)
                )
                if np.any(over_kink):
                    damper_all = np.where(over_kink, d_cap, damper_all)
                    self.c_kink_clamped_steps += 1
        else:
            hws_on = 0
            dp_cmd = dp_min
            t_hw_cmd = idle_t_hw
            if np.any((ahu_on_arr != 0) & (sat_cmd_arr < 296.0)):
                self._cool_steps_today += 1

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
            d_norm = ((damper_all[self._act_dmp_pos] - dr.min_native) / d_span) * (
                dr.max_norm - dr.min_norm
            ) + dr.min_norm
            continuous[self._act_dmp_idx] = np.clip(
                d_norm, dr.min_norm, dr.max_norm
            ).astype(np.float32)
        if self._act_rht_idx.size > 0:
            rr = self.p.reheat_range
            r_span = max(rr.max_native - rr.min_native, 1e-9)
            r_norm = ((reheat_all[self._act_rht_pos] - rr.min_native) / r_span) * (
                rr.max_norm - rr.min_norm
            ) + rr.min_norm
            continuous[self._act_rht_idx] = np.clip(
                r_norm, rr.min_norm, rr.max_norm
            ).astype(np.float32)

        if 0 <= self.p.water_discrete_idx < self.p.n_discrete:
            discrete[self.p.water_discrete_idx] = hws_on
        if self.p.water_temp_idx is not None:
            continuous[self.p.water_temp_idx] = np.float32(
                self.p.water_temp_range.to_normalized(t_hw_cmd)
            )
        if self.p.water_pressure_idx is not None:
            continuous[self.p.water_pressure_idx] = np.float32(
                self.p.water_dp_range.to_normalized(dp_cmd)
            )

        self.observer.record_recirc_and_oat(rec_cmd_arr, t_out)
        self.observer.record_action(
            ahu_on=ahu_on_arr,
            t_sa=t_sa_est_arr,
            p_ahu=p_cmd_arr,
            hws_on=hws_on,
            t_hw=t_hw_cmd,
            dp_bar=dp_cmd,
            damper=damper_all,
            reheat=reheat_all,
            q_max=st.q_max,
        )
        return {"continuous_action": continuous, "discrete_action": discrete}
