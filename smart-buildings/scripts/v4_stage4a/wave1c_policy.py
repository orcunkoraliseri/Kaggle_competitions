"""Surgical Stage 4A.1 Wave 1c policy rungs (clean Slot B + Zero-FP Impulse Slot A).

Subclasses `Stage4AWave1bPolicy` cleanly without modifying frozen `src/sb_ctrl/`,
`src/sb_ctrl_v3/`, or archived Wave 1b code:
  - `W1c_R2a_FlowTret`: `R1_TsaEchoFix` + pure `PR #3` flow-weighted `T_ret`
    (strips Wave 1b's buggy post-KKT `C_kink` re-clamp).
  - `W1c_R2b_SafeCkink`: `R2a_FlowTret` + bug-fixed `C_kink` clamp (only on truly
    saturated full-head valves, never starving cold zones `< zlo - 0.5 K`).
  - `W1c_R4_CleanSlotB`: Clean Slot B core (`R1 + R2a_FlowTret + R4_EdgeDrain`),
    dropping all killed Wave 1b rungs (`R3_phoenix`, `R5`, `R6`).
  - `W1c_R10_SlotB_TailGuard`: `W1c_R4_CleanSlotB` + causal Arctic `06:00`
    miss-recovery per-AHU wake/freeze-guard protection (`TAIL4` safety fix).
  - `W1c_R7b_ZeroFPImpulsePM`: Isolated `ZeroFPImpulseTomography` over `R2a_FlowTret`.
  - `W1c_R11_SlotA_Full`: Clean Slot A candidate (`W1c_R10_SlotB_TailGuard` +
    `floor_plan`-gated `ZeroFPImpulseTomography`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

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
from sb_ctrl_v3.observer_v3 import ObserverStateV3
from scripts.v4_stage4a.clairvoyant_probe import ClairvoyantTrace
from scripts.v4_stage4a.wave1b_policy import Stage4AWave1bPolicy, Wave1bRungConfig
from scripts.v4_stage4a.wave1c_tomography import ZeroFPImpulseTomography


@dataclass(frozen=True)
class Wave1cRungConfig:
    """Declarative specification for one surgical Stage 4A.1 Wave 1c rung."""

    rung_id: str
    description: str
    subsets: tuple[str, ...]
    fix_tsa_echo: bool = True
    enable_flow_tret: bool = True
    enable_safe_ckink: bool = False
    enable_edge_hygiene: bool = False
    enable_tail_guard: bool = False
    enable_zero_fp_impulse_pm: bool = False


WAVE1C_RUNGS: dict[str, Wave1cRungConfig] = {
    "W1c_R2a_FlowTret": Wave1cRungConfig(
        rung_id="W1c_R2a_FlowTret",
        description="R1 + pure PR#3 flow-weighted T_ret (no post-KKT C_kink clamp)",
        subsets=("T8", "NF4", "TAIL4"),
        fix_tsa_echo=True,
        enable_flow_tret=True,
    ),
    "W1c_R2b_SafeCkink": Wave1cRungConfig(
        rung_id="W1c_R2b_SafeCkink",
        description="R2a + bug-fixed C_kink clamp (only full-head saturated & T>=zlo-0.5)",
        subsets=("T8", "TAIL4"),
        fix_tsa_echo=True,
        enable_flow_tret=True,
        enable_safe_ckink=True,
    ),
    "W1c_R4_CleanSlotB": Wave1cRungConfig(
        rung_id="W1c_R4_CleanSlotB",
        description="Clean Slot B core: R1 + R2a_FlowTret + R4_EdgeDrain (no R3/R5/R6)",
        subsets=("T8", "NF4", "TAIL4"),
        fix_tsa_echo=True,
        enable_flow_tret=True,
        enable_edge_hygiene=True,
    ),
    "W1c_R10_SlotB_TailGuard": Wave1cRungConfig(
        rung_id="W1c_R10_SlotB_TailGuard",
        description="Clean Slot B + causal 06:00 Arctic miss-recovery & cold floor guard",
        subsets=("T8", "NF4", "TAIL4"),
        fix_tsa_echo=True,
        enable_flow_tret=True,
        enable_edge_hygiene=True,
        enable_tail_guard=True,
    ),
    "W1c_R7b_ZeroFPImpulsePM": Wave1cRungConfig(
        rung_id="W1c_R7b_ZeroFPImpulsePM",
        description="Isolated Zero-FP band-pass lag=+1 impulse PM tomography over R2a",
        subsets=("T8",),
        fix_tsa_echo=True,
        enable_flow_tret=True,
        enable_zero_fp_impulse_pm=True,
    ),
    "W1c_R11_SlotA_Full": Wave1cRungConfig(
        rung_id="W1c_R11_SlotA_Full",
        description="Clean Slot A: R10_SlotB_TailGuard + floor_plan-gated Zero-FP PM",
        subsets=("T8", "NF4", "TAIL4"),
        fix_tsa_echo=True,
        enable_flow_tret=True,
        enable_edge_hygiene=True,
        enable_tail_guard=True,
        enable_zero_fp_impulse_pm=True,
    ),
}

WAVE1C_RUNG_ORDER: tuple[str, ...] = tuple(WAVE1C_RUNGS.keys())


class Stage4AWave1cPolicy(Stage4AWave1bPolicy):
    """Surgical Wave 1c policy subclassing `Stage4AWave1bPolicy` cleanly."""

    def __init__(
        self,
        meta: dict[str, Any],
        spec: dict[str, Any],
        rung1c: Wave1cRungConfig,
        *,
        header_resistance: float = 0.0,
        trace: ClairvoyantTrace | None = None,
    ) -> None:
        self.rung1c = rung1c
        # Keep Wave 1b's post-KKT C_kink disabled in base rung; toggle flow-T_ret
        # cleanly inside `_evaluate_all_ahus_v3`.
        self._rung_base = Wave1bRungConfig(
            rung_id=rung1c.rung_id,
            description=rung1c.description,
            subsets=rung1c.subsets,
            fix_tsa_echo=rung1c.fix_tsa_echo,
            enable_plant_parity=False,
            enable_blind_fast_id=False,
            enable_edge_hygiene=rung1c.enable_edge_hygiene,
            enable_cold_start_late=False,
            enable_cool_sat17_flush=False,
            enable_omni_pm_lagged=False,
            enable_causal_bayes_pm=rung1c.enable_zero_fp_impulse_pm,
        )
        self._rung_flow_on = Wave1bRungConfig(
            rung_id=rung1c.rung_id,
            description=rung1c.description,
            subsets=rung1c.subsets,
            fix_tsa_echo=rung1c.fix_tsa_echo,
            enable_plant_parity=True,
            enable_blind_fast_id=False,
            enable_edge_hygiene=rung1c.enable_edge_hygiene,
            enable_cold_start_late=False,
            enable_cool_sat17_flush=False,
            enable_omni_pm_lagged=False,
            enable_causal_bayes_pm=rung1c.enable_zero_fp_impulse_pm,
        )
        super().__init__(
            meta,
            spec,
            self._rung_base,
            header_resistance=header_resistance,
            trace=trace,
        )
        # Swap Wave 1b tomography for Wave 1c Zero-FP Impulse Tomography.
        if rung1c.enable_zero_fp_impulse_pm and self.n_zones > 0:
            self.tomography = ZeroFPImpulseTomography(  # type: ignore[assignment]
                n_zones=self.n_zones,
                z_ahu_idx=self._z_ahu_idx,
                area_m2=self.observer.area_m2_prior,
                floor_plan_matched=bool(self.p.floor_plan_matched),
            )
        else:
            self.tomography = None

        self._tail_wake_mult_k: np.ndarray = np.ones(self.n_ahus, dtype=np.float64)
        self._tail_fg_drop_cap_k: np.ndarray = np.full(
            self.n_ahus, 26.0, dtype=np.float64
        )
        self._tail_checked_dow: int = -1

    def reset(self) -> None:
        """Reset Wave 1c policy, tomography, and Arctic tail-guard states."""
        super().reset()
        self._tail_wake_mult_k = np.ones(self.n_ahus, dtype=np.float64)
        self._tail_fg_drop_cap_k = np.full(self.n_ahus, 26.0, dtype=np.float64)
        self._tail_checked_dow = -1

    def _compute_cold_guard_and_wakeup(
        self,
        *,
        st: ObserverStateV3,
        cm_now: bool,
        cont_hour: float,
        dow: int,
        zlo_c: np.ndarray,
        zhi_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Extend V3 wake-up & freeze-guard with causal Arctic `06:00` feedback."""
        fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt = (
            super()._compute_cold_guard_and_wakeup(
                st=st,
                cm_now=cm_now,
                cont_hour=cont_hour,
                dow=dow,
                zlo_c=zlo_c,
                zhi_c=zhi_c,
            )
        )
        if not self.rung1c.enable_tail_guard or self.n_ahus == 0 or self.n_zones == 0:
            return fg_active_k, fg_floor_k, t_req_k, t_precharge_h, t_pre_tgt

        t_out = float(st.t_out)
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))
        fg_active_mod = fg_active_k.copy()
        fg_floor_mod = fg_floor_k.copy()
        t_req_mod = t_req_k.copy()

        min_t_k = np.full(self.n_ahus, 350.0, dtype=np.float64)
        np.minimum.at(min_t_k, self._z_ahu_idx, st.t_air_now)
        min_zlo_k = np.full(self.n_ahus, 294.0, dtype=np.float64)
        np.minimum.at(min_zlo_k, self._z_ahu_idx, zlo_c)

        # Apply causal per-AHU wake-up multiplier ONLY on AHUs that missed a
        # previous workday 06:00 landing by > 1.5 K (zero tax on normal AHUs).
        learned_m = self._tail_wake_mult_k > 1.01
        if np.any(learned_m):
            t_req_mod = np.where(
                learned_m & (t_req_mod > 0.01),
                np.clip(t_req_mod * self._tail_wake_mult_k, t_req_mod, 8.5),
                t_req_mod,
            )

        if not st.is_ashp and np.any(t_req_mod > t_req_k + 0.05):
            slew_h = max(0.0, (t_pre_tgt - float(st.t_hw_obs)) / 28.0) + 0.10
            t_precharge_h = float(
                np.clip(max(t_precharge_h, float(np.max(t_req_mod)) + slew_h), 0.25, 9.0)
            )
        return fg_active_mod, fg_floor_mod, t_req_mod, t_precharge_h, t_pre_tgt

    def _evaluate_all_ahus_v3(self, **kwargs: Any) -> Any:
        """Enable pure PR #3 flow-weighted `T_ret` without Wave 1b post-KKT clamp."""
        if not self.rung1c.enable_flow_tret:
            return super()._evaluate_all_ahus_v3(**kwargs)
        prev_rung = self.rung
        self.rung = self._rung_flow_on
        try:
            return super()._evaluate_all_ahus_v3(**kwargs)
        finally:
            self.rung = prev_rung

    def select_action(self, s_obs: np.ndarray) -> dict[str, np.ndarray]:
        """Run clean Wave 1c control with optional safe `C_kink` & `06:00` guard."""
        action = super().select_action(s_obs)

        # Causal 06:00 miss-recovery feedback (strictly once per workday morning).
        if self.rung1c.enable_tail_guard and self.n_ahus > 0 and self.n_zones > 0:
            s_clean = self.p.sanitize_obs(s_obs)
            cont_h, dow, cm_now, _, _ = self.p.decode_time(s_clean)
            ms = float(self.p.morning_start_hour)
            if (
                cm_now
                and dow < 5
                and dow != self._tail_checked_dow
                and abs(cont_h - ms) <= 0.12
            ):
                self._tail_checked_dow = dow
                c_lo, c_hi = self.p.comfort_temp_window
                zlo_c, _ = self._read_zone_bands(s_clean, c_lo, c_hi)
                y_cur = self.observer._y_obs_cur
                for k in range(self.n_ahus):
                    z_idx = self._ahu_zone_idx[k]
                    if z_idx.size == 0:
                        continue
                    def_06 = float(np.max(np.maximum(0.0, zlo_c[z_idx] - y_cur[z_idx])))
                    if def_06 > 1.50:
                        bump = 0.25 * min(2.0, def_06 / 2.5)
                        self._tail_wake_mult_k[k] = min(
                            1.80, self._tail_wake_mult_k[k] + bump
                        )

        # Bug-fixed C_kink clamp (W1c_R2b_SafeCkink ONLY):
        # Only triggers when valve is genuinely full-open (>= 0.999) at high head
        # AND zone is NOT already deep below setpoint (`T_air >= zlo - 0.50 K`),
        # preventing the KKT max_r->0.98 starvation spike seen in Wave 1b R2!
        if (
            self.rung1c.enable_safe_ckink
            and self.observer._prev1 is not None
            and self._act_dmp_idx.size > 0
            and self.n_zones > 0
        ):
            p1 = self.observer._prev1
            if p1.hws_on != 0 and p1.dp_bar >= 0.85 * float(
                self.p.water_dp_range.max_native
            ):
                s_clean = self.p.sanitize_obs(s_obs)
                c_lo, c_hi = self.p.comfort_temp_window
                zlo_c, _ = self._read_zone_bands(s_clean, c_lo, c_hi)
                t_sa_z = p1.t_sa[self._z_ahu_idx]
                t_hw_act = float(p1.t_hw)
                cw_act = (
                    WATER_RHO_CP
                    * VAV_REHEAT_KV_SI
                    * math.sqrt(max(float(p1.dp_bar), 0.0))
                    * p1.reheat
                )
                g_peak_act = (
                    cw_act
                    * np.maximum(0.0, t_hw_act - t_sa_z)
                    / np.maximum(0.5, MAX_DISCHARGE_AIR_K - t_sa_z)
                )
                p_eff_z = np.maximum(
                    p1.p_ahu[self._z_ahu_idx], MIN_STATIC_PRESSURE_PA
                )
                g_full_z = (
                    AIR_RHO_CP
                    * p1.q_max
                    * np.sqrt(p_eff_z / DESIGN_STATIC_PRESSURE_PA)
                )
                d_cap = np.clip(
                    0.995 * g_peak_act / np.maximum(g_full_z, 1e-6),
                    MIN_DAMPER,
                    1.0,
                )
                over_kink = (
                    (p1.ahu_on[self._z_ahu_idx] != 0)
                    & (p1.reheat >= 0.999)
                    & (p1.damper > MIN_DAMPER + 1e-3)
                    & (p1.damper > d_cap + 1e-3)
                    & (self.observer._y_obs_cur >= zlo_c - 0.50)
                )
                if np.any(over_kink):
                    new_dmp = np.where(over_kink, d_cap, p1.damper)
                    p1.damper = new_dmp
                    dr = self.p.damper_range
                    d_span = max(dr.max_native - dr.min_native, 1e-9)
                    d_norm = (
                        (new_dmp[self._act_dmp_pos] - dr.min_native) / d_span
                    ) * (dr.max_norm - dr.min_norm) + dr.min_norm
                    action["continuous_action"][self._act_dmp_idx] = np.clip(
                        d_norm, dr.min_norm, dr.max_norm
                    ).astype(np.float32)
                    self.c_kink_clamped_steps += 1

        return action
