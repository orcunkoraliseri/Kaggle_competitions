"""Band-pass conservative upper-bound `70 W` impulse tomography for Stage 4A Wave 1c.

Eliminates all three false-positive failure modes found in Wave 1b (`W1b_R7`):
1. Never releases a zone solely from missed noisy morning arrivals (`n_arr_uncert`
   tracks a `3.8-sigma` conservative upper bound on unattributed AM arrivals).
2. Never applies global `_enforce_total_count` exponential tilting.
3. Never forces softmax assignment on noisy HVAC steps; uses step-local quiet
   MAD noise, pre-event (`q0`) stability verification, `lag=+1` band-pass
   filtering (`[-110, -48] W` for single, `[-190, -115] W` for double departure),
   `lag=+2` persistence confirmation, and auto-disables when `floor_plan` is absent.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from scripts.v4_stage4a.wave1b_tomography import TomographyTelemetry


@dataclass
class ZeroFPImpulseTomography:
    """Zero-FP conservative upper-bound + `lag=+1` `12-sigma` impulse tracker.

    Attributes:
        n_zones: Number of thermal zones `V`.
        z_ahu_idx: Per-zone AHU index array `(V,)`.
        area_m2: Per-zone floor area estimate `(V,)` (m^2).
        floor_plan_matched: Auto-disables release when `False` (blind `NoFP` safety).
        min_active_n_abs: Hard lower floor on building occupancy `N_t` for release.
        min_active_n_frac: Fraction of `N_max` below which all releases re-lock.
        release_pad_max_k: Maximum comfort band relaxation (K) for confirmed empty zones.
    """

    n_zones: int
    z_ahu_idx: np.ndarray
    area_m2: np.ndarray
    floor_plan_matched: bool = True
    min_active_n_abs: float = 2.0
    min_active_n_frac: float = 0.04
    release_pad_max_k: float = 2.00
    telemetry: TomographyTelemetry = field(default_factory=TomographyTelemetry)

    def __post_init__(self) -> None:
        self.z_ahu_idx = np.asarray(self.z_ahu_idx, dtype=np.int32)
        self.area_m2 = np.maximum(15.0, np.asarray(self.area_m2, dtype=np.float64))
        self.m_cap: int = 2
        self.reset()

    def reset(self) -> None:
        """Reset all episode and daily occupancy belief states."""
        v = self.n_zones
        self.m_cap = 2
        self._step: int = 0
        self._last_dow: int = -1
        self._in_cm_prev: bool = False
        self._n_prev: int = 0
        self._n_max_ep: int = 0
        self._day_trusted: bool = True
        self.n_arr_cert: np.ndarray = np.zeros(v, dtype=np.int32)
        self.n_arr_uncert: np.ndarray = np.zeros(v, dtype=np.int32)
        self.n_dep_cert: np.ndarray = np.zeros(v, dtype=np.int32)
        self._released_age: np.ndarray = np.zeros(v, dtype=np.int32)
        self._rebound_strikes: np.ndarray = np.zeros(v, dtype=np.int32)
        self._q_hist: deque[np.ndarray] = deque(maxlen=4)
        self._qh_hist: deque[np.ndarray] = deque(maxlen=4)
        self._ahu_hist: deque[np.ndarray] = deque(maxlen=4)
        self._pending: list[dict[str, Any]] = []
        self._sig_ema: float = 8.0
        self.telemetry = TomographyTelemetry()

    def _reset_day(self, *, exact_zero: bool) -> None:
        """Reset daily counters on dawn / unoccupied rollover."""
        self.n_arr_cert[:] = 0
        self.n_dep_cert[:] = 0
        if exact_zero:
            self.n_arr_uncert[:] = 0
            self._day_trusted = True
        else:
            self.n_arr_uncert[:] = self.m_cap
            self._day_trusted = False
        self._n_prev = 0
        self._pending.clear()
        self._released_age[:] = 0
        self._rebound_strikes[:] = 0

    def _center(self, dw: np.ndarray) -> np.ndarray:
        """Remove building-wide per-m^2 schedule/weather drift via median."""
        if dw.size < 4:
            return dw.copy()
        med = float(np.median(dw / self.area_m2))
        return dw - med * self.area_m2

    def _step_sigma(self, dq: np.ndarray, quiet: np.ndarray) -> float:
        """Compute robust step-local quiet innovation scale (W)."""
        if int(np.sum(quiet)) >= 4:
            mad = float(np.median(np.abs(dq[quiet])))
            return float(np.clip(1.4826 * mad, 5.5, 45.0))
        return max(12.0, self._sig_ema)

    def _n_ub(self) -> np.ndarray:
        """Return conservative integer upper bound on live per-zone occupancy."""
        return np.maximum(
            0,
            np.minimum(self.m_cap, self.n_arr_cert + self.n_arr_uncert)
            - self.n_dep_cert,
        )

    def _process_arrival(
        self,
        delta_n: int,
        dq1: np.ndarray,
        dq2: np.ndarray,
        quiet: np.ndarray,
    ) -> None:
        """Attribute clean `+70 W` morning arrivals; bound misses conservatively."""
        sig_loc = self._step_sigma(dq1, quiet)
        sig = max(sig_loc, 0.75 * self._sig_ema)
        thr1 = max(45.0, 4.5 * sig)
        thr2 = max(34.0, 3.2 * sig)

        matched = 0
        if sig_loc <= 18.0:
            dbl = (
                quiet
                & (dq1 >= 115.0)
                & (dq1 <= 195.0)
                & (dq2 >= 95.0)
                & (dq2 <= 215.0)
            )
            if delta_n >= 2 and np.any(dbl):
                for z in np.argsort(-dq1):
                    if not dbl[z] or matched + 2 > delta_n:
                        continue
                    if self.n_arr_cert[z] + 2 <= self.m_cap:
                        self.n_arr_cert[z] += 2
                        matched += 2

            rem = delta_n - matched
            cand = (
                quiet
                & (~dbl)
                & (dq1 >= thr1)
                & (dq1 <= 112.0)
                & (dq2 >= thr2)
                & (dq2 <= 125.0)
            )
            if rem > 0 and np.any(cand):
                c_idx = np.where(cand)[0]
                order = c_idx[np.argsort(-dq1[c_idx])]
                top_set = order[: min(len(order), rem)]
                ru_mask = quiet & (~dbl)
                ru_mask[top_set] = False
                ru = float(np.max(dq1[ru_mask])) if np.any(ru_mask) else 0.0
                gap_req = max(18.0, 2.5 * sig)
                for z in top_set:
                    if self.n_arr_cert[z] < self.m_cap and (dq1[z] - ru) >= gap_req:
                        self.n_arr_cert[z] += 1
                        matched += 1

        rem = delta_n - matched
        if rem > 0:
            tau_susp = min(15.0, 65.0 - 3.8 * sig_loc)
            suspect = (~quiet) | (dq1 > tau_susp) | (dq2 > tau_susp)
            if sig_loc > 18.0 or not np.any(suspect):
                suspect = np.ones(self.n_zones, dtype=bool)
            self.n_arr_uncert[suspect] = np.minimum(
                self.m_cap, self.n_arr_uncert[suspect] + rem
            )
        self.telemetry.events_arr_processed += 1

    def _process_departure(
        self,
        n_dep: int,
        dq1: np.ndarray,
        dq2: np.ndarray,
        quiet: np.ndarray,
    ) -> None:
        """Decrement upper bound ONLY on high-SNR band-pass quiet `-70 W` drops."""
        sig_loc = self._step_sigma(dq1, quiet)
        if sig_loc > 18.0:
            self.telemetry.events_dep_processed += 1
            return
        sig = max(sig_loc, 0.75 * self._sig_ema)
        thr1 = max(48.0, 4.8 * sig)
        thr2 = max(38.0, 3.8 * sig)
        n_ub = self._n_ub()
        avail = n_ub > 0

        used = 0
        dbl = (
            avail
            & (n_ub >= 2)
            & quiet
            & (dq1 <= -115.0)
            & (dq1 >= -190.0)
            & (dq2 <= -95.0)
            & (dq2 >= -210.0)
        )
        if n_dep >= 2 and np.any(dbl):
            for z in np.argsort(dq1):
                if not dbl[z] or used + 2 > n_dep:
                    continue
                self.n_dep_cert[z] += 2
                used += 2

        rem = n_dep - used
        if rem > 0:
            cand = (
                avail
                & quiet
                & (~dbl)
                & (dq1 <= -thr1)
                & (dq1 >= -110.0)
                & (dq2 <= -thr2)
                & (dq2 >= -125.0)
            )
            if np.any(cand):
                c_idx = np.where(cand)[0]
                order = c_idx[np.argsort(dq1[c_idx])]
                top_set = order[: min(len(order), rem)]
                ru_mask = quiet & (~dbl)
                ru_mask[top_set] = False
                ru = float(np.min(dq1[ru_mask])) if np.any(ru_mask) else 0.0
                gap_req = max(22.0, 3.0 * sig)
                for z in top_set:
                    if (ru - dq1[z]) >= gap_req:
                        self.n_dep_cert[z] += 1
                        used += 1
        self.telemetry.events_dep_processed += 1

    def update_and_gate(
        self,
        *,
        cont_hour: float,
        dow: int,
        cm_now: bool,
        active_occupied: bool,
        n_obs_int: int,
        q_bal_w: np.ndarray,
        q_hvac_w: np.ndarray,
        ahu_on_prev2: np.ndarray,
        g_min_w_per_k: np.ndarray,
        ua_est_w_per_k: np.ndarray,
        lam_fuel_per_w: float,
        diag_true_occ_step: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Assimilate step `k` thermal residual & `N_obs` and return zero-FP PM release.

        Args:
            cont_hour: Local continuous hour `[0, 24)`.
            dow: Day of week `[0, 6]`.
            cm_now: Comfort mode boolean at step `k`.
            active_occupied: True when building is in active occupied regime.
            n_obs_int: Observed integer building occupancy `N_{k-1}` at step `k`.
            q_bal_w: Unadapted heat-balance residual `(V,)` at step `k` (W).
            q_hvac_w: Applied HVAC thermal input `(V,)` at `prev2` (W).
            ahu_on_prev2: AHU run mask `(K,)` at `prev2`.
            g_min_w_per_k: Minimum airflow thermal capacity `(V,)` (W/K).
            ua_est_w_per_k: Per-zone envelope UA estimate `(V,)` (W/K).
            lam_fuel_per_w: Marginal fuel reward weight `lambda_fuel(t)` (1/W).
            diag_true_occ_step: Optional ground-truth occupancy `(V,)` strictly
                for offline accuracy logging (never read by decision logic).

        Returns:
            Tuple `(released_mask, pad_k, expected_occ)` each of shape `(V,)`.
        """
        _ = (g_min_w_per_k, ua_est_w_per_k)
        v = self.n_zones
        z_false = np.zeros(v, dtype=bool)
        z_zero = np.zeros(v, dtype=np.float64)
        z_one = np.ones(v, dtype=np.float64)
        if v == 0 or not self.floor_plan_matched:
            return z_false, z_zero, z_one

        self._step += 1
        if dow != self._last_dow:
            self._last_dow = dow
            self._reset_day(exact_zero=(not cm_now) or (n_obs_int == 0))
        elif not cm_now:
            if self._in_cm_prev or self._n_prev > 0:
                self._reset_day(exact_zero=True)
        self._in_cm_prev = bool(cm_now)

        q_now = np.asarray(q_bal_w, dtype=np.float64).copy()
        qh_now = np.asarray(q_hvac_w, dtype=np.float64).copy()
        ahu_now = np.asarray(ahu_on_prev2, dtype=np.int32).copy()

        if len(self._q_hist) >= 1:
            dq_r = self._center(q_now - self._q_hist[-1])
            q_m = np.abs(qh_now - self._qh_hist[-1]) < 100.0
            if int(np.sum(q_m)) >= 4:
                mad = float(np.median(np.abs(dq_r[q_m])))
                self._sig_ema = 0.90 * self._sig_ema + 0.10 * float(
                    np.clip(1.4826 * mad, 5.5, 35.0)
                )

        # Advance pending events: age==1 captures exact lag=+1 12-sigma jump;
        # age==2 verifies lag=+2 persistence and pre-event stability.
        nxt_pending: list[dict[str, Any]] = []
        for ev in self._pending:
            age = self._step - ev["step"]
            if age == 1:
                ev["q1"] = q_now.copy()
                ev["qh1"] = qh_now.copy()
                ev["ahu1"] = ahu_now.copy()
                nxt_pending.append(ev)
            elif age >= 2:
                dq1 = self._center(ev["q1"] - ev["q0"])
                dq2 = self._center(q_now - ev["q0"])
                ahu_tog = (
                    (ev["ahu1"] != ev["ahu0"])
                    | (ahu_now != ev["ahu0"])
                    | (ev["ahu0"] != ev["ahu_m1"])
                )
                # Pre-event q0 stability guard rejects HVAC transient settling
                # and consecutive-step overlap double-counting!
                dq_pre = np.abs(self._center(ev["q0"] - ev["q_m1"]))
                quiet = (
                    (np.abs(ev["qh1"] - ev["qh0"]) < 100.0)
                    & (np.abs(qh_now - ev["qh0"]) < 150.0)
                    & (np.abs(ev["qh0"] - ev["qh_m1"]) < 100.0)
                    & (dq_pre < 32.0)
                    & (~ahu_tog[self.z_ahu_idx])
                )
                if ev["dn"] > 0:
                    self._process_arrival(ev["dn"], dq1, dq2, quiet)
                else:
                    self._process_departure(-ev["dn"], dq1, dq2, quiet)
        self._pending = nxt_pending

        n_cur = max(0, int(n_obs_int))
        if n_cur > self._n_max_ep:
            self._n_max_ep = n_cur
            self.m_cap = max(2, int(math.ceil(self._n_max_ep / max(1, v))))

        dn = n_cur - self._n_prev
        if cm_now and self._day_trusted and dn != 0 and len(self._q_hist) >= 1:
            if (dn > 0 and cont_hour < 13.05) or (dn < 0 and cont_hour >= 12.95):
                self._pending.append(
                    {
                        "step": self._step,
                        "dn": int(dn),
                        "q0": q_now.copy(),
                        "q_m1": self._q_hist[-1].copy(),
                        "qh0": qh_now.copy(),
                        "qh_m1": self._qh_hist[-1].copy(),
                        "ahu0": ahu_now.copy(),
                        "ahu_m1": self._ahu_hist[-1].copy(),
                    }
                )
        self._n_prev = n_cur

        # Rebound watchdog: 2-step sustained quiet warming revokes false release.
        if len(self._q_hist) >= 1 and np.any(self._released_age > 0):
            dq_reb = self._center(q_now - self._q_hist[-1])
            quiet_reb = np.abs(qh_now - self._qh_hist[-1]) < 120.0
            warm_spike = (self._released_age > 0) & quiet_reb & (dq_reb > 42.0)
            self._rebound_strikes = np.where(
                warm_spike, self._rebound_strikes + 1, 0
            )
            revoked = self._rebound_strikes >= 2
            if np.any(revoked):
                self.n_dep_cert[revoked] = np.maximum(0, self.n_dep_cert[revoked] - 1)
                self._released_age[revoked] = 0
                self._rebound_strikes[revoked] = 0
                self.telemetry.revoked_rebounds += int(np.sum(revoked))

        self._q_hist.append(q_now)
        self._qh_hist.append(qh_now)
        self._ahu_hist.append(ahu_now)

        n_ub = self._n_ub()
        e_occ = n_ub.astype(np.float64)

        n_floor = max(
            self.min_active_n_abs,
            self.min_active_n_frac * max(float(self._n_max_ep), float(v)),
        )
        can_release = (
            active_occupied
            and self._day_trusted
            and (cont_hour >= 13.0)
            and (float(n_cur) >= n_floor)
            and (lam_fuel_per_w > 0.0)
        )
        if not can_release:
            self._released_age[:] = 0
            return z_false, z_zero, np.maximum(e_occ, 0.25)

        released = n_ub == 0
        # Global impossibility cap: never release more than V - ceil(N_t / M_cap).
        max_empty = max(0, v - int(math.ceil(n_cur / max(1, self.m_cap))))
        if int(np.sum(released)) > max_empty:
            self._released_age[:] = 0
            return z_false, z_zero, np.maximum(e_occ, 0.25)

        self._released_age = np.where(released, self._released_age + 1, 0)
        ramp = np.minimum(1.0, self._released_age / 4.0)
        pad_k = np.where(
            released, 0.70 + (self.release_pad_max_k - 0.70) * ramp, 0.0
        )

        if diag_true_occ_step is not None:
            true_empty = np.asarray(diag_true_occ_step, dtype=np.float64) <= 0.0
            self.telemetry.total_pm_zone_steps += v
            self.telemetry.true_empty_pm_zone_steps += int(np.sum(true_empty))
            self.telemetry.released_zone_steps += int(np.sum(released))
            self.telemetry.true_pos_empty_releases += int(
                np.sum(released & true_empty)
            )
            self.telemetry.false_pos_occ_releases += int(
                np.sum(released & (~true_empty))
            )

        return released, pad_k, e_occ
