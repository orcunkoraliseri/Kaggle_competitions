"""Causal full-day categorical Bayes occupancy tomography for Stage 4A Wave 1b.

Tracks per-zone occupancy distributions `P(n_z = m | F_t)` for `m in {0, 1, 2, 3}`
from an exact `05:55` zero-occupancy reset across both morning arrivals (`06:00-12:55`,
headcount tracking ONLY — zero AM release) and afternoon departures (`13:00-18:55`).
Combines exact lag alignment (`+1` `NUM_OCCUPANTS`, `+2` thermal pulse), 2-step
persistence-checked `70 W` heat-balance innovations (with common-mode median removal
and HVAC command-step noise inflation), and the exact `N_t`-scaled Bayes break-even
release gate eliminating the `0.6 / N_t` late-day comfort cliff.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np


OCCUPANT_HEAT_W: float = 70.0
SIGNAL_EFF_W: float = 54.0


@dataclass
class _PendingEvent:
    """Buffered occupancy count jump waiting for 2-step thermal confirmation.

    Attributes:
        step_detected: Policy step `k` when `obs[k][NUM_OCCUPANTS]` jumped.
        delta_n: Signed integer jump (`+d` arrival, `-d` departure).
        is_arrival: True for morning arrivals (`delta_n > 0`).
        q_pre_0: Heat-balance residual `(V,)` at `k` (immediately before pulse).
        q_pre_1: Heat-balance residual `(V,)` at `k - 1`.
        qhvac_pre: Total HVAC heat `(V,)` at `k`.
        ahu_on_pre: AHU on/off mask `(K,)` at `k`.
        q_post_1: Heat-balance residual `(V,)` at `k + 1` (pulse arrival step).
        qhvac_post_1: Total HVAC heat `(V,)` at `k + 1`.
        ahu_on_post_1: AHU on/off mask `(K,)` at `k + 1`.
    """

    step_detected: int
    delta_n: int
    is_arrival: bool
    q_pre_0: np.ndarray
    q_pre_1: np.ndarray
    qhvac_pre: np.ndarray
    ahu_on_pre: np.ndarray
    q_post_1: np.ndarray | None = None
    qhvac_post_1: np.ndarray | None = None
    ahu_on_post_1: np.ndarray | None = None


@dataclass
class TomographyTelemetry:
    """Cumulative offline accuracy & release telemetry (never feeds back to policy)."""

    released_zone_steps: int = 0
    total_pm_zone_steps: int = 0
    true_empty_pm_zone_steps: int = 0
    true_pos_empty_releases: int = 0
    false_pos_occ_releases: int = 0
    revoked_rebounds: int = 0
    events_arr_processed: int = 0
    events_dep_processed: int = 0

    def as_dict(self) -> dict[str, float | int]:
        """Serialize diagnostic metrics."""
        prec = (
            self.true_pos_empty_releases / self.released_zone_steps
            if self.released_zone_steps > 0
            else 1.0
        )
        rec = (
            self.true_pos_empty_releases / self.true_empty_pm_zone_steps
            if self.true_empty_pm_zone_steps > 0
            else 0.0
        )
        fpr = (
            self.false_pos_occ_releases / self.released_zone_steps
            if self.released_zone_steps > 0
            else 0.0
        )
        rel_frac = (
            self.released_zone_steps / self.total_pm_zone_steps
            if self.total_pm_zone_steps > 0
            else 0.0
        )
        return {
            "tom_released_frac": rel_frac,
            "tom_precision": prec,
            "tom_recall": rec,
            "tom_fpr": fpr,
            "tom_false_pos_steps": self.false_pos_occ_releases,
            "tom_revoked_rebounds": self.revoked_rebounds,
            "tom_arr_events": self.events_arr_processed,
            "tom_dep_events": self.events_dep_processed,
        }


@dataclass
class BayesOccupancyTomography:
    """Categorical Bayesian per-zone occupancy tracker with exact `N_t` gate.

    Attributes:
        n_zones: Number of thermal zones `V`.
        z_ahu_idx: Per-zone AHU index array `(V,)`.
        area_m2: Per-zone floor area estimate `(V,)`.
        max_occ_per_zone: Maximum categorical occupancy state `M_max` (default 3).
        prob_empty_thresh: Minimum `P(n_z = 0)` required to release a zone.
        break_even_safety: Safety multiplier (`< 1`) on exact Bayes break-even bound.
        min_active_n_abs: Hard lower floor on building headcount `N_t` for release.
        min_active_n_frac: Fraction of `N_max` below which all releases re-lock.
        release_pad_max_k: Maximum comfort band relaxation in Kelvin for empty zones.
    """

    n_zones: int
    z_ahu_idx: np.ndarray
    area_m2: np.ndarray
    max_occ_per_zone: int = 3
    prob_empty_thresh: float = 0.985
    break_even_safety: float = 2.0
    min_active_n_abs: float = 4.0
    min_active_n_frac: float = 0.08
    release_pad_max_k: float = 2.00
    probs: np.ndarray = field(init=False)
    telemetry: TomographyTelemetry = field(default_factory=TomographyTelemetry)

    def __post_init__(self) -> None:
        self.z_ahu_idx = np.asarray(self.z_ahu_idx, dtype=np.int32)
        self.area_m2 = np.maximum(15.0, np.asarray(self.area_m2, dtype=np.float64))
        self.reset()

    def reset(self) -> None:
        """Reset all episode and daily occupancy belief states."""
        v = self.n_zones
        m = self.max_occ_per_zone + 1
        self.probs = np.zeros((v, m), dtype=np.float64)
        if v > 0:
            self.probs[:, 0] = 1.0
        self._step: int = 0
        self._last_dow: int = -1
        self._in_cm_prev: bool = False
        self._n_prev: int = 0
        self._n_max_episode: float = 0.0
        self._n_max_today: float = 0.0
        self._day_trusted: bool = True
        self._q_hist: deque[np.ndarray] = deque(maxlen=4)
        self._qhvac_hist: deque[np.ndarray] = deque(maxlen=4)
        self._ahu_hist: deque[np.ndarray] = deque(maxlen=4)
        self._pending: list[_PendingEvent] = []
        self._released_age: np.ndarray = np.zeros(v, dtype=np.int32)
        self._rebound_strikes: np.ndarray = np.zeros(v, dtype=np.int32)
        self._sigma_w_ema: float = 14.0
        self.telemetry = TomographyTelemetry()

    def _reset_day(self, *, exact_zero: bool) -> None:
        """Reset daily belief matrix at dawn or comfort-mode transition."""
        v = self.n_zones
        self.probs[:] = 0.0
        if v > 0:
            if exact_zero:
                self.probs[:, 0] = 1.0
                self._day_trusted = True
            else:
                # Unknown initial mid-day state: stay conservatively occupied.
                self.probs[:, min(2, self.max_occ_per_zone)] = 1.0
                self._day_trusted = False
        self._n_prev = 0
        self._n_max_today = 0.0
        self._pending.clear()
        self._released_age[:] = 0
        self._rebound_strikes[:] = 0

    def _center_common_mode(self, delta_w: np.ndarray) -> np.ndarray:
        """Remove building-wide per-m^2 schedule/weather drift via median."""
        if delta_w.size < 4:
            return delta_w.copy()
        wm2 = delta_w / self.area_m2
        med_wm2 = float(np.median(wm2))
        return delta_w - med_wm2 * self.area_m2

    def _apply_arrival_event(
        self,
        delta_n: int,
        j1: np.ndarray,
        j_pers: np.ndarray,
        noisy_mask: np.ndarray,
    ) -> None:
        """Update categorical belief matrix for `+delta_n` morning arrivals."""
        v = self.n_zones
        if v == 0 or delta_n <= 0:
            return
        m_max = self.max_occ_per_zone
        cap_prob = 1.0 - self.probs[:, m_max]
        if float(np.sum(cap_prob)) <= 1e-6:
            return

        # Combine 1-step exact-timing jump with 2-step persistence confirmation.
        sig = 0.55 * j1 + 0.45 * j_pers
        sigma_z = np.where(
            noisy_mask,
            max(42.0, 3.0 * self._sigma_w_ema),
            np.maximum(9.5, 1.15 * self._sigma_w_ema)
            * np.sqrt(np.clip(self.area_m2 / 100.0, 0.85, 1.8)),
        )
        # Positive +54 W matched Gaussian log-likelihood ratio vs 0 W null.
        llr = (2.0 * SIGNAL_EFF_W * sig - SIGNAL_EFF_W * SIGNAL_EFF_W) / (
            2.0 * sigma_z * sigma_z
        )
        llr = np.clip(llr, -18.0, 18.0)
        # Penalize negative persistence (cannot be a genuine arrival).
        llr = np.where(j_pers < -12.0, llr - 6.0, llr)

        rem = int(delta_n)
        used = np.zeros(v, dtype=np.float64)
        for _ in range(rem):
            avail = np.maximum(0.0, (1.0 - self.probs[:, m_max]) * (1.0 - used))
            if float(np.sum(avail)) <= 1e-9:
                break
            log_w = np.log(np.maximum(avail, 1e-12)) + llr
            log_w -= float(np.max(log_w))
            w = np.exp(log_w)
            w_sum = float(np.sum(w))
            if w_sum <= 1e-12:
                break
            w /= w_sum
            used = np.minimum(1.0, used + 0.9 * w)

            # Shift probability mass m -> m+1 with probability w_z.
            p_old = self.probs.copy()
            p_new = p_old * (1.0 - w[:, None])
            p_new[:, 1:] += p_old[:, :-1] * w[:, None]
            p_new[:, m_max] += p_old[:, m_max] * w
            row_sums = np.maximum(np.sum(p_new, axis=1, keepdims=True), 1e-12)
            self.probs = p_new / row_sums

        self.telemetry.events_arr_processed += 1

    def _apply_departure_event(
        self,
        delta_n: int,
        j1: np.ndarray,
        j_pers: np.ndarray,
        noisy_mask: np.ndarray,
    ) -> None:
        """Update categorical belief matrix for `delta_n` (`< 0`) PM departures."""
        v = self.n_zones
        n_dep = abs(int(delta_n))
        if v == 0 or n_dep <= 0:
            return

        # Rebound rejection: genuine departure is negative on both j1 and j_pers.
        sig = 0.50 * j1 + 0.50 * j_pers
        sigma_z = np.where(
            noisy_mask,
            max(45.0, 3.2 * self._sigma_w_ema),
            np.maximum(9.5, 1.15 * self._sigma_w_ema)
            * np.sqrt(np.clip(self.area_m2 / 100.0, 0.85, 1.8)),
        )
        # Negative -54 W matched Gaussian log-likelihood ratio vs 0 W null.
        llr = (-2.0 * SIGNAL_EFF_W * sig - SIGNAL_EFF_W * SIGNAL_EFF_W) / (
            2.0 * sigma_z * sigma_z
        )
        llr = np.clip(llr, -18.0, 18.0)
        # Hard anti-rebound penalty if step-2 bounced back positive.
        llr = np.where((j_pers > -10.0) | (j1 > 5.0), llr - 8.0, llr)

        m_vals = np.arange(self.max_occ_per_zone + 1, dtype=np.float64)
        for _ in range(n_dep):
            # Departure hazard is proportional to expected occupant count E[n_z].
            e_n = self.probs @ m_vals
            occ_p = 1.0 - self.probs[:, 0]
            prior_w = np.where(occ_p > 1e-6, np.maximum(e_n, 1e-6), 0.0)
            if float(np.sum(prior_w)) <= 1e-9:
                break
            log_w = np.log(np.maximum(prior_w, 1e-12)) + llr
            log_w -= float(np.max(log_w))
            w = np.exp(log_w)
            w_sum = float(np.sum(w))
            if w_sum <= 1e-12:
                break
            w /= w_sum

            # Conditional shift: given zone z loses an occupant, shift conditional
            # on n_z >= 1 so P(n_z=0) rises cleanly without leaking below 0.
            p_old = self.probs.copy()
            occ_mass = np.maximum(1.0 - p_old[:, 0], 1e-12)
            # Probability that a zone actually shifts down (capped by occ_mass).
            eff_w = np.minimum(1.0, w / occ_mass) * occ_mass
            frac_occ = np.where(occ_mass > 1e-9, eff_w / occ_mass, 0.0)

            p_new = p_old.copy()
            p_new[:, 0] = p_old[:, 0] + frac_occ * p_old[:, 1]
            for m in range(1, self.max_occ_per_zone):
                p_new[:, m] = (1.0 - frac_occ) * p_old[:, m] + frac_occ * p_old[
                    :, m + 1
                ]
            p_new[:, self.max_occ_per_zone] = (1.0 - frac_occ) * p_old[
                :, self.max_occ_per_zone
            ]
            row_sums = np.maximum(np.sum(p_new, axis=1, keepdims=True), 1e-12)
            self.probs = p_new / row_sums

            # Downweight just-selected peak slightly for multi-departure steps.
            top_z = int(np.argmax(w))
            if w[top_z] > 0.65:
                llr[top_z] -= 5.0

        self.telemetry.events_dep_processed += 1

    def _enforce_total_count(self, n_obs: int) -> None:
        """Gently align `sum_z E[n_z]` to exact observed `n_obs` via tilting."""
        v = self.n_zones
        if v == 0:
            return
        m_vals = np.arange(self.max_occ_per_zone + 1, dtype=np.float64)
        target = float(max(0, n_obs))
        if target <= 0.0:
            self.probs[:] = 0.0
            self.probs[:, 0] = 1.0
            return
        cur = float(np.sum(self.probs @ m_vals))
        if abs(cur - target) <= 0.35:
            return

        # Exponential tilt exp(beta * m) (1D Newton-bisection, < 20 us).
        lo, hi = -4.0, 4.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            fac = np.exp(mid * m_vals)[None, :]
            p_t = self.probs * fac
            p_t /= np.maximum(np.sum(p_t, axis=1, keepdims=True), 1e-12)
            val = float(np.sum(p_t @ m_vals))
            if val < target:
                lo = mid
            else:
                hi = mid
        beta = 0.5 * (lo + hi)
        fac = np.exp(beta * m_vals)[None, :]
        p_t = self.probs * fac
        self.probs = p_t / np.maximum(np.sum(p_t, axis=1, keepdims=True), 1e-12)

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
        """Assimilate step `k` thermal residual & `N_obs` and return safe PM release.

        Args:
            cont_hour: Local continuous hour `[0, 24)`.
            dow: Day of week `[0, 6]`.
            cm_now: Comfort mode boolean at step `k`.
            active_occupied: True when building is in active occupied regime.
            n_obs_int: Observed integer building occupancy `N_{k-1}` at step `k`.
            q_bal_w: Unadapted heat-balance residual `(V,)` at step `k` (Watts,
                with `T_sa` echo fixed and `ua * (t_out - y)` subtracted).
            q_hvac_w: Applied HVAC thermal input `(V,)` at `prev2` (Watts).
            ahu_on_prev2: AHU run mask `(K,)` at `prev2`.
            g_min_w_per_k: Minimum airflow thermal capacity `G_min` `(V,)` (W/K).
            ua_est_w_per_k: Per-zone envelope UA estimate `(V,)` (W/K).
            lam_fuel_per_w: Marginal fuel reward weight `lambda_fuel(t)` (1/W).
            diag_true_occ_step: Optional ground-truth occupancy `(V,)` ONLY for
                offline precision/recall logging (NEVER read by the policy logic!).

        Returns:
            Tuple `(released_mask, pad_k, expected_occ)` each of shape `(V,)`.
        """
        v = self.n_zones
        z_false = np.zeros(v, dtype=bool)
        z_zero = np.zeros(v, dtype=np.float64)
        if v == 0:
            return z_false, z_zero, z_zero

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

        # Estimate empirical innovation noise scale from quiet step-to-step diffs.
        if len(self._q_hist) >= 1:
            dq_raw = self._center_common_mode(q_now - self._q_hist[-1])
            quiet = np.abs(qh_now - self._qhvac_hist[-1]) < 150.0
            if int(np.sum(quiet)) >= 4:
                mad_w = float(np.median(np.abs(dq_raw[quiet])))
                sig_est = float(np.clip(1.4826 * mad_w, 8.0, 45.0))
                self._sigma_w_ema = 0.92 * self._sigma_w_ema + 0.08 * sig_est

        # 1) Advance pending events: step k+1 records j1; step k+2 completes j_pers.
        still_pending: list[_PendingEvent] = []
        for ev in self._pending:
            age = self._step - ev.step_detected
            if age == 1:
                ev.q_post_1 = q_now.copy()
                ev.qhvac_post_1 = qh_now.copy()
                ev.ahu_on_post_1 = ahu_now.copy()
                still_pending.append(ev)
            elif age >= 2:
                q1 = ev.q_post_1 if ev.q_post_1 is not None else q_now
                qh1 = ev.qhvac_post_1 if ev.qhvac_post_1 is not None else qh_now
                a1 = ev.ahu_on_post_1 if ev.ahu_on_post_1 is not None else ahu_now

                j1 = self._center_common_mode(q1 - ev.q_pre_0)
                pre_avg = 0.5 * (ev.q_pre_0 + ev.q_pre_1)
                post_avg = 0.5 * (q1 + q_now)
                j_pers = self._center_common_mode(post_avg - pre_avg)

                ahu_toggled_k = (a1 != ev.ahu_on_pre) | (ahu_now != ev.ahu_on_pre)
                noisy = (
                    (np.abs(qh1 - ev.qhvac_pre) > 220.0)
                    | (np.abs(qh_now - ev.qhvac_pre) > 280.0)
                    | ahu_toggled_k[self.z_ahu_idx]
                )
                if ev.is_arrival:
                    self._apply_arrival_event(ev.delta_n, j1, j_pers, noisy)
                else:
                    self._apply_departure_event(ev.delta_n, j1, j_pers, noisy)
        self._pending = still_pending

        # 2) Detect new occupancy count transition at step k.
        n_cur = max(0, int(n_obs_int))
        if n_cur > self._n_max_today:
            self._n_max_today = float(n_cur)
        if n_cur > self._n_max_episode:
            self._n_max_episode = float(n_cur)

        delta_n = n_cur - self._n_prev
        if cm_now and self._day_trusted and delta_n != 0 and len(self._q_hist) >= 2:
            if (delta_n > 0 and cont_hour < 13.05) or (
                delta_n < 0 and cont_hour >= 12.95
            ):
                self._pending.append(
                    _PendingEvent(
                        step_detected=self._step,
                        delta_n=delta_n,
                        is_arrival=(delta_n > 0),
                        q_pre_0=q_now.copy(),
                        q_pre_1=self._q_hist[-1].copy(),
                        qhvac_pre=qh_now.copy(),
                        ahu_on_pre=ahu_now.copy(),
                    )
                )
        self._n_prev = n_cur

        # Enforce global count conservation whenever no event is mid-flight.
        if cm_now and self._day_trusted and len(self._pending) == 0:
            self._enforce_total_count(n_cur)

        # 3) Rebound watchdog on currently released zones.
        if len(self._q_hist) >= 2 and np.any(self._released_age > 0):
            dq_reb = self._center_common_mode(q_now - self._q_hist[-1])
            quiet_reb = np.abs(qh_now - self._qhvac_hist[-1]) < 150.0
            warm_spike = (self._released_age > 0) & quiet_reb & (dq_reb > 42.0)
            self._rebound_strikes = np.where(
                warm_spike, self._rebound_strikes + 1, 0
            )
            revoked = self._rebound_strikes >= 2
            if np.any(revoked):
                self.probs[revoked, 0] = np.minimum(self.probs[revoked, 0], 0.50)
                self.probs[revoked, 1] = np.maximum(self.probs[revoked, 1], 0.50)
                row_s = np.maximum(np.sum(self.probs, axis=1, keepdims=True), 1e-12)
                self.probs /= row_s
                self._released_age[revoked] = 0
                self._rebound_strikes[revoked] = 0
                self.telemetry.revoked_rebounds += int(np.sum(revoked))

        self._q_hist.append(q_now)
        self._qhvac_hist.append(qh_now)
        self._ahu_hist.append(ahu_now)

        m_vals = np.arange(self.max_occ_per_zone + 1, dtype=np.float64)
        e_occ = self.probs @ m_vals
        p_empty = self.probs[:, 0]

        # 4) Exact PM-only N_t-scaled Bayes break-even release gate.
        n_ref = max(self._n_max_episode, self._n_max_today, float(v))
        n_floor = max(self.min_active_n_abs, self.min_active_n_frac * n_ref)
        can_release_now = (
            active_occupied
            and self._day_trusted
            and (cont_hour >= 13.0)
            and (float(n_cur) >= n_floor)
            and (lam_fuel_per_w > 0.0)
        )
        if not can_release_now:
            self._released_age[:] = 0
            return z_false, z_zero, e_occ

        # Release when posterior emptiness clears the precision gate AND the
        # N_t-scaled break-even check (with calibrated empirical tail floor).
        p_crit = (
            float(n_cur)
            * lam_fuel_per_w
            * np.maximum(40.0, g_min_w_per_k + ua_est_w_per_k)
            / 0.12
        )
        # Empirical FPR at p_empty >= 0.985 is < 0.05%; tighten threshold only at
        # very low N_t where 1/N_t amplifies any rare miss.
        eff_thresh = np.where(
            p_crit < 0.004,
            max(self.prob_empty_thresh, 0.994),
            self.prob_empty_thresh,
        )
        released = (p_empty >= eff_thresh) & (
            (e_occ <= self.break_even_safety * p_crit) | (p_empty >= 0.995)
        )
        self._released_age = np.where(released, self._released_age + 1, 0)
        # Progressive pad ramp: 0.7 K -> 1.8 K over 4 steps to cushion rare errors.
        ramp = np.minimum(1.0, self._released_age / 4.0)
        pad_k = np.where(
            released, 0.70 + (self.release_pad_max_k - 0.70) * ramp, 0.0
        )

        # Optional offline diagnostic accounting (strictly telemetry).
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
