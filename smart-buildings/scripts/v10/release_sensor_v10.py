"""Fix B: ask for both departures before releasing a two-person room.

ADAPTED FILE (Apache-2.0 Section 4(b)). `_wb_update` is copied from
`src/sb_ctrl_v9/release_sensor_v9.py`, itself adapted from the public notebooks
credited there and in `NOTICE_V10_APACHE_2_0.txt`. One line differs: the fixed 0.5
departure threshold became `_departure_needed()`. Everything else here is new.
"""

from __future__ import annotations

import math

import numpy as np

from sb_ctrl_v9.release_sensor_v9 import (
    ReleaseSensorV9,
    SensorOptColdV4,
    SensorOptWarmV4,
    _census_vacancy_fast,
    _move_posterior_dp,
)


class BothDeparturesMixin:
    """Scale the departure evidence to the people expected in each room."""

    wb_expected: np.ndarray | None = None

    def _wb_reset_day(self):
        """Forget yesterday's expected head-count."""
        super()._wb_reset_day()
        self.wb_expected = None

    def _wb_apply_close_blend(self):
        """Record the expected people per room when arrivals close."""
        super()._wb_apply_close_blend()
        self.wb_expected = self.wb_p @ np.arange(self.wb_p.shape[1], dtype=np.float64)

    def _departure_needed(self) -> np.ndarray | float:
        """Departures (people) needed before a room may count as empty.

        Returns:
            0.5 unless more people than rooms have been seen, else
            `clip(expected people - 0.5, 0.5, 1.5)` per room.
        """
        if self.wb_expected is None or self.wb_peak <= self.nz + 1e-6:
            return 0.5
        return np.clip(self.wb_expected - 0.5, 0.5, 1.5)

    def _wb_update(self, obs, hour: float):
        if not self.WB_EXACT_DP:
            return super()._wb_update(obs, hour)
        if not self.WB_ENABLED or self.wb_dead or self.count_col is None:
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return
        decoded = self._decode_count(obs)
        if decoded is None:
            self.wb_dead = True
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return
        n = int(round(decoded))
        p1, p2 = self.wb_c1, self.wb_c2
        self.wb_c2, self.wb_c1 = p1, n

        if self.wb_fresh:
            if self.wb_peak > 0.0:
                self.wb_cap_known = max(1, int(math.ceil(self.wb_peak / max(1, self.nz) - 1e-9)))
            self._wb_reset_day()
            self.wb_fresh = False

        if self.innovation is None or self.sensitivity is None:
            self.wb_prev[:] = 0.0
            signal = None
        else:
            sens = np.where(np.abs(self.sensitivity) > 1e-12, self.sensitivity, np.nan)
            raw = np.nan_to_num(self.innovation / (self.PERSON_W * sens), nan=0.0)
            level = raw - np.median(raw)
            for group in self.members:
                if group.size >= 4:
                    level[group] = raw[group] - np.median(raw[group])
            mode_changed = len(self.applied) >= 3 and self.applied[-3][3] != self.applied[-2][3]
            signal = level if mode_changed else (level - (1.0 - self.DISTURBANCE_RATE) * self.wb_prev)
            self.wb_prev = level

        if p1 is None:
            return
        if n == 0 and p1 == 0:
            self.wb_fresh = True
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return
        if n > 0:
            self.wb_daysteps += 1
        self.wb_peak = max(self.wb_peak, float(p1), float(n))
        self.wb_day_peak = max(self.wb_day_peak, float(p1))

        if self.wb_cap_known is None:
            c_req = int(math.ceil(self.wb_peak / max(1, self.nz) - 1e-9))
            if c_req > self.wb_C:
                self._wb_ensure_C(c_req)
            elif self.WB_INFER_C1_DAY1 and hour >= self.WB_ARR_END_HOUR and self.nz >= 12 and self.wb_day_peak > 0 and self.wb_peak <= self.nz:
                self.wb_cap_known = 1
                self._wb_ensure_C(1)
        elif self.wb_peak > self.wb_cap_known * self.nz + 1e-6:
            self.wb_cap_known = int(math.ceil(self.wb_peak / max(1, self.nz) - 1e-9))
            self._wb_ensure_C(self.wb_cap_known)

        change = (p1 - p2) if p2 is not None else 0
        calibrated = len(self.wb_samples) >= int(self.WB_MIN_SAMPLES)
        scale = float(np.median(self.wb_samples)) if calibrated else 1.0

        swing_sig = np.zeros(self.nz, dtype=np.float64)
        if len(self.applied) >= 3 and (self.WB_COIL_NOISE_PER_KW > 0 or self.WB_COND_NOISE_PER_KWK > 0):
            r_cur = self.applied[-2]
            r_prv = self.applied[-3]
            d_coil_kw = np.abs(r_cur[2] - r_prv[2]) / 1000.0
            d_cond_kwk = np.abs(r_cur[0] - r_prv[0]) / 1000.0
            swing_sig = self.WB_COIL_NOISE_PER_KW * d_coil_kw + self.WB_COND_NOISE_PER_KWK * d_cond_kwk

        def learn(mask):
            if signal is None or self.wb_daysteps < self.WB_SKIP_STEPS or not calibrated:
                return
            size = np.abs(signal) / max(scale, 0.3)
            calm = mask & (swing_sig < 0.10)
            if self.WB_LEARN_SKIP_RELEASED:
                calm = calm & (self.wb_rel_cold <= 0.0) & (self.wb_rel_warm <= 0.0)
            spike = size > self.WB_OUTLIER
            self.wb_eps = np.where(calm, (1.0 - self.WB_EPS_RATE) * self.wb_eps + self.WB_EPS_RATE * spike, self.wb_eps)
            self.wb_sigma = np.where(
                calm & ~spike,
                np.sqrt((1.0 - self.WB_SIGMA_RATE) * self.wb_sigma ** 2 + self.WB_SIGMA_RATE * size ** 2),
                self.wb_sigma,
            )

        recompute_dp = False
        if change == 0:
            if n > 0:
                learn(np.ones(self.nz, dtype=bool))
        else:
            moved = int(abs(change))
            is_arr = change > 0
            if is_arr and (self.wb_leaving or hour >= self.WB_ARR_END_HOUR + 0.25):
                self.wb_bad = True
            if not is_arr:
                self.wb_leaving = True
                if not self.wb_blended:
                    self._wb_apply_close_blend()
            C = self.wb_C
            D = min(moved, C) + 1
            p = self.wb_p
            # Precompute comb(slots, d) matrix W[z, d] = sum_k p[z, k] * comb(slots(k), d)
            W = np.zeros((self.nz, D), dtype=np.float64)
            cond_k = []  # cond_k[d] has shape (Z, C+1): P(k_old = k | d_z = d)
            for d in range(D):
                ck = np.zeros_like(p)
                for k in range(C + 1):
                    slots = (C - k) if is_arr else k
                    if slots >= d:
                        ck[:, k] = p[:, k] * math.comb(slots, d)
                wd = ck.sum(axis=1)
                W[:, d] = wd
                cond_k.append(ck / np.maximum(wd[:, None], 1e-300))

            if signal is not None:
                value = (1.0 if is_arr else -1.0) * signal
                if moved == 1 and self.nz >= 3:
                    order = np.argsort(value)
                    best, second = float(value[order[-1]]), float(value[order[-2]])
                    spread = 1.4826 * float(np.median(np.abs(value)))
                    low_s, high_s = self.OCC_SIGNATURE_RANGE
                    if low_s < best < high_s and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                        self.wb_samples.append(best)
                        if len(self.wb_samples) > 400:
                            del self.wb_samples[0]

                if len(self.wb_samples) >= int(self.WB_MIN_SAMPLES):
                    calibrated = True
                    scale = float(np.median(self.wb_samples))
                    v = value / max(scale, 0.3)
                    sig = np.sqrt(np.maximum(self.wb_sigma, self.WB_SIGMA_FLOOR) ** 2 + swing_sig ** 2)
                    if is_arr:
                        sig = sig * self.WB_ARR_SIGMA_MULT
                    eps = np.clip(self.wb_eps, self.WB_EPS_FLOOR, 0.9)
                    miss = self.WB_EVENT_MISS_ARR if is_arr else self.WB_EVENT_MISS_DEP
                    if self.WB_OUTLIER_SIGMA > 0:
                        bg = eps * np.maximum(self._wbbell(v, self.WB_OUTLIER_SIGMA), 1e-4)
                    else:
                        bg = eps / self.WB_OUTLIER_WIDTH

                    # Emission likelihood E[z, d] = P(v_z | d)
                    E = np.zeros((self.nz, D), dtype=np.float64)
                    E[:, 0] = (1.0 - eps) * self._wbbell(v, sig) + bg
                    for d in range(1, D):
                        wd_sig = np.sqrt(sig ** 2 + d * (self.WB_EVENT_SIGMA ** 2))
                        clean_d = (1.0 - eps) * self._wbbell(v - float(d), wd_sig) + bg
                        E[:, d] = (1.0 - miss) * clean_d + miss * E[:, d - 1]
                    L = W * E
                    M = _move_posterior_dp(L, moved)
                    learn(M[:, 0] > 0.95)
                else:
                    # Uncalibrated: pure hypergeometric prior DP (no emission)
                    M = _move_posterior_dp(W, moved)
            else:
                M = _move_posterior_dp(W, moved)

            # Exact Bayes update: p_new[z, k'] = sum_d M[z, d] * P(k_old = k' -/+ d | d_z = d)
            p_new = np.zeros_like(p)
            for d in range(D):
                md = M[:, d:d + 1]
                ck = cond_k[d]
                if d == 0:
                    p_new += md * ck
                elif is_arr:
                    p_new[:, d:] += md * ck[:, :C + 1 - d]
                else:
                    p_new[:, :C + 1 - d] += md * ck[:, d:]
            p_new = np.maximum(p_new, 0.0)
            p_new /= np.maximum(p_new.sum(axis=1, keepdims=True), 1e-300)
            self.wb_p = p_new
            if not is_arr:
                d_idx = np.arange(D, dtype=np.float64)
                self.wb_dmass += (M * d_idx[None, :]).sum(axis=1)
                if self.WB_USE_STRICT_DET:
                    cold = self.heat_clock < self.WB_COLD_HEATING_MEM
                    thr = self.WB_STRICT_SURE_COLD if cold else self.WB_STRICT_SURE
                    if D >= 3:
                        sure2 = M[:, 2] >= thr
                        sure1 = (M[:, 1] >= thr) & ~sure2
                        self.wb_dep_lo = np.minimum(C, self.wb_dep_lo + sure1.astype(int) + 2 * sure2.astype(int))
                    elif D >= 2:
                        self.wb_dep_lo = np.minimum(C, self.wb_dep_lo + (M[:, 1] >= thr).astype(int))
            recompute_dp = True

        arr_closed = (hour >= self.WB_ARR_END_HOUR) or self.wb_leaving
        if arr_closed and not self.wb_blended:
            self._wb_apply_close_blend()
            recompute_dp = True

        if not arr_closed or self.wb_bad or not calibrated:
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return

        if recompute_dp:
            try:
                self.wb_v = _census_vacancy_fast(self.wb_p, p1)
            except Exception:
                self.wb_v = self.wb_p[:, 0].copy()

        v = self.wb_v
        p0 = self.wb_p[:, 0]
        N_ref = min(max(float(p1), 1.0), float(self.WB_N_EFF_CAP))
        rel_c = np.zeros(self.nz, dtype=np.float64)
        rel_w = np.zeros(self.nz, dtype=np.float64)

        clean_t3 = (self.wb_eps <= self.WB_MAX_EPS_T3) & (self.wb_dmass <= self.wb_C + self.WB_MAX_DMASS_EXCESS)
        clean_t12 = (self.wb_eps <= self.WB_MAX_EPS_T12) & (self.wb_dmass <= self.wb_C + self.WB_MAX_DMASS_EXCESS)
        if self.WB_REQUIRE_DMASS:
            has_dep = self.wb_dmass >= self._departure_needed()
            zero_ok = np.zeros(self.nz, dtype=bool)
            if self.WB_ALLOW_C1_ZERO_ARR and self.wb_C == 1:
                zero_ok = (v >= 0.9999) & (p0 >= 0.99) & (self.wb_eps <= 0.08) & (self.wb_sigma <= 0.14)
            elif self.WB_ALLOW_C2_ZERO_ARR and self.wb_C >= 2:
                zero_ok = (v >= 0.99999) & (p0 >= 0.995) & (self.wb_eps <= 0.05) & (self.wb_sigma <= 0.12)
            dep_ok = has_dep | zero_ok
        else:
            dep_ok = np.ones(self.nz, dtype=bool)

        if self.WB_T3_COLD > 0 or self.WB_T3_WARM > 0:
            th3 = max(self.WB_T3_V, self.WB_T3_RATIO / (self.WB_T3_RATIO + N_ref))
            m3 = (v >= th3) & (p0 >= self.WB_T3_P0) & clean_t3 & dep_ok
            rel_c = np.where(m3, np.maximum(rel_c, self.WB_T3_COLD), rel_c)
            rel_w = np.where(m3, np.maximum(rel_w, self.WB_T3_WARM), rel_w)

        if self.WB_T2_COLD > 0 or self.WB_T2_WARM > 0:
            th2 = max(self.WB_T2_V, self.WB_T2_RATIO / (self.WB_T2_RATIO + N_ref))
            m2 = (v >= th2) & (p0 >= self.WB_T2_P0) & clean_t12 & dep_ok
            rel_c = np.where(m2, np.maximum(rel_c, self.WB_T2_COLD), rel_c)
            rel_w = np.where(m2, np.maximum(rel_w, self.WB_T2_WARM), rel_w)

        if self.WB_T1_COLD > 0 or self.WB_T1_WARM > 0:
            th1 = max(self.WB_T1_V, self.WB_T1_RATIO / (self.WB_T1_RATIO + N_ref))
            m1 = (v >= th1) & (p0 >= self.WB_T1_P0) & clean_t12 & dep_ok
            rel_c = np.where(m1, np.maximum(rel_c, self.WB_T1_COLD), rel_c)
            rel_w = np.where(m1, np.maximum(rel_w, self.WB_T1_WARM), rel_w)

        if self.WB_USE_STRICT_DET and self.wb_leaving:
            ms = (self.wb_dep_lo >= self.wb_C) & (v >= self.WB_STRICT_V_MIN)
            rel_c = np.where(ms, np.maximum(rel_c, self.WB_T1_COLD), rel_c)
            rel_w = np.where(ms, np.maximum(rel_w, self.WB_T1_WARM), rel_w)

        if n > 0 and (np.all(rel_c > 0) or np.all(rel_w > 0)):
            keep = int(np.argmin(v))
            rel_c[keep] = 0.0
            rel_w[keep] = 0.0
        if self.WB_LATCH:
            rel_c = np.maximum(self.wb_rel_cold, rel_c)
            rel_w = np.maximum(self.wb_rel_warm, rel_w)
            if n > 0 and (np.all(rel_c > 0) or np.all(rel_w > 0)):
                keep = int(np.argmin(v))
                rel_c[keep] = 0.0
                rel_w[keep] = 0.0
        self.wb_rel_cold = rel_c
        self.wb_rel_warm = rel_w


class SensorColdV10(BothDeparturesMixin, SensorOptColdV4):
    """Cold-weather detector branch with the two-person rule."""


class SensorWarmV10(BothDeparturesMixin, SensorOptWarmV4):
    """Hot-weather detector branch with the two-person rule."""


class ReleaseSensorV10(ReleaseSensorV9):
    """V9's detector wrapper around the two V10 branches."""

    def _instantiate(self, target: str):
        """Build a V10 branch with exactly the settings V9 would use.

        Args:
            target: Climate branch name.

        Returns:
            `SensorWarmV10` or `SensorColdV10`.
        """
        warm = target == "warm_v10_fused"
        prefix = "warm_" if warm else "cold_"
        shared = {
            k: v
            for k, v in self._opt_params.items()
            if not k.startswith(("warm_", "cold_"))
        }
        own = {
            k[5:]: v for k, v in self._opt_params.items() if k.startswith(prefix)
        }
        branch = SensorWarmV10 if warm else SensorColdV10
        return branch(self._meta, self._spec, {**shared, **own})
