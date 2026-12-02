"""Family A: Physics-statistical 2-box forcing pattern scaling + memmap-friendly synoptic resampling."""

from __future__ import annotations

from typing import Mapping

import numba as nb
import numpy as np

from climx_emu.io import (
    KG_M2_S_TO_MM_DAY,
    TARGET_VARS,
    enforce_physical_invariants,
)


@nb.njit(parallel=True, cache=True)
def _calibrate_precip_month_numba(
    blk: np.ndarray,
    iw_ratio: np.ndarray,
    pw_tgt: np.ndarray,
    iw_tgt: np.ndarray,
) -> np.ndarray:
    """
    Fast Numba wet-day intensity + frequency calibration on (n_days, nlat, nlon):
      1. Scale wet days (>= 1.0 mm/day) by iw_ratio first.
      2. Compare actual wet fraction cur_pw against target pw_tgt, then drop weakest
         wet days (< 1.0) or promote strongest dry/drizzle days (>= 1.0) cleanly.
    """
    n_m, nlat, nlon = blk.shape
    out = blk.copy()
    npix = nlat * nlon
    for p in nb.prange(npix):
        ilat = p // nlon
        ilon = p % nlon
        ratio = float(iw_ratio[ilat, ilon])
        tgt_p = float(pw_tgt[ilat, ilon])
        tgt_i = float(iw_tgt[ilat, ilon])

        wet_cnt = 0
        for d in range(n_m):
            v = out[d, ilat, ilon]
            if v >= 1.0:
                v_scaled = v * np.float32(ratio)
                out[d, ilat, ilon] = v_scaled
                if v_scaled >= 1.0:
                    wet_cnt += 1

        cur_p = float(wet_cnt) / float(n_m)
        dp = tgt_p - cur_p

        if dp < -0.01 and wet_cnt > 0:
            n_drop = int(round(-dp * n_m))
            if n_drop > 0:
                wet_vals = np.empty(wet_cnt, dtype=np.float32)
                wet_pos = np.empty(wet_cnt, dtype=np.int32)
                k = 0
                for d in range(n_m):
                    v = out[d, ilat, ilon]
                    if v >= 1.0:
                        wet_vals[k] = v
                        wet_pos[k] = d
                        k += 1
                order = np.argsort(wet_vals)
                lim = n_drop if n_drop < wet_cnt else wet_cnt
                for i in range(lim):
                    pos = wet_pos[order[i]]
                    v_drop = out[pos, ilat, ilon] * np.float32(0.4)
                    out[pos, ilat, ilon] = v_drop if v_drop < 0.95 else np.float32(0.95)
        elif dp > 0.01:
            n_add = int(round(dp * n_m))
            dry_cnt = n_m - wet_cnt
            if n_add > 0 and dry_cnt > 0:
                dry_vals = np.empty(dry_cnt, dtype=np.float32)
                dry_pos = np.empty(dry_cnt, dtype=np.int32)
                k = 0
                for d in range(n_m):
                    v = out[d, ilat, ilon]
                    if v < 1.0:
                        dry_vals[k] = -v
                        dry_pos[k] = d
                        k += 1
                order = np.argsort(dry_vals)
                lim = n_add if n_add < dry_cnt else dry_cnt
                promo = np.float32(min(max(1.1, tgt_i * 0.35), 2.5))
                for i in range(lim):
                    pos = dry_pos[order[i]]
                    if out[pos, ilat, ilon] < promo:
                        out[pos, ilat, ilon] = promo
    return out


class FamilyAPatternAnalogEmulator:
    """
    Memory-safe daily-field stochastic emulator combining:
      1. Ridge pattern scaling of monthly mean & daily spread (plus wet-day frequency/intensity
         for precipitation) against 2-box GHG radiative forcing and smooth aerosol proxies.
      2. Coherent full-year synoptic weather resampling using lightweight memmap/dict year pointers
         so full 192x288 fitting and generation stay < 3 GB RAM.
    """

    def __init__(self, ridge_alpha: float = 5.0, pool_min_year: int = 1950) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.pool_min_year = int(pool_min_year)

        self.coef_mean: dict[str, np.ndarray] = {}
        self.coef_logstd: dict[str, np.ndarray] = {}
        self.coef_pwet: np.ndarray | None = None
        self.coef_iwet: np.ndarray | None = None

        # Lightweight pool pointers: {"sc": str, "t0": int, "t1": int, "months": np.ndarray}
        self.pool_refs: list[dict] = []
        self.pool_mu: dict[str, np.ndarray] = {}
        self.pool_sd: dict[str, np.ndarray] = {}
        self.pool_pwet: np.ndarray | None = None
        self.pool_iwet: np.ndarray | None = None
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None

    @staticmethod
    def _build_year_features(rf: dict[str, np.ndarray]) -> np.ndarray:
        """Build global forcing feature matrix (n_years, n_feat) with smooth aerosol scaling."""
        feats = [
            rf["f_fast_4yr"],
            rf["f_slow_60yr"],
            rf["df_dt"],
        ]
        for av in ("SO2", "BC_AX", "OM_NI"):
            gm = rf[f"{av}_gm"]
            feats.append(np.sign(gm) * np.log10(1.0 + np.abs(gm) / 1e10))
        return np.column_stack(feats).astype(np.float64)

    def _fit_ridge(self, X_std: np.ndarray, Y: np.ndarray) -> np.ndarray:
        n_feat = X_std.shape[1]
        A = np.column_stack([np.ones(X_std.shape[0], dtype=np.float64), X_std])
        reg = self.ridge_alpha * np.eye(n_feat + 1, dtype=np.float64)
        reg[0, 0] = 0.0
        XtX = A.T @ A + reg
        XtY = A.T @ Y.reshape(Y.shape[0], -1)
        W = np.linalg.solve(XtX, XtY)
        return W.reshape(n_feat + 1, Y.shape[1], Y.shape[2])

    @staticmethod
    def _predict_ridge(X_std: np.ndarray, W: np.ndarray) -> np.ndarray:
        A = np.column_stack([np.ones(X_std.shape[0], dtype=np.float64), X_std])
        nlat, nlon = W.shape[1], W.shape[2]
        out = A @ W.reshape(W.shape[0], nlat * nlon)
        return out.reshape(X_std.shape[0], nlat, nlon)

    @staticmethod
    def _compute_stats_from_daily(sc: dict) -> dict[str, np.ndarray]:
        years_d = sc["years"]
        months_d = sc["months"]
        rf_years = sc["rf_years"]
        first_arr = next(iter(sc["daily"].values()))
        _, nlat, nlon = first_arr.shape
        n_years = len(rf_years)
        stats: dict[str, np.ndarray] = {"years": rf_years}
        cont_vars = ("tas", "tasmax", "tasmin", "huss", "psl", "sfcWind")

        for v in cont_vars:
            arr = sc["daily"][v]
            if v == "huss":
                arr = np.log10(np.maximum(arr, 1e-8))
            mu = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
            ls = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
            for yi, yr in enumerate(rf_years):
                ymask = years_d == yr
                blk_y = arr[ymask]
                m_y = months_d[ymask]
                for m_idx in range(12):
                    sub = blk_y[m_y == (m_idx + 1)]
                    mu[yi, m_idx] = sub.mean(axis=0)
                    ls[yi, m_idx] = np.log(np.maximum(sub.std(axis=0), 1e-4))
            stats[f"{v}_mean"] = mu
            stats[f"{v}_logstd"] = ls

        pr_mm = sc["daily"]["pr"] * KG_M2_S_TO_MM_DAY
        pwet = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
        iwet = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
        for yi, yr in enumerate(rf_years):
            ymask = years_d == yr
            blk_y = pr_mm[ymask]
            m_y = months_d[ymask]
            for m_idx in range(12):
                sub = blk_y[m_y == (m_idx + 1)]
                wet = sub >= 1.0
                pwet[yi, m_idx] = wet.mean(axis=0)
                w_sum = np.where(wet, sub, 0.0).sum(axis=0)
                w_cnt = wet.sum(axis=0)
                imean = np.where(w_cnt > 0, w_sum / np.maximum(w_cnt, 1), 1.0)
                iwet[yi, m_idx] = np.log(np.maximum(imean, 0.5))
        stats["pr_pwet"] = pwet
        stats["pr_logiwet"] = iwet
        return stats

    def fit(self, train_scenarios: list[dict]) -> "FamilyAPatternAnalogEmulator":
        """
        Fit pattern scaling on `train_scenarios` (hist + 2 training SSPs).
        Each dict can supply precomputed `"monthly_stats"` (for memmap full-grid) OR `"daily"`.
        """
        raw_feats = [self._build_year_features(sc["rf"]) for sc in train_scenarios]
        F_all = np.vstack(raw_feats)
        self.feat_mean = F_all.mean(axis=0)
        self.feat_std = np.maximum(F_all.std(axis=0), 1e-8)
        X_list = [(f - self.feat_mean) / self.feat_std for f in raw_feats]
        X_all = np.vstack(X_list)

        stats_list = [
            sc["monthly_stats"] if "monthly_stats" in sc else self._compute_stats_from_daily(sc)
            for sc in train_scenarios
        ]

        cont_vars = ("tas", "tasmax", "tasmin", "huss", "psl", "sfcWind")
        _, _, nlat, nlon = stats_list[0]["tas_mean"].shape
        for v in cont_vars:
            self.coef_mean[v] = np.empty((12, X_all.shape[1] + 1, nlat, nlon), dtype=np.float64)
            self.coef_logstd[v] = np.empty((12, X_all.shape[1] + 1, nlat, nlon), dtype=np.float64)
        self.coef_pwet = np.empty((12, X_all.shape[1] + 1, nlat, nlon), dtype=np.float64)
        self.coef_iwet = np.empty((12, X_all.shape[1] + 1, nlat, nlon), dtype=np.float64)

        for m_idx in range(12):
            for v in cont_vars:
                Y_mu = np.concatenate([st[f"{v}_mean"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
                Y_ls = np.concatenate([st[f"{v}_logstd"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
                self.coef_mean[v][m_idx] = self._fit_ridge(X_all, Y_mu)
                self.coef_logstd[v][m_idx] = self._fit_ridge(X_all, Y_ls)
            Y_pw = np.concatenate([st["pr_pwet"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
            Y_iw = np.concatenate([st["pr_logiwet"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
            self.coef_pwet[m_idx] = self._fit_ridge(X_all, Y_pw)
            self.coef_iwet[m_idx] = self._fit_ridge(X_all, Y_iw)

        # Store lightweight pool pointers (no 182 GB copy of daily arrays!)
        self.pool_refs = []
        pool_mu_list: dict[str, list[np.ndarray]] = {v: [] for v in cont_vars}
        pool_sd_list: dict[str, list[np.ndarray]] = {v: [] for v in cont_vars}
        pool_pw_list = []
        pool_iw_list = []

        for si, sc in enumerate(train_scenarios):
            rf_years = sc["rf_years"]
            X_sc = X_list[si]
            mu_hat = {
                v: np.stack([self._predict_ridge(X_sc, self.coef_mean[v][m]) for m in range(12)], axis=1)
                for v in cont_vars
            }
            sd_hat = {
                v: np.stack([np.exp(self._predict_ridge(X_sc, self.coef_logstd[v][m])) for m in range(12)], axis=1)
                for v in cont_vars
            }
            pw_hat = np.clip(
                np.stack([self._predict_ridge(X_sc, self.coef_pwet[m]) for m in range(12)], axis=1), 0.0, 1.0
            )
            iw_hat = np.exp(np.stack([self._predict_ridge(X_sc, self.coef_iwet[m]) for m in range(12)], axis=1))

            years_d = sc["years"]
            months_d = sc["months"]
            for yi, yr in enumerate(rf_years):
                if int(yr) < self.pool_min_year:
                    continue
                idxs = np.where(years_d == yr)[0]
                if len(idxs) < 364:
                    continue
                t0 = int(idxs[0])
                t1 = int(idxs[-1]) + 1
                self.pool_refs.append(
                    {
                        "sc": sc["name"],
                        "t0": t0,
                        "t1": t1,
                        "months": months_d[t0:t1],
                    }
                )
                for v in cont_vars:
                    pool_mu_list[v].append(mu_hat[v][yi].astype(np.float32))
                    pool_sd_list[v].append(sd_hat[v][yi].astype(np.float32))
                pool_pw_list.append(pw_hat[yi].astype(np.float32))
                pool_iw_list.append(iw_hat[yi].astype(np.float32))

        for v in cont_vars:
            self.pool_mu[v] = np.stack(pool_mu_list[v], axis=0)
            self.pool_sd[v] = np.stack(pool_sd_list[v], axis=0)
        self.pool_pwet = np.stack(pool_pw_list, axis=0)
        self.pool_iwet = np.stack(pool_iw_list, axis=0)
        return self

    def generate_realization(
        self,
        rf: dict[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        seed: int,
    ) -> dict[str, np.ndarray]:
        """
        Generate one coherent 86-year daily realization (7 vars) reading sampled template
        years on-the-fly from `daily_sources[sc_name][var]` (memmap or ndarray).
        """
        assert self.feat_mean is not None and self.feat_std is not None
        assert self.coef_pwet is not None and self.coef_iwet is not None
        assert self.pool_pwet is not None and self.pool_iwet is not None

        rng = np.random.default_rng(seed)
        X_raw = self._build_year_features(rf)
        X_std = (X_raw - self.feat_mean) / self.feat_std

        n_years = len(rf_years)
        n_pool = len(self.pool_refs)
        T = len(years_d)
        first_coef = next(iter(self.coef_mean.values()))
        _, _, nlat, nlon = first_coef.shape

        cont_vars = ("tas", "tasmax", "tasmin", "huss", "psl", "sfcWind")
        mu_tgt = {
            v: np.stack([self._predict_ridge(X_std, self.coef_mean[v][m]) for m in range(12)], axis=1)
            for v in cont_vars
        }
        sd_tgt = {
            v: np.stack([np.exp(self._predict_ridge(X_std, self.coef_logstd[v][m])) for m in range(12)], axis=1)
            for v in cont_vars
        }
        pw_tgt = np.clip(
            np.stack([self._predict_ridge(X_std, self.coef_pwet[m]) for m in range(12)], axis=1), 0.0, 1.0
        )
        iw_tgt = np.exp(np.stack([self._predict_ridge(X_std, self.coef_iwet[m]) for m in range(12)], axis=1))

        out = {v: np.empty((T, nlat, nlon), dtype=np.float32) for v in TARGET_VARS}
        chosen_pool = rng.integers(0, n_pool, size=n_years)

        for yi, yr in enumerate(rf_years):
            pidx = int(chosen_pool[yi])
            pref = self.pool_refs[pidx]
            sc_name = pref["sc"]
            t0, t1 = pref["t0"], pref["t1"]
            ymask = years_d == yr
            y_idx = np.where(ymask)[0]
            nd = len(y_idx)
            m_yr = months_d[y_idx]
            tmpl_m = pref["months"]

            for v in cont_vars:
                raw_tmpl = np.asarray(daily_sources[sc_name][v][t0:t1], dtype=np.float32)
                if raw_tmpl.shape[0] < nd:
                    raw_tmpl = np.concatenate([raw_tmpl, raw_tmpl[-1:]], axis=0)
                else:
                    raw_tmpl = raw_tmpl[:nd]
                if v == "huss":
                    raw_tmpl = np.log10(np.maximum(raw_tmpl, 1e-8))

                pred_y = np.empty((nd, nlat, nlon), dtype=np.float32)
                for m_idx in range(12):
                    mm = m_yr == (m_idx + 1)
                    if np.any(mm):
                        sd_p = np.maximum(self.pool_sd[v][pidx, m_idx], 1e-4)
                        sd_scale = np.clip(sd_tgt[v][yi, m_idx] / sd_p, 0.5, 2.0)
                        z = (raw_tmpl[mm] - self.pool_mu[v][pidx, m_idx]) / sd_p
                        val = mu_tgt[v][yi, m_idx] + (sd_p * sd_scale) * z
                        if v == "huss":
                            val = np.power(10.0, np.clip(val, -8.0, -1.0))
                        pred_y[mm] = val.astype(np.float32)
                out[v][y_idx] = pred_y

            pr_tmpl = np.asarray(daily_sources[sc_name]["pr"][t0:t1], dtype=np.float32) * np.float32(KG_M2_S_TO_MM_DAY)
            if pr_tmpl.shape[0] < nd:
                pr_tmpl = np.concatenate([pr_tmpl, pr_tmpl[-1:]], axis=0)
            else:
                pr_tmpl = pr_tmpl[:nd]

            pr_out = np.empty_like(pr_tmpl, dtype=np.float32)
            for m_idx in range(12):
                mm = m_yr == (m_idx + 1)
                if not np.any(mm):
                    continue
                blk = pr_tmpl[mm]
                iw_ratio = np.clip(iw_tgt[yi, m_idx] / np.maximum(self.pool_iwet[pidx, m_idx], 0.5), 0.5, 2.0)
                pr_out[mm] = _calibrate_precip_month_numba(
                    blk, iw_ratio, pw_tgt[yi, m_idx], iw_tgt[yi, m_idx]
                )
            out["pr"][y_idx] = pr_out / np.float32(KG_M2_S_TO_MM_DAY)

        return enforce_physical_invariants(out)
