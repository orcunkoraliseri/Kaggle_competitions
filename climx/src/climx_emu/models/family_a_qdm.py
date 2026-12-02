"""Family A v1: Pure-GHG 2-box pattern scaling + DOY-deseasonalized 5-quantile QDM + spell-preserving precip."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numba as nb
import numpy as np

from climx_emu.cache_io import read_npy_time_slice
from climx_emu.io import (
    KG_M2_S_TO_MM_DAY,
    TARGET_VARS,
    enforce_physical_invariants,
)


def _load_daily_slice(src: object, t0: int, t1: int) -> np.ndarray:
    if isinstance(src, (str, Path)):
        return read_npy_time_slice(src, t0, t1)
    return np.asarray(src[t0:t1], dtype=np.float32)  # type: ignore[index]

QDM_LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)
CONT_QDM_VARS = ("tas", "tasmax", "tasmin")
CONT_LS_VARS = ("huss", "psl", "sfcWind")


def compute_smooth_doy_climatology(
    daily_hist: Mapping[str, np.ndarray],
    years_hist: np.ndarray,
    doys_hist: np.ndarray,
    *,
    base_min_year: int = 1950,
    smooth_window: int = 15,
) -> dict[str, np.ndarray]:
    """
    Compute 365-day historical DOY climatology (shape (365, nlat, nlon)) for
    continuous variables by streaming year-by-year (low RAM on 192x288 memmaps),
    smoothed circularly with `smooth_window`-day boxcar.
    """
    unique_years = np.unique(years_hist)
    sel_years = [int(y) for y in unique_years if int(y) >= base_min_year]
    if not sel_years:
        sel_years = [int(y) for y in unique_years]

    half = smooth_window // 2
    _, nlat, nlon = daily_hist["tas"].shape
    out: dict[str, np.ndarray] = {}

    for v in CONT_QDM_VARS + CONT_LS_VARS:
        doy_sum = np.zeros((365, nlat, nlon), dtype=np.float64)
        doy_cnt = np.zeros(365, dtype=np.int64)
        mm_v = daily_hist[v]
        for yr in sel_years:
            idxs = np.where(years_hist == yr)[0]
            s, e = int(idxs[0]), int(idxs[-1]) + 1
            blk = np.asarray(mm_v[s:e], dtype=np.float32)
            if v == "huss":
                blk = np.log10(np.maximum(blk, 1e-8))
            d_sub = doys_hist[s:e] - 1
            for k in range(len(d_sub)):
                doy_sum[int(d_sub[k])] += blk[k]
                doy_cnt[int(d_sub[k])] += 1

        gmean = doy_sum.sum(axis=0) / max(int(doy_cnt.sum()), 1)
        raw = np.empty((365, nlat, nlon), dtype=np.float32)
        for d in range(365):
            raw[d] = (doy_sum[d] / doy_cnt[d]).astype(np.float32) if doy_cnt[d] > 0 else gmean.astype(np.float32)

        if smooth_window > 1:
            padded = np.concatenate([raw[-half:], raw, raw[:half]], axis=0)
            csum = np.cumsum(padded, axis=0, dtype=np.float64)
            csum = np.concatenate([np.zeros((1, nlat, nlon), dtype=np.float64), csum], axis=0)
            sm = (csum[smooth_window:] - csum[:-smooth_window]) / float(smooth_window)
            out[v] = sm.astype(np.float32)
        else:
            out[v] = raw
    return out


def compute_qdm_monthly_stats(
    daily_sc: Mapping[str, np.ndarray],
    years_d: np.ndarray,
    months_d: np.ndarray,
    doys_d: np.ndarray,
    rf_years: np.ndarray,
    doy_clim: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Compute DOY-deseasonalized monthly 5-quantiles for (tas, tasmax, tasmin),
    deseasonalized monthly mean/log-std for (huss, psl, sfcWind), and
    monthly log(mean_pr) & log(p95_pr) for precipitation, streaming year-by-year.
    """
    n_years = len(rf_years)
    _, nlat, nlon = doy_clim["tas"].shape
    stats: dict[str, np.ndarray] = {"years": np.asarray(rf_years, dtype=np.int32)}

    yr_slices = []
    for yr in rf_years:
        idxs = np.where(years_d == yr)[0]
        yr_slices.append((int(idxs[0]), int(idxs[-1]) + 1))

    for v in CONT_QDM_VARS:
        mm_v = daily_sc[v]
        clim_v = doy_clim[v]
        q_out = np.empty((n_years, 12, 5, nlat, nlon), dtype=np.float32)
        for yi, (s, e) in enumerate(yr_slices):
            blk = np.asarray(mm_v[s:e], dtype=np.float32) - clim_v[doys_d[s:e] - 1]
            m_y = months_d[s:e]
            for m_idx in range(12):
                sub = blk[m_y == (m_idx + 1)]
                q_out[yi, m_idx] = np.quantile(sub, QDM_LEVELS, axis=0).astype(np.float32)
        stats[f"{v}_q5"] = q_out

    for v in CONT_LS_VARS:
        mm_v = daily_sc[v]
        clim_v = doy_clim[v]
        mu = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
        ls = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
        for yi, (s, e) in enumerate(yr_slices):
            blk = np.asarray(mm_v[s:e], dtype=np.float32)
            if v == "huss":
                blk = np.log10(np.maximum(blk, 1e-8))
            blk = blk - clim_v[doys_d[s:e] - 1]
            m_y = months_d[s:e]
            for m_idx in range(12):
                sub = blk[m_y == (m_idx + 1)]
                mu[yi, m_idx] = sub.mean(axis=0)
                ls[yi, m_idx] = np.log(np.maximum(sub.std(axis=0), 1e-4))
        stats[f"{v}_mean"] = mu
        stats[f"{v}_logstd"] = ls

    mm_pr = daily_sc["pr"]
    lmean = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
    lp95 = np.empty((n_years, 12, nlat, nlon), dtype=np.float32)
    for yi, (s, e) in enumerate(yr_slices):
        blk = np.asarray(mm_pr[s:e], dtype=np.float32) * np.float32(KG_M2_S_TO_MM_DAY)
        m_y = months_d[s:e]
        for m_idx in range(12):
            sub = blk[m_y == (m_idx + 1)]
            lmean[yi, m_idx] = np.log(np.maximum(sub.mean(axis=0), 1e-3))
            lp95[yi, m_idx] = np.log(np.maximum(np.quantile(sub, 0.95, axis=0), 1e-3))
    stats["pr_logmean"] = lmean
    stats["pr_logp95"] = lp95
    return stats


@nb.njit(parallel=True, cache=True)
def _qdm_map_month_numba(
    anom: np.ndarray,
    q_pool: np.ndarray,
    q_tgt: np.ndarray,
) -> np.ndarray:
    """
    Piecewise-linear 5-quantile Quantile Delta Mapping on deseasonalized daily anomalies:
      anom: (n_days, nlat, nlon)
      q_pool, q_tgt: (5, nlat, nlon) sorted along axis 0
    Preserves exact daily rank order and tail shifts without inflating extrapolation outside [q05, q95].
    """
    n_d, nlat, nlon = anom.shape
    out = np.empty_like(anom)
    npix = nlat * nlon
    for p in nb.prange(npix):
        ilat = p // nlon
        ilon = p % nlon
        p0 = float(q_pool[0, ilat, ilon])
        p1 = float(q_pool[1, ilat, ilon])
        p2 = float(q_pool[2, ilat, ilon])
        p3 = float(q_pool[3, ilat, ilon])
        p4 = float(q_pool[4, ilat, ilon])

        t0 = float(q_tgt[0, ilat, ilon])
        t1 = float(q_tgt[1, ilat, ilon])
        t2 = float(q_tgt[2, ilat, ilon])
        t3 = float(q_tgt[3, ilat, ilon])
        t4 = float(q_tgt[4, ilat, ilon])

        for d in range(n_d):
            x = float(anom[d, ilat, ilon])
            if x <= p0:
                # Below q05: preserve additive shift + mild bounded tail stretch
                s_lo = (t1 - t0) / max(p1 - p0, 1e-3)
                if s_lo < 0.7:
                    s_lo = 0.7
                elif s_lo > 1.4:
                    s_lo = 1.4
                y = t0 + s_lo * (x - p0)
            elif x <= p1:
                w = (x - p0) / max(p1 - p0, 1e-4)
                y = t0 + w * (t1 - t0)
            elif x <= p2:
                w = (x - p1) / max(p2 - p1, 1e-4)
                y = t1 + w * (t2 - t1)
            elif x <= p3:
                w = (x - p2) / max(p3 - p2, 1e-4)
                y = t2 + w * (t3 - t2)
            elif x <= p4:
                w = (x - p3) / max(p4 - p3, 1e-4)
                y = t3 + w * (t4 - t3)
            else:
                s_hi = (t4 - t3) / max(p4 - p3, 1e-3)
                if s_hi < 0.7:
                    s_hi = 0.7
                elif s_hi > 1.4:
                    s_hi = 1.4
                y = t4 + s_hi * (x - p4)
            out[d, ilat, ilon] = np.float32(y)
    return out


@nb.njit(parallel=True, cache=True)
def _precip_spell_preserving_numba(
    blk: np.ndarray,
    ratio_mean: np.ndarray,
    ratio_p95: np.ndarray,
    tail_mode: int,
) -> np.ndarray:
    """
    Spell-preserving multiplicative / 2-regime tail scaling on monthly precipitation (mm/day):
      tail_mode == 0 (P1): pure multiplicative scaling by ratio_mean.
      tail_mode == 1 (P2): smooth blend from ratio_mean (below p80) to ratio_p95 (heavy tail).
    Never artificially injects or deletes wet days.
    """
    n_d, nlat, nlon = blk.shape
    out = np.empty_like(blk)
    npix = nlat * nlon
    for p in nb.prange(npix):
        ilat = p // nlon
        ilon = p % nlon
        rm = float(ratio_mean[ilat, ilon])
        rp = float(ratio_p95[ilat, ilon])
        if tail_mode == 0:
            for d in range(n_d):
                out[d, ilat, ilon] = blk[d, ilat, ilon] * np.float32(rm)
        else:
            # Find 80th percentile threshold of the month's daily precip
            col = blk[:, ilat, ilon]
            q80 = float(np.percentile(col, 80.0))
            q98 = float(np.percentile(col, 98.0))
            denom = max(q98 - q80, 1.0)
            for d in range(n_d):
                v = float(col[d])
                if v <= q80 or q80 <= 0.0:
                    out[d, ilat, ilon] = np.float32(v * rm)
                else:
                    alpha = (v - q80) / denom
                    if alpha > 1.0:
                        alpha = 1.0
                    scale = rm + alpha * (rp - rm)
                    out[d, ilat, ilon] = np.float32(v * scale)
    return out


def _enforce_q5_monotonicity(q5: np.ndarray) -> np.ndarray:
    """Ensure q5 (..., 5, nlat, nlon) is non-decreasing along quantile axis -3."""
    out = q5.copy()
    for qi in range(1, 5):
        out[..., qi, :, :] = np.maximum(out[..., qi, :, :], out[..., qi - 1, :, :] + 1e-4)
    return out


class FamilyAQDMEmulator:
    """
    DOY-deseasonalized 5-quantile QDM + spell-preserving precipitation emulator
    driven cleanly by GHG radiative forcing (no corrupted SSP aerosols).
    """

    def __init__(
        self,
        ridge_alpha: float = 10.0,
        precip_mode: str = "P2",
        pool_mode: str = "all_train",
        pool_min_year: int = 1950,
        use_df_dt: bool = False,
        temp_kernel_sigma: float = 0.8,
        forcing_mode: str = "ghg4",
        sampling_mode: str = "iid",
    ) -> None:
        if forcing_mode not in {"ghg4", "ghg2", "ghg2_quad"}:
            raise ValueError(f"Unsupported forcing_mode: {forcing_mode}")
        if sampling_mode not in {"iid", "stratified"}:
            raise ValueError(f"Unsupported sampling_mode: {sampling_mode}")
        self.ridge_alpha = float(ridge_alpha)
        self.precip_mode = precip_mode
        self.pool_mode = pool_mode
        self.pool_min_year = int(pool_min_year)
        self.use_df_dt = bool(use_df_dt)
        self.temp_kernel_sigma = float(temp_kernel_sigma)
        self.forcing_mode = forcing_mode
        self.sampling_mode = sampling_mode

        self.doy_clim: dict[str, np.ndarray] = {}
        self.coef_q5: dict[str, np.ndarray] = {}  # (12, 5, F, nlat, nlon)
        self.coef_mean: dict[str, np.ndarray] = {}  # (12, F, nlat, nlon)
        self.coef_logstd: dict[str, np.ndarray] = {}
        self.coef_pr_lmean: np.ndarray | None = None
        self.coef_pr_lp95: np.ndarray | None = None

        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None

        self.pool_refs: list[dict] = []
        self.pool_f_fast: np.ndarray | None = None
        self.pool_q5: dict[str, np.ndarray] = {}
        self.pool_mu: dict[str, np.ndarray] = {}
        self.pool_sd: dict[str, np.ndarray] = {}
        self.pool_pr_mean: np.ndarray | None = None
        self.pool_pr_p95: np.ndarray | None = None

    def _build_year_features(self, rf: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.forcing_mode == "ghg2":
            cols = [rf["f_fast_4yr"], rf["f_slow_60yr"]]
        elif self.forcing_mode == "ghg2_quad":
            f_fast = np.asarray(rf["f_fast_4yr"], dtype=np.float64)
            cols = [f_fast, rf["f_slow_60yr"], f_fast ** 2]
        else:
            cols = [rf["f_fast_4yr"], rf["f_slow_60yr"], rf["f_ch4"], rf["f_n2o"]]
        if self.use_df_dt:
            cols.append(rf["df_dt"])
        return np.column_stack(cols).astype(np.float64)

    def _fit_ridge(self, X_std: np.ndarray, Y: np.ndarray) -> np.ndarray:
        n_feat = X_std.shape[1]
        A = np.column_stack([np.ones(X_std.shape[0], dtype=np.float64), X_std])
        reg = self.ridge_alpha * np.eye(n_feat + 1, dtype=np.float64)
        reg[0, 0] = 0.0
        W = np.linalg.solve(A.T @ A + reg, A.T @ Y.reshape(Y.shape[0], -1))
        return W.reshape(n_feat + 1, Y.shape[1], Y.shape[2])

    @staticmethod
    def _predict_ridge(X_std: np.ndarray, W: np.ndarray) -> np.ndarray:
        A = np.column_stack([np.ones(X_std.shape[0], dtype=np.float64), X_std])
        nlat, nlon = W.shape[1], W.shape[2]
        return (A @ W.reshape(W.shape[0], nlat * nlon)).reshape(X_std.shape[0], nlat, nlon)

    def fit(
        self,
        train_scenarios: list[dict],
        doy_clim: dict[str, np.ndarray] | None = None,
    ) -> "FamilyAQDMEmulator":
        """
        Fit strictly on `train_scenarios` (hist + 2 training SSPs in LOSO).
        If `doy_clim` is None, computes smoothed DOY climatology strictly from the `"hist"` scenario.
        """
        if doy_clim is None:
            hist_sc = [s for s in train_scenarios if s["name"] == "hist"][0]
            self.doy_clim = compute_smooth_doy_climatology(
                hist_sc["daily"], hist_sc["years"], hist_sc["doys"], base_min_year=self.pool_min_year
            )
        else:
            self.doy_clim = {k: np.asarray(v, dtype=np.float32) for k, v in doy_clim.items()}

        raw_feats = [self._build_year_features(sc["rf"]) for sc in train_scenarios]
        F_all = np.vstack(raw_feats)
        self.feat_mean = F_all.mean(axis=0)
        self.feat_std = np.maximum(F_all.std(axis=0), 1e-8)
        X_list = [(f - self.feat_mean) / self.feat_std for f in raw_feats]
        X_all = np.vstack(X_list)

        stats_list = [
            sc["qdm_stats"]
            if "qdm_stats" in sc
            else compute_qdm_monthly_stats(
                sc["daily"], sc["years"], sc["months"], sc["doys"], sc["rf_years"], self.doy_clim
            )
            for sc in train_scenarios
        ]

        _, nlat, nlon = self.doy_clim["tas"].shape
        n_fp1 = X_all.shape[1] + 1
        for v in CONT_QDM_VARS:
            self.coef_q5[v] = np.empty((12, 5, n_fp1, nlat, nlon), dtype=np.float64)
        for v in CONT_LS_VARS:
            self.coef_mean[v] = np.empty((12, n_fp1, nlat, nlon), dtype=np.float64)
            self.coef_logstd[v] = np.empty((12, n_fp1, nlat, nlon), dtype=np.float64)
        self.coef_pr_lmean = np.empty((12, n_fp1, nlat, nlon), dtype=np.float64)
        self.coef_pr_lp95 = np.empty((12, n_fp1, nlat, nlon), dtype=np.float64)

        for m_idx in range(12):
            for v in CONT_QDM_VARS:
                for qi in range(5):
                    Yq = np.concatenate([st[f"{v}_q5"][:, m_idx, qi] for st in stats_list], axis=0).astype(np.float64)
                    self.coef_q5[v][m_idx, qi] = self._fit_ridge(X_all, Yq)
            for v in CONT_LS_VARS:
                Ym = np.concatenate([st[f"{v}_mean"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
                Ys = np.concatenate([st[f"{v}_logstd"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
                self.coef_mean[v][m_idx] = self._fit_ridge(X_all, Ym)
                self.coef_logstd[v][m_idx] = self._fit_ridge(X_all, Ys)
            Ypm = np.concatenate([st["pr_logmean"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
            Ypp = np.concatenate([st["pr_logp95"][:, m_idx] for st in stats_list], axis=0).astype(np.float64)
            self.coef_pr_lmean[m_idx] = self._fit_ridge(X_all, Ypm)
            self.coef_pr_lp95[m_idx] = self._fit_ridge(X_all, Ypp)

        # Build fold-local weather pool pointers
        self.pool_refs = []
        pool_ff_list = []
        pool_q5_list: dict[str, list[np.ndarray]] = {v: [] for v in CONT_QDM_VARS}
        pool_mu_list: dict[str, list[np.ndarray]] = {v: [] for v in CONT_LS_VARS}
        pool_sd_list: dict[str, list[np.ndarray]] = {v: [] for v in CONT_LS_VARS}
        pool_pm_list = []
        pool_pp_list = []

        for si, sc in enumerate(train_scenarios):
            if self.pool_mode == "hist_only" and sc["name"] != "hist":
                continue
            rf_years = np.asarray(sc["rf_years"])
            keep_mask = rf_years >= self.pool_min_year
            if not np.any(keep_mask):
                continue
            X_sc = X_list[si][keep_mask]
            dist_sc = self.predict_distributional_params(X_sc)
            kept_years = rf_years[keep_mask]
            kept_f_fast = np.asarray(sc["rf"]["f_fast_4yr"])[keep_mask]
            years_d = sc["years"]
            months_d = sc["months"]
            doys_d = sc["doys"]

            for sub_i, yr in enumerate(kept_years):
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
                        "doys": doys_d[t0:t1],
                    }
                )
                pool_ff_list.append(float(kept_f_fast[sub_i]))
                for v in CONT_QDM_VARS:
                    pool_q5_list[v].append(dist_sc[f"{v}_q5"][sub_i])
                for v in CONT_LS_VARS:
                    pool_mu_list[v].append(dist_sc[f"{v}_mean"][sub_i])
                    pool_sd_list[v].append(dist_sc[f"{v}_sd"][sub_i])
                pool_pm_list.append(dist_sc["pr_mean"][sub_i])
                pool_pp_list.append(dist_sc["pr_p95"][sub_i])
            del dist_sc

        self.pool_f_fast = np.asarray(pool_ff_list, dtype=np.float64)
        for v in CONT_QDM_VARS:
            self.pool_q5[v] = np.stack(pool_q5_list[v], axis=0)
        for v in CONT_LS_VARS:
            self.pool_mu[v] = np.stack(pool_mu_list[v], axis=0)
            self.pool_sd[v] = np.stack(pool_sd_list[v], axis=0)
        self.pool_pr_mean = np.stack(pool_pm_list, axis=0)
        self.pool_pr_p95 = np.stack(pool_pp_list, axis=0)
        return self

    def predict_distributional_params(self, X_std: np.ndarray) -> dict[str, np.ndarray]:
        """Predict forced monthly distributional parameters for standardized forcing rows."""
        out: dict[str, np.ndarray] = {}
        for v in CONT_QDM_VARS:
            q5 = np.stack(
                [
                    np.stack([self._predict_ridge(X_std, self.coef_q5[v][m, qi]) for qi in range(5)], axis=1)
                    for m in range(12)
                ],
                axis=1,
            )  # (Y, 12, 5, nlat, nlon)
            out[f"{v}_q5"] = _enforce_q5_monotonicity(q5).astype(np.float32)
        for v in CONT_LS_VARS:
            out[f"{v}_mean"] = np.stack(
                [self._predict_ridge(X_std, self.coef_mean[v][m]) for m in range(12)], axis=1
            ).astype(np.float32)
            out[f"{v}_sd"] = np.exp(
                np.stack([self._predict_ridge(X_std, self.coef_logstd[v][m]) for m in range(12)], axis=1)
            ).astype(np.float32)
        assert self.coef_pr_lmean is not None and self.coef_pr_lp95 is not None
        out["pr_mean"] = np.exp(
            np.stack([self._predict_ridge(X_std, self.coef_pr_lmean[m]) for m in range(12)], axis=1)
        ).astype(np.float32)
        out["pr_p95"] = np.exp(
            np.stack([self._predict_ridge(X_std, self.coef_pr_lp95[m]) for m in range(12)], axis=1)
        ).astype(np.float32)
        return out

    def predict_for_forcing(self, rf: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        assert self.feat_mean is not None and self.feat_std is not None
        X_std = (self._build_year_features(rf) - self.feat_mean) / self.feat_std
        return self.predict_distributional_params(X_std)

    def _pool_weights_for_year(self, rf_tgt: Mapping[str, np.ndarray], yi: int) -> np.ndarray:
        assert self.pool_f_fast is not None
        n_pool = len(self.pool_refs)
        if self.pool_mode == "temp_weighted":
            f_tgt = np.asarray(rf_tgt["f_fast_4yr"], dtype=np.float64)
            sig2 = 2.0 * (self.temp_kernel_sigma ** 2)
            diff2 = (self.pool_f_fast - f_tgt[yi]) ** 2
            w = np.exp(-diff2 / sig2)
            w /= w.sum()
            return w
        return np.full(n_pool, 1.0 / n_pool, dtype=np.float64)

    def sample_pool_matrix(
        self,
        rf_tgt: Mapping[str, np.ndarray],
        n_years: int,
        M: int,
        seed: int,
    ) -> np.ndarray:
        """Sample an (M, n_years) matrix of weather-pool indices using iid or stratified inverse-CDF sampling."""
        rng = np.random.default_rng(seed)
        n_pool = len(self.pool_refs)
        mat = np.empty((M, n_years), dtype=np.int64)
        for yi in range(n_years):
            w = self._pool_weights_for_year(rf_tgt, yi)
            if self.sampling_mode == "stratified":
                cdf = np.cumsum(w)
                cdf[-1] = 1.0
                u = (np.arange(M, dtype=np.float64) + rng.random(M)) / float(M)
                rng.shuffle(u)
                picks = np.searchsorted(cdf, u, side="right")
                mat[:, yi] = np.clip(picks, 0, n_pool - 1)
            else:
                mat[:, yi] = rng.choice(n_pool, size=M, p=w)
        return mat

    def _resolve_chosen_pool(
        self,
        rf_tgt: Mapping[str, np.ndarray],
        n_years: int,
        seed: int,
        chosen_pool: np.ndarray | None,
    ) -> np.ndarray:
        assert self.pool_f_fast is not None and self.pool_pr_mean is not None and self.pool_pr_p95 is not None
        rng = np.random.default_rng(seed)
        n_pool = len(self.pool_refs)
        if chosen_pool is None:
            if self.pool_mode == "temp_weighted":
                out = np.empty(n_years, dtype=np.int64)
                for yi in range(n_years):
                    w = self._pool_weights_for_year(rf_tgt, yi)
                    out[yi] = int(rng.choice(n_pool, p=w))
                return out
            return rng.integers(0, n_pool, size=n_years)
        arr = np.asarray(chosen_pool, dtype=np.int64)
        if arr.shape != (n_years,):
            raise ValueError(f"chosen_pool shape {arr.shape} != ({n_years},)")
        return arr

    def _synthesize_single_year(
        self,
        yi: int,
        pidx: int,
        dist_tgt: Mapping[str, np.ndarray],
        m_yr: np.ndarray,
        d_yr: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        tail_mode: int,
    ) -> dict[str, np.ndarray]:
        """Synthesize one target year `(nd, nlat, nlon)` across all 7 TARGET_VARS and enforce physical invariants."""
        pref = self.pool_refs[pidx]
        sc_name = pref["sc"]
        t0, t1 = pref["t0"], pref["t1"]
        nd = len(m_yr)
        _, nlat, nlon = self.doy_clim["tas"].shape
        yr_out = {v: np.empty((nd, nlat, nlon), dtype=np.float32) for v in TARGET_VARS}

        # 1. DOY-deseasonalized 5-quantile QDM for tas, tasmax, tasmin
        for v in CONT_QDM_VARS:
            raw_tmpl = _load_daily_slice(daily_sources[sc_name][v], t0, t1)
            tmpl_d = pref["doys"]
            if raw_tmpl.shape[0] < nd:
                raw_tmpl = np.concatenate([raw_tmpl, raw_tmpl[-1:]], axis=0)
                tmpl_d = np.concatenate([tmpl_d, d_yr[-1:]], axis=0)
            else:
                raw_tmpl = raw_tmpl[:nd]
                tmpl_d = tmpl_d[:nd]

            anom = raw_tmpl - self.doy_clim[v][tmpl_d - 1]
            pred_anom = np.empty_like(anom, dtype=np.float32)
            for m_idx in range(12):
                mm = m_yr == (m_idx + 1)
                if np.any(mm):
                    pred_anom[mm] = _qdm_map_month_numba(
                        anom[mm],
                        self.pool_q5[v][pidx, m_idx],
                        dist_tgt[f"{v}_q5"][yi, m_idx],
                    )
            yr_out[v][:] = pred_anom + self.doy_clim[v][d_yr - 1]

        # 2. DOY-deseasonalized location-scale for huss, psl, sfcWind
        for v in CONT_LS_VARS:
            raw_tmpl = _load_daily_slice(daily_sources[sc_name][v], t0, t1)
            tmpl_d = pref["doys"]
            if raw_tmpl.shape[0] < nd:
                raw_tmpl = np.concatenate([raw_tmpl, raw_tmpl[-1:]], axis=0)
                tmpl_d = np.concatenate([tmpl_d, d_yr[-1:]], axis=0)
            else:
                raw_tmpl = raw_tmpl[:nd]
                tmpl_d = tmpl_d[:nd]
            if v == "huss":
                raw_tmpl = np.log10(np.maximum(raw_tmpl, 1e-8))

            anom = raw_tmpl - self.doy_clim[v][tmpl_d - 1]
            pred_anom = np.empty_like(anom, dtype=np.float32)
            for m_idx in range(12):
                mm = m_yr == (m_idx + 1)
                if np.any(mm):
                    sd_p = np.maximum(self.pool_sd[v][pidx, m_idx], 1e-4)
                    sd_scale = np.clip(dist_tgt[f"{v}_sd"][yi, m_idx] / sd_p, 0.5, 2.0)
                    z = (anom[mm] - self.pool_mu[v][pidx, m_idx]) / sd_p
                    pred_anom[mm] = dist_tgt[f"{v}_mean"][yi, m_idx] + (sd_p * sd_scale) * z
            val = pred_anom + self.doy_clim[v][d_yr - 1]
            if v == "huss":
                val = np.power(10.0, np.clip(val, -8.0, -1.0))
            yr_out[v][:] = val.astype(np.float32)

        # 3. Spell-preserving multiplicative / tail precipitation scaling
        pr_tmpl = _load_daily_slice(daily_sources[sc_name]["pr"], t0, t1) * np.float32(KG_M2_S_TO_MM_DAY)
        if pr_tmpl.shape[0] < nd:
            pr_tmpl = np.concatenate([pr_tmpl, pr_tmpl[-1:]], axis=0)
        else:
            pr_tmpl = pr_tmpl[:nd]

        pr_out = np.empty_like(pr_tmpl, dtype=np.float32)
        for m_idx in range(12):
            mm = m_yr == (m_idx + 1)
            if np.any(mm):
                rm = np.clip(
                    dist_tgt["pr_mean"][yi, m_idx] / np.maximum(self.pool_pr_mean[pidx, m_idx], 1e-3),
                    0.6,
                    1.8,
                )
                rp = np.clip(
                    dist_tgt["pr_p95"][yi, m_idx] / np.maximum(self.pool_pr_p95[pidx, m_idx], 1e-3),
                    0.6,
                    2.0,
                )
                pr_out[mm] = _precip_spell_preserving_numba(pr_tmpl[mm], rm, rp, tail_mode)
        yr_out["pr"][:] = pr_out / np.float32(KG_M2_S_TO_MM_DAY)

        return enforce_physical_invariants(yr_out)

    def synthesize_daily_realization(
        self,
        dist_tgt: Mapping[str, np.ndarray],
        rf_tgt: Mapping[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        seed: int,
        chosen_pool: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Reusable QDM daily-field synthesis engine for Family A, Family B, Family C, or legal daily blends.
        """
        n_years = len(rf_years)
        T = len(years_d)
        _, nlat, nlon = self.doy_clim["tas"].shape
        pool_picks = self._resolve_chosen_pool(rf_tgt, n_years, seed, chosen_pool)
        tail_mode = 1 if self.precip_mode == "P2" else 0
        out = {v: np.empty((T, nlat, nlon), dtype=np.float32) for v in TARGET_VARS}

        for yi, yr in enumerate(rf_years):
            y_idx = np.where(years_d == yr)[0]
            yr_daily = self._synthesize_single_year(
                yi,
                int(pool_picks[yi]),
                dist_tgt,
                months_d[y_idx],
                doys_d[y_idx],
                daily_sources,
                tail_mode,
            )
            for v in TARGET_VARS:
                out[v][y_idx] = yr_daily[v]
        return out

    def synthesize_and_compute_indices(
        self,
        dist_tgt: Mapping[str, np.ndarray],
        rf_tgt: Mapping[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        time_meta: Mapping[str, np.ndarray],
        thresholds: Mapping[str, np.ndarray],
        seed: int,
        chosen_pool: np.ndarray | None = None,
        inv_audit: dict[str, int] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Memory-bounded year-by-year daily synthesis + exact 15 ETCCDI index calculation (~0.6 GB peak
        instead of ~55.5 GB full 86-yr daily allocation). Preserves bit-for-bit Rx5day 4-day overlap.
        """
        from climx_emu.indices import OFFICIAL_15, compute_indices_fast

        n_years = len(rf_years)
        _, nlat, nlon = self.doy_clim["tas"].shape
        pool_picks = self._resolve_chosen_pool(rf_tgt, n_years, seed, chosen_pool)
        tail_mode = 1 if self.precip_mode == "P2" else 0
        out_idx = {k: np.empty((n_years, nlat, nlon), dtype=np.float64) for k in OFFICIAL_15}

        idx_vars = ("tas", "tasmax", "tasmin", "pr")
        prev4: dict[str, np.ndarray] | None = None
        prev4_doy: np.ndarray | None = None

        for yi, yr in enumerate(rf_years):
            y_idx = np.where(years_d == yr)[0]
            nd = len(y_idx)
            yr_daily = self._synthesize_single_year(
                yi,
                int(pool_picks[yi]),
                dist_tgt,
                months_d[y_idx],
                doys_d[y_idx],
                daily_sources,
                tail_mode,
            )
            if inv_audit is not None:
                for v_arr in yr_daily.values():
                    inv_audit["nonfinite_count"] += int(np.sum(~np.isfinite(v_arr)))
                inv_audit["temp_order_violations"] += int(
                    np.sum((yr_daily["tasmin"] > yr_daily["tas"]) | (yr_daily["tas"] > yr_daily["tasmax"]))
                )
                inv_audit["neg_pr_count"] += int(np.sum(yr_daily["pr"] < 0.0))
                inv_audit["neg_huss_count"] += int(np.sum(yr_daily["huss"] < 0.0))
                inv_audit["neg_sfcWind_count"] += int(np.sum(yr_daily["sfcWind"] < 0.0))

            cur_doy = time_meta["doy_idx"][y_idx]
            if prev4 is None:
                sub_daily = {v: yr_daily[v] for v in idx_vars}
                sub_meta = {
                    "year_starts": np.array([0], dtype=np.int32),
                    "year_ends": np.array([nd], dtype=np.int32),
                    "doy_idx": cur_doy,
                    "july1_offset": time_meta["july1_offset"][yi : yi + 1],
                }
            else:
                assert prev4_doy is not None
                sub_daily = {v: np.concatenate([prev4[v], yr_daily[v]], axis=0) for v in idx_vars}
                sub_meta = {
                    "year_starts": np.array([4], dtype=np.int32),
                    "year_ends": np.array([4 + nd], dtype=np.int32),
                    "doy_idx": np.concatenate([prev4_doy, cur_doy]),
                    "july1_offset": time_meta["july1_offset"][yi : yi + 1],
                }

            yr_res = compute_indices_fast(sub_daily, sub_meta, thresholds)
            for k in OFFICIAL_15:
                out_idx[k][yi] = yr_res[k][0]

            prev4 = {v: yr_daily[v][-4:].copy() for v in idx_vars}
            prev4_doy = cur_doy[-4:].copy()
            del yr_daily, sub_daily, yr_res

        return out_idx

    def synthesize_batch_indices(
        self,
        dist_tgt: Mapping[str, np.ndarray],
        pool_mat: np.ndarray,
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, object]],
        time_meta: Mapping[str, np.ndarray],
        thresholds: Mapping[str, np.ndarray],
        inv_audit: dict[str, int] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Pool-grouped batch synthesis over (M, n_years):
          - Reads each unique pool year AT MOST ONCE across all M realizations (zero mmap page-cache bloat).
          - Synthesizes only the 4 ETCCDI variables (tas, tasmax, tasmin, pr), precomputing pool anomalies once per pidx.
          - Exact 4-day cross-year Rx5day 5-day rolling sum correction matching full-series compute_indices_fast.
        """
        from climx_emu.indices import OFFICIAL_15, compute_indices_fast

        assert self.pool_pr_mean is not None and self.pool_pr_p95 is not None
        pool_mat = np.asarray(pool_mat, dtype=np.int64)
        M, n_years = pool_mat.shape
        if n_years != len(rf_years):
            raise ValueError(f"pool_mat width {n_years} != len(rf_years) {len(rf_years)}")

        _, nlat, nlon = self.doy_clim["tas"].shape
        tail_mode = 1 if self.precip_mode == "P2" else 0
        reals_arr = {k: np.empty((M, n_years, nlat, nlon), dtype=np.float32) for k in OFFICIAL_15}
        pr_head4 = np.empty((M, n_years, 4, nlat, nlon), dtype=np.float32)
        pr_tail4 = np.empty((M, n_years, 4, nlat, nlon), dtype=np.float32)

        y_indices = [np.where(years_d == yr)[0] for yr in rf_years]
        m_years = [months_d[idx] for idx in y_indices]
        d_years = [doys_d[idx] for idx in y_indices]
        month_masks_by_yr = [[(m_years[yi] == (m_idx + 1)) for m_idx in range(12)] for yi in range(n_years)]

        for pidx in range(len(self.pool_refs)):
            pairs = np.argwhere(pool_mat == pidx)
            if len(pairs) == 0:
                continue
            pref = self.pool_refs[pidx]
            sc_name = pref["sc"]
            t0, t1 = pref["t0"], pref["t1"]
            tmpl_d_base = pref["doys"]

            # Load and deseasonalize all 4 required ETCCDI vars ONCE per pool year
            n_tmpl = t1 - t0
            raw_last = {
                v: _load_daily_slice(daily_sources[sc_name][v], t1 - 1, t1)
                for v in CONT_QDM_VARS
            }
            clim_base = {v: self.doy_clim[v][tmpl_d_base[:n_tmpl] - 1] for v in CONT_QDM_VARS}
            anom_base = {
                v: _load_daily_slice(daily_sources[sc_name][v], t0, t1) - clim_base[v]
                for v in CONT_QDM_VARS
            }
            pr_base = _load_daily_slice(daily_sources[sc_name]["pr"], t0, t1) * np.float32(KG_M2_S_TO_MM_DAY)
            del clim_base

            for mi_np, yi_np in pairs:
                mi = int(mi_np)
                yi = int(yi_np)
                y_idx = y_indices[yi]
                nd = len(y_idx)
                d_yr = d_years[yi]
                mm_list = month_masks_by_yr[yi]

                yr_fields: dict[str, np.ndarray] = {}
                for v in CONT_QDM_VARS:
                    anom = anom_base[v]
                    if anom.shape[0] < nd:
                        pad_day = raw_last[v] - self.doy_clim[v][d_yr[-1:] - 1]
                        anom = np.concatenate([anom, pad_day], axis=0)
                    else:
                        anom = anom[:nd]
                    pred_anom = np.empty_like(anom, dtype=np.float32)
                    for m_idx in range(12):
                        mm = mm_list[m_idx]
                        if np.any(mm):
                            pred_anom[mm] = _qdm_map_month_numba(
                                anom[mm],
                                self.pool_q5[v][pidx, m_idx],
                                dist_tgt[f"{v}_q5"][yi, m_idx],
                            )
                    yr_fields[v] = pred_anom + self.doy_clim[v][d_yr - 1]

                pr_tmpl = pr_base
                if pr_tmpl.shape[0] < nd:
                    pr_tmpl = np.concatenate([pr_tmpl, pr_tmpl[-1:]], axis=0)
                else:
                    pr_tmpl = pr_tmpl[:nd]
                pr_out = np.empty_like(pr_tmpl, dtype=np.float32)
                for m_idx in range(12):
                    mm = mm_list[m_idx]
                    if np.any(mm):
                        rm = np.clip(
                            dist_tgt["pr_mean"][yi, m_idx] / np.maximum(self.pool_pr_mean[pidx, m_idx], 1e-3),
                            0.6,
                            1.8,
                        )
                        rp = np.clip(
                            dist_tgt["pr_p95"][yi, m_idx] / np.maximum(self.pool_pr_p95[pidx, m_idx], 1e-3),
                            0.6,
                            2.0,
                        )
                        pr_out[mm] = _precip_spell_preserving_numba(pr_tmpl[mm], rm, rp, tail_mode)
                yr_fields["pr"] = pr_out / np.float32(KG_M2_S_TO_MM_DAY)

                # Exact elementwise physical invariants matching enforce_physical_invariants
                if inv_audit is not None:
                    for v_arr in yr_fields.values():
                        inv_audit["nonfinite_count"] += int(np.sum(~np.isfinite(v_arr)))
                for v_arr in yr_fields.values():
                    if not np.isfinite(v_arr).all():
                        raise ValueError("Non-finite values detected in batch daily synthesis")
                yr_fields["pr"] = np.maximum(yr_fields["pr"], np.float32(0.0))
                tmin = np.minimum(yr_fields["tasmin"], yr_fields["tasmax"])
                tmax = np.maximum(yr_fields["tasmin"], yr_fields["tasmax"])
                yr_fields["tasmin"] = tmin
                yr_fields["tasmax"] = tmax
                yr_fields["tas"] = np.clip(yr_fields["tas"], tmin, tmax)
                if inv_audit is not None:
                    inv_audit["temp_order_violations"] += int(
                        np.sum((yr_fields["tasmin"] > yr_fields["tas"]) | (yr_fields["tas"] > yr_fields["tasmax"]))
                    )
                    inv_audit["neg_pr_count"] += int(np.sum(yr_fields["pr"] < 0.0))

                sub_meta = {
                    "year_starts": np.array([0], dtype=np.int32),
                    "year_ends": np.array([nd], dtype=np.int32),
                    "doy_idx": time_meta["doy_idx"][y_idx],
                    "july1_offset": time_meta["july1_offset"][yi : yi + 1],
                }
                yr_res = compute_indices_fast(yr_fields, sub_meta, thresholds)
                for k in OFFICIAL_15:
                    reals_arr[k][mi, yi] = yr_res[k][0].astype(np.float32)

                pr_mm_yr = yr_fields["pr"] * np.float32(KG_M2_S_TO_MM_DAY)
                pr_head4[mi, yi] = pr_mm_yr[:4]
                pr_tail4[mi, yi] = pr_mm_yr[-4:]
                del yr_fields, yr_res, pr_mm_yr

            del anom_base, pr_base

        # Exact cross-year 5-day boundary Rx5day correction matching left-to-right float32 sum in indices.py
        if n_years > 1:
            buf = np.concatenate([pr_tail4[:, :-1], pr_head4[:, 1:]], axis=2)  # (M, n_years-1, 8, H, W)
            rx5_bnd = reals_arr["Rx5day"][:, 1:].copy()
            for off in range(4):
                r5 = (((buf[:, :, off] + buf[:, :, off + 1]) + buf[:, :, off + 2]) + buf[:, :, off + 3]) + buf[:, :, off + 4]
                rx5_bnd = np.maximum(rx5_bnd, r5)
            reals_arr["Rx5day"][:, 1:] = rx5_bnd
            del buf, rx5_bnd
        del pr_head4, pr_tail4
        return reals_arr

    def generate_realization(
        self,
        rf: dict[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        seed: int,
        chosen_pool: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        dist_tgt = self.predict_for_forcing(rf)
        return self.synthesize_daily_realization(
            dist_tgt, rf, rf_years, years_d, months_d, doys_d, daily_sources, seed, chosen_pool=chosen_pool
        )
