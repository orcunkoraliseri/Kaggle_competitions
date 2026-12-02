"""Official-style deterministic baselines (Climatology and Ridge/LPS Pattern Scaling)."""

from __future__ import annotations

import numpy as np
from climx_emu.io import (
    TARGET_VARS,
    compute_radiative_forcing_series,
    enforce_physical_invariants,
)


class ClimatologyEmulator:
    """Predicts historical day-of-year mean daily fields for all future years."""

    def __init__(self) -> None:
        self.doy_mean: dict[str, np.ndarray] = {}

    def fit(self, daily_hist: dict[str, np.ndarray], doys_hist: np.ndarray) -> "ClimatologyEmulator":
        for v in TARGET_VARS:
            arr = daily_hist[v]
            global_mean = arr.mean(axis=0)
            out = np.empty((365, arr.shape[1], arr.shape[2]), dtype=np.float32)
            for d in range(1, 366):
                mask = doys_hist == d
                out[d - 1] = arr[mask].mean(axis=0) if np.any(mask) else global_mean
            self.doy_mean[v] = out
        return self

    def predict(self, doys_out: np.ndarray) -> dict[str, np.ndarray]:
        out = {v: self.doy_mean[v][doys_out - 1].astype(np.float32, copy=True) for v in TARGET_VARS}
        return enforce_physical_invariants(out)


class DeterministicLPSEmulator:
    """
    Fast deterministic Linear Pattern Scaling baseline in daily-field space:
      1. Fit global mean tas(year) ~ [1, f_fast_4yr, f_slow_60yr] across training scenarios.
      2. Fit per-cell, per-month linear regression y_{m,p} ~ [1, tas_gm] on monthly means,
         interpolated smoothly to daily resolution (matching deterministic daily-mean emulation).
    """

    def __init__(self, ridge_alpha: float = 1e-2) -> None:
        self.ridge_alpha = ridge_alpha
        self.w_gm: np.ndarray | None = None
        self.w_local: dict[str, np.ndarray] = {}  # (12, 2, nlat, nlon)

    @staticmethod
    def _forcing_matrix(rf: dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([np.ones_like(rf["f_total"]), rf["f_fast_4yr"], rf["f_slow_60yr"]])

    def fit(
        self,
        train_scenarios: list[dict],
        lats: np.ndarray,
    ) -> "DeterministicLPSEmulator":
        """
        Each entry in `train_scenarios`:
          {"daily": {var: (T, lat, lon)}, "years": (T,), "months": (T,), "rf": {...}, "rf_years": (Y,)}
        """
        cosw = np.cos(np.deg2rad(lats.astype(np.float64)))
        cosw = cosw / cosw.sum()

        X_gm_list = []
        y_gm_list = []
        for sc in train_scenarios:
            tas = sc["daily"]["tas"]  # (T, lat, lon)
            years_d = sc["years"]
            rf_years = sc["rf_years"]
            X_sc = self._forcing_matrix(sc["rf"])
            tas_gm = np.empty(len(rf_years), dtype=np.float64)
            for yi, yr in enumerate(rf_years):
                m = tas[years_d == yr].mean(axis=0)  # (lat, lon)
                tas_gm[yi] = np.average(m.mean(axis=1), weights=cosw)
            X_gm_list.append(X_sc)
            y_gm_list.append(tas_gm)

        X_gm = np.vstack(X_gm_list)
        y_gm = np.concatenate(y_gm_list)
        reg = self.ridge_alpha * np.eye(X_gm.shape[1])
        reg[0, 0] = 0.0
        self.w_gm = np.linalg.solve(X_gm.T @ X_gm + reg, X_gm.T @ y_gm)

        # Monthly local pattern scaling on predicted/observed tas_gm
        for v in TARGET_VARS:
            _, nlat, nlon = train_scenarios[0]["daily"][v].shape
            W = np.empty((12, 2, nlat, nlon), dtype=np.float64)
            for m in range(1, 13):
                tgm_m = []
                val_m = []
                for sc in train_scenarios:
                    years_d = sc["years"]
                    months_d = sc["months"]
                    rf_years = sc["rf_years"]
                    tas_gm_pred = self._forcing_matrix(sc["rf"]) @ self.w_gm
                    arr = sc["daily"][v]
                    for yi, yr in enumerate(rf_years):
                        mask = (years_d == yr) & (months_d == m)
                        if np.any(mask):
                            tgm_m.append(tas_gm_pred[yi])
                            val_m.append(arr[mask].mean(axis=0))
                tvec = np.asarray(tgm_m, dtype=np.float64)
                A = np.column_stack([np.ones_like(tvec), tvec])  # (N, 2)
                Y = np.stack(val_m, axis=0).reshape(len(tvec), nlat * nlon)  # (N, P)
                r2 = np.array([[0.0, 0.0], [0.0, self.ridge_alpha]])
                coef = np.linalg.solve(A.T @ A + r2, A.T @ Y)  # (2, P)
                W[m - 1] = coef.reshape(2, nlat, nlon)
            self.w_local[v] = W
        return self

    def predict(
        self,
        rf: dict[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
    ) -> dict[str, np.ndarray]:
        assert self.w_gm is not None
        tas_gm_pred = self._forcing_matrix(rf) @ self.w_gm
        yr_to_idx = {int(y): i for i, y in enumerate(rf_years)}
        T = len(years_d)
        first_w = next(iter(self.w_local.values()))
        _, _, nlat, nlon = first_w.shape

        out: dict[str, np.ndarray] = {}
        for v in TARGET_VARS:
            W = self.w_local[v]
            pred = np.empty((T, nlat, nlon), dtype=np.float32)
            for yi, yr in enumerate(rf_years):
                tgm = tas_gm_pred[yr_to_idx[int(yr)]]
                for m in range(1, 13):
                    mask = (years_d == yr) & (months_d == m)
                    if np.any(mask):
                        pred[mask] = (W[m - 1, 0] + W[m - 1, 1] * tgm).astype(np.float32)
            out[v] = pred
        return enforce_physical_invariants(out)
