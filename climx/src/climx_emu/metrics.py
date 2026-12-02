"""Official ClimX rnNSE (Main Track) & crps_nNSE (UQ Track) wrappers and diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import xarray as xr

from climx_emu.indices import OFFICIAL_15
from climx_emu.verify_submission import QUANTILE_LEVELS


def _vendor_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "vendor" / "ClimX"


def _load_official_constants() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vdir = str(_vendor_dir())
    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    import rnNSE as official_rnse  # noqa: E402
    from src.utils.original_data_values import LAT, LON  # noqa: E402

    mask, lats = official_rnse._decode_mask()
    return mask, lats, np.asarray(LAT, dtype=np.float64), np.asarray(LON, dtype=np.float64)


def upscale_indices_lite_to_full(
    indices_dict: Mapping[str, np.ndarray],
    src_lat: np.ndarray,
    src_lon: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Upscale (T, 12, 18) lite index maps to (T, 192, 288) using the exact
    nearest-neighbor + boundary-extrapolate method from playground.ipynb.
    """
    _, _, full_lat, full_lon = _load_official_constants()
    ds = xr.Dataset(
        {name: (("time", "lat", "lon"), np.asarray(arr, dtype=np.float64)) for name, arr in indices_dict.items()},
        coords={
            "time": np.arange(next(iter(indices_dict.values())).shape[0]),
            "lat": np.asarray(src_lat, dtype=np.float64),
            "lon": np.asarray(src_lon, dtype=np.float64),
        },
    )
    ds = ds.sortby("lat").sortby("lon")
    ds_up = ds.interp(lat=full_lat, lon=full_lon, method="nearest", kwargs={"fill_value": "extrapolate"})
    return {name: ds_up[name].values.astype(np.float64) for name in indices_dict}


def _to_main_df(indices_dict: Mapping[str, np.ndarray]) -> pd.DataFrame:
    first = next(iter(indices_dict.values()))
    n_rows = int(np.prod(first.shape))
    data: dict[str, np.ndarray] = {"row_id": np.arange(n_rows, dtype=np.int64)}
    for col in OFFICIAL_15:
        data[col] = np.asarray(indices_dict[col], dtype=np.float64).ravel()
    return pd.DataFrame(data)


def score_main_official(
    gt_indices: Mapping[str, np.ndarray],
    pred_indices: Mapping[str, np.ndarray],
) -> float:
    """Call vendor/ClimX/rnNSE.py::score directly on (T, 192, 288) arrays."""
    vdir = str(_vendor_dir())
    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    import rnNSE as official_rnse  # noqa: E402

    sol_df = _to_main_df(gt_indices)
    sub_df = _to_main_df(pred_indices)
    return float(official_rnse.score(sol_df, sub_df, "row_id"))


def score_main_detailed(
    gt_indices: Mapping[str, np.ndarray],
    pred_indices: Mapping[str, np.ndarray],
) -> dict:
    """
    Compute exact region-wise nNSE with per-index and per-region breakdowns.
    Matches vendor/ClimX/rnNSE.py (< 1e-10).
    """
    region_mask, lats, _, _ = _load_official_constants()
    cos_w = np.cos(np.deg2rad(lats))
    unique_regions = np.unique(region_mask[region_mask >= 0])
    var_eps_sq = 1e-6

    per_index: dict[str, float] = {}
    per_index_r2: dict[str, float] = {}
    for col in OFFICIAL_15:
        gt = np.asarray(gt_indices[col], dtype=np.float64)
        pred = np.asarray(pred_indices[col], dtype=np.float64)
        var_cell = gt.var(axis=0)
        mse_cell = ((gt - pred) ** 2).mean(axis=0)
        valid = var_cell > var_eps_sq

        r2_cell = np.where(valid, 1.0 - mse_cell / np.maximum(var_cell, var_eps_sq), np.nan)
        nnse_cell = np.where(valid, r2_cell / (2.0 - r2_cell), np.nan)

        region_scores = []
        region_r2 = []
        for rc in unique_regions:
            in_reg = (region_mask == rc) & valid
            w = cos_w[:, None] * in_reg
            tw = float(w.sum())
            if tw < 1e-12:
                continue
            region_scores.append(float(np.sum(nnse_cell[in_reg] * w[in_reg]) / tw))
            region_r2.append(float(np.sum(r2_cell[in_reg] * w[in_reg]) / tw))
        per_index[col] = float(np.mean(region_scores)) if region_scores else 0.0
        per_index_r2[col] = float(np.mean(region_r2)) if region_r2 else 0.0

    overall = float(np.mean(list(per_index.values())))
    worst3 = sorted(per_index.items(), key=lambda kv: kv[1])[:3]
    best3 = sorted(per_index.items(), key=lambda kv: kv[1], reverse=True)[:3]
    return {
        "rnNSE": overall,
        "per_index_nnse": per_index,
        "per_index_r2": per_index_r2,
        "worst3": worst3,
        "best3": best3,
    }


def crps_from_quantiles(obs: np.ndarray, quantiles: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Exact match to vendor/ClimX/crps_nNSE.py::_crps_from_quantiles."""
    levels = np.asarray(levels, dtype=np.float32).ravel()
    obs = np.asarray(obs, dtype=np.float32)
    q = np.asarray(quantiles, dtype=np.float32)
    order = np.argsort(levels)
    tau = levels[order]
    q = q[..., order]
    tau_ext = np.concatenate([np.array([0.0], dtype=np.float32), tau, np.array([1.0], dtype=np.float32)])
    y = obs[..., np.newaxis]
    q_ext = np.concatenate([q[..., :1], q, q[..., -1:]], axis=-1)
    lt = (y < q_ext).astype(np.float32)
    pinball = (y - q_ext) * (tau_ext - lt)
    dt = np.diff(tau_ext).astype(np.float32)
    trap = (pinball[..., :-1] + pinball[..., 1:]) * (0.5 * dt)
    crps = (2.0 * np.nansum(trap, axis=-1)).astype(np.float32)
    return np.where(np.isfinite(obs), crps, np.nan)


def compute_empirical_quantiles(realizations: np.ndarray) -> np.ndarray:
    """Compute (..., 9) quantiles for QUANTILE_LEVELS across axis 0 (M realizations)."""
    q = np.quantile(realizations, QUANTILE_LEVELS, axis=0)  # (9, T, lat, lon)
    return np.moveaxis(q, 0, -1).astype(np.float32)  # (T, lat, lon, 9)


def build_climatology_base_crps(
    gt_val: Mapping[str, np.ndarray],
    train_hist_indices: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Build fold-local baseline CRPS B_ijvt from historical empirical quantiles
    (matching the CRPS baseline reference structure for LOSO UQ scoring).
    """
    q_levels = np.asarray(QUANTILE_LEVELS, dtype=np.float32)
    base_crps: dict[str, np.ndarray] = {}
    for col in OFFICIAL_15:
        hist_arr = np.asarray(train_hist_indices[col], dtype=np.float32)  # (T_hist, lat, lon)
        hist_q = np.quantile(hist_arr, q_levels, axis=0)  # (9, lat, lon)
        hist_q = np.moveaxis(hist_q, 0, -1)  # (lat, lon, 9)
        obs = np.asarray(gt_val[col], dtype=np.float32)  # (T_val, lat, lon)
        b_arr = crps_from_quantiles(obs, hist_q[np.newaxis, ...], q_levels)
        base_crps[col] = b_arr
    return base_crps


def score_uq_official(
    gt_indices: Mapping[str, np.ndarray],
    base_crps: Mapping[str, np.ndarray],
    pred_quantiles: Mapping[str, np.ndarray],
) -> float:
    """Call vendor/ClimX/crps_nNSE.py::score directly on (T, 192, 288) arrays."""
    vdir = str(_vendor_dir())
    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    import crps_nNSE as official_uq  # noqa: E402

    first = next(iter(gt_indices.values()))
    n_rows = int(np.prod(first.shape))
    sol_data: dict[str, np.ndarray] = {"row_id": np.arange(n_rows, dtype=np.int64)}
    sub_data: dict[str, np.ndarray] = {"row_id": np.arange(n_rows, dtype=np.int64)}
    for col in OFFICIAL_15:
        sol_data[col] = np.asarray(gt_indices[col], dtype=np.float32).ravel()
        sol_data[f"{col}_base_CRPS"] = np.asarray(base_crps[col], dtype=np.float32).ravel()
        q_arr = np.asarray(pred_quantiles[col], dtype=np.float32)  # (T, lat, lon, 9)
        for qi, q in enumerate(QUANTILE_LEVELS):
            sub_data[f"{col}_{q}"] = q_arr[..., qi].ravel()

    return float(official_uq.score(pd.DataFrame(sol_data), pd.DataFrame(sub_data), "row_id"))


def score_uq_detailed(
    gt_indices: Mapping[str, np.ndarray],
    base_crps: Mapping[str, np.ndarray],
    pred_quantiles: Mapping[str, np.ndarray],
) -> dict:
    """
    Fast vectorized UQ crps_nNSE scorer matching vendor/ClimX/crps_nNSE.py without
    4.75M-row DataFrame construction or gc.collect() overhead.
    """
    region_mask, lats, _, _ = _load_official_constants()
    cos_w = np.cos(np.deg2rad(lats.astype(np.float32))).astype(np.float32)
    cos_w_col = cos_w[:, None]
    unique_regions = np.unique(region_mask[region_mask >= 0])
    q_arr = np.asarray(QUANTILE_LEVELS, dtype=np.float32)

    per_index: dict[str, float] = {}
    for col in OFFICIAL_15:
        gt = np.asarray(gt_indices[col], dtype=np.float32)
        base_map = np.nanmean(np.asarray(base_crps[col], dtype=np.float32), axis=0)
        crps_t = crps_from_quantiles(gt, np.asarray(pred_quantiles[col], dtype=np.float32), q_arr)
        new_map = np.nanmean(crps_t, axis=0)

        region_scores = []
        for rc in unique_regions:
            valid = (region_mask == rc) & np.isfinite(base_map) & np.isfinite(new_map) & (base_map > 0.0)
            if not np.any(valid):
                continue
            wv = cos_w_col * valid.astype(np.float32)
            total_w = float(np.sum(wv, dtype=np.float32))
            if total_w <= 0.0:
                continue
            base_reg = float(np.nansum(base_map * wv) / total_w)
            new_reg = float(np.nansum(new_map * wv) / total_w)
            if not np.isfinite(base_reg) or base_reg <= 0.0:
                continue
            r2_uq = 1.0 - (new_reg / base_reg)
            nnse_reg = r2_uq / max(2.0 - r2_uq, 1e-6)
            region_scores.append(float(nnse_reg))
        per_index[col] = float(np.mean(region_scores)) if region_scores else 0.0

    overall = float(np.nanmean(list(per_index.values()))) if per_index else 0.0
    return {"crps_nNSE": overall, "per_index": per_index}

