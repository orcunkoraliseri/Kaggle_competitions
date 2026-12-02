"""Mandatory parity tests: fast Numba indices vs official xclim, chunked parity, and metrics."""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np

from climx_emu.io import load_climx_datasets, enforce_physical_invariants
from climx_emu.indices import (
    OFFICIAL_15,
    build_time_metadata,
    compute_historical_thresholds,
    compute_indices_fast,
    compute_indices_fast_chunked,
    compute_indices_official,
)
from climx_emu.metrics import (
    build_climatology_base_crps,
    compute_empirical_quantiles,
    score_main_detailed,
    score_main_official,
    score_uq_detailed,
    score_uq_official,
    upscale_indices_lite_to_full,
)


def test_index_and_metric_parity() -> None:
    root = Path(__file__).resolve().parents[1]
    ds_all = load_climx_datasets(root / "data" / "raw", variant="lite", load_targets=True)
    ds_ssp = ds_all.train_ssps["ssp126"]

    t0 = time.perf_counter()
    official_idx = compute_indices_official(ds_ssp, ds_all.hist)
    t_off = time.perf_counter() - t0

    thresholds = compute_historical_thresholds(ds_all.hist)
    times = ds_ssp["time"].values
    time_meta = build_time_metadata(times, thresholds["dayofyear"])
    daily = {
        v: ds_ssp[v].transpose("time", "lat", "lon").values
        for v in ("tas", "tasmax", "tasmin", "pr", "huss", "psl", "sfcWind")
    }
    daily = enforce_physical_invariants(daily)

    t0 = time.perf_counter()
    fast_idx = compute_indices_fast(daily, time_meta, thresholds)
    t_fast = time.perf_counter() - t0
    print(f"Timing (lite ssp126): official={t_off:.2f}s, numba_fast={t_fast:.2f}s")

    exact_indices = {"TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "CDD", "CWD", "R10mm"}
    for name in OFFICIAL_15:
        diff = np.abs(official_idx[name] - fast_idx[name])
        max_diff = float(np.nanmax(diff))
        rel_diff = float(max_diff / max(float(np.nanmax(np.abs(official_idx[name]))), 1e-12))
        print(f"  {name:6s}: max_abs={max_diff:.6e}, rel={rel_diff:.3e}")
        if name in exact_indices:
            assert max_diff == 0.0, f"{name} exact parity mismatch: max_diff={max_diff}"
        else:
            assert np.allclose(official_idx[name], fast_idx[name], rtol=1e-5, atol=1e-5), (
                f"{name} float32 parity mismatch: max_abs={max_diff}, rel={rel_diff}"
            )

    # Chunked 20-year computation must match full-series compute_indices_fast to 0.0
    chunked_idx = compute_indices_fast_chunked(daily, times, thresholds, years_per_chunk=20)
    for name in OFFICIAL_15:
        cdiff = float(np.nanmax(np.abs(chunked_idx[name] - fast_idx[name])))
        assert cdiff == 0.0, f"Chunked vs full mismatch on {name}: {cdiff}"
    print("Chunked 20-yr parity: 0.0 diff across all 15 indices")

    # Metric parity check (< 1e-10) using upscaled lite ssp126 vs perturbed prediction
    lat = ds_ssp["lat"].values
    lon = ds_ssp["lon"].values
    gt_full = upscale_indices_lite_to_full(official_idx, lat, lon)
    rng = np.random.default_rng(123)
    pred_lite = {k: v + rng.normal(0.0, 0.5, size=v.shape) for k, v in official_idx.items()}
    pred_full = upscale_indices_lite_to_full(pred_lite, lat, lon)

    s_off = score_main_official(gt_full, pred_full)
    s_det = score_main_detailed(gt_full, pred_full)
    diff_score = abs(s_off - s_det["rnNSE"])
    print(f"Main rnNSE parity: official={s_off:.10f}, detailed={s_det['rnNSE']:.10f}, diff={diff_score:.3e}")
    assert diff_score < 1e-10, f"Main rnNSE mismatch: {diff_score}"

    # UQ smoke check on crps_nNSE
    hist_idx_lite = compute_indices_official(
        ds_all.hist.sel(time=slice("1961-01-01", "2014-12-30")),
        ds_all.hist,
    )
    hist_idx_full = upscale_indices_lite_to_full(hist_idx_lite, lat, lon)
    base_crps = build_climatology_base_crps(gt_full, hist_idx_full)
    reals = {
        k: np.stack([v + rng.normal(0.0, 0.2, size=v.shape) for _ in range(5)], axis=0)
        for k, v in gt_full.items()
    }
    pred_q = {k: compute_empirical_quantiles(v) for k, v in reals.items()}
    s_uq = score_uq_official(gt_full, base_crps, pred_q)
    s_uq_det = score_uq_detailed(gt_full, base_crps, pred_q)["crps_nNSE"]
    uq_diff = abs(s_uq - s_uq_det)
    print(f"UQ crps_nNSE parity: official={s_uq:.8f}, fast={s_uq_det:.8f}, diff={uq_diff:.3e}")
    assert -1.0 <= s_uq <= 1.0
    assert uq_diff < 1e-6, f"UQ crps_nNSE parity mismatch: {uq_diff}"


if __name__ == "__main__":
    test_index_and_metric_parity()
    print("ALL PARITY TESTS PASSED!")
