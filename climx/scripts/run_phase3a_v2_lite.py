"""Phase 3A v2 ablations on lite 3-fold LOSO CV: forcing basis, higher regularization, and stratified sampling."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from climx_emu.cv import LOSO_FOLDS, TUNE_SEEDS
from climx_emu.experiment import log_experiment
from climx_emu.indices import (
    OFFICIAL_15,
    build_time_metadata,
    compute_historical_thresholds,
    compute_indices_fast,
)
from climx_emu.io import TARGET_VARS, extract_annual_forcing_table, load_climx_datasets
from climx_emu.metrics import (
    _load_official_constants,
    build_climatology_base_crps,
    compute_empirical_quantiles,
    score_main_detailed,
    score_uq_detailed,
    upscale_indices_lite_to_full,
)
from climx_emu.models.family_a_qdm import (
    FamilyAQDMEmulator,
    compute_qdm_monthly_stats,
    compute_smooth_doy_climatology,
)


def _prepare_bundle(name: str, ds_sc, ds_hist=None) -> dict:
    times = ds_sc["time"].values
    years = np.array([int(t.year) for t in times], dtype=np.int32)
    months = np.array([int(t.month) for t in times], dtype=np.int32)
    doys = np.array([int(t.dayofyr) for t in times], dtype=np.int32)
    rf = extract_annual_forcing_table(ds_sc, ds_hist=ds_hist)
    daily = {
        v: ds_sc[v].transpose("time", "lat", "lon").values.astype(np.float32)
        for v in TARGET_VARS
    }
    return {
        "name": name,
        "times": times,
        "years": years,
        "months": months,
        "doys": doys,
        "rf": rf,
        "rf_years": rf["years"],
        "daily": daily,
    }


def _fast_upscale_dict(
    indices_lite: dict[str, np.ndarray],
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in indices_lite.items():
        if v.ndim == 3:
            out[k] = v[:, lat_idx[:, None], lon_idx[None, :]]
        elif v.ndim == 4:
            out[k] = v[:, lat_idx[:, None], lon_idx[None, :], :]
        else:
            raise ValueError(f"Unexpected ndim={v.ndim} for {k}")
    return out


def _eval_config(
    run_id: str,
    notes: str,
    kwargs: dict,
    bundles: dict,
    doy_clim: dict,
    daily_sources: dict,
    time_metas: dict,
    thresholds: dict,
    gt_full: dict,
    base_crps_full: dict,
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
    log_path: Path,
    M: int = 20,
) -> dict:
    t0 = time.perf_counter()
    m_scores = {}
    m_details = {}
    uq_scores = {}

    for fi, fold in enumerate(LOSO_FOLDS):
        vsc = fold.val_scenario
        tr = [bundles[s] for s in fold.train_scenarios]
        emu = FamilyAQDMEmulator(**kwargs).fit(tr, doy_clim=doy_clim)
        vb = bundles[vsc]

        dist_tgt = emu.predict_for_forcing(vb["rf"])
        pool_mat = emu.sample_pool_matrix(vb["rf"], len(vb["rf_years"]), M, seed=int(TUNE_SEEDS[0] + fi * 1000))

        reals_lite: dict[str, list[np.ndarray]] = {k: [] for k in OFFICIAL_15}
        for mi in range(M):
            seed = int(TUNE_SEEDS[mi % len(TUNE_SEEDS)] + fi * 100 + mi * 17)
            daily_m = emu.synthesize_daily_realization(
                dist_tgt,
                vb["rf"],
                vb["rf_years"],
                vb["years"],
                vb["months"],
                vb["doys"],
                daily_sources,
                seed=seed,
                chosen_pool=pool_mat[mi],
            )
            idx_m = compute_indices_fast(daily_m, time_metas[vsc], thresholds)
            for k in OFFICIAL_15:
                reals_lite[k].append(idx_m[k])

        stack_lite = {k: np.stack(reals_lite[k], axis=0) for k in OFFICIAL_15}
        mean_lite = {k: stack_lite[k].mean(axis=0) for k in OFFICIAL_15}
        mean_full = _fast_upscale_dict(mean_lite, lat_idx, lon_idx)
        det = score_main_detailed(gt_full[vsc], mean_full)
        m_scores[vsc] = det["rnNSE"]
        m_details[vsc] = det

        q_lite = {k: compute_empirical_quantiles(stack_lite[k]) for k in OFFICIAL_15}
        q_full = _fast_upscale_dict(q_lite, lat_idx, lon_idx)
        uq_det = score_uq_detailed(gt_full[vsc], base_crps_full[vsc], q_full)
        uq_scores[vsc] = uq_det["crps_nNSE"]

    wall = time.perf_counter() - t0
    m_mean = float(np.mean(list(m_scores.values())))
    uq_mean = float(np.mean(list(uq_scores.values())))
    per_idx_avg = {
        idx: float(np.mean([m_details[sc]["per_index_nnse"][idx] for sc in m_details]))
        for idx in OFFICIAL_15
    }
    worst3 = sorted(per_idx_avg.items(), key=lambda kv: kv[1])[:3]
    worst3_str = ",".join(f"{k}:{v:.3f}" for k, v in worst3)

    log_experiment(
        log_path,
        run_id=run_id,
        family="FamilyA_QDM_v2",
        resolution="lite",
        M_realizations=M,
        seed_tier="tune",
        main_rnNSE_mean=m_mean,
        main_rnNSE_ssp126=m_scores["ssp126"],
        main_rnNSE_ssp370=m_scores["ssp370"],
        main_rnNSE_ssp585=m_scores["ssp585"],
        uq_crps_nNSE_mean=uq_mean,
        worst3_indices=worst3_str,
        wall_sec=wall,
        notes=notes,
        decision="logged",
    )
    print(
        f"[{run_id}] main={m_mean:.4f} (126={m_scores['ssp126']:.4f}, 370={m_scores['ssp370']:.4f}, 585={m_scores['ssp585']:.4f}) "
        f"| uq={uq_mean:.4f} | worst3=[{worst3_str}] | {wall:.1f}s",
        flush=True,
    )
    return {
        "run_id": run_id,
        "main_mean": m_mean,
        "main_by_sc": m_scores,
        "uq_mean": uq_mean,
        "uq_by_sc": uq_scores,
        "per_index_mean": per_idx_avg,
        "worst3": worst3,
        "wall_sec": wall,
        "kwargs": kwargs,
        "M": M,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ds_all = load_climx_datasets(root / "data" / "raw", variant="lite", load_targets=True)
    ds_hist = ds_all.hist
    lats = ds_all.test_ssp245_forcings["lat"].values.astype(np.float64)
    lons = ds_all.test_ssp245_forcings["lon"].values.astype(np.float64)

    _, _, full_lats, full_lons = _load_official_constants()
    lat_idx = np.argmin(np.abs(full_lats[:, None] - lats[None, :]), axis=1)
    lon_idx = np.argmin(np.abs(full_lons[:, None] - lons[None, :]), axis=1)

    print("Computing lite thresholds, DOY climatology, and QDM monthly stats...", flush=True)
    thresholds = compute_historical_thresholds(ds_hist)
    bundles = {"hist": _prepare_bundle("hist", ds_hist, ds_hist=None)}
    for sc in ["ssp126", "ssp370", "ssp585"]:
        bundles[sc] = _prepare_bundle(sc, ds_all.train_ssps[sc], ds_hist=ds_hist)

    doy_clim = compute_smooth_doy_climatology(
        bundles["hist"]["daily"], bundles["hist"]["years"], bundles["hist"]["doys"], base_min_year=1950
    )
    for b in bundles.values():
        b["qdm_stats"] = compute_qdm_monthly_stats(
            b["daily"], b["years"], b["months"], b["doys"], b["rf_years"], doy_clim
        )
    daily_sources = {k: v["daily"] for k, v in bundles.items()}

    time_metas = {}
    gt_full = {}
    for sc in ["ssp126", "ssp370", "ssp585"]:
        b = bundles[sc]
        time_metas[sc] = build_time_metadata(b["times"], thresholds["dayofyear"])
        gt_l = compute_indices_fast(b["daily"], time_metas[sc], thresholds)
        gt_xr = upscale_indices_lite_to_full(gt_l, lats, lons)
        gt_fast = _fast_upscale_dict(gt_l, lat_idx, lon_idx)
        max_diff = max(float(np.max(np.abs(gt_xr[k] - gt_fast[k]))) for k in OFFICIAL_15)
        if max_diff > 1e-6:
            raise RuntimeError(f"Fast upscale mismatch on {sc}: max_diff={max_diff}")
        gt_full[sc] = gt_fast

    hist_sub = ds_hist.sel(time=slice("1961-01-01", "2014-12-30"))
    hist_daily = {v: hist_sub[v].transpose("time", "lat", "lon").values.astype(np.float32) for v in TARGET_VARS}
    hist_tmeta = build_time_metadata(hist_sub["time"].values, thresholds["dayofyear"])
    hist_idx_full = _fast_upscale_dict(compute_indices_fast(hist_daily, hist_tmeta, thresholds), lat_idx, lon_idx)
    base_crps_full = {sc: build_climatology_base_crps(gt_full[sc], hist_idx_full) for sc in ("ssp126", "ssp370", "ssp585")}
    print("Verified exact parity (max_diff <= 1e-6) between vectorized nearest-neighbor upscale and xarray.", flush=True)

    log_path = root / "reports" / "experiment_log.csv"
    results = []

    base_kw = {"precip_mode": "P2", "pool_mode": "temp_weighted", "ridge_alpha": 50.0, "sampling_mode": "iid"}
    # 1. Forcing basis ablation
    for fmode in ["ghg4", "ghg2", "ghg2_quad"]:
        kw = {**base_kw, "forcing_mode": fmode}
        res = _eval_config(
            f"famA_v2_{fmode}_a50_iid_m20",
            f"forcing={fmode}, alpha=50, iid, M=20",
            kw, bundles, doy_clim, daily_sources, time_metas, thresholds, gt_full, base_crps_full, lat_idx, lon_idx, log_path, M=20
        )
        results.append(res)

    best_f = max(results, key=lambda r: r["main_mean"])["kwargs"]["forcing_mode"]
    print(f"--> Best forcing_mode at M=20, a=50: {best_f}", flush=True)

    # 2. Alpha ablation on best forcing mode
    alpha_res = []
    for alpha in [10.0, 150.0, 400.0]:
        kw = {**base_kw, "forcing_mode": best_f, "ridge_alpha": alpha}
        r = _eval_config(
            f"famA_v2_{best_f}_a{int(alpha)}_iid_m20",
            f"forcing={best_f}, alpha={alpha}, iid, M=20",
            kw, bundles, doy_clim, daily_sources, time_metas, thresholds, gt_full, base_crps_full, lat_idx, lon_idx, log_path, M=20
        )
        results.append(r)
        alpha_res.append(r)

    best_alpha = max(results, key=lambda r: r["main_mean"])["kwargs"]["ridge_alpha"]
    print(f"--> Best alpha so far: {best_alpha} (forcing={best_f})", flush=True)

    # 3. Stratified sampling & M scaling on winner
    for M in [20, 40, 80]:
        kw = {**base_kw, "forcing_mode": best_f, "ridge_alpha": best_alpha, "sampling_mode": "stratified"}
        r = _eval_config(
            f"famA_v2_{best_f}_a{int(best_alpha)}_strat_m{M}",
            f"forcing={best_f}, alpha={best_alpha}, stratified, M={M}",
            kw, bundles, doy_clim, daily_sources, time_metas, thresholds, gt_full, base_crps_full, lat_idx, lon_idx, log_path, M=M
        )
        results.append(r)

    out_path = root / "reports" / "metrics" / "phase3a_v2_lite.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
