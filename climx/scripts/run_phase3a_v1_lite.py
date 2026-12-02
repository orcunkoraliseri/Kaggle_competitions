"""Phase 3A v1 ablations on lite 3-fold LOSO CV (pure GHG forcing, spell-preserving precip, 5-quantile QDM, pool modes)."""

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
    lats: np.ndarray,
    lons: np.ndarray,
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

        reals_lite: dict[str, list[np.ndarray]] = {k: [] for k in OFFICIAL_15}
        for mi in range(M):
            seed = int(TUNE_SEEDS[mi] + fi * 100)
            daily_m = emu.generate_realization(
                vb["rf"], vb["rf_years"], vb["years"], vb["months"], vb["doys"], daily_sources, seed=seed
            )
            idx_m = compute_indices_fast(daily_m, time_metas[vsc], thresholds)
            for k in OFFICIAL_15:
                reals_lite[k].append(idx_m[k])

        mean_lite = {k: np.stack(reals_lite[k], axis=0).mean(axis=0) for k in OFFICIAL_15}
        mean_full = upscale_indices_lite_to_full(mean_lite, lats, lons)
        det = score_main_detailed(gt_full[vsc], mean_full)
        m_scores[vsc] = det["rnNSE"]
        m_details[vsc] = det

        # Fast quantile calculation: quantiles on lite commute with nearest-neighbor spatial upscale!
        q_lite = {k: compute_empirical_quantiles(np.stack(reals_lite[k], axis=0)) for k in OFFICIAL_15}
        q_full = {}
        for qi_idx in range(9):
            slice_q = upscale_indices_lite_to_full({k: q_lite[k][..., qi_idx] for k in OFFICIAL_15}, lats, lons)
            for k in OFFICIAL_15:
                q_full.setdefault(k, []).append(slice_q[k])
        q_full_arr = {k: np.stack(q_full[k], axis=-1).astype(np.float32) for k in OFFICIAL_15}
        uq_scores[vsc] = score_uq_detailed(gt_full[vsc], base_crps_full[vsc], q_full_arr)["crps_nNSE"]

    wall = time.perf_counter() - t0
    mean_m = float(np.mean(list(m_scores.values())))
    mean_uq = float(np.mean(list(uq_scores.values())))
    worst3 = ", ".join(f"{k}:{v:.3f}" for k, v in m_details["ssp370"]["worst3"])

    log_experiment(
        log_path,
        run_id=run_id,
        family="FamilyA_QDM_v1",
        resolution="lite_12x18_upscaled",
        M_realizations=M,
        seed_tier="TUNE_1000",
        main_rnNSE_mean=mean_m,
        main_rnNSE_ssp126=m_scores["ssp126"],
        main_rnNSE_ssp370=m_scores["ssp370"],
        main_rnNSE_ssp585=m_scores["ssp585"],
        uq_crps_nNSE_mean=mean_uq,
        worst3_indices=worst3,
        wall_sec=wall,
        notes=notes,
        decision="ABLATION",
    )
    print(
        f"{run_id:30s}: main={mean_m:+.4f} "
        f"(126={m_scores['ssp126']:+.4f}, 370={m_scores['ssp370']:+.4f}, 585={m_scores['ssp585']:+.4f}) "
        f"| uq={mean_uq:+.4f} | {wall:.1f}s"
    )
    return {
        "mean_rnNSE": mean_m,
        "per_ssp": m_scores,
        "mean_uq_crps_nNSE": mean_uq,
        "uq_per_ssp": uq_scores,
        "details": m_details,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    reports_dir = root / "reports"
    metrics_dir = reports_dir / "metrics"
    log_path = reports_dir / "experiment_log.csv"

    ds_all = load_climx_datasets(root / "data" / "raw", variant="lite", load_targets=True)
    lats = ds_all.test_ssp245_forcings["lat"].values.astype(np.float64)
    lons = ds_all.test_ssp245_forcings["lon"].values.astype(np.float64)

    thresholds = compute_historical_thresholds(ds_all.hist)
    bundles = {
        "hist": _prepare_bundle("hist", ds_all.hist, ds_hist=None),
        "ssp126": _prepare_bundle("ssp126", ds_all.train_ssps["ssp126"], ds_hist=ds_all.hist),
        "ssp370": _prepare_bundle("ssp370", ds_all.train_ssps["ssp370"], ds_hist=ds_all.hist),
        "ssp585": _prepare_bundle("ssp585", ds_all.train_ssps["ssp585"], ds_hist=ds_all.hist),
    }

    # Precompute DOY climatology (strictly from hist >= 1950) and QDM stats once
    doy_clim = compute_smooth_doy_climatology(
        bundles["hist"]["daily"], bundles["hist"]["years"], bundles["hist"]["doys"], base_min_year=1950
    )
    for sc, b in bundles.items():
        b["qdm_stats"] = compute_qdm_monthly_stats(
            b["daily"], b["years"], b["months"], b["doys"], b["rf_years"], doy_clim
        )

    daily_sources = {sc: bundles[sc]["daily"] for sc in bundles}
    time_metas = {
        sc: build_time_metadata(bundles[sc]["times"], thresholds["dayofyear"])
        for sc in ("ssp126", "ssp370", "ssp585")
    }
    gt_full = {
        sc: upscale_indices_lite_to_full(
            compute_indices_fast(bundles[sc]["daily"], time_metas[sc], thresholds), lats, lons
        )
        for sc in ("ssp126", "ssp370", "ssp585")
    }
    hist_sub = ds_all.hist.sel(time=slice("1961-01-01", "2014-12-30"))
    hist_daily = {v: hist_sub[v].transpose("time", "lat", "lon").values.astype(np.float32) for v in TARGET_VARS}
    hist_tmeta = build_time_metadata(hist_sub["time"].values, thresholds["dayofyear"])
    hist_idx_full = upscale_indices_lite_to_full(
        compute_indices_fast(hist_daily, hist_tmeta, thresholds), lats, lons
    )
    base_crps_full = {
        sc: build_climatology_base_crps(gt_full[sc], hist_idx_full)
        for sc in ("ssp126", "ssp370", "ssp585")
    }

    configs = [
        ("famA_v1_P1_alltrain_a10", "GHG-only + DOY-QDM5 + P1 mult precip + all_train pool, alpha=10",
         {"ridge_alpha": 10.0, "precip_mode": "P1", "pool_mode": "all_train", "pool_min_year": 1950}),
        ("famA_v1_P2_alltrain_a10", "GHG-only + DOY-QDM5 + P2 tail precip + all_train pool, alpha=10",
         {"ridge_alpha": 10.0, "precip_mode": "P2", "pool_mode": "all_train", "pool_min_year": 1950}),
        ("famA_v1_P2_histonly_a10", "GHG-only + DOY-QDM5 + P2 tail precip + hist_only pool, alpha=10",
         {"ridge_alpha": 10.0, "precip_mode": "P2", "pool_mode": "hist_only", "pool_min_year": 1950}),
        ("famA_v1_P2_tempwt_a10", "GHG-only + DOY-QDM5 + P2 tail precip + temp_weighted pool, alpha=10",
         {"ridge_alpha": 10.0, "precip_mode": "P2", "pool_mode": "temp_weighted", "pool_min_year": 1950, "temp_kernel_sigma": 0.8}),
        ("famA_v1_P2_tempwt_a50", "GHG-only + DOY-QDM5 + P2 tail precip + temp_weighted pool, alpha=50",
         {"ridge_alpha": 50.0, "precip_mode": "P2", "pool_mode": "temp_weighted", "pool_min_year": 1950, "temp_kernel_sigma": 0.8}),
        ("famA_v1_P2_tempwt_a2", "GHG-only + DOY-QDM5 + P2 tail precip + temp_weighted pool, alpha=2",
         {"ridge_alpha": 2.0, "precip_mode": "P2", "pool_mode": "temp_weighted", "pool_min_year": 1950, "temp_kernel_sigma": 0.8}),
    ]

    out_all = {}
    for rid, notes, kw in configs:
        out_all[rid] = _eval_config(
            rid, notes, kw, bundles, doy_clim, daily_sources, time_metas,
            thresholds, gt_full, base_crps_full, lats, lons, log_path, M=20,
        )

    best_id = max(out_all, key=lambda k: out_all[k]["mean_rnNSE"])
    print(f"\nWINNER: {best_id} -> mean_rnNSE={out_all[best_id]['mean_rnNSE']:+.4f}")
    for idx_name in OFFICIAL_15:
        s1 = out_all[best_id]["details"]["ssp126"]["per_index_nnse"][idx_name]
        s3 = out_all[best_id]["details"]["ssp370"]["per_index_nnse"][idx_name]
        s5 = out_all[best_id]["details"]["ssp585"]["per_index_nnse"][idx_name]
        print(f"  {idx_name:6s}: 126={s1:+.4f}  370={s3:+.4f}  585={s5:+.4f}  mean={(s1+s3+s5)/3:+.4f}")

    (metrics_dir / "phase3a_v1_lite.json").write_text(json.dumps(out_all, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
