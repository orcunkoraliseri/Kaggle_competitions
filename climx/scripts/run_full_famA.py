"""Full-grid (192x288) Family A evaluation on Speed: baselines, M-scaling, and SSP2-4.5 smoke submission."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import pandas as pd

from climx_emu.cache_io import load_full_cache
from climx_emu.cv import CONFIRM_SEEDS, LOSO_FOLDS, TUNE_SEEDS
from climx_emu.experiment import log_experiment
from climx_emu.indices import OFFICIAL_15, compute_indices_fast_chunked
from climx_emu.metrics import (
    build_climatology_base_crps,
    compute_empirical_quantiles,
    score_main_detailed,
    score_uq_detailed,
)
from climx_emu.models.family_a_qdm import FamilyAQDMEmulator, _malloc_trim
from climx_emu.verify_submission import (
    MAIN_COLUMNS,
    QUANTILE_LEVELS,
    UQ_INDEX_COLUMNS,
    verify_main_submission,
    verify_uq_submission,
)


def _save_submissions(
    reals_245: dict[str, np.ndarray],
    years_unique: np.ndarray,
    full_lat: np.ndarray,
    full_lon: np.ndarray,
    out_main: Path,
    out_uq: Path,
) -> dict:
    n_years = len(years_unique)
    n_lat = len(full_lat)
    n_lon = len(full_lon)
    n_rows = n_years * n_lat * n_lon
    row_ids = np.arange(n_rows, dtype=np.int64)

    main_data: dict[str, np.ndarray] = {"row_id": row_ids}
    for col in OFFICIAL_15:
        main_data[col] = reals_245[col].mean(axis=0).astype(np.float32).ravel()
    df_main = pd.DataFrame(main_data, columns=MAIN_COLUMNS)
    out_main.parent.mkdir(parents=True, exist_ok=True)
    df_main.to_parquet(out_main, index=False, compression="snappy", engine="pyarrow")
    del df_main, main_data
    gc.collect()
    _malloc_trim()

    time_strs = np.array([f"{int(y):04d}-01-01" for y in years_unique], dtype=object)
    time_col = np.repeat(time_strs, n_lat * n_lon)
    lat_grid = np.repeat(full_lat.astype(np.float64), n_lon)
    lon_grid = np.tile(full_lon.astype(np.float64), n_lat)
    uq_data: dict[str, np.ndarray] = {
        "row_id": row_ids,
        "time": time_col,
        "lat": np.tile(lat_grid, n_years),
        "lon": np.tile(lon_grid, n_years),
    }
    for col in UQ_INDEX_COLUMNS:
        q_arr = compute_empirical_quantiles(reals_245[col])  # (86, 192, 288, 9)
        for qi, q in enumerate(QUANTILE_LEVELS):
            uq_data[f"{col}_{q}"] = q_arr[..., qi].ravel()
    df_uq = pd.DataFrame(uq_data)
    df_uq.to_parquet(out_uq, index=False, compression="snappy", engine="pyarrow")
    del df_uq, uq_data

    return {
        "main": verify_main_submission(out_main),
        "uq": verify_uq_submission(out_uq),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ridge-alpha", type=float, default=50.0)
    parser.add_argument("--precip-mode", type=str, default="P2")
    parser.add_argument("--pool-mode", type=str, default="temp_weighted")
    parser.add_argument("--m-max", type=int, default=40)
    args = parser.parse_args()

    t_start = time.perf_counter()
    root = Path("/speed-scratch/o_iseri/climx")
    cache_dir = root / "data" / "cache"
    reports_dir = root / "reports"
    metrics_dir = reports_dir / "metrics"
    sub_dir = root / "submissions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "experiment_log_full.csv"

    cache = load_full_cache(cache_dir)
    lats, lons = cache["lats"], cache["lons"]
    thresholds = cache["thresholds"]
    doy_clim = cache["doy_clim"]
    bundles = cache["bundles"]
    time_metas = cache["time_metas"]
    gt_full = cache["gt_indices"]
    daily_sources = cache["daily_sources"]

    # Historical climatology baseline CRPS (1961-2014) for full-grid UQ scoring
    hist_years = time_metas["hist"]["unique_years"]
    hist_mask = hist_years >= 1961
    hist_idx_61_14 = {k: gt_full["hist"][k][hist_mask] for k in OFFICIAL_15}
    base_crps_full = {
        sc: build_climatology_base_crps(gt_full[sc], hist_idx_61_14)
        for sc in ("ssp126", "ssp370", "ssp585")
    }

    summary: dict[str, dict] = {}
    M_MAX = int(args.m_max)
    m_eval_list = [m for m in (1, 10, 20, 40) if m <= M_MAX]
    if M_MAX not in m_eval_list:
        m_eval_list.append(M_MAX)

    # Run 3-fold LOSO CV
    fold_reals: dict[str, dict[str, np.ndarray]] = {}
    t_gen_start = time.perf_counter()
    for fi, fold in enumerate(LOSO_FOLDS):
        vsc = fold.val_scenario
        tr = [bundles[s] for s in fold.train_scenarios]
        emu = FamilyAQDMEmulator(
            ridge_alpha=args.ridge_alpha,
            precip_mode=args.precip_mode,
            pool_mode=args.pool_mode,
            pool_min_year=1950,
        ).fit(tr, doy_clim=doy_clim)

        vb = bundles[vsc]
        dist_tgt = emu.predict_for_forcing(vb["rf"])
        # Save OOF distributional parameters for Phase 4 legal daily-field hybridization
        np.savez(
            metrics_dir / f"oof_famA_v1_{vsc}.npz",
            **{k: v.astype(np.float32) for k, v in dist_tgt.items()},
        )

        # Preallocate compact (M_MAX, 86, 192, 288) float32 arrays (~11.4 GB total for M=40)
        n_y = len(time_metas[vsc]["unique_years"])
        reals_arr = {
            k: np.empty((M_MAX, n_y, len(lats), len(lons)), dtype=np.float32)
            for k in OFFICIAL_15
        }
        from climx_emu.indices import compute_indices_fast

        for mi in range(M_MAX):
            seed = int(TUNE_SEEDS[mi % len(TUNE_SEEDS)] + fi * 1000 + (mi // len(TUNE_SEEDS)) * 100)
            daily_m = emu.synthesize_daily_realization(
                dist_tgt, vb["rf"], vb["rf_years"], vb["years"], vb["months"], vb["doys"], daily_sources, seed=seed
            )
            idx_m = compute_indices_fast(daily_m, time_metas[vsc], thresholds)
            for k in OFFICIAL_15:
                reals_arr[k][mi] = idx_m[k].astype(np.float32)
            del daily_m, idx_m
            if (mi + 1) % 10 == 0 or mi == 0:
                print(f"  [{vsc}] generated realization {mi+1}/{M_MAX} ({time.perf_counter() - t_gen_start:.1f}s)")

        fold_reals[vsc] = reals_arr

    t_gen_total = time.perf_counter() - t_gen_start

    for M in m_eval_list:
        m_scores = {}
        m_details = {}
        uq_scores = {}
        for fold in LOSO_FOLDS:
            vsc = fold.val_scenario
            mean_pred = {k: fold_reals[vsc][k][:M].mean(axis=0) for k in OFFICIAL_15}
            det = score_main_detailed(gt_full[vsc], mean_pred)
            m_scores[vsc] = det["rnNSE"]
            m_details[vsc] = det
            if M >= 5:
                pred_q = {k: compute_empirical_quantiles(fold_reals[vsc][k][:M]) for k in OFFICIAL_15}
                uq_scores[vsc] = score_uq_detailed(gt_full[vsc], base_crps_full[vsc], pred_q)["crps_nNSE"]

        mean_m = float(np.mean(list(m_scores.values())))
        mean_uq = float(np.mean(list(uq_scores.values()))) if uq_scores else None
        worst3 = ", ".join(f"{k}:{v:.3f}" for k, v in m_details["ssp370"]["worst3"])
        log_experiment(
            log_path,
            run_id=f"full_famA_v1_{args.pool_mode}_{args.precip_mode}_M{M}",
            family="FamilyA_QDM_v1",
            resolution="full_192x288",
            M_realizations=M,
            seed_tier="TUNE_1000",
            main_rnNSE_mean=mean_m,
            main_rnNSE_ssp126=m_scores["ssp126"],
            main_rnNSE_ssp370=m_scores["ssp370"],
            main_rnNSE_ssp585=m_scores["ssp585"],
            uq_crps_nNSE_mean=mean_uq,
            worst3_indices=worst3,
            wall_sec=t_gen_total * (M / M_MAX),
            notes=f"alpha={args.ridge_alpha}, precip={args.precip_mode}, pool={args.pool_mode}",
            decision="KEEP" if M == M_MAX else "ABLATION",
        )
        summary[f"M{M}"] = {
            "mean_rnNSE": mean_m,
            "per_ssp": m_scores,
            "mean_uq_crps_nNSE": mean_uq,
            "uq_per_ssp": uq_scores,
            "details": m_details,
        }
        print(f"FULL FamilyA v1 M={M:2d}: main={mean_m:+.4f} {m_scores} | uq={mean_uq}")

    # Clean fold realizations before generating final SSP2-4.5 test realizations
    del fold_reals

    # Fit on all training scenarios (hist + ssp126 + ssp370 + ssp585) and predict SSP2-4.5
    print(f"Generating SSP2-4.5 M={M_MAX} realizations on full 192x288...")
    emu_all = FamilyAQDMEmulator(
        ridge_alpha=args.ridge_alpha,
        precip_mode=args.precip_mode,
        pool_mode=args.pool_mode,
        pool_min_year=1950,
    ).fit([bundles["hist"], bundles["ssp126"], bundles["ssp370"], bundles["ssp585"]], doy_clim=doy_clim)

    tb = bundles["ssp245"]
    dist_245 = emu_all.predict_for_forcing(tb["rf"])
    np.savez(
        metrics_dir / "test_famA_v1_ssp245.npz",
        **{k: v.astype(np.float32) for k, v in dist_245.items()},
    )

    from climx_emu.indices import compute_indices_fast

    n_y245 = len(time_metas["ssp245"]["unique_years"])
    reals_245 = {
        k: np.empty((M_MAX, n_y245, len(lats), len(lons)), dtype=np.float32)
        for k in OFFICIAL_15
    }
    for mi in range(M_MAX):
        seed = int(CONFIRM_SEEDS[mi % len(CONFIRM_SEEDS)] + (mi // len(CONFIRM_SEEDS)) * 100)
        daily_m = emu_all.synthesize_daily_realization(
            dist_245, tb["rf"], tb["rf_years"], tb["years"], tb["months"], tb["doys"], daily_sources, seed=seed
        )
        idx_m = compute_indices_fast(daily_m, time_metas["ssp245"], thresholds)
        for k in OFFICIAL_15:
            reals_245[k][mi] = idx_m[k].astype(np.float32)
        del daily_m, idx_m

    ver = _save_submissions(
        reals_245,
        time_metas["ssp245"]["unique_years"],
        lats,
        lons,
        sub_dir / f"full_main_famA_v1_M{M_MAX}.parquet",
        sub_dir / f"full_uq_famA_v1_M{M_MAX}.parquet",
    )
    (reports_dir / "full_famA_smoke_ver.json").write_text(json.dumps(ver, indent=2))
    (metrics_dir / "full_famA_v1.json").write_text(json.dumps(summary, indent=2))
    print(f"FULL FAMILY A COMPLETE in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
