"""Phase 3A: Lite 3-fold LOSO baselines, Family A v0 (M=1,5,10,20), and Main+UQ smoke submissions."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from climx_emu.cv import CONFIRM_SEEDS, LOSO_FOLDS, TUNE_SEEDS
from climx_emu.experiment import log_experiment
from climx_emu.indices import (
    OFFICIAL_15,
    build_time_metadata,
    compute_historical_thresholds,
    compute_indices_fast,
)
from climx_emu.io import (
    TARGET_VARS,
    extract_annual_forcing_table,
    load_climx_datasets,
)
from climx_emu.metrics import (
    build_climatology_base_crps,
    compute_empirical_quantiles,
    score_main_detailed,
    score_main_official,
    score_uq_detailed,
    upscale_indices_lite_to_full,
)
from climx_emu.models.baselines import ClimatologyEmulator, DeterministicLPSEmulator
from climx_emu.models.family_a import FamilyAPatternAnalogEmulator
from climx_emu.verify_submission import (
    MAIN_COLUMNS,
    QUANTILE_LEVELS,
    UQ_INDEX_COLUMNS,
    verify_main_submission,
    verify_uq_submission,
)


def _prepare_scenario_bundle(name: str, ds_sc, ds_hist=None) -> dict:
    times = ds_sc["time"].values
    years = np.array([int(t.year) for t in times], dtype=np.int32)
    months = np.array([int(t.month) for t in times], dtype=np.int32)
    doys = np.array([int(t.dayofyr) for t in times], dtype=np.int32)
    rf = extract_annual_forcing_table(ds_sc, ds_hist=ds_hist)
    daily = {}
    if all(v in ds_sc for v in TARGET_VARS):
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


def _build_full_submission_grid(
    indices_dict: dict[str, np.ndarray],
    quantiles_dict: dict[str, np.ndarray],
    years_unique: np.ndarray,
    full_lat: np.ndarray,
    full_lon: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_years = len(years_unique)
    n_lat = len(full_lat)
    n_lon = len(full_lon)
    n_rows = n_years * n_lat * n_lon
    row_ids = np.arange(n_rows, dtype=np.int64)

    # Main Track DataFrame (4,755,456 x 16)
    main_data: dict[str, np.ndarray] = {"row_id": row_ids}
    for col in OFFICIAL_15:
        main_data[col] = np.asarray(indices_dict[col], dtype=np.float32).ravel()
    df_main = pd.DataFrame(main_data, columns=MAIN_COLUMNS)

    # UQ Track DataFrame (4,755,456 x 139) matching reports/uq_schema.json
    time_strs = np.array([f"{int(y):04d}-01-01" for y in years_unique], dtype=object)
    time_col = np.repeat(time_strs, n_lat * n_lon)
    lat_grid = np.repeat(full_lat.astype(np.float64), n_lon)
    lon_grid = np.tile(full_lon.astype(np.float64), n_lat)
    lat_col = np.tile(lat_grid, n_years)
    lon_col = np.tile(lon_grid, n_years)

    uq_data: dict[str, np.ndarray] = {
        "row_id": row_ids,
        "time": time_col,
        "lat": lat_col,
        "lon": lon_col,
    }
    for col in UQ_INDEX_COLUMNS:
        q_arr = np.asarray(quantiles_dict[col], dtype=np.float32)  # (86, 192, 288, 9)
        for qi, q in enumerate(QUANTILE_LEVELS):
            uq_data[f"{col}_{q}"] = q_arr[..., qi].ravel()
    df_uq = pd.DataFrame(uq_data)
    return df_main, df_uq


def main() -> None:
    t_all = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    reports_dir = root / "reports"
    metrics_dir = reports_dir / "metrics"
    sub_dir = root / "submissions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "experiment_log.csv"

    ds_all = load_climx_datasets(root / "data" / "raw", variant="lite", load_targets=True)
    lats = ds_all.test_ssp245_forcings["lat"].values.astype(np.float64)
    lons = ds_all.test_ssp245_forcings["lon"].values.astype(np.float64)

    thresholds = compute_historical_thresholds(ds_all.hist)
    bundles = {
        "hist": _prepare_scenario_bundle("hist", ds_all.hist, ds_hist=None),
        "ssp126": _prepare_scenario_bundle("ssp126", ds_all.train_ssps["ssp126"], ds_hist=ds_all.hist),
        "ssp370": _prepare_scenario_bundle("ssp370", ds_all.train_ssps["ssp370"], ds_hist=ds_all.hist),
        "ssp585": _prepare_scenario_bundle("ssp585", ds_all.train_ssps["ssp585"], ds_hist=ds_all.hist),
    }
    test_bundle = _prepare_scenario_bundle("ssp245", ds_all.test_ssp245_forcings, ds_hist=ds_all.hist)

    time_metas = {
        sc: build_time_metadata(bundles[sc]["times"], thresholds["dayofyear"])
        for sc in ("ssp126", "ssp370", "ssp585")
    }
    tmeta_245 = build_time_metadata(test_bundle["times"], thresholds["dayofyear"])

    # Compute GT indices on lite & upscaled 192x288 for official rnNSE / crps_nNSE
    gt_lite = {
        sc: compute_indices_fast(bundles[sc]["daily"], time_metas[sc], thresholds)
        for sc in ("ssp126", "ssp370", "ssp585")
    }
    gt_full = {
        sc: upscale_indices_lite_to_full(gt_lite[sc], lats, lons)
        for sc in ("ssp126", "ssp370", "ssp585")
    }

    # Historical climatology baseline CRPS (1961-2014) on full upscaled grid
    hist_sub = ds_all.hist.sel(time=slice("1961-01-01", "2014-12-30"))
    hist_daily = {v: hist_sub[v].transpose("time", "lat", "lon").values.astype(np.float32) for v in TARGET_VARS}
    hist_tmeta = build_time_metadata(hist_sub["time"].values, thresholds["dayofyear"])
    hist_idx_lite = compute_indices_fast(hist_daily, hist_tmeta, thresholds)
    hist_idx_full = upscale_indices_lite_to_full(hist_idx_lite, lats, lons)
    base_crps_full = {
        sc: build_climatology_base_crps(gt_full[sc], hist_idx_full)
        for sc in ("ssp126", "ssp370", "ssp585")
    }

    results_summary: dict[str, dict] = {}

    # 1. Baseline 0: Climatology
    t0 = time.perf_counter()
    clim = ClimatologyEmulator().fit(bundles["hist"]["daily"], bundles["hist"]["doys"])
    clim_scores = {}
    clim_details = {}
    for fold in LOSO_FOLDS:
        vsc = fold.val_scenario
        pred_daily = clim.predict(bundles[vsc]["doys"])
        pred_lite = compute_indices_fast(pred_daily, time_metas[vsc], thresholds)
        pred_full = upscale_indices_lite_to_full(pred_lite, lats, lons)
        det = score_main_detailed(gt_full[vsc], pred_full)
        off_s = score_main_official(gt_full[vsc], pred_full)
        assert abs(off_s - det["rnNSE"]) < 1e-10
        clim_scores[vsc] = det["rnNSE"]
        clim_details[vsc] = det
    w_clim = time.perf_counter() - t0
    mean_clim = float(np.mean(list(clim_scores.values())))
    worst3_clim = ", ".join(f"{k}:{v:.3f}" for k, v in clim_details["fold_ssp370" if "fold_ssp370" in clim_details else "ssp370"]["worst3"])
    log_experiment(
        log_path,
        run_id="baseline_climatology_lite",
        family="Baseline0_Climatology",
        resolution="lite_12x18_upscaled",
        M_realizations=1,
        seed_tier="deterministic",
        main_rnNSE_mean=mean_clim,
        main_rnNSE_ssp126=clim_scores["ssp126"],
        main_rnNSE_ssp370=clim_scores["ssp370"],
        main_rnNSE_ssp585=clim_scores["ssp585"],
        uq_crps_nNSE_mean=None,
        worst3_indices=worst3_clim,
        wall_sec=w_clim,
        notes="DOY historical mean daily fields",
        decision="BASELINE",
    )
    results_summary["baseline_climatology"] = {"mean_rnNSE": mean_clim, "per_ssp": clim_scores, "details": clim_details}
    print(f"Climatology LOSO mean rnNSE = {mean_clim:+.4f} ({clim_scores})")

    # 2. Baseline 1: Deterministic 2-box LPS
    t0 = time.perf_counter()
    lps_scores = {}
    lps_details = {}
    for fold in LOSO_FOLDS:
        vsc = fold.val_scenario
        tr = [bundles[s] for s in fold.train_scenarios]
        lps = DeterministicLPSEmulator(ridge_alpha=1e-2).fit(tr, lats)
        vb = bundles[vsc]
        pred_daily = lps.predict(vb["rf"], vb["rf_years"], vb["years"], vb["months"])
        pred_lite = compute_indices_fast(pred_daily, time_metas[vsc], thresholds)
        pred_full = upscale_indices_lite_to_full(pred_lite, lats, lons)
        det = score_main_detailed(gt_full[vsc], pred_full)
        lps_scores[vsc] = det["rnNSE"]
        lps_details[vsc] = det
    w_lps = time.perf_counter() - t0
    mean_lps = float(np.mean(list(lps_scores.values())))
    worst3_lps = ", ".join(f"{k}:{v:.3f}" for k, v in lps_details["ssp370"]["worst3"])
    log_experiment(
        log_path,
        run_id="baseline_lps_lite",
        family="Baseline1_DetLPS",
        resolution="lite_12x18_upscaled",
        M_realizations=1,
        seed_tier="deterministic",
        main_rnNSE_mean=mean_lps,
        main_rnNSE_ssp126=lps_scores["ssp126"],
        main_rnNSE_ssp370=lps_scores["ssp370"],
        main_rnNSE_ssp585=lps_scores["ssp585"],
        uq_crps_nNSE_mean=None,
        worst3_indices=worst3_lps,
        wall_sec=w_lps,
        notes="Monthly Ridge pattern scaling on 2-box tas_gm",
        decision="BASELINE",
    )
    results_summary["baseline_lps"] = {"mean_rnNSE": mean_lps, "per_ssp": lps_scores, "details": lps_details}
    print(f"DetLPS LOSO mean rnNSE = {mean_lps:+.4f} ({lps_scores})")

    # 3. Family A v0 across M = 1, 5, 10, 20 realizations
    daily_sources = {sc: bundles[sc]["daily"] for sc in ("hist", "ssp126", "ssp370", "ssp585")}
    M_MAX = 20
    m_eval_list = [1, 5, 10, 20]
    famA_fold_reals: dict[str, dict[str, np.ndarray]] = {}
    t_fit_gen_start = time.perf_counter()
    for fi, fold in enumerate(LOSO_FOLDS):
        vsc = fold.val_scenario
        tr = [bundles[s] for s in fold.train_scenarios]
        famA = FamilyAPatternAnalogEmulator(ridge_alpha=5.0, pool_min_year=1950).fit(tr)
        vb = bundles[vsc]

        reals_by_idx: dict[str, list[np.ndarray]] = {k: [] for k in OFFICIAL_15}
        for m_i in range(M_MAX):
            seed = int(TUNE_SEEDS[m_i] + fi * 100)
            daily_m = famA.generate_realization(
                vb["rf"], vb["rf_years"], vb["years"], vb["months"], daily_sources, seed=seed
            )
            idx_m = compute_indices_fast(daily_m, time_metas[vsc], thresholds)
            for k in OFFICIAL_15:
                reals_by_idx[k].append(idx_m[k])
        famA_fold_reals[vsc] = {k: np.stack(v, axis=0) for k, v in reals_by_idx.items()}
    t_fit_gen = time.perf_counter() - t_fit_gen_start

    for M in m_eval_list:
        t0 = time.perf_counter()
        m_scores = {}
        m_details = {}
        uq_scores = {}
        for fold in LOSO_FOLDS:
            vsc = fold.val_scenario
            reals_sub = {k: famA_fold_reals[vsc][k][:M] for k in OFFICIAL_15}
            mean_lite = {k: reals_sub[k].mean(axis=0) for k in OFFICIAL_15}
            mean_full = upscale_indices_lite_to_full(mean_lite, lats, lons)
            det = score_main_detailed(gt_full[vsc], mean_full)
            m_scores[vsc] = det["rnNSE"]
            m_details[vsc] = det

            if M >= 5:
                # Upscale each realization then compute empirical quantiles for official UQ scoring
                reals_full = {k: [] for k in OFFICIAL_15}
                for mi in range(M):
                    up_m = upscale_indices_lite_to_full({k: reals_sub[k][mi] for k in OFFICIAL_15}, lats, lons)
                    for k in OFFICIAL_15:
                        reals_full[k].append(up_m[k])
                pred_q = {k: compute_empirical_quantiles(np.stack(reals_full[k], axis=0)) for k in OFFICIAL_15}
                uq_scores[vsc] = score_uq_detailed(gt_full[vsc], base_crps_full[vsc], pred_q)["crps_nNSE"]

        w_m = time.perf_counter() - t0 + (t_fit_gen * (M / M_MAX))
        mean_m = float(np.mean(list(m_scores.values())))
        mean_uq = float(np.mean(list(uq_scores.values()))) if uq_scores else None
        worst3_m = ", ".join(f"{k}:{v:.3f}" for k, v in m_details["ssp370"]["worst3"])
        log_experiment(
            log_path,
            run_id=f"family_a_v0_M{M}_lite",
            family="FamilyA_PatternAnalog",
            resolution="lite_12x18_upscaled",
            M_realizations=M,
            seed_tier="TUNE_1000",
            main_rnNSE_mean=mean_m,
            main_rnNSE_ssp126=m_scores["ssp126"],
            main_rnNSE_ssp370=m_scores["ssp370"],
            main_rnNSE_ssp585=m_scores["ssp585"],
            uq_crps_nNSE_mean=mean_uq,
            worst3_indices=worst3_m,
            wall_sec=w_m,
            notes=f"2-box GHG + aerosol Ridge pattern scaling + coherent year analog (M={M})",
            decision="KEEP" if M == 20 else "ABLATION",
        )
        results_summary[f"family_a_v0_M{M}"] = {
            "mean_rnNSE": mean_m,
            "per_ssp": m_scores,
            "mean_uq_crps_nNSE": mean_uq,
            "uq_per_ssp": uq_scores,
            "details": m_details,
        }
        print(f"FamilyA v0 M={M:2d}: main_rnNSE={mean_m:+.4f} {m_scores} | uq_crps_nNSE={mean_uq}")

    (metrics_dir / "phase3a_lite.json").write_text(json.dumps(results_summary, indent=2), encoding="utf-8")

    # 4. Generate end-to-end lite smoke submissions for SSP2-4.5 (fit on hist + all 3 train SSPs)
    print("Generating SSP2-4.5 smoke submissions (Main + UQ) with M=20 CONFIRM_SEEDS...")
    famA_full_fit = FamilyAPatternAnalogEmulator(ridge_alpha=5.0, pool_min_year=1950).fit(
        [bundles["hist"], bundles["ssp126"], bundles["ssp370"], bundles["ssp585"]]
    )
    reals_245_lite: dict[str, list[np.ndarray]] = {k: [] for k in OFFICIAL_15}
    for mi in range(20):
        daily_m = famA_full_fit.generate_realization(
            test_bundle["rf"],
            test_bundle["rf_years"],
            test_bundle["years"],
            test_bundle["months"],
            daily_sources,
            seed=int(CONFIRM_SEEDS[mi]),
        )
        idx_m = compute_indices_fast(daily_m, tmeta_245, thresholds)
        for k in OFFICIAL_15:
            reals_245_lite[k].append(idx_m[k])

    reals_245_full = {k: [] for k in OFFICIAL_15}
    for mi in range(20):
        up_m = upscale_indices_lite_to_full({k: reals_245_lite[k][mi] for k in OFFICIAL_15}, lats, lons)
        for k in OFFICIAL_15:
            reals_245_full[k].append(up_m[k])

    main_245_full = {k: np.stack(reals_245_full[k], axis=0).mean(axis=0) for k in OFFICIAL_15}
    uq_245_full = {k: compute_empirical_quantiles(np.stack(reals_245_full[k], axis=0)) for k in OFFICIAL_15}

    from climx_emu.metrics import _load_official_constants

    _, _, full_lat, full_lon = _load_official_constants()
    df_main, df_uq = _build_full_submission_grid(
        main_245_full, uq_245_full, tmeta_245["unique_years"], full_lat, full_lon
    )

    main_pq = sub_dir / "smoke_main_famA_lite.parquet"
    uq_pq = sub_dir / "smoke_uq_famA_lite.parquet"
    df_main.to_parquet(main_pq, index=False, compression="snappy", engine="pyarrow")
    df_uq.to_parquet(uq_pq, index=False, compression="snappy", engine="pyarrow")

    ver_main = verify_main_submission(main_pq)
    ver_uq = verify_uq_submission(uq_pq, schema_json=reports_dir / "uq_schema.json")
    smoke_ver = {
        "main": ver_main,
        "uq": ver_uq,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
    }
    (reports_dir / "smoke_verification.json").write_text(json.dumps(smoke_ver, indent=2), encoding="utf-8")
    print(f"Smoke submissions verified! Main={ver_main['size_mb']} MB, UQ={ver_uq['size_mb']} MB")


if __name__ == "__main__":
    main()
