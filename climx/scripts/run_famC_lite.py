"""Phase 3B/C: Family C (Spatial-EOF + Linear/RBF KernelRidge), kernel-sigma check, and legal daily-field blend."""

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
)
from climx_emu.models.family_a_qdm import (
    FamilyAQDMEmulator,
    compute_qdm_monthly_stats,
    compute_smooth_doy_climatology,
)
from climx_emu.models.family_c_eof import (
    FamilyCSpatialEOFEmulator,
    blend_distributional_params,
    make_blended_synthesizer,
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


def _score_predictions(
    run_id: str,
    family_name: str,
    notes: str,
    fold_items: list[tuple[str, FamilyAQDMEmulator, dict, np.ndarray]],
    bundles: dict,
    daily_sources: dict,
    time_metas: dict,
    thresholds: dict,
    gt_full: dict,
    base_crps_full: dict,
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
    log_path: Path,
    M: int,
    t0: float,
    compute_uq: bool = True,
) -> dict:
    m_scores = {}
    m_details = {}
    uq_scores: dict[str, float] = {}

    for fi, (vsc, synth, dist_tgt, pool_mat) in enumerate(fold_items):
        vb = bundles[vsc]
        reals_lite: dict[str, list[np.ndarray]] = {k: [] for k in OFFICIAL_15}
        for mi in range(M):
            seed = int(TUNE_SEEDS[mi % len(TUNE_SEEDS)] + fi * 100 + mi * 17)
            daily_m = synth.synthesize_daily_realization(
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
        mean_full = _fast_upscale_dict({k: stack_lite[k].mean(axis=0) for k in OFFICIAL_15}, lat_idx, lon_idx)
        det = score_main_detailed(gt_full[vsc], mean_full)
        m_scores[vsc] = det["rnNSE"]
        m_details[vsc] = det

        if compute_uq:
            q_full = _fast_upscale_dict(
                {k: compute_empirical_quantiles(stack_lite[k]) for k in OFFICIAL_15}, lat_idx, lon_idx
            )
            uq_scores[vsc] = score_uq_detailed(gt_full[vsc], base_crps_full[vsc], q_full)["crps_nNSE"]

    wall = time.perf_counter() - t0
    m_mean = float(np.mean(list(m_scores.values())))
    uq_mean = float(np.mean(list(uq_scores.values()))) if compute_uq else None
    per_idx_avg = {
        idx: float(np.mean([m_details[sc]["per_index_nnse"][idx] for sc in m_details]))
        for idx in OFFICIAL_15
    }
    worst3 = sorted(per_idx_avg.items(), key=lambda kv: kv[1])[:3]
    worst3_str = ",".join(f"{k}:{v:.3f}" for k, v in worst3)

    log_experiment(
        log_path,
        run_id=run_id,
        family=family_name,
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
    uq_str = f"{uq_mean:.4f}" if uq_mean is not None else "skip"
    print(
        f"[{run_id}] main={m_mean:.4f} (126={m_scores['ssp126']:.4f}, 370={m_scores['ssp370']:.4f}, 585={m_scores['ssp585']:.4f}) "
        f"| uq={uq_str} | worst3=[{worst3_str}] | {wall:.1f}s",
        flush=True,
    )
    return {
        "run_id": run_id,
        "family": family_name,
        "main_mean": m_mean,
        "main_by_sc": m_scores,
        "uq_mean": uq_mean,
        "uq_by_sc": uq_scores if compute_uq else {},
        "per_index_mean": per_idx_avg,
        "worst3": worst3,
        "wall_sec": wall,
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

    time_metas = {
        sc: build_time_metadata(bundles[sc]["times"], thresholds["dayofyear"])
        for sc in ("ssp126", "ssp370", "ssp585")
    }
    gt_full = {
        sc: _fast_upscale_dict(compute_indices_fast(bundles[sc]["daily"], time_metas[sc], thresholds), lat_idx, lon_idx)
        for sc in ("ssp126", "ssp370", "ssp585")
    }
    hist_sub = ds_hist.sel(time=slice("1961-01-01", "2014-12-30"))
    hist_daily = {v: hist_sub[v].transpose("time", "lat", "lon").values.astype(np.float32) for v in TARGET_VARS}
    hist_tmeta = build_time_metadata(hist_sub["time"].values, thresholds["dayofyear"])
    hist_idx_full = _fast_upscale_dict(compute_indices_fast(hist_daily, hist_tmeta, thresholds), lat_idx, lon_idx)
    base_crps_full = {sc: build_climatology_base_crps(gt_full[sc], hist_idx_full) for sc in ("ssp126", "ssp370", "ssp585")}

    log_path = root / "reports" / "experiment_log.csv"
    runs: list[dict] = []

    # Winning Family A v2 baseline (ghg2, a=50, stratified, M=20 -> 0.1722 at sigma=0.8)
    fam_a_base_kw = {
        "precip_mode": "P2",
        "pool_mode": "temp_weighted",
        "forcing_mode": "ghg2",
        "ridge_alpha": 50.0,
        "sampling_mode": "stratified",
    }
    sigma_scores: dict[float, float] = {0.8: 0.1722190967154079}
    v2_path = root / "reports" / "metrics" / "phase3a_v2_lite.json"
    if v2_path.exists():
        for entry in json.loads(v2_path.read_text(encoding="utf-8")):
            if entry["run_id"] == "famA_v2_ghg2_a50_strat_m20":
                sigma_scores[0.8] = float(entry["main_mean"])

    # 1. Quick 2-point temp_kernel_sigma check at M=20 stratified
    for sig in [1.5, 2.5]:
        t0 = time.perf_counter()
        fold_items = []
        for fi, fold in enumerate(LOSO_FOLDS):
            vsc = fold.val_scenario
            tr = [bundles[s] for s in fold.train_scenarios]
            emu = FamilyAQDMEmulator(**{**fam_a_base_kw, "temp_kernel_sigma": sig}).fit(tr, doy_clim=doy_clim)
            vb = bundles[vsc]
            dist_tgt = emu.predict_for_forcing(vb["rf"])
            pool_mat = emu.sample_pool_matrix(vb["rf"], len(vb["rf_years"]), 20, seed=int(TUNE_SEEDS[0] + fi * 1000))
            fold_items.append((vsc, emu, dist_tgt, pool_mat))
        r = _score_predictions(
            f"famA_v2_ghg2_a50_sig{sig}_strat_m20",
            "FamilyA_QDM_v2",
            f"forcing=ghg2, alpha=50, sigma={sig}, stratified, M=20",
            fold_items,
            bundles,
            daily_sources,
            time_metas,
            thresholds,
            gt_full,
            base_crps_full,
            lat_idx,
            lon_idx,
            log_path,
            M=20,
            t0=t0,
            compute_uq=False,
        )
        r["temp_kernel_sigma"] = sig
        runs.append(r)
        sigma_scores[sig] = float(r["main_mean"])

    best_sigma = max(sigma_scores, key=lambda s: sigma_scores[s])
    print(f"--> Best temp_kernel_sigma at M=20: {best_sigma} (scores={sigma_scores})", flush=True)

    # 2. Targeted 6-point Family C sweep at M=20 stratified (compute_uq=False)
    famc_grid = [
        (12, 0.25, 20.0),
        (24, 0.25, 20.0),
        (48, 0.25, 20.0),
        (24, 0.0, 20.0),
        (24, 0.5, 20.0),
        (24, 0.25, 50.0),
    ]
    best_c_score = -1e9
    best_c_cfg = {"n_eofs": 24, "rbf_weight": 0.25, "ridge_alpha": 20.0}
    for n_eofs, rbf_w, alpha in famc_grid:
        t0 = time.perf_counter()
        fold_items = []
        for fi, fold in enumerate(LOSO_FOLDS):
            vsc = fold.val_scenario
            tr = [bundles[s] for s in fold.train_scenarios]
            emu_c = FamilyCSpatialEOFEmulator(
                lats,
                n_eofs=n_eofs,
                ridge_alpha=alpha,
                rbf_weight=rbf_w,
                forcing_mode="ghg2",
                temp_kernel_sigma=best_sigma,
                sampling_mode="stratified",
            ).fit(tr, doy_clim=doy_clim)
            vb = bundles[vsc]
            dist_tgt = emu_c.predict_for_forcing(vb["rf"])
            pool_mat = emu_c.sample_pool_matrix(vb["rf"], len(vb["rf_years"]), 20, seed=int(TUNE_SEEDS[0] + fi * 1000))
            assert emu_c._synth is not None
            fold_items.append((vsc, emu_c._synth, dist_tgt, pool_mat))

        r = _score_predictions(
            f"famC_ghg2_eof{n_eofs}_rbf{int(round(rbf_w*100))}_a{int(alpha)}_strat_m20",
            "FamilyC_EOF",
            f"ghg2, n_eofs={n_eofs}, rbf_w={rbf_w}, alpha={alpha}, sigma={best_sigma}, M=20",
            fold_items,
            bundles,
            daily_sources,
            time_metas,
            thresholds,
            gt_full,
            base_crps_full,
            lat_idx,
            lon_idx,
            log_path,
            M=20,
            t0=t0,
            compute_uq=False,
        )
        cfg = {"n_eofs": n_eofs, "rbf_weight": rbf_w, "ridge_alpha": alpha}
        r["cfg"] = cfg
        runs.append(r)
        if r["main_mean"] > best_c_score:
            best_c_score = float(r["main_mean"])
            best_c_cfg = cfg

    print(f"--> Best Family C config: {best_c_cfg} (main={best_c_score:.4f})", flush=True)

    # 3. Fit Family A v2 & best Family C once per fold for M=40 blend sweep + M=80 confirmation
    fam_a_kw = {**fam_a_base_kw, "temp_kernel_sigma": best_sigma}
    fit_folds = []
    for fi, fold in enumerate(LOSO_FOLDS):
        vsc = fold.val_scenario
        tr = [bundles[s] for s in fold.train_scenarios]
        emu_a = FamilyAQDMEmulator(**fam_a_kw).fit(tr, doy_clim=doy_clim)
        emu_c = FamilyCSpatialEOFEmulator(
            lats,
            n_eofs=best_c_cfg["n_eofs"],
            ridge_alpha=best_c_cfg["ridge_alpha"],
            rbf_weight=best_c_cfg["rbf_weight"],
            forcing_mode="ghg2",
            temp_kernel_sigma=best_sigma,
            sampling_mode="stratified",
        ).fit(tr, doy_clim=doy_clim)
        vb = bundles[vsc]
        dist_a = emu_a.predict_for_forcing(vb["rf"])
        dist_c = emu_c.predict_for_forcing(vb["rf"])
        pool_mat80 = emu_a.sample_pool_matrix(vb["rf"], len(vb["rf_years"]), 80, seed=int(TUNE_SEEDS[0] + fi * 1000))
        fit_folds.append((vsc, emu_a, emu_c, dist_a, dist_c, pool_mat80))

    blend_m40_scores: dict[float, float] = {}
    for wa in [0.0, 0.3, 0.5, 0.7, 1.0]:
        t0 = time.perf_counter()
        fold_items = []
        for vsc, emu_a, emu_c, dist_a, dist_c, pool_mat80 in fit_folds:
            assert emu_c._synth is not None
            if wa >= 1.0 - 1e-9:
                synth, dist_b = emu_a, dist_a
            elif wa <= 1e-9:
                synth, dist_b = emu_c._synth, dist_c
            else:
                synth = make_blended_synthesizer(emu_a, emu_c._synth, wa)
                dist_b = blend_distributional_params(dist_a, dist_c, wa)
            fold_items.append((vsc, synth, dist_b, pool_mat80[:40]))

        fam_label = "FamilyC_EOF" if wa == 0.0 else ("FamilyA_QDM_v2" if wa == 1.0 else "Blend_AC_DailyDist")
        r = _score_predictions(
            f"blendAC_wA{int(round(wa * 100)):03d}_strat_m40",
            fam_label,
            f"w_A={wa:.2f}, w_C={1.0 - wa:.2f}, sigma={best_sigma}, M=40, stratified",
            fold_items,
            bundles,
            daily_sources,
            time_metas,
            thresholds,
            gt_full,
            base_crps_full,
            lat_idx,
            lon_idx,
            log_path,
            M=40,
            t0=t0,
            compute_uq=True,
        )
        r["w_A"] = wa
        runs.append(r)
        blend_m40_scores[wa] = float(r["main_mean"])

    best_wa = max(blend_m40_scores, key=lambda w: blend_m40_scores[w])
    print(f"--> Best blend weight w_A at M=40: {best_wa} (scores={blend_m40_scores})", flush=True)

    # M=80 confirmation for pure Family C (w_A=0.0), winning blend (if not 0/1), and pure Family A if sigma != 0.8
    confirm_weights = [0.0]
    if best_wa not in confirm_weights and not (abs(best_wa - 1.0) < 1e-9 and abs(best_sigma - 0.8) < 1e-9):
        confirm_weights.append(best_wa)
    if abs(best_sigma - 0.8) > 1e-9 and 1.0 not in confirm_weights:
        confirm_weights.append(1.0)

    for wa in confirm_weights:
        t0 = time.perf_counter()
        fold_items = []
        for vsc, emu_a, emu_c, dist_a, dist_c, pool_mat80 in fit_folds:
            assert emu_c._synth is not None
            if wa >= 1.0 - 1e-9:
                synth, dist_b = emu_a, dist_a
            elif wa <= 1e-9:
                synth, dist_b = emu_c._synth, dist_c
            else:
                synth = make_blended_synthesizer(emu_a, emu_c._synth, wa)
                dist_b = blend_distributional_params(dist_a, dist_c, wa)
            fold_items.append((vsc, synth, dist_b, pool_mat80))

        fam_label = "FamilyC_EOF" if wa == 0.0 else ("FamilyA_QDM_v2" if wa == 1.0 else "Blend_AC_DailyDist")
        r = _score_predictions(
            f"blendAC_wA{int(round(wa * 100)):03d}_strat_m80",
            fam_label,
            f"w_A={wa:.2f}, w_C={1.0 - wa:.2f}, sigma={best_sigma}, M=80, stratified",
            fold_items,
            bundles,
            daily_sources,
            time_metas,
            thresholds,
            gt_full,
            base_crps_full,
            lat_idx,
            lon_idx,
            log_path,
            M=80,
            t0=t0,
            compute_uq=True,
        )
        r["w_A"] = wa
        runs.append(r)

    summary = {
        "best_sigma": best_sigma,
        "sigma_scores_m20": sigma_scores,
        "best_c_cfg": best_c_cfg,
        "best_blend_wA": best_wa,
        "blend_scores_m40": blend_m40_scores,
        "runs": runs,
    }
    out_path = root / "reports" / "metrics" / "famC_lite.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
