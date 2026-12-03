"""Full-grid (192x288) Family B v2 ResUNet GPU training, zero-mmap lazy-QDM, and pool-grouped batch synthesis."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import numpy as np
import torch

from climx_emu.cache_io import load_full_cache
from climx_emu.cv import CONFIRM_SEEDS, LOSO_FOLDS, TUNE_SEEDS
from climx_emu.experiment import log_experiment
from climx_emu.indices import OFFICIAL_15
from climx_emu.metrics import (
    _load_official_constants,
    build_climatology_base_crps,
    compute_empirical_quantiles,
    score_main_detailed,
    score_uq_detailed,
)
from climx_emu.models.family_a_qdm import FamilyAQDMEmulator, _malloc_trim
from climx_emu.models.family_b_unet import FamilyBResUNetEmulator
from run_full_famA import _save_submissions


def _try_load_cached_dist(path: Path, expected_years: int) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    try:
        with np.load(path) as zf:
            if "tas_q5" not in zf.files or "pr_mean" not in zf.files:
                return None
            out = {k: zf[k].astype(np.float32) for k in zf.files}
        if out["tas_q5"].shape[0] != expected_years:
            return None
        if not all(np.isfinite(v).all() for v in out.values()):
            return None
        return out
    except Exception:
        return None


def _train_and_predict_famB_with_lazy_qdm(
    cache_dir: Path,
    train_names: tuple[str, ...],
    bundles: dict,
    doy_clim: dict,
    rf_target: dict,
    lats: np.ndarray,
    lons: np.ndarray,
    ar6_mask: np.ndarray,
    args: argparse.Namespace,
    seed_list: list[int],
    cached_dist_path: Path | None = None,
) -> tuple[FamilyAQDMEmulator, dict[str, np.ndarray]]:
    """Load qdm_stats only for `train_names`, fit pool helper + ResUNet ensemble, predict target, and free qdm_stats."""
    tr_temp = []
    for s in train_names:
        with np.load(cache_dir / f"qdm_stats_{s}.npz") as zf:
            qdm_st = {k: zf[k] for k in zf.files}
        tr_temp.append({**bundles[s], "qdm_stats": qdm_st})

    famA_pool = FamilyAQDMEmulator(
        ridge_alpha=50.0,
        precip_mode="P2",
        pool_mode="temp_weighted",
        pool_min_year=1950,
        temp_kernel_sigma=0.8,
        forcing_mode=args.forcing_mode,
        sampling_mode="stratified",
        keep_ls_pool=False,
    ).fit(tr_temp, doy_clim=doy_clim)

    if cached_dist_path is not None:
        cached = _try_load_cached_dist(cached_dist_path, len(rf_target["f_fast_4yr"]))
        if cached is not None:
            print(f"    Reusing verified cached ResUNet predictions from {cached_dist_path.name}", flush=True)
            del tr_temp
            gc.collect()
            _malloc_trim()
            return famA_pool, cached

    dist_accum: dict[str, np.ndarray] | None = None
    for s_i, seed_val in enumerate(seed_list):
        t_ep = time.perf_counter()
        emu_b = FamilyBResUNetEmulator(
            lats,
            lons,
            ar6_mask,
            base_ch=args.base_ch,
            lr=args.lr,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=int(seed_val),
            forcing_mode=args.forcing_mode,
        ).fit(tr_temp)
        d_s = emu_b.predict_for_forcing(rf_target)
        if dist_accum is None:
            dist_accum = {k: v / float(len(seed_list)) for k, v in d_s.items()}
        else:
            for k in d_s:
                dist_accum[k] += d_s[k] / float(len(seed_list))
        del emu_b
        torch.cuda.empty_cache()
        gc.collect()
        print(
            f"    ResUNet seed {s_i+1}/{len(seed_list)} trained in {time.perf_counter() - t_ep:.1f}s",
            flush=True,
        )

    del tr_temp
    gc.collect()
    _malloc_trim()
    assert dist_accum is not None
    return famA_pool, dist_accum


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ch", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--forcing-mode", type=str, default="ghg2")
    parser.add_argument("--m-realizations", type=int, default=60)
    parser.add_argument("--n-ensemble-seeds", type=int, default=2)
    args = parser.parse_args()

    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "Family B requires CUDA GPU"
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch={torch.__version__}", flush=True)

    root = Path("/speed-scratch/o_iseri/climx")
    cache_dir = root / "data" / "cache"
    reports_dir = root / "reports"
    metrics_dir = reports_dir / "metrics"
    sub_dir = root / "submissions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "experiment_log_full.csv"

    cache = load_full_cache(cache_dir, load_qdm_stats=False, daily_sources_as_paths=True)
    lats, lons = cache["lats"], cache["lons"]
    thresholds = cache["thresholds"]
    doy_clim = cache["doy_clim"]
    bundles = cache["bundles"]
    time_metas = cache["time_metas"]
    gt_full = cache["gt_indices"]
    daily_sources = cache["daily_sources"]
    ar6_mask, _, _, _ = _load_official_constants()

    hist_years = time_metas["hist"]["unique_years"]
    hist_mask = hist_years >= 1961
    hist_idx_61_14 = {k: gt_full["hist"][k][hist_mask] for k in OFFICIAL_15}
    base_crps_full = {
        sc: build_climatology_base_crps(gt_full[sc], hist_idx_61_14)
        for sc in ("ssp126", "ssp370", "ssp585")
    }

    M = int(args.m_realizations)
    m_scores = {}
    m_details = {}
    uq_scores = {}

    for fi, fold in enumerate(LOSO_FOLDS):
        vsc = fold.val_scenario
        vb = bundles[vsc]
        seeds = [int(TUNE_SEEDS[s_i] + fi * 10) for s_i in range(args.n_ensemble_seeds)]
        print(f"  [{vsc}] Fitting FamilyB v2 ResUNet + pool helper...", flush=True)
        oof_path = metrics_dir / f"oof_famB_v2_{vsc}.npz"
        famA_pool, dist_accum = _train_and_predict_famB_with_lazy_qdm(
            cache_dir, fold.train_scenarios, bundles, doy_clim, vb["rf"], lats, lons, ar6_mask, args, seeds,
            cached_dist_path=oof_path,
        )
        if not oof_path.exists():
            np.savez(
                oof_path,
                **{k: v.astype(np.float32) for k, v in dist_accum.items()},
            )

        pool_mat = famA_pool.sample_pool_matrix(vb["rf"], len(vb["rf_years"]), M, seed=int(TUNE_SEEDS[0] + fi * 1000))
        reals_arr = famA_pool.synthesize_batch_indices(
            dist_accum,
            pool_mat,
            vb["rf_years"],
            vb["years"],
            vb["months"],
            vb["doys"],
            daily_sources,
            time_metas[vsc],
            thresholds,
        )

        mean_pred = {k: reals_arr[k].mean(axis=0) for k in OFFICIAL_15}
        det = score_main_detailed(gt_full[vsc], mean_pred)
        m_scores[vsc] = det["rnNSE"]
        m_details[vsc] = det
        pred_q = {k: compute_empirical_quantiles(reals_arr[k]) for k in OFFICIAL_15}
        uq_scores[vsc] = score_uq_detailed(gt_full[vsc], base_crps_full[vsc], pred_q)["crps_nNSE"]
        print(
            f"  [{vsc}] FamilyB v2 ResUNet M={M}: rnNSE={det['rnNSE']:+.4f} | uq={uq_scores[vsc]:+.4f} | worst3={det['worst3']}",
            flush=True,
        )
        del reals_arr, dist_accum, famA_pool, mean_pred, pred_q
        gc.collect()
        _malloc_trim()

    mean_m = float(np.mean(list(m_scores.values())))
    mean_uq = float(np.mean(list(uq_scores.values())))
    worst3 = ", ".join(f"{k}:{v:.3f}" for k, v in m_details["ssp370"]["worst3"])
    wall = time.perf_counter() - t_start
    log_experiment(
        log_path,
        run_id=f"full_famB_v2_{args.forcing_mode}_c{args.base_ch}_M{M}",
        family="FamilyB_PeriodicResUNet_v2",
        resolution="full_192x288",
        M_realizations=M,
        seed_tier="TUNE_1000",
        main_rnNSE_mean=mean_m,
        main_rnNSE_ssp126=m_scores["ssp126"],
        main_rnNSE_ssp370=m_scores["ssp370"],
        main_rnNSE_ssp585=m_scores["ssp585"],
        uq_crps_nNSE_mean=mean_uq,
        worst3_indices=worst3,
        wall_sec=wall,
        notes=f"forcing={args.forcing_mode}, base_ch={args.base_ch}, epochs={args.epochs}, seeds={args.n_ensemble_seeds}, stratified",
        decision="KEEP",
    )

    # Full-train fit on hist + ssp126 + ssp370 + ssp585 -> SSP2-4.5 test
    tb = bundles["ssp245"]
    seeds_test = [int(CONFIRM_SEEDS[s_i]) for s_i in range(args.n_ensemble_seeds)]
    print("Fitting full-data FamilyB v2 ResUNet for SSP2-4.5...", flush=True)
    famA_all, dist_245 = _train_and_predict_famB_with_lazy_qdm(
        cache_dir, ("hist", "ssp126", "ssp370", "ssp585"), bundles, doy_clim, tb["rf"], lats, lons, ar6_mask, args, seeds_test
    )
    np.savez(
        metrics_dir / "test_famB_v2_ssp245.npz",
        **{k: v.astype(np.float32) for k, v in dist_245.items()},
    )

    pool_mat245 = famA_all.sample_pool_matrix(tb["rf"], len(tb["rf_years"]), M, seed=int(CONFIRM_SEEDS[0]))
    reals_245 = famA_all.synthesize_batch_indices(
        dist_245,
        pool_mat245,
        tb["rf_years"],
        tb["years"],
        tb["months"],
        tb["doys"],
        daily_sources,
        time_metas["ssp245"],
        thresholds,
    )
    del famA_all, dist_245
    gc.collect()

    ver_b = _save_submissions(
        reals_245,
        time_metas["ssp245"]["unique_years"],
        lats,
        lons,
        sub_dir / f"full_main_famB_v2_M{M}.parquet",
        sub_dir / f"full_uq_famB_v2_M{M}.parquet",
    )
    (reports_dir / "full_famB_v2_ver.json").write_text(json.dumps(ver_b, indent=2))
    (metrics_dir / "full_famB_v2.json").write_text(
        json.dumps(
            {
                "mean_rnNSE": mean_m,
                "per_ssp": m_scores,
                "mean_uq_crps_nNSE": mean_uq,
                "uq_per_ssp": uq_scores,
                "details": m_details,
            },
            indent=2,
        )
    )
    print(f"FULL FAMILY B v2 COMPLETE in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
