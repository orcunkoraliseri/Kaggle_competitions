"""Full-grid (192x288) Family A v2 evaluation & zero-mmap lazy-QDM pipeline on Speed (ghg2, P2, stratified sampling)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import numpy as np

from climx_emu.cache_io import load_full_cache
from climx_emu.cv import CONFIRM_SEEDS, LOSO_FOLDS, TUNE_SEEDS
from climx_emu.experiment import log_experiment
from climx_emu.indices import OFFICIAL_15
from climx_emu.metrics import (
    build_climatology_base_crps,
    compute_empirical_quantiles,
    score_main_detailed,
    score_uq_detailed,
)
from climx_emu.models.family_a_qdm import FamilyAQDMEmulator, _malloc_trim
from run_full_famA import _save_submissions


def _fit_with_lazy_qdm(
    model_builder: Callable[[np.ndarray], object],
    lats: np.ndarray,
    cache_dir: Path,
    train_names: tuple[str, ...],
    bundles: dict,
    doy_clim: dict,
):
    """Temporarily load qdm_stats for `train_names`, fit model, and free qdm_stats before synthesis."""
    tr_temp = []
    for s in train_names:
        with np.load(cache_dir / f"qdm_stats_{s}.npz") as zf:
            qdm_st = {k: zf[k] for k in zf.files}
        tr_temp.append({**bundles[s], "qdm_stats": qdm_st})
    emu = model_builder(lats).fit(tr_temp, doy_clim=doy_clim)
    del tr_temp
    gc.collect()
    return emu


def run_full_emulator_pipeline(
    model_builder: Callable[[np.ndarray], object],
    model_tag: str,
    family_name: str,
    notes: str,
    m_max: int = 80,
) -> None:
    """
    Shared low-RAM full-grid (192x288) Speed pipeline:
      - Zero mmap RSS bloat (`daily_sources_as_paths=True` + direct .npy seek).
      - Lazy per-fold `qdm_stats` loading (`load_qdm_stats=False`).
      - Pool-grouped batch synthesis (`synthesize_batch_indices`) reading each pool year once per fold.
    """
    t_start = time.perf_counter()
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

    hist_years = time_metas["hist"]["unique_years"]
    hist_mask = hist_years >= 1961
    hist_idx_61_14 = {k: gt_full["hist"][k][hist_mask] for k in OFFICIAL_15}
    base_crps_full = {
        sc: build_climatology_base_crps(gt_full[sc], hist_idx_61_14)
        for sc in ("ssp126", "ssp370", "ssp585")
    }

    M_MAX = int(m_max)
    m_eval_list = sorted({m for m in (10, 20, 40, M_MAX) if m <= M_MAX})
    fold_results: dict[int, dict[str, dict]] = {
        M: {"m_scores": {}, "m_details": {}, "uq_scores": {}} for M in m_eval_list
    }

    t_gen_start = time.perf_counter()
    for fi, fold in enumerate(LOSO_FOLDS):
        vsc = fold.val_scenario
        t_f0 = time.perf_counter()
        emu = _fit_with_lazy_qdm(model_builder, lats, cache_dir, fold.train_scenarios, bundles, doy_clim)
        print(f"  [{model_tag} | {vsc}] fitted in {time.perf_counter() - t_f0:.1f}s", flush=True)

        vb = bundles[vsc]
        dist_tgt = emu.predict_for_forcing(vb["rf"])
        np.savez(
            metrics_dir / f"oof_{model_tag}_{vsc}.npz",
            **{k: v.astype(np.float32) for k, v in dist_tgt.items()},
        )

        pool_mat = emu.sample_pool_matrix(vb["rf"], len(vb["rf_years"]), M_MAX, seed=int(TUNE_SEEDS[0] + fi * 1000))
        reals_arr = emu.synthesize_batch_indices(
            dist_tgt,
            pool_mat,
            vb["rf_years"],
            vb["years"],
            vb["months"],
            vb["doys"],
            daily_sources,
            time_metas[vsc],
            thresholds,
        )
        print(
            f"  [{model_tag} | {vsc}] batch-synthesized M={M_MAX} in {time.perf_counter() - t_f0:.1f}s",
            flush=True,
        )

        for M in m_eval_list:
            mean_pred = {k: reals_arr[k][:M].mean(axis=0) for k in OFFICIAL_15}
            det = score_main_detailed(gt_full[vsc], mean_pred)
            fold_results[M]["m_scores"][vsc] = det["rnNSE"]
            fold_results[M]["m_details"][vsc] = det
            pred_q = {k: compute_empirical_quantiles(reals_arr[k][:M]) for k in OFFICIAL_15}
            fold_results[M]["uq_scores"][vsc] = score_uq_detailed(gt_full[vsc], base_crps_full[vsc], pred_q)["crps_nNSE"]
            del mean_pred, pred_q

        del reals_arr, emu, dist_tgt
        gc.collect()
        _malloc_trim()

    t_gen_total = time.perf_counter() - t_gen_start
    summary: dict[str, dict] = {}
    for M in m_eval_list:
        m_scores = fold_results[M]["m_scores"]
        m_details = fold_results[M]["m_details"]
        uq_scores = fold_results[M]["uq_scores"]
        mean_m = float(np.mean(list(m_scores.values())))
        mean_uq = float(np.mean(list(uq_scores.values())))
        per_idx_avg = {
            idx: float(np.mean([m_details[sc]["per_index_nnse"][idx] for sc in m_details]))
            for idx in OFFICIAL_15
        }
        worst3 = ", ".join(f"{k}:{v:.3f}" for k, v in sorted(per_idx_avg.items(), key=lambda kv: kv[1])[:3])
        log_experiment(
            log_path,
            run_id=f"full_{model_tag}_M{M}",
            family=family_name,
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
            notes=notes,
            decision="KEEP" if M == M_MAX else "ABLATION",
        )
        summary[f"M{M}"] = {
            "mean_rnNSE": mean_m,
            "per_ssp": m_scores,
            "mean_uq_crps_nNSE": mean_uq,
            "uq_per_ssp": uq_scores,
            "details": m_details,
        }
        print(f"FULL {model_tag} M={M:2d}: main={mean_m:+.4f} {m_scores} | uq={mean_uq:+.4f}", flush=True)

    # Fit on all training scenarios and predict SSP2-4.5 test
    print(f"Generating SSP2-4.5 M={M_MAX} realizations for {model_tag} on full 192x288...", flush=True)
    emu_all = _fit_with_lazy_qdm(
        model_builder, lats, cache_dir, ("hist", "ssp126", "ssp370", "ssp585"), bundles, doy_clim
    )
    tb = bundles["ssp245"]
    dist_245 = emu_all.predict_for_forcing(tb["rf"])
    np.savez(
        metrics_dir / f"test_{model_tag}_ssp245.npz",
        **{k: v.astype(np.float32) for k, v in dist_245.items()},
    )

    pool_mat245 = emu_all.sample_pool_matrix(tb["rf"], len(tb["rf_years"]), M_MAX, seed=int(CONFIRM_SEEDS[0]))
    reals_245 = emu_all.synthesize_batch_indices(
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
    del emu_all, dist_245
    gc.collect()
    _malloc_trim()

    ver = _save_submissions(
        reals_245,
        time_metas["ssp245"]["unique_years"],
        lats,
        lons,
        sub_dir / f"full_main_{model_tag}_M{M_MAX}.parquet",
        sub_dir / f"full_uq_{model_tag}_M{M_MAX}.parquet",
    )
    (reports_dir / f"full_{model_tag}_ver.json").write_text(json.dumps(ver, indent=2))
    (metrics_dir / f"full_{model_tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"FULL {model_tag} COMPLETE in {time.perf_counter() - t_start:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forcing-mode", type=str, default="ghg2")
    parser.add_argument("--ridge-alpha", type=float, default=50.0)
    parser.add_argument("--precip-mode", type=str, default="P2")
    parser.add_argument("--pool-mode", type=str, default="temp_weighted")
    parser.add_argument("--temp-kernel-sigma", type=float, default=0.8)
    parser.add_argument("--sampling-mode", type=str, default="stratified")
    parser.add_argument("--m-max", type=int, default=80)
    args = parser.parse_args()

    def _builder(_lats: np.ndarray) -> FamilyAQDMEmulator:
        return FamilyAQDMEmulator(
            ridge_alpha=args.ridge_alpha,
            precip_mode=args.precip_mode,
            pool_mode=args.pool_mode,
            pool_min_year=1950,
            temp_kernel_sigma=args.temp_kernel_sigma,
            forcing_mode=args.forcing_mode,
            sampling_mode=args.sampling_mode,
            keep_ls_pool=False,
        )

    notes = (
        f"forcing={args.forcing_mode}, alpha={args.ridge_alpha}, precip={args.precip_mode}, "
        f"pool={args.pool_mode}, sigma={args.temp_kernel_sigma}, sampling={args.sampling_mode}"
    )
    run_full_emulator_pipeline(_builder, "famA_v2", "FamilyA_QDM_v2", notes=notes, m_max=args.m_max)


if __name__ == "__main__":
    main()
