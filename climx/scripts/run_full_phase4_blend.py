"""Phase 4 (Full 192x288): Zero-mmap, pool-grouped legal 3-way blending + M=80 CONFIRM/AUDIT + M=100 final packaging."""

from __future__ import annotations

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

from climx_emu.cache_io import load_full_cache
from climx_emu.cv import AUDIT_SEEDS, CONFIRM_SEEDS, LOSO_FOLDS, TUNE_SEEDS
from climx_emu.experiment import log_experiment
from climx_emu.indices import OFFICIAL_15
from climx_emu.metrics import (
    build_climatology_base_crps,
    compute_empirical_quantiles,
    score_main_detailed,
    score_uq_detailed,
)
from climx_emu.models.family_a_qdm import FamilyAQDMEmulator, _malloc_trim
from climx_emu.models.family_c_eof import blend_3way_dist_params
from run_full_famA import _save_submissions

SIMPLEX_GRID: list[tuple[float, float, float]] = [
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.5, 0.5, 0.0),
    (0.5, 0.0, 0.5),
    (0.0, 0.5, 0.5),
    (0.4, 0.3, 0.3),
]


def _load_npz_if_exists(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path) as zf:
        return {k: zf[k].astype(np.float32) for k in zf.files}


def _fit_fold_pool(
    cache_dir: Path,
    train_names: tuple[str, ...],
    bundles: dict,
    doy_clim: dict,
    base_kw: dict,
) -> FamilyAQDMEmulator:
    """Temporarily load qdm_stats for `train_names`, fit forced pool helper, and immediately free qdm_stats."""
    tr_temp = []
    for s in train_names:
        with np.load(cache_dir / f"qdm_stats_{s}.npz") as zf:
            qdm_st = {k: zf[k] for k in zf.files}
        tr_temp.append({**bundles[s], "qdm_stats": qdm_st})
    pool = FamilyAQDMEmulator(**base_kw).fit(tr_temp, doy_clim=doy_clim)
    del tr_temp
    gc.collect()
    return pool


def _run_and_score_fold(
    vsc: str,
    pool_fold: FamilyAQDMEmulator,
    dist_blend: dict[str, np.ndarray],
    M: int,
    seed_tier: tuple[int, ...],
    fi: int,
    vb: dict,
    daily_sources: dict,
    tmeta_vsc: dict,
    thresholds: dict,
    gt_vsc: dict,
    base_crps_vsc: dict,
) -> tuple[dict, float]:
    pool_mat = pool_fold.sample_pool_matrix(vb["rf"], len(vb["rf_years"]), M, seed=int(seed_tier[0] + fi * 1000))
    reals_arr = pool_fold.synthesize_batch_indices(
        dist_blend,
        pool_mat,
        vb["rf_years"],
        vb["years"],
        vb["months"],
        vb["doys"],
        daily_sources,
        tmeta_vsc,
        thresholds,
    )
    mean_pred = {k: reals_arr[k].mean(axis=0) for k in OFFICIAL_15}
    det = score_main_detailed(gt_vsc, mean_pred)
    pred_q = {k: compute_empirical_quantiles(reals_arr[k]) for k in OFFICIAL_15}
    uq_val = float(score_uq_detailed(gt_vsc, base_crps_vsc, pred_q)["crps_nNSE"])
    del reals_arr, mean_pred, pred_q
    gc.collect()
    _malloc_trim()
    return det, uq_val


def _summarize_folds(weights: tuple[float, float, float], m_details: dict, uq_scores: dict) -> dict:
    wa, wb, wc = weights
    m_scores = {sc: float(det["rnNSE"]) for sc, det in m_details.items()}
    mean_m = float(np.mean(list(m_scores.values())))
    mean_uq = float(np.mean(list(uq_scores.values())))
    per_idx_avg = {
        idx: float(np.mean([m_details[sc]["per_index_nnse"][idx] for sc in m_details]))
        for idx in OFFICIAL_15
    }
    worst3 = sorted(per_idx_avg.items(), key=lambda kv: kv[1])[:3]
    return {
        "weights": {"wA": wa, "wB": wb, "wC": wc},
        "mean_rnNSE": mean_m,
        "per_ssp": m_scores,
        "mean_uq_crps_nNSE": mean_uq,
        "uq_per_ssp": uq_scores,
        "per_index_mean": per_idx_avg,
        "worst3": worst3,
        "details": m_details,
    }


def main() -> None:
    t_start = time.perf_counter()
    root = Path("/speed-scratch/o_iseri/climx")
    cache_dir = root / "data" / "cache"
    reports_dir = root / "reports"
    metrics_dir = reports_dir / "metrics"
    sub_dir = root / "submissions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "experiment_log_full.csv"

    # Zero mmap page-cache bloat & zero permanently resident qdm_stats
    cache = load_full_cache(cache_dir, load_qdm_stats=False, daily_sources_as_paths=True)
    lats, lons = cache["lats"], cache["lons"]
    thresholds = cache["thresholds"]
    doy_clim = cache["doy_clim"]
    bundles = cache["bundles"]
    time_metas = cache["time_metas"]
    gt_full = cache["gt_indices"]
    daily_sources = cache["daily_sources"]

    base_kw = dict(
        ridge_alpha=50.0,
        precip_mode="P2",
        pool_mode="temp_weighted",
        pool_min_year=1950,
        temp_kernel_sigma=0.8,
        forcing_mode="ghg2",
        sampling_mode="stratified",
        keep_ls_pool=False,
    )

    hist_years = time_metas["hist"]["unique_years"]
    hist_mask = hist_years >= 1961
    hist_idx_61_14 = {k: gt_full["hist"][k][hist_mask] for k in OFFICIAL_15}
    base_crps_full = {
        sc: build_climatology_base_crps(gt_full[sc], hist_idx_61_14)
        for sc in ("ssp126", "ssp370", "ssp585")
    }

    has_a = all((metrics_dir / f"oof_famA_v2_{sc}.npz").exists() for sc in ("ssp126", "ssp370", "ssp585"))
    has_b = all((metrics_dir / f"oof_famB_v2_{sc}.npz").exists() for sc in ("ssp126", "ssp370", "ssp585"))
    has_c = all((metrics_dir / f"oof_famC_{sc}.npz").exists() for sc in ("ssp126", "ssp370", "ssp585"))
    print(f"Detected OOF distributional predictions: famA_v2={has_a}, famB_v2={has_b}, famC={has_c}", flush=True)
    if not (has_a or has_b or has_c):
        raise FileNotFoundError("No OOF family .npz files found in reports/metrics/")

    seen_triples: set[tuple[float, float, float]] = set()
    active_triples: list[tuple[float, float, float]] = []
    for wa, wb, wc in SIMPLEX_GRID:
        eff_a = wa if has_a else 0.0
        eff_b = wb if has_b else 0.0
        eff_c = wc if has_c else 0.0
        s = eff_a + eff_b + eff_c
        if s <= 0.0:
            continue
        norm_t = (round(eff_a / s, 4), round(eff_b / s, 4), round(eff_c / s, 4))
        if norm_t not in seen_triples:
            seen_triples.add(norm_t)
            active_triples.append(norm_t)

    # 1. Fold-inverted M=40 TUNE_SEEDS simplex sweep
    M_SWEEP = 40
    sweep_acc: dict[tuple[float, float, float], dict] = {
        w: {"details": {}, "uq": {}, "wall": 0.0} for w in active_triples
    }
    for fi, fold in enumerate(LOSO_FOLDS):
        vsc = fold.val_scenario
        print(f"[Phase 4 M={M_SWEEP}] Loading fold {vsc}...", flush=True)
        pool_fold = _fit_fold_pool(cache_dir, fold.train_scenarios, bundles, doy_clim, base_kw)
        oof_a = _load_npz_if_exists(metrics_dir / f"oof_famA_v2_{vsc}.npz")
        oof_b = _load_npz_if_exists(metrics_dir / f"oof_famB_v2_{vsc}.npz")
        oof_c = _load_npz_if_exists(metrics_dir / f"oof_famC_{vsc}.npz")

        for weights in active_triples:
            t0 = time.perf_counter()
            wa, wb, wc = weights
            dist_blend = blend_3way_dist_params(oof_a, oof_b, oof_c, wa, wb, wc)
            det, uq_val = _run_and_score_fold(
                vsc, pool_fold, dist_blend, M_SWEEP, TUNE_SEEDS, fi, bundles[vsc],
                daily_sources, time_metas[vsc], thresholds, gt_full[vsc], base_crps_full[vsc],
            )
            sweep_acc[weights]["details"][vsc] = det
            sweep_acc[weights]["uq"][vsc] = uq_val
            sweep_acc[weights]["wall"] += time.perf_counter() - t0
            del dist_blend
            print(
                f"  [{vsc} | A={wa:.2f},B={wb:.2f},C={wc:.2f}] rnNSE={det['rnNSE']:+.4f} uq={uq_val:+.4f}",
                flush=True,
            )

        del pool_fold, oof_a, oof_b, oof_c
        gc.collect()

    sweep_results = []
    for weights in active_triples:
        res = _summarize_folds(weights, sweep_acc[weights]["details"], sweep_acc[weights]["uq"])
        res["wall_sec"] = sweep_acc[weights]["wall"]
        sweep_results.append(res)
        wa, wb, wc = weights
        w_str = f"wA={wa:.2f},wB={wb:.2f},wC={wc:.2f}"
        worst3_str = ",".join(f"{k}:{v:.3f}" for k, v in res["worst3"])
        log_experiment(
            log_path,
            run_id=f"phase4_blend_A{int(round(wa*100))}_B{int(round(wb*100))}_C{int(round(wc*100))}_M{M_SWEEP}",
            family="Phase4_DailyBlend",
            resolution="full_192x288",
            M_realizations=M_SWEEP,
            seed_tier="TUNE_1000",
            main_rnNSE_mean=res["mean_rnNSE"],
            main_rnNSE_ssp126=res["per_ssp"]["ssp126"],
            main_rnNSE_ssp370=res["per_ssp"]["ssp370"],
            main_rnNSE_ssp585=res["per_ssp"]["ssp585"],
            uq_crps_nNSE_mean=res["mean_uq_crps_nNSE"],
            worst3_indices=worst3_str,
            wall_sec=res["wall_sec"],
            notes=w_str,
            decision="ABLATION",
        )
        print(
            f"[PHASE4 M={M_SWEEP} {w_str}] main={res['mean_rnNSE']:+.4f} "
            f"(126={res['per_ssp']['ssp126']:+.4f}, 370={res['per_ssp']['ssp370']:+.4f}, 585={res['per_ssp']['ssp585']:+.4f}) "
            f"| uq={res['mean_uq_crps_nNSE']:+.4f} | {res['wall_sec']:.1f}s",
            flush=True,
        )

    best_entry = max(sweep_results, key=lambda r: r["mean_rnNSE"])
    best_w = (
        float(best_entry["weights"]["wA"]),
        float(best_entry["weights"]["wB"]),
        float(best_entry["weights"]["wC"]),
    )
    wa, wb, wc = best_w
    print(f"--> Winning Phase 4 simplex blend: {best_w} (M={M_SWEEP} main={best_entry['mean_rnNSE']:+.4f})", flush=True)

    # 2. Fold-inverted M=80 independent seed-tier audit on CONFIRM_SEEDS and AUDIT_SEEDS
    M_EVAL = 80
    eval_acc = {
        "confirm": {"details": {}, "uq": {}, "wall": 0.0},
        "audit": {"details": {}, "uq": {}, "wall": 0.0},
    }
    for fi, fold in enumerate(LOSO_FOLDS):
        vsc = fold.val_scenario
        pool_fold = _fit_fold_pool(cache_dir, fold.train_scenarios, bundles, doy_clim, base_kw)
        oof_a = _load_npz_if_exists(metrics_dir / f"oof_famA_v2_{vsc}.npz")
        oof_b = _load_npz_if_exists(metrics_dir / f"oof_famB_v2_{vsc}.npz")
        oof_c = _load_npz_if_exists(metrics_dir / f"oof_famC_{vsc}.npz")
        dist_blend = blend_3way_dist_params(oof_a, oof_b, oof_c, wa, wb, wc)
        del oof_a, oof_b, oof_c
        gc.collect()

        for tier_name, seed_tier in (("confirm", CONFIRM_SEEDS), ("audit", AUDIT_SEEDS)):
            t0 = time.perf_counter()
            det, uq_val = _run_and_score_fold(
                vsc, pool_fold, dist_blend, M_EVAL, seed_tier, fi, bundles[vsc],
                daily_sources, time_metas[vsc], thresholds, gt_full[vsc], base_crps_full[vsc],
            )
            eval_acc[tier_name]["details"][vsc] = det
            eval_acc[tier_name]["uq"][vsc] = uq_val
            eval_acc[tier_name]["wall"] += time.perf_counter() - t0
            print(f"  [{vsc} | {tier_name.upper()} M={M_EVAL}] rnNSE={det['rnNSE']:+.4f} uq={uq_val:+.4f}", flush=True)

        del pool_fold, dist_blend
        gc.collect()

    res_confirm = _summarize_folds(best_w, eval_acc["confirm"]["details"], eval_acc["confirm"]["uq"])
    res_confirm["wall_sec"] = eval_acc["confirm"]["wall"]
    res_audit = _summarize_folds(best_w, eval_acc["audit"]["details"], eval_acc["audit"]["uq"])
    res_audit["wall_sec"] = eval_acc["audit"]["wall"]

    for tier_name, tier_label, res_t in (
        ("confirm", "CONFIRM_2000", res_confirm),
        ("audit", "AUDIT_9000", res_audit),
    ):
        log_experiment(
            log_path,
            run_id=f"phase4_final_A{int(round(wa*100))}_B{int(round(wb*100))}_C{int(round(wc*100))}_{tier_name}_M{M_EVAL}",
            family="Phase4_DailyBlend",
            resolution="full_192x288",
            M_realizations=M_EVAL,
            seed_tier=tier_label,
            main_rnNSE_mean=res_t["mean_rnNSE"],
            main_rnNSE_ssp126=res_t["per_ssp"]["ssp126"],
            main_rnNSE_ssp370=res_t["per_ssp"]["ssp370"],
            main_rnNSE_ssp585=res_t["per_ssp"]["ssp585"],
            uq_crps_nNSE_mean=res_t["mean_uq_crps_nNSE"],
            worst3_indices=",".join(f"{k}:{v:.3f}" for k, v in res_t["worst3"]),
            wall_sec=res_t["wall_sec"],
            notes=f"wA={wa:.2f},wB={wb:.2f},wC={wc:.2f}",
            decision="KEEP",
        )

    seed_gap = abs(float(res_confirm["mean_rnNSE"]) - float(res_audit["mean_rnNSE"]))
    print(
        f"CONFIRM M={M_EVAL}: main={res_confirm['mean_rnNSE']:+.4f}, uq={res_confirm['mean_uq_crps_nNSE']:+.4f} | "
        f"AUDIT M={M_EVAL}: main={res_audit['mean_rnNSE']:+.4f}, uq={res_audit['mean_uq_crps_nNSE']:+.4f} | "
        f"seed_gap={seed_gap:.5f}",
        flush=True,
    )

    # 3. Generate final SSP2-4.5 test trajectories at M=100 stratified + full 7-variable & 100-realization physical audits
    M_FINAL = 100
    pool_all_kw = {**base_kw, "keep_ls_pool": True}
    pool_all = _fit_fold_pool(cache_dir, ("hist", "ssp126", "ssp370", "ssp585"), bundles, doy_clim, pool_all_kw)
    test_a = _load_npz_if_exists(metrics_dir / "test_famA_v2_ssp245.npz")
    test_b = _load_npz_if_exists(metrics_dir / "test_famB_v2_ssp245.npz")
    test_c = _load_npz_if_exists(metrics_dir / "test_famC_ssp245.npz")
    dist_245 = blend_3way_dist_params(test_a, test_b, test_c, wa, wb, wc)
    del test_a, test_b, test_c
    gc.collect()

    tb = bundles["ssp245"]
    pool_mat245 = pool_all.sample_pool_matrix(tb["rf"], len(tb["rf_years"]), M_FINAL, seed=int(CONFIRM_SEEDS[0]))

    inv_audit = {
        "total_realizations": M_FINAL,
        "nonfinite_count": 0,
        "temp_order_violations": 0,
        "neg_pr_count": 0,
        "neg_huss_count": 0,
        "neg_sfcWind_count": 0,
    }
    reals_245 = pool_all.synthesize_batch_indices(
        dist_245,
        pool_mat245,
        tb["rf_years"],
        tb["years"],
        tb["months"],
        tb["doys"],
        daily_sources,
        time_metas["ssp245"],
        thresholds,
        inv_audit=inv_audit,
    )

    # Spot-audit all 7 TARGET_VARS (including huss, psl, sfcWind) across 5 realizations using streaming synthesis
    inv_7var = {
        "spot_realizations": 5,
        "nonfinite_count": 0,
        "temp_order_violations": 0,
        "neg_pr_count": 0,
        "neg_huss_count": 0,
        "neg_sfcWind_count": 0,
    }
    for mi in range(5):
        _ = pool_all.synthesize_and_compute_indices(
            dist_245,
            tb["rf"],
            tb["rf_years"],
            tb["years"],
            tb["months"],
            tb["doys"],
            daily_sources,
            time_metas["ssp245"],
            thresholds,
            seed=int(CONFIRM_SEEDS[mi]),
            chosen_pool=pool_mat245[mi],
            inv_audit=inv_7var,
        )
    inv_audit["neg_huss_count"] = inv_7var["neg_huss_count"]
    inv_audit["neg_sfcWind_count"] = inv_7var["neg_sfcWind_count"]
    inv_audit["nonfinite_count"] += inv_7var["nonfinite_count"]
    inv_audit["spot_7var_audit"] = inv_7var

    del pool_all, dist_245
    gc.collect()
    _malloc_trim()

    out_main = sub_dir / f"full_main_final_M{M_FINAL}.parquet"
    out_uq = sub_dir / f"full_uq_final_M{M_FINAL}.parquet"
    ver = _save_submissions(reals_245, time_metas["ssp245"]["unique_years"], lats, lons, out_main, out_uq)

    audit_payload = {
        "winning_weights": {"wA": wa, "wB": wb, "wC": wc},
        "available_families": {"famA_v2": has_a, "famB_v2": has_b, "famC": has_c},
        "M_final": M_FINAL,
        "daily_invariants": inv_audit,
        "confirm_M80": {
            "mean_rnNSE": res_confirm["mean_rnNSE"],
            "mean_uq_crps_nNSE": res_confirm["mean_uq_crps_nNSE"],
            "per_ssp": res_confirm["per_ssp"],
        },
        "audit_M80": {
            "mean_rnNSE": res_audit["mean_rnNSE"],
            "mean_uq_crps_nNSE": res_audit["mean_uq_crps_nNSE"],
            "per_ssp": res_audit["per_ssp"],
        },
        "seed_gap": seed_gap,
        "verification": ver,
    }
    (reports_dir / "final_submission_audit.json").write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    summary_payload = {
        "sweep_m40": sweep_results,
        "best_weights": {"wA": wa, "wB": wb, "wC": wc},
        "confirm_m80": res_confirm,
        "audit_m80": res_audit,
        "seed_gap": seed_gap,
    }
    (metrics_dir / "phase4_blend_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"PHASE 4 COMPLETE in {time.perf_counter() - t_start:.1f}s | Invariants: {inv_audit}", flush=True)


if __name__ == "__main__":
    main()
