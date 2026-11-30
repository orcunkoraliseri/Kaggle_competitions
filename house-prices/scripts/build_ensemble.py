"""Phase 4 & Phase 5: Diversity pruning, equal blend + nested-NNLS check, audit, and Id 2550 submissions A & B."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from house_prices import (
    EXPERIMENT_LOG_PATH,
    FOLDS_PATH,
    ID2550_DECISION_PATH,
    PREDS_DIR,
    REPORTS_DIR,
    SUBMISSIONS_DIR,
)
from house_prices.cv import (
    CONFIRM_SEEDS,
    ID_2550,
    build_or_load_folds,
    evaluate_repeats,
    get_outlier_mask,
    get_twin_mask,
    iter_folds,
    paired_comparison,
    score_oof,
    twin_rule_log1p,
)
from house_prices.io import (
    append_experiment_log,
    load_preds,
    load_raw_data,
    save_preds,
    write_and_verify_submission,
)

FLAGGED_TEST_IDS = [2550, 2593, 2577, 2127, 2189, 1829, 2072, 2607, 2504, 1786, 2711, 2819]


def _nnls_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    w, _ = nnls(P, y)
    s = float(w.sum())
    if s <= 0.0:
        return np.full(P.shape[1], 1.0 / P.shape[1], dtype=np.float64)
    return w / s


def _nested_nnls_repeats(
    models: dict[str, dict[str, Any]],
    names: list[str],
    y_log1p: np.ndarray,
    folds_df: pd.DataFrame,
    outlier_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run fold-nested NNLS inside each confirmation repeat on clean rows only."""
    n_repeats = len(CONFIRM_SEEDS)
    n_train = len(y_log1p)
    n_test = models[names[0]]["test_repeats"].shape[1]
    oof_nested = np.zeros((n_repeats, n_train), dtype=np.float64)
    test_nested = np.zeros((n_repeats, n_test), dtype=np.float64)
    fold_weights = []

    for r_idx, seed in enumerate(CONFIRM_SEEDS):
        P_oof = np.column_stack([models[n]["oof_repeats"][r_idx] for n in names])
        P_test = np.column_stack([models[n]["test_repeats"][r_idx] for n in names])
        splits = iter_folds(folds_df, seed)
        oof_r = np.zeros(n_train, dtype=np.float64)
        te_r = np.zeros(n_test, dtype=np.float64)
        for tr_idx, va_idx in splits:
            tr_clean = tr_idx[~outlier_mask[tr_idx]]
            w = _nnls_weights(P_oof[tr_clean], y_log1p[tr_clean])
            fold_weights.append(w)
            oof_r[va_idx] = P_oof[va_idx] @ w
            te_r += P_test @ w
        oof_nested[r_idx] = oof_r
        test_nested[r_idx] = te_r / len(splits)

    mean_weights = np.mean(fold_weights, axis=0)
    return oof_nested, test_nested, mean_weights


def _equal_blend(models: dict[str, dict[str, Any]], names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    oof = np.mean([models[n]["oof_repeats"] for n in names], axis=0)
    test = np.mean([models[n]["test_repeats"] for n in names], axis=0)
    return oof, test


def _oof_twin_rule_repeats(
    oof_repeats: np.ndarray,
    train_raw: pd.DataFrame,
    y_log1p: np.ndarray,
    folds_df: pd.DataFrame,
) -> np.ndarray:
    """Apply twin rule fold-safely to OOF repeats for honest CV check."""
    twin_mask = get_twin_mask(train_raw)
    ruled = oof_repeats.copy()
    for r_idx, seed in enumerate(CONFIRM_SEEDS):
        for tr_idx, va_idx in iter_folds(folds_df, seed):
            tr_twins = tr_idx[twin_mask[tr_idx]]
            if len(tr_twins) == 0:
                continue
            z_tw = float(np.mean(y_log1p[tr_twins]))
            for v in va_idx:
                if twin_mask[v]:
                    ruled[r_idx, v] = z_tw
    return ruled


def main() -> None:
    t0 = time.perf_counter()
    train_raw, test_raw, _ = load_raw_data()
    folds_df = build_or_load_folds(train_raw, folds_path=FOLDS_PATH, overwrite=False)
    y_log1p = np.log1p(train_raw["SalePrice"].to_numpy(dtype=np.float64))
    train_ids = train_raw["Id"].to_numpy(dtype=int)
    test_ids = test_raw["Id"].to_numpy(dtype=int)
    outlier_mask = get_outlier_mask(train_raw)
    clean_mask = ~outlier_mask
    i2550 = int(np.where(test_ids == ID_2550)[0][0])

    # Load all available Phase 3 candidate models
    candidate_order = ["linear_lasso", "linear_enet", "svr_rbf", "xgb_tuned", "lgbm_tuned", "catboost_fast"]
    models: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for name in candidate_order:
        if (PREDS_DIR / f"{name}.npz").exists():
            models[name] = load_preds(name)
            metrics[name] = evaluate_repeats(y_log1p, models[name]["oof_repeats"], train_ids)

    diag_models: dict[str, dict[str, Any]] = {}
    for dname in ["diag_xgb_keep_all", "diag_lgbm_keep_all"]:
        if (PREDS_DIR / f"{dname}.npz").exists():
            diag_models[dname] = load_preds(dname)

    names = list(models.keys())
    assert len(names) >= 3, f"Expected at least 3 candidate models in {PREDS_DIR}, found {names}"

    print("\n================ PHASE 4: CORRELATION AUDIT & BLENDING ================")
    print("Individual candidate summary (confirm seeds 100..104, drop2):")
    for n in names:
        m = metrics[n]
        p2550 = float(np.expm1(models[n]["test_mean"][i2550]))
        print(
            f"  {n:15s} | cv_clean={m['cv_clean_mean']:.5f} +/- {m['cv_clean_std']:.5f} | "
            f"cv_full={m['cv_full_mean']:.5f} | Id2550=${p2550:,.0f}"
        )

    # 1. Pairwise OOF residual correlation on the 1,458 clean rows
    resid_mat = np.array([models[n]["oof_mean"][clean_mask] - y_log1p[clean_mask] for n in names])
    corr_df = pd.DataFrame(np.corrcoef(resid_mat), index=names, columns=names)
    print("\nPairwise OOF residual correlation (1,458 clean rows):")
    print(corr_df.round(4).to_string())

    # 2. Diversity pruning (r > 0.97 within families)
    # Pick stronger linear model if lasso/enet correlation > 0.97
    lin_candidates = [n for n in ["linear_lasso", "linear_enet"] if n in models]
    best_linear = min(lin_candidates, key=lambda n: metrics[n]["cv_clean_mean"])
    if len(lin_candidates) == 2:
        r_lin = float(corr_df.loc["linear_lasso", "linear_enet"])
        print(f"\n[Pruning] Linear corr(lasso, enet) = {r_lin:.4f} -> primary linear = {best_linear}")

    # Pick stronger primary GBDT (XGB vs LGBM)
    gbdt_candidates = [n for n in ["xgb_tuned", "lgbm_tuned"] if n in models]
    gbdt_sorted = sorted(gbdt_candidates, key=lambda n: metrics[n]["cv_clean_mean"])
    primary_gbdt = gbdt_sorted[0]
    secondary_gbdt = gbdt_sorted[1] if len(gbdt_sorted) > 1 else None
    if secondary_gbdt is not None:
        r_gbdt = float(corr_df.loc[primary_gbdt, secondary_gbdt])
        print(
            f"[Pruning] GBDT corr({primary_gbdt}, {secondary_gbdt}) = {r_gbdt:.4f} -> primary GBDT = {primary_gbdt}"
        )

    # Core 3-family equal-weight blend: linear + SVR + primary GBDT
    core3 = [best_linear, "svr_rbf", primary_gbdt]
    oof_core3, te_core3 = _equal_blend(models, core3)
    m_core3 = evaluate_repeats(y_log1p, oof_core3, train_ids)
    print(
        f"\n[Core 3-family equal blend: {' + '.join(core3)}] "
        f"cv_clean={m_core3['cv_clean_mean']:.5f} +/- {m_core3['cv_clean_std']:.5f} | "
        f"cv_full={m_core3['cv_full_mean']:.5f}"
    )

    selected_models = list(core3)
    current_oof, current_te, current_m = oof_core3, te_core3, m_core3

    # Check if optional CatBoost beats primary_gbdt as the 3rd family OR improves when added as 4th family
    if "catboost_fast" in models:
        r_cb_gbdt = float(corr_df.loc["catboost_fast", primary_gbdt])
        print(f"[Diversity] corr(catboost_fast, {primary_gbdt}) = {r_cb_gbdt:.4f}")

        # Test replacing primary_gbdt with catboost_fast in 3-family blend if catboost_fast is stronger
        alt3 = [best_linear, "svr_rbf", "catboost_fast"]
        oof_alt3, te_alt3 = _equal_blend(models, alt3)
        m_alt3 = evaluate_repeats(y_log1p, oof_alt3, train_ids)
        c_alt3 = paired_comparison(current_m["cv_clean_repeats"], m_alt3["cv_clean_repeats"])
        print(
            f"  [Check 3-family with CatBoost: {' + '.join(alt3)}] cv_clean={m_alt3['cv_clean_mean']:.5f} "
            f"(delta={c_alt3['mean_delta']*1e4:+.1f}e-4, wins={c_alt3['wins']}/5)"
        )

        # Test adding catboost_fast as 4th family
        cand_cb = selected_models + ["catboost_fast"]
        oof_cb4, te_cb4 = _equal_blend(models, cand_cb)
        m_cb4 = evaluate_repeats(y_log1p, oof_cb4, train_ids)
        c_cb4 = paired_comparison(current_m["cv_clean_repeats"], m_cb4["cv_clean_repeats"])
        print(
            f"  [Check +catboost_fast (4 models)] cv_clean={m_cb4['cv_clean_mean']:.5f} "
            f"(delta={c_cb4['mean_delta']*1e4:+.1f}e-4, wins={c_cb4['wins']}/5)"
        )
        # Prefer whichever clears the paired bar and achieves lower cv_clean
        best_opt_name = None
        if c_alt3["passed"] and (not c_cb4["passed"] or m_alt3["cv_clean_mean"] <= m_cb4["cv_clean_mean"]):
            best_opt_name = "replace_gbdt_with_catboost"
            selected_models, current_oof, current_te, current_m = alt3, oof_alt3, te_alt3, m_alt3
        elif c_cb4["passed"] and r_cb_gbdt < 0.97:
            best_opt_name = "add_catboost_4th"
            selected_models, current_oof, current_te, current_m = cand_cb, oof_cb4, te_cb4, m_cb4
        print(f"  -> CatBoost decision: {best_opt_name or 'KEEP_CORE3'} (active={selected_models})")

    # Check if retaining secondary_gbdt (only if r < 0.97 vs all selected tree models AND passes paired bar) helps
    if secondary_gbdt is not None and secondary_gbdt not in selected_models:
        max_r_sec = max(float(corr_df.loc[secondary_gbdt, m]) for m in selected_models)
        cand_sec = selected_models + [secondary_gbdt]
        oof_sec, te_sec = _equal_blend(models, cand_sec)
        m_sec = evaluate_repeats(y_log1p, oof_sec, train_ids)
        c_sec = paired_comparison(current_m["cv_clean_repeats"], m_sec["cv_clean_repeats"])
        keep_sec = (max_r_sec < 0.97) and c_sec["passed"]
        print(
            f"  [Check +{secondary_gbdt}] max_r={max_r_sec:.4f}, cv_clean={m_sec['cv_clean_mean']:.5f} "
            f"(delta={c_sec['mean_delta']*1e4:+.1f}e-4, wins={c_sec['wins']}/5) -> {'KEEP' if keep_sec else 'PRUNE'}"
        )
        if keep_sec:
            selected_models, current_oof, current_te, current_m = cand_sec, oof_sec, te_sec, m_sec

    # Also check if primary_gbdt was replaced by catboost_fast, whether adding primary_gbdt back helps
    if primary_gbdt not in selected_models:
        max_r_pg = max(float(corr_df.loc[primary_gbdt, m]) for m in selected_models)
        cand_pg = selected_models + [primary_gbdt]
        oof_pg, te_pg = _equal_blend(models, cand_pg)
        m_pg = evaluate_repeats(y_log1p, oof_pg, train_ids)
        c_pg = paired_comparison(current_m["cv_clean_repeats"], m_pg["cv_clean_repeats"])
        keep_pg = (max_r_pg < 0.97) and c_pg["passed"]
        print(
            f"  [Check +{primary_gbdt}] max_r={max_r_pg:.4f}, cv_clean={m_pg['cv_clean_mean']:.5f} "
            f"(delta={c_pg['mean_delta']*1e4:+.1f}e-4, wins={c_pg['wins']}/5) -> {'KEEP' if keep_pg else 'PRUNE'}"
        )
        if keep_pg:
            selected_models, current_oof, current_te, current_m = cand_pg, oof_pg, te_pg, m_pg

    # 3. Nested-CV NNLS sanity check on selected_models (adopt ONLY if delta <= -1e-4 & >= 4/5 wins)
    oof_nnls, te_nnls, mean_nnls_w = _nested_nnls_repeats(models, selected_models, y_log1p, folds_df, outlier_mask)
    m_nnls = evaluate_repeats(y_log1p, oof_nnls, train_ids)
    c_nnls = paired_comparison(current_m["cv_clean_repeats"], m_nnls["cv_clean_repeats"])
    w_str = ", ".join(f"{n}={w:.3f}" for n, w in zip(selected_models, mean_nnls_w))
    print(
        f"\n[Nested-CV NNLS sanity check] weights=({w_str}) | cv_clean={m_nnls['cv_clean_mean']:.5f} "
        f"(delta vs equal={c_nnls['mean_delta']*1e4:+.1f}e-4, wins={c_nnls['wins']}/5) -> "
        f"{'ADOPT_NNLS' if c_nnls['passed'] else 'KEEP_EQUAL_WEIGHTS'}"
    )

    if c_nnls["passed"]:
        final_method = "nested_nnls"
        final_oof, final_te, final_m = oof_nnls, te_nnls, m_nnls
        final_weights = {n: round(float(w), 4) for n, w in zip(selected_models, mean_nnls_w)}
    else:
        final_method = "equal_weight"
        final_oof, final_te, final_m = current_oof, current_te, current_m
        final_weights = {n: round(1.0 / len(selected_models), 4) for n in selected_models}

    # Verify final blend strictly beats every individual component model on paired cv_clean
    best_single_name = min(selected_models, key=lambda n: metrics[n]["cv_clean_mean"])
    c_vs_single = paired_comparison(metrics[best_single_name]["cv_clean_repeats"], final_m["cv_clean_repeats"])
    print(
        f"\n[FINAL BLEND ({final_method}): {' + '.join(selected_models)}] "
        f"cv_clean={final_m['cv_clean_mean']:.5f} +/- {final_m['cv_clean_std']:.5f} | "
        f"vs best single ({best_single_name} {metrics[best_single_name]['cv_clean_mean']:.5f}): "
        f"delta={c_vs_single['mean_delta']*1e4:+.1f}e-4, wins={c_vs_single['wins']}/5"
    )
    assert c_vs_single["mean_delta"] < 0, "Final blend did not beat best single component!"

    # Save final blend predictions
    save_preds(
        "final_blend_drop2",
        final_oof,
        final_te,
        CONFIRM_SEEDS,
        {"method": final_method, "models": selected_models, "weights": final_weights},
    )

    # Fold-safe OOF check of twin rule
    oof_ruled = _oof_twin_rule_repeats(final_oof, train_raw, y_log1p, folds_df)
    m_ruled = evaluate_repeats(y_log1p, oof_ruled, train_ids)

    # 4. Pre-Registered Id 2550 Policy -> Submissions A (twin), B (market), & fallback (midpoint)
    test_twin_mask = get_twin_mask(test_raw)
    assert test_raw.loc[test_twin_mask, "Id"].tolist() == [2550]

    z_blend_test = final_te.mean(axis=0)
    z_blend_2550 = float(z_blend_test[i2550])
    z_twin = twin_rule_log1p(train_raw, y_log1p)
    z_market = float(models[primary_gbdt]["test_mean"][i2550])
    z_mid = 0.5 * (z_blend_2550 + z_twin)

    z_sub_a = z_blend_test.copy()
    z_sub_a[test_twin_mask] = z_twin

    z_sub_market = z_blend_test.copy()
    z_sub_market[test_twin_mask] = z_market

    z_sub_b = z_blend_test.copy()
    z_sub_b[test_twin_mask] = z_mid

    diag_a = write_and_verify_submission(
        test_ids=test_ids,
        log1p_preds=z_sub_a,
        out_path=SUBMISSIONS_DIR / "final_blend_twin.csv",
        train_log1p_y=y_log1p,
    )
    diag_market = write_and_verify_submission(
        test_ids=test_ids,
        log1p_preds=z_sub_market,
        out_path=SUBMISSIONS_DIR / "final_blend_market.csv",
        train_log1p_y=y_log1p,
    )
    diag_b = write_and_verify_submission(
        test_ids=test_ids,
        log1p_preds=z_sub_b,
        out_path=SUBMISSIONS_DIR / "final_blend_midpoint.csv",
        train_log1p_y=y_log1p,
    )

    def _is_logged(run_name: str, feature_set: str, cv_clean_mean_str: str) -> bool:
        if not EXPERIMENT_LOG_PATH.exists():
            return False
        with EXPERIMENT_LOG_PATH.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if (
                    row.get("run_name") == run_name
                    and row.get("feature_set") == feature_set
                    and row.get("cv_clean_mean") == cv_clean_mean_str
                ):
                    return True
        return False

    # Log equal blend, nested NNLS, and twin-rule check to experiment_log.csv idempotently
    blend_run_name = f"blend_{final_method}"
    blend_feat_set = "+".join(selected_models)
    blend_cv_str = f"{final_m['cv_clean_mean']:.6f}"
    if not _is_logged(blend_run_name, blend_feat_set, blend_cv_str):
        append_experiment_log(
            {
                "phase": "Phase 4",
                "run_name": blend_run_name,
                "model_family": "Blend",
                "feature_set": blend_feat_set,
                "seed_group": "confirm_100_104",
                "cv_clean_mean": blend_cv_str,
                "cv_clean_std": f"{final_m['cv_clean_std']:.6f}",
                "cv_clean_repeats": ",".join(f"{x:.6f}" for x in final_m["cv_clean_repeats"]),
                "cv_full_mean": f"{final_m['cv_full_mean']:.6f}",
                "err1299_mean": f"{final_m['err1299_mean']:.4f}",
                "err524_mean": f"{final_m['err524_mean']:.4f}",
                "pred2550_usd": f"{np.expm1(z_blend_2550):.0f}",
                "delta_vs_ref": f"{c_vs_single['mean_delta']:+.6f}",
                "wins_vs_ref": f"{c_vs_single['wins']}/{c_vs_single['total']}",
                "decision": "FINAL_BLEND",
                "notes": f"weights={final_weights}; twin_rule cv_full={m_ruled['cv_full_mean']:.5f}",
            }
        )

    nnls_cv_str = f"{m_nnls['cv_clean_mean']:.6f}"
    if not _is_logged("blend_nested_nnls_check", blend_feat_set, nnls_cv_str):
        append_experiment_log(
            {
                "phase": "Phase 4",
                "run_name": "blend_nested_nnls_check",
                "model_family": "Blend_NNLS",
                "feature_set": blend_feat_set,
                "seed_group": "confirm_100_104",
                "cv_clean_mean": nnls_cv_str,
                "cv_clean_std": f"{m_nnls['cv_clean_std']:.6f}",
                "cv_clean_repeats": ",".join(f"{x:.6f}" for x in m_nnls["cv_clean_repeats"]),
                "cv_full_mean": f"{m_nnls['cv_full_mean']:.6f}",
                "err1299_mean": f"{m_nnls['err1299_mean']:.4f}",
                "err524_mean": f"{m_nnls['err524_mean']:.4f}",
                "pred2550_usd": f"{np.expm1(te_nnls.mean(axis=0)[i2550]):.0f}",
                "delta_vs_ref": f"{c_nnls['mean_delta']:+.6f}",
                "wins_vs_ref": f"{c_nnls['wins']}/{c_nnls['total']}",
                "decision": "ADOPT" if c_nnls["passed"] else "REJECT_USE_EQUAL",
                "notes": f"mean_weights=({w_str})",
            }
        )

    # 5. Residual & Edge-Case Audit -> write reports/id2550_decision.md
    oof_mean = final_oof.mean(axis=0)
    clean_err = oof_mean - y_log1p
    clean_idx = np.where(clean_mask)[0]
    top15_clean = clean_idx[np.argsort(-np.abs(clean_err[clean_idx]))[:15]]

    top15_lines = [
        "| Id | Actual ($) | Pred ($) | Signed Log Err | Neighborhood | SaleCondition | GrLivArea | OverallQual | LotArea |",
        "|---:|---:|---:|---:|:---|:---|---:|---:|---:|",
    ]
    for idx in top15_clean:
        r = train_raw.iloc[idx]
        top15_lines.append(
            f"| {int(r['Id'])} | ${float(r['SalePrice']):,.0f} | ${float(np.expm1(oof_mean[idx])):,.0f} | "
            f"{float(clean_err[idx]):+.3f} | {r['Neighborhood']} | {r['SaleCondition']} | "
            f"{int(r['GrLivArea'])} | {int(r['OverallQual'])} | {int(r['LotArea'])} |"
        )

    # Flagged test edge-case rows
    flagged_lines = [
        "| Id | Sub A Twin ($) | Sub B Market ($) | Fallback Mid ($) | Blend drop2 ($) | Neighborhood | SaleCondition | GrLivArea | OverallQual | Notes |",
        "|---:|---:|---:|---:|---:|:---|:---|---:|---:|:---|",
    ]
    edge_notes = {
        2550: "Giant Edwards Partial twin (GrLivArea=5095)",
        2593: "GarageYrBlt typo 2207 -> 2007",
        2577: "Detchd garage missing Cars/Area -> 2/400",
        2127: "Partial-NA garage/bsmt edge case",
        2189: "Large GrLivArea / partial-NA check",
        1829: "GarageCars = 5 (exceeds train max)",
        2072: "GarageArea = 1,488 (exceeds train max)",
        2607: "Edge profile",
        2504: "Edge profile",
        1786: "Edge profile",
        2711: "Edge profile",
        2819: "Unseen MSSubClass 150 -> 160",
    }
    for tid in FLAGGED_TEST_IDS:
        pos = int(np.where(test_ids == tid)[0][0])
        r = test_raw.iloc[pos]
        flagged_lines.append(
            f"| {tid} | ${float(np.expm1(z_sub_a[pos])):,.0f} | ${float(np.expm1(z_sub_market[pos])):,.0f} | "
            f"${float(np.expm1(z_sub_b[pos])):,.0f} | ${float(np.expm1(z_blend_test[pos])):,.0f} | "
            f"{r['Neighborhood']} | {r['SaleCondition']} | "
            f"{int(r['GrLivArea'])} | {int(r['OverallQual'])} | {edge_notes.get(tid, '')} |"
        )

    # Model predictions on Id 2550 table
    p2550_rows = [
        "| Model | Training Policy | cv_clean (5x10) | Id 2550 Pred ($) | Id 2550 log1p |",
        "|:---|:---|---:|---:|---:|",
    ]
    for n in names:
        z_m = float(models[n]["test_mean"][i2550])
        p2550_rows.append(
            f"| `{n}` | `drop2` | {metrics[n]['cv_clean_mean']:.5f} | ${float(np.expm1(z_m)):,.0f} | {z_m:.4f} |"
        )
    for dn, dm in diag_models.items():
        z_d = float(dm["test_mean"][i2550])
        md = evaluate_repeats(y_log1p, dm["oof_repeats"], train_ids)
        p2550_rows.append(
            f"| `{dn}` | `keep_all` (diag) | {md['cv_clean_mean']:.5f} | ${float(np.expm1(z_d)):,.0f} | {z_d:.4f} |"
        )

    # RMSLE swing math for Id 2550 (single submission & best-of-two)
    base_mse = final_m["cv_clean_mean"] ** 2
    log_gap = abs(z_blend_2550 - z_twin)
    z_svr_2550 = float(models["svr_rbf"]["test_mean"][i2550]) if "svr_rbf" in models else z_blend_2550

    def _full_rmsle_if(err_2550: float) -> float:
        return float(np.sqrt((1458 * base_mse + err_2550 ** 2) / 1459.0))

    def _best_of_two_worst_pen(z_slot_b: float, z_hi: float) -> float:
        worst_err = max(0.5 * (z_slot_b - z_twin), z_hi - z_slot_b)
        return _full_rmsle_if(worst_err) - float(np.sqrt(base_mse))

    rmsle_clean = float(np.sqrt(base_mse))
    rmsle_wrong_full = _full_rmsle_if(log_gap)
    rmsle_wrong_mid = _full_rmsle_if(0.5 * log_gap)
    pen_mid_blend = _best_of_two_worst_pen(z_mid, z_blend_2550)
    pen_mid_svr = _best_of_two_worst_pen(z_mid, z_svr_2550)
    pen_mkt_blend = _best_of_two_worst_pen(z_market, z_blend_2550)
    pen_mkt_svr = _best_of_two_worst_pen(z_market, z_svr_2550)

    report_md = f"""# Pre-Registered `Id 2550` Decision Record & Residual Audit

**Generated:** {time.strftime("%Y-%m-%d %H:%M:%S")}  
**Final Blend (`{final_method}`):** `{", ".join(selected_models)}` (weights: `{json.dumps(final_weights)}`)  
**Confirmation CV (`5x10`, seeds `100..104`, `drop2`):**
- `cv_clean` (1,458 non-outlier rows): **{final_m['cv_clean_mean']:.5f} +/- {final_m['cv_clean_std']:.5f}** (best single `{best_single_name}`: `{metrics[best_single_name]['cv_clean_mean']:.5f}`, paired delta `{c_vs_single['mean_delta']*1e4:+.1f}e-4`, wins `{c_vs_single['wins']}/5`)
- `cv_full` (all 1,460 rows, no twin rule): `{final_m['cv_full_mean']:.5f}`
- `cv_full` (all 1,460 rows, fold-safe twin rule): `{m_ruled['cv_full_mean']:.5f}` (`cv_clean` identical at `{m_ruled['cv_clean_mean']:.5f}`)
- Nested-CV NNLS sanity check: `{m_nnls['cv_clean_mean']:.5f}` (delta vs equal: `{c_nnls['mean_delta']*1e4:+.1f}e-4`, wins `{c_nnls['wins']}/5`) -> **{'ADOPTED' if c_nnls['passed'] else 'KEPT EQUAL WEIGHTS'}**

---

## 1. Profile of Test `Id 2550` vs. Train Twins (`Id 1299`, `Id 524`)

The deterministic rule `Neighborhood == "Edwards" & SaleCondition == "Partial" & GrLivArea > 4000` matches **exactly three rows** across the entire 2,919-row Ames dataset:
- **Train `Id 524`:** `GrLivArea = 4676`, `OverallQual = 10`, `SaleCondition = Partial`, `SalePrice = $184,750` (`log1p = 12.1268`)
- **Train `Id 1299`:** `GrLivArea = 5642`, `OverallQual = 10`, `SaleCondition = Partial`, `SalePrice = $160,000` (`log1p = 11.9829`)
- **Test `Id 2550`:** `GrLivArea = 5095`, `OverallQual = 10`, `SaleCondition = Partial`, `SalePrice = ?`
- **Twin-rule mean (`n = 2`):** `z_twin = {z_twin:.4f}` (**${np.expm1(z_twin):,.0f}**)

> **Caveat (`n = 2`):** Only two training observations define the twin mean. While the original De Cock (2011) dataset documentation explicitly identifies these three partial-sale Edwards homes as a distinct outlier cluster and `keep_all` GBDTs independently predict much lower prices for `Id 2550`, a two-point regime estimate carries genuine uncertainty. For that reason, we pre-register **both** final Kaggle submission slots below rather than betting everything on one extreme or probing the public leaderboard.

## 2. Model Predictions on `Id 2550`

{chr(10).join(p2550_rows)}

- **`drop2` blend prediction:** `z_blend = {z_blend_2550:.4f}` (**${np.expm1(z_blend_2550):,.0f}**)
- **Twin-rule prediction:** `z_twin = {z_twin:.4f}` (**${np.expm1(z_twin):,.0f}**)
- **`{primary_gbdt}` market prediction (`drop2`):** `z_market = {z_market:.4f}` (**${np.expm1(z_market):,.0f}**)
- **Log-midpoint hedge:** `z_mid = {z_mid:.4f}` (**${np.expm1(z_mid):,.0f}**)
- **Log gap (`|z_blend - z_twin|`):** `{log_gap:.4f}`
- **Single-submission RMSLE leverage (`LB MSE ~ (1458 * {rmsle_clean:.5f}^2 + err2550^2) / 1459`):**
  - If true price equals predicted value (`err = 0`): `{rmsle_clean:.5f}`
  - Unhedged worst-case miss (`err = {log_gap:.3f}`): `{rmsle_wrong_full:.5f}` (**+{rmsle_wrong_full - rmsle_clean:.5f}** RMSLE penalty)
  - Log-midpoint worst-case miss (`err = {0.5*log_gap:.3f}`): `{rmsle_wrong_mid:.5f}` (**+{rmsle_wrong_mid - rmsle_clean:.5f}** RMSLE penalty)
- **Best-of-two worst-case RMSLE penalty `(Twin, Slot B)` vs single-submission midpoint (`n = 1,459`):**
  - **`final_blend_market.csv` (`${np.expm1(z_market):,.0f}`):** `+{pen_mkt_blend*1e4:.1f}e-4` over `[twin, blend]`, `+{pen_mkt_svr*1e4:.1f}e-4` over `[twin, svr_rbf]`
  - **`final_blend_midpoint.csv` (`${np.expm1(z_mid):,.0f}`):** `+{pen_mid_blend*1e4:.1f}e-4` over `[twin, blend]`, `+{pen_mid_svr*1e4:.1f}e-4` over `[twin, svr_rbf]`

## 3. Pre-Registered Final Submissions (Slots A & B + Fallback)

1. **Slot A (`submissions/final_blend_twin.csv`):** `drop2` blend on all normal rows + twin rule (**${diag_a['pred2550_usd']:,.0f}**) on `Id 2550` (GO as is).
   - Log-space stats: mean `{diag_a['log1p_mean']:.4f}` (train `{diag_a['train_log1p_mean']:.4f}`), std `{diag_a['log1p_std']:.4f}` (train `{diag_a['train_log1p_std']:.4f}`), p01 `{diag_a['log1p_p01']:.3f}`, median `{diag_a['log1p_median']:.3f}`, p99 `{diag_a['log1p_p99']:.3f}`.
   - Top-5 test predictions: `{[(i, round(p)) for i, p in diag_a['top5']]}`
2. **Slot B (`submissions/final_blend_market.csv`):** `drop2` blend on all normal rows + `{primary_gbdt}` `drop2` market value (**${diag_market['pred2550_usd']:,.0f}**) on `Id 2550` — recommended second submission under Kaggle's rolling leaderboard (scored on 100% of test data, best score counts) and standard best-of-two final selection.
   - Log-space stats: mean `{diag_market['log1p_mean']:.4f}` (train `{diag_market['train_log1p_mean']:.4f}`), std `{diag_market['log1p_std']:.4f}` (train `{diag_market['train_log1p_std']:.4f}`), p01 `{diag_market['log1p_p01']:.3f}`, median `{diag_market['log1p_median']:.3f}`, p99 `{diag_market['log1p_p99']:.3f}`.
   - Top-5 test predictions: `{[(i, round(p)) for i, p in diag_market['top5']]}`
3. **Fallback (`submissions/final_blend_midpoint.csv`):** `drop2` blend on all normal rows + log-midpoint hedge (**${diag_b['pred2550_usd']:,.0f}**) on `Id 2550` — retained unchanged for single-submission-only scoring.
   - Log-space stats: mean `{diag_b['log1p_mean']:.4f}` (train `{diag_b['train_log1p_mean']:.4f}`), std `{diag_b['log1p_std']:.4f}` (train `{diag_b['train_log1p_std']:.4f}`), p01 `{diag_b['log1p_p01']:.3f}`, median `{diag_b['log1p_median']:.3f}`, p99 `{diag_b['log1p_p99']:.3f}`.
   - Top-5 test predictions: `{[(i, round(p)) for i, p in diag_b['top5']]}`

---

## 4. Pairwise OOF Residual Correlation (1,458 Clean Rows)

```text
{corr_df.round(4).to_string()}
```

---

## 5. Top 15 Largest OOF Errors on Clean Rows (`1,458` rows)

{chr(10).join(top15_lines)}

---

## 6. Flagged Test Edge-Case Row Audit (`12` rows, no blanket auto-clipping)

{chr(10).join(flagged_lines)}
"""

    ID2550_DECISION_PATH.parent.mkdir(parents=True, exist_ok=True)
    ID2550_DECISION_PATH.write_text(report_md, encoding="utf-8")

    print(f"\n[Submission A OK] {diag_a['path']} | Id2550=${diag_a['pred2550_usd']:,.0f} | log1p std={diag_a['log1p_std']:.4f}")
    print(f"[Submission B OK] {diag_market['path']} | Id2550=${diag_market['pred2550_usd']:,.0f} | log1p std={diag_market['log1p_std']:.4f}")
    print(f"[Fallback Mid OK] {diag_b['path']} | Id2550=${diag_b['pred2550_usd']:,.0f} | log1p std={diag_b['log1p_std']:.4f}")
    print(f"[Decision Record] {ID2550_DECISION_PATH}")
    print(f"[Phase 4+5 complete in {time.perf_counter()-t0:.1f}s]")


if __name__ == "__main__":
    main()
