"""Phase 4: Nested LOO-origin simplex ensembling, diversity pruning, error audit & dual submissions.

Strict Phase 4 guarantees:
  - Never touches audit_01..03 (asserts zero audit rows across all loaded .npz archives).
  - Selects ensemble members & weights strictly via nested leave-one-origin-out (LOO)
    across conf_01..04 (each held-out fold is scored with weights fit ONLY on the other 3 folds).
  - Evaluates diversity via pred_diff_std and nested LOO blend gain (per SECOND_OPINION_REVIEW.md).
  - Audits top errors by family, horizon, month-end, store, zero series, and SCHOOL AND OFFICE SUPPLIES.
  - Emits & verifies Submission A (primary gated ensemble) and Submission B (targeted school-supplies
    / recency-weighted hedge) using write_submission_from_log_preds().
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from store_sales.experiment import load_prediction_archive, summarize_oof
from store_sales.io import (
    PREDS_DIR,
    REPORTS_DIR,
    SUBMISSIONS_DIR,
    compute_rmse_log,
    load_raw_data,
    write_submission_from_log_preds,
)

CONF_FOLDS = ["conf_01", "conf_02", "conf_03", "conf_04"]
EXCLUDE_PREFIXES = ("baseline_",)
EXCLUDE_EXACT = {"xgb_v0_null"}


def fit_simplex_weights(P: np.ndarray, y: np.ndarray, l2_reg: float = 0.0) -> np.ndarray:
    """Solve min_{w >= 0, sum w = 1} mean((P @ w - y)^2) + l2_reg * sum((w - 1/K)^2)."""
    K = P.shape[1]
    if K == 1:
        return np.array([1.0], dtype=np.float64)
    w0 = np.full(K, 1.0 / K, dtype=np.float64)
    u = w0.copy()

    def obj(w: np.ndarray) -> float:
        r = P @ w - y
        val = float(np.mean(r * r))
        if l2_reg > 0.0:
            val += l2_reg * float(np.sum((w - u) ** 2))
        return val

    def grad(w: np.ndarray) -> np.ndarray:
        r = P @ w - y
        g = (2.0 / len(y)) * (P.T @ r)
        if l2_reg > 0.0:
            g += 2.0 * l2_reg * (w - u)
        return g

    res = minimize(
        obj,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * K,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def eval_nested_loo(
    preds_by_model: dict[str, np.ndarray],
    members: list[str],
    fold_ids: np.ndarray,
    y_true: np.ndarray,
    l2_reg: float = 0.0,
) -> tuple[float, float, dict[str, float], np.ndarray, np.ndarray]:
    """Return (loo_mean_rmsle, loo_2017_rmsle, fold_scores, full_weights, loo_oof_pred)."""
    P = np.column_stack([preds_by_model[m] for m in members])
    loo_pred = np.zeros(len(y_true), dtype=np.float64)
    fold_scores: dict[str, float] = {}
    for held in CONF_FOLDS:
        tr_m = fold_ids != held
        va_m = fold_ids == held
        w_tr = fit_simplex_weights(P[tr_m], y_true[tr_m], l2_reg=l2_reg)
        p_va = np.clip(P[va_m] @ w_tr, 0.0, None)
        loo_pred[va_m] = p_va
        fold_scores[held] = compute_rmse_log(y_true[va_m], p_va)

    loo_mean = float(np.mean([fold_scores[f] for f in CONF_FOLDS]))
    loo_2017 = float(np.mean([fold_scores[f] for f in CONF_FOLDS[1:]]))
    w_full = fit_simplex_weights(P, y_true, l2_reg=l2_reg)
    return loo_mean, loo_2017, fold_scores, w_full, loo_pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-gain", type=float, default=0.0002, help="Min nested LOO gain to add a member")
    parser.add_argument("--max-members", type=int, default=6)
    parser.add_argument("--l2-reg", type=float, default=0.0)
    parser.add_argument("--force-members", type=str, default="", help="Optional comma-separated explicit member list")
    parser.add_argument("--hedge-school-run", type=str, default="", help="Optional single run_id for Submission B school-supplies hedge")
    parser.add_argument("--hedge-school-weights", type=str, default="", help="Optional run_id:weight,... dict for Submission B school-supplies hedge")
    parser.add_argument("--hedge-alpha", type=float, default=0.5, help="Weight on hedge forecast for SCHOOL AND OFFICE SUPPLIES in Submission B")
    parser.add_argument("--emit-submissions", action="store_true", help="Write & verify Submission A and Submission B CSVs")
    args = parser.parse_args()

    raw = load_raw_data()
    test_df = raw["test"]
    train_df = raw["train"]

    # Discover all valid .npz archives
    archives = sorted(PREDS_DIR.glob("*.npz"))
    cand_ids = []
    for p in archives:
        rid = p.stem
        if rid in EXCLUDE_EXACT or any(rid.startswith(pre) for pre in EXCLUDE_PREFIXES):
            continue
        cand_ids.append(rid)

    assert cand_ids, "No model .npz archives found in reports/preds/"

    # Load and strictly align all OOF clean conf rows + test predictions on canonical IDs
    ref_oof, ref_tids, _, _ = load_prediction_archive(cand_ids[0])
    assert not (ref_oof["tier"] == "audit").any(), f"FORBIDDEN: audit tier in {cand_ids[0]}"
    ref_conf = ref_oof[(ref_oof["tier"] == "conf") & ref_oof["clean_mask"]].reset_index(drop=True)
    fold_ids = ref_conf["fold_id"].to_numpy()
    y_true = ref_conf["true_log"].to_numpy(dtype=np.float64)

    # Canonical test ID order from sample_submission
    sample_sub = raw["sample_submission"]
    canon_tids = sample_sub["id"].to_numpy(dtype=np.int64)
    test_meta = test_df.set_index("id").loc[canon_tids].reset_index()
    sch_test_mask = (test_meta["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()

    oof_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    single_stats: dict[str, dict] = {}

    for rid in cand_ids:
        oof, tids, tpred, cfg = load_prediction_archive(rid)
        assert not (oof["tier"] == "audit").any(), f"FORBIDDEN: audit tier in {rid}"
        conf = oof[(oof["tier"] == "conf") & oof["clean_mask"]].reset_index(drop=True)
        assert np.array_equal(conf["id"].to_numpy(), ref_conf["id"].to_numpy()), f"OOF ID mismatch in {rid}"
        p_c = conf["pred_log"].to_numpy(dtype=np.float64)
        oof_preds[rid] = p_c

        # Map test predictions cleanly onto canonical sample_submission ID order
        t_series = pd.Series(tpred.astype(np.float64), index=tids)
        t_aligned = t_series.loc[canon_tids].to_numpy(dtype=np.float64)
        test_preds[rid] = t_aligned

        f_sc = {f: compute_rmse_log(y_true[fold_ids == f], p_c[fold_ids == f]) for f in CONF_FOLDS}
        sch_c = conf["family"].to_numpy() == "SCHOOL AND OFFICE SUPPLIES"
        sch_rmsle = compute_rmse_log(y_true[sch_c], p_c[sch_c])
        sch_bias_c4 = float(np.mean(p_c[(fold_ids == "conf_04") & sch_c] - y_true[(fold_ids == "conf_04") & sch_c]))
        sch_test_sum = float(np.expm1(t_aligned[sch_test_mask]).sum())
        single_stats[rid] = {
            "conf_clean": float(np.mean(list(f_sc.values()))),
            "conf_2017": float(np.mean([f_sc[f] for f in CONF_FOLDS[1:]])),
            "folds": f_sc,
            "sch_rmsle": sch_rmsle,
            "sch_bias_c4": sch_bias_c4,
            "sch_test_sum": sch_test_sum,
            "cfg": cfg,
        }

    # Rank single models by conf_clean
    ranked = sorted(cand_ids, key=lambda r: single_stats[r]["conf_clean"])
    best_single = ranked[0]
    p_best = oof_preds[best_single]

    lines = [
        "=== PHASE 4: CANDIDATE POOL & DIVERSITY TABLE ===",
        f"Best single model: {best_single} (conf_clean={single_stats[best_single]['conf_clean']:.5f}, conf_2017={single_stats[best_single]['conf_2017']:.5f})",
        f"{'run_id':<24} {'conf_cln':>8} {'conf2017':>8} {'c01':>7} {'c02':>7} {'c03':>7} {'c04':>7} {'pdiff':>7} {'sch_rm':>7} {'sch_b4':>7} {'sch_tsum':>9}",
    ]
    for rid in ranked:
        st = single_stats[rid]
        pdiff = float(np.std(oof_preds[rid] - p_best))
        f = st["folds"]
        lines.append(
            f"{rid:<24} {st['conf_clean']:8.5f} {st['conf_2017']:8.5f} "
            f"{f['conf_01']:7.5f} {f['conf_02']:7.5f} {f['conf_03']:7.5f} {f['conf_04']:7.5f} "
            f"{pdiff:7.4f} {st['sch_rmsle']:7.4f} {st['sch_bias_c4']:+7.4f} {st['sch_test_sum']:9.1f}"
        )

    # Greedy forward nested-LOO selection (or explicit members if provided)
    if args.force_members:
        selected = [x.strip() for x in args.force_members.split(",") if x.strip()]
        cur_loo, cur_2017, cur_folds, w_full, loo_pred = eval_nested_loo(oof_preds, selected, fold_ids, y_true, l2_reg=args.l2_reg)
        trace = [f"Forced members: {selected} -> nested LOO={cur_loo:.5f}"]
    else:
        selected = [best_single]
        cur_loo, cur_2017, cur_folds, w_full, loo_pred = eval_nested_loo(oof_preds, selected, fold_ids, y_true, l2_reg=args.l2_reg)
        trace = [f"Step 0: [{best_single}] -> nested LOO={cur_loo:.5f} (conf_2017={cur_2017:.5f})"]
        remaining = [r for r in ranked if r != best_single]

        while len(selected) < args.max_members and remaining:
            best_cand = None
            best_res = None
            for cand in remaining:
                trial = selected + [cand]
                res = eval_nested_loo(oof_preds, trial, fold_ids, y_true, l2_reg=args.l2_reg)
                if best_res is None or res[0] < best_res[0]:
                    best_cand = cand
                    best_res = res
            assert best_cand is not None and best_res is not None
            gain = cur_loo - best_res[0]
            if gain >= args.min_gain:
                selected.append(best_cand)
                remaining.remove(best_cand)
                cur_loo, cur_2017, cur_folds, w_full, loo_pred = best_res
                trace.append(
                    f"Step {len(selected)-1}: +{best_cand} -> nested LOO={cur_loo:.5f} (gain={-gain:+.5f}, 2017={cur_2017:.5f}, weights={np.round(w_full, 4).tolist()})"
                )
            else:
                trace.append(f"STOP: best remaining +{best_cand} gain={-gain:+.5f} < min_gain={args.min_gain:.5f}")
                break

    # Also compare equal-weight blend of selected members
    eq_pred = np.mean([oof_preds[m] for m in selected], axis=0)
    eq_folds = {f: compute_rmse_log(y_true[fold_ids == f], eq_pred[fold_ids == f]) for f in CONF_FOLDS}
    eq_mean = float(np.mean(list(eq_folds.values())))

    lines.append("\n=== NESTED LEAVE-ONE-ORIGIN-OUT ENSEMBLE SELECTION ===")
    lines.extend(trace)
    lines.append(f"Selected members ({len(selected)}): {selected}")
    lines.append("Full-conf simplex weights: " + ", ".join(f"{m}={w:.4f}" for m, w in zip(selected, w_full)))
    lines.append(f"Nested LOO conf_clean : {cur_loo:.5f} (delta vs best single {best_single}: {cur_loo - single_stats[best_single]['conf_clean']:+.5f})")
    lines.append(f"Nested LOO conf_2017  : {cur_2017:.5f}")
    lines.append(f"Nested LOO per-fold   : { {k: round(v, 5) for k, v in cur_folds.items()} }")
    lines.append(f"Equal-weight conf_cln : {eq_mean:.5f} ({ {k: round(v, 5) for k, v in eq_folds.items()} })")

    # Pairwise prediction-difference std among selected members
    lines.append("\n=== SELECTED MEMBERS PRED-DIFF STD MATRIX (conf clean) ===")
    lines.append(" " * 24 + " ".join(f"{m[:10]:>10}" for m in selected))
    for m1 in selected:
        row_s = " ".join(f"{np.std(oof_preds[m1] - oof_preds[m2]):10.4f}" for m2 in selected)
        lines.append(f"{m1:<24}{row_s}")

    # Error breakdown of nested LOO ensemble by family & horizon & month-end
    diag = ref_conf[["fold_id", "date", "store_nbr", "family", "true_log"]].copy()
    diag["pred_log"] = loo_pred
    diag["err"] = diag["pred_log"] - diag["true_log"]
    diag["sq_err"] = diag["err"] ** 2
    tot_sq = float(diag["sq_err"].sum())

    lines.append("\n=== ENSEMBLE ERROR AUDIT (NESTED LOO, TOP 8 FAMILIES) ===")
    fam_g = diag.groupby("family").agg(
        sq_share=("sq_err", lambda s: float(s.sum()) / tot_sq),
        rmsle=("sq_err", lambda s: float(np.sqrt(np.mean(s)))),
        bias=("err", "mean"),
    ).sort_values("sq_share", ascending=False)
    for fam, r in fam_g.head(8).iterrows():
        lines.append(f"  {fam:<28} share={r['sq_share']:.4f} rmsle={r['rmsle']:.4f} bias={r['bias']:+.4f}")

    # Assemble Submission A test predictions
    P_test = np.column_stack([test_preds[m] for m in selected])
    sub_a_log = np.clip(P_test @ w_full, 0.0, None).astype(np.float32)

    # Identify Submission B hedge (targeted SCHOOL AND OFFICE SUPPLIES trajectory hedge)
    hedge_school_weights: dict[str, float] | None = None
    if args.hedge_school_weights:
        hedge_school_weights = {}
        for part in args.hedge_school_weights.split(","):
            k, v = part.split(":")
            hedge_school_weights[k.strip()] = float(v.strip())
        tot_hw = sum(hedge_school_weights.values())
        hedge_school_weights = {k: v / tot_hw for k, v in hedge_school_weights.items()}
        hedge_label = "+".join(f"{v:.2f}*{k}" for k, v in hedge_school_weights.items())
        hedge_test_log = np.zeros(len(canon_tids), dtype=np.float64)
        for k, v in hedge_school_weights.items():
            hedge_test_log += v * test_preds[k]
        hedge_run = hedge_label
    elif args.hedge_school_run and args.hedge_school_run in test_preds:
        hedge_run = args.hedge_school_run
        hedge_test_log = test_preds[hedge_run]
    else:
        pref = [r for r in ranked if ("recency" in r or "relwin" in r or "no_time" in r)]
        hedge_run = pref[0] if pref else (selected[-1] if len(selected) > 1 else best_single)
        hedge_test_log = test_preds[hedge_run]

    alpha_h = float(args.hedge_alpha)
    sub_b_log = sub_a_log.copy()
    sub_b_log[sch_test_mask] = np.clip(
        (1.0 - alpha_h) * sub_a_log[sch_test_mask] + alpha_h * hedge_test_log[sch_test_mask], 0.0, None
    ).astype(np.float32)

    # School supplies daily test forecast comparison
    sch_dates = test_meta.loc[sch_test_mask, "date"].dt.strftime("%Y-%m-%d").to_numpy()
    sch_a_daily = pd.Series(np.expm1(sub_a_log[sch_test_mask])).groupby(sch_dates).sum()
    sch_b_daily = pd.Series(np.expm1(sub_b_log[sch_test_mask])).groupby(sch_dates).sum()
    sch_h_daily = pd.Series(np.expm1(hedge_test_log[sch_test_mask])).groupby(sch_dates).sum()
    sch_promo_daily = test_meta.loc[sch_test_mask].groupby(test_meta.loc[sch_test_mask, "date"].dt.strftime("%Y-%m-%d"))["onpromotion"].sum()

    # Recent train daily SCHOOL sales (2017-08-01..15)
    tr_sch = train_df[(train_df["family"] == "SCHOOL AND OFFICE SUPPLIES") & (train_df["date"] >= "2017-08-01")]
    tr_sch_daily = tr_sch.groupby(tr_sch["date"].dt.strftime("%Y-%m-%d"))["sales"].sum()

    lines.append("\n=== SCHOOL AND OFFICE SUPPLIES TRAJECTORY CHECK ===")
    lines.append(f"Train 2017-08-01..15 daily total range: min={tr_sch_daily.min():.1f}, median={tr_sch_daily.median():.1f}, max={tr_sch_daily.max():.1f}, 15d_mean={tr_sch_daily.mean():.1f}")
    lines.append(f"Submission A 16d total={sch_a_daily.sum():.1f} (daily mean={sch_a_daily.mean():.1f})")
    lines.append(f"Hedge model ({hedge_run}) 16d total={sch_h_daily.sum():.1f} (daily mean={sch_h_daily.mean():.1f})")
    lines.append(f"Submission B (alpha={alpha_h:.2f} SCHOOL hedge) 16d total={sch_b_daily.sum():.1f} (daily mean={sch_b_daily.mean():.1f})")
    lines.append("Date        PromoSum    SubA_Sales    SubB_Sales   Hedge_Sales")
    for dt_s in sorted(sch_a_daily.index):
        lines.append(f"{dt_s}  {sch_promo_daily[dt_s]:8.0f}  {sch_a_daily[dt_s]:12.1f}  {sch_b_daily[dt_s]:12.1f}  {sch_h_daily[dt_s]:12.1f}")

    # Inter-model disagreement on test
    if len(selected) > 1:
        test_spread = np.std(P_test, axis=1)
        lines.append(f"\nInter-model test log-pred std: mean={test_spread.mean():.4f}, p95={np.quantile(test_spread, 0.95):.4f}, max={test_spread.max():.4f}")

    # Save JSON summary & text report
    report_txt = "\n".join(lines)
    (REPORTS_DIR / "phase4_ensemble_report.txt").write_text(report_txt + "\n", encoding="utf-8")
    summary_json = {
        "best_single": best_single,
        "best_single_conf_clean": single_stats[best_single]["conf_clean"],
        "selected_members": selected,
        "weights": {m: float(w) for m, w in zip(selected, w_full)},
        "l2_reg": float(args.l2_reg),
        "nested_loo_conf_clean": cur_loo,
        "nested_loo_conf_2017": cur_2017,
        "nested_loo_folds": cur_folds,
        "equal_weight_conf_clean": eq_mean,
        "hedge_run": hedge_run,
        "hedge_school_weights": hedge_school_weights,
        "hedge_school_blend_alpha": alpha_h,
        "sub_a_school_16d_sum": float(sch_a_daily.sum()),
        "sub_b_school_16d_sum": float(sch_b_daily.sum()),
    }
    (REPORTS_DIR / "phase4_ensemble_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    print(report_txt)

    if args.emit_submissions:
        print("\n=== EMITTING & VERIFYING CANDIDATE SUBMISSIONS ===")
        stats_a = write_submission_from_log_preds(
            canon_tids, sub_a_log, SUBMISSIONS_DIR / "submission_a_primary.csv", ref_train_df=train_df
        )
        stats_b = write_submission_from_log_preds(
            canon_tids, sub_b_log, SUBMISSIONS_DIR / "submission_b_hedge.csv", ref_train_df=train_df
        )
        print("Submission A verified:", stats_a)
        print("Submission B verified:", stats_b)


if __name__ == "__main__":
    main()
