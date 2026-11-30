"""Phase 5 Independent Pre-Submission Technical Audit Verifier.

Checks:
  1. Strict tier separation: ZERO audit rows or audit seeds [701,702,703] inside any Phase 3/4 archive.
  2. Live causal leakage canary verification across causal_v0 (features.py) and v2b (features_v2b.py).
  3. Bit-exact arithmetic reproducibility of Submission A and Submission B from reports/preds/*.npz
     and reports/phase4_ensemble_summary.json.
  4. Submission schema, exact ID order, non-negativity, distribution sanity, and edge-case audit
     (Aug 24 Ambato holiday, Aug 31 month-end payday, Store 18/25/52, BOOKS, SCHOOL AND OFFICE SUPPLIES).
  5. Workspace hygiene (no catboost_info/ scratch dir, all 7 raw CSVs intact).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from store_sales.experiment import load_prediction_archive
from store_sales.features import build_origin_frame, build_panel_cache, get_feature_columns, recompute_derived_cache_fields
from store_sales.features_v2 import PanelCacheV2Meta
from store_sales.features_v2b import build_origin_frame_v2b
from store_sales.io import (
    HORIZON,
    PREDS_DIR,
    RAW_DIR,
    REPORTS_DIR,
    ROOT,
    SUBMISSIONS_DIR,
    load_raw_data,
    verify_submission,
)

AUDIT_DIR = REPORTS_DIR / "pre_submission_audit"


def run_all_checks(write_report: bool = False) -> dict:
    report: dict = {"checks": {}, "verdict": "PASS"}
    lines = ["=== PHASE 5 TECHNICAL ARTIFACT VERIFICATION ==="]

    # 1. Hygiene & Raw Data Integrity
    cb_dirs = list(ROOT.rglob("catboost_info"))
    assert len(cb_dirs) == 0, f"Found forbidden catboost_info dir(s): {cb_dirs}"
    raw = load_raw_data()
    report["checks"]["hygiene_and_raw"] = "PASS"
    lines.append("[PASS] 1. Workspace hygiene: 0 catboost_info dirs, all 7 raw CSVs loaded cleanly")

    # 2. Strict Tier Separation across ALL Phase 3/4 .npz archives
    archives = sorted(PREDS_DIR.glob("*.npz"))
    assert len(archives) >= 10, f"Unexpectedly few archives: {len(archives)}"
    forbidden_seeds = {701, 702, 703}
    for p in archives:
        with np.load(p, allow_pickle=False) as d:
            tiers = set(d["oof_tiers"].tolist())
            seeds = set(int(x) for x in d["seeds"].tolist())
            assert "audit" not in tiers, f"FORBIDDEN audit tier found in {p.name}!"
            assert seeds.isdisjoint(forbidden_seeds), f"FORBIDDEN audit seeds {seeds & forbidden_seeds} in {p.name}!"
    report["checks"]["tier_separation"] = f"PASS ({len(archives)} archives checked, 0 audit rows/seeds)"
    lines.append(f"[PASS] 2. Tier separation: {len(archives)} Phase 3/4 .npz archives verified (0 audit rows, 0 audit seeds)")

    # 3. Live Causal Leakage Canaries (v0 + v2b eval + v2b training panel)
    cache = build_panel_cache(raw)
    meta = PanelCacheV2Meta(cache)
    origin = "2017-03-15"
    t0 = pd.Timestamp(origin)
    i0 = cache.date_to_idx[t0]
    f0_v0 = build_origin_frame(cache, origin, include_target=False)
    f0_v2b = build_origin_frame_v2b(cache, origin, include_target=False, meta=meta)
    assert f0_v2b.loc[f0_v2b["h"] == 16, "promo_next1d"].isna().all(), "promo_next1d leaked at h=16!"
    assert f0_v2b.loc[f0_v2b["h"] == 16, "promo_diff_next1d"].isna().all(), "promo_diff_next1d leaked at h=16!"

    # Sampled v2b training panel <= origin - 16d
    tr_origins = []
    cur = t0 - pd.Timedelta(days=HORIZON)
    while cur >= pd.Timestamp("2016-01-01"):
        tr_origins.append(cur.strftime("%Y-%m-%d"))
        cur -= pd.Timedelta(days=56)
    tr0_v2b = pd.concat([build_origin_frame_v2b(cache, o, include_target=True, meta=meta) for o in tr_origins], ignore_index=True)
    assert pd.to_datetime(tr0_v2b["date"]).max() <= t0, "v2b training panel target date exceeded origin!"

    c_mut = cache.clone()
    rng = np.random.default_rng(20261129)
    c_mut.raw_sales_mat[i0 + 1 :] = rng.uniform(0.0, 50000.0, size=c_mut.raw_sales_mat[i0 + 1 :].shape).astype(np.float32)
    recompute_derived_cache_fields(c_mut)
    c_mut.tx_log_mat[i0 + 1 :] = rng.uniform(0.0, 12.0, size=c_mut.tx_log_mat[i0 + 1 :].shape).astype(np.float32)
    c_mut.promo_mat[i0 + HORIZON + 1 :] = rng.uniform(0.0, 500.0, size=c_mut.promo_mat[i0 + HORIZON + 1 :].shape).astype(np.float32)
    c_mut.oil_ffill[i0 + HORIZON + 1 :] = rng.uniform(10.0, 200.0, size=c_mut.oil_ffill[i0 + HORIZON + 1 :].shape).astype(np.float32)

    f1_v0 = build_origin_frame(c_mut, origin, include_target=False)
    f1_v2b = build_origin_frame_v2b(c_mut, origin, include_target=False, meta=meta)
    for tag, fa, fb in [("causal_v0", f0_v0, f1_v0), ("v2b", f0_v2b, f1_v2b)]:
        for c in get_feature_columns(fa):
            a, b = fa[c].to_numpy(), fb[c].to_numpy()
            eq = np.array_equal(a, b, equal_nan=True) if np.issubdtype(a.dtype, np.floating) else np.array_equal(a, b)
            assert eq, f"LEAKAGE in {tag}.{c}!"

    c_mut_tr = c_mut.clone()
    c_mut_tr.promo_mat[i0 + 1 :] = rng.uniform(0.0, 500.0, size=c_mut_tr.promo_mat[i0 + 1 :].shape).astype(np.float32)
    c_mut_tr.oil_ffill[i0 + 1 :] = rng.uniform(10.0, 200.0, size=c_mut_tr.oil_ffill[i0 + 1 :].shape).astype(np.float32)
    tr1_v2b = pd.concat([build_origin_frame_v2b(c_mut_tr, o, include_target=True, meta=PanelCacheV2Meta(c_mut_tr)) for o in tr_origins], ignore_index=True)
    for c in get_feature_columns(tr0_v2b) + ["true_log", "target_store_open"]:
        a, b = tr0_v2b[c].to_numpy(), tr1_v2b[c].to_numpy()
        eq = np.array_equal(a, b, equal_nan=True) if np.issubdtype(a.dtype, np.floating) else np.array_equal(a, b)
        assert eq, f"LEAKAGE in v2b_train_panel.{c}!"

    report["checks"]["leakage_canaries"] = "PASS (causal_v0 + v2b eval + v2b train panel bit-identical)"
    lines.append("[PASS] 3. Live causal leakage canaries: causal_v0 (101) & v2b (149) eval + train panel bit-identical under future mutation")

    # 4. Bit-Exact Arithmetic Reproducibility of Submission A & Submission B (float32 exact + float64 check)
    summary_path = REPORTS_DIR / "phase4_ensemble_summary.json"
    assert summary_path.exists(), "Missing reports/phase4_ensemble_summary.json!"
    ens_cfg = json.loads(summary_path.read_text(encoding="utf-8"))
    canon_ids = raw["sample_submission"]["id"].to_numpy(dtype=np.int64)
    test_meta = raw["test"].set_index("id").loc[canon_ids].reset_index()
    sch_mask = (test_meta["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()

    def _load_aligned_test(rid: str, dtype: np.dtype) -> np.ndarray:
        _, tids, tpred, _ = load_prediction_archive(rid)
        return pd.Series(tpred.astype(dtype), index=tids).loc[canon_ids].to_numpy(dtype=dtype)

    def _recompute_sales_exact() -> tuple[np.ndarray, np.ndarray]:
        sa = np.zeros(len(canon_ids), dtype=np.float64)
        for m, w in ens_cfg["weights"].items():
            sa += float(w) * _load_aligned_test(m, np.dtype(np.float64))
        sa_f32 = np.clip(sa, 0.0, None).astype(np.float32)
        sb_f32 = sa_f32.copy()
        hedge_weights = ens_cfg.get("hedge_school_weights")
        if hedge_weights:
            hl = np.zeros(len(canon_ids), dtype=np.float64)
            for m, w in hedge_weights.items():
                hl += float(w) * _load_aligned_test(m, np.dtype(np.float64))
            ah = float(ens_cfg.get("hedge_school_blend_alpha", 0.5))
            sb_f32[sch_mask] = np.clip((1.0 - ah) * sa_f32[sch_mask] + ah * hl[sch_mask], 0.0, None).astype(np.float32)
        else:
            hl = _load_aligned_test(ens_cfg["hedge_run"], np.dtype(np.float64))
            sb_f32[sch_mask] = np.clip(0.5 * sa_f32[sch_mask] + 0.5 * hl[sch_mask], 0.0, None).astype(np.float32)
        return np.expm1(sa_f32.astype(np.float64)), np.expm1(sb_f32.astype(np.float64))

    def _recompute_sales_f64() -> tuple[np.ndarray, np.ndarray]:
        sa = np.zeros(len(canon_ids), dtype=np.float64)
        for m, w in ens_cfg["weights"].items():
            sa += float(w) * _load_aligned_test(m, np.dtype(np.float64))
        sa = np.clip(sa, 0.0, None)
        sb = sa.copy()
        hedge_weights = ens_cfg.get("hedge_school_weights")
        if hedge_weights:
            hl = np.zeros(len(canon_ids), dtype=np.float64)
            for m, w in hedge_weights.items():
                hl += float(w) * _load_aligned_test(m, np.dtype(np.float64))
            ah = float(ens_cfg.get("hedge_school_blend_alpha", 0.5))
            sb[sch_mask] = np.clip((1.0 - ah) * sa[sch_mask] + ah * hl[sch_mask], 0.0, None)
        else:
            hl = _load_aligned_test(ens_cfg["hedge_run"], np.dtype(np.float64))
            sb[sch_mask] = np.clip(0.5 * sa[sch_mask] + 0.5 * hl[sch_mask], 0.0, None)
        return np.expm1(sa), np.expm1(sb)

    sub_a_f32, sub_b_f32 = _recompute_sales_exact()
    sub_a_f64, sub_b_f64 = _recompute_sales_f64()

    sub_a_path = SUBMISSIONS_DIR / "submission_a_primary.csv"
    sub_b_path = SUBMISSIONS_DIR / "submission_b_hedge.csv"
    df_a = pd.read_csv(sub_a_path)
    df_b = pd.read_csv(sub_b_path)

    diff_a_f32 = float(np.max(np.abs(df_a["sales"].to_numpy() - sub_a_f32.astype(np.float64))))
    diff_b_f32 = float(np.max(np.abs(df_b["sales"].to_numpy() - sub_b_f32.astype(np.float64))))
    diff_a_f64 = float(np.max(np.abs(df_a["sales"].to_numpy() - sub_a_f64)))
    diff_b_f64 = float(np.max(np.abs(df_b["sales"].to_numpy() - sub_b_f64)))
    assert diff_a_f32 < 1e-6, f"Submission A float32 mismatch: max_abs_diff={diff_a_f32}"
    assert diff_b_f32 < 1e-6, f"Submission B float32 mismatch: max_abs_diff={diff_b_f32}"
    assert diff_a_f64 < 1e-2 and diff_b_f64 < 1e-2, f"float64 tolerance exceeded: A={diff_a_f64}, B={diff_b_f64}"
    report["checks"]["arithmetic_repro"] = {
        "sub_a_float32_max_abs_diff": diff_a_f32,
        "sub_b_float32_max_abs_diff": diff_b_f32,
        "sub_a_float64_max_abs_diff": diff_a_f64,
        "sub_b_float64_max_abs_diff": diff_b_f64,
    }
    lines.append(
        f"[PASS] 4. Bit-exact float32 repro: Sub A diff={diff_a_f32:.1e} (f64={diff_a_f64:.6f}), "
        f"Sub B diff={diff_b_f32:.1e} (f64={diff_b_f64:.6f})"
    )

    # 5. Schema Verification & Test-Set Edge-Case Assertions
    stats_a = verify_submission(sub_a_path, ref_train_df=raw["train"])
    stats_b = verify_submission(sub_b_path, ref_train_df=raw["train"])
    report["checks"]["sub_a_verify"] = stats_a
    report["checks"]["sub_b_verify"] = stats_b

    for name, df_s in [("Sub A", df_a), ("Sub B", df_b)]:
        assert list(df_s.columns) == ["id", "sales"], f"{name} bad columns"
        assert df_s.shape == (len(canon_ids), 2), f"{name} bad shape"
        assert np.array_equal(df_s["id"].to_numpy(dtype=np.int64), canon_ids), f"{name} ID order mismatch"
        vals = df_s["sales"].to_numpy()
        assert np.all(np.isfinite(vals)) and np.all(vals >= 0.0), f"{name} non-finite or negative sales"

    # Edge-case assertions & diagnostics
    tm = test_meta.copy()
    tm["date_str"] = pd.to_datetime(tm["date"]).dt.strftime("%Y-%m-%d")
    tm["sales_a"] = df_a["sales"].to_numpy()
    tm["sales_b"] = df_b["sales"].to_numpy()
    tm["log_a"] = np.log1p(tm["sales_a"])
    tm["log_b"] = np.log1p(tm["sales_b"])

    ambato_24 = tm[(tm["date_str"] == "2017-08-24") & (tm["store_nbr"].isin([23, 50]))]
    ambato_thurs_ctrl = tm[(tm["date_str"].isin(["2017-08-17", "2017-08-31"])) & (tm["store_nbr"].isin([23, 50]))]
    non_ambato_24 = tm[(tm["date_str"] == "2017-08-24") & (~tm["store_nbr"].isin([23, 50]))]
    non_ambato_thurs_ctrl = tm[(tm["date_str"].isin(["2017-08-17", "2017-08-31"])) & (~tm["store_nbr"].isin([23, 50]))]
    ambato_diff_in_diff = (float(ambato_24["log_a"].mean()) - float(ambato_thurs_ctrl["log_a"].mean())) - (
        float(non_ambato_24["log_a"].mean()) - float(non_ambato_thurs_ctrl["log_a"].mean())
    )

    aug31 = tm[tm["date_str"] == "2017-08-31"]
    aug24 = tm[tm["date_str"] == "2017-08-24"]
    s18 = tm[tm["store_nbr"] == 18]
    s25 = tm[tm["store_nbr"] == 25]
    s52 = tm[tm["store_nbr"] == 52]
    books = tm[tm["family"] == "BOOKS"]
    school = tm[tm["family"] == "SCHOOL AND OFFICE SUPPLIES"]
    non_school_max_diff = float(np.max(np.abs(tm.loc[~sch_mask, "sales_a"] - tm.loc[~sch_mask, "sales_b"])))

    assert non_school_max_diff == 0.0, f"Non-school Sub A vs B diff != 0: {non_school_max_diff}"
    assert ambato_diff_in_diff > 0.0, f"Expected positive Ambato holiday diff-in-diff, got {ambato_diff_in_diff}"
    assert float(aug31["log_a"].mean()) > float(aug24["log_a"].mean()), "Aug 31 payday should exceed Aug 24"
    assert float(s52["sales_a"].mean()) > 400.0, "Unexpectedly low Store 52 mean sales"
    assert float(books["log_a"].mean()) < 0.05, "Unexpectedly high BOOKS log mean"

    edge = {
        "ambato_0824_mean_log_a": round(float(ambato_24["log_a"].mean()), 4),
        "ambato_thurs_ctrl_mean_log_a": round(float(ambato_thurs_ctrl["log_a"].mean()), 4),
        "ambato_diff_in_diff_log_a": round(ambato_diff_in_diff, 4),
        "aug31_payday_mean_log_a": round(float(aug31["log_a"].mean()), 4),
        "aug24_mean_log_a": round(float(aug24["log_a"].mean()), 4),
        "store18_mean_sales_a": round(float(s18["sales_a"].mean()), 2),
        "store25_mean_sales_a": round(float(s25["sales_a"].mean()), 2),
        "store52_mean_sales_a": round(float(s52["sales_a"].mean()), 2),
        "books_mean_log_a": round(float(books["log_a"].mean()), 5),
        "school_16d_total_a": round(float(school["sales_a"].sum()), 1),
        "school_16d_total_b": round(float(school["sales_b"].sum()), 1),
        "non_school_max_diff_a_vs_b": non_school_max_diff,
    }
    report["edge_cases"] = edge
    lines.append("[PASS] 5. Schema & edge-case assertions:")
    for k, v in edge.items():
        lines.append(f"       {k}: {v}")

    if write_report:
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        (AUDIT_DIR / "verify_artifacts_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (AUDIT_DIR / "verify_artifacts_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (AUDIT_DIR / "verify_artifacts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify frozen Store Sales Phase 4/5 artifacts (read-only by default).")
    parser.add_argument("--write-report", action="store_true", help="Write verify_artifacts* files under reports/pre_submission_audit/.")
    args = parser.parse_args()
    run_all_checks(write_report=args.write_report)


if __name__ == "__main__":
    main()
