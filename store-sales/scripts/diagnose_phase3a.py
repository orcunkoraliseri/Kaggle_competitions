"""Phase 3A diagnostics: OOF RMSLE, residual correlations, equal-weight blend, top errors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from store_sales.experiment import load_prediction_archive, summarize_oof
from store_sales.io import PREDS_DIR, REPORTS_DIR, compute_rmse_log


def main() -> None:
    candidates = ["baseline_dow4_causal", "ridge_v0", "lgb_v0", "xgb_v0", "catboost_v0"]
    loaded = {}
    for rid in candidates:
        if (PREDS_DIR / f"{rid}.npz").exists():
            oof_df, test_ids, test_pred_log, cfg = load_prediction_archive(rid)
            loaded[rid] = (oof_df, test_ids, test_pred_log, cfg)

    ref_oof = loaded["baseline_dow4_causal"][0]
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("=== PHASE 3A MODEL SUMMARY (CONF TIER: conf_01..conf_04) ===")
    conf_resids = {}
    conf_preds = {}
    conf_true = None
    conf_clean_mask = None
    conf_meta = None

    for rid, (oof_df, _, _, _) in loaded.items():
        s = summarize_oof(oof_df, ref_oof_df=ref_oof)
        log(
            f"  {rid:22s} | tune={s['tune_rmsle']} | conf_clean={s['conf_clean_rmsle']} | "
            f"conf_active={s['conf_active_clean_rmsle']} | conf_raw={s['conf_raw_rmsle']} | "
            f"[01={s['conf_01_aug16']}, 02={s['conf_02_mar17']}, 03={s['conf_03_jun17']}, 04={s['conf_04_aug17']}] | "
            f"s52={s['store52_rmsle']} | delta={s['delta_vs_ref']} | wins={s['conf_wins_of_4']}"
        )
        conf = oof_df[oof_df["tier"] == "conf"].reset_index(drop=True)
        mask = conf["clean_mask"].to_numpy()
        if conf_true is None:
            conf_true = conf["true_log"].to_numpy()
            conf_clean_mask = mask
            conf_meta = conf[["fold_id", "date", "store_nbr", "family"]].copy()
        conf_preds[rid] = conf["pred_log"].to_numpy()
        conf_resids[rid] = (conf["true_log"].to_numpy()[mask] - conf["pred_log"].to_numpy()[mask])

    log("\n=== OOF LOG-SPACE RESIDUAL CORRELATION MATRIX (conf clean rows) ===")
    resid_df = pd.DataFrame(conf_resids)
    log(resid_df.corr().round(4).to_string())

    # Equal-weight blend across trained ML families (excluding baseline)
    ml_ids = [r for r in ["ridge_v0", "lgb_v0", "xgb_v0", "catboost_v0"] if r in loaded]
    if len(ml_ids) >= 2:
        blend_pred = np.mean([conf_preds[r] for r in ml_ids], axis=0)
        blend_clean = compute_rmse_log(conf_true[conf_clean_mask], blend_pred[conf_clean_mask])
        per_fold = {}
        for fid in ["conf_01", "conf_02", "conf_03", "conf_04"]:
            fm = (conf_meta["fold_id"] == fid).to_numpy() & conf_clean_mask
            per_fold[fid] = round(compute_rmse_log(conf_true[fm], blend_pred[fm]), 5)
        mean_fold = round(float(np.mean(list(per_fold.values()))), 5)
        log(f"\n=== EQUAL-WEIGHT BLEND ({' + '.join(ml_ids)}) ===")
        log(f"  mean_conf_clean={mean_fold} (pooled={blend_clean:.5f}) | per_fold={per_fold}")

    # Best single model error breakdown
    best_rid = min(
        [r for r in loaded if r != "baseline_dow4_causal"],
        key=lambda r: summarize_oof(loaded[r][0])["conf_clean_rmsle"],
    )
    best_oof = loaded[best_rid][0]
    best_conf = best_oof[(best_oof["tier"] == "conf") & best_oof["clean_mask"]].copy()
    best_conf["sq_err"] = (best_conf["true_log"] - best_conf["pred_log"]) ** 2
    best_conf["date_dt"] = pd.to_datetime(best_conf["date"])
    best_conf["h"] = best_conf.groupby("fold_id")["date_dt"].rank(method="dense").astype(int)

    log(f"\n=== TOP 10 ERROR FAMILIES ON BEST SINGLE MODEL ({best_rid}, conf clean) ===")
    fam_err = best_conf.groupby("family").agg(
        sq_err_sum=("sq_err", "sum"),
        rmsle=("sq_err", lambda s: float(np.sqrt(s.mean()))),
    )
    fam_err["sq_err_share"] = fam_err["sq_err_sum"] / fam_err["sq_err_sum"].sum()
    fam_err = fam_err.sort_values("sq_err_share", ascending=False).head(10)
    log(fam_err[["sq_err_share", "rmsle"]].round(4).to_string())

    log(f"\n=== ERROR BY HORIZON h=1..16 ({best_rid}, conf clean) ===")
    h_err = best_conf.groupby("h")["sq_err"].apply(lambda s: float(np.sqrt(s.mean())))
    log("  " + ", ".join([f"h{h:02d}={v:.4f}" for h, v in h_err.items()]))

    log(f"\n=== TOP 10 ERROR STORES ({best_rid}, conf clean) ===")
    st_err = best_conf.groupby("store_nbr")["sq_err"].apply(lambda s: float(np.sqrt(s.mean()))).sort_values(ascending=False).head(10)
    log(st_err.round(4).to_string())

    out_path = REPORTS_DIR / "phase3a_diagnostics.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
