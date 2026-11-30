"""Pre-submission audit A3: (A) bit-reproduce saved OOF/test arrays from current code; (B) re-score the final
pipeline and the Phase-2 tree decisions on FRESH, never-used CV seeds 200..204 to measure split-level selection bias.

Read-only w.r.t. project ledgers: writes only reports/pre_submission_audit/a3_fresh_seed_preds.npz.
Run: .venv/Scripts/python.exe scripts/audit/pre_submission/a3_reproduce_fresh_seeds.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiments import _make_lasso_fp, _make_lgbm_fp, _make_xgb_fp  # noqa: E402

from house_prices.cv import CONFIRM_SEEDS, build_or_load_folds, get_outlier_mask, run_cv_repeats  # noqa: E402
from house_prices.features import FeatureConfig, build_linear_frames, build_tree_frames, make_linear_preprocessor  # noqa: E402
from house_prices.io import load_preds, load_raw_data  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "pre_submission_audit"
FRESH = (200, 201, 202, 203, 204)

train_raw, test_raw, _ = load_raw_data()
y = np.log1p(train_raw.SalePrice.to_numpy(float))
ids = train_raw.Id.to_numpy(int)
clean = ~np.isin(ids, [1299, 524])
omask = get_outlier_mask(train_raw)
folds = build_or_load_folds(train_raw)
# fresh seeds generated exactly like build_or_load_folds, kept in memory only
fresh = folds.copy()
for s in FRESH:
    arr = np.full(len(fresh), -1)
    for k, (_, va) in enumerate(StratifiedKFold(10, shuffle=True, random_state=s).split(np.zeros(len(fresh)), fresh.y_bin)):
        arr[va] = k
    fresh[f"fold_s{s}"] = arr

sel = json.loads((ROOT / "reports" / "selected_features.json").read_text())
lin_cfg, xgb_cfg, lgb_cfg = (FeatureConfig(**sel[k]) for k in ("linear_cfg", "xgb_cfg", "lgb_cfg"))
Xl_tr, Xl_te, spec = build_linear_frames(train_raw, test_raw, lin_cfg)
Xx_tr, Xx_te, _ = build_tree_frames(train_raw, test_raw, xgb_cfg)
Xg_tr, Xg_te, _ = build_tree_frames(train_raw, test_raw, lgb_cfg)
meta = {n: json.loads(str(np.load(ROOT / "reports" / "preds" / f"{n}.npz")["metadata"].item())) for n in ("svr_rbf", "xgb_tuned", "lgbm_tuned")}


def cvc(o: np.ndarray) -> np.ndarray:
    return np.sqrt(((o - y)[:, clean] ** 2).mean(1))


def svr_fp(Xtr, ytr, Xva, Xte, seed, fold_idx):
    p = Pipeline([("prep", make_linear_preprocessor(spec)), ("model", SVR(kernel="rbf", **meta["svr_rbf"]["params"]))])
    p.fit(Xtr, ytr)
    return p.predict(Xva), p.predict(Xte)


def enet_fp(Xtr, ytr, Xva, Xte, seed, fold_idx):
    p = Pipeline([("prep", make_linear_preprocessor(spec)),
                  ("model", ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8, 0.95, 1.0], alphas=np.logspace(-3.7, -2.0, 25), cv=5,
                                         max_iter=12000, n_jobs=-1, random_state=seed))])
    p.fit(Xtr, ytr)
    return p.predict(Xva), p.predict(Xte)


fps = {
    "svr_rbf": (svr_fp, Xl_tr, Xl_te),
    "xgb_tuned": (_make_xgb_fp(meta["xgb_tuned"]["params"]), Xx_tr, Xx_te),
    "lgbm_tuned": (_make_lgbm_fp(meta["lgbm_tuned"]["params"]), Xg_tr, Xg_te),
    "linear_enet": (enet_fp, Xl_tr, Xl_te),
}

# ---------------- (A) reproduction on confirmation seeds
print("=== (A) Reproduce saved arrays on seeds 100..104 ===", flush=True)
for name, (fp, Xtr, Xte) in fps.items():
    t = time.perf_counter()
    o, te = run_cv_repeats(fp, Xtr, y, Xte, folds, omask, seeds=CONFIRM_SEEDS)
    sv = load_preds(name)
    print(f"  {name:12s} max|oof-saved|={np.abs(o - sv['oof_repeats']).max():.2e} max|test-saved|={np.abs(te - sv['test_repeats']).max():.2e} "
          f"cv_clean={cvc(o).mean():.6f} (saved {cvc(sv['oof_repeats']).mean():.6f}) [{time.perf_counter()-t:.0f}s]", flush=True)

# ---------------- (B) fresh seeds 200..204 for the final pipeline
print("\n=== (B) Final models on FRESH seeds 200..204 (never used for any decision) ===", flush=True)
fresh_o, fresh_t = {}, {}
for name, (fp, Xtr, Xte) in fps.items():
    t = time.perf_counter()
    fresh_o[name], fresh_t[name] = run_cv_repeats(fp, Xtr, y, Xte, fresh, omask, seeds=FRESH)
    conf = cvc(load_preds(name)["oof_repeats"])
    fr = cvc(fresh_o[name])
    print(f"  {name:12s} fresh cv_clean={fr.mean():.5f} +/- {fr.std():.5f} | confirm={conf.mean():.5f} +/- {conf.std():.5f} | "
          f"fresh-confirm={1e4*(fr.mean()-conf.mean()):+.1f}e-4 [{time.perf_counter()-t:.0f}s]", flush=True)
bl_fresh = (fresh_o["linear_enet"] + fresh_o["svr_rbf"] + fresh_o["xgb_tuned"]) / 3
bl_conf = load_preds("final_blend_drop2")["oof_repeats"]
print(f"  BLEND enet+svr+xgb fresh cv_clean={cvc(bl_fresh).mean():.5f} +/- {cvc(bl_fresh).std():.5f} per-seed {np.round(cvc(bl_fresh),5)} | "
      f"confirm={cvc(bl_conf).mean():.5f} | fresh-confirm={1e4*(cvc(bl_fresh).mean()-cvc(bl_conf).mean()):+.1f}e-4")
bl4 = (fresh_o["linear_enet"] + fresh_o["svr_rbf"] + fresh_o["xgb_tuned"] + fresh_o["lgbm_tuned"]) / 4
d = cvc(bl4) - cvc(bl_fresh)
print(f"  +lgbm (equal 4-way) on fresh seeds: delta={1e4*d.mean():+.2f}e-4 wins={int((d<0).sum())}/5")
for w in (0.1, 0.15, 0.2):
    blw = (fresh_o["linear_enet"] + fresh_o["svr_rbf"]) / 3 + (1/3 - w) * fresh_o["xgb_tuned"] + w * fresh_o["lgbm_tuned"]
    d = cvc(blw) - cvc(bl_fresh)
    print(f"  xgb slot split (xgb {1/3-w:.3f}, lgbm {w:.2f}) fresh: delta={1e4*d.mean():+.2f}e-4 wins={int((d<0).sum())}/5")
# test-prediction stability: fresh-seed bag vs confirm-seed bag
te_conf = load_preds("final_blend_drop2")["test_mean"]
te_fresh = ((fresh_t["linear_enet"] + fresh_t["svr_rbf"] + fresh_t["xgb_tuned"]) / 3).mean(0)
dd = te_fresh - te_conf
print(f"  test blend: fresh-bag vs confirm-bag log diff: rms={np.sqrt((dd**2).mean()):.5f}, max|.|={np.abs(dd).max():.4f}")

# ---------------- (B2) Phase-2 tree decision replication on fresh seeds (base XGB params, as in Phase 2)
print("\n=== (B2) Phase-2 tree core_mode / LotFrontage decisions on fresh seeds (Phase-2 base XGB params) ===", flush=True)
xgb_base = dict(n_estimators=500, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0)
res = {}
for tag, cfg in [("none_lfglobal", FeatureConfig("none", "global")), ("totals_lfglobal", FeatureConfig("totals_only", "global")),
                 ("full_lfglobal", FeatureConfig("full", "global")), ("totals_lfdrop", FeatureConfig("totals_only", "drop")),
                 ("full_lfdrop", FeatureConfig("full", "drop"))]:
    Xa, Xb, _ = build_tree_frames(train_raw, test_raw, cfg)
    o, _ = run_cv_repeats(_make_xgb_fp(xgb_base), Xa, y, Xb, fresh, omask, seeds=FRESH)
    res[tag] = cvc(o)
    print(f"  XGB(base) {tag:16s} fresh cv_clean={res[tag].mean():.5f}", flush=True)
for a, b in [("totals_lfglobal", "none_lfglobal"), ("full_lfglobal", "none_lfglobal"), ("totals_lfglobal", "full_lfglobal"),
             ("totals_lfdrop", "totals_lfglobal"), ("full_lfdrop", "totals_lfdrop")]:
    d = res[a] - res[b]
    print(f"  {a} - {b}: {1e4*d.mean():+.2f}e-4, wins {int((d<0).sum())}/5")
# tuned XGB with full core (does totals_only still win once tuned?)
Xa, Xb, _ = build_tree_frames(train_raw, test_raw, FeatureConfig("full", "drop"))
o, _ = run_cv_repeats(_make_xgb_fp(meta["xgb_tuned"]["params"]), Xa, y, Xb, fresh, omask, seeds=FRESH)
d = cvc(o) - cvc(fresh_o["xgb_tuned"])
print(f"  tuned XGB full_lfdrop - tuned XGB totals_lfdrop (fresh): {1e4*d.mean():+.2f}e-4 wins {int((d<0).sum())}/5")
# Lasso LF toggle on fresh seeds (fixed alpha 5e-4, as in Phase 2)
r = {}
for tag, cfg in [("lf_global", FeatureConfig("full", "global")), ("lf_drop", FeatureConfig("full", "drop"))]:
    Xa, Xb, sp = build_linear_frames(train_raw, test_raw, cfg)
    o, _ = run_cv_repeats(_make_lasso_fp(sp), Xa, y, Xb, fresh, omask, seeds=FRESH)
    r[tag] = cvc(o)
d = r["lf_drop"] - r["lf_global"]
print(f"  Lasso(full) LF drop - global (fresh): {1e4*d.mean():+.2f}e-4 wins {int((d<0).sum())}/5")

np.savez_compressed(OUT / "a3_fresh_seed_preds.npz", **{f"oof_{k}": v for k, v in fresh_o.items()},
                    **{f"test_{k}": v for k, v in fresh_t.items()}, seeds=np.array(FRESH))
print("\nsaved", OUT / "a3_fresh_seed_preds.npz")
