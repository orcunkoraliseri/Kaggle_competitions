"""Pre-submission audit A3c: fully NESTED re-tuning on outer seed 100 to measure hyperparameter-selection optimism.

For each of the 10 outer folds of confirmation seed 100 (drop2 on outer-train), re-run the exact Phase-3 tuning
procedure using ONLY outer-train rows:
  * SVR 3x3x2 grid scored on an inner 10-fold stratified split (seed 42) of outer-train
  * XGB 25-trial TPE Optuna (seed 42, same enqueued trial and search space) on an inner 5-fold split
then refit on outer-train and predict the outer-val fold. ElasticNetCV is already nested (inner CV inside each fold),
so its saved seed-100 OOF is reused. Compares nested vs. saved (tuned-on-all-rows) cv_clean on the identical outer split.

Writes only reports/pre_submission_audit/a3c_nested_seed100.npz.
Run: .venv/Scripts/python.exe scripts/audit/pre_submission/a3c_nested_tuning.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVR

from house_prices.cv import get_outlier_mask, iter_folds, build_or_load_folds
from house_prices.features import FeatureConfig, build_linear_frames, build_tree_frames, make_linear_preprocessor
from house_prices.io import load_preds, load_raw_data

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
ROOT = Path(__file__).resolve().parents[3]
OUTER_SEED = 100

train_raw, test_raw, _ = load_raw_data()
y = np.log1p(train_raw.SalePrice.to_numpy(float))
ids = train_raw.Id.to_numpy(int)
clean = ~np.isin(ids, [1299, 524])
omask = get_outlier_mask(train_raw)
folds = build_or_load_folds(train_raw)
ybin = folds.y_bin.to_numpy()
sel = json.loads((ROOT / "reports" / "selected_features.json").read_text())
Xl, Xl_te, spec = build_linear_frames(train_raw, test_raw, FeatureConfig(**sel["linear_cfg"]))
Xt, Xt_te, _ = build_tree_frames(train_raw, test_raw, FeatureConfig(**sel["xgb_cfg"]))
XGB_FIXED = {"subsample": 0.75, "min_child_weight": 2, "reg_alpha": 0.05}


def rmse_clean(pred: np.ndarray, idx: np.ndarray) -> float:
    m = clean[idx]
    return float(np.sqrt(np.mean((pred[m] - y[idx][m]) ** 2)))


oof_svr = np.zeros(len(y))
oof_xgb = np.zeros(len(y))
chosen = []
t0 = time.perf_counter()
for k, (tr_idx, va_idx) in enumerate(iter_folds(folds, OUTER_SEED)):
    tr = tr_idx[~omask[tr_idx]]  # drop2 on outer-train
    # inner splits built only from outer-train rows (stratified on the same price bins)
    inner10 = list(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(len(tr)), ybin[tr]))
    inner5 = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(tr)), ybin[tr]))

    # ---- SVR grid (inner 10-fold)
    mats = []
    for a, b in inner10:
        p = make_linear_preprocessor(spec)
        mats.append((p.fit_transform(Xl.iloc[tr[a]]), y[tr[a]], p.transform(Xl.iloc[tr[b]]), b))
    best, best_p = np.inf, None
    for C in (3.0, 10.0, 30.0):
        for g in (1e-4, 3e-4, 1e-3):
            for e in (0.005, 0.015):
                o = np.zeros(len(tr))
                for A, ya, B, b in mats:
                    o[b] = SVR(kernel="rbf", C=C, gamma=g, epsilon=e).fit(A, ya).predict(B)
                s = rmse_clean(o, tr)
                if s < best:
                    best, best_p = s, {"C": C, "gamma": g, "epsilon": e}
    p = make_linear_preprocessor(spec)
    A = p.fit_transform(Xl.iloc[tr])
    oof_svr[va_idx] = SVR(kernel="rbf", **best_p).fit(A, y[tr]).predict(p.transform(Xl.iloc[va_idx]))

    # ---- XGB Optuna (inner 5-fold), same space / sampler / enqueued point as run_experiments.py
    def obj(trial: optuna.Trial) -> float:
        prm = {
            "max_depth": trial.suggest_int("max_depth", 3, 4),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.04, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 800, 3200, step=200),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.25, 0.75),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            **XGB_FIXED,
        }
        o = np.zeros(len(tr))
        for j, (a, b) in enumerate(inner5):
            m = xgb.XGBRegressor(enable_categorical=True, tree_method="hist", random_state=4200 + j, n_jobs=-1, **prm)
            m.fit(Xt.iloc[tr[a]], y[tr[a]])
            o[b] = m.predict(Xt.iloc[tr[b]])
        return rmse_clean(o, tr)

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st.enqueue_trial({"max_depth": 3, "learning_rate": 0.015, "n_estimators": 2400, "colsample_bytree": 0.40, "reg_lambda": 1.5})
    st.optimize(obj, n_trials=25)
    bp = {**st.best_params, **XGB_FIXED}
    m = xgb.XGBRegressor(enable_categorical=True, tree_method="hist", random_state=OUTER_SEED * 100 + k, n_jobs=-1, **bp)
    m.fit(Xt.iloc[tr], y[tr])
    oof_xgb[va_idx] = m.predict(Xt.iloc[va_idx])
    chosen.append({"fold": k, "svr": best_p, "xgb": st.best_params})
    print(f"outer fold {k}: SVR {best_p} | XGB {json.dumps({kk: round(v, 4) if isinstance(v, float) else v for kk, v in st.best_params.items()})} "
          f"[{time.perf_counter()-t0:.0f}s]", flush=True)

# ---- compare with saved (non-nested) predictions on identical outer folds (repeat index 0 == seed 100)
r = 0
sv = {n: load_preds(n)["oof_repeats"][r] for n in ("linear_enet", "svr_rbf", "xgb_tuned", "final_blend_drop2")}
f = lambda o: float(np.sqrt(np.mean((o - y)[clean] ** 2)))
nested_blend = (sv["linear_enet"] + oof_svr + oof_xgb) / 3
print("\n=== seed-100 cv_clean: nested re-tuning vs saved (tuned on all 1,460 rows) ===")
for name, a, b in [("svr_rbf", oof_svr, sv["svr_rbf"]), ("xgb_tuned", oof_xgb, sv["xgb_tuned"]), ("BLEND", nested_blend, sv["final_blend_drop2"])]:
    print(f"  {name:10s} nested={f(a):.5f} saved={f(b):.5f} optimism(saved-nested)={1e4*(f(b)-f(a)):+.2f}e-4")
print("  enet (already nested via ElasticNetCV):", f"{f(sv['linear_enet']):.5f}")
np.savez_compressed(ROOT / "reports" / "pre_submission_audit" / "a3c_nested_seed100.npz", oof_svr=oof_svr, oof_xgb=oof_xgb,
                    chosen=np.asarray(json.dumps(chosen)))
print(f"done in {time.perf_counter()-t0:.0f}s")
