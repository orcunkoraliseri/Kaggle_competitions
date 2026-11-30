"""Pre-submission audit A5: residual correlations, pruning, NNLS, and low-variance blend alternatives (check 5).

Uses only saved arrays in reports/preds (paired on confirmation seeds 100..104) plus, if present, the fresh-seed arrays
from a3 (reports/pre_submission_audit/a3_fresh_seed_preds.npz) as an out-of-selection replication.
Run: .venv/Scripts/python.exe scripts/audit/pre_submission/a5_ensemble_checks.py
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from house_prices.cv import CONFIRM_SEEDS, build_or_load_folds, iter_folds
from house_prices.io import load_preds, load_raw_data

ROOT = Path(__file__).resolve().parents[3]
train, test, _ = load_raw_data()
y = np.log1p(train.SalePrice.to_numpy(float))
ids = train.Id.to_numpy()
clean = ~np.isin(ids, [1299, 524])
folds = build_or_load_folds(train)
N = ["linear_lasso", "linear_enet", "svr_rbf", "xgb_tuned", "lgbm_tuned"]
P = {n: load_preds(n) for n in N}
O = {n: P[n]["oof_repeats"] for n in N}
T = {n: P[n]["test_repeats"] for n in N}


def cvc(o: np.ndarray) -> np.ndarray:
    return np.sqrt(((o - y)[:, clean] ** 2).mean(1))


def paired(base: np.ndarray, cand: np.ndarray) -> str:
    d = cvc(cand) - cvc(base)
    ok = d.mean() <= -1e-4 and (d < 0).sum() >= 4
    return f"cv_clean={cvc(cand).mean():.5f} delta={1e4*d.mean():+.2f}e-4 (sd {1e4*d.std():.2f}) wins={int((d<0).sum())}/5 {'PASS' if ok else 'fail'}"


# ---------------------------------------------------------------- 1. residual correlation
print("=== 1. OOF residual correlation (1,458 clean rows) ===")
R = np.array([P[n]["oof_mean"][clean] - y[clean] for n in N])
print("  on oof_mean (as build_ensemble.py):")
print(pd.DataFrame(np.corrcoef(R), index=N, columns=N).round(4).to_string())
Rr = np.mean([np.corrcoef(np.array([O[n][r][clean] - y[clean] for n in N])) for r in range(5)], axis=0)
print("  mean of per-repeat correlations (single-model OOF, the quantity that matters for a blend of fold models):")
print(pd.DataFrame(Rr, index=N, columns=N).round(4).to_string())

# ---------------------------------------------------------------- 2. pruning / composition alternatives
base = (O["linear_enet"] + O["svr_rbf"] + O["xgb_tuned"]) / 3
print(f"\n=== 2. Paired alternatives vs FINAL equal blend enet+svr+xgb (cv_clean {cvc(base).mean():.5f}) on seeds 100..104 ===")
alts = {
    "lasso instead of enet": (O["linear_lasso"] + O["svr_rbf"] + O["xgb_tuned"]) / 3,
    "+lgbm equal 4-way": (O["linear_enet"] + O["svr_rbf"] + O["xgb_tuned"] + O["lgbm_tuned"]) / 4,
    "+lasso equal 4-way": (O["linear_enet"] + O["linear_lasso"] + O["svr_rbf"] + O["xgb_tuned"]) / 4,
    "lgbm instead of xgb": (O["linear_enet"] + O["svr_rbf"] + O["lgbm_tuned"]) / 3,
    "drop svr (enet+xgb)": (O["linear_enet"] + O["xgb_tuned"]) / 2,
    "drop xgb (enet+svr)": (O["linear_enet"] + O["svr_rbf"]) / 2,
    "drop enet (svr+xgb)": (O["svr_rbf"] + O["xgb_tuned"]) / 2,
    "median of 3 (log)": np.median(np.stack([O["linear_enet"], O["svr_rbf"], O["xgb_tuned"]]), 0),
    "price-space arithmetic mean": np.log1p((np.expm1(O["linear_enet"]) + np.expm1(O["svr_rbf"]) + np.expm1(O["xgb_tuned"])) / 3),
}
for w in (0.05, 0.10, 0.15, 0.20):
    alts[f"GBDT slot split xgb {1/3-w:.3f} / lgbm {w:.2f}"] = (O["linear_enet"] + O["svr_rbf"]) / 3 + (1 / 3 - w) * O["xgb_tuned"] + w * O["lgbm_tuned"]
for w in (0.10, 0.20):
    alts[f"lgbm 4th at {w:.2f} (others scaled)"] = (1 - w) * base + w * O["lgbm_tuned"]
for k, v in alts.items():
    print(f"  {k:40s} {paired(base, v)}")

# ---------------------------------------------------------------- 3. weight surface (in-sample, optimistic by construction)
print("\n=== 3. Simplex weight surface for (enet, svr, xgb) on confirmation seeds (in-sample => optimistic) ===")
grid = []
for we in np.arange(0, 1.0001, 0.05):
    for ws in np.arange(0, 1.0001 - we, 0.05):
        wx = 1 - we - ws
        grid.append((we, ws, wx, cvc(we * O["linear_enet"] + ws * O["svr_rbf"] + wx * O["xgb_tuned"]).mean()))
g = pd.DataFrame(grid, columns=["enet", "svr", "xgb", "cv"]).sort_values("cv")
print(g.head(8).round(4).to_string(index=False))
print(f"  equal weights: {cvc(base).mean():.5f}; best grid point is {1e4*(cvc(base).mean()-g.cv.iloc[0]):.2f}e-4 better IN-SAMPLE; "
      f"grid points within 1e-4 of best: {int((g.cv <= g.cv.iloc[0] + 1e-4).sum())}")
g4 = []
for we, ws, wx, wl in itertools.product(*[np.arange(0, 0.61, 0.05)] * 4):
    if abs(we + ws + wx + wl - 1) < 1e-9:
        g4.append((we, ws, wx, wl, cvc(we * O["linear_enet"] + ws * O["svr_rbf"] + wx * O["xgb_tuned"] + wl * O["lgbm_tuned"]).mean()))
g4 = pd.DataFrame(g4, columns=["enet", "svr", "xgb", "lgbm", "cv"]).sort_values("cv")
print("  4-model in-sample best:", g4.head(3).round(4).to_dict("records"))


# ---------------------------------------------------------------- 4. nested NNLS recomputation
def nested_nnls(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((5, len(y)))
    W = []
    for r, s in enumerate(CONFIRM_SEEDS):
        Pm = np.column_stack([O[n][r] for n in names])
        for tr, va in iter_folds(folds, s):
            tr = tr[clean[tr]]
            w, _ = nnls(Pm[tr], y[tr])
            w = w / w.sum()
            W.append(w)
            out[r, va] = Pm[va] @ w
    return out, np.mean(W, 0)


print("\n=== 4. Nested NNLS (recomputed) ===")
for names in (["linear_enet", "svr_rbf", "xgb_tuned"], ["linear_enet", "svr_rbf", "xgb_tuned", "lgbm_tuned"]):
    o, w = nested_nnls(names)
    print(f"  {'+'.join(names):45s} weights={np.round(w,3)} {paired(base, o)}")
Pm = np.column_stack([P[n]["oof_mean"] for n in ["linear_enet", "svr_rbf", "xgb_tuned"]])
w_in, _ = nnls(Pm[clean], y[clean])
print(f"  in-sample NNLS weights on oof_mean (enet, svr, xgb): {np.round(w_in / w_in.sum(), 3)} (sum before norm {w_in.sum():.4f})")

# ---------------------------------------------------------------- 5. bagging: what the test predictor actually is
print("\n=== 5. Bagging / seed-averaging: per-repeat vs 5-repeat-averaged OOF (valid OOF of a 5-model bag) ===")
for n in N + ["final_blend"]:
    o = base if n == "final_blend" else O[n]
    single = cvc(o).mean()
    bag = np.sqrt(np.mean((o.mean(0) - y)[clean] ** 2))
    print(f"  {n:14s} per-repeat mean={single:.5f}  5-bag OOF={bag:.5f}  bagging gain={1e4*(single-bag):+.1f}e-4")
for n in ("linear_enet", "svr_rbf", "xgb_tuned"):
    sd = T[n].std(0)
    print(f"  {n:12s} test: across-repeat sd of 10-fold-bag preds: median {np.median(sd):.4f}, max {sd.max():.4f} "
          f"-> s.e. of 5-repeat mean ~{np.median(sd)/np.sqrt(5):.4f}")
print("  => the submitted test predictions are already 50-model bags (5 seeds x 10 folds, distinct random_state per fit);"
      " extra XGB seed-averaging can only move test preds by ~the s.e. above.")

# ---------------------------------------------------------------- 6. fresh-seed replication (if a3 finished)
fp = ROOT / "reports" / "pre_submission_audit" / "a3_fresh_seed_preds.npz"
if fp.exists():
    F = np.load(fp)
    fo = {k[4:]: F[k] for k in F.files if k.startswith("oof_")}
    fb = (fo["linear_enet"] + fo["svr_rbf"] + fo["xgb_tuned"]) / 3
    print(f"\n=== 6. Same alternatives on FRESH seeds 200..204 (base {cvc(fb).mean():.5f}) ===")
    fal = {
        "+lgbm equal 4-way": (fo["linear_enet"] + fo["svr_rbf"] + fo["xgb_tuned"] + fo["lgbm_tuned"]) / 4,
        "lgbm instead of xgb": (fo["linear_enet"] + fo["svr_rbf"] + fo["lgbm_tuned"]) / 3,
        "GBDT slot split xgb 0.183 / lgbm 0.15": (fo["linear_enet"] + fo["svr_rbf"]) / 3 + (1 / 3 - 0.15) * fo["xgb_tuned"] + 0.15 * fo["lgbm_tuned"],
        "price-space arithmetic mean": np.log1p((np.expm1(fo["linear_enet"]) + np.expm1(fo["svr_rbf"]) + np.expm1(fo["xgb_tuned"])) / 3),
    }
    for k, v in fal.items():
        print(f"  {k:40s} {paired(fb, v)}")
    best_w = g.iloc[0][["enet", "svr", "xgb"]].to_numpy(float)
    fw = best_w[0] * fo["linear_enet"] + best_w[1] * fo["svr_rbf"] + best_w[2] * fo["xgb_tuned"]
    print(f"  in-sample-best weights {np.round(best_w,2)} transferred to fresh seeds: {paired(fb, fw)}")
else:
    print("\n(fresh-seed arrays not found; run a3 first for section 6)")
