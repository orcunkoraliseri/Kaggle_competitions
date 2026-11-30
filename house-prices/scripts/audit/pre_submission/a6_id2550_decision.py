"""Pre-submission audit A6: Id 2550 stress test (check 6).

Recomputes the twin rule and log-midpoint from raw train twins + saved blend, checks robustness of the twin estimate,
and evaluates candidate (slot A, slot B) pairs under two scoring semantics:
  S1 'best-of-two': final score = better of the two selected submissions (Kaggle's final-selection rule)
  S2 'single': each submission judged on its own (what the midpoint 'hedge' implicitly optimises)
No external labels are used. Read-only.
Run: .venv/Scripts/python.exe scripts/audit/pre_submission/a6_id2550_decision.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from house_prices.io import load_preds, load_raw_data

train, test, _ = load_raw_data()
y = np.log1p(train.SalePrice.to_numpy(float))
tids = test.Id.to_numpy()
i2550 = int(np.where(tids == 2550)[0][0])
cols = ["Id", "Neighborhood", "MSZoning", "SaleType", "SaleCondition", "YrSold", "MoSold", "YearBuilt", "OverallQual", "GrLivArea",
        "TotalBsmtSF", "BsmtFinSF1", "LotArea", "GarageCars", "MiscVal", "MiscFeature", "PoolArea", "Fireplaces", "TotRmsAbvGrd"]
tw = pd.concat([train[train.Id.isin([524, 1299])][cols + ["SalePrice"]], test[test.Id == 2550][cols]])
print("=== Twin profiles ===")
print(tw.to_string(index=False))

zt = y[train.Id.isin([524, 1299]).to_numpy()]
z_twin = zt.mean()
blend = load_preds("final_blend_drop2")["test_mean"]
z_b = float(blend[i2550])
z_mid = 0.5 * (z_b + z_twin)
print(f"\nz_twin = mean log1p(160000, 184750) = {z_twin:.6f} -> ${np.expm1(z_twin):,.0f}")
print(f"z_blend(2550) = {z_b:.6f} -> ${np.expm1(z_b):,.0f};  z_mid = {z_mid:.6f} -> ${np.expm1(z_mid):,.0f}")
for n in ("linear_enet", "svr_rbf", "xgb_tuned", "lgbm_tuned", "diag_xgb_keep_all", "diag_lgbm_keep_all"):
    print(f"  {n:20s} 2550 = ${np.expm1(load_preds(n)['test_mean'][i2550]):,.0f}")
z_b_no_svr = 0.5 * (load_preds("linear_enet")["test_mean"][i2550] + load_preds("xgb_tuned")["test_mean"][i2550])
print(f"  sensitivity: midpoint if SVR were excluded from the 2550 anchor = ${np.expm1(0.5*(z_b_no_svr+z_twin)):,.0f}; "
      f"if anchored on xgb drop2 = ${np.expm1(0.5*(load_preds('xgb_tuned')['test_mean'][i2550]+z_twin)):,.0f}")

# twin-estimate robustness
g = test.loc[test.Id == 2550, "GrLivArea"].item()
tsf = (test.loc[test.Id == 2550, ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]].sum(axis=1)).item()
t2 = train[train.Id.isin([524, 1299])]
ppsf = np.log(t2.SalePrice / t2.GrLivArea * g).mean()
pptsf = np.log(t2.SalePrice / (t2.TotalBsmtSF + t2["1stFlrSF"] + t2["2ndFlrSF"]) * tsf).mean()
print(f"\nTwin variants: $/GrLivArea-scaled ${np.exp(ppsf):,.0f}; $/TotalSF-scaled ${np.exp(pptsf):,.0f}; "
      f"min/max twin ${t2.SalePrice.min():,.0f}/${t2.SalePrice.max():,.0f}; leave-one-twin-out error +/-{abs(zt[0]-zt[1]):.3f}")

# ---------------------------------------------------------------- penalty model
m = 0.10501  # normal-row RMSLE proxy (cv_clean); penalty is insensitive to the exact value


def pen(e: np.ndarray, n: int = 1459) -> np.ndarray:
    return np.sqrt(((n - 1) * m * m + e * e) / n) - m


cands = {
    "twin $172k": z_twin,
    "keep_all GBDT ~$270k": float(np.mean([load_preds(n)["test_mean"][i2550] for n in ("diag_xgb_keep_all", "diag_lgbm_keep_all")])),
    "midpoint $370k (current B)": z_mid,
    "minimax-pair (twin+2*blend)/3": (z_twin + 2 * z_b) / 3,
    "xgb drop2 $550k": float(load_preds("xgb_tuned")["test_mean"][i2550]),
    "blend $797k": z_b,
}
print("\nCandidate slot values:", {k: f"${np.expm1(v):,.0f}" for k, v in cands.items()})
truths = [150e3, 172e3, 200e3, 250e3, 300e3, 370e3, 450e3, 550e3, 650e3, 800e3, 1.0e6]
zT = np.log1p(np.array(truths))

print("\n=== S1 best-of-two: full-test RMSLE penalty (x1e-4, n=1459) for pair (twin, B) vs true 2550 price ===")
rows = []
for k, zb in cands.items():
    if k.startswith("twin"):
        continue
    e = np.minimum(np.abs(zT - z_twin), np.abs(zT - zb))
    rows.append([k] + list(np.round(1e4 * pen(e), 1)))
print(pd.DataFrame(rows, columns=["slot B"] + [f"${t/1e3:.0f}k" for t in truths]).to_string(index=False))
print("  worst case over T in [twin, blend]: ", {k: f"{1e4*pen(max((v-z_twin)/2, z_b-v)):.1f}e-4" for k, v in cands.items() if not k.startswith('twin')})
z_svr = float(load_preds("svr_rbf")["test_mean"][i2550])
print("  worst case over T in [twin, SVR $1.06M]:", {k: f"{1e4*pen(max((v-z_twin)/2, z_svr-v)):.1f}e-4" for k, v in cands.items() if not k.startswith('twin')})

print("\n=== S2 single submission: penalty (x1e-4) of each value on its own ===")
rows = [[k] + list(np.round(1e4 * pen(np.abs(zT - v)), 1)) for k, v in cands.items()]
print(pd.DataFrame(rows, columns=["value"] + [f"${t/1e3:.0f}k" for t in truths]).to_string(index=False))

# ---------------------------------------------------------------- Bayesian mixture (Monte Carlo)
print("\n=== Expected penalty (x1e-4) under a two-regime prior, S1 best-of-two with slot A = twin ===")
print("    regime 'twin': log T ~ N(z_twin, 0.12); regime 'market': log T ~ U[ln 450k, ln 800k] + N(0, 0.15)")
rng = np.random.default_rng(0)
nmc = 400_000
for p in (0.5, 0.7, 0.85, 0.95):
    is_tw = rng.random(nmc) < p
    T = np.where(is_tw, rng.normal(z_twin, 0.12, nmc), rng.uniform(np.log(450e3), np.log(800e3), nmc) + rng.normal(0, 0.15, nmc))
    res = {}
    for k, zb in cands.items():
        if k.startswith("twin"):
            continue
        e = np.minimum(np.abs(T - z_twin), np.abs(T - zb))
        res[k] = round(1e4 * float(np.mean(pen(e))), 2)
    # optimal B by 1-D search
    grid = np.linspace(z_twin, 13.9, 300)
    eb = [np.mean(pen(np.minimum(np.abs(T - z_twin), np.abs(T - zb)))) for zb in grid]
    zopt = grid[int(np.argmin(eb))]
    print(f"  P(twin)={p:.2f}: {res} | optimal B ~ ${np.expm1(zopt):,.0f} ({1e4*min(eb):.2f}e-4)")
print("\n  For reference S2 (single submission) Bayes-optimal point under the same prior = mean of log T:")
for p in (0.5, 0.7, 0.85, 0.95):
    zbar = p * z_twin + (1 - p) * (0.5 * (np.log(450e3) + np.log(800e3)))
    print(f"   P(twin)={p:.2f}: ${np.expm1(zbar):,.0f}")
