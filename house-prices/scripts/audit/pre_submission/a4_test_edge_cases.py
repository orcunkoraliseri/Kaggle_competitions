"""Pre-submission audit A4: test-set distribution, extremes, model disagreement, known traps, extrapolation (check 4).

Read-only. Run: .venv/Scripts/python.exe scripts/audit/pre_submission/a4_test_edge_cases.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from house_prices.cv import get_outlier_mask
from house_prices.features import FeatureConfig, build_linear_frames, make_linear_preprocessor
from house_prices.io import load_preds, load_raw_data

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
ROOT = Path(__file__).resolve().parents[3]
train, test, _ = load_raw_data()
y = np.log1p(train.SalePrice.to_numpy(float))
ids = train.Id.to_numpy()
tids = test.Id.to_numpy()
clean = ~np.isin(ids, [1299, 524])
M = ("linear_enet", "svr_rbf", "xgb_tuned", "lgbm_tuned", "final_blend_drop2")
P = {m: load_preds(m) for m in M}
T = {m: P[m]["test_mean"] for m in M}
O = {m: P[m]["oof_mean"] for m in M}
usd = lambda z: np.expm1(z)

# ---------------------------------------------------------------- 1. distributions
print("=== 1. Distribution: train SalePrice vs test predictions ===")
q = [0, 1, 5, 25, 50, 75, 95, 99, 100]
rows = {"train SalePrice (all)": y, "train SalePrice (drop2)": y[clean], "train blend OOF (clean)": O["final_blend_drop2"][clean]}
rows.update({f"test {m}": T[m] for m in M})
tbl = pd.DataFrame({k: [v.mean(), v.std()] + list(np.percentile(v, q)) for k, v in rows.items()},
                   index=["log_mean", "log_std"] + [f"p{x}" for x in q]).T
print(tbl.round(4).to_string())
print("\n  same in $ (expm1 of percentiles):")
print(tbl[[f"p{x}" for x in q]].apply(np.expm1).round(-2).astype(int).to_string())
# OOF shrinkage reference: std of OOF blend vs std of y on clean rows
print(f"  shrinkage ref: std(OOF blend clean)={O['final_blend_drop2'][clean].std():.4f} vs std(y clean)={y[clean].std():.4f}; "
      f"test blend std={T['final_blend_drop2'].std():.4f}")

# ---------------------------------------------------------------- helper frame
show_cols = ["Neighborhood", "MSZoning", "BldgType", "MSSubClass", "OverallQual", "OverallCond", "GrLivArea", "TotalBsmtSF",
             "LotArea", "YearBuilt", "SaleType", "SaleCondition", "GarageCars"]
df = test[["Id"] + show_cols].copy()
for m in ("linear_enet", "svr_rbf", "xgb_tuned", "lgbm_tuned", "final_blend_drop2"):
    df[m.split("_")[0] + "$"] = usd(T[m]).round(-2).astype(int)
Z3 = np.vstack([T["linear_enet"], T["svr_rbf"], T["xgb_tuned"]])
df["range3"] = (Z3.max(0) - Z3.min(0)).round(3)
df["enet-xgb"] = (T["linear_enet"] - T["xgb_tuned"]).round(3)
df["svr-xgb"] = (T["svr_rbf"] - T["xgb_tuned"]).round(3)
df = df.rename(columns={"final$": "blend$", "linear$": "enet$"})

print("\n=== 2a. Top 15 predicted test rows (blend) ===")
print(df.sort_values("blend$", ascending=False).head(15).to_string(index=False))
print("\n=== 2b. Bottom 15 predicted test rows (blend) ===")
print(df.sort_values("blend$").head(15).to_string(index=False))
print("\n=== 2c. Top 15 disagreement rows (max-min of enet/svr/xgb log preds) ===")
print(df.sort_values("range3", ascending=False).head(15).to_string(index=False))

# ---------------------------------------------------------------- 3. calibrate disagreement on train OOF
print("\n=== 3. Is disagreement dangerous? Train-OOF calibration (clean rows, oof_mean) ===")
Zo = np.vstack([O["linear_enet"], O["svr_rbf"], O["xgb_tuned"]])[:, clean]
rng_o = Zo.max(0) - Zo.min(0)
yc = y[clean]
print(f"  train OOF range3 percentiles p50/p90/p99/max: {np.percentile(rng_o,[50,90,99,100]).round(3)}")
print(f"  test range3 percentiles     p50/p90/p99/max: {np.percentile(df.range3,[50,90,99,100]).round(3)}")
bins = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 10]
cut = pd.cut(rng_o, bins)
res = pd.DataFrame({"bin": cut, "enet": (Zo[0] - yc) ** 2, "svr": (Zo[1] - yc) ** 2, "xgb": (Zo[2] - yc) ** 2,
                    "blend": (Zo.mean(0) - yc) ** 2}).groupby("bin", observed=True).agg(["mean", "size"])
out = pd.DataFrame({c: np.sqrt(res[(c, "mean")]) for c in ("enet", "svr", "xgb", "blend")})
out["n_train"] = res[("enet", "size")]
out["n_test"] = pd.cut(df.range3, bins).value_counts().reindex(out.index).values
print("  RMSE by disagreement bin:")
print(out.round(4).to_string())
# Direction: when linear/svr predict much higher than xgb on train, who is right?
for nm, g in [("enet-xgb", Zo[0] - Zo[2]), ("svr-xgb", Zo[1] - Zo[2])]:
    for thr in (0.15, 0.25):
        sel = g > thr
        if sel.sum():
            print(f"  train rows with {nm} > {thr}: n={int(sel.sum())}; mean signed err enet={np.mean(Zo[0][sel]-yc[sel]):+.3f} "
                  f"svr={np.mean(Zo[1][sel]-yc[sel]):+.3f} xgb={np.mean(Zo[2][sel]-yc[sel]):+.3f} blend={np.mean(Zo.mean(0)[sel]-yc[sel]):+.3f}; "
                  f"RMSE blend={np.sqrt(np.mean((Zo.mean(0)[sel]-yc[sel])**2)):.3f} xgb={np.sqrt(np.mean((Zo[2][sel]-yc[sel])**2)):.3f}")
    print(f"  test rows with {nm} > 0.15: {int((df[nm] > 0.15).sum())}, > 0.25: {int((df[nm] > 0.25).sum())}")
# High end train: OOF errors for the most expensive clean rows
hi = clean & (y > np.log1p(400000))
print(f"  train clean rows > $400k: n={int(hi.sum())}, mean signed OOF err enet={np.mean(O['linear_enet'][hi]-y[hi]):+.3f} "
      f"svr={np.mean(O['svr_rbf'][hi]-y[hi]):+.3f} xgb={np.mean(O['xgb_tuned'][hi]-y[hi]):+.3f} blend={np.mean(O['final_blend_drop2'][hi]-y[hi]):+.3f}; "
      f"RMSE enet={np.sqrt(np.mean((O['linear_enet'][hi]-y[hi])**2)):.3f} svr={np.sqrt(np.mean((O['svr_rbf'][hi]-y[hi])**2)):.3f} "
      f"xgb={np.sqrt(np.mean((O['xgb_tuned'][hi]-y[hi])**2)):.3f} blend={np.sqrt(np.mean((O['final_blend_drop2'][hi]-y[hi])**2)):.3f}")
big = clean & (train.GrLivArea.to_numpy() > 3000)
print(f"  train clean rows GrLivArea>3000: n={int(big.sum())}, ids={ids[big].tolist()}, signed OOF err blend="
      f"{np.round(O['final_blend_drop2'][big]-y[big],3).tolist()}")

# ---------------------------------------------------------------- 4. extrapolation in the linear/SVR design space
print("\n=== 4. Extrapolation in standardized linear/SVR feature space (preprocessor fit on 1,458 drop2 rows) ===")
sel = json.loads((ROOT / "reports" / "selected_features.json").read_text())
Xl, Xl_te, spec = build_linear_frames(train, test, FeatureConfig(**sel["linear_cfg"]))
om = get_outlier_mask(train)
pre = make_linear_preprocessor(spec).fit(Xl[~om])
nc = len(spec["cont_cols"])
A_tr = pre.transform(Xl[~om])[:, :nc]
A_te = pre.transform(Xl_te)[:, :nc]
lo, hi_ = A_tr.min(0), A_tr.max(0)
over = np.maximum(A_te - hi_, 0) + np.maximum(lo - A_te, 0)  # distance beyond train range in SD units
n_out = (over > 1e-9).sum(1)
maxz = np.abs(A_te).max(1)
df["n_cont_out_of_range"] = n_out
df["max_excess_sd"] = over.max(1).round(2)
df["max_|z|"] = maxz.round(1)
# RBF kernel distance to nearest training row (SVR's notion of novelty), gamma from saved params
gamma = json.loads(str(np.load(ROOT / "reports" / "preds" / "svr_rbf.npz")["metadata"].item()))["params"]["gamma"]
F_tr = pre.transform(Xl[~om])
F_te = pre.transform(Xl_te)
from sklearn.metrics.pairwise import euclidean_distances

d2 = euclidean_distances(F_te, F_tr, squared=True)
nn_d2 = d2.min(1)
df["svr_maxK"] = np.exp(-gamma * nn_d2).round(3)
d2_tr = euclidean_distances(F_tr, F_tr, squared=True)
np.fill_diagonal(d2_tr, np.inf)
kref = np.exp(-gamma * d2_tr.min(1))
print(f"  train leave-self-out nearest-neighbour kernel value p1/p5/p50: {np.percentile(kref,[1,5,50]).round(3)}; "
      f"test p1/p5/p50: {np.percentile(df.svr_maxK,[1,5,50]).round(3)}")
print(f"  test rows with >=1 continuous feature beyond drop2-train range: {int((n_out>0).sum())}")
cols = ["Id", "Neighborhood", "OverallQual", "GrLivArea", "TotalBsmtSF", "SaleCondition", "enet$", "svr$", "xgb$", "blend$",
        "enet-xgb", "svr-xgb", "n_cont_out_of_range", "max_excess_sd", "svr_maxK"]
print(df.sort_values("max_excess_sd", ascending=False)[cols].head(20).to_string(index=False))
names = np.array(spec["cont_cols"])
for i in df.sort_values("max_excess_sd", ascending=False).index[:12]:
    j = np.where(over[i] > 1e-9)[0]
    print(f"   Id {tids[i]}: " + ", ".join(f"{names[k]}(+{over[i,k]:.2f}sd)" for k in j[np.argsort(-over[i, j])][:6]))
print("\n  Lowest SVR nearest-neighbour kernel (most novel to SVR):")
print(df.sort_values("svr_maxK")[cols].head(10).to_string(index=False))

# ---------------------------------------------------------------- 5. high-end / large houses
print("\n=== 5. High-end or very large test houses (blend > $400k or GrLivArea > 3000 or TotalBsmtSF > 2500) ===")
hm = (df["blend$"] > 400000) | (df.GrLivArea > 3000) | (df.TotalBsmtSF > 2500)
print(df[hm].sort_values("blend$", ascending=False)[cols].to_string(index=False))
print("\n  GrLivArea extremes (5 smallest / 5 largest):")
print(pd.concat([df.nsmallest(5, "GrLivArea"), df.nlargest(5, "GrLivArea")])[cols].to_string(index=False))

# ---------------------------------------------------------------- 6. known traps
print("\n=== 6. Known test traps: predictions per model ===")
traps = {2550: "Edwards giant partial twin", 2593: "GarageYrBlt 2207", 1916: "MSZoning NA", 2217: "MSZoning+Functional NA",
         2251: "MSZoning NA", 2905: "MSZoning NA", 2121: "TotalBsmtSF/BsmtFullBath NA", 2189: "BsmtFullBath NA, 3820SF Edwards",
         2577: "GarageCars/Area NA", 2127: "Garage attrs NA", 1556: "KitchenQual NA", 2490: "SaleType NA", 2474: "Functional NA",
         2152: "Exterior1st/2nd NA", 2611: "MasVnrType NA w/ area", 2819: "MSSubClass 150", 2600: "2Types garage 4 cars, PoolQC NA",
         2504: "EnclosedPorch 1012 + pool", 2421: "pool, PoolQC NA", 1829: "GarageCars 5", 2072: "GarageArea 1488",
         2607: "WoodDeckSF 1424", 1786: "LowQualFinSF 1064", 2711: "PoolArea 800, Fireplaces 4"}
tt = df.set_index("Id").loc[list(traps), ["Neighborhood", "OverallQual", "GrLivArea", "SaleCondition", "enet$", "svr$", "xgb$", "lgbm$",
                                         "blend$", "range3", "n_cont_out_of_range", "svr_maxK"]]
tt.insert(0, "trap", [traps[i] for i in tt.index])
print(tt.to_string())
# context for the most unusual trap rows: comparable train houses
print("\n  Context: train Edwards sales with GrLivArea > 2500 (excluding twins):")
ed = train[(train.Neighborhood == "Edwards") & (train.GrLivArea > 2500) & ~np.isin(train.Id, [1299, 524])]
print(ed[["Id", "GrLivArea", "TotalBsmtSF", "OverallQual", "BldgType", "MSSubClass", "YearBuilt", "SaleCondition", "SalePrice"]].to_string(index=False))
print("  test 2189 raw:", test.loc[test.Id == 2189, ["BldgType", "MSSubClass", "HouseStyle", "GrLivArea", "1stFlrSF", "2ndFlrSF", "TotRmsAbvGrd",
                                                    "BedroomAbvGr", "KitchenAbvGr", "FullBath", "YearBuilt", "LotArea", "SaleType"]].to_dict("records"))
dup = train[(train.BldgType == "Duplex")]
print(f"  train Duplex: n={len(dup)}, GrLivArea max={dup.GrLivArea.max()}, price p50=${dup.SalePrice.median():,.0f}, max=${dup.SalePrice.max():,.0f}")
big2 = train[(train.GrLivArea > 3000) & ~np.isin(train.Id, [1299, 524])]
print("  train houses GrLivArea>3000 (clean):")
print(big2[["Id", "Neighborhood", "BldgType", "GrLivArea", "OverallQual", "KitchenAbvGr", "SaleCondition", "SalePrice"]].to_string(index=False))
df.to_csv(ROOT / "reports" / "pre_submission_audit" / "a4_test_rows.csv", index=False)
print("\nsaved reports/pre_submission_audit/a4_test_rows.csv")
