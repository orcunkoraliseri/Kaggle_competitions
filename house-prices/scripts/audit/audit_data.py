# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=1.26", "pandas>=2.2", "scipy>=1.13", "scikit-learn>=1.5"]
# ///
"""Read-only data-trap checks for the IMPLEMENTATION_PLAN review."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import PowerTransformer, RobustScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

raw = Path(sys.argv[1])
tr = pd.read_csv(raw / "train.csv", keep_default_na=False, na_values=["NA", ""])
te = pd.read_csv(raw / "test.csv", keep_default_na=False, na_values=["NA", ""])
tr["z"] = np.log1p(tr.SalePrice)
full = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)


def h(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8)


h("YearRemodAdd floor at 1950")
for name, d in [("train", tr), ("test", te)]:
    print(name, "min YearRemodAdd =", d.YearRemodAdd.min(),
          "| ==1950:", (d.YearRemodAdd == 1950).sum(),
          "| ==1950 & YearBuilt<1950:", ((d.YearRemodAdd == 1950) & (d.YearBuilt < 1950)).sum(),
          "| ==1950 & YearBuilt==1950:", ((d.YearRemodAdd == 1950) & (d.YearBuilt == 1950)).sum(),
          "| YearBuilt<1950:", (d.YearBuilt < 1950).sum(),
          "| YearBuilt<1950 & Remod>1950:", ((d.YearBuilt < 1950) & (d.YearRemodAdd > 1950)).sum())
isrem_naive = tr.YearRemodAdd > tr.YearBuilt
floor = (tr.YearRemodAdd == 1950) & (tr.YearBuilt < 1950)
print("train naive IsRemodeled=1:", isrem_naive.sum(), "of which are 1950-floor artefacts:", (isrem_naive & floor).sum())
print("median z: floor rows", tr.z[floor].median().round(3), "| pre-1950 genuinely remodeled (>1950)",
      tr.z[(tr.YearBuilt < 1950) & (tr.YearRemodAdd > 1950)].median().round(3))
print("YearRemodAdd value counts (top 5, train):", tr.YearRemodAdd.value_counts().head(5).to_dict())

h("GarageYrBlt vs YearBuilt")
g = tr[tr.GarageYrBlt.notna()]
print("train GarageYrBlt == YearBuilt:", (g.GarageYrBlt == g.YearBuilt).mean().round(3))
gy0 = full.GarageYrBlt.fillna(0)
print("skew of GarageYrBlt with NA->0 (train+test):", round(stats.skew(gy0), 2))
pt = PowerTransformer(method="yeo-johnson")
x = tr.GarageYrBlt.fillna(0).to_numpy().reshape(-1, 1)
xt = pt.fit_transform(x)
print("YJ lambda on GarageYrBlt(NA->0):", pt.lambdas_, "| transformed range:", xt.min().round(2), xt.max().round(2),
      "| zero rows map to", np.unique(xt[x[:, 0] == 0].round(2)))

h("Zero-inflated features: YJ lambdas, z-scores, RobustScaler scale")
zi = ["PoolArea", "3SsnPorch", "LowQualFinSF", "MiscVal", "ScreenPorch", "BsmtFinSF2", "EnclosedPorch", "BsmtHalfBath",
      "MasVnrArea", "WoodDeckSF", "2ndFlrSF", "OpenPorchSF"]
X = tr[zi].fillna(0).to_numpy(float)
pt = PowerTransformer(method="yeo-johnson", standardize=True).fit(X)
Xt = pt.transform(X)
rs = RobustScaler().fit(np.log1p(X))
for i, c in enumerate(zi):
    nz = X[:, i] > 0
    print(f"{c:14s} zero%={1 - nz.mean():6.2%} YJ_lambda={pt.lambdas_[i]:8.3f} "
          f"YJstd: zero->{Xt[~nz, i].mean():6.2f} nonzero max|z|={np.abs(Xt[nz, i]).max():6.2f} | "
          f"RobustScaler(log1p) scale={rs.scale_[i]:.3f} -> max value {(np.log1p(X[:, i]) / rs.scale_[i]).max():6.2f}")

h("Ordinal monotonicity check: median log1p(SalePrice) and n per level")
ords = {
    "OverallCond": None, "Fence": ["MnWw", "GdWo", "MnPrv", "GdPrv"], "ExterCond": ["Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtCond": ["Po", "Fa", "TA", "Gd"], "GarageQual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "GarageCond": ["Po", "Fa", "TA", "Gd", "Ex"], "BsmtFinType1": ["Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "BsmtFinType2": ["Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"], "LotShape": ["IR3", "IR2", "IR1", "Reg"],
    "LandSlope": ["Sev", "Mod", "Gtl"], "Functional": ["Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "PoolQC": ["Fa", "Gd", "Ex"], "BsmtExposure": ["No", "Mn", "Av", "Gd"], "Electrical": None,
}
for c, order in ords.items():
    s = tr[c].fillna("NA")
    grp = tr.groupby(s).z.agg(["median", "size"])
    if order is not None:
        idx = [l for l in ["NA"] + order if l in grp.index]
        grp = grp.loc[idx]
    print(f"{c:13s}", " | ".join(f"{k}:{v['median']:.2f}(n={int(v['size'])})" for k, v in grp.iterrows()))

h("OverallCond conditional effect (OLS on z with OverallQual, YearBuilt, log GrLivArea)")
import numpy.linalg as la
A = np.column_stack([np.ones(len(tr)), tr.OverallQual, tr.YearBuilt, np.log(tr.GrLivArea), tr.OverallCond])
coef = la.lstsq(A, tr.z, rcond=None)[0]
print("coef OverallCond (conditional) =", coef[-1].round(4))
og = tr.OverallQual * tr.OverallCond
print("corr(z, OverallQual)=", np.corrcoef(tr.z, tr.OverallQual)[0, 1].round(4),
      "| corr(z, OverallQual*OverallCond)=", np.corrcoef(tr.z, og)[0, 1].round(4),
      "| corr(z, OverallCond)=", np.corrcoef(tr.z, tr.OverallCond)[0, 1].round(4))
print("median YearBuilt by OverallCond:", tr.groupby("OverallCond").YearBuilt.median().to_dict())

h("SaleType/SaleCondition/IsNewBuild redundancy")
print(pd.crosstab(tr.SaleType == "New", tr.SaleCondition == "Partial"))
newb = tr.YearBuilt >= tr.YrSold - 1
print("IsNewBuild vs Partial:\n", pd.crosstab(newb, tr.SaleCondition == "Partial"))

h("Seasonality signal")
for c in ["MoSold", "YrSold"]:
    r = stats.spearmanr(tr[c], tr.z)
    print(c, "spearman with z:", round(r.correlation, 4), "p=", round(r.pvalue, 4))
print("median z by YrSold:", tr.groupby("YrSold").z.median().round(3).to_dict())
s, c_ = np.sin(2 * np.pi * tr.MoSold / 12), np.cos(2 * np.pi * tr.MoSold / 12)
print("corr(z, sin)=", np.corrcoef(tr.z, s)[0, 1].round(4), "corr(z, cos)=", np.corrcoef(tr.z, c_)[0, 1].round(4))

h("Condition1/2 and Exterior1st/2nd pairing")
print("Condition2 != Norm rows train:", (tr.Condition2 != "Norm").sum(), "| test:", (te.Condition2 != "Norm").sum())
print("Condition2 levels train:", tr.Condition2.value_counts().to_dict())
print("Condition1 levels train:", tr.Condition1.value_counts().to_dict())
canon = {"Brk Cmn": "BrkComm", "CmentBd": "CemntBd", "Wd Shng": "WdShing"}
for name, d in [("train", tr), ("test", te)]:
    e2 = d.Exterior2nd.replace(canon)
    print(name, "Exterior1st==Exterior2nd (canon):", (d.Exterior1st == e2).mean().round(4),
          "| raw ==:", (d.Exterior1st == d.Exterior2nd).mean().round(4),
          "| HasDualExterior rows (canon):", int((d.Exterior1st != e2).sum()), "| raw:", int((d.Exterior1st != d.Exterior2nd).sum()))
print("Exterior1st levels <10 rows train:", {k: v for k, v in tr.Exterior1st.value_counts().items() if v < 10})
print("Exterior2nd levels <10 rows train:", {k: v for k, v in tr.Exterior2nd.value_counts().items() if v < 10})

h("MSSubClass 150 and MSSubClass vs HouseStyle/BldgType")
print(te.loc[te.MSSubClass == 150, ["Id", "MSSubClass", "MSZoning", "BldgType", "HouseStyle", "YearBuilt", "GrLivArea", "Neighborhood", "OverallQual"]])
print(pd.crosstab(full.MSSubClass, full.BldgType).loc[[120, 150, 160, 180]])
print(pd.crosstab(full.MSSubClass, full.HouseStyle).loc[[120, 150, 160]])
print("MSSubClass counts train:", tr.MSSubClass.value_counts().sort_index().to_dict())

h("BsmtFinType weighting")
for t in ["GLQ", "ALQ", "BLQ", "Rec", "LwQ", "Unf"]:
    sf = tr.BsmtFinSF1.where(tr.BsmtFinType1 == t, 0) + tr.BsmtFinSF2.where(tr.BsmtFinType2 == t, 0)
    print(f"{t}: rows>0={int((sf > 0).sum())}, corr(z, log1p sf)={np.corrcoef(tr.z, np.log1p(sf))[0, 1]:.3f}")
print("BsmtFinType1=='Unf' & BsmtFinSF1>0:", int(((tr.BsmtFinType1 == "Unf") & (tr.BsmtFinSF1 > 0)).sum()),
      "| BsmtFinType2=='Unf' & BsmtFinSF2>0:", int(((tr.BsmtFinType2 == "Unf") & (tr.BsmtFinSF2 > 0)).sum()))

h("Extrapolation: test values beyond train range (train excl. 1299/524)")
trc = tr[~tr.Id.isin([1299, 524])]
num = [c for c in te.columns if c != "Id" and pd.api.types.is_numeric_dtype(te[c])]
for c in num:
    hi = te[c] > trc[c].max()
    if hi.any():
        print(f"{c:13s} train_clean_max={trc[c].max():>9} test rows above: {te.loc[hi, ['Id', c]].values.tolist()[:6]}")
te_tsf = te.TotalBsmtSF.fillna(0) + te["1stFlrSF"] + te["2ndFlrSF"]
tr_tsf = trc.TotalBsmtSF + trc["1stFlrSF"] + trc["2ndFlrSF"]
print("TotalSF: train_clean max", tr_tsf.max(), "| 1299:", int(tr.loc[tr.Id == 1299, ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]].sum(axis=1).iloc[0]),
      "| 524:", int(tr.loc[tr.Id == 524, ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]].sum(axis=1).iloc[0]),
      "| test 2550:", te_tsf[te.Id == 2550].iloc[0])
cols = ["Id", "MSSubClass", "LotArea", "OverallQual", "YearBuilt", "YearRemodAdd", "YrSold", "TotalBsmtSF", "BsmtFinSF1",
        "1stFlrSF", "2ndFlrSF", "GrLivArea", "GarageCars", "GarageArea", "MiscVal", "SaleType", "SaleCondition"]
print(pd.concat([tr.loc[tr.Id.isin([1299, 524, 692, 1183]), cols + ["SalePrice"]], te.loc[te.Id == 2550, cols]]))
print("train LotArea > 56600 (test max):", tr.loc[tr.LotArea > 56600, ["Id", "LotArea", "SalePrice", "Neighborhood"]].values.tolist())

h("Edwards neighborhood context")
ed = tr[tr.Neighborhood == "Edwards"]
print("Edwards train n=", len(ed), "median price", ed.SalePrice.median(), "| max price excl outliers",
      ed.loc[~ed.Id.isin([1299, 524]), "SalePrice"].max(), "| max GrLivArea excl outliers", ed.loc[~ed.Id.isin([1299, 524]), "GrLivArea"].max())
print("Partial sales with GrLivArea > 3000 train:", tr.loc[(tr.SaleCondition == "Partial") & (tr.GrLivArea > 3000), ["Id", "GrLivArea", "Neighborhood", "SalePrice"]].values.tolist())

h("Edge test rows")
print(te.loc[te.Id.isin([2127, 2577, 2593, 2121, 2189]), ["Id", "GarageType", "GarageYrBlt", "GarageFinish", "GarageCars", "GarageArea", "GarageQual", "YearBuilt", "YrSold", "TotalBsmtSF", "BsmtQual"]])
print("Detchd garages train: median cars", tr.loc[tr.GarageType == "Detchd", "GarageCars"].median(), "median area", tr.loc[tr.GarageType == "Detchd", "GarageArea"].median())

h("LotFrontage")
lf = tr.dropna(subset=["LotFrontage"])
print("corr(LotFrontage, sqrt LotArea)=", np.corrcoef(lf.LotFrontage, np.sqrt(lf.LotArea))[0, 1].round(3),
      "| corr(z, LotFrontage)=", np.corrcoef(lf.z, lf.LotFrontage)[0, 1].round(3),
      "| corr(z, log LotArea)=", np.corrcoef(tr.z, np.log(tr.LotArea))[0, 1].round(3))
print("LotFrontage NA rate by LotConfig (train):", tr.groupby("LotConfig").LotFrontage.apply(lambda s: round(s.isna().mean(), 3)).to_dict())
print("median z with LotFrontage NA vs not:", tr.z[tr.LotFrontage.isna()].median().round(3), tr.z[tr.LotFrontage.notna()].median().round(3))

h("Skew filter |skew|>0.75 would hit these numeric/ordinal-coded columns (train)")
numtr = tr.drop(columns=["Id", "SalePrice", "z"]).select_dtypes("number")
sk = numtr.apply(lambda s: stats.skew(s.dropna()))
print(sk[sk.abs() > 0.75].round(2).sort_values().to_dict())

h("Rare one-hot levels (<10 rows in train) and test-only")
cats = [c for c in tr.columns if tr[c].dtype == object]
for c in cats:
    vc = tr[c].fillna("NA").value_counts()
    rare = vc[vc < 10]
    if len(rare):
        print(f"{c:13s} n_levels={len(vc):2d} rare={rare.to_dict()}")
