# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=1.26", "pandas>=2.2", "scipy>=1.13", "scikit-learn>=1.6",
#                 "lightgbm>=4.3", "xgboost>=2.0", "catboost>=1.2"]
# ///
"""Quick, untuned modeling checks for the IMPLEMENTATION_PLAN review (read-only on data/raw).

Usage: uv run audit_models.py <data/raw dir> <out dir> [ablate|zoo|all]
"""
import sys
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PowerTransformer, RobustScaler, StandardScaler, TargetEncoder
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "all"
OUT.mkdir(parents=True, exist_ok=True)

tr = pd.read_csv(RAW / "train.csv", keep_default_na=False, na_values=["NA", ""])
te = pd.read_csv(RAW / "test.csv", keep_default_na=False, na_values=["NA", ""])
y = np.log1p(tr.SalePrice.to_numpy())
NTR = len(tr)
OUTL = np.isin(tr.Id.to_numpy(), [1299, 524])
RAWX = pd.concat([tr.drop(columns="SalePrice"), te], ignore_index=True)
I2550 = NTR + int(np.where(te.Id.to_numpy() == 2550)[0][0])
TWIN = ((RAWX.Neighborhood == "Edwards") & (RAWX.SaleCondition == "Partial") & (RAWX.GrLivArea > 4000)).to_numpy()

CANON = {"Brk Cmn": "BrkComm", "CmentBd": "CemntBd", "Wd Shng": "WdShing"}
Q5 = ["Po", "Fa", "TA", "Gd", "Ex"]
MONO = {"ExterQual": Q5, "KitchenQual": Q5, "HeatingQC": Q5, "BsmtQual": ["None"] + Q5, "FireplaceQu": ["None"] + Q5,
        "GarageFinish": ["None", "Unf", "RFn", "Fin"], "BsmtExposure": ["None", "No", "Mn", "Av", "Gd"],
        "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"], "PavedDrive": ["N", "P", "Y"],
        "CentralAir": ["N", "Y"], "PoolQC": ["None", "Fa", "TA", "Gd", "Ex"]}
FT = ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]
NONMONO = {"ExterCond": Q5, "BsmtCond": ["None"] + Q5, "GarageQual": ["None"] + Q5, "GarageCond": ["None"] + Q5,
           "BsmtFinType1": FT, "BsmtFinType2": FT, "Fence": ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"],
           "LotShape": ["IR3", "IR2", "IR1", "Reg"], "LandSlope": ["Sev", "Mod", "Gtl"]}
NOMINAL = ["MSSubClass", "MSZoning", "Street", "Alley", "LandContour", "LotConfig", "Neighborhood", "Condition1",
           "Condition2", "BldgType", "HouseStyle", "RoofStyle", "RoofMatl", "Exterior1st", "Exterior2nd", "MasVnrType",
           "Foundation", "Heating", "Electrical", "GarageType", "MiscFeature", "SaleType", "SaleCondition",
           "MoSold_c", "YrSold_c"]
STRUCT = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType", "GarageFinish", "GarageQual",
          "GarageCond", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]
LOGW = ["LotArea", "LotFrontage", "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
        "2ndFlrSF", "LowQualFinSF", "GrLivArea", "GarageArea", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch",
        "3SsnPorch", "ScreenPorch", "PoolArea", "MiscVal", "TotalSF", "TotalPorchSF", "BsmtGLQ_SF"]
SPARSE = ["PoolArea", "PoolQC", "MiscVal", "MiscFeature", "3SsnPorch", "LowQualFinSF", "Street", "Condition2",
          "RoofMatl", "Heating"]


@dataclass(frozen=True)
class Cfg:
    remod_fix: bool = True
    garage_zero: bool = False      # plan/brief ambiguity: GarageYrBlt NA -> 0 (+ GarageAgeGap)
    lotfront: str = "nbhd"          # nbhd | global | drop
    encode: str = "selective"       # selective | all_ordinal
    skew: str = "whitelist_log"     # whitelist_log | yj_robust
    drop_sparse: bool = True
    blk_ratios: bool = False        # plan Block C
    blk_scores: bool = False        # plan Block E: OverallGrade + composite score sums
    blk_qualxsize: bool = False     # plan Block E: Qual x log size
    blk_life: bool = False          # plan Block D extras: EffectiveAge, MoSold sin/cos, IsNewBuild, GarageAgeGap
    blk_saleflags: bool = False     # IsNormalSale / IsPartialSale
    glq: bool = True                # BsmtGLQ_SF (review suggestion)


def clean(cfg):
    d = RAWX.copy()
    d.loc[d.GarageYrBlt == 2207, "GarageYrBlt"] = 2007
    d["Exterior2nd"] = d.Exterior2nd.replace(CANON)
    d["Functional"] = d.Functional.fillna("Typ")
    d = d.drop(columns=["Utilities"])
    for c in STRUCT:
        d[c] = d[c].fillna("None")
    for c in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"]:
        d[c] = d[c].fillna(0)
    hb = d.TotalBsmtSF > 0
    for c, v in [("BsmtQual", "TA"), ("BsmtCond", "TA"), ("BsmtExposure", "No"), ("BsmtFinType2", "Unf")]:
        d.loc[hb & (d[c] == "None"), c] = v
    hg = d.GarageType != "None"
    m = hg & d.GarageCars.isna()
    d.loc[m, "GarageCars"], d.loc[m, "GarageArea"] = 2.0, 400.0
    for c, v in [("GarageFinish", "Unf"), ("GarageQual", "TA"), ("GarageCond", "TA")]:
        d.loc[hg & (d[c] == "None"), c] = v
    d["GarageCars"] = d.GarageCars.fillna(0)
    d["GarageArea"] = d.GarageArea.fillna(0)
    d["GarageYrBlt"] = d.GarageYrBlt.fillna(0 if cfg.garage_zero else np.nan)
    d.loc[hg & (d.GarageYrBlt.isna() | (d.GarageYrBlt == 0)), "GarageYrBlt"] = d.YearBuilt
    if not cfg.garage_zero:
        d["GarageYrBlt"] = d.GarageYrBlt.fillna(d.YearBuilt)
    d.loc[(d.PoolArea > 0) & (d.PoolQC == "None"), "PoolQC"] = "Gd"
    d.loc[(d.MiscVal > 0) & (d.MiscFeature == "None"), "MiscFeature"] = "Othr"
    d["MasVnrType"] = d.MasVnrType.fillna("None")
    d["MSZoning"] = d.MSZoning.fillna(d.groupby("Neighborhood").MSZoning.transform(lambda s: s.mode().iloc[0]))
    for c in ["Electrical", "KitchenQual", "Exterior1st", "Exterior2nd", "SaleType"]:
        d[c] = d[c].fillna(d[c].mode().iloc[0])
    d["LotFrontage_na"] = d.LotFrontage.isna().astype(int)
    if cfg.lotfront == "nbhd":
        d["LotFrontage"] = d.LotFrontage.fillna(d.groupby("Neighborhood").LotFrontage.transform("median")).fillna(d.LotFrontage.median())
    elif cfg.lotfront == "global":
        d["LotFrontage"] = d.LotFrontage.fillna(d.LotFrontage.median())
    else:
        d = d.drop(columns=["LotFrontage", "LotFrontage_na"])
    return d


def engineer(d, cfg):
    d = d.copy()
    d["MSSubClass"] = d.MSSubClass.replace({150: 160}).astype(str)
    d["MoSold_c"], d["YrSold_c"] = d.MoSold.astype(str), d.YrSold.astype(str)
    floor = (d.YearRemodAdd == 1950) & (d.YearBuilt < 1950)
    remod = np.maximum(d.YearRemodAdd, d.YearBuilt)
    if cfg.remod_fix:
        remod = remod.where(~floor, d.YearBuilt)
        d["RemodFloor"] = floor.astype(int)
    d["AgeAtSale"] = (d.YrSold - d.YearBuilt).clip(lower=0)
    d["YearsSinceRemod"] = (d.YrSold - remod).clip(lower=0)
    d["IsRemodeled"] = (remod > d.YearBuilt).astype(int)
    d["TotalSF"] = d.TotalBsmtSF + d["1stFlrSF"] + d["2ndFlrSF"]
    d["TotalBath"] = d.FullBath + 0.5 * d.HalfBath + d.BsmtFullBath + 0.5 * d.BsmtHalfBath
    d["TotalPorchSF"] = d.WoodDeckSF + d.OpenPorchSF + d.EnclosedPorch + d["3SsnPorch"] + d.ScreenPorch
    if cfg.glq:
        d["BsmtGLQ_SF"] = d.BsmtFinSF1.where(d.BsmtFinType1 == "GLQ", 0) + d.BsmtFinSF2.where(d.BsmtFinType2 == "GLQ", 0)
    for f, c in [("Has2ndFlr", "2ndFlrSF"), ("HasBsmt", "TotalBsmtSF"), ("HasGarage", "GarageArea"),
                 ("HasFireplace", "Fireplaces"), ("HasMasVnr", "MasVnrArea"), ("HasWoodDeck", "WoodDeckSF"),
                 ("HasOpenPorch", "OpenPorchSF"), ("HasPool", "PoolArea")]:
        d[f] = (d[c] > 0).astype(int)
    if cfg.blk_ratios:
        d["FinishedBsmtRatio"] = (d.BsmtFinSF1 + d.BsmtFinSF2) / d.TotalBsmtSF.clip(lower=1)
        d["SecondFlrRatio"] = d["2ndFlrSF"] / d.GrLivArea
        d["LotCoverage"] = d["1stFlrSF"] / d.LotArea
        d["AvgRoomSF"] = d.GrLivArea / d.TotRmsAbvGrd
        d["BathPerBedroom"] = d.TotalBath / (d.BedroomAbvGr + 1)
        d["GarageSFPerCar"] = d.GarageArea / d.GarageCars.clip(lower=1)
        if "LotFrontage" in d:
            d["LotFrontageToSqrtArea"] = d.LotFrontage / np.sqrt(d.LotArea)
        d["HasDualExterior"] = (d.Exterior1st != d.Exterior2nd).astype(int)
    if cfg.blk_life:
        d["EffectiveAge"] = 0.5 * (d.AgeAtSale + d.YearsSinceRemod)
        d["MoSold_sin"], d["MoSold_cos"] = np.sin(2 * np.pi * d.MoSold / 12), np.cos(2 * np.pi * d.MoSold / 12)
        d["IsNewBuild"] = (d.YearBuilt >= d.YrSold - 1).astype(int)
    if cfg.blk_life or cfg.garage_zero:
        d["GarageAgeGap"] = d.GarageYrBlt - d.YearBuilt
    if cfg.blk_saleflags:
        d["IsNormalSale"] = (d.SaleCondition == "Normal").astype(int)
        d["IsPartialSale"] = (d.SaleCondition == "Partial").astype(int)
    allord = {**MONO, **NONMONO}
    for c, lv in allord.items():
        d[c + "_ord"] = d[c].map({v: i for i, v in enumerate(lv)}).astype(float)
    if cfg.blk_scores:
        d["OverallGrade"] = d.OverallQual * d.OverallCond
        d["ExterScore"] = d.ExterQual_ord + d.ExterCond_ord
        d["BsmtScore"] = d.BsmtQual_ord + d.BsmtCond_ord + d.BsmtExposure_ord
        d["GarageScore"] = d.GarageQual_ord + d.GarageCond_ord + d.GarageFinish_ord
        d["TotalQualSum"] = d.OverallQual + d.ExterQual_ord + d.KitchenQual_ord + d.BsmtQual_ord + d.HeatingQC_ord
    if cfg.blk_qualxsize:
        d["Qual_x_LogTotalSF"] = d.OverallQual * np.log1p(d.TotalSF)
        d["Qual_x_LogGrLivArea"] = d.OverallQual * np.log1p(d.GrLivArea)
    return d


def linear_matrix(cfg):
    d = engineer(clean(cfg), cfg)
    ordc = list(MONO) + (list(NONMONO) if cfg.encode == "all_ordinal" else [])
    nom = NOMINAL + ([] if cfg.encode == "all_ordinal" else list(NONMONO))
    drop = ["Id", "MoSold", "YrSold"] + [c for c in list(MONO) + list(NONMONO)]
    drop += [c + "_ord" for c in NONMONO if c not in ordc]
    if not cfg.garage_zero:
        drop.append("GarageYrBlt")
    if cfg.drop_sparse:
        drop += [c for c in SPARSE if c in d] + [c + "_ord" for c in SPARSE if c + "_ord" in d] + ["HasPool"]
        nom = [c for c in nom if c not in SPARSE]
    num = d.drop(columns=[c for c in drop + nom if c in d], errors="ignore")
    dummies = pd.get_dummies(d[nom].astype(str), prefix=nom, dtype=float)
    dummies = dummies.loc[:, dummies.iloc[:NTR].sum() >= 3]
    num = num.astype(float)
    binary = [c for c in num if set(np.unique(num[c])) <= {0.0, 1.0}]
    cont = [c for c in num if c not in binary]
    if cfg.skew == "whitelist_log":
        for c in [c for c in LOGW if c in cont]:
            num[c] = np.log1p(num[c].clip(lower=0))
        num[cont] = StandardScaler().fit_transform(num[cont])
    else:  # plan Block G: YJ on |skew|>0.75 (computed on train rows) + RobustScaler
        sk = num[cont].iloc[:NTR].skew()
        skc = list(sk[sk.abs() > 0.75].index)
        num[skc] = PowerTransformer(method="yeo-johnson").fit_transform(num[skc])
        num[cont] = RobustScaler().fit_transform(num[cont])
    X = pd.concat([num, dummies], axis=1)
    return X.to_numpy(float), list(X.columns), d


def tree_matrix(cfg=Cfg()):
    d = engineer(clean(cfg), cfg)
    drop = ["Id"] + list(MONO) + list(NONMONO) + ["MoSold_c", "YrSold_c"]
    X = d.drop(columns=drop)
    cats = [c for c in NOMINAL if c in X and c not in ("MoSold_c", "YrSold_c")]
    for c in cats:
        X[c] = X[c].astype(str).astype("category")
    return X, cats


def folds(seed):
    bins = pd.qcut(y, 10, labels=False)
    return list(StratifiedKFold(10, shuffle=True, random_state=seed).split(np.zeros(NTR), bins))


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


def score(oof):
    e = oof - y
    return {"cv_full": rmse(e), "cv_clean": rmse(e[~OUTL]), "err1299": float(e[tr.Id == 1299][0]),
            "err524": float(e[tr.Id == 524][0])}


def cv(fp, X, seed=42, treat="drop2", clip=False, te_col=None):
    oof = np.zeros(NTR)
    for tri, vai in folds(seed):
        if treat == "drop2":
            tri = tri[~OUTL[tri]]
        oof[vai] = fp(X, tri, vai, clip=clip, te_col=te_col)
    return oof


def lin_fp(make):
    def fp(X, tri, vai, clip=False, te_col=None):
        Xt, Xv = X[tri], X[vai]
        if clip:
            Xv = np.clip(Xv, Xt.min(0), Xt.max(0))
        if te_col is not None:
            enc = TargetEncoder(target_type="continuous", random_state=0)
            tt = enc.fit_transform(te_col[tri].reshape(-1, 1), y[tri] if tri.max() < NTR else None)
            tv = enc.transform(te_col[vai].reshape(-1, 1))
            mu, sd = tt.mean(), tt.std()
            Xt, Xv = np.hstack([Xt, (tt - mu) / sd]), np.hstack([Xv, (tv - mu) / sd])
        return make().fit(Xt, y[tri]).predict(Xv)
    return fp


def tree_fp(make, kind):
    def fp(X, tri, vai, clip=False, te_col=None):
        m = make()
        Xt, Xv = X.iloc[tri], X.iloc[vai]
        if kind == "codes":
            Xt = Xt.apply(lambda s: s.cat.codes if s.dtype.name == "category" else s)
            Xv = Xv.apply(lambda s: s.cat.codes if s.dtype.name == "category" else s)
        if kind == "cat":
            cats = [c for c in X if X[c].dtype.name == "category"]
            Xt, Xv = Xt.astype({c: str for c in cats}), Xv.astype({c: str for c in cats})
            m.set_params(cat_features=cats)
        return m.fit(Xt, y[tri]).predict(Xv)
    return fp


def fit_full(fp, X, treat, clip=False):
    tri = np.arange(NTR)
    if treat == "drop2":
        tri = tri[~OUTL]
    allte = np.arange(NTR, NTR + len(te))
    return fp(X, tri, allte, clip=clip)


log = open(OUT / f"results_{MODE}.txt", "w", encoding="utf-8")


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


T0 = time.time()

# ------------------------------------------------------------------ ablations
if MODE in ("ablate", "all"):
    p("=== RIDGE/LASSO alpha pick (base cfg, seed 42, drop2, cv_clean) ===")
    Xb, colsb, db = linear_matrix(Cfg())
    p("base linear matrix shape:", Xb.shape)
    best = {}
    for name, grid, mk in [("ridge", [3, 8, 15, 25, 40], lambda a: (lambda: Ridge(alpha=a))),
                           ("lasso", [2e-4, 4e-4, 7e-4, 1e-3], lambda a: (lambda: Lasso(alpha=a, max_iter=50000)))]:
        res = {a: score(cv(lin_fp(mk(a)), Xb))["cv_clean"] for a in grid}
        best[name] = min(res, key=res.get)
        p(name, {k: round(v, 5) for k, v in res.items()}, "-> best", best[name])

    MK = {"ridge": lambda: Ridge(alpha=best["ridge"]), "lasso": lambda: Lasso(alpha=best["lasso"], max_iter=50000)}

    p("\n=== Repeat-to-repeat noise (base cfg, 5x10, drop2) ===")
    for name, mk in MK.items():
        sc = [score(cv(lin_fp(mk), Xb, seed=s)) for s in range(42, 47)]
        cl = np.array([s["cv_clean"] for s in sc])
        fu = np.array([s["cv_full"] for s in sc])
        p(f"{name}: cv_clean per repeat {np.round(cl, 5)} mean={cl.mean():.5f} sd={cl.std(ddof=1):.5f} | cv_full mean={fu.mean():.5f} sd={fu.std(ddof=1):.5f}")

    p("\n=== Transductive vs fold-fit scaling (ridge, seed 42) ===")
    Xraw_df = engineer(clean(Cfg()), Cfg())
    o1 = cv(lin_fp(MK["ridge"]), Xb)

    def foldfit_fp(X, tri, vai, clip=False, te_col=None):
        Xc = X.copy()
        cont = [j for j in range(X.shape[1]) if len(np.unique(X[:NTR, j])) > 2]
        sc_ = StandardScaler().fit(Xc[tri][:, cont])
        Xt, Xv = Xc[tri].copy(), Xc[vai].copy()
        Xt[:, cont], Xv[:, cont] = sc_.transform(Xt[:, cont]), sc_.transform(Xv[:, cont])
        return Ridge(alpha=best["ridge"]).fit(Xt, y[tri]).predict(Xv)
    o2 = cv(foldfit_fp, Xb)
    p("transductive:", round(score(o1)["cv_clean"], 5), "| fold-fit scaler:", round(score(o2)["cv_clean"], 5),
      "| max |oof diff|:", round(float(np.abs(o1 - o2).max()), 5))

    p("\n=== Ablations: paired delta vs base on 5x10 (drop2 train, cv_clean); negative = better ===")
    variants = {
        "plan Block G: YJ(|skew|>.75)+RobustScaler": Cfg(skew="yj_robust"),
        "Block G + GarageYrBlt NA->0 (+GarageAgeGap)": Cfg(skew="yj_robust", garage_zero=True),
        "GarageYrBlt NA->0 (+GarageAgeGap), log/std": Cfg(garage_zero=True),
        "no 1950 YearRemodAdd floor fix": Cfg(remod_fix=False),
        "all 20 ordinals as ordinal (plan)": Cfg(encode="all_ordinal"),
        "keep sparse cols (Pool/Misc/3Ssn/...)": Cfg(drop_sparse=False),
        "LotFrontage: global median + flag": Cfg(lotfront="global"),
        "LotFrontage: dropped": Cfg(lotfront="drop"),
        "+ Block C ratios": Cfg(blk_ratios=True),
        "+ Block E scores (OverallGrade, sums)": Cfg(blk_scores=True),
        "+ Block E Qual x log size": Cfg(blk_qualxsize=True),
        "+ Block D extras (EffAge, sin/cos, NewBuild, GarageGap)": Cfg(blk_life=True),
        "+ IsNormalSale/IsPartialSale": Cfg(blk_saleflags=True),
        "- BsmtGLQ_SF (review add)": Cfg(glq=False),
        "plan-style everything on": Cfg(skew="yj_robust", encode="all_ordinal", drop_sparse=False, blk_ratios=True,
                                        blk_scores=True, blk_qualxsize=True, blk_life=True, blk_saleflags=True,
                                        remod_fix=False, glq=False),
    }
    base_sc = {n: [score(cv(lin_fp(mk), Xb, seed=s))["cv_clean"] for s in range(42, 47)] for n, mk in MK.items()}
    for vname, cfg in variants.items():
        Xv_, _, _ = linear_matrix(cfg)
        row = [f"{vname:55s} p={Xv_.shape[1]:3d}"]
        for n, mk in MK.items():
            sc = [score(cv(lin_fp(mk), Xv_, seed=s))["cv_clean"] for s in range(42, 47)]
            dlt = np.array(sc) - np.array(base_sc[n])
            row.append(f"{n}: d={dlt.mean() * 1e4:+6.1f}e-4 (wins {int((dlt < 0).sum())}/5)")
        p(" | ".join(row))
    # target encoding of Neighborhood inside folds (ridge only + lasso)
    nb = RAWX.Neighborhood.to_numpy()
    row = [f"{'+ fold-nested TargetEncoder(Neighborhood)':55s} p={Xb.shape[1] + 1:3d}"]
    for n, mk in MK.items():
        sc = [score(cv(lin_fp(mk), Xb, seed=s, te_col=nb))["cv_clean"] for s in range(42, 47)]
        dlt = np.array(sc) - np.array(base_sc[n])
        row.append(f"{n}: d={dlt.mean() * 1e4:+6.1f}e-4 (wins {int((dlt < 0).sum())}/5)")
    p(" | ".join(row))
    # clipping of validation/test features to train-fold range
    row = [f"{'clip val features to train-fold [min,max]':55s} p={Xb.shape[1]:3d}"]
    for n, mk in MK.items():
        sc = [score(cv(lin_fp(mk), Xb, seed=s, clip=True)) for s in range(42, 47)]
        dlt = np.array([s["cv_clean"] for s in sc]) - np.array(base_sc[n])
        row.append(f"{n}: d={dlt.mean() * 1e4:+6.1f}e-4 (wins {int((dlt < 0).sum())}/5)")
    p(" | ".join(row))
    p(f"[ablate done in {time.time() - T0:.0f}s]")

# ------------------------------------------------------------------ model zoo
if MODE in ("zoo", "all"):
    Xl, colsl, dl = linear_matrix(Cfg())
    Xt_, cats = tree_matrix()
    p("\n=== Model zoo (untuned sensible defaults), seed 42 10-fold ===")
    zoo = {
        "ridge": (lin_fp(lambda: Ridge(alpha=15)), Xl),
        "lasso": (lin_fp(lambda: Lasso(alpha=4e-4, max_iter=50000)), Xl),
        "enet": (lin_fp(lambda: ElasticNet(alpha=8e-4, l1_ratio=0.5, max_iter=50000)), Xl),
        "huber": (lin_fp(lambda: HuberRegressor(epsilon=1.35, alpha=3.0, max_iter=5000)), Xl),
        "svr": (lin_fp(lambda: SVR(C=10, epsilon=0.01, gamma=3e-4)), Xl),
        "krr_poly": (lin_fp(lambda: KernelRidge(kernel="polynomial", degree=2, alpha=1.0, coef0=5.0, gamma=1e-3)), Xl),
        "lgbm": (tree_fp(lambda: __import__("lightgbm").LGBMRegressor(
            n_estimators=3000, learning_rate=0.01, num_leaves=8, min_child_samples=10, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0, verbose=-1, random_state=0), "native"), Xt_),
        "xgb": (tree_fp(lambda: __import__("xgboost").XGBRegressor(
            n_estimators=3000, learning_rate=0.01, max_depth=3, subsample=0.7, colsample_bytree=0.4,
            reg_lambda=1.0, min_child_weight=2, enable_categorical=True, tree_method="hist", random_state=0), "native"), Xt_),
        "catboost": (tree_fp(lambda: __import__("catboost").CatBoostRegressor(
            iterations=2500, learning_rate=0.03, depth=5, l2_leaf_reg=3, verbose=0, random_seed=0,
            thread_count=-1), "cat"), Xt_),
        "gbr_huber": (tree_fp(lambda: GradientBoostingRegressor(
            n_estimators=2500, learning_rate=0.02, max_depth=4, max_features="sqrt", min_samples_leaf=15,
            min_samples_split=10, loss="huber", subsample=0.8, random_state=0), "codes"), Xt_),
        "extratrees": (tree_fp(lambda: ExtraTreesRegressor(
            n_estimators=600, max_features=0.4, min_samples_leaf=2, n_jobs=-1, random_state=0), "codes"), Xt_),
    }
    oofs, tests = {}, {}
    for name, (fp, X) in zoo.items():
        t = time.time()
        res = {}
        for treat in ("keep_all", "drop2"):
            o = cv(fp, X, treat=treat)
            res[treat] = score(o)
            tp = fit_full(fp, X, treat)
            if treat == "drop2":
                oofs[name], tests[name] = o, tp
            else:
                tests[name + "_keepall"] = tp
            res[treat]["p2550"] = float(np.expm1(tp[I2550 - NTR]))
        line = f"{name:11s}"
        for treat in ("keep_all", "drop2"):
            r = res[treat]
            line += (f" | {treat}: full={r['cv_full']:.5f} clean={r['cv_clean']:.5f} "
                     f"e1299={r['err1299']:+.2f} e524={r['err524']:+.2f} p2550=${r['p2550']:,.0f}")
        p(line + f"  [{time.time() - t:.0f}s]")
        if name in ("ridge", "lasso", "svr"):
            tpc = fit_full(fp, X, "drop2", clip=True)
            p(f"{'':11s}   drop2 + clip-to-train-range: p2550=${np.expm1(tpc[I2550 - NTR]):,.0f}")
    np.savez(OUT / "zoo_preds.npz", **{f"oof_{k}": v for k, v in oofs.items()}, **{f"test_{k}": v for k, v in tests.items()})

    names = list(oofs)
    R = np.array([oofs[n] - y for n in names])[:, ~OUTL]
    C = np.corrcoef(R)
    p("\n=== OOF residual correlation (drop2, clean rows) ===")
    p(" " * 11 + " ".join(f"{n[:7]:>7s}" for n in names))
    for i, n in enumerate(names):
        p(f"{n:11s}" + " ".join(f"{C[i, j]:7.3f}" for j in range(len(names))))

    p("\n=== Blends (drop2 OOF; weights fitted on clean rows) ===")
    P = np.column_stack([oofs[n] for n in names])

    def nnls_w(Pm, yt):
        w, _ = nnls(Pm, yt)
        return w / w.sum()
    w_in = nnls_w(P[~OUTL], y[~OUTL])
    p("in-sample NNLS weights:", {n: round(w, 3) for n, w in zip(names, w_in) if w > 1e-3},
      "| in-sample cv_clean:", round(rmse((P @ w_in - y)[~OUTL]), 5))
    nested = np.zeros(NTR)
    for tri, vai in folds(123):
        tri = tri[~OUTL[tri]]
        nested[vai] = P[vai] @ nnls_w(P[tri], y[tri])
    p("nested NNLS:", {k: round(v, 5) for k, v in score(nested).items()})
    for combo in [["lasso", "svr", "catboost"], ["lasso", "catboost"], ["ridge", "svr", "lgbm"],
                  ["lasso", "svr", "catboost", "lgbm"], ["lasso", "svr", "catboost", "gbr_huber"], names]:
        avg = np.mean([oofs[c] for c in combo], axis=0)
        s = score(avg)
        p(f"equal-weight {'+'.join(combo) if combo is not names else 'ALL'}: cv_clean={s['cv_clean']:.5f} cv_full={s['cv_full']:.5f}")

    p("\n=== Twin rule for the Edwards/Partial/>4000SF regime ===")
    best_avg = np.mean([oofs[c] for c in ["lasso", "svr", "catboost"]], axis=0)
    ruled = best_avg.copy()
    for tri, vai in folds(42):
        tw_tr = tri[TWIN[tri]]
        for v in vai:
            if TWIN[v] and len(tw_tr):
                ruled[v] = y[tw_tr].mean()
    p("blend lasso+svr+cat w/o rule:", {k: round(v, 5) for k, v in score(best_avg).items()})
    p("blend lasso+svr+cat with rule:", {k: round(v, 5) for k, v in score(ruled).items()})
    twin_z = y[TWIN[:NTR]].mean()
    blend_test = np.mean([tests[c] for c in ["lasso", "svr", "catboost"]], axis=0)
    p(f"2550: blend(drop2) pred=${np.expm1(blend_test[I2550 - NTR]):,.0f} | twin-rule pred=${np.expm1(twin_z):,.0f} "
      f"| log gap={blend_test[I2550 - NTR] - twin_z:.3f} | log-midpoint=${np.expm1(0.5 * (blend_test[I2550 - NTR] + twin_z)):,.0f}")
    tpd = np.expm1(blend_test)
    p("test blend pred distribution: min ${:,.0f} p01 ${:,.0f} median ${:,.0f} p99 ${:,.0f} max ${:,.0f}".format(
        *np.percentile(tpd, [0, 1, 50, 99, 100])))
    p("top-5 test predictions:", sorted([(int(te.Id[i]), round(float(tpd[i]))) for i in np.argsort(-tpd)[:5]], key=lambda t: -t[1]))

    p("\n=== Largest |OOF error| rows in blend (drop2) ===")
    e = best_avg - y
    top = np.argsort(-np.abs(e))[:12]
    p(pd.DataFrame({"Id": tr.Id.to_numpy()[top], "err": e[top].round(3), "price": tr.SalePrice.to_numpy()[top],
                    "SaleCond": tr.SaleCondition.to_numpy()[top], "Nbhd": tr.Neighborhood.to_numpy()[top],
                    "GrLivArea": tr.GrLivArea.to_numpy()[top], "LotArea": tr.LotArea.to_numpy()[top]}).to_string(index=False))
    big_lot = tr.LotArea.to_numpy() > 56600
    p("OOF errors on train rows with LotArea > test max (56,600):",
      dict(zip(tr.Id.to_numpy()[big_lot].tolist(), e[big_lot].round(3).tolist())))
    p(f"[zoo done in {time.time() - T0:.0f}s]")
log.close()
