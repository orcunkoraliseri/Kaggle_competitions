"""Pre-submission audit A2: fidelity of features.py to IMP_REVIEW / IMPLEMENTATION_PLAN (check 2) + static leakage scan.

Read-only. Run: .venv/Scripts/python.exe scripts/audit/pre_submission/a2_verify_features.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from house_prices.features import (
    LOG1P_WHITELIST,
    MONO_ORDINAL,
    NONMONO_ORDINAL,
    FeatureConfig,
    build_linear_frames,
    build_tree_frames,
    clean_train_test,
    engineer_features,
)
from house_prices.io import load_raw_data

ROOT = Path(__file__).resolve().parents[3]
FAIL: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


train_raw, test_raw, _ = load_raw_data()
sel = json.loads((ROOT / "reports" / "selected_features.json").read_text())
lin_cfg, xgb_cfg, lgb_cfg = (FeatureConfig(**sel[k]) for k in ("linear_cfg", "xgb_cfg", "lgb_cfg"))
print("selected:", sel)

# Saved npz metadata must match selected_features.json (no stale configs)
for name, cfg in [("linear_enet", lin_cfg), ("svr_rbf", lin_cfg), ("xgb_tuned", xgb_cfg), ("lgbm_tuned", lgb_cfg)]:
    meta = json.loads(str(np.load(ROOT / "reports" / "preds" / f"{name}.npz")["metadata"].item()))
    check(meta.get("cfg") == sel["linear_cfg" if name in ("linear_enet", "svr_rbf") else ("xgb_cfg" if name == "xgb_tuned" else "lgb_cfg")],
          f"{name}.npz metadata cfg == selected_features.json")

Xl_tr, Xl_te, spec = build_linear_frames(train_raw, test_raw, lin_cfg)
Xt_tr, Xt_te, tcats = build_tree_frames(train_raw, test_raw, xgb_cfg)
tr_clean, te_clean = clean_train_test(train_raw, test_raw, lin_cfg)
tr_f, te_f = engineer_features(tr_clean, lin_cfg), engineer_features(te_clean, lin_cfg)
print(f"\nlinear frame: {Xl_tr.shape}, cont={len(spec['cont_cols'])}, bin={len(spec['binary_cols'])}, "
      f"cat={len(spec['cat_cols'])}, logged={len(spec['logged_cols'])}; tree frame: {Xt_tr.shape}, cats={len(tcats)}")

# --- 1. YearRemodAdd 1950 floor
print("\n[1] YearRemodAdd 1950 floor")
for nm, raw, f in [("train", train_raw, tr_f), ("test", test_raw, te_f)]:
    fl = (raw.YearRemodAdd == 1950) & (raw.YearBuilt < 1950)
    n_isrem_raw = int((raw.YearRemodAdd > raw.YearBuilt).sum())
    print(f"  {nm}: RemodFloor={int(f.RemodFloor.sum())} (expected {int(fl.sum())}), IsRemodeled={int(f.IsRemodeled.sum())} "
          f"(raw rule {n_isrem_raw}), rows with raw YearRemodAdd<YearBuilt={int((raw.YearRemodAdd < raw.YearBuilt).sum())}")
    check(int(f.RemodFloor.sum()) == {"train": 166, "test": 173}[nm], f"{nm}: RemodFloor count matches 166/173")
    check(bool((f.loc[fl.values, "YearRemodAdd"].values == raw.loc[fl, "YearBuilt"].values).all()),
          f"{nm}: floor rows have effective remodel year == YearBuilt (IsRemodeled=0, YearsSinceRemod=AgeAtSale)")
    check(bool((f.loc[fl.values, "IsRemodeled"] == 0).all()), f"{nm}: floor rows IsRemodeled=0")
check("RemodFloor" in spec["binary_cols"] and "YearRemodAdd" in spec["cont_cols"], "linear: RemodFloor binary + effective YearRemodAdd continuous")

# --- 2. non-monotone ordinals -> one-hot in linear branch
print("\n[2] Ordinal handling (linear branch)")
for c in NONMONO_ORDINAL:
    check(c in spec["cat_cols"] and f"{c}_ord" not in Xl_tr.columns, f"linear: {c} one-hot, {c}_ord absent")
for c in MONO_ORDINAL:
    check(c not in Xl_tr.columns and f"{c}_ord" in Xl_tr.columns, f"linear: {c} as numeric ordinal {c}_ord")
# score sums re-use non-monotone ordinal codes (by plan design) -> report, not fail
reuse = {s: [p for p in ("ExterCond", "BsmtCond", "GarageQual", "GarageCond") if p] for s in ("ExterScore", "BsmtScore", "GarageScore")}
print("  NOTE: ExterScore/BsmtScore/GarageScore are sums that include ExterCond_ord/BsmtCond_ord/GarageQual_ord/GarageCond_ord "
      "(plan-sanctioned 'internal ordinal helpers'); present in linear frame:",
      [c for c in ("ExterScore", "BsmtScore", "GarageScore", "TotalQualSum") if c in Xl_tr.columns])
# monotonicity re-check of the MONO list on train (median log price by level)
y = np.log1p(train_raw.SalePrice)
bad = []
for c, levels in MONO_ORDINAL.items():
    med = tr_f.groupby(c)[[]].size()
    g = pd.Series(y.values, index=tr_f.index).groupby(tr_f[c]).agg(["median", "size"])
    g = g.reindex([l for l in levels if l in g.index])
    g = g[g["size"] >= 10]
    if not g["median"].is_monotonic_increasing:
        bad.append((c, g["median"].round(3).to_dict()))
print("  MONO columns non-monotone in train (levels n>=10):", bad if bad else "none")

# --- 3. BsmtGLQ_SF
print("\n[3] BsmtGLQ_SF")
man = np.where(tr_clean.BsmtFinType1 == "GLQ", tr_clean.BsmtFinSF1, 0) + np.where(tr_clean.BsmtFinType2 == "GLQ", tr_clean.BsmtFinSF2, 0)
check(np.allclose(tr_f.BsmtGLQ_SF, man), "train BsmtGLQ_SF == manual GLQ-graded finished SF (Type1 + Type2)")
print(f"  rows with GLQ in Type2: train {int((tr_clean.BsmtFinType2=='GLQ').sum())}, test {int((te_clean.BsmtFinType2=='GLQ').sum())}; "
      f"corr(log1p GLQ_SF, logy)={np.corrcoef(np.log1p(tr_f.BsmtGLQ_SF), y)[0,1]:.3f}")
check("BsmtGLQ_SF" in spec["logged_cols"] and "BsmtGLQ_SF" in Xt_tr.columns, "BsmtGLQ_SF logged in linear branch and present in tree branch")
check("TotalFinSF" not in Xl_tr.columns, "TotalFinSF not present")

# --- 4. Block G replaced
print("\n[4] Block G replacement")
src = "\n".join(p.read_text(encoding="utf-8") for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")))
check(not re.search(r"PowerTransformer|RobustScaler|yeo|boxcox", src, re.I), "no PowerTransformer/RobustScaler/Yeo-Johnson/Box-Cox in pipeline code")
print("  logged_cols:", spec["logged_cols"])
missing_wl = [c for c in LOG1P_WHITELIST if c not in spec["logged_cols"]]
print("  whitelist cols not logged (absent from frame):", missing_wl)
nonarea_cont = [c for c in spec["cont_cols"] if c not in spec["logged_cols"]]
print(f"  continuous but NOT logged ({len(nonarea_cont)}; standardized only):", nonarea_cont)
# binary detection: any binary column that takes non-{0,1} values in test?
bin_viol = {c: sorted(set(np.unique(Xl_te[c])) - {0.0, 1.0}) for c in spec["binary_cols"] if set(np.unique(Xl_te[c])) - {0.0, 1.0}}
check(not bin_viol, f"binary passthrough columns stay {{0,1}} in test {bin_viol if bin_viol else ''}")

# --- 5. GarageYrBlt
print("\n[5] GarageYrBlt")
i2593 = int(np.where(test_raw.Id == 2593)[0][0])
print(f"  test 2593 raw GarageYrBlt={test_raw.GarageYrBlt.iloc[i2593]}, cleaned={te_clean.GarageYrBlt.iloc[i2593]}, YearBuilt={test_raw.YearBuilt.iloc[i2593]}")
check(te_clean.GarageYrBlt.iloc[i2593] == 2007, "2207 -> 2007 fixed")
for nm, raw, cl in [("train", train_raw, tr_clean), ("test", test_raw, te_clean)]:
    na = raw.GarageYrBlt.isna()
    check(bool((cl.loc[na, "GarageYrBlt"].values == raw.loc[na, "YearBuilt"].values).all()), f"{nm}: {int(na.sum())} NA GarageYrBlt filled with YearBuilt")
check("GarageYrBlt" not in Xl_tr.columns and "GarageYrBlt" in Xt_tr.columns, "GarageYrBlt dropped from linear branch, kept for trees")
check("GarageAgeGap" not in Xl_tr.columns and "GarageAgeGap" not in Xt_tr.columns, "GarageAgeGap absent")
check(bool((Xt_te.GarageYrBlt <= 2010).all()) and bool((Xt_tr.GarageYrBlt > 1800).all()), "tree GarageYrBlt within [1800, 2010]")
print(f"  NOTE: test rows with GarageYrBlt > YrSold: {int((te_clean.GarageYrBlt > te_clean.YrSold).sum())}; "
      f"GarageYrBlt < YearBuilt: train {int((tr_clean.GarageYrBlt < tr_clean.YearBuilt).sum())}, test {int((te_clean.GarageYrBlt < te_clean.YearBuilt).sum())}")

# --- 6. LotFrontage drop + core_mode split
print("\n[6] LotFrontage + core_mode")
for nm, X in [("linear", Xl_tr), ("tree", Xt_tr)]:
    check(not {"LotFrontage", "LotFrontage_isna", "LotFrontageToSqrtArea"} & set(X.columns), f"{nm}: LotFrontage family absent")
ratios = ["FinishedBsmtRatio", "SecondFlrRatio", "LotCoverage", "AvgRoomSF", "BathPerBedroom", "GarageSFPerCar",
          "HasDualExterior", "Qual_x_LogTotalSF", "Qual_x_LogGrLivArea", "OverallGrade", "ExterScore", "BsmtScore", "GarageScore", "TotalQualSum"]
totals = ["TotalSF", "TotalBath", "TotalPorchSF", "BsmtGLQ_SF", "AgeAtSale", "YearsSinceRemod", "IsRemodeled", "Has2ndFlr", "HasBsmt", "HasGarage"]
check(all(c in Xl_tr.columns for c in ratios + totals), "linear (full): all ratio/score + totals features present")
check(all(c in Xt_tr.columns for c in totals) and not any(c in Xt_tr.columns for c in ratios), "tree (totals_only): totals present, ratios/scores absent")
print("  tree columns:", list(Xt_tr.columns))

# --- 7. NaN / unseen categories / partial-NA test rows
print("\n[7] Cleaning edge rows & unseen categories")
check(int(Xl_tr.isna().sum().sum()) == 0 and int(Xl_te.isna().sum().sum()) == 0, "linear frames NaN-free")
nan_tree_te = {c: int(Xt_te[c].isna().sum()) for c in Xt_te.columns if Xt_te[c].isna().any()}
print("  tree test NaNs (unseen categories -> NaN):", nan_tree_te or "none")
unseen = {}
for c in spec["cat_cols"]:
    tr_counts = Xl_tr[c].value_counts()
    te_vals = Xl_te[c].value_counts()
    u = {v: int(n) for v, n in te_vals.items() if v not in tr_counts.index}
    rare = {v: (int(tr_counts[v]), int(n)) for v, n in te_vals.items() if v in tr_counts.index and tr_counts[v] < 3}
    if u or rare:
        unseen[c] = {"unseen_in_train": u, "train<3 (->infrequent)": rare}
print("  linear cat columns with unseen/rare test levels:", json.dumps(unseen, indent=1))
edge = {
    "MSZoning NA": test_raw.Id[test_raw.MSZoning.isna()].tolist(),
    "TotalBsmtSF NA": test_raw.Id[test_raw.TotalBsmtSF.isna()].tolist(),
    "BsmtFullBath NA": test_raw.Id[test_raw.BsmtFullBath.isna()].tolist(),
    "GarageCars NA": test_raw.Id[test_raw.GarageCars.isna()].tolist(),
    "KitchenQual NA": test_raw.Id[test_raw.KitchenQual.isna()].tolist(),
    "SaleType NA": test_raw.Id[test_raw.SaleType.isna()].tolist(),
    "Functional NA": test_raw.Id[test_raw.Functional.isna()].tolist(),
    "Exterior1st NA": test_raw.Id[test_raw.Exterior1st.isna()].tolist(),
    "MasVnrType NA & Area>0": test_raw.Id[test_raw.MasVnrType.isna() & (test_raw.MasVnrArea > 0)].tolist(),
    "GarageType set, GarageYrBlt NA": test_raw.Id[test_raw.GarageType.notna() & test_raw.GarageYrBlt.isna()].tolist(),
    "Bsmt partial-NA (TotalBsmtSF>0 & some Bsmt cat NA)": test_raw.Id[(test_raw.TotalBsmtSF > 0) & test_raw[["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]].isna().any(axis=1)].tolist(),
    "PoolArea>0 & PoolQC NA": test_raw.Id[(test_raw.PoolArea > 0) & test_raw.PoolQC.isna()].tolist(),
    "MiscVal>0 & MiscFeature NA": test_raw.Id[(test_raw.MiscVal > 0) & test_raw.MiscFeature.isna()].tolist(),
    "MSSubClass 150": test_raw.Id[test_raw.MSSubClass == 150].tolist(),
}
cols_show = ["MSZoning", "Neighborhood", "TotalBsmtSF", "BsmtFullBath", "GarageType", "GarageCars", "GarageArea", "GarageYrBlt",
             "GarageFinish", "KitchenQual", "SaleType", "Functional", "Exterior1st", "Exterior2nd", "MasVnrType", "MasVnrArea",
             "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType2", "PoolQC", "MiscFeature", "MSSubClass"]
for k, v in edge.items():
    print(f"  {k}: {v}")
all_edge = sorted({i for v in edge.values() for i in v})
show = te_clean.set_index("Id").loc[all_edge, [c for c in cols_show if c in te_clean.columns]]
print(show.to_string())
# MSZoning neighborhood fill sanity: the IDOTRR/Mitchel rows
print("\n  train MSZoning distribution in IDOTRR:", train_raw[train_raw.Neighborhood == "IDOTRR"].MSZoning.value_counts().to_dict(),
      "| Mitchel:", train_raw[train_raw.Neighborhood == "Mitchel"].MSZoning.value_counts().to_dict())

# --- 8. static leakage scan: label use
print("\n[8] Static leakage scan")
fe = (ROOT / "src" / "house_prices" / "features.py").read_text(encoding="utf-8")
check("SalePrice" not in fe.replace('"SalePrice" in d.columns', "").replace('d.drop(columns=["SalePrice"])', ""),
      "features.py never reads SalePrice (only drops it)")
check(not {"SalePrice"} & set(Xl_tr.columns) and not {"SalePrice"} & set(Xt_tr.columns), "SalePrice absent from feature frames")
print("  Train-wide (label-free) statistics computed before CV: MSZoning/mode fills, LotFrontage median (dropped), binary-col "
      "detection, tree category lists -> unsupervised, acceptable per plan §1.2.")

print("\nFAILURES:", FAIL if FAIL else "none")
