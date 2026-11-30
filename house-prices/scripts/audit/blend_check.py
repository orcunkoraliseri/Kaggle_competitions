# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=1.26", "pandas>=2.2", "scipy>=1.13", "scikit-learn>=1.6", "lightgbm>=4.3", "xgboost>=2.0"]
# ///
import sys, numpy as np, pandas as pd
raw_dir, out_dir = sys.argv[1], sys.argv[2]
sys.argv = ["audit_models.py", raw_dir, out_dir, "none"]
import audit_models as A
import lightgbm, xgboost
from scipy.optimize import nnls
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor
y, OUTL, NTR = A.y, A.OUTL, A.NTR
Xl, _, _ = A.linear_matrix(A.Cfg())
Xt, _ = A.tree_matrix()
zoo = {
    "ridge": (A.lin_fp(lambda: Ridge(alpha=15)), Xl),
    "lasso": (A.lin_fp(lambda: Lasso(alpha=4e-4, max_iter=50000)), Xl),
    "svr": (A.lin_fp(lambda: SVR(C=10, epsilon=0.01, gamma=3e-4)), Xl),
    "lgbm": (A.tree_fp(lambda: lightgbm.LGBMRegressor(n_estimators=3000, learning_rate=0.01, num_leaves=8, min_child_samples=10,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0, verbose=-1, random_state=0), "native"), Xt),
    "xgb": (A.tree_fp(lambda: xgboost.XGBRegressor(n_estimators=3000, learning_rate=0.01, max_depth=3, subsample=0.7,
            colsample_bytree=0.4, reg_lambda=1.0, min_child_weight=2, enable_categorical=True, tree_method="hist",
            random_state=0, n_jobs=4), "native"), Xt),
    "extratrees": (A.tree_fp(lambda: ExtraTreesRegressor(n_estimators=400, max_features=0.4, min_samples_leaf=2,
            n_jobs=4, random_state=0), "codes"), Xt),
}
oofs, tests, tests_keep = {}, {}, {}
for n, (fp, X) in zoo.items():
    oofs[n] = A.cv(fp, X, treat="drop2")
    tests[n] = A.fit_full(fp, X, "drop2")
    if n in ("lgbm", "xgb"):
        tests_keep[n] = A.fit_full(fp, X, "keep_all")
    s = A.score(oofs[n])
    print(f"{n:10s} drop2 cv_clean={s['cv_clean']:.5f} cv_full={s['cv_full']:.5f}", flush=True)
names = list(oofs)
R = np.array([oofs[n] - y for n in names])[:, ~OUTL]
C = np.corrcoef(R)
print("\nOOF residual correlation (clean rows):")
print(" " * 10 + " ".join(f"{n[:7]:>7s}" for n in names))
for i, n in enumerate(names):
    print(f"{n:10s}" + " ".join(f"{C[i, j]:7.3f}" for j in range(len(names))))
P = np.column_stack([oofs[n] for n in names])
def w_nnls(Pm, yt):
    w, _ = nnls(Pm, yt); return w / w.sum()
w = w_nnls(P[~OUTL], y[~OUTL])
print("\nin-sample NNLS weights:", {n: round(float(x), 3) for n, x in zip(names, w) if x > 1e-3},
      "cv_clean(in-sample)=", round(A.rmse((P @ w - y)[~OUTL]), 5))
nested = np.zeros(NTR)
for tri, vai in A.folds(123):
    tri = tri[~OUTL[tri]]
    nested[vai] = P[vai] @ w_nnls(P[tri], y[tri])
print("nested NNLS cv_clean=", round(A.score(nested)["cv_clean"], 5))
for combo in [["lasso", "svr"], ["lasso", "lgbm"], ["lasso", "svr", "lgbm"], ["lasso", "svr", "xgb"],
              ["lasso", "svr", "lgbm", "xgb"], ["ridge", "lasso", "svr", "lgbm", "xgb"], names]:
    avg = np.mean([oofs[c] for c in combo], axis=0)
    print(f"equal-weight {'+'.join(combo):40s} cv_clean={A.score(avg)['cv_clean']:.5f}")
best = np.mean([oofs[c] for c in ["lasso", "svr", "lgbm"]], axis=0)
ruled = best.copy()
for tri, vai in A.folds(42):
    tw = tri[A.TWIN[tri]]
    for v in vai:
        if A.TWIN[v] and len(tw):
            ruled[v] = y[tw].mean()
print("\nblend lasso+svr+lgbm  no rule:", {k: round(v, 4) for k, v in A.score(best).items()})
print("blend lasso+svr+lgbm with rule:", {k: round(v, 4) for k, v in A.score(ruled).items()})
i = A.I2550 - NTR
bt = np.mean([tests[c] for c in ["lasso", "svr", "lgbm"]], axis=0)
tz = y[A.TWIN[:NTR]].mean()
print(f"2550: blend(drop2)=${np.expm1(bt[i]):,.0f}  twin-rule=${np.expm1(tz):,.0f}  log gap={bt[i]-tz:.3f}  "
      f"log-midpoint=${np.expm1(0.5*(bt[i]+tz)):,.0f}  lgbm keep_all=${np.expm1(tests_keep['lgbm'][i]):,.0f}  xgb keep_all=${np.expm1(tests_keep['xgb'][i]):,.0f}")
print("ExtraTrees drop2 p2550 = ${:,.0f}".format(np.expm1(tests['extratrees'][i])))
tp = np.expm1(bt)
print("test blend preds: min ${:,.0f} p01 ${:,.0f} median ${:,.0f} p99 ${:,.0f} max ${:,.0f} | log sd {:.4f} vs train {:.4f}".format(
    *np.percentile(tp, [0, 1, 50, 99, 100]), np.log1p(tp).std(), y.std()))
print("top-5 test preds:", [(int(A.te.Id[j]), round(float(tp[j]))) for j in np.argsort(-tp)[:5]])
e = best - y
top = np.argsort(-np.abs(e))[:10]
print("\nlargest |OOF err| (blend):")
print(pd.DataFrame({"Id": A.tr.Id.to_numpy()[top], "err": e[top].round(3), "price": A.tr.SalePrice.to_numpy()[top],
      "SaleCond": A.tr.SaleCondition.to_numpy()[top], "Nbhd": A.tr.Neighborhood.to_numpy()[top],
      "GrLivArea": A.tr.GrLivArea.to_numpy()[top]}).to_string(index=False))
big = A.tr.LotArea.to_numpy() > 56600
print("OOF err on LotArea > 56,600 rows:", dict(zip(A.tr.Id.to_numpy()[big].tolist(), e[big].round(3).tolist())))
