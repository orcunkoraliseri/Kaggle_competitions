# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy>=1.26", "pandas>=2.2", "scipy>=1.13", "scikit-learn>=1.6"]
# ///
import sys, types, numpy as np
raw_dir, out_dir = sys.argv[1], sys.argv[2]
sys.modules.setdefault("lightgbm", types.ModuleType("lightgbm"))
sys.argv = ["audit_models.py", raw_dir, out_dir, "none"]
import audit_models as A
from sklearn.linear_model import Ridge, Lasso
MK = {"ridge": lambda: Ridge(alpha=15), "lasso": lambda: Lasso(alpha=4e-4, max_iter=50000)}
plan = A.Cfg(skew="yj_robust", encode="all_ordinal", drop_sparse=False, blk_ratios=True, blk_scores=True,
             blk_qualxsize=True, blk_life=True, blk_saleflags=True, remod_fix=False, glq=False, lotfront="nbhd")
fixed = A.Cfg(skew="whitelist_log", encode="selective", drop_sparse=False, blk_ratios=True, blk_scores=True,
              blk_qualxsize=True, blk_life=False, blk_saleflags=False, remod_fix=True, glq=True, lotfront="global")
base = A.Cfg()
res = {}
for nm, cfg in [("base", base), ("plan", plan), ("fixed", fixed)]:
    X, cols, _ = A.linear_matrix(cfg)
    for m, mk in MK.items():
        sc = [A.score(A.cv(A.lin_fp(mk), X, seed=s)) for s in range(42, 47)]
        res[(nm, m)] = np.array([s["cv_clean"] for s in sc])
        full = np.mean([s["cv_full"] for s in sc])
        print(f"{nm:6s} {m:5s} p={X.shape[1]} cv_clean={res[(nm, m)].mean():.5f} cv_full={full:.5f}")
for m in MK:
    d1 = res[("fixed", m)] - res[("plan", m)]
    d2 = res[("fixed", m)] - res[("base", m)]
    print(f"{m}: fixed - plan = {d1.mean()*1e4:+.1f}e-4 (wins {(d1<0).sum()}/5) | fixed - base = {d2.mean()*1e4:+.1f}e-4 (wins {(d2<0).sum()}/5)")
