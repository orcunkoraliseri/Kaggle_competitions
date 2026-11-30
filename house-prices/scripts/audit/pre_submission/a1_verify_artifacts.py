"""Pre-submission audit A1: artifact + math consistency (checks 1-partial, 3, 6).

Read-only: never writes to reports/preds, experiment_log.csv or submissions/.
Run: .venv/Scripts/python.exe scripts/audit/pre_submission/a1_verify_artifacts.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
PREDS = ROOT / "reports" / "preds"
SUBS = ROOT / "submissions"

na_kw = dict(keep_default_na=False, na_values=["NA", ""])
train = pd.read_csv(RAW / "train.csv", **na_kw)
test = pd.read_csv(RAW / "test.csv", **na_kw)
sample = pd.read_csv(RAW / "sample_submission.csv")
y = np.log1p(train["SalePrice"].to_numpy(float))
ids = train["Id"].to_numpy(int)
tids = test["Id"].to_numpy(int)
clean = ~np.isin(ids, [1299, 524])
i1299, i524 = int(np.where(ids == 1299)[0][0]), int(np.where(ids == 524)[0][0])
i2550 = int(np.where(tids == 2550)[0][0])
FAIL: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e ** 2)))


# ---------------------------------------------------------------- folds.csv
print("=== folds.csv ===")
folds = pd.read_csv(ROOT / "reports" / "folds.csv")
check(np.array_equal(folds["Id"].to_numpy(), ids), "folds.csv Id order == train Id order")
ybins = pd.qcut(y, q=10, labels=False, duplicates="drop").astype(int)
check(np.array_equal(folds["y_bin"].to_numpy(), ybins), "y_bin == qcut(log1p(SalePrice),10)")
for s in (42, 100, 101, 102, 103, 104):
    f = folds[f"fold_s{s}"].to_numpy()
    sizes = np.bincount(f)
    # stratification: each fold gets 14-15 rows of each bin
    per = pd.crosstab(f, ybins).to_numpy()
    f1299, f524 = f[i1299], f[i524]
    print(f"  seed {s}: fold sizes {sizes.min()}-{sizes.max()}, per-bin {per.min()}-{per.max()}, "
          f"fold(1299)={f1299}, fold(524)={f524}")
    check(sizes.sum() == 1460 and len(sizes) == 10, f"seed {s}: 10 folds covering 1460 rows")
# disjointness of confirmation splits from tuning split (not identical partitions)
for s in (100, 101, 102, 103, 104):
    a, b = folds["fold_s42"].to_numpy(), folds[f"fold_s{s}"].to_numpy()
    same = pd.crosstab(a, b).to_numpy().max()
    check(same < 50, f"seed {s} partition differs from seed 42 (max fold overlap {same} rows of ~146)")

# ---------------------------------------------------------------- npz shapes / transforms
print("\n=== reports/preds/*.npz ===")
models = {}
for p in sorted(PREDS.glob("*.npz")):
    d = np.load(p, allow_pickle=False)
    o, t = d["oof_repeats"], d["test_repeats"]
    meta = json.loads(str(d["metadata"].item()))
    ok = (o.shape == (5, 1460) and t.shape == (5, 1459) and list(d["seeds"]) == [100, 101, 102, 103, 104]
          and np.allclose(d["oof_mean"], o.mean(0), atol=0, rtol=0) and np.allclose(d["test_mean"], t.mean(0), atol=0, rtol=0)
          and np.isfinite(o).all() and np.isfinite(t).all())
    # log-space sanity: values must look like log1p(price) (10..14), not raw prices
    in_log = 10.0 < o.min() and o.max() < 14.5 and 10.0 < t.min() and t.max() < 14.5
    print(f"  {p.stem:22s} oof{o.shape} test{t.shape} oof[min,max]=[{o.min():.3f},{o.max():.3f}] "
          f"test[min,max]=[{t.min():.3f},{t.max():.3f}] meta_keys={sorted(meta)}")
    check(ok and in_log, f"{p.stem}: shapes (5,1460)/(5,1459), seeds 100..104, means consistent, finite, log1p scale")
    models[p.stem] = dict(o=o, t=t, meta=meta)

# ---------------------------------------------------------------- recompute experiment_log metrics
print("\n=== experiment_log.csv recomputation (from saved OOF arrays) ===")
log = list(csv.DictReader(open(ROOT / "reports" / "experiment_log.csv", encoding="utf-8")))
latest = {}
for row in log:
    latest[row["run_name"]] = row  # last occurrence wins
name_map = {
    "baseline_lasso": "baseline_lasso", "baseline_xgb": "baseline_xgb", "baseline_lgbm": "baseline_lgbm",
    "linear_lasso": "linear_lasso", "linear_enet": "linear_enet", "svr_rbf": "svr_rbf", "xgb_tuned": "xgb_tuned",
    "lgbm_tuned": "lgbm_tuned", "diag_xgb_keep_all": "diag_xgb_keep_all", "diag_lgbm_keep_all": "diag_lgbm_keep_all",
    "blend_equal_weight": "final_blend_drop2",
}
rows_out = []
for run, npz in name_map.items():
    o, t = models[npz]["o"], models[npz]["t"]
    cc = np.array([rmse((o[r] - y)[clean]) for r in range(5)])
    cf = np.array([rmse(o[r] - y) for r in range(5)])
    e1299 = float(np.mean(o[:, i1299] - y[i1299]))
    e524 = float(np.mean(o[:, i524] - y[i524]))
    p2550 = float(np.expm1(t.mean(0)[i2550]))
    L = latest[run]
    logged = np.array([float(x) for x in L["cv_clean_repeats"].split(",")])
    match = (abs(cc.mean() - float(L["cv_clean_mean"])) < 1.5e-6 and np.allclose(cc, logged, atol=1.5e-6)
             and abs(cf.mean() - float(L["cv_full_mean"])) < 1.5e-6
             and abs(e1299 - float(L["err1299_mean"])) < 1e-4 and abs(e524 - float(L["err524_mean"])) < 1e-4
             and abs(p2550 - float(L["pred2550_usd"])) <= 1.0)
    rows_out.append((run, cc.mean(), float(L["cv_clean_mean"]), cf.mean(), float(L["cv_full_mean"]), p2550))
    print(f"  {run:20s} cv_clean recomputed={cc.mean():.6f} logged={L['cv_clean_mean']} | cv_full={cf.mean():.6f} "
          f"logged={L['cv_full_mean']} | err1299={e1299:+.4f} err524={e524:+.4f} | 2550=${p2550:,.0f}")
    check(match, f"{run}: recomputed cv_clean/cv_full/err/pred2550 match experiment_log")

# ---------------------------------------------------------------- final blend == equal log-space average
print("\n=== final_blend_drop2 == mean(linear_enet, svr_rbf, xgb_tuned) in log space ===")
fb = models["final_blend_drop2"]
eq_o = (models["linear_enet"]["o"] + models["svr_rbf"]["o"] + models["xgb_tuned"]["o"]) / 3.0
eq_t = (models["linear_enet"]["t"] + models["svr_rbf"]["t"] + models["xgb_tuned"]["t"]) / 3.0
print(f"  max|oof diff|={np.abs(fb['o'] - eq_o).max():.3e} max|test diff|={np.abs(fb['t'] - eq_t).max():.3e}")
print(f"  meta={fb['meta']}")
check(np.abs(fb["o"] - eq_o).max() < 1e-12 and np.abs(fb["t"] - eq_t).max() < 1e-12,
      "final_blend_drop2 is exactly the equal-weight log-space mean of enet/svr/xgb (per repeat)")
# Is it log-space (geometric in price) rather than price-space?
price_space = np.log1p((np.expm1(models["linear_enet"]["t"]) + np.expm1(models["svr_rbf"]["t"]) + np.expm1(models["xgb_tuned"]["t"])) / 3)
print(f"  (for contrast) max|log-space - price-space blend| on test = {np.abs(eq_t - price_space).max():.4f}")

# ---------------------------------------------------------------- submissions
print("\n=== submissions ===")
z_blend = fb["t"].mean(0)
z_tw = float(np.mean(y[np.isin(ids, [1299, 524])]))
twin_rows = train[(train.Neighborhood == "Edwards") & (train.SaleCondition == "Partial") & (train.GrLivArea > 4000)]
twin_rows_te = test[(test.Neighborhood == "Edwards") & (test.SaleCondition == "Partial") & (test.GrLivArea > 4000)]
check(sorted(twin_rows.Id) == [524, 1299] and list(twin_rows_te.Id) == [2550], "twin mask matches exactly {524,1299} / {2550}")
z_mid = 0.5 * (z_blend[i2550] + z_tw)
print(f"  z_twin={z_tw:.6f} -> ${np.expm1(z_tw):,.2f}; z_blend2550={z_blend[i2550]:.6f} -> ${np.expm1(z_blend[i2550]):,.2f}; "
      f"z_mid={z_mid:.6f} -> ${np.expm1(z_mid):,.2f}; gap={z_blend[i2550]-z_tw:.4f}")
subs = {}
for name in ("final_blend_twin", "final_blend_midpoint", "baseline_lasso"):
    s = pd.read_csv(SUBS / f"{name}.csv")
    subs[name] = s
    v = s["SalePrice"].to_numpy(float)
    check(list(s.columns) == ["Id", "SalePrice"] and s.shape == (1459, 2), f"{name}: columns/shape")
    check(np.array_equal(s["Id"].to_numpy(), sample["Id"].to_numpy()), f"{name}: Id order == sample_submission")
    check(bool(np.isfinite(v).all() and (v > 0).all()), f"{name}: no NaN/inf/non-positive")
    if name != "baseline_lasso":
        zs = np.log1p(v)
        non = np.arange(1459) != i2550
        md = np.abs(zs[non] - z_blend[non]).max()
        rel = np.abs(v[non] / np.expm1(z_blend[non]) - 1).max()
        print(f"  {name}: max|log diff| on 1,458 non-2550 rows = {md:.2e} (max rel price diff {rel:.2e}); 2550=${v[i2550]:,.2f}")
        check(md < 1e-12, f"{name}: matches final_blend_drop2 on all 1,458 non-2550 rows")
a, b = subs["final_blend_twin"]["SalePrice"].to_numpy(), subs["final_blend_midpoint"]["SalePrice"].to_numpy()
diff_ids = tids[a != b]
check(list(diff_ids) == [2550], f"twin vs midpoint differ only on Id 2550 (differing ids: {list(diff_ids)})")
check(abs(np.log1p(a[i2550]) - z_tw) < 1e-12, f"twin CSV 2550 == expm1(z_twin) = ${np.expm1(z_tw):,.0f}")
check(abs(np.log1p(b[i2550]) - z_mid) < 1e-12, f"midpoint CSV 2550 == expm1(z_mid) = ${np.expm1(z_mid):,.0f}")
# CSV float precision round-trip
print(f"  CSV round-trip precision: twin max|log1p(csv)-z| = {np.abs(np.log1p(a) - np.where(np.arange(1459)==i2550, z_tw, z_blend)).max():.2e}")

# ---------------------------------------------------------------- 2550 penalty math (decision record)
m = float(np.mean([rmse((fb["o"][r] - y)[clean]) for r in range(5)]))
gap = abs(z_blend[i2550] - z_tw)
f = lambda e, n=1459: np.sqrt(((n - 1) * m * m + e * e) / n)
print(f"\n=== Id 2550 leverage (base cv_clean {m:.5f}) ===")
for n in (1459, 730):
    print(f"  n={n}: miss by full gap {gap:.3f} -> +{f(gap, n)-m:.5f}; miss by half gap -> +{f(gap/2, n)-m:.5f}")

print("\nFAILURES:", FAIL if FAIL else "none")
