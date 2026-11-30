# Pre-Registered `Id 2550` Decision Record & Residual Audit

**Generated:** 2026-11-28 12:21:52  
**Final Blend (`equal_weight`):** `linear_enet, svr_rbf, xgb_tuned` (weights: `{"linear_enet": 0.3333, "svr_rbf": 0.3333, "xgb_tuned": 0.3333}`)  
**Confirmation CV (`5x10`, seeds `100..104`, `drop2`):**
- `cv_clean` (1,458 non-outlier rows): **0.10501 +/- 0.00047** (best single `svr_rbf`: `0.10872`, paired delta `-37.1e-4`, wins `5/5`)
- `cv_full` (all 1,460 rows, no twin rule): `0.11884`
- `cv_full` (all 1,460 rows, fold-safe twin rule): `0.10508` (`cv_clean` identical at `0.10501`)
- Nested-CV NNLS sanity check: `0.10525` (delta vs equal: `+2.4e-4`, wins `0/5`) -> **KEPT EQUAL WEIGHTS**

---

## 1. Profile of Test `Id 2550` vs. Train Twins (`Id 1299`, `Id 524`)

The deterministic rule `Neighborhood == "Edwards" & SaleCondition == "Partial" & GrLivArea > 4000` matches **exactly three rows** across the entire 2,919-row Ames dataset:
- **Train `Id 524`:** `GrLivArea = 4676`, `OverallQual = 10`, `SaleCondition = Partial`, `SalePrice = $184,750` (`log1p = 12.1268`)
- **Train `Id 1299`:** `GrLivArea = 5642`, `OverallQual = 10`, `SaleCondition = Partial`, `SalePrice = $160,000` (`log1p = 11.9829`)
- **Test `Id 2550`:** `GrLivArea = 5095`, `OverallQual = 10`, `SaleCondition = Partial`, `SalePrice = ?`
- **Twin-rule mean (`n = 2`):** `z_twin = 12.0548` (**$171,930**)

> **Caveat (`n = 2`):** Only two training observations define the twin mean. While the original De Cock (2011) dataset documentation explicitly identifies these three partial-sale Edwards homes as a distinct outlier cluster and `keep_all` GBDTs independently predict much lower prices for `Id 2550`, a two-point regime estimate carries genuine uncertainty. For that reason, we pre-register **both** final Kaggle submission slots below rather than betting everything on one extreme or probing the public leaderboard.

## 2. Model Predictions on `Id 2550`

| Model | Training Policy | cv_clean (5x10) | Id 2550 Pred ($) | Id 2550 log1p |
|:---|:---|---:|---:|---:|
| `linear_lasso` | `drop2` | 0.10927 | $869,895 | 13.6761 |
| `linear_enet` | `drop2` | 0.10926 | $869,638 | 13.6758 |
| `svr_rbf` | `drop2` | 0.10872 | $1,058,023 | 13.8719 |
| `xgb_tuned` | `drop2` | 0.10986 | $549,537 | 13.2168 |
| `lgbm_tuned` | `drop2` | 0.11276 | $557,263 | 13.2308 |
| `diag_xgb_keep_all` | `keep_all` (diag) | 0.11129 | $253,845 | 12.4445 |
| `diag_lgbm_keep_all` | `keep_all` (diag) | 0.11440 | $289,189 | 12.5748 |

- **`drop2` blend prediction:** `z_blend = 13.5882` (**$796,667**)
- **Twin-rule prediction:** `z_twin = 12.0548` (**$171,930**)
- **`xgb_tuned` market prediction (`drop2`):** `z_market = 13.2168` (**$549,537**)
- **Log-midpoint hedge:** `z_mid = 12.8215` (**$370,096**)
- **Log gap (`|z_blend - z_twin|`):** `1.5333`
- **Single-submission RMSLE leverage (`LB MSE ~ (1458 * 0.10501^2 + err2550^2) / 1459`):**
  - If true price equals predicted value (`err = 0`): `0.10501`
  - Unhedged worst-case miss (`err = 1.533`): `0.11239` (**+0.00738** RMSLE penalty)
  - Log-midpoint worst-case miss (`err = 0.767`): `0.10688` (**+0.00187** RMSLE penalty)
- **Best-of-two worst-case RMSLE penalty `(Twin, Slot B)` vs single-submission midpoint (`n = 1,459`):**
  - **`final_blend_market.csv` (`$549,537`):** `+10.6e-4` over `[twin, blend]`, `+13.6e-4` over `[twin, svr_rbf]`
  - **`final_blend_midpoint.csv` (`$370,096`):** `+18.7e-4` over `[twin, blend]`, `+35.1e-4` over `[twin, svr_rbf]`

## 3. Pre-Registered Final Submissions (Slots A & B + Fallback)

1. **Slot A (`submissions/final_blend_twin.csv`):** `drop2` blend on all normal rows + twin rule (**$171,930**) on `Id 2550` (GO as is).
   - Log-space stats: mean `12.0129` (train `12.0241`), std `0.3938` (train `0.3993`), p01 `11.083`, median `11.965`, p99 `13.005`.
   - Top-5 test predictions: `[(1975, 578869), (2683, 532191), (2629, 519898), (1664, 517016), (2264, 502853)]`
2. **Slot B (`submissions/final_blend_market.csv`):** `drop2` blend on all normal rows + `xgb_tuned` `drop2` market value (**$549,537**) on `Id 2550` — recommended second submission under Kaggle's rolling leaderboard (scored on 100% of test data, best score counts) and standard best-of-two final selection.
   - Log-space stats: mean `12.0137` (train `12.0241`), std `0.3951` (train `0.3993`), p01 `11.083`, median `11.965`, p99 `13.012`.
   - Top-5 test predictions: `[(1975, 578869), (2550, 549537), (2683, 532191), (2629, 519898), (1664, 517016)]`
3. **Fallback (`submissions/final_blend_midpoint.csv`):** `drop2` blend on all normal rows + log-midpoint hedge (**$370,096**) on `Id 2550` — retained unchanged for single-submission-only scoring.
   - Log-space stats: mean `12.0135` (train `12.0241`), std `0.3944` (train `0.3993`), p01 `11.083`, median `11.965`, p99 `13.005`.
   - Top-5 test predictions: `[(1975, 578869), (2683, 532191), (2629, 519898), (1664, 517016), (2264, 502853)]`

---

## 4. Pairwise OOF Residual Correlation (1,458 Clean Rows)

```text
              linear_lasso  linear_enet  svr_rbf  xgb_tuned  lgbm_tuned
linear_lasso        1.0000       1.0000   0.9203     0.8781      0.8613
linear_enet         1.0000       1.0000   0.9204     0.8781      0.8612
svr_rbf             0.9203       0.9204   1.0000     0.8844      0.8790
xgb_tuned           0.8781       0.8781   0.8844     1.0000      0.9739
lgbm_tuned          0.8613       0.8612   0.8790     0.9739      1.0000
```

---

## 5. Top 15 Largest OOF Errors on Clean Rows (`1,458` rows)

| Id | Actual ($) | Pred ($) | Signed Log Err | Neighborhood | SaleCondition | GrLivArea | OverallQual | LotArea |
|---:|---:|---:|---:|:---|:---|---:|---:|---:|
| 31 | $40,000 | $84,626 | +0.749 | IDOTRR | Normal | 1317 | 4 | 8500 |
| 633 | $82,500 | $174,332 | +0.748 | NWAmes | Family | 1411 | 7 | 11900 |
| 463 | $62,383 | $122,998 | +0.679 | Sawyer | Normal | 864 | 5 | 8281 |
| 1325 | $147,000 | $288,567 | +0.674 | Somerst | Partial | 1795 | 8 | 9986 |
| 969 | $37,900 | $70,478 | +0.620 | OldTown | Abnorml | 968 | 3 | 5925 |
| 496 | $34,900 | $62,775 | +0.587 | IDOTRR | Abnorml | 720 | 4 | 7879 |
| 589 | $143,000 | $252,541 | +0.569 | ClearCr | Partial | 1473 | 5 | 25095 |
| 411 | $60,000 | $100,939 | +0.520 | Edwards | Abnorml | 1276 | 5 | 9571 |
| 1454 | $84,500 | $133,476 | +0.457 | Mitchel | Abnorml | 1140 | 5 | 17217 |
| 971 | $135,000 | $85,771 | -0.454 | NAmes | Abnorml | 1192 | 4 | 10800 |
| 1433 | $64,500 | $101,268 | +0.451 | OldTown | Normal | 968 | 4 | 10800 |
| 689 | $392,000 | $250,393 | -0.448 | StoneBr | Partial | 1419 | 8 | 8089 |
| 89 | $85,000 | $54,869 | -0.438 | IDOTRR | Abnorml | 1526 | 3 | 8470 |
| 917 | $35,311 | $54,606 | +0.436 | IDOTRR | Abnorml | 480 | 2 | 9000 |
| 813 | $55,993 | $83,624 | +0.401 | IDOTRR | Alloca | 1044 | 5 | 8712 |

---

## 6. Flagged Test Edge-Case Row Audit (`12` rows, no blanket auto-clipping)

| Id | Sub A Twin ($) | Sub B Market ($) | Fallback Mid ($) | Blend drop2 ($) | Neighborhood | SaleCondition | GrLivArea | OverallQual | Notes |
|---:|---:|---:|---:|---:|:---|:---|---:|---:|:---|
| 2550 | $171,930 | $549,537 | $370,096 | $796,667 | Edwards | Partial | 5095 | 10 | Giant Edwards Partial twin (GrLivArea=5095) |
| 2593 | $241,748 | $241,748 | $241,748 | $241,748 | Timber | Partial | 1564 | 8 | GarageYrBlt typo 2207 -> 2007 |
| 2577 | $160,132 | $160,132 | $160,132 | $160,132 | IDOTRR | Alloca | 1828 | 5 | Detchd garage missing Cars/Area -> 2/400 |
| 2127 | $160,667 | $160,667 | $160,667 | $160,667 | OldTown | Normal | 1984 | 6 | Partial-NA garage/bsmt edge case |
| 2189 | $292,107 | $292,107 | $292,107 | $292,107 | Edwards | Normal | 3820 | 5 | Large GrLivArea / partial-NA check |
| 1829 | $120,041 | $120,041 | $120,041 | $120,041 | BrkSide | Normal | 1072 | 5 | GarageCars = 5 (exceeds train max) |
| 2072 | $136,503 | $136,503 | $136,503 | $136,503 | OldTown | Normal | 1436 | 5 | GarageArea = 1,488 (exceeds train max) |
| 2607 | $203,052 | $203,052 | $203,052 | $203,052 | Mitchel | Normal | 1356 | 6 | Edge profile |
| 2504 | $190,702 | $190,702 | $190,702 | $190,702 | SawyerW | Normal | 1822 | 6 | Edge profile |
| 1786 | $138,160 | $138,160 | $138,160 | $138,160 | OldTown | Normal | 2377 | 4 | Edge profile |
| 2711 | $303,798 | $303,798 | $303,798 | $303,798 | Veenker | Normal | 2646 | 7 | Edge profile |
| 2819 | $164,956 | $164,956 | $164,956 | $164,956 | ClearCr | Normal | 1700 | 7 | Unseen MSSubClass 150 -> 160 |
