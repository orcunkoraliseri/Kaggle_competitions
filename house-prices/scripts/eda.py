# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2",
#   "scipy>=1.13",
#   "scikit-learn>=1.5",
# ]
# ///
"""Reproducible exploratory data analysis for Kaggle House Prices.

Reads raw competition files from data/raw/, performs schema, target, missingness,
categorical, numeric, anomaly, association, collinearity, and train/test shift audits,
and writes reports/eda_summary.json and reports/eda_summary.txt.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
REPORTS_DIR = BASE_DIR / "reports"

# Columns where data_description.txt explicitly defines NA = feature absent.
# Note: GarageYrBlt is numeric (absent when GarageType == NA); MasVnrType uses
# literal "None" for absent masonry veneer while literal "NA" is genuine missingness.
STRUCTURAL_NA_CATEGORICALS: dict[str, str] = {
    "Alley": "No alley access",
    "BsmtQual": "No Basement",
    "BsmtCond": "No Basement",
    "BsmtExposure": "No Basement",
    "BsmtFinType1": "No Basement",
    "BsmtFinType2": "No Basement",
    "FireplaceQu": "No Fireplace",
    "GarageType": "No Garage",
    "GarageFinish": "No Garage",
    "GarageQual": "No Garage",
    "GarageCond": "No Garage",
    "PoolQC": "No Pool",
    "Fence": "No Fence",
    "MiscFeature": "None (no misc feature)",
}

STRUCTURAL_NA_NUMERICS: dict[str, str] = {
    "GarageYrBlt": "No Garage when GarageType == NA",
}

# Exact ordinal mappings extracted from data_description.txt (lowest -> highest).
ORDINAL_MAPPINGS: dict[str, dict[str, int]] = {
    "LotShape": {"IR3": 1, "IR2": 2, "IR1": 3, "Reg": 4},
    "Utilities": {"ELO": 1, "NoSeWa": 2, "NoSewr": 3, "AllPub": 4},
    "LandSlope": {"Sev": 1, "Mod": 2, "Gtl": 3},
    "ExterQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "ExterCond": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtQual": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtCond": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtExposure": {"NA": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {
        "NA": 0,
        "Unf": 1,
        "LwQ": 2,
        "Rec": 3,
        "BLQ": 4,
        "ALQ": 5,
        "GLQ": 6,
    },
    "BsmtFinType2": {
        "NA": 0,
        "Unf": 1,
        "LwQ": 2,
        "Rec": 3,
        "BLQ": 4,
        "ALQ": 5,
        "GLQ": 6,
    },
    "HeatingQC": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "KitchenQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "Functional": {
        "Sal": 1,
        "Sev": 2,
        "Maj2": 3,
        "Maj1": 4,
        "Mod": 5,
        "Min2": 6,
        "Min1": 7,
        "Typ": 8,
    },
    "FireplaceQu": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "GarageFinish": {"NA": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "GarageQual": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "GarageCond": {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "PavedDrive": {"N": 1, "P": 2, "Y": 3},
    "PoolQC": {"NA": 0, "Fa": 1, "TA": 2, "Gd": 3, "Ex": 4},
    "Fence": {"NA": 0, "MnWw": 1, "GdWo": 2, "MnPrv": 3, "GdPrv": 4},
}

NUMERIC_CODE_CATEGORICALS = ["MSSubClass", "MoSold", "YrSold"]
NUMERIC_ORDINALS = ["OverallQual", "OverallCond"]


def load_raw_csv(path: Path) -> pd.DataFrame:
    """Read CSV preserving literal 'None' and 'NA' strings without silent coercion."""
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def to_typed_frame(raw_df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Convert raw string DataFrame into typed numeric + string categorical frame.

    Only literal 'NA' or '' is converted to NaN; literal 'None' (e.g., MasVnrType)
    remains the valid category string 'None'.
    """
    df = raw_df.copy()
    for col in df.columns:
        if col in numeric_cols:
            df[col] = pd.to_numeric(df[col].replace({"NA": np.nan, "": np.nan}), errors="raise")
        else:
            df[col] = df[col].replace({"NA": np.nan, "": np.nan})
    return df


def parse_data_description(path: Path) -> dict[str, dict[str, str]]:
    """Extract feature names and documented categorical code mappings from data_description.txt."""
    text = path.read_text(encoding="utf-8", errors="replace")
    features: dict[str, dict[str, str]] = {}
    current_feat: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if not raw_line[0].isspace() and ":" in line:
            feat_name = line.split(":", 1)[0].strip()
            current_feat = feat_name
            features[current_feat] = {}
        elif current_feat is not None and raw_line[0].isspace():
            m = re.match(r"^\s+([^\t]+?)\t+(.*)$", raw_line)
            if m:
                code = m.group(1).strip()
                desc = m.group(2).strip()
                features[current_feat][code] = desc
    return features


def audit_files() -> dict[str, Any]:
    """Record file sizes, line counts, and header columns for all 4 raw files."""
    files = {}
    for name in ["train.csv", "test.csv", "data_description.txt", "sample_submission.csv"]:
        p = RAW_DIR / name
        content = p.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines()
        info: dict[str, Any] = {
            "exists": p.exists(),
            "bytes": p.stat().st_size,
            "line_count": len(lines),
        }
        if name.endswith(".csv"):
            cols = lines[0].split(",")
            info["column_count"] = len(cols)
            info["columns"] = cols
        files[name] = info
    return files


def audit_sample_submission(sub: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Verify submission schema, ID alignment, and value ranges."""
    id_col, target_col = sub.columns.tolist()
    preds = sub[target_col]
    return {
        "columns": sub.columns.tolist(),
        "id_column": id_col,
        "target_column": target_col,
        "row_count": int(len(sub)),
        "id_min": int(sub[id_col].min()),
        "id_max": int(sub[id_col].max()),
        "ids_unique": bool(sub[id_col].is_unique),
        "exact_id_match_with_test": bool(sub[id_col].equals(test_df["Id"])),
        "missing_predictions": int(preds.isna().sum()),
        "min_pred": float(preds.min()),
        "max_pred": float(preds.max()),
        "mean_pred": float(preds.mean()),
        "median_pred": float(preds.median()),
        "std_pred": float(preds.std()),
        "all_positive": bool((preds > 0).all()),
        "dtype_id": str(sub[id_col].dtype),
        "dtype_target": str(preds.dtype),
    }


def audit_target_and_outliers(train_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize raw and log1p/log target distributions and inspect outliers/leverage points."""
    y = train_df["SalePrice"].astype(float)
    y_log1p = np.log1p(y)
    y_log = np.log(y)

    qs = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]

    def dist_stats(s: pd.Series) -> dict[str, Any]:
        return {
            "count": int(s.count()),
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std(ddof=1)),
            "skewness": float(stats.skew(s, bias=False)),
            "excess_kurtosis": float(stats.kurtosis(s, fisher=True, bias=False)),
            "quantiles": {f"p{int(q*100):02d}": float(s.quantile(q)) for q in qs},
        }

    # Check exact difference between log(y) and log1p(y) on SalePrice scale.
    max_abs_log_diff = float(np.max(np.abs(y_log1p - y_log)))

    # Inspect extreme GrLivArea (> 4000 SF) rows (classic Ames outliers)
    large_grliv = train_df[train_df["GrLivArea"] > 4000][
        [
            "Id",
            "SalePrice",
            "GrLivArea",
            "TotalBsmtSF",
            "LotArea",
            "OverallQual",
            "YearBuilt",
            "Neighborhood",
            "SaleCondition",
        ]
    ].sort_values("GrLivArea", ascending=False)

    # Fit a simple OLS diagnostic on key size/quality features to detect high-leverage / high-residual points
    diag_cols = ["OverallQual", "GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt", "LotArea"]
    X = train_df[diag_cols].copy()
    X["GrLivArea"] = np.log1p(X["GrLivArea"])
    X["TotalBsmtSF"] = np.log1p(X["TotalBsmtSF"])
    X["LotArea"] = np.log1p(X["LotArea"])
    X_mat = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(X_mat, y_log1p.to_numpy(), rcond=None)
    y_hat = X_mat @ beta
    resid = y_log1p.to_numpy() - y_hat
    p_dim = X_mat.shape[1]
    n = len(X_mat)
    mse = float(np.sum(resid**2) / (n - p_dim))
    hat_diag = np.einsum("ij,jk,ik->i", X_mat, np.linalg.inv(X_mat.T @ X_mat), X_mat)
    std_resid = resid / np.sqrt(mse * (1.0 - hat_diag))
    cooks_d = (resid**2 / (p_dim * mse)) * (hat_diag / (1.0 - hat_diag) ** 2)

    diag_df = pd.DataFrame(
        {
            "Id": train_df["Id"],
            "SalePrice": train_df["SalePrice"],
            "GrLivArea": train_df["GrLivArea"],
            "TotalBsmtSF": train_df["TotalBsmtSF"],
            "LotArea": train_df["LotArea"],
            "OverallQual": train_df["OverallQual"],
            "SaleCondition": train_df["SaleCondition"],
            "log_resid": resid,
            "std_resid": std_resid,
            "leverage": hat_diag,
            "cooks_d": cooks_d,
        }
    )

    top_cooks = diag_df.sort_values("cooks_d", ascending=False).head(15)
    top_abs_resid = diag_df.reindex(diag_df["std_resid"].abs().sort_values(ascending=False).index).head(15)
    lowest_prices = train_df.nsmallest(8, "SalePrice")[
        ["Id", "SalePrice", "GrLivArea", "OverallQual", "YearBuilt", "Neighborhood", "SaleCondition"]
    ]
    highest_prices = train_df.nlargest(8, "SalePrice")[
        ["Id", "SalePrice", "GrLivArea", "OverallQual", "YearBuilt", "Neighborhood", "SaleCondition"]
    ]
    largest_lots = train_df.nlargest(5, "LotArea")[
        ["Id", "SalePrice", "LotArea", "GrLivArea", "OverallQual", "Neighborhood"]
    ]

    return {
        "raw_SalePrice": dist_stats(y),
        "log1p_SalePrice": dist_stats(y_log1p),
        "log_SalePrice": dist_stats(y_log),
        "max_abs_diff_log1p_vs_log": max_abs_log_diff,
        "large_grlivarea_gt_4000": large_grliv.to_dict(orient="records"),
        "top_15_cooks_distance": top_cooks.round(5).to_dict(orient="records"),
        "top_15_abs_std_residuals": top_abs_resid.round(5).to_dict(orient="records"),
        "lowest_8_sale_prices": lowest_prices.to_dict(orient="records"),
        "highest_8_sale_prices": highest_prices.to_dict(orient="records"),
        "largest_5_lot_areas": largest_lots.to_dict(orient="records"),
    }


def audit_test_extremes_and_key_missing_rows(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Inspect test extreme GrLivArea rows and exact context of sparse genuine missing rows."""
    test_large = test_df[test_df["GrLivArea"] > 4000][
        [
            "Id",
            "GrLivArea",
            "TotalBsmtSF",
            "LotArea",
            "OverallQual",
            "YearBuilt",
            "Neighborhood",
            "SaleCondition",
            "MiscFeature",
            "MiscVal",
        ]
    ].sort_values("GrLivArea", ascending=False)

    garage_edge_test = test_df[test_df["Id"].isin([2127, 2577])][
        ["Id", "GarageType", "GarageYrBlt", "GarageFinish", "GarageCars", "GarageArea", "GarageQual", "GarageCond"]
    ]
    mszoning_na_test = test_df[test_df["MSZoning"].isna()][["Id", "MSSubClass", "Neighborhood", "LotArea", "BldgType"]]
    elec_na_train = train_df[train_df["Electrical"].isna()][["Id", "YearBuilt", "Neighborhood", "OverallQual", "SalePrice"]]
    test_singletons = {}
    for col in ["Utilities", "Functional", "Exterior1st", "Exterior2nd", "KitchenQual", "SaleType"]:
        test_singletons[col] = test_df.loc[test_df[col].isna(), "Id"].tolist()

    return {
        "test_large_grlivarea_gt_4000": test_large.to_dict(orient="records"),
        "test_garage_partial_na_rows": garage_edge_test.to_dict(orient="records"),
        "test_mszoning_na_rows": mszoning_na_test.to_dict(orient="records"),
        "train_electrical_na_rows": elec_na_train.to_dict(orient="records"),
        "test_sparse_genuine_na_ids": test_singletons,
    }


def classify_missingness_rowwise(
    df: pd.DataFrame, raw_df: pd.DataFrame, split_name: str
) -> dict[str, Any]:
    """Audit raw 'NA' vs literal 'None', structural vs genuine missingness, and cross-field partial NAs."""
    n = len(df)
    per_column: list[dict[str, Any]] = []

    bsmt_cat_cols = ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]
    garage_cat_cols = ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]

    # Determine rows that truly have no basement / no garage / no pool / no fireplace / no masonry
    has_basement = df["TotalBsmtSF"].fillna(0) > 0
    has_garage_type = df["GarageType"].notna()
    has_garage_size = (df["GarageArea"].fillna(0) > 0) | (df["GarageCars"].fillna(0) > 0)
    has_pool = df["PoolArea"].fillna(0) > 0
    has_fireplace = df["Fireplaces"].fillna(0) > 0

    for col in df.columns:
        if col in ("Id", "SalePrice"):
            continue
        raw_na_count = int((raw_df[col] == "NA").sum())
        raw_blank_count = int((raw_df[col] == "").sum())
        raw_none_count = int((raw_df[col] == "None").sum())
        total_na = int(df[col].isna().sum())
        if total_na == 0 and raw_none_count == 0:
            continue

        structural_count = 0
        genuine_count = total_na
        classification = "true_missing"
        note = ""

        if col in bsmt_cat_cols:
            # NA is structural if TotalBsmtSF == 0 (or all bsmt cols NA and TotalBsmtSF is NA/0)
            is_na = df[col].isna()
            struct_mask = is_na & (~has_basement)
            gen_mask = is_na & has_basement
            structural_count = int(struct_mask.sum())
            genuine_count = int(gen_mask.sum())
            classification = "structural_NA" if genuine_count == 0 else "mixed_structural_and_true"
            if genuine_count > 0:
                note = f"Ids with TotalBsmtSF>0 but {col}==NA: {df.loc[gen_mask, 'Id'].tolist()}"
        elif col in garage_cat_cols or col == "GarageYrBlt":
            is_na = df[col].isna()
            if col == "GarageType":
                struct_mask = is_na & (~has_garage_size)
                gen_mask = is_na & has_garage_size
            else:
                struct_mask = is_na & (~has_garage_type) & (~has_garage_size)
                gen_mask = is_na & (has_garage_type | has_garage_size)
            structural_count = int(struct_mask.sum())
            genuine_count = int(gen_mask.sum())
            classification = "structural_NA" if genuine_count == 0 else "mixed_structural_and_true"
            if genuine_count > 0:
                note = f"Ids with Garage present but {col}==NA: {df.loc[gen_mask, 'Id'].tolist()}"
        elif col == "PoolQC":
            is_na = df[col].isna()
            struct_mask = is_na & (~has_pool)
            gen_mask = is_na & has_pool
            structural_count = int(struct_mask.sum())
            genuine_count = int(gen_mask.sum())
            classification = "structural_NA" if genuine_count == 0 else "mixed_structural_and_true"
            if genuine_count > 0:
                note = f"Ids with PoolArea>0 but PoolQC==NA: {df.loc[gen_mask, 'Id'].tolist()}"
        elif col == "FireplaceQu":
            is_na = df[col].isna()
            struct_mask = is_na & (~has_fireplace)
            gen_mask = is_na & has_fireplace
            structural_count = int(struct_mask.sum())
            genuine_count = int(gen_mask.sum())
            classification = "structural_NA" if genuine_count == 0 else "mixed_structural_and_true"
        elif col in ("Alley", "Fence", "MiscFeature"):
            structural_count = total_na
            genuine_count = 0
            classification = "structural_NA"
            if col == "MiscFeature":
                misc_val_pos = df[col].isna() & (df["MiscVal"].fillna(0) > 0)
                if misc_val_pos.any():
                    structural_count = int((df[col].isna() & ~misc_val_pos).sum())
                    genuine_count = int(misc_val_pos.sum())
                    classification = "mixed_structural_and_true"
                    note = f"Ids with MiscVal>0 but MiscFeature==NA: {df.loc[misc_val_pos, 'Id'].tolist()}"
        elif col == "MasVnrType":
            note = f"Literal 'None' rows={raw_none_count} (pandas default read_csv wrongly coerces these to NaN!)"
            classification = "true_missing_with_literal_None_trap"
        elif col in ("BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath"):
            # Missing in test when basement is absent
            is_na = df[col].isna()
            struct_mask = is_na & df["BsmtQual"].isna() & df["BsmtCond"].isna()
            structural_count = int(struct_mask.sum())
            genuine_count = int((is_na & ~struct_mask).sum())
            classification = "structural_numeric_NA" if genuine_count == 0 else "true_missing"
            note = f"Ids: {df.loc[is_na, 'Id'].tolist()}"
        elif col in ("GarageCars", "GarageArea"):
            is_na = df[col].isna()
            structural_count = 0
            genuine_count = total_na
            classification = "true_missing"
            note = f"Ids: {df.loc[is_na, 'Id'].tolist()} (GarageType={df.loc[is_na, 'GarageType'].tolist()})"

        per_column.append(
            {
                "column": col,
                "total_na": total_na,
                "pct_na": round(100.0 * total_na / n, 3),
                "raw_NA_token": raw_na_count,
                "raw_blank_token": raw_blank_count,
                "raw_None_token": raw_none_count,
                "structural_na": structural_count,
                "genuine_missing": genuine_count,
                "classification": classification,
                "note": note,
            }
        )

    per_column.sort(key=lambda r: (-r["total_na"], r["column"]))
    return {"split": split_name, "rows": n, "columns_with_na_or_None": per_column}


def audit_categoricals(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_cols: list[str],
    doc_codes: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Audit cardinality, rare levels, unseen test levels, near-zero-variance, and doc mismatches."""
    results = []
    unseen_in_train = []
    near_zero_variance = []
    doc_mismatches = []

    for col in cat_cols:
        tr = train_df[col].fillna("NA" if col in STRUCTURAL_NA_CATEGORICALS else "__MISSING__").astype(str)
        te = test_df[col].fillna("NA" if col in STRUCTURAL_NA_CATEGORICALS else "__MISSING__").astype(str)

        tr_vc = tr.value_counts()
        te_vc = te.value_counts()

        tr_levels = set(tr_vc.index) - {"__MISSING__"}
        te_levels = set(te_vc.index) - {"__MISSING__"}

        test_only = sorted(te_levels - tr_levels)
        train_only = sorted(tr_levels - te_levels)
        rare_train = {k: int(v) for k, v in tr_vc.items() if k != "__MISSING__" and v < 5}

        top_val = tr_vc.index[0]
        top_pct_train = float(100.0 * tr_vc.iloc[0] / len(tr))
        top_pct_test = float(100.0 * te_vc.get(top_val, 0) / len(te))

        if test_only:
            unseen_in_train.append(
                {
                    "column": col,
                    "test_only_levels": {lvl: int(te_vc[lvl]) for lvl in test_only},
                }
            )
        if top_pct_train >= 95.0:
            near_zero_variance.append(
                {
                    "column": col,
                    "dominant_value": top_val,
                    "train_pct": round(top_pct_train, 3),
                    "test_pct": round(top_pct_test, 3),
                }
            )

        # Check documented codes vs observed codes
        if col in doc_codes and doc_codes[col]:
            doc_set = set(doc_codes[col].keys())
            observed_all = (tr_levels | te_levels)
            in_data_not_doc = sorted(observed_all - doc_set)
            in_doc_not_data = sorted(doc_set - observed_all)
            if in_data_not_doc or in_doc_not_data:
                doc_mismatches.append(
                    {
                        "column": col,
                        "in_csv_not_description": in_data_not_doc,
                        "in_description_not_csv": in_doc_not_data,
                    }
                )

        results.append(
            {
                "column": col,
                "train_cardinality": int(len(tr_levels)),
                "test_cardinality": int(len(te_levels)),
                "dominant_value_train": top_val,
                "dominant_pct_train": round(top_pct_train, 2),
                "dominant_pct_test": round(top_pct_test, 2),
                "rare_levels_lt5_train": rare_train,
                "test_only_levels": test_only,
                "train_only_levels": train_only,
            }
        )

    return {
        "per_column": results,
        "unseen_in_train": unseen_in_train,
        "near_zero_variance_ge95pct": near_zero_variance,
        "data_description_code_mismatches": doc_mismatches,
    }


def audit_numerics_and_anomalies(
    train_df: pd.DataFrame, test_df: pd.DataFrame, numeric_cols: list[str]
) -> dict[str, Any]:
    """Audit zero-inflation, skewness, ranges, and domain/temporal/accounting anomalies."""
    per_col = []
    for col in numeric_cols:
        if col in ("Id", "SalePrice"):
            continue
        tr = train_df[col].dropna()
        te = test_df[col].dropna()
        per_col.append(
            {
                "column": col,
                "train_min": float(tr.min()),
                "train_max": float(tr.max()),
                "test_min": float(te.min()),
                "test_max": float(te.max()),
                "train_median": float(tr.median()),
                "test_median": float(te.median()),
                "train_zero_pct": round(float(100.0 * (tr == 0).mean()), 2),
                "test_zero_pct": round(float(100.0 * (te == 0).mean()), 2),
                "train_negative_count": int((tr < 0).sum()),
                "test_negative_count": int((te < 0).sum()),
                "train_skew": round(float(stats.skew(tr, bias=False)), 3),
                "test_skew": round(float(stats.skew(te, bias=False)), 3),
                "train_kurtosis": round(float(stats.kurtosis(tr, fisher=True, bias=False)), 3),
            }
        )

    def check_anomalies(df: pd.DataFrame, split: str) -> dict[str, Any]:
        anomalies: dict[str, Any] = {}

        def record(name: str, mask: pd.Series, cols: list[str]) -> None:
            sub = df.loc[mask, ["Id"] + cols]
            anomalies[name] = {
                "count": int(len(sub)),
                "examples": sub.head(10).to_dict(orient="records"),
            }

        record("year_remod_lt_year_built", df["YearRemodAdd"] < df["YearBuilt"], ["YearBuilt", "YearRemodAdd", "YrSold"])
        record("yr_sold_lt_year_built", df["YrSold"] < df["YearBuilt"], ["YearBuilt", "YearRemodAdd", "YrSold"])
        record("yr_sold_lt_year_remod", df["YrSold"] < df["YearRemodAdd"], ["YearBuilt", "YearRemodAdd", "YrSold"])
        record("garage_yr_gt_2010", df["GarageYrBlt"] > 2010, ["YearBuilt", "GarageYrBlt", "YrSold"])
        record("garage_yr_gt_yr_sold", df["GarageYrBlt"] > df["YrSold"], ["YearBuilt", "GarageYrBlt", "YrSold"])
        record("garage_yr_lt_year_built", df["GarageYrBlt"] < df["YearBuilt"], ["YearBuilt", "GarageYrBlt", "GarageType"])

        bsmt_sum = df["BsmtFinSF1"].fillna(0) + df["BsmtFinSF2"].fillna(0) + df["BsmtUnfSF"].fillna(0)
        record(
            "total_bsmt_sf_mismatch",
            df["TotalBsmtSF"].notna() & (df["TotalBsmtSF"] != bsmt_sum),
            ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF"],
        )

        grliv_sum = df["1stFlrSF"] + df["2ndFlrSF"] + df["LowQualFinSF"]
        record(
            "gr_liv_area_mismatch",
            df["GrLivArea"] != grliv_sum,
            ["1stFlrSF", "2ndFlrSF", "LowQualFinSF", "GrLivArea"],
        )

        record(
            "pool_area_pos_but_poolqc_na",
            (df["PoolArea"] > 0) & df["PoolQC"].isna(),
            ["PoolArea", "PoolQC"],
        )
        record(
            "pool_area_zero_but_poolqc_present",
            (df["PoolArea"] == 0) & df["PoolQC"].notna(),
            ["PoolArea", "PoolQC"],
        )
        record(
            "masvnr_area_pos_but_type_none_or_na",
            (df["MasVnrArea"].fillna(0) > 0) & (df["MasVnrType"].isin(["None"]) | df["MasVnrType"].isna()),
            ["MasVnrType", "MasVnrArea"],
        )
        record(
            "masvnr_area_zero_but_type_present",
            (df["MasVnrArea"].fillna(0) == 0) & df["MasVnrType"].notna() & (df["MasVnrType"] != "None"),
            ["MasVnrType", "MasVnrArea"],
        )
        record(
            "garage_type_present_but_area_zero_or_na",
            df["GarageType"].notna() & (df["GarageArea"].isna() | (df["GarageArea"] == 0)),
            ["GarageType", "GarageYrBlt", "GarageFinish", "GarageCars", "GarageArea", "GarageQual", "GarageCond"],
        )
        record(
            "bsmt_present_with_partial_na",
            (df["TotalBsmtSF"].fillna(0) > 0)
            & df[["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]].isna().any(axis=1),
            ["TotalBsmtSF", "BsmtFinSF1", "BsmtFinSF2", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"],
        )
        record(
            "bsmt_zero_with_non_na_bsmt_cat",
            (df["TotalBsmtSF"].fillna(0) == 0)
            & df[["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]].notna().any(axis=1),
            ["TotalBsmtSF", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"],
        )
        record("kitchen_abv_gr_zero", df["KitchenAbvGr"] == 0, ["KitchenAbvGr", "KitchenQual", "MSSubClass", "BldgType"])
        record("bedroom_abv_gr_zero", df["BedroomAbvGr"] == 0, ["BedroomAbvGr", "TotRmsAbvGrd", "GrLivArea"])
        record("full_bath_zero", df["FullBath"] == 0, ["FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"])
        record("misc_val_pos_but_misc_feature_na", (df["MiscVal"] > 0) & df["MiscFeature"].isna(), ["MiscFeature", "MiscVal"])
        record("misc_feature_present_but_misc_val_zero", df["MiscFeature"].notna() & (df["MiscVal"] == 0), ["MiscFeature", "MiscVal"])
        record(
            "fireplaces_mismatch_qu",
            ((df["Fireplaces"] > 0) & df["FireplaceQu"].isna()) | ((df["Fireplaces"] == 0) & df["FireplaceQu"].notna()),
            ["Fireplaces", "FireplaceQu"],
        )

        # Keep only non-zero anomalies in compact list, plus summary counts
        return {k: v for k, v in anomalies.items() if v["count"] > 0}

    return {
        "per_column": per_col,
        "train_anomalies": check_anomalies(train_df, "train"),
        "test_anomalies": check_anomalies(test_df, "test"),
    }


def audit_associations_and_collinearity(
    train_df: pd.DataFrame, numeric_cols: list[str]
) -> dict[str, Any]:
    """Compute Pearson/Spearman correlations with log1p(SalePrice) and high collinearity pairs."""
    y_log = np.log1p(train_df["SalePrice"].astype(float))

    # Build numeric + ordinal-encoded frame for correlation audit
    corr_df = pd.DataFrame(index=train_df.index)
    for col in numeric_cols:
        if col in ("Id", "SalePrice"):
            continue
        corr_df[col] = train_df[col].astype(float)

    for col, mapping in ORDINAL_MAPPINGS.items():
        s = train_df[col].fillna("NA" if "NA" in mapping else np.nan)
        corr_df[f"{col}_ord"] = s.map(mapping).astype(float)

    target_corrs = []
    for col in corr_df.columns:
        valid = corr_df[col].notna()
        if valid.sum() < 10 or corr_df.loc[valid, col].nunique() < 2:
            continue
        r_p = float(stats.pearsonr(corr_df.loc[valid, col], y_log.loc[valid]).statistic)
        r_s = float(stats.spearmanr(corr_df.loc[valid, col], y_log.loc[valid]).statistic)
        target_corrs.append(
            {
                "feature": col,
                "pearson_log1p": round(r_p, 4),
                "spearman_log1p": round(r_s, 4),
                "abs_pearson": round(abs(r_p), 4),
                "abs_spearman": round(abs(r_s), 4),
            }
        )

    top_pearson = sorted(target_corrs, key=lambda x: -x["abs_pearson"])[:25]
    top_spearman = sorted(target_corrs, key=lambda x: -x["abs_spearman"])[:25]

    # Pairwise collinearity across original numeric features AND across numeric+ordinal
    raw_num_cols = [c for c in numeric_cols if c not in ("Id", "SalePrice")]
    num_corr = train_df[raw_num_cols].corr(method="pearson")
    high_num_pairs = []
    for i, c1 in enumerate(raw_num_cols):
        for c2 in raw_num_cols[i + 1 :]:
            val = num_corr.loc[c1, c2]
            if pd.notna(val) and abs(val) > 0.8:
                high_num_pairs.append({"f1": c1, "f2": c2, "pearson_r": round(float(val), 4)})
    high_num_pairs.sort(key=lambda x: -abs(x["pearson_r"]))

    all_corr = corr_df.corr(method="pearson")
    all_cols = list(corr_df.columns)
    high_all_pairs = []
    for i, c1 in enumerate(all_cols):
        for c2 in all_cols[i + 1 :]:
            val = all_corr.loc[c1, c2]
            if pd.notna(val) and abs(val) > 0.8:
                high_all_pairs.append({"f1": c1, "f2": c2, "pearson_r": round(float(val), 4)})
    high_all_pairs.sort(key=lambda x: -abs(x["pearson_r"]))

    return {
        "top_25_pearson_with_log1p_SalePrice": top_pearson,
        "top_25_spearman_with_log1p_SalePrice": top_spearman,
        "high_collinearity_numeric_gt_0_8": high_num_pairs,
        "high_collinearity_numeric_plus_ordinal_gt_0_8": high_all_pairs,
    }


def audit_train_test_shift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_cols: list[str],
    cat_cols: list[str],
) -> dict[str, Any]:
    """Run adversarial validation (excluding Id) and per-feature shift tests (KS & TVD)."""
    num_features = [c for c in numeric_cols if c not in ("Id", "SalePrice", "MSSubClass", "MoSold", "YrSold")]
    cat_features = list(cat_cols)

    # Combine features excluding Id and SalePrice
    X_tr = train_df[num_features + cat_features].copy()
    X_te = test_df[num_features + cat_features].copy()
    for c in cat_features:
        X_tr[c] = X_tr[c].fillna("__MISSING__").astype(str)
        X_te[c] = X_te[c].fillna("__MISSING__").astype(str)

    X_all = pd.concat([X_tr, X_te], ignore_index=True)
    y_adv = np.array([0] * len(X_tr) + [1] * len(X_te))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Model 1: Regularized Logistic Regression
    pre_lr = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat_features),
        ]
    )
    oof_lr = np.zeros(len(X_all))
    for tr_idx, va_idx in skf.split(X_all, y_adv):
        pipe = Pipeline([("pre", pre_lr), ("clf", LogisticRegression(C=0.2, max_iter=1000))])
        pipe.fit(X_all.iloc[tr_idx], y_adv[tr_idx])
        oof_lr[va_idx] = pipe.predict_proba(X_all.iloc[va_idx])[:, 1]
    auc_lr = float(roc_auc_score(y_adv, oof_lr))

    # Model 2: Random Forest (captures nonlinear shift)
    pre_rf = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False), cat_features),
        ]
    )
    oof_rf = np.zeros(len(X_all))
    imp_totals: dict[str, float] = {}
    for tr_idx, va_idx in skf.split(X_all, y_adv):
        pipe = Pipeline(
            [
                ("pre", pre_rf),
                ("clf", RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42, n_jobs=-1)),
            ]
        )
        pipe.fit(X_all.iloc[tr_idx], y_adv[tr_idx])
        oof_rf[va_idx] = pipe.predict_proba(X_all.iloc[va_idx])[:, 1]
        fold_names = pipe.named_steps["pre"].get_feature_names_out().tolist()
        for fname, val in zip(fold_names, pipe.named_steps["clf"].feature_importances_):
            imp_totals[fname] = imp_totals.get(fname, 0.0) + float(val) / skf.n_splits
    auc_rf = float(roc_auc_score(y_adv, oof_rf))

    # Per-feature KS tests on numeric features
    ks_rows = []
    for col in [c for c in numeric_cols if c not in ("Id", "SalePrice")]:
        tr_v = train_df[col].dropna()
        te_v = test_df[col].dropna()
        ks = stats.ks_2samp(tr_v, te_v)
        ks_rows.append(
            {
                "feature": col,
                "ks_stat": round(float(ks.statistic), 4),
                "p_value": round(float(ks.pvalue), 5),
                "train_mean": round(float(tr_v.mean()), 3),
                "test_mean": round(float(te_v.mean()), 3),
            }
        )
    ks_rows.sort(key=lambda x: -x["ks_stat"])

    # Per-feature Total Variation Distance & chi-square on categorical features
    cat_shift_rows = []
    for col in cat_features:
        tr_p = X_tr[col].value_counts(normalize=True)
        te_p = X_te[col].value_counts(normalize=True)
        idx = tr_p.index.union(te_p.index)
        tvd = float(0.5 * np.abs(tr_p.reindex(idx, fill_value=0.0) - te_p.reindex(idx, fill_value=0.0)).sum())
        tr_c = X_tr[col].value_counts().reindex(idx, fill_value=0)
        te_c = X_te[col].value_counts().reindex(idx, fill_value=0)
        chi2_stat, p_val, _, _ = stats.chi2_contingency(np.vstack([tr_c.to_numpy(), te_c.to_numpy()]))
        cat_shift_rows.append(
            {
                "feature": col,
                "tvd": round(tvd, 4),
                "chi2_p_value": round(float(p_val), 5),
            }
        )
    cat_shift_rows.sort(key=lambda x: -x["tvd"])

    # YrSold & MoSold distribution check specifically (temporal split check)
    yr_dist = {
        "train": train_df["YrSold"].value_counts().sort_index().to_dict(),
        "test": test_df["YrSold"].value_counts().sort_index().to_dict(),
    }

    top_rf_imp = sorted(
        [{"feature": f, "importance": round(v, 4)} for f, v in imp_totals.items()],
        key=lambda x: -x["importance"],
    )[:10]

    return {
        "adversarial_auc_logreg_5fold": round(auc_lr, 4),
        "adversarial_auc_rf_5fold": round(auc_rf, 4),
        "top_10_rf_adversarial_features": top_rf_imp,
        "top_10_numeric_ks_shifts": ks_rows[:10],
        "numeric_ks_p_lt_0_05": [r for r in ks_rows if r["p_value"] < 0.05],
        "top_10_categorical_tvd_shifts": cat_shift_rows[:10],
        "categorical_chi2_p_lt_0_05": [r for r in cat_shift_rows if r["chi2_p_value"] < 0.05],
        "yr_sold_distribution": yr_dist,
    }


def format_text_report(summary: dict[str, Any]) -> str:
    """Render a concise human-readable text report matching eda_summary.json."""
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("KAGGLE HOUSE PRICES - REPRODUCIBLE EDA SUMMARY")
    lines.append("=" * 80)

    lines.append("\n1. FILES & DATASET SHAPES")
    for fname, info in summary["files"].items():
        extra = f", cols={info['column_count']}" if "column_count" in info else ""
        lines.append(f"  - {fname}: {info['bytes']:,} bytes, {info['line_count']:,} lines{extra}")

    sh = summary["shapes_and_ids"]
    lines.append(f"  - Train shape: {sh['train_shape']}, Test shape: {sh['test_shape']}")
    lines.append(f"  - Columns only in train: {sh['train_only_columns']}")
    lines.append(f"  - Columns only in test: {sh['test_only_columns']}")
    lines.append(
        f"  - Train IDs: {sh['train_id_min']}..{sh['train_id_max']} (dups={sh['train_duplicate_ids']}); "
        f"Test IDs: {sh['test_id_min']}..{sh['test_id_max']} (dups={sh['test_duplicate_ids']}); "
        f"Overlap={sh['id_overlap_count']}"
    )

    sub = summary["sample_submission"]
    lines.append(
        f"  - Sample submission: {sub['row_count']} rows, cols={sub['columns']}, "
        f"IDs={sub['id_min']}..{sub['id_max']}, exact_match_test={sub['exact_id_match_with_test']}, "
        f"pred_range=[{sub['min_pred']:.2f}, {sub['max_pred']:.2f}]"
    )

    lines.append("\n2. TARGET DISTRIBUTION (SalePrice)")
    raw_t = summary["target_and_outliers"]["raw_SalePrice"]
    log_t = summary["target_and_outliers"]["log1p_SalePrice"]
    lines.append(
        f"  - Raw: min={raw_t['min']:,.0f}, median={raw_t['median']:,.0f}, mean={raw_t['mean']:,.2f}, "
        f"std={raw_t['std']:,.2f}, max={raw_t['max']:,.0f}, skew={raw_t['skewness']:.4f}, kurt={raw_t['excess_kurtosis']:.4f}"
    )
    lines.append(f"    quantiles: {raw_t['quantiles']}")
    lines.append(
        f"  - log1p: min={log_t['min']:.4f}, median={log_t['median']:.4f}, mean={log_t['mean']:.4f}, "
        f"std={log_t['std']:.4f}, max={log_t['max']:.4f}, skew={log_t['skewness']:.4f}, kurt={log_t['excess_kurtosis']:.4f}"
    )
    lines.append(
        f"  - Max |log1p(y) - log(y)| across train SalePrice = {summary['target_and_outliers']['max_abs_diff_log1p_vs_log']:.8f}"
    )
    lines.append("  - Houses with GrLivArea > 4000 SF:")
    for r in summary["target_and_outliers"]["large_grlivarea_gt_4000"]:
        lines.append(
            f"    Id={r['Id']}: SalePrice=${r['SalePrice']:,.0f}, GrLivArea={r['GrLivArea']}, "
            f"TotalBsmtSF={r['TotalBsmtSF']}, Qual={r['OverallQual']}, Cond={r['SaleCondition']}, Nbhd={r['Neighborhood']}"
        )
    lines.append("  - Top 8 Cook's distance leverage/outlier points (OLS on log1p(SalePrice)):")
    for r in summary["target_and_outliers"]["top_15_cooks_distance"][:8]:
        lines.append(
            f"    Id={r['Id']}: SalePrice=${r['SalePrice']:,.0f}, GrLivArea={r['GrLivArea']}, "
            f"Qual={r['OverallQual']}, Cond={r['SaleCondition']}, std_resid={r['std_resid']:+.2f}, cooks_d={r['cooks_d']:.4f}"
        )

    lines.append("\n3. MISSING-VALUE AUDIT (RAW 'NA' vs LITERAL 'None'; STRUCTURAL vs GENUINE)")
    lines.append(f"  - Columns missing ONLY in test: {summary['missingness']['missing_only_in_test']}")
    lines.append(f"  - Columns missing ONLY in train: {summary['missingness']['missing_only_in_train']}")
    for split_key in ["train", "test"]:
        lines.append(f"  --- {split_key.upper()} ---")
        for row in summary["missingness"][split_key]["columns_with_na_or_None"]:
            extra = f" | {row['note']}" if row["note"] else ""
            lines.append(
                f"    {row['column']:14s}: total_na={row['total_na']:4d} ({row['pct_na']:6.2f}%) "
                f"| struct={row['structural_na']:4d}, genuine={row['genuine_missing']:3d} "
                f"| {row['classification']}{extra}"
            )

    lines.append("\n4. CATEGORICAL AUDIT")
    lines.append("  - Levels present in TEST but UNSEEN in TRAIN:")
    for item in summary["categorical_audit"]["unseen_in_train"]:
        lines.append(f"    {item['column']}: {item['test_only_levels']}")
    lines.append("  - Near-zero-variance categoricals (dominant level >= 95% in train):")
    for item in summary["categorical_audit"]["near_zero_variance_ge95pct"]:
        lines.append(
            f"    {item['column']:14s}: '{item['dominant_value']}' train={item['train_pct']:.2f}%, test={item['test_pct']:.2f}%"
        )
    lines.append("  - CSV vs data_description.txt code spelling mismatches:")
    for item in summary["categorical_audit"]["data_description_code_mismatches"]:
        lines.append(
            f"    {item['column']:14s}: csv_only={item['in_csv_not_description']}, doc_only={item['in_description_not_csv']}"
        )

    lines.append("\n5. NUMERIC AUDIT & ANOMALIES")
    hi_zero = [r for r in summary["numeric_audit"]["per_column"] if r["train_zero_pct"] >= 50.0]
    lines.append(f"  - Zero-inflated numerics (>=50% zeros in train): {len(hi_zero)} columns")
    for r in sorted(hi_zero, key=lambda x: -x["train_zero_pct"]):
        lines.append(
            f"    {r['column']:15s}: zero_tr={r['train_zero_pct']:6.2f}%, zero_te={r['test_zero_pct']:6.2f}%, skew_tr={r['train_skew']:6.2f}"
        )
    lines.append("  - Train anomalies:")
    for k, v in summary["numeric_audit"]["train_anomalies"].items():
        lines.append(f"    {k}: count={v['count']} | examples={v['examples'][:3]}")
    lines.append("  - Test anomalies:")
    for k, v in summary["numeric_audit"]["test_anomalies"].items():
        lines.append(f"    {k}: count={v['count']} | examples={v['examples'][:3]}")

    lines.append("\n6. ASSOCIATIONS & COLLINEARITY")
    lines.append("  - Top 15 Pearson correlations with log1p(SalePrice):")
    for r in summary["associations_and_collinearity"]["top_25_pearson_with_log1p_SalePrice"][:15]:
        lines.append(
            f"    {r['feature']:18s}: pearson={r['pearson_log1p']:+.4f}, spearman={r['spearman_log1p']:+.4f}"
        )
    lines.append("  - High collinearity numeric pairs (|r| > 0.8):")
    for r in summary["associations_and_collinearity"]["high_collinearity_numeric_gt_0_8"]:
        lines.append(f"    {r['f1']} <-> {r['f2']}: r={r['pearson_r']:+.4f}")

    lines.append("\n7. TRAIN VS TEST DISTRIBUTION SHIFT")
    shf = summary["train_test_shift"]
    lines.append(
        f"  - Adversarial 5-fold ROC-AUC (excluding Id): LogReg={shf['adversarial_auc_logreg_5fold']:.4f}, "
        f"RF={shf['adversarial_auc_rf_5fold']:.4f}"
    )
    lines.append(f"  - YrSold train={shf['yr_sold_distribution']['train']} vs test={shf['yr_sold_distribution']['test']}")
    lines.append("  - Numeric features with KS p < 0.05:")
    for r in shf["numeric_ks_p_lt_0_05"]:
        lines.append(
            f"    {r['feature']:15s}: KS={r['ks_stat']:.4f}, p={r['p_value']:.5f} (tr_mean={r['train_mean']}, te_mean={r['test_mean']})"
        )
    lines.append("  - Categorical features with Chi2 p < 0.05:")
    for r in shf["categorical_chi2_p_lt_0_05"]:
        lines.append(f"    {r['feature']:15s}: TVD={r['tvd']:.4f}, chi2_p={r['chi2_p_value']:.5f}")

    ctx = summary["test_extremes_and_sparse_na_context"]
    lines.append("\n8. TEST EXTREME HOMES & SPARSE MISSING CONTEXT")
    lines.append("  - Test houses with GrLivArea > 4000 SF:")
    for r in ctx["test_large_grlivarea_gt_4000"]:
        lines.append(
            f"    Id={r['Id']}: GrLivArea={r['GrLivArea']}, TotalBsmtSF={r['TotalBsmtSF']}, Qual={r['OverallQual']}, "
            f"YearBuilt={r['YearBuilt']}, Cond={r['SaleCondition']}, Nbhd={r['Neighborhood']}, MiscVal={r['MiscVal']}"
        )
    lines.append(f"  - Test Garage partial-NA rows: {ctx['test_garage_partial_na_rows']}")
    lines.append(f"  - Test MSZoning NA rows: {ctx['test_mszoning_na_rows']}")
    lines.append(f"  - Test sparse genuine NA IDs: {ctx['test_sparse_genuine_na_ids']}")
    lines.append(f"  - Train Electrical NA rows: {ctx['train_electrical_na_rows']}")

    return "\n".join(lines) + "\n"


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_train = load_raw_csv(RAW_DIR / "train.csv")
    raw_test = load_raw_csv(RAW_DIR / "test.csv")
    sub_df = pd.read_csv(RAW_DIR / "sample_submission.csv")
    doc_codes = parse_data_description(RAW_DIR / "data_description.txt")

    # Identify numeric vs string categorical columns from raw values (excluding NA/'')
    numeric_cols: list[str] = []
    string_cat_cols: list[str] = []
    for col in raw_train.columns:
        vals = raw_train[col].replace({"NA": np.nan, "": np.nan}).dropna()
        converted = pd.to_numeric(vals, errors="coerce")
        if converted.notna().all():
            numeric_cols.append(col)
        else:
            string_cat_cols.append(col)

    train_df = to_typed_frame(raw_train, numeric_cols)
    test_df = to_typed_frame(raw_test, [c for c in numeric_cols if c != "SalePrice"])

    # Include numeric-coded categoricals (MSSubClass, MoSold, YrSold) in categorical audit too
    all_cat_audit_cols = string_cat_cols + NUMERIC_CODE_CATEGORICALS

    # Missingness audits
    miss_train = classify_missingness_rowwise(train_df, raw_train, "train")
    miss_test = classify_missingness_rowwise(test_df, raw_test, "test")

    tr_miss_set = {r["column"] for r in miss_train["columns_with_na_or_None"] if r["total_na"] > 0}
    te_miss_set = {r["column"] for r in miss_test["columns_with_na_or_None"] if r["total_na"] > 0}

    # Check header vs data_description.txt name mismatches
    train_predictors = [c for c in train_df.columns if c not in ("Id", "SalePrice")]
    doc_feature_names = set(doc_codes.keys())
    header_not_in_doc = sorted(set(train_predictors) - doc_feature_names)
    doc_not_in_header = sorted(doc_feature_names - set(train_predictors))

    summary: dict[str, Any] = {
        "files": audit_files(),
        "shapes_and_ids": {
            "train_shape": list(train_df.shape),
            "test_shape": list(test_df.shape),
            "predictor_count": len(train_predictors),
            "numeric_column_count": len([c for c in numeric_cols if c not in ("Id", "SalePrice")]),
            "string_categorical_column_count": len(string_cat_cols),
            "train_only_columns": sorted(set(train_df.columns) - set(test_df.columns)),
            "test_only_columns": sorted(set(test_df.columns) - set(train_df.columns)),
            "train_duplicate_ids": int(train_df["Id"].duplicated().sum()),
            "test_duplicate_ids": int(test_df["Id"].duplicated().sum()),
            "train_id_min": int(train_df["Id"].min()),
            "train_id_max": int(train_df["Id"].max()),
            "test_id_min": int(test_df["Id"].min()),
            "test_id_max": int(test_df["Id"].max()),
            "id_overlap_count": int(len(set(train_df["Id"]) & set(test_df["Id"]))),
            "header_names_not_in_data_description": header_not_in_doc,
            "data_description_names_not_in_header": doc_not_in_header,
        },
        "sample_submission": audit_sample_submission(sub_df, test_df),
        "target_and_outliers": audit_target_and_outliers(train_df),
        "missingness": {
            "train": miss_train,
            "test": miss_test,
            "missing_only_in_test": sorted(te_miss_set - tr_miss_set),
            "missing_only_in_train": sorted(tr_miss_set - te_miss_set),
            "missing_in_both": sorted(tr_miss_set & te_miss_set),
        },
        "categorical_audit": audit_categoricals(train_df, test_df, all_cat_audit_cols, doc_codes),
        "numeric_audit": audit_numerics_and_anomalies(train_df, test_df, numeric_cols),
        "associations_and_collinearity": audit_associations_and_collinearity(train_df, numeric_cols),
        "train_test_shift": audit_train_test_shift(train_df, test_df, numeric_cols, all_cat_audit_cols),
        "test_extremes_and_sparse_na_context": audit_test_extremes_and_key_missing_rows(train_df, test_df),
    }

    json_path = REPORTS_DIR / "eda_summary.json"
    txt_path = REPORTS_DIR / "eda_summary.txt"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    txt_report = format_text_report(summary)
    txt_path.write_text(txt_report, encoding="utf-8")
    print(txt_report)


if __name__ == "__main__":
    main()
