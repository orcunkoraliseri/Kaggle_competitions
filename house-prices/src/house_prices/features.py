"""Deterministic cleaning, trap fixes, domain features, and linear/tree feature pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from house_prices.io import assert_clean_integrity

EXTERIOR2ND_CANON = {
    "Brk Cmn": "BrkComm",
    "CmentBd": "CemntBd",
    "Wd Shng": "WdShing",
}

Q5 = ["Po", "Fa", "TA", "Gd", "Ex"]
FIN_TYPES = ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]

MONO_ORDINAL: dict[str, list[str]] = {
    "ExterQual": Q5,
    "KitchenQual": Q5,
    "HeatingQC": Q5,
    "BsmtQual": ["None"] + Q5,
    "FireplaceQu": ["None"] + Q5,
    "GarageFinish": ["None", "Unf", "RFn", "Fin"],
    "BsmtExposure": ["None", "No", "Mn", "Av", "Gd"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "PavedDrive": ["N", "P", "Y"],
    "CentralAir": ["N", "Y"],
    "PoolQC": ["None", "Fa", "TA", "Gd", "Ex"],
}

NONMONO_ORDINAL: dict[str, list[str]] = {
    "ExterCond": Q5,
    "BsmtCond": ["None"] + Q5,
    "GarageQual": ["None"] + Q5,
    "GarageCond": ["None"] + Q5,
    "BsmtFinType1": FIN_TYPES,
    "BsmtFinType2": FIN_TYPES,
    "Fence": ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"],
    "LotShape": ["IR3", "IR2", "IR1", "Reg"],
    "LandSlope": ["Sev", "Mod", "Gtl"],
}

ALL_ORDINAL: dict[str, list[str]] = {**MONO_ORDINAL, **NONMONO_ORDINAL}

NOMINAL_COLS: list[str] = [
    "MSSubClass",
    "MSZoning",
    "Street",
    "Alley",
    "LandContour",
    "LotConfig",
    "Neighborhood",
    "Condition1",
    "Condition2",
    "BldgType",
    "HouseStyle",
    "RoofStyle",
    "RoofMatl",
    "Exterior1st",
    "Exterior2nd",
    "MasVnrType",
    "Foundation",
    "Heating",
    "Electrical",
    "GarageType",
    "MiscFeature",
    "SaleType",
    "SaleCondition",
    "MoSold_c",
    "YrSold_c",
]

STRUCTURAL_NA_CATS: list[str] = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
]

STRUCTURAL_NA_NUMS: list[str] = [
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "MasVnrArea",
]

LOG1P_WHITELIST: tuple[str, ...] = (
    "LotArea",
    "LotFrontage",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    "TotalSF",
    "TotalPorchSF",
    "BsmtGLQ_SF",
)

MODE_FILL_COLS: tuple[str, ...] = (
    "Electrical",
    "KitchenQual",
    "Exterior1st",
    "Exterior2nd",
    "SaleType",
)


@dataclass(frozen=True)
class FeatureConfig:
    """Feature engineering configuration supporting Phase 1 base and Phase 2 ablations."""

    core_mode: str = "full"  # "none" | "totals_only" | "full"
    lotfrontage_mode: str = "global"  # "global" | "drop"
    cond_multihot: bool = False
    tree_block_f: bool = False


def _fit_train_imputers(train_raw: pd.DataFrame) -> dict[str, Any]:
    """Compute deterministic fill statistics strictly from training rows."""
    tr = train_raw.copy()
    tr["Exterior2nd"] = tr["Exterior2nd"].replace(EXTERIOR2ND_CANON)

    nbhd_zoning_mode: dict[str, str] = {}
    global_zoning_mode = str(tr["MSZoning"].dropna().mode().iloc[0])
    for nbhd, grp in tr.groupby("Neighborhood"):
        modes = grp["MSZoning"].dropna().mode()
        nbhd_zoning_mode[str(nbhd)] = str(modes.iloc[0]) if len(modes) > 0 else global_zoning_mode

    col_modes = {c: str(tr[c].dropna().mode().iloc[0]) for c in MODE_FILL_COLS}
    lf_global_median = float(tr["LotFrontage"].dropna().median())

    return {
        "nbhd_zoning_mode": nbhd_zoning_mode,
        "global_zoning_mode": global_zoning_mode,
        "col_modes": col_modes,
        "lf_global_median": lf_global_median,
    }


def _clean_single(df: pd.DataFrame, stats: dict[str, Any], cfg: FeatureConfig) -> pd.DataFrame:
    """Apply deterministic cleaning and trap fixes to a dataframe using train-fit fill statistics."""
    d = df.copy()
    if "SalePrice" in d.columns:
        d = d.drop(columns=["SalePrice"])

    # Drop near-constant Utilities
    if "Utilities" in d.columns:
        d = d.drop(columns=["Utilities"])

    # GarageYrBlt typo fix (test Id 2593: 2207 -> 2007)
    d.loc[d["GarageYrBlt"] == 2207, "GarageYrBlt"] = 2007

    # Canonicalize Exterior2nd spellings before any comparison or encoding
    d["Exterior2nd"] = d["Exterior2nd"].replace(EXTERIOR2ND_CANON)

    # Map unseen test MSSubClass 150 -> 160 before casting to string
    d["MSSubClass"] = d["MSSubClass"].replace({150: 160})

    # Functional NA -> Typ
    d["Functional"] = d["Functional"].fillna("Typ")

    # Structural NAs -> "None" for 14 absent-feature categoricals and 0 for absent-feature numerics
    for c in STRUCTURAL_NA_CATS:
        d[c] = d[c].fillna("None")
    for c in STRUCTURAL_NA_NUMS:
        d[c] = d[c].fillna(0.0)

    # Partial-NA basement rows (basement area exists but attribute was NA)
    has_bsmt = d["TotalBsmtSF"] > 0
    for c, v in [
        ("BsmtQual", "TA"),
        ("BsmtCond", "TA"),
        ("BsmtExposure", "No"),
        ("BsmtFinType2", "Unf"),
    ]:
        d.loc[has_bsmt & (d[c] == "None"), c] = v

    # Partial-NA garage rows (e.g., test Id 2577: GarageType == Detchd with missing cars/area/attrs)
    has_garage_type = d["GarageType"] != "None"
    missing_garage_size = has_garage_type & d["GarageCars"].isna()
    d.loc[missing_garage_size, "GarageCars"] = 2.0
    d.loc[missing_garage_size, "GarageArea"] = 400.0
    for c, v in [
        ("GarageFinish", "Unf"),
        ("GarageQual", "TA"),
        ("GarageCond", "TA"),
    ]:
        d.loc[has_garage_type & (d[c] == "None"), c] = v
    d["GarageCars"] = d["GarageCars"].fillna(0.0)
    d["GarageArea"] = d["GarageArea"].fillna(0.0)

    # Never fill GarageYrBlt with 0: fill missing with YearBuilt in all branches
    d["GarageYrBlt"] = d["GarageYrBlt"].fillna(d["YearBuilt"])

    # Partial-NA pool and misc rows
    d.loc[(d["PoolArea"] > 0) & (d["PoolQC"] == "None"), "PoolQC"] = "Gd"
    d.loc[(d["MiscVal"] > 0) & (d["MiscFeature"] == "None"), "MiscFeature"] = "Othr"

    # Remaining genuine single-row NAs (train-fit lookup tables)
    d["MasVnrType"] = d["MasVnrType"].fillna("None")
    zoning_fill = d["Neighborhood"].map(stats["nbhd_zoning_mode"]).fillna(stats["global_zoning_mode"])
    d["MSZoning"] = d["MSZoning"].fillna(zoning_fill)
    for c in MODE_FILL_COLS:
        d[c] = d[c].fillna(stats["col_modes"][c])

    # LotFrontage policy: global training median + indicator, or drop
    if cfg.lotfrontage_mode == "global":
        d["LotFrontage_isna"] = d["LotFrontage"].isna().astype(int)
        d["LotFrontage"] = d["LotFrontage"].fillna(stats["lf_global_median"])
    elif cfg.lotfrontage_mode == "drop":
        d = d.drop(columns=["LotFrontage"])
    else:
        raise ValueError(f"Unsupported lotfrontage_mode: {cfg.lotfrontage_mode}")

    return d


def clean_train_test(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    cfg: FeatureConfig = FeatureConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically clean train and test frames and verify data invariants."""
    stats = _fit_train_imputers(train_raw)
    tr_clean = _clean_single(train_raw, stats, cfg)
    te_clean = _clean_single(test_raw, stats, cfg)
    assert_clean_integrity(tr_clean, te_clean)
    return tr_clean, te_clean


def engineer_features(df_clean: pd.DataFrame, cfg: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
    """Create trap-fixed base features and optional Core / Condition1-2 engineered features."""
    d = df_clean.copy()

    # Categorical string copies for MSSubClass, MoSold, YrSold
    d["MSSubClass"] = d["MSSubClass"].astype(int).astype(str)
    d["MoSold_c"] = d["MoSold"].astype(int).astype(str)
    d["YrSold_c"] = d["YrSold"].astype(int).astype(str)

    # YearRemodAdd 1950 database floor fix (always applied)
    remod_floor = (d["YearRemodAdd"] == 1950) & (d["YearBuilt"] < 1950)
    remod_eff = np.where(
        remod_floor,
        d["YearBuilt"].to_numpy(),
        np.maximum(d["YearRemodAdd"].to_numpy(), d["YearBuilt"].to_numpy()),
    )
    d["YearRemodAdd"] = remod_eff
    d["RemodFloor"] = remod_floor.astype(int)

    # HasGarage always preserved since raw GarageYrBlt is dropped from linear branch
    d["HasGarage"] = (d["GarageArea"] > 0).astype(int)

    # Internal ordinal encodings for all 20 ordinal columns (selectively exposed downstream)
    for col, levels in ALL_ORDINAL.items():
        mapping = {v: float(i) for i, v in enumerate(levels)}
        mapped = d[col].map(mapping)
        assert not mapped.isna().any(), f"Unmapped ordinal category in {col}: {d.loc[mapped.isna(), col].unique()}"
        d[f"{col}_ord"] = mapped

    if cfg.core_mode in ("totals_only", "full"):
        # Totals + top-grade GLQ finished basement SF
        d["TotalSF"] = d["TotalBsmtSF"] + d["1stFlrSF"] + d["2ndFlrSF"]
        d["TotalBath"] = d["FullBath"] + 0.5 * d["HalfBath"] + d["BsmtFullBath"] + 0.5 * d["BsmtHalfBath"]
        d["TotalPorchSF"] = (
            d["WoodDeckSF"] + d["OpenPorchSF"] + d["EnclosedPorch"] + d["3SsnPorch"] + d["ScreenPorch"]
        )
        d["BsmtGLQ_SF"] = (
            d["BsmtFinSF1"].where(d["BsmtFinType1"] == "GLQ", 0.0)
            + d["BsmtFinSF2"].where(d["BsmtFinType2"] == "GLQ", 0.0)
        )

        # Floor-fixed lifecycle features
        d["AgeAtSale"] = (d["YrSold"] - d["YearBuilt"]).clip(lower=0)
        d["YearsSinceRemod"] = (d["YrSold"] - d["YearRemodAdd"]).clip(lower=0)
        d["IsRemodeled"] = (d["YearRemodAdd"] > d["YearBuilt"]).astype(int)

        # Presence flags (HasGarage already added above)
        for flag_name, src_col in [
            ("Has2ndFlr", "2ndFlrSF"),
            ("HasBsmt", "TotalBsmtSF"),
            ("HasFireplace", "Fireplaces"),
            ("HasMasVnr", "MasVnrArea"),
            ("HasWoodDeck", "WoodDeckSF"),
            ("HasOpenPorch", "OpenPorchSF"),
            ("HasPool", "PoolArea"),
        ]:
            d[flag_name] = (d[src_col] > 0).astype(int)

    if cfg.core_mode == "full":
        # Ratios
        d["FinishedBsmtRatio"] = (d["BsmtFinSF1"] + d["BsmtFinSF2"]) / d["TotalBsmtSF"].clip(lower=1.0)
        d["SecondFlrRatio"] = d["2ndFlrSF"] / d["GrLivArea"].clip(lower=1.0)
        d["LotCoverage"] = d["1stFlrSF"] / d["LotArea"].clip(lower=1.0)
        d["AvgRoomSF"] = d["GrLivArea"] / d["TotRmsAbvGrd"].clip(lower=1.0)
        d["BathPerBedroom"] = d["TotalBath"] / (d["BedroomAbvGr"] + 1.0)
        d["GarageSFPerCar"] = d["GarageArea"] / d["GarageCars"].clip(lower=1.0)
        if "LotFrontage" in d.columns:
            d["LotFrontageToSqrtArea"] = d["LotFrontage"] / np.sqrt(d["LotArea"].clip(lower=1.0))
        d["HasDualExterior"] = (d["Exterior1st"] != d["Exterior2nd"]).astype(int)

        # Quality x Scale & composite scores
        d["Qual_x_LogTotalSF"] = d["OverallQual"] * np.log1p(d["TotalSF"].clip(lower=0.0))
        d["Qual_x_LogGrLivArea"] = d["OverallQual"] * np.log1p(d["GrLivArea"].clip(lower=0.0))
        d["OverallGrade"] = d["OverallQual"] * d["OverallCond"]
        d["ExterScore"] = d["ExterQual_ord"] + d["ExterCond_ord"]
        d["BsmtScore"] = d["BsmtQual_ord"] + d["BsmtCond_ord"] + d["BsmtExposure_ord"]
        d["GarageScore"] = d["GarageQual_ord"] + d["GarageCond_ord"] + d["GarageFinish_ord"]
        d["TotalQualSum"] = (
            d["OverallQual"]
            + d["ExterQual_ord"]
            + d["KitchenQual_ord"]
            + d["BsmtQual_ord"]
            + d["HeatingQC_ord"]
        )

    if cfg.cond_multihot:
        c1 = d["Condition1"].astype(str)
        c2 = d["Condition2"].astype(str)
        d["NearArtery"] = (c1.isin(["Artery", "Feedr"]) | c2.isin(["Artery", "Feedr"])).astype(int)
        d["NearRail"] = (c1.str.startswith("RR") | c2.str.startswith("RR")).astype(int)
        d["NearPositive"] = (c1.str.startswith("Pos") | c2.str.startswith("Pos")).astype(int)

    return d


def build_linear_frames(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    cfg: FeatureConfig = FeatureConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Build unscaled train/test frames and column groups for fold-fit linear/kernel Pipeline."""
    tr_clean, te_clean = clean_train_test(train_raw, test_raw, cfg)
    tr_feat = engineer_features(tr_clean, cfg)
    te_feat = engineer_features(te_clean, cfg)

    cat_cols = [c for c in NOMINAL_COLS + list(NONMONO_ORDINAL.keys()) if c in tr_feat.columns]
    drop_cols = (
        ["Id", "MoSold", "YrSold", "GarageYrBlt"]
        + list(MONO_ORDINAL.keys())
        + [f"{c}_ord" for c in NONMONO_ORDINAL.keys()]
    )

    keep_cols = [c for c in tr_feat.columns if c not in set(drop_cols)]
    X_tr = tr_feat[keep_cols].copy()
    X_te = te_feat[keep_cols].copy()

    num_cols = [c for c in keep_cols if c not in set(cat_cols)]
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str)
        X_te[c] = X_te[c].astype(str)
    for c in num_cols:
        X_tr[c] = X_tr[c].astype(float)
        X_te[c] = X_te[c].astype(float)

    # Identify binary {0, 1} indicators using training values; continuous columns get StandardScaler
    binary_cols = [c for c in num_cols if set(np.unique(X_tr[c].to_numpy())) <= {0.0, 1.0}]
    cont_cols = [c for c in num_cols if c not in set(binary_cols)]

    # Deterministic, stateless log1p ONLY on the 22 non-negative area/monetary whitelist columns
    logged_cols = [c for c in LOG1P_WHITELIST if c in cont_cols]
    for c in logged_cols:
        X_tr[c] = np.log1p(X_tr[c].clip(lower=0.0))
        X_te[c] = np.log1p(X_te[c].clip(lower=0.0))

    col_spec = {
        "cont_cols": cont_cols,
        "binary_cols": binary_cols,
        "cat_cols": cat_cols,
        "logged_cols": logged_cols,
    }
    return X_tr, X_te, col_spec


def make_linear_preprocessor(col_spec: dict[str, list[str]]) -> ColumnTransformer:
    """Create a fold-fit ColumnTransformer: StandardScaler on continuous, passthrough binary, OHE(min_freq=3)."""
    return ColumnTransformer(
        transformers=[
            ("cont", StandardScaler(), col_spec["cont_cols"]),
            ("bin", "passthrough", col_spec["binary_cols"]),
            (
                "cat",
                OneHotEncoder(
                    min_frequency=3,
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                col_spec["cat_cols"],
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_tree_frames(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    cfg: FeatureConfig = FeatureConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build train/test frames with aligned pandas CategoricalDtype for native GBDT categorical splits."""
    tr_clean, te_clean = clean_train_test(train_raw, test_raw, cfg)
    tr_feat = engineer_features(tr_clean, cfg)
    te_feat = engineer_features(te_clean, cfg)

    drop_cols = ["Id", "MoSold_c", "YrSold_c"] + list(MONO_ORDINAL.keys()) + list(NONMONO_ORDINAL.keys())
    keep_cols = [c for c in tr_feat.columns if c not in set(drop_cols)]

    X_tr = tr_feat[keep_cols].copy()
    X_te = te_feat[keep_cols].copy()

    cat_cols = [c for c in NOMINAL_COLS if c in keep_cols and c not in ("MoSold_c", "YrSold_c")]
    for c in cat_cols:
        # Derive categories strictly from train so unseen test categories become NaN natively
        cats = sorted(X_tr[c].astype(str).unique().tolist())
        cat_dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        X_tr[c] = X_tr[c].astype(str).astype(cat_dtype)
        X_te[c] = X_te[c].astype(str).astype(cat_dtype)

    return X_tr, X_te, cat_cols


class TreeBlockFTransformer(BaseEstimator, TransformerMixin):
    """Fold-fit tree-only Block F: neighborhood-relative ratios + cross-fitted TargetEncoder."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TreeBlockFTransformer":
        self._fit_stats(X)
        self._te = TargetEncoder(
            target_type="continuous",
            smooth="auto",
            cv=KFold(n_splits=5, shuffle=True, random_state=self.random_state),
        )
        self._te.fit(X[["Neighborhood", "MSSubClass"]].astype(str), y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray | None = None, **fit_params: Any) -> pd.DataFrame:
        assert y is not None, "y is required for TreeBlockFTransformer.fit_transform"
        self._fit_stats(X)
        self._te = TargetEncoder(
            target_type="continuous",
            smooth="auto",
            cv=KFold(n_splits=5, shuffle=True, random_state=self.random_state),
        )
        te_vals = self._te.fit_transform(X[["Neighborhood", "MSSubClass"]].astype(str), y)
        return self._append_features(X, te_vals)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        te_vals = self._te.transform(X[["Neighborhood", "MSSubClass"]].astype(str))
        return self._append_features(X, te_vals)

    def _fit_stats(self, X: pd.DataFrame) -> None:
        nbhd = X["Neighborhood"].astype(str)
        self._med_grliv = X.groupby(nbhd, observed=False)["GrLivArea"].median().to_dict()
        self._global_grliv = float(X["GrLivArea"].median())

        self._med_lot = X.groupby(nbhd, observed=False)["LotArea"].median().to_dict()
        self._global_lot = float(X["LotArea"].median())

        self._mean_qual = X.groupby(nbhd, observed=False)["OverallQual"].mean().to_dict()
        self._global_qual = float(X["OverallQual"].mean())

        self._has_totalsf = "TotalSF" in X.columns
        if self._has_totalsf:
            self._med_totalsf = X.groupby(nbhd, observed=False)["TotalSF"].median().to_dict()
            self._global_totalsf = float(X["TotalSF"].median())

    def _append_features(self, X: pd.DataFrame, te_vals: np.ndarray) -> pd.DataFrame:
        out = X.copy()
        nbhd = out["Neighborhood"].astype(str)
        out["GrLivArea_vs_Nbhd"] = out["GrLivArea"] / nbhd.map(self._med_grliv).fillna(self._global_grliv).clip(lower=1.0)
        out["LotArea_vs_Nbhd"] = out["LotArea"] / nbhd.map(self._med_lot).fillna(self._global_lot).clip(lower=1.0)
        out["OverallQual_vs_Nbhd"] = out["OverallQual"] - nbhd.map(self._mean_qual).fillna(self._global_qual)
        if self._has_totalsf:
            out["TotalSF_vs_Nbhd"] = out["TotalSF"] / nbhd.map(self._med_totalsf).fillna(self._global_totalsf).clip(lower=1.0)
        out["TE_Neighborhood"] = te_vals[:, 0]
        out["TE_MSSubClass"] = te_vals[:, 1]
        return out
