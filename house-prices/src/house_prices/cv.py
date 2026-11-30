"""Frozen CV split management, cv_clean/cv_full scoring, paired deltas, drop2 and Id 2550 helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from house_prices import FOLDS_PATH

TUNE_SEED = 42
CONFIRM_SEEDS = (100, 101, 102, 103, 104)
ALL_SEEDS = (TUNE_SEED,) + CONFIRM_SEEDS
N_SPLITS = 10
N_QUANTILE_BINS = 10
OUTLIER_IDS = (1299, 524)
ID_2550 = 2550


def get_outlier_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask identifying the two giant Edwards partial-sale train outliers (Id 1299, 524)."""
    return np.isin(df["Id"].to_numpy(), OUTLIER_IDS)


def get_twin_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask matching the Edwards giant partial-sale profile (Id 1299, 524 in train; Id 2550 in test)."""
    return (
        (df["Neighborhood"] == "Edwards")
        & (df["SaleCondition"] == "Partial")
        & (df["GrLivArea"] > 4000)
    ).to_numpy()


def twin_rule_log1p(
    train_df: pd.DataFrame,
    y_log1p: np.ndarray,
    train_idx: np.ndarray | None = None,
) -> float:
    """Compute mean log1p(SalePrice) of twin-matching training rows."""
    mask = get_twin_mask(train_df)
    if train_idx is not None:
        idx_mask = np.zeros(len(train_df), dtype=bool)
        idx_mask[train_idx] = True
        mask = mask & idx_mask
    assert mask.sum() > 0, "No twin-matching rows found in training subset"
    return float(np.mean(y_log1p[mask]))


def build_or_load_folds(
    train_df: pd.DataFrame,
    folds_path: Path = FOLDS_PATH,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Generate frozen 10-fold stratified splits (tuning seed 42 + confirm seeds 100..104) or load existing."""
    folds_path = Path(folds_path)
    y_log1p = np.log1p(train_df["SalePrice"].to_numpy(dtype=float))
    ids = train_df["Id"].to_numpy(dtype=int)

    if folds_path.exists() and not overwrite:
        folds_df = pd.read_csv(folds_path)
        assert len(folds_df) == len(train_df), "Frozen folds row count mismatch"
        assert np.array_equal(folds_df["Id"].to_numpy(dtype=int), ids), "Frozen folds Id order mismatch"
        expected_cols = ["Id", "y_bin"] + [f"fold_s{s}" for s in ALL_SEEDS]
        assert list(folds_df.columns) == expected_cols, f"Frozen folds columns mismatch: {list(folds_df.columns)}"
        return folds_df

    y_bins = pd.qcut(y_log1p, q=N_QUANTILE_BINS, labels=False, duplicates="drop").astype(int)
    data: dict[str, Any] = {"Id": ids, "y_bin": y_bins}

    for seed in ALL_SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        fold_arr = np.full(len(train_df), -1, dtype=int)
        for fold_idx, (_, val_idx) in enumerate(skf.split(np.zeros(len(train_df)), y_bins)):
            fold_arr[val_idx] = fold_idx
        assert (fold_arr >= 0).all(), f"Unassigned rows in seed {seed}"
        data[f"fold_s{seed}"] = fold_arr

    folds_df = pd.DataFrame(data)
    folds_path.parent.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(folds_path, index=False)
    return folds_df


def iter_folds(folds_df: pd.DataFrame, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return list of (train_idx, val_idx) arrays for a frozen seed."""
    col = f"fold_s{seed}"
    assert col in folds_df.columns, f"Missing seed column {col} in folds_df"
    fold_ids = folds_df[col].to_numpy(dtype=int)
    n_splits = int(fold_ids.max()) + 1
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_idx = np.where(fold_ids == k)[0]
        tr_idx = np.where(fold_ids != k)[0]
        splits.append((tr_idx, val_idx))
    return splits


def drop_outliers_from_train_idx(
    tr_idx: np.ndarray,
    outlier_mask: np.ndarray,
    drop2: bool = True,
) -> np.ndarray:
    """Exclude outlier rows from training indices only (never validation)."""
    if not drop2:
        return tr_idx
    return tr_idx[~outlier_mask[tr_idx]]


def score_oof(
    y_true: np.ndarray,
    oof_pred: np.ndarray,
    ids: np.ndarray,
) -> dict[str, float]:
    """Compute cv_clean (1,458 rows), cv_full (1,460 rows), and individual outlier errors."""
    y_true = np.asarray(y_true, dtype=float)
    oof_pred = np.asarray(oof_pred, dtype=float)
    ids = np.asarray(ids, dtype=int)

    err = oof_pred - y_true
    clean_mask = ~np.isin(ids, OUTLIER_IDS)
    assert int(clean_mask.sum()) == 1458, f"Expected 1458 clean rows, got {int(clean_mask.sum())}"

    i1299 = int(np.where(ids == 1299)[0][0])
    i524 = int(np.where(ids == 524)[0][0])

    return {
        "cv_clean": float(np.sqrt(np.mean(err[clean_mask] ** 2))),
        "cv_full": float(np.sqrt(np.mean(err ** 2))),
        "err1299": float(err[i1299]),
        "err524": float(err[i524]),
    }


def evaluate_repeats(
    y_true: np.ndarray,
    oof_repeats: np.ndarray,
    ids: np.ndarray,
) -> dict[str, Any]:
    """Aggregate cv_clean, cv_full, and outlier errors across repeated CV seeds."""
    oof_repeats = np.asarray(oof_repeats, dtype=float)
    assert oof_repeats.ndim == 2
    per_repeat = [score_oof(y_true, oof_repeats[r], ids) for r in range(oof_repeats.shape[0])]

    cv_clean_arr = np.array([m["cv_clean"] for m in per_repeat], dtype=float)
    cv_full_arr = np.array([m["cv_full"] for m in per_repeat], dtype=float)
    err1299_arr = np.array([m["err1299"] for m in per_repeat], dtype=float)
    err524_arr = np.array([m["err524"] for m in per_repeat], dtype=float)

    avg_oof_metrics = score_oof(y_true, oof_repeats.mean(axis=0), ids)

    return {
        "cv_clean_mean": float(cv_clean_arr.mean()),
        "cv_clean_std": float(cv_clean_arr.std(ddof=0)),
        "cv_clean_repeats": cv_clean_arr,
        "cv_clean_avg_oof": avg_oof_metrics["cv_clean"],
        "cv_full_mean": float(cv_full_arr.mean()),
        "cv_full_std": float(cv_full_arr.std(ddof=0)),
        "err1299_mean": float(err1299_arr.mean()),
        "err524_mean": float(err524_arr.mean()),
    }


def paired_comparison(
    base_scores: np.ndarray,
    cand_scores: np.ndarray,
    threshold: float = -1e-4,
    min_wins: int = 4,
) -> dict[str, Any]:
    """Paired cv_clean comparison across identical confirmation seeds."""
    base_arr = np.asarray(base_scores, dtype=float)
    cand_arr = np.asarray(cand_scores, dtype=float)
    assert base_arr.shape == cand_arr.shape

    deltas = cand_arr - base_arr
    mean_delta = float(deltas.mean())
    std_delta = float(deltas.std(ddof=0))
    wins = int(np.sum(deltas < 0.0))
    total = int(len(deltas))
    passed = bool((mean_delta <= threshold) and (wins >= min_wins))

    return {
        "mean_delta": mean_delta,
        "std_delta": std_delta,
        "deltas": deltas,
        "wins": wins,
        "total": total,
        "passed": passed,
    }


def run_cv_repeats(
    fit_predict_fn: Any,
    X_train: pd.DataFrame,
    y_log1p: np.ndarray,
    X_test: pd.DataFrame,
    folds_df: pd.DataFrame,
    outlier_mask: np.ndarray,
    seeds: tuple[int, ...] = CONFIRM_SEEDS,
    drop2: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run repeated 10-fold CV across frozen seeds, returning (oof_repeats, test_repeats)."""
    n_repeats = len(seeds)
    n_train = len(X_train)
    n_test = len(X_test)

    oof_repeats = np.zeros((n_repeats, n_train), dtype=np.float64)
    test_repeats = np.zeros((n_repeats, n_test), dtype=np.float64)

    for r_idx, seed in enumerate(seeds):
        splits = iter_folds(folds_df, seed)
        oof = np.zeros(n_train, dtype=np.float64)
        te_fold_sum = np.zeros(n_test, dtype=np.float64)

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            tr_fit_idx = drop_outliers_from_train_idx(tr_idx, outlier_mask, drop2=drop2)
            va_pred, te_pred = fit_predict_fn(
                X_train.iloc[tr_fit_idx],
                y_log1p[tr_fit_idx],
                X_train.iloc[va_idx],
                X_test,
                seed=seed,
                fold_idx=fold_idx,
            )
            oof[va_idx] = va_pred
            te_fold_sum += te_pred

        oof_repeats[r_idx] = oof
        test_repeats[r_idx] = te_fold_sum / len(splits)

    return oof_repeats, test_repeats

