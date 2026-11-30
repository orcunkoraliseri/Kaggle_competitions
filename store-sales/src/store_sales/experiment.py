"""Idempotent experiment logging and .npz prediction archive utilities."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from store_sales.io import PREDS_DIR, REPORTS_DIR, compute_rmse_log

LOG_COLUMNS = [
    "run_id",
    "timestamp",
    "model_family",
    "feature_set",
    "train_window",
    "seeds",
    "tune_rmsle",
    "conf_clean_rmsle",
    "conf_active_clean_rmsle",
    "conf_raw_rmsle",
    "conf_01_aug16",
    "conf_02_mar17",
    "conf_03_jun17",
    "conf_04_aug17",
    "conf_2017_rmsle",
    "store52_rmsle",
    "conf_std",
    "delta_vs_ref",
    "conf_wins_of_4",
    "runtime_sec",
    "peak_ram_mb",
    "decision",
    "notes",
]


def log_experiment(row_dict: dict[str, Any], log_path: Path = REPORTS_DIR / "experiment_log.csv") -> pd.DataFrame:
    """Idempotently upsert one run row by run_id into reports/experiment_log.csv (process-safe)."""
    import os

    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {col: row_dict.get(col, "") for col in LOG_COLUMNS}
    if not row["timestamp"]:
        row["timestamp"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lock_f = None
    if os.name != "nt":
        try:
            import fcntl

            lock_f = open(str(log_path) + ".lock", "w", encoding="utf-8")
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        except Exception:
            lock_f = None

    try:
        if log_path.exists():
            df = pd.read_csv(log_path, dtype=str, keep_default_na=False)
            for col in LOG_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            df = df[LOG_COLUMNS]
            df = df[df["run_id"] != str(row["run_id"])]
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row], columns=LOG_COLUMNS)

        df.to_csv(log_path, index=False)
        return df
    finally:
        if lock_f is not None:
            try:
                import fcntl

                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
                lock_f.close()
            except Exception:
                pass


def save_prediction_archive(
    run_id: str,
    oof_df: pd.DataFrame,
    test_ids: np.ndarray,
    test_pred_log: np.ndarray,
    seeds: list[int],
    config: dict[str, Any],
    preds_dir: Path = PREDS_DIR,
) -> Path:
    """Save compressed OOF + test prediction archive under reports/preds/<run_id>.npz."""
    preds_dir.mkdir(parents=True, exist_ok=True)
    out_path = preds_dir / f"{run_id}.npz"
    np.savez_compressed(
        out_path,
        oof_fold_ids=oof_df["fold_id"].to_numpy(dtype=str),
        oof_tiers=oof_df["tier"].to_numpy(dtype=str),
        oof_ids=oof_df["id"].to_numpy(dtype=np.int64),
        oof_dates=pd.to_datetime(oof_df["date"]).dt.strftime("%Y-%m-%d").to_numpy(dtype=str),
        oof_store_nbr=oof_df["store_nbr"].to_numpy(dtype=np.int16),
        oof_family=oof_df["family"].to_numpy(dtype=str),
        oof_pred_log=np.clip(oof_df["pred_log"].to_numpy(dtype=np.float32), 0.0, None),
        oof_true_log=oof_df["true_log"].to_numpy(dtype=np.float32),
        oof_clean_mask=oof_df["clean_mask"].to_numpy(dtype=bool),
        oof_active_clean_mask=oof_df["active_clean_mask"].to_numpy(dtype=bool),
        test_ids=np.asarray(test_ids, dtype=np.int64),
        test_pred_log=np.clip(np.asarray(test_pred_log, dtype=np.float32), 0.0, None),
        seeds=np.asarray(seeds, dtype=np.int32),
        config_json=np.array(json.dumps(config)),
    )
    return out_path


def load_prediction_archive(run_id: str, preds_dir: Path = PREDS_DIR) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Load OOF DataFrame, test_ids, test_pred_log, and config from reports/preds/<run_id>.npz."""
    path = preds_dir / f"{run_id}.npz"
    data = np.load(path, allow_pickle=False)
    oof_df = pd.DataFrame({
        "fold_id": data["oof_fold_ids"],
        "tier": data["oof_tiers"],
        "id": data["oof_ids"],
        "date": data["oof_dates"],
        "store_nbr": data["oof_store_nbr"],
        "family": data["oof_family"],
        "pred_log": data["oof_pred_log"],
        "true_log": data["oof_true_log"],
        "clean_mask": data["oof_clean_mask"],
        "active_clean_mask": data["oof_active_clean_mask"],
    })
    cfg = json.loads(str(data["config_json"].item()))
    return oof_df, data["test_ids"], data["test_pred_log"], cfg


def summarize_oof(oof_df: pd.DataFrame, ref_oof_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Compute tune and confirmation metrics cleanly (never touching audit tier)."""
    assert not (oof_df["tier"] == "audit").any(), "FORBIDDEN: audit tier detected in Phase 3/4 OOF!"

    tune = oof_df[oof_df["tier"] == "tune"]
    tune_rmsle = (
        round(compute_rmse_log(tune.loc[tune["clean_mask"], "true_log"], tune.loc[tune["clean_mask"], "pred_log"]), 5)
        if len(tune) > 0
        else None
    )

    conf = oof_df[oof_df["tier"] == "conf"]
    conf_clean_scores = {}
    conf_active_scores = {}
    conf_raw_scores = {}
    for fid in ["conf_01", "conf_02", "conf_03", "conf_04"]:
        sub = conf[conf["fold_id"] == fid]
        if len(sub) == 0:
            continue
        conf_clean_scores[fid] = compute_rmse_log(sub.loc[sub["clean_mask"], "true_log"], sub.loc[sub["clean_mask"], "pred_log"])
        conf_active_scores[fid] = compute_rmse_log(sub.loc[sub["active_clean_mask"], "true_log"], sub.loc[sub["active_clean_mask"], "pred_log"])
        conf_raw_scores[fid] = compute_rmse_log(sub["true_log"], sub["pred_log"])

    conf_clean_mean = float(np.mean(list(conf_clean_scores.values()))) if conf_clean_scores else None
    conf_2017_vals = [conf_clean_scores[k] for k in ["conf_02", "conf_03", "conf_04"] if k in conf_clean_scores]
    conf_2017_mean = float(np.mean(conf_2017_vals)) if conf_2017_vals else None
    conf_active_mean = float(np.mean(list(conf_active_scores.values()))) if conf_active_scores else None
    conf_raw_mean = float(np.mean(list(conf_raw_scores.values()))) if conf_raw_scores else None
    conf_std = float(np.std(list(conf_clean_scores.values()), ddof=0)) if conf_clean_scores else None

    s52 = conf[conf["fold_id"].isin(["conf_03", "conf_04"]) & (conf["store_nbr"] == 52)]
    store52_rmsle = round(compute_rmse_log(s52["true_log"], s52["pred_log"]), 5) if len(s52) > 0 else None

    delta_vs_ref = None
    wins = None
    if ref_oof_df is not None and conf_clean_scores:
        ref_conf = ref_oof_df[ref_oof_df["tier"] == "conf"]
        ref_scores = {}
        for fid in ["conf_01", "conf_02", "conf_03", "conf_04"]:
            rsub = ref_conf[ref_conf["fold_id"] == fid]
            if len(rsub) > 0:
                ref_scores[fid] = compute_rmse_log(rsub.loc[rsub["clean_mask"], "true_log"], rsub.loc[rsub["clean_mask"], "pred_log"])
        if len(ref_scores) == len(conf_clean_scores):
            ref_mean = float(np.mean(list(ref_scores.values())))
            delta_vs_ref = round(conf_clean_mean - ref_mean, 5)
            wins = int(sum(conf_clean_scores[k] < ref_scores[k] for k in conf_clean_scores))

    return {
        "tune_rmsle": tune_rmsle,
        "conf_clean_rmsle": round(conf_clean_mean, 5) if conf_clean_mean is not None else None,
        "conf_active_clean_rmsle": round(conf_active_mean, 5) if conf_active_mean is not None else None,
        "conf_raw_rmsle": round(conf_raw_mean, 5) if conf_raw_mean is not None else None,
        "conf_01_aug16": round(conf_clean_scores["conf_01"], 5) if "conf_01" in conf_clean_scores else None,
        "conf_02_mar17": round(conf_clean_scores["conf_02"], 5) if "conf_02" in conf_clean_scores else None,
        "conf_03_jun17": round(conf_clean_scores["conf_03"], 5) if "conf_03" in conf_clean_scores else None,
        "conf_04_aug17": round(conf_clean_scores["conf_04"], 5) if "conf_04" in conf_clean_scores else None,
        "conf_2017_rmsle": round(conf_2017_mean, 5) if conf_2017_mean is not None else None,
        "store52_rmsle": store52_rmsle,
        "conf_std": round(conf_std, 5) if conf_std is not None else None,
        "delta_vs_ref": delta_vs_ref,
        "conf_wins_of_4": wins,
    }


def get_peak_ram_mb() -> float:
    """Zero-overhead process peak RSS/WorkingSet in MB across Linux and Windows."""
    import os

    if os.name != "nt":
        try:
            import resource

            # Linux reports ru_maxrss in KiB.
            kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if kb > 0:
                return round(kb / 1024.0, 1)
        except Exception:
            pass
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        ctypes.windll.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        hproc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.PeakWorkingSetSize) / (1024.0 ** 2), 1)
    except Exception:
        pass
    return 0.0
