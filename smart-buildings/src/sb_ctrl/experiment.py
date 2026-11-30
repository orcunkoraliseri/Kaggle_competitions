"""Idempotent experiment ledger writer and rollout summary aggregator."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import subprocess
from typing import Any

import pandas as pd

from sb_ctrl.io import REPORTS_DIR, REPO_ROOT

EXPERIMENT_LOG_PATH = REPORTS_DIR / "experiment_log.csv"
ROLLOUTS_DIR = REPORTS_DIR / "rollouts"

LOG_COLUMNS = [
    "run_id",
    "timestamp",
    "policy_family",
    "split",
    "tune_mae",
    "conf_mae",
    "full30_mae",
    "split_p_term",
    "split_c_term",
    "split_e_term",
    "split_unocc_c_share",
    "split_occ_gt5k_pct",
    "split_worst_scenario_mae",
    "split_worst_excursion_k",
    "conf_p_term",
    "conf_c_term",
    "conf_e_term",
    "conf_unocc_c_share",
    "conf_occ_gt5k_pct",
    "conf_worst_scenario_mae",
    "conf_worst_excursion_k",
    "conf_wins_vs_anchor",
    "policy_ms_per_step",
    "policy_max_ms_per_step",
    "sim_ms_per_step",
    "proj_259200_h",
    "delta_conf_vs_anchor",
    "policy_kwargs",
    "code_hash",
    "git_sha",
    "decision",
    "notes",
]

ANCHOR_CONF_MAE = 0.060621


def compute_sb_ctrl_hash() -> str:
    """Return deterministic 16-hex SHA-256 over all source files in `src/sb_ctrl`."""
    pkg_dir = REPO_ROOT / "src" / "sb_ctrl"
    h = hashlib.sha256()
    for p in sorted(pkg_dir.rglob("*.py")):
        rel = p.relative_to(pkg_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def get_git_revision() -> str:
    """Return short git SHA (with `-dirty` suffix if modified), or `'nogit'`."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not sha:
            return "nogit"
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "nogit"


def atomic_write_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def aggregate_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(episodes)
    return {
        "count": int(len(df)),
        "mae_vs_zero": float(df["mae_vs_zero"].mean()),
        "mean_reward": float(df["mean_reward"].mean()),
        "mean_p_term": float(df["mean_p_term"].mean()),
        "mean_c_term": float(df["mean_c_term"].mean()),
        "mean_e_term": float(df["mean_e_term"].mean()),
        "max_identity_err": float(df["max_identity_err"].max()),
        "occ_energy_share": float(df["occ_energy_share"].mean()),
        "unocc_energy_share": float(df["unocc_energy_share"].mean()),
        "pct_occ_steps_oob": float(df["pct_occ_steps_oob"].mean()),
        "pct_occ_steps_gt5k": float(df["pct_occ_steps_gt5k"].mean()),
        "worst_scenario_mae": float(df["mae_vs_zero"].max()),
        "worst_occ_excursion_k": float(df["worst_occ_excursion_k"].max()),
        "mean_blower_w": float(df["mean_blower_w"].mean()),
        "mean_ac_elec_w": float(df["mean_ac_elec_w"].mean()),
        "mean_pump_w": float(df["mean_pump_w"].mean()),
        "mean_gas_w": float(df["mean_gas_w"].mean()),
        "policy_ms_per_step": float(df["policy_ms_per_step"].mean()),
        "policy_max_ms_per_step": float(df["policy_ms_per_step"].max()),
        "sim_ms_per_step": float(df["sim_ms_per_step"].mean()),
        "projected_259200_h": float(df["projected_259200_h"].mean()),
    }


def upsert_experiment_log(row: dict[str, Any], log_path: pathlib.Path = EXPERIMENT_LOG_PATH) -> pd.DataFrame:
    """Idempotently upsert one row keyed by `run_id` into experiment_log.csv."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {col: row.get(col, "") for col in LOG_COLUMNS}
    if not record["timestamp"]:
        record["timestamp"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if log_path.exists():
        df = pd.read_csv(log_path, dtype={"run_id": str})
        df = df[df["run_id"] != str(record["run_id"])].copy()
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
        df = df.reindex(columns=LOG_COLUMNS)
    else:
        df = pd.DataFrame([record], columns=LOG_COLUMNS)

    tmp = log_path.with_suffix(f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, log_path)
    return df


def seed_anchor_from_eda(eda_json_path: pathlib.Path | None = None) -> None:
    """Seed `anchor_pid_water` into experiment_log.csv directly from Phase 0 EDA."""
    from sb_ctrl.cv import CONF_BUILDINGS, TUNE_BUILDINGS

    path = eda_json_path or (REPORTS_DIR / "eda_summary.json")
    eda = json.loads(path.read_text(encoding="utf-8"))
    episodes = eda["track_a_pid_water_30"]["episodes"]
    for ep in episodes:
        ep.setdefault("scenario_id", f"{ep['building']}/{ep['weather']}")

    tune_eps = [e for e in episodes if e["building"] in TUNE_BUILDINGS]
    conf_eps = [e for e in episodes if e["building"] in CONF_BUILDINGS]
    tune_agg = aggregate_episodes(tune_eps)
    conf_agg = aggregate_episodes(conf_eps)
    full_agg = aggregate_episodes(episodes)

    ROLLOUTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        ROLLOUTS_DIR / "anchor_pid_water.json",
        {"run_id": "anchor_pid_water", "tune": tune_agg, "conf": conf_agg, "full30": full_agg, "episodes": episodes},
    )
    upsert_experiment_log(
        {
            "run_id": "anchor_pid_water",
            "policy_family": "PIDWaterResetPolicy",
            "split": "full30",
            "tune_mae": round(tune_agg["mae_vs_zero"], 6),
            "conf_mae": round(conf_agg["mae_vs_zero"], 6),
            "full30_mae": round(full_agg["mae_vs_zero"], 6),
            "split_p_term": round(full_agg["mean_p_term"], 6),
            "split_c_term": round(full_agg["mean_c_term"], 6),
            "split_e_term": round(full_agg["mean_e_term"], 6),
            "split_unocc_c_share": round(full_agg["unocc_energy_share"], 4),
            "split_occ_gt5k_pct": round(full_agg["pct_occ_steps_gt5k"], 2),
            "split_worst_scenario_mae": round(full_agg["worst_scenario_mae"], 6),
            "split_worst_excursion_k": round(full_agg["worst_occ_excursion_k"], 2),
            "conf_p_term": round(conf_agg["mean_p_term"], 6),
            "conf_c_term": round(conf_agg["mean_c_term"], 6),
            "conf_e_term": round(conf_agg["mean_e_term"], 6),
            "conf_unocc_c_share": round(conf_agg["unocc_energy_share"], 4),
            "conf_occ_gt5k_pct": round(conf_agg["pct_occ_steps_gt5k"], 2),
            "conf_worst_scenario_mae": round(conf_agg["worst_scenario_mae"], 6),
            "conf_worst_excursion_k": round(conf_agg["worst_occ_excursion_k"], 2),
            "conf_wins_vs_anchor": "0/15",
            "policy_ms_per_step": round(full_agg["policy_ms_per_step"], 4),
            "policy_max_ms_per_step": round(full_agg["policy_max_ms_per_step"], 4),
            "sim_ms_per_step": round(full_agg["sim_ms_per_step"], 2),
            "proj_259200_h": round(full_agg["projected_259200_h"], 3),
            "delta_conf_vs_anchor": 0.0,
            "policy_kwargs": "{}",
            "code_hash": "starter_kit",
            "git_sha": get_git_revision(),
            "decision": "ANCHOR",
            "notes": "Phase 0 EDA 30-scenario anchor (zero redundant reruns)",
        }
    )
