"""Parallel local or SLURM-array policy evaluator with atomic caching & logging."""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import argparse
import json
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import pandas as pd

from sb_ctrl.cv import FOLDS_PATH, load_folds
from sb_ctrl.env_utils import run_rollout
from sb_ctrl.experiment import (
    ANCHOR_CONF_MAE,
    ROLLOUTS_DIR,
    aggregate_episodes,
    atomic_write_json,
    compute_sb_ctrl_hash,
    get_git_revision,
    upsert_experiment_log,
)
from sb_ctrl.io import REPORTS_DIR, REPO_ROOT, configure_runtime_caches, ensure_simulator_paths
from sb_ctrl.policies import get_policy_registry

CACHE_ROOT = REPORTS_DIR / "rollout_cache"


def _init_worker() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[var] = "1"
    configure_runtime_caches()
    ensure_simulator_paths()


def _select_rows(split: str) -> pd.DataFrame:
    folds = load_folds(FOLDS_PATH, include_locked=(split == "audit"))
    if split == "tune_fast":
        sub = folds[folds["is_tune_fast"]].copy()
    elif split == "tune_heldout":
        sub = folds[(folds["tier"] == "tune") & (~folds["is_tune_fast"])].copy()
    elif split == "tune":
        sub = folds[folds["tier"] == "tune"].copy()
    elif split == "conf":
        sub = folds[folds["tier"] == "conf"].copy()
    elif split == "full30":
        sub = folds[folds["tier"].isin(["tune", "conf"])].copy()
    elif split == "audit":
        sub = folds[folds["tier"] == "audit"].copy()
    elif split == "train_proc":
        proc_path = REPORTS_DIR / "train_proc_folds.csv"
        sub = pd.read_csv(proc_path)
    elif split == "v2_stress":
        stress_path = REPORTS_DIR / "v2_stress_folds.csv"
        sub = pd.read_csv(stress_path)
    else:
        raise ValueError(f"Unsupported split: {split}")
    return sub.sort_values("scenario_id").reset_index(drop=True)


def _resolve_policy_class(policy_key: str) -> type[Any]:
    reg = get_policy_registry()
    if policy_key in reg:
        return reg[policy_key]
    ensure_simulator_paths()
    from smart_buildings import evaluate

    if policy_key in evaluate.POLICY_MAP:
        return evaluate.POLICY_MAP[policy_key]
    raise KeyError(f"Unknown policy {policy_key!r}")


def _run_one(args_tuple: tuple[str, str, str, str, int, dict[str, Any]]) -> dict[str, Any]:
    run_id, policy_key, scen_id, scen_dir_rel, max_steps, pol_kwargs = args_tuple
    cache_path = CACHE_ROOT / run_id / f"{scen_id.replace('/', '__')}.json"
    cur_hash = compute_sb_ctrl_hash()
    canonical_kwargs = dict(pol_kwargs)
    if max_steps == 8640 and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("code_hash") == cur_hash
            and cached.get("policy_kwargs") == canonical_kwargs
            and cached.get("policy") == policy_key
        ):
            return cached
        print(
            f"[cache-miss] {run_id}/{scen_id}: hash/kwargs/policy changed; recomputing",
            flush=True,
        )

    policy_cls = _resolve_policy_class(policy_key)
    res = run_rollout(
        policy_cls,
        REPO_ROOT / scen_dir_rel,
        max_steps=max_steps,
        policy_kwargs=canonical_kwargs,
        policy_label=policy_key,
    )
    res["code_hash"] = cur_hash
    res["git_sha"] = get_git_revision()
    res["policy_kwargs"] = canonical_kwargs
    if max_steps == 8640:
        atomic_write_json(cache_path, res)
    return res


def _gather_and_log(
    run_id: str,
    policy_key: str,
    split: str,
    rows: pd.DataFrame,
    decision: str,
    notes: str,
    pol_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    episodes: list[dict[str, Any]] = []
    missing: list[str] = []
    for scen_id in rows["scenario_id"]:
        cp = CACHE_ROOT / run_id / f"{scen_id.replace('/', '__')}.json"
        if not cp.exists():
            missing.append(scen_id)
        else:
            episodes.append(json.loads(cp.read_text(encoding="utf-8")))
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} cached episodes for {run_id}: {missing[:5]}")

    ep_hashes = {e.get("code_hash") for e in episodes if "code_hash" in e}
    ep_kwargs_strs = {json.dumps(e.get("policy_kwargs", {}), sort_keys=True) for e in episodes if "policy_kwargs" in e}
    if len(ep_hashes) > 1:
        raise ValueError(f"Mixed code_hash values across cached episodes for {run_id}: {sorted(ep_hashes)}")
    if len(ep_kwargs_strs) > 1:
        raise ValueError(f"Mixed policy_kwargs across cached episodes for {run_id}: {sorted(ep_kwargs_strs)}")
    if len(ep_hashes) == 0 or len(ep_kwargs_strs) == 0:
        print(f"[warn] {run_id}: one or more legacy episodes lack code_hash/policy_kwargs metadata", flush=True)

    run_hash = next(iter(ep_hashes)) if ep_hashes else compute_sb_ctrl_hash()
    canonical_kwargs = (
        json.loads(next(iter(ep_kwargs_strs)))
        if ep_kwargs_strs
        else dict(pol_kwargs or {})
    )
    kwargs_str = json.dumps(canonical_kwargs, sort_keys=True, separators=(",", ":"))
    git_sha = next((e.get("git_sha") for e in episodes if e.get("git_sha")), get_git_revision())

    tier_map = dict(zip(rows["scenario_id"], rows["tier"]))
    tune_eps = [e for e in episodes if tier_map.get(e["scenario_id"]) == "tune"]
    conf_eps = [e for e in episodes if tier_map.get(e["scenario_id"]) == "conf"]

    overall_agg = aggregate_episodes(episodes)
    tune_agg = aggregate_episodes(tune_eps) if tune_eps else {}
    conf_agg = aggregate_episodes(conf_eps) if conf_eps else {}

    # Compare conf wins against anchor_pid_water ONLY when conf episodes exist
    conf_wins_str = ""
    delta_conf: float | str = ""
    anchor_path = ROLLOUTS_DIR / "anchor_pid_water.json"
    if conf_eps and anchor_path.exists():
        anchor_eps = {
            e["scenario_id"]: e["mae_vs_zero"]
            for e in json.loads(anchor_path.read_text(encoding="utf-8"))["episodes"]
        }
        wins = sum(1 for e in conf_eps if e["mae_vs_zero"] < anchor_eps.get(e["scenario_id"], 1e9))
        conf_wins_str = f"{wins}/{len(conf_eps)}"
        delta_conf = round(conf_agg["mae_vs_zero"] - ANCHOR_CONF_MAE, 6)

    payload = {
        "run_id": run_id,
        "policy": policy_key,
        "policy_kwargs": canonical_kwargs,
        "code_hash": run_hash,
        "git_sha": git_sha,
        "split": split,
        "overall": overall_agg,
        "tune": tune_agg,
        "conf": conf_agg,
        "episodes": episodes,
    }
    ROLLOUTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ROLLOUTS_DIR / f"{run_id}.json", payload)

    upsert_experiment_log(
        {
            "run_id": run_id,
            "policy_family": policy_key,
            "split": split,
            "tune_mae": round(tune_agg["mae_vs_zero"], 6) if tune_agg else "",
            "conf_mae": round(conf_agg["mae_vs_zero"], 6) if conf_agg else "",
            "full30_mae": round(overall_agg["mae_vs_zero"], 6) if split == "full30" else "",
            "split_p_term": round(overall_agg["mean_p_term"], 6),
            "split_c_term": round(overall_agg["mean_c_term"], 6),
            "split_e_term": round(overall_agg["mean_e_term"], 6),
            "split_unocc_c_share": round(overall_agg["unocc_energy_share"], 4),
            "split_occ_gt5k_pct": round(overall_agg["pct_occ_steps_gt5k"], 2),
            "split_worst_scenario_mae": round(overall_agg["worst_scenario_mae"], 6),
            "split_worst_excursion_k": round(overall_agg["worst_occ_excursion_k"], 2),
            "conf_p_term": round(conf_agg["mean_p_term"], 6) if conf_agg else "",
            "conf_c_term": round(conf_agg["mean_c_term"], 6) if conf_agg else "",
            "conf_e_term": round(conf_agg["mean_e_term"], 6) if conf_agg else "",
            "conf_unocc_c_share": round(conf_agg["unocc_energy_share"], 4) if conf_agg else "",
            "conf_occ_gt5k_pct": round(conf_agg["pct_occ_steps_gt5k"], 2) if conf_agg else "",
            "conf_worst_scenario_mae": round(conf_agg["worst_scenario_mae"], 6) if conf_agg else "",
            "conf_worst_excursion_k": round(conf_agg["worst_occ_excursion_k"], 2) if conf_agg else "",
            "conf_wins_vs_anchor": conf_wins_str,
            "policy_ms_per_step": round(overall_agg["policy_ms_per_step"], 4),
            "policy_max_ms_per_step": round(overall_agg["policy_max_ms_per_step"], 4),
            "sim_ms_per_step": round(overall_agg["sim_ms_per_step"], 2),
            "proj_259200_h": round(overall_agg["projected_259200_h"], 3),
            "delta_conf_vs_anchor": delta_conf,
            "policy_kwargs": kwargs_str,
            "code_hash": run_hash,
            "git_sha": git_sha,
            "decision": decision,
            "notes": notes,
        }
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate policy on frozen CV split.")
    parser.add_argument("--policy", required=True)
    parser.add_argument(
        "--split",
        default="tune_fast",
        choices=["tune_fast", "tune_heldout", "tune", "conf", "full30", "train_proc", "audit", "v2_stress"],
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--policy-kwargs-json", default="{}")
    parser.add_argument("--task-index", type=int, default=None, help="SLURM array index (writes atomic JSON only)")
    parser.add_argument("--gather", action="store_true", help="Aggregate cached JSONs and update experiment_log.csv")
    parser.add_argument("--decision", default="EVALUATED")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    configure_runtime_caches()
    ensure_simulator_paths()
    rows = _select_rows(args.split)
    pol_kwargs = json.loads(args.policy_kwargs_json)

    if args.task_index is not None:
        if args.task_index < 0 or args.task_index >= len(rows):
            raise IndexError(f"task-index {args.task_index} out of range for {len(rows)} scenarios")
        row = rows.iloc[args.task_index]
        res = _run_one((args.run_id, args.policy, row["scenario_id"], row["scenario_dir"], args.steps, pol_kwargs))
        print(
            f"[task {args.task_index}] {row['scenario_id']}: MAE={res['mae_vs_zero']:.5f} "
            f"(p={res['mean_p_term']:.5f}, c={res['mean_c_term']:.5f}, e={res['mean_e_term']:.5f}, "
            f">5K={res['pct_occ_steps_gt5k']:.2f}%, pol={res['policy_ms_per_step']:.3f}ms)",
            flush=True,
        )
        return

    if args.gather:
        payload = _gather_and_log(args.run_id, args.policy, args.split, rows, args.decision, args.notes, pol_kwargs)
        print(json.dumps({"run_id": args.run_id, "overall": payload["overall"]}, indent=2), flush=True)
        return

    tasks = [
        (args.run_id, args.policy, row["scenario_id"], row["scenario_dir"], args.steps, pol_kwargs)
        for _, row in rows.iterrows()
    ]
    print(f"Running {len(tasks)} scenarios for {args.run_id} ({args.policy}, split={args.split})...", flush=True)
    t0 = time.perf_counter()

    # Warm Numba cache in main process if anything is uncached
    results: list[dict[str, Any]] = []
    if args.workers <= 1 or len(tasks) == 1:
        for t in tasks:
            r = _run_one(t)
            results.append(r)
            print(f"  {r['scenario_id']:30s} MAE={r['mae_vs_zero']:.5f} ({r['wall_s']:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
            futs = {ex.submit(_run_one, t): t[2] for t in tasks}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(
                    f"  [{len(results):2d}/{len(tasks)}] {r['scenario_id']:30s} "
                    f"MAE={r['mae_vs_zero']:.5f} p={r['mean_p_term']:.5f} "
                    f"c={r['mean_c_term']:.5f} e={r['mean_e_term']:.5f} "
                    f">5K={r['pct_occ_steps_gt5k']:.1f}% ({r['wall_s']:.1f}s, "
                    f"elapsed={time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )

    if args.steps == 8640:
        payload = _gather_and_log(args.run_id, args.policy, args.split, rows, args.decision, args.notes, pol_kwargs)
        print("AGGREGATE:", json.dumps(payload["overall"], indent=2), flush=True)
    else:
        print("Smoke aggregate:", json.dumps(aggregate_episodes(results), indent=2), flush=True)


if __name__ == "__main__":
    main()
