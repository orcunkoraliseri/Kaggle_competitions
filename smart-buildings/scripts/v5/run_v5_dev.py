"""Stage 5A DEV validation (`dev_29 + nofp_6`) & Experiment E1 (`OptSplitV4`) runner.

Evaluates four configurations across all 35 safe DEV scenarios (`dev_29` + `nofp_6`,
hard-rejecting `conf`, `audit`, and `fresh_holdout` via `assert_scenarios_safe`):
  - `V5a_BellmanDefer`: `SwitchedMPCV9Policy` (`V5A_KWARGS`)
  - `V5b_BellmanJensen`: `SwitchedMPCV9Policy` (`V5B_KWARGS`)
  - `OptSplitV4`: Public Apache-2.0 `fhjzwh/...optsplitv4-public-exact-0-00916` (E1)
  - `OptSplitV4_ReleaseOff`: `OptSplitV4` with per-zone vacancy release disabled (E1)

Compares V5a/V5b directly against locked Stage 4C `V3_Anchor` and `V4_Clean_Full`
baselines in `reports/v4_stage4c/stage4c_summary.json` and evaluates all six
pre-registered Stage 5A kill gates (`D1–D6`) from `reports/v5_preregistration.md`.
"""

from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
for _p in (SRC_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json, compute_sb_ctrl_hash
from sb_ctrl.io import ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl_v3 import compute_v3_hash
from sb_ctrl_v4 import compute_v4_hash
from sb_ctrl_v5 import SwitchedMPCV9Policy, V5A_KWARGS, V5B_KWARGS, compute_v5_hash
from scripts.v4_stage4a.scenarios import assert_scenarios_safe
from scripts.v4_stage4c.run_stage4c import load_stage4c_scenarios
from scripts.v5.e1_public_ref.optsplitv4_wrapper import OptSplitV4BenchPolicy

V5_DEV_CONFIGS: dict[str, dict[str, Any]] = {
    "V5a_BellmanDefer": {
        "kind": "v9",
        "kwargs": dict(V5A_KWARGS),
        "description": "V5a: V4 + stale heat_m fix + symmetric H=12 Bellman deferment",
    },
    "V5b_BellmanJensen": {
        "kind": "v9",
        "kwargs": dict(V5B_KWARGS),
        "description": "V5b: V5a + zero-parameter sigma_innov Gaussian Jensen expectation",
    },
    "OptSplitV4": {
        "kind": "optsplitv4",
        "kwargs": {"release_off": False},
        "description": "E1 Public Ref: Apache-2.0 OptSplitV4 (claimed LB 0.00916)",
    },
    "OptSplitV4_ReleaseOff": {
        "kind": "optsplitv4",
        "kwargs": {"release_off": True},
        "description": "E1 Ablation: OptSplitV4 with per-zone vacancy release disabled",
    },
}

DEFAULT_CONFIG_ORDER: tuple[str, ...] = (
    "V5a_BellmanDefer",
    "V5b_BellmanJensen",
    "OptSplitV4",
    "OptSplitV4_ReleaseOff",
)


def _safe_name(scenario_id: str) -> str:
    """Convert scenario ID into a filesystem-safe token."""
    return scenario_id.replace("/", "__")


def _heaviest_sort_key(pair: tuple[dict[str, Any], str]) -> tuple[int, str, str]:
    """Schedule large buildings first to avoid straggler tail on 32-CPU workers."""
    sc, cfg_id = pair
    sid = str(sc["scenario_id"])
    if "train_2" in sid or "b2_" in sid:
        bucket = 0
    elif "train_5" in sid or "b5_" in sid:
        bucket = 1
    elif "proc_" in sid or "v2_cold" in sid:
        bucket = 2
    else:
        bucket = 3
    return (bucket, sid, cfg_id)


def _run_episode(
    scen: dict[str, Any],
    cfg_id: str,
    max_steps: int,
    cache_dir: pathlib.Path,
) -> dict[str, Any]:
    """Run one safe DEV episode (with resume cache) and return full metrics.

    Args:
        scen: Safe DEV scenario dictionary.
        cfg_id: Key in `V5_DEV_CONFIGS`.
        max_steps: Maximum simulation steps (`8640` for full 30-day episode).
        cache_dir: Directory for atomic per-episode JSON caches.

    Returns:
        Metrics dictionary matching `stage4c_summary.json` schema plus guard stats.
    """
    assert_scenarios_safe([scen])
    cfg = V5_DEV_CONFIGS[cfg_id]
    sid = str(scen["scenario_id"])
    cache_file = cache_dir / f"{cfg_id}__{_safe_name(sid)}.json"
    v5_hash = compute_v5_hash()
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if (
            int(cached.get("num_steps", 0)) == max_steps
            and cached.get("config_id") == cfg_id
            and (cfg["kind"] != "v9" or cached.get("v5_hash") == v5_hash)
        ):
            return cached

    ensure_simulator_paths()
    t0 = time.perf_counter()
    sdir = (REPO_ROOT / str(scen["scenario_dir"])).resolve()
    env, meta, spec = load_scenario_env(sdir)
    if bool(scen.get("strip_floor_plan", False)):
        meta = dict(meta)
        meta["floor_plan"] = None
        meta["zone_map"] = None

    hs_name = type(env.building.simulator.hvac.hot_water_system._heat_source).__name__
    is_ashp = hs_name == "AirSourceHeatPump"

    last_ri: list[Any] = [None]
    last_rr: list[Any] = [None]
    orig_get_ri = env.get_reward_info_and_response

    def _hook() -> tuple[Any, Any]:
        ri_v, rr_v = orig_get_ri()
        last_ri[0] = ri_v
        last_rr[0] = rr_v
        return ri_v, rr_v

    env.get_reward_info_and_response = _hook
    obs, _ = env.reset()

    if cfg["kind"] == "v9":
        pol: Any = SwitchedMPCV9Policy(dict(meta), spec, **cfg["kwargs"])
    else:
        pol = OptSplitV4BenchPolicy(dict(meta), spec, **cfg["kwargs"])
    pol.reset()

    sum_rew = 0.0
    sum_p = 0.0
    sum_c = 0.0
    sum_e = 0.0
    n_occ = 0
    n_oob = 0
    n_gt5k = 0
    worst_k = 0.0
    ashp_gt180 = 0
    ashp_max_kw = 0.0
    pol_s = 0.0
    sim_s = 0.0

    for step in range(max_steps):
        tp0 = time.perf_counter()
        act = pol.select_action(obs)
        pol_s += time.perf_counter() - tp0
        validate_policy_action(act, spec)

        ts0 = time.perf_counter()
        obs, rew, term, trunc, _ = env.step(act)
        sim_s += time.perf_counter() - ts0
        sum_rew += float(rew)

        ri = last_ri[0]
        rr = last_rr[0]
        if rr is not None:
            sum_p += float(getattr(rr, "productivity_reward", 0.0))
            sum_c += float(getattr(rr, "carbon_cost", 0.0))
            sum_e += float(getattr(rr, "electricity_energy_cost", 0.0)) + float(
                getattr(rr, "natural_gas_energy_cost", 0.0)
            )
        if ri is not None:
            occ = False
            exc_step = 0.0
            for zr in ri.zone_reward_infos.values():
                if float(zr.average_occupancy) > 0.0:
                    occ = True
                    tz = float(zr.zone_air_temperature)
                    lo = float(zr.heating_setpoint_temperature)
                    hi = float(zr.cooling_setpoint_temperature)
                    exc_step = max(exc_step, lo - tz, tz - hi)
            if occ:
                n_occ += 1
                if exc_step > 0.05:
                    n_oob += 1
                if exc_step > 5.0:
                    n_gt5k += 1
                if exc_step > worst_k:
                    worst_k = exc_step
            if is_ashp:
                q_req = 0.0
                for b_info in ri.boiler_reward_infos.values():
                    q_req += float(getattr(b_info, "natural_gas_heating_rate", 0.0))
                if q_req > ashp_max_kw * 1000.0:
                    ashp_max_kw = q_req / 1000.0
                if q_req > 180000.0:
                    ashp_gt180 += 1
        if term or trunc:
            break

    n_steps = step + 1
    rec: dict[str, Any] = {
        "config_id": cfg_id,
        "scenario_id": sid,
        "subset_tag": str(scen.get("subset_tag", scen.get("tier", "tune"))),
        "tier": str(scen.get("tier", "tune")),
        "strip_floor_plan": bool(scen.get("strip_floor_plan", False)),
        "is_ashp": is_ashp,
        "num_steps": n_steps,
        "mae_vs_zero": -sum_rew / max(n_steps, 1),
        "mean_reward": sum_rew / max(n_steps, 1),
        "mean_p_term": sum_p / max(n_steps, 1),
        "mean_c_term": sum_c / max(n_steps, 1),
        "mean_e_term": sum_e / max(n_steps, 1),
        "occ_steps": n_occ,
        "oob_steps": n_oob,
        "gt5k_steps": n_gt5k,
        "pct_occ_steps_oob": 100.0 * n_oob / max(n_occ, 1),
        "pct_occ_steps_gt5k": 100.0 * n_gt5k / max(n_occ, 1),
        "worst_occ_excursion_k": worst_k,
        "ashp_gt180_steps": ashp_gt180,
        "ashp_max_req_kw": ashp_max_kw,
        "policy_ms_per_step": 1000.0 * pol_s / max(n_steps, 1),
        "sim_ms_per_step": 1000.0 * sim_s / max(n_steps, 1),
        "wall_s": round(time.perf_counter() - t0, 2),
        "bellman_eval_ahu_steps": int(getattr(pol, "bellman_eval_ahu_steps", 0)),
        "bellman_override_ahu_steps": int(
            getattr(pol, "bellman_override_ahu_steps", 0)
        ),
        "occ_ahu_steps": int(getattr(pol, "occ_ahu_steps", 0)),
        "v2_hash": compute_sb_ctrl_hash(),
        "v3_hash": compute_v3_hash(),
        "v4_hash": compute_v4_hash(),
        "v5_hash": v5_hash,
    }
    atomic_write_json(cache_file, rec)
    return rec


def _subset_stats(
    recs: dict[str, dict[str, Any]],
    ref_v3: dict[str, dict[str, Any]],
    sids: list[str],
) -> dict[str, Any]:
    """Compute paired mean MAE, delta vs V3, win count, max >5K%, and max wK."""
    maes = [float(recs[s]["mae_vs_zero"]) for s in sids]
    v3_maes = [float(ref_v3[s]["mae_vs_zero"]) for s in sids]
    mean_m = float(np.mean(maes))
    mean_v3 = float(np.mean(v3_maes))
    delta_pct = 100.0 * (mean_m - mean_v3) / max(mean_v3, 1e-12)
    wins = sum(1 for m, b in zip(maes, v3_maes) if m < b)
    max_gt5k = max(float(recs[s]["pct_occ_steps_gt5k"]) for s in sids)
    max_wk = max(float(recs[s]["worst_occ_excursion_k"]) for s in sids)
    mean_ms = float(np.mean([float(recs[s]["policy_ms_per_step"]) for s in sids]))
    return {
        "n": len(sids),
        "mean_mae": mean_m,
        "v3_mean_mae": mean_v3,
        "delta_pct": delta_pct,
        "wins_vs_v3": wins,
        "max_gt5k_pct": max_gt5k,
        "max_wk": max_wk,
        "mean_pol_ms": mean_ms,
    }


def _evaluate_d_gates(
    cid: str,
    recs: dict[str, dict[str, Any]],
    ref_v3: dict[str, dict[str, Any]],
    ref_v4: dict[str, dict[str, Any]],
    all_sids: list[str],
    tune_sids: list[str],
    dev29_sids: list[str],
    nofp_sids: list[str],
) -> dict[str, Any]:
    """Evaluate all six pre-registered Stage 5A DEV kill gates (`D1–D6`)."""
    b2_id = "proc_shift/b2_fairbanks_m15k"
    b2 = recs[b2_id]
    b2_gt5k = int(b2["gt5k_steps"])
    b2_mae = float(b2["mae_vs_zero"])
    d1_pass = (b2_gt5k <= 99) and (b2_mae <= 0.023787)

    # D2: tail non-regression on all 35 scenarios
    d2_bad_gt5k: list[str] = []
    d2_new_5k: list[str] = []
    for s in all_sids:
        v3_steps = int(
            round(
                float(ref_v3[s]["pct_occ_steps_gt5k"])
                * float(ref_v3[s]["occ_steps"])
                / 100.0
            )
        )
        c_steps = int(recs[s]["gt5k_steps"])
        if c_steps > v3_steps:
            d2_bad_gt5k.append(f"{s}({c_steps}>{v3_steps})")
        if (
            float(ref_v3[s]["worst_occ_excursion_k"]) < 5.0
            and float(recs[s]["worst_occ_excursion_k"]) >= 5.0
        ):
            d2_new_5k.append(f"{s}({recs[s]['worst_occ_excursion_k']:.2f}K)")
    nofp_stats = _subset_stats(recs, ref_v3, nofp_sids)
    d2_pass = (
        len(d2_bad_gt5k) == 0
        and len(d2_new_5k) == 0
        and nofp_stats["max_gt5k_pct"] == 0.0
        and nofp_stats["max_wk"] <= 5.0
    )

    tune_stats = _subset_stats(recs, ref_v3, tune_sids)
    dev29_stats = _subset_stats(recs, ref_v3, dev29_sids)
    d3_pass = (
        tune_stats["delta_pct"] <= -0.90
        and tune_stats["wins_vs_v3"] >= 13
        and dev29_stats["delta_pct"] <= -0.50
        and dev29_stats["wins_vs_v3"] >= 22
        and nofp_stats["delta_pct"] <= -1.00
        and nofp_stats["wins_vs_v3"] >= 5
    )

    v4_dev29_mae = float(np.mean([float(ref_v4[s]["mae_vs_zero"]) for s in dev29_sids]))
    d4_limit = v4_dev29_mae * 1.0015
    d4_pass = dev29_stats["mean_mae"] <= d4_limit

    d5_pass = dev29_stats["mean_pol_ms"] <= 4.0

    # D6: blast radius (guard fires on <= 5.0% of occupied AHU-steps on tune_15)
    eval_sum = sum(int(recs[s].get("bellman_eval_ahu_steps", 0)) for s in tune_sids)
    over_sum = sum(int(recs[s].get("bellman_override_ahu_steps", 0)) for s in tune_sids)
    occ_sum = sum(int(recs[s].get("occ_ahu_steps", 0)) for s in tune_sids)
    fire_pct = 100.0 * eval_sum / max(occ_sum, 1)
    over_pct = 100.0 * over_sum / max(occ_sum, 1)
    hashes_ok = (
        compute_sb_ctrl_hash() == "2992711848bcfa11"
        and compute_v3_hash() == "238f96383688d7e3"
        and compute_v4_hash() == "d5418871dc2730fc"
    )
    d6_pass = (fire_pct <= 5.0) and hashes_ok

    all_pass = all((d1_pass, d2_pass, d3_pass, d4_pass, d5_pass, d6_pass))
    return {
        "config_id": cid,
        "all_pass": all_pass,
        "D1": {"pass": d1_pass, "b2_gt5k": b2_gt5k, "b2_mae": b2_mae},
        "D2": {
            "pass": d2_pass,
            "bad_gt5k": d2_bad_gt5k,
            "new_5k": d2_new_5k,
            "nofp_max_wk": nofp_stats["max_wk"],
        },
        "D3": {
            "pass": d3_pass,
            "tune_delta_pct": tune_stats["delta_pct"],
            "tune_wins": tune_stats["wins_vs_v3"],
            "dev29_delta_pct": dev29_stats["delta_pct"],
            "dev29_wins": dev29_stats["wins_vs_v3"],
            "nofp_delta_pct": nofp_stats["delta_pct"],
            "nofp_wins": nofp_stats["wins_vs_v3"],
        },
        "D4": {
            "pass": d4_pass,
            "dev29_mae": dev29_stats["mean_mae"],
            "v4_limit": d4_limit,
        },
        "D5": {"pass": d5_pass, "mean_pol_ms": dev29_stats["mean_pol_ms"]},
        "D6": {
            "pass": d6_pass,
            "tune_fire_pct": fire_pct,
            "tune_override_pct": over_pct,
            "hashes_ok": hashes_ok,
        },
        "dev29_mean_mae": dev29_stats["mean_mae"],
        "dev29_max_wk": dev29_stats["max_wk"],
    }


def main() -> None:
    """Run Stage 5A DEV & Experiment E1 evaluations and write summaries."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", default=",".join(DEFAULT_CONFIG_ORDER))
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument(
        "--stage4c-ref",
        type=pathlib.Path,
        default=REPO_ROOT / "reports" / "v4_stage4c" / "stage4c_summary.json",
    )
    ap.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "reports" / "v5_stage5a" / "cache",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "reports" / "v5_stage5a",
    )
    args = ap.parse_args()

    cfg_ids = [c.strip() for c in str(args.configs).split(",") if c.strip()]
    for cid in cfg_ids:
        if cid not in V5_DEV_CONFIGS:
            raise ValueError(f"Unknown config id: {cid}")

    scenarios = load_stage4c_scenarios(include_nofp6=True)
    assert_scenarios_safe(scenarios)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    jobs = sorted(
        [(sc, cid) for sc in scenarios for cid in cfg_ids],
        key=_heaviest_sort_key,
    )
    print(
        f"[Stage5A+E1] Running {len(jobs)} episodes ({len(scenarios)} scenarios x "
        f"{len(cfg_ids)} configs), workers={args.workers}, v5_hash={compute_v5_hash()}",
        flush=True,
    )

    records: dict[str, dict[str, dict[str, Any]]] = {cid: {} for cid in cfg_ids}
    done_n = 0
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
        futs = {
            pool.submit(_run_episode, sc, cid, int(args.steps), args.cache_dir): (
                sc["scenario_id"],
                cid,
            )
            for sc, cid in jobs
        }
        for fut in as_completed(futs):
            sid, cid = futs[fut]
            rec = fut.result()
            records[cid][sid] = rec
            done_n += 1
            print(
                f"  [{done_n:3d}/{len(jobs)}] {cid:21s} | {sid:36s} | "
                f"MAE={rec['mae_vs_zero']:.6f} | >5K={rec['gt5k_steps']:3d} "
                f"({rec['pct_occ_steps_gt5k']:.3f}%) | wK={rec['worst_occ_excursion_k']:.2f}K | "
                f"pol={rec['policy_ms_per_step']:.2f}ms | {rec['wall_s']:.0f}s",
                flush=True,
            )

    ref_data = json.loads(args.stage4c_ref.read_text(encoding="utf-8"))
    ref_v3 = ref_data["records"]["V3_Anchor"]
    ref_v4 = ref_data["records"]["V4_Clean_Full"]

    all_sids = [sc["scenario_id"] for sc in scenarios]
    tune_sids = [sc["scenario_id"] for sc in scenarios if sc["subset_tag"] == "tune"]
    proc_sids = [
        sc["scenario_id"] for sc in scenarios if sc["subset_tag"] == "train_proc"
    ]
    stress_sids = [
        sc["scenario_id"] for sc in scenarios if sc["subset_tag"] == "v2_stress"
    ]
    dev29_sids = tune_sids + proc_sids + stress_sids
    nofp_sids = [sc["scenario_id"] for sc in scenarios if sc["subset_tag"] == "nofp_6"]

    summary_rows: dict[str, dict[str, Any]] = {}
    for cid in cfg_ids:
        summary_rows[cid] = {
            "tune_15": _subset_stats(records[cid], ref_v3, tune_sids),
            "train_proc_8": _subset_stats(records[cid], ref_v3, proc_sids),
            "v2_stress_6": _subset_stats(records[cid], ref_v3, stress_sids),
            "dev_29_all": _subset_stats(records[cid], ref_v3, dev29_sids),
            "nofp_6": _subset_stats(records[cid], ref_v3, nofp_sids),
        }

    gate_reports: dict[str, Any] = {}
    for cid in ("V5a_BellmanDefer", "V5b_BellmanJensen"):
        if cid in records:
            gate_reports[cid] = _evaluate_d_gates(
                cid,
                records[cid],
                ref_v3,
                ref_v4,
                all_sids,
                tune_sids,
                dev29_sids,
                nofp_sids,
            )

    passing = [g for g in gate_reports.values() if g["all_pass"]]
    passing.sort(key=lambda g: (g["dev29_mean_mae"], g["dev29_max_wk"]))
    selected_winner = passing[0]["config_id"] if passing else None

    out_json = {
        "v2_hash": compute_sb_ctrl_hash(),
        "v3_hash": compute_v3_hash(),
        "v4_hash": compute_v4_hash(),
        "v5_hash": compute_v5_hash(),
        "wall_total_s": round(time.perf_counter() - t_all, 1),
        "configs": cfg_ids,
        "summary_rows": summary_rows,
        "gate_reports": gate_reports,
        "selected_dev_winner": selected_winner,
        "records": records,
    }
    atomic_write_json(args.out_dir / "stage5a_summary.json", out_json)

    # Render crisp markdown summary
    md_lines = [
        "# Stage 5A (`dev-29 + NoFP-6`) & Experiment E1 (`OptSplitV4`) Summary",
        "",
        f"- **`V5_HASH`:** `{compute_v5_hash()}` (frozen `V2=2992711848bcfa11`, `V3=238f96383688d7e3`, `V4=d5418871dc2730fc`)",
        f"- **Selected Stage 5A DEV Winner:** `{selected_winner}`",
        "",
        "## 1. Aggregate Table (vs Locked Stage 4C `V3_Anchor`)",
        "",
        "| Config | `tune_15` (`N=15`) | `train_proc_8` (`N=8`) | `v2_stress_6` (`N=6`) | `dev_29_all` (`N=29`) | `nofp_6` (`N=6`) | `pol_ms` |",
        "|---|---|---|---|---|---|---:|",
    ]
    for label, ref_map in (("V3_Anchor", ref_v3), ("V4_Clean_Full", ref_v4)):
        t_s = _subset_stats(ref_map, ref_v3, tune_sids)
        p_s = _subset_stats(ref_map, ref_v3, proc_sids)
        v_s = _subset_stats(ref_map, ref_v3, stress_sids)
        d_s = _subset_stats(ref_map, ref_v3, dev29_sids)
        n_s = _subset_stats(ref_map, ref_v3, nofp_sids)
        md_lines.append(
            f"| `{label}` | `{t_s['mean_mae']:.6f}` (`{t_s['delta_pct']:+.2f}%`, {t_s['wins_vs_v3']}/15) | "
            f"`{p_s['mean_mae']:.6f}` (`{p_s['delta_pct']:+.2f}%`, {p_s['wins_vs_v3']}/8) | "
            f"`{v_s['mean_mae']:.6f}` (`{v_s['delta_pct']:+.2f}%`, {v_s['wins_vs_v3']}/6) | "
            f"`{d_s['mean_mae']:.6f}` (`{d_s['delta_pct']:+.2f}%`, {d_s['wins_vs_v3']}/29) | "
            f"`{n_s['mean_mae']:.6f}` (`{n_s['delta_pct']:+.2f}%`, {n_s['wins_vs_v3']}/6, >5K `{n_s['max_gt5k_pct']:.3f}%`) | "
            f"`{d_s['mean_pol_ms']:.2f}` |"
        )
    for cid in cfg_ids:
        sr = summary_rows[cid]
        t_s, p_s, v_s, d_s, n_s = (
            sr["tune_15"],
            sr["train_proc_8"],
            sr["v2_stress_6"],
            sr["dev_29_all"],
            sr["nofp_6"],
        )
        md_lines.append(
            f"| **`{cid}`** | `{t_s['mean_mae']:.6f}` (`{t_s['delta_pct']:+.2f}%`, {t_s['wins_vs_v3']}/15) | "
            f"`{p_s['mean_mae']:.6f}` (`{p_s['delta_pct']:+.2f}%`, {p_s['wins_vs_v3']}/8) | "
            f"`{v_s['mean_mae']:.6f}` (`{v_s['delta_pct']:+.2f}%`, {v_s['wins_vs_v3']}/6) | "
            f"`{d_s['mean_mae']:.6f}` (`{d_s['delta_pct']:+.2f}%`, {d_s['wins_vs_v3']}/29) | "
            f"`{n_s['mean_mae']:.6f}` (`{n_s['delta_pct']:+.2f}%`, {n_s['wins_vs_v3']}/6, >5K `{n_s['max_gt5k_pct']:.3f}%`) | "
            f"`{d_s['mean_pol_ms']:.2f}` |"
        )

    md_lines.extend(["", "## 2. Pre-Registered Stage 5A Kill Gates (`D1–D6`)", ""])
    for cid, gr in gate_reports.items():
        status = "PASS" if gr["all_pass"] else "FAIL"
        md_lines.append(f"### `{cid}` — **`{status}`**")
        for gid in ("D1", "D2", "D3", "D4", "D5", "D6"):
            md_lines.append(f"- **`{gid}`:** `{gr[gid]}`")
        md_lines.append("")

    md_lines.extend(["## 3. Per-Scenario Breakdown (`dev_29 + nofp_6`)", ""])
    hdr = "| Scenario | V3 MAE | V4 Δ% | " + " | ".join(
        f"{c} Δ% (>5K, wK)" for c in cfg_ids
    ) + " |"
    sep = "|---|---:|---:|" + "|".join("---" for _ in cfg_ids) + "|"
    md_lines.extend([hdr, sep])
    for s in all_sids:
        v3m = float(ref_v3[s]["mae_vs_zero"])
        v4d = 100.0 * (float(ref_v4[s]["mae_vs_zero"]) - v3m) / max(v3m, 1e-12)
        cols = []
        for cid in cfg_ids:
            r = records[cid][s]
            cd = 100.0 * (float(r["mae_vs_zero"]) - v3m) / max(v3m, 1e-12)
            cols.append(
                f"`{cd:+.2f}%` ({r['gt5k_steps']}, `{r['worst_occ_excursion_k']:.2f}K`)"
            )
        md_lines.append(f"| `{s}` | `{v3m:.5f}` | `{v4d:+.2f}%` | " + " | ".join(cols) + " |")

    (args.out_dir / "stage5a_summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    print(f"[Stage5A+E1] DONE. Selected winner: {selected_winner}", flush=True)


if __name__ == "__main__":
    main()
