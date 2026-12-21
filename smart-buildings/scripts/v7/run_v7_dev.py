"""Stage 7A DEV (`dev-29 + NoFP-6`) benchmark & kill-gate runner for Version 7.

Strictly zero holdout contact (`assert_scenarios_safe` enforced). Evaluates
Schur-stable `src/sb_ctrl_v7/` candidates against locked Stage 4C `V3_Anchor`
and Stage 6A R3 `V6b_PerAhuLead`, checking all seven tightened Stage 7A gates
(`D1–D7`) plus stability and unweighted scheduled-comfort telemetry.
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

from sb_ctrl.experiment import atomic_write_json, compute_sb_ctrl_hash  # noqa: E402
from sb_ctrl.io import (  # noqa: E402
    ensure_simulator_paths,
    load_scenario_env,
    validate_policy_action,
)
from sb_ctrl_v3 import compute_v3_hash  # noqa: E402
from sb_ctrl_v4 import compute_v4_hash  # noqa: E402
from sb_ctrl_v5 import compute_v5_hash  # noqa: E402
from sb_ctrl_v6 import compute_v6_hash  # noqa: E402
from sb_ctrl_v7 import (  # noqa: E402
    SwitchedMPCV11Policy,
    V7A_STABLE_PER_AHU_KWARGS,
    V7B_STABLE_SHARED_KWARGS,
    V7C_STABLE_PER_AHU_BOOST_KWARGS,
    compute_v7_hash,
)
from scripts.v4_stage4a.scenarios import assert_scenarios_safe  # noqa: E402
from scripts.v4_stage4c.run_stage4c import load_stage4c_scenarios  # noqa: E402

V7_DEV_CONFIGS: dict[str, dict[str, Any]] = {
    "V7a_StablePerAhu": {
        "kwargs": dict(V7A_STABLE_PER_AHU_KWARGS),
        "description": (
            "V7a: Primary per-AHU lead + deterministic FlowTretFP + two-sided "
            "Schur P1 + exact-arrival/outer-latch P2 + smooth C^0 P3 + P4a/P4c."
        ),
    },
    "V7b_StableShared": {
        "kwargs": dict(V7B_STABLE_SHARED_KWARGS),
        "description": (
            "V7b: Shared building-level lead + standard return-air + exact same "
            "revised P1 + P2 + P3 + P4a/P4c."
        ),
    },
    "V7c_StablePerAhuBoost": {
        "kwargs": dict(V7C_STABLE_PER_AHU_BOOST_KWARGS),
        "description": (
            "V7c: Exact V7a + decoupled pure cold-preheat 350 K boiler pre-boost "
            "(P4b, <= 1.5 h before freezing arrival when heating is active)."
        ),
    },
}

DEFAULT_CONFIG_ORDER: tuple[str, ...] = (
    "V7a_StablePerAhu",
    "V7b_StableShared",
    "V7c_StablePerAhuBoost",
)

WARM_OR_ASHP_MARKERS: tuple[str, ...] = (
    "phoenix",
    "singapore",
    "riyadh",
    "ashp",
)


def _heaviest_sort_key(job: tuple[dict[str, Any], str]) -> tuple[int, str, str]:
    """Schedule largest buildings first to minimize parallel tail stragglers."""
    sid = str(job[0]["scenario_id"])
    heavy = 0 if ("building_train_2" in sid or "b2_" in sid) else (
        1 if ("building_train_5" in sid or "b5_" in sid or "proc_" in sid) else 2
    )
    return (heavy, sid, job[1])


def _run_episode(
    scen: dict[str, Any],
    cfg_id: str,
    max_steps: int,
    cache_dir: pathlib.Path,
) -> dict[str, Any]:
    """Run or load one cached Stage 7A DEV rollout episode."""
    assert_scenarios_safe([scen])
    v7_hash = compute_v7_hash()
    sid = str(scen["scenario_id"])
    safe_sid = sid.replace("/", "__")
    cache_file = cache_dir / cfg_id / f"{safe_sid}.json"
    if cache_file.exists() and max_steps == 8640:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("v7_hash") == v7_hash and int(cached.get("num_steps", 0)) == 8640:
            return cached

    ensure_simulator_paths()
    t0 = time.perf_counter()
    sdir = (REPO_ROOT / str(scen["scenario_dir"])).resolve()
    env, meta, spec = load_scenario_env(sdir)
    meta_use = dict(meta)
    if scen.get("strip_floor_plan"):
        meta_use["floor_plan"] = None
        meta_use["zone_map"] = None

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

    is_ashp = "ashp" in sid.lower()
    cfg = V7_DEV_CONFIGS[cfg_id]
    pol = SwitchedMPCV11Policy(meta_use, spec, **cfg["kwargs"])
    pol.reset()

    sum_rew = 0.0
    sum_p = 0.0
    sum_c = 0.0
    sum_e = 0.0
    n_occ = 0
    n_oob = 0
    n_gt5k = 0
    worst_k = 0.0
    worst_unweighted_cm_cold_k = 0.0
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
            cm_cold_step = 0.0
            for zr in ri.zone_reward_infos.values():
                tz = float(zr.zone_air_temperature)
                lo = float(zr.heating_setpoint_temperature)
                hi = float(zr.cooling_setpoint_temperature)
                if float(zr.average_occupancy) > 0.0:
                    occ = True
                    exc_step = max(exc_step, lo - tz, tz - hi)
                if lo > 290.0:
                    cm_cold_step = max(cm_cold_step, lo - tz)
            if occ:
                n_occ += 1
                if exc_step > 0.05:
                    n_oob += 1
                if exc_step > 5.0:
                    n_gt5k += 1
                if exc_step > worst_k:
                    worst_k = exc_step
                if cm_cold_step > worst_unweighted_cm_cold_k:
                    worst_unweighted_cm_cold_k = cm_cold_step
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
        "ashp_detected": bool(pol.observer._is_ashp),
        "warm_regime": bool(pol.observer.is_warm_regime),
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
        "worst_unweighted_cm_cold_k": worst_unweighted_cm_cold_k,
        "min_gain_ratio": float(pol.observer.min_gain_ratio),
        "max_gain_ratio": float(pol.observer.max_gain_ratio),
        "max_abs_load_kw": float(pol.observer.max_abs_load_kw),
        "max_coupling_ratio": float(pol.observer.max_coupling_ratio),
        "osc_p2_hits": int(pol.observer.osc_p2_hits),
        "osc_p4_hits": int(pol.observer.osc_p4_hits),
        "persistent_osc_events": int(pol.observer.persistent_osc_events),
        "must_run_saves": int(pol.solver.must_run_saves),
        "ashp_gt180_steps": ashp_gt180,
        "ashp_max_req_kw": ashp_max_kw,
        "policy_ms_per_step": 1000.0 * pol_s / max(n_steps, 1),
        "sim_ms_per_step": 1000.0 * sim_s / max(n_steps, 1),
        "wall_s": round(time.perf_counter() - t0, 2),
        "v2_hash": compute_sb_ctrl_hash(),
        "v3_hash": compute_v3_hash(),
        "v4_hash": compute_v4_hash(),
        "v5_hash": compute_v5_hash(),
        "v6_hash": compute_v6_hash(),
        "v7_hash": v7_hash,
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
    ref_v6b: dict[str, dict[str, Any]] | None,
    all_sids: list[str],
    tune_sids: list[str],
    dev29_sids: list[str],
    nofp_sids: list[str],
) -> dict[str, Any]:
    """Evaluate all seven pre-registered Stage 7A DEV kill gates (`D1–D7`)."""
    b2_id = "proc_shift/b2_fairbanks_m15k"
    b2 = recs[b2_id]
    b2_gt5k = int(b2["gt5k_steps"])
    b2_mae = float(b2["mae_vs_zero"])
    d1_pass = (b2_gt5k <= 10) and (b2_mae <= 0.023500)

    d2_bad_gt5k: list[str] = []
    d2_new_5k: list[str] = []
    d2_osc: list[str] = []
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
        if int(recs[s].get("persistent_osc_events", 0)) > 0:
            d2_osc.append(f"{s}({recs[s]['persistent_osc_events']})")

    nofp_stats = _subset_stats(recs, ref_v3, nofp_sids)
    ch_wk = float(recs["v2_stress/v2_cold_heavy_m15k"]["worst_occ_excursion_k"])
    d2_pass = (
        len(d2_bad_gt5k) == 0
        and len(d2_new_5k) == 0
        and len(d2_osc) == 0
        and nofp_stats["max_gt5k_pct"] == 0.0
        and nofp_stats["max_wk"] <= 4.50
        and ch_wk <= 2.50
    )

    tune_stats = _subset_stats(recs, ref_v3, tune_sids)
    dev29_stats = _subset_stats(recs, ref_v3, dev29_sids)
    d3_pass = (
        tune_stats["delta_pct"] <= -4.00
        and tune_stats["wins_vs_v3"] >= 14
        and dev29_stats["delta_pct"] <= -4.00
        and dev29_stats["wins_vs_v3"] >= 28
        and nofp_stats["delta_pct"] <= -3.50
        and nofp_stats["wins_vs_v3"] == 6
    )

    ashp_ids = ("v2_stress/v2_ashp_atlanta", "v2_stress/v2_ashp_fairbanks")
    ashp_deltas = {
        s: 100.0
        * (float(recs[s]["mae_vs_zero"]) - float(ref_v3[s]["mae_vs_zero"]))
        / max(float(ref_v3[s]["mae_vs_zero"]), 1e-12)
        for s in ashp_ids
    }
    d4_pass = all(v < 0.0 for v in ashp_deltas.values())

    d5_pass = dev29_stats["mean_pol_ms"] <= 5.0

    hashes_ok = (
        compute_sb_ctrl_hash() == "2992711848bcfa11"
        and compute_v3_hash() == "238f96383688d7e3"
        and compute_v4_hash() == "d5418871dc2730fc"
        and compute_v5_hash() == "ef36608fea4efe6a"
        and compute_v6_hash() == "074d6bede30ca821"
    )
    d6_pass = hashes_ok

    d7_regress: list[str] = []
    if ref_v6b is not None:
        for s in all_sids:
            if any(m in s.lower() for m in WARM_OR_ASHP_MARKERS) and s in ref_v6b:
                m6 = float(ref_v6b[s]["mae_vs_zero"])
                m7 = float(recs[s]["mae_vs_zero"])
                dp = 100.0 * (m7 - m6) / max(m6, 1e-12)
                if dp > 0.50:
                    d7_regress.append(f"{s}({dp:+.2f}%)")
    d7_pass = len(d7_regress) == 0

    non_b2_sids = [s for s in all_sids if s != b2_id]
    non_b2_max_wk = max(
        float(recs[s]["worst_occ_excursion_k"]) for s in non_b2_sids
    )

    return {
        "config_id": cid,
        "all_pass": bool(
            d1_pass
            and d2_pass
            and d3_pass
            and d4_pass
            and d5_pass
            and d6_pass
            and d7_pass
        ),
        "D1": {
            "pass": d1_pass,
            "b2_gt5k": b2_gt5k,
            "b2_wk": float(b2["worst_occ_excursion_k"]),
            "b2_mae": b2_mae,
        },
        "D2": {
            "pass": d2_pass,
            "bad_gt5k": d2_bad_gt5k,
            "new_5k": d2_new_5k,
            "osc_events": d2_osc,
            "nofp_max_wk": nofp_stats["max_wk"],
            "cold_heavy_wk": ch_wk,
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
        "D4": {"pass": d4_pass, "ashp_deltas_pct": ashp_deltas},
        "D5": {"pass": d5_pass, "mean_pol_ms": dev29_stats["mean_pol_ms"]},
        "D6": {"pass": d6_pass, "hashes_ok": hashes_ok},
        "D7": {"pass": d7_pass, "warm_ashp_regress": d7_regress},
        "dev29_mean_mae": dev29_stats["mean_mae"],
        "dev29_max_wk": dev29_stats["max_wk"],
        "non_b2_max_wk": non_b2_max_wk,
        "mean_pol_ms": dev29_stats["mean_pol_ms"],
    }


def _select_winner(gate_reports: dict[str, dict[str, Any]]) -> str | None:
    """Apply pre-registered Stage 7A single-winner selection rule."""
    passing = [g for g in gate_reports.values() if g["all_pass"]]
    if not passing:
        return None
    best_mae = min(float(g["dev29_mean_mae"]) for g in passing)
    near_best = [
        g
        for g in passing
        if (float(g["dev29_mean_mae"]) - best_mae) / max(best_mae, 1e-12) <= 0.0015
    ]
    near_best.sort(
        key=lambda g: (
            float(g["non_b2_max_wk"]),
            float(g["dev29_mean_mae"]),
            float(g["mean_pol_ms"]),
        )
    )
    return str(near_best[0]["config_id"])


def main() -> None:
    """Run Stage 7A DEV evaluations and write JSON/Markdown summaries."""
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
        "--stage6a-ref",
        type=pathlib.Path,
        default=REPO_ROOT / "reports" / "v6_stage6a_r3" / "stage6a_summary.json",
    )
    ap.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "reports" / "v7_stage7a" / "cache",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "reports" / "v7_stage7a",
    )
    args = ap.parse_args()

    cfg_ids = [c.strip() for c in str(args.configs).split(",") if c.strip()]
    for cid in cfg_ids:
        if cid not in V7_DEV_CONFIGS:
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
        f"[Stage7A] Running {len(jobs)} episodes ({len(scenarios)} scenarios x "
        f"{len(cfg_ids)} configs), workers={args.workers}, v7_hash={compute_v7_hash()}",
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
                f"wK={rec['worst_occ_excursion_k']:.2f}K "
                f"unw={rec['worst_unweighted_cm_cold_k']:.2f}K | "
                f"osc={rec['osc_p2_hits']}/{rec['osc_p4_hits']}/"
                f"{rec['persistent_osc_events']} | "
                f"pol={rec['policy_ms_per_step']:.2f}ms | {rec['wall_s']:.0f}s",
                flush=True,
            )

    ref_data = json.loads(args.stage4c_ref.read_text(encoding="utf-8"))
    ref_v3 = ref_data["records"]["V3_Anchor"]
    ref_v6b = None
    if args.stage6a_ref.exists():
        v6_data = json.loads(args.stage6a_ref.read_text(encoding="utf-8"))
        ref_v6b = v6_data.get("records", {}).get("V6b_PerAhuLead")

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
    for cid in cfg_ids:
        gate_reports[cid] = _evaluate_d_gates(
            cid,
            records[cid],
            ref_v3,
            ref_v6b,
            all_sids,
            tune_sids,
            dev29_sids,
            nofp_sids,
        )

    selected_winner = _select_winner(gate_reports)
    out_json = {
        "v2_hash": compute_sb_ctrl_hash(),
        "v3_hash": compute_v3_hash(),
        "v4_hash": compute_v4_hash(),
        "v5_hash": compute_v5_hash(),
        "v6_hash": compute_v6_hash(),
        "v7_hash": compute_v7_hash(),
        "wall_total_s": round(time.perf_counter() - t_all, 1),
        "configs": cfg_ids,
        "summary_rows": summary_rows,
        "gate_reports": gate_reports,
        "selected_dev_winner": selected_winner,
        "records": records,
    }
    atomic_write_json(args.out_dir / "stage7a_summary.json", out_json)

    md_lines = [
        "# Stage 7A (`dev-29 + NoFP-6`) Schur-Stable V7 Summary",
        "",
        f"- **`V7_HASH`:** `{compute_v7_hash()}` "
        "(frozen `V2=2992711848bcfa11`, `V3=238f96383688d7e3`, "
        "`V4=d5418871dc2730fc`, `V5=ef36608fea4efe6a`, `V6=074d6bede30ca821`)",
        f"- **Selected Stage 7A DEV Winner:** `{selected_winner}`",
        "",
        "## 1. Aggregate Table (vs Locked Stage 4C `V3_Anchor`)",
        "",
        "| Config | `tune_15` (`N=15`) | `train_proc_8` (`N=8`) | "
        "`v2_stress_6` (`N=6`) | `dev_29_all` (`N=29`) | `nofp_6` (`N=6`) | `pol_ms` |",
        "|---|---|---|---|---|---|---:|",
    ]
    refs = [("V3_Anchor", ref_v3)]
    if ref_v6b is not None:
        refs.append(("V6b_PerAhuLead_R3", ref_v6b))
    for label, ref_map in refs:
        t_s = _subset_stats(ref_map, ref_v3, tune_sids)
        p_s = _subset_stats(ref_map, ref_v3, proc_sids)
        v_s = _subset_stats(ref_map, ref_v3, stress_sids)
        d_s = _subset_stats(ref_map, ref_v3, dev29_sids)
        n_s = _subset_stats(ref_map, ref_v3, nofp_sids)
        md_lines.append(
            f"| `{label}` | `{t_s['mean_mae']:.6f}` (`{t_s['delta_pct']:+.2f}%`, "
            f"{t_s['wins_vs_v3']}/15) | `{p_s['mean_mae']:.6f}` "
            f"(`{p_s['delta_pct']:+.2f}%`, {p_s['wins_vs_v3']}/8) | "
            f"`{v_s['mean_mae']:.6f}` (`{v_s['delta_pct']:+.2f}%`, "
            f"{v_s['wins_vs_v3']}/6) | `{d_s['mean_mae']:.6f}` "
            f"(`{d_s['delta_pct']:+.2f}%`, {d_s['wins_vs_v3']}/29) | "
            f"`{n_s['mean_mae']:.6f}` (`{n_s['delta_pct']:+.2f}%`, "
            f"{n_s['wins_vs_v3']}/6, max wK `{n_s['max_wk']:.2f}K`) | "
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
            f"| **`{cid}`** | `{t_s['mean_mae']:.6f}` (`{t_s['delta_pct']:+.2f}%`, "
            f"{t_s['wins_vs_v3']}/15) | `{p_s['mean_mae']:.6f}` "
            f"(`{p_s['delta_pct']:+.2f}%`, {p_s['wins_vs_v3']}/8) | "
            f"`{v_s['mean_mae']:.6f}` (`{v_s['delta_pct']:+.2f}%`, "
            f"{v_s['wins_vs_v3']}/6) | `{d_s['mean_mae']:.6f}` "
            f"(`{d_s['delta_pct']:+.2f}%`, {d_s['wins_vs_v3']}/29) | "
            f"`{n_s['mean_mae']:.6f}` (`{n_s['delta_pct']:+.2f}%`, "
            f"{n_s['wins_vs_v3']}/6, max wK `{n_s['max_wk']:.2f}K`) | "
            f"`{d_s['mean_pol_ms']:.2f}` |"
        )

    md_lines.extend(["", "## 2. Tightened Stage 7A Kill Gates (`D1–D7`)", ""])
    for cid, gr in gate_reports.items():
        status = "PASS" if gr["all_pass"] else "FAIL"
        md_lines.append(f"### `{cid}` — **`{status}`**")
        for gid in ("D1", "D2", "D3", "D4", "D5", "D6", "D7"):
            md_lines.append(f"- **`{gid}`:** `{gr[gid]}`")
        md_lines.append("")

    md_lines.extend(["## 3. Per-Scenario Breakdown (`dev_29 + nofp_6`)", ""])
    hdr = "| Scenario | V3 MAE | V6b Δ% (wK) | " + " | ".join(
        f"{c} Δ% (>5K, wK, unw)" for c in cfg_ids
    ) + " |"
    sep = "|---|---:|---:|" + "|".join("---" for _ in cfg_ids) + "|"
    md_lines.extend([hdr, sep])
    for s in all_sids:
        v3m = float(ref_v3[s]["mae_vs_zero"])
        if ref_v6b is not None and s in ref_v6b:
            v6d = 100.0 * (float(ref_v6b[s]["mae_vs_zero"]) - v3m) / max(v3m, 1e-12)
            v6col = f"`{v6d:+.2f}%` (`{ref_v6b[s]['worst_occ_excursion_k']:.2f}K`)"
        else:
            v6col = "—"
        cols = []
        for cid in cfg_ids:
            r = records[cid][s]
            cd = 100.0 * (float(r["mae_vs_zero"]) - v3m) / max(v3m, 1e-12)
            cols.append(
                f"`{cd:+.2f}%` ({r['gt5k_steps']}, `{r['worst_occ_excursion_k']:.2f}K`, "
                f"`{r['worst_unweighted_cm_cold_k']:.2f}K`)"
            )
        md_lines.append(
            f"| `{s}` | `{v3m:.5f}` | {v6col} | " + " | ".join(cols) + " |"
        )

    (args.out_dir / "stage7a_summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    print(f"[Stage7A] DONE. Selected winner: {selected_winner}", flush=True)


if __name__ == "__main__":
    main()
