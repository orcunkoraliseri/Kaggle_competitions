"""Stage 4C full `dev-29 + NoFP-6` validation runner & summarizer for `sb_ctrl_v4`.

Evaluates three clean paired configurations across all 29 development scenarios
(`tune-15`, `train_proc-8`, `v2_stress-6`) plus 6 blind `floor_plan=None` copies
of `tune_fast_6` (`35` scenarios × `3` configs = `105` full 30-day episodes, zero
`conf-15` / `audit-18` holdout contact):
  - `V3_Anchor`: Frozen V3 Slot A (`SwitchedMPCV7Policy`, `238f96383688d7e3`).
  - `V4_PurePhysics`: `SwitchedMPCV8Policy` with `TsaEchoFix + FlowTret +
    PrecondArrivalHold` (no `EdgeDrain`).
  - `V4_Clean_Full`: Full `SwitchedMPCV8Policy` (`TsaEchoFix + FlowTret +
    PrecondArrivalHold + EdgeDrain`) — primary V4 Slot A candidate.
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

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sb_ctrl.experiment import atomic_write_json, compute_sb_ctrl_hash, get_git_revision
from sb_ctrl.io import ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl_v3 import SwitchedMPCV7Policy, compute_v3_hash
from sb_ctrl_v4 import SwitchedMPCV8Policy, compute_v4_hash
from scripts.v4_stage4a.scenarios import (
    V3_ANCHOR_CONFIG,
    assert_scenarios_safe,
    load_stage4a_scenarios,
)

STAGE4C_CONFIGS: dict[str, dict[str, Any]] = {
    "V3_Anchor": {
        "policy": "v7",
        "kwargs": dict(V3_ANCHOR_CONFIG["policy_kwargs"]),
        "description": "Frozen V3 Slot A anchor (d08_g100_L5s2_253)",
    },
    "V4_PurePhysics": {
        "policy": "v8",
        "kwargs": {
            "fix_tsa_echo": True,
            "enable_flow_tret": True,
            "enable_edge_hygiene": False,
            "enable_precond_arrival_hold": True,
        },
        "description": "V4 Pure Physics (TsaEchoFix + FlowTret + PrecondArrivalHold)",
    },
    "V4_Clean_Full": {
        "policy": "v8",
        "kwargs": {
            "fix_tsa_echo": True,
            "enable_flow_tret": True,
            "enable_edge_hygiene": True,
            "enable_precond_arrival_hold": True,
        },
        "description": "V4 Clean Full (PurePhysics + EdgeDrain)",
    },
}

CONFIG_ORDER: tuple[str, ...] = ("V3_Anchor", "V4_PurePhysics", "V4_Clean_Full")


def load_stage4c_scenarios(include_nofp6: bool = True) -> list[dict[str, Any]]:
    """Build the safe `dev-29` (+ optional `NoFP-6`) scenario list.

    Args:
        include_nofp6: When True, append 6 blind (`floor_plan=None`) copies of
            `tune_fast_6` tagged with `subset_tag = "nofp_6"`.

    Returns:
        List of safe scenario metadata dicts (hard-rejecting `conf` / `audit`).
    """
    dev29 = load_stage4a_scenarios("dev_29")
    out: list[dict[str, Any]] = []
    for sc in dev29:
        row = dict(sc)
        row["strip_floor_plan"] = False
        row["subset_tag"] = str(sc.get("tier", "tune"))
        out.append(row)
    if include_nofp6:
        tf6 = load_stage4a_scenarios("tune_fast_6")
        for sc in tf6:
            row = dict(sc)
            row["scenario_id"] = f"nofp/{sc['scenario_id']}"
            row["strip_floor_plan"] = True
            row["subset_tag"] = "nofp_6"
            out.append(row)
    assert_scenarios_safe(out)
    return out


def _safe_name(scenario_id: str) -> str:
    return scenario_id.replace("/", "__")


def _heaviest_sort_key(pair: tuple[dict[str, Any], str]) -> tuple[int, str, str]:
    """Schedule large buildings (`train_2`, `train_5`, `b2_`, `b5_`) first."""
    sc, cfg_id = pair
    sid = str(sc["scenario_id"])
    if "train_2" in sid or "b2_" in sid:
        bucket = 0
    elif "train_5" in sid or "b5_" in sid or "curtain" in sid or "heavy" in sid:
        bucket = 1
    else:
        bucket = 2
    return (bucket, sid, cfg_id)


def _run_one_episode(
    scen: dict[str, Any],
    cfg_id: str,
    *,
    max_steps: int = 8640,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute one full closed-loop episode and collect exact competition metrics."""
    assert_scenarios_safe([scen])
    ensure_simulator_paths()
    cfg = STAGE4C_CONFIGS[cfg_id]

    t_wall0 = time.perf_counter()
    scen_path = (repo_root / str(scen["scenario_dir"])).resolve()
    env, meta_raw, spec = load_scenario_env(scen_path)
    strip_fp = bool(scen.get("strip_floor_plan", False))
    meta = dict(meta_raw)
    if strip_fp:
        meta["floor_plan"] = None
        meta["zone_map"] = None

    last_bundle: list[Any] = [None, None]
    orig_get_ri = env.get_reward_info_and_response

    def _hooked_get_ri() -> tuple[Any, Any]:
        ri_v, rr_v = orig_get_ri()
        last_bundle[0] = ri_v
        last_bundle[1] = rr_v
        return ri_v, rr_v

    env.get_reward_info_and_response = _hooked_get_ri
    obs, _ = env.reset()

    if cfg["policy"] == "v7":
        pol: Any = SwitchedMPCV7Policy(meta, spec, **cfg["kwargs"])
    else:
        pol = SwitchedMPCV8Policy(meta, spec, **cfg["kwargs"])
    pol.reset()

    sim = env.building.simulator
    hws = getattr(sim, "_hws", None)
    is_ashp = type(hws).__name__.lower().find("heatpump") >= 0 if hws is not None else False

    sum_abs_rew = 0.0
    sum_rew = 0.0
    sum_p = 0.0
    sum_c = 0.0
    sum_e = 0.0
    n_steps = 0
    n_occ_steps = 0
    n_oob_steps = 0
    n_gt5k_steps = 0
    worst_occ_k = 0.0
    ashp_gt180_steps = 0
    ashp_max_req_kw = 0.0
    t_pol_total = 0.0
    t_sim_total = 0.0

    for _step in range(max_steps):
        tp0 = time.perf_counter()
        act = pol.select_action(obs)
        t_pol_total += time.perf_counter() - tp0
        validate_policy_action(act, spec)

        ts0 = time.perf_counter()
        obs, rew, term, trunc, _info = env.step(act)
        t_sim_total += time.perf_counter() - ts0

        r_val = float(rew)
        sum_rew += r_val
        sum_abs_rew += abs(r_val)
        n_steps += 1

        ri, rr = last_bundle[0], last_bundle[1]
        if rr is not None:
            sum_p += float(getattr(rr, "productivity_reward", 0.0))
            sum_c += float(getattr(rr, "carbon_reward", 0.0))
            sum_e += float(getattr(rr, "electricity_energy_cost", 0.0)) + float(
                getattr(rr, "natural_gas_energy_cost", 0.0)
            )
        if ri is not None:
            occ_max_exc = 0.0
            any_occ = False
            for zr in ri.zone_reward_infos.values():
                if float(zr.average_occupancy) > 0.0:
                    any_occ = True
                    tz = float(zr.zone_air_temperature)
                    zlo = float(zr.heating_setpoint_temperature)
                    zhi = float(zr.cooling_setpoint_temperature)
                    exc = max(0.0, zlo - tz, tz - zhi)
                    if exc > occ_max_exc:
                        occ_max_exc = exc
            if any_occ:
                n_occ_steps += 1
                if occ_max_exc > 1e-6:
                    n_oob_steps += 1
                if occ_max_exc > 5.0:
                    n_gt5k_steps += 1
                if occ_max_exc > worst_occ_k:
                    worst_occ_k = occ_max_exc
            if is_ashp and hasattr(ri, "boiler_reward_info"):
                b_ri = ri.boiler_reward_info
                req_w = float(getattr(b_ri, "natural_gas_heating_rate", 0.0)) + float(
                    getattr(b_ri, "electric_heating_rate", 0.0)
                )
                req_kw = req_w / 1000.0
                if req_kw > ashp_max_req_kw:
                    ashp_max_req_kw = req_kw
                if req_kw > 180.0:
                    ashp_gt180_steps += 1
        if term or trunc:
            break

    wall_s = time.perf_counter() - t_wall0
    return {
        "config_id": cfg_id,
        "scenario_id": str(scen["scenario_id"]),
        "subset_tag": str(scen["subset_tag"]),
        "tier": str(scen.get("tier", "")),
        "strip_floor_plan": strip_fp,
        "is_ashp": is_ashp,
        "num_steps": n_steps,
        "mae_vs_zero": sum_abs_rew / max(n_steps, 1),
        "mean_reward": sum_rew / max(n_steps, 1),
        "mean_p_term": sum_p / max(n_steps, 1),
        "mean_c_term": sum_c / max(n_steps, 1),
        "mean_e_term": sum_e / max(n_steps, 1),
        "occ_steps": n_occ_steps,
        "pct_occ_steps_oob": 100.0 * n_oob_steps / max(n_occ_steps, 1),
        "pct_occ_steps_gt5k": 100.0 * n_gt5k_steps / max(n_occ_steps, 1),
        "worst_occ_excursion_k": worst_occ_k,
        "ashp_gt180_steps": ashp_gt180_steps,
        "ashp_max_req_kw": ashp_max_req_kw,
        "policy_ms_per_step": 1000.0 * t_pol_total / max(n_steps, 1),
        "sim_ms_per_step": 1000.0 * t_sim_total / max(n_steps, 1),
        "wall_s": wall_s,
        "v2_hash": compute_sb_ctrl_hash(),
        "v3_hash": compute_v3_hash(),
        "v4_hash": compute_v4_hash(),
        "git_sha": get_git_revision(),
    }


def _worker_entry(args: tuple[dict[str, Any], str, int, str]) -> dict[str, Any]:
    scen, cfg_id, max_steps, cache_dir_str = args
    out_path = pathlib.Path(cache_dir_str) / cfg_id / f"{_safe_name(scen['scenario_id'])}.json"
    rec = _run_one_episode(scen, cfg_id, max_steps=max_steps)
    atomic_write_json(out_path, rec)
    return rec


def summarize_stage4c(
    cache_dir: pathlib.Path,
    out_dir: pathlib.Path,
    ablation_dir: pathlib.Path,
    scenarios: list[dict[str, Any]],
    configs: list[str],
) -> dict[str, Any]:
    """Load cached episode JSONs and emit Markdown/JSON Stage 4C + paper tables."""
    records: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in configs}
    for cfg_id in configs:
        for sc in scenarios:
            sid = str(sc["scenario_id"])
            p = cache_dir / cfg_id / f"{_safe_name(sid)}.json"
            if p.exists():
                records[cfg_id][sid] = json.loads(p.read_text(encoding="utf-8"))

    subsets: list[tuple[str, list[str]]] = [
        ("tune_15", [s["scenario_id"] for s in scenarios if s["subset_tag"] == "tune"]),
        (
            "train_proc_8",
            [s["scenario_id"] for s in scenarios if s["subset_tag"] == "train_proc"],
        ),
        (
            "v2_stress_6",
            [s["scenario_id"] for s in scenarios if s["subset_tag"] == "v2_stress"],
        ),
        (
            "dev_29_all",
            [s["scenario_id"] for s in scenarios if not s["strip_floor_plan"]],
        ),
        ("nofp_6", [s["scenario_id"] for s in scenarios if s["subset_tag"] == "nofp_6"]),
    ]

    r0 = records.get("V3_Anchor", {})
    summary_rows: list[dict[str, Any]] = []
    for cfg_id in configs:
        rc = records.get(cfg_id, {})
        for sub_name, sids in subsets:
            common = [s for s in sids if s in rc and s in r0]
            if not common:
                continue
            mae_c = float(np.mean([rc[s]["mae_vs_zero"] for s in common]))
            mae_0 = float(np.mean([r0[s]["mae_vs_zero"] for s in common]))
            d_mean = (mae_c / max(mae_0, 1e-12) - 1.0) * 100.0
            deltas = [
                (rc[s]["mae_vs_zero"] / max(r0[s]["mae_vs_zero"], 1e-12) - 1.0) * 100.0
                for s in common
            ]
            wins = sum(1 for x in deltas if x < -1e-6)
            worst_d = float(max(deltas))
            new_gt5 = sum(
                1
                for s in common
                if rc[s]["pct_occ_steps_gt5k"] > r0[s]["pct_occ_steps_gt5k"] + 1e-6
            )
            max_gt5 = float(max(rc[s]["pct_occ_steps_gt5k"] for s in common))
            max_wk = float(max(rc[s]["worst_occ_excursion_k"] for s in common))
            pol_ms = float(np.mean([rc[s]["policy_ms_per_step"] for s in common]))
            summary_rows.append(
                {
                    "config_id": cfg_id,
                    "subset": sub_name,
                    "n": len(common),
                    "mean_mae": mae_c,
                    "delta_pct_vs_v3": d_mean,
                    "wins_vs_v3": wins,
                    "worst_delta_pct": worst_d,
                    "new_gt5k_scenarios": new_gt5,
                    "max_gt5k_pct": max_gt5,
                    "max_worst_k": max_wk,
                    "mean_pol_ms": pol_ms,
                }
            )

    md_lines = [
        "# Stage 4C — Full `dev-29 + NoFP-6` V4 (`src/sb_ctrl_v4/`) Validation Report",
        "",
        f"- **V2 Hash (Locked):** `{compute_sb_ctrl_hash()}`",
        f"- **V3 Hash (Locked):** `{compute_v3_hash()}`",
        f"- **V4 Hash:** `{compute_v4_hash()}`",
        f"- **Episodes Completed:** `{sum(len(v) for v in records.values())}` / `{len(scenarios) * len(configs)}`",
        "",
        "## 1. Subset Paired Summary vs `V3_Anchor`",
        "",
        "| Config | Subset | N | Mean MAE | Δ vs V3 | Wins | Worst Δ | New >5K | Max >5K% | Max wK | Mean pol_ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        md_lines.append(
            f"| `{row['config_id']}` | `{row['subset']}` | {row['n']} | "
            f"`{row['mean_mae']:.6f}` | `{row['delta_pct_vs_v3']:+.2f}%` | "
            f"`{row['wins_vs_v3']}/{row['n']}` | `{row['worst_delta_pct']:+.2f}%` | "
            f"`{row['new_gt5k_scenarios']}` | `{row['max_gt5k_pct']:.3f}%` | "
            f"`{row['max_worst_k']:.2f} K` | `{row['mean_pol_ms']:.2f}` |"
        )

    md_lines.extend(["", "## 2. Per-Scenario Breakdown (`Δ vs V3_Anchor`)", ""])
    for sub_name, sids in subsets:
        if sub_name == "dev_29_all":
            continue
        md_lines.extend(
            [
                f"### Subset `{sub_name}`",
                "",
                "| Scenario | `V3_Anchor` | `V4_PurePhysics` | `V4_Clean_Full` | V3 >5K% | V4_Full >5K% | V3 wK | V4_Full wK |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sid in sids:
            b = r0.get(sid)
            if b is None:
                continue
            p_rec = records.get("V4_PurePhysics", {}).get(sid)
            f_rec = records.get("V4_Clean_Full", {}).get(sid)
            dp = (
                f"`{(p_rec['mae_vs_zero']/b['mae_vs_zero']-1)*100:+.2f}%`"
                if p_rec
                else "—"
            )
            df = (
                f"`{(f_rec['mae_vs_zero']/b['mae_vs_zero']-1)*100:+.2f}%`"
                if f_rec
                else "—"
            )
            g0 = f"`{b['pct_occ_steps_gt5k']:.3f}%`"
            g1 = f"`{f_rec['pct_occ_steps_gt5k']:.3f}%`" if f_rec else "—"
            w0 = f"`{b['worst_occ_excursion_k']:.2f}`"
            w1 = f"`{f_rec['worst_occ_excursion_k']:.2f}`" if f_rec else "—"
            md_lines.append(
                f"| `{sid}` | `{b['mae_vs_zero']:.5f}` | {dp} | {df} | {g0} | {g1} | {w0} | {w1} |"
            )
        md_lines.append("")

    md_text = "\n".join(md_lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    ablation_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage4c_summary.md").write_text(md_text, encoding="utf-8")
    (ablation_dir / "dev29_v4_ablation.md").write_text(md_text, encoding="utf-8")
    payload = {
        "v2_hash": compute_sb_ctrl_hash(),
        "v3_hash": compute_v3_hash(),
        "v4_hash": compute_v4_hash(),
        "configs": configs,
        "summary_rows": summary_rows,
        "records": records,
    }
    atomic_write_json(out_dir / "stage4c_summary.json", payload)
    return payload


def main() -> None:
    """CLI entry point for Stage 4C execution & summarization."""
    ap = argparse.ArgumentParser(description="Run Stage 4C V4 dev-29 + NoFP-6 validation.")
    ap.add_argument("--configs", default=",".join(CONFIG_ORDER))
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--no-nofp6", action="store_true")
    ap.add_argument(
        "--cache-dir",
        default=str(REPO_ROOT / "reports" / "v4_stage4c" / "cache"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "reports" / "v4_stage4c"),
    )
    ap.add_argument(
        "--ablation-dir",
        default=str(REPO_ROOT / "reports" / "v4_ablations"),
    )
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in STAGE4C_CONFIGS:
            raise KeyError(f"Unknown Stage 4C config '{c}'")

    scenarios = load_stage4c_scenarios(include_nofp6=not args.no_nofp6)
    cache_dir = pathlib.Path(args.cache_dir)
    out_dir = pathlib.Path(args.out_dir)
    ablation_dir = pathlib.Path(args.ablation_dir)
    cur_v4_hash = compute_v4_hash()

    if not args.summarize_only:
        todo: list[tuple[dict[str, Any], str]] = []
        skipped = 0
        for sc in scenarios:
            for cfg_id in configs:
                p = cache_dir / cfg_id / f"{_safe_name(sc['scenario_id'])}.json"
                if p.exists():
                    try:
                        rec = json.loads(p.read_text(encoding="utf-8"))
                        if (
                            rec.get("num_steps") == int(args.steps)
                            and rec.get("v4_hash") == cur_v4_hash
                        ):
                            skipped += 1
                            continue
                    except Exception:
                        pass
                todo.append((sc, cfg_id))
        todo.sort(key=_heaviest_sort_key)
        print(
            f"[Stage4C] total={len(scenarios)*len(configs)} cached={skipped} todo={len(todo)} "
            f"workers={args.workers} v4_hash={cur_v4_hash}",
            flush=True,
        )
        t0 = time.perf_counter()
        done = 0
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [
                ex.submit(_worker_entry, (sc, cfg_id, int(args.steps), str(cache_dir)))
                for sc, cfg_id in todo
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                done += 1
                print(
                    f"[Stage4C {done:3d}/{len(todo):3d}] {rec['config_id']:14s} | "
                    f"{rec['scenario_id']:36s} | MAE={rec['mae_vs_zero']:.5f} | "
                    f">5K={rec['pct_occ_steps_gt5k']:.3f}% | wK={rec['worst_occ_excursion_k']:.2f} | "
                    f"pol={rec['policy_ms_per_step']:.2f}ms | {rec['wall_s']:.0f}s",
                    flush=True,
                )
        print(
            f"[Stage4C] Completed {done} episodes in {(time.perf_counter()-t0)/60.0:.1f} min.",
            flush=True,
        )

    summarize_stage4c(cache_dir, out_dir, ablation_dir, scenarios, configs)
    print(f"[Stage4C] Wrote summary to {out_dir / 'stage4c_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
