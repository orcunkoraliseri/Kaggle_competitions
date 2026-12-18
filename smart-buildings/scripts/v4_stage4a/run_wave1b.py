"""Execute Stage 4A.1 Wave 1b strictly isolated real-`sbsim` rollouts."""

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

from sb_ctrl.experiment import atomic_write_json, get_git_revision
from sb_ctrl.io import (
    configure_runtime_caches,
    ensure_simulator_paths,
    load_scenario_env,
    validate_policy_action,
)
from sb_ctrl_v3 import compute_v3_hash, get_v3_policy_registry
from scripts.v4_stage4a.clairvoyant_probe import precompute_clairvoyant_trace
from scripts.v4_stage4a.exact_billing import (
    WATER_CP,
    WATER_DENSITY,
    extract_plant_static_config,
)
from scripts.v4_stage4a.scenarios import (
    EXPECTED_V3_HASH,
    V3_ANCHOR_CONFIG,
    assert_scenarios_safe,
    load_stage4a_scenarios,
)
from scripts.v4_stage4a.wave1b_policy import (
    WAVE1B_RUNG_ORDER,
    WAVE1B_RUNGS,
    Stage4AWave1bPolicy,
)


def _strip_floor_plan_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of `meta` with `floor_plan` & `zone_map` stripped."""
    out = dict(meta)
    out["floor_plan"] = None
    out["zone_map"] = None
    return out


def build_wave1b_pairs(
    scenarios: list[dict[str, Any]],
    rungs: list[str],
    *,
    force_all_subsets: bool = False,
) -> list[tuple[dict[str, Any], str]]:
    """Expand `(scenario, rung_id)` pairs honoring each rung's declared subsets."""
    pairs: list[tuple[dict[str, Any], str]] = []
    for rung_id in rungs:
        cfg = WAVE1B_RUNGS[rung_id]
        allowed = set(cfg.subsets)
        for scen in scenarios:
            tag = str(scen.get("subset_tag", "T8"))
            if force_all_subsets or tag in allowed:
                pairs.append((scen, rung_id))
    return pairs


def run_wave1b_pair(
    scen: dict[str, Any],
    rung_id: str,
    *,
    max_steps: int = 8640,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run one isolated `(rung_id, scenario)` closed-loop rollout in real `sbsim`."""
    assert_scenarios_safe([scen])
    ensure_simulator_paths()
    if rung_id not in WAVE1B_RUNGS:
        raise KeyError(f"Unknown Wave 1b rung '{rung_id}'")
    rung_cfg = WAVE1B_RUNGS[rung_id]

    from smart_buildings.smart_control.simulator import air_handler as ahu_py

    t_wall0 = time.perf_counter()
    scen_path = (repo_root / str(scen["scenario_dir"])).resolve()
    eval_env, meta_raw, spec = load_scenario_env(scen_path)
    meta = (
        _strip_floor_plan_meta(meta_raw)
        if bool(scen.get("strip_floor_plan", False))
        else meta_raw
    )

    last_bundle: list[Any] = [None, None]
    orig_get_ri = eval_env.get_reward_info_and_response

    def _hooked_get_ri() -> tuple[Any, Any]:
        ri_v, rr_v = orig_get_ri()
        last_bundle[0] = ri_v
        last_bundle[1] = rr_v
        return ri_v, rr_v

    eval_env.get_reward_info_and_response = _hooked_get_ri
    obs, _ = eval_env.reset()
    plant_cfg = extract_plant_static_config(eval_env)
    sim = eval_env.building.simulator

    # Precompute trace ONLY for lag-honest PM oracle (D2) or offline accuracy
    # telemetry in R7/R9 (never read by causal decision logic).
    trace = None
    if rung_cfg.enable_omni_pm_lagged or rung_cfg.enable_causal_bayes_pm:
        probe_env, _, _ = load_scenario_env(scen_path)
        trace = precompute_clairvoyant_trace(
            probe_env, plant_cfg.zone_ids, n_steps=max_steps
        )

    if rung_cfg.is_v3_anchor:
        v3_hash = compute_v3_hash()
        assert v3_hash == EXPECTED_V3_HASH, (
            f"Frozen V3 hash drift: {v3_hash} != {EXPECTED_V3_HASH}"
        )
        policy_cls = get_v3_policy_registry()[V3_ANCHOR_CONFIG["policy"]]
        policy: Any = policy_cls(meta, spec, **V3_ANCHOR_CONFIG["policy_kwargs"])
    else:
        policy = Stage4AWave1bPolicy(
            meta,
            spec,
            rung_cfg,
            header_resistance=plant_cfg.header_resistance,
            trace=trace,
        )

    is_ahu_sys = isinstance(sim.hvac.air_handler, ahu_py.AirHandlerSystem)
    ahus_ref = (
        list(sim.hvac.air_handler.ahus) if is_ahu_sys else [sim.hvac.air_handler]
    )

    t_pol = 0.0
    t_sim = 0.0
    n_steps = 0
    sum_reward = 0.0
    sum_p = 0.0
    sum_c = 0.0
    sum_e = 0.0
    occ_steps = 0
    occ_oob_steps = 0
    occ_gt5k_steps = 0
    worst_occ_excursion_k = 0.0
    occ_ahu_tot = 0
    occ_ahu_off = 0

    rht_zone_steps = 0
    c_kink_zone_steps = 0
    sum_blower_w = 0.0
    sum_ac_w = 0.0
    sum_pump_w = 0.0
    sum_gas_w = 0.0
    sum_hp_w = 0.0
    ashp_gt180_steps = 0
    ashp_max_req_kw = 0.0

    for _ in range(max_steps):
        a0 = time.perf_counter()
        raw_act = policy.get_action(obs)
        act = validate_policy_action(raw_act, spec)
        a1 = time.perf_counter()
        obs, r, term, trunc, _ = eval_env.step(act)
        a2 = time.perf_counter()

        t_pol += a1 - a0
        t_sim += a2 - a1

        ri, rr = last_bundle[0], last_bundle[1]
        r_val = float(r)
        if not np.isfinite(r_val):
            raise RuntimeError(
                f"Non-finite reward {r_val} on {rung_id} / {scen['scenario_id']}"
            )

        p_term = 0.6 * float(rr.normalized_productivity_regret)
        c_term = 0.2 * float(rr.normalized_energy_cost)
        e_term = 0.2 * float(rr.normalized_carbon_emission)
        sum_reward += r_val
        sum_p += p_term
        sum_c += c_term
        sum_e += e_term
        n_steps += 1

        if float(rr.total_occupancy) > 0.0:
            occ_steps += 1
            for ahu in ahus_ref:
                occ_ahu_tot += 1
                if int(ahu._run_command.value) == 0 or float(ahu._air_flow_rate) <= 1e-6:
                    occ_ahu_off += 1
            max_dev = 0.0
            for zri in ri.zone_reward_infos.values():
                if zri.average_occupancy <= 0.0:
                    continue
                dev = max(
                    0.0,
                    float(zri.zone_air_temperature)
                    - float(zri.cooling_setpoint_temperature),
                    float(zri.heating_setpoint_temperature)
                    - float(zri.zone_air_temperature),
                )
                if dev > max_dev:
                    max_dev = dev
            if max_dev > 0.0:
                occ_oob_steps += 1
            if max_dev > 5.0:
                occ_gt5k_steps += 1
            if max_dev > worst_occ_excursion_k:
                worst_occ_excursion_k = max_dev

        # Direct per-VAV C_kink audit from simulator state.
        hws = sim.hvac.hot_water_system
        if int(hws._run_command.value) != 0 and float(hws.total_flow_rate) > 1e-9:
            t_hw_now = float(
                getattr(
                    hws._heat_source,
                    "_current_temperature",
                    hws.supply_water_temperature_setpoint,
                )
            )
            for vav in sim.hvac.vavs.values():
                rv = float(vav._reheat_valve_setting)
                if rv > 1e-3:
                    rht_zone_steps += 1
                    c_a = 1.2 * 1006.0 * float(getattr(vav, "_last_air_flow_rate", 0.0))
                    c_w = float(getattr(vav, "_last_water_flow_rate", 0.0)) * WATER_DENSITY * WATER_CP
                    if c_a > 1e-3 and c_w > 0.0 and c_w < c_a and t_hw_now > 308.5:
                        c_kink_zone_steps += 1

        for a_ri in ri.air_handler_reward_infos.values():
            sum_blower_w += float(a_ri.blower_electrical_energy_rate)
            sum_ac_w += abs(float(a_ri.air_conditioning_electrical_energy_rate))
        for b_ri in ri.boiler_reward_infos.values():
            sum_pump_w += float(b_ri.pump_electrical_energy_rate)
            sum_gas_w += float(b_ri.natural_gas_heating_energy_rate)
        for h_ri in ri.heat_pump_reward_infos.values():
            sum_pump_w += float(h_ri.pump_electrical_energy_rate)
            sum_hp_w += abs(float(h_ri.electricity_heating_energy_rate))

        if plant_cfg.is_ashp:
            q_m3s = float(hws.total_flow_rate)
            dt_w = max(
                0.0,
                float(hws.supply_water_temperature_setpoint)
                - float(hws.return_water_temperature_sensor),
            )
            req_kw = WATER_DENSITY * WATER_CP * q_m3s * dt_w / 1000.0
            if req_kw > ashp_max_req_kw:
                ashp_max_req_kw = req_kw
            if req_kw > 180.001:
                ashp_gt180_steps += 1

        if term or trunc:
            break

    tom_stats: dict[str, Any] = {}
    if getattr(policy, "tomography", None) is not None:
        tom_stats = policy.tomography.telemetry.as_dict()

    mean_reward = sum_reward / max(1, n_steps)
    return {
        "rung_id": rung_id,
        "scenario_id": str(scen["scenario_id"]),
        "subset_tag": str(scen.get("subset_tag", "T8")),
        "strip_floor_plan": bool(scen.get("strip_floor_plan", False)),
        "tier": str(scen["tier"]),
        "station": str(scen["station"]),
        "is_ashp": plant_cfg.is_ashp,
        "num_steps": n_steps,
        "mae_vs_zero": -mean_reward,
        "mean_reward": mean_reward,
        "mean_p_term": sum_p / max(1, n_steps),
        "mean_c_term": sum_c / max(1, n_steps),
        "mean_e_term": sum_e / max(1, n_steps),
        "pct_occ_steps_oob": (occ_oob_steps / occ_steps * 100.0) if occ_steps else 0.0,
        "pct_occ_steps_gt5k": (
            occ_gt5k_steps / occ_steps * 100.0 if occ_steps else 0.0
        ),
        "worst_occ_excursion_k": worst_occ_excursion_k,
        "o_off_per_ahu_pct": (
            occ_ahu_off / occ_ahu_tot * 100.0 if occ_ahu_tot else 0.0
        ),
        "c_kink_clamped_steps": int(getattr(policy, "c_kink_clamped_steps", 0)),
        "night_flush_steps": int(getattr(policy, "night_flush_steps", 0)),
        "mean_blower_w": sum_blower_w / max(1, n_steps),
        "mean_ac_elec_w": sum_ac_w / max(1, n_steps),
        "mean_pump_w": sum_pump_w / max(1, n_steps),
        "mean_gas_w": sum_gas_w / max(1, n_steps),
        "mean_hp_elec_w": sum_hp_w / max(1, n_steps),
        "ashp_gt180_steps": ashp_gt180_steps,
        "ashp_max_req_kw": ashp_max_req_kw,
        "policy_ms_per_step": t_pol / max(1, n_steps) * 1000.0,
        "sim_ms_per_step": t_sim / max(1, n_steps) * 1000.0,
        "wall_s": time.perf_counter() - t_wall0,
        "git_sha": get_git_revision(),
        **tom_stats,
    }


def _worker_pair(
    args_tuple: tuple[dict[str, Any], str, int, pathlib.Path]
) -> dict[str, Any]:
    """Subprocess worker with atomic JSON caching for 8640-step runs."""
    scen, rung_id, max_steps, cache_dir = args_tuple
    configure_runtime_caches()
    safe_sid = str(scen["scenario_id"]).replace("/", "__")
    out_file = cache_dir / rung_id / f"{safe_sid}.json"
    if max_steps == 8640 and out_file.exists():
        cached = json.loads(out_file.read_text(encoding="utf-8"))
        if cached.get("num_steps") == 8640 and cached.get("rung_id") == rung_id:
            return cached
    res = run_wave1b_pair(scen, rung_id, max_steps=max_steps)
    if max_steps == 8640:
        atomic_write_json(out_file, res)
    return res


def main() -> None:
    """CLI entry point for Stage 4A.1 Wave 1b isolated rollouts."""
    parser = argparse.ArgumentParser(
        description="Run Stage 4A.1 Wave 1b isolated real-sbsim rollouts."
    )
    parser.add_argument(
        "--suite",
        default="wave1b_16",
        choices=("tune_fast_6", "tier1_8", "wave1b_16", "dev_29"),
    )
    parser.add_argument(
        "--rungs",
        default=",".join(WAVE1B_RUNG_ORDER),
        help="Comma-separated list of Wave 1b rung IDs.",
    )
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", default="reports/v4_stage4a/wave1b_cache")
    parser.add_argument(
        "--force-all-subsets",
        action="store_true",
        help="Run every requested rung on all scenarios in suite.",
    )
    args = parser.parse_args()

    configure_runtime_caches()
    scenarios = load_stage4a_scenarios(args.suite)
    rungs = [r.strip() for r in args.rungs.split(",") if r.strip()]
    for r in rungs:
        if r not in WAVE1B_RUNGS:
            raise KeyError(f"Unknown Wave 1b rung '{r}'")

    cache_dir = (REPO_ROOT / args.out_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_wave1b_pairs(
        scenarios, rungs, force_all_subsets=bool(args.force_all_subsets)
    )

    def _scen_weight(sc: dict[str, Any]) -> int:
        sid = str(sc["scenario_id"])
        if "building_train_2" in sid or "b2_fairbanks" in sid:
            return 0
        if "building_train_5" in sid:
            return 1
        return 2

    ordered_pairs = sorted(pairs, key=lambda sr: _scen_weight(sr[0]))
    jobs = [(s, r, args.steps, cache_dir) for s, r in ordered_pairs]
    total_cnt = len(jobs)
    done_cnt = 0
    print(
        f"[Wave1b] Launching {total_cnt} isolated rollouts across {len(rungs)} rungs "
        f"(suite={args.suite}, steps={args.steps}, workers={args.workers})",
        flush=True,
    )

    def _fmt(res: dict[str, Any], idx: int) -> str:
        tom_s = ""
        if "tom_precision" in res:
            tom_s = (
                f" tomP={res['tom_precision']*100:.1f}%"
                f"/R={res['tom_recall']*100:.1f}%"
                f"/FPR={res['tom_fpr']*100:.2f}%"
            )
        return (
            f"[W1b {idx:3d}/{total_cnt}] {res['rung_id']:22s} | "
            f"{res['scenario_id']:32s} [{res['subset_tag']:5s}] "
            f"MAE={res['mae_vs_zero']:.6f} P={res['mean_p_term']:.5f} "
            f">5K={res['pct_occ_steps_gt5k']:.2f}% wK={res['worst_occ_excursion_k']:.2f} "
            f"O_off={res['o_off_per_ahu_pct']:.1f}% pol={res['policy_ms_per_step']:.2f}ms"
            f"{tom_s} ({res['wall_s']:.0f}s)"
        )

    if args.workers > 1 and total_cnt > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, total_cnt)) as pool:
            futs = [pool.submit(_worker_pair, j) for j in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                done_cnt += 1
                print(_fmt(res, done_cnt), flush=True)
    else:
        for j in jobs:
            res = _worker_pair(j)
            done_cnt += 1
            print(_fmt(res, done_cnt), flush=True)


if __name__ == "__main__":
    main()
