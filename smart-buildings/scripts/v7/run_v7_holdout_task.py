"""Execute one locked Stage 7B dual-holdout task (`fresh_v7-24` or `conf/audit`)."""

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
from collections import deque
import hashlib
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import (  # noqa: E402
    atomic_write_json,
    compute_sb_ctrl_hash,
    get_git_revision,
)
from sb_ctrl.io import (  # noqa: E402
    configure_runtime_caches,
    ensure_simulator_paths,
    load_scenario_env,
    validate_policy_action,
)
from sb_ctrl_v3 import compute_v3_hash, get_v3_policy_registry  # noqa: E402
from sb_ctrl_v4 import compute_v4_hash  # noqa: E402
from sb_ctrl_v5 import compute_v5_hash  # noqa: E402
from sb_ctrl_v6 import compute_v6_hash  # noqa: E402
from sb_ctrl_v7 import compute_v7_hash, get_v7_policy_registry  # noqa: E402

REQUIRED_PROTOCOL = "v7_stage7b_preregistered_dual_oneshot"
ALLOWED_HOLDOUT_TIERS = {"fresh_holdout", "conf", "audit"}


def assert_stage7b_manifest_valid(
    manifest: dict[str, Any],
    repo_root: pathlib.Path = REPO_ROOT,
) -> None:
    """Validate Stage 7B protocol tag, locked code hashes, and `fresh_v7-24` SHA.

    Args:
        manifest: Parsed Stage 7B manifest dictionary.
        repo_root: Repository root containing holdout metadata files.
    """
    protocol = str(manifest.get("holdout_protocol", ""))
    assert protocol == REQUIRED_PROTOCOL, f"Unexpected holdout_protocol: {protocol!r}"

    assert compute_sb_ctrl_hash() == str(manifest["expected_v2_hash"]), "V2 hash drift"
    assert compute_v3_hash() == str(manifest["expected_v3_hash"]), "V3 hash drift"
    assert compute_v4_hash() == str(manifest["expected_v4_hash"]), "V4 hash drift"
    assert compute_v5_hash() == str(manifest["expected_v5_hash"]), "V5 hash drift"
    assert compute_v6_hash() == str(manifest["expected_v6_hash"]), "V6 hash drift"
    assert compute_v7_hash() == str(manifest["expected_v7_hash"]), "V7 hash drift"

    fb = manifest["fresh_bank"]
    folds_path = repo_root / str(fb["folds_csv_path"])
    sha_path = repo_root / str(fb["sha_json_path"])
    folds_sha = hashlib.sha256(folds_path.read_bytes()).hexdigest()
    assert folds_sha == str(fb["expected_folds_csv_sha256"]), (
        f"fresh_v7 folds CSV SHA drift: {folds_sha}"
    )
    sha_doc = json.loads(sha_path.read_text(encoding="utf-8"))
    assert sha_doc.get("bank_sha256") == str(fb["expected_bank_sha256"]), (
        "fresh_v7 bank SHA-256 drift"
    )

    for task in manifest["tasks"]:
        scen = task["scenario"]
        tier = str(scen["tier"])
        assert tier in ALLOWED_HOLDOUT_TIERS, (
            f"Non-holdout tier in Stage 7B: {scen['scenario_id']} ({tier})"
        )


def _resolve_policy(policy_key: str) -> tuple[type[Any], str]:
    """Resolve Stage 7B policy class and corresponding code hash.

    Args:
        policy_key: Registered policy name in V7 or V3 registry.

    Returns:
        Tuple of `(policy_class, code_hash)`.
    """
    v7_reg = get_v7_policy_registry()
    if policy_key in v7_reg:
        return v7_reg[policy_key], compute_v7_hash()
    v3_reg = get_v3_policy_registry()
    if policy_key in v3_reg:
        return v3_reg[policy_key], compute_v3_hash()
    raise KeyError(f"Unsupported Stage 7B policy key: {policy_key!r}")


def run_instrumented_rollout(
    policy_cls: type[Any],
    scenario_dir: pathlib.Path,
    max_steps: int = 8640,
    policy_kwargs: dict[str, Any] | None = None,
    policy_label: str | None = None,
) -> dict[str, Any]:
    """Run a bit-exact `run_rollout` equivalent with oscillation & freeze telemetry.

    Leaves policy actions, simulator stepping, and reward accounting identical to
    frozen `sb_ctrl.env_utils.run_rollout`, while additionally logging internal
    observer oscillation counts (when available), controller-independent occupied
    Period-4 room-temperature swings, and the coldest unoccupied zone temperature.

    Args:
        policy_cls: Policy class implementing `get_action(obs)`.
        scenario_dir: Directory containing the scenario config and assets.
        max_steps: Maximum simulation steps to execute (8640 for 30 days).
        policy_kwargs: Optional keyword arguments for policy construction.
        policy_label: Optional override string for the recorded policy name.

    Returns:
        Episode metrics dictionary compatible with `run_rollout` plus diagnostics.
    """
    from smart_buildings.smart_control.utils import conversion_utils

    scen_path = pathlib.Path(scenario_dir).resolve()
    building = scen_path.parent.name
    weather = scen_path.name

    t_wall0 = time.perf_counter()
    env, meta, spec = load_scenario_env(scen_path)
    kwargs = policy_kwargs or {}
    policy = policy_cls(meta, spec, **kwargs) if kwargs else policy_cls(meta, spec)

    last_bundle: list[Any] = [None, None]
    orig_get_ri = env.get_reward_info_and_response

    def _hooked_get_ri() -> tuple[Any, Any]:
        ri_v, rr_v = orig_get_ri()
        last_bundle[0] = ri_v
        last_bundle[1] = rr_v
        return ri_v, rr_v

    env.get_reward_info_and_response = _hooked_get_ri

    obs, _ = env.reset()
    t_pol = 0.0
    t_sim = 0.0

    n_steps = 0
    sum_reward = 0.0
    sum_p = 0.0
    sum_c = 0.0
    sum_e = 0.0
    max_id_err = 0.0

    occ_steps = 0
    unocc_steps = 0
    occ_c = 0.0
    unocc_c = 0.0
    occ_e = 0.0
    unocc_e = 0.0

    sum_blower_w = 0.0
    sum_ac_w = 0.0
    sum_pump_w = 0.0
    sum_gas_w = 0.0
    sum_elec_usd = 0.0
    sum_gas_usd = 0.0
    sum_carbon_kg = 0.0

    occ_oob_steps = 0
    occ_gt5k_steps = 0
    worst_occ_excursion_k = 0.0

    min_unocc_zone_c: float | None = None
    ext_occ_p4_events = 0
    ext_occ_max_p4_swing_k = 0.0
    zone_occ_hist: dict[str, deque[float]] = {}

    buckets: dict[str, list[float]] = {
        "06_09": [0.0, 0],
        "09_12": [0.0, 0],
        "12_16": [0.0, 0],
        "16_19": [0.0, 0],
        "other": [0.0, 0],
    }

    for _ in range(max_steps):
        a0 = time.perf_counter()
        raw_act = policy.get_action(obs)
        act = validate_policy_action(raw_act, spec)
        a1 = time.perf_counter()
        obs, r, term, trunc, _ = env.step(act)
        a2 = time.perf_counter()

        t_pol += a1 - a0
        t_sim += a2 - a1

        ri, rr = last_bundle[0], last_bundle[1]
        r_val = float(r)
        if not np.isfinite(r_val):
            raise RuntimeError(
                f"Non-finite / rejected step reward {r_val} at step {n_steps} "
                f"in {building}/{weather}"
            )

        p_term = 0.6 * float(rr.normalized_productivity_regret)
        c_term = 0.2 * float(rr.normalized_energy_cost)
        e_term = 0.2 * float(rr.normalized_carbon_emission)
        id_err = abs((p_term - c_term - e_term) - r_val)
        if id_err > max_id_err:
            max_id_err = id_err

        n_steps += 1
        sum_reward += r_val
        sum_p += p_term
        sum_c += c_term
        sum_e += e_term

        if float(rr.total_occupancy) > 0.0:
            occ_steps += 1
            occ_c += c_term
            occ_e += e_term
            max_dev = 0.0
            for zid, zri in ri.zone_reward_infos.items():
                tz = float(zri.zone_air_temperature)
                if zri.average_occupancy <= 0.0:
                    if zid in zone_occ_hist:
                        zone_occ_hist[zid].clear()
                    continue
                hist = zone_occ_hist.get(zid)
                if hist is None:
                    hist = deque(maxlen=5)
                    zone_occ_hist[zid] = hist
                hist.append(tz)
                if len(hist) == 5:
                    d0 = hist[4] - hist[2]
                    d1 = hist[2] - hist[0]
                    if d0 * d1 < 0.0:
                        swing = min(abs(d0), abs(d1))
                        if swing > ext_occ_max_p4_swing_k:
                            ext_occ_max_p4_swing_k = swing
                        if swing > 1.5:
                            ext_occ_p4_events += 1
                dev = max(
                    0.0,
                    tz - float(zri.cooling_setpoint_temperature),
                    float(zri.heating_setpoint_temperature) - tz,
                )
                if dev > max_dev:
                    max_dev = dev
            if max_dev > 0.0:
                occ_oob_steps += 1
            if max_dev > 5.0:
                occ_gt5k_steps += 1
            if max_dev > worst_occ_excursion_k:
                worst_occ_excursion_k = max_dev
        else:
            unocc_steps += 1
            unocc_c += c_term
            unocc_e += e_term
            for hist in zone_occ_hist.values():
                hist.clear()
            for zri in ri.zone_reward_infos.values():
                tc = float(zri.zone_air_temperature) - 273.15
                if min_unocc_zone_c is None or tc < min_unocc_zone_c:
                    min_unocc_zone_c = tc

        for ahu_ri in ri.air_handler_reward_infos.values():
            sum_blower_w += float(ahu_ri.blower_electrical_energy_rate)
            sum_ac_w += abs(float(ahu_ri.air_conditioning_electrical_energy_rate))
        for blr_ri in ri.boiler_reward_infos.values():
            sum_pump_w += float(blr_ri.pump_electrical_energy_rate)
            sum_gas_w += float(blr_ri.natural_gas_heating_energy_rate)
        for hp_ri in ri.heat_pump_reward_infos.values():
            sum_pump_w += float(hp_ri.pump_electrical_energy_rate)
            sum_ac_w += abs(float(hp_ri.electricity_heating_energy_rate))

        sum_elec_usd += float(rr.electricity_energy_cost)
        sum_gas_usd += float(rr.natural_gas_energy_cost)
        sum_carbon_kg += float(rr.carbon_emitted)

        step_start_ts = conversion_utils.proto_to_pandas_timestamp(
            ri.start_timestamp
        ) - pd.Timedelta(seconds=300)
        hr = int(step_start_ts.hour)
        if 6 <= hr < 9:
            bkey = "06_09"
        elif 9 <= hr < 12:
            bkey = "09_12"
        elif 12 <= hr < 16:
            bkey = "12_16"
        elif 16 <= hr < 19:
            bkey = "16_19"
        else:
            bkey = "other"
        buckets[bkey][0] += float(rr.normalized_productivity_regret)
        buckets[bkey][1] += 1

        if term or trunc:
            break

    if max_id_err >= 1e-5:
        raise AssertionError(
            f"Reward identity error {max_id_err} >= 1e-5 on {building}/{weather}"
        )

    obs_obj = getattr(policy, "observer", None)
    persistent_osc = int(getattr(obs_obj, "persistent_osc_events", 0))
    osc_p2_hits = int(getattr(obs_obj, "osc_p2_hits", 0))
    osc_p4_hits = int(getattr(obs_obj, "osc_p4_hits", 0))

    wall_s = time.perf_counter() - t_wall0
    mean_reward = sum_reward / n_steps
    pol_ms = t_pol / n_steps * 1000.0
    sim_ms = t_sim / n_steps * 1000.0
    total_c = occ_c + unocc_c
    total_e = occ_e + unocc_e

    return {
        "policy": policy_label or getattr(policy, "name", policy_cls.__name__),
        "policy_kwargs": dict(kwargs),
        "scenario_id": f"{building}/{weather}",
        "building": building,
        "weather": weather,
        "station": weather.rsplit("_", 1)[0],
        "num_steps": n_steps,
        "mean_reward": mean_reward,
        "mae_vs_zero": -mean_reward,
        "mean_p_term": sum_p / n_steps,
        "mean_c_term": sum_c / n_steps,
        "mean_e_term": sum_e / n_steps,
        "max_identity_err": max_id_err,
        "occ_steps": occ_steps,
        "unocc_steps": unocc_steps,
        "occ_energy_share": (occ_c / total_c) if total_c > 0 else 0.0,
        "unocc_energy_share": (unocc_c / total_c) if total_c > 0 else 0.0,
        "occ_carbon_share": (occ_e / total_e) if total_e > 0 else 0.0,
        "unocc_carbon_share": (unocc_e / total_e) if total_e > 0 else 0.0,
        "mean_blower_w": sum_blower_w / n_steps,
        "mean_ac_elec_w": sum_ac_w / n_steps,
        "mean_pump_w": sum_pump_w / n_steps,
        "mean_gas_w": sum_gas_w / n_steps,
        "total_electricity_usd": sum_elec_usd,
        "total_gas_usd": sum_gas_usd,
        "total_carbon_kg": sum_carbon_kg,
        "pct_occ_steps_oob": (occ_oob_steps / occ_steps * 100.0) if occ_steps else 0.0,
        "pct_occ_steps_gt5k": (
            (occ_gt5k_steps / occ_steps * 100.0) if occ_steps else 0.0
        ),
        "gt5k_steps": occ_gt5k_steps,
        "worst_occ_excursion_k": worst_occ_excursion_k,
        "persistent_osc_events": persistent_osc,
        "osc_p2_hits": osc_p2_hits,
        "osc_p4_hits": osc_p4_hits,
        "ext_occ_p4_events": ext_occ_p4_events,
        "ext_occ_max_p4_swing_k": ext_occ_max_p4_swing_k,
        "min_unocc_zone_c": min_unocc_zone_c,
        "mean_norm_regret_by_hour": {
            k: (v[0] / v[1] if v[1] > 0 else 0.0) for k, v in buckets.items()
        },
        "policy_ms_per_step": pol_ms,
        "sim_ms_per_step": sim_ms,
        "wall_s": wall_s,
        "projected_259200_h": (pol_ms + sim_ms) * 259200.0 / 1000.0 / 3600.0,
    }


def run_holdout_task(
    manifest_path: pathlib.Path,
    task_index: int,
    steps: int = 8640,
) -> dict[str, Any]:
    """Run or load cached rollout for one linear index in Stage 7B manifest.

    Args:
        manifest_path: Path to `manifest.json`.
        task_index: Zero-based index into `manifest["tasks"]`.
        steps: Number of 5-minute steps to roll out.

    Returns:
        Completed episode summary record written to the cache directory.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert_stage7b_manifest_valid(manifest, REPO_ROOT)

    tasks: list[dict[str, Any]] = manifest["tasks"]
    if task_index < 0 or task_index >= len(tasks):
        raise IndexError(f"task_index {task_index} out of range [0, {len(tasks)})")

    task = tasks[task_index]
    config_id = str(task["config_id"])
    scen = task["scenario"]
    cfg = manifest["configs"][config_id]
    policy_key = str(cfg["policy"])
    pol_kwargs = dict(cfg.get("policy_kwargs", {}))
    sid = str(scen["scenario_id"])
    bank = str(scen["bank"])

    policy_cls, active_hash = _resolve_policy(policy_key)
    assert active_hash == str(cfg["expected_code_hash"]), (
        f"Code hash drift for {config_id}: {active_hash} != {cfg['expected_code_hash']}"
    )

    cache_path = (
        manifest_path.parent
        / "cache"
        / bank
        / config_id
        / f"{sid.replace('/', '__')}.json"
    )
    if steps == 8640 and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("code_hash") == active_hash
            and cached.get("policy_kwargs") == pol_kwargs
            and cached.get("policy") == policy_key
            and cached.get("config_id") == config_id
            and int(cached.get("num_steps", 0)) == steps
            and "persistent_osc_events" in cached
            and "ext_occ_p4_events" in cached
        ):
            return cached

    res = run_instrumented_rollout(
        policy_cls,
        REPO_ROOT / str(scen["scenario_dir"]),
        max_steps=steps,
        policy_kwargs=pol_kwargs,
        policy_label=policy_key,
    )

    res["config_id"] = config_id
    res["role"] = str(cfg["role"])
    res["bank"] = bank
    res["tier"] = str(scen["tier"])
    res["station"] = str(scen["station"])
    res["code_hash"] = active_hash
    res["v7_code_hash"] = compute_v7_hash()
    res["v6_code_hash"] = compute_v6_hash()
    res["v5_code_hash"] = compute_v5_hash()
    res["v4_code_hash"] = compute_v4_hash()
    res["v3_code_hash"] = compute_v3_hash()
    res["v2_code_hash"] = compute_sb_ctrl_hash()
    res["git_sha"] = get_git_revision()
    res["policy_kwargs"] = pol_kwargs

    if steps == 8640:
        atomic_write_json(cache_path, res)
    return res


def main() -> None:
    """CLI entry point for SLURM Stage 7B dual-holdout array execution."""
    parser = argparse.ArgumentParser(description="Run single Stage 7B holdout task.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8640)
    args = parser.parse_args()

    configure_runtime_caches()
    ensure_simulator_paths()
    res = run_holdout_task(
        pathlib.Path(args.manifest),
        args.task_index,
        steps=args.steps,
    )
    print(
        f"[v7 holdout task {args.task_index}] {res['bank']} | {res['config_id']} | "
        f"{res['tier']} | {res['scenario_id']}: MAE={res['mae_vs_zero']:.6f} "
        f"(>5K={res['gt5k_steps']} [{res['pct_occ_steps_gt5k']:.3f}%], "
        f"wK={res['worst_occ_excursion_k']:.2f}, "
        f"osc={res['persistent_osc_events']}, "
        f"extP4={res['ext_occ_p4_events']}/{res['ext_occ_max_p4_swing_k']:.2f}K, "
        f"pol={res['policy_ms_per_step']:.3f}ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
