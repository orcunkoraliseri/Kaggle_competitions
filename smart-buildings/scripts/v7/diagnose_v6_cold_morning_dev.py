"""DEV-only forensic diagnosis of V6 cold-morning warm-up & >5K excursions.

Strictly enforces zero holdout contact (`assert_scenarios_safe`). Traces
`V6b_PerAhuLead` and `V6a_Physics` (`src/sb_ctrl_v6/`, frozen `074d6bede30ca821`)
across the six coldest DEV stress scenarios to isolate exact physical failure
modes: lead-time initialization/decay/Monday split, linear-ramp vs boiler-boost
delay, AHU ON/OFF shutoffs under engaged demand, and per-AHU vs shared lead.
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

from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from sb_ctrl.io import ensure_simulator_paths, load_scenario_env  # noqa: E402
from sb_ctrl_v6 import (  # noqa: E402
    SwitchedMPCV10Policy,
    V6A_PHYSICS_KWARGS,
    V6B_PER_AHU_LEAD_KWARGS,
    compute_v6_hash,
)
from scripts.v4_stage4a.scenarios import assert_scenarios_safe  # noqa: E402
from scripts.v4_stage4c.run_stage4c import load_stage4c_scenarios  # noqa: E402

DEV_COLD_SCENARIO_IDS: tuple[str, ...] = (
    "proc_shift/b2_fairbanks_m15k",
    "v2_stress/v2_cold_heavy_m15k",
    "building_train_2/fairbanks_2",
    "nofp/building_train_2/fairbanks_2",
    "proc_shift/b8_fairbanks_m18k",
    "proc_curtain/fairbanks_cold",
)

DIAG_CONFIGS: dict[str, dict[str, Any]] = {
    "V6b_PerAhuLead": dict(V6B_PER_AHU_LEAD_KWARGS),
    "V6a_Physics": dict(V6A_PHYSICS_KWARGS),
}


def _from_norm(rng: Any, norm_val: float) -> float:
    """Convert normalized action value back to native physical units."""
    span = max(float(rng.max_norm) - float(rng.min_norm), 1e-9)
    frac = (float(norm_val) - float(rng.min_norm)) / span
    return float(rng.min_native) + frac * (
        float(rng.max_native) - float(rng.min_native)
    )


def _zone_to_ahu_map(policy: SwitchedMPCV10Policy) -> np.ndarray:
    """Return length-V array mapping each zone index to its serving AHU index."""
    z2a = np.full(policy.n_zones, -1, dtype=np.int32)
    for k, z_idx in enumerate(policy.observer.ahu_zone_indices):
        z2a[z_idx] = k
    return z2a


def _extract_ahu_raw_leads(
    policy: SwitchedMPCV10Policy,
    st: Any,
    zlo_c: np.ndarray,
    zhi_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Recompute current preheat raw/clipped lead hours per AHU (read-only)."""
    lt = policy.lead_tuner
    n_k = policy.n_ahus
    if st.is_warm_regime:
        m_lo = np.clip(
            lt.warm_margin_low_k + lt.warm_sigma_low * st.sigma_noise,
            lt.warm_margin_low_k,
            lt.max_margin_k,
        )
        m_hi = np.clip(
            lt.warm_margin_high_k + lt.warm_sigma_high * st.sigma_noise,
            lt.warm_margin_high_k,
            lt.max_margin_k,
        )
    else:
        m_lo = np.full(policy.n_zones, lt.cold_base_margin_k, dtype=np.float64)
        m_hi = np.full(policy.n_zones, lt.cold_base_margin_k, dtype=np.float64)
    c_lo = zlo_c + m_lo
    c_hi = zhi_c - m_hi

    wait = float(st.hours_to_start)
    f_fc = (
        1.0
        if st.is_warm_regime
        else policy.observer.forecast_lead_factor(st.t_out_mean, st.cont_hour, wait)
    )
    lc = lt._lead_class_for(st.cont_hour, st.dow, lt.morning_start_hour)
    base_h = lt.warm_lead_base_h if st.is_warm_regime else lt.cold_lead_base_h
    h_per_k = lt.warm_lead_h_per_k if st.is_warm_regime else lt.cold_lead_h_per_k
    min_h = lt.warm_lead_min_h if st.is_warm_regime else lt.cold_lead_min_h
    max_h = lt.warm_lead_max_h if st.is_warm_regime else lt.cold_lead_max_h

    raw = np.zeros(n_k, dtype=np.float64)
    clipped = np.zeros(n_k, dtype=np.float64)
    for k, z_idx in enumerate(lt.ahu_zone_indices):
        if z_idx.size == 0:
            continue
        g_gap = float(
            np.max(
                np.maximum(
                    c_lo[z_idx] - st.t_air_now[z_idx],
                    st.t_air_now[z_idx] - c_hi[z_idx],
                )
            )
        )
        sc = (
            float(lt.ahu_lead_scales[lc, k])
            if lt.per_ahu_lead_scale
            else float(lt.lead_scales[lc])
        )
        r_val = (base_h + h_per_k * max(g_gap, 0.0)) * sc * f_fc
        raw[k] = r_val
        clipped[k] = float(np.clip(r_val, min_h, max_h))
    return raw, clipped, int(lc)


def _trace_episode(
    scen: dict[str, Any],
    cfg_id: str,
    kwargs: dict[str, Any],
    max_steps: int,
) -> dict[str, Any]:
    """Run one DEV cold episode and record comprehensive forensic diagnostics."""
    assert_scenarios_safe([scen])
    ensure_simulator_paths()

    t0 = time.perf_counter()
    sdir = (REPO_ROOT / str(scen["scenario_dir"])).resolve()
    env, meta, spec = load_scenario_env(sdir)
    meta_use = dict(meta)
    if scen.get("strip_floor_plan"):
        meta_use["floor_plan"] = None
        meta_use["zone_map"] = None

    policy = SwitchedMPCV10Policy(meta_use, spec, **kwargs)
    policy.reset()
    z2a = _zone_to_ahu_map(policy)
    c_lo_scalar, c_hi_scalar = policy.p.comfort_temp_window
    zlo_c = np.full(policy.n_zones, float(c_lo_scalar), dtype=np.float64)
    zhi_c = np.full(policy.n_zones, float(c_hi_scalar), dtype=np.float64)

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
    rewards = np.empty(max_steps, dtype=np.float64)
    p_terms = np.empty(max_steps, dtype=np.float64)
    c_terms = np.empty(max_steps, dtype=np.float64)
    e_terms = np.empty(max_steps, dtype=np.float64)

    # Ring buffer of recent 96 steps (8 hours) of compact per-step diagnostics
    step_records: list[dict[str, Any]] = []
    daily_peaks: dict[int, dict[str, Any]] = {}
    occ_steps = 0
    gt5k_steps = 0
    gt35k_steps = 0
    engaged_off_preheat = 0
    engaged_off_occ = 0
    occ_gt35k_low_hw = 0
    occ_gt5k_low_hw = 0
    arrival_events: list[dict[str, Any]] = []
    worst_peak: dict[str, Any] = {"worst_k": -1.0, "step": -1}

    for step in range(max_steps):
        s_obs = policy.p.sanitize_obs(obs)
        # Snapshot lead scales BEFORE policy.select_action updates them
        lead_scales_pre = policy.lead_tuner.lead_scales.copy()
        ahu_scales_pre = policy.lead_tuner.ahu_lead_scales.copy()
        was_morning_checked = bool(policy.lead_tuner.morning_checked)

        action = policy.select_action(obs)
        st = policy.observer.update_state_cache if hasattr(
            policy.observer, "update_state_cache"
        ) else None
        _ = st

        # Read post-action internal state cleanly without mutating policy
        obs_c = policy.observer
        lt = policy.lead_tuner
        slv = policy.solver
        cont_hour, dow, cm_now, _cm_soon, raw_occ = policy.p.decode_time(s_obs)
        h_to = float(policy.p.hours_to_next_comfort(cont_hour, dow, cm_now))
        t_obs = (
            obs_c.seen.copy()
            if obs_c.seen is not None
            else np.zeros(policy.n_zones)
        )
        t_mass = obs_c.mass.copy() if obs_c.mass is not None else t_obs.copy()
        rec_last = obs_c.applied[-1] if obs_c.applied else None

        # Reconstruct AHU discrete commands & pressures from action dict
        disc = action["discrete_action"]
        cont = action["continuous_action"]
        ahu_runs = [int(disc[a.act_discrete_idx]) for a in policy.p.ahus]
        ahu_ps = [
            _from_norm(a.pressure_range, float(cont[a.act_pressure_idx]))
            if a.act_pressure_idx is not None
            else 0.0
            for a in policy.p.ahus
        ]
        ahu_sats = [
            _from_norm(a.sat_range, float(cont[a.act_temp_idx]))
            for a in policy.p.ahus
        ]

        # Recompute raw lead for diagnostics using observer state snapshot
        t_out_mean = float(obs_c.t_out_ema_24h)
        oats = []
        for a in policy.p.ahus:
            if a.obs_oat_idx is not None:
                oats.append(policy.p.denorm(s_obs, a.obs_oat_idx, 290.0))
        t_out_now = float(np.mean(oats)) if oats else t_out_mean
        t_hw_obs = (
            float(rec_last.t_hw_obs_at_cmd) if rec_last is not None else 330.0
        )
        t_hw_cmd = float(rec_last.t_hw_cmd) if rec_last is not None else 313.5
        dp_cmd = float(rec_last.dp_bar) if rec_last is not None else 0.0
        hws_on = int(rec_last.hws_on) if rec_last is not None else 0
        coil_w = (
            rec_last.coil_w.copy()
            if rec_last is not None
            else np.zeros(policy.n_zones)
        )

        # Compute actual raw lead hours and engagement check
        lc_cur = lt._lead_class_for(cont_hour, dow, lt.morning_start_hour)
        f_fc = (
            1.0
            if obs_c.is_warm_regime
            else obs_c.forecast_lead_factor(t_out_now, cont_hour, h_to)
        )
        ahu_raw_h = np.zeros(policy.n_ahus, dtype=np.float64)
        ahu_clip_h = np.zeros(policy.n_ahus, dtype=np.float64)
        ahu_gap_k = np.zeros(policy.n_ahus, dtype=np.float64)
        for k, z_idx in enumerate(lt.ahu_zone_indices):
            if z_idx.size == 0:
                continue
            gap_k = float(
                np.max(
                    np.maximum(
                        (zlo_c[z_idx] + lt.cold_base_margin_k) - t_obs[z_idx],
                        t_obs[z_idx] - (zhi_c[z_idx] - lt.cold_base_margin_k),
                    )
                )
            )
            ahu_gap_k[k] = gap_k
            sc = (
                float(ahu_scales_pre[lc_cur, k])
                if lt.per_ahu_lead_scale
                else float(lead_scales_pre[lc_cur])
            )
            r_h = (
                (lt.cold_lead_base_h + lt.cold_lead_h_per_k * max(gap_k, 0.0))
                * sc
                * f_fc
            )
            ahu_raw_h[k] = r_h
            ahu_clip_h[k] = float(
                np.clip(r_h, lt.cold_lead_min_h, lt.cold_lead_max_h)
            )

        # Check engaged-but-OFF events
        for k, z_idx in enumerate(lt.ahu_zone_indices):
            if z_idx.size == 0:
                continue
            if cm_now and (not obs_c._occ_seen_today and h_to == 0.0):
                pass
            if cm_now and ahu_runs[k] == 0 and ahu_gap_k[k] > 1.0:
                engaged_off_occ += 1
            elif (
                (not cm_now)
                and (h_to <= ahu_clip_h[k])
                and ahu_runs[k] == 0
                and ahu_gap_k[k] > 1.0
            ):
                engaged_off_preheat += 1

        # Arrival check event log (when morning_checked transitions False -> True)
        if (not was_morning_checked) and bool(lt.morning_checked):
            z_devs_arr = np.maximum(
                np.maximum(zlo_c - t_obs, t_obs - zhi_c), 0.0
            )
            w_z = int(np.argmax(z_devs_arr))
            w_a = int(z2a[w_z])
            arrival_events.append(
                {
                    "step": int(step),
                    "day": int(step // 288),
                    "dow": int(dow),
                    "lc": int(lt.lead_class),
                    "cont_hour": round(float(cont_hour), 3),
                    "max_late_k": round(float(z_devs_arr[w_z]), 3),
                    "worst_zone": policy.p.zones[w_z].room_id,
                    "worst_ahu": int(w_a),
                    "t_out": round(t_out_now, 2),
                    "t_hw_obs": round(t_hw_obs, 2),
                    "scale_before": round(
                        float(
                            ahu_scales_pre[lt.lead_class, w_a]
                            if lt.per_ahu_lead_scale
                            else lead_scales_pre[lt.lead_class]
                        ),
                        3,
                    ),
                    "scale_after": round(
                        float(
                            lt.ahu_lead_scales[lt.lead_class, w_a]
                            if lt.per_ahu_lead_scale
                            else lt.lead_scales[lt.lead_class]
                        ),
                        3,
                    ),
                    "sat_flag": bool(
                        lt.ahu_lead_sat[w_a]
                        if lt.per_ahu_lead_scale
                        else lt.lead_saturated
                    ),
                }
            )

        obs, reward, terminated, truncated, _info = env.step(action)
        rewards[step] = float(reward)
        ri = last_ri[0]
        rr = last_rr[0]
        if rr is not None:
            p_terms[step] = float(getattr(rr, "productivity_reward", 0.0))
            c_terms[step] = float(getattr(rr, "carbon_cost", 0.0))
            e_terms[step] = float(
                getattr(rr, "electricity_energy_cost", 0.0)
            ) + float(getattr(rr, "natural_gas_energy_cost", 0.0))
        else:
            p_terms[step] = 0.0
            c_terms[step] = 0.0
            e_terms[step] = 0.0

        # Evaluate true post-step occupied zone excursion via reward_info
        s_next = policy.p.sanitize_obs(obs)
        t_next = np.empty(policy.n_zones, dtype=np.float64)
        for i, z in enumerate(policy.p.zones):
            t_next[i] = policy.p.denorm(s_next, z.obs_temp_idx, 294.0)

        is_occ_true = False
        w_val = 0.0
        w_zone_name = (
            policy.p.zones[0].room_id if policy.n_zones > 0 else "none"
        )
        name_to_idx = {z.room_id: i for i, z in enumerate(policy.p.zones)}
        if ri is not None:
            for zname, zr in ri.zone_reward_infos.items():
                if float(zr.average_occupancy) > 0.0:
                    is_occ_true = True
                    tz = float(zr.zone_air_temperature)
                    lo_z = float(zr.heating_setpoint_temperature)
                    hi_z = float(zr.cooling_setpoint_temperature)
                    exc = max(0.0, lo_z - tz, tz - hi_z)
                    if exc > w_val:
                        w_val = exc
                        w_zone_name = str(zname)
        w_idx = int(name_to_idx.get(w_zone_name, 0))
        w_ahu = int(z2a[w_idx]) if policy.n_zones > 0 else -1

        if is_occ_true:
            occ_steps += 1
            if w_val > 5.0:
                gt5k_steps += 1
                if t_hw_obs < 345.0:
                    occ_gt5k_low_hw += 1
            if w_val > 3.5:
                gt35k_steps += 1
                if t_hw_obs < 345.0:
                    occ_gt35k_low_hw += 1

            day = int(step // 288)
            if w_val >= 2.5:
                prev_pk = daily_peaks.get(day)
                if prev_pk is None or w_val > prev_pk["worst_k"]:
                    daily_peaks[day] = {
                        "day": day,
                        "step": int(step),
                        "dow": int(dow),
                        "cont_hour": round(float(cont_hour), 3),
                        "worst_k": round(w_val, 3),
                        "worst_zone": policy.p.zones[w_idx].room_id,
                        "worst_ahu": w_ahu,
                        "t_air_next": round(float(t_next[w_idx]), 2),
                        "t_mass": round(float(t_mass[w_idx]), 2),
                        "c_lo": round(float(c_lo_scalar), 2),
                        "t_out": round(t_out_now, 2),
                        "t_hw_obs": round(t_hw_obs, 2),
                        "t_hw_cmd": round(t_hw_cmd, 2),
                        "dp_cmd": round(dp_cmd, 2),
                        "hws_on": hws_on,
                        "ahu_run": int(ahu_runs[w_ahu]) if w_ahu >= 0 else -1,
                        "ahu_p_pa": (
                            round(float(ahu_ps[w_ahu]), 1) if w_ahu >= 0 else 0.0
                        ),
                        "ahu_sat_k": (
                            round(float(ahu_sats[w_ahu]), 2) if w_ahu >= 0 else 0.0
                        ),
                        "zone_coil_kw": round(float(coil_w[w_idx]) / 1000.0, 2),
                        "scale_lc": round(
                            float(
                                ahu_scales_pre[lc_cur, w_ahu]
                                if (lt.per_ahu_lead_scale and w_ahu >= 0)
                                else lead_scales_pre[lc_cur]
                            ),
                            3,
                        ),
                        "boost_active": bool(step < slv.boost_until),
                    }

            if w_val > worst_peak["worst_k"]:
                worst_peak = {
                    "day": day,
                    "step": int(step),
                    "dow": int(dow),
                    "cont_hour": round(float(cont_hour), 3),
                    "worst_k": round(w_val, 3),
                    "worst_zone_idx": w_idx,
                    "worst_zone": policy.p.zones[w_idx].room_id,
                    "worst_ahu": w_ahu,
                }

        # Store lightweight step snapshot for post-hoc window extraction around peak
        step_records.append(
            {
                "s": int(step),
                "dow": int(dow),
                "ch": round(float(cont_hour), 3),
                "cm": int(cm_now),
                "occ": int(is_occ_true),
                "h_to": round(h_to, 3),
                "t_out": round(t_out_now, 2),
                "t_hw": round(t_hw_obs, 2),
                "hw_cmd": round(t_hw_cmd, 2),
                "dp": round(dp_cmd, 2),
                "ahu_runs": ahu_runs,
                "ahu_ps": [round(x, 0) for x in ahu_ps],
                "ahu_raw_h": [round(float(x), 2) for x in ahu_raw_h],
                "ahu_clip_h": [round(float(x), 2) for x in ahu_clip_h],
                "t_min_by_ahu": [
                    round(float(np.min(t_next[z_i])), 2) if z_i.size > 0 else 0.0
                    for z_i in lt.ahu_zone_indices
                ],
                "t_air_z": t_next.astype(np.float32),
                "t_mass_z": t_mass.astype(np.float32),
                "coil_z": coil_w.astype(np.float32),
            }
        )

        if terminated or truncated:
            break

    # Extract 8-hour pre-arrival trace around the episode's worst occupied peak
    peak_window: list[dict[str, Any]] = []
    if worst_peak["step"] >= 0:
        ps = int(worst_peak["step"])
        wz = int(worst_peak["worst_zone_idx"])
        wa = int(worst_peak["worst_ahu"])
        s0 = max(0, ps - 96)
        s1 = min(len(step_records) - 1, ps + 12)
        for idx in range(s0, s1 + 1):
            # Every 6 steps (30m) early, every 1 step (5m) within 90m of peak
            if idx < ps - 18 and (idx - s0) % 6 != 0:
                continue
            r = step_records[idx]
            tz = float(r["t_air_z"][wz])
            tm = float(r["t_mass_z"][wz])
            cw = float(r["coil_z"][wz]) / 1000.0
            peak_window.append(
                {
                    "s": r["s"],
                    "dow": r["dow"],
                    "ch": r["ch"],
                    "cm": r["cm"],
                    "occ": r["occ"],
                    "h_to": r["h_to"],
                    "t_out": r["t_out"],
                    "z_t": round(tz, 2),
                    "z_mass": round(tm, 2),
                    "z_gap": round(float(c_lo_scalar) - tz, 2),
                    "ahu_raw_h": r["ahu_raw_h"][wa] if wa >= 0 else 0.0,
                    "ahu_clip_h": r["ahu_clip_h"][wa] if wa >= 0 else 0.0,
                    "ahu_run": r["ahu_runs"][wa] if wa >= 0 else -1,
                    "ahu_p": r["ahu_ps"][wa] if wa >= 0 else 0.0,
                    "t_hw": r["t_hw"],
                    "hw_cmd": r["hw_cmd"],
                    "dp": r["dp"],
                    "coil_kw": round(cw, 2),
                }
            )

    mae = float(np.mean(np.abs(rewards)))
    return {
        "scenario_id": str(scen["scenario_id"]),
        "config_id": cfg_id,
        "v6_hash": compute_v6_hash(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_ahus": policy.n_ahus,
        "n_zones": policy.n_zones,
        "c_lo": float(c_lo_scalar),
        "c_hi": float(c_hi_scalar),
        "mae": round(mae, 6),
        "mean_p": round(float(np.mean(p_terms)), 6),
        "mean_c": round(float(np.mean(c_terms)), 6),
        "mean_e": round(float(np.mean(e_terms)), 6),
        "occ_steps": occ_steps,
        "gt5k_steps": gt5k_steps,
        "gt35k_steps": gt35k_steps,
        "occ_gt5k_low_hw_steps": occ_gt5k_low_hw,
        "occ_gt35k_low_hw_steps": occ_gt35k_low_hw,
        "engaged_off_preheat_steps": engaged_off_preheat,
        "engaged_off_occ_steps": engaged_off_occ,
        "worst_peak": worst_peak,
        "final_lead_scales": np.round(policy.lead_tuner.lead_scales, 3).tolist(),
        "final_ahu_lead_scales": np.round(
            policy.lead_tuner.ahu_lead_scales, 3
        ).tolist(),
        "daily_peaks_ge_2_5k": sorted(
            daily_peaks.values(), key=lambda x: x["worst_k"], reverse=True
        )[:10],
        "arrival_late_events": [
            e for e in arrival_events if e["max_late_k"] > 0.25
        ][:20],
        "worst_peak_window": peak_window,
    }


def main() -> None:
    """Run parallel DEV-only cold-morning forensic diagnosis on V6."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=8640)
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=REPO_ROOT / "reports" / "v7_diag" / "v6_cold_morning_dev_trace.json",
    )
    args = parser.parse_args()

    all_dev = load_stage4c_scenarios(REPO_ROOT)
    assert_scenarios_safe(all_dev)
    by_id = {str(s["scenario_id"]): s for s in all_dev}
    selected = [by_id[sid] for sid in DEV_COLD_SCENARIO_IDS]
    assert_scenarios_safe(selected)

    jobs: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
    for scen in selected:
        for cfg_id, kw in DIAG_CONFIGS.items():
            jobs.append((scen, cfg_id, kw))

    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_trace_episode, s, c, kw, args.max_steps): (
                s["scenario_id"],
                c,
            )
            for s, c, kw in jobs
        }
        for fut in as_completed(futs):
            sid, cid = futs[fut]
            res = fut.result()
            results.append(res)
            wp = res["worst_peak"]
            print(
                f"DONE {sid:36s} | {cid:14s} | MAE={res['mae']:.6f} "
                f"| >5K={res['gt5k_steps']:3d} | wK={wp['worst_k']:5.2f}K "
                f"(d={wp.get('day')},dow={wp.get('dow')},ch={wp.get('cont_hour')}) "
                f"| off_pre={res['engaged_off_preheat_steps']} "
                f"off_occ={res['engaged_off_occ_steps']} "
                f"low_hw5={res['occ_gt5k_low_hw_steps']}",
                flush=True,
            )

    results.sort(key=lambda r: (r["scenario_id"], r["config_id"]))
    payload = {
        "v6_hash": compute_v6_hash(),
        "max_steps": args.max_steps,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "scenarios": list(DEV_COLD_SCENARIO_IDS),
        "results": results,
    }
    atomic_write_json(args.out, payload)
    print(f"\nSaved {len(results)} traces to {args.out} in {payload['total_wall_s']}s")


if __name__ == "__main__":
    main()
