"""Phase 2A: Step-level energy & reward-bucket audit of V1 `supervisory_v4_tight` on `tune_fast`."""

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

import datetime as dt
import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.cv import FOLDS_PATH, load_folds
from sb_ctrl.experiment import atomic_write_json
from sb_ctrl.io import REPORTS_DIR, configure_runtime_caches, ensure_simulator_paths, load_scenario_env, validate_policy_action
from sb_ctrl.policies.supervisory import SupervisoryV4TightPolicy

BUCKETS = (
    "unocc_idle_boiler_loss",
    "unocc_precond",
    "unocc_freeze_guard",
    "holiday_pre_detect",
    "warm_standby_holiday",
    "warm_standby_post_depart",
    "unocc_off_zero",
    "occ_low_load_ahu",
    "occ_high_load_ahu",
    "occ_coast_off",
)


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


def _audit_one(args_tuple: tuple[str, str, int]) -> dict[str, Any]:
    scen_id, scen_dir_rel, max_steps = args_tuple
    t0 = time.perf_counter()
    ensure_simulator_paths()
    from smart_buildings.smart_control.utils import conversion_utils

    env, meta, spec = load_scenario_env(REPO_ROOT / scen_dir_rel)
    policy = SupervisoryV4TightPolicy(meta, spec)
    p = policy.p

    last_bundle: list[Any] = [None, None]
    orig_get_ri = env.get_reward_info_and_response

    def _hooked_get_ri():
        ri, rr = orig_get_ri()
        last_bundle[0] = ri
        last_bundle[1] = rr
        return ri, rr

    env.get_reward_info_and_response = _hooked_get_ri

    obs, _ = env.reset()
    n_steps = 0
    max_id_err = 0.0
    total_mae_sum = 0.0

    # Per-step compact records (assigned to buckets after day_has_occ is known)
    recs: list[tuple[Any, ...]] = []
    day_has_occ: dict[dt.date, bool] = {}

    sum_ahu_on_frac = 0.0
    sum_hws_on = 0.0
    sum_t_hw = 0.0
    steps_max_dmp_lt_030 = 0
    steps_ahu_on = 0

    for _ in range(max_steps):
        s_obs = p.sanitize_obs(obs)
        cont_hour, dow, cm_now, _cm_soon, _num_occ = p.decode_time(s_obs)
        hours_to_comfort = p.hours_to_next_comfort(cont_hour, dow, cm_now)

        act = validate_policy_action(policy.get_action(obs), spec)
        disc = act["discrete_action"]
        cont = act["continuous_action"]

        obs_st = policy.observer._prev1
        c_lo = p.comfort_temp_window[0]
        is_hol = False
        all_dep = False
        fg_active = False
        precond_active = False
        if policy.observer.step > 0:
            t_out_cur = float(policy.observer._last_t_out)
            # Recover flags matching SupervisoryV4TightPolicy logic
            max_occ_today = float(policy.observer._max_occ_today)
            is_occ_est = max_occ_today > 0.0
            fg_ok, fg_drop = policy._freeze_guard_drop(
                type("S", (), {"t_air_now": policy.observer.t_air_prev})(), t_out_cur
            )
            ms = float(p.morning_start_hour)
            es = float(p.evening_start_hour)
            is_hol = (
                policy.observer._occ_zero_seen_unocc
                and (dow < 5)
                and (cont_hour >= ms + 1.75)
                and (max_occ_today <= 0.0)
            )
            all_dep = (
                policy.observer._occ_zero_seen_unocc
                and (cont_hour >= max(ms + 7.5, es - 5.5))
                and is_occ_est
            )
            if obs_st is not None:
                fg_active = (not cm_now) and fg_ok and (float(np.min(policy.observer.t_air_prev)) < (c_lo - fg_drop))
                precond_active = (not cm_now) and (not fg_active) and (int(np.any(disc[:-1] == 1)) or int(disc[p.water_discrete_idx]) == 1)

        ahu_disc = disc[:-1]
        any_ahu_on = int(np.any(ahu_disc == 1))
        hws_on = int(disc[p.water_discrete_idx]) if 0 <= p.water_discrete_idx < disc.size else 0
        dmp_vals = obs_st.damper if obs_st is not None else np.zeros(max(1, len(p.zones)), dtype=np.float64)
        if any_ahu_on:
            # Active AHUs' zone dampers from continuous action
            active_dmps = []
            for z in p.zones:
                if z.act_damper_idx is not None and disc[p.ahus[z.ahu_idx].act_discrete_idx] == 1:
                    raw_n = float(cont[z.act_damper_idx])
                    dr = p.damper_range
                    d_nat = dr.min_native + (raw_n - dr.min_norm) / max(dr.max_norm - dr.min_norm, 1e-9) * (dr.max_native - dr.min_native)
                    active_dmps.append(float(np.clip(d_nat, 0.0, 1.0)))
            mean_active_dmp = float(np.mean(active_dmps)) if active_dmps else 0.0
            max_active_dmp = float(np.max(active_dmps)) if active_dmps else 0.0
        else:
            mean_active_dmp = 0.0
            max_active_dmp = 0.0

        t_hw_obs = float(policy.observer._last_t_hw_obs)

        obs, r, term, trunc, _ = env.step(act)
        ri, rr = last_bundle[0], last_bundle[1]
        r_val = float(r)
        p_term = 0.6 * float(rr.normalized_productivity_regret)
        c_term = 0.2 * float(rr.normalized_energy_cost)
        e_term = 0.2 * float(rr.normalized_carbon_emission)
        id_err = abs((p_term - c_term - e_term) - r_val)
        if id_err > max_id_err:
            max_id_err = id_err

        blower_w = sum(float(a.blower_electrical_energy_rate) for a in ri.air_handler_reward_infos.values())
        ac_w = sum(abs(float(a.air_conditioning_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values())
        pump_w = sum(float(b.pump_electrical_energy_rate) for b in ri.boiler_reward_infos.values()) + sum(
            float(h.pump_electrical_energy_rate) for h in ri.heat_pump_reward_infos.values()
        )
        gas_w = sum(float(b.natural_gas_heating_energy_rate) for b in ri.boiler_reward_infos.values())
        total_occ = float(rr.total_occupancy)

        step_ts = conversion_utils.proto_to_pandas_timestamp(ri.start_timestamp) - dt.timedelta(seconds=300)
        dkey = step_ts.date()
        if total_occ > 0.0:
            day_has_occ[dkey] = True
        else:
            day_has_occ.setdefault(dkey, False)

        # Infer post-departure accurately via policy's own all_departed flag evaluated inside step
        recs.append(
            (
                dkey,
                int(dow),
                float(cont_hour),
                bool(cm_now),
                total_occ,
                any_ahu_on,
                hws_on,
                mean_active_dmp,
                fg_active,
                precond_active,
                is_hol,
                p_term,
                c_term,
                e_term,
                blower_w,
                ac_w,
                pump_w,
                gas_w,
            )
        )

        n_steps += 1
        total_mae_sum += -r_val
        sum_ahu_on_frac += float(np.mean(ahu_disc)) if ahu_disc.size > 0 else 0.0
        sum_hws_on += float(hws_on)
        sum_t_hw += t_hw_obs
        if any_ahu_on:
            steps_ahu_on += 1
            if max_active_dmp < 0.30:
                steps_max_dmp_lt_030 += 1

        if term or trunc:
            break

    if max_id_err >= 1e-5:
        raise AssertionError(f"Identity error {max_id_err} >= 1e-5 on {scen_id}")

    bucket_stats: dict[str, dict[str, float]] = {
        b: {
            "steps": 0,
            "p_term_sum": 0.0,
            "c_term_sum": 0.0,
            "e_term_sum": 0.0,
            "mae_contrib": 0.0,
            "blower_w_sum": 0.0,
            "ac_w_sum": 0.0,
            "pump_w_sum": 0.0,
            "gas_w_sum": 0.0,
        }
        for b in BUCKETS
    }

    cur_day = None
    occ_seen_today = False
    ms_h = float(p.morning_start_hour)
    for rec in recs:
        (
            dkey,
            dow_i,
            ch_i,
            cm_i,
            tot_occ,
            any_ahu,
            hws_i,
            mean_dmp,
            fg_act,
            _pre_act,
            _is_hol,
            pt,
            ct,
            et,
            bw,
            aw,
            pw,
            gw,
        ) = rec
        if dkey != cur_day:
            cur_day = dkey
            occ_seen_today = False
        if tot_occ > 0.0:
            occ_seen_today = True

        if tot_occ > 0.0:
            if any_ahu == 0:
                bk = "occ_coast_off"
            elif mean_dmp < 0.30:
                bk = "occ_low_load_ahu"
            else:
                bk = "occ_high_load_ahu"
        else:
            if cm_i and dow_i < 5 and (not day_has_occ.get(dkey, False)):
                bk = "holiday_pre_detect" if ch_i < (ms_h + 1.75) else "warm_standby_holiday"
            elif cm_i and occ_seen_today and ch_i >= 13.0:
                bk = "warm_standby_post_depart"
            elif fg_act:
                bk = "unocc_freeze_guard"
            elif any_ahu == 1 or hws_i == 1:
                bk = "unocc_precond"
            elif gw > 1.0:
                bk = "unocc_idle_boiler_loss"
            else:
                bk = "unocc_off_zero"

        st_b = bucket_stats[bk]
        st_b["steps"] += 1
        st_b["p_term_sum"] += pt
        st_b["c_term_sum"] += ct
        st_b["e_term_sum"] += et
        st_b["mae_contrib"] += (ct + et - pt) / n_steps
        st_b["blower_w_sum"] += bw
        st_b["ac_w_sum"] += aw
        st_b["pump_w_sum"] += pw
        st_b["gas_w_sum"] += gw

    mae_vs_zero = total_mae_sum / n_steps
    bucket_mae_sum = sum(v["mae_contrib"] for v in bucket_stats.values())
    bucket_steps_sum = sum(v["steps"] for v in bucket_stats.values())
    assert bucket_steps_sum == n_steps, f"Bucket steps {bucket_steps_sum} != {n_steps}"
    assert abs(bucket_mae_sum - mae_vs_zero) < 1e-5, f"Bucket MAE {bucket_mae_sum} != {mae_vs_zero}"

    return {
        "scenario_id": scen_id,
        "num_steps": n_steps,
        "mae_vs_zero": mae_vs_zero,
        "max_identity_err": max_id_err,
        "ahu_on_frac": sum_ahu_on_frac / n_steps,
        "hws_on_frac": sum_hws_on / n_steps,
        "mean_t_hw_k": sum_t_hw / n_steps,
        "pct_steps_max_damper_lt_030": (100.0 * steps_max_dmp_lt_030 / n_steps),
        "pct_active_ahu_steps_max_damper_lt_030": (100.0 * steps_max_dmp_lt_030 / steps_ahu_on) if steps_ahu_on else 0.0,
        "buckets": {
            bk: {
                "steps": int(v["steps"]),
                "pct_steps": 100.0 * v["steps"] / n_steps,
                "mae_contrib": v["mae_contrib"],
                "mae_share_pct": (100.0 * v["mae_contrib"] / mae_vs_zero) if mae_vs_zero > 0 else 0.0,
                "mean_p_term_contrib": v["p_term_sum"] / n_steps,
                "mean_ce_term_contrib": (v["c_term_sum"] + v["e_term_sum"]) / n_steps,
                "mean_blower_w_overall": v["blower_w_sum"] / n_steps,
                "mean_ac_w_overall": v["ac_w_sum"] / n_steps,
                "mean_pump_w_overall": v["pump_w_sum"] / n_steps,
                "mean_gas_w_overall": v["gas_w_sum"] / n_steps,
            }
            for bk, v in bucket_stats.items()
        },
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    folds = load_folds(FOLDS_PATH, include_locked=False)
    tf = folds[folds["is_tune_fast"]].sort_values("scenario_id")
    tasks = [(str(r["scenario_id"]), str(r["scenario_dir"]), 8640) for _, r in tf.iterrows()]
    print(f"Running Phase 2A energy-bucket audit on {len(tasks)} tune_fast scenarios (8,640 steps each)...", flush=True)

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6, initializer=_init_worker) as pool:
        futs = {pool.submit(_audit_one, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"  [done] {res['scenario_id']:30s} MAE={res['mae_vs_zero']:.6f} "
                f"ahu_on={res['ahu_on_frac']:.2f} hws_on={res['hws_on_frac']:.2f} "
                f"Thw={res['mean_t_hw_k']:.1f}K wall={res['wall_s']:.1f}s",
                flush=True,
            )

    results.sort(key=lambda r: r["scenario_id"])
    n_ep = len(results)
    mean_mae = sum(r["mae_vs_zero"] for r in results) / n_ep
    agg_buckets: dict[str, dict[str, float]] = {}
    for bk in BUCKETS:
        mc = sum(r["buckets"][bk]["mae_contrib"] for r in results) / n_ep
        ps = sum(r["buckets"][bk]["pct_steps"] for r in results) / n_ep
        bw = sum(r["buckets"][bk]["mean_blower_w_overall"] for r in results) / n_ep
        aw = sum(r["buckets"][bk]["mean_ac_w_overall"] for r in results) / n_ep
        gw = sum(r["buckets"][bk]["mean_gas_w_overall"] for r in results) / n_ep
        agg_buckets[bk] = {
            "pct_steps": ps,
            "mae_contrib": mc,
            "mae_share_pct": 100.0 * mc / mean_mae if mean_mae > 0 else 0.0,
            "mean_blower_w": bw,
            "mean_ac_w": aw,
            "mean_gas_w": gw,
        }

    out_dir = REPORTS_DIR / "v2_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy": "supervisory_v4_tight",
        "split": "tune_fast",
        "steps": 8640,
        "mean_mae": mean_mae,
        "max_identity_err": max(r["max_identity_err"] for r in results),
        "mean_ahu_on_frac": sum(r["ahu_on_frac"] for r in results) / n_ep,
        "mean_hws_on_frac": sum(r["hws_on_frac"] for r in results) / n_ep,
        "mean_t_hw_k": sum(r["mean_t_hw_k"] for r in results) / n_ep,
        "mean_pct_steps_max_damper_lt_030": sum(r["pct_steps_max_damper_lt_030"] for r in results) / n_ep,
        "aggregate_buckets": agg_buckets,
        "episodes": results,
    }
    atomic_write_json(out_dir / "v4_tight_energy_audit.json", payload)

    md_lines = [
        "# Phase 2A — `supervisory_v4_tight` Step-Level Energy-Bucket Audit (`tune_fast`, 8,640 steps)",
        "",
        f"- **Mean MAE:** `{mean_mae:.6f}` (`max_identity_err = {payload['max_identity_err']:.2e}`)",
        f"- **Mean Actuation:** AHU ON `{payload['mean_ahu_on_frac']*100:.1f}%`, HWS ON `{payload['mean_hws_on_frac']*100:.1f}%`, mean `T_hw = {payload['mean_t_hw_k']:.1f} K`, max damper `< 0.30` on `{payload['mean_pct_steps_max_damper_lt_030']:.1f}%` of all steps",
        "",
        "## Mutually Exclusive Bucket Breakdown",
        "",
        "| Bucket | Steps (%) | MAE Contrib | Share of Total MAE (%) | Fan (W) | AC (W) | Gas (W) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for bk in BUCKETS:
        b = agg_buckets[bk]
        md_lines.append(
            f"| `{bk}` | {b['pct_steps']:.2f}% | {b['mae_contrib']:.6f} | **{b['mae_share_pct']:.2f}%** | {b['mean_blower_w']:.0f} | {b['mean_ac_w']:.0f} | {b['mean_gas_w']:.0f} |"
        )
    unocc_plus_low = (
        agg_buckets["unocc_idle_boiler_loss"]["mae_share_pct"]
        + agg_buckets["unocc_precond"]["mae_share_pct"]
        + agg_buckets["unocc_freeze_guard"]["mae_share_pct"]
        + agg_buckets["holiday_pre_detect"]["mae_share_pct"]
        + agg_buckets["warm_standby_holiday"]["mae_share_pct"]
        + agg_buckets["warm_standby_post_depart"]["mae_share_pct"]
        + agg_buckets["occ_low_load_ahu"]["mae_share_pct"]
    )
    md_lines.extend(["", f"**Combined `unocc + occ_low_load_ahu` targetable MAE share:** **`{unocc_plus_low:.2f}%`**", ""])
    (out_dir / "v4_tight_energy_audit.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n=== Mean MAE={mean_mae:.6f} | Combined unocc + occ_low_load_ahu share = {unocc_plus_low:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
