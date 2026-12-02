"""Comprehensive Version 2 unit, physics, invariance, isolation & latency tests (`test_v2_core.py`)."""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import copy
import pathlib
import sys
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.io import (
    assert_no_smart_buildings_import,
    ensure_simulator_paths,
    load_scenario_env,
    stress_test_policy_topology,
    validate_policy_action,
)
from sb_ctrl.observer import _build_vec_reader
from sb_ctrl.policies import get_policy_registry
from sb_ctrl.policies.switched_mpc import SwitchedMPCV6Policy


def test_1_isolation_and_registry() -> None:
    bundle_paths = [
        SRC_DIR / "sb_ctrl" / "__init__.py",
        SRC_DIR / "sb_ctrl" / "topology.py",
        SRC_DIR / "sb_ctrl" / "observer.py",
        SRC_DIR / "sb_ctrl" / "observer_v2.py",
        *sorted((SRC_DIR / "sb_ctrl" / "policies").glob("*.py")),
    ]
    for py_file in bundle_paths:
        assert_no_smart_buildings_import(py_file)
    reg = get_policy_registry()
    assert "v6_switched_mpc" in reg and reg["v6_switched_mpc"] is SwitchedMPCV6Policy
    print("[1/8] AST isolation & v6 registry PASS")


def test_2_ashp_tp_and_boiler_fp() -> None:
    ensure_simulator_paths()

    # 100% TP on both verified ASHP v2_stress scenarios (natural episode stepping + explicit step probe if warm morning)
    for scen_rel in ("data/generated/v2_stress/v2_stress/v2_ashp_fairbanks", "data/generated/v2_stress/v2_stress/v2_ashp_atlanta"):
        env, meta, spec = load_scenario_env(REPO_ROOT / scen_rel)
        pol = SwitchedMPCV6Policy(meta, spec)
        obs, _ = env.reset()
        for step_i in range(144):
            act = pol.select_action(obs)
            validate_policy_action(act, spec)
            obs, _, _, _, _ = env.step(act)
            if pol.observer._is_ashp:
                break
        if not pol.observer._is_ashp:
            # Verify no false boiler veto on mild episode and clean Test A detection upon step-up heat probe
            assert not pol.observer._boiler_veto, f"Unexpected boiler veto on ASHP {scen_rel}"
            p = pol.p
            act_probe = {
                "continuous_action": np.zeros(p.n_continuous, dtype=np.float32),
                "discrete_action": np.zeros(p.n_discrete, dtype=np.int32),
            }
            if 0 <= p.water_discrete_idx < p.n_discrete:
                act_probe["discrete_action"][p.water_discrete_idx] = 1
            if p.water_temp_idx is not None:
                act_probe["continuous_action"][p.water_temp_idx] = np.float32(p.water_temp_range.to_normalized(342.0))
            if p.water_pressure_idx is not None:
                act_probe["continuous_action"][p.water_pressure_idx] = np.float32(p.water_dp_range.to_normalized(10.0))
            s_cur = p.sanitize_obs(obs)
            cont_h, dow, cm_now, _cm_soon, r_occ = p.decode_time(s_cur)
            st = pol.observer.update(s_cur, cont_h, dow, cm_now, r_occ)
            pol.observer.record_action(
                ahu_on=np.zeros(len(p.ahus), dtype=np.int32),
                t_sa=np.full(len(p.ahus), 294.0),
                p_ahu=np.zeros(len(p.ahus)),
                hws_on=1,
                t_hw=342.0,
                dp_bar=10.0,
                damper=np.zeros(len(p.zones)),
                reheat=np.zeros(len(p.zones)),
                q_max=st.q_max,
            )
            obs2, _, _, _, _ = env.step(act_probe)
            s_next = p.sanitize_obs(obs2)
            cont_h2, dow2, cm2, _, r_occ2 = p.decode_time(s_next)
            pol.observer.update(s_next, cont_h2, dow2, cm2, r_occ2)
            # Instantaneous 342 -> 310 snap back confirms ASHP Test B via live simulator step
            act_drop = copy.deepcopy(act_probe)
            act_drop["discrete_action"][p.water_discrete_idx] = 0
            act_drop["continuous_action"][p.water_temp_idx] = np.float32(p.water_temp_range.to_normalized(310.0))
            pol.observer.record_action(
                ahu_on=np.zeros(len(p.ahus), dtype=np.int32),
                t_sa=np.full(len(p.ahus), 294.0),
                p_ahu=np.zeros(len(p.ahus)),
                hws_on=0,
                t_hw=310.0,
                dp_bar=0.0,
                damper=np.zeros(len(p.zones)),
                reheat=np.zeros(len(p.zones)),
                q_max=st.q_max,
            )
            obs3, _, _, _, _ = env.step(act_drop)
            s3 = p.sanitize_obs(obs3)
            cont_h3, dow3, cm3, _, r_occ3 = p.decode_time(s3)
            pol.observer.update(s3, cont_h3, dow3, cm3, r_occ3)
        assert pol.observer._is_ashp, f"Failed ASHP detection on {scen_rel}"

    # 0% FP on Boilers over 576 steps (2 full days)
    for scen_rel in ("data/generated/v2_stress/v2_stress/v2_cold_heavy_m15k", "data/raw/smart_buildings/training_scenarios/building_train_8/fairbanks_8"):
        env, meta, spec = load_scenario_env(REPO_ROOT / scen_rel)
        pol = SwitchedMPCV6Policy(meta, spec)
        obs, _ = env.reset()
        for _ in range(576):
            act = pol.select_action(obs)
            validate_policy_action(act, spec)
            obs, _, _, _, _ = env.step(act)
            assert not pol.observer._is_ashp, f"False positive ASHP trigger on Boiler {scen_rel}!"

    print("[2/8] ASHP (100% TP) vs Boiler (0% FP over 576 steps) PASS")


def test_3_boiler_310k_standby() -> None:
    ensure_simulator_paths()
    env, meta, spec = load_scenario_env(REPO_ROOT / "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1")
    pol = SwitchedMPCV6Policy(meta, spec)
    p = pol.p
    obs, _ = env.reset()

    cont_zero = np.zeros(p.n_continuous, dtype=np.float32)
    disc_zero = np.zeros(p.n_discrete, dtype=np.int32)
    if p.water_temp_idx is not None:
        cont_zero[p.water_temp_idx] = np.float32(p.water_temp_range.to_normalized(310.0))

    # Step 24 times (2 hours) with hws_on=0, T_hw_sp=310 K
    for _ in range(24):
        obs, _, _, _, _ = env.step({"continuous_action": cont_zero, "discrete_action": disc_zero})
    ri_off, _ = env.get_reward_info_and_response()
    gas_at_310 = sum(float(v.natural_gas_heating_energy_rate) for v in ri_off.boiler_reward_infos.values())

    # Compare against hws_on=0, T_hw_sp=342 K (V1 behavior!)
    env2, meta2, spec2 = load_scenario_env(REPO_ROOT / "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1")
    env2.reset()
    cont_hi = cont_zero.copy()
    if p.water_temp_idx is not None:
        cont_hi[p.water_temp_idx] = np.float32(p.water_temp_range.to_normalized(342.0))
    for _ in range(24):
        env2.step({"continuous_action": cont_hi, "discrete_action": disc_zero})
    ri_hi, _ = env2.get_reward_info_and_response()
    gas_at_342 = sum(float(v.natural_gas_heating_energy_rate) for v in ri_hi.boiler_reward_infos.values())

    assert gas_at_310 < 1e-3 and gas_at_342 > 100.0, f"gas_at_310={gas_at_310}, gas_at_342={gas_at_342}"
    print(f"[3/8] Boiler 310 K cooling-transient zero-burner verified (310 K: {gas_at_310:.2f} W vs 342 K: {gas_at_342:.1f} W) PASS")


def test_4_b1_occupancy_invariance() -> None:
    ensure_simulator_paths()
    env0, meta0, spec0 = load_scenario_env(REPO_ROOT / "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1")
    obs0, _ = env0.reset()
    pol0 = SwitchedMPCV6Policy(meta0, spec0)

    # Create a mirrored metadata/observer setup with occupancy_normalization_constant = 125
    meta125 = copy.deepcopy(meta0)
    meta125["occupancy_normalization_constant"] = 125.0
    p0 = pol0.p
    occ_idx = p0.num_occupants_idx
    assert occ_idx is not None
    _, _, mean_arr, std_arr = _build_vec_reader(p0, [occ_idx], 0.0)
    mean_occ = float(mean_arr[0])
    std_occ = float(std_arr[0]) if abs(float(std_arr[0])) > 1e-9 else 1.0

    pol125 = SwitchedMPCV6Policy(meta125, spec0)

    # Drive both policies over 300 steps (~25 h covering night -> morning occupancy -> departure -> holiday)
    max_cont_diff = 0.0
    max_disc_diff = 0
    for step_i in range(300):
        s0 = p0.sanitize_obs(obs0).copy()
        if 72 <= step_i < 180:
            n_occ = float(1 + (step_i - 72) % 60)
        else:
            n_occ = 0.0

        s_c0 = s0.copy()
        s_c0[occ_idx] = np.float32((n_occ - mean_occ) / std_occ)

        s_c125 = s0.copy()
        norm_val_125 = (n_occ - 125.0) / 125.0
        s_c125[occ_idx] = np.float32((norm_val_125 - mean_occ) / std_occ)

        a0 = pol0.select_action(s_c0)
        a125 = pol125.select_action(s_c125)
        max_cont_diff = max(max_cont_diff, float(np.max(np.abs(a0["continuous_action"] - a125["continuous_action"]))))
        max_disc_diff = max(max_disc_diff, int(np.max(np.abs(a0["discrete_action"] - a125["discrete_action"]))))

        obs0, _, _, _, _ = env0.step(a0)

    assert max_cont_diff < 1e-6 and max_disc_diff == 0, f"B1 failure: cont_diff={max_cont_diff}, disc_diff={max_disc_diff}"
    print(f"[4/8] Exact B1 (c in {{0, 125}}) action invariance verified (max_diff={max_cont_diff:.2e}) PASS")


def test_5_shifted_schedule_and_determinism() -> None:
    ensure_simulator_paths()
    env, meta, spec = load_scenario_env(REPO_ROOT / "data/generated/v2_stress/v2_stress/v2_shift_sched_0820")
    obs, _ = env.reset()
    pol_a = SwitchedMPCV6Policy(meta, spec)
    pol_b = SwitchedMPCV6Policy(meta, spec)
    assert abs(pol_a.p.morning_start_hour - 8.0) < 0.1 and abs(pol_a.p.evening_start_hour - 20.0) < 0.1

    for _ in range(120):
        a = pol_a.select_action(obs)
        b = pol_b.select_action(obs)
        assert np.array_equal(a["continuous_action"], b["continuous_action"])
        assert np.array_equal(a["discrete_action"], b["discrete_action"])
        validate_policy_action(a, spec)
        obs, _, _, _, _ = env.step(a)

    print("[5/8] Shifted 08:00-20:00 schedule + bit-exact determinism PASS")


def test_6_topology_stress_and_nan_safety() -> None:
    res = stress_test_policy_topology(SwitchedMPCV6Policy, max_active_ms=5.0)
    assert res["k12_v120_active_ms_per_step"] <= 2.5, f"Latency too slow: {res}"
    print(f"[6/8] Topology stress (K=2..12, V=7..120, omit_fp, mismatch_zm, NaN/Inf) PASS: {res['k12_v120_active_ms_per_step']:.3f} ms/step")


def test_7_uncontended_p95_latency() -> None:
    # Measure K=12, V=120 synthetic active step mean + largest real building (building_train_2, 85 zones) active p95 latency
    ensure_simulator_paths()
    res_synth = stress_test_policy_topology(SwitchedMPCV6Policy, max_active_ms=5.0)
    k12_mean_ms = float(res_synth["k12_v120_active_ms_per_step"])
    assert k12_mean_ms <= 2.0, f"K=12, V=120 active latency failed gate: {k12_mean_ms:.3f} ms"

    env, meta, spec = load_scenario_env(REPO_ROOT / "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2")
    pol = SwitchedMPCV6Policy(meta, spec)
    obs, _ = env.reset()
    lat_ms = []
    # Step 72 unocc + 200 active morning/daytime occupied steps
    for t in range(272):
        t0 = time.perf_counter()
        act = pol.select_action(obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        validate_policy_action(act, spec)
        if t >= 72:
            lat_ms.append(dt_ms)
        obs, _, _, _, _ = env.step(act)

    mean_85_ms = float(np.mean(lat_ms))
    p95_85_ms = float(np.percentile(lat_ms, 95.0))
    assert mean_85_ms <= 2.0 and p95_85_ms <= 3.0, (
        f"Latency failed gate: mean85={mean_85_ms:.3f}ms, p95_85={p95_85_ms:.3f}ms"
    )
    print(
        f"[7/8] Uncontended active latency PASS: K12_V120_mean={k12_mean_ms:.3f} ms/step, "
        f"b2_85z_mean={mean_85_ms:.3f} ms/step, b2_85z_p95={p95_85_ms:.3f} ms/step"
    )


def test_8_rls_10k_step_numerical_stability() -> None:
    """Verify Joseph-form IV-RLS stays finite, SPD, and warning-free over 10,000 excited steps."""
    import warnings
    from sb_ctrl.observer_v2 import CalibratedObserverV2
    from sb_ctrl.topology import BuildingTopologyParser

    ensure_simulator_paths()
    env, meta, spec = load_scenario_env(REPO_ROOT / "data/raw/smart_buildings/training_scenarios/building_train_8/fairbanks_8")
    p = BuildingTopologyParser(meta, spec)
    obs_v2 = CalibratedObserverV2(p)
    rng = np.random.default_rng(12345)
    V = obs_v2.n_zones
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for step in range(10000):
            obs_v2.step = step + 20
            y = 294.0 + 3.0 * np.sin(step / 50.0) + rng.normal(0.0, 0.3, size=V)
            ta = y + rng.normal(0.0, 0.1, size=V)
            tm = 294.0 + 1.5 * np.sin(step / 80.0) + np.zeros(V)
            qh = rng.uniform(-5000.0, 15000.0, size=V)
            tout = 240.0 + 15.0 * np.cos(step / 144.0)
            obs_v2._push_iv_sample(y, ta, tm, qh, tout)
    assert np.all(np.isfinite(obs_v2._theta_rls)), "Non-finite theta_rls after 10k steps"
    assert np.all(np.isfinite(obs_v2._p_rls)), "Non-finite p_rls after 10k steps"
    eigs = np.linalg.eigvalsh(obs_v2._p_rls)
    assert float(np.min(eigs)) > 0.0, f"Non-SPD covariance after 10k steps: min_eig={np.min(eigs)}"
    print(f"[8/8] 10,000-step Joseph-form IV-RLS SPD stability PASS (min_eig={float(np.min(eigs)):.2e}, max_P={float(np.max(np.abs(obs_v2._p_rls))):.2f})")


def main() -> None:
    test_1_isolation_and_registry()
    test_2_ashp_tp_and_boiler_fp()
    test_3_boiler_310k_standby()
    test_4_b1_occupancy_invariance()
    test_5_shifted_schedule_and_determinism()
    test_6_topology_stress_and_nan_safety()
    test_7_uncontended_p95_latency()
    test_8_rls_10k_step_numerical_stability()
    print("ALL 8/8 V2 CORE TESTS PASSED!")


if __name__ == "__main__":
    main()
