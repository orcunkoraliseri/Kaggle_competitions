"""Phase 3A core verification suite: isolation, floor-plan parity, topology stress, determinism."""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import yaml

from sb_ctrl.cv import FOLDS_PATH, load_folds
from sb_ctrl.env_utils import run_rollout
from sb_ctrl.io import (
    REPO_ROOT,
    SB_ROOT,
    _build_mock_scenario,
    assert_no_smart_buildings_import,
    load_scenario_env,
    stress_test_policy_topology,
    validate_policy_action,
)
from sb_ctrl.policies.hedge import ConservativeHedgePolicy
from sb_ctrl.policies.mpc import BoundedHorizonMPCPolicy, PulseCoastMPCPolicy
from sb_ctrl.policies.supervisory import (
    AdaptiveRecoverySupervisoryPolicy,
    CalibratedSupervisoryV5Policy,
    DelayCompensatedSupervisoryPolicy,
    ExactEconomicsSupervisoryPolicy,
    OrthogonalLegacyHedgePolicy,
    PhysicsSupervisoryPolicy,
    SupervisoryV4EconPolicy,
    SupervisoryV4TightPolicy,
    SupervisoryV5EconPolicy,
)
from sb_ctrl.topology import BuildingTopologyParser


def verify_floor_plan_parity_all_6() -> None:
    train_yaml = yaml.safe_load((SB_ROOT / "training_set.yaml").read_text(encoding="utf-8"))
    seen: dict[str, str] = {}
    for pair in train_yaml["scenarios"]:
        seen.setdefault(pair["building"], pair["weather"])

    for bld, wth in sorted(seen.items()):
        scen_dir = SB_ROOT / "training_scenarios" / bld / wth
        env, meta, spec = load_scenario_env(scen_dir)
        parser = BuildingTopologyParser(meta, spec)
        assert parser.floor_plan_matched, f"Floor plan did not match for {bld}"
        room_dict = env.building.simulator.building.room_dict
        parsed_areas = {z.room_id: int(round(z.area_cvs)) for z in parser.zones}
        sim_areas = {
            k: len(v)
            for k, v in room_dict.items()
            if k not in ("exterior_space", "interior_wall")
        }
        assert parsed_areas == sim_areas, (
            f"Room area parity mismatch on {bld}: diff keys={set(parsed_areas)^set(sim_areas)}"
        )
        obs0, _ = env.reset()
        for ahu in parser.ahus:
            oat = parser.denorm(obs0, ahu.obs_oat_idx)
            sat = parser.denorm(obs0, ahu.obs_sat_idx)
            assert 210.0 <= oat <= 335.0, f"Invalid denorm OAT on {bld}/{wth}: {oat}"
            assert 250.0 <= sat <= 325.0, f"Invalid denorm SAT on {bld}/{wth}: {sat}"
        hws_t = parser.denorm(obs0, parser.obs_hws_temp_idx)
        assert 260.0 <= hws_t <= 365.0, f"Invalid denorm HWS temp on {bld}/{wth}: {hws_t}"
        print(f"  [parity] {bld:18s}: {len(parsed_areas)} rooms + sensor denorm PASS (OAT={oat:.1f}K)", flush=True)


def verify_b1_occupancy_invariance() -> None:
    """Verify exact action/reward invariance to `occupancy_normalization_constant` in {0, 125} and warm standby."""
    scen = SB_ROOT / "training_scenarios" / "building_train_8" / "atlanta_1"

    def _run_with_occ_c(policy_cls: type, occ_c: float, num_steps: int = 576) -> tuple[float, list[tuple[np.ndarray, np.ndarray]], float]:
        env, meta, spec = load_scenario_env(scen)
        env.occupancy_normalization_constant = occ_c
        pol = policy_cls(meta, spec)
        obs, _ = env.reset()
        occ_idx = meta["observation_field_names"].index("num_occupants")
        obs0_occ = float(obs[occ_idx])
        acts: list[tuple[np.ndarray, np.ndarray]] = []
        rewards: list[float] = []
        for _ in range(num_steps):
            act = validate_policy_action(pol.get_action(obs), spec)
            acts.append((act["continuous_action"].copy(), act["discrete_action"].copy()))
            obs, r, term, trunc, _ = env.step(act)
            rewards.append(float(r))
            if term or trunc:
                break
        return float(np.mean(rewards)), acts, obs0_occ

    for label, cls in (
        ("supervisory_v4_tight", SupervisoryV4TightPolicy),
        ("supervisory_v5", CalibratedSupervisoryV5Policy),
        ("supervisory_hedge", OrthogonalLegacyHedgePolicy),
        ("mpc_pulse_v2", BoundedHorizonMPCPolicy),
    ):
        r0, a0, occ0_c0 = _run_with_occ_c(cls, 0.0, num_steps=576)
        r125, a125, occ0_c125 = _run_with_occ_c(cls, 125.0, num_steps=576)
        assert occ0_c0 == 0.0 and occ0_c125 < -0.9, (
            f"Expected negative initial num_occupants at c=125, got {occ0_c125}"
        )
        assert r0 < -1e-4, f"Expected non-trivial active rollout reward, got {r0}"
        assert abs(r0 - r125) == 0.0, f"B1 reward drift on {label}: {r0} vs {r125}"
        max_cont_diff = max(float(np.max(np.abs(x[0] - y[0]))) for x, y in zip(a0, a125))
        max_disc_diff = max(int(np.max(np.abs(x[1] - y[1]))) for x, y in zip(a0, a125))
        assert max_cont_diff == 0.0 and max_disc_diff == 0, (
            f"B1 action mismatch on {label}: cont={max_cont_diff}, disc={max_disc_diff}"
        )
        print(
            f"  [B1-invariance] {label:22s}: 576 steps c=0 vs c=125 EXACT match "
            f"(r={r0:.6f}, occ0_c125={occ0_c125:.4f})",
            flush=True,
        )

        # Warm standby check: step 0 night/empty, step 1 weekday 10:00 empty with cold zones -> AHU ON
        meta, spec, obs_base = _build_mock_scenario(k_ahus=1, room_ids_per_ahu=[[1, 2]])
        fnames = meta["observation_field_names"]
        pol = cls(meta, spec)

        obs_night = obs_base.copy()
        obs_night[fnames.index("hod_sin_000")] = float(math.sin(2.0 * math.pi * 0.0 / 24.0))
        obs_night[fnames.index("hod_cos_000")] = float(math.cos(2.0 * math.pi * 0.0 / 24.0))
        obs_night[fnames.index("comfort_mode_now")] = 0.0
        obs_night[fnames.index("comfort_mode_soon")] = 0.0
        obs_night[fnames.index("num_occupants")] = -125.0 / 126.0
        for idx_f, fname in enumerate(fnames):
            if "zone_air_temperature_sensor" in fname:
                obs_night[idx_f] = (289.0 - 295.0) / 5.0
        pol.get_action(obs_night)

        obs_hol_cold = obs_base.copy()
        obs_hol_cold[fnames.index("hod_sin_000")] = float(math.sin(2.0 * math.pi * 10.0 / 24.0))
        obs_hol_cold[fnames.index("hod_cos_000")] = float(math.cos(2.0 * math.pi * 10.0 / 24.0))
        obs_hol_cold[fnames.index("comfort_mode_now")] = 1.0
        obs_hol_cold[fnames.index("comfort_mode_soon")] = 1.0
        obs_hol_cold[fnames.index("num_occupants")] = -125.0 / 126.0
        for idx_f, fname in enumerate(fnames):
            if "zone_air_temperature_sensor" in fname:
                obs_hol_cold[idx_f] = (289.0 - 295.0) / 5.0
            elif "outside_air_temperature_sensor" in fname:
                obs_hol_cold[idx_f] = 270.0
            elif "supply_water_temperature_sensor" in fname:
                obs_hol_cold[idx_f] = 340.0
        act_sb = validate_policy_action(pol.get_action(obs_hol_cold), spec)
        assert np.any(act_sb["discrete_action"][:-1] == 1), (
            f"Warm standby failed on {label}: AHUs stayed OFF on cold weekday empty hour"
        )
        print(f"  [warm-standby]  {label:22s}: AHU activated on cold empty weekday PASS", flush=True)


def main() -> None:
    print("[1/5] Checking zero smart_buildings imports...", flush=True)
    assert_no_smart_buildings_import(REPO_ROOT / "src" / "sb_ctrl" / "topology.py")
    assert_no_smart_buildings_import(REPO_ROOT / "src" / "sb_ctrl" / "observer.py")
    assert_no_smart_buildings_import(REPO_ROOT / "src" / "sb_ctrl" / "policies" / "supervisory.py")
    assert_no_smart_buildings_import(REPO_ROOT / "src" / "sb_ctrl" / "policies" / "hedge.py")
    assert_no_smart_buildings_import(REPO_ROOT / "src" / "sb_ctrl" / "policies" / "mpc.py")
    print("  AST isolation check PASS", flush=True)

    print("[2/5] Verifying floor-plan room_dict parity on all 6 training buildings...", flush=True)
    verify_floor_plan_parity_all_6()

    print("[3/5] Running variable-(K,V), m2, NumPy fallback, NaN, ASHP, and active latency tests...", flush=True)
    for label, cls, active_gate in (
        ("supervisory_v3", ExactEconomicsSupervisoryPolicy, 5.0),
        ("supervisory_v4", AdaptiveRecoverySupervisoryPolicy, 5.0),
        ("supervisory_v4_tight", SupervisoryV4TightPolicy, 5.0),
        ("supervisory_v4_econ", SupervisoryV4EconPolicy, 5.0),
        ("supervisory_v5", CalibratedSupervisoryV5Policy, 5.0),
        ("supervisory_v5_econ", SupervisoryV5EconPolicy, 5.0),
        ("supervisory_hedge", OrthogonalLegacyHedgePolicy, 5.0),
        ("hedge_v1", ConservativeHedgePolicy, 5.0),
        ("mpc_pulse_v1", PulseCoastMPCPolicy, None),
        ("mpc_pulse_v2", BoundedHorizonMPCPolicy, None),
    ):
        stress_res = stress_test_policy_topology(cls, max_active_ms=active_gate)
        print(f"  Stress tests {label} PASS: {json.dumps(stress_res)}", flush=True)

    print("[4/5] Verifying frozen folds.csv and 480-step determinism...", flush=True)
    folds = load_folds(FOLDS_PATH, include_locked=True)
    assert len(folds) == 48
    scen = SB_ROOT / "training_scenarios" / "building_train_8" / "atlanta_1"
    for label, cls in (
        ("supervisory_v4_tight", SupervisoryV4TightPolicy),
        ("supervisory_v5", CalibratedSupervisoryV5Policy),
        ("supervisory_hedge", OrthogonalLegacyHedgePolicy),
        ("hedge_v1", ConservativeHedgePolicy),
    ):
        r1 = run_rollout(cls, scen, max_steps=480)
        r2 = run_rollout(cls, scen, max_steps=480)
        assert abs(r1["mean_reward"] - r2["mean_reward"]) == 0.0, f"Non-deterministic {label} rollout"
        print(
            f"  Determinism {label} PASS: r={r1['mean_reward']:.8f}, "
            f"pol_ms={r1['policy_ms_per_step']:.4f}, max_id_err={r1['max_identity_err']:.2e}",
            flush=True,
        )

    print("[5/5] Verifying B1 occupancy normalization invariance (576 steps, c in {0, 125})...", flush=True)
    verify_b1_occupancy_invariance()


if __name__ == "__main__":
    main()
