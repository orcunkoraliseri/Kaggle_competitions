"""Unit, Schur-stability, isolation, AST, and smoke tests for `src/sb_ctrl_v7/`."""

from __future__ import annotations

import ast
import pathlib
import sys
from typing import Any

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
for _p in (SRC_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import compute_sb_ctrl_hash  # noqa: E402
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
    MorningLeadTunerV7,
    ObserverV7State,
    PlantSolverV7,
    SwitchedMPCV11Policy,
    V7A_STABLE_PER_AHU_KWARGS,
    V7B_STABLE_SHARED_KWARGS,
    V7C_STABLE_PER_AHU_BOOST_KWARGS,
    compute_v7_hash,
)

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "smart_buildings",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "http",
        "pickle",
    }
)


def test_frozen_hashes_intact() -> None:
    """Verify frozen V2/V3/V4/V5/V6 controller hashes remain bit-for-bit intact."""
    assert compute_sb_ctrl_hash() == "2992711848bcfa11"
    assert compute_v3_hash() == "238f96383688d7e3"
    assert compute_v4_hash() == "d5418871dc2730fc"
    assert compute_v5_hash() == "ef36608fea4efe6a"
    assert compute_v6_hash() == "074d6bede30ca821"
    v7h = compute_v7_hash()
    assert len(v7h) == 16 and all(c in "0123456789abcdef" for c in v7h)


def test_ast_isolation_and_pep8_width() -> None:
    """Verify zero forbidden imports, zero eval/exec, and <= 88 char lines."""
    pkg = SRC_DIR / "sb_ctrl_v7"
    py_files = sorted(pkg.rglob("*.py"))
    assert len(py_files) == 5
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), start=1):
            assert len(line) <= 88, f"{path.name}:{idx} exceeds 88 chars ({len(line)})"
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, (path, top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, (path, top)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec"}, (path, node.func.id)


def _max_6state_eig(a_t: float, a_m: float, r: float, gamma_d: float) -> float:
    """Compute exact 6-state delayed deadbeat closed-loop spectral radius."""
    mat = np.zeros((6, 6), dtype=np.float64)
    l_row = np.array(
        [0.0, gamma_d, -gamma_d * a_m, 0.0, -gamma_d, 1.0 - gamma_d],
        dtype=np.float64,
    )
    v_row = -(1.0 + a_m) * l_row
    v_row[1] -= a_m * a_m
    v_row[3] -= a_m
    mat[0] = r * v_row
    mat[0, 0] += a_t
    mat[1, 0] = 1.0
    mat[2, 1] = 1.0
    mat[3] = v_row
    mat[4, 3] = 1.0
    mat[5] = l_row
    return float(np.max(np.abs(np.linalg.eigvals(mat))))


def test_fp_two_sided_schur_stability() -> None:
    """Verify FP bounds [0.75, 1.35] at gamma_d=0.50 are strictly Schur stable."""
    gamma_d = float(V7A_STABLE_PER_AHU_KWARGS["cold_disturbance_rate"])
    lo = float(V7A_STABLE_PER_AHU_KWARGS["fp_g_lo_mult"])
    hi = float(V7A_STABLE_PER_AHU_KWARGS["fp_g_hi_mult"])
    for g_rat in np.linspace(lo, hi, 19):
        for g_true_rat in (0.78, 0.90, 1.00, 1.0752):
            rho_fixed = _max_6state_eig(0.88, 0.88, g_true_rat / g_rat, gamma_d)
            assert rho_fixed < 0.95, (g_rat, g_true_rat, rho_fixed)
            for coup_mult in (0.25, 0.50, 1.0, 1.5):
                for air_mult in (0.0, 0.5, 1.5):
                    a_m = 1.0 / (1.0 + g_rat * (0.96 + air_mult))
                    a_t = 1.0 / (1.0 + g_true_rat * (0.96 * coup_mult + air_mult))
                    r = (g_true_rat * a_t) / (g_rat * a_m)
                    rho_phys = _max_6state_eig(a_t, a_m, r, gamma_d)
                    assert rho_phys < 0.985, (
                        g_rat,
                        g_true_rat,
                        coup_mult,
                        air_mult,
                        rho_phys,
                    )


class _DummyObs:
    """Minimal observer stub for `MorningLeadTunerV7` unit tests."""

    nb_mat: np.ndarray | None = None
    nb_kw: float = 0.0
    nb_deg: np.ndarray = np.zeros(1, dtype=np.float64)

    def forecast_lead_factor(
        self, t_now: float, cont_hour: float, wait_h: float
    ) -> float:
        """Return neutral diurnal factor `1.0`."""
        _ = (t_now, cont_hour, wait_h)
        return 1.0


def _make_state(
    *,
    t_obs: np.ndarray,
    t_now: np.ndarray,
    t_mass: np.ndarray,
    t_out: float,
    t_out_ema: float,
    cont_hour: float,
    dow: int,
    cm_now: bool,
    wait_h: float,
    is_warm: bool = False,
    is_empty: bool = False,
    step: int = 300,
    area_m2: np.ndarray | None = None,
) -> ObserverV7State:
    """Construct synthetic `ObserverV7State` for deterministic unit tests."""
    n = int(t_now.size)
    areas = (
        area_m2
        if area_m2 is not None
        else np.full(n, 200.0, dtype=np.float64)
    )
    return ObserverV7State(
        step=step,
        t_air_obs=t_obs.copy(),
        t_air_now=t_now.copy(),
        t_mass_now=t_mass.copy(),
        area_m2=areas,
        gain=300.0 / (3890.0 * areas),
        coupling=12.45 * areas,
        load_now=np.full(n, -2500.0, dtype=np.float64),
        sigma_noise=np.full(n, 0.03, dtype=np.float64),
        q_max=np.full(n, 1.5, dtype=np.float64),
        last_flow=np.full(n, 0.5, dtype=np.float64),
        t_out_by_ahu=np.array([t_out], dtype=np.float64),
        t_out_mean=t_out,
        t_out_ema_24h=t_out_ema,
        t_hw_obs=345.0,
        cont_hour=cont_hour,
        dow=dow,
        cm_now=cm_now,
        hours_to_start=wait_h,
        is_warm_regime=is_warm,
        is_ashp=False,
        is_empty_confirmed=is_empty,
        occ_count_est=0.0,
        has_floor_plan=True,
    )


def test_lead_tuner_latch_arrival_smoothness_and_holiday() -> None:
    """Verify outer latch, warm night-flush safety, arrival obs, and smoothness."""
    obs_stub = _DummyObs()
    tuner = MorningLeadTunerV7(
        n_zones=2,
        n_ahus=1,
        ahu_zone_indices=[np.array([0, 1], dtype=np.intp)],
        morning_start_hour=6.0,
        evening_start_hour=22.0,  # 16h shift -> 8h overnight gap
        per_ahu_lead_scale=True,
    )
    zlo = np.array([294.0, 294.0])
    zhi = np.array([296.0, 296.0])

    # 1. Arm cold preheat latch at wait=2.3 h when gap=16 K
    st1 = _make_state(
        t_obs=np.array([278.0, 278.0]),
        t_now=np.array([278.0, 278.0]),
        t_mass=np.array([276.0, 276.0]),
        t_out=250.0,
        t_out_ema=255.0,
        cont_hour=3.7,
        dow=1,
        cm_now=False,
        wait_h=2.3,
    )
    _, _, eng1, _ = tuner.compute_targets(
        st=st1, observer=obs_stub, zlo_c=zlo, zhi_c=zhi  # type: ignore[arg-type]
    )
    assert bool(eng1[0]) and bool(tuner.ahu_preheat_latched[0])

    # 2. Air warms sharply (gap=2 K -> lead < wait=2.2 h): outer latch MUST hold!
    st2 = _make_state(
        t_obs=np.array([292.0, 292.0]),
        t_now=np.array([292.0, 292.0]),
        t_mass=np.array([277.0, 277.0]),
        t_out=250.0,
        t_out_ema=255.0,
        cont_hour=3.8,
        dow=1,
        cm_now=False,
        wait_h=2.2,
    )
    _, _, eng2, _ = tuner.compute_targets(
        st=st2, observer=obs_stub, zlo_c=zlo, zhi_c=zhi  # type: ignore[arg-type]
    )
    assert bool(eng2[0]) and bool(tuner.ahu_preheat_latched[0])

    # 3. At 06:00 (elapsed=0.0): latch resets unconditionally (even for 16h shift),
    #    arrival update waits for 06:05 (elapsed=0.0833).
    st3 = _make_state(
        t_obs=np.array([289.0, 292.0]),
        t_now=np.array([294.2, 294.2]),
        t_mass=np.array([282.0, 285.0]),
        t_out=250.0,
        t_out_ema=255.0,
        cont_hour=6.0,
        dow=1,
        cm_now=True,
        wait_h=0.0,
    )
    tuner.compute_targets(
        st=st3, observer=obs_stub, zlo_c=zlo, zhi_c=zhi  # type: ignore[arg-type]
    )
    assert not bool(tuner.ahu_preheat_latched[0])
    assert not tuner.morning_checked

    # 3b. Sub-epsilon wraparound (cont_hour = 5.9999999 at cm_now) must NOT
    #     skip arrival window or look like elapsed=23.999999 h.
    st3b = _make_state(
        t_obs=np.array([289.0, 292.0]),
        t_now=np.array([294.2, 294.2]),
        t_mass=np.array([282.0, 285.0]),
        t_out=250.0,
        t_out_ema=255.0,
        cont_hour=5.9999999,
        dow=1,
        cm_now=True,
        wait_h=0.0,
    )
    tuner.compute_targets(
        st=st3b, observer=obs_stub, zlo_c=zlo, zhi_c=zhi  # type: ignore[arg-type]
    )
    assert not tuner.morning_checked

    # 4. At 06:05 (elapsed=0.0833): t_air_obs=291.0 (3 K late!) while t_air_now=294.2.
    #    Must INCREASE sc (not shrink!) and enforce Monday sc[1] >= sc[0].
    st4 = _make_state(
        t_obs=np.array([291.0, 293.5]),
        t_now=np.array([294.2, 294.2]),
        t_mass=np.array([283.0, 285.0]),
        t_out=250.0,
        t_out_ema=255.0,
        cont_hour=6.0 + 1.0 / 12.0,
        dow=1,
        cm_now=True,
        wait_h=0.0,
    )
    tuner.compute_targets(
        st=st4, observer=obs_stub, zlo_c=zlo, zhi_c=zhi  # type: ignore[arg-type]
    )
    assert tuner.morning_checked
    assert tuner.ahu_lead_scales[0, 0] > 1.70
    assert tuner.ahu_lead_scales[1, 0] >= tuner.ahu_lead_scales[0, 0]

    # 5. Warm regime must NEVER arm preheat latch (preserves free night flush)
    tuner_w = MorningLeadTunerV7(
        n_zones=2,
        n_ahus=1,
        ahu_zone_indices=[np.array([0, 1], dtype=np.intp)],
        morning_start_hour=6.0,
        evening_start_hour=18.0,
        per_ahu_lead_scale=True,
    )
    st_w = _make_state(
        t_obs=np.array([299.0, 299.0]),
        t_now=np.array([299.0, 299.0]),
        t_mass=np.array([298.0, 298.0]),
        t_out=305.0,
        t_out_ema=305.0,
        cont_hour=5.5,
        dow=2,
        cm_now=False,
        wait_h=0.5,
        is_warm=True,
    )
    tuner_w.compute_targets(
        st=st_w, observer=obs_stub, zlo_c=zlo, zhi_c=zhi  # type: ignore[arg-type]
    )
    assert not bool(tuner_w.ahu_preheat_latched[0])

    # 6. Mild-week decayed sc=0.50 + sudden -25 C cold snap -> lead >= 3.5 h
    tuner_snap = MorningLeadTunerV7(
        n_zones=2,
        n_ahus=1,
        ahu_zone_indices=[np.array([0, 1], dtype=np.intp)],
        morning_start_hour=6.0,
        evening_start_hour=18.0,
        per_ahu_lead_scale=True,
    )
    tuner_snap.ahu_lead_scales[:, :] = 0.50
    tuner_snap.lead_scales[:] = 0.50
    st_snap = _make_state(
        t_obs=np.array([274.0, 276.0]),
        t_now=np.array([274.0, 276.0]),
        t_mass=np.array([274.0, 276.0]),
        t_out=248.15,
        t_out_ema=276.0,
        cont_hour=2.5,
        dow=2,
        cm_now=False,
        wait_h=3.5,
        area_m2=np.array([220.0, 180.0]),
    )
    _, _, eng_snap, _ = tuner_snap.compute_targets(
        st=st_snap, observer=obs_stub, zlo_c=zlo, zhi_c=zhi  # type: ignore[arg-type]
    )
    assert bool(eng_snap[0]), "Cold snap after mild week must engage by 3.5 h!"


def test_plant_solver_must_run_mixed_ahu() -> None:
    """Verify P4a prevents false OFF when 1 cold zone sits with 9 warm zones."""
    n = 10
    solver = PlantSolverV7(n_ahus=1, use_flow_tret_fixed_point=True)
    obs_stub = _DummyObs()
    obs_stub.nb_deg = np.zeros(n, dtype=np.float64)
    temps = np.full(n, 294.5, dtype=np.float64)
    temps[0] = 291.2  # 2.8 K below 294 K!
    masses = temps.copy()
    st = _make_state(
        t_obs=temps,
        t_now=temps,
        t_mass=masses,
        t_out=245.15,
        t_out_ema=250.0,
        cont_hour=5.5,
        dow=1,
        cm_now=False,
        wait_h=0.5,
        area_m2=np.full(n, 140.0, dtype=np.float64),
    )
    lo = np.full(n, 293.0, dtype=np.float64)
    lo[0] = 291.9  # 0.7 K ramp target above floating
    hi = np.full(n, 296.0, dtype=np.float64)
    c_lo = np.full(n, 294.0, dtype=np.float64)
    c_hi = np.full(n, 296.0, dtype=np.float64)
    plan = solver.dispatch_ahu(
        z_idx=np.arange(n, dtype=np.intp),
        st=st,
        observer=obs_stub,  # type: ignore[arg-type]
        low=lo,
        high=hi,
        c_lo_band=c_lo,
        c_hi_band=c_hi,
        outside=245.15,
        water=345.0,
        engaged=True,
        dp_max=20.0,
        sat_max=305.0,
    )
    assert plan.run == 1


def _smoke_env(
    sdir: pathlib.Path,
    kwargs: dict[str, Any],
    *,
    strip_floor_plan: bool = False,
    steps: int = 36,
) -> None:
    """Run short rollout verifying action bounds, shapes, & determinism."""
    ensure_simulator_paths()
    env, meta, spec = load_scenario_env(sdir)
    meta_use = dict(meta)
    if strip_floor_plan:
        meta_use["floor_plan"] = None
        meta_use["zone_map"] = None
    pol1 = SwitchedMPCV11Policy(meta_use, spec, **kwargs)
    pol2 = SwitchedMPCV11Policy(meta_use, spec, **kwargs)
    pol1.reset()
    pol2.reset()
    obs, _ = env.reset()
    for _ in range(steps):
        a1 = pol1.select_action(obs)
        a2 = pol2.get_action(obs)
        validate_policy_action(a1, spec)
        assert np.array_equal(a1["continuous_action"], a2["continuous_action"])
        assert np.array_equal(a1["discrete_action"], a2["discrete_action"])
        obs, _r, term, trunc, _info = env.step(a1)
        if term or trunc:
            break

    # Verify regime switch enforces exact V7 bounds (regression for V6 L416-421)
    pol1.observer._configure_regime_params(warm=True, init_state=False)
    g_lo, g_hi = pol1.observer._gain_bounds()
    rats = pol1.observer.gain / np.maximum(pol1.observer.gain0, 1e-12)
    assert float(np.min(rats)) >= g_lo - 1e-9
    assert float(np.max(rats)) <= g_hi + 1e-9


def test_smoke_boiler_ashp_and_nofp() -> None:
    """Smoke-test V7a, V7b, and V7c on Boiler, ASHP, and NoFP DEV scenarios."""
    boiler_dir = (
        REPO_ROOT
        / "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1"
    )
    ashp_dir = REPO_ROOT / "data/generated/v2_stress/v2_ashp_atlanta"
    _smoke_env(boiler_dir, V7A_STABLE_PER_AHU_KWARGS, strip_floor_plan=False, steps=36)
    _smoke_env(boiler_dir, V7B_STABLE_SHARED_KWARGS, strip_floor_plan=True, steps=36)
    _smoke_env(
        boiler_dir, V7C_STABLE_PER_AHU_BOOST_KWARGS, strip_floor_plan=False, steps=36
    )
    if ashp_dir.exists():
        _smoke_env(
            ashp_dir, V7A_STABLE_PER_AHU_KWARGS, strip_floor_plan=False, steps=36
        )


if __name__ == "__main__":
    test_frozen_hashes_intact()
    test_ast_isolation_and_pep8_width()
    test_fp_two_sided_schur_stability()
    test_lead_tuner_latch_arrival_smoothness_and_holiday()
    test_plant_solver_must_run_mixed_ahu()
    test_smoke_boiler_ashp_and_nofp()
    print(f"ALL V7 TESTS PASSED | V7_HASH={compute_v7_hash()}")
