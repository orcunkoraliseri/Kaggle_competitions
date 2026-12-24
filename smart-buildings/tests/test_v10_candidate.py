"""Checks for the three V10 fixes that need no simulator."""

from __future__ import annotations

import pathlib
import sys
import types

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl_v7.lead_tuner_v7 import MorningLeadTunerV7  # noqa: E402
from sb_ctrl_v7.plant_solver_v7 import PlantSolverV7  # noqa: E402
from scripts.v10.lead_tuner_v10 import MorningLeadTunerV10, outdoor_path  # noqa: E402
from scripts.v10.plant_solver_v10 import PlantSolverV10  # noqa: E402
from scripts.v10.release_sensor_v10 import BothDeparturesMixin  # noqa: E402

N = 6
AHUS = [np.arange(0, 3), np.arange(3, 6)]
AREA = np.full(N, 40.0)


def make_observer(history: bool = True) -> types.SimpleNamespace:
    """Observer stand-in with a daily outdoor cycle, coldest at 06:00."""
    buf = np.full((4, 288), np.nan)
    if history:
        buf[1:] = 250.0 + 4.0 * np.cos(2 * np.pi * (np.arange(288) / 12 - 18) / 24)
    return types.SimpleNamespace(
        _fc_buf=buf,
        z_ahu_idx=np.repeat([0, 1], 3),
        nb_mat=None,
        nb_kw=3.0,
        nb_deg=np.zeros(N),
        mass_rate=0.026,
        forecast_lead_factor=lambda *a: 1.0,
    )


def make_state(wait: float, t_out: float, t_room: float, **kw) -> types.SimpleNamespace:
    """Night-time observer state `wait` hours before a 06:00 opening."""
    base = dict(
        step=2000,
        t_air_obs=np.full(N, t_room),
        t_air_now=np.full(N, t_room),
        t_mass_now=np.full(N, t_room + 1.0),
        area_m2=AREA,
        gain=300.0 / (3890.0 * AREA),
        coupling=12.45 * AREA,
        load_now=np.full(N, -200.0),
        sigma_noise=np.full(N, 0.03),
        q_max=np.full(N, 0.4),
        last_flow=np.full(N, 0.1),
        t_out_mean=t_out,
        t_out_ema_24h=t_out,
        t_hw_obs=313.0,
        cont_hour=(6.0 - wait) % 24.0,
        dow=2,
        cm_now=False,
        hours_to_start=wait,
        is_warm_regime=False,
        is_ashp=False,
        is_empty_confirmed=False,
        has_floor_plan=True,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def make_tuners() -> tuple[MorningLeadTunerV7, MorningLeadTunerV10]:
    """V7's tuner and its V10 copy."""
    v7 = MorningLeadTunerV7(
        n_zones=N,
        n_ahus=2,
        ahu_zone_indices=AHUS,
        morning_start_hour=6.0,
        evening_start_hour=19.0,
        per_ahu_lead_scale=True,
    )
    v10 = MorningLeadTunerV10.from_v7(
        v7, dp_max=12.0, boiler_k=320.0, water_max_k=350.0
    )
    return v7, v10


def first_start(tuner, t_out: float, cooling: float) -> float:
    """Hours before opening at which heating starts on a room cooling overnight."""
    obs, lo, hi = make_observer(), np.full(N, 294.15), np.full(N, 297.15)
    for i in range(int(11 * 12), 0, -1):
        wait = i / 12.0
        st = make_state(wait, t_out, 294.0 - cooling * (11.0 - wait))
        if tuner.compute_targets(st=st, observer=obs, zlo_c=lo, zhi_c=hi)[2].any():
            return wait
    return 0.0


def test_outdoor_path_follows_history_and_survives_none() -> None:
    path = outdoor_path(make_observer(), 250.0, 0.0, 192)
    assert path.shape == (192,) and np.isfinite(path).all()
    assert path[:72].min() < 250.0 < path[150:].max()
    assert np.all(outdoor_path(make_observer(False), 251.0, 0.0, 192) == 251.0)


def test_colder_rooms_need_longer_heating() -> None:
    _, v10 = make_tuners()
    obs, target = make_observer(), np.full(N, 294.15)
    hours = [
        v10.predict_heating_hours(make_state(12.0, 240.0, t), obs, target, 12.0).max()
        for t in (293.0, 285.0, 275.0, 262.0)
    ]
    assert hours == sorted(hours) and hours[0] < hours[-1]


def test_never_starts_later_than_v7() -> None:
    for t_out in (238.0, 250.0, 262.0, 267.0):
        for cooling in (0.5, 1.5, 3.0):
            v7, v10 = make_tuners()
            assert first_start(v10, t_out, cooling) >= first_start(v7, t_out, cooling)


def test_identical_to_v7_above_minus_five() -> None:
    v7, v10 = make_tuners()
    obs, lo, hi = make_observer(), np.full(N, 294.15), np.full(N, 297.15)
    for i in range(12 * 12, 0, -1):
        st = make_state(i / 12.0, 270.0, 285.0)
        a = v7.compute_targets(st=st, observer=obs, zlo_c=lo, zhi_c=hi)
        b = v10.compute_targets(st=st, observer=obs, zlo_c=lo, zhi_c=hi)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert v10.early_latches == 0


def test_forced_lead_starts_as_soon_as_the_cap_allows() -> None:
    _, v10 = make_tuners()
    v10.force_max_lead = True
    assert first_start(v10, 250.0, 1.0) == 11.0


def test_departure_threshold_scales_with_expected_people() -> None:
    s = types.SimpleNamespace(
        wb_expected=np.array([0.1, 1.0, 1.6, 2.0]), wb_peak=60.0, nz=40
    )
    need = BothDeparturesMixin._departure_needed(s)
    assert np.allclose(need, [0.5, 0.5, 1.1, 1.5])
    s.wb_peak = 40.0
    assert BothDeparturesMixin._departure_needed(s) == 0.5
    s.wb_peak, s.wb_expected = 60.0, None
    assert BothDeparturesMixin._departure_needed(s) == 0.5


def night_solver(cool_wh: float) -> PlantSolverV10:
    """V10 solver that cooled yesterday and has not heated."""
    solver = PlantSolverV10.from_v7(PlantSolverV7(n_ahus=2))
    solver.last_cool_step = 1900
    solver._cool_wh[:] = cool_wh
    solver._cool_value[:] = cool_wh
    return solver


def flush_night(solver: PlantSolverV10) -> list[int]:
    """Run flags of AHU 0 over one warm night with fixed room temperatures."""
    obs = make_observer(False)
    lo, hi = np.full(N, 294.15), np.full(N, 297.15)
    runs = []
    for i in range(11 * 12, 0, -1):
        st = make_state(i / 12.0, 287.0, 297.5, is_warm_regime=True, step=2000 + 132 - i)
        plan = solver.dispatch_ahu(
            z_idx=AHUS[0],
            st=st,
            observer=obs,
            low=lo - 12.0,
            high=hi + 10.0,
            c_lo_band=lo,
            c_hi_band=hi,
            outside=287.0,
            water=313.0,
            engaged=False,
            dp_max=12.0,
            sat_max=305.0,
            ahu_idx=0,
        )
        runs.append(plan.run)
    return runs


def test_night_cooling_stays_default_when_nothing_to_save() -> None:
    solver = night_solver(0.0)
    runs = flush_night(solver)
    assert solver.nights_deep == 0 and solver.nights_default == 1
    assert runs.index(1) == 12  # V7 starts 10 h before opening


def test_deep_night_starts_six_hours_before_opening() -> None:
    solver = night_solver(1e9)
    solver._choose_deep = lambda *a: True
    assert flush_night(solver).index(1) == 60


def test_closed_damper_stays_closed_after_rebound() -> None:
    solver = night_solver(0.0)
    obs = make_observer(False)
    lo, hi = np.full(N, 294.15), np.full(N, 297.15)
    kw = dict(
        z_idx=AHUS[0], observer=obs, low=lo - 12.0, high=hi + 10.0, c_lo_band=lo,
        c_hi_band=hi, outside=285.0, water=313.0, engaged=False, dp_max=12.0,
        sat_max=305.0, ahu_idx=0,
    )
    temps = np.array([296.0, 298.0, 298.0, 298.0, 298.0, 298.0])
    first = solver.dispatch_ahu(st=make_state(8.0, 285.0, 298.0, t_air_now=temps), **kw)
    rebound = np.full(N, 298.0)
    second = solver.dispatch_ahu(
        st=make_state(7.9, 285.0, 298.0, t_air_now=rebound, step=2001), **kw
    )
    assert first.run == second.run == 1
    assert first.damper[0] == second.damper[0] == 0.10
    assert second.damper[1] == 1.0
