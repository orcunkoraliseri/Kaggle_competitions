"""Symmetric 1-step Bellman deferment switch guard & Jensen regret expectations.

Pure-NumPy helper module for `SwitchedMPCV9Policy` (`src/sb_ctrl_v5/`). Resolves
the myopic 1-step (`H=1`, `lambda_m == 0`) `ON <-> OFF` switching instability
exposed when exact `FlowTret` removes V3's `+1.39 K` area-weighted return-air bias.
"""

from __future__ import annotations

import math

import numpy as np

from sb_ctrl.observer import (
    AIR_RHO_CP,
    DESIGN_STATIC_PRESSURE_PA,
    MAX_DISCHARGE_AIR_K,
    MIN_DAMPER,
    MIN_STATIC_PRESSURE_PA,
    VAV_REHEAT_KV_SI,
    WATER_RHO_CP,
)
from sb_ctrl.policies.switched_mpc import STEP_HOURS
from sb_ctrl_v3.observer_v3 import ObserverStateV3

_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_REF_DEV_K: float = 5.0


def fast_erf(x: np.ndarray) -> np.ndarray:
    """Vectorized Abramowitz & Stegun 7.1.26 approximation to `erf(x)`.

    Maximum absolute error is `< 1.5e-7` over all real `x`, with zero SciPy
    dependency and minimal NumPy dispatch overhead on small arrays.

    Args:
        x: Real-valued NumPy array.

    Returns:
        Array of `erf(x)` values with the same shape as `x`.
    """
    sign = np.where(x >= 0.0, 1.0, -1.0)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        (
            ((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
            - 0.284496736
        )
        * t
        + 0.254829592
    ) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


def _norm_cdf(u: np.ndarray) -> np.ndarray:
    """Compute standard normal CDF `Phi(u)` via `fast_erf`.

    Args:
        u: Standardized Gaussian arguments.

    Returns:
        Array of probabilities in `[0, 1]`.
    """
    return 0.5 * (1.0 + fast_erf(u * _INV_SQRT_2))


def _norm_pdf(u: np.ndarray) -> np.ndarray:
    """Compute standard normal PDF `phi(u)`.

    Args:
        u: Standardized Gaussian arguments.

    Returns:
        Array of standard normal densities.
    """
    return _INV_SQRT_2PI * np.exp(-0.5 * u * u)


def _e_pos_lin(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Exact Gaussian expectation `E[(mu + eps)_+]` for `eps ~ N(0, sigma^2)`.

    Args:
        mu: Mean array.
        sigma: Positive standard deviation array broadcastable with `mu`.

    Returns:
        Exact `E[max(0, mu + eps)]`.
    """
    sig = np.maximum(sigma, 1e-6)
    u = np.clip(mu / sig, -12.0, 12.0)
    val = mu * _norm_cdf(u) + sig * _norm_pdf(u)
    return np.where(sigma <= 1e-6, np.maximum(0.0, mu), np.maximum(0.0, val))


def _e_pos_sq(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Exact Gaussian expectation `E[(mu + eps)_+^2]` for `eps ~ N(0, sigma^2)`.

    Args:
        mu: Mean array.
        sigma: Positive standard deviation array broadcastable with `mu`.

    Returns:
        Exact `E[max(0, mu + eps)^2]`.
    """
    sig = np.maximum(sigma, 1e-6)
    u = np.clip(mu / sig, -12.0, 12.0)
    val = (mu * mu + sig * sig) * _norm_cdf(u) + mu * sig * _norm_pdf(u)
    return np.where(
        sigma <= 1e-6, np.maximum(0.0, mu) ** 2, np.maximum(0.0, val)
    )


def regret_sbsim_exact(dev: np.ndarray) -> np.ndarray:
    """Exact `sbsim` comfort shortfall `dev/5` (<=5K) or `1 + ((dev-5)/5)^2` (>5K).

    Args:
        dev: Non-negative comfort deviation array in Kelvin.

    Returns:
        Shortfall array matching `base_setpoint_energy_carbon_reward.py:110-115`.
    """
    d = np.maximum(0.0, dev)
    return np.where(
        d <= _REF_DEV_K,
        d / _REF_DEV_K,
        1.0 + ((d - _REF_DEV_K) / _REF_DEV_K) ** 2,
    )


def regret_c1_convex(dev: np.ndarray) -> np.ndarray:
    """C^1-smooth convexified shortfall restoring `0.20 / K` slope across `5.0 K`.

    Equals `dev/5 + max(0, (dev - 5)/5)^2`, removing `sbsim`'s non-convex C^0
    slope drop (`0.20 -> 0.00 / K`) over `[5.0, 7.5] K` for `5 K`-feasible AHUs.

    Args:
        dev: Non-negative comfort deviation array in Kelvin.

    Returns:
        Convexified shortfall array.
    """
    d = np.maximum(0.0, dev)
    exc = np.maximum(0.0, d - _REF_DEV_K)
    return (d / _REF_DEV_K) + (exc / _REF_DEV_K) ** 2


def regret_jensen_c1(dev: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form Gaussian expectation of C^1 convexified shortfall.

    Computes `E[(X)_+/5 + ((X - 5)_+/5)^2]` for `X ~ N(dev, sigma^2)`.

    Args:
        dev: Predicted comfort deviation array in Kelvin.
        sigma: Forecast temperature standard deviation array in Kelvin.

    Returns:
        Expected C^1 shortfall array.
    """
    lin = _e_pos_lin(dev, sigma) / _REF_DEV_K
    quad = _e_pos_sq(dev - _REF_DEV_K, sigma) / (_REF_DEV_K * _REF_DEV_K)
    return lin + quad


def regret_jensen_exact(dev: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form Gaussian expectation of exact `sbsim` shortfall.

    Uses the algebraic identity:
    `regret_sbsim(x) = x_+/5 - (x - 5)_+/5 + ((x - 5)_+/5)^2`.

    Args:
        dev: Predicted comfort deviation array in Kelvin.
        sigma: Forecast temperature standard deviation array in Kelvin.

    Returns:
        Expected exact `sbsim` shortfall array.
    """
    lin_0 = _e_pos_lin(dev, sigma) / _REF_DEV_K
    lin_5 = _e_pos_lin(dev - _REF_DEV_K, sigma) / _REF_DEV_K
    quad_5 = _e_pos_sq(dev - _REF_DEV_K, sigma) / (_REF_DEV_K * _REF_DEV_K)
    return np.maximum(0.0, lin_0 - lin_5 + quad_5)


def forecast_occ_weight(
    occ_w_now: np.ndarray,
    cont_hour: float,
    ms: float,
    es: float,
    step_offset: int,
    is_active_occ: bool,
) -> np.ndarray:
    """Forecast per-AHU occupancy weight `step_offset` 5-min steps ahead.

    Accounts for the known arrival ramp `[ms, ms + 6)` (where current weight
    near `06:00–07:30` is low and rising toward 1.0) and departure ramp
    `[es - 6, es)` (where weight tapers toward 0.0 at comfort end `es`).

    Args:
        occ_w_now: Current per-AHU occupancy weight array of shape `(K,)`.
        cont_hour: Current continuous local hour.
        ms: Comfort morning start hour (typically 6.0).
        es: Comfort evening end hour (typically 19.0).
        step_offset: Non-negative future step index `h` (`0` = current step).
        is_active_occ: Whether currently inside active comfort hours.

    Returns:
        Forecast per-AHU occupancy weight array of shape `(K,)`.
    """
    if step_offset <= 0:
        return occ_w_now
    dt_h = float(step_offset) * STEP_HOURS
    h_fut = cont_hour + dt_h

    if is_active_occ:
        if h_fut >= es:
            return np.zeros_like(occ_w_now)
        arr_end = ms + 6.0
        dep_start = es - 6.0
        if cont_hour < arr_end:
            rem_arr = max(0.5, arr_end - cont_hour)
            frac = min(1.0, dt_h / rem_arr)
            # Ramp rising arrival weight smoothly toward 1.0 (only where > 0)
            target = np.where(occ_w_now > 0.0, 1.0, 0.0)
            return np.maximum(occ_w_now, occ_w_now + (target - occ_w_now) * frac)
        if h_fut > dep_start:
            rem_now = max(STEP_HOURS, es - max(cont_hour, dep_start))
            rem_fut = max(0.0, es - h_fut)
            return occ_w_now * min(1.0, rem_fut / rem_now)
        return occ_w_now

    # Pre-conditioning just before comfort start: once h_fut >= ms, comfort counts
    if h_fut >= ms and h_fut < es:
        return np.where(occ_w_now > 0.0, np.maximum(occ_w_now, 0.35), 0.0)
    return occ_w_now


def _step_closed_loop_row(
    *,
    ta_prev: np.ndarray,
    tm_prev: np.ndarray,
    st: ObserverStateV3,
    z_ahu: np.ndarray,
    zone_mask_t: np.ndarray,
    zlo_t: np.ndarray,
    zhi_t: np.ndarray,
    c_sat_on: np.ndarray,
    c_p_on: np.ndarray,
    c_rec_eff_on: np.ndarray,
    hws_on: int,
    t_hw_eff: float,
    dp_bar: float,
    t_ret_fallback: np.ndarray,
    t_out: float,
    cw_max: float,
    lam_e_raw: float,
    lam_rht_raw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance both `(Delay, ActNow)` rows one 5-min step under closed-loop `best_on`.

    Args:
        ta_prev: Air temperature array of shape `(2, V)`.
        tm_prev: Mass temperature array of shape `(2, V)`.
        st: Current `ObserverStateV3`.
        z_ahu: Zone-to-AHU index map of shape `(V,)`.
        zone_mask_t: Binary `(V, K)` matrix mapping zones to AHUs.
        zlo_t: Per-zone heating target (K) of shape `(V,)`.
        zhi_t: Per-zone cooling target (K) of shape `(V,)`.
        c_sat_on: Selected `best_on` supply-air setpoint (K) of shape `(K,)`.
        c_p_on: Selected `best_on` static pressure (Pa) of shape `(K,)`.
        c_rec_eff_on: Selected `best_on` effective recirc fraction of shape `(K,)`.
        hws_on: Planned hot-water plant binary state `{0, 1}`.
        t_hw_eff: Effective hot-water supply temperature (K).
        dp_bar: Planned hot-water differential pressure (bar).
        t_ret_fallback: Fallback AHU return temperatures (K) of shape `(K,)`.
        t_out: Outdoor air temperature (K).
        cw_max: Maximum VAV reheat water thermal capacitance rate (W/K).
        lam_e_raw: True `1.0x` marginal electricity weight (`W^-1`).
        lam_rht_raw: True `1.0x` marginal reheat thermal weight (`W^-1`).

    Returns:
        Tuple `(ta_next, tm_next, energy_cost_rk)` where `ta_next` and `tm_next`
        have shape `(2, V)` and `energy_cost_rk` has shape `(2, K)`.
    """
    ak = st.alpha
    gm = st.g_mass
    ua = st.ua_est
    dk_u = ak + gm + ua
    q_int = st.q_int_est
    beta = float(st.beta_eff)

    if bool(st.use_graph_multistep):
        grad_w = ((ta_prev @ st.w_wall_norm.T) - ta_prev) * st.g_wall_eff[None, :]
    else:
        grad_w = 0.0

    t_free = (
        ak[None, :] * ta_prev
        + gm[None, :] * tm_prev
        + (ua * t_out + q_int)[None, :]
        + grad_w
    ) / np.maximum(dk_u[None, :], 1e-6)

    # Initial return air estimate from current zone air temperatures
    q_max = st.q_max
    zv_p_eff = np.maximum(c_p_on[z_ahu], MIN_STATIC_PRESSURE_PA)
    g_full = AIR_RHO_CP * q_max * np.sqrt(zv_p_eff / DESIGN_STATIC_PRESSURE_PA)
    g_min = MIN_DAMPER * g_full

    # Area/max-flow weighted initial T_ret for damper sizing
    q_ref_sum = np.maximum(q_max @ zone_mask_t, 1e-6)
    t_ret_0 = (ta_prev * q_max[None, :]) @ zone_mask_t / q_ref_sum[None, :]
    t_ret_0 = np.where(np.isfinite(t_ret_0), t_ret_0, t_ret_fallback[None, :])
    t_mix_0 = c_rec_eff_on[None, :] * t_ret_0 + (1.0 - c_rec_eff_on[None, :]) * t_out
    t_sa_0 = np.minimum(t_mix_0, c_sat_on[None, :])
    zv_tsa_0 = t_sa_0[:, z_ahu]

    t_vent = (dk_u[None, :] * t_free + g_min[None, :] * zv_tsa_0) / np.maximum(
        dk_u[None, :] + g_min[None, :], 1e-6
    )

    zlo_b = zlo_t[None, :]
    zhi_b = zhi_t[None, :]
    cool_m = (t_vent > zhi_b) & (zv_tsa_0 < zhi_b - 0.1)
    g_req_c = (
        dk_u[None, :]
        * np.maximum(0.0, t_free - zhi_b)
        / np.maximum(0.5, zhi_b - zv_tsa_0)
    )
    d_cool = np.clip(g_req_c / np.maximum(g_full[None, :], 1e-6), MIN_DAMPER, 1.0)

    heat_m_0 = (
        (~cool_m)
        & (hws_on != 0)
        & (t_vent < zlo_b)
        & (t_hw_eff > zv_tsa_0 + 1.0)
    )
    q_net_req = dk_u[None, :] * (zlo_b - t_free)
    g_peak = (
        cw_max
        * np.maximum(0.0, t_hw_eff - zv_tsa_0)
        / np.maximum(0.5, MAX_DISCHARGE_AIR_K - zv_tsa_0)
    )
    denom_35 = MAX_DISCHARGE_AIR_K - zlo_b
    g_req_35 = np.where(
        denom_35 > 0.5,
        np.maximum(g_min[None, :], q_net_req / np.maximum(denom_35, 0.5)),
        g_min[None, :],
    )
    g_heat = np.minimum(
        g_full[None, :],
        np.maximum(g_min[None, :], np.minimum(g_req_35, 0.98 * g_peak)),
    )
    d_heat = np.clip(g_heat / np.maximum(g_full[None, :], 1e-6), MIN_DAMPER, 1.0)

    damper = np.where(cool_m, d_cool, np.where(heat_m_0, d_heat, MIN_DAMPER))

    # Exact flow-weighted return temperature & consistent reheat solve
    q_unrest = damper * q_max[None, :] * np.sqrt(
        zv_p_eff[None, :] / DESIGN_STATIC_PRESSURE_PA
    )
    q_sum = q_unrest @ zone_mask_t
    caps = np.maximum(st.ahu_max_flow, 1e-3)[None, :]
    flow_ratio = np.minimum(1.0, caps / np.maximum(q_sum, 1e-9))
    q_actual = q_unrest * flow_ratio[:, z_ahu]
    q_tot = np.minimum(caps, q_sum)
    g_air = AIR_RHO_CP * q_actual

    q_t = (q_actual * ta_prev) @ zone_mask_t
    t_ret = np.where(q_tot > 1e-6, q_t / np.maximum(q_tot, 1e-6), t_ret_0)
    t_mix = c_rec_eff_on[None, :] * t_ret + (1.0 - c_rec_eff_on[None, :]) * t_out
    t_sa = np.minimum(t_mix, c_sat_on[None, :])
    zv_tsa = t_sa[:, z_ahu]

    q_rht_req = np.maximum(0.0, q_net_req + g_air * (zlo_b - zv_tsa))
    heat_m = (
        (~cool_m)
        & (hws_on != 0)
        & (t_hw_eff > zv_tsa + 1.0)
        & (q_rht_req > 0.0)
    )
    reheat = np.where(
        heat_m,
        np.minimum(
            1.0,
            q_rht_req / np.maximum(cw_max * np.maximum(1.0, t_hw_eff - zv_tsa), 1e-6),
        ),
        0.0,
    )

    if hws_on != 0 and dp_bar > 0.0:
        gap = np.maximum(0.0, t_hw_eff - zv_tsa)
        hr = np.maximum(0.0, MAX_DISCHARGE_AIR_K - zv_tsa)
        cw = cw_max * reheat
        eff = np.where(
            (gap > 1e-6) & (hr > 0.0),
            np.minimum(
                1.0,
                np.minimum(
                    cw / np.maximum(g_air, 1e-6), hr / np.maximum(gap, 1e-6)
                ),
            ),
            0.0,
        )
        q_rht = eff * g_air * gap
        p_pump = ((cw @ zone_mask_t) / WATER_RHO_CP) * (dp_bar * 1.0e5) / 0.98
    else:
        q_rht = np.zeros_like(g_air)
        p_pump = np.zeros((2, int(zone_mask_t.shape[1])), dtype=np.float64)

    ta_next = (dk_u[None, :] * t_free + g_air * zv_tsa + q_rht) / np.maximum(
        dk_u[None, :] + g_air, 1e-6
    )
    tm_next = (1.0 - beta) * tm_prev + beta * ta_next

    p_fan = q_tot * (1.0 + (1.0 - c_rec_eff_on[None, :])) * c_p_on[None, :] / 0.9
    p_ac = q_tot * AIR_RHO_CP * np.maximum(0.0, t_mix - t_sa) / 3.5
    q_rht_k = q_rht @ zone_mask_t
    energy_rk = lam_e_raw * (p_fan + p_ac + p_pump) + lam_rht_raw * q_rht_k
    return ta_next, tm_next, energy_rk


def evaluate_bellman_deferment_guard(
    *,
    best_c: np.ndarray,
    total_loss_ck: np.ndarray,
    invalid: np.ndarray,
    ta_ck: np.ndarray,
    tm_ck: np.ndarray,
    c_sat: np.ndarray,
    c_p: np.ndarray,
    c_rec_eff: np.ndarray,
    p_fan_ck: np.ndarray,
    p_ac_ck: np.ndarray,
    p_pump_ck: np.ndarray,
    q_rht_ck: np.ndarray,
    st: ObserverStateV3,
    z_ahu: np.ndarray,
    zone_mask_t: np.ndarray,
    zlo: np.ndarray,
    zhi: np.ndarray,
    zlo_t: np.ndarray,
    zhi_t: np.ndarray,
    occ_w_k: np.ndarray,
    cont_hour: float,
    ms: float,
    es: float,
    hours_left: float,
    is_active_occ: bool,
    hws_on: int,
    t_hw_eff: float,
    dp_bar: float,
    t_ret_init: np.ndarray,
    lam_e_raw: float,
    lam_rht_raw: float,
    horizon_steps: int = 12,
    trigger_def_k: float = 0.30,
    enable_jensen: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Apply symmetric cold/hot 1-step Bellman deferment switch guard (`H1'`).

    Whenever `best_c[k] == 0`, a valid ON candidate exists, and any zone on AHU
    `k` has an OFF-row comfort deficit exceeding `trigger_def_k` (cold OR hot),
    rolls forward two closed-loop `Graph-2R2C` trajectories over `H` steps:
      - Row 0 (`Delay-1-Step`): `[OFF at h=0, closed-loop best_on for h=1..H-1]`
      - Row 1 (`Act-Now`):      `[best_on at h=0, closed-loop best_on for h=1..H-1]`
    evaluated at true `1.0x` energy prices and forecast occupancy weights, with
    `C^1`-convexified shortfall active iff Row 1 stays `5 K`-feasible (`<= 4.95 K`).

    Args:
        best_c: Current 1-step best candidate index per AHU, shape `(K,)`.
        total_loss_ck: Candidate 1-step losses, shape `(C, K)`.
        invalid: Candidate invalidity mask, shape `(C, K)`.
        ta_ck: Step-0 predicted air temperatures per candidate, shape `(C, V)`.
        tm_ck: Step-0 predicted mass temperatures per candidate, shape `(C, V)`.
        c_sat: Candidate supply-air setpoints, shape `(C, K)`.
        c_p: Candidate static pressures, shape `(C, K)`.
        c_rec_eff: Candidate effective recirc fractions, shape `(C, K)`.
        p_fan_ck: Step-0 fan power (W), shape `(C, K)`.
        p_ac_ck: Step-0 cooling electric power (W), shape `(C, K)`.
        p_pump_ck: Step-0 HWS pump power (W), shape `(C, K)`.
        q_rht_ck: Step-0 reheat thermal power (W), shape `(C, K)`.
        st: Current `ObserverStateV3`.
        z_ahu: Zone-to-AHU index map, shape `(V,)`.
        zone_mask_t: Binary `(V, K)` zone-to-AHU matrix.
        zlo: Per-zone comfort lower bound (K), shape `(V,)`.
        zhi: Per-zone comfort upper bound (K), shape `(V,)`.
        zlo_t: Per-zone heating target (K), shape `(V,)`.
        zhi_t: Per-zone cooling target (K), shape `(V,)`.
        occ_w_k: Current per-AHU occupancy weights, shape `(K,)`.
        cont_hour: Current continuous local hour.
        ms: Comfort morning start hour.
        es: Comfort evening end hour.
        hours_left: Hours remaining until comfort end (`es`).
        is_active_occ: Whether currently in active comfort hours.
        hws_on: Planned hot-water plant binary state `{0, 1}`.
        t_hw_eff: Effective hot-water supply temperature (K).
        dp_bar: Planned hot-water differential pressure (bar).
        t_ret_init: Initial AHU return-air temperature estimate (K), shape `(K,)`.
        lam_e_raw: True `1.0x` marginal electricity price weight (`W^-1`).
        lam_rht_raw: True `1.0x` marginal reheat thermal weight (`W^-1`).
        horizon_steps: Maximum multi-step rollout horizon `H` (default `12`).
        trigger_def_k: Minimum OFF-row zone deficit (K) to trigger guard (`0.30`).
        enable_jensen: When True, apply zero-parameter Gaussian Jensen expectation
            using `st.sigma_innov * sqrt(h + 1)`.

    Returns:
        Tuple `(new_best_c, n_evaluated_ahus, n_overridden_ahus)`.
    """
    k_n = int(best_c.shape[0])
    v_n = int(z_ahu.shape[0])
    if k_n == 0 or v_n == 0 or not np.any(best_c == 0):
        return best_c, 0, 0

    # Symmetric cold & hot OFF-row comfort deficit per AHU
    dev_off_0 = np.maximum(0.0, np.maximum(zlo - ta_ck[0], ta_ck[0] - zhi))
    max_def_off_k = np.zeros(k_n, dtype=np.float64)
    np.maximum.at(max_def_off_k, z_ahu, dev_off_0)

    # Best valid ON candidate per AHU (`c >= 1`)
    on_losses = np.where(invalid[1:], 1e30, total_loss_ck[1:])
    best_on = 1 + np.argmin(on_losses, axis=0)
    k_arange = np.arange(k_n, dtype=np.intp)
    has_valid_on = ~invalid[best_on, k_arange]

    trigger_k = (
        (best_c == 0)
        & has_valid_on
        & (occ_w_k > 0.0)
        & (max_def_off_k > float(trigger_def_k))
    )
    n_eval = int(np.sum(trigger_k))
    if n_eval == 0:
        return best_c, 0, 0

    # Clip rollout horizon to remaining steps before comfort end if active occupied
    if is_active_occ:
        n_left = max(1, int(round(hours_left * 12.0)))
        h_steps = min(int(horizon_steps), n_left)
    else:
        h_steps = int(horizon_steps)
    if h_steps <= 1:
        return best_c, 0, 0

    v_arange = np.arange(v_n, dtype=np.intp)
    best_on_zv = best_on[z_ahu]

    # Step 0 states for Row 0 (OFF) and Row 1 (best_on)
    ta_p = np.stack([ta_ck[0], ta_ck[best_on_zv, v_arange]], axis=0)
    tm_p = np.stack([tm_ck[0], tm_ck[best_on_zv, v_arange]], axis=0)

    c_sat_on = c_sat[best_on, k_arange]
    c_p_on = c_p[best_on, k_arange]
    c_rec_eff_on = c_rec_eff[best_on, k_arange]

    # Step 0 true 1.0x energy cost (Row 0 = 0, Row 1 = best_on)
    e_total_rk = np.zeros((2, k_n), dtype=np.float64)
    e_total_rk[1] = (
        lam_e_raw
        * (
            p_fan_ck[best_on, k_arange]
            + p_ac_ck[best_on, k_arange]
            + p_pump_ck[best_on, k_arange]
        )
        + lam_rht_raw * q_rht_ck[best_on, k_arange]
    )

    # Store per-step zone deviations `(H, 2, V)` and per-step forecast occ `(H, K)`
    dev_hist = np.empty((h_steps, 2, v_n), dtype=np.float64)
    occ_hist = np.empty((h_steps, k_n), dtype=np.float64)

    zlo_b = zlo[None, :]
    zhi_b = zhi[None, :]
    dev_hist[0] = np.maximum(0.0, np.maximum(zlo_b - ta_p, ta_p - zhi_b))
    occ_hist[0] = occ_w_k

    cw_max = WATER_RHO_CP * VAV_REHEAT_KV_SI * math.sqrt(max(dp_bar, 0.1))
    t_out = float(st.t_out)

    for h in range(1, h_steps):
        occ_h = forecast_occ_weight(
            occ_w_k, cont_hour, ms, es, h, is_active_occ
        )
        occ_hist[h] = occ_h
        ta_p, tm_p, e_h = _step_closed_loop_row(
            ta_prev=ta_p,
            tm_prev=tm_p,
            st=st,
            z_ahu=z_ahu,
            zone_mask_t=zone_mask_t,
            zlo_t=zlo_t,
            zhi_t=zhi_t,
            c_sat_on=c_sat_on,
            c_p_on=c_p_on,
            c_rec_eff_on=c_rec_eff_on,
            hws_on=hws_on,
            t_hw_eff=t_hw_eff,
            dp_bar=dp_bar,
            t_ret_fallback=t_ret_init,
            t_out=t_out,
            cw_max=cw_max,
            lam_e_raw=lam_e_raw,
            lam_rht_raw=lam_rht_raw,
        )
        e_total_rk += e_h
        dev_hist[h] = np.maximum(0.0, np.maximum(zlo_b - ta_p, ta_p - zhi_b))

    # Determine per-AHU 5 K feasibility of Act-Now trajectory (Row 1)
    max_dev_on_z = np.max(dev_hist[:, 1, :], axis=0)
    max_dev_on_k = np.zeros(k_n, dtype=np.float64)
    np.maximum.at(max_dev_on_k, z_ahu, max_dev_on_z)
    feasible_k = max_dev_on_k <= 4.95
    feasible_z = feasible_k[z_ahu]

    # Accumulate comfort regret over h = 0..H-1 (C^1 if feasible, exact sbsim else)
    reg_total_rk = np.zeros((2, k_n), dtype=np.float64)
    sig_base = (
        np.clip(np.asarray(st.sigma_innov, dtype=np.float64), 0.03, 0.25)
        if enable_jensen
        else None
    )

    for h in range(h_steps):
        d_h = dev_hist[h]
        if enable_jensen and sig_base is not None:
            sig_h = (sig_base * math.sqrt(float(h + 1)))[None, :]
            r_c1 = regret_jensen_c1(d_h, sig_h)
            r_ex = regret_jensen_exact(d_h, sig_h)
        else:
            r_c1 = regret_c1_convex(d_h)
            r_ex = regret_sbsim_exact(d_h)
        r_z = np.where(feasible_z[None, :], r_c1, r_ex)
        reg_scale_h = (0.6 * occ_hist[h] / v_n)[None, :]
        reg_total_rk += reg_scale_h * (r_z @ zone_mask_t)

    j_defer = reg_total_rk[0] + e_total_rk[0]
    j_run = reg_total_rk[1] + e_total_rk[1]

    override_k = trigger_k & (j_run < j_defer)
    n_over = int(np.sum(override_k))
    if n_over == 0:
        return best_c, n_eval, 0
    return np.where(override_k, best_on, best_c), n_eval, n_over
