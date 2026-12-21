"""Version 7 (`v11`) two-sided Schur-stable Graph-2R2C observer & regime detector.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from
`smart_buildings` or use any network/subprocess modules.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

from sb_ctrl.observer import (
    AIR_RHO_CP,
    DT_SEC,
    MAX_DISCHARGE_AIR_K,
    VAV_REHEAT_KV_SI,
    WATER_RHO_CP,
)
from sb_ctrl.topology import (
    BuildingTopologyParser,
    _label_4conn_numpy,
    _pad_floor_plan_like_simulator,
)

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    from scipy import ndimage  # type: ignore
except ImportError:  # pragma: no cover
    ndimage = None  # type: ignore

CELL_SIZE_M: float = 0.20
CELL_AREA_M2: float = CELL_SIZE_M * CELL_SIZE_M
DEFAULT_NOFP_AREA_M2: float = 120.0


def _resolve_room_ids(
    room_names: list[str], counts: np.ndarray
) -> dict[str, int] | None:
    """Map ordered room names to 4-connected interior component labels.

    Args:
        room_names: Ordered policy room names (`0..V-1`).
        counts: Pixel counts per connected-component label.

    Returns:
        Mapping `{room_name: component_id}` or None if labels do not match.
    """
    max_lbl = int(counts.shape[0]) - 1
    parsed: dict[str, int] = {}
    used: set[int] = set()
    for name in room_names:
        m = re.fullmatch(r"room_(\d+)", name)
        if not m:
            parsed.clear()
            break
        rid = int(m.group(1))
        if rid <= 0 or rid > max_lbl or counts[rid] <= 0 or rid in used:
            return None
        parsed[name] = rid
        used.add(rid)
    if parsed:
        return parsed

    used.clear()
    for name in room_names:
        m = re.search(r"(\d+)$", name)
        if not m:
            return None
        rid = int(m.group(1))
        if rid <= 0 or rid > max_lbl or counts[rid] <= 0 or rid in used:
            return None
        parsed[name] = rid
        used.add(rid)
    return parsed


def extract_neighbor_wall_lengths(
    zone_map: Any, room_names: list[str]
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Extract shared interior-wall length matrix (m) and room areas (m^2).

    Matches simulator 4-connectivity room numbering on 20 cm cells without
    importing `smart_buildings`.

    Args:
        zone_map: Raw 2D `zone_map` array (`0` air, `1` wall, `2` exterior), or None.
        room_names: Ordered room names corresponding to indices `0..V-1`.

    Returns:
        Tuple `(wall_len_m, area_m2, matched)` where `wall_len_m` has shape
        `(V, V)` in meters, `area_m2` has shape `(V,)` in m^2, and `matched`
        indicates whether `zone_map` matched all rooms.
    """
    n_v = len(room_names)
    z_mat = np.zeros((n_v, n_v), dtype=np.float64)
    z_area = np.full(n_v, DEFAULT_NOFP_AREA_M2, dtype=np.float64)
    if n_v == 0 or zone_map is None:
        return z_mat, z_area, False

    zm = np.asarray(zone_map)
    if zm.ndim != 2 or 0 in zm.shape or 1 in zm.shape or zm.size > 6_000_000:
        return z_mat, z_area, False

    padded = _pad_floor_plan_like_simulator(zm)
    interior = (padded == 0).astype(np.uint8)
    if cv2 is not None:
        _, labels = cv2.connectedComponents(interior, connectivity=4)
    elif ndimage is not None:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        labels, _ = ndimage.label(interior, structure=struct)
    else:
        labels = _label_4conn_numpy(interior != 0)

    labels = labels.astype(np.int32, copy=False)
    labels[padded == 2] = 0
    max_lbl = int(labels.max())
    counts = np.bincount(labels.ravel(), minlength=max_lbl + 1)

    parsed = _resolve_room_ids(room_names, counts)
    if parsed is None:
        return z_mat, z_area, False

    remap = np.full(max_lbl + 1, -1, dtype=np.int32)
    area_m2 = np.full(n_v, DEFAULT_NOFP_AREA_M2, dtype=np.float64)
    for idx, name in enumerate(room_names):
        rid = parsed[name]
        remap[rid] = idx
        area_m2[idx] = max(4.0, float(counts[rid]) * CELL_AREA_M2)

    mapped = remap[labels]
    wall_mask = padded == 1
    w_cells = np.zeros((n_v, n_v), dtype=np.float64)

    for axis in (0, 1):
        if axis == 0:
            a1, b1 = mapped[:-1, :], mapped[1:, :]
            a2, mid2, b2 = mapped[:-2, :], wall_mask[1:-1, :], mapped[2:, :]
        else:
            a1, b1 = mapped[:, :-1], mapped[:, 1:]
            a2, mid2, b2 = mapped[:, :-2], wall_mask[:, 1:-1], mapped[:, 2:]

        m1 = (a1 >= 0) & (b1 >= 0) & (a1 != b1)
        if np.any(m1):
            np.add.at(w_cells, (a1[m1], b1[m1]), 1.0)
            np.add.at(w_cells, (b1[m1], a1[m1]), 1.0)

        m2 = (a2 >= 0) & (b2 >= 0) & (a2 != b2) & mid2
        if np.any(m2):
            np.add.at(w_cells, (a2[m2], b2[m2]), 1.0)
            np.add.at(w_cells, (b2[m2], a2[m2]), 1.0)

    return w_cells * CELL_SIZE_M, area_m2, True


@dataclass
class AppliedStepV7:
    """Action telemetry recorded for exact 1-step delay compensation."""

    conductance: np.ndarray
    supply_temp: np.ndarray
    coil_w: np.ndarray
    cm_now: bool
    mass_temp: np.ndarray
    hws_on: int
    t_hw_cmd: float
    t_hw_obs_at_cmd: float
    dp_bar: float
    max_reheat: float


@dataclass
class ObserverV7State:
    """Delay-compensated building thermal, plant, occupancy & climate snapshot."""

    step: int
    t_air_obs: np.ndarray
    t_air_now: np.ndarray
    t_mass_now: np.ndarray
    area_m2: np.ndarray
    gain: np.ndarray
    coupling: np.ndarray
    load_now: np.ndarray
    sigma_noise: np.ndarray
    q_max: np.ndarray
    last_flow: np.ndarray
    t_out_by_ahu: np.ndarray
    t_out_mean: float
    t_out_ema_24h: float
    t_hw_obs: float
    cont_hour: float
    dow: int
    cm_now: bool
    hours_to_start: float
    is_warm_regime: bool
    is_ashp: bool
    is_empty_confirmed: bool
    occ_count_est: float | None
    has_floor_plan: bool


class ObserverV7:
    """Two-sided Schur-stable Graph-2R2C observer, plant detector, & climate router.

    Upgrades `ObserverV6` with all seven IMP consensus stability fixes:
      1. Two-sided Schur-stable disturbance rates (`0.50` FP, `0.40` NoFP) and
         unified gain boxes (`[0.75, 1.35]*g0` FP; `[0.55, 3.00]*g0` NoFP)
         enforced identically at init, `_configure_regime_params`, and `update`.
      2. Slow-EMA clamped NoFP coupled-slab scaling (`coupling <= 1.54*c0`).
      3. Dimensionless Kelvin log-gain NLMS with exact `(1 + g*G)` Jacobian
         norm, Huber innovation clipping (`±1.5 K`), and `±3%` step slew cap.
      4. Protected `mode_step` updates (outlier freeze + floored `stiff`).
      5. Secondary bilateral (Period-2 + Period-4) oscillation damper with
         directional gain recovery nudges and load-EMA damping.
    """

    def __init__(
        self,
        parser: BuildingTopologyParser,
        building_meta_data: dict[str, Any],
        *,
        use_neighbors: bool = True,
        nb_kw: float = 3.0,
        cold_zone_j_per_m2k: float = 3890.0,
        warm_zone_j_per_m2k: float = 3620.0,
        cold_mass_w_per_m2k: float = 12.45,
        warm_mass_w_per_m2k: float = 8.0,
        cold_mass_rate: float = 0.026,
        warm_mass_rate: float = 0.022,
        cold_disturbance_rate: float = 0.50,
        warm_disturbance_rate: float = 0.50,
        nofp_disturbance_rate: float = 0.40,
        cold_gain_rate: float = 0.043,
        warm_gain_rate: float = 0.040,
        cold_gain_step_w_m2: float = 6.30,
        warm_gain_step_w_m2: float = 8.00,
        fp_g_lo_mult: float = 0.75,
        fp_g_hi_mult: float = 1.35,
        nofp_g_lo_mult: float = 0.55,
        nofp_g_hi_mult: float = 3.00,
        nofp_coup_floor: float = 0.65,
        nlms_s_ref_k: float = 1.50,
        nlms_err_clip_k: float = 1.50,
        nlms_max_dln_g: float = 0.03,
        nofp_coupled_slab: bool = True,
        enable_osc_damper: bool = True,
        nofp_osc_p4_mult: float = 1.15,
        empty_confirm_cold_h: float = 0.50,
        empty_confirm_warm_h: float = 0.25,
    ) -> None:
        """Initialize `ObserverV7` from parsed topology and building metadata.

        Args:
            parser: Parsed `BuildingTopologyParser`.
            building_meta_data: Raw scenario metadata dictionary.
            use_neighbors: Enable inter-zone shared-wall conduction when available.
            nb_kw: Shared interior wall conductance per meter (W/(m*K)).
            cold_zone_j_per_m2k: Cold/mild initial air capacitance per m^2.
            warm_zone_j_per_m2k: Warm initial air capacitance per m^2.
            cold_mass_w_per_m2k: Cold/mild slab coupling per m^2 (W/(m^2*K)).
            warm_mass_w_per_m2k: Warm slab coupling per m^2 (W/(m^2*K)).
            cold_mass_rate: Cold/mild thermal-memory filter rate per step.
            warm_mass_rate: Warm thermal-memory filter rate per step.
            cold_disturbance_rate: Cold/mild disturbance observer gain (FP).
            warm_disturbance_rate: Warm disturbance observer gain (FP).
            nofp_disturbance_rate: Disturbance observer gain when floor plan absent.
            cold_gain_rate: Cold/mild online thermal-gain NLMS step size.
            warm_gain_rate: Warm online thermal-gain NLMS step size.
            cold_gain_step_w_m2: Cold/mild occupied internal heat gain prior.
            warm_gain_step_w_m2: Warm occupied internal heat gain prior.
            fp_g_lo_mult: Lower gain-ratio bound with floor plan.
            fp_g_hi_mult: Upper gain-ratio bound with floor plan.
            nofp_g_lo_mult: Lower gain-ratio bound without floor plan.
            nofp_g_hi_mult: Upper gain-ratio bound without floor plan.
            nofp_coup_floor: Floor on EMA gain ratio for NoFP slab coupling.
            nlms_s_ref_k: Dimensionless Kelvin NLMS regularizer (K).
            nlms_err_clip_k: Huber error clip for gain NLMS (K).
            nlms_max_dln_g: Max per-step log-gain magnitude change.
            nofp_coupled_slab: Scale slab coupling inversely with EMA `gain` ratio
                when floor plan is absent.
            enable_osc_damper: Enable bilateral Period-2 + Period-4 guard.
            nofp_osc_p4_mult: Period-4 gain-recovery multiplier when floor plan
                is absent (handles up to 5x blind area underestimation).
            empty_confirm_cold_h: Confirmed zero-occupancy wait hours (cold/mild).
            empty_confirm_warm_h: Confirmed zero-occupancy wait hours (warm).
        """
        self.p = parser
        self.n_zones = len(parser.zones)
        self.n_ahus = len(parser.ahus)
        self.use_neighbors = bool(use_neighbors)
        self.nb_kw = float(nb_kw)
        self.cold_zone_j_per_m2k = float(cold_zone_j_per_m2k)
        self.warm_zone_j_per_m2k = float(warm_zone_j_per_m2k)
        self.cold_mass_w_per_m2k = float(cold_mass_w_per_m2k)
        self.warm_mass_w_per_m2k = float(warm_mass_w_per_m2k)
        self.cold_mass_rate = float(cold_mass_rate)
        self.warm_mass_rate = float(warm_mass_rate)
        self.cold_disturbance_rate = float(cold_disturbance_rate)
        self.warm_disturbance_rate = float(warm_disturbance_rate)
        self.nofp_disturbance_rate = float(nofp_disturbance_rate)
        self.cold_gain_rate = float(cold_gain_rate)
        self.warm_gain_rate = float(warm_gain_rate)
        self.cold_gain_step_w_m2 = float(cold_gain_step_w_m2)
        self.warm_gain_step_w_m2 = float(warm_gain_step_w_m2)
        self.fp_g_lo_mult = float(fp_g_lo_mult)
        self.fp_g_hi_mult = float(fp_g_hi_mult)
        self.nofp_g_lo_mult = float(nofp_g_lo_mult)
        self.nofp_g_hi_mult = float(nofp_g_hi_mult)
        self.nofp_coup_floor = float(nofp_coup_floor)
        self.nlms_s_ref_k = float(nlms_s_ref_k)
        self.nlms_err_clip_k = float(nlms_err_clip_k)
        self.nlms_max_dln_g = float(nlms_max_dln_g)
        self.nofp_coupled_slab = bool(nofp_coupled_slab)
        self.enable_osc_damper = bool(enable_osc_damper)
        self.nofp_osc_p4_mult = float(nofp_osc_p4_mult)
        self.empty_confirm_cold_h = float(empty_confirm_cold_h)
        self.empty_confirm_warm_h = float(empty_confirm_warm_h)

        room_names = [z.room_id for z in parser.zones]
        zm = building_meta_data.get("zone_map")
        wall_len_m, zm_area_m2, zm_ok = extract_neighbor_wall_lengths(zm, room_names)

        if zm_ok:
            self.area_m2 = zm_area_m2
            self.has_floor_plan = True
        elif parser.floor_plan_matched:
            self.area_m2 = np.array(
                [max(4.0, z.area_cvs * CELL_AREA_M2) for z in parser.zones],
                dtype=np.float64,
            )
            self.has_floor_plan = True
        else:
            self.area_m2 = np.full(
                self.n_zones, DEFAULT_NOFP_AREA_M2, dtype=np.float64
            )
            self.has_floor_plan = False

        if self.use_neighbors and zm_ok:
            self.nb_mat: np.ndarray | None = wall_len_m
            self.nb_deg: np.ndarray = np.sum(wall_len_m, axis=1)
        else:
            self.nb_mat = None
            self.nb_deg = np.zeros(self.n_zones, dtype=np.float64)

        self.z_ahu_idx = np.array(
            [z.ahu_idx for z in parser.zones], dtype=np.intp
        )
        self.ahu_zone_indices: list[np.ndarray] = [
            np.array(
                [i for i, z in enumerate(parser.zones) if z.ahu_idx == k],
                dtype=np.intp,
            )
            for k in range(self.n_ahus)
        ]

        self._temp_obs_idx = np.array(
            [z.obs_temp_idx for z in parser.zones], dtype=np.intp
        )
        self._temp_mean = np.array(
            [parser._obs_norms[z.obs_temp_idx].mean for z in parser.zones],
            dtype=np.float64,
        )
        self._temp_std = np.array(
            [parser._obs_norms[z.obs_temp_idx].std for z in parser.zones],
            dtype=np.float64,
        )

        f_pos = [
            i for i, z in enumerate(parser.zones) if z.obs_flow_sp_idx is not None
        ]
        self._flow_pos = np.array(f_pos, dtype=np.intp)
        self._flow_obs_idx = np.array(
            [int(parser.zones[i].obs_flow_sp_idx) for i in f_pos], dtype=np.intp
        )
        self._flow_mean = np.array(
            [
                parser._obs_norms[int(parser.zones[i].obs_flow_sp_idx)].mean
                for i in f_pos
            ],
            dtype=np.float64,
        )
        self._flow_std = np.array(
            [
                parser._obs_norms[int(parser.zones[i].obs_flow_sp_idx)].std
                for i in f_pos
            ],
            dtype=np.float64,
        )

        self._oat_indices: list[int | None] = [a.obs_oat_idx for a in parser.ahus]
        self.reset()

    def _gain_bounds(self) -> tuple[float, float]:
        """Return active `(g_lo_mult, g_hi_mult)` bounds for FP or NoFP."""
        if self.has_floor_plan:
            return self.fp_g_lo_mult, self.fp_g_hi_mult
        return self.nofp_g_lo_mult, self.nofp_g_hi_mult

    def reset(self) -> None:
        """Reset all online thermal, plant, occupancy, stability, & climate state."""
        n = self.n_zones
        self.step: int = 0
        self.is_warm_regime: bool = False
        self._regime_initialized: bool = False
        self._regime_confirmed: bool = False
        self._just_switched_regime: bool = False
        self._day1_oats: list[float] = []
        self._day1_reheat_seen: bool = False

        self._nofp_g_ratio_ema: np.ndarray = np.ones(n, dtype=np.float64)
        self._configure_regime_params(warm=False, init_state=True)

        self.load: np.ndarray = np.zeros(n, dtype=np.float64)
        self._load_ema: np.ndarray = np.zeros(n, dtype=np.float64)
        self.mass: np.ndarray | None = None
        self.seen: np.ndarray | None = None
        self.sigma_noise: np.ndarray = np.full(n, 0.03, dtype=np.float64)
        self.last_flow: np.ndarray = np.full(n, 0.10, dtype=np.float64)
        self.applied: list[AppliedStepV7] = []

        # Bilateral oscillation damper history & telemetry
        self._err_prev1: np.ndarray = np.zeros(n, dtype=np.float64)
        self._err_prev2: np.ndarray = np.zeros(n, dtype=np.float64)
        self._prev_changed: bool = False
        self._lag2_alt_ring: np.ndarray = np.zeros((8, n), dtype=np.int8)
        self._ring_pos: int = 0
        self.osc_p2_hits: int = 0
        self.osc_p4_hits: int = 0
        self.persistent_osc_events: int = 0
        self.min_gain_ratio: float = 1.0
        self.max_gain_ratio: float = 1.0
        self.max_abs_load_kw: float = 0.0
        self.max_coupling_ratio: float = 1.0

        # OAT EMA & 4-day diurnal forecast buffer
        self.t_out_ema_24h: float | None = None
        self._last_t_out: float = 290.0
        self._fc_buf: np.ndarray = np.full((4, 288), np.nan, dtype=np.float64)
        self._fc_slot: int | None = None

        # Plant Boiler vs ASHP detector
        self._is_ashp: bool = False
        self._boiler_veto: bool = False
        self._ashp_evidence: int = 0

        # Causal occupancy zero baseline & empty-building confirmation
        self._occ_zero: float = 0.0
        self._occ_zero_valid: bool = False
        self._occ_seen_today: bool = False
        self._occ_was_cm: bool = False
        self._empty_since_cm_steps: int = 0
        self._empty_after_occ_steps: int = 0
        self._nofp_scaled: bool = False

    def _configure_regime_params(self, *, warm: bool, init_state: bool) -> None:
        """Apply climate-regime thermal rates with unified V7 stability bounds."""
        self.is_warm_regime = bool(warm)
        j_m2 = self.warm_zone_j_per_m2k if warm else self.cold_zone_j_per_m2k
        m_w = self.warm_mass_w_per_m2k if warm else self.cold_mass_w_per_m2k
        g_step = self.warm_gain_step_w_m2 if warm else self.cold_gain_step_w_m2
        g_lo_mult, g_hi_mult = self._gain_bounds()

        new_gain0 = DT_SEC / np.maximum(j_m2 * self.area_m2, 1.0)
        new_coup0 = m_w * self.area_m2
        if init_state or not hasattr(self, "gain"):
            self.gain0 = new_gain0
            self.gain = new_gain0.copy()
            self.coupling0 = new_coup0
            self.coupling = new_coup0.copy()
            self.mode_step = g_step * self.area_m2
            self._nofp_g_ratio_ema = np.ones(self.n_zones, dtype=np.float64)
        else:
            ratio = np.clip(
                self.gain / np.maximum(self.gain0, 1e-12), g_lo_mult, g_hi_mult
            )
            self.gain0 = new_gain0
            self.gain = np.clip(
                new_gain0 * ratio, g_lo_mult * new_gain0, g_hi_mult * new_gain0
            )
            self.coupling0 = new_coup0
            self._nofp_g_ratio_ema = np.clip(
                self._nofp_g_ratio_ema, g_lo_mult, g_hi_mult
            )
            if (not self.has_floor_plan) and self.nofp_coupled_slab:
                self.coupling = self.coupling0 / np.clip(
                    self._nofp_g_ratio_ema, self.nofp_coup_floor, g_hi_mult
                )
            else:
                self.coupling = new_coup0.copy()
            self._just_switched_regime = True

        self.mass_rate = self.warm_mass_rate if warm else self.cold_mass_rate
        base_dr = self.warm_disturbance_rate if warm else self.cold_disturbance_rate
        self.disturbance_rate = (
            min(base_dr, self.nofp_disturbance_rate)
            if not self.has_floor_plan
            else base_dr
        )
        self.gain_rate = self.warm_gain_rate if warm else self.cold_gain_rate

    def _step_model(
        self, temperature: np.ndarray, rec: AppliedStepV7, load_w: np.ndarray
    ) -> np.ndarray:
        """Advance zone air temperatures one 5-min step using Graph-2R2C."""
        g_air = rec.conductance
        t_sa = rec.supply_temp
        q_rht = rec.coil_w
        if self.nb_mat is not None:
            kw = self.nb_kw
            nb_in = kw * (self.nb_mat @ temperature)
            nb_d = kw * self.nb_deg
        else:
            nb_in = 0.0
            nb_d = 0.0
        num = temperature + self.gain * (
            q_rht + g_air * t_sa + self.coupling * rec.mass_temp + load_w + nb_in
        )
        den = 1.0 + self.gain * (g_air + self.coupling + nb_d)
        return num / np.maximum(den, 1e-6)

    def _mode_load(self, cm_now: bool) -> np.ndarray:
        """Return baseline disturbance load plus occupied internal heat gain."""
        return self.load + (self.mode_step if cm_now else 0.0)

    def _read_zone_temps_and_qmax(
        self, s_obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Decode per-zone air temperatures (K), VAV max airflows, & finite flag."""
        if self.n_zones == 0:
            z0 = np.zeros(0, dtype=np.float64)
            return z0, z0, True
        raw_t = s_obs[self._temp_obs_idx].astype(np.float64)
        temps_raw = np.where(
            (raw_t > 150.0) & (raw_t < 450.0),
            raw_t,
            raw_t * self._temp_std + self._temp_mean,
        )
        all_finite = bool(np.all(np.isfinite(temps_raw)))
        temps = np.clip(
            np.where(np.isfinite(temps_raw), temps_raw, 294.0), 200.0, 350.0
        )

        q_max = np.full(self.n_zones, 2.0, dtype=np.float64)
        if self._flow_obs_idx.size > 0:
            raw_q = s_obs[self._flow_obs_idx].astype(np.float64)
            q_vals = raw_q * self._flow_std + self._flow_mean
            q_vals = np.where(
                np.isfinite(q_vals) & (q_vals > 0.01) & (q_vals < 100.0),
                q_vals,
                2.0,
            )
            q_max[self._flow_pos] = np.clip(q_vals, 0.05, 25.0)
        return temps, q_max, all_finite

    def _read_oats(self, s_obs: np.ndarray) -> tuple[np.ndarray, float]:
        """Decode per-AHU outdoor air temperatures (K) and building mean."""
        oats = np.full(self.n_ahus, self._last_t_out, dtype=np.float64)
        valid_vals: list[float] = []
        for k, idx in enumerate(self._oat_indices):
            if idx is None:
                continue
            raw = float(s_obs[idx])
            val = raw if 150.0 < raw < 450.0 else self.p.denorm(s_obs, idx, 290.0)
            if math.isfinite(val) and 150.0 < val < 450.0:
                oats[k] = val
                valid_vals.append(val)
        mean_oat = float(np.mean(valid_vals)) if valid_vals else self._last_t_out
        if valid_vals:
            oats = np.where(np.isfinite(oats), oats, mean_oat)
            self._last_t_out = mean_oat
        return oats, mean_oat

    def _update_diurnal_oat(self, t_out: float, cont_hour: float) -> None:
        """Update 24h OAT EMA and 4-day diurnal buffer for causal forecasting."""
        if self.t_out_ema_24h is None:
            self.t_out_ema_24h = t_out
        else:
            self.t_out_ema_24h += (t_out - self.t_out_ema_24h) / 288.0

        slot = int(round(cont_hour * 12.0)) % 288
        if self._fc_slot is not None and slot < self._fc_slot - 144:
            self._fc_buf = np.roll(self._fc_buf, 1, axis=0)
            self._fc_buf[0] = np.nan
        self._fc_buf[0, slot] = t_out
        self._fc_slot = slot

    def forecast_lead_factor(
        self, t_now: float, cont_hour: float, wait_h: float
    ) -> float:
        """Compute causal OAT-trend multiplier for morning preconditioning lead.

        Args:
            t_now: Current mean outdoor air temperature (K).
            cont_hour: Current local hour in `[0, 24)`.
            wait_h: Hours until next comfort start.

        Returns:
            Multiplicative lead factor in `[0.85, 1.20]` (`1.0` when insufficient
            diurnal history).
        """
        if not (0.0 < wait_h <= 12.0):
            return 1.0
        past = self._fc_buf[1:]
        slot = int(round(cont_hour * 12.0)) % 288
        col_now = past[:, slot]
        v_now = np.isfinite(col_now)
        if not np.any(v_now):
            return 1.0
        base_now = float(np.mean(col_now[v_now]))
        hrs = np.arange(1.0, wait_h + 1e-9, 1.0)
        steps = (
            [int(slot + 12.0 * h) % 288 for h in hrs]
            if hrs.size > 0
            else [int(slot + 12.0 * wait_h) % 288]
        )
        clim: list[float] = []
        for s_idx in steps:
            col_s = past[:, s_idx]
            v_s = np.isfinite(col_s)
            if not np.any(v_s):
                return 1.0
            clim.append(float(np.mean(col_s[v_s])))
        fc_mean = float(np.mean(np.asarray(clim) + (t_now - base_now)))
        return float(np.clip(1.0 + 0.04 * (t_now - fc_mean), 0.85, 1.20))

    def _update_climate_regime(self, t_out: float, cont_hour: float) -> None:
        """Initialize and confirm warm cooling vs cold/mild heating regime."""
        if not self._regime_initialized:
            if cont_hour < 8.0 or cont_hour >= 21.0:
                thresh = 297.15
            elif 12.0 <= cont_hour <= 18.0:
                thresh = 299.15
            else:
                thresh = 298.15
            self._configure_regime_params(warm=(t_out >= thresh), init_state=True)
            self._regime_initialized = True

        if self._regime_confirmed:
            return
        if self.step < 288:
            self._day1_oats.append(t_out)
            return
        if len(self._day1_oats) >= 48:
            mean_24 = float(np.mean(self._day1_oats))
            min_24 = float(np.min(self._day1_oats))
            want_warm = (
                (mean_24 >= 297.65)
                and (min_24 >= 291.15)
                and (not self._day1_reheat_seen)
            )
            if want_warm != self.is_warm_regime:
                self._configure_regime_params(warm=want_warm, init_state=False)
        self._regime_confirmed = True

    def _update_plant_detector(self, t_hw_obs: float) -> None:
        """Zero-false-positive Boiler vs ASHP detection from tank slew response."""
        if not self.applied or self.step < 1:
            return
        prev = self.applied[-1]
        q_tot = float(np.sum(prev.coil_w))
        d_cmd_up = prev.t_hw_cmd - prev.t_hw_obs_at_cmd
        d_obs_up = t_hw_obs - prev.t_hw_obs_at_cmd
        d_cmd_dn = prev.t_hw_obs_at_cmd - prev.t_hw_cmd
        track_err = abs(t_hw_obs - prev.t_hw_cmd)

        if q_tot < 150_000.0 and (prev.hws_on == 1 or prev.t_hw_cmd <= 310.5):
            if track_err > 0.40:
                self._boiler_veto = True
                self._is_ashp = False
                self._ashp_evidence = 0
                return

        if (
            prev.hws_on == 1
            and d_cmd_up >= 3.5
            and d_obs_up >= 3.2
            and track_err < 0.15
        ):
            self._ashp_evidence += 1

        zero_draw = (
            (prev.hws_on == 0)
            or (prev.dp_bar < 0.05)
            or (prev.max_reheat < 1e-3)
        )
        if zero_draw and d_cmd_dn >= 2.5 and track_err < 0.15:
            self._ashp_evidence += 2

        if (not self._boiler_veto) and self._ashp_evidence >= 2:
            self._is_ashp = True

    def _update_empty_building(
        self, cont_hour: float, cm_now: bool, raw_occ: float
    ) -> tuple[bool, float | None]:
        """Calibrate Day-0 zero occupancy and confirm empty building / holiday."""
        if self.p.num_occupants_idx is None or not math.isfinite(raw_occ):
            return False, None

        ms = float(self.p.morning_start_hour)
        if self.step == 0:
            if (not cm_now) or (abs(cont_hour - ms) <= 0.12 and raw_occ <= 1e-3):
                self._occ_zero = raw_occ
                self._occ_zero_valid = True
        else:
            if not cm_now:
                if (not self._occ_zero_valid) or raw_occ < self._occ_zero:
                    self._occ_zero = raw_occ
                self._occ_zero_valid = True
            elif raw_occ < self._occ_zero:
                self._occ_zero = raw_occ

        if cm_now and (not self._occ_was_cm):
            self._occ_seen_today = False
            self._empty_since_cm_steps = 0
            self._empty_after_occ_steps = 0
        self._occ_was_cm = cm_now

        if not self._occ_zero_valid:
            return False, None

        occ_est = max(0.0, raw_occ - self._occ_zero)
        is_zero = occ_est <= max(1e-4, 1e-4 * abs(self._occ_zero))
        if not cm_now:
            return False, occ_est

        if not is_zero:
            self._occ_seen_today = True
            self._empty_after_occ_steps = 0
            return False, occ_est

        elapsed_h = (cont_hour - ms) % 24.0
        if elapsed_h > 23.5:
            elapsed_h = 0.0
        confirm_h = (
            self.empty_confirm_warm_h
            if self.is_warm_regime
            else self.empty_confirm_cold_h
        )
        confirm_steps = max(2, int(round(confirm_h * 12.0)))
        if self._occ_seen_today:
            self._empty_after_occ_steps += 1
            return (elapsed_h >= 6.0 and self._empty_after_occ_steps >= 2), 0.0

        self._empty_since_cm_steps += 1
        return (
            elapsed_h >= confirm_h and self._empty_since_cm_steps >= confirm_steps
        ), 0.0

    def update(self, s_obs: np.ndarray) -> ObserverV7State:
        """Assimilate current observation and return delay-compensated state.

        Args:
            s_obs: Sanitized normalized observation vector.

        Returns:
            Updated `ObserverV7State` ready for morning-lead and plant dispatch.
        """
        cont_hour, dow, cm_now, _cm_soon, raw_occ = self.p.decode_time(s_obs)
        # Snap cont_hour near 5-min grid to eliminate atan2(-1e-16, 1) wrap bugs
        slot_h = round(cont_hour * 12.0) / 12.0
        if abs(((cont_hour - slot_h + 12.0) % 24.0) - 12.0) < 1e-3:
            cont_hour = slot_h % 24.0
        h_to = float(self.p.hours_to_next_comfort(cont_hour, dow, cm_now))
        reading, q_max, temps_finite = self._read_zone_temps_and_qmax(s_obs)
        oats, t_out_mean = self._read_oats(s_obs)

        if (not self.has_floor_plan) and (not self._nofp_scaled) and self.n_zones > 0:
            est_a = np.clip(0.5 * DEFAULT_NOFP_AREA_M2 * q_max, 24.0, 260.0)
            if float(np.std(q_max)) > 0.05:
                self.area_m2 = est_a
            self._nofp_scaled = True

        self._update_climate_regime(t_out_mean, cont_hour)
        self._update_diurnal_oat(t_out_mean, cont_hour)

        t_hw_raw = (
            float(s_obs[self.p.obs_hws_temp_idx])
            if self.p.obs_hws_temp_idx is not None
            else 330.0
        )
        if self.p.obs_hws_temp_idx is not None and not (150.0 < t_hw_raw < 450.0):
            t_hw_obs = self.p.denorm(s_obs, self.p.obs_hws_temp_idx, 330.0)
        else:
            t_hw_obs = t_hw_raw
        if not math.isfinite(t_hw_obs) or not (250.0 <= t_hw_obs <= 365.0):
            t_hw_obs = 330.0

        self._update_plant_detector(t_hw_obs)

        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.mass_rate * (reading - self.mass)

        if self.seen is not None and len(self.applied) >= 2 and self.n_zones > 0:
            rec2 = self.applied[-2]
            tot_load = self._mode_load(rec2.cm_now)
            pred = self._step_model(self.seen, rec2, tot_load)
            err_raw = reading - pred
            err = np.clip(err_raw, -3.0, 3.0)
            nb_d = self.nb_kw * self.nb_deg if self.nb_mat is not None else 0.0
            tot_g = rec2.conductance + self.coupling + nb_d
            stiff = (1.0 + self.gain * tot_g) / np.maximum(self.gain, 1e-12)
            self.sigma_noise = 0.95 * self.sigma_noise + 0.05 * np.minimum(
                np.abs(err), 1.0
            )
            changed = len(self.applied) >= 3 and (
                self.applied[-3].cm_now != rec2.cm_now
            )
            g_lo_mult, g_hi_mult = self._gain_bounds()

            clean_osc_step = (
                (not changed)
                and (not self._prev_changed)
                and (not self._just_switched_regime)
                and temps_finite
            )
            if self.enable_osc_damper and clean_osc_step:
                osc_p2 = (
                    (err * self._err_prev1 < -0.25)
                    & (self._err_prev1 * self._err_prev2 < -0.25)
                    & (np.abs(err) > 0.60)
                )
                osc_p4 = (
                    (~osc_p2)
                    & (err * self._err_prev2 < -0.36)
                    & (np.minimum(np.abs(err), np.abs(self._err_prev2)) > 0.65)
                )
                osc_any = osc_p2 | osc_p4
            else:
                osc_p2 = np.zeros(self.n_zones, dtype=bool)
                osc_p4 = np.zeros(self.n_zones, dtype=bool)
                osc_any = np.zeros(self.n_zones, dtype=bool)

            # Track persistent lag-2 oscillation telemetry (D2 audit metric)
            if changed:
                self._lag2_alt_ring[:] = 0
                self._ring_pos = 0
            elif clean_osc_step and rec2.cm_now:
                lag2_big = (
                    (err * self._err_prev2 < 0.0)
                    & (np.abs(err) > 1.5)
                    & (np.abs(self._err_prev2) > 1.5)
                )
                self._lag2_alt_ring[self._ring_pos] = lag2_big.astype(np.int8)
                self._ring_pos = (self._ring_pos + 1) % 8
                if np.any(lag2_big & (np.sum(self._lag2_alt_ring, axis=0) >= 4)):
                    self.persistent_osc_events += 1
            else:
                self._lag2_alt_ring[self._ring_pos] = 0
                self._ring_pos = (self._ring_pos + 1) % 8

            if np.any(osc_p2):
                self.osc_p2_hits += int(np.sum(osc_p2))
            if np.any(osc_p4):
                self.osc_p4_hits += int(np.sum(osc_p4))

            if changed:
                if temps_finite:
                    sign = 1.0 if rec2.cm_now else -1.0
                    g_safe = (
                        np.maximum(self.gain, 0.70 * self.gain0)
                        if self.has_floor_plan
                        else self.gain
                    )
                    stiff_ms = (1.0 + g_safe * tot_g) / np.maximum(g_safe, 1e-12)
                    ms_ok = np.abs(err_raw) <= 2.0
                    ms_new = np.clip(
                        self.mode_step + 0.50 * sign * err * stiff_ms,
                        0.0,
                        40.0 * self.area_m2,
                    )
                    self.mode_step = np.where(ms_ok, ms_new, self.mode_step)
            elif temps_finite:
                load_clean = np.clip(
                    self.load + self.disturbance_rate * err * stiff,
                    -40_000.0,
                    40_000.0,
                )
                load_damped = np.clip(
                    0.50 * (self.load + self._load_ema) + 0.20 * err * stiff,
                    -40_000.0,
                    40_000.0,
                )
                self.load = np.where(osc_any, load_damped, load_clean)
                self._load_ema = np.where(
                    osc_any,
                    self._load_ema,
                    0.90 * self._load_ema + 0.10 * self.load,
                )

                if not self._just_switched_regime:
                    nb_in = (
                        self.nb_kw * (self.nb_mat @ self.seen)
                        if self.nb_mat is not None
                        else 0.0
                    )
                    drive = (
                        rec2.coil_w
                        + rec2.conductance * (rec2.supply_temp - pred)
                        + self.coupling * (rec2.mass_temp - pred)
                        + tot_load
                        + nb_in
                        - nb_d * pred
                    )
                    sens_k = (
                        self.gain * drive / np.maximum(1.0 + self.gain * tot_g, 1e-6)
                    )
                    e_g = np.clip(
                        err, -self.nlms_err_clip_k, self.nlms_err_clip_k
                    )
                    s_ref2 = self.nlms_s_ref_k * self.nlms_s_ref_k
                    dln_g = np.clip(
                        self.gain_rate * e_g * sens_k / (sens_k * sens_k + s_ref2),
                        -self.nlms_max_dln_g,
                        self.nlms_max_dln_g,
                    )
                    p4_mult = (
                        1.06 if self.has_floor_plan else self.nofp_osc_p4_mult
                    )
                    step_ln = np.where(
                        osc_p2,
                        math.log(0.94),
                        np.where(osc_p4, math.log(p4_mult), dln_g),
                    )
                    self.gain = np.clip(
                        self.gain * np.exp(step_ln),
                        g_lo_mult * self.gain0,
                        g_hi_mult * self.gain0,
                    )

                if (not self.has_floor_plan) and self.nofp_coupled_slab:
                    g_ratio = np.clip(
                        self.gain / np.maximum(self.gain0, 1e-12),
                        g_lo_mult,
                        g_hi_mult,
                    )
                    self._nofp_g_ratio_ema = (
                        0.95 * self._nofp_g_ratio_ema + 0.05 * g_ratio
                    )
                    self.coupling = self.coupling0 / np.clip(
                        self._nofp_g_ratio_ema, self.nofp_coup_floor, g_hi_mult
                    )

            g_rats = self.gain / np.maximum(self.gain0, 1e-12)
            self.min_gain_ratio = min(self.min_gain_ratio, float(np.min(g_rats)))
            self.max_gain_ratio = max(self.max_gain_ratio, float(np.max(g_rats)))
            self.max_abs_load_kw = max(
                self.max_abs_load_kw, float(np.max(np.abs(self.load))) / 1000.0
            )
            c_rats = self.coupling / np.maximum(self.coupling0, 1e-12)
            self.max_coupling_ratio = max(
                self.max_coupling_ratio, float(np.max(c_rats))
            )

            self._err_prev2 = self._err_prev1
            self._err_prev1 = err
            self._prev_changed = changed
            self._just_switched_regime = False

        self.seen = reading.copy()

        if self.applied and self.n_zones > 0:
            rec1 = self.applied[-1]
            t_now = self._step_model(reading, rec1, self._mode_load(rec1.cm_now))
            t_now = np.clip(t_now, reading - 6.0, reading + 6.0)
        else:
            t_now = reading.copy()

        t_mass_now = self.mass + self.mass_rate * (t_now - self.mass)
        is_empty, occ_est = self._update_empty_building(cont_hour, cm_now, raw_occ)

        return ObserverV7State(
            step=self.step,
            t_air_obs=reading,
            t_air_now=t_now,
            t_mass_now=t_mass_now,
            area_m2=self.area_m2.copy(),
            gain=self.gain.copy(),
            coupling=self.coupling.copy(),
            load_now=self._mode_load(cm_now),
            sigma_noise=self.sigma_noise.copy(),
            q_max=q_max,
            last_flow=self.last_flow.copy(),
            t_out_by_ahu=oats,
            t_out_mean=t_out_mean,
            t_out_ema_24h=float(
                self.t_out_ema_24h if self.t_out_ema_24h is not None else t_out_mean
            ),
            t_hw_obs=t_hw_obs,
            cont_hour=cont_hour,
            dow=dow,
            cm_now=cm_now,
            hours_to_start=h_to,
            is_warm_regime=self.is_warm_regime,
            is_ashp=self._is_ashp,
            is_empty_confirmed=is_empty,
            occ_count_est=occ_est,
            has_floor_plan=self.has_floor_plan,
        )

    def record_action(
        self,
        *,
        conductance: np.ndarray,
        supply_temp: np.ndarray,
        coil_w: np.ndarray,
        cm_now: bool,
        mass_temp: np.ndarray,
        hws_on: int,
        t_hw_cmd: float,
        t_hw_obs_at_cmd: float,
        dp_bar: float,
        max_reheat: float,
    ) -> None:
        """Record dispatched step action for exact delay compensation.

        Args:
            conductance: Delivered per-zone air thermal conductance (W/K).
            supply_temp: Per-zone AHU supply air temperatures (K).
            coil_w: Delivered per-zone reheat coil power (W).
            cm_now: Comfort mode flag at current step.
            mass_temp: Nowcast thermal memory temperatures (K).
            hws_on: Hot water system binary run command `{0, 1}`.
            t_hw_cmd: Commanded supply water temperature setpoint (K).
            t_hw_obs_at_cmd: Observed supply water temperature at command time (K).
            dp_bar: Commanded pump differential pressure (bar).
            max_reheat: Maximum commanded VAV reheat valve position in `[0, 1]`.
        """
        if self.step < 288 and float(np.sum(coil_w)) > 1.0:
            self._day1_reheat_seen = True
        self.applied.append(
            AppliedStepV7(
                conductance=conductance.copy(),
                supply_temp=supply_temp.copy(),
                coil_w=coil_w.copy(),
                cm_now=bool(cm_now),
                mass_temp=mass_temp.copy(),
                hws_on=int(hws_on),
                t_hw_cmd=float(t_hw_cmd),
                t_hw_obs_at_cmd=float(t_hw_obs_at_cmd),
                dp_bar=float(dp_bar),
                max_reheat=float(max_reheat),
            )
        )
        if len(self.applied) > 4:
            del self.applied[0]

        moving = conductance / AIR_RHO_CP
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.step += 1


def compute_delivered_coil(
    *,
    dp_bar: float,
    valve: np.ndarray,
    t_hw: float,
    supply_temp: np.ndarray,
    conductance: np.ndarray,
) -> np.ndarray:
    """Compute physically delivered VAV reheat coil heat transfer (W).

    Args:
        dp_bar: Hot-water differential pressure (bar).
        valve: Per-zone reheat valve positions in `[0, 1]`.
        t_hw: Observed supply water temperature (K).
        supply_temp: Per-zone AHU supply air temperature (K).
        conductance: Per-zone VAV air thermal conductance (W/K).

    Returns:
        Delivered reheat thermal power (W) per zone, clipped by both water
        capacity and `308.15 K` discharge air cap.
    """
    coil_wk = WATER_RHO_CP * VAV_REHEAT_KV_SI
    q_water = (
        coil_wk
        * math.sqrt(max(dp_bar, 0.0))
        * valve
        * np.maximum(t_hw - supply_temp, 0.0)
    )
    q_air_cap = conductance * np.maximum(MAX_DISCHARGE_AIR_K - supply_temp, 0.0)
    return np.minimum(q_water, q_air_cap)
