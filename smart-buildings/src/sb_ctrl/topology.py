"""Self-contained topology, normalization, schedule, and floor-plan parser.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`
so that policies using it run cleanly inside Kaggle's isolated inference container.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    from scipy import ndimage  # type: ignore
except ImportError:  # pragma: no cover
    ndimage = None  # type: ignore


def _numeric_suffix(name: str) -> int:
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else 0


def _pad_floor_plan_like_simulator(arr: np.ndarray) -> np.ndarray:
    """Pad exterior air (2.0) on edges touching walls (1.0), matching simulator."""
    out = np.asarray(arr)
    if np.any(out[0, :] == 1):
        out = np.concatenate([np.full((1, out.shape[1]), 2.0, dtype=out.dtype), out], axis=0)
    if np.any(out[:, 0] == 1):
        out = np.concatenate([np.full((out.shape[0], 1), 2.0, dtype=out.dtype), out], axis=1)
    if np.any(out[-1, :] == 1):
        out = np.concatenate([out, np.full((1, out.shape[1]), 2.0, dtype=out.dtype)], axis=0)
    if np.any(out[:, -1] == 1):
        out = np.concatenate([out, np.full((out.shape[0], 1), 2.0, dtype=out.dtype)], axis=1)
    return out


def _label_4conn_numpy(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy 4-connectivity component labeling in exact row-major scan order."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur_label = 0
    for r in range(h):
        for c in range(w):
            if mask[r, c] and labels[r, c] == 0:
                cur_label += 1
                labels[r, c] = cur_label
                q: deque[tuple[int, int]] = deque([(r, c)])
                while q:
                    cr, cc = q.popleft()
                    if cr > 0 and mask[cr - 1, cc] and labels[cr - 1, cc] == 0:
                        labels[cr - 1, cc] = cur_label
                        q.append((cr - 1, cc))
                    if cr + 1 < h and mask[cr + 1, cc] and labels[cr + 1, cc] == 0:
                        labels[cr + 1, cc] = cur_label
                        q.append((cr + 1, cc))
                    if cc > 0 and mask[cr, cc - 1] and labels[cr, cc - 1] == 0:
                        labels[cr, cc - 1] = cur_label
                        q.append((cr, cc - 1))
                    if cc + 1 < w and mask[cr, cc + 1] and labels[cr, cc + 1] == 0:
                        labels[cr, cc + 1] = cur_label
                        q.append((cr, cc + 1))
    return labels


def _dilate4_numpy(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Pure-NumPy 4-connectivity binary dilation."""
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            out
            | padded[:-2, 1:-1]
            | padded[2:, 1:-1]
            | padded[1:-1, :-2]
            | padded[1:-1, 2:]
        )
    return out


def extract_floor_plan_priors(
    floor_plan: np.ndarray | None,
    zone_map: np.ndarray | None,
    room_names: list[str],
) -> tuple[dict[str, float], dict[str, float], bool]:
    """Vectorized room area (m^2 proxy in CVs) & exterior-exposure extraction.

    Matches `building_utils.construct_building_data_types` 4-connectivity room numbering
    without importing `smart_buildings` and without Python pixel loops.
    Returns `(area_cvs_by_room, ext_exposure_by_room, matched_all)`.
    """
    uniform_area = {r: 1.0 for r in room_names}
    uniform_exp = {r: 0.0 for r in room_names}
    if floor_plan is None or zone_map is None:
        return uniform_area, uniform_exp, False

    fp = np.asarray(floor_plan)
    zm = np.asarray(zone_map)
    if fp.ndim != 2 or zm.ndim != 2 or fp.shape != zm.shape or 1 in fp.shape or 0 in fp.shape:
        return uniform_area, uniform_exp, False

    padded_fp = _pad_floor_plan_like_simulator(fp)
    padded_zm = _pad_floor_plan_like_simulator(zm)
    interior_mask = (padded_zm == 0).astype(np.uint8)

    if cv2 is not None:
        _, labels = cv2.connectedComponents(interior_mask, connectivity=4)
    elif ndimage is not None:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        labels, _ = ndimage.label(interior_mask, structure=struct)
    else:
        labels = _label_4conn_numpy(interior_mask != 0)

    labels = labels.astype(np.int32, copy=False)
    labels[padded_zm == 2] = 0

    max_label = int(labels.max())
    counts = np.bincount(labels.ravel(), minlength=max_label + 1)

    # Verify every requested room_N exists and has >0 CVs
    parsed_ids: dict[str, int] = {}
    for rname in room_names:
        m = re.fullmatch(r"room_(\d+)", rname)
        if not m:
            return uniform_area, uniform_exp, False
        rid = int(m.group(1))
        if rid <= 0 or rid >= len(counts) or counts[rid] <= 0:
            return uniform_area, uniform_exp, False
        parsed_ids[rname] = rid

    # Exterior shell + 2-CV wall thickness + exterior space matching simulator
    ext_space = padded_fp == 2
    if ndimage is not None:
        struct4 = ndimage.generate_binary_structure(2, 1)
        ext_shell = ndimage.binary_dilation(ext_space, structure=struct4) & ~ext_space
    else:
        ext_shell = _dilate4_numpy(ext_space, iterations=1) & ~ext_space

    # Enlarge exterior walls by distance <= 2.0 into interior walls (matching building.py)
    if cv2 is not None:
        dist = np.round(cv2.distanceTransform((1 - ext_shell.astype(np.uint8)), cv2.DIST_L2, 3), 2)
        ext_wall_expanded = (dist <= 2.0) & (padded_fp == 1)
    elif ndimage is not None:
        ext_wall_expanded = ndimage.binary_dilation(ext_shell, iterations=2) & (padded_fp == 1)
    else:
        ext_wall_expanded = _dilate4_numpy(ext_shell, iterations=2) & (padded_fp == 1)

    ext_boundary = ext_space | ext_shell | ext_wall_expanded
    if ndimage is not None:
        near_ext = ndimage.binary_dilation(ext_boundary, structure=struct4)
    else:
        near_ext = _dilate4_numpy(ext_boundary, iterations=1)

    exposed_labels = labels[near_ext]
    exp_counts = np.bincount(exposed_labels.ravel(), minlength=max_label + 1)

    areas: dict[str, float] = {}
    exposures: dict[str, float] = {}
    for rname, rid in parsed_ids.items():
        c = float(counts[rid])
        areas[rname] = c
        exposures[rname] = float(exp_counts[rid]) / c
    return areas, exposures, True


@dataclass(frozen=True)
class NormSpec:
    mean: float
    std: float


@dataclass(frozen=True)
class ActionRange:
    min_native: float
    max_native: float
    min_norm: float
    max_norm: float

    def to_normalized(self, native_value: float) -> float:
        denom = self.max_native - self.min_native
        if denom <= 0.0:
            return 0.0
        ratio = (native_value - self.min_native) / denom
        val = ratio * (self.max_norm - self.min_norm) + self.min_norm
        return float(np.clip(val, self.min_norm, self.max_norm))

    def to_native(self, norm_value: float) -> float:
        denom = self.max_norm - self.min_norm
        if denom <= 0.0:
            return self.min_native
        ratio = (norm_value - self.min_norm) / denom
        return float(ratio * (self.max_native - self.min_native) + self.min_native)


@dataclass
class ZoneSpec:
    room_id: str
    vav_id: str
    ahu_idx: int
    obs_temp_idx: int
    obs_heat_sp_idx: int | None
    obs_cool_sp_idx: int | None
    obs_damper_idx: int | None
    obs_reheat_idx: int | None
    obs_flow_sp_idx: int | None
    act_damper_idx: int | None
    act_reheat_idx: int | None
    area_cvs: float
    area_share_ahu: float
    ext_exposure: float


@dataclass
class AhuSpec:
    ahu_id: str
    ahu_idx: int
    act_temp_idx: int
    act_pressure_idx: int | None
    act_recirc_idx: int | None
    act_discrete_idx: int
    obs_oat_idx: int | None
    obs_sat_idx: int | None
    obs_sat_sp_idx: int | None
    obs_pressure_idx: int | None
    obs_flow_idx: int | None
    obs_recirc_idx: int | None
    obs_cool_req_idx: int | None
    obs_run_cmd_idx: int | None
    sat_range: ActionRange
    pressure_range: ActionRange
    recirc_range: ActionRange
    zones: list[ZoneSpec]


class BuildingTopologyParser:
    """Dynamic, zero-hardcoding topology & normalization parser built once per scenario."""

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        self.n_continuous = int(action_spec["continuous_action"].shape[0])
        self.n_discrete = int(action_spec["discrete_action"].shape[0])
        self.field_names = list(building_meta_data["observation_field_names"])
        self._field_to_idx = {name: i for i, name in enumerate(self.field_names)}

        self.temp_indices = [int(i) for i in building_meta_data["temp_indices"]]
        self.pressure_indices = [int(i) for i in building_meta_data["pressure_indices"]]
        self.water_indices = [int(i) for i in building_meta_data["water_indices"]]
        self.recirculation_indices = [int(i) for i in building_meta_data["recirculation_indices"]]
        self.zone_action_indices = dict(building_meta_data.get("zone_action_indices", {}))
        self.ahu_zone_assignments = dict(building_meta_data.get("ahu_zone_assignments", {}))

        self.num_ahus = len(self.temp_indices)
        self.morning_start_hour = int(building_meta_data.get("morning_start_hour", 6))
        self.evening_start_hour = int(building_meta_data.get("evening_start_hour", 19))
        cw = building_meta_data.get("comfort_temp_window", (294.0, 297.0))
        ew = building_meta_data.get("eco_temp_window", (289.0, 298.0))
        self.comfort_temp_window = (float(cw[0]), float(cw[1]))
        self.eco_temp_window = (float(ew[0]), float(ew[1]))
        self.num_floors = int(building_meta_data.get("num_floors", 1))

        # Exact per-measurement-name observation normalization table
        raw_obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        self._obs_norm_by_measurement: dict[str, NormSpec] = {}
        for key, vals in raw_obs_norm.items():
            std = float(vals.get("sample_std", math.sqrt(max(0.0, float(vals.get("sample_variance", 1.0))))))
            self._obs_norm_by_measurement[str(key)] = NormSpec(
                mean=float(vals.get("sample_mean", 0.0)),
                std=std if std > 0.0 else 1.0,
            )

        # Precompute norm spec per observation index in `obs`
        self._obs_norms: list[NormSpec] = [self._resolve_obs_norm(name) for name in self.field_names]

        # Action normalization metadata
        raw_act_norm = building_meta_data.get("action_normalization_metadata", {})
        self._act_ranges: dict[str, ActionRange] = {}
        for key, vals in raw_act_norm.items():
            self._act_ranges[str(key)] = ActionRange(
                min_native=float(vals["min_native_value"]),
                max_native=float(vals["max_native_value"]),
                min_norm=float(vals.get("min_normalized_value", -1.0)),
                max_norm=float(vals.get("max_normalized_value", 1.0)),
            )

        # Time & auxiliary indices
        self.hod_sin_idx = self._find_idx("hod_sin_000")
        self.hod_cos_idx = self._find_idx("hod_cos_000")
        self.dow_sin_idx = self._find_idx("dow_sin_000")
        self.dow_cos_idx = self._find_idx("dow_cos_000")
        self.comfort_now_idx = self._find_idx("comfort_mode_now")
        self.comfort_soon_idx = self._find_idx("comfort_mode_soon")
        self.num_occupants_idx = self._find_idx("num_occupants")

        # Floor plan geometry priors
        all_rooms = [r for rooms in self.ahu_zone_assignments.values() for r in rooms]
        area_map, exp_map, self.floor_plan_matched = extract_floor_plan_priors(
            building_meta_data.get("floor_plan"),
            building_meta_data.get("zone_map"),
            all_rooms,
        )

        # Build AHU and VAV specs
        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=_numeric_suffix)
        self.ahus: list[AhuSpec] = []
        self.zones: list[ZoneSpec] = []

        for k in range(min(self.num_ahus, len(ahu_ids))):
            ahu_id = ahu_ids[k]
            rooms = list(self.ahu_zone_assignments[ahu_id])
            total_ahu_area = sum(area_map.get(r, 1.0) for r in rooms) or 1.0
            zones_for_ahu: list[ZoneSpec] = []

            for room in rooms:
                vav_id = room.replace("room_", "VAV_")
                t_idx = self._find_idx(f"{vav_id}_zone_air_temperature_sensor")
                if t_idx is None:
                    continue
                act_map = self.zone_action_indices.get(vav_id, {})
                acvs = float(area_map.get(room, 1.0))
                zspec = ZoneSpec(
                    room_id=room,
                    vav_id=vav_id,
                    ahu_idx=k,
                    obs_temp_idx=t_idx,
                    obs_heat_sp_idx=self._find_idx(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"),
                    obs_cool_sp_idx=self._find_idx(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"),
                    obs_damper_idx=self._find_idx(f"{vav_id}_supply_air_damper_percentage_command"),
                    obs_reheat_idx=self._find_idx(f"{vav_id}_reheat_valve_percentage_command"),
                    obs_flow_sp_idx=self._find_idx(f"{vav_id}_supply_air_flowrate_setpoint"),
                    act_damper_idx=act_map.get("supply_air_damper_percentage_command"),
                    act_reheat_idx=act_map.get("reheat_valve_percentage_command"),
                    area_cvs=acvs,
                    area_share_ahu=acvs / total_ahu_area,
                    ext_exposure=float(exp_map.get(room, 0.0)),
                )
                zones_for_ahu.append(zspec)
                self.zones.append(zspec)

            p_idx = self.pressure_indices[k] if k < len(self.pressure_indices) else None
            r_idx = self.recirculation_indices[k] if k < len(self.recirculation_indices) else None
            self.ahus.append(
                AhuSpec(
                    ahu_id=ahu_id,
                    ahu_idx=k,
                    act_temp_idx=self.temp_indices[k],
                    act_pressure_idx=p_idx,
                    act_recirc_idx=r_idx,
                    act_discrete_idx=k,
                    obs_oat_idx=self._find_ahu_obs_idx(ahu_id, "outside_air_temperature_sensor"),
                    obs_sat_idx=self._find_ahu_obs_idx(ahu_id, "supply_air_temperature_sensor"),
                    obs_sat_sp_idx=self._find_ahu_obs_idx(ahu_id, "supply_air_temperature_setpoint"),
                    obs_pressure_idx=self._find_ahu_obs_idx(ahu_id, "supply_air_static_pressure_sensor"),
                    obs_flow_idx=self._find_ahu_obs_idx(ahu_id, "supply_air_flowrate_sensor"),
                    obs_recirc_idx=self._find_ahu_obs_idx(ahu_id, "recirculation_percentage_command"),
                    obs_cool_req_idx=self._find_ahu_obs_idx(ahu_id, "cooling_request_count"),
                    obs_run_cmd_idx=self._find_ahu_obs_idx(ahu_id, "supervisor_run_command"),
                    sat_range=self.get_action_range(f"{ahu_id}_supply_air_temperature_setpoint", (285.0, 305.0)),
                    pressure_range=self.get_action_range(f"{ahu_id}_supply_air_static_pressure_setpoint", (0.0, 2000.0)),
                    recirc_range=self.get_action_range(f"{ahu_id}_recirculation_percentage_command", (0.0, 1.0)),
                    zones=zones_for_ahu,
                )
            )

        # HWS indices & ranges
        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.num_ahus else None
        )
        self.water_discrete_idx = self.n_discrete - 1
        self.obs_hws_temp_idx = self._find_idx("hws_supply_water_temperature_sensor")
        self.obs_hws_temp_sp_idx = self._find_idx("hws_supply_water_temperature_setpoint")
        self.obs_hws_dp_idx = self._find_idx("hws_differential_pressure_sensor")
        self.obs_hws_heat_req_idx = self._find_idx("hws_heating_request_count")
        self.water_temp_range = self.get_action_range("supply_water_temperature_setpoint", (310.0, 350.0))
        self.water_dp_range = self.get_action_range("differential_pressure_setpoint", (0.0, 20.0))
        self.damper_range = self.get_action_range("supply_air_damper_percentage_command", (0.0, 1.0))
        self.reheat_range = self.get_action_range("reheat_valve_percentage_command", (0.0, 1.0))

    def _find_idx(self, field_name: str) -> int | None:
        return self._field_to_idx.get(field_name)

    def _find_ahu_obs_idx(self, ahu_id: str, measurement: str) -> int | None:
        for cand in (f"ahs_{ahu_id}_{measurement}", f"{ahu_id}_{measurement}"):
            if cand in self._field_to_idx:
                return self._field_to_idx[cand]
        return None

    def _resolve_obs_norm(self, field_name: str) -> NormSpec:
        """Match exact StandardScoreObservationNormalizer measurement-name lookup."""
        if field_name.startswith("VAV_"):
            parts = field_name.split("_", 2)
            meas = parts[2] if len(parts) == 3 else field_name
        elif field_name.startswith("ahs_"):
            meas = field_name[4:]
        elif field_name.startswith("hws_"):
            meas = field_name[4:]
        else:
            meas = field_name
        # Special case: observation_normalizer maps `supply_water_setpoint` not `supply_water_temperature_setpoint`
        if meas in self._obs_norm_by_measurement:
            return self._obs_norm_by_measurement[meas]
        # Fallback for single-AHU `ahu_<N>_<measurement>` names without `ahs_` prefix (m2)
        stripped = re.sub(r"^ahu_\d+_", "", meas)
        if stripped != meas and stripped in self._obs_norm_by_measurement:
            return self._obs_norm_by_measurement[stripped]
        return NormSpec(mean=0.0, std=1.0)

    def get_action_range(self, key: str, default_native: tuple[float, float]) -> ActionRange:
        if key in self._act_ranges:
            return self._act_ranges[key]
        # Fallback to suffix match
        for k, ar in self._act_ranges.items():
            if key.endswith(k):
                return ar
        return ActionRange(default_native[0], default_native[1], -1.0, 1.0)

    def sanitize_obs(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    def denorm(self, obs: np.ndarray, idx: int | None, default: float = 0.0) -> float:
        if idx is None:
            return default
        ns = self._obs_norms[idx]
        return float(obs[idx]) * ns.std + ns.mean

    def decode_time(self, obs: np.ndarray) -> tuple[float, int, bool, bool, float]:
        """Return `(continuous_hour [0,24), dow [0=Mon..6=Sun], comfort_now, comfort_soon, raw_num_occ)`."""
        if self.hod_sin_idx is not None and self.hod_cos_idx is not None:
            angle = math.atan2(float(obs[self.hod_sin_idx]), float(obs[self.hod_cos_idx]))
            if angle < 0.0:
                angle += 2.0 * math.pi
            cont_hour = (24.0 * angle / (2.0 * math.pi)) % 24.0
        else:
            cont_hour = 12.0

        if self.dow_sin_idx is not None and self.dow_cos_idx is not None:
            angle = math.atan2(float(obs[self.dow_sin_idx]), float(obs[self.dow_cos_idx]))
            if angle < 0.0:
                angle += 2.0 * math.pi
            dow = int(round(7.0 * angle / (2.0 * math.pi))) % 7
        else:
            dow = 0

        cm_now = bool(float(obs[self.comfort_now_idx]) >= 0.5) if self.comfort_now_idx is not None else (
            dow < 5 and self.morning_start_hour <= cont_hour < self.evening_start_hour
        )
        cm_soon = bool(float(obs[self.comfort_soon_idx]) >= 0.5) if self.comfort_soon_idx is not None else False
        num_occ_raw = self.denorm(obs, self.num_occupants_idx, default=0.0)
        return cont_hour, dow, cm_now, cm_soon, float(num_occ_raw)

    def hours_to_next_comfort(self, cont_hour: float, dow: int, comfort_now: bool) -> float:
        """Exact causal hours until next comfort-period start (0.0 if currently in comfort)."""
        if comfort_now:
            return 0.0
        ms = float(self.morning_start_hour)
        if dow < 5 and cont_hour < ms:
            return max(0.0, ms - cont_hour)
        # Advance to next weekday morning
        days_ahead = 1
        while (dow + days_ahead) % 7 >= 5:
            days_ahead += 1
        return float(days_ahead * 24.0 - cont_hour + ms)

    def zone_band(self, obs: np.ndarray, zone: ZoneSpec, fallback_lo: float, fallback_hi: float) -> tuple[float, float]:
        lo = self.denorm(obs, zone.obs_heat_sp_idx, fallback_lo)
        hi = self.denorm(obs, zone.obs_cool_sp_idx, fallback_hi)
        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
            return fallback_lo, fallback_hi
        return lo, hi
