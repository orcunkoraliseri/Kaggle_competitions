"""Empty-room detector used by V9 (`src/sb_ctrl_v9/`).

ADAPTED FILE. This is not original work of this repository.

Source:  fhjzwh, "Smart Buildings OptSplitV4 Public Exact 0.00916"
         https://www.kaggle.com/code/fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916
Base:    https://www.kaggle.com/code/zhk567/smart-buildings-fused-heat-balance-controller
Also credited by the source:
         https://www.kaggle.com/code/vitorhugobarbedo/round-2-v9
         https://www.kaggle.com/code/nmindui/smartbuildingbynmindui
         https://www.kaggle.com/datasets/mors1337/sb26-stop-heating

Licensed under the Apache License, Version 2.0. You may obtain a copy at
http://www.apache.org/licenses/LICENSE-2.0. Distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

CHANGES MADE TO THIS FILE (Apache-2.0 Section 4(b)), December 2026:
  1. Notebook cells 3 and 5 were joined into one importable module.
  2. This header was added.
  3. `SensorOptColdV4`, `SensorOptWarmV4`, and `ReleaseSensorV9` were added at
     the end. They run `OptSplitV4` with the source notebook's last-cell
     settings, override `_dispatch_core` to return its inert "off" plan so the
     discarded plant grid search is skipped, and expose `check_swallowed_error`
     so internally caught errors or router fallbacks are detected and logged.
No line of the source's occupancy-detection logic was changed. How V9 uses the
detector (as a silent bounded sensor) is described in `switched_mpc_v13.py`.
"""

from __future__ import annotations

# === Cell 3 ===

"""Fused Climate-Adaptive Heat-Balance Dispatch Controller for Smart Buildings (NeurIPS 2026).

Fuses the best algorithmic components of:
  - Climate-Split Controller (V10 + Round 2 V9 / H25c_ahu_cold_lead92_h19a)
  - Heat-Balance Dispatch + Probabilistic Thermal Occupancy Sensing (split weekday/Monday
    lead tuning with saturation anti-windup, fast scipy.ndimage floor-area extraction,
    and clean diagnostic/error handling)

Architecture:
1. BaseHeatBalancePolicy
   - Fast 4-connected room floor-area extraction via scipy.ndimage (pure-Python fallback).
   - Online per-zone heat-balance observer bridging the 1-step measurement delay.
   - Closed-form VAV damper & reheat optimization over a precomputed AHU operating grid.
   - Split weekday vs. post-weekend Monday self-tuning morning lead scales with
     saturation anti-windup and slack-aware decay.
   - End-of-shift (18:55) skip and gated free-cooling night flush.
   - Robust occupant count decoding (raw or /125 normalized) and guarded action execution
     with traceback diagnostics.

2. WarmCoolingPolicy (tropical & summer cooling regimes)
   - Asymmetric heating/cooling safety margins widened by model error.
   - Demand-following hot-water loop temperature (322 K light / 332 K active / 350 K boost).
   - 15-minute empty-building idle confirmation and asymmetric vacant release (-5 K / +3 K).
   - Dual-layer thermal occupancy sensing: deterministic innovation filter + whitened
     probabilistic posterior tracker with regime-aware thresholds and remaining-occupant
     elimination.
   - Upgraded with end-of-shift skip, gated night flush, fast zone labelling, and split
     weekday/Monday lead scales with anti-windup.

3. ColdMildPolicy (heating & mild/shoulder regimes; upgraded H25c_ahu_cold_lead92_h19a)
   - Tuned heat-balance model and lean hot-water loop constants (319.85 K active / 313.51 K idle).
   - Tight fixed comfort margin (0.06 K) and wide cold-weather lead envelope (up to 6 h).
   - Warning-free diurnal-cycle outside-air forecasting modulating morning pre-heat lead.
   - Per-AHU morning lead gating when 24h outside-air EMA is below 283.15 K.
   - Capacity-aware Student-t occupancy tracker with exact DP census conditioning (C >= 2),
     multi-occupant light-tail tuning (nu = 100), and cold-weather gating.
   - Upgraded with fast scipy.ndimage zone labelling, split weekday/Monday lead scales with
     saturation anti-windup, and slack-aware decay (0.92 normal / 0.90 high slack).

4. AdaptiveClimateSplitPolicy
   - Diurnal-aware step-0 outside-air threshold (24 C night/morning, 25 C shoulder, 26 C
     afternoon) to reduce boundary misclassifications on episode start.
   - 24-hour climate confirmation using full-day mean/min outside air and reheat usage; if
     the day-1 profile contradicts the initial pick, performs a single seamless warm
     handover at the next idle night step (transferring observer telemetry and day-0
     outside-air history).
   - Strict action validation with automatic fallback to WarmCoolingPolicy on any error.

Only supplied metadata and current/past observations are used. No pretrained weights,
no hidden simulator state reads, and no RNG reconstruction.
"""


import math
import re
import traceback
from typing import Any

import numpy as np

try:  # Fast connected-component labelling; pure-Python flood-fill below is the fallback
    from scipy import ndimage as _ndimage
except Exception:  # pragma: no cover
    _ndimage = None


def _natural(text: Any) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


class BaseHeatBalancePolicy:
    """Shared physics, observer, grid dispatch, night flush, EOS skip, and safety guard."""

    name = "base_heat_balance"

    # --- plant constants published in the simulator source ---
    AIR_WK = 1.2 * 1006.0                        # W/K per m3/s of air
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0   # W/K of water per unit valve at 1 bar
    DISCHARGE_LIMIT = 308.15                     # K, hottest air a VAV box may discharge
    DESIGN_PRESSURE = 2000.0                     # Pa at which a full damper gives rated flow
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

    # --- core thermal & control tuning (overridden by climate subclasses) ---
    ELECTRIC_WEIGHT = 1.9
    COMFORT_W_PER_K = 30000.0
    ZONE_J_PER_M2K = 3620.0
    MASS_W_PER_M2K = 8.0
    MASS_RATE = 0.022
    GAIN_STEP_W_PER_M2 = 8.0
    DISTURBANCE_RATE = 0.50
    GAIN_RATE = 0.04
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0
    SETBACK_PROTECT = False

    HOT_WATER_ACTIVE = 332.0
    HOT_WATER_IDLE = 310.0
    HOT_WATER_BOOST = 350.0
    HOT_WATER_LOW = None           # Optional lower loop target under light pump pressure
    HOT_WATER_LOW_PRESSURE = 6.0

    EMPTY_CONFIRM_HOURS = 0.25
    LEAD_BASE_HOURS = 0.20
    LEAD_HOURS_PER_K = 0.11
    LEAD_MIN_HOURS = 0.5
    LEAD_MAX_HOURS = 3.0
    RAMP_SLACK_STEPS = 3.0
    LATE_TOLERANCE_K = 0.25
    LEAD_DOWN_NORMAL = 0.96
    LEAD_DOWN_SLACK = 0.90
    LEAD_SLACK_K = 0.5

    # --- end-of-shift skip & gated night flush ---
    END_SKIP_STEPS = 1
    NIGHT_FLUSH_ENABLED = True
    FLUSH_DELTA = 2.0
    FLUSH_FLOOR = 2.0
    FLUSH_PRESSURE = 200.0
    FLUSH_WINDOW = 10.0
    FLUSH_COOL_MEMORY_STEPS = 288 * 4
    FLUSH_HEAT_MEMORY_STEPS = 288

    # --- operating-point grid ---
    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    # --- deterministic occupancy sensing ---
    OCC_ENABLED = True
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 8
    OCC_SIGNATURE_RANGE = (0.3, 3.0)
    OCC_RELEASE_COLD = 5.0
    OCC_RELEASE_WARM = 3.0
    COUNT_SCALES = (1.0, 125.0)

    def __init__(self, building_meta_data, action_spec=None):
        meta = building_meta_data
        self.meta = meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones])
        self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones])
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural)
        self.na = len(self.ahus)
        self.members = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col = []
        for a, ahu in enumerate(self.ahus):
            group = np.array(
                [
                    index_of[str(room).replace("room_", "VAV_")]
                    for room in assignments[ahu]
                    if str(room).replace("room_", "VAV_") in index_of
                ],
                dtype=int,
            )
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(
                self._find(f"ahs_{ahu}_outside_air_temperature_sensor", "outside_air_temperature_sensor")
            )
        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))

        # Precompute operating-point grid and static fan/pressure factors
        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
        self.grid_sqrt_p = np.sqrt(self.grid_p / self.DESIGN_PRESSURE)[:, None]
        self.grid_fan_factor = (
            np.maximum(self.grid_p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - self.grid_r) / self.AIR_WK
        )
        self.reset()

    def _find(self, exact, suffix):
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _floor_areas(self, zone_map):
        """Fast 4-connected room area extraction (m2) with pure-Python flood-fill fallback."""
        fallback = np.full(self.nz, 120.0)
        if zone_map is None:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            if _ndimage is not None:
                labelled, found_rooms = _ndimage.label(interior)
                sizes = np.bincount(labelled.ravel(), minlength=found_rooms + 1)[1:].tolist()
                return self._areas_from_sizes(sizes, fallback)
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            return self._areas_from_sizes(sizes, fallback)
        except Exception:
            return fallback

    def _areas_from_sizes(self, sizes, fallback):
        if len(sizes) != self.nz:
            return fallback
        out = fallback.copy()
        for i, zone in enumerate(self.zones):
            found = re.search(r"(\d+)$", zone)
            number = int(found.group(1)) - 1 if found else i
            if 0 <= number < len(sizes):
                out[i] = max(4.0, 0.04 * sizes[number])
        return out

    def reset(self):
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = self.gain0.copy()
        self.load = np.zeros(n)
        self.coupling = self.MASS_W_PER_M2K * self.area
        self.mass = None
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03)
        self.seen = None
        self.applied = []
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.boost_until = -1
        self.pressure_peak = 0.0

        # Split weekday [0] vs. post-weekend Monday [1] lead scales with anti-windup
        self.lead_scales = [1.0, 1.0]
        self.lead_class = 0
        self.lead_saturated = False
        self.morning_checked = True

        # Night-flush tracking
        self._wait = 99.0
        self._last_cool = -10 ** 9
        self._last_heat = -10 ** 9

        self.innovation = None
        self.sensitivity = None
        self.last_error = None
        self.last_action = None

        # Deterministic occupancy sensing
        self.count_1 = None
        self.count_2 = None
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples = []

        self.stats = {
            "departures_seen": 0,
            "departures_credited": 0,
            "released_zone_steps": 0,
            "ahu_on_steps": 0,
            "ahu_off_steps": 0,
            "shortfall_k": 0.0,
            "eos_steps": 0,
            "flush_steps": 0,
        }

    # ------------------------------------------------------------- decoding
    def _kelvin(self, value, key, default):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

    def _zone_temperatures(self, obs):
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _decode_count(self, obs):
        if self.count_col is None:
            return None
        raw = float(obs[self.count_col])
        for scale in self.COUNT_SCALES:
            v = raw * scale
            if np.isfinite(v) and v > -0.5 and abs(v - round(v)) <= 1e-6:
                return float(round(v))
        return None

    def _clock(self, obs):
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]]) % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour, day):
        if day is None:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _lead_class_for(self, hour, day):
        return 1 if (day == 0 and hour < self.day_start) or (day == 6 and hour >= self.day_start) else 0

    def _encode(self, key, value, low, high):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        value = np.clip(value, lo, hi)
        return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    # ------------------------------------------------------------- observer
    def _step_model(self, temperature, record, load):
        conductance, supply, coil = record[0], record[1], record[2]
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load)) / (
            1.0 + self.gain * (conductance + self.coupling)
        )

    def _mode_load(self, mode):
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading):
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            total = self._mode_load(record[3])
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
            self.gain = np.clip(
                self.gain
                + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )
        self.seen = reading.copy()

    # ----------------------------------------------------- deterministic occupancy
    def _capacity(self):
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _sense_deterministic(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = self._decode_count(obs)
        if count is None:
            self.sense_dead = True
            self.released[:] = False
            return
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))
        if self.innovation is None or self.sensitivity is None:
            return
        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]
        if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
            return
        people = surprise / float(np.median(self.samples))
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return
        credit = np.zeros(self.nz, dtype=int)
        for zone in range(self.nz):
            value = float(people[zone])
            if value >= self.OCC_ONE[0]:
                if value <= self.OCC_ONE[1]:
                    credit[zone] = 1
                elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                    credit[zone] = int(round(value))
                else:
                    return
            elif value > self.OCC_GRAY:
                return
        capacity = self._capacity()
        if int(credit.sum()) != moved or np.any(self.departures + credit > capacity):
            return
        self.departures += credit
        self.stats["departures_credited"] += moved
        self.released |= self.departures >= capacity

    def _update_morning_lead_scale(self, estimate):
        late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
        slack = float(np.min(np.minimum(estimate - self.comfort[0], self.comfort[1] - estimate)))
        scale = self.lead_scales[self.lead_class]
        if late > self.LATE_TOLERANCE_K:
            if not self.lead_saturated:
                scale *= 1.3
        else:
            scale *= self.LEAD_DOWN_SLACK if slack > self.LEAD_SLACK_K else self.LEAD_DOWN_NORMAL
        self.lead_scales[self.lead_class] = float(np.clip(scale, 0.5, 4.0))
        self.morning_checked = True

    def _apply_eos(self, low, high, now, engaged, hour):
        if self.END_SKIP_STEPS > 0 and now and ((self.day_end - hour) % 24.0) <= self.END_SKIP_STEPS / 12.0 + 1e-3:
            self.stats["eos_steps"] += 1
            idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
            return idle_low, idle_high, now, False
        return low, high, now, engaged

    def _dispatch_core(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {
            "run": 0,
            "pressure": 0.0,
            "setpoint": 305.0,
            "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR),
            "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside),
            "coil": np.zeros(group.size),
            "miss": float(miss_off.sum()),
        }
        if cost_off <= 0.0 or (not engaged and not self.SETBACK_PROTECT):
            return off
        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]
        full = (self.AIR_WK * max_flow[None, :]) * self.grid_sqrt_p
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0, np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))

        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = conductance.sum(axis=1)
        fan = air * self.grid_fan_factor
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1) + self.COMFORT_W_PER_K * miss.sum(axis=1)
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1,
            "pressure": float(p[best]),
            "setpoint": float(s[best]),
            "recirc": float(r[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best],
            "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best],
            "miss": float(miss[best].sum()),
        }

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = self._dispatch_core(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if engaged and plan["run"]:
            if float(np.sum(plan["coil"])) > 1.0:
                self._last_heat = self.k
            if float(np.max(temp)) > self.comfort[1] - 1.0:
                self._last_cool = self.k
        if not self.NIGHT_FLUSH_ENABLED or engaged or plan["run"]:
            return plan
        if self.k - self._last_cool > self.FLUSH_COOL_MEMORY_STEPS:
            return plan
        if self.k - self._last_heat <= self.FLUSH_HEAT_MEMORY_STEPS:
            return plan
        if not (0.0 < self._wait <= self.FLUSH_WINDOW):
            return plan
        warm = temp > self.comfort[0] + self.FLUSH_FLOOR
        if not warm.any() or outside > float(np.mean(temp[warm])) - self.FLUSH_DELTA:
            return plan
        p = self.FLUSH_PRESSURE
        damper = np.where(warm, 1.0, self.DAMPER_FLOOR)
        conductance = self.AIR_WK * max_flow * math.sqrt(p / self.DESIGN_PRESSURE) * damper
        self.stats["flush_steps"] += 1
        return {
            "run": 1,
            "pressure": p,
            "setpoint": 305.0,
            "recirc": 0.0,
            "damper": damper,
            "conductance": conductance,
            "supply": np.full(group.size, outside),
            "coil": np.zeros(group.size),
            "miss": 0.0,
        }

    def _sense_hook(self, obs):
        try:
            self._sense_deterministic(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

    def _targets(self, obs, estimate, hour, day):
        raise NotImplementedError

    def _water_target(self, pressure):
        if pressure > 9.0:
            self.boost_until = self.k + 36
        target = self.HOT_WATER_IDLE
        if self.heat_clock < 24:
            if self.HOT_WATER_LOW is not None:
                self.pressure_peak = max(pressure, 0.97 * self.pressure_peak)
                active = self.HOT_WATER_LOW if self.pressure_peak < self.HOT_WATER_LOW_PRESSURE else self.HOT_WATER_ACTIVE
            else:
                active = self.HOT_WATER_ACTIVE
            target = self.HOT_WATER_BOOST if self.k < self.boost_until else active
        return target

    def get_action(self, obs):
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self.last_error = traceback.format_exc()
            self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
            self.k += 1
            if self.last_action is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {
                "continuous_action": continuous,
                "discrete_action": np.ones(self.n_discrete, dtype=np.int32),
            }

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        self._sense_hook(obs)

        hour, day = self._clock(obs)
        self._wait = self._hours_to_start(hour, day)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True

        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)

        low, high, now, engaged = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag)
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())

        outside = np.array(
            [
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                for c in self.outside_col
            ]
        )
        water = (
            self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0)
            if self.water_col is not None
            else 330.0
        )
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(
                group,
                estimate[group],
                low[group],
                high[group],
                load[group],
                mass_now[group],
                float(outside[a]),
                water,
                max_flow[group],
                engaged,
            )
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(
                f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0
            )
            continuous[self.recirc_slot[a]] = self._encode(
                f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0
            )
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1
        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
        if self.water_slot:
            target = self._water_target(pressure)
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)

        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }

    def export_transfer_state(self):
        """Export climate-agnostic observer & occupancy telemetry for seamless warm handover."""
        return {
            "seen": None if self.seen is None else self.seen.copy(),
            "mass": None if self.mass is None else self.mass.copy(),
            "mode_step": self.mode_step.copy(),
            "last_flow": self.last_flow.copy(),
            "peak": float(self.peak),
            "samples": list(self.samples),
            "last_cool": int(self._last_cool),
            "last_heat": int(self._last_heat),
            "k": int(self.k),
        }

    def import_transfer_state(self, state):
        if state["seen"] is not None:
            self.seen = state["seen"].copy()
        if state["mass"] is not None:
            self.mass = state["mass"].copy()
        self.mode_step = state["mode_step"].copy()
        self.last_flow = state["last_flow"].copy()
        self.peak = state["peak"]
        self.samples = list(state["samples"])
        self._last_cool = state["last_cool"]
        self._last_heat = state["last_heat"]
        self.k = state["k"]

    def experiment_diagnostics(self):
        return {
            **{"occupancy_" + key: value for key, value in self.stats.items()},
            "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
            "occupancy_capacity": self._capacity(),
            "occupancy_lead_scale": self.lead_scales[0],
            "occupancy_lead_scale_monday": self.lead_scales[1],
        }


class WarmCoolingPolicy(BaseHeatBalancePolicy):
    """Upgraded V10 controller for warm/cooling seasons + EOS skip + gated night flush + split lead."""

    name = "warm_cooling_v10_fused"

    MARGIN_LOW = 0.01
    SIGMA_LOW = 1.0
    MARGIN_HIGH = 0.03
    SIGMA_HIGH = 1.5
    MAX_MARGIN = 0.50

    HOT_WATER_ACTIVE = 332.0
    HOT_WATER_IDLE = 310.0
    HOT_WATER_BOOST = 350.0
    HOT_WATER_LOW = 322.0
    HOT_WATER_LOW_PRESSURE = 6.0

    EMPTY_CONFIRM_HOURS = 0.25
    OCC_RELEASE_COLD = 5.0
    OCC_RELEASE_WARM = 3.0

    # --- whitened probabilistic occupancy tracker ---
    TRK_ENABLED = True
    TRK_SURE = 0.86
    TRK_CANDIDATE = 0.03
    TRK_SURE_COLD = 0.88
    TRK_CANDIDATE_COLD = 0.03
    TRK_HEATING_MEMORY_STEPS = 288
    TRK_SKIP_STEPS = 18
    TRK_OUTLIER = 0.5
    TRK_EPS_RATE = 0.05
    TRK_SIGMA_RATE = 0.06
    TRK_SIGMA_FLOOR = 0.06
    TRK_EPS_FLOOR = 0.003
    TRK_EVENT_SIGMA = 0.15
    TRK_EVENT_MISS = 0.05

    def reset(self):
        super().reset()
        n = self.nz
        self.t_prev = np.zeros(n)
        self.t_sigma = np.full(n, 0.15)
        self.t_eps = np.full(n, 0.02)
        self.t_samples = []
        self.t_c1 = None
        self.t_c2 = None
        self.t_fresh = True
        self.t_released = np.zeros(n, dtype=bool)
        self.t_dead = False

    @staticmethod
    def _bell(x, s):
        return np.exp(-0.5 * (x / s) ** 2) / (s * 2.5066282746)

    def _track(self, obs):
        n_z = self.nz
        self.t_released[:] = False
        if self.t_dead or self.count_col is None:
            return
        decoded = self._decode_count(obs)
        if decoded is None:
            self.t_dead = True
            return
        n = int(round(decoded))
        p1, p2 = self.t_c1, self.t_c2
        self.t_c2, self.t_c1 = p1, n
        if self.t_fresh:
            self.t_daysteps = 0
            self.t_arr_lo = np.zeros(n_z, dtype=int)
            self.t_dep_lo = np.zeros(n_z, dtype=int)
            self.t_dep_hi = np.zeros(n_z, dtype=int)
            self.t_leaving = False
            self.t_bad = False
            self.t_fresh = False
        cap = self._capacity()
        calibrated = len(self.t_samples) >= self.OCC_MIN_SAMPLES
        if self.t_leaving and not self.t_bad and calibrated:
            released = self.t_dep_lo >= cap
            remain_lo = np.maximum(self.t_arr_lo - np.minimum(self.t_dep_hi, cap), 0)
            if p1 is not None and n > 0 and n == p1 and int(remain_lo.sum()) == n:
                released = released | (remain_lo == 0)
            self.t_released = released
        if self.innovation is None or self.sensitivity is None:
            self.t_prev[:] = 0.0
            signal = None
        else:
            raw = self.innovation / (self.PERSON_W * self.sensitivity)
            level = raw - np.median(raw)
            for group in self.members:
                if group.size >= 4:
                    level[group] = raw[group] - np.median(raw[group])
            signal = level - (1.0 - self.DISTURBANCE_RATE) * self.t_prev
            self.t_prev = level
        if p1 is None:
            return
        if n == 0 and p1 == 0:
            self.t_fresh = True
            return
        if n > 0:
            self.t_daysteps += 1
        change = (p1 - p2) if p2 is not None else 0
        scale = float(np.median(self.t_samples)) if calibrated else 1.0

        def learn(mask):
            if signal is None or self.t_daysteps < self.TRK_SKIP_STEPS:
                return
            size = np.abs(signal) / scale
            spike = size > self.TRK_OUTLIER
            self.t_eps = np.where(mask, (1.0 - self.TRK_EPS_RATE) * self.t_eps + self.TRK_EPS_RATE * spike, self.t_eps)
            self.t_sigma = np.where(
                mask & ~spike,
                np.sqrt((1.0 - self.TRK_SIGMA_RATE) * self.t_sigma ** 2 + self.TRK_SIGMA_RATE * size ** 2),
                self.t_sigma,
            )

        if change == 0:
            if n > 0:
                learn(np.ones(n_z, dtype=bool))
            return
        moved = int(abs(change))
        if change > 0 and self.t_leaving:
            self.t_bad = True
        if change < 0:
            self.t_leaving = True
        if signal is None:
            if change < 0:
                self.t_dep_hi += moved
            return
        value = math.copysign(1.0, change) * signal
        if moved == 1 and n_z >= 3:
            order = np.argsort(value)
            best, second = float(value[order[-1]]), float(value[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(value)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.t_samples.append(best)
                if len(self.t_samples) > 400:
                    del self.t_samples[0]
        if len(self.t_samples) < self.OCC_MIN_SAMPLES:
            if change < 0:
                self.t_dep_hi += moved
            return
        value = value / float(np.median(self.t_samples))
        sigma = np.maximum(self.t_sigma, self.TRK_SIGMA_FLOOR)
        eps = np.clip(self.t_eps, self.TRK_EPS_FLOOR, 0.9)
        none = (1.0 - eps) * self._bell(value, sigma) + eps / 20.0
        wide = np.sqrt(sigma ** 2 + self.TRK_EVENT_SIGMA ** 2)
        one = (1.0 - self.TRK_EVENT_MISS) * ((1.0 - eps) * self._bell(value - 1.0, wide) + eps / 20.0) + self.TRK_EVENT_MISS * none
        two = (1.0 - eps) * self._bell(value - 2.0, wide) + eps / 20.0
        prior = np.maximum(cap - (self.t_arr_lo if change > 0 else self.t_dep_lo), 0).astype(float)
        if prior.sum() < moved:
            prior = np.ones(n_z)
        ratio = one / none
        weight = moved / prior.sum()
        post = np.zeros(n_z)
        for _ in range(30):
            post = weight * prior * ratio / (1.0 + weight * prior * ratio)
            total = float(post.sum())
            if abs(total - moved) < 1e-6:
                break
            weight *= moved / max(total, 1e-12)
        learn(post < 0.05)
        cold = self.heat_clock < self.TRK_HEATING_MEMORY_STEPS
        sure = post >= (self.TRK_SURE_COLD if cold else self.TRK_SURE)
        maybe = post > (self.TRK_CANDIDATE_COLD if cold else self.TRK_CANDIDATE)
        if int(sure.sum()) > moved or (moved >= 2 and np.any(sure & (two > one))):
            sure[:] = False
        credited = int(sure.sum())
        if change > 0:
            self.t_arr_lo += sure
        else:
            self.t_dep_lo += sure
            self.t_dep_hi += sure
            if credited < moved:
                self.t_dep_hi += (maybe & ~sure).astype(int) * (moved - credited)
            self.stats["tracker_credited"] = self.stats.get("tracker_credited", 0) + credited

    def _sense_hook(self, obs):
        super()._sense_hook(obs)
        try:
            if self.TRK_ENABLED:
                self._track(obs)
        except Exception:
            self.t_dead = True
            self.t_released[:] = False

    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = self._decode_count(obs)
        margin_low = np.clip(self.MARGIN_LOW + self.SIGMA_LOW * self.noise, self.MARGIN_LOW, self.MAX_MARGIN)
        margin_high = np.clip(self.MARGIN_HIGH + self.SIGMA_HIGH * self.noise, self.MARGIN_HIGH, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin_low
        comfort_high = self.comfort[1] - margin_high
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                self._update_morning_lead_scale(estimate)
            empty = count is not None and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            gone = np.zeros(self.nz, dtype=bool)
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving:
                gone = gone | self.released
            if self.OCC_ENABLED and self.TRK_ENABLED and not self.t_dead:
                gone = gone | self.t_released
            if gone.any():
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())
            return self._apply_eos(low, high, now, True, hour)

        wait = self._wait
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead_class = self._lead_class_for(hour, day)
        raw_lead = (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scales[lead_class]
        lead = float(np.clip(raw_lead, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            if self.morning_checked:
                self.lead_class = lead_class
                self.lead_saturated = False
            self.lead_saturated = self.lead_saturated or raw_lead >= self.LEAD_MAX_HOURS
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.RAMP_SLACK_STEPS)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
        return idle_low, idle_high, now, False

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "occupancy_tracker_signature": float(np.median(self.t_samples)) if self.t_samples else 0.0,
        }


class ColdMildPolicy(BaseHeatBalancePolicy):
    """Upgraded Round 2 V9 (H25c_ahu_cold_lead92_h19a) + fast zone labelling + split Monday lead."""

    name = "cold_mild_h25c_fused"

    # --- tuned physical & water constants (from H18vModelWater / H25c) ---
    DISTURBANCE_RATE = 0.8470960704817884
    MASS_W_PER_M2K = 12.469445627915878
    MASS_RATE = 0.025952373733113678
    ZONE_J_PER_M2K = 3892.270160151098
    GAIN_RATE = 0.043431718316063114
    GAIN_STEP_W_PER_M2 = 6.289992966766509

    HOT_WATER_ACTIVE = 319.85197276668424
    HOT_WATER_IDLE = 313.5136189691242
    HOT_WATER_BOOST = 350.0
    HOT_WATER_LOW = None

    BASE_MARGIN = 0.06
    MARGIN_SIGMA = 0.0
    MAX_MARGIN = 0.50

    EMPTY_CONFIRM_HOURS = 0.5
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_WARM = 10.0

    # --- cold-weather lead & diurnal forecast ---
    LEAD_BASE_HOURS = 0.0
    LEAD_HOURS_PER_K = 0.08
    LEAD_MIN_HOURS = 0.5
    LEAD_MAX_HOURS = 6.0
    LEAD_DOWN_NORMAL = 0.92
    LEAD_DOWN_SLACK = 0.90
    LEAD_AHU_GATE_K = 283.15

    FC_KAPPA = 0.04
    FC_MIN = 0.85
    FC_MAX = 1.20
    FC_DAYS = 4

    # --- Student-t + exact DP census occupancy tracker (H12g / H13b / H14 / H19a) ---
    GATE_K = 283.15
    EMA_STEPS = 288.0
    TRACK_THETA = 0.9
    TRACK_SIGMA = 0.5
    TRACK_NU = 10.0
    TRACK_MIN_SIGMA = 0.1
    TRACK_PRIOR_W = 2.0
    TRACK_ARR_SCALE = 2.5
    TRACK_ALPHA = 0.9
    TRACK_P_PRESENT = 0.906
    TRACK_ZONE_NOISE = 1.0
    TRACK_NOISE_RATE = 0.05
    TRACK_RATIO = 1000.0
    CENSUS_THETA = 0.99
    MULTI = (100.0, 0.99999, 1e7, 0.99999)

    def reset(self):
        super().reset()
        self._tout_ema = None
        self._use_tracker = True
        self._cap_known = None
        self._eg = None
        self._fc_buf = np.full((self.FC_DAYS, 288), np.nan)
        self._fc_slot = None
        self._track_maxc = 0.0
        self._track_zn = np.full(self.nz, 0.1)
        self._track_reset()

    def seed_outside_history(self, slot_temps, mean_24h):
        """Warm-start diurnal forecast buffer and 24h EMA after a day-1 router switch."""
        self._tout_ema = float(mean_24h)
        for slot, temp in slot_temps:
            if 0 <= slot < 288 and math.isfinite(temp):
                self._fc_buf[1, slot] = temp

    def _track_reset(self):
        maxc = self._track_maxc
        C = max(1, int(math.ceil(maxc / self.nz - 1e-9))) if maxc > 0 else 2
        self._track_C = C
        self._track_p = np.zeros((self.nz, C + 1))
        self._track_p[:, 0] = 1.0
        self._track_dmass = np.zeros(self.nz)

    @staticmethod
    def _track_loglik(x, sig, nu):
        return -0.5 * (nu + 1.0) * np.log1p((x / sig) ** 2 / nu)

    def _census_vacancy(self, N):
        p = self._track_p
        Z, K = p.shape
        L = Z * (K - 1) + 1
        pre = np.zeros((Z + 1, L))
        pre[0, 0] = 1.0
        for z in range(Z):
            pre[z + 1] = np.convolve(pre[z], p[z])[:L]
            pre[z + 1] /= max(pre[z + 1].sum(), 1e-300)
        suf = np.zeros((Z + 1, L))
        suf[Z, 0] = 1.0
        for z in range(Z - 1, -1, -1):
            suf[z] = np.convolve(suf[z + 1], p[z])[:L]
            suf[z] /= max(suf[z].sum(), 1e-300)
        N = int(round(N))
        v = np.zeros(Z)
        for z in range(Z):
            G = np.convolve(pre[z], suf[z + 1])[:L]
            num = np.array([p[z, i] * (G[N - i] if 0 <= N - i < L else 0.0) for i in range(K)])
            s = num.sum()
            v[z] = num[0] / s if s > 0 else p[z, 0]
        return v

    def _sense_tracker(self, obs, nu, theta, ratio, census_theta):
        if self.sense_dead or self.count_col is None:
            return
        count = self._decode_count(obs)
        if count is None:
            self.sense_dead = True
            self.released[:] = False
            return
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            if self.leaving or self.released.any() or self._track_p[:, 1:].sum() > 0:
                self._track_reset()
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if self.innovation is None or self.sensitivity is None:
            if change < 0.0:
                self.leaving = True
            return

        self._track_maxc = max(self._track_maxc, previous)
        C_new = max(1, int(math.ceil(self._track_maxc / self.nz - 1e-9)))
        if C_new > self._track_C:
            q = np.zeros((self.nz, C_new + 1))
            q[:, : self._track_C + 1] = self._track_p
            self._track_p, self._track_C = q, C_new
        C = self._track_C
        p = self._track_p
        n = np.arange(C + 1)
        s = 1.0 if change > 0 else -1.0
        sens = np.where(np.abs(self.sensitivity) > 1e-12, self.sensitivity, np.nan)
        raw = np.nan_to_num(s * self.innovation / (self.PERSON_W * sens), nan=0.0)
        x = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                x[group] = raw[group] - np.median(raw[group])
        sig = max(self.TRACK_MIN_SIGMA, 1.4826 * float(np.median(np.abs(x)))) * self.TRACK_SIGMA
        if s > 0:
            sig *= self.TRACK_ARR_SCALE
        sig = np.maximum(sig, self.TRACK_ZONE_NOISE * self._track_zn * self.TRACK_SIGMA)
        self._track_zn = (1.0 - self.TRACK_NOISE_RATE) * self._track_zn + self.TRACK_NOISE_RATE * np.minimum(np.abs(x), 3.0)

        if s < 0 and not self.leaving and self.TRACK_ALPHA < 1.0:
            pp = self.TRACK_P_PRESENT
            binom = np.array([math.comb(C, int(j)) * (pp ** j) * ((1.0 - pp) ** (C - j)) for j in n])
            p = self.TRACK_ALPHA * p + (1.0 - self.TRACK_ALPHA) * binom[None, :]
        if s < 0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))
        if not (s > 0 and self.leaving):
            for _ in range(int(round(abs(change)))):
                w = (p * n).sum(1) if s < 0 else (p * (C - n)).sum(1)
                if w.sum() <= 1e-9:
                    break
                ll = self._track_loglik(x - 1.0, sig, nu) - self._track_loglik(x, sig, nu)
                logq = self.TRACK_PRIOR_W * np.log(np.maximum(w, 1e-12)) + ll
                q = np.exp(logq - logq.max())
                q /= q.sum()
                moved_dist = p * (n if s < 0 else (C - n))
                moved_dist = moved_dist / np.maximum(moved_dist.sum(1, keepdims=True), 1e-12)
                shifted = np.zeros_like(p)
                if s < 0:
                    shifted[:, :-1] = moved_dist[:, 1:]
                else:
                    shifted[:, 1:] = moved_dist[:, :-1]
                p = (1.0 - q)[:, None] * p + q[:, None] * shifted
                x = x - q
                if s < 0:
                    self._track_dmass = self._track_dmass + q
            if s < 0:
                self.stats["departures_credited"] += int(round(-change))
        self._track_p = p

        if self.leaving and not self.day_off:
            before = self.released.copy()
            th = max(theta, ratio / (ratio + max(count, 1.0)))
            self.released |= (p[:, 0] >= th) & (self._track_dmass >= 0.5)
            new_rel = self.released & ~before
            if C >= 2 and new_rel.any():
                try:
                    v = self._census_vacancy(count)
                    c_th = max(census_theta, ratio / (ratio + max(count, 1.0)))
                    veto = new_rel & (v < c_th)
                    self.released[veto] = False
                    self.stats["census_veto"] = self.stats.get("census_veto", 0) + int(veto.sum())
                except Exception:
                    pass

    def _sense_hook(self, obs):
        try:
            day_turn = self.count_col is not None and not self.sense_dead and self.count_1 == 0.0
            if day_turn:
                if self.peak > 0.0:
                    self._cap_known = max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))
                self._use_tracker = (self._tout_ema if self._tout_ema is not None else 300.0) > self.GATE_K

            if not self._use_tracker:
                self._sense_deterministic(obs)
                return

            if self._cap_known is not None and self._cap_known >= 2 and self.MULTI is not None:
                nu, theta, ratio, census_theta = self.MULTI
                self.stats["h19_multi_steps"] = self.stats.get("h19_multi_steps", 0) + 1
            else:
                nu, theta, ratio, census_theta = self.TRACK_NU, self.TRACK_THETA, self.TRACK_RATIO, self.CENSUS_THETA
            self.stats["tracker_steps"] = self.stats.get("tracker_steps", 0) + 1
            self._sense_tracker(obs, nu, theta, ratio, census_theta)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

    def _fc_update(self, obs, hour):
        col = next((c for c in self.outside_col if c is not None), None)
        if col is None:
            return None
        t = self._kelvin(obs[col], "outside_air_temperature_sensor", float("nan"))
        if not math.isfinite(t):
            return None
        self._tout_ema = t if self._tout_ema is None else self._tout_ema + (t - self._tout_ema) / self.EMA_STEPS
        slot = int(round(hour * 12.0)) % 288
        if self._fc_slot is not None and slot < self._fc_slot - 144:
            self._fc_buf = np.roll(self._fc_buf, 1, axis=0)
            self._fc_buf[0] = np.nan
        self._fc_buf[0, slot] = t
        self._fc_slot = slot
        return t, slot

    def _fc_factor(self, t_now, slot, wait):
        past = self._fc_buf[1:]
        if not (0.0 < wait <= 12.0):
            return 1.0
        col_now = past[:, slot]
        valid_now = np.isfinite(col_now)
        if not valid_now.any():
            return 1.0
        base_now = float(np.mean(col_now[valid_now]))
        steps = [int(slot + 12 * h) % 288 for h in np.arange(1.0, wait + 1e-9, 1.0)] or [int(slot + 12 * wait) % 288]
        clim = []
        for s in steps:
            col_s = past[:, s]
            valid_s = np.isfinite(col_s)
            if not valid_s.any():
                return 1.0
            clim.append(float(np.mean(col_s[valid_s])))
        fc_mean = float(np.mean(np.asarray(clim) + (t_now - base_now)))
        return float(np.clip(1.0 + self.FC_KAPPA * (t_now - fc_mean), self.FC_MIN, self.FC_MAX))

    def _targets(self, obs, estimate, hour, day):
        self._eg = None
        got = self._fc_update(obs, hour)
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = self._decode_count(obs)
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                self._update_morning_lead_scale(estimate)
            empty = count is not None and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())
            return self._apply_eos(low, high, now, True, hour)

        wait = self._wait
        f = self._fc_factor(got[0], got[1], wait) if got is not None else 1.0
        if f != 1.0:
            self.stats["fc_steps"] = self.stats.get("fc_steps", 0) + 1
        lead_class = self._lead_class_for(hour, day)
        scale_eff = self.lead_scales[lead_class] * f

        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        raw_lead = (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * scale_eff
        lead = float(np.clip(raw_lead, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            if self.morning_checked:
                self.lead_class = lead_class
                self.lead_saturated = False
            self.lead_saturated = self.lead_saturated or raw_lead >= self.LEAD_MAX_HOURS
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.RAMP_SLACK_STEPS)
            low = np.minimum(
                np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low),
                comfort_low,
            )
            high = np.maximum(
                np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high),
                comfort_high,
            )
            # Per-AHU morning lead gating in cold weather (24h outside EMA < 283.15 K)
            if (self._tout_ema if self._tout_ema is not None else 300.0) < self.LEAD_AHU_GATE_K:
                self.stats["cold_lead_steps"] = self.stats.get("cold_lead_steps", 0) + 1
                eg = np.ones(self.nz, dtype=bool)
                for group in self.members:
                    if not group.size:
                        continue
                    g_gap = float(np.max(np.maximum(comfort_low[group] - estimate[group], estimate[group] - comfort_high[group])))
                    g_lead = float(
                        np.clip(
                            (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(g_gap, 0.0)) * scale_eff,
                            self.LEAD_MIN_HOURS,
                            self.LEAD_MAX_HOURS,
                        )
                    )
                    if wait > g_lead:
                        low[group] = self.comfort[0] - self.SETBACK_COLD
                        high[group] = self.comfort[1] + self.SETBACK_WARM
                        eg[group] = False
                self._eg = eg
                self.stats["idle_ahu_steps"] = self.stats.get("idle_ahu_steps", 0) + int(
                    sum(1 for g in self.members if g.size and not eg[g].any())
                )
            return low, high, now, True
        return idle_low, idle_high, now, False

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if self._eg is not None and group.size and not self._eg[group].any():
            engaged = False
        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)


class AdaptiveClimateSplitPolicy:
    """Climate-adaptive router pairing WarmCoolingPolicy and ColdMildPolicy."""

    SPLIT_K = 298.15              # 25.0 C nominal baseline
    NIGHT_SPLIT_K = 297.15        # 24.0 C when episode starts during night/early-morning trough
    AFTERNOON_SPLIT_K = 299.15    # 26.0 C when episode starts near afternoon peak
    CONFIRM_STEPS = 288           # 24 hours of 5-minute steps
    CONFIRM_MEAN_K = 297.65       # 24.5 C 24h mean threshold for cooling-dominated regime
    CONFIRM_MIN_K = 291.15        # 18.0 C 24h min floor (excludes large-swing mild/cold nights)
    MAX_SWITCH_WAIT = 576         # Switch by 48h at latest if no idle step occurs

    def __init__(self, building_meta_data, action_spec=None):
        self._meta, self._spec = building_meta_data, action_spec
        self._nc = int(building_meta_data["n_continuous_action"])
        self._nd = int(building_meta_data["n_discrete_action"])
        names = [str(n) for n in building_meta_data["observation_field_names"]]
        self._col = {n: i for i, n in enumerate(names)}
        self._out = [i for i, n in enumerate(names) if n.endswith("outside_air_temperature_sensor")]
        self._now_col = self._col.get("comfort_mode_now")
        self._norm = (building_meta_data.get("observation_normalization_metadata", {}) or {}).get(
            "outside_air_temperature_sensor", {}
        )
        self._inner = None
        self.chosen = None
        self.step_count = 0
        self._day1_temps: list[float] = []
        self._day1_slots: list[tuple[int, float]] = []
        self._day1_reheat = False
        self._confirmed = False
        self._pending_target = None

    def _outside(self, obs):
        vals = []
        for i in self._out:
            v = float(obs[i])
            if not 150.0 < v < 450.0:
                std = float(self._norm.get("sample_std", math.sqrt(float(self._norm.get("sample_variance", 1.0)))))
                v = v * std + float(self._norm.get("sample_mean", 0.0))
            if np.isfinite(v) and 150.0 < v < 450.0:
                vals.append(v)
        return float(np.mean(vals)) if vals else None

    def _hour(self, obs):
        if "hod_sin_000" in self._col and "hod_cos_000" in self._col:
            return (math.atan2(obs[self._col["hod_sin_000"]], obs[self._col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        return None

    def _step0_threshold(self, hour):
        if hour is None:
            return self.SPLIT_K
        if hour < 8.0 or hour >= 21.0:
            return self.NIGHT_SPLIT_K
        if 12.0 <= hour <= 18.0:
            return self.AFTERNOON_SPLIT_K
        return self.SPLIT_K

    def _valid(self, a):
        try:
            c = np.asarray(a["continuous_action"], dtype=np.float32).reshape(-1)
            d = np.asarray(a["discrete_action"], dtype=np.int32).reshape(-1)
        except Exception:
            return None
        if c.shape != (self._nc,) or d.shape != (self._nd,) or not np.all(np.isfinite(c)):
            return None
        return {
            "continuous_action": np.clip(c, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(d, 0, 1).astype(np.int32),
        }

    def _instantiate(self, target):
        cls = WarmCoolingPolicy if target == "warm_v10_fused" else ColdMildPolicy
        return cls(self._meta, self._spec)

    def _maybe_confirm_and_switch(self, obs, t_out, hour):
        if self._confirmed:
            return
        if self.step_count < self.CONFIRM_STEPS:
            if t_out is not None:
                self._day1_temps.append(t_out)
                if hour is not None:
                    self._day1_slots.append((int(round(hour * 12.0)) % 288, t_out))
            if self._inner is not None and getattr(self._inner, "heat_clock", 10 ** 6) == 0:
                self._day1_reheat = True
            return
        if self._pending_target is None:
            if len(self._day1_temps) < 48:
                self._confirmed = True
                return
            mean_24h = float(np.mean(self._day1_temps))
            min_24h = float(np.min(self._day1_temps))
            should_be_warm = (mean_24h >= self.CONFIRM_MEAN_K) and (min_24h >= self.CONFIRM_MIN_K) and (not self._day1_reheat)
            target = "warm_v10_fused" if should_be_warm else "cold_h25c_fused"
            if target == self.chosen:
                self._confirmed = True
                return
            self._pending_target = target

        now_flag = bool(obs[self._now_col] > 0.5) if self._now_col is not None else False
        if (not now_flag) or self.step_count >= self.MAX_SWITCH_WAIT:
            try:
                state = self._inner.export_transfer_state()
                new_inner = self._instantiate(self._pending_target)
                new_inner.import_transfer_state(state)
                if isinstance(new_inner, ColdMildPolicy) and self._day1_temps:
                    new_inner.seed_outside_history(self._day1_slots, float(np.mean(self._day1_temps)))
                self._inner = new_inner
                self.chosen = self._pending_target
            except Exception:
                pass
            self._confirmed = True
            self._pending_target = None

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        t_out = self._outside(obs)
        hour = self._hour(obs)
        if self._inner is None:
            thresh = self._step0_threshold(hour)
            warm = t_out is not None and t_out >= thresh
            self.chosen = "warm_v10_fused" if warm else "cold_h25c_fused"
            try:
                self._inner = self._instantiate(self.chosen)
            except Exception:
                self.chosen = "warm_v10_fused"
                self._inner = WarmCoolingPolicy(self._meta, self._spec)
        else:
            self._maybe_confirm_and_switch(obs, t_out, hour)

        action = None
        try:
            action = self._valid(self._inner.get_action(obs))
        except Exception:
            action = None
        if action is None and self.chosen != "warm_v10_fused":
            self.chosen = "warm_v10_fused"
            self._confirmed = True
            self._inner = WarmCoolingPolicy(self._meta, self._spec)
            action = self._valid(self._inner.get_action(obs))
        if action is None:
            action = {
                "continuous_action": np.zeros(self._nc, dtype=np.float32),
                "discrete_action": np.ones(self._nd, dtype=np.int32),
            }
        self.step_count += 1
        return action

    def experiment_diagnostics(self):
        base = self._inner.experiment_diagnostics() if self._inner is not None else {}
        return {**base, "router_chosen": self.chosen, "router_confirmed": self._confirmed}

# === Cell 5 ===

# =============================================================================
# Smart Buildings 2026 — OptSplitV4 (v4_clean_cold) Patch on zhk567 Base
# License: Apache-2.0 (honest, causal, zero-exploit; SETBACK_PROTECT = False)
# Base reference: zhk567/smart-buildings-fused-heat-balance-controller
# Additional references: vitorhugobarbedo/round-2-v9, nmindui/smartbuildingbynmindui,
#   mors1337/sb26-stop-heating (all Apache-2.0 on Kaggle)
# =============================================================================

# --- Part 1: Dispatch & exact electric weight (opt_v1) ---
"""Experimental HVAC policy suite for Smart Buildings Round 2.

Clean, Apache-2.0-attributed derivative of the Kaggle-public Round 2 fused
heat-balance controller (`zhk567/smart-buildings-fused-heat-balance-controller`,
built on `vitorhugobarbedo/round-2-v9` and `nmindui/smartbuildingbynmindui`).
100% honest, causal, zero-exploit, per-episode state only.
"""


import math
import numpy as np


# Exact published simulator electricity/carbon tariff constants (electricity_energy_cost.py)
_CARBON_E = (
    88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
    89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
    102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
    93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
)
_WD_PRICE = (16, 16, 16, 16, 16, 16, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 16, 16, 16, 16, 16)
_WE_PRICE = (16,) * 24
_GAS_CO2_PER_KWH = 53.12 / 293.07107  # kg/kWh


def exact_electric_weight(hour: float, day: int | None, gas_dollars_per_mmbtu: float = 7.72) -> float:
    h = int(math.floor(hour)) % 24
    is_wd = True if day is None else (day < 5)
    pe = (_WD_PRICE[h] if is_wd else _WE_PRICE[h]) / 100.0
    ce = _CARBON_E[h] / 1000.0
    pg = gas_dollars_per_mmbtu / 293.07107
    cg = _GAS_CO2_PER_KWH
    # Denominator per AHU: 80 kW elec, 205 kW gas; weights 0.2 cost, 0.2 carbon
    cost_den = pe * 80000.0 + pg * 205000.0
    carb_den = ce * 80000.0 + cg * 205000.0
    de = pe / cost_den + ce / carb_den
    dg = pg / cost_den + cg / carb_den
    return de / dg


class OptDispatchMixin:
    """Adds configurable return-air mode, intermittent AHU burst/coast, exact tariff weight,
    and boiler/margin/preheat tuning on top of BaseHeatBalancePolicy."""

    RETURN_AIR_MODE = "last_flow"     # "last_flow" | "area" | "fixed_point"
    BURST_HEAT_K = 0.0                # extra K above low when AHU runs in heating mode
    BURST_COOL_K = 0.0                # extra K below high when AHU runs in cooling mode
    BURST_MAX_P_HEAT = 2000.0         # cap AHU static pressure for burst (only if non-burst fits!)
    BURST_MAX_P_COOL = 2000.0
    BURST_GUARD_K = 0.15              # stay at least this far inside opposite comfort bound
    BURST_IN_PREHEAT = False          # whether to allow burst during morning preheat
    BURST_SOFT_W_HEAT = 0.0           # if >0, add soft target reward (W/K) instead of hard target
    BURST_SOFT_W_COOL = 0.0
    USE_EXACT_EW = False              # use hourly TOU+carbon dE/dG instead of 1.9
    PRESSURE_HEADROOM = 1.03          # pump differential pressure safety multiplier
    BOOST_STEPS = 36                  # boiler boost hold duration (5-min steps)
    BOOST_PRESSURE = 9.0
    SIZE_MARGIN_EXP = 0.0             # multiply margin by (median_area / area) ** exp
    RAMP_EXP = 1.0                    # >1 delays morning preheat ramp (just-in-time)
    FINE_GRID = False                 # denser static pressure & setpoint grid

    def _init_opt(self, params: dict):
        for k, v in params.items():
            attr = k.upper()
            if hasattr(self, attr):
                setattr(self, attr, v)
        if self.FINE_GRID:
            ps = np.array([200.0, 230.0, 270.0, 320.0, 390.0, 480.0, 600.0, 760.0, 960.0, 1220.0, 1560.0, 2000.0])
            ss = np.array([285.0, 286.0, 287.0, 288.5, 290.0, 291.5, 293.0, 294.5, 296.0, 298.0, 301.0, 305.0])
            rs = np.array([0.70, 0.55, 0.35, 0.15, 0.0])
            p, s, r = np.meshgrid(ps, ss, rs, indexing="ij")
            self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
            self.grid_sqrt_p = np.sqrt(self.grid_p / self.DESIGN_PRESSURE)[:, None]
            self.grid_fan_factor = (
                np.maximum(self.grid_p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - self.grid_r) / self.AIR_WK
            )
        self._cur_hour = 0.0
        self._cur_day = None
        self._cur_now = False
        self._cur_released = np.zeros(self.nz, dtype=bool)
        self._area_scale = (float(np.median(self.area)) / np.maximum(self.area, 1.0))

    def _water_target(self, pressure):
        if pressure > self.BOOST_PRESSURE:
            self.boost_until = self.k + int(self.BOOST_STEPS)
        target = self.HOT_WATER_IDLE
        if self.heat_clock < 24:
            if self.HOT_WATER_LOW is not None:
                self.pressure_peak = max(pressure, 0.97 * self.pressure_peak)
                active = self.HOT_WATER_LOW if self.pressure_peak < self.HOT_WATER_LOW_PRESSURE else self.HOT_WATER_ACTIVE
            else:
                active = self.HOT_WATER_ACTIVE
            target = self.HOT_WATER_BOOST if self.k < self.boost_until else active
        return target

    def _eval_grid(self, temp, low_req, high_req, low_tgt, high_tgt, gain, tie, pull,
                   outside, water, max_flow, back, ew, soft_h=0.0, soft_c=0.0):
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]
        full = (self.AIR_WK * max_flow[None, :]) * self.grid_sqrt_p
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)

        need_low = (low_tgt - temp) / gain + tie * low_tgt - pull
        need_high = (high_tgt - temp) / gain + tie * high_tgt - pull
        lo_t, hi_t = low_tgt[None, :], high_tgt[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        heat = least * (supply - lo_t) < nl
        span = np.maximum(hot - lo_t, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo_t + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo_t, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo_t - supply), 0.0, np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))

        cool = least * (supply - hi_t) > nh
        g_cool = np.where(
            supply < hi_t - 0.3,
            np.clip(-nh / np.maximum(hi_t - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss_req = np.maximum(low_req[None, :] - after, 0.0) + np.maximum(after - high_req[None, :], 0.0)
        air = conductance.sum(axis=1)
        fan = air * self.grid_fan_factor
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = ew * (fan + chiller) + coil.sum(axis=1) + self.COMFORT_W_PER_K * miss_req.sum(axis=1)
        if soft_h > 0.0:
            cost = cost + soft_h * np.maximum(lo_t - after, 0.0).sum(axis=1)
        if soft_c > 0.0:
            cost = cost + soft_c * np.maximum(after - hi_t, 0.0).sum(axis=1)
        return p, s, r, full, supply, conductance, coil, miss_req, cost

    def _dispatch_core(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {
            "run": 0,
            "pressure": 0.0,
            "setpoint": 305.0,
            "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR),
            "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside),
            "coil": np.zeros(group.size),
            "miss": float(miss_off.sum()),
        }
        if cost_off <= 0.0 or (not engaged and not self.SETBACK_PROTECT):
            return off

        if self.RETURN_AIR_MODE == "area":
            weights = self.area[group]
        else:
            weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))

        if self.USE_EXACT_EW:
            tout = getattr(self, "_tout_ema", None)
            if tout is None:
                tout = outside
            gas_p = 8.9 if tout < 280.0 else (6.9 if tout > 295.0 else 7.72)
            ew = exact_electric_weight(self._cur_hour, self._cur_day, gas_p)
        else:
            ew = self.ELECTRIC_WEIGHT

        # Optional intermittent burst targets (only when AHU is actually needed)
        low_tgt = low
        high_tgt = high
        soft_h = 0.0
        soft_c = 0.0
        max_p_burst = 2000.0
        use_burst = False
        if (self.BURST_HEAT_K > 0.0 or self.BURST_COOL_K > 0.0) and (self._cur_now or self.BURST_IN_PREHEAT):
            active = ~self._cur_released[group] if self._cur_now else np.ones(group.size, dtype=bool)
            need_h = (floating < low) & active
            need_c = (floating > high) & active
            if self._cur_now:
                rem_steps = max(0.0, ((self.day_end - self._cur_hour) % 24.0) * 12.0 - 1.0)
            else:
                rem_steps = 12.0
            if self.BURST_HEAT_K > 0.0 and need_h.any() and not need_c.any() and rem_steps >= 1.5 and outside < float(np.mean(temp)) - 2.0:
                drift_down = np.maximum(temp - floating, 0.02)
                cap_k = np.minimum(self.BURST_HEAT_K, drift_down * max(0.0, rem_steps - 1.0))
                if self._cur_now:
                    ceil_k = high - self.BURST_GUARD_K
                else:
                    ceil_k = np.minimum(self.comfort[1] - self.BURST_GUARD_K, self.comfort[0] + 0.06)
                low_tgt = np.where(active, np.minimum(ceil_k, np.maximum(low, np.minimum(ceil_k, low + cap_k))), low)
                max_p_burst = self.BURST_MAX_P_HEAT
                soft_h = self.BURST_SOFT_W_HEAT if self.BURST_SOFT_W_HEAT > 0.0 else self.COMFORT_W_PER_K
                use_burst = True
            elif self.BURST_COOL_K > 0.0 and need_c.any() and not need_h.any() and rem_steps >= 1.5 and outside > float(np.mean(temp)) - 0.5:
                drift_up = np.maximum(floating - temp, 0.02)
                cap_k = np.minimum(self.BURST_COOL_K, drift_up * max(0.0, rem_steps - 1.0))
                if self._cur_now:
                    floor_k = low + self.BURST_GUARD_K
                else:
                    floor_k = np.maximum(self.comfort[0] + self.BURST_GUARD_K, self.comfort[1] - 0.06)
                high_tgt = np.where(active, np.maximum(floor_k, np.minimum(high, np.maximum(floor_k, high - cap_k))), high)
                max_p_burst = self.BURST_MAX_P_COOL
                soft_c = self.BURST_SOFT_W_COOL if self.BURST_SOFT_W_COOL > 0.0 else self.COMFORT_W_PER_K
                use_burst = True

        p, s, r, full, supply, conductance, coil, miss_req, cost = self._eval_grid(
            temp, low, high, low_tgt, high_tgt, gain, tie, pull, outside, water, max_flow, back, ew,
            soft_h=soft_h, soft_c=soft_c,
        )
        if self.RETURN_AIR_MODE == "fixed_point":
            gsum = np.maximum(conductance.sum(axis=1), 1e-9)
            back1 = (conductance @ temp) / gsum
            p, s, r, full, supply, conductance, coil, miss_req, cost = self._eval_grid(
                temp, low, high, low_tgt, high_tgt, gain, tie, pull, outside, water, max_flow, back1, ew,
                soft_h=soft_h, soft_c=soft_c,
            )

        if use_burst and max_p_burst < 2000.0:
            # Prefer burst points at p <= max_p_burst when they satisfy low/high with zero extra miss
            ok_p = (p <= max_p_burst + 1e-6) & (miss_req.sum(axis=1) <= 1e-6)
            if ok_p.any():
                cost_masked = np.where(ok_p, cost, np.inf)
                best = int(np.argmin(cost_masked))
            else:
                # Fall back to exact non-burst full grid so we never miss comfort due to pressure cap
                p, s, r, full, supply, conductance, coil, miss_req, cost = self._eval_grid(
                    temp, low, high, low, high, gain, tie, pull, outside, water, max_flow, back, ew,
                )
                best = int(np.argmin(cost))
                use_burst = False
        else:
            best = int(np.argmin(cost))

        # Check pure energy+required-comfort cost vs off (don't reject burst because of soft target cost)
        if use_burst:
            air_b = float(conductance[best].sum())
            back_b = back if not isinstance(back, np.ndarray) else float(back[best])
            if self.RETURN_AIR_MODE == "fixed_point":
                back_b = float((conductance[best] @ temp) / max(air_b, 1e-9))
            mixed_b = float(r[best] * back_b + (1.0 - r[best]) * outside)
            fan_b = air_b * float(self.grid_fan_factor[best])
            chiller_b = air_b * max(mixed_b - float(supply[best, 0]), 0.0) / self.COOLING_COP
            real_miss = float(miss_req[best].sum())
            # Also allow burst if it strictly improves miss_req over off
            if real_miss >= float(miss_off.sum()) - 1e-9:
                return off
            # Compare against standard non-burst if burst is ridiculously expensive relative to cost_off? No, burst amortizes over future steps.
            # Guard: ensure burst didn't violate comfort worse than non-burst when burst_soft was high
            if real_miss > 1e-5:
                p2, s2, r2, full2, supply2, cond2, coil2, miss2, cost2 = self._eval_grid(
                    temp, low, high, low, high, gain, tie, pull, outside, water, max_flow, back, ew,
                )
                b2 = int(np.argmin(cost2))
                if float(miss2[b2].sum()) < real_miss - 1e-5:
                    p, s, r, full, supply, conductance, coil, miss_req, best = p2, s2, r2, full2, supply2, cond2, coil2, miss2, b2
                    if cost_off <= float(cost2[b2]):
                        return off
        else:
            if cost_off <= float(cost[best]):
                return off

        return {
            "run": 1,
            "pressure": float(p[best]),
            "setpoint": float(s[best]),
            "recirc": float(r[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best],
            "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best],
            "miss": float(miss_req[best].sum()),
        }


class OptWarmPolicy(OptDispatchMixin, WarmCoolingPolicy):
    def __init__(self, building_meta_data, action_spec=None, params=None):
        super().__init__(building_meta_data, action_spec)
        self._init_opt(params or {})

    def _targets(self, obs, estimate, hour, day):
        self._cur_hour, self._cur_day = hour, day
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self._cur_now = now
        if self.OCC_ENABLED and now:
            gone = np.zeros(self.nz, dtype=bool)
            if not self.sense_dead and not self.day_off and self.leaving:
                gone |= self.released
            if self.TRK_ENABLED and not self.t_dead:
                gone |= self.t_released
            self._cur_released = gone
        else:
            self._cur_released[:] = False
        return low, high, now, engaged


class OptColdPolicy(OptDispatchMixin, ColdMildPolicy):
    ENABLE_WHITENED_IN_COLD = False
    RELEASE_ALL_DAY_EMPTY = False

    def __init__(self, building_meta_data, action_spec=None, params=None):
        super().__init__(building_meta_data, action_spec)
        self._init_opt(params or {})
        self._area_scale = (float(np.median(self.area)) / np.maximum(self.area, 1.0))

    def _targets(self, obs, estimate, hour, day):
        self._cur_hour, self._cur_day = hour, day
        if self.RAMP_EXP != 1.0 or self.SIZE_MARGIN_EXP != 0.0:
            # Custom wrapper reusing parent logic cleanly
            self._eg = None
            got = self._fc_update(obs, hour)
            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            count = self._decode_count(obs)
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            if self.SIZE_MARGIN_EXP != 0.0:
                margin = np.clip(margin * (self._area_scale ** self.SIZE_MARGIN_EXP), 0.0, self.MAX_MARGIN)
            comfort_low = self.comfort[0] + margin
            comfort_high = self.comfort[1] - margin
            idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
            if now:
                elapsed = (hour - self.day_start) % 24.0
                if not self.morning_checked and elapsed < 0.5:
                    self._update_morning_lead_scale(estimate)
                empty = count is not None and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
                if empty:
                    self._cur_now = now
                    self._cur_released[:] = True
                    return idle_low, idle_high, now, False
                low, high = comfort_low.copy(), comfort_high.copy()
                if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                    gone = self.released
                    low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                    high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                    self.stats["released_zone_steps"] += int(gone.sum())
                    self._cur_released = gone.copy()
                else:
                    self._cur_released[:] = False
                self._cur_now = now
                return self._apply_eos(low, high, now, True, hour)
            wait = self._wait
            f = self._fc_factor(got[0], got[1], wait) if got is not None else 1.0
            lead_class = self._lead_class_for(hour, day)
            scale_eff = self.lead_scales[lead_class] * f
            gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
            raw_lead = (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * scale_eff
            lead = float(np.clip(raw_lead, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
            self._cur_now = False
            self._cur_released[:] = False
            if wait <= lead:
                if self.morning_checked:
                    self.lead_class = lead_class
                    self.lead_saturated = False
                self.lead_saturated = self.lead_saturated or raw_lead >= self.LEAD_MAX_HOURS
                self.morning_checked = False
                steps_left = max(1.0, wait * 12.0 - self.RAMP_SLACK_STEPS)
                # Delayed ramp: step fraction = 1 / steps_left^RAMP_EXP (RAMP_EXP>1 waits longer then ramps faster)
                # Wait: compute convex ramp from lead to 0 using frac = 1 - (steps_left - 1)/total
                frac = 1.0 / (steps_left ** self.RAMP_EXP)
                if steps_left <= 1.5:
                    frac = 1.0
                low = np.minimum(np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low), comfort_low)
                high = np.maximum(np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high), comfort_high)
                if (self._tout_ema if self._tout_ema is not None else 300.0) < self.LEAD_AHU_GATE_K:
                    eg = np.ones(self.nz, dtype=bool)
                    for group in self.members:
                        if not group.size:
                            continue
                        g_gap = float(np.max(np.maximum(comfort_low[group] - estimate[group], estimate[group] - comfort_high[group])))
                        g_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(g_gap, 0.0)) * scale_eff, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                        if wait > g_lead:
                            low[group] = self.comfort[0] - self.SETBACK_COLD
                            high[group] = self.comfort[1] + self.SETBACK_WARM
                            eg[group] = False
                    self._eg = eg
                return low, high, now, True
            return idle_low, idle_high, now, False

        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self._cur_now = now
        if self.OCC_ENABLED and now and not self.sense_dead and not self.day_off and self.leaving:
            self._cur_released = self.released.copy()
        else:
            self._cur_released[:] = False
        return low, high, now, engaged


class OptSplitPolicy(AdaptiveClimateSplitPolicy):
    PARAMS: dict = {}

    def __init__(self, building_meta_data, action_spec=None):
        self._opt_params = dict(self.PARAMS)
        super().__init__(building_meta_data, action_spec)

    def _instantiate(self, target):
        p = self._opt_params
        shared = {k: v for k, v in p.items() if not k.startswith(("warm_", "cold_"))}
        if target == "warm_v10_fused":
            sub = {**shared, **{k[5:]: v for k, v in p.items() if k.startswith("warm_")}}
            return OptWarmPolicy(self._meta, self._spec, sub)
        sub = {**shared, **{k[5:]: v for k, v in p.items() if k.startswith("cold_")}}
        return OptColdPolicy(self._meta, self._spec, sub)

# --- Part 2: Whitened Bayes & neighbor conduction physics (opt_v3) ---
"""Experimental HVAC policy suite v3 for Smart Buildings Round 2.

Clean, Apache-2.0-attributed derivative of the Kaggle-public Round 2 fused
heat-balance controllers (`zhk567/smart-buildings-fused-heat-balance-controller`,
`vitorhugobarbedo/round-2-v9`, `nmindui/smartbuildingbynmindui`, and physics
constants from `mors1337/sb26-stop-heating`).
100% honest, causal, zero-exploit, per-episode state only.

Key upgrades over ref_zhk / opt_v2:
1. Whitened Bayesian DP occupancy tracker active in BOTH Cold and Warm regimes
   (including below 283.15 K), with exact count synchronization (`p1` instead
   of `count`), simultaneous 2-person event handling, coil-swing noise
   inflation, weak `PERSON_W=70W` scale prior, binomial arrival-close blend,
   and exact Poisson-binomial DP census conditioning.
2. Tiered Bayesian-optimal release depth (deep 25/15 K for deterministic /
   ultra-certain empties, medium 10 K for very-high certainty, cliff-safe
   4.2 K strictly below the 5 K quadratic cliff for high certainty).
3. Optional vectorized inter-zone internal-wall conduction (`NB_KW`, from
   public `zone_map` in `building_meta_data`).
4. Optional cold-regime hot-water target, load-driven boiler reset, exact
   hourly TOU+carbon electric weight, per-AHU adaptive morning lead scale,
   and tighter comfort margins / night-flush / warm per-AHU lead gating.
"""


import math
import re
import numpy as np


PUMP_W = 3.0612       # W / (sum(valve) * dp^1.5)
TANK_UA = 6.25        # W / K boiler tank standing loss
P_PRESENT_DAY = 1.0 - (35.0 / 36.0) ** 84  # ~0.90619 (hours 6..12 inclusive, 84 steps)


def _build_neighbor_matrix(zone_map, zones) -> np.ndarray:
    """Fast vectorized shared internal wall length matrix (meters) from 20 cm zone_map."""
    nz = len(zones)
    A = np.zeros((nz, nz), dtype=np.float64)
    if zone_map is None or nz <= 1:
        return A
    try:
        from scipy import ndimage
        grid = np.asarray(zone_map)
        if grid.ndim != 2:
            return A
        lab, nl = ndimage.label(grid == 0)
        if nl != nz:
            return A
        lab = lab - 1  # -1 for walls, 0..nz-1 for rooms
        # For each wall cell, inspect the 4-neighborhood at distance 1 and 2 (axial/diagonal)
        pad = np.pad(lab, 2, constant_values=-1)
        R, C = lab.shape
        wy, wx = np.nonzero(lab < 0)
        if wy.size == 0:
            return A
        py, px = wy + 2, wx + 2
        # Check horizontal, vertical, and short diagonal spans across a 1-2 cell wall (<=40 cm)
        pairs = (
            (0, -1, 0, 1), (-1, 0, 1, 0),
            (0, -1, 0, 2), (0, -2, 0, 1), (0, -2, 0, 2),
            (-1, 0, 2, 0), (-2, 0, 1, 0), (-2, 0, 2, 0),
            (-1, -1, 1, 1), (-1, 1, 1, -1),
        )
        # Count distinct room pairs touching each wall cell (up to 4 rooms per corner)
        shifts = [(di, dj) for di in range(-2, 3) for dj in range(-2, 3) if 0 < abs(di) + abs(dj) <= 2]
        nbrs = np.stack([pad[py + di, px + dj] for di, dj in shifts], axis=1)  # (W, 12)
        nbrs.sort(axis=1)
        # Mask out duplicates and -1
        valid = nbrs >= 0
        # Keep only wall cells touching >= 2 distinct rooms
        first = np.where(valid, nbrs, 10**9).min(axis=1)
        last = np.where(valid, nbrs, -1).max(axis=1)
        multi = (last > first) & (first < nz)
        if not np.any(multi):
            return A
        sub = nbrs[multi]
        # Distinct pairs via vectorized unique-per-row (max 4 distinct values in a 5x5 diamond)
        for row in sub:
            u = np.unique(row[row >= 0])
            if u.size == 2:
                a, b = int(u[0]), int(u[1])
                A[a, b] += 1.0
                A[b, a] += 1.0
            elif u.size > 2:
                for i in range(u.size):
                    for j in range(i + 1, u.size):
                        a, b = int(u[i]), int(u[j])
                        A[a, b] += 1.0
                        A[b, a] += 1.0
        # Normalize 20 cm wall cell width / ~2-cell thickness -> meters of shared wall
        A *= 0.1
        perm = []
        for zone in zones:
            m = re.search(r"(\d+)$", str(zone))
            if not m:
                return np.zeros((nz, nz), dtype=np.float64)
            perm.append(int(m.group(1)) - 1)
        perm = np.asarray(perm, dtype=int)
        if perm.min() >= 0 and perm.max() < nz:
            A = A[np.ix_(perm, perm)]
        else:
            A[:] = 0.0
    except Exception:
        A[:] = 0.0
    return A


def _census_vacancy_fast(p: np.ndarray, N: int) -> np.ndarray:
    """Exact P(occ_z = 0 | sum_j occ_j = N) via prefix/suffix Poisson-binomial DP."""
    Z, K = p.shape
    N = int(round(N))
    if N <= 0:
        return np.ones(Z, dtype=np.float64)
    L = min(N + 1, Z * (K - 1) + 1)
    if N >= Z * (K - 1):
        # All zones must be at capacity K-1
        return np.zeros(Z, dtype=np.float64) if K > 1 else np.ones(Z, dtype=np.float64)
    pre = np.zeros((Z + 1, L), dtype=np.float64)
    pre[0, 0] = 1.0
    for z in range(Z):
        cur = pre[z]
        pz = p[z]
        nxt = cur * pz[0]
        if K >= 2:
            nxt[1:] += cur[:-1] * pz[1]
        if K >= 3:
            nxt[2:] += cur[:-2] * pz[2]
        for k in range(3, K):
            nxt[k:] += cur[:-k] * pz[k]
        s = nxt.sum()
        pre[z + 1] = nxt / s if s > 1e-300 else cur
    suf = np.zeros((Z + 1, L), dtype=np.float64)
    suf[Z, 0] = 1.0
    for z in range(Z - 1, -1, -1):
        cur = suf[z + 1]
        pz = p[z]
        nxt = cur * pz[0]
        if K >= 2:
            nxt[1:] += cur[:-1] * pz[1]
        if K >= 3:
            nxt[2:] += cur[:-2] * pz[2]
        for k in range(3, K):
            nxt[k:] += cur[:-k] * pz[k]
        s = nxt.sum()
        suf[z] = nxt / s if s > 1e-300 else cur
    v = np.zeros(Z, dtype=np.float64)
    # Only need G[N - i] for i in 0..K-1, i.e. dot products of length N-i+1 (O(N*K) instead of O(N^2)!)
    for z in range(Z):
        pr = pre[z]
        sf = suf[z + 1]
        tot = 0.0
        num0 = 0.0
        for i in range(K):
            rem = N - i
            if 0 <= rem < L:
                g = float(np.dot(pr[:rem + 1], sf[rem::-1]))
                term = float(p[z, i]) * g
                tot += term
                if i == 0:
                    num0 = term
        v[z] = num0 / tot if tot > 1e-300 else float(p[z, 0])
    return v


class WhitenedBayesMixin:
    """Whitened Bayesian occupancy tracker with exact Poisson-binomial DP census
    and tiered Bayesian-optimal release depths."""

    WB_ENABLED = True
    WB_PRIOR_SAMPLES = 3       # weak prior count at 1.0 (=70 W)
    WB_MIN_SAMPLES = 5         # total samples needed to activate (2 clean arrivals/departures)
    WB_SKIP_STEPS = 12         # quiet steps before updating sigma/eps
    WB_OUTLIER = 0.50
    WB_EPS_RATE = 0.05
    WB_SIGMA_RATE = 0.06
    WB_SIGMA_FLOOR = 0.06
    WB_EPS_FLOOR = 0.003
    WB_EVENT_SIGMA = 0.16
    WB_EVENT_MISS_ARR = 0.06   # heavy miss prob on arrival so missed arrival doesn't crush p[z,1..C]
    WB_EVENT_MISS_DEP = 0.03
    WB_ARR_SIGMA_MULT = 1.15   # slightly conservative on arrival noise
    WB_COIL_NOISE_PER_KW = 0.06  # extra sigma per kW of coil step change
    WB_COND_NOISE_PER_KWK = 0.12 # extra sigma per kW/K of conductance step change
    WB_BLEND_ALPHA = 0.92      # blend weight with Binom(C, 0.906) once when arrival window closes
    WB_BLEND_ALPHA_COLD = 0.88
    WB_ARR_END_HOUR = 13.0     # last arrival is at 12:55; safe from 13:00 (or 12.92 with 1-step lag)
    WB_INFER_C1_DAY1 = True    # infer C=1 on Day 1 at 13:00 if peak <= nz (nz >= 12)
    WB_USE_STRICT_DET = True   # also keep strict whitened dep_lo >= cap (post >= WB_STRICT_SURE)
    WB_STRICT_SURE = 0.96
    WB_STRICT_SURE_COLD = 0.99
    WB_STRICT_V_MIN = 0.98
    WB_STRICT_ALLOW_TWO = False

    # Tiered release thresholds: (v_min, p0_min, ratio_r, dT_cold, dT_warm)
    WB_T1_V = 0.9999
    WB_T1_P0 = 0.999
    WB_T1_RATIO = 5e5
    WB_T1_COLD = 25.0
    WB_T1_WARM = 15.0

    WB_T2_V = 0.999
    WB_T2_P0 = 0.995
    WB_T2_RATIO = 3e4
    WB_T2_COLD = 10.0
    WB_T2_WARM = 10.0

    WB_T3_V = 0.99
    WB_T3_P0 = 0.985
    WB_T3_RATIO = 3e3
    WB_T3_COLD = 4.2           # strictly < 5.0 K quadratic cliff!
    WB_T3_WARM = 4.5

    WB_DET_COLD = 25.0         # deterministic raw departures >= cap release depth
    WB_DET_WARM = 15.0

    WB_COLD_HEATING_MEM = 288
    WB_REQUIRE_DMASS_FOR_T12 = False  # require departure evidence for deep/med (except 0-arr census)

    def _wb_reset(self):
        n = self.nz
        self.wb_prev = np.zeros(n)
        self.wb_sigma = np.full(n, 0.16)
        self.wb_eps = np.full(n, 0.02)
        self.wb_samples = [1.0] * int(self.WB_PRIOR_SAMPLES)
        self.wb_c1 = None
        self.wb_c2 = None
        self.wb_fresh = True
        self.wb_dead = False
        self.wb_daysteps = 0
        self.wb_peak = 0.0
        self.wb_cap_known = None
        self.wb_rel_cold = np.zeros(n)
        self.wb_rel_warm = np.zeros(n)
        self._wb_reset_day()

    def _wb_reset_day(self):
        n = self.nz
        C = self.wb_cap_known if self.wb_cap_known is not None else max(2, int(math.ceil(self.wb_peak / max(1, n) - 1e-9)) if self.wb_peak > 0 else 2)
        self.wb_C = C
        self.wb_p = np.zeros((n, C + 1), dtype=np.float64)
        self.wb_p[:, 0] = 1.0
        self.wb_dmass = np.zeros(n, dtype=np.float64)
        self.wb_dep_lo = np.zeros(n, dtype=int)
        self.wb_leaving = False
        self.wb_blended = False
        self.wb_bad = False
        self.wb_daysteps = 0
        self.wb_day_peak = 0.0
        self.wb_rel_cold[:] = 0.0
        self.wb_rel_warm[:] = 0.0
        self.wb_v = np.zeros(n, dtype=np.float64)

    @staticmethod
    def _wbbell(x, s):
        return np.exp(-0.5 * (x / s) ** 2) / (s * 2.5066282746)

    def _wb_ensure_C(self, C_new: int):
        if C_new > self.wb_C:
            q = np.zeros((self.nz, C_new + 1), dtype=np.float64)
            q[:, :self.wb_C + 1] = self.wb_p
            self.wb_p = q
            self.wb_C = C_new
        elif C_new < self.wb_C and C_new >= 1:
            q = self.wb_p[:, :C_new + 1].copy()
            rs = q.sum(axis=1, keepdims=True)
            self.wb_p = np.where(rs > 1e-12, q / np.maximum(rs, 1e-12), 1.0 / (C_new + 1))
            self.wb_C = C_new

    def _wb_update(self, obs, hour: float):
        if not self.WB_ENABLED or self.wb_dead or self.count_col is None:
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return
        decoded = self._decode_count(obs)
        if decoded is None:
            self.wb_dead = True
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return
        n = int(round(decoded))
        p1, p2 = self.wb_c1, self.wb_c2
        self.wb_c2, self.wb_c1 = p1, n

        if self.wb_fresh:
            if self.wb_peak > 0.0:
                self.wb_cap_known = max(1, int(math.ceil(self.wb_peak / max(1, self.nz) - 1e-9)))
            self._wb_reset_day()
            self.wb_fresh = False

        # Compute whitened occupancy signal in person units (70 W)
        if self.innovation is None or self.sensitivity is None:
            self.wb_prev[:] = 0.0
            signal = None
        else:
            sens = np.where(np.abs(self.sensitivity) > 1e-12, self.sensitivity, np.nan)
            raw = np.nan_to_num(self.innovation / (self.PERSON_W * sens), nan=0.0)
            level = raw - np.median(raw)
            for group in self.members:
                if group.size >= 4:
                    level[group] = raw[group] - np.median(raw[group])
            mode_changed = len(self.applied) >= 3 and self.applied[-3][3] != self.applied[-2][3]
            signal = level if mode_changed else (level - (1.0 - self.DISTURBANCE_RATE) * self.wb_prev)
            self.wb_prev = level

        if p1 is None:
            return
        if n == 0 and p1 == 0:
            self.wb_fresh = True
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return
        if n > 0:
            self.wb_daysteps += 1
        self.wb_peak = max(self.wb_peak, float(p1), float(n))
        self.wb_day_peak = max(self.wb_day_peak, float(p1))

        # Infer C=1 on Day 1 once arrival window closes if peak <= nz (nz >= 12)
        if self.wb_cap_known is None:
            c_req = int(math.ceil(self.wb_peak / max(1, self.nz) - 1e-9))
            if c_req > self.wb_C:
                self._wb_ensure_C(c_req)
            elif self.WB_INFER_C1_DAY1 and hour >= self.WB_ARR_END_HOUR and self.nz >= 12 and self.wb_day_peak > 0 and self.wb_peak <= self.nz:
                self.wb_cap_known = 1
                self._wb_ensure_C(1)
        else:
            if self.wb_peak > self.wb_cap_known * self.nz + 1e-6:
                self.wb_cap_known = int(math.ceil(self.wb_peak / max(1, self.nz) - 1e-9))
                self._wb_ensure_C(self.wb_cap_known)

        change = (p1 - p2) if p2 is not None else 0
        calibrated = len(self.wb_samples) >= int(self.WB_MIN_SAMPLES)
        scale = float(np.median(self.wb_samples)) if calibrated else 1.0

        # Coil/conductance swing extra noise (transient error in 1-node model)
        swing_sig = np.zeros(self.nz, dtype=np.float64)
        if len(self.applied) >= 3 and (self.WB_COIL_NOISE_PER_KW > 0 or self.WB_COND_NOISE_PER_KWK > 0):
            r_cur = self.applied[-2]
            r_prv = self.applied[-3]
            d_coil_kw = np.abs(r_cur[2] - r_prv[2]) / 1000.0
            d_cond_kwk = np.abs(r_cur[0] - r_prv[0]) / 1000.0
            swing_sig = self.WB_COIL_NOISE_PER_KW * d_coil_kw + self.WB_COND_NOISE_PER_KWK * d_cond_kwk

        def learn(mask):
            if signal is None or self.wb_daysteps < self.WB_SKIP_STEPS or not calibrated:
                return
            size = np.abs(signal) / max(scale, 0.3)
            # Only update stationary noise on calm actuator steps
            calm = mask & (swing_sig < 0.10)
            spike = size > self.WB_OUTLIER
            self.wb_eps = np.where(calm, (1.0 - self.WB_EPS_RATE) * self.wb_eps + self.WB_EPS_RATE * spike, self.wb_eps)
            self.wb_sigma = np.where(
                calm & ~spike,
                np.sqrt((1.0 - self.WB_SIGMA_RATE) * self.wb_sigma ** 2 + self.WB_SIGMA_RATE * size ** 2),
                self.wb_sigma,
            )

        recompute_dp = False
        if change == 0:
            if n > 0:
                learn(np.ones(self.nz, dtype=bool))
        else:
            moved = int(abs(change))
            is_arr = change > 0
            if is_arr and (self.wb_leaving or hour >= self.WB_ARR_END_HOUR + 0.25):
                self.wb_bad = True
            if not is_arr:
                self.wb_leaving = True
                if not self.wb_blended:
                    self._wb_apply_close_blend()
            if signal is not None:
                value = (1.0 if is_arr else -1.0) * signal
                if moved == 1 and self.nz >= 3:
                    order = np.argsort(value)
                    best, second = float(value[order[-1]]), float(value[order[-2]])
                    spread = 1.4826 * float(np.median(np.abs(value)))
                    low_s, high_s = self.OCC_SIGNATURE_RANGE
                    if low_s < best < high_s and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                        self.wb_samples.append(best)
                        if len(self.wb_samples) > 400:
                            del self.wb_samples[0]
                if len(self.wb_samples) >= int(self.WB_MIN_SAMPLES):
                    calibrated = True
                    scale = float(np.median(self.wb_samples))
                    v_rem = value / max(scale, 0.3)
                    sig = np.sqrt(np.maximum(self.wb_sigma, self.WB_SIGMA_FLOOR) ** 2 + swing_sig ** 2)
                    if is_arr:
                        sig = sig * self.WB_ARR_SIGMA_MULT
                    eps = np.clip(self.wb_eps, self.WB_EPS_FLOOR, 0.9)
                    wide = np.sqrt(sig ** 2 + self.WB_EVENT_SIGMA ** 2)
                    miss = self.WB_EVENT_MISS_ARR if is_arr else self.WB_EVENT_MISS_DEP
                    C = self.wb_C
                    idx = np.arange(C + 1, dtype=np.float64)
                    p = self.wb_p
                    q_tot = np.zeros(self.nz, dtype=np.float64)
                    # Strict whitened dep_lo update (on departures, for moved == 1 or clean multi)
                    if not is_arr and self.WB_USE_STRICT_DET and not self.wb_bad:
                        self._wb_update_strict_dep(v_rem, sig, wide, eps, miss, moved)
                    rem = moved
                    while rem > 0:
                        w = (p * (C - idx)).sum(1) if is_arr else (p * idx).sum(1)
                        if w.sum() <= 1e-12:
                            # Fallback uniform prior if tracker got starved
                            w = np.ones(self.nz, dtype=np.float64)
                        none = (1.0 - eps) * self._wbbell(v_rem, sig) + eps / 20.0
                        one = (1.0 - miss) * ((1.0 - eps) * self._wbbell(v_rem - 1.0, wide) + eps / 20.0) + miss * none
                        if rem >= 2 and C >= 2:
                            two = (1.0 - miss) * ((1.0 - eps) * self._wbbell(v_rem - 2.0, wide) + eps / 20.0) + miss * none
                            # Can a zone absorb 2?
                            w2 = (p[:, 0] if is_arr else p[:, 2]) if C == 2 else (p * np.maximum((C - idx) - 1, 0) if is_arr else p * np.maximum(idx - 1, 0)).sum(1)
                            eff_one = np.where(w2 > 1e-4, np.maximum(one, two), one)
                        else:
                            eff_one = one
                        lr = np.log(np.maximum(eff_one, 1e-300)) - np.log(np.maximum(none, 1e-300))
                        logq = np.log(np.maximum(w, 1e-12)) + lr
                        q = np.exp(logq - logq.max())
                        q /= q.sum()
                        moved_dist = p * ((C - idx) if is_arr else idx)
                        ms = moved_dist.sum(1, keepdims=True)
                        moved_dist = np.where(ms > 1e-12, moved_dist / np.maximum(ms, 1e-12), p)
                        shifted = np.zeros_like(p)
                        if is_arr:
                            shifted[:, 1:] = moved_dist[:, :-1]
                        else:
                            shifted[:, :-1] = moved_dist[:, 1:]
                        p = (1.0 - q)[:, None] * p + q[:, None] * shifted
                        # Renormalize rows safely
                        p = np.maximum(p, 0.0)
                        p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
                        v_rem = v_rem - q
                        q_tot += q
                        if not is_arr:
                            self.wb_dmass += q
                        rem -= 1
                    self.wb_p = p
                    learn(q_tot < 0.05)
                    recompute_dp = True
                else:
                    # Before calibration, spread uniform arrival/departure mass softly
                    C = self.wb_C
                    idx = np.arange(C + 1, dtype=np.float64)
                    p = self.wb_p
                    for _ in range(moved):
                        w = (p * (C - idx)).sum(1) if is_arr else (p * idx).sum(1)
                        if w.sum() <= 1e-12:
                            break
                        q = w / w.sum()
                        moved_dist = p * ((C - idx) if is_arr else idx)
                        moved_dist /= np.maximum(moved_dist.sum(1, keepdims=True), 1e-12)
                        shifted = np.zeros_like(p)
                        if is_arr:
                            shifted[:, 1:] = moved_dist[:, :-1]
                        else:
                            shifted[:, :-1] = moved_dist[:, 1:]
                        p = (1.0 - q)[:, None] * p + q[:, None] * shifted
                    self.wb_p = p
                    recompute_dp = True

        # Arrival window close blend at 13:00 (even if no departure yet -> releases 0-arrival zones!)
        arr_closed = (hour >= self.WB_ARR_END_HOUR) or self.wb_leaving
        if arr_closed and not self.wb_blended:
            self._wb_apply_close_blend()
            recompute_dp = True

        if not arr_closed or self.wb_bad or not calibrated:
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return

        if recompute_dp:
            try:
                self.wb_v = _census_vacancy_fast(self.wb_p, p1)
            except Exception:
                self.wb_v = self.wb_p[:, 0].copy()

        v = self.wb_v
        p0 = self.wb_p[:, 0]
        N_ref = max(float(p1), 1.0)
        rel_c = np.zeros(self.nz, dtype=np.float64)
        rel_w = np.zeros(self.nz, dtype=np.float64)

        # Tier 3 (cliff-safe, < 5 K)
        if self.WB_T3_COLD > 0 or self.WB_T3_WARM > 0:
            th3 = max(self.WB_T3_V, self.WB_T3_RATIO / (self.WB_T3_RATIO + N_ref))
            m3 = (v >= th3) & (p0 >= self.WB_T3_P0)
            rel_c = np.where(m3, np.maximum(rel_c, self.WB_T3_COLD), rel_c)
            rel_w = np.where(m3, np.maximum(rel_w, self.WB_T3_WARM), rel_w)

        # Tier 2 (medium)
        if self.WB_T2_COLD > 0 or self.WB_T2_WARM > 0:
            th2 = max(self.WB_T2_V, self.WB_T2_RATIO / (self.WB_T2_RATIO + N_ref))
            m2 = (v >= th2) & (p0 >= self.WB_T2_P0)
            if self.WB_REQUIRE_DMASS_FOR_T12:
                m2 = m2 & ((self.wb_dmass >= 0.8) | (v >= 0.9999))
            rel_c = np.where(m2, np.maximum(rel_c, self.WB_T2_COLD), rel_c)
            rel_w = np.where(m2, np.maximum(rel_w, self.WB_T2_WARM), rel_w)

        # Tier 1 (deep)
        if self.WB_T1_COLD > 0 or self.WB_T1_WARM > 0:
            th1 = max(self.WB_T1_V, self.WB_T1_RATIO / (self.WB_T1_RATIO + N_ref))
            m1 = (v >= th1) & (p0 >= self.WB_T1_P0)
            if self.WB_REQUIRE_DMASS_FOR_T12:
                m1 = m1 & ((self.wb_dmass >= 0.9) | (v >= 0.99999))
            rel_c = np.where(m1, np.maximum(rel_c, self.WB_T1_COLD), rel_c)
            rel_w = np.where(m1, np.maximum(rel_w, self.WB_T1_WARM), rel_w)

        # Strict whitened dep_lo >= cap backstop
        if self.WB_USE_STRICT_DET and self.wb_leaving:
            cap_det = self.wb_C
            ms = (self.wb_dep_lo >= cap_det) & (v >= self.WB_STRICT_V_MIN)
            rel_c = np.where(ms, np.maximum(rel_c, self.WB_T1_COLD), rel_c)
            rel_w = np.where(ms, np.maximum(rel_w, self.WB_T1_WARM), rel_w)

        # Guard: never release all zones when building is still occupied
        if n > 0 and (np.all(rel_c > 0) or np.all(rel_w > 0)):
            keep = int(np.argmin(v))
            rel_c[keep] = 0.0
            rel_w[keep] = 0.0
        self.wb_rel_cold = rel_c
        self.wb_rel_warm = rel_w

    def _wb_apply_close_blend(self):
        self.wb_blended = True
        cold = self.heat_clock < self.WB_COLD_HEATING_MEM
        alpha = self.WB_BLEND_ALPHA_COLD if cold else self.WB_BLEND_ALPHA
        if alpha >= 1.0:
            return
        C = self.wb_C
        pp = P_PRESENT_DAY
        binom = np.array([math.comb(C, k) * (pp ** k) * ((1.0 - pp) ** (C - k)) for k in range(C + 1)], dtype=np.float64)
        self.wb_p = alpha * self.wb_p + (1.0 - alpha) * binom[None, :]
        self.wb_p /= np.maximum(self.wb_p.sum(1, keepdims=True), 1e-12)

    def _wb_update_strict_dep(self, value, sig, wide, eps, miss, moved):
        cap = self.wb_C
        prior = np.maximum(cap - self.wb_dep_lo, 0).astype(np.float64)
        if prior.sum() < moved:
            return
        none = (1.0 - eps) * self._wbbell(value, sig) + eps / 20.0
        one = (1.0 - miss) * ((1.0 - eps) * self._wbbell(value - 1.0, wide) + eps / 20.0) + miss * none
        two = (1.0 - miss) * ((1.0 - eps) * self._wbbell(value - 2.0, wide) + eps / 20.0) + miss * none
        ratio = one / np.maximum(none, 1e-300)
        w = moved / prior.sum()
        post = np.zeros(self.nz)
        for _ in range(25):
            pr = w * prior * ratio
            post = pr / (1.0 + pr)
            tot = float(post.sum())
            if abs(tot - moved) < 1e-6:
                break
            w *= moved / max(tot, 1e-12)
        cold = self.heat_clock < self.WB_COLD_HEATING_MEM
        thr = self.WB_STRICT_SURE_COLD if cold else self.WB_STRICT_SURE
        sure = post >= thr
        if moved >= 2 and np.any(sure & (two > one)):
            if self.WB_STRICT_ALLOW_TWO:
                can2 = (two > 15.0 * one) & (prior >= 2)
                if int(can2.sum()) * 2 + int((sure & ~can2).sum()) <= moved:
                    self.wb_dep_lo = np.minimum(cap, self.wb_dep_lo + sure.astype(int) + can2.astype(int))
        elif int(sure.sum()) <= moved:
            self.wb_dep_lo = np.minimum(cap, self.wb_dep_lo + sure.astype(int))


class OptPhysicsMixin(OptDispatchMixin):
    """Adds optional vectorized inter-zone neighbor conduction, cold-regime hot-water
    reset, and load-driven boiler reset."""

    USE_NEIGHBORS = False
    NB_KW = 3.0
    COLD_WATER_ACTIVE = None   # if set, use when _tout_ema < WATER_GATE_K
    COLD_WATER_IDLE = None
    WATER_GATE_K = 283.15
    USE_BOILER_RESET = False   # x* = (3 w_e c / (w_g UA))^(1/4)
    PER_AHU_LEAD_SCALE = False
    WARM_PER_AHU_LEAD = False
    USE_DET_ONLY_IN_COLD = True  # disable ColdMildPolicy's unwhitened _sense_tracker when WB_ENABLED

    def _init_v3(self, building_meta_data, params: dict):
        self._init_opt(params)
        if self.USE_NEIGHBORS:
            self._nb_A = _build_neighbor_matrix(building_meta_data.get("zone_map"), self.zones)
            self._nb_deg = self._nb_A.sum(axis=1)
        else:
            self._nb_A = None
            self._nb_deg = None
        self._boiler_c_ema = 0.0
        self._last_valve_sum = 0.0
        self._last_dp = 0.0
        self._last_water = 330.0
        self._last_supply_mean = 290.0
        self._ahu_lead_scales = np.ones((2, max(1, self.na)), dtype=np.float64)
        self._ahu_lead_sat = np.zeros(max(1, self.na), dtype=bool)
        self._wb_reset()

    def _step_model(self, temperature, record, load):
        if self._nb_A is None or not self.USE_NEIGHBORS:
            return super()._step_model(temperature, record, load)
        conductance, supply, coil = record[0], record[1], record[2]
        kw = self.NB_KW
        nb = kw * (self._nb_A @ temperature)
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load + nb)) / (
            1.0 + self.gain * (conductance + self.coupling + kw * self._nb_deg)
        )

    def _observe(self, reading):
        if self._nb_A is None or not self.USE_NEIGHBORS:
            return super()._observe(reading)
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            total = self._mode_load(record[3])
            kw = self.NB_KW
            kd = kw * self._nb_deg
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling + kd)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            nb = kw * (self._nb_A @ self.seen)
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total + nb - kd * predicted
            self.gain = np.clip(
                self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling + kd)) * drive / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )
        self.seen = reading.copy()

    def _water_target(self, pressure):
        if self.USE_BOILER_RESET:
            if pressure > self.BOOST_PRESSURE:
                self.boost_until = self.k + int(self.BOOST_STEPS)
            if self.heat_clock < 24:
                x = max(self._last_water - self._last_supply_mean, 5.0)
                p_pump = PUMP_W * self._last_valve_sum * (max(pressure, 0.0) ** 1.5)
                c = p_pump * (x ** 3)
                rate = (1.0 / 288.0) if c > self._boiler_c_ema else (1.0 / 36.0)
                self._boiler_c_ema += rate * (c - self._boiler_c_ema)
                ew = exact_electric_weight(self._cur_hour, self._cur_day) if self.USE_EXACT_EW else self.ELECTRIC_WEIGHT
                x_star = (3.0 * ew * self._boiler_c_ema / TANK_UA) ** 0.25 if self._boiler_c_ema > 0 else 0.0
                active = float(np.clip(self._last_supply_mean + x_star, 310.0, 350.0))
                return self.HOT_WATER_BOOST if self.k < self.boost_until else active
            self._boiler_c_ema *= (1.0 - 1.0 / 36.0)
            return self.HOT_WATER_IDLE
        if self.COLD_WATER_ACTIVE is not None:
            tout = getattr(self, "_tout_ema", 300.0)
            if tout is not None and tout < self.WATER_GATE_K:
                if pressure > self.BOOST_PRESSURE:
                    self.boost_until = self.k + int(self.BOOST_STEPS)
                if self.heat_clock < 24:
                    return self.HOT_WATER_BOOST if self.k < self.boost_until else float(self.COLD_WATER_ACTIVE)
                return float(self.COLD_WATER_IDLE) if self.COLD_WATER_IDLE is not None else self.HOT_WATER_IDLE
        return super()._water_target(pressure)


class OptColdV3(WhitenedBayesMixin, OptPhysicsMixin, ColdMildPolicy):
    def __init__(self, building_meta_data, action_spec=None, params=None):
        self._nb_A = None
        self._nb_deg = None
        self.WB_ENABLED = True
        self.WB_PRIOR_SAMPLES = 3
        super().__init__(building_meta_data, action_spec)
        self._init_v3(building_meta_data, params or {})

    def reset(self):
        super().reset()
        self._boiler_c_ema = 0.0
        self._last_valve_sum = 0.0
        self._ahu_lead_scales = np.ones((2, max(1, self.na)), dtype=np.float64)
        self._ahu_lead_sat = np.zeros(max(1, self.na), dtype=bool)
        if hasattr(self, "nz"):
            self._wb_reset()

    def _sense_hook(self, obs):
        if self.WB_ENABLED and self.USE_DET_ONLY_IN_COLD:
            try:
                self._sense_deterministic(obs)
            except Exception:
                self.sense_dead = True
                self.released[:] = False
        else:
            super()._sense_hook(obs)
        if self.WB_ENABLED:
            try:
                hour, _ = self._clock(obs)
                self._wb_update(obs, hour)
            except Exception:
                self.wb_dead = True
                self.wb_rel_cold[:] = 0.0
                self.wb_rel_warm[:] = 0.0

    def _update_morning_lead_scale(self, estimate):
        if not self.PER_AHU_LEAD_SCALE:
            return super()._update_morning_lead_scale(estimate)
        lc = self.lead_class
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            eg = estimate[group]
            late = float(np.max(np.maximum(self.comfort[0] - eg, eg - self.comfort[1])))
            slack = float(np.min(np.minimum(eg - self.comfort[0], self.comfort[1] - eg)))
            sc = self._ahu_lead_scales[lc, a]
            if late > self.LATE_TOLERANCE_K:
                if not self._ahu_lead_sat[a]:
                    sc *= 1.3
            else:
                sc *= self.LEAD_DOWN_SLACK if slack > self.LEAD_SLACK_K else self.LEAD_DOWN_NORMAL
            self._ahu_lead_scales[lc, a] = float(np.clip(sc, 0.5, 4.0))
        self.lead_scales[lc] = float(np.max(self._ahu_lead_scales[lc]))
        self.morning_checked = True

    def _targets(self, obs, estimate, hour, day):
        self._cur_hour, self._cur_day = hour, day
        if self.water_col is not None:
            self._last_water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0)
        if self.applied:
            self._last_supply_mean = float(np.mean(self.applied[-1][1]))
        # Use parent _targets (with RAMP_EXP / SIZE_MARGIN_EXP support if needed)
        self._eg = None
        got = self._fc_update(obs, hour)
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = self._decode_count(obs)
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        if self.SIZE_MARGIN_EXP != 0.0:
            margin = np.clip(margin * (self._area_scale ** self.SIZE_MARGIN_EXP), 0.0, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                self._update_morning_lead_scale(estimate)
            empty = count is not None and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED:
                det_gone = self.released if (not self.sense_dead and not self.day_off and self.leaving) else np.zeros(self.nz, dtype=bool)
                if self.WB_ENABLED and not self.wb_dead:
                    dc = self.wb_rel_cold.copy()
                    dw = self.wb_rel_warm.copy()
                    dc = np.where(det_gone, np.maximum(dc, self.WB_DET_COLD), dc)
                    dw = np.where(det_gone, np.maximum(dw, self.WB_DET_WARM), dw)
                    gone = (dc > 0.0) | (dw > 0.0)
                    if gone.any():
                        low = np.where(dc > 0.0, self.comfort[0] - dc, low)
                        high = np.where(dw > 0.0, self.comfort[1] + dw, high)
                        self.stats["released_zone_steps"] += int(gone.sum())
                elif det_gone.any():
                    low = np.where(det_gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                    high = np.where(det_gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                    self.stats["released_zone_steps"] += int(det_gone.sum())
            return self._apply_eos(low, high, now, True, hour)

        wait = self._wait
        f = self._fc_factor(got[0], got[1], wait) if got is not None else 1.0
        lead_class = self._lead_class_for(hour, day)
        scale_eff = self.lead_scales[lead_class] * f
        if self.PER_AHU_LEAD_SCALE:
            ahu_leads = np.zeros(self.na)
            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                g_gap = float(np.max(np.maximum(comfort_low[group] - estimate[group], estimate[group] - comfort_high[group])))
                raw_l = (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(g_gap, 0.0)) * self._ahu_lead_scales[lead_class, a] * f
                ahu_leads[a] = float(np.clip(raw_l, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
            max_lead = float(np.max(ahu_leads)) if self.na else 0.0
            if wait <= max_lead:
                if self.morning_checked:
                    self.lead_class = lead_class
                    self.lead_saturated = False
                    self._ahu_lead_sat[:] = False
                self.morning_checked = False
                steps_left = max(1.0, wait * 12.0 - self.RAMP_SLACK_STEPS)
                frac = 1.0 if steps_left <= 1.5 else (1.0 / (steps_left ** self.RAMP_EXP))
                low = np.minimum(np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low), comfort_low)
                high = np.maximum(np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high), comfort_high)
                eg = np.ones(self.nz, dtype=bool)
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    if ahu_leads[a] >= self.LEAD_MAX_HOURS - 1e-6:
                        self._ahu_lead_sat[a] = True
                    if wait > ahu_leads[a]:
                        low[group] = self.comfort[0] - self.SETBACK_COLD
                        high[group] = self.comfort[1] + self.SETBACK_WARM
                        eg[group] = False
                self._eg = eg
                return low, high, now, True
            return idle_low, idle_high, now, False

        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        raw_lead = (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * scale_eff
        lead = float(np.clip(raw_lead, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            if self.morning_checked:
                self.lead_class = lead_class
                self.lead_saturated = False
            self.lead_saturated = self.lead_saturated or raw_lead >= self.LEAD_MAX_HOURS
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.RAMP_SLACK_STEPS)
            frac = 1.0 if steps_left <= 1.5 else (1.0 / (steps_left ** self.RAMP_EXP))
            low = np.minimum(np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low), comfort_low)
            high = np.maximum(np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high), comfort_high)
            if (self._tout_ema if self._tout_ema is not None else 300.0) < self.LEAD_AHU_GATE_K:
                eg = np.ones(self.nz, dtype=bool)
                for group in self.members:
                    if not group.size:
                        continue
                    g_gap = float(np.max(np.maximum(comfort_low[group] - estimate[group], estimate[group] - comfort_high[group])))
                    g_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(g_gap, 0.0)) * scale_eff, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                    if wait > g_lead:
                        low[group] = self.comfort[0] - self.SETBACK_COLD
                        high[group] = self.comfort[1] + self.SETBACK_WARM
                        eg[group] = False
                self._eg = eg
            return low, high, now, True
        return idle_low, idle_high, now, False


class OptWarmV3(WhitenedBayesMixin, OptPhysicsMixin, WarmCoolingPolicy):
    def __init__(self, building_meta_data, action_spec=None, params=None):
        self._nb_A = None
        self._nb_deg = None
        self._eg = None
        self.WB_ENABLED = True
        self.WB_PRIOR_SAMPLES = 3
        super().__init__(building_meta_data, action_spec)
        self._init_v3(building_meta_data, params or {})

    def reset(self):
        super().reset()
        self._eg = None
        self._boiler_c_ema = 0.0
        self._last_valve_sum = 0.0
        self._ahu_lead_scales = np.ones((2, max(1, self.na)), dtype=np.float64)
        self._ahu_lead_sat = np.zeros(max(1, self.na), dtype=bool)
        if hasattr(self, "nz"):
            self._wb_reset()

    def _track(self, obs):
        if self.WB_ENABLED:
            hour, _ = self._clock(obs)
            self._wb_update(obs, hour)
        else:
            super()._track(obs)

    def _targets(self, obs, estimate, hour, day):
        self._cur_hour, self._cur_day = hour, day
        self._eg = None
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = self._decode_count(obs)
        margin_low = np.clip(self.MARGIN_LOW + self.SIGMA_LOW * self.noise, self.MARGIN_LOW, self.MAX_MARGIN)
        margin_high = np.clip(self.MARGIN_HIGH + self.SIGMA_HIGH * self.noise, self.MARGIN_HIGH, self.MAX_MARGIN)
        if self.SIZE_MARGIN_EXP != 0.0:
            sc = self._area_scale ** self.SIZE_MARGIN_EXP
            margin_low = np.clip(margin_low * sc, 0.0, self.MAX_MARGIN)
            margin_high = np.clip(margin_high * sc, 0.0, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin_low
        comfort_high = self.comfort[1] - margin_high
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                self._update_morning_lead_scale(estimate)
            empty = count is not None and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED:
                det_gone = self.released if (not self.sense_dead and not self.day_off and self.leaving) else np.zeros(self.nz, dtype=bool)
                if self.WB_ENABLED and not self.wb_dead:
                    dc = self.wb_rel_cold.copy()
                    dw = self.wb_rel_warm.copy()
                    dc = np.where(det_gone, np.maximum(dc, self.WB_DET_COLD), dc)
                    dw = np.where(det_gone, np.maximum(dw, self.WB_DET_WARM), dw)
                    gone = (dc > 0.0) | (dw > 0.0)
                    if gone.any():
                        low = np.where(dc > 0.0, self.comfort[0] - dc, low)
                        high = np.where(dw > 0.0, self.comfort[1] + dw, high)
                        self.stats["released_zone_steps"] += int(gone.sum())
                else:
                    gone = det_gone | (self.t_released if (self.TRK_ENABLED and not self.t_dead) else False)
                    if gone.any():
                        low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                        high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                        self.stats["released_zone_steps"] += int(gone.sum())
            return self._apply_eos(low, high, now, True, hour)

        wait = self._wait
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead_class = self._lead_class_for(hour, day)
        raw_lead = (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scales[lead_class]
        lead = float(np.clip(raw_lead, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            if self.morning_checked:
                self.lead_class = lead_class
                self.lead_saturated = False
            self.lead_saturated = self.lead_saturated or raw_lead >= self.LEAD_MAX_HOURS
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.RAMP_SLACK_STEPS)
            frac = 1.0 if steps_left <= 1.5 else (1.0 / (steps_left ** self.RAMP_EXP))
            low = np.minimum(np.where(estimate < comfort_low, estimate + (comfort_low - estimate) * frac, comfort_low), comfort_low)
            high = np.maximum(np.where(estimate > comfort_high, estimate - (estimate - comfort_high) * frac, comfort_high), comfort_high)
            if self.WARM_PER_AHU_LEAD:
                eg = np.ones(self.nz, dtype=bool)
                for group in self.members:
                    if not group.size:
                        continue
                    g_gap = float(np.max(np.maximum(comfort_low[group] - estimate[group], estimate[group] - comfort_high[group])))
                    g_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(g_gap, 0.0)) * self.lead_scales[lead_class], self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                    if wait > g_lead:
                        low[group] = self.comfort[0] - self.SETBACK_COLD
                        high[group] = self.comfort[1] + self.SETBACK_WARM
                        eg[group] = False
                self._eg = eg
            return low, high, now, True
        return idle_low, idle_high, now, False

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if self._eg is not None and group.size and not self._eg[group].any():
            engaged = False
        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)


class OptSplitV3(AdaptiveClimateSplitPolicy):
    PARAMS: dict = {}

    def __init__(self, building_meta_data, action_spec=None):
        self._opt_params = dict(self.PARAMS)
        super().__init__(building_meta_data, action_spec)

    def _instantiate(self, target):
        p = self._opt_params
        shared = {k: v for k, v in p.items() if not k.startswith(("warm_", "cold_"))}
        if target == "warm_v10_fused":
            sub = {**shared, **{k[5:]: v for k, v in p.items() if k.startswith("warm_")}}
            return OptWarmV3(self._meta, self._spec, sub)
        sub = {**shared, **{k[5:]: v for k, v in p.items() if k.startswith("cold_")}}
        return OptColdV3(self._meta, self._spec, sub)

# --- Part 3: Exact Poisson-binomial move posterior DP (opt_v4) ---
"""Experimental HVAC policy suite v4: Exact Poisson-Binomial Move DP Tracker.

Fixes the mean-field softmax bug on simultaneous multi-person events (moved >= 2,
which occur on >50% of arrival/departure steps) in ref_zhk / v9 / opt_v3 by
computing the exact joint marginal posterior M[z, d] = P(d_z = d | v_{1:Z}, sum d_j = moved)
and exact Bayes-rule update of p[z, 0..C] via prefix/suffix DP in O(Z * moved * C).

Also adds:
- Clean orthogonal physics/control knobs: cold-regime water, load-driven boiler
  reset (with _last_valve_sum updated), exact hourly TOU+carbon electric weight,
  return-air fixed-point, neighbor wall conduction, per-AHU lead gating, tighter
  margins, and night-flush tuning.
"""


import math
import numpy as np



def _move_posterior_dp(L: np.ndarray, moved: int) -> np.ndarray:
    """Exact marginal posterior M[z, d] = P(d_z = d | sum_j d_j = moved)
    given unnormalized per-zone likelihoods L[z, d] for d = 0..Dmax.
    Uses log-free normalized prefix/suffix DP in O(Z * moved * Dmax).
    """
    Z, D = L.shape
    m = int(round(moved))
    if m <= 0:
        M = np.zeros_like(L)
        M[:, 0] = 1.0
        return M
    if m > Z * (D - 1):
        M = np.zeros_like(L)
        M[:, -1] = 1.0
        return M
    # Normalize each row by its max to prevent overflow/underflow
    row_max = np.maximum(L.max(axis=1, keepdims=True), 1e-300)
    Ln = L / row_max
    Lm = m + 1
    pre = np.zeros((Z + 1, Lm), dtype=np.float64)
    pre[0, 0] = 1.0
    for z in range(Z):
        cur = pre[z]
        lz = Ln[z]
        nxt = cur * lz[0]
        if D >= 2 and Lm >= 2:
            nxt[1:] += cur[:-1] * lz[1]
        if D >= 3 and Lm >= 3:
            nxt[2:] += cur[:-2] * lz[2]
        for d in range(3, min(D, Lm)):
            nxt[d:] += cur[:-d] * lz[d]
        s = nxt.sum()
        pre[z + 1] = nxt / s if s > 1e-300 else cur
    suf = np.zeros((Z + 1, Lm), dtype=np.float64)
    suf[Z, 0] = 1.0
    for z in range(Z - 1, -1, -1):
        cur = suf[z + 1]
        lz = Ln[z]
        nxt = cur * lz[0]
        if D >= 2 and Lm >= 2:
            nxt[1:] += cur[:-1] * lz[1]
        if D >= 3 and Lm >= 3:
            nxt[2:] += cur[:-2] * lz[2]
        for d in range(3, min(D, Lm)):
            nxt[d:] += cur[:-d] * lz[d]
        s = nxt.sum()
        suf[z] = nxt / s if s > 1e-300 else cur
    M = np.zeros((Z, D), dtype=np.float64)
    d_cap = min(D, Lm)
    for z in range(Z):
        pr = pre[z]
        sf = suf[z + 1]
        lz = Ln[z]
        tot = 0.0
        for d in range(d_cap):
            rem = m - d
            g = float(np.dot(pr[:rem + 1], sf[rem::-1]))
            val = float(lz[d]) * g
            M[z, d] = val
            tot += val
        if tot > 1e-300:
            M[z] /= tot
        else:
            M[z, 0] = 1.0
    return M


class ExactDPMixin:
    """Replaces _wb_update's sequential softmax loop with exact Poisson-binomial
    move DP over d in 0..C and exact Bayes-rule update of p[z, 0..C]."""

    WB_EXACT_DP = True
    WB_EVENT_MISS_ARR = 0.02
    WB_EVENT_MISS_DEP = 0.015
    WB_ARR_SIGMA_MULT = 1.05
    WB_BLEND_ALPHA = 0.999
    WB_BLEND_ALPHA_COLD = 0.995
    WB_ARR_END_HOUR = 13.06
    WB_PRIOR_SAMPLES = 3
    WB_MIN_SAMPLES = 5
    WB_COIL_NOISE_PER_KW = 0.05
    WB_COND_NOISE_PER_KWK = 0.10
    WB_USE_STRICT_DET = False     # pure exact DP + raw deterministic backstop (no heuristic override!)
    WB_OUTLIER_WIDTH = 20.0       # fallback if WB_OUTLIER_SIGMA <= 0
    WB_OUTLIER_SIGMA = 1.5        # Gaussian outlier background (avoids 5x over-credit on spiky zones)
    WB_REQUIRE_DMASS = True       # require departure evidence before releasing (except ultra-clean C=1)
    WB_MAX_EPS_T12 = 0.20         # withhold T1/T2 on chronically spiky zones
    WB_MAX_EPS_T3 = 0.25          # withhold T3 on chronically spiky zones
    WB_MAX_DMASS_EXCESS = 0.30    # withhold non-det release if dmass > C + excess (spurious spike)
    WB_ALLOW_C1_ZERO_ARR = True   # allow releasing 0-arrival C=1 zones when census-certain & clean
    WB_ALLOW_C2_ZERO_ARR = False  # C=2 has only 0.88% 0-arrival rate; skip unless census >= 0.99999
    WB_LATCH = True               # never drop a zone's release tier mid-day (avoids reheat bounce)
    WB_LEARN_SKIP_RELEASED = True # do not pollute wb_eps/wb_sigma with cooling-down released zones
    WB_N_EFF_CAP = 20.0           # cap N_ref in ratio/(ratio+N) to account for late-day small N
    WB_USE_REMAIN_GUARD = False   # if True, ensure p never drops a zone whose dep_lo < C without v

    def _wb_update(self, obs, hour: float):
        if not self.WB_EXACT_DP:
            return super()._wb_update(obs, hour)
        if not self.WB_ENABLED or self.wb_dead or self.count_col is None:
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return
        decoded = self._decode_count(obs)
        if decoded is None:
            self.wb_dead = True
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return
        n = int(round(decoded))
        p1, p2 = self.wb_c1, self.wb_c2
        self.wb_c2, self.wb_c1 = p1, n

        if self.wb_fresh:
            if self.wb_peak > 0.0:
                self.wb_cap_known = max(1, int(math.ceil(self.wb_peak / max(1, self.nz) - 1e-9)))
            self._wb_reset_day()
            self.wb_fresh = False

        if self.innovation is None or self.sensitivity is None:
            self.wb_prev[:] = 0.0
            signal = None
        else:
            sens = np.where(np.abs(self.sensitivity) > 1e-12, self.sensitivity, np.nan)
            raw = np.nan_to_num(self.innovation / (self.PERSON_W * sens), nan=0.0)
            level = raw - np.median(raw)
            for group in self.members:
                if group.size >= 4:
                    level[group] = raw[group] - np.median(raw[group])
            mode_changed = len(self.applied) >= 3 and self.applied[-3][3] != self.applied[-2][3]
            signal = level if mode_changed else (level - (1.0 - self.DISTURBANCE_RATE) * self.wb_prev)
            self.wb_prev = level

        if p1 is None:
            return
        if n == 0 and p1 == 0:
            self.wb_fresh = True
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return
        if n > 0:
            self.wb_daysteps += 1
        self.wb_peak = max(self.wb_peak, float(p1), float(n))
        self.wb_day_peak = max(self.wb_day_peak, float(p1))

        if self.wb_cap_known is None:
            c_req = int(math.ceil(self.wb_peak / max(1, self.nz) - 1e-9))
            if c_req > self.wb_C:
                self._wb_ensure_C(c_req)
            elif self.WB_INFER_C1_DAY1 and hour >= self.WB_ARR_END_HOUR and self.nz >= 12 and self.wb_day_peak > 0 and self.wb_peak <= self.nz:
                self.wb_cap_known = 1
                self._wb_ensure_C(1)
        elif self.wb_peak > self.wb_cap_known * self.nz + 1e-6:
            self.wb_cap_known = int(math.ceil(self.wb_peak / max(1, self.nz) - 1e-9))
            self._wb_ensure_C(self.wb_cap_known)

        change = (p1 - p2) if p2 is not None else 0
        calibrated = len(self.wb_samples) >= int(self.WB_MIN_SAMPLES)
        scale = float(np.median(self.wb_samples)) if calibrated else 1.0

        swing_sig = np.zeros(self.nz, dtype=np.float64)
        if len(self.applied) >= 3 and (self.WB_COIL_NOISE_PER_KW > 0 or self.WB_COND_NOISE_PER_KWK > 0):
            r_cur = self.applied[-2]
            r_prv = self.applied[-3]
            d_coil_kw = np.abs(r_cur[2] - r_prv[2]) / 1000.0
            d_cond_kwk = np.abs(r_cur[0] - r_prv[0]) / 1000.0
            swing_sig = self.WB_COIL_NOISE_PER_KW * d_coil_kw + self.WB_COND_NOISE_PER_KWK * d_cond_kwk

        def learn(mask):
            if signal is None or self.wb_daysteps < self.WB_SKIP_STEPS or not calibrated:
                return
            size = np.abs(signal) / max(scale, 0.3)
            calm = mask & (swing_sig < 0.10)
            if self.WB_LEARN_SKIP_RELEASED:
                calm = calm & (self.wb_rel_cold <= 0.0) & (self.wb_rel_warm <= 0.0)
            spike = size > self.WB_OUTLIER
            self.wb_eps = np.where(calm, (1.0 - self.WB_EPS_RATE) * self.wb_eps + self.WB_EPS_RATE * spike, self.wb_eps)
            self.wb_sigma = np.where(
                calm & ~spike,
                np.sqrt((1.0 - self.WB_SIGMA_RATE) * self.wb_sigma ** 2 + self.WB_SIGMA_RATE * size ** 2),
                self.wb_sigma,
            )

        recompute_dp = False
        if change == 0:
            if n > 0:
                learn(np.ones(self.nz, dtype=bool))
        else:
            moved = int(abs(change))
            is_arr = change > 0
            if is_arr and (self.wb_leaving or hour >= self.WB_ARR_END_HOUR + 0.25):
                self.wb_bad = True
            if not is_arr:
                self.wb_leaving = True
                if not self.wb_blended:
                    self._wb_apply_close_blend()
            C = self.wb_C
            D = min(moved, C) + 1
            p = self.wb_p
            # Precompute comb(slots, d) matrix W[z, d] = sum_k p[z, k] * comb(slots(k), d)
            W = np.zeros((self.nz, D), dtype=np.float64)
            cond_k = []  # cond_k[d] has shape (Z, C+1): P(k_old = k | d_z = d)
            for d in range(D):
                ck = np.zeros_like(p)
                for k in range(C + 1):
                    slots = (C - k) if is_arr else k
                    if slots >= d:
                        ck[:, k] = p[:, k] * math.comb(slots, d)
                wd = ck.sum(axis=1)
                W[:, d] = wd
                cond_k.append(ck / np.maximum(wd[:, None], 1e-300))

            if signal is not None:
                value = (1.0 if is_arr else -1.0) * signal
                if moved == 1 and self.nz >= 3:
                    order = np.argsort(value)
                    best, second = float(value[order[-1]]), float(value[order[-2]])
                    spread = 1.4826 * float(np.median(np.abs(value)))
                    low_s, high_s = self.OCC_SIGNATURE_RANGE
                    if low_s < best < high_s and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                        self.wb_samples.append(best)
                        if len(self.wb_samples) > 400:
                            del self.wb_samples[0]

                if len(self.wb_samples) >= int(self.WB_MIN_SAMPLES):
                    calibrated = True
                    scale = float(np.median(self.wb_samples))
                    v = value / max(scale, 0.3)
                    sig = np.sqrt(np.maximum(self.wb_sigma, self.WB_SIGMA_FLOOR) ** 2 + swing_sig ** 2)
                    if is_arr:
                        sig = sig * self.WB_ARR_SIGMA_MULT
                    eps = np.clip(self.wb_eps, self.WB_EPS_FLOOR, 0.9)
                    miss = self.WB_EVENT_MISS_ARR if is_arr else self.WB_EVENT_MISS_DEP
                    if self.WB_OUTLIER_SIGMA > 0:
                        bg = eps * np.maximum(self._wbbell(v, self.WB_OUTLIER_SIGMA), 1e-4)
                    else:
                        bg = eps / self.WB_OUTLIER_WIDTH

                    # Emission likelihood E[z, d] = P(v_z | d)
                    E = np.zeros((self.nz, D), dtype=np.float64)
                    E[:, 0] = (1.0 - eps) * self._wbbell(v, sig) + bg
                    for d in range(1, D):
                        wd_sig = np.sqrt(sig ** 2 + d * (self.WB_EVENT_SIGMA ** 2))
                        clean_d = (1.0 - eps) * self._wbbell(v - float(d), wd_sig) + bg
                        E[:, d] = (1.0 - miss) * clean_d + miss * E[:, d - 1]
                    L = W * E
                    M = _move_posterior_dp(L, moved)
                    learn(M[:, 0] > 0.95)
                else:
                    # Uncalibrated: pure hypergeometric prior DP (no emission)
                    M = _move_posterior_dp(W, moved)
            else:
                M = _move_posterior_dp(W, moved)

            # Exact Bayes update: p_new[z, k'] = sum_d M[z, d] * P(k_old = k' -/+ d | d_z = d)
            p_new = np.zeros_like(p)
            for d in range(D):
                md = M[:, d:d + 1]
                ck = cond_k[d]
                if d == 0:
                    p_new += md * ck
                elif is_arr:
                    p_new[:, d:] += md * ck[:, :C + 1 - d]
                else:
                    p_new[:, :C + 1 - d] += md * ck[:, d:]
            p_new = np.maximum(p_new, 0.0)
            p_new /= np.maximum(p_new.sum(axis=1, keepdims=True), 1e-300)
            self.wb_p = p_new
            if not is_arr:
                d_idx = np.arange(D, dtype=np.float64)
                self.wb_dmass += (M * d_idx[None, :]).sum(axis=1)
                if self.WB_USE_STRICT_DET:
                    cold = self.heat_clock < self.WB_COLD_HEATING_MEM
                    thr = self.WB_STRICT_SURE_COLD if cold else self.WB_STRICT_SURE
                    if D >= 3:
                        sure2 = M[:, 2] >= thr
                        sure1 = (M[:, 1] >= thr) & ~sure2
                        self.wb_dep_lo = np.minimum(C, self.wb_dep_lo + sure1.astype(int) + 2 * sure2.astype(int))
                    elif D >= 2:
                        self.wb_dep_lo = np.minimum(C, self.wb_dep_lo + (M[:, 1] >= thr).astype(int))
            recompute_dp = True

        arr_closed = (hour >= self.WB_ARR_END_HOUR) or self.wb_leaving
        if arr_closed and not self.wb_blended:
            self._wb_apply_close_blend()
            recompute_dp = True

        if not arr_closed or self.wb_bad or not calibrated:
            self.wb_rel_cold[:] = 0.0
            self.wb_rel_warm[:] = 0.0
            return

        if recompute_dp:
            try:
                self.wb_v = _census_vacancy_fast(self.wb_p, p1)
            except Exception:
                self.wb_v = self.wb_p[:, 0].copy()

        v = self.wb_v
        p0 = self.wb_p[:, 0]
        N_ref = min(max(float(p1), 1.0), float(self.WB_N_EFF_CAP))
        rel_c = np.zeros(self.nz, dtype=np.float64)
        rel_w = np.zeros(self.nz, dtype=np.float64)

        clean_t3 = (self.wb_eps <= self.WB_MAX_EPS_T3) & (self.wb_dmass <= self.wb_C + self.WB_MAX_DMASS_EXCESS)
        clean_t12 = (self.wb_eps <= self.WB_MAX_EPS_T12) & (self.wb_dmass <= self.wb_C + self.WB_MAX_DMASS_EXCESS)
        if self.WB_REQUIRE_DMASS:
            has_dep = self.wb_dmass >= 0.5
            zero_ok = np.zeros(self.nz, dtype=bool)
            if self.WB_ALLOW_C1_ZERO_ARR and self.wb_C == 1:
                zero_ok = (v >= 0.9999) & (p0 >= 0.99) & (self.wb_eps <= 0.08) & (self.wb_sigma <= 0.14)
            elif self.WB_ALLOW_C2_ZERO_ARR and self.wb_C >= 2:
                zero_ok = (v >= 0.99999) & (p0 >= 0.995) & (self.wb_eps <= 0.05) & (self.wb_sigma <= 0.12)
            dep_ok = has_dep | zero_ok
        else:
            dep_ok = np.ones(self.nz, dtype=bool)

        if self.WB_T3_COLD > 0 or self.WB_T3_WARM > 0:
            th3 = max(self.WB_T3_V, self.WB_T3_RATIO / (self.WB_T3_RATIO + N_ref))
            m3 = (v >= th3) & (p0 >= self.WB_T3_P0) & clean_t3 & dep_ok
            rel_c = np.where(m3, np.maximum(rel_c, self.WB_T3_COLD), rel_c)
            rel_w = np.where(m3, np.maximum(rel_w, self.WB_T3_WARM), rel_w)

        if self.WB_T2_COLD > 0 or self.WB_T2_WARM > 0:
            th2 = max(self.WB_T2_V, self.WB_T2_RATIO / (self.WB_T2_RATIO + N_ref))
            m2 = (v >= th2) & (p0 >= self.WB_T2_P0) & clean_t12 & dep_ok
            rel_c = np.where(m2, np.maximum(rel_c, self.WB_T2_COLD), rel_c)
            rel_w = np.where(m2, np.maximum(rel_w, self.WB_T2_WARM), rel_w)

        if self.WB_T1_COLD > 0 or self.WB_T1_WARM > 0:
            th1 = max(self.WB_T1_V, self.WB_T1_RATIO / (self.WB_T1_RATIO + N_ref))
            m1 = (v >= th1) & (p0 >= self.WB_T1_P0) & clean_t12 & dep_ok
            rel_c = np.where(m1, np.maximum(rel_c, self.WB_T1_COLD), rel_c)
            rel_w = np.where(m1, np.maximum(rel_w, self.WB_T1_WARM), rel_w)

        if self.WB_USE_STRICT_DET and self.wb_leaving:
            ms = (self.wb_dep_lo >= self.wb_C) & (v >= self.WB_STRICT_V_MIN)
            rel_c = np.where(ms, np.maximum(rel_c, self.WB_T1_COLD), rel_c)
            rel_w = np.where(ms, np.maximum(rel_w, self.WB_T1_WARM), rel_w)

        if n > 0 and (np.all(rel_c > 0) or np.all(rel_w > 0)):
            keep = int(np.argmin(v))
            rel_c[keep] = 0.0
            rel_w[keep] = 0.0
        if self.WB_LATCH:
            rel_c = np.maximum(self.wb_rel_cold, rel_c)
            rel_w = np.maximum(self.wb_rel_warm, rel_w)
            if n > 0 and (np.all(rel_c > 0) or np.all(rel_w > 0)):
                keep = int(np.argmin(v))
                rel_c[keep] = 0.0
                rel_w[keep] = 0.0
        self.wb_rel_cold = rel_c
        self.wb_rel_warm = rel_w


class OptColdV4(ExactDPMixin, OptColdV3):
    pass


class OptWarmV4(ExactDPMixin, OptWarmV3):
    pass


class OptSplitV4(AdaptiveClimateSplitPolicy):
    PARAMS: dict = {}

    def __init__(self, building_meta_data, action_spec=None):
        self._opt_params = dict(self.PARAMS)
        super().__init__(building_meta_data, action_spec)

    def _instantiate(self, target):
        p = self._opt_params
        shared = {k: v for k, v in p.items() if not k.startswith(("warm_", "cold_"))}
        if target == "warm_v10_fused":
            sub = {**shared, **{k[5:]: v for k, v in p.items() if k.startswith("warm_")}}
            return OptWarmV4(self._meta, self._spec, sub)
        sub = {**shared, **{k[5:]: v for k, v in p.items() if k.startswith("cold_")}}
        return OptColdV4(self._meta, self._spec, sub)

# --- Part 4: Selected v4_clean_cold hyperparameters ---
# Selected v4_clean_cold parameters (exact-DP occupancy + neighbor conduction +
# exact electric weight; retains zhk567's Round 2 cold/warm physical defaults)
V4_CLEAN_COLD_PARAMS = {
    'use_neighbors': True,
    'nb_kw': 3.0,
    'use_exact_ew': True,
    'wb_outlier_sigma': 0.0,
    'wb_require_dmass': True,
    'wb_max_dmass_excess': 0.35,
    'wb_latch': True,
    'wb_learn_skip_released': True,
    'wb_n_eff_cap': 20.0,
    'wb_arr_end_hour': 13.06,
    'wb_det_cold': 25.0,
    'wb_det_warm': 15.0,
    'wb_t1_cold': 25.0,
    'wb_t1_warm': 15.0,
    'wb_t2_warm': 15.0,
    'wb_t3_warm': 4.5,
    'warm_wb_max_eps_t12': 0.3,
    'warm_wb_max_eps_t3': 0.4,
    'warm_wb_use_strict_det': True,
    'warm_wb_strict_sure': 0.92,
    'warm_wb_strict_v_min': 0.95,
    'warm_wb_t1_v': 0.9995,
    'warm_wb_t1_p0': 0.88,
    'warm_wb_t1_ratio': 200000,
    'warm_wb_t2_v': 0.996,
    'warm_wb_t2_p0': 0.7,
    'warm_wb_t2_ratio': 20000,
    'warm_wb_t3_v': 0.988,
    'warm_wb_t3_p0': 0.4,
    'warm_wb_t3_ratio': 3000,
    'cold_wb_prior_samples': 2,
    'cold_wb_min_samples': 6,
    'cold_wb_max_eps_t12': 0.18,
    'cold_wb_max_eps_t3': 0.25,
    'cold_wb_use_strict_det': False,
    'cold_wb_t1_v': 0.9999,
    'cold_wb_t1_p0': 0.92,
    'cold_wb_t1_ratio': 500000,
    'cold_wb_t2_v': 0.999,
    'cold_wb_t2_p0': 0.8,
    'cold_wb_t2_ratio': 50000,
    'cold_wb_t2_cold': 8.0,
    'cold_wb_t3_v': 0.994,
    'cold_wb_t3_p0': 0.6,
    'cold_wb_t3_ratio': 8000,
    'cold_wb_t3_cold': 4.0,
}


def _off_dispatch_plan(
    recirc_cap: float, damper_floor: float, size: int, outside: float
) -> dict[str, object]:
    """Return the detector's inert 'off' plan without running the plant grid.

    Args:
        recirc_cap: Recirculation cap constant of the policy.
        damper_floor: Minimum damper opening constant of the policy.
        size: Number of zones in the AHU group.
        outside: Outside air temperature (K).

    Returns:
        Inert dispatch dictionary matching `BaseHeatBalancePolicy._dispatch_core`.
    """
    return {
        "run": 0,
        "pressure": 0.0,
        "setpoint": 305.0,
        "recirc": recirc_cap,
        "damper": np.full(size, damper_floor),
        "conductance": np.zeros(size),
        "supply": np.full(size, outside),
        "coil": np.zeros(size),
        "miss": 0.0,
    }


class SensorOptColdV4(OptColdV4):
    """`OptColdV4` skipping the unused AHU plant grid search."""

    def _dispatch_core(
        self, group, temp, low, high, load, mass, outside, water, max_flow, engaged
    ):
        """Return the inert 'off' plan so only the detector runs."""
        _ = (temp, low, high, load, mass, water, max_flow, engaged)
        return _off_dispatch_plan(
            self.RECIRCULATION_CAP, self.DAMPER_FLOOR, group.size, outside
        )


class SensorOptWarmV4(OptWarmV4):
    """`OptWarmV4` skipping the unused AHU plant grid search."""

    def _dispatch_core(
        self, group, temp, low, high, load, mass, outside, water, max_flow, engaged
    ):
        """Return the inert 'off' plan so only the detector runs."""
        _ = (temp, low, high, load, mass, water, max_flow, engaged)
        return _off_dispatch_plan(
            self.RECIRCULATION_CAP, self.DAMPER_FLOOR, group.size, outside
        )


class ReleaseSensorV9(OptSplitV4):
    """`OptSplitV4` sensor wrapper with skipped plant dispatch and fault detection."""

    PARAMS: dict = dict(V4_CLEAN_COLD_PARAMS)

    def __init__(self, building_meta_data, action_spec=None):
        """Initialize the router and error-tracking fields.

        Args:
            building_meta_data: Building metadata dictionary.
            action_spec: Action specification dictionary.
        """
        super().__init__(building_meta_data, action_spec)
        self._swallowed_error: str | None = None

    def _instantiate(self, target: str):
        """Instantiate sensor-only cold or warm sub-policy with tuned params.

        Args:
            target: Climate branch name (`warm_v10_fused` or `cold_h25c_fused`).

        Returns:
            `SensorOptWarmV4` or `SensorOptColdV4` instance.
        """
        p = self._opt_params
        shared = {
            k: v for k, v in p.items() if not k.startswith(("warm_", "cold_"))
        }
        if target == "warm_v10_fused":
            sub = {
                **shared,
                **{k[5:]: v for k, v in p.items() if k.startswith("warm_")},
            }
            return SensorOptWarmV4(self._meta, self._spec, sub)
        sub = {
            **shared,
            **{k[5:]: v for k, v in p.items() if k.startswith("cold_")},
        }
        return SensorOptColdV4(self._meta, self._spec, sub)

    def get_action(self, obs):
        """Step the router and inspect every internal error/fallback indicator.

        Args:
            obs: Raw normalized observation vector.

        Returns:
            Inert action dictionary from the router.
        """
        prev_inner = self._inner
        prev_pending = self._pending_target
        prev_k = int(prev_inner.k) if prev_inner is not None else 0
        prev_guarded = (
            int(prev_inner.stats.get("guarded_steps", 0))
            if prev_inner is not None
            else 0
        )
        action = super().get_action(obs)
        inner = self._inner
        err: str | None = None
        if not isinstance(inner, (SensorOptColdV4, SensorOptWarmV4)):
            err = f"router fallback to {type(inner).__name__}"
        elif (
            prev_pending is not None
            and self._pending_target is None
            and self.chosen != prev_pending
        ):
            err = f"branch switch to {prev_pending} failed silently"
        elif inner.last_error is not None:
            err = f"inner guarded error: {inner.last_error.strip().splitlines()[-1]}"
        elif int(inner.stats.get("guarded_steps", 0)) > prev_guarded:
            err = "inner guarded_steps incremented"
        elif int(inner.k) != prev_k + 1:
            err = f"inner step aborted (k={inner.k}, expected {prev_k + 1})"
        elif bool(getattr(inner, "sense_dead", False)):
            err = "deterministic occupancy sensor failed (sense_dead=True)"
        elif bool(getattr(inner, "wb_dead", False)):
            err = "whitened Bayes detector failed (wb_dead=True)"
        elif bool(getattr(inner, "t_dead", False)):
            err = "warm tracker failed (t_dead=True)"
        if err is not None:
            self._swallowed_error = err
        return action

    def check_swallowed_error(self) -> str | None:
        """Return the last internally caught detector error, or `None` if clean."""
        return self._swallowed_error
