# Competition Brief — NeurIPS 2026 Smart Buildings Competition

**Competition:** [Smart Buildings Competition (NeurIPS 2026)](https://www.kaggle.com/competitions/neurips-2026-smart-buildings) (`neurips-2026-smart-buildings`)  
**Workspace:** `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\`  
**Evidence Base:** Extracted competition package (`327` files in [`data/raw/`](data/raw/)), reproducible EDA ([`scripts/eda.py`](scripts/eda.py) -> [`reports/eda_summary.json`](reports/eda_summary.json), [`reports/eda_summary.txt`](reports/eda_summary.txt)), and local gateway smoke test ([`scripts/smoke_gateway.py`](scripts/smoke_gateway.py) -> [`reports/smoke_phase0/smoke_report.json`](reports/smoke_phase0/smoke_report.json))

---

## 1. Charter, Scoring Rule & Inference Contract

- **Task:** Closed-loop HVAC control across **6 unseen buildings × 5 unseen weather stations = 30 hidden evaluation scenarios**, each spanning **8,640 5-minute steps** (30 days = 259,200 total steps).
- **Per-Step Reward (`SetpointEnergyCarbonRegretFunction`):**
  $$r_t = \frac{0.6\,p_t - 0.2\,c_t - 0.2\,e_t}{0.6 + 0.2 + 0.2} = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$$
  where $p_t \le 0$ is `normalized_productivity_regret` (comfort), $c_t \ge 0$ is `normalized_energy_cost`, and $e_t \ge 0$ is `normalized_carbon_emission`.
- **Leaderboard Metric:** `scikit-learn` MAE against `0.0` of the per-scenario mean rewards (`submission.parquet` columns `row_id`, `reward`):
  $$\text{Score} = -\frac{1}{|S|} \sum_{s \in S} \bar{r}_s \qquad (\text{lower is better})$$
- **Inference Server Contract (`kaggle_evaluation/smart_buildings_inference_server.py` & `gateway.py`):**
  - Subclass `smart_buildings_inference_server.Policy` implementing `__init__(self, building_meta_data, action_spec)` and `get_action(self, obs)`.
  - A fresh `Policy` instance is constructed on turn 0 of each scenario (carrying state across scenarios is impossible by construction).
  - First turn receives `building_meta_data` via `info['building_meta_data']` (timeout `15 * 60` s); subsequent turns receive only `(obs, action_spec)` (timeout `60` s/turn).
  - Submission rejects `NaN`, wrong shapes, out-of-range actions (`continuous_action` in `[-1, 1]` float32, `discrete_action` in `{0, 1}` int32), or simulator-rejected actions (`ACTION_REJECTION_REWARD = -inf`).
  - Kaggle Notebook runtime limit: `<= 9 hours`, `internet=False`.
- **Phase 0 Engineering & Smoke Verification:**
  - **Python 3.12+ required:** [`building.py`](data/raw/smart_buildings/smart_control/simulator/building.py) uses PEP 695 generic syntax (`class BaseSimulatorBuilding[ZoneKeyT](abc.ABC)`). Environment runs Python `3.12.13` via `uv`.
  - **Package namespace isolation:** User code lives under [`src/sb_ctrl/`](src/sb_ctrl/__init__.py) to avoid shadowing `data/raw/smart_buildings`.
  - **Gateway parity smoke test ([`reports/smoke_phase0/smoke_report.json`](reports/smoke_phase0/smoke_report.json)):** `PASS` over `48` steps on `evaluation_scenarios/building_train_1/atlanta_2` (`HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS=48`): schema `{"row_id": String, "reward": Float32}`, `gateway_reward = 0.0`, `direct_reward = 0.0`, `abs_diff = 0.0`, `gateway_wall_s = 6.273 s`, zero stray files in project root or `data/raw/`.
  - **Determinism & reward identity:** Verified on `building_train_8/atlanta_1` (480 steps × 2 runs of `pid_water`): `diff = 0.0`, `max_identity_err = 4.77e-8`; across all 55 full 8,640-step benchmark episodes, `max_identity_err < 1e-5`.

---

## 2. Building, Weather & Observation/Action Catalog

### 2.1 Training Buildings (`6` buildings in `smart_buildings/buildings/`)

All `6` training buildings use `medium_concrete` template overridden by per-building material configs, `start_timestamp = 2023-07-10 06:00` (overridden by scenario weather strip), `num_days_in_episode = 30`, schedule `06:00–19:00` (`US/Pacific`, `num_holidays = 0` in `SetpointSchedule` — note `ZoneOccupant.peek()` still skips US holidays via `holidays.US()`, so `comfort_mode_now == 1` while `total_occupancy == 0` on US holidays), comfort band `[294.0, 297.0] K` (`20.85–23.85 °C`), and eco band `[289.0, 298.0] K` (`15.85–24.85 °C`).

| Building | Floors | Grid (`H×W`) | Cells | AHUs (`K`) | Zones (`V`) | Zone Area m² (min/med/max) | Ext Exposure (min/med/max) | Facade `U` (W/m²K) | Env Cap (MJ/m³K) | Int Mass Density | Occ/Zone | Obs Dim | Action (`disc`/`cont`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `building_train_1` | 3 | `606×339` | 205,434 | 4 | 39 | 59.6 / 133.1 / 345.8 | 0.000 / 0.022 / 0.077 | 1.297 | 1.871 | 32.29 | 2 | 352 | 5 / 92 |
| `building_train_2` | 2 | `624×422` | 263,328 | 9 | 85 | 52.0 / 88.9 / 328.0 | 0.000 / 0.012 / 0.058 | 1.682 | 0.523 | 14.36 | 2 | 703 | 10 / 199 |
| `building_train_4` | 3 | `664×432` | 286,848 | 6 | 54 | 39.0 / 138.1 / 361.8 | 0.000 / 0.019 / 0.111 | 1.179 | 0.426 | 23.38 | 1 | 472 | 7 / 128 |
| `building_train_5` | 4 | `858×342` | 293,436 | 8 | 79 | 34.6 / 78.4 / 207.5 | 0.000 / 0.022 / 0.155 | 1.593 | 1.028 | 28.01 | 2 | 652 | 9 / 184 |
| `building_train_7` | 2 | `458×279` | 127,782 | 4 | 36 | 50.9 / 98.0 / 176.4 | 0.000 / 0.020 / 0.081 | 2.077 | 0.403 | 35.68 | 1 | 334 | 5 / 86 |
| `building_train_8` | 2 | `386×320` | 123,520 | 3 | 30 | 23.6 / 100.4 / 203.0 | 0.000 / 0.021 / 0.105 | 1.495 | 0.960 | 11.47 | 2 | 283 | 4 / 71 |

### 2.2 Weather Stations & Strips (`6` stations × `8` strips = `48` total)

`smart_buildings/training_set.yaml` pairs the `6` training buildings with `30` non-overlapping strips (`6` strips each from `atlanta`, `denver`, `fairbanks`, `phoenix`, `singapore`). **`18` shipped weather strips are unused** in `training_set.yaml`: all `8` `minneapolis_*` strips plus `2` strips per training station (`atlanta_4`, `atlanta_7`, `denver_1`, `denver_4`, `fairbanks_3`, `fairbanks_6`, `phoenix_2`, `phoenix_7`, `singapore_2`, `singapore_5`). In addition, `smart_buildings/run_floor_generator.py` and `smart_buildings/run_scenario_generator.py` allow generating fresh unseen buildings (`heavy_masonry`, `medium_concrete`, `light_steel_frame`, `curtain_wall`; multiple shapes, floors, AHUs, occupancies) with a minimum zone floor area guard of `20.0 m²`.

| Station | Strips in Train | Temp Min (°C) | Temp Mean (°C) | Temp Max (°C) | Mean Diurnal Swing (°C) | Conv Coeff (W/m²K) | `% < -6.8°C` (Inert SAT) | `% 10–21°C` (Econ Window) | `% > 24°C` (Cooling) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `atlanta` | 6 / 8 | -3.90 | 18.92 | 35.00 | 10.52 | 19.1 | 0.0% | 33.1% | 32.1% |
| `denver` | 6 / 8 | -18.30 | 12.44 | 37.20 | 14.91 | 26.7 | 2.9% | 35.8% | 14.4% |
| `fairbanks` | 6 / 8 | -42.00 | 1.34 | 28.90 | 9.99 | 8.8 | 30.5% | 29.5% | 2.3% |
| `minneapolis` | **0 / 8** | -24.40 | 9.73 | 35.00 | 9.75 | 21.5 | 11.9% | 26.7% | 14.0% |
| `phoenix` | 6 / 8 | 0.40 | 25.45 | 46.10 | 13.16 | 19.5 | 0.0% | 27.5% | 55.7% |
| `singapore` | 6 / 8 | 22.90 | 27.98 | 34.00 | 5.73 | 17.6 | 0.0% | 0.0% | 98.4% |

### 2.3 Observation & Action Contract (`building_meta_data`)

- **Action layout:**
  - `discrete_action`: shape `(K + 1,)` in `{0, 1}` — `K` AHU run commands followed by `hws_supervisor_run_command`.
  - `continuous_action`: shape `(3K + 2 + 2V,)` in `[-1, 1]` — **interleaved** per AHU `[temp_k, pressure_k, recirc_k]` (`temp_indices`, `pressure_indices`, `recirculation_indices`), plus `[hws_supply_water_temp (310–350 K), hws_diff_pressure (0–20 bar)]` (`water_indices`, note `pressure_indices[-1]` holds HWS diff pressure!), plus per-VAV `[damper (0–1), reheat_valve (0–1)]` keyed by VAV id in `zone_action_indices`.
- **Observation vector (`6V + 15K + 7 + 24 + 24 + 3 = 6V + 15K + 58`):**
  - Per VAV (`6` fields): `zone_air_temperature_sensor` (mean `295 K`, std `5 K`), `zone_air_heating_temperature_setpoint_sensor`, `zone_air_cooling_temperature_setpoint_sensor` (raw Kelvin!), `supply_air_damper_percentage_command`, `reheat_valve_percentage_command` (mean `0.5`, std `0.5`), `supply_air_flowrate_setpoint` (unnormalized `m³/s`).
  - Per AHU (`15` fields, prefixed `ahs_ahu_k_*`): **ALL 15 fall through to `mean=0, std=1` (native units!)** because `StandardScoreObservationNormalizer` checks exact `measurement_name` without stripping `ahu_k_`. Includes `outside_air_temperature_sensor` (K), `supply_air_temperature_sensor` (K), `supply_air_static_pressure_sensor` (Pa), `recirculation_percentage_command` (`[0, 0.7]`), `supply_air_flowrate_sensor` (`m³/s`), `cooling_request_count`, `supply_fan_run_command`, etc.
  - HWS (`7` fields): `hws_supply_water_temperature_sensor` (unnormalized K!), `hws_supply_water_temperature_setpoint` (unnormalized K!), `hws_differential_pressure_setpoint` (mean `10.0`, std `6.0`), `hws_differential_pressure_sensor` (unnormalized bar), `hws_heating_request_count`, `hws_run_status`, `hws_supervisor_run_command` (mean `0.5`, std `0.5`).
  - Auxiliary (`51` fields): `hod_sin/cos` (24), `dow_sin/cos` (24), `comfort_mode_now` (`0/1`), `comfort_mode_soon` (`0/1`, 60-min lookahead), and `num_occupants` (**raw occupant count** because both `evaluate.py` and `gateway.py` assign the typo attribute `env._occupancy_normalization_constant = 125.0` while `_get_observation()` reads `self.occupancy_normalization_constant = 0.0`).
- **Naive Wall-Clock Timestamp Behavior:** `env.building.current_timestamp` is timezone-naive (`06:00–19:00` local schedule aligns directly with `SetpointSchedule` and `RandomizedArrivalDepartureOccupancy`), whereas `proto_to_pandas_timestamp` tags UTC without shifting.

---

## 3. Verified Simulator Physics & Constraints

1. **Air Handler (`air_handler.py`) — Cooling-Only + Ventilation Floors:**
   - Mixing: $T_{\text{mixed}} = r\,T_{\text{return}} + (1 - r)\,T_{\text{out}}$, with $r \in [0, 0.70]$ enforced by simulator.
   - Supply temperature: $T_{\text{sa}} = \min(T_{\text{mixed}}, T_{\text{sa,sp}})$ when ON (`discrete=1`), else `air_flow_rate = 0` and fan/AC power = `0`. Because $T_{\text{sa,sp}} \in [285, 305]\text{ K}$, whenever $T_{\text{mixed}} \le 285\text{ K}$ (ambient `< -6.8°C` at $r=0.70, T_{\text{ret}}=293\text{ K}$), the AHU temperature setpoint is inert.
   - Fan power: $P_{\text{intake}} = Q_{\text{air}} P_{\text{stat}} / 0.9$, $P_{\text{exhaust}} = Q_{\text{air}}(1 - r) P_{\text{stat}} / 0.9$, with running floor $P_{\text{stat}} \ge 200\text{ Pa}$ (range `0..2000 Pa`) and cap `max_air_flow_rate = 20.0 m³/s` per AHU.
   - Chiller power: $P_{\text{AC}} = \frac{1}{3.5} Q_{\text{air}} \rho_{\text{air}} c_{p,\text{air}} |T_{\text{sa}} - T_{\text{mixed}}|$ (`COP = 3.5`).
2. **VAV Boxes (`vav.py`):**
   - Flow demand: $Q_{\text{vav}} = d \cdot Q_{\max} \sqrt{P_{\text{stat}} / 2000}$ scaled uniformly by AHU capacity ratio $\min(1, 20.0 / \sum Q_{\text{vav}})$, with `d >= 0.10` floor when its AHU runs and $Q_{\max} = 2.0\text{ m³/s}$.
   - Reheat coil: effectiveness $\epsilon = \min\!\big(1, \frac{C_w}{C_a}, \frac{308.15 - T_{\text{sa}}}{T_{\text{hw}} - T_{\text{sa}}}\big)$ (`max_discharge_air_temperature = 308.15 K = 35°C`), heat $Q_{\text{rh}} = \epsilon\, C_a (T_{\text{hw}} - T_{\text{sa}})$.
3. **Hot-Water System (`hot_water_system.py`, `boiler.py`, `pump.py`):**
   - Water flow: $Q_w = \frac{\sum (v_{\text{rh}} \cdot 0.108)\sqrt{\Delta P_{\text{bar}}}}{3600}\text{ m³/s}$, pump power $P_{\text{pump}} = Q_w \rho_w g H / 0.98$ (head $H = \Delta P / 0.098$, $\Delta P \in [0, 20]\text{ bar}$). Turning HWS OFF (`discrete[-1] = 0`) sets $\Delta P = 0 \implies Q_w = 0, P_{\text{pump}} = 0, Q_{\text{rh}} = 0$.
   - Energy-balance boiler tank: water volume `1.5 m³`, max heating rate `0.5 K/min`, standing tank loss to ambient, gas burned = burner rate needed to hold `supply_water_temperature_setpoint` (`310–350 K`) after coil draw and standing loss.
4. **Building Thermal Solver (`building.py`, `finite_difference_solver.py`, `simulator_flexible_floor_plan.py`):**
   - Implicit backward-Euler finite-difference PDE (`SuperLU` sparse solve over `123k–293k` CVs, `dt = 300 s`), coupled interior thermal mass node (slab/furnishings lagging room air by ~4 h), internal gains (`10 W/m²` comfort / `2 W/m²` standby), `70 W/occupant` sensible heat, and stochastic room convection (`p=0.1, radius=2`). **No solar radiation model.**
5. **Occupancy & Reward Regimes (`randomized_arrival_departure_occupancy.py`, `base_setpoint_energy_carbon_reward.py`, `electricity_energy_cost.py`, `natural_gas_energy_cost.py`, `energy_scale.py`):**
   - Weekday arrival `[06:00, 12:00)`, departure `[13:00, 19:00)` (all depart by `19:00`; `AWAY` on weekends & US holidays).
   - **Zero-occupancy zero-comfort-regret:** When `total_occupancy == 0` (`~63.8%` of episode steps on average: `5,509.6 / 8,640`), `normalized_productivity_regret == 0.0` identically.
   - Occupied comfort curve (`w = 5.0 K`): shortfall $= \text{dev}/5$ for $\text{dev} \le 5\text{ K}$, and **$1 + ((\text{dev}-5)/5)^2$ unbounded quadratic** for $\text{dev} > 5\text{ K}$.
   - Energy denominators scale with $K$: `80,000 * K` W electricity, `205,000 * K` W gas (uncapped). Electricity TOU price: `16/18/20 c/kWh` weekday (`06–12` = 18c, `12–19` = 20c, else 16c), `16 c/kWh` weekend; electricity carbon: `87.8–104.7 kg/MWh` (peaking `13–16h`); gas price: `$6.69–9.02/MMBtu` by month; gas carbon: `0.181 kg/kWh`.

---

## 4. Measured Phase 0 Baseline Benchmarks (`reports/eda_summary.json`)

### 4.1 Track A — `PIDWaterResetPolicy` (`pid_water`) Across All 30 Training Scenarios

- **Overall (30 scenarios × 8,640 steps):** **MAE vs 0 = `0.057872`** (`mean_r = -0.057872`; `0.6*p = -0.035346`, `0.2*c = 0.012514`, `0.2*e = 0.010012`).
- **Energy & Tail Breakdown:** `14.4%` of energy cost (`mean unocc_energy_share`) is spent during unoccupied steps (`5,509.6` of `8,640` steps); `14.70%` of occupied steps have at least one zone `> 5 K` out of band. Mean power: blower `14,388 W`, AC elec `11,302 W`, pump `731 W`, boiler gas `42,142 W` (`$3,517` electricity vs `$857` gas, `7,376 kg` CO₂ per 30-day episode).
- **Runtime:** `policy_ms = 0.306 ms/step`, `sim_ms = 72.57 ms/step` under 8-worker load (single-core `building_train_1/atlanta_2` steady-state `sim_ms = 46.32 ms/step`, `pol_ms = 0.145 ms/step`), projecting ~`5.25 h` (or ~`3.3 h` uncontended) for 259,200 Kaggle steps — comfortably within the `9 h` cap as long as policy overhead stays `< 5 ms/step`.

| By Station (6 bldgs) | MAE vs 0 | `0.6*p_t` | `0.2*c_t` | `0.2*e_t` | Unocc Energy % | Worst Occ Excursion (K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `atlanta` | 0.03027 | -0.02275 | 0.00474 | 0.00278 | 11.9% | 8.57 |
| `denver` | 0.03756 | -0.03190 | 0.00335 | 0.00231 | 8.1% | 11.41 |
| `singapore` | 0.04483 | -0.02726 | 0.01288 | 0.00469 | 14.8% | 8.42 |
| `phoenix` | 0.07557 | -0.04757 | 0.02038 | 0.00762 | 10.7% | 9.23 |
| `fairbanks` | **0.10112** | -0.04725 | 0.02121 | 0.03266 | **26.6%** | **18.04** |

| By Building (5 stations) | MAE vs 0 | `0.6*p_t` | `0.2*c_t` | `0.2*e_t` | `% Occ > 5 K` | Worst Occ Excursion (K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `building_train_4` | 0.03632 | -0.02972 | 0.00475 | 0.00185 | 7.88% | 10.29 |
| `building_train_5` | 0.04085 | -0.03028 | 0.00716 | 0.00340 | 8.79% | 8.58 |
| `building_train_7` | 0.04289 | -0.03082 | 0.00763 | 0.00444 | 6.26% | 9.14 |
| `building_train_2` | 0.04927 | -0.03378 | 0.00924 | 0.00624 | **33.59%** | **18.04** |
| `building_train_8` | 0.07525 | -0.04086 | 0.01927 | 0.01513 | 17.94% | 9.56 |
| `building_train_1` | **0.10265** | -0.04661 | 0.02704 | 0.02901 | 13.77% | 11.18 |

- **Top 5 hardest scenarios for `pid_water`:** `building_train_1/fairbanks_1` (`MAE=0.30178`, `gas=577.3 kW`, `unocc_c=43.5%`, `>5K=34.6%`), `building_train_8/phoenix_4` (`0.15254`, `>5K=64.9%`, `gas=32.7 kW` while cooling!), `building_train_1/phoenix_5` (`0.12650`, `gas=25.5 kW` while cooling!), `building_train_8/fairbanks_8` (`0.11142`, `unocc_c=38.3%`), `building_train_2/fairbanks_2` (`0.09037`, `>5K=88.7%`, `worst=18.04 K`).

### 4.2 Track B — All 6 Shipped Baselines Across 5 Climate Stations

Evaluated on `building_train_8/{fairbanks_8, phoenix_4, singapore_7}` + `building_train_7/{atlanta_8, denver_5}`:

| Policy | Mean MAE | `0.6*p_t` | `0.2*c_t` | `0.2*e_t` | `% Occ > 5 K` | Worst (K) | Key Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `pid_water` | **0.08181** | -0.04575 | 0.02031 | 0.01574 | **19.64%** | 9.56 | Strongest overall, but loses to `fixed_setpoint` on `singapore_7` (`0.06196` vs `0.02415`) & `fairbanks_8` (`0.11142` vs `0.07786`) |
| `fixed_setpoint` | 0.09693 | -0.04183 | 0.03098 | 0.02412 | 24.81% | 9.37 | Holds comfort band 24/7 (`0.02415` in Singapore; `31–91%` unocc energy waste) |
| `pid` | 0.10018 | -0.05919 | 0.02349 | 0.01750 | 39.81% | 9.37 | Beats `pid_water` on `fairbanks_8` (`0.07393` vs `0.11142`) due to full boiler water temp |
| `bang_bang` | 0.26151 | -0.13131 | 0.07301 | 0.05719 | 78.45% | 10.51 | Severe overshoot + oscillation |
| `all_off` | 1.14920 | -1.14918 | 0.00001 | 0.00002 | 92.05% | 34.94 | Unconditioned collapse |
| `transfer` | 1.14924 | -1.14917 | 0.00002 | 0.00006 | 92.05% | 34.94 | Zero action = mid-range open dampers/valves, devices off |

---

## 5. Ranked Headroom Hypotheses for Phase 1

1. **Eliminate simultaneous cooling + gas reheat & idle HWS when cooling:** `pid_water` burns `14–52 kW` of gas in Singapore/Phoenix (`14.1 kW` on `building_train_8/singapore_7`, `51.6 kW` on `building_train_5/singapore_4`, `32.7 kW` on `building_train_8/phoenix_4`) because over-cooled AHU air triggers VAV reheat. Command AHU `T_sa` to satisfy the cooling zone without pushing cool interior zones below `heating_sp`, keep reheat valves strictly closed whenever any zone under an AHU is cooling, and shut HWS OFF (`discrete[-1]=0`) when no zone demands heat.
2. **Occupancy-aware setback + adaptive pre-conditioning (`comfort_mode_soon`, `num_occupants`):** Zero comfort penalty during `63.8%` unoccupied steps (`26.6–43.5%` energy wasted unoccupied in Fairbanks!), plus immediate shutdown once `hour >= 13` and `num_occupants == 0`, paired with climate- and thermal-mass-adaptive pre-heating/pre-cooling in the `05:00–06:00` window so zones enter `[294, 297] K` before `06:00` arrival without morning `> 5 K` quadratic spikes (`singapore_7` `fixed_setpoint` `0.02415` vs `pid_water` `0.06196` proves morning pull-down lag dominates Singapore!).
3. **Worst-zone / quadratic tail protection (`> 5 K` knee):** `pid_water` disables both `USE_WORST_ZONE` and `USE_SENSOR_BAND`, leading to `88.7%` `> 5 K` (`18.04 K`) on `building_train_2/fairbanks_2` and `64.9%` `> 5 K` on `building_train_8/phoenix_4`. Use risk-weighted AHU & VAV control (penalizing zones approaching/past `5 K`) plus static topology priors from `floor_plan.npy` / `zone_map.npy` (zone area & exterior exposure).
4. **Fan static pressure & hot-water loop co-optimization:** Trim `P_stat` toward `200 Pa` by opening the highest-demand VAV damper (`damper -> 1.0`) before raising fan static pressure (cutting fan power $P_{\text{stat}} Q$), and calibrate HWS `T_hw` + pump `dP` jointly from actual reheat saturation so extreme cold climates (`fairbanks_1`, `fairbanks_8`) get full capacity without blowing away mild climates.
5. **TOU/carbon-aware thermal mass shifting & net cost+carbon economizer:** Shift cooling slightly ahead of `12:00–19:00` peak electricity tariff (`20 c/kWh`) and carbon (`104.7 kg/MWh`), and use exact cost+carbon breakeven on recirculation.
6. **Topology-invariant learned/hybrid policy (Set/Graph neural or residual controller):** Train across Speed HPC `sbatch` rollouts on diverse buildings + procedural topologies to learn nonlinear slab-lag and weather anticipation on top of a physics-safe supervisory base.
