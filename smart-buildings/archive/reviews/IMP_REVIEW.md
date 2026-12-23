# Independent Adversarial Plan Review — Phase 2

**Reviewer:** Independent Research Subagent (`ef0ee2dd-3b8e-4f49-b29a-9b59e4a2a99c`)  
**Targets Reviewed:** [`COMPETITION_BRIEF.md`](COMPETITION_BRIEF.md), [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md), [`Prompt/smart_buildings_manager_prompt.md`](Prompt/smart_buildings_manager_prompt.md), and [`data/raw/`](data/raw/) simulator/gateway source files  
**Overall Verdict:** `REVISE`  
**Summary Counts:** `BLOCKER: 4 | MAJOR: 5 | MINOR: 2`

---

## BLOCKERS

### B1 — Boiler ignores `hws_supervisor_run_command == 0` in `apply_heat_draw` and suffers `80-min` (`0.5 K/min`) tank warm-up lag
- **Exact Evidence:**
  - `IMPLEMENTATION_PLAN.md` lines 119, 122: *"Turn HWS completely OFF (`discrete[-1] = 0`) whenever zero zones call for heat and `T_hw` pre-charge is not needed, eliminating standby tank loss and pump electricity."*
  - `data/raw/smart_buildings/smart_control/simulator/boiler.py` lines 138–180 (`Boiler.apply_heat_draw`), lines 181–187 (`Boiler.run_command`), lines 270–271 (`Boiler.compute_thermal_energy_rate`).
  - `data/raw/smart_buildings/smart_control/simulator/hot_water_system.py` lines 216–221 (`HotWaterSystem.run_command`), lines 300–330 (`HotWaterSystem.apply_heat_draw`).
- **Concrete Risk / Failure Mode:**
  - `Boiler.apply_heat_draw` **never checks `self._run_command == RunStatus.OFF`**! Setting `discrete[-1] = 0` turns off `WaterPump` (`total_flow_rate = 0`, `pump_power = 0`, `coil_heat_w = 0`), **but the Boiler still fires gas (`_burner_heat_rate`)** to hold `_current_temperature` at `_supply_water_temperature_setpoint` against standing tank `loss` (`6.25 * (T_w - T_out)` W). Leaving `T_hw_sp` high (`340 K`) with `discrete[-1] = 0` continues burning ~250–680 W of gas continuously; conversely, dropping `T_hw_sp` to `310 K` (`-1.0`) in cold weather lets the tank cool, and `Boiler` can only heat at `heating_rate = 0.5 K/min` (`2.5 K/step`, taking **80 minutes / 16 steps** to climb `310 -> 350 K`)—which is why `pid_water` lost to `pid` on `fairbanks_8` (`0.11142` vs `0.07393`).
- **Exact Fix Required:**
  - In `IMPLEMENTATION_PLAN.md` (Branches A1, A2, A4, B, D):
    1. Whenever `discrete[-1] = 0` in cooling/mild regimes, explicitly command `T_hw_sp = min_native` (`-1.0`, `310 K`) to minimize standing tank loss and eliminate burner firing once the tank cools.
    2. In cold/heating regimes, pre-charge `T_hw_sp` up to `340–350 K` with lead time `(T_hw_target - T_hw_sensor) / (0.5 * 5)` steps (~`60–80 min`) **before** morning warm-up, and avoid dropping `T_hw_sp` to `310 K` during brief daytime pauses when `T_out` implies ongoing heating demand.

### B2 — Heating airflow saturation trap (`308.15 K` discharge cap + `C_w = 561 W/K` coil limit): lifting `P_stat` / `damper -> 1.0` in extreme cold actively *COOLS* zones
- **Exact Evidence:**
  - `IMPLEMENTATION_PLAN.md` line 129 (`Branch A4`): *"Open VAV dampers proportionally up to `1.0` first, and lift `P_stat` above `200 Pa` only when the max-demand VAV damper saturates (`> 0.85`) and still lacks airflow!"*
  - `IMPLEMENTATION_PLAN.md` line 148 (`Branch C Shield`): *"and overrides to full defensive comfort action if any zone deviates `> 4.0 K`."*
  - `data/raw/smart_buildings/smart_control/simulator/vav.py` lines 279–290 (`_compute_flow_rate_demand`), lines 308–373 (`_reheat_flow_rate`, `_reheat_effectiveness`, `_max_discharge_air_temperature = 308.15`), lines 443–452 (`compute_energy_applied_to_zone`).
  - `data/raw/smart_buildings/smart_control/simulator/hot_water_system.py` lines 332–364 (`_calculate_flow_rate`, `total_flow_rate`).
  - `data/raw/smart_buildings/smart_control/simulator/air_handler.py` lines 257–290 (`get_mixed_air_temp`, `get_supply_air_temp`, `max_recirculation = 0.7`).
- **Concrete Risk / Failure Mode:**
  - At `dP = 20 bar`, `v_rh = 1.0`, each VAV gets `Q_w = 0.108 * sqrt(20) / 3600 = 1.3416e-4 m³/s` (`C_w = 560.8 W/K`). In `fairbanks_1` (`T_out = -42 °C = 231 K`, `r = 0.7`, `T_ret = 294 K`), `T_sa = T_mixed = 275.1 K`.
  - If `A4` or a `> 4.0 K` shield opens `damper = 1.0` and raises `P_stat -> 2000 Pa` (`Q_vav = 2.0 m³/s`, `C_a = 2414 W/K`), the coil becomes water-limited (`eff = 560.8 / 2414 = 0.2323`), so **`T_discharge = 275.1 + 0.2323 * (350 - 275.1) = 292.5 K < 294.0 K`**! Raising airflow above `C_a* = C_w * (T_hw - T_sa) / (308.15 - T_sa)` (`~1.05 m³/s` at `350 K`, or only `0.49 m³/s` at `310 K`—**below** `d = 1.0` at `P_stat = 200 Pa`!) strictly **reduces** net zone heating and turns full-blast airflow into `-3.6 kW` of active cooling per zone (the exact physical cause of `building_train_2/fairbanks_2` hitting `18.04 K` / `88.7% > 5 K` under `pid_water`).
- **Exact Fix Required:**
  - In `IMPLEMENTATION_PLAN.md` (Branches A4, B, C Shield, D): compute the coil-coupled maximum heating airflow `Q_vav*(T_sa, T_hw, dP) = C_w(dP) * (T_hw - T_sa) / (rho * c_p * (308.15 - T_sa))` whenever `T_sa < T_zone`, cap heating dampers/static pressure so `Q_vav <= Q_vav*` (never open `damper -> 1.0` or lift `P_stat` past the `308.15 K` discharge knee), and split the defensive `> 4.0 K` comfort shield into separate cooling (`high airflow, low T_sa`) vs heating (`max T_hw, high dP, airflow = min(Q_max, Q_vav*)`) regimes.

### B3 — US Holiday mismatch (`SetpointSchedule.holidays` is empty!), unresolved post-13:00 shutoff spec, `comfort_mode_soon` 60-min blind spot, and hardcoded schedule assumptions
- **Exact Evidence:**
  - `COMPETITION_BRIEF.md` line 35 (`12 US holidays`) vs `reports/eda_summary.json` line 52 (`"num_holidays": 0`) & `data/raw/smart_buildings/smart_control/utils/scenario_generator.py` lines 968–973 (`hvac/SetpointSchedule` instantiated without `holidays`).
  - `data/raw/smart_buildings/smart_control/simulator/randomized_arrival_departure_occupancy.py` lines 112–166 (`ZoneOccupant._occupant_arrived` uses `hour > _latest_expected_arrival_hour`, `peek` uses `conversion_utils.is_work_day` -> `holidays.US()`).
  - `data/raw/smart_buildings/smart_control/simulator/simulator_building.py` lines 320–329 (`num_occupants` queries `[t - 5 min, t)` and truncates with `int(...)`).
  - `data/raw/smart_buildings/smart_control/environment/environment.py` lines 1341–1346 (`comfort_mode_soon = is_comfort_mode(t + 60 min)`).
  - `IMPLEMENTATION_PLAN.md` lines 122–124, 133: unresolved `"wait: verify latest_expected_arrival_hour is always <= 12..."`, `"comfort_mode_soon == 1 & 04:30–06:00"`, `"enter [294, 297] K by 06:00"`, `"294.2–295.0 K before 12:00"`.
- **Concrete Risk / Failure Mode:**
  1. On US holidays, `SetpointSchedule.is_comfort_mode` **returns `True`** (`comfort_mode_now == 1`, `comfort_mode_soon == 1`) while `ZoneOccupant.peek()` keeps `occupancy == 0` all day—directly contradicting line 122's claim that `comfort_mode_now == 0` covers US holidays.
  2. `building_meta_data` does **not** expose `earliest/latest_expected_arrival_hour` (`evaluate.py` lines 451–469), and `obs["num_occupants"]` lags by 1 step (`[t-5m, t)`); an unguarded `hour >= 13 and num_occupants == 0` shutoff risks late arrivals if unseen scenarios alter occupancy hours, and in deep cold (`fairbanks`) early afternoon shutoff drains interior slab mass overnight, causing unrecoverable `> 5 K` morning cold-starts.
  3. `comfort_mode_soon` is `0` during `04:30–04:55` (only `1` starting at `05:00`), so `comfort_mode_soon == 1 & 04:30–06:00` fails to fire before `05:00`; moreover, a large leaky zone (`328 m²` in `b2` at `-42 °C`, losing `~20+ kW` vs `<= 18 kW` max net VAV heat) **cannot** recover `5 K` from `289 K` in `60` minutes.
  4. Hardcoding `06:00`, `12:00–19:00`, `294 K`, `297 K` breaks if unseen test buildings vary `morning_start_hour`, `evening_start_hour`, or `comfort_temp_window`.
- **Exact Fix Required:**
  - Remove the unresolved `"wait: verify..."` in line 123: keep baseline setback strictly gated on `comfort_mode_now == 0` (unless post-13:00 empty shutoff passes an explicit `conf` ablation with a cold-weather thermal-floor guard).
  - Replace hardcoded `04:30–06:00` / `294–297 K` with dynamic `building_meta_data["morning_start_hour"]`, `evening_start_hour`, `comfort_temp_window`, `eco_temp_window` (plus per-zone sensor bands).
  - In extreme cold (`T_out < 0 °C`) or high-`U`/slow buildings, enforce a weather-adaptive overnight setback floor (e.g., `291.5–293.0 K` instead of `289 K`) and `2–4 h` pre-heat ramp before `morning_start_hour` rather than relying solely on the 60-min `comfort_mode_soon` flag.

### B4 — Severe `tune` vs `conf` Climate/Difficulty Skew + Single-Building (`b4`) Early-Stopping Blind Spot for Branch C
- **Exact Evidence:**
  - `IMPLEMENTATION_PLAN.md` lines 97–100, 151 (`tune` = `{b4, b5, b8}`, `conf` = `{b1, b2, b7}`, `train_proc` uses `tune` strips ONLY, Branch C holds out `b4` within `tune` for early stopping).
  - `reports/eda_summary.json` lines 740–874 (`fairbanks_*`), lines 1012–1146 (`phoenix_*`), and `reports/eda_summary.txt` lines 32–37.
- **Concrete Risk / Failure Mode:**
  - Because `training_set.yaml` pairs buildings 1-to-1 with strips, `{b4, b5, b8}` (`tune`) gets `fairbanks_4` (May, `+1.6 °C` min, `0% < -6.8 °C`), `fairbanks_5` (June, `+10.6 °C` min, `0% < -6.8 °C`), and only **one** cold strip (`fairbanks_8`, `-23.9 °C`), plus cool `phoenix_1`/`phoenix_8` (`< 4% > 24 °C`) and only one hot `phoenix_4`. Meanwhile `conf` (`{b1, b2, b7}`) receives **both** deep-winter Fairbanks strips (`fairbanks_1` `-42.0 °C`, `fairbanks_2` `-25.6 °C`), **all three** hot Phoenix strips (`phoenix_3, 5, 6` up to `46.1 °C`), and the 3 hardest buildings (`b1`: `0.10265`, `b2`: `18.04 K` worst excursion, `b7`: highest `U = 2.077`, lowest `env_MJ = 0.403`).
  - Consequently, `train_proc` sees `-23.9 °C` in only 1/15th of strips and **zero `-42 °C` winter regimes**, and early-stopping Branch C solely on `b4` (`5` mild/moderate strips, `U = 1.179`, `occ = 1`, lowest `MAE = 0.03632`) will underfit extreme-cold/leaky-building `> 5 K` tails.
- **Exact Fix Required:**
  - Keep `{b1, b2, b7}` strictly held out in `conf`, and fix `train_proc` + early stopping in `IMPLEMENTATION_PLAN.md`:
    1. Weight `train_proc` sampling heavily toward the hardest `tune` strips (`fairbanks_8`, `denver_2`, `phoenix_4`, `singapore_4`) AND include procedural extreme-cold (`-40..-10 °C`) / extreme-heat (`35..46 °C`) synthetic weather strips in `train_proc` (generated cleanly without touching `conf` strips or `minneapolis_*`).
    2. Perform Branch C early stopping on a balanced inner-validation bank combining `b4` + held-out high-`U`/low-`C` procedural `train_proc` buildings across cold/hot strips (never `b4` alone).

---

## MAJORS

### M1 — `Branch A1` blanket ban on simultaneous cooling + reheat per AHU risks `> 5 K` freeze in mixed-load AHUs
- **Exact Evidence:**
  - `IMPLEMENTATION_PLAN.md` line 118: *"Never allow simultaneous cooling + gas reheat on the same AHU: when `T_sa` is actively cooled below `T_ret`, enforce `reheat_valve = 0.0` for zones above `heating_sp - eps`, and bound AHU `T_sa` setpoint from below..."*
  - `COMPETITION_BRIEF.md` line 140: *"keep reheat valves strictly closed whenever any zone under an AHU is cooling"*
  - `air_handler.py` lines 271–290 (cooling-only AHU: `T_sa = min(T_mixed, T_sa_sp)`), `reports/eda_summary.json` (`zone_ext_exposure` `0.000` to `0.155` within buildings).
- **Concrete Risk / Failure Mode:**
  - Core zones (`ext_exposure = 0.0`, internal + occupant gains) frequently require cooling while perimeter sibling zones (`ext_exposure = 0.10+`) on the **same AHU** drop below `294 K` when `T_out` is cool/cold (`T_mixed <= 290 K` even with chiller OFF!). Blocking reheat whenever another zone on the AHU cools, or raising `T_sa_sp` blindly, will push perimeter zones `> 5 K` below `294 K`.
- **Exact Fix Required:**
  - Update `A1` in `IMPLEMENTATION_PLAN.md`: prohibit reheat strictly on zones with `T_z >= heating_sp - eps` (never starve genuinely cold `< heating_sp` zones), raise `T_sa_sp` toward the cooling zone's needed supply temp rather than clamping to `285 K`, and compute the cost+regret-optimal `(T_sa_sp, reheat_valve)` trade-off across sibling zones.

### M2 — Kaggle container isolation: `BuildingTopologyParser` must NOT import `smart_buildings` (`building_utils`) and must guard `zone_map` mismatches
- **Exact Evidence:**
  - `IMPLEMENTATION_PLAN.md` line 76: *"via connected components matching `building_utils.construct_building_data_types` (gracefully falling back to uniform weights if either array is `None` or fails shape check)."*
  - `data/raw/kaggle_evaluation/gateway.py` lines 38–39, 307–309 (*"the two run in separate containers and share only what crosses the relay"*).
  - `data/raw/smart_buildings/smart_control/simulator/building_utils.py` lines 396–400 (pure-Python `O(H*W)` loop over ~300k cells).
- **Concrete Risk / Failure Mode:**
  - On Kaggle's hidden evaluation rerun, the policy container is separate from the gateway container and may **not** have `smart_buildings` on `sys.path`; importing `building_utils` in `BuildingTopologyParser` will crash `Policy.__init__` with `ModuleNotFoundError`. Also, checking only `shape` fails with `KeyError` if `connectedComponents` room IDs/count differ from `ahu_zone_assignments` (e.g., `custom_room_dict` or non-contiguous room IDs).
- **Exact Fix Required:**
  - Implement connected-component extraction self-contained inside `sb_ctrl` with **zero imports from `smart_buildings`** (using `cv2.connectedComponents` with `scipy.ndimage.label` fallback + vectorized `np.bincount` instead of Python pixel loops), and fall back to uniform weights unless every room ID in `ahu_zone_assignments` matches the extracted components. Add a zero-`smart_buildings`-import check to `stress_test_policy_topology` / Phase 5 audit.

### M3 — Hardcoding observation normalization groupings & action bounds in `BuildingTopologyParser` and policies
- **Exact Evidence:**
  - `IMPLEMENTATION_PLAN.md` line 75 (*"respecting verified simulator behavior: `VAV_*` and ... are z-scored, whereas `ahs_ahu_*` fields ... are native units"*), line 130 (`"310–350 K"`, `"0–20 bar"`), `evaluate.py` lines 396–417, `observation_normalizer.py` lines 48–55, `floor_generator.py` line 1569 (`20000.0 Pa`).
- **Concrete Risk / Failure Mode:**
  - Hardcoding which fields are z-scored (instead of querying `observation_normalization_metadata` dynamically by exact measurement name) or hardcoding native ranges (`285–305 K`, `0–2000 Pa`, `310–350 K`, `0–20 bar`) breaks if a hidden scenario uses a single `AirHandler` (`device_id='ahu_1'`, no `ahs_` prefix -> z-scored!), updates `observation_normalizer_map` / `occupancy_normalization_constant`, or uses modified action normalizer bounds. Also, decoding `dow` with `np.floor(7 * angle / 2pi)` (as in `PIDPolicy`) wraps `Monday` (`sin = -1e-8` float32) to `Sunday (6)`.
- **Exact Fix Required:**
  - Require `BuildingTopologyParser` to: (1) denormalize every sensor dynamically using `observation_normalization_metadata.get(measurement_name, mean=0, std=1)`, (2) map all continuous actions via `action_normalization_metadata`, (3) look up `hod_*_000`/`dow_*_000` by field name (tolerant of any `num_hod_features >= 1, num_dow_features >= 1`) using `round(...) % 7` for `dow`, and (4) sanitize all `obs` inputs with `np.nan_to_num` / `np.isfinite`.

### M4 — `Branch B` (`OnlineMPCController`) 1R1C identification bias & runtime (`< 1.5 ms/step`) under unobserved slab mass and stochastic convection
- **Exact Evidence:**
  - `IMPLEMENTATION_PLAN.md` lines 137–140 (*"1R1C / 2-node RLS/EWMA estimator"*, `H = 12..24`, `< 1.5 ms/step`), `building.py` lines 34–54 (`InteriorMass`, ~4 h lag), `simulator_flexible_floor_plan.py` lines 351–419 (`supply_air_flow_ratio` AHU coupling, `StochasticConvectionSimulator` noise).
- **Concrete Risk / Failure Mode:**
  - A 1R1C RLS estimator conflates fast air capacitance (`3.6 kJ/m²K`) with the unobserved 4-hour slab node (`~69 kJ/m²K`), and stochastic air shuffling (`p=0.1`) can drive unconstrained RLS parameters negative/unstable. Unvectorized `H=24` optimization across `V=85..120` zones can also exceed `1.5 ms/step`.
- **Exact Fix Required:**
  - Specify a strictly bounded/projected 2-node (air + unobserved slab observer) or ridge-regularized physical-prior estimator clamped to valid `[U, C]` bounds, and require a `< 1.5 ms/step` latency check on `building_train_2` (`K=9, V=85`) and mock `(K=12, V=120)` before full sweeps.

### M5 — Speed HPC concurrency & procedural generation bugs (`experiment_log.csv` write race, `NUMBA_CACHE_DIR`, seed-skipping & `audit` materials)
- **Exact Evidence:**
  - `IMPLEMENTATION_PLAN.md` lines 60, 88–89, 99–100, 164–166 (`--array=0-29`, `NUMBA_CACHE_DIR`, `experiment_log.csv`, `seeds 1001..1012`, `seeds 9001..9006`).
  - `data/raw/smart_buildings/run_floor_generator.py` lines 231–260 (`draw_materials` stratification + `check_zone_floor_areas` skipping seeds `< 20 m²`).
- **Concrete Risk / Failure Mode:**
  1. Concurrent `--array=0-29` SLURM tasks upserting a shared `reports/experiment_log.csv` on `/speed-scratch` NFS will race and corrupt the ledger.
  2. One-time Numba cache warmup on Node A does not populate node-local `$TMPDIR` on other array nodes; if `TMPDIR` is shared on NFS, parallel Numba compiles race.
  3. Fixed seed ranges `1001..1012` and `9001..9006` can lose seeds to `check_zone_floor_areas` (`< 20 m²`), yielding `< 12` / `< 6` buildings; and `"stratified materials heavy_masonry..curtain_wall"` in `audit` does not match `run_floor_generator.py`'s continuous `draw_materials` hypercube.
- **Exact Fix Required:**
  - Have SLURM array tasks write ONLY atomic per-scenario JSONs (`tmp -> os.replace`) and run a single post-array `--dependency=afterok` gather script for `experiment_log.csv`; scope `NUMBA_CACHE_DIR` per-task (`$SLURM_TMPDIR` or `pid`-scoped); and make `generate_procedural.py` scan forward from `start_seed` until `N` valid (`>= 20 m²`) buildings are found, explicitly including named `CONSTRUCTIONS` (`curtain_wall` through `heavy_masonry`) + extreme LHS draws in `audit`.

---

## MINORS

### m1 — Tight Kaggle runtime margin under `<= 5.0 ms/step` policy cap and missing full-length `8,640`-step inference-server parity gate
- **Exact Evidence:** `IMPLEMENTATION_PLAN.md` lines 107, 174; `COMPETITION_BRIEF.md` line 102 (`3.3–5.2 h` simulator alone on local CPU).
- **Concrete Risk / Failure Mode:** On Kaggle CPU VMs (often ~1.5x slower single-core), `5.0 ms/step` policy latency adds `~0.5+ h` on top of a `~5–7 h` simulator budget, and `smoke_gateway.py` only verified `48` steps.
- **Exact Fix Required:** Set `< 2.0 ms/step` as the preferred Slot A/B policy target (hard `<= 5.0 ms/step` gate) and add a full `8,640`-step single-scenario `SmartBuildingsInferenceServer` parity check (`diff < 1e-5`) to Phase 3/5.

### m2 — Minor doc/physics inaccuracies (`12 US holidays`, redundant TOU/carbon economizer math, `ASHP` smoke coverage)
- **Exact Evidence:** `COMPETITION_BRIEF.md` line 35 (`12 US holidays` vs actual `num_holidays: 0`), `IMPLEMENTATION_PLAN.md` line 132 (TOU price and grid carbon cancel identically in `ECON_K_PER_PA = COP / (fan_eff * rho * c_p)` since chiller and exhaust fan are both electricity at the same hour), and `hot_water_system.py` (`HeatSourceType.ASHP`).
- **Exact Fix Required:** Correct the `holidays` description in `COMPETITION_BRIEF.md`/`IMPLEMENTATION_PLAN.md`, simplify `A5` economizer breakeven math (retaining TOU/carbon strictly for pre-cooling/thermal mass shifting), and add a `HeatSourceType.ASHP` mock/rollout check to `stress_test_policy_topology`.


---

## Resolution Log (All Findings Closed)

All `11` findings (`4` BLOCKERs, `5` MAJORs, `2` MINORs) are **RESOLVED** in [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) and [`COMPETITION_BRIEF.md`](COMPETITION_BRIEF.md):
- **B1 (`RESOLVED`):** Branch A1/A2/A4/B/D now command `T_hw_sp = min_native` (`310 K`) whenever HWS is idle in cooling/mild weather, and pre-charge `T_hw_sp` with exact `(T_target - T_hw_sensor) / 2.5` step lead time (`<= 80 min`) in heating regimes.
- **B2 (`RESOLVED`):** Branch A4/B/C/D derive and enforce the exact coil-coupled heating airflow cap $Q_{\text{vav}}^*(T_{\text{sa}}, T_{\text{hw}}, \Delta P)$ (`308.15 K` discharge limit), and Branch C splits the `> 4.0 K` safety shield into separate Cooling Defense and Heating Defense regimes.
- **B3 (`RESOLVED`):** [`COMPETITION_BRIEF.md`](COMPETITION_BRIEF.md) corrected (`num_holidays = 0` in `SetpointSchedule`); baseline A2 setback strictly gated on `comfort_mode_now == 0`; schedules/bands read dynamically via `BuildingTopologyParser`; continuous `hours_to_comfort` + ambient-adaptive deep-cold setback floor replaces 60-min `comfort_mode_soon`-only trigger.
- **B4 (`RESOLVED`):** Rebalanced `tune = {b2, b5, b8}` (`MAE = 0.055122`, `>5K = 20.10%`, `worst = 18.04 K`) vs `conf = {b1, b4, b7}` (`MAE = 0.060621`, `>5K = 9.30%`, `worst = 11.18 K`); `train_proc` weights hard/extreme weather and Branch C early-stops on balanced `b2` + procedural high-U/low-C buildings.
- **M1 (`RESOLVED`):** Mixed-load AHU logic bans reheat only on zones with `T_z >= lo - 0.15 K` (never starving cold perimeter zones) and sets `T_sa_sp` to the minimum needed cooling setpoint.
- **M2 (`RESOLVED`):** `src/sb_ctrl/topology.py` and `src/sb_ctrl/policies/` have **zero** `smart_buildings` imports (`assert_no_smart_buildings_import` AST test), using vectorized `cv2.connectedComponents` / `scipy.ndimage.label` + `np.bincount` with full room-ID matching fallback.
- **M3 (`RESOLVED`):** `BuildingTopologyParser` dynamically queries `observation_normalization_metadata` and `action_normalization_metadata`, decodes `dow` with `round(...) % 7`, and sanitizes `obs` via `np.nan_to_num` / `np.isfinite`.
- **M4 (`RESOLVED`):** Branch B specifies a bounded/projected 2-node (air + slab) observer and `< 1.5 ms/step` gate on `b2` (`K=9, V=85`) and `(K=12, V=120)`.
- **M5 (`RESOLVED`):** SLURM array tasks write only atomic per-scenario JSONs (zero CSV race) with `--dependency=afterok` gather, per-task `NUMBA_CACHE_DIR` in `${SLURM_TMPDIR:-/tmp}`, and seed-scanning procedural generator handling `< 20 m²` rejections and explicit `CONSTRUCTIONS` + extreme LHS draws.
- **m1 (`RESOLVED`):** Target `< 2.0 ms/step` policy latency (hard `<= 5.0 ms/step`) + full `8,640`-step single-scenario inference-server parity check added to Phases 3 & 5.
- **m2 (`RESOLVED`):** Holiday doc fixed, economizer breakeven simplified to exact electricity ratio (`~0.00322 K/Pa`), and `HeatSourceType.ASHP` mock test added to `stress_test_policy_topology`.
