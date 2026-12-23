# Implementation Plan — NeurIPS 2026 Smart Buildings Competition

**Competition:** Kaggle *Smart Buildings Competition (NeurIPS 2026)* (`neurips-2026-smart-buildings`)  
**Workspace:** `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\`  
**Metric:** MAE vs `0.0` of per-scenario mean rewards: $-\frac{1}{|S|}\sum_{s \in S} \bar{r}_s$, where $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$ (**lower is better**)  
**Evaluation:** `30` unseen scenarios (`6` unseen buildings × `5` unseen weather stations) × `8,640` 5-min steps (`259,200` total steps), Kaggle offline Notebook `<= 9h` (`internet=False`)  
**Verified Evidence Base:** [`COMPETITION_BRIEF.md`](COMPETITION_BRIEF.md), [`reports/eda_summary.json`](reports/eda_summary.json), [`reports/eda_summary.txt`](reports/eda_summary.txt), [`reports/smoke_phase0/smoke_report.json`](reports/smoke_phase0/smoke_report.json), [`IMP_REVIEW.md`](IMP_REVIEW.md), [`CLAUDE_PLAN_REVIEW.md`](CLAUDE_PLAN_REVIEW.md)

---

## 1. Project Layout & Module Contracts

```text
smart-buildings/
├── data/
│   ├── raw/                          # 327 official extracted files + zip (STRICTLY READ-ONLY)
│   └── generated/                    # Generated procedural pools (gitignored/scratch)
│       ├── train_proc/               # Seeds 1001+ (valid >=20 m2) x tune/synthetic strips ONLY
│       └── audit_scenarios/          # LOCKED until Phase 5: 6 audit buildings x 18 unused strips
├── src/sb_ctrl/                      # Non-colliding namespace (avoids shadowing data/raw/smart_buildings)
│   ├── __init__.py
│   ├── io.py                         # Safe env loader, action validator, semantic/active-latency & isolation tester
│   ├── topology.py                   # Self-contained BuildingTopologyParser (ZERO smart_buildings imports, pure-NumPy fallback)
│   ├── observer.py                   # Delay-compensated 2R2C observer + causal zero-occ self-calibration
│   ├── env_utils.py                  # Zero-overhead rollout harness, reward decomposition & kwargs stamping
│   ├── cv.py                         # Frozen 3-tier cross-building x cross-weather splits -> reports/folds.csv
│   ├── experiment.py                 # Idempotent experiment_log.csv (with code_hash/kwargs/split_*) & atomic rollouts
│   └── policies/                     # Causal, topology-invariant Policy implementations (ZERO smart_buildings imports)
│       ├── __init__.py               # Registry incl. named presets (supervisory_v4_tight, supervisory_v4_econ)
│       ├── supervisory.py            # Branch A: Physics-exact supervisory control + warm standby (B1)
│       ├── mpc.py                    # Branch B (legacy/research): Bounded-horizon MPC (5.1-5.5 ms/step; >5ms over gate)
│       └── conservative_shield.py    # Branch D (Slot B hedge, Phase 3F): Decorrelated schedule-only PI + generous pre-heat
├── scripts/
│   ├── eda.py                        # Phase 0 EDA (done)
│   ├── smoke_gateway.py              # Local kaggle_evaluation tune-scenario parity test (action hash + >=576..8640 steps)
│   ├── build_submission.py           # Self-contained `.py` & `.ipynb` bundler with AST isolation verification
│   ├── test_core.py                  # 5-part suite: AST, 6-bld parity, stress tests, determinism, B1 c={0,125} invariance
│   ├── make_folds.py                 # Generates & verifies reports/folds.csv
│   ├── run_eval.py                   # Parallel local/array evaluator + hash/kwargs-verified cache + gather logger
│   ├── generate_procedural.py        # Seed-scanning procedural generator (train_proc extreme bank in Ph3, audit in Ph5 only)
│   ├── optimize_cprime.py            # Branch C' Calibrate-and-Tune LOBO + CVaR optimizer (CMA-ES/BO on Speed sbatch)
│   ├── speed/                        # sbatch scripts & submit_eval.sh (32-CPU shared-cap guard, -t 7-00:00:00, ZERO login compute)
│   └── audit/                        # Phase 5 independent adversarial audit scripts
├── reports/
│   ├── eda_summary.{json,txt}        # Phase 0 EDA summary
│   ├── eda_cache/                    # Cached Phase 0 baseline rollouts
│   ├── smoke_phase0/                 # Phase 0 gateway smoke artifacts
│   ├── folds.csv                     # Frozen 3-tier validation splits
│   ├── experiment_log.csv            # Idempotent run ledger
│   ├── rollouts/                     # Per-run per-scenario breakdown JSONs
│   ├── rollout_cache/                # Atomic per-scenario rollout JSONs
│   ├── submission_decision.md        # Phase 4 portfolio rationale
│   └── pre_submission_audit/         # Phase 5 audit artifacts
├── submissions/                      # Self-contained offline Kaggle notebook(s), weights, DESCRIPTION.md
├── COMPETITION_BRIEF.md
├── IMPLEMENTATION_PLAN.md
├── IMP_REVIEW.md
├── METHODOLOGY_BOARD.html            # Plain-English one-page methodology flowchart board
├── PROJECT_BOARD.html                # Technical one-page project status board
└── PROJECT_BOARD.md
```

### Module Contracts

1. **`src/sb_ctrl/io.py`**:
   - `ensure_simulator_paths()`: Redirects `NUMBA_CACHE_DIR` & `MPLCONFIGDIR` to `tempfile.gettempdir()/smart_buildings_cache` (or per-task `SLURM_TMPDIR` on HPC), forces `matplotlib.use("Agg")`, inserts `data/raw` cleanly onto `sys.path`.
   - `load_scenario_env(scenario_dir)`: Opens `config.gin` inside `contextlib.chdir(DATA_RAW_DIR)`, sets `env.metrics_path = None` and `env._occupancy_normalization_constant = 125.0`, returns `(env, building_meta_data, action_spec)`.
   - `validate_policy_action(raw_action, action_spec)`: Asserts exact dict keys `{"continuous_action", "discrete_action"}`, exact shapes `(3K+2+2V,)` and `(K+1,)`, exact dtypes `float32` and `int32`, `np.all(np.isfinite(...))`, continuous bounds `[-1.0, 1.0]`, and discrete values strictly in `{0, 1}`.
   - `assert_no_smart_buildings_import(module_path)`: AST-scans `topology.py` and all `src/sb_ctrl/policies/*.py` modules to prove zero imports from `smart_buildings` (guaranteeing isolated Kaggle policy-container execution).
   - `stress_test_policy_topology(policy_cls)`: Tests mock `(building_meta_data, action_spec)` specs across: `(K=1, V=1)`, `(K=1, V=10)`, `(K=12, V=120)`, non-contiguous room IDs (`room_3, room_17, ...`), single-AHU z-scored OAT (`ahu_1_*` without `ahs_` prefix), modified action normalizer bounds (`20000 Pa` static pressure), `HeatSourceType.ASHP`-style HWS metadata, `floor_plan=None` / `zone_map=None`, mismatched `zone_map` shapes, `NaN`/extreme clipped obs, determinism across 10 steps, and latency `< 2.0 ms/step` on `(K=12, V=120)`.

2. **`src/sb_ctrl/topology.py`** (100% self-contained, **ZERO** `smart_buildings` imports):
   - **`BuildingTopologyParser`**: Constructed **once** in `Policy.__init__(building_meta_data, action_spec)`:
     - Dynamically reads `K = len(temp_indices)` and `ahu_zone_assignments` (matching `room_N` <-> `VAV_N` regardless of numeric gaps or ordering).
     - Maps every VAV's observation & action indices, every AHU's observation & action indices (`ahu_k_*` or `ahs_ahu_k_*` interchangeably), and HWS observation & action indices.
     - **Dynamic normalization (no hardcoded field groupings or ranges):** Denormalizes every sensor dynamically using `observation_normalization_metadata.get(measurement_name, {"sample_mean": 0.0, "sample_std": 1.0})` (exact measurement-name lookup matching `StandardScoreObservationNormalizer`), and maps every continuous action dynamically via `action_normalization_metadata` (`min_native_value`, `max_native_value`, `min_normalized_value`, `max_normalized_value`).
     - **Safe time & schedule decoding:** Reads `morning_start_hour`, `evening_start_hour`, `comfort_temp_window`, `eco_temp_window` dynamically from `building_meta_data` (never hardcoding `06:00` or `294–297 K`). Looks up `hod_sin_000`/`hod_cos_000` and `dow_sin_000`/`dow_cos_000` by name (tolerant of any `num_hod_features >= 1, num_dow_features >= 1`), decodes `continuous_hour` in `[0, 24)` and `dow = int(np.round(7.0 * angle / (2*pi))) % 7` (preventing float32 `Monday -> Sunday` wraparound), and sanitizes all `obs` inputs with `np.nan_to_num` / `np.isfinite`.
     - **Self-contained vectorized floor-plan geometry:** Uses `cv2.connectedComponents` (with `scipy.ndimage.label` fallback) + vectorized `np.bincount` (zero `smart_buildings` imports, zero Python pixel loops) to extract per-zone `area_share` and `ext_exposure_ratio`; falls back to uniform weights unless every room ID in `ahu_zone_assignments` matches the extracted components. Unit-tested for exact parity against `env.building.simulator.building.room_dict` on all 6 training buildings.

3. **`src/sb_ctrl/env_utils.py`**:
   - **`run_rollout(policy_cls, scenario_dir, max_steps=8640, policy_kwargs=None)`**: Hooks `env.get_reward_info_and_response` so the single call already inside `env.step()` records `(ri, rr)` at `0 ms/step` extra cost. Logs `mean_reward`, `mae_vs_zero`, `mean_p_term`, `mean_c_term`, `mean_e_term`, `max_identity_err < 1e-5`, occupied/unoccupied energy shares, blower/AC/pump/gas W, `% occ oob`, `% occ > 5K`, `worst_occ_excursion_k`, unshifted naive wall-clock hour buckets (`06_09`, `09_12`, `12_16`, `16_19`, `other`), and `policy_ms_per_step` / `sim_ms_per_step`.

4. **`src/sb_ctrl/cv.py`**:
   - Generates frozen [`reports/folds.csv`](reports/folds.csv) across 3 disjoint tiers (`tune`, `conf`, `audit`) + `is_tune_fast` indicator.
   - Automated assertions on every load: zero building overlap across `tune`, `conf`, `train_proc`, and `audit`; zero weather-strip overlap across `tune`, `conf`, and `audit`; `tune ∪ conf` equals exact `30` pairs in `training_set.yaml`; `audit` covers all `18` unused weather strips (`8` `minneapolis_*` + `10` unused strips across the 5 training stations).

5. **`src/sb_ctrl/experiment.py`**:
   - Idempotent upsert into [`reports/experiment_log.csv`](reports/experiment_log.csv) keyed by `run_id` + per-scenario rollout JSONs in `reports/rollouts/<run_id>.json`.
   - SLURM array tasks NEVER write to `experiment_log.csv`; they write ONLY atomic per-scenario JSONs (`tmp -> os.replace`) in `reports/rollout_cache/<run_id>/`, and a single `--gather` job updates `experiment_log.csv`.

---

## 2. Frozen 3-Tier Cross-Building × Cross-Weather Validation Design

| Tier | Buildings | Weather Strips | Count | Purpose & Leakage Boundary | Phase 0 `pid_water` Anchor |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`tune`** (`tune_fast` = `6` scenarios) | `building_train_2`, `building_train_5`, `building_train_8` (`tune_fast` rebalanced 2 per bld: `b8/{atlanta_1,fairbanks_8}`, `b2/{fairbanks_2,phoenix_6}`, `b5/{denver_3,singapore_4}`) | `atlanta_{1,3,6}`, `denver_{3,6,8}`, `fairbanks_{2,5,8}`, `phoenix_{1,4,6}`, `singapore_{1,4,7}` | `15` (`6`) | Controller design, physics ablations, LOBO calibration/tuning. Includes deep cold (`fairbanks_2`, `fairbanks_8`) and hot Phoenix (`phoenix_4`, `phoenix_6`). | **`tune` MAE = `0.055122`** (`p=-0.034975`, `c=0.011889`, `e=0.008259`, `>5K=20.10%`, `unocc_c=14.97%`, worst `b8/phoenix_4 = 0.15254`, `18.04 K` excursion). Old `b8`-skewed `tune_fast` MAE = `0.077772`. |
| **`conf`** (Held-Out Unseen Buildings & Strips) | `building_train_1`, `building_train_4`, `building_train_7` | `atlanta_{2,5,8}`, `denver_{2,5,7}`, `fairbanks_{1,4,7}`, `phoenix_{3,5,8}`, `singapore_{3,6,8}` | `15` | Pre-registered confirmation gate for unseen buildings × unseen weather strips. Zero overlap with `tune`. | **`conf` MAE = `0.060621`** (`p=-0.035717`, `c=0.013138`, `e=0.011766`, `>5K=9.30%`, `unocc_c=13.91%`, worst `b1/fairbanks_1 = 0.30178`, `11.18 K` excursion). |
| **`train_proc`** (Learned Policy Pool — Phase 3) | `tune` buildings (`b2, b5, b8`) + seed-scanned procedural `b_proc_01..12` (valid `>=20 m²` zones scanning from `1001`) | Weighted toward hard `tune` strips (`fairbanks_{2,8}`, `phoenix_{4,6}`, `denver_8`, `singapore_4`) + synthetic extreme-cold/heat strips (NEVER `conf` strips or `minneapolis_*`) | `36–60` | Closed-loop ES/distillation pool for Branch C; early stopping on balanced inner-val (`b2` + 2 procedural high-U/low-C buildings across cold & hot strips). | Generated in Phase 3 under `data/generated/train_proc/`. |
| **`audit`** (**LOCKED until Phase 5**) | `6` fresh procedural buildings (`b_audit_1..6`, seed-scanned from `9001` passing `>=20 m²`, covering named `CONSTRUCTIONS` `heavy_masonry`..`curtain_wall` + extreme LHS material draws, `K=2..10`, `2..4` floors) | **All `18` unused shipped strips:** `minneapolis_{1..8}` + `atlanta_{4,7}`, `denver_{1,4}`, `fairbanks_{3,6}`, `phoenix_{2,7}`, `singapore_{2,5}` (3 strips/building, `>=1` `minneapolis` each) | `18` | Untouched final-audit generalization bank testing unseen buildings, unseen strips, AND unseen climate station (`minneapolis`). Materialized ONLY in Phase 5. | **LOCKED — never evaluated during Phases 3–4.** |

### Pre-Registered Promotion & Pruning Thresholds (Reconciled with `CLAUDE_PLAN_REVIEW.md`)
A candidate controller is evaluated on **`tune-15` + `train_proc` extreme bank** and promoted on **15 `conf` scenarios** (at most 3 pre-registered `conf` looks, each logged) only if:
1. Mean `conf_mae` improves by `>= 0.0005` (or `>= 1.0%` relative once `conf_mae < 0.030`); sub-threshold differences are treated as ties broken toward lower worst-case risk and simplicity,
2. It improves on **`>= 10 / 15` `conf` scenarios** and **`>= 4 / 5` weather stations**,
3. It does **not** degrade `conf_worst_scenario_mae` by `> 0.005` or `conf_occ_gt5k_pct` by `> 1.0` percentage point,
4. Inference speed satisfies preferred **`<= 2.0 ms/step` p95** on large active zones (`b2`/`b5` & `K=12,V=120`) and hard **`<= 5.0 ms/step`** max, keeping total 259,200-step Kaggle wall-clock comfortably within `9.0 h` (noting raw simulator time is `2.7–6.0 h` at `37–84 ms/step`, plus relay overhead measured locally in `smoke_phase3d/parity_report.json` and on Kaggle), and
5. Determinism (`diff == 0.0`), zero `smart_buildings` imports, `B1` `occupancy_normalization_constant in {0, 125}` bitwise invariance, and `np.isfinite` / exact action-spec checks pass.

---

## 3. Orthogonal Policy Branches (Strictly Causal & Topology-Invariant)

### Branch A — Physics-Exact Supervisory & Decoupled Control (`PhysicsSupervisoryPolicy`)
All setpoints, bands, and schedules are read dynamically via `BuildingTopologyParser`:
- **A1 — Boiler-Aware HWS Control & Mixed-Load Anti-Reheat Decoupling (`B1`, `M1`):**
  - **Boiler dynamics (`B1`):** `Boiler.apply_heat_draw` ignores `hws_supervisor_run_command == 0` and heats at `0.5 K/min` (`80 min` from `310 -> 350 K`). Therefore: (1) when HWS is off in cooling/mild weather (`T_out >= 14 °C`), explicitly command `T_hw_sp = min_native` (`310 K`) to eliminate standing-loss burner firing; (2) in heating weather (`T_out < 14 °C` or upcoming pre-heat), pre-charge `T_hw_sp` up to `345–350 K` with exact `(T_target - T_hw_sensor) / 2.5` step lead time (`<= 80 min`) and hold warm across brief daytime lulls.
  - **Mixed-load AHU (`M1`):** Never starve genuinely cold (`T_z < lo`) perimeter zones on a mixed AHU. Prohibit reheat strictly on zones with `T_z >= lo - 0.15 K`, and set AHU `T_sa_sp` to satisfy the worst cooling zone without clamping to `285 K` when mild cooling suffices (minimizing both chiller work and cold-zone reheat penalty).
- **A2 — Zero-Waste Unoccupied Setback & Adaptive Pre-Conditioning (`B3`):**
  - Strictly gate baseline unoccupied setback on `comfort_mode_now == 0` (noting `SetpointSchedule.holidays` is empty while `ZoneOccupant.peek()` skips US holidays; any early afternoon shutoff requires a separate gated `conf` ablation).
  - Compute continuous `hours_to_comfort` from `hod`/`dow`/`morning_start_hour` (never relying solely on the 60-min `comfort_mode_soon` flag). Shut AHUs OFF (`discrete = 0`) when unoccupied outside pre-conditioning, subject to an ambient-adaptive deep-cold overnight floor (`T_floor` rising toward `292.5 K` as `T_out` drops below `0 °C`) so leaky cold buildings never suffer unrecoverable morning cold-starts, and ramp pre-heat / pre-cool smoothly `1–4 h` ahead of `morning_start_hour`.
- **A3 — Quadratic-Tail Risk-Aware Control (`> 5 K` Protection):**
  - Aggregate per-AHU zone errors using risk-weighted worst-zone + quadratic-marginal-gradient weights ($\partial\,\text{shortfall}/\partial T = 1/w$ for $\text{dev} \le w$, $2(\text{dev}-w)/w^2$ for $\text{dev} > w$, $w=5\text{ K}$) plus floor-plan area & exterior-exposure tie-breakers.
- **A4 — Coil-Coupled Heating Airflow & Trim-and-Respond Static Pressure (`B2`):**
  - Exact VAV coil discharge cap (`308.15 K`): compute $Q_{\text{vav}}^*(T_{\text{sa}}, T_{\text{hw}}, \Delta P) = \frac{C_w(\Delta P)\,(T_{\text{hw}} - T_{\text{sa}})}{\rho c_p (308.15 - T_{\text{sa}})}$ whenever `T_sa < T_z`. Modulate heating airflow strictly `<= Q_vav*` (never lift `P_stat` or `damper` past the `308.15 K` saturation knee where extra cold mixed air actively cools the zone!) and scale `reheat_valve` to match delivered heat without exceeding `308.15 K`.
  - In cooling mode, open dampers toward `1.0` first before raising `P_stat` above `min_static_pressure` (`200 Pa`), cutting fan power $Q \cdot P_{\text{stat}}$.
- **A5 — Exact Electricity-Breakeven Economizer & TOU/Carbon Thermal-Mass Shifting (`m2`):**
  - Economize using exact electricity ratio $T_{\text{ret}} - T_{\text{out}} > P_{\text{stat}} \cdot \text{COP} / (\eta_{\text{fan}} \rho c_p)$ (`~0.00322 K/Pa`), mixing proportionally toward cooling `T_sa_sp` (`>= lo`).
  - Use TOU (`16/18/20 c/kWh`) and hourly grid carbon (`87.8–104.7 kg/MWh`) strictly for gentle pre-cooling bias inside `[lo, hi]` before afternoon peak hours.

### Branch B — Legacy Bounded-Horizon MPC (`mpc.py` — Pruned unless Vectorized `< 5 ms`)
- **Status (Audit M5/M6):** Enumerates step-0 candidates with H=6 heuristic rollouts and hits `5.10 ms/step` on `b2/fairbanks_2` (`5.49 ms/step` active `K=12,V=120`, violating the `< 5.0 ms` hard gate) while sharing `supervisory.py` HWS/holiday/freeze heuristics and losing to `v4` on `tune_fast` (`0.010124` vs `0.009435`). Non-promotable as-is; retained as research baseline only.

### Branch C' — "Calibrate-and-Tune" Physics + Low-Dim Robust Optimization (Replaces Neural ES Residual)
Audit (`CLAUDE_PLAN_REVIEW.md` §4.5, §5.1, O1–O5) proved comfort regret is already only `~3%` of MAE while energy/carbon physics dominate (`~97%`), boiler pre-charge losses are `< 1%`, and weight-space neural ES (`3–8k` CPU-hours across `3` real tune buildings) has high overfit risk. Replaced with **C′**:
- **O2 (Causal Self-Calibrating 2R2C Observer):** Fix `alpha` to exact CV air capacity when `floor_plan_matched`, upgrade the slab node from fixed `beta=0.08` filter to true energy-balance `C_m dT_m = g_m (T_a - T_m) dt`, identify `tau` online across `{1.5, 2.5, 4, 6, 8} h`, initialize `ahu_max_flow_est = sum(q_max)`, and learn damper/pressure/recirc floors from telemetry (fixes M1/m4/m5).
- **O3 & M4 (Capacity-Aware Setback & Recovery + Extreme Bank):** Derive recovery start lead directly from identified `tau`/UA and true `q_net_max(T_out)` capacity cap (`~17.2 kW/VAV` at `-42 °C`) with extended 4–6 h cap in deep cold, replace the conditional 283 K freeze guard with an ambient/`tau`-adaptive floor, and build `train_proc` extreme-cold/heat strips (`-15/-20 K`, `+8 K` on tune strips).
- **O1 (Ventilation-Debt Cost & Heating Duty-Cycling):** Penalize `lam_gas * sum_inband g_min,z * (T_z - T_mix)` from mandatory 30% outdoor air so heating AHUs pulse at full `308.15 K` discharge rather than idling at continuous minimum airflow.
- **O4 & m1/m5/m6/O5:** Compute exact combined-denominator `lam_elec`/`lam_gas`, add pump `C_w * dP` term, detect zero-lag ASHP mode, bound true headroom with an offline `tune`-only oracle (`O5`), and run CMA-ES / Bayesian optimization over ~10 physical knobs validated by leave-one-building-out (LOBO) + `CVaR_20%`.

### Branch D — Decorrelated Conservative Hedge (`ConservativeSchedulePIPolicy`, Slot B Candidate)
- Strictly **decorrelated** from Slot A by construction (addresses M5): shares NONE of Slot A's model nowcast, occupancy-driven comfort-hour shutoff (`warm_standby`), `2.5 h` recovery lead cap, or conditional `283 K` floor. Uses schedule-only comfort mode, lagged-sensor PI with `0.4–0.5 K` safety margin, generous fixed pre-heat (`4 h` below `0 °C`, `2 h` otherwise), ~`288 K` night floor, and verified coil-coupled max-discharge heating. Selected for Slot B only if it beats Slot A on `conf` worst-3 CVaR or `train_proc` extremes.

---

## 4. Compute & Speed HPC Workflow (Zero Compute on Login Nodes)

- **Local Workstation (`20c`, `63.5 GB` RAM):** Unit tests (`scripts/test_core.py`), local gateway parity (`scripts/smoke_gateway.py`), submission bundling (`scripts/build_submission.py`).
- **Speed HPC (`speed.encs.concordia.ca`, partition `ps`):**
  - **Login node (`speed-submit*`) = STRICT ZERO COMPUTE:** only `scp`, `sbatch`, `squeue`, `sacct`, `scancel`, `mkdir`, small `ls`, and `bash -s` metadata checks (`tcsh` default shell: NEVER emit `2>&1` or `2>/dev/null` directly in bare `ssh speed "..."`).
  - **Walltime & 32-CPU Shared Cap Override:** Explicitly retain `#SBATCH -t 7-00:00:00` on all `.sbatch` files per user global rule (overriding `CLAUDE_PLAN_REVIEW.md` m8's `02:00:00` suggestion). All submissions go through `scripts/speed/submit_eval.sh`, which sums active CPUs across **all** running `o_iseri` SLURM jobs (`squeue -u $USER -t R`), enforces `<= 32` shared CPUs via `--array=0..N%CAP`, chains dependent `--dependency=afterok` gather jobs automatically, and cleans per-task `SLURM_TMPDIR` via `trap 'rm -rf "$TASK_CACHE"' EXIT`.
  - **Master Ledger:** Local `reports/experiment_log.csv` is authoritative; every rollout stamps `policy_kwargs`, `code_hash`, `git_sha`, `policy_max_ms_per_step`, split-neutral `split_*` columns, and keeps `conf_*` strictly blank unless `conf` scenarios were run.

---

## 5. Phase Gates Through Submission (Phases 3–6)

- **Phase 3A:** Core infrastructure (`io.py`, `topology.py`, `env_utils.py`, `cv.py`, `experiment.py`, `make_folds.py`, `run_eval.py`), Speed HPC `setup_speed.sbatch`, and Branch A v1 (`supervisory_v1`) verified on `tune_fast`.
- **Phase 3D-0 & 3D-1:** Resolve `CLAUDE_PLAN_REVIEW.md` blockers (B1 occupancy self-calibration + warm standby + m2 prefix + m3 relative thresholds; B2 full 8,640-step tune-scenario gateway parity + ready-to-upload Kaggle notebook `submissions/sub_phase3d_supervisory_v4_tight.ipynb`), fix M3 reproducibility metadata (`code_hash`, `policy_kwargs`, split-neutral ledger), rebalance `tune_fast` (M2), and re-baseline `v4*` + `mpc_v2` on full 15-scenario `tune`.
- **Phase 3D-2 & 3E:** Implement O2/M1 self-calibrating energy-balance 2R2C observer (`tau` bank) + M4/O3 capacity-aware setback/recovery + `train_proc` extreme bank + O1 ventilation-debt & duty-cycling + m1/m5/m6 + O5 oracle bound + O4 LOBO+CVaR tuning (`Branch C'`).
- **Phase 3F & 4:** Build decorrelated Slot B (`Branch D`), stress test across edge `(K, V)`, missing `floor_plan`, extreme cold/heat, confirm once on `conf` (`<= 3` looks), and select **2-Slot Portfolio** -> `reports/submission_decision.md`.
- **Phase 5:** Materialize locked 18-scenario `audit` bank (`minneapolis_{1..8}` + `10` unused strips × `6` procedural buildings), full adversarial audit (`scripts/audit/verify_artifacts.py`, full 259,200-step runtime budget `<= 9h`, inference-server parity) -> `PRE_SUBMISSION_REVIEW.md` (`GO`).
- **Phase 6:** Self-contained Kaggle notebook(s) under `submissions/` + `DESCRIPTION.md`, `PROJECT_BOARD.md`, `PROJECT_BOARD.html`, `METHODOLOGY_BOARD.html`, and `Prompt/smart_buildings_prediction_prompt.md`.

---

## 6. Execution Process Log & Post-First-Trial Continuation Plan (Updated 2026-12-01)

### Completed Process Log (Phases 0–5 & Phase 6 Packaging)
- **Phases 0–2 (`DONE`):** Verified simulator physics, determinism, and `pid_water` anchor (`0.057872` overall / `0.055122` `tune-15` / `0.060621` `conf-15`); closed internal (`IMP_REVIEW.md`) and independent (`CLAUDE_PLAN_REVIEW.md`) plan review gates.
- **Phase 3–4 (`DONE`):** Built and locked `src/sb_ctrl/` (`code_hash = 153a43253d69995a`), verified `scripts/test_core.py` (`5/5 PASS`) and `8,641`-step gateway parity (`abs_diff <= 9.42e-11`), ran clean `tune-15` and 8-scenario `train_proc` sweeps on Speed HPC, confirmed once on held-out `conf-15` (`15/15` wins vs `pid_water`), and locked the 2-slot portfolio in `reports/submission_decision.md`:
  - **Slot A (Primary — `sub_final_slotA_v4_tight.ipynb`):** `tune-15 = 0.006347`, `train_proc = 0.025572` (`CVaR20 0.045204`), `conf-15 = 0.008289` (`7.31×` vs PID, `0.21% >5K`), `audit-18 = 0.006668` (`0.00% >5K`), `1.15 ms/step` active latency.
  - **Slot B (Hedge — `sub_final_slotB_v5_econp.ipynb`):** `tune-15 = 0.006346` (`8.69×` vs PID), `train_proc = 0.025415` (`6/8` wins vs Slot A), `conf-15 = 0.008927` (`5/6` Phoenix/Singapore), `audit-18 = 0.006847` (`0.00% >5K`), `1.76 ms/step` active latency.
- **Phase 5 (`DONE`):** Untouched `audit-18` generalization passed (`0.00% >5K` for both slots), `scripts/audit/verify_artifacts.py` passed (`PASS`, 7 embedded modules each, zero `smart_buildings` AST imports), `PRE_SUBMISSION_REVIEW.md` = `GO`, and independent `CLAUDE_FINAL_AUDIT_REVIEW.md` = `GO_UPLOAD` (`0` blockers).
- **Phase 6 Pre-Upload Deliverables (`SUBMITTED` 2026-12-01; Public LB A `0.01032` / B `0.01046`):**
  - Locked standalone bundles (`submissions/sub_final_slotA_v4_tight.ipynb`, `submissions/sub_final_slotB_v5_econp.ipynb`) verified intact without repackaging.
  - Created plain-English one-page methodology flowchart board [`METHODOLOGY_BOARD.html`](METHODOLOGY_BOARD.html) alongside [`PROJECT_BOARD.html`](PROJECT_BOARD.html).
  - Updated [`Prompt/smart_buildings_manager_prompt.md`](Prompt/smart_buildings_manager_prompt.md) for the first Kaggle submission trial via Claude Code (Kaggle MCP/CLI if kernel-push is available, otherwise Kaggle Notebook UI with `Internet = OFF`, CPU).

### Active Checkpoint & Post-First-Trial Continuation Plan
1. **First-Trial Upload (`SUBMITTED` 2026-12-01 via Kaggle CLI):** Both offline notebooks were pushed and scored on Kaggle with `Internet = OFF` and CPU (`kaggle_push/slot{A,B}/` carry a one-cell path-only `SB_COMPETITION_DATA_DIR` shim; locked `submissions/sub_final_*` and `src/sb_ctrl/` remain unchanged): Slot A `sb-final-slota-v4-tight` v2 (ref `59216721`, commit `atlanta_2` `712 s`) scored **Public LB `0.01032`**, and Slot B `sb-final-slotb-v5-econp` v1 (ref `59217058`, commit `atlanta_2` `730 s`) scored **Public LB `0.01046`**. Hidden-set submit-to-scored runtime took `~6.1–6.3 h` including queue time (`<= 9 h` cap). Because exactly 2 submissions exist, both automatically count as the final entries unless additional submissions are made (requiring Kaggle UI re-selection before `Jan 15, 2027`).
2. **Continue After First Trial (`2026-12-02` Leaderboard Snapshot & Round 2 Pack Ready; Up to 5 Submissions/Day Until Jan 15, 2027):** Public LB check (`2026-12-02`) puts `orcunkoral` at **Rank `490 / 689`** (`0.01032` vs median `0.00986`, top 25% `0.00963`, top 10% `0.00919`, 1st `0.00837`). Because comfort accounts for only ~3–5% of `v4_tight`'s error while energy + carbon is ~95–97% (with ~25% spent unoccupied), Round 2 targets architectural energy savings (discrete ON/OFF cycling, empty-building coasting, multi-step thermal-mass arbitrage, and hybrid/learned residuals):
   - Authored 5 copy-paste-ready **deep research prompts** in [`Prompt/deep_research_prompts.md`](Prompt/deep_research_prompts.md) (literature/CityLearn scan, switched ON/OFF fan/boiler physics, multi-step Economic MPC & occupancy risk, zero-shot topology-invariant ML/hybrid residuals, and deep-cold tails + `$15,000` Paper Track).
   - Keep the locked first-trial bundles archived untouched, run an energy-bucket + true multi-step lower-bound diagnostic first, resolve `CLAUDE_FINAL_AUDIT_REVIEW.md` §7 item 5 (`m6` ASHP latch, Slot B deep-cold driver isolation, `verify_artifacts.py` hardening, `submit_eval.sh` pending-CPU cap), and gate every new `v6` candidate through clean cross-building validation before submitting.
