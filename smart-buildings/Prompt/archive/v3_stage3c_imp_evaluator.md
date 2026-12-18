# Version 3 (`v7`) Stage 3C Post-Sweep IMP Supervisor Evaluator Prompt

> **Purpose:** Independent, adversarial, **read-only** multi-LLM audit (Claude / Gemini / DeepSeek / GPT) of our completed **Stage 3C (`v3_stage3c_stack`, `464/464` full 30-day `sbsim` runs)** results and live `src/sb_ctrl_v3/` implementation (`code_hash = 2e740845abcfd609`).
> **Core Decision Needed from You:** Should we **(A) `RUN_STAGE3C2_THEN_STAGE3E`** — execute one targeted, `<= 16`-config (`~1.5 h` on Speed `ps`) Stage 3C-2 refinement sweep to unlock clean `PASS` stacked gains (`~-1.9% to -2.2%` `J_rel`, `~-2.8% to -3.1%` `tune15`, `-0.7%` `hotCE`, `29/29` wins) before locking one-shot holdouts — OR **(B) `FREEZE_FOR_STAGE3E`** — immediately pre-register and run one-shot `conf-15` / `audit-18` on our #1 Stage 3C `PASS` config (`v7c_07_qcm_cl273_lock1`)?

---

## 0. Role, Ground Rules & Read-Only Boundaries

Act as an **Independent Principal Kaggle Competition Grandmaster & Building-Physics Control Auditor**. Be skeptical, quantitative, and adversarial. Verify every claim directly against the codebase and `reports/sweeps/` artifacts on disk — do **not** trust summaries uncritically.

- **Workspace root:** `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`
- **STRICT READ-ONLY AUDIT:**
  - Do **NOT** modify any file in `src/`, `scripts/`, `reports/`, `data/raw/`, `submissions/`, or `kaggle_push*`.
  - Do **NOT** touch, evaluate, or peek at holdout splits **`conf-15`** or **`audit-18`** (`0` holdout touches so far — both remain sealed until `reports/v3_preregistration.md` is locked).
  - Do **NOT** launch any Speed HPC (`sbatch`), SSH, or Google Colab jobs.
  - You **may** run tiny local read-only inspections (`git status`, reading files with line numbers, small Python checks on existing `reports/sweeps/*/summary.json`, or `pytest tests/test_v3_core.py`).
  - Optionally save your final report to `V3_STAGE3C_IMP_REVIEW_<MODEL>.md` in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/` (or print it cleanly in chat).

---

## 1. Competition Context & Locked Anchors

- **Competition:** Kaggle *Smart Buildings Competition (NeurIPS 2026)* (`neurips-2026-smart-buildings`), deadline **`2027-01-15 23:59 UTC`** (~29 days remaining), **2-slot** final private leaderboard selection (`Slot A` + `Slot B`).
- **Metric:** Lower is better — mean episode MAE vs `0.0` of normalized reward (`0.6 * comfort_regret + 0.2 * energy_cost + 0.2 * carbon_cost`), where comfort regret is linear in zone temperature excursion up to `5.0 K` and quadratic above `5.0 K`, normalized by total occupancy `O_tot` (so a lone occupant in a `>5 K` zone incurs full-building penalty).
- **Kaggle Runtime Limit:** Hard **`9.0 h`** cap across 30 hidden 30-day (`8,640`-step) scenarios (`259,200` total steps). The `sbsim` simulator itself consumes `~6.0–6.2 h` on Kaggle CPU, leaving a strict policy budget of **`<= 5.0 ms/step`** (ideally `<= 3.0 ms/step`).
- **Locked Submissions on Kaggle (Immutable):**
  - **V1 (`59216721`):** Public LB **`0.01032`** — strictly dominated by V2 on every dev/holdout/stress bank; slated for retirement from Slot B once V3 validates.
  - **Locked V2 (`59272988`):** Public LB **`0.01013`** (`-1.84%` vs V1; `src/sb_ctrl/`, `code_hash = 2992711848bcfa11`, immutable).
    - Local V2 baselines: `tune-15 = 0.006076`, **`conf-15 = 0.008051` (`0.00% >5K`)**, **`audit-18 = 0.006333` (`0.00% >5K`)**.
    - Why V2 attenuated from `tune-15` (`-4.28%` vs V1) to Public LB (`-1.84%`): `68.0%` of V2's `tune-15` gain came from 3 cold gas-boiler Fairbanks/Denver scenarios, while hot/humid cooling scenarios moved only **`-1.45%`**.
- **Trial 3 (`v7`) Sibling Package:** `src/sb_ctrl_v3/` (`commit 568365f`, `code_hash = 2e740845abcfd609`).
  - Local tests verified: `tests/test_v3_core.py` `8/8 PASS` (stress benchmark `(K=12, V=120)`: `mean = 1.943 ms/step`, `p99 = 5.207 ms/step`), `tests/test_speed_sweep_harness.py` `3/3 PASS`.
  - Compute remaining: `1,777.44 CU` Colab (`0` active sessions), Speed HPC `ps` partition (`0/32` CPUs currently active).

---

## 2. Unlocked Dev Bank (`29` Full 30-Day Scenarios) & Fail-Closed Gates

All 4 Speed sweeps (`1,682` full `8,640`-step `sbsim` rollouts) used the exact same **29 unlocked dev scenarios** (`reports/sweeps/v3_stage3c_stack/manifest.json`):
- **Composition:** `tune-15` (`15`) + `v2_stress` (`6`: `ashp_fairbanks`, `ashp_atlanta`, `hot_riyadh_p10k`, `shift_sched_0820`, `cold_heavy_m15k`, `light_steel_minn`) + `train_proc` (`8`: procedural extreme cold/tight/shifted/omit-floorplan stress strips).
- **4-Regime Balance:** `hot_cooling = 8`, `mild_shoulder = 7`, `cold_boiler = 11`, `ashp_ood = 3`.
- **Primary Ranking Objective:** Equal-weight 4-regime relative MAE delta `J_rel%` (`0.25 * mean_hot + 0.25 * mean_mild + 0.25 * mean_cold + 0.25 * mean_ashp`), reported alongside `J_abs%`, `tune15%`, 5-station deltas (`atl`, `den`, `fai`, `phx`, `sin`), paired bootstrap `P(beat V2)`, `hotCE%`, `unoccCE%`, and `06_09` morning regret.
- **Fail-Closed Dev Gates (`scripts/summarize_sweep.py:209-221`):**
  1. `REGIME_REGRESS`: Reject if **any** of the 4 regimes OR 5 tune stations regresses `> +0.50%`.
  2. `HOT_CE_REGRESS`: Reject if `hot_ce_delta_pct > 0.0%`.
  3. `NEW_GT5K`: Reject if `new_gt5k_scenarios > 0` **OR** `worse_gt5k_scenarios > 0` (`cand_pct_gt5k > anchor_pct_gt5k + 1e-6`).
  4. `WORSTK_TAIL`: Reject if `worst_k_delta_max > +0.50 K` across any of the 29 scenarios.
  5. `LATENCY`: Reject if mean `policy_ms_per_step > 5.0 ms`.

---

## 3. Cumulative Evidence: Sweeps 1–3 (`1,218` Runs) -> What Was Decisively Killed

Before Stage 3C, three complete 29-scenario sweeps established exact V2 anchor parity (`max_abs_mae_diff = 0.0`) and killed multiple dead-end hypotheses:

1. **Sweep 1 — `v3_night1_v2_kwargs` (`21` configs, `609/609` runs, `reports/sweeps/v3_night1_v2_kwargs/summary.md`):**
   - Best `PASS`: `c11_ksig_085` (`J_rel = -0.04%`, `tune15 = -0.05%`, `16/29` wins).
   - **Killed as standalone V2 knob tweaks:** `c02_elec_100` (`+0.15%`, `REGIME_REGRESS`), `c19_all_weights_100` (`+0.51%`, `dWK +3.49 K`), `c08_mfloor_008` (`J_rel = +0.03%`, **`tune15 = +0.26%`**, `REGIME_REGRESS`, despite `hotCE = -0.33%`), `c15_plock_000` (`-0.27%` but `dWK = +1.13 K`), `c16_pbuf_lock_000` (`+1.05%`, `3` new `>5K`).
2. **Sweep 2 — `v3_stage3b_loi` (`11` configs, `319/319` runs, `reports/sweeps/v3_stage3b_loi/summary.md`):**
   - `v7_04_L4_only`: `PASS` (`J_rel = -0.05%`, `tune15 = +0.02%`, `hotCE = -0.04%`).
   - `v7_05_L5_only`: `J_rel = -0.37%`, `tune15 = -0.45%`, `hotCE = -0.24%`, `26/29` wins, `REJECT:NEW_GT5K` (`worse5k = 1`).
   - **Killed:** `v7_03_L3_only` (`200 Pa` duty cycling: `+0.01%`, `HOT_CE_REGRESS`), `v7_02_L2_only` (EoD coast: `+4.30%`), `v7_01_L1_only` (initial `L1`: `+6.97%`).
3. **Sweep 3 — `v3_stage3b_v2` (`10` configs, `290/290` runs, `reports/sweeps/v3_stage3b_v2/summary.md`):**
   - **Killed:** `L1_wake` (`+5.92%` to `+7.23%` regression, `2` new `>5K`, `dWK +4.30 K`), `L2_eod_only` (`-0.02%`, `NEW_GT5K`), hardcoded `263.15 K` holiday cutoff (`v7b_01_L5_fixed`: `+0.03%`, `REGIME_REGRESS`).
   - **Breakthrough discovery:** `v7b_02_L1_obs_only` (`-0.99%` `J_rel`, `-1.64%` `tune15`) and `v7b_05_L1_lock1step` (`-1.36%` `J_rel`, `-2.01%` `tune15`, `27/29` wins, rejected only on cold-morning `worse5k` / `dWK +0.57 K`) proved that **V2's 1-step observer lag on scheduled internal/solar gains (`cm_now`) + conservative `0.25 h` arrival lock** was the hidden hot/mild-climate bottleneck!

---

## 4. Full Verified Stage 3C Results (`v3_stage3c_stack`, `464/464`, `code_hash = 2e740845abcfd609`)

- **Source files:** `reports/sweeps/v3_stage3c_stack/summary.{md,json}`, `reports/sweeps/v3_stage3c_stack/manifest.json`.
- **Anchor parity:** `{'checked_scenarios': 29, 'max_abs_mae_diff': 0.0}` (`16/16` complete, `0` failed).

### Table 4A: All 16 Stage 3C Configs (Full 29-Scenario Metrics)

*(Note on `r0609%` sign — see Disclosure A: positive `+24.29%` = **24.29% REDUCTION** in `06:00–09:00` morning comfort regret.)*

| Config | Status | `J_rel%` | `tune15%` | `P(beat)` | `W29 (t15)` | `hotCE%` | `unoccCE%` | `r0609%` | `n5/w5` | `dWK` | `pol_ms` | Regimes `(hot, mild, cold, ashp)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v7c_07_qcm_cl273_lock1`** | **`PASS`** | **`-1.47%`** | **`-2.34%`** | `1.000` | `23 (15)` | `-0.14%` | `-1.07%` | `+24.29%` | `0/0` | `+0.34` | `2.69` | `(-2.71, -3.07, -0.06, -0.04)` |
| **`v7c_03_qcm_ff100`** | **`PASS`** | **`-1.38%`** | **`-2.25%`** | `1.000` | `24 (15)` | `-0.08%` | `-0.39%` | `+26.79%` | `0/0` | `+0.17` | `3.01` | `(-2.62, -2.82, -0.07, +0.00)` |
| **`v7c_02_qcm_ff85`** | **`PASS`** | **`-1.32%`** | **`-2.17%`** | `1.000` | `22 (14)` | `-0.07%` | `-0.34%` | `+25.90%` | `0/0` | `+0.17` | `2.80` | `(-2.55, -2.66, -0.06, +0.00)` |
| `v7c_00_v2_anchor` | `PASS` | `+0.00%` | `+0.00%` | `0.000` | `0 (0)` | `+0.00%` | `+0.00%` | `+0.00%` | `0/0` | `+0.00` | `2.42` | `(+0.00, +0.00, +0.00, +0.00)` |
| `v7c_13_stack_qcm_mfloor08` | `REJECT:NEW_GT5K` | **`-1.91%`** | `-2.73%` | `1.000` | `28 (15)` | **`-0.70%`** | `-2.61%` | `+16.37%` | `0/1` | `+0.34` | `2.69` | `(-3.06, -3.60, -0.42, -0.55)` |
| `v7c_10_stack_qcm_L5` | `REJECT:NEW_GT5K` | **`-1.84%`** | **`-2.82%`** | `1.000` | **`29 (15)`** | `-0.36%` | `-2.51%` | `+25.03%` | `0/1` | `+0.34` | `2.71` | `(-2.93, -3.59, -0.47, -0.38)` |
| `v7c_11_stack_qcm_L4_L5` | `REJECT:NEW_GT5K` | `-1.83%` | `-2.79%` | `1.000` | **`29 (15)`** | `-0.43%` | `-2.48%` | `+24.70%` | `0/1` | `+0.37` | `2.82` | `(-2.91, -3.66, -0.47, -0.28)` |
| `v7c_14_stack_decomp_mfloor08` | `REJECT:NEW_GT5K` | `-1.58%` | `-2.19%` | `1.000` | `26 (14)` | `-0.69%` | `-3.68%` | `+5.18%` | `0/2` | `+0.37` | `2.83` | `(-2.28, -2.92, -0.39, -0.73)` |
| `v7c_12_stack_decomp_L4_L5` | `REJECT:NEW_GT5K` | `-1.58%` | `-2.30%` | `1.000` | `27 (15)` | `-0.44%` | `-3.38%` | `+14.49%` | `0/2` | `+0.45` | `3.07` | `(-2.21, -3.15, -0.31, -0.65)` |
| `v7c_09_stack_decomp_L5` | `REJECT:NEW_GT5K` | `-1.57%` | `-2.34%` | `1.000` | `27 (15)` | `-0.38%` | `-3.46%` | `+14.69%` | `0/2` | `+0.36` | `2.79` | `(-2.20, -3.13, -0.32, -0.64)` |
| `v7c_15_stack_decomp_lock0_buf25` | `REJECT:NEW_GT5K,WORSTK_TAIL` | `-1.36%` | `-1.86%` | `1.000` | `22 (12)` | `-0.82%` | `-7.12%` | `-2.07%` | `0/3` | `+1.15` | `2.89` | `(-2.03, -2.42, -0.22, -0.75)` |
| `v7c_08_qcm_cl273_lock0` | `REJECT:WORSTK_TAIL` | `-1.31%` | `-2.12%` | `1.000` | `23 (15)` | `-0.17%` | `-1.42%` | `+24.04%` | `0/0` | `+0.53` | `2.58` | `(-2.41, -2.81, -0.03, -0.01)` |
| `v7c_06_decomp_cl273_lock1` | `REJECT:NEW_GT5K,WORSTK_TAIL` | `-1.20%` | `-1.86%` | `0.996` | `25 (15)` | `-0.15%` | `-1.94%` | `+14.34%` | `0/1` | `+0.52` | `2.74` | `(-1.97, -2.61, +0.10, -0.32)` |
| `v7c_05_decomp_cl268_lock1` | `REJECT:NEW_GT5K,WORSTK_TAIL` | `-1.20%` | `-1.88%` | `0.996` | `24 (15)` | `-0.15%` | `-2.09%` | `+13.86%` | `0/1` | `+0.57` | `2.56` | `(-1.97, -2.70, +0.10, -0.22)` |
| `v7c_04_decomp_coldsafe` | `REJECT:NEW_GT5K,WORSTK_TAIL` | `-1.00%` | `-1.68%` | `0.991` | `23 (13)` | `-0.08%` | `-1.22%` | `+16.55%` | `0/1` | `+0.97` | `2.67` | `(-1.90, -1.97, +0.11, -0.25)` |
| `v7c_01_L5_238K` | `REJECT:NEW_GT5K` | `-0.37%` | `-0.45%` | `1.000` | `26 (12)` | `-0.24%` | `-1.55%` | `+0.39%` | `0/1` | `+0.24` | `2.18` | `(-0.23, -0.47, -0.42, -0.36)` |

### Table 4B: Exact Tune-15 Station Deltas & Config Kwargs (Key Candidates)

| Config | Kwargs (non-default) | `atl` | `den` | `fai` | `phx` | `sin` | `maxWK` | `p05 / p50 / p95` (`J_abs`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `v7c_07_qcm_cl273_lock1` (`PASS`) | `enable_l1_qcm_ff=True, precond_arrival_lock_h=0.085, cold_lock_t_out_k=273.15` *(uses default `qcm_ff_warm_gain=0.85`!)* | `-4.01%` | `-2.10%` | `-0.36%` | `-3.07%` | `-4.47%` | `8.06 K` | `-1.21% / -0.74% / -0.42%` |
| `v7c_03_qcm_ff100` (`PASS`) | `enable_l1_qcm_ff=True, qcm_ff_warm_gain=1.0` | `-3.98%` | `-1.52%` | `-0.39%` | `-2.95%` | `-4.49%` | `8.06 K` | `-1.17% / -0.70% / -0.39%` |
| `v7c_10_stack_qcm_L5` (`w5=1`) | `v7c_07` + `enable_l5_safe_holiday=True` | `-4.53%` | `-2.75%` | `-0.95%` | `-3.27%` | `-4.91%` | `8.06 K` | `-1.58% / -1.12% / -0.81%` |
| `v7c_11_stack_qcm_L4_L5` (`w5=1`) | `v7c_10` + `enable_l4_outlier_p_and_admm=True` | `-4.60%` | `-2.78%` | `-0.89%` | `-3.18%` | `-4.90%` | `8.06 K` | `-1.57% / -1.10% / -0.79%` |
| `v7c_13_stack_qcm_mfloor08` (`w5=1`) | `v7c_10` + `margin_floor_k=0.08` | **`-4.86%`** | `-2.20%` | `-0.79%` | `-3.18%` | **`-5.02%`** | **`7.95 K`** | `-1.61% / -1.13% / -0.80%` |
| `v7c_01_L5_238K` (`w5=1`) | `enable_l5_safe_holiday=True` *(default `l5_polar_standby_k=238.15`)* | `-0.48%` | `-0.57%` | `-0.57%` | `-0.21%` | `-0.41%` | `8.06 K` | `-0.47% / -0.38% / -0.30%` |

---

## 5. Mandatory Forensic Disclosures (Inspect These Files Directly!)

1. **Disclosure A — Sign Convention of `regret_06_09_delta_pct`:**
   - In `scripts/summarize_sweep.py:25-28,165-180,241`, `mean_norm_regret_by_hour["06_09"]` is a **negative** reward term (`anchor = -0.003967`, `v7c_03 = -0.002905`). Thus `r0609 = +26.79%` means a **`26.79%` REDUCTION** in morning comfort regret (and `building_train_5/singapore_4` OOB steps fell from `19.43% -> 3.04%`, `-4.89%` MAE; `phoenix_6` comfort regret fell `77%`, `-3.10%` MAE).
2. **Disclosure B — Zero Cold-Tail Impact in `v7c_07` & `v7c_03`:**
   - Every `max_dWK` bump in the passing configs occurs far below `5.0 K` in warm/mild climates:
     - `v7c_03_qcm_ff100`: max `dWK = +0.17 K` is `building_train_8__denver_6` (`0.74 -> 0.91 K`, `dMAE = -3.52%`).
     - `v7c_07_qcm_cl273_lock1`: max `dWK = +0.34 K` is `building_train_5__singapore_4` (`0.75 -> 1.10 K`, `dMAE = -4.72%`).
3. **Disclosure C — Exact Single-Scenario Root Cause of `REJECT:NEW_GT5K` (`w5 = 1`) on `v7c_01`, `v7c_10`, `v7c_11`, `v7c_13`:**
   - Only 4 of 29 anchor scenarios have `pct_occ_steps_gt5k > 0`. Exact cached metrics for all 4:

| Scenario | `v7c_00_v2_anchor` (`pct5k / wk / mae`) | `v7c_07_qcm_cl273_lock1` (`PASS`) | `v7c_01_L5_238K` (`w5=1`) | `v7c_10_stack_qcm_L5` (`w5=1`) | `v7c_13_stack_qcm_mfloor08` (`w5=1`) |
|---|---|---|---|---|---|
| `building_train_2__fairbanks_2` | `0.1282% / 5.97 K / 0.01061` | `0.1282% / 5.97 K / 0.01057` | `0.1282% / 5.97 K / 0.01055` | `0.1282% / 5.97 K / 0.01050` | `0.1282% / 5.98 K / 0.01057` |
| **`proc_shift__b2_fairbanks_m15k` (`-57 °C`)** | `3.1731% / 8.06 K / 0.02374` | `3.1731% / 8.06 K / 0.02374` | **`3.3013%` (+4 steps)** `/ 8.06 K / 0.02364` | **`3.2692%` (+3 steps)** `/ 8.06 K / 0.02364` | **`3.7821%` (+19 steps)** `/ 7.95 K / 0.02367` |
| `proc_shift__b8_fairbanks_m18k` | `0.0642% / 5.46 K / 0.04690` | `0.0642% / 5.46 K / 0.04688` | `0.0642% / 5.57 K / 0.04659` | `0.0642% / 5.57 K / 0.04660` | `0.0642% / 5.45 K / 0.04665` |
| `proc_tight__fairbanks_cold` | `0.0321% / 5.56 K / 0.01997` | `0.0321% / 5.56 K / 0.01996` | `0.0321% / 5.56 K / 0.01986` | `0.0321% / 5.56 K / 0.01986` | **`0.0000% / 0.76 K`** `/ 0.01985` |

   - **Mechanism (`observer_v3.py:257-306`, `switched_mpc_v7.py:1016-1025,1066-1071`):**
     - On `v7c_10` / `v7c_01`, `L5`'s `1/V` gate enters Stage-1 holiday standby (`sb_pad = 1.8 K`) `~2 h` earlier than V2's `min(8.0, 0.35*V)` gate on a real holiday in `-57 °C` Fairbanks (`b2`, `V=37`), plus `all_departed_full` stays enabled below `238.15 K`. That saves `-0.42%` total MAE on `b2_fairbanks_m15k` and leaves `worst_k = 8.055 K` unchanged, but adds `+3` `>5K` steps on the saturated post-holiday recovery morning.
     - On `v7c_13`, `margin_floor_k = 0.08` applies **symmetrically** to both cooling (`zhi_t`) and cold heating (`zlo_t`) (`switched_mpc_v7.py:1161-1171`). Stacking `margin_floor_k = 0.08` with `L1_qcm_ff` flipped Night-1's `+0.26%` `tune15` regression into an extra `-0.34%` `hotCE` win (`-0.36% -> -0.70%`), `Singapore -5.02%`, and even wiped out `>5K` on `proc_tight__fairbanks_cold` (`5.56 K -> 0.76 K`) — but cost `+19` `>5K` steps on `-57 °C` `b2_fairbanks_m15k`.
4. **Disclosure D — Unstacked `qcm_ff_warm_gain = 1.00`:**
   - Notice `v7c_03` (`qcm_ff_warm_gain=1.0`) beat `v7c_02` (`0.85`) cleanly (`-1.38%` vs `-1.32%` `J_rel`, `-2.25%` vs `-2.17%` `tune15`, `24/29` vs `22/29` wins, identical `+0.17 K` `dWK`), yet **`v7c_07`, `v7c_10`, `v7c_11`, and `v7c_13` all ran with default `0.85`!**
5. **Disclosure E — Audit `L1_qcm_ff` Edge Cases (`observer_v3.py:405-475`):**
   - `L1_qcm_ff` measures `d_on = clip(q_load - before_on, 0, 4000)` and `d_off = clip(before_off - q_load, 0, 4000)` `12` steps (`60 min`) after `cm_now` flips, then applies `g_vec * _qcm_ff_step` on the `not prev_cm -> cm_now` transition (1-step delayed to match `sbsim`'s 1-step obs lag) whenever `(t_air_now > c_lo + 0.6) | (t_out > 288.15)`.
   - **Check carefully:** What happens on (i) **holiday mornings** when `cm_now` flips `False -> True` with `0` occupants? (Does `sbsim` step internal/lighting heat on schedule `cm_now` or on occupant count? Check `data/raw/smart_buildings/`!) (ii) **Evening `cm_now` `True -> False` transitions** (currently `L1_qcm_ff` only applies feed-forward at morning `False -> True`, NOT at evening `True -> False`)? (iii) **Unseen buildings** with zero/small schedule-locked internal loads, shifted schedules (`08:00–20:00`), `ASHP`, or `omit_floor_plan`? (iv) **Cold/mild mornings (`qcm_ff_cold_gain = 0.0`)**?
6. **Disclosure F — `L1_obs_decomp` (`v7c_04..06`, `v7c_09`, `v7c_12`, `v7c_14..15`) Is Strictly Dominated:**
   - Every single `decomp_*` config lost by `0.25%–0.45%` `J_rel` vs its `qcm_ff` twin AND added `worse5k = 1..3` + `dWK = +0.52..+0.97 K`. Also `v7c_11` (`+L4`) vs `v7c_10` (`-1.83%` vs `-1.84%`) showed `L4` adds zero marginal gain on top of `qcm_ff + L5`.
7. **Disclosure G — Latency & Heterogeneous Speed Nodes:**
   - In `summary.json`, `projected_259200_h` averages Speed node wall-clock time (`6.28 h` V2 anchor vs `6.79 h` `v7c_07`, `7.00 h` `v7c_13`, `7.74 h` `v7c_03`), which fluctuates across heterogeneous Speed nodes (`speed-01..speed-32`). Policy CPU time itself was `2.69 ms/step` (`v7c_07`, `v7c_13`) vs `2.42 ms/step` (V2), and `observer_v3.py:498-502` bypasses `_push_h6_and_eval_graph` completely when `enable_explicit_load_decomp=False`. Still, audit `src/sb_ctrl_v3/` for any hidden hot-path overhead against Kaggle's `9.0 h` hard cap.

---

## 6. Key Files to Inspect (Read-Only)

1. `src/sb_ctrl_v3/observer_v3.py` (especially `#L50-L120`, `#L195-L316`, `#L405-L505`)
2. `src/sb_ctrl_v3/switched_mpc_v7.py` (especially `#L60-L145`, `#L1010-L1080`, `#L1155-L1295`)
3. `src/sb_ctrl/observer_v2.py` (`#L355-L405` holiday filter comparison) & `src/sb_ctrl/policies/switched_mpc.py`
4. `scripts/summarize_sweep.py` (`#L140-L256` gate & metric definitions)
5. `reports/sweeps/v3_stage3c_stack/summary.{md,json}` & `manifest.json`
6. `data/raw/smart_buildings/smart_control/simulator/` (verify how internal heat gains, occupancy, and `cm_now` interact!)
7. `tests/test_v3_core.py` & `scripts/speed/_cpu_cap.sh` / `scripts/speed/submit_sweep.sh`

---

## 7. Seven Adversarial Questions You Must Answer Rigorously

1. **`Q1` — Mechanism & OOD Safety Audit of `L1_qcm_ff` + `cl273_lock1`:**
   - Verify in `data/raw/smart_buildings/` how `sbsim` generates internal gains (`cm_now`-driven vs occupant-driven vs solar). Is `L1_qcm_ff` (`observer_v3.py:405-475`) exploiting genuine universal building-physics (1-step delayed obs + step-change internal/lighting load) or overfitting a training-scenario artifact?
   - Inspect every edge case: holiday morning (`cm_now` flips with `0` occupants), Day 1–2 learning (`_qcm_ff_step == 0`), rapid weather front (`abs(t_out - tout_on) < 5.0`), shifted schedules (`08:00–20:00`), `ASHP`, `omit_floor_plan`, and whether `qcm_ff_warm_gain = 1.00` (or `1.05`) is safe vs `0.85`.
   - Audit `cold_lock_t_out_k = 273.15` + `precond_arrival_lock_h = 0.085` (`switched_mpc_v7.py:1198-1204`): is `273.15 K` (`0 °C`) the right cutoff for heavy-slab unseen buildings (like `building_train_1` in `conf-15`, `3.6x` `b2` thermal mass, or `minneapolis`), or should it be `278.15 K` (`+5 °C`)?

2. **`Q2` — Realistic Public & Private LB Transfer (`0.01013 -> ?`) & Dev-Bank Overfit Risk:**
   - Stage 3C's gains (`hot_cooling -2.7%..-3.1%`, `mild_shoulder -3.1%..-3.6%`, `Singapore -4.5%..-5.0%`, `Atlanta -4.0%..-4.9%`, `Phoenix -3.0%..-3.3%`) hit the **exact regimes where V2 stalled (`-1.45%`)**!
   - Quantify realistically: what Public LB range should we expect from `v7c_07` (`PASS`, `-1.47%` `J_rel`, `-2.34%` `tune15`) vs a clean Stage 3C-2 stack (`~-2.0%` `J_rel`, `~-2.9%` `tune15`, `-0.7%` `hotCE`)?
   - **Adversarial check:** In `v7c_07`, `hotCE` is only `-0.14%` while `hot_cooling` MAE fell `-2.71%` — meaning ~90% of `v7c_07`'s hot-climate MAE drop is **eliminating `06:00–09:00` morning comfort OOB** (whereas `v7c_13` added `-0.70%` pure `hotCE` energy+carbon reduction!). Does eliminating `06:00–09:00` morning comfort OOB transfer 1-for-1 to unseen hidden buildings, or could unseen hidden buildings have lower morning OOB under V2?

3. **`Q3` — Forensic Verdict on `L5` Safe Holiday Gate (`observer_v3.py:195-316`, `switched_mpc_v7.py:1016-1075`):**
   - Audit `L5` mathematically for: (a) small unseen buildings (`V = 5, zone_assignment = 1`), (b) wide arrival windows (`W = 8 h`, `earliest_arrival = 8..9`), (c) shifted schedules, and (d) `-57 °C` polar weather (`b2_fairbanks_m15k` `+3` `>5K` steps).
   - Should we **KEEP & PATCH `L5`** for Stage 3C-2 (e.g., raise `l5_polar_standby_k` from `238.15 K` to `253.15 K` or `258.15 K`, gate `all_departed_full` and `stage1_holiday` during extreme sub-`-20 °C` cold so `b2_fairbanks_m15k` stays `<= 3.1731%`, and/or widen `n_stage1` safety factor), OR **KILL `L5`** permanently and accept `0` holiday-gate risk? Give exact equations and code-level patch if KEEP.

4. **`Q4` — Asymmetric Cooling-Only `margin_floor_k` (`v7c_13` Synergy Audit):**
   - Explain why `margin_floor_k = 0.08` regressed in Night-1 (`tune15 +0.26%`) yet unlocked `-0.70%` `hotCE` and `-1.91%` `J_rel` when paired with `L1_qcm_ff` (`v7c_13`).
   - Audit splitting `margin_floor_cool_k` (`0.06–0.08 K` applied only to the cooling upper bound `zhi_t` or when `t_out >= 283.15 K`) vs keeping `margin_floor_heat_k = 0.15 K` on `zlo_t` / cold OAT (`switched_mpc_v7.py:1161-1180,1240`). Could a tighter upper cooling margin cause hidden-test `>5 K` overheating on extreme hot (`hot_riyadh_p10k`) or lightweight `light_steel` buildings?

5. **`Q5` — Remaining High-ROI Orthogonal Physics Levers (Especially `cold_boiler` & `ashp_ood`):**
   - Look at `v7c_07`: `cold_boiler = -0.06%`, `ashp_ood = -0.04%`. Even with `L5` (`v7c_10`), `cold_boiler = -0.47%`, `ashp_ood = -0.38%`.
   - Are there **1–2 clean, physics-grounded, zero-bloat levers** still uncaptured in `src/sb_ctrl_v3/` worth testing in Stage 3C-2 (e.g., `qcm_ff` evening step-down, `qcm_ff_cold_gain`, `k_sigma_margin = 0.85` from Night-1's winning `c11_ksig_085`, `ASHP` preheat capacity de-throttling in `switched_mpc_v7.py`, deeper evening boiler tank drain, or `precond_arrival_lock_h = 0.12` / `cold_lock_t_out_k = 278.15`), OR should Stage 3C-2 stay strictly focused on `(qcm_ff_warm_gain, asymmetric cool margin_floor, cold-safe L5)`?

6. **`Q6` — Strategic Decision (`RUN_STAGE3C2_THEN_STAGE3E` vs `FREEZE_FOR_STAGE3E`), Pre-Registration & 2-Slot Kaggle Plan:**
   - Given ~29 days left, `~1.5 h` Speed turnaround, and `0` holdout touches, give a clear verdict (`RUN_STAGE3C2_THEN_STAGE3E` vs `FREEZE_FOR_STAGE3E`).
   - If `RUN_STAGE3C2_THEN_STAGE3E`: provide an **exact `<= 16`-config Stage 3C-2 manifest** (each config's exact `policy_kwargs` and hypothesis) that cleanly separates every factor + tests stacks.
   - Define exact **pre-registered one-shot holdout gates** (`reports/v3_preregistration.md`) for `conf-15` (V2 = `0.008051`, `0.00% >5K`) and `audit-18` (V2 = `0.006333`, `0.00% >5K`), plus the **Kaggle 2-slot rule** (`Slot A` = `v7`, `Slot B` = Locked V2 `59272988` `0.01013` vs replacing V1 `59216721` `0.01032`).

7. **`Q7` — Engineering Safety, Kaggle `<= 9.0 h` Latency & Zero-Leakage Code Audit:**
   - Audit `src/sb_ctrl_v3/` for: AST zero-`smart_buildings` imports, zero network/subprocess/filesystem writes, determinism, `8,641`-step Kaggle gateway parity (`step 0` through `8640`), dead code cleanup (`L1_obs_decomp` / `L1_wake` / `L2` / `L3` flags if killed), and worst-case `(K=12, V=120)` latency well below `5.0 ms/step`.

---

## 8. Mandatory Speed HPC Rules & Compliance Block (Must Be Preserved in Any Recommended Plan)

Any Speed HPC execution plan you propose **MUST** comply with all Concordia ENCS Speed cluster rules:
- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, MPC/RL rollouts, builds, `tar -xzf`, `unzip`, interactive/blocking `srun`, heavy `ls`/`find`, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch`, `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Connection & Shell Hygiene:** Connect to `o_iseri@speed.encs.concordia.ca`, always wrap remote commands in `'bash -s' <<'EOF'` (remote login shell is `tcsh`; never emit bare `VAR=val`, `2>/dev/null`, or `2>&1` directly under `tcsh`), transfer only tiny `< 100 KB` `summary.{md,json}` via separate `rsync -az` calls (macOS `rsync 2.6.9`, phone-hotspot friendly; never sync `cache/` into git).
- **Shared Account Fair-Share & CPU Caps:** Check live `squeue -r -u "$USER"` across ALL `$USER` jobs before submitting; enforce **`<= 32` total `R+PD` CPUs** (`<= 28` array workers + `1` gather = `<= 29/32` CPUs via `scripts/speed/_cpu_cap.sh` and `scripts/speed/submit_sweep.sh`). Never exceed `<= 4` GPUs (CPU-only `-p ps` for sweeps).
- **SLURM Script Standards:** `#SBATCH -p ps -t 7-00:00:00 -c 1 --mem=4G`, `sb_`-prefixed `-J`, `umask 077`, single-thread BLAS (`OMP/OPENBLAS/MKL/NUMEXPR/NUMBA_NUM_THREADS=1`), and `$SLURM_TMPDIR` cleanup `trap`.

---

## 9. Required 6-Part Structured Output Format

Please deliver your review in **6 concise, evidence-cited sections** (`file:line` references for every code claim):

1. **Executive Verdict:** Exactly one of **`RUN_STAGE3C2_THEN_STAGE3E`**, **`FREEZE_FOR_STAGE3E`**, or **`REDESIGN_BEFORE_STAGE3E`**, with a 1-paragraph quantitative justification (including realistic expected Public LB range vs `0.01013`).
2. **4-Axis Adversarial Scorecard (`0–5` each + Hard Red-Override if any `BLOCKER` exists):**
   - Axis A: Physics Fidelity & `L1_qcm_ff` Causality
   - Axis B: Unseen-Test Generalization (`Local -> LB`) & Tail Safety (`>5K`, small-`V`, `ASHP`, `omit_floor_plan`, heavy slab)
   - Axis C: Experimental Discipline & Holdout Hygiene (`conf-15` / `audit-18`)
   - Axis D: Engineering Safety, Kaggle `<= 9.0 h` Latency & Speed HPC Compliance
3. **Ranked Findings (`BLOCKER` / `MAJOR` / `MINOR`):** Root cause (`file:line`), concrete failure mode on unseen Kaggle test scenarios, and exact code/config fix.
4. **Lever-by-Lever Keep / Modify / Kill Decision Table:** Cover `L1_qcm_ff` (`0.85` vs `1.00` vs evening drop), `cl273_lock1` (`273 K` vs `278 K`), `L5` Safe Holiday Gate, Asymmetric Cool-Only `margin_floor_k`, `L4_outlier_p_and_admm`, `L1_obs_decomp`, `k_sigma_margin`, and any new orthogonal lever you identify for `cold_boiler` / `ashp_ood`.
5. **Action Blueprint:**
   - If `RUN_STAGE3C2_THEN_STAGE3E`: exact `<= 16`-config Stage 3C-2 manifest table (`config_id`, `policy_kwargs`, hypothesis, pass/kill criterion) + minimal diff required in `src/sb_ctrl_v3/` (while maintaining exact `29/29` V2 anchor parity!).
   - If `FREEZE_FOR_STAGE3E`: exact frozen config + justification for leaving `-0.4% to -0.7%` stacked headroom on the table.
6. **Pre-Registration (`reports/v3_preregistration.md`) & Kaggle 2-Slot Promotion Checklist:** Exact `conf-15` and `audit-18` go/no-go thresholds, gateway parity check, and `Slot A` / `Slot B` selection rules.
