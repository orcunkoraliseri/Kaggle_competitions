# Version 3 (`v7`) Pre-Speed General IMP Supervisor Evaluator Prompt

Copy the entire prompt inside the fenced block below and paste it directly into any external LLM (ChatGPT, Claude Web, Gemini) or a repo-aware CLI agent (`Claude Code` / `Codex` opened inside `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`).

````text
You are an **Independent Principal Competition & Building-Physics Auditor** conducting a rigorous, adversarial **IMP (Implementation Plan)** second-opinion evaluation of **Version 3 (`v7`)** for the Kaggle *Smart Buildings Competition (NeurIPS 2026)* (`neurips-2026-smart-buildings`).

**Timing Note:** **Stage 3A HAS COMPLETED on Google Colab CLI** (`0.12 CU` spent from `1,777.56 -> 1,777.44 CU`, session closed cleanly, `tune_fast` `6` scenarios × `8,640` steps). All verified Stage 3A tables—including both confirmed `sbsim` / OOS `Graph-2R2C` discoveries **and** an honest audit of 4 bugs that invalidated the `O1`–`O5` counterfactual oracle rollouts—are embedded in Section 6 of the dossier below. Your mandate right now—**before** we write Stage 3B controller code or launch Stage 3C overnight Speed HPC sweeps—is to stress-test our architecture, physics hypotheses, `B-NES` methodology transfers, anti-leakage guardrails, local-to-LB generalization, and compute allocation, **and** provide concrete Stage 3A-grounded KEEP / MODIFY / KILL / PATCH-ORACLE decisions for every proposed `v7` lever.

---

## Dual-Mode Execution & Audit Rules (Non-Negotiable)

- **If you are a Web / Chat LLM (no repo access):** Reason strictly from the verified ground-truth dossier below. Do **not** fabricate unseen file paths, line numbers, or hypothetical Stage 3A output numbers. Whenever a claim depends on raw simulator constants or Stage 3A metrics not yet measured, state the exact check or threshold needed.
- **If you are a Repo-Aware CLI Agent (`Claude Code` / `Codex`) in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/` (`MODE: Read-Only Audit ONLY`):**
  1. **Read-Only Audit:** Do **not** edit `src/`, `scripts/`, `reports/`, `IMPLEMENTATION_PLAN_V3.md`, `PROJECT_BOARD.md`, `submissions/`, `kaggle_push*/`, or `data/raw/`. Optionally write your final report to `V3_PLAN_IMP_REVIEW_<MODEL>.md` in the workspace root (or print it cleanly in chat).
  2. **Zero Leakage & Zero Heavy Compute:** Do **not** evaluate any policy on `conf-15` or `audit-18`, do **not** run SSH/SLURM jobs, and run only lightweight read-only checks (`.venv/bin/python -c ...` or `.venv/bin/python scripts/test_core.py` / `test_v2_core.py`).
  3. **Verify Against Ground Truth:** Cross-check `IMPLEMENTATION_PLAN_V3.md`, `src/sb_ctrl/policies/switched_mpc.py`, `src/sb_ctrl/observer_v2.py`, `src/sb_ctrl/topology.py`, `scripts/diagnose_v3_headroom.py`, `scripts/oracle_v3_surrogate.py`, `scripts/speed/`, and `data/raw/smart_buildings/` directly, citing exact file paths and line numbers.
- **Be Brutally Honest:** Do not flatter the plan or rubber-stamp prior reviews. If a lever will overfit, waste compute, fail physics, or miss the real leaderboard bottleneck, call it out directly.

---

## Mandatory Speed HPC Rules & Compliance Block (Always Enforce)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via `sbatch`, sync verified weights/configs back locally, package clean offline Kaggle notebooks, and verify runtime well within Kaggle's `<= 9 hours` wall-clock cap (target `< 2 hours` across `259,200` steps, `< 20 ms/step` worst-case including startup).

---

## Verified Ground-Truth Dossier

### 1. Competition Contract, Metric & Hard Constraints
- **Evaluation Metric:** Mean Absolute Error vs `0.0` of per-scenario mean step rewards: $-\frac{1}{|S|}\sum_{s \in S}\bar{r}_s$, where $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$ (lower is better; `p_t` = productivity/comfort penalty with an **unbounded quadratic penalty beyond `5 K` OOB**, `c_t` = carbon cost, `e_t` = energy cost).
- **Hidden Test Scope:** `30` unseen `(building, weather)` scenarios × `8,640` 5-minute steps (`30` days = `259,200` total steps). Must run completely offline (`internet=False`) inside Kaggle's `<= 9 h` notebook limit.
- **Interface & Isolation:** `Policy.__init__(building_meta_data, action_spec)` and causal `get_action(obs)`. Zero `smart_buildings` imports inside policy modules. Dynamic dimensions per building: `K` AHUs, `V` zones (`<= 10` zones per AHU typically, arbitrary non-contiguous IDs), discrete actions `(K + 1,)` in `{0, 1}`, continuous actions `(3K + 2 + 2V,)` in `[-1, 1]`. Buildings may use `Boiler` or `AirSourceHeatPump` (`ASHP`), varied occupancy schedules/normalization constants (`c in {0, 125}` etc.), and `floor_plan`/`zone_map` may be omitted or mismatched.
- **Track & Deadline:** Kaggle final selection (2 slots) & OpenReview `$15,000` Paper Track due **`2027-01-15 23:59 UTC`**. `tune-15`, `v2_stress`, and `train_proc` are development/tuning banks; `conf-15` and `audit-18` remain **strictly untouched** until one-shot pre-registered promotion in Stage 3E.

### 2. Simulator Ground-Truth Physics (`sbsim` / `data/raw/smart_buildings/`)
- **1-Step Lag & Thermal Coupling:** Observation temperatures reflect a 1-step sensor/setpoint lag; `building.py` integrates a coupled 2D finite-difference PDE across interior shared walls (`E_wall`) and exterior facades. **No solar radiation model** and **no moisture/hygrothermal model** exist in `sbsim`.
- **AHU & VAV Mechanics:** Minimum static pressure `200 Pa`, `max_recirculation = 0.70` (**mandatory `30%` outdoor air** whenever AHU is ON), `min_damper_setting = 0.10`, `MAX_DISCHARGE_AIR_K = 308.15 K` (`35 °C`), AC `COP = 3.5`, `max_air_flow_rate = 20.0 m^3/s`.
- **Hot Water Plant:** `Boiler` (`1.5 m^3` tank, standing heat loss, `0.5 K/min` heating rate) ignores `hws_on == 0` if zones actively draw reheat; unseen test may also switch to `ASHP`.
- **Occupancy:** `RandomizedArrivalDepartureOccupancy` (stochastic weekday arrival/departure times + holidays) creates large empty-building vs sudden arrival-ramp cliffs.

### 3. Locked V1 & V2 Scoreboard vs Leaderboard Benchmarks
Both V1 and V2 artifacts (`observer.py`, `supervisory.py`, `observer_v2.py`, `switched_mpc.py`, `submissions/*`, `kaggle_push*`, `data/raw/`, `reports/folds.csv`) are **strictly immutable**.

| Split / Benchmark | V1 Slot A (`59216721`) | V2 Slot A (`59272988`, `2992711848bcfa11`) | Leaderboard / Target Reference |
|---|---|---|---|
| **Public LB** | `0.01032` (Rank `490/689`) | **`0.01013`** (`-1.84%` vs V1) | Median `0.00986`, Top 25% `0.00963`, Top 10% `0.00919`, 1st `0.00837` |
| `tune-15` MAE | `0.006347` | **`0.006076`** (`-4.28%`, `14/15` wins) | `CVaR20 -5.67%`, `>5K = 0.009%`, `worstK = 5.97 K` |
| `conf-15` MAE (one-shot) | `0.008289` (`0.21% >5K`) | **`0.008051`** (`-2.88%`, `0.00% >5K`) | `13/15` wins, `worstK = 4.91 K` |
| `audit-18` MAE (one-shot) | `0.006668` (`0.00% >5K`) | **`0.006333`** (`-5.02%`, `0.00% >5K`) | `17/18` wins, `worstK = 2.42 K` |
| `v2_stress` (`6` extreme) | `0.017656` | **`0.016314`** (`-7.60%`, `6/6` wins) | `>5K = 0.00%`, `worstK = 3.62 K` |
| `train_proc` (`8` proc) | `0.025572` | **`0.023768`** (`-7.06%`, `8/8` wins) | `CVaR20 -9.03%`, `>5K = 0.41%` vs `0.71%` |
| Compute / Inference | `1.15 ms/step` | **`1.18 ms/step`** | Kaggle `atlanta_2 = 748 s`; `~20–30 ms/step` policy budget left |

### 4. Five Structural Bottlenecks Confirmed in V2 (`v6_switched_mpc`)
1. **Zero Occupied AHU Coasting (`O_off = 0`) & `30%` OA Tax:** Across all `8` audited scenarios (`v2_bucket_audit.json`), V2 kept AHUs ON for 100% of occupied steps (`O_off = 0`). In cold climates (`v2_flow_probe.json`), `44.7%–74.8%` of heating VAVs sit clamped at `d = 0.10`, burning `19%–35%` of occupied heating gas just to heat `200 Pa` min-flow `30%` OA (`46%–66%` total OA heating load). In hot climates, `O_on_cool` is **`85.2%`** (`phoenix_6`) and **`89.8%`** (`singapore_4`) of MAE, and cooling OA / duty-cycling was never audited.
2. **Effectively 1-Step Myopic & Down-Weighted Control:** `enable_pulse_coast=False` (`switched_mpc.py:51`; prior deep pulsing at `250–350 Pa`, `depth=0.35–0.55` lost `+11–24%`). ADMM is clamped to `<= 0.1225 K` on `zhi_t` only (`switched_mpc.py:592,1241-1242`) and `|lambda_m| <= 1e-3` (`:611`). Marginal energy weights are artificially shrunk (`elec_weight_scale=0.72`, `gas_weight_scale=0.65`, `:78-79`), and `margin_v` holds zones `0.12–0.22 K` inside `[294, 297] K`—blocking selective micro-shedding when `1` lone zone holds a multi-zone AHU ON.
3. **Morning Recovery Tail (`24%–31%` of Cold MAE):** Fixed open-loop convex ramp (`precond_convex_exp=1.90`, `precond_init_slack=0.88`, `:64-68,1205-1213`) pushed `06:00–09:00` regret up `9–13x` on cold dev scenarios (`b8_fairbanks_m18k` `5.46 K`, `proc_tight/fairbanks_cold` `5.56 K`).
4. **Decoupled Zone Physics & `24+` Unscreened Knobs:** `topology.py:91-173` drops interior wall adjacency (`E_wall`); `switched_mpc.py:57-80` exposes `24+` manually set continuous knobs without global screening.
5. **Uncollected Holiday / Empty-Zone Quick Wins:** `C_empty_on` is `1.5%–4.4%` of MAE (`observer_v2.py:394` uses `0.35 * V` causing `3.1–8.9 h` holiday lag instead of `N_min = V`), and `switched_mpc.py:1106-1107` disables freeze-guard during holidays (`m7`).

### 5. Trial 3 (`v7`) Architecture, `B-NES` Method Transfers & Compute Plan
- **Stage 3A *(completed on Colab CLI `--high-mem`, `0.12 CU` actual vs `<= 5 CU` cap)*:**
  - `scripts/diagnose_v3_headroom.py` (`1073.8 s`) ran locked `v6_switched_mpc` across `tune_fast` (`6` scenarios × `8,640` steps), measuring cooling & heating `30%` OA / min-damper shares, lone-zone (`0`/`1`/`<=2` OOB) AHU trigger cost, and `J14`-style `CalibratedObserverV2` 1-step Kelvin residuals (`perimeter` vs `core`, regime splits, `W_wall` correlation).
  - `scripts/oracle_v3_surrogate.py` (`733.0 s`) fit a ridge-stabilized **Graph-Coupled 2R2C surrogate** on Days 1–15, validated it out-of-sample on Days 16–30 in **K** (`h1`, `h6`, `h12` `MBE_K`/`RMSE_K`, Graph vs Decoupled, passing `<= 1.5 K` on `6/6` scenarios), and attempted `O1`–`O5` counterfactuals (invalidated by 4 code bugs detailed in Section 6C below).
  - **Gate 3A:** Surrogate OOS calibration **PASSED (`6/6`, max `0.336 K`)**; Track A (`Stage 3D`) remains **LOCKED (`GATE_NOT_YET_CLEARED`)** until closed-loop `sbsim` ablations or a patched oracle proves `>= 2.0%` residual headroom beyond Track B.
- **Stage 3B (`Track B`: `src/sb_ctrl/observer_v3.py` + `src/sb_ctrl/policies/graph_switched_mpc.py`, `<= 5 ms/step` target):**
  - Multi-relational graph `G = (V, E_wall, E_ahu, E_hws)` with automatic `E_wall = 0` fallback when `floor_plan` is omitted/mismatched.
  - **Online KOH Morning-Arrival ILC Discrepancy Tracker** (separate Monday vs Tue–Fri weekday integrators) + **Rolling Conformal K-Quantile Margins**.
  - `N_min = V` holiday Bayes filter + preserved freeze-guard (`m6`/`m7`), plus Gate-3A-verified shallow `200 Pa` pulse-coast / lone-zone micro-shedding / multi-step trajectory optimization (and exact `S24` $\eta_{\text{storage}}$ conduction-rebound check).
- **Stage 3C (Speed HPC `ps` overnight, `<= 32` CPUs, free):**
  - Adapted from `B-NES-Heritage-P-LNZ` (`fast_sa_ml` / `J08` / `Protocol 03`): representative `5`-day slices (`LF`) + nested `30`-day anchors (`HF`), **Correlated Shapley Screening** to prune `24+` knobs to `6–8`, **Autoregressive Co-Kriging** + **Sparse PCE / ARD Matern-5/2 GP**, **`log1p` transform on zero-inflated `>5 K` tails** for Constrained EI (`P(>5K == 0)` and `CVaR20` guards), and **Paired CRN** fail-closed (`release: false`) gating on `tune-15`, `train_proc`, `v2_stress`.
- **Stage 3D *(Promotion-Gated `Track A` Orthogonal Slot B, Colab CLI GPU `<= 20 CU`)*:**
  - If `O5` leaves `>= 2.0%` residual gap over Track B, distill procedural multi-step `(K, V, Boiler/ASHP, extreme climate)` oracle rollouts into a pure-NumPy **Hierarchical Graph/DeepSets Residual Policy** (`< 0.5 ms/step`) wrapped inside V3's physics solver + CBF shield, gated on 4-axis OOD + Paired CRN vs V2 (`0.01013`) and V1 (`0.01032`).
- **Explicit Exclusions (`B-NES` anti-hype):** ZERO LLMs/VLMs, ZERO heavy TSFMs (`Chronos-2`/`TimesFM`), ZERO 3D solar/BVH or moisture/VTT modules, ZERO heavy local macOS runs, GCP Spot untouched. Remaining Colab CLI balance is `1,777.44 CU` (`0.12 CU` spent in Stage 3A; `<= 25 CU` total Trial 3 cap).

### 6. Verified Stage 3A Empirical Findings (`tune_fast`, `0.12 CU` on Colab)
Outputs saved in `reports/v3_diagnostics/{v2_cooling_and_residual_audit,v3_multistep_oracle_bound}.{json,md}`. Locked V2 `sbsim` mean MAE on `tune_fast` reproduced identically at **`0.008757`**.

#### Table A — Direct `sbsim` V2 Audit (`v2_cooling_and_residual_audit.json`)

| Scenario | MAE (`wK`, `>5K%`) | `U_pre%` / `C_emp%` | Heat OA (`Min200%`) | Cool OA (`Min200%`) / `MinDmp%` | `0-OOB AHU%` | `0-OOB C+E%` / `1-OOB C+E%` | `ObsV2` `unocc_pre` RMSE [K] (`r_wall`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b2/fairbanks_2` | `0.01061` (`5.97`, `0.13%`) | `29.3%` / `2.56%` | `65.3%` (`34.1%`) | — / — | `74.1%` | `16.1%` / `23.2%` | `0.291` (`+0.0028`) |
| `b2/phoenix_6` | `0.00735` (`1.79`, `0.00%`) | `13.0%` / `1.70%` | — | `22.2%` (`10.3%`) / `16.7%` | `93.8%` | **`73.7%`** / `5.3%` | `0.176` (`+0.0436`) |
| `b5/denver_3` | `0.00367` (`2.32`, `0.00%`) | `13.1%` / `0.15%` | `44.7%` (`28.4%`) | `12.0%` (`4.9%`) / `67.2%` | `71.9%` | `35.1%` / `20.0%` | `0.329` (`+0.0115`) |
| `b5/singapore_4` | `0.00564` (`0.75`, `0.00%`) | `7.4%` / `2.81%` | — | `12.7%` (`6.5%`) / `10.4%` | `90.6%` | **`69.5%`** / `9.1%` | `0.171` (`-0.0049`) |
| `b8/atlanta_1` | `0.00428` (`1.19`, `0.00%`) | `29.9%` / `4.42%` | `45.7%` (`29.7%`) | `0.0%` (`0.0%`) / `49.5%` | `84.1%` | `32.7%` / `10.1%` | `0.464` (`-0.0111`) |
| `b8/fairbanks_8` | `0.02098` (`4.47`, `0.00%`) | `31.0%` / `2.14%` | `45.1%` (`18.8%`) | — / — | `74.9%` | `29.4%` / `15.0%` | `0.608` (`+0.0004`) |

#### Table B — Out-of-Sample Days 16–30 `Graph-2R2C` vs `Decoupled-2R2C` (`v3_multistep_oracle_bound.json`)

| Horizon | Mean `Graph-2R2C` RMSE | Mean `Decoupled-2R2C` RMSE | Win Rate & Worst Scenario | Key Contrast vs 1-Step `ObserverV2` |
|---|---:|---:|---|---|
| `h1` (`5 min`) | **`0.080 K`** | `0.087 K` (`-8.0%`) | `6/6` wins (max `0.162 K`) | At `5 min`, `ObserverV2` `r_wall` is near zero (`-0.011..+0.044`), while `unocc_precond` RMSE reaches `0.171–0.608 K`. |
| `h6` (`30 min`) | **`0.185 K`** | `0.215 K` (`-14.2%`) | `6/6` wins (max `0.292 K`) | Interior wall coupling diverges materially once open-loop rollout reaches `30 min`. |
| `h12` (`60 min`) | **`0.218 K`** | `0.261 K` (`-16.5%`) | **`6/6` wins** (max `0.336 K`, `fairbanks_2` `-32.4%`, `fairbanks_8` `-19.6%`) | Confirms Gate 3A surrogate reliability (`0.336 K << 1.5 K`); `E_wall` value is strictly **multi-step (`30–60 min`)**. |

#### Disclosure C — `O1`–`O5` Counterfactual Oracle Status: `INCONCLUSIVE_ORACLE_BUGS`
Do **not** interpret the raw `O1`–`O5` surrogate deltas (`v2_replay = 0.010594` vs actual `0.008757`; `O1 = +187.30%`, `O2 = +341.04%`, `O3 = +243.29%`, `O4 = +9.60%`, `O5 = +209.65%`) as physical evidence against pulse-coast, micro-shedding, or morning ramp. Auditing `scripts/oracle_v3_surrogate.py` revealed **4 implementation bugs** invalidating those rollouts:
1. **`oracle_v3_surrogate.py:781-796` (Zero unoccupied comfort cost):** Sets `p_cost_c = 0.0` whenever `occ_tot_h == 0`, so `argmin(cost_c)` forced `ahu_on = 0` across unoccupied preconditioning (`horizon=1` in `O2`/`O3` = zero preheat ever; `horizon=6` in `O1`/`O5` = at most `25 min` preheat), freezing `fairbanks_2`/`fairbanks_8` (`gt5k = 28%–67%`, `worst_k = 16.6–26.8 K`).
2. **`oracle_v3_surrogate.py:496-504` (Unheated `MIN_DAMPER` cold blow):** Sets `reheat = 0.0` whenever `heat_err == 0`, blowing `~7 °C` AHU supply air into in-band cold-weather zones.
3. **`oracle_v3_surrogate.py:642-655` (Open-loop replay drift):** `v2_replay` and `O4` replay frozen 30-day open-loop V2 actions without closing the feedback loop, producing ~`12x` `p_term` drift on `denver_3`/`fairbanks_8` and `+2 K` uncompensated offsets after `O4` holiday shutoffs (`singapore_4 +50.19%`, `phoenix_6 +27.92%`).
4. **`oracle_v3_surrogate.py:804-817` (Terminal mass credit bug):** `params.g_mass / beta_m` (with `g_mass` bounded up to `4 * alpha` at fixed `tau_h`) over-credits thermal-mass storage ~`10–40x`, inducing over-cooling on `singapore_4` (`c_plus_e`: `0.00520 -> 0.00607`, `+16.8%`).

**Immediate Decision Needed from You:** Should we fix those 4 oracle bugs and re-run `oracle_v3_surrogate.py` (`~0.12 CU` on Colab) before Stage 3B, OR rely on our direct `sbsim` Table A diagnostics and test each lever cleanly via closed-loop `sbsim` ablations on Speed HPC tonight?

---

## 8 Targeted Adversarial Questions You MUST Answer

1. **Physics Ceiling & Missing Legal Levers (`0.01013 -> 0.00837–0.00919`):** Closing `-9%` to `-17%` from V2 (`0.01013`) is a huge jump. Looking strictly at `sbsim` physics (`30%` OA at `>= 200 Pa`, `0.10` min damper, `308.15 K` VAV cap, `1.5 m^3` Boiler ignoring `hws_on == 0` under draw, AC `COP = 3.5`, `30`-day discrete/continuous actions), **is `0.0084–0.0092` reachable via improved switching/trajectory control alone, or did we miss a bigger physical lever** (e.g., variable AHU discharge-air temperature `t_sat_sp` / supply static pressure `p_static_sp` optimization, HWS supply water temp / boiler pre-charge vs night depletion, thermal-mass pre-cooling/pre-heating arbitrage before occupancy transitions, or fan cubic-law vs coil trade-offs)?
2. **Cooling `0-OOB` Dominance, Shallow Pulse-Coast & Oracle Validity (`O1`–`O5`):** Stage 3A proved AHUs spend **`71.9%–93.8%`** of occupied steps at `0`-OOB, and in hot climates **`73.7%` (`phoenix_6`) / `69.5%` (`singapore_4`)** of total AHU energy+carbon is burned during `0`-OOB occupied steps (`Cool OA = 22.2% / 12.7%`), while `O_on_cool` is `85.2%–89.8%` of MAE. Given V2's deep pulse-coast failed (`+11–24%`) and `oracle_v3_surrogate.py` hit the 4 bugs in Disclosure C, under what exact conditions (cooling vs heating, `200 Pa` min flow, zero-reheat vs active-reheat, duty-cycle period) can **occupied cooling coasting** or shallow duty-cycling win cleanly? And should we patch/re-run `oracle_v3_surrogate.py` (`~0.12 CU`) first or proceed straight to closed-loop `sbsim` ablations in Stage 3B/3C?
3. **Multi-Fidelity `LF` 5-Day Slices & `log1p(>5K)` Tail Surrogates:** What hidden biases arise if `LF` (`5`-day slices) omits full `30`-day weather extremes, weekend-to-Monday transitions, or ILC convergence warm-up? Does `log1p(>5K)` distortion break `CVaR20` or misrank conservative vs aggressive candidates compared to direct piecewise-quadratic regret modeling? How should we select the `5`-day slices and weight `HF` anchors in Autoregressive Co-Kriging?
4. **Online Components (`E_wall` Graph + KOH ILC + Conformal Quantiles):**
   - Stage 3A showed `ObserverV2` 1-step residuals have `r_wall ~ 0` (`-0.011..+0.044`) while `Graph-2R2C` cuts out-of-sample `h12` (`60 min`) RMSE by **`-16.5%` across `6/6` scenarios**, and `ObserverV2` 1-step error spikes in `unocc_precond` (**`0.171–0.608 K`**). Given that, is `E_wall` best kept strictly in the **multi-step planner** rather than the 1-step KF, and what breaks when an unseen building omits `floor_plan`/`zone_map`?
   - Could a Monday-vs-Tue–Fri **KOH ILC arrival discrepancy integrator** overshoot wildly after a mild Friday followed by an extreme cold Monday snap (wind-up / sign-flip risk), or is fixing `unocc_precond` observer accuracy (`0.608 K` in `fairbanks_8`) higher leverage?
   - Could rolling **conformal K-quantile comfort margins** react too slowly during sudden weather shifts and accidentally *add* energy waste or trigger late `>5K` tails?
5. **Holiday / Early-Departure Gate (`N_min = V` + Freeze-Guard):** Even with `N_min = V` empty steps, what is the mathematical false-positive risk on unseen small buildings (e.g., `V = 5–10`, `zone_assignment = 1`) or shifted-schedule / late-arrival scenarios? Is `N_min = V` tight enough, or should holiday gating require stronger evidence / partial setback instead of full shutoff?
6. **Track A (`v7_graph_deepsets_residual`) vs Alternative Orthogonal Slot B:** If Stage 3A shows `>= 2.0%` multi-step residual headroom, is a distilled Graph/DeepSets residual policy genuinely the best use of time & `<= 20 CU` Colab GPU budget, or would an **exact pure-NumPy rolling receding-horizon trajectory optimizer** (shooting/DP over AHU discrete schedules + convex/QP VAV allocation inside the `~20 ms/step` Kaggle latency budget) capture the same headroom with far less OOD risk?
7. **Local-to-LB Attenuation Mystery:** Notice V2 improved `-4.28%` on `tune-15`, `-2.88%` on `conf-15`, and `-5.02%` on `audit-18` (and `-7.60%` on `v2_stress`), yet Public LB moved only **`-1.84%`** (`0.01032 -> 0.01013`). **Diagnose why!** Which scenario regime, weather distribution, building size/plant mix (`ASHP`? cooling-heavy? mild weather? tight occupancy?), or `r_t` component likely dominates Public/Private LB and is under-represented in `tune-15`/`conf-15`/`audit-18`?
8. **Stage 3C Overnight Speed Launch Strategy:** Tonight we can submit to Speed HPC (`ps`, `<= 32` CPUs, free) right after Stage 3A + Stage 3B. What should the **exact first overnight Speed sweep** test (parameter space, scenario bank weighting, `LF` vs `HF` budget, and fail-closed ablation structure) so tonight's cluster hours yield maximum causal signal instead of overfitting 24 knobs?

---

## Required Structured Output Format

Respond using **this exact 6-part structure**:

1. **Executive Verdict:** `GO_AS_PLANNED_AFTER_STAGE3A` | `REVISE_PLAN_BEFORE_STAGE3B` | `PIVOT_ARCHITECTURE` + 1 concise paragraph explaining why.
2. **4-Axis Adversarial Scorecard (`0–5` each, with `HARD RED-OVERRIDE` if any critical `BLOCKER` exists):**
   - Axis A: Physics Fidelity & Realistic Leaderboard Ceiling (`0–5`)
   - Axis B: Overfit, Anti-Leakage & Generalization (`Local -> LB`) (`0–5`)
   - Axis C: `B-NES` Multi-Fidelity Screening / Co-Kriging / Online Control Soundness (`0–5`)
   - Axis D: Engineering Safety, Kaggle `<= 9 h` Latency & Speed/Colab Compliance (`0–5`)
3. **Ranked Findings (`BLOCKER` / `MAJOR` / `MINOR`):** For each finding, state **Title**, **Root Cause / Mathematical Proof**, **Failure Mode on Unseen Test**, and **Exact Plan Revision Required**.
4. **Missing High-Leverage Legal Physics Levers:** Ranked table of legal `sbsim` levers we underweighted or missed (Expected Unseen-LB `%` Gain | Complexity | Overfit Risk | How to Validate Before Tuning).
5. **Stage 3A-Grounded Go/Kill & Next-Step Decision Matrix:** Given the verified Stage 3A findings (`0-OOB` cooling `69.5%–73.7%`, `Cooling OA` `12.7%–22.2%`, `Graph-2R2C` `h12` `-16.5%` `6/6`, `unocc_precond` `0.171–0.608 K`, `C_empty_on` `0.15%–4.42%`, and `INCONCLUSIVE_ORACLE_BUGS`), provide a concrete decision table (**KEEP** / **MODIFY** / **KILL** / **PATCH-ORACLE**) for every proposed `v7` module and whether to patch/re-run the oracle before writing Stage 3B.
6. **Overnight Speed `ps` Execution Blueprint & 2-Slot Portfolio Strategy:** Exact Stage 3B/3C priorities for tonight's Speed submission and clear guidance on what must be true before touching `conf-15`/`audit-18` or replacing V1 (`59216721`) in Slot B.
````
