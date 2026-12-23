# V3 (`v7`) Stage 3C Post-Sweep IMP Supervisor Evaluator Review — DeepSeek

**Date:** 2026-12-15  
**Scope:** Read-only audit of `reports/sweeps/v3_stage3c_stack` (`464/464`) and `src/sb_ctrl_v3/` (`code_hash = 2e740845abcfd609`, `src/sb_ctrl` hash = `2992711848bcfa11`).  
**Hygiene:** Zero holdout scenarios inspected/evaluated; only existing dev/sweep artifacts read. Local `scripts/test_v3_core.py` passed **`8/8`** (`mean 1.735 ms/step`, `p99 3.716 ms/step`, active `1.8125 ms/step` on `(K=12,V=120)`). No files under `src/`, `scripts/`, `reports/`, `data/raw/`, `submissions/`, or `kaggle_push*` were modified.

---

## 1. Executive Verdict

**`RUN_STAGE3C2_THEN_STAGE3E`**

Stage 3C delivered three genuinely clean `PASS` configs (`v7c_07`, `v7c_03`, `v7c_02`) with broad hot/mild gains and zero `>5K` regressions. `v7c_07_qcm_cl273_lock1` is already a solid candidate: `J_rel = -1.47%`, `tune15 = -2.34%`, `23/29` wins (`15/15` tune), `hotCE = -0.14%`, `unoccCE = -1.07%`, `r0609 = +24.29%` morning-regret reduction, `0/0` `>5K` regressions, `dWK = +0.34 K`, `pol_ms = 2.69 ms/step` (`summary.json`; gates at `scripts/summarize_sweep.py:209-221`). However, the stacked evidence (`v7c_10`: `-1.84% J_rel`, `-2.82% tune15`, `29/29` wins, `hotCE = -0.36%`, `cold = -0.47%`, `ashp = -0.38%`; `v7c_13`: `-1.91% J_rel`, `hotCE = -0.70%`, `28/29` wins) is rejected **only** by `NEW_GT5K` on one saturated `-57 °C` scenario (`proc_shift/b2_fairbanks_m15k`: `3.2692%` vs `3.1731%`, `+3` steps for `v7c_10`; `3.7821%`, `+19` steps for `v7c_13`), plus `v7c_13`’s symmetric `margin_floor_k = 0.08` coupling heat/cool margins. Critically, `v7c_03` proved `qcm_ff_warm_gain = 1.00` is cleaner than `0.85` (`-1.38%` vs `-1.32%`, `24/29` vs `22/29`, `dWK +0.17` vs `+0.17–0.34`), yet every stack ran `0.85`. Two minimal, anchor-preserving code knobs—**(i) split cooling-only `margin_floor_cool_k`** and **(ii) a polar fallback in L5 below `l5_polar_standby_k`**—can plausibly unlock a clean `~-1.9% to -2.1% J_rel / ~-2.8% to -3.1% tune15 / ~-0.7% hotCE / 29/29 wins` stack with zero `>5K` tail regression in one `~1.5 h` 16-config sweep, with holdouts still at `0` touches. Realistic Public LB expectation (vs V2 `0.01013`): **`v7c_07` ≈ `0.01000–0.01006`** (`-0.6%` to `-1.3%`); clean stack ≈ **`0.00990–0.01000`** (`-1.3%` to `-2.2%`). The expected incremental LB gain (`~0.5–0.8%`) outweighs a 1.5 h risk-bounded sweep before locking one-shot `conf-15` / `audit-18`.

---

## 2. 4-Axis Adversarial Scorecard

| Axis | Score (0–5) | Evidence & Adversarial Comment |
|---|---:|---|
| **A. Physics Fidelity & `L1_qcm_ff` Causality** | **4 / 5** | `simulator_flexible_floor_plan.py:421-440` applies a **schedule-locked `10 W/m² × cm_now` square wave** (`internal_gain_standby_fraction = 0.2`), independent of occupant count; occupant sensible heat is separate (`:450-466`). `SetpointSchedule.is_comfort_mode` is hour/day-of-week/config-holiday based (`setpoint_schedule.py:77-93`), while occupancy uses `holidays.US` (`conversion_utils.py:64-66`). Thus the morning `cm_now False->True` load step is universal simulator physics, not a training artifact. Caveat: `_qcm_ff_step` is measured 12 steps later from `q_load` (`observer_v3.py:425-450`), which also contains stochastic occupant/solar residual movement, and **morning `d_on` and evening `d_off` are blended into the same buffer** (`:444-449`). |
| **B. Unseen-Test Generalization (`Local->LB`) & Tail Safety** | **3 / 5** | Gains are broad (`hot -2.7%`, `mild -3.1%`, `atl -4.0%`, `phx -3.1%`, `sin -4.5%`) and hit V2’s weak regime, but ~80–94% of `v7c_07`/`v7c_03` MAE improvement is 06:00–09:00 comfort-OOB elimination (see Q2 below), and `hotCE` is only `-0.14%`. Heavy-slab unseen `building_train_1`/`minneapolis` morning behavior and extreme-cold tail remain unvalidated. The L5/margin stack has a real single-scenario `>5K` tail defect on `-57 °C` `b2_fairbanks_m15k`. `conf-15`/`audit-18` remain sealed. |
| **C. Experimental Discipline & Holdout Hygiene** | **4 / 5** | Clean fail-closed gates (`scripts/summarize_sweep.py:209-221`), all 16 configs reported including failures, zero holdout touches, `anchor_parity = {29, max_abs_mae_diff = 0.0}`. Risk: 1,682 dev rollouts across sweeps on the same 29 scenarios → multiple-testing/selection risk; the single `b2` tail outlier could tempt overfitting. Keep Stage 3C-2 tightly pre-registered and require a material upgrade margin before replacing `v7c_07`. |
| **D. Engineering Safety, Kaggle `<= 9.0 h` Latency & Speed Compliance** | **4 / 5** | `scripts/test_v3_core.py` `8/8 PASS`; direct+transitive AST audit of the 9 reachable policy files found zero `smart_buildings` / network / subprocess / filesystem-write imports inside policy path; deterministic mock actions; NaN/Inf safe; `2.69 ms/step` sweep mean (`v7c_07`, `v7c_13`), active `(K=12,V=120)` `1.735 ms/step` this run vs `5.0 ms` gate; projected `~6.8–7.0 h` under `9.0 h`. Minor gaps: `scripts/smoke_gateway.py:84-96` resolves only `get_policy_registry()`, not `get_v3_policy_registry()`; 8,641-step gateway parity for `v7` is not yet run; `L1_obs_decomp/L1_wake/L2/L3` dead branches remain in hot-path code; `report` prompt path says `tests/test_v3_core.py` while actual file is `scripts/test_v3_core.py`. |

**Hard Red-Override (BLOCKER):** **NONE.** No safety, leakage, or runtime blocker exists.

---

## 3. Ranked Findings

### MAJOR

1. **M1 — L5 holiday gate + symmetric margin create a single-scenario `NEW_GT5K` reject on `-57 °C` Fairbanks.**  
   **Root cause:** `observer_v3.py:257-306` computes `n_stage1 = max(6, ceil(5.5/(p_arr*m_est)))` with `p_arr = 1/48` and `m_est = 0.70*V`; for `V≈85` this triggers Stage-1 holiday standby (`sb_pad=1.8`, `occ_w=0.25` at `switched_mpc_v7.py:1184-1189`) within ~25 min, earlier than V2’s Bayesian gate (`observer_v2.py:386-402`, `switched_mpc.py:1087-1093`). On `b2_fairbanks_m15k`, L5’s `full_shutoff` condition at `switched_mpc_v7.py:1017-1020` still exempts `all_departed_full` via only `is_holiday_full` polar check (and the warm-standby branch ignores the polar threshold), yielding `+3/+4` occupied `>5K` steps (`3.2692%` / `3.3013%` vs anchor `3.1731%`). Symmetric `margin_floor_k=0.08` in `v7c_13` further cuts the **heating** margin `zlo_t` (`switched_mpc_v7.py:1161-1171,1281-1282`), adding `+19` `>5K` steps on the same scenario while its cooling-side benefit is what cuts `hotCE`.  
   **Unseen failure mode:** heavy-slab/light-steel or polar unseen buildings with saturated morning recovery; worst-case cold tail could cross `>5K` and fail pre-registered holdout gate.  
   **Exact fix:** add split margins `margin_floor_cool_k` (upper `zhi_t` only; keep heat `margin_floor_k=0.12` or `margin_floor_heat_k=0.15`) and make L5 fall back to exact V2 classification when `t_out < l5_polar_standby_k` (raise default/test `253.15` or `258.15 K`; pass threshold to `CalibratedObserverV3` and early-return `super()._update_bayesian_occupancy(...)` below threshold, then in policy below threshold use V2 `full_shutoff = cm_now and (is_holiday_full or all_departed_full)`, `warm_standby = cm_now and (not full_shutoff) and (p_holiday >= 0.90 or all_departed)`, keeping the existing freeze guard `switched_mpc_v7.py:1066-1071` active during shutoff/standby). If the patched L5 still fails the `worse_gt5k == 0` gate, kill L5 and keep `L1_qcm_ff + cool-margin` stack.

2. **M2 — Cooling-only margin split is absent; the strongest stack pays an unnecessary heating tail cost.**  
   **Root cause:** `switched_mpc_v7.py:1161-1171` creates one `margin_v` used identically for both `zlo_t = zlo_now + margin_v` and `zhi_t = zhi_now - margin_v` (`:1281-1282`). Night-1 `c08_mfloor_008` had `hotCE -0.33%` but `tune15 +0.26%`/`REGIME_REGRESS`; pairing with better morning prediction (`L1_qcm_ff`) unlocks `hotCE -0.70%` (`v7c_13`), but the heating-side tightening caused `+19` `>5K` on `b2`.  
   **Exact fix:** add optional `margin_floor_cool_k` (default `None` → existing `margin_floor_k`, preserving exact anchor parity) applied only to `zhi_t`; optionally `margin_floor_heat_k`. Keep `margin_floor_k=0.12` or `0.15` on `zlo_t`. Do not apply tighter cool margin to `zlo_t`. Test `0.06` and `0.08 K`; gate on `NEW_GT5K=0` including `v2_hot_riyadh_p10k`, `v2_light_steel_minn`, and `proc_shift/b2_fairbanks_m15k`.

3. **M3 — `qcm_ff_warm_gain = 1.00` is left unused in every stack; `0.85` is stale in stack configs.**  
   **Root cause:** `v7c_03` (`1.0`) beats `v7c_02` (`0.85`) cleanly (`J_rel -1.38%` vs `-1.32%`, `tune15 -2.25%` vs `-2.17%`, `24/29` vs `22/29`, `dWK +0.17` both; `summary.json`), but `v7c_10/11/13` used default `0.85` (`build_v3_stage3c_stack_manifest.py:82-151`).  
   **Exact fix:** test `qcm_ff_warm_gain=1.00` in the Stage 3C-2 clean stack; keep `0.85` only as fallback if `1.00` fails any gate. Avoid >1.0 unless hotCE stays negative and no `>5K` appears; the gain multiplies a noisy 12-step measurement (`observer_v3.py:431-435`).

4. **M4 — Dev-bank multiple-testing / holdout-transfer risk remains the main strategic hazard.**  
   **Root cause:** ~1,682 rollouts on the same 29 unlocked scenarios; `v7c_07` improvement is dominated by morning OOB (`r0609` sign/reward math verified below), not verified on unseen building types. A 16-config Stage 3C-2 on the same 29 scenarios must therefore be **preregistered by hypothesis**, not free grid search.  
   **Exact fix:** pre-register the manifest below, require `anchor_parity = 0.0` and material upgrade over the `v7c_07` replica (`J_rel <= -1.70%`, `tune15 <= -2.60%`, `hotCE <= -0.20%`, `wins29 >= 28`, `worse_gt5k = 0`, `dWK <= +0.40 K`), then run **one** selected candidate once on `conf-15` + `audit-18` with the gates in Section 6.

### MINOR

5. **M5 — `qcm_ff` evening behavior is already implemented; prompt Disclosure E is inaccurate on this point.**  
   `observer_v3.py:472-486` detects `prev_cm and (not cm_now)`, sets `dq_off = -self._qcm_ff_applied`, applies it immediately and via pending on the next step. However, `_qcm_ff_step` is also updated from evening `d_off` (`:437-450`), so the next morning feed-forward is a blend of on/off deltas rather than a pure morning step measurement. On shifted/different-standby schedules this could bias the morning estimate. Optional hardening: separate `_qcm_ff_step_on/_off` buffers or disable evening measurement under a kwarg (default behavior unchanged for anchor).

6. **M6 — L5 observer edge cases and test optimism.**  
   `observer_v3.py:269-299` only triggers holiday stages for `cm_now and dow<5` with zero occupancy, so weekend/holiday `cm_now=False` is safe; but the synthetic test (`scripts/test_v3_core.py:163-247`) samples first arrival as `min` over `n_v` uniforms, making the FP estimate optimistic and not a worst-case late-arrival bound. Small `V=5`: `m_est=3.5` → `n_stage1=76` steps (6.3 h), Stage-2 `131` steps (10.9 h), so L5 is intentionally late/safe (limited savings). Wide `W=8 h` / shifted `08:00–20:00` works because `arr_gate_h = max(ms+0.15, earliest_seen+0.15)` and `late_gate_h = max(ms+1.5, latest_first+1.0)` use observed arrivals, not fixed hours. Polar case needs M1 fallback.

7. **M7 — Minor engineering/documentation gaps.**  
   `scripts/smoke_gateway.py:84-96` does not resolve `get_v3_policy_registry()`; add a v7 branch and run full 8,641-step gateway parity before any Kaggle bundle. `tests/test_v3_core.py` path in the evaluator prompt is stale (`scripts/test_v3_core.py` actual). `src/sb_ctrl_v3/switched_mpc_v7.py:1198-1204` (`cold_lock_t_out_k`) is well-defined but hard-cut at `273.15 K`; `278.15 K` is unvalidated on heavy slab. Dead `L1_obs_decomp/L1_pontryagin_wake/L2/L3` branches add maintenance cost; keep flags default `False` for anchor parity, then delete after freeze.

### Q1–Q7 Direct Answers (Compressed)

- **Q1:** `sbsim` internal gains are **schedule `cm_now` driven** (`simulator_flexible_floor_plan.py:421-440`; standby 20%) plus separately occupant-driven (`:450-466`) and solar (`:421` building physics). `L1_qcm_ff` is genuine universal physics, not a train-scenario artifact. Holiday mornings: `cm_now` still flips if the simulator schedule has no configured holiday (as in `b2_fairbanks_m15k`), so lighting/internal gain still steps despite zero occupants; if a hidden config lists the holiday in `SetpointSchedule`, `cm_now` stays false and FF does not trigger — both safe. Day 1–2: `_qcm_ff_step=0` initially, so no FF until the first measured transition (`observer_v3.py:101-111,425-450`). Rapid weather fronts: guarded by `abs(t_out - tout_on) < 5.0` (`:428-430`), otherwise skipped. Shifted `08:00–20:00`: `decode_time`/observed `cm_now` handles it (`topology.py:437-460`); `v2_shift_sched_0820` is in mild regime and v7c_07 improves mild `-3.07%`. ASHP: plant-agnostic; `ashp_ood` delta `-0.04%` for `v7c_07` (neutral). `omit_floor_plan`: `_wrap_v2_state` / qcm path only needs `q_load`; mock test passes and `graph_priors` returns `(zeros, False)` when unmatched (`graph_priors.py:94-100`), so no crash. `warm_gain=1.00` looks safe based on `v7c_03` (`dWK +0.17`, `24/29` wins), `1.05` is not justified without a sweep and could waste cooling; prefer `1.00` plus cool-margin split. `cold_lock_t_out_k=273.15`: currently only restores `lock_h>=0.25` below `0 °C` (`switched_mpc_v7.py:1198-1204`), which rescues cold morning recovery; test `278.15 K` on heavy slab (manifest below) but do not change default until gate-proven.
- **Q2:** `anchor mean_norm_regret_by_hour["06_09"] = -0.003967`; `v7c_07` `+24.29%` sign reduction → `Δp_term` contribution `≈0.6*0.003967*(3/24)*0.2429 ≈ 7.2e-5`, vs total balanced `J_abs` improvement `9.05e-5` (anchor `J_bal_abs=0.0121547` → `0.0120643`). Thus **~80% of `v7c_07` and ~94% of `v7c_03` MAE gain is 06:00–09:00 comfort-OOB elimination**, not pure `hotCE`. The 1-step-lag mechanism is universal across buildings with the same `cm_now` schedule, so it should transfer to unseen buildings, but **magnitude** scales with building mass/solar/schedule; heavy slab may have lower morning OOB under V2, reducing transfer. `v7c_13` adds genuine `-0.70% hotCE`, which is more physically portable but its `+19` cold steps is unacceptable. Expect public transfer roughly 40–80% of tune15 delta: `v7c_07` `0.01000–0.01006`, clean stack `0.00990–0.01000` vs V2 `0.01013`; require holdout gates to confirm.
- **Q3:** L5 small-`V` / wide-`W` / shifted math is conservative by construction (`m_est` shrinks `n_stage1` inverse-`V`, observed-arrival gates); polar `b2` is the only failing case. **KEEP & PATCH L5** with polar fallback below `253.15–258.15 K` (exact code patch in M1/Blueprint); if the patched L5 does not pass dev `worse_gt5k==0` with meaningful gain, **KILL** L5 and ship `L1_qcm_ff + cool-margin` without it. Never hardcode `263.15 K` holiday (prior kill).
- **Q4:** `margin_floor_k` regressed in Night-1 because a symmetric floor also cuts heating buffer in cold/mild (and without `qcm_ff` morning underprediction caused OOB); once `qcm_ff` cuts morning OOB, the cooling-side tighter bound `zhi_t = zhi_now - 0.08` saves cooling energy/`hotCE` (`-0.70%`) while the heating-side tightening adds `+19` `>5K` on `b2`. **Split asymmetric cool-only margin** (`margin_floor_cool_k=0.06–0.08` on `zhi_t` only; keep `margin_floor_k` or `margin_floor_heat_k=0.15` on `zlo_t`). Risk on extreme hot `hot_riyadh_p10k`/light steel is a `0.04 K` smaller upper buffer (0.08 vs 0.12) plus possible `>5K`; include both regimes in gate and require `worse_gt5k=0`. Prefer `0.08` over `0.06` for hidden tail margin unless `0.06` also passes cleanly.
- **Q5:** Remaining orthogonal levers worth exactly 1–2 tests each in the 16-config sweep: **(a) `qcm_ff_cold_gain=0.5`** (currently `0.0`, `observer_v3.py:57,457-460`; cold morning internal-gain step is unpredicted, wasting boiler/ASHP energy; test with zero cold tail gate), **(b) deeper late-day boiler drain `boiler_drain_hours=2.0`** (existing V6 kwarg used at `switched_mpc_v7.py:1437-1463`, harvests stored tank heat without burner; watch cold rebound), and **(c) cold-tail safety `fg_hours_mult=3.5`** (existing V6 kwarg, raises freeze-guard floor to cut post-holiday recovery `>5K`; watch gas). Also test `k_sigma_margin=0.85` (Night-1 `c11` PASS, `-0.04% J_rel`) and `cold_lock_t_out_k=278.15` in one stack each. Do **not** add ASHP code: `ashp_ood` gain is small; an ASHP “de-throttle” change lacks causal evidence beyond the existing 180 kW cap model (`air_source_heat_pump.py:85,195-205`) and `_compute_plant_heat_cap_z` already applies 0.45 diversity / 180 kW cap (`switched_mpc.py:230-234`). Evening step-down is already in code (M5); do not re-add it.
- **Q6:** **`RUN_STAGE3C2_THEN_STAGE3E`**; exact manifest and gates below.
- **Q7:** Engineering parity verified locally: `compute_v3_hash() == 2e740845abcfd609`, V2 hash locked `2992711848bcfa11`, tests `8/8`, zero forbidden direct/transitive imports in the 9 reachable policy files (`src/sb_ctrl/observer.py`, `observer_v2.py`, `topology.py`, `policies/supervisory.py`, `policies/switched_mpc.py`, `src/sb_ctrl_v3/*`). Latency `1.735 ms` mean on `(K=12,V=120)` this run, `2.69 ms` mean over 29 sweeps; worst-case `policy_ms_per_step < 3.2 ms`, well below `5.0 ms` / Kaggle `9.0 h`. Before submission: extend `smoke_gateway.py` to resolve V3 registry and run full `8,641`-step gateway parity; build self-contained bundle including `sb_ctrl_v3`; delete dead `L1_obs_decomp/L1_pontryagin_wake/L2/L3` code after freeze (keeping anchor flags false so anchor parity stays exact).

---

## 4. Lever-by-Lever Keep / Modify / Kill Decision Table

| Lever | Decision | Evidence / Root Cause (`file:line`) | Required Code/Config Action & Gate |
|---|---|---|---|
| **`L1_qcm_ff` warm (0.85 / 1.00 / evening)** | **KEEP + MODIFY config** | Genuine `cm_now` internal-gain square wave (`simulator_flexible_floor_plan.py:421-440`); `v7c_03` 1.00 beats 0.85 (`summary.json`); evening mirror already implemented (`observer_v3.py:472-486`) but blended measurement buffer (`:437-450`). | Use `qcm_ff_warm_gain=1.00` in stack configs; keep `0.85` fallback. Optional separate on/off measurement buffers; test shifted schedule regression. |
| **`cl273_lock1` (`lock=.085`, `cold_lock=273.15K`)** | **KEEP; test 278.15** | `v7c_07` PASS vs `v7c_08` lock0 `WORSTK_TAIL` (`dWK +0.53` vs `+0.34`), `switched_mpc_v7.py:1198-1204`. | Keep defaults for anchor/fallback; one config `cold_lock_t_out_k=278.15` to test heavy-slab/cold comfort; reject if `REGIME_REGRESS`/`dWK>0.40`. |
| **`L5` Safe Holiday Gate** | **MODIFY & KEEP conditionally, else KILL** | `observer_v3.py:257-306` 1/V two-stage; policy `1016-1034`, freeze guard `1066-1071`; fails only `b2_fairbanks_m15k` `+3/+4` steps on `v7c_01/10`. | Add polar fallback below `l5_polar_standby_k` (test `253.15` and `258.15 K`), exact V2 classification + freeze guard; require `worse_gt5k=0`; if patched L5 fails any gate, kill L5 from final stack. |
| **Asymmetric cool-only `margin_floor`** | **ADD (replaces symmetric v7c_13)** | Symmetric floor at `switched_mpc_v7.py:1161-1171,1281-1282` unlocks `hotCE -0.70%` but adds `+19` `>5K` on `b2`; Night-1 `c08` hotCE `-0.33%` but tune15 `+0.26%`. | Add `margin_floor_cool_k` applied only to `zhi_t`, default `None`→`margin_floor_k` (anchor parity); test `0.08` and `0.06`; keep heat floor `0.12` or test `0.15`; gate `NEW_GT5K=0`, especially `hot_riyadh`/`light_steel`. |
| **`L4_outlier_p_and_admm`** | **KILL** | `v7c_11` vs `v7c_10`: `J_rel -1.83%` vs `-1.84%`, `tune15 -2.79%` vs `-2.82%`, latency `2.82` vs `2.71 ms`; Zero marginal gain on top of `qcm_ff` (`summary.json`); standalone `v7_04` negligible `-0.05%`. | Remove from final config (keep flag default false for parity; delete code post-freeze). |
| **`L1_obs_decomp` (`+ cold_safe`)** | **KILL** | Strictly dominated by `qcm_ff` twin (`v7c_04..06/09/12/14/15`); adds `worse5k 1–3`, `dWK +0.52..+1.15 K`, weaker `J_rel` by `0.25–0.45%` (`summary.json`, Disclosure F). | Never include in Stage 3C-2 stack; keep default `False` for anchor; remove dead `_push_h6_and_eval_graph`/decomp code post-freeze. |
| **`k_sigma_margin`** | **TEST ONLY (0.85)** | Night-1 `c11_ksig_085` PASS (`J_rel -0.04%`, `tune15 -0.05%`, `16/29` wins, `dWK 0.00`); small but orthogonal transient margin. | One stack config `k_sigma_margin=0.85`; require clear incremental gain over stack; if neutral, drop (avoid bloat). |
| **New cold/ASHP levers: `qcm_ff_cold_gain=0.5`, `boiler_drain_hours=2.0`, `fg_hours_mult=3.5`** | **TEST (1 config each)** | `observer_v3.py:57,457-460` cold gain currently 0; `switched_mpc_v7.py:1437-1463` boiler drain default 1.5 h; `fg_hours_mult` existing V6 kwarg affects freeze floor. `cold_boiler`/`ashp_ood` are only `-0.06%/-0.04%` in `v7c_07`, leaving headroom. | Test cold gain `0.5` (standalone + stack), deeper drain `2.0 h`, `fg_hours_mult=3.5` for tail safety; kill any lever that regresses regime/station or creates `>5K`. Do not add new ASHP-specific code without evidence (`air_source_heat_pump.py:85,195-205`, `switched_mpc.py:230-234`). |

---

## 5. Action Blueprint

### 5A. Minimal Code Diff Required in `src/sb_ctrl_v3/` (Anchor-Parity Preserving)

1. **`observer_v3.py`**
   - Add constructor kwarg `l5_polar_standby_k: float = 238.15`, store `self._l5_polar_standby_k`.
   - At top of `_update_bayesian_occupancy` (`:179-185`) after the `not enable_safe_holiday_v3` branch:
     ```python
     if float(getattr(self, "_last_t_out", 290.0)) < self._l5_polar_standby_k:
         self._stage1_holiday = False
         return super()._update_bayesian_occupancy(cont_hour, dow, cm_now, num_occ)
     ```
     This makes below-polar L5 reproduce exact V2 Bayesian occupancy timing (no V2 edits; `_last_t_out` is set before the call in both V2/V3 update paths, `observer_v2.py:532-548`, `observer_v3.py:513-518`).
   - Optional minor: separate `_qcm_ff_step_on` / `_qcm_ff_step_off` buffers if testing evening measurement isolation (default current behavior unchanged if not enabled).
2. **`switched_mpc_v7.py`**
   - Add constructor kwargs `margin_floor_cool_k: float | None = None`, `margin_floor_heat_k: float | None = None`; pass `l5_polar_standby_k` to `CalibratedObserverV3` (`:117-127`).
   - In `select_action` margin block (`:1161-1171`):
     ```python
     floor_h = self.margin_floor_k if self.margin_floor_heat_k is None else self.margin_floor_heat_k
     floor_c = self.margin_floor_k if self.margin_floor_cool_k is None else self.margin_floor_cool_k
     base = self.k_sigma_margin * st.sigma_innov
     margin_v = np.clip(base, floor_h, 0.22) * taper_occ
     margin_cool_v = np.clip(base, floor_c, 0.22) * taper_occ
     ```
     When `enable_adaptive_margin` is false or in `warm_standby` / `precond` branches (lines `1168-1171,1183-1189,1240`), set both arrays equivalently (zeros for standby; `margin_floor_k` for precond); default both `None` yields exactly old `margin_v`.
   - Replace `zhi_t` bound at `:1282` with `zhi_now - margin_cool_v`; keep `zlo_t = zlo_now + margin_v` (`margin_floor_k/heat`).
   - L5 classification `:1016-1034`: add `polar_ok = t_out >= self.l5_polar_standby_k`; if `polar_ok` keep current block, else use V2-equivalent:
     ```python
     full_shutoff = cm_now and (st.is_holiday_full or st.all_departed_full)
     warm_standby = cm_now and (not full_shutoff) and (st.p_holiday >= 0.90 or st.all_departed)
     active_occupied = cm_now and (not full_shutoff) and (not warm_standby)
     ```
     Keep freeze guard condition `:1066-1071` unchanged (`full_shutoff | warm_standby` allows freeze protection).
   - All existing kwargs (`qcm_ff_warm_gain`, `qcm_ff_cold_gain`, `cold_lock_t_out_k`, `l5_polar_standby_k`, `k_sigma_margin`, `boiler_drain_hours`, `fg_hours_mult`) are already accepted; no other code changes needed.

Anchor validation before sweep: `v7c_00_v2_anchor` (`{}`) must reproduce `max_abs_mae_diff = 0.0` on all 29 scenarios and `scripts/test_v3_core.py` `8/8`; `v3d_01` replica must reproduce `v7c_07` metrics (`J_rel -1.469%`, `tune15 -2.335%`, `wins 23/15`, `dWK +0.343`, `0/0` `>5K`).

### 5B. Exact `<= 16`-Config Stage 3C-2 Manifest Table (`16 × 29 = 464` tasks)

All configs use policy `v7_graph_switched_mpc`; scenario list = exact `collect_dev_scenarios()` 29 unlocked dev scenarios; `expected_code_hash` = post-patch hash; `anchor_config_id = v3d_00_v2_anchor`. Every config must pass all 5 fail-closed gates (`scripts/summarize_sweep.py:209-221`) plus **no `worse_gt5k`**. Primary acceptance threshold for replacing `v7c_07`: **`J_rel <= -1.70%`, `tune15 <= -2.60%`, `hotCE <= -0.20%`, `wins29 >= 28`, `0/0` `>5K`, `dWK <= +0.40 K`, `pol_ms <= 3.5`**.

| # | `config_id` | `policy_kwargs` (exact) | Hypothesis | Kill / Pass criterion |
|---:|---|---|---|---|
| 0 | `v3d_00_v2_anchor` | `{}` | Exact V2/V7 anchor regression guard. | Must equal prior anchor (`max_abs_mae_diff=0.0`). |
| 1 | `v3d_01_qcm_cl273_ff85` | `{"enable_l1_qcm_ff": True, "precond_arrival_lock_h": 0.085, "cold_lock_t_out_k": 273.15}` | Exact `v7c_07` replica after patch. | Must match prior `v7c_07` metrics within sweep noise; otherwise code patch broke control path. |
| 2 | `v3d_02_qcm_cl273_ff100` | `#1 + {"qcm_ff_warm_gain": 1.0}` | `ff100` improves warm/mild gain with lower `dWK` (`v7c_03` evidence). | PASS all gates and beat #1; else use 0.85. |
| 3 | `v3d_03_qcm_L5polar258` | `#2 + {"enable_l5_safe_holiday": True, "l5_polar_standby_k": 258.15}` | Patched L5 polar fallback removes `b2` `+3` `>5K` while retaining cold/ashp gains. | `worse_gt5k=0`; cold/ashp non-regressive; improves J_rel >=0.25%. |
| 4 | `v3d_04_qcm_L5polar253` | `#2 + {"enable_l5_safe_holiday": True, "l5_polar_standby_k": 253.15}` | Threshold sensitivity `(-20 °C)` vs `258.15 K`; preserves L5 in more mild-cold days. | Compare #3/#4; pick lower J_rel with `0/0` `>5K`. |
| 5 | `v3d_05_qcm_coolmargin08` | `#2 + {"margin_floor_cool_k": 0.08}` | Asymmetric cooling-only margin saves hotCE without heating-side cold-tail cost. | PASS gates, `hotCE <= -0.20%`, `dWK <= +0.25`, `worse_gt5k=0`. |
| 6 | `v3d_06_qcm_coolmargin06` | `#2 + {"margin_floor_cool_k": 0.06}` | More aggressive cool-only upper margin; check hot/light-steel `>5K` headroom. | Only select if PASS all gates and not worse tail than #5; else reject as risky. |
| 7 | `v3d_07_clean_stack_ff100` | `#3 + {"qcm_ff_warm_gain": 1.0, "margin_floor_cool_k": 0.08}` | Predicted primary clean stack (`ff100 + patched L5 polar258 + cool-only mfloor0.08`). | Must hit acceptance threshold above; `0/0` `>5K`, `dWK<=+0.40`; else freeze fallback. |
| 8 | `v3d_08_clean_stack_heatf15` | `#7 + {"margin_floor_heat_k": 0.15}` | Extra heating-side safety margin for heavy-slab unseen `conf-15` and `-57 °C` recovery. | Compare cold tail/gas vs #7; require `hotCE<=-0.20%` and better tail safety without J_rel loss >0.15%. |
| 9 | `v3d_09_qcm_coldgain05` | `#2 + {"qcm_ff_cold_gain": 0.5}` | Feed-forward cold-morning internal-gain step saves boiler/ASHP baseline energy. | `cold_boiler`/`ashp_ood` improve; no `>5K` or morning OOB regression; else kill cold gain. |
| 10 | `v3d_10_stack_coldgain05` | `#7 + {"qcm_ff_cold_gain": 0.5}` | Cold-gain leverage on clean stack; direct cold/ashp ROI test. | Must improve cold/ashp vs #7 without harming hot/mild/tail; else kill. |
| 11 | `v3d_11_qcm_cl278_ff100` | `#2 + {"cold_lock_t_out_k": 278.15}` | Extend cold preheat lock from `0 °C` to `+5 °C` for heavy-slab/cold ASHP mornings. | PASS gates; cold/ashp wins with no `>5K`; reject if REGIME_REGRESS. |
| 12 | `v3d_12_stack_ksig085` | `#7 + {"k_sigma_margin": 0.85}` | Night-1 `c11` adaptive-margin additive lever. | Must add >=0.10% J_rel over #7 with `0/0` `>5K`; else drop. |
| 13 | `v3d_13_stack_drain20` | `#7 + {"boiler_drain_hours": 2.0}` | Deeper late-day boiler tank drain saves gas in cold_boiler. | PASS gates; cold improves without cold-tail `>5K`/dWK; else kill. |
| 14 | `v3d_14_stack_fg35` | `#7 + {"fg_hours_mult": 3.5}` | Raised freeze-guard floor reduces post-holiday/ cold-snap recovery `>5K` tail. | PASS gates; `dWK <= +0.25` vs #7; gas regression <=0.10% J_rel; else drop. |
| 15 | `v3d_15_stack_cl275` | `#7 + {"cold_lock_t_out_k": 275.15}` | Midpoint cold-lock threshold; safer than 278.15 for mild shoulder. | Compare #11/#15; pick better cold/ashp with no regime regression. |

Selection rule: among configs passing all gates **and** the upgrade threshold, pick lowest `j_bal_rel_delta_pct` (tie-break lower `worst_k_delta_max`, then lower `hot_ce_delta_pct`). If none meet the upgrade threshold, stop Stage 3C-2 and freeze `v3d_01`/`v7c_07` as the holdout candidate (do not burn extra configs on the 29 dev scenarios). Speed execution must preserve the existing rules (`scripts/speed/submit_sweep.sh`, `_cpu_cap.sh`): `sbatch` only on login nodes, `<= 29/32` account CPUs, single-thread BLAS, `trap` cleanup, `<= 28` array conc + 1 gather, `ps` partition, `7-00:00:00` walltime.

---

## 6. Pre-Registration & Kaggle 2-Slot Promotion Checklist

### 6A. `reports/v3_preregistration.md` Contents to Lock *Before* Holdout Run

1. **Freeze point:** write and commit (or hash-lock) exact selected `policy_kwargs`, exact `code_hash` (post Stage 3C-2 patch), exact `src/sb_ctrl_v3` + `sb_ctrl` tree SHA, and selected config rationale **before** any `conf-15` / `audit-18` rollout. Record zero prior holdout touches. No code/kwargs changes after this file is locked.
2. **One-shot candidate:** exactly **one** selected Stage 3C-2 `PASS` config (fallback only if Stage 3C-2 yields no upgrade-qualified config: locked `v7c_07` kwargs on anchor-parity-verified patch). Do not run multiple candidates against holdouts; no holdout-guided selection.
3. **Exact `conf-15` gates** (V2 locked baseline = `0.008051`, `0.00% >5K`):
   - Mean MAE **`<= 0.007970`** (`>= 1.0%` improvement vs V2) with **`>= 10/15`** per-scenario wins vs V2.
   - Occupied `>5K` steps **`0.00%` on every `conf-15` scenario**.
   - `max` per-scenario `worst_occ_excursion_k` delta vs V2 **`<= +0.50 K`** (no scenario > `+0.50 K`).
   - No single `conf-15` scenario regression **`> +1.0%`** MAE vs V2; no station-mean regression **`> +0.50%`**.
4. **Exact `audit-18` gates** (V2 locked baseline = `0.006333`, `0.00% >5K`):
   - Mean MAE **`<= 0.006270`** (`>= 1.0%` improvement vs V2) with **`>= 11/18`** per-scenario wins vs V2.
   - Occupied `>5K` steps **`0.00%` on every `audit-18` scenario**.
   - `max` per-scenario `worst_occ_excursion_k` delta vs V2 **`<= +0.50 K`**.
   - No single `audit-18` scenario regression **`> +1.0%`** MAE vs V2; no station/regime mean regression **`> +0.50%`**.
5. **Engineering gates (must hold before upload):** `scripts/test_v3_core.py` `8/8`; AST isolation zero `smart_buildings`/network/subprocess/writes in bundle; `smoke_gateway.py` extended for `v7_graph_switched_mpc` and full **`8,641`-step gateway parity** (`gateway_steps == direct_steps == 8640+1`, action hash match, `abs_diff < 1e-6`); self-contained Kaggle bundle built from `sb_ctrl_v3` + `sb_ctrl` self-contained; predicted 30-scenario runtime `<= 8.0 h` local mix (leave margin under `9.0 h`); no stray output files.
6. **Promotion / fallback tree:**
   - **All conf-15 + audit-18 + engineering gates PASS:** promote v7 to **Slot A** (new Kaggle submission; `v7_graph_switched_mpc` + frozen kwargs); select final 2 = **`{Slot A = v7 winner, Slot B = Locked V2 59272988 (0.01013)}`**; **retire V1 `59216721` (0.01032)`** from final selection.
   - **Any holdout gate FAILS:** do **not** tune, edit, or re-run on holdouts; do **not** submit v7 as a final; retain **Slot A = Locked V2 `59272988` (0.01013)** and **Slot B = Locked V1 `59216721` (0.01032)** (locked immutable pair) for the deadline.
   - **Submission sequencing:** submit only the single frozen v7 bundle once; wait for Kaggle scored result; verify public LB improvement vs `0.01013` and runtime within `9.0 h`; then set final 2-slot selection in Kaggle UI before **2027-01-15 23:59 UTC**. If v7 public LB is not better than V2 or runtime exceeds `9.0 h`, deselect v7 and keep V2/V1; never iterate v7 on holdout or public LB.
7. **Speed HPC compliance reminder for Stage 3C-2 (if executed):** `sbatch`/`squeue`/`sacct` only on login nodes; zero `python`/`uv`/rollout/`tar` on `speed-submit*`; `'bash -s' <<'EOF'` `tcsh`-safe remote commands; `<= 32` total `R+PD` CPUs (`<=28` array + `1` gather); tiny `<100 KB` `summary.{md,json}` rsync only; `-p ps -t 7-00:00:00 -c 1 --mem=4G`, `sb_`-prefixed `-J`, `umask 077`, single-thread BLAS env, `trap` `$SLURM_TMPDIR` cleanup.

---

### Bottom Line

Freeze is premature while a single `-57 °C` outlier and a stale `0.85` knob are the only differences between `v7c_07` (`-1.47% J_rel`) and a clean `~-1.9% to -2.1% J_rel` stack. The proposed 16-config Stage 3C-2 sweep is tightly scoped, anchor-parity-preserving, and directly tests only physics/knob hypotheses already evidenced in Stage 3C. **Run it; if no config clears the material-upgrade gates, freeze `v7c_07` immediately and proceed to one-shot Stage 3E.** Holdouts remain at `0` touches until `reports/v3_preregistration.md` is locked.
