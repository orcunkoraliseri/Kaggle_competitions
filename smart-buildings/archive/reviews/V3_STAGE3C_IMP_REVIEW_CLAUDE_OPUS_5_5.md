# V3 Stage 3C IMP Review — Claude Opus 5.5

**Date:** 2026-12-15 · **Scope:** read-only audit of `v3_stage3c_stack` (`464/464`, `code_hash = 2e740845abcfd609`) and `src/sb_ctrl_v3/` · **Holdouts:** `conf-15` / `audit-18` untouched · **No** Speed, SSH or Colab use.

**What I checked myself:**
- **Code and artifacts read:**
  - `scripts/summarize_sweep.py` and the episode-metric code in `src/sb_ctrl/env_utils.py`
  - `observer_v3.py` (the `qcm_ff` and L5 sections) and `switched_mpc_v7.py` (L5 branch, arrival lock, margin)
  - `observer_v2.py` (holiday filter) and the V6 defaults
  - the `sbsim` internal-gain, occupancy, schedule and observation code
  - all 30 training `config.{yaml,gin}`
  - the manifest and summary, `scripts/test_v3_core.py`, and the V2 Kaggle notebook
- **Local probe:** one read-only run (script in the session scratchpad, nothing written to the repo). It compares the V7 code path with one lever switched on but unable to fire (`cold_lock_t_out_k = 1.0`) against V6, over **576 live `sbsim` steps** on `building_train_2/phoenix_6` and `building_train_2/fairbanks_2`. Result: **bit-exact** (`max_cont_diff = 0.0`, `max_disc_diff = 0`).
- **Not verifiable locally:** the per-scenario numbers in Disclosures B and C. The local `summary.json` holds aggregates only; the per-episode cache is on Speed.

---

## 1. Executive Verdict — `RUN_STAGE3C2_THEN_STAGE3E` (conditional, time-boxed)

`v7c_07_qcm_cl273_lock1` is a real gain with a verified mechanism:
- In `sbsim`, internal gain is a 10 W/m² square wave. It steps from 0.2× to 1.0× exactly when the **observable** `comfort_mode_now` flag flips (`simulator_flexible_floor_plan.py:429-439`, `environment.py:1337-1340`).
- The controller sees zone temperatures one step late, and arrivals start at the same instant (`earliest_expected_arrival_hour = 6 = morning_start_hour` in all 30 configs). So the first, heavily weighted arrivals land in a zone the observer has not caught up on yet.
- `L1_qcm_ff` removes that lag. The result is 15/15 tune wins and 0 tail regressions.

**Realistic Public LB (expected range and central estimate):**

| Candidate | Expected range | Central | vs `0.01013` |
|---|---|---|---|
| `v7c_07` | `0.00999 – 0.01006` | `≈ 0.01003` | `−0.7%` to `−1.4%` |
| Clean stack (`v7c_10`-class; `tune15 Δ = −0.000171`, `J_abs = −1.11%`) | `0.00996 – 0.01004` | `≈ 0.01001` | |

How the `v7c_07` range is built:
- **Transfer ratio.** Between V1 and V2, the `tune15` absolute gain of `−0.000272` became `−0.00019` on the LB. That is an absolute transfer ratio of **`0.70`**. In relative terms V2 kept only 43% of its gain, because LB MAE is 1.67× the `tune15` MAE.
- **Lower bound.** Apply the `0.5–1.0` ratio to `v7c_07`'s `tune15 Δ = −0.000142`.
- **Upper bound.** The relative model with `J_abs = −0.74%`.

So Stage 3C-2's realistic upside over `v7c_07` is only **`~0.00002–0.00004`** on the LB, i.e. 2–4 display ticks. The cost is also small:
- one ~5 h overnight sweep on idle `ps` CPUs
- 29 days left
- sealed holdouts
- V2 already hedging Slot B

**Run it only if all three conditions hold:**
1. `reports/v3_preregistration.md` is committed **before** launch, naming `v7c_07` as the locked fallback and fixing the promotion rule (§5, §6).
2. Exactly one sweep. No Stage 3C-3 whatever the outcome.
3. No gate amendments. The `NEW_GT5K` failure gets fixed in the code (cold-latched L5), not by relaxing the gate.

If these can't be met by **2026-12-18**, freeze `v7c_07`.

---

## 2. 4-Axis Adversarial Scorecard

| Axis | Score | Basis |
|---|:---:|---|
| **A — Physics fidelity & `L1_qcm_ff` causality** | **4/5** | **For:** the causal chain is confirmed in simulator source. The schedule-locked gain step is observable through `comfort_mode_now`, and the 1-step lag is compensated by the pending-`dq` alignment (`observer_v3.py:410-422,452-471`). Holiday behaviour is physically correct (Q1). **Against:** the `d_on`/`d_off` estimator mixes the gain step with first-hour solar, envelope and occupant ramps (`observer_v3.py:425-450`). The gain is tuned empirically: `1.00` beats `0.85` by only `0.06 pp`. |
| **B — Unseen-test generalization & tail** | **3/5** | **For:** broad wins (`23/29`, `15/15` tune, all 5 stations). **Against:** all 30 training configs share identical values for exactly the parameters `qcm_ff` and `lock1` exploit (internal gain `10.0` W/m², standby `0.2`, arrivals `06–12`). The dev bank has **zero diversity** there. L5 and `mfloor` both trip the polar tail. Heavy slab × mild morning (`0–15 °C`) × `lock1` is untested. |
| **C — Experimental discipline & holdout hygiene** | **4/5** | **For:** 0 holdout touches, fail-closed gates, anchor parity `0.0`, and the V7 code path confirmed bit-exact by my probe. **Against:** 58 configs over 4 sweeps on the same 29 scenarios. `P(beat) = 1.000` only describes this bank. The evaluator prompt has 4 factual errors that would misdirect 3C-2 (m1). |
| **D — Engineering, `≤ 9.0 h` latency, Speed compliance** | **4/5** | **For:** no `smart_buildings`, network or subprocess imports (`test_v3_core.py:94-107`). The `qcm` path is O(V) NumPy. `2.69 ms/step` against a `5.0 ms` gate. **Against:** no `kaggle_push_v3` exists yet. Graph priors are computed at init for every config. The parity test only covers the delegate path. The prompt's 3C-2 timing estimate is about 4× too low. |
| **Hard Red-Override** | **None** | No BLOCKER found. |

---

## 3. Ranked Findings

### MAJOR

**M1 — The `margin_floor_k = 0.08` "synergy" is a misattribution.**
`v7c_13` differs from `v7c_10` **only** by `margin_floor_k = 0.08` (manifest).

Marginal effect, computed from `summary.json`:

| Metric | Change |
|---|---|
| `J_rel` | `−0.06 pp` |
| `tune15` | **`+0.08 pp` (worse)** |
| `hotCE` | `−0.34 pp` |
| Stations | Atlanta `−0.33`, Singapore `−0.11`, **Denver `+0.55`**, Fairbanks `+0.16`, Phoenix `+0.09` |
| `b2_fairbanks_m15k` | `+16` more `>5K` steps (`3 → 19`, per Disclosure C) |

Night-1's standalone `c08` `hotCE` (`−0.33%`) ≈ this `−0.34 pp` marginal, so the effect is **additive, not synergy**. The headline `−1.91%` decomposes as `qcm −1.32`, then `lock1/cl273 −0.15`, then `L5 −0.37`, then `floor −0.06`.
- **Root cause.** The floor is symmetric. `margin_v` sets both `zlo_t` and `zhi_t` (`switched_mpc_v7.py:1161-1171,1281-1282`), so lowering it also tightens the heating target. The V6 default is `0.12 K` (`switched_mpc.py:61`).
- **Failure mode.** Heating-dominated hidden scenarios pay a Denver-type cost. The LB appears cold-heavier than `tune15`.
- **Fix.** Use a cooling-only `margin_floor_cool_k` (patch in §5). No OAT gate is needed, because `zhi_t` only binds when cooling.

**M2 — L5's polar gate covers only one of its three early-standby paths.**
- **Gap.** `l5_polar_standby_k` only blocks `is_holiday_full → full_shutoff`. Both `stage1_holiday` and `is_holiday_full` still drive `warm_standby` at any outdoor temperature (`switched_mpc_v7.py:1016-1026`).
- **Timing.** L5 timing (`observer_v3.py:257-263`: `p_arr = 1/48`, `m_est = 0.70·V`) against V2 (`observer_v2.py:394-395`, `eff_arr_rate` capped at `8`):

| `V` | V2 `p ≥ 0.90` | V2 `p ≥ 0.995` | L5 stage 1 | L5 stage 2 |
|---:|---:|---:|---:|---:|
| 5 | 68 st (5.67 h) | 107 st (8.92 h) | 76 st (6.33 h) | 131 st (10.9 h) |
| 12 | 46 st (3.83 h) | 72 st (6.00 h) | 32 st (2.67 h) | 55 st (4.58 h) |
| 37 (`b2`) | 24 st (2.00 h) | 38 st (3.17 h) | **11 st (0.92 h)** | **18 st (1.50 h)** |
| 120 | 24 st (2.00 h) | 38 st (3.17 h) | 6 st (0.50 h) | 12 st (1.00 h) |

- **False holidays are not the risk.** The simulator's per-step arrival probability is `1/n_halfway = 1/36` over a `06:00–12:59` window (`randomized_arrival_departure_occupancy.py:99-123`), with 1–2 occupants per zone. That puts L5's stage-1 false-positive rate per workday at **`1–2e-5`** for all `V`. It is `≤ 3.4e-4` for an 8 h window and `≤ 4.9e-3` for a 12 h window.
- **The risk is the tail.** Standby starts earlier and carries a slab deficit into a capacity-saturated post-holiday morning.
- **L5's gain is broad, not cold-specific.** Adding L5 to `v7c_07` gives `−0.37 pp` `J_rel`. All 5 stations improve, including Singapore `−0.45` and hot `−0.23`. A gate that only acts on cold days should keep most of it.
- **Fix:** a day-latched cold gate (§5).
- **Falsification test:** if both the `238.15 K` and `253.15 K` latched variants still show `worse_gt5k` on `b2_fairbanks_m15k`, Disclosure C's holiday-timing mechanism is wrong. In that case, kill L5.

**M3 — The dev bank has zero diversity on the exact parameters `v7c_07` exploits.**
All 30 training configs share:
- `internal_gain_w_per_m2 = 10.0`
- `internal_gain_standby_fraction = 0.2`
- `earliest_expected_arrival_hour = 6 = morning_start_hour`
- `latest_expected_arrival_hour = 12`

(`work_occupancy` is 1 in 10 configs and 2 in 20.)

The schedule *timing* is covered: hours come from metadata (`topology.py:262-263`), `cm_now` comes from the observation, and `v2_shift_sched_0820` is in the bank. But the gain *magnitude* and the *coincidence of arrivals with the flip* are not.
- **Failure mode on hidden data.** If hidden buildings have later first arrivals than `morning_start`, different internal gains, or heavy slabs (`building_train_1` in `conf-15`), the `06–09` gain **shrinks**. It should not reverse: the step is learned online and clipped to `[0, 4000]` per zone (`observer_v3.py:425-450`).
- **Fix: a diagnostic out-of-distribution (OOD) strip.** It is a gate, not part of the ranking: no new `>5K`, and MAE `≤` anchor `+0.25%`. Add it to the 3C-2 bank only if the `v2_stress` generator can produce it in under 1 h; otherwise skip it. Three scenarios:
  - (a) a hot scenario with `internal_gain_w_per_m2 = 0`
  - (b) a hot scenario with `20.0` W/m² and standby `0.5`
  - (c) the `cold_heavy` building on **unshifted** Denver weather, which tests `lock1` at `0–15 °C`

**M4 — 3C-2 logistics are mis-scoped (time and cache).**
- **Time.** Stage 3C ran for **~6 h**, not ~1.5 h: `15/464` done at 16:24 UTC, `257/464` at 19:53, ETA 21:35–22:20 (`PROJECT_BOARD.md:6,160`). That fits ~13.6 min per episode (`projected_259200_h / 30`) × 464 tasks / 28 workers.
- **Cache.** Any `src/` patch changes `code_hash`, which invalidates the anchor and `v7c_07` caches.
- **Fix:**
  - Budget **5–6 h** for 3C-2.
  - Include `d00` (anchor) and `d01` (a `v7c_07` replica) as non-perturbation controls.
  - **Stop** if `d00` doesn't reproduce `v7c_00` exactly (29/29 at `0.0`), or `d01` doesn't reproduce `v7c_07`'s per-scenario MAE exactly (`0.0`).

### MINOR

**m1 — Factual errors in the evaluator prompt that would misdirect 3C-2:**
- (a) **The evening `qcm` step-down already exists.** `observer_v3.py:472-485` applies `dq_off = −_qcm_ff_applied` at `True → False`, with the same 1-step alignment. It is not a new lever. If the morning was cold-gated, there is no evening feed-forward, but that is harmless: departures fall in `13–19 h`, so the building is empty after 19:00.
- (b) **The V2 margin floor is `0.12 K`** (`switched_mpc.py:61`), not `0.15 K`.
- (c) **The tests live in `scripts/`** (`scripts/test_v3_core.py`, `scripts/test_speed_sweep_harness.py`); there is no `tests/` directory.
- (d) **Turnaround is ~6 h, not 1.5 h** (see M4).

**m2 — The parity test only exercises the delegate path.** With no lever enabled, `switched_mpc_v7.py:998-999` simply returns `super().select_action()`, so `test_2` (`test_v3_core.py:110-141`) is bit-exact by construction. My probe shows the re-implemented path is also bit-exact with an inert lever, so attributing the `v7c_*` gains to the levers is sound.
- **Fix:** add a `test_2b` (V7 with `cold_lock_t_out_k = 1.0` vs V6, 288 steps, 2 scenarios) to guard future edits.

**m3 — Graph priors are extracted at init for every config** (`observer_v3.py:79-87`; `cv2`/`scipy` fallbacks at `graph_priors.py:19-27`). Only decomp uses them, and decomp is bypassed when `qcm` is on (`observer_v3.py:498-501`). For `v7c_07` they add a small crash surface on unseen floor plans and no benefit.
- **Fix:** skip the extraction when `enable_explicit_load_decomp=False` (the flag is set at `observer_v3.py:73`). The `d01` replica will prove behaviour is unchanged.

**m4 — `P(beat) = 1.000` is a within-bank number** (`summarize_sweep.py:37-62`). It resamples the same 29 scenarios after picking the best of 58 configs on them, so it says nothing about transfer. Project the LB from absolute `tune15` / `J_abs` deltas instead (§1).

**m5 — Disclosures B and C can't be audited locally.** `summary.json` carries aggregates only.
- **Fix:** have `summarize_sweep.py` also write a compact per-scenario block (`mae`, `pct_gt5k`, `worst_k` per config). That is a few KB, within the `< 100 KB` rsync rule.

**m6 — `pol_ms` and `projected_259200_h` mostly measure node noise (±0.4 ms).**
- `v7c_02` and `v7c_03` differ by one float constant, yet show `2.80` vs `3.01 ms`.
- `v7c_01` runs more logic than the anchor, yet shows `2.18 < 2.42 ms`.
- `projected_259200_h` spans `5.85–7.74 h` because it follows `sim_ms` on mixed hardware.

The `qcm` path adds about 10 O(V) operations per step (`observer_v3.py:410-485`). `+0.3 ms/step` × `259,200` steps is about `+0.02 h`. The real `9.0 h` check is the Kaggle run itself.

**m7 — The `qcm` estimator is biased, but tolerably.** Its 60-min window still contains about 29% of the occupant arrivals (`1 − (35/36)^12`) plus the solar and envelope ramp. The first estimate is `0.5·d_on`, which starts conservative (`observer_v3.py:434`). That `1.00` beat `0.85` suggests the net bias is small. The `1.15` diagnostic in §5 locates the optimum.

---

## 4. Lever-by-Lever Keep / Modify / Kill

| Lever | Decision | Evidence (marginal, from `summary.json`) | 3C-2 / freeze setting |
|---|---|---|---|
| `L1_qcm_ff` warm gain | **KEEP; MODIFY → `1.00`** (only via the 3C-2 promotion rule) | `1.00` vs `0.85`: `J_rel −0.06`, `tune15 −0.09`, all 5 stations better, `dWK` unchanged | `1.00` in every 3C-2 stack; `1.15` as a non-promotable diagnostic |
| `qcm` evening step-down | **ALREADY IMPLEMENTED** | `observer_v3.py:472-485` | — |
| `qcm_ff_cold_gain` | **KEEP `0.0`** | Feed-forward on a cold morning would cut preheat when the slab is coldest, which is where the `>5K` tail lives. No dev upside shown. | — |
| `cl273_lock1` | **KEEP `273.15 K` / `0.085 h`** | Adds `−0.15 pp` (Denver `−0.69`). `lock0` is worse (`+0.15 pp`, `dWK +0.19`). `cl268` = `cl273` in the decomp twins. | `278.15 K` as a diagnostic only (does not change the frozen config) |
| L5 safe holiday | **KEEP & PATCH** (cold day-latch) | `−0.37 pp`, broad across all stations; the only failure is polar `b2_m15k` | latch at `238.15` / `253.15`, plus a stage-2-only mode |
| Symmetric `margin_floor_k = 0.08` | **KILL** | `J_rel −0.06`, `tune15 +0.08`, Denver `+0.55`, `+16` polar `>5K` steps | — |
| Cooling-only `margin_floor_cool_k` (new) | **TEST** | Atlanta `−0.33`, Singapore `−0.11` and `hotCE −0.34` come from the cooling side | `0.08`, `0.06` |
| `L4_outlier_p_and_admm` | **KILL** | `+0.02 pp J_rel`, `+0.03 tune15`, ASHP `+0.10` on top of `v7c_10` | off |
| `L1_obs_decomp` | **KILL** | `+0.27 pp` worse than its `qcm` twin; `tune15 +0.48`; Singapore `+1.23..+1.36` | off; skip graph priors (m3) |
| `k_sigma_margin = 0.85` | **KILL** | Night-1 `−0.04%` is noise | `0.65` |
| `L1_wake` / `L2` / `L3` | **KILLED** (Sweeps 2–3) | — | off; don't delete the code before freeze (it changes the hash) |
| New `cold_boiler` / `ashp_ood` lever | **NONE in 3C-2** | No candidate has dev evidence. ASHP de-throttling or a deeper tank drain would add new code exactly where the `>5K` tail lives. Cold-safe L5 *is* the `cold_boiler` lever (`−0.41 pp` cold in `v7c_10`). | — |

---

## 5. Action Blueprint — Stage 3C-2 (`v3_stage3c2`)

### Minimal code diff (defaults are bit-exact with today's behaviour; `d01` proves it)

1. **Constructor kwargs** (`switched_mpc_v7.py`):
   - `margin_floor_cool_k: float = -1.0`
   - `l5_cold_latch_k: float = 0.0`
   - `l5_cold_stage2_only: bool = False`
   - New state: `self._l5_dow = -1`, `self._l5_cold_day = False`
2. **L5 branch** (replace `switched_mpc_v7.py:1016-1026`):
   ```python
   if self.enable_l5_safe_holiday:
       if dow != self._l5_dow:
           self._l5_dow, self._l5_cold_day = dow, False
       if t_out < self.l5_cold_latch_k:
           self._l5_cold_day = True
       cold = self._l5_cold_day
       s1 = st.stage1_holiday and not cold
       s2 = st.is_holiday_full and ((not cold) or self.l5_cold_stage2_only)
       full_shutoff = cm_now and (
           st.all_departed_full
           or (s2 and (not cold) and t_out >= self.l5_polar_standby_k)
       )
       warm_standby = cm_now and (not full_shutoff) and (s1 or s2 or st.all_departed)
       active_occupied = cm_now and (not full_shutoff) and (not warm_standby)
   ```
   - **When not cold:** identical to today.
   - **Cold-latched holiday:** holiday standby is off and the building stays conditioned. That is more conservative than V2. The `all_departed` rules are unchanged (V2-identical).
   - **Stage-2-only mode:** standby starts at stage 2 (1.5 h at `V = 37`, vs V2's 2.0 h), with no holiday shutoff.
3. **Cooling-only margin** (insert just before `switched_mpc_v7.py:1281`):
   ```python
   margin_hi = margin_v
   if active_occupied and self.margin_floor_cool_k >= 0.0 and self.n_zones > 0:
       base_hi = (
           np.clip(self.k_sigma_margin * st.sigma_innov, self.margin_floor_cool_k, 0.22)
           if self.enable_adaptive_margin
           else np.full(self.n_zones, self.margin_floor_cool_k, dtype=np.float64)
       )
       margin_hi = base_hi * taper_occ
   zlo_t = np.minimum(zhi_now - 0.4, zlo_now + margin_v)
   zhi_t = np.maximum(zlo_t + 0.4, zhi_now - margin_hi)
   ```
4. **Graph priors** (`observer_v3.py:79-87`): when `not enable_explicit_load_decomp`, set `w_norm = zeros((V, V))`, `has_nbr = zeros(V, bool)`, `graph_ok = False`, and skip the extraction.
5. **Tests** (`scripts/test_v3_core.py`): add `test_2b` (V7-path parity with an inert lever), then rerun `8/8 + 1` and the `(K=12, V=120)` latency test.

### Manifest (13 configs × 29 scenarios = 377 tasks; +39 with the optional OOD strip; ~5–5.5 h)

The **shorthand** used below:
- **`QFF`** = `enable_l1_qcm_ff=True, precond_arrival_lock_h=0.085, cold_lock_t_out_k=273.15` (that is, `v7c_07`)
- **`G1`** = `qcm_ff_warm_gain=1.0`
- **`L5`** = `enable_l5_safe_holiday=True`

| `config_id` | `policy_kwargs` (`v7_graph_switched_mpc`) | Hypothesis | Pass / kill criterion |
|---|---|---|---|
| `d00_anchor` | `{}` | V2 parity | 29/29 diff vs `v7c_00` = `0.0`, else **STOP** |
| `d01_v7c07_replica` | `QFF` | The patch is inert | Per-scenario MAE = `v7c_07` (`0.0`), else **STOP** |
| `d02_g100` | `QFF + G1` | The gain stacks (`≈ −0.06 pp`) | `PASS` and `J_rel ≤ d01` |
| `d03_g100_cool08` | `d02 + margin_floor_cool_k=0.08` | Keeps the Atl/Sin/`hotCE` gain without the Denver loss | `PASS`; Denver `≤ d02 + 0.10 pp`; `hotCE ≤ d02 − 0.15 pp` |
| `d04_g100_cool06` | `d02 + margin_floor_cool_k=0.06` | Dose-response | Kill the cool floor if `d04` and `d03` both fail to beat `d02` |
| `d05_g100_L5raw` | `d02 + L5` | Reference: the cost of gating (expect `REJECT:NEW_GT5K`) | Not promotable |
| `d06_g100_L5latch238` | `d05 + l5_cold_latch_k=238.15` | A minimal polar latch fixes `b2_m15k` | `PASS`; keeps `≥ 70%` of `d05`'s gain over `d02` |
| `d07_g100_L5latch253` | `d05 + l5_cold_latch_k=253.15` | A conservative latch | `PASS`; keeps `≥ 50%` |
| `d08_g100_L5s2_253` | `d05 + l5_cold_latch_k=253.15, l5_cold_stage2_only=True` | Near-V2 timing in the cold | `PASS` |
| `d09_stackA` | `d07 + margin_floor_cool_k=0.08` | Full conservative stack | `PASS` |
| `d10_stackB` | `d06 + margin_floor_cool_k=0.08` | Full minimal-latch stack | `PASS` |
| `d11_g100_cl278` | `d02 + cold_lock_t_out_k=278.15` | Cost of heavy-slab insurance | **Diagnostic only** |
| `d12_g115` | `QFF + qcm_ff_warm_gain=1.15` | Is the learned step biased low? | **Diagnostic only** |

**Pre-registered promotion rule.**
- **Eligible:** `d02–d04` and `d06–d10` with status `PASS`, under the **unchanged** gates.
- **Pick:** the one with the best `J_rel`.
- **It replaces `d01` (= `v7c_07`) only if ALL of these hold:**
  - `J_rel ≤ d01 − 0.20 pp`
  - `tune15 ≤ d01 − 0.15 pp`
  - `cold_boiler ≤ d01 + 0.10 pp`
  - every station `≤ d01 + 0.30 pp`
  - the OOD strip (if run) is clean
- **Ties** (within `0.05 pp` `J_rel`) go to the config with fewer non-default kwargs.
- **Otherwise** the primary is `v7c_07`.
- **Expected outcome:** `d09`/`d10` at roughly `J_rel −1.75..−1.95%` and `tune15 −2.7..−2.9%`, which would clear the bar.

**If `FREEZE_FOR_STAGE3E` is chosen instead:** freeze `QFF` exactly (`v7c_07`, `code_hash = 2e740845abcfd609`). That gives up about `0.4–0.5 pp` `J_rel` of stack headroom, which is only `~0.00002–0.00004` on the LB.

### Speed HPC compliance (must be kept)
- **Login nodes:** zero compute on `speed-submit*`. Only `sbatch`, `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Remote shell:** wrap every command in `'bash -s' <<'EOF'` (the remote shell is `tcsh`).
- **CPU cap:** check live `squeue -r -u "$USER"` first, then submit through `scripts/speed/submit_sweep.sh` / `_cpu_cap.sh`. Max `≤ 28` workers + 1 gather (`≤ 29/32` CPUs). CPU only.
- **SLURM header:** `#SBATCH -p ps -t 7-00:00:00 -c 1 --mem=4G -J sb_v3c2_*`.
- **Job environment:** `umask 077`, `OMP/OPENBLAS/MKL/NUMEXPR/NUMBA_NUM_THREADS=1`, and a `$SLURM_TMPDIR` cleanup `trap`.
- **Pulling results:** fetch only `summary.{md,json}`, with separate `rsync -az` calls. Never sync `cache/`.

---

## 6. Pre-Registration (`reports/v3_preregistration.md`) & Kaggle 2-Slot Checklist

**Commit this file before 3C-2 launches.**

**A. Locked fallback `F`.** The `QFF` kwargs at the 3C-2 `code_hash`, which `d01` proves bit-exact with `v7c_07`.

**B. Primary `P`.** The 3C-2 winner chosen by the §5 rule, or `F` if nothing qualifies.

**C. One-shot holdout.**
- Run `P` and `F` together in one array: `conf-15 + audit-18`, 33 scenarios each, 66 tasks, about 45 min.
- Use the locked `code_hash`, and make **zero** code or kwargs edits after reading the results.
- The V2 reference is the per-scenario holdout episodes from Phase 2E. If they aren't cached, run V2 in the same array.
- **Each candidate must pass ALL of these gates:**

| # | Gate |
|---|---|
| 1 | `conf-15` mean `≤ 0.008051` (V2) **and** `≥ 9/15` wins vs V2 |
| 2 | `audit-18` mean `≤ 0.006333` (V2) **and** `≥ 11/18` wins vs V2 |
| 3 | Pooled 33-scenario mean improves by `≥ 0.30%` vs V2 |
| 4 | `>5K` = **`0.00%`** on every holdout scenario (V2 = `0.00%` on both) |
| 5 | Per-scenario `worst_occ_excursion_k ≤ V2 + 0.50 K` |
| 6 | Mean `policy_ms_per_step ≤ 5.0` |

- **Decision:**
  - If `P` passes, Slot A = `P`.
  - Else if `F` passes, Slot A = `F`.
  - Else no v7 submission; finals stay `{V2 59272988, V1 59216721}`, with no tuning on holdouts.
  - `P` and `F` are **not** compared with each other on the holdouts, so no selection happens on holdout data.

**D. Gateway parity before submitting.**
1. Build `kaggle_push_v3/slotA` by script from the V2 notebook pattern:
   - inline `sb_ctrl` (`2992711848bcfa11`) and `sb_ctrl_v3` (new hash)
   - `POLICY_KEY = 'v7_graph_switched_mpc'`
   - frozen `POLICY_KWARGS`
   - an import-time `EXPECTED_CODE_HASH` assert
2. Run an AST check on the notebook code: no `smart_buildings`, network or subprocess imports, and no file writes.
3. Run the local inference-server gateway on 2 dev scenarios (one boiler, one ASHP) for a full episode. Check that:
   - the step count is as expected (8,640 actions / 8,641 observations)
   - actions are bit-identical to the repo policy
   - the episode MAE equals the 3C-2 cache exactly
4. Confirm the server builds a fresh `SubmissionPolicy` for each building, as in the V2 notebook, so no `qcm`/L5 state leaks between episodes.

**E. Kaggle.**
- **Runtime check:** submit Slot A v7 once. The submission must finish inside `9.0 h`, which is the real runtime check.
- **Public LB:** record it, but do not iterate on it.
- **Final selection** (Kaggle UI, before **2027-01-15 23:59 UTC**): **`{v7 Slot A, V2 59272988}`**, retiring V1 `59216721`, which V2 dominates on every bank.
- **Keep that pair even if v7's public LB is worse than `0.01013`.** The private score is best-of-2: V2 already covers the downside, and V1 adds no hedge that V2 doesn't. Only a v7 runtime failure or timeout reverts the finals to `{V2, V1}`.

**Timeline:**
- **Dec 16:** patch, tests and pre-registration committed; launch.
- **Dec 17:** summarize; apply the promotion rule.
- **Dec 18:** build the notebook and check gateway parity; run the one-shot holdout.
- **Dec 19:** Kaggle submission.
- That leaves **26+ days** of buffer.

---

## Answers to Q1–Q7 (short form)

**Q1 — Is `L1_qcm_ff` real physics or a training artifact?**
- **Mechanism: real.** In `sbsim`, the internal gain is a square wave driven by the schedule (`simulator_flexible_floor_plan.py:429-439`). People add 70 W each, stochastically (`:454-463`). The controller sees the same schedule flag (`environment.py:1337-1340`, then `setpoint_schedule.py:90-95`).
- **Edge cases:**
  - **(i) Holiday mornings.** The schedule's `holidays` set is empty by default (`setpoint_schedule.py:67-70`; no configs set it), while occupancy uses US federal holidays (`conversion_utils.py:63-66`, `randomized_arrival_departure_occupancy.py:155`). So on a holiday `cm_now` **does** flip and the 8 W/m² step **does** happen; only the occupant gain is missing. Feed-forward is physically correct there, and nobody is present, so there's no comfort cost.
  - **(ii) Evening.** Already implemented (m1a).
  - **(iii) Shifted schedules and missing floor plans.** Handled: hours come from metadata, and `cm_now` comes from the observation.
  - **(iv) Cold mornings (`qcm_ff_cold_gain = 0.0`).** Correctly conservative.
  - **Day 1–2 learning.** The step starts at zero and the first estimate is half of `d_on`, so it starts conservative.
  - **Weather fronts.** Learning is skipped when `|ΔT_out| ≥ 5 K`, but application is not; that is acceptable.
- **Gain `1.00` vs `0.85`.** `1.00` is safe and better by `0.06 pp`. `1.05–1.15` is untested; that's what `d12` is for.
- **`273 K` vs `278 K` cold lock.** No dev evidence of cold-side harm at `273 K`. `278 K` would hand back part of Denver's `−0.69 pp`. Keep `273 K`; `d11` and OOD strip (c) price the heavy-slab insurance.

**Q2 — LB transfer.** See §1.
- **Projected Public LB.** `v7c_07` ≈ `0.01003` (range `0.00999–0.01006`); a clean stack ≈ `0.01001`.
- **Will the morning-regret gain transfer?** About 90% of `v7c_07`'s hot-climate gain is `06–09` comfort. It transfers **only in proportion to first-arrival-at-flip exposure**. It shrinks for heavy slabs and for later first arrivals, but it can't turn negative under the online learner. Expect 50–100% transfer, hence the range.

**Q3 — L5: keep or kill?** **KEEP & PATCH** (M2, §5). Answers to the four stress cases:
- **(a) Small buildings (`V = 5`).** L5 is *slower* than V2, so it is safe.
- **(b) Wide arrival windows.** False-positive rate stays `≤ 4.9e-3` per workday even at 12 h.
- **(c) Shifted schedules.** Handled through metadata hours and `cm_now`.
- **(d) Polar weather.** Fixed by the cold day-latch.
- **Kill condition:** both latched variants still fail on `b2_m15k`.

**Q4 — Asymmetric margin floor.** The Night-1 → `v7c_13` "flip" is additive, not synergy (M1). Split the margin into a cooling-only floor.
- **Overheating risk on hot buildings.** `>5 K` overheating comes from cooling-capacity saturation, where the setpoint margin no longer matters. `hot_riyadh_p10k` showed no new `>5K` under `v7c_13`. Risk is low; the cost would show up as small linear OOB, which the dev MAE already measures.

**Q5 — Other levers.** Stay focused on `(gain 1.00, cooling-only floor, cold-safe L5)`.
- The evening step-down already exists.
- `k_sigma = 0.85` is noise.
- `lock 0.12` / `cl 278` are diagnostics, not levers.
- No new `cold_boiler` / `ashp` physics this close to the deadline.

**Q6 — Strategy.** **`RUN_STAGE3C2_THEN_STAGE3E`** with the conditions in §1, the manifest in §5, and the gates and 2-slot rule in §6.

**Q7 — Engineering safety.**
- **Clean:** AST isolation is clean, the `qcm` path is cheap, and `sb_ctrl_v3` has no randomness, network, subprocess or file writes. Its only file access is `compute_v3_hash` reading its own source.
- **Gaps:** no V3 Kaggle package yet, unconditional graph priors (m3), and a delegate-only parity test (m2).
- **Dead code** (`decomp`/`L1_wake`/`L2`/`L3`/`L4`): leave it default-off until after freeze rather than change the hash mid-protocol.
