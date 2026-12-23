# V2 Milestone 4 — Independent Evaluator Review (`v6_switched_mpc`, `code_hash = 2992711848bcfa11`)

**Date:** 2026-12-02 · **Reviewer:** Claude (independent, adversarial) · **Scope:** Phases 2A–2C, Milestone 4 lock, Phase 2D/2E readiness
**Prompt:** [`Prompt/v2_m4_evaluator_review_prompt.md`](Prompt/v2_m4_evaluator_review_prompt.md)

---

## 1. Verdict: **`GO_PHASE2D`** (conditional, with Slot B redefined)

There are no blockers. The locked V1 artifacts are intact. `conf-15` and `audit-18` have no V2 runs. All three test suites pass when re-run. The M4 numbers reproduce exactly from source. V2 beats V1 on 28/29 local scenarios.

**Freeze Slot A now.** Spend no more tuning on it. I found no simulator-verified lever that would give another ≥ 3% (Section 3). The most promising hypothesis, excess airflow in occupied heating, measured at 0.2% of heating gas.

Do **not** build `v6_deepsets_dagger` as the competition Slot B. Use a pre-registered, kwargs-only **comfort-safe V2 variant**, with V1 `supervisory_v4_tight` as the fallback (Section 4).

Four conditions must be met before Phase 2E (details in Section 5):

1. Commit and tag the lock.
2. Build the V2 bundle and prove 8,641-step gateway parity.
3. Harden `verify_v2_artifacts.py`.
4. Record the failed pre-registered gate as an explicit amendment.

---

## 0. What I re-ran myself (not taken from the prompt)

| Check | Result |
|---|---|
| `compute_sb_ctrl_hash()` on the working tree | `2992711848bcfa11` ✅ matches the lock |
| `git diff --stat 6442da6 -- src/sb_ctrl/observer.py src/sb_ctrl/policies/supervisory.py submissions reports/folds.csv data/raw kaggle_push` | Only `kaggle_push/` (staging copies added at submit time) and `submissions/DESCRIPTION.md` changed. V1 policy, observer, folds and `data/raw` are untouched ✅ |
| SHA-256 of `submissions/sub_final_slotA_v4_tight.ipynb` / `sub_final_slotB_v5_econp.ipynb` | `22c4de54…` / `2461a4b0…` ✅ match the submitted lock |
| `v6_*` rows / caches on `conf` or `audit` (`reports/experiment_log.csv`, `reports/rollouts/v6*.json`, `reports/rollout_cache/v6*/`) | **0** ✅ |
| `scripts/test_v2_core.py` | 8/8 PASS (K12_V120 1.476 ms, b2-85z p95 1.984 ms, B1 diff 0.00e+00) ✅ |
| `scripts/test_core.py` | 5/5 PASS ✅ |
| `scripts/audit/verify_v2_artifacts.py` | PASS, but with `bundle_checks: []` and 5 stale-hash `v6_*` rows listed (see M4) |
| Every headline number in prompt §3 vs the ledger and rollout JSONs | All reproduce (tune_fast 0.008757 / 0.009219; tune-15 0.006076 vs 0.006347, 14/15, CVaR20 0.013798 vs 0.014627; v2_stress 0.016314 vs 0.017656, 6/6; train_proc 0.023768 vs 0.025572, 8/8, CVaR20 0.041121 vs 0.045204) ✅ |
| Fresh 8,640-step re-rollout of 8 scenarios (step-level bucket audit, below) | MAE identical to the logged values (e.g. `fairbanks_2` 0.010612, `b8_fairbanks_m18k` 0.046904) ✅ |

The reviewer probes are saved, with scripts and JSON, in `reports/v2_diagnostics/reviewer_probe/`. They are read-only and write nothing to the ledger or caches.

---

## 2. Findings

### Blockers — none

### Major

**M1 — The Slot A lock exists only as an uncommitted, dirty working tree.**
Every M4 row in `reports/experiment_log.csv` records `git_sha = d545c6c-dirty`. `switched_mpc.py` (+1,184/−) and `observer_v2.py` (+206/−) are modified relative to `HEAD`. The rollouts, logs and scratch files are also untracked.

A single `git checkout`/`stash` mistake would destroy the only copy of the locked candidate. The `code_hash` proves identity, but it cannot restore anything.

- **Fix:** commit, then `git tag v2-m4-slotA-2992711848bcfa11`, before any Phase 2D work.

**M2 — V2's cold-climate gains are partly bought with morning-arrival comfort. The tail is closer to the quadratic cliff than the aggregate statistics suggest.**

Per-scenario numbers from `mean_norm_regret_by_hour["06_09"]` and `worst_occ_excursion_k` (V1 → V2):

| Scenario | 06–09 regret | Worst occ. excursion | >5 K occ. steps |
|---|---|---|---|
| `proc_tight/fairbanks_cold` | 0.00025 → **0.00254** (10×) | 1.14 → **5.56 K** | 0 → **0.032%** |
| `proc_shift/b8_fairbanks_m18k` | 0.00410 → **0.01102** | 2.94 → **5.46 K** | 0 → **0.064%** |
| `proc_curtain/fairbanks_cold` | 0.00216 → 0.00996 | 1.26 → 3.72 K | 0 → 0 |
| `v2_light_steel_minn` | 0.00022 → 0.00284 (13×) | 0.53 → 3.62 K | 0 → 0 |
| `building_train_8/fairbanks_8` | 0.00027 → 0.00252 (9×) | 0.67 → 4.47 K | 0 → 0 |
| `building_train_5/denver_3` | 0.00074 → 0.00198 | 0.85 → 2.32 K | 0 → 0 |

Across the 16 cold scenarios in the dev banks (Fairbanks, Minneapolis, Denver), 06–09 regret rose in 14. Worst excursions rose in 10/15 tune-15 scenarios and 5/8 `train_proc` scenarios. My step-level re-run of `b8_fairbanks_m18k` puts **199 of 719** occupied 06–09 steps above 2 K.

The headline claims (">5 K = 0.41% vs 0.71%", "wK = 8.06 vs 8.20 K") are pooled or max statistics. They are dominated by one scenario (`b2_fairbanks_m15k`, where V2 improved) and mask this per-scenario shift.

The net effect is still positive everywhere locally. But beyond 5 K the shortfall is quadratic and unbounded (`smart_control/reward/base_setpoint_energy_carbon_reward.py:106-115`). A colder or leakier hidden building moves V2 into that regime first.

- **Mechanism:** the convex late-start precondition ramp (`switched_mpc.py:1205-1213`: `precond_convex_exp = 1.90`, `precond_init_slack = 0.88`), combined with a fixed 8.5 h wake-up clip (`:377`) and a deep weekend free-float floor (`:345-348`: up to `c_lo − 26 K`, floored at 266.15 K).
- **Not a reason to iterate Slot A.** It is the reason Slot B should be a comfort-safe V2 (Section 4).

**M3 — The pre-registered Slot A gate failed and was relabelled; attribution was measured only on the dev set.**

- `IMPLEMENTATION_PLAN_V2.md:61` pre-registers `tune-15 <= 0.0056`. The result is **0.006076**. The board now calls 0.0056 a "pre-ablation stretch target". Record this as an explicit gate amendment (what changed, why, decided before `conf`) rather than a renaming.
- The −4.28% tune-15 headline mixes in-sample and held-out data:

  | Subset | V1 | V2 | Change | Wins |
  |---|---|---|---|---|
  | 6 `tune_fast` (V2 was iterated on these) | 0.009216 | 0.008757 | **−4.99%** | 6/6 |
  | 9 other tune scenarios (held out from V2 iteration) | 0.004435 | 0.004288 | **−3.31%** | 8/9 |

  Use **−3.3%** as the honest generalisation estimate on standard scenarios.
- The ADMM ablation (+0.44%, 6/6) exists only on `tune_fast`, i.e. in-sample. ADMM's actuation authority is tiny by construction:
  - `zhi_t` can drop by at most 0.35 × 0.35 = 0.1225 K (`switched_mpc.py:592`, `:1241-1242`).
  - `|λ_m| ≤ 1e-3` (`:611`).

  Keep it, but do not cite it as a validated lever. Levers 1, 4 and 5 were never ablated at the locked hash (the `v6_ab1_*` rows are at hashes `b946767…` and `92a7fe3…`).
- The "+11–24%" deep pulse-coast negative result (`PROJECT_BOARD.md:111`) has no ledger row and no rollout JSON. It cannot be verified from disk.

**M4 — The V2 Kaggle bundle has never been built or gateway-tested, and `verify_v2_artifacts.py` PASS does not certify what it appears to.**

- No `submissions/*v6*` exists, so `bundle_checks` is empty. The "bundle cleanly / exact gateway parity" claim in prompt §4.3 is **unverified for V2**.
- `scripts/build_submission.py:14-24` does include `observer_v2.py` and `policies/switched_mpc.py`. None of the 9 bundled modules imports `smart_buildings`, which is AST-checked in test 1.
- `verify_v2_artifacts.py:115` only checks that the raw simulator files exist with non-zero size. There is no hash.
- `:131-132` only checks that the locked V1 submission files exist. There is no SHA.
- `:142` computes `v2_ledger_stale_hash_runs` but never asserts on it. The re-run lists 5 stale rows and still returns `"verdict": "PASS"` (`:156`).

### Minor

- **m1 — V1 baseline hash mismatch.** The tune-15 V1 baseline `v4_tight_fix_tune15` (0.006347) was produced at pre-lock hash `22f5729ee7cdf4d9`, not the locked `153a43253d69995a`. Its tune_fast episodes differ from the post-lock `v4_tight_tfast8640` by up to 2.1e-5 (`denver_3`: 0.003736 vs 0.003757). The effect is small, but the "vs V1" comparison is not exactly against the submitted Slot A. Re-run V1 on the 9 held-out tune scenarios at the current tree.
- **m2 — `test_v2_core.py` test 2 can pass on a synthetic probe.** If natural stepping does not detect the ASHP within 144 steps, the test injects a 342 → 310 K command (`scripts/test_v2_core.py:63-117`) and calls `observer.update`/`record_action` directly. A PASS therefore does not prove natural in-episode detection. The ASHP stress rollouts do improve (−12.3% / −2.0%), so the practical risk is low.
- **m3 — Test 3's "310 K zero-burner" is a 2-hour transient.** The tank starts at the 340 K gin setpoint and is still cooling (`test_v2_core.py:143-159`). At steady state the burner pays the tank's standing loss against **outdoor** air: `boiler.py:138-176`, called with `ambient_temperature` at `simulator_flexible_floor_plan.py:506`. That is about 6.25 W/K × (310 − T_out) for this 1.5 m³ / 0.06 m tank. 310 K is already the action floor (`supply_water … min_native_value = 310`), so nothing can be gained. Fix the wording only.
- **m4 — The "KKT" HWS framing overstates what it does.** Pump power in the simulator is `flow·ρg·head/η` (`pump.py:73-88`). The logged mean is about 0.6 W (e.g. `atlanta_3` `mean_pump_w = 0.58`). `_solve_kkt_hws` (`switched_mpc.py:614-659`) therefore reduces to "lowest feasible T_hw". Its 293.15 K tank-loss reference (`:654`) differs from the simulator's outdoor reference but does not change the argmin.
- **m5 — Small ADMM inconsistencies.** The ADMM schedule prices heat at `lg / 0.90` (`switched_mpc.py:448`), while live weights use boiler efficiency 1.0 (`:1262-1264`, correct per `boiler.py`). The ADMM schedule also omits `is_holiday` (`:434` vs `:1245`; the simulator bills holidays at weekend rates, `electricity_energy_cost.py:157`). Both effects are negligible.
- **m6 — Holiday detector is slow on small buildings.** The arrival-rate prior `eff_arr_rate = min(8, max(2, 0.35·max(8, V)))` (`observer_v2.py:394`) under-counts the simulator's real `N = work_occupancy·V ≥ V` occupants. Each occupant arrives with p = 1/36 per step (`randomized_arrival_departure_occupancy.py:63`).
  - Time to full shutoff after the gate: about 8.9 h at V = 7 and about 3.1 h at V ≥ 23.
  - False-holiday probability is at most e^(−21) per workday, so it is safe. The cost is missed savings only, about 1 weekday holiday per episode.
  - The sensor-unverified fallback (`:399`, → `warm_standby`) is the same fallback V1 already ran live on the hidden set (`observer.py:460-468`), so it is not a new risk.
- **m7 — Holiday shutoff disables the freeze guard.** On a detected holiday, `full_shutoff` routes to the zero-energy path. `is_precond_k` and `freeze_guard_k` both require `not cm_now` (`switched_mpc.py:1106-1107`), so there is no freeze guard during holiday comfort hours. V1 used `warm_standby` here instead. Dev coverage exists (`b2_fairbanks_m15k` Mon 02-20, `v2_light_steel_minn` Mon 01-16; both improved vs V1). The hardest known case is `conf` `b1/fairbanks_1`: January, about −42 °C, Monday holidays on 01-02 and 01-16. Before 2E, trace the `b2_fairbanks_m15k` post-holiday morning step-by-step. It is V2's only >5 K scenario (3.17%).
- **m8 — ASHP capacity scaling is inconsistent but harmless here.** `switched_mpc.py:230-234` lets the summed ASHP zone capacity reach 180 kW / 0.45 = 400 kW. This is harmless in this simulator, because the ASHP supply water always sits at setpoint (`air_source_heat_pump.py:123`) and only *billing* is capped (`:201`). Treat that simulator quirk as off-limits (see Observation O1).
- **m9 — Speed HPC script gaps.**
  - No `umask 077` in `scripts/speed/submit_eval.sh`, `eval_array.sbatch` or `gather.sbatch`.
  - `submit_eval.sh:18-28` rejects `v2_stress` even though `run_eval.py` supports it.
  - `gather.sbatch` does not export BLAS pins itself (`run_eval.py` sets them at import).

  Compliant items: `-p ps -t 7-00:00:00`, explicit `--mem=4G`, `R,PD` CPU accounting with refusal when full, `%CAP` throttling, `afterok` gather, `trap rm -rf` of `SLURM_TMPDIR`, `#!/bin/bash` (tcsh-safe), and unzip/`uv` only inside `setup_speed.sbatch`.
- **m10 — `build_submission.py` has no overwrite guard.** `--name` defaults to an existing file (`:120`), and `:149` / `:191` overwrite without checking. A slip such as `--name sub_final_slotA_v4_tight` would clobber a locked V1 artifact. Refuse names starting with `sub_final_` unless `--force` is given.
- **m11 — Doc drift.** `IMPLEMENTATION_PLAN_V2.md:60` says the margin is `clip(…, 0.06, 0.22)`; the code floor is 0.12 (`switched_mpc.py:61`, `:1161`). Test 6/7 labels print `[x/7]` in an 8-test suite.
- **m12 — `conf-15` is no longer a clean selection set.** It already chose V1's Slot A/B, and `v2_stress` (−42 °C masonry) was designed in response to V1's `b1/fairbanks_1` conf failure. Treat 2E `conf-15` as confirmation of a pre-registered decision, not as selection.

### Observations

- **O1 — ASHP billing quirk.** The ASHP bills `min(Q, Q_max)/COP` (`air_source_heat_pump.py:201`), but the coils always receive setpoint water, so heat above `Q_max` is unbilled. Do not exploit this: the official generator appears boiler-only, and it is a simulator bug, not physics.
- **O2 — Runtime headroom.** Policy cost is 1.1–1.4 ms/step against 65–100 ms/step for the simulator. The Kaggle run took about 6.1–6.3 h for 259,200 steps (about 85 ms/step), against a 9 h cap (125 ms/step). There is therefore about 20–30 ms/step of policy budget available. V2 uses about 5% of it. This matters for Slot B (Section 4).
- **O3 — Speed policy compliance.** All M4 rollouts ran locally (`--workers 6`). My probes also ran locally (8 and 3 workers). Nothing touched Speed.

---

## 3. Physics headroom audit (gap from ~0.0096–0.0100 to 0.00837–0.00919)

### 3.1 Where V2 still spends its score (fresh step-level audit, locked hash, 8,640 steps)

Each cell is that bucket's share of the episode MAE, counting `c + e − p`.

| Scenario | Unocc. precond | Freeze guard | Comfort-mode, 0 occ., AHU on* | Occupied heating | Occupied cooling | Occupied vent-only | Unocc. idle (tank loss) |
|---|---|---|---|---|---|---|---|
| `fairbanks_2` | **29.3%** | 0.2% | 2.6% | **66.4%** | 0 | 0.3% | 1.3% |
| `fairbanks_8` | **31.0%** | 0.5% | 2.1% | **64.4%** | 0 | 0.2% | 1.9% |
| `atlanta_1` | **29.9%** | 0 | 4.4% | **54.6%** | 1.5% | 2.9% | 6.6% |
| `denver_3` | 13.1% | 0 | 0.2% | **76.0%** | 6.5% | 1.5% | 2.8% |
| `proc_tight/fairbanks_cold` | **24.0%** | 0 | 1.6% | **71.9%** | 0 | 0.1% | 2.4% |
| `proc_shift/b8_fairbanks_m18k` | **30.1%** | 7.7% | 1.5% | **59.9%** | 0 | 0.1% | 0.7% |
| `phoenix_6` | 13.0% | 0 | 1.7% | 0 | **85.2%** | 0 | 0 |
| `singapore_4` | 7.4% | 0 | 2.8% | 0 | **89.8%** | 0 | 0 |

\* Mostly the tail of morning recovery between 06:00 and the first arrival; holiday pre-detection is a smaller part.

**Reading:**
- In cold climates, morning recovery (2–11% of steps) costs 24–31% of the score.
- Occupied heating is most of the rest.
- In hot climates, occupied cooling is 85–90%.
- Comfort regret is a small slice. Energy is where the remaining score sits.

### 3.2 Simulator facts that bound the levers (verified in source)

1. **The AHU can only cool, and outdoor air is never below 30%.** The supply air is `min(T_mix, SAT_sp)` (`air_handler.py:271`), and `max_recirculation = 0.7` (`:62`). All heating comes from VAV reheat. The exhaust fan bills `flow·(1−r)·P/η` (`:393`).
2. **Reheat is capped at 35 °C discharge** (`vav.py:316-369`). The heat delivered per unit of airflow is therefore bounded. For any heat delivered while an AHU runs, the minimum outdoor-air overhead is `0.3·(T_z − T_out)/(35 °C − T_z)`. That is about 58% at −6 °C and 21 °C.
3. **The boiler burns whatever holds the tank at setpoint, regardless of `run_command`**, and its standing loss is measured against outdoor air (`boiler.py:138-176`, `simulator_flexible_floor_plan.py:506`). 310 K is the action floor.
4. **Pump power is negligible** (about 0.6 W mean).
5. **The time-of-use spread is small.** The combined electricity weight per W is 2.08× gas at night and 2.25× gas at peak, about 8%. Cooling COP is a fixed 3.5. Pre-cooling by price arbitrage is therefore worth almost nothing. Only a fan-only economizer night flush could pay, and only in climates with cool summer nights.
6. **Comfort costs dominate energy at the margin.** Productivity regret is occupancy-normalised (`setpoint_energy_carbon_regret.py:217`). An occupancy-weighted 1 K excursion outside the band costs `0.6 × 0.2 = 0.12` per step. A typical occupied step's whole energy term is about 0.01–0.02. This is why the margins and early starts exist.

### 3.3 Lever-by-lever verdict

| Candidate lever | Evidence | Upside estimate | Verdict |
|---|---|---|---|
| **Reduce occupied-heating airflow toward the 35 °C cap** (my main hypothesis) | Flow probe (`reviewer_probe/v2_flow_probe.json`). Reheat spent on airflow above `max(G_min, Q_z/(35 °C − T_z))` is **0.2%** of heating gas in `atlanta_1`, `fairbanks_8` and `fairbanks_2`. Mean AHU pressure is 200–209 Pa; 45–75% of VAVs sit at the minimum damper. | ≈ 0 | **Exhausted.** V2 already sizes heating flow at the cap. |
| **Duty-cycle AHUs off when zones could coast** (avoids outdoor air at minimum flow) | Outdoor air at the 200 Pa minimum damper flow is **19–35% of occupied-heating gas**. Only switching the AHU off avoids it. Occupied heating is 55–76% of cold-scenario score, so the theoretical pool is 10–23% of score. Most of that is not avoidable in deep cold: zones drift fast and coasting raises mean zone temperature, so envelope loss rises. The 1-step candidate set already picks `ALL_OFF` whenever free-float stays in band (`switched_mpc.py:702-704`, `:1049-1051`). The disabled Lever 2 tested **deep** pulses (350/250 Pa, depth 0.35–0.85), not shallow minimum-flow pulses. That negative result is also not on the ledger. | Plausibly 1–3% in mild-cold climates; unverified | Only remaining heating lever with plausible ≥ 1%. **Paper or post-2E experiment, not a pre-2E Slot A change.** |
| **Smarter morning recovery** (24–31% of cold score) | V2 already sits at the arrival-comfort edge (M2). More aggressiveness is a direct comfort trade-off. The real inefficiency is error in the recovery-rate model, so the useful version is closed-loop: correct each AHU's wake lead from the previous like-day's arrival deficit or overshoot (iterative learning, kept separate for post-weekend mornings). | 0–2% energy; mainly tail reduction | Good **Slot B** ingredient. Self-calibrating, so it carries no fitting risk. |
| Faster holiday detection (m6) | Use `N_min = V` instead of `0.35·V`. False-holiday probability stays ≤ 2e-4 per workday. | ≤ 0.5% (about 1 holiday per episode) | Low ROI; optional. |
| Economizer night flush (fan-only) | No potential in the audited hot scenarios (Phoenix and Singapore nights are warm). Only mild-climate summer scenarios benefit. | ≤ 1% on these banks | Low ROI. |
| ADMM / TOU slab arbitrage | Bounded authority; 8% TOU spread; fixed COP | ≤ 0.5% | Leave as is. |
| Boiler idle and standby | 1–7% of score in the "idle" bucket. The setpoint is already at the 310 K floor. Drain and just-in-time precharge are already in place. | ≈ 0 | Exhausted. |

### 3.4 Bottom line on the gap

I cannot identify, in this simulator and within V2's structure, a legal physics lever worth another ≥ 3–8% before freezing Slot A.

- The largest pools are morning recovery and outdoor air at minimum flow. Both buy energy at the cost of arrival comfort or zone drift.
- V2 is already at the comfort edge in cold mornings (M2).

Expected Public LB for V2 is about 0.0096–0.0100. That comes from the −3.3% held-out estimate and the −7% extreme-bank estimate applied to 0.01032. The rest of the distance to 0.00837 (−13% to −16%) is not explained by any single verifiable lever.

The likely sources are:
- **Hidden-set composition.** V1's LB 0.01032 is about 25% above its `conf-15` score, so the hidden set is weighted toward the cold or large-building regimes where recovery and outdoor air dominate.
- **Different comfort/energy trade-offs** chosen by leading teams.

Both are speculation; I can't check either. The right next measurement is a **Public LB read of locked V2**, not more local tuning.

---

## 4. Phase 2D Slot B recommendation

**No-go on `v6_deepsets_dagger` for the competition.**

1. **The teacher does not exist.** The plan distils a "slow multi-step trajectory oracle" that has not been built. A distilled student can at best match its teacher.
2. **Distillation solves a problem this setup doesn't have.** O2 shows about 20–30 ms/step of unused policy budget. Any oracle that fits in roughly 5–10 ms/step can run online directly, so compressing it to < 0.25 ms/step buys nothing.
3. **It is the wrong kind of hedge.** Kaggle scores the better of the two selected finals. The hedge should cover a **known** Slot A failure mode. Here that is the cold-morning comfort tail (M2), not a different function class. A learned policy adds new, unknown generalisation risk on hidden buildings.
4. **The schedule is too tight.** It is 2026-12-02; the entry deadline is 2027-01-03 and the final deadline is 2027-01-15. Keep DeepSets as Paper-Track material if time allows.

**Recommended Slot B: `v6_switched_mpc` + pre-registered comfort-safe kwargs.**

- Use the **same code hash `2992711848bcfa11`**, so the bundle is byte-identical apart from `POLICY_KWARGS` and no new code path is added.
- Pre-register at most 3 physics-motivated configurations **before** running anything. No grid search. For example:
  - **S1:** `{"precond_init_slack": 0.55, "precond_convex_exp": 1.15}` (forces the capacity-limited linear ramp everywhere)
  - **S2:** S1 + `{"precond_buffer_h": 0.60}`
  - **S3:** S2 + `{"fg_hours_mult": 3.5}` (shallower weekend free-float)
- If adding code is acceptable, the closed-loop wake-lead correction from §3.3 is the better long-term version. It changes the hash and needs the full M4 re-validation.
- **Evaluation set:** `train_proc` (8), `v2_stress` (6), and the 9 held-out tune scenarios. `conf` and `audit` stay untouched.

**Go if all of the following hold:**
1. Aggregate 06–09 regret on the cold scenarios (all Fairbanks, Minneapolis and cold-season Denver in those banks) falls by **≥ 40%** vs Slot A.
2. On **every** scenario, the worst occupied excursion is **≤ 4.0 K** and >5 K steps are **0.00%**.
3. The tune-9 mean is **≤ 1.02 × Slot A (≤ 0.004374)**, which is still below V1's 0.004435. The `train_proc` mean is **≤ V1 (0.025572)**.
4. It passes the same bundle, parity and runtime gates as Slot A.

**No-go:** Slot B = V1 `supervisory_v4_tight`. It is already scored on the Public LB at 0.01032 and costs nothing.

---

## 5. Phase 2E promotion checklist (before spending `conf-15` / `audit-18`)

1. **Lock hygiene (M1).** Commit and tag the Slot A tree. All promotion rows must carry a non-dirty `git_sha`. Re-run `test_v2_core.py` (8/8) and `test_core.py` (5/5) on the tagged commit.
2. **Pre-registration file.** Write it before running, e.g. `reports/v2_preregistration.md`. It must contain:
   - Slot A and Slot B `code_hash` and kwargs.
   - The amended Slot A gate (M3), with the reason for amending it.
   - Explicit pass/fail rules. For example, Slot A promotes if:
     - `conf-15` mean ≤ V1's **0.008289**, with ≥ 10/15 wins;
     - per-scenario >5 K ≤ V1's on `b1/fairbanks_1` (3.14%);
     - `audit-18` mean ≤ **0.006668**, with >5 K = 0.00%.
   - What happens on failure: keep the V1 finals; no tuning on `conf`.
3. **Bundles (M4, m10).**
   - Build into new names only, e.g. `submissions/sub_v2_slotA_switched_mpc.{py,ipynb}`, never `sub_final_*`. Add the overwrite guard.
   - Run `verify_v2_artifacts.py --v2-bundle <name>` and confirm byte-exact parity with `src/sb_ctrl/`.
4. **Gateway parity and runtime.**
   - 8,641-step parity through the local `kaggle_evaluation` gateway on the smallest building (`b8/atlanta_1`), with `abs_diff < 1e-8`.
   - A timed run on the largest building (`building_train_2`, 85 zones) to confirm the building-mix projection stays ≤ about 7 h on Kaggle hardware.
5. **Verifier hardening (M4).**
   - Add a SHA-256 manifest for `submissions/sub_final_*`, `kaggle_push/`, `data/raw/**` and `reports/folds.csv`.
   - Assert that every **promotion** row has `code_hash == current`.
   - Fail when a requested `--v2-bundle` is missing.
6. **Edge-case trace (m7).** Step-trace V2 on `b2_fairbanks_m15k` around the 02-20 holiday and the following morning, and confirm the source of the >5 K steps. Read-only; this does not change the lock.
7. **One-shot execution.**
   - Run `conf-15` and `audit-18` once, for both slots, in one batch, at the tagged commit.
   - No code or kwargs change after looking at the results.
   - A genuine bug fix requires a written note and a full re-run of tune-9, `train_proc` and `v2_stress` before reusing `conf`.
8. **Kaggle.**
   - Submit the Slot A bundle first, as the third submission, to get a Public LB read.
   - Then submit Slot B if it passed §4.
   - **Re-select the 2 finals in the Kaggle UI** (the CLI cannot do this) before 2027-01-15 23:59 UTC.
   - Do not over-weight Public LB differences under about 2%: the public split is a handful of scenarios.
9. **Speed, if used (m9).** Add `umask 077` to all three scripts, add the `v2_stress` case to `submit_eval.sh`, and keep running locally while the account is at the 32-CPU cap.
