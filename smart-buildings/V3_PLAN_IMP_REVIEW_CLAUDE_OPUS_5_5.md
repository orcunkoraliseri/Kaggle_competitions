# V3 (`v7`) Pre-Speed IMP Review — Claude Opus 5.5 (repo-aware, read-only)

- **Date:** 2026-12-15 (31 days to the 2027-01-15 23:59 UTC final-selection and paper deadline)
- **Mode:** Read-only audit of `smart-buildings/`. No edits to `src/`, `scripts/`, `reports/`, plan files, `submissions/` or `data/raw/`. No SSH/SLURM. No `conf-15`/`audit-18` evaluation. The only computation was summarising JSON/CSV files already in `reports/`.
- **Prompt:** `Prompt/v3_plan_imp_evaluator_general.md`
- **Where each of the 8 questions is answered:** Q1 → §4 and M2 · Q2 → M1 and §5 · Q3 → M5 · Q4 → §5 (online rows) · Q5 → M6 · Q6 → §5 (Track A row) · Q7 → M4 · Q8 → §6

---

## 1. Executive Verdict: `REVISE_PLAN_BEFORE_STAGE3B`

The switched-MPC core is the right base, so a full pivot isn't needed. But the plan's evidence and order of work need fixing before any Stage 3B code is written. Five reasons:

1. **The headline cooling-coast evidence doesn't show waste.** The "0-OOB" statistic is measured on zone temperatures *after* control (`scripts/diagnose_v3_headroom.py:659`). A perfect controller would also spend about 100% of its energy at 0-OOB.
2. **The score is an energy problem.** Energy plus carbon is 91–98% of V2's MAE in all six `tune_fast` scenarios.
3. **V2's gains came from cold climates.** In hot climates V2 improved energy by only about 1% over V1. The Public LB result of −1.84% is consistent with a different climate mix plus sampling noise; nothing more mysterious is needed to explain it.
4. **The surrogate oracle can't decide a 2% gate.** Its V2 replay is off by +21%, and patching the four bugs doesn't fix that energy bias. Exact `sbsim` runs are cheap enough (4–10 min per scenario) to make the whole B-NES multi-fidelity stack unnecessary.
5. **The schedule won't fit.** With 31 days left, five stages plus a learned Track A can't be completed. The plan should become: V2 knob ablations tonight (no code changes), then 2–3 physics levers with real evidence, then one pre-registered holdout.

## 2. 4-Axis Adversarial Scorecard

| Axis | Score | Basis |
|---|:---:|---|
| **A — Physics fidelity & realistic LB ceiling** | **2 / 5** | Most simulator constants are correct. Wrong: the 0-OOB premise, the "fan cubic law" (fan power is linear, `air_handler.py:366-383`), and treating SAT as a heating lever (the AHU only cools, `air_handler.py:271-290`). The −9% to −17% target has no supporting evidence (§4). |
| **B — Overfit, anti-leakage & generalization** | **3 / 5** | Holdout discipline is excellent (`conf-15`/`audit-18` locked, CRN, pre-registration). But the dev banks use the 5 *seen* stations, while the hidden test has 5 *unseen* stations (`COMPETITION_BRIEF.md:11`). Fairbanks alone is 37–44% of summed MAE on tune/conf. The holiday gate has an untested misspecification risk (M6). |
| **C — B-NES screening / co-kriging / online control** | **1 / 5** | Multi-fidelity co-kriging + PCE/ARD-GP + Shapley + `log1p` is far more machinery than needed when ~45–85 exact 29-scenario evaluations fit in one night (M5). The ILC and conformal modules have no evidence that they target a real loss (§5). |
| **D — Engineering safety, Kaggle latency, Speed/Colab compliance** | **3 / 5** | `.sbatch` hygiene is good. **But** `submit_eval.sh` undercounts pending job arrays and caps CPUs per array, not per account (B1). The "~20–30 ms/step headroom" ignores that the simulator itself takes ~6 h on Kaggle (M7). |

**HARD RED-OVERRIDE: ON for Stage 3C launch only**, until B1 is fixed. Stage 3B design work can proceed under the revisions below.

---

## 3. Ranked Findings

### BLOCKER

**B1 — The Speed CPU cap is enforced per array, not per account, and pending arrays are undercounted**
- **Root cause:** `scripts/speed/submit_eval.sh:34-53` sums `squeue -u $USER -t R,PD -h -o "%C"`. Without `-r`, a pending array remainder (`JOB_[3-14%15]`) prints as **one line with that task's CPU count (1)**. `%CAP` (default 15, line 17) limits concurrency *within* one array only.
- **Failure mode:** Stage 3C submits several configs in a loop (one `submit_eval.sh` call per config). Each call sees about 1 CPU per pending array, computes `AVAIL≈31`, and gets `%15` concurrency. Three configs means up to 45 concurrent CPUs, which breaks the shared `<= 32` cap. That is a fair-share and account-compliance violation on a shared cluster.
- **Required revision:**
  1. Build **one** array over `(config × scenario)` tasks with a single `%CAP = min(32 − used, …)`. Alternatively, chain per-config arrays with `--dependency=afterany:<prev>`.
  2. Count usage with `squeue -r -u $USER -t R,PD -h -o %C`.
  3. Have the submit script refuse to run when it would push `R+PD` above 32 at peak, assuming every queued task becomes running.

### MAJOR

**M1 — "0-OOB" is an outcome of control, not a sign of waste. Cooling coast has almost no physical value in `sbsim`. Heating duty-cycling is the real lever (Q2)**
- **Root cause, metric:** `oob_v = (t_z_end < c_lo) | (t_z_end > c_hi)` (`diagnose_v3_headroom.py:659`) is evaluated *after* the AHU has acted. "73.7% / 69.5% of CE at 0-OOB" mainly says V2 keeps zones in band. It does not measure what happens if the AHU coasts.
- **Root cause, cooling physics:** OA load and fan power both scale with total flow-time (`air_handler.py:292-300, 366-399`). Total flow-time is fixed by the heat to be removed, `Q / (ρc_p(T_z − SAT))`. Coasting therefore **defers** OA and fan energy; it doesn't remove it. What's left is second order:
  - forced over-cooling of zones sitting at the minimum damper;
  - slightly lower envelope gains while zones float warmer (about 1–2% of the OA+fan share);
  - TOU/carbon shifting (prices only swing 1.25× and carbon 1.19×, `electricity_energy_cost.py:17-100`).

  In Phoenix and Singapore only 16.7% and 10.4% of cooling VAVs sit at the minimum damper, and V2 already runs SAT at 12.0 °C and 200 Pa (`cooling_probe`). This matches the earlier pulse loss of +11–24%.
- **Where duty-cycling *does* win cleanly, in heating:** the AHU never heats (supply = `min(mixed, SAT)`), so every bit of heat comes through VAV reheat, and recovery mixes in 30% OA. Take a zone at minimum flow that holds discharge `T_d < T_max = 35 °C`. Maintaining it costs gas `∝ (T_d − T_mix)/(T_d − T_z)` per unit of envelope loss. Recovering the same heat later at 35 °C costs `1 + (T_z − T_mix)/(T_max − T_z)`. **The second is always smaller when `T_d < T_max`.** The excess is `ṁ_min·c_p·(T_z − T_mix)·[1 − (T_d − T_z)/(T_max − T_z)]`.

  Worked example, Fairbanks (OA −20 °C, `T_mix ≈ 8.7 °C`, `T_z = 21 °C`): a zone at `T_d = 30 °C` wastes about 21% of its gas, and at `T_d = 25 °C` about 54%.

  Rough upper bound: min-flow OA is 18.8–34.1% of heating gas, mean discharge is 30–31.6 °C, and the correction factor is ≈ 0.36. That puts the potential at **≈ 7–12% of heating gas**, before costs for envelope loss (from heating to the top of the band) and comfort margin.
- **Failure mode if the plan ships as written:** a generic "shallow pulse-coast + lone-zone micro-shedding" gets tuned on cooling scenarios where it has no physical value. That burns sweep budget and adds comfort risk.
- **Required revision:**
  1. Re-scope O1 as **heating-only AHU duty-cycling at 200 Pa** (the old pulses at 250–350 Pa *raised* minimum flow, since `vav.py:279-285` makes flow ∝ √P). Only run it when ≥ ~60% of the AHU's zones are at the minimum damper with `T_d < 32 °C`, the zones have upward slack, and OAT < 0 °C.
  2. Before writing it, compute the exact "excess min-flow OA gas" metric above from a re-run trace. The Stage 3A traces lived at `/content/.../traces/*.npz` on Colab and are not stored locally.
  3. Drop cooling coast completely unless forced over-cooling exceeds 5% of AC energy.

**M2 — The score is ≥ 91% energy; comfort is linear from 0 K and normalised by *current* occupancy (Q1, Q2)**
- **Evidence:** on `tune_fast` the comfort term is only 0.00010–0.00067 of MAE (1.7–8.7%). The penalty is linear from 0 K (20% of productivity per K) and becomes quadratic above 5 K (`setpoint_energy_carbon_regret.py:68-82`). It is normalised by the occupancy present at each step (`base_setpoint_energy_carbon_reward.py:54-67`), so the *first* arriving occupant and the *last* remaining one carry full weight. Only the building-level occupant count is observable.
- **Implication for micro-shedding:** shedding a lone zone costs about `0.12·ΔK·(occupancy share of that zone)` per step. It saves only the OA+fan share of that AHU's step energy (the rest is deferred, per M1).
  - Phoenix_6 (V=85, K=9, OA+fan ≈ 26% of cooling electricity, 35.9% of steps are occupied cooling): break-even is a lone-zone excursion of **≈ 0.35 K**.
  - Coasting a whole 10-zone AHU breaks even at **≈ 0.035 K** average drift.
- **Required revision:** micro-shedding becomes an explicit break-even rule, not a tuned knob: shed only while the predicted excursion is ≤ ~0.3 K, with cooling and heating parameterised separately. Every v7 lever must state the energy it removes, not the comfort it gives up.

**M3 — The `oracle_v3_surrogate.py` oracle can't decide a 2% gate even after patching (PATCH-ORACLE decision)**
- **Root cause:** the four bugs are confirmed at the cited lines (`:496-504` reheat=0 when in-band; `:642-655` open-loop O4 replay; `:779-796` zero unoccupied comfort cost; `:804-817` terminal mass credit). The deeper problem remains after fixing them: Graph-2R2C was validated on **temperature** (h12 RMSE 0.218 K), never on **energy/MAE**. Its V2 replay misses `sbsim` by **+21%** (0.010594 vs 0.008757). A model with a 21% energy bias can't resolve a ≥ 2.0% headroom threshold.
- **Cost of the exact alternative:** `sim_ms_per_step` is 29–67 ms for V2 runs (`reports/experiment_log.csv`), i.e. 4–10 minutes per 30-day scenario on one CPU.
- **Required revision:** **do not patch or re-run the oracle.** Replace it with an **`sbsim` information-value bound**: run V2 with perfect foresight of weather and arrival times injected (read from the scenario files), and compare against V2. If perfect information yields < 2–3%, Track A is dead by construction. Keep Graph-2R2C only as an in-policy predictor.

**M4 — The local-to-LB gap is mostly climate mix plus sampling noise (Q7)**
- **Evidence:** per-station V1 (`v4_tight`, `153a4325…`) → V2 (`2992711…`), from `reports/rollouts/*.json`:

| Station | tune-15 | conf-15 | audit-18 | Hot-climate CE (energy) Δ |
|---|---:|---:|---:|---:|
| fairbanks | −6.71% | −3.96% | −5.96% | — |
| denver | −5.54% | −1.97% | **−12.83%** | — |
| minneapolis | — | — | −2.93% | — |
| atlanta | −2.26% | −2.66% | −1.96% | — |
| phoenix | −2.84% | −2.48% | −0.83% | −1.49% / −0.60% / −1.84% |
| singapore | −1.19% | −1.03% | +0.02% | −0.94% / −0.95% / +0.09% |

  - Fairbanks is **37% / 44%** of summed V1 MAE on tune / conf, so the local mean gains are mostly Fairbanks gains.
  - In `v2_stress`, `hot_riyadh` gains −9.34% in MAE but only −1.46% in CE. That hot-climate gain was a comfort-tail fix, not energy.
  - Per-scenario gain: median **−3.03%**, sd **4.05%** (n = 48). If the public LB covers 9–15 scenarios, the standard error is **1.05–1.35%**, so −1.84% is about 1σ from the median.
  - The hidden test is *6 unseen buildings × 5 unseen stations*.
- **Diagnosis:** V2's levers (cold morning recovery, freeze/tail guard, holiday logic) don't fire in cooling-dominated or mild climates, where V2 ≈ V1 in energy. The Public LB is less dominated by extreme cold than the local banks, and the result is noisy.
- **Required revision:** rank all v7 candidates on a **climate-balanced objective** (equal weight per station/regime; in `v2_stress`, per stress type), not on raw mean MAE. Add a hard filter: no station or regime may be worse than V2 by more than 0.5%. Report hot-climate CE separately at every gate.

**M5 — The Stage 3C B-NES stack is the wrong size for this problem (Q3)**
- **Root cause:** about 29 dev scenarios × ~7 min ≈ 200 CPU-minutes per config. At 30 CPUs that is ~7 minutes of wall time per **exact** config, so **~45–85 full-fidelity configs fit in one night**. That is enough to screen 6–8 knobs with designed experiments directly. Co-kriging, PCE/ARD-GP and Shapley are for when ≤ 20 HF evaluations are affordable.
- **Hidden biases of 5-day LF slices:**
  1. Adaptive state isn't warmed up. The holiday filter needs ≥ 1 workday seen (`observer_v2.py:384`), and KF calibration, ILC integrators and conformal windows all need history. LF would systematically under-rate adaptive modules.
  2. 0–1 weekend→Monday transitions per slice.
  3. Holidays (prior 4.2%) are usually missed, so holiday-gate false positives are invisible.
  4. Thermal-mass initial conditions differ from a 30-day run.
- **`log1p(>5K)`:** most banks show 0.00% > 5 K. The tail is a zero-inflated constraint and should be a **hard fail-closed filter**, not a modeled objective. Constrained EI on a `log1p`-compressed tail flattens exactly the region where the unbounded quadratic penalty lives, and can rank an aggressive candidate with rare large tails above a conservative one.
- **Required revision:** drop LF, co-kriging, PCE and Shapley. Run in three steps: HF one-factor ablations, then a 2^(k−p) fractional factorial (16 runs) on the surviving knobs, then a small local refinement. Objective: climate-balanced MAE with paired CRN. Constraints are hard filters: `>5K = 0` where V2 = 0, `worstK ≤ V2 + 0.5 K`, no station/regime worse by > 0.5%.

**M6 — The holiday gate (`N_min = V`) is calibrated only for `sbsim`'s default arrival process (Q5)**
- **Root cause:** the posterior update in `observer_v2.py:394-397` uses the default per-step arrival hazard `p = 1/36` (a 6-hour window, `randomized_arrival_departure_occupancy.py:99-123`). The rate is currently `min(8, max(2, 0.35·max(8, V)))` (`:365, :394`). Setting rate = V removes the cap of 8. For V = 85 a holiday would be declared after **~4 empty steps (20 min)**.
  - Under the default model this is safe: occupants per zone ≥ 1 makes V a lower bound on N, and P(no arrival in 4 steps | workday) ≈ e^−9.6.
  - **If an unseen building uses a wider arrival window** (e.g. 12 h, so p = 1/72) or a different occupancy model (`step_function_occupancy.py` and `stochastic_occupancy.py` both ship in `sbsim`), each empty step counts as too much evidence. A computed 0.995 then corresponds to a true ≈ **0.74**, i.e. a 26% false-positive rate.
- **Failure mode:** a false holiday on a cold morning leads to a full shutoff. Occupants then arrive into a building that needs a multi-hour recovery. Because the comfort penalty is linear from 0 K and normalised by current occupancy, one such morning can cost more than the whole `C_empty_on` prize (0.15–4.42% of MAE).
- **Required revision:**
  1. Estimate the hazard `p̂` from arrival curves on earlier workdays (fraction arrived vs time) and scale the update with it.
  2. Require ≥ 2 workdays seen before using rate = V.
  3. When the threshold is crossed with OAT < 5 °C or > 30 °C, enter **warm standby** (freeze guard on, setback 2–3 K) instead of a full shutoff. Allow full shutoff only in mild weather.
  4. Keep the existing immediate re-arm on first arrival.
  5. Add a stress scenario with a shifted, wide arrival window before promotion.

**M7 — The Kaggle runtime headroom is overstated (Axis D, Q6)**
- **Evidence:** the V2 commit took **748 s** on one scenario (`building_train_1/atlanta_2`). V1 took 712 s and the local reference is ~578 s (`Prompt/smart_buildings_prediction_prompt.md:42`). If hidden scenarios are similar, **30 × ~750 s ≈ 6.2 h of simulator time alone**, leaving ~2.8 h of the 9 h cap. Building size varies (123k–293k control volumes), so the true margin is unknown. All we know is that V2 at ~1.2 ms/step passed.
- **Failure mode:** a 20–30 ms/step policy, about 1.3× slower on Kaggle hardware, adds 1.9–2.8 h. That risks a timeout, which means no score at all.
- **Required revision:** budget the v7 policy at **≤ 5 ms/step mean and ≤ 15 ms p99 locally** (≈ +25–35 min in total). Any receding-horizon solver must stay inside that budget.

### MINOR

- **m1 — Corrections to the dossier's physics:**
  - Fan power = flow × P / η, linear (`air_handler.py:366-383`), not cubic. It is only ~5% of cooling electricity in Phoenix (3.4 of 64 kW).
  - SAT is a cooling-only lever (`air_handler.py:271-290`).
  - V2 already sequences discharge toward 35 °C before adding airflow (`switched_mpc.py:885-889`), so "discharge-first" is not missing.
  - TOU swing is 16→20 c/kWh (1.25×) and carbon 87.8→104.7 kg/MWh (1.19×).
- **m2 — V2's ADMM has almost no authority**, which makes "multi-step trajectory optimization" a knob question before it is a new module: `shift_0` is clipped to ±0.35 (`switched_mpc.py:592`) and then scaled by 0.35 and applied **only downward on `zhi_t`** (`:1241-1242`, max 0.1225 K). `λ_m` is clipped to ±1e-3 (`:611`).
- **m3 — Stage 3A covered only buildings 2/5/8, on Boiler plants.** There is no evidence for ASHP, unseen K/V, or missing `floor_plan`, yet Track A's OOD claims depend on all of these.
- **m4 —** `Prompt/smart_buildings_manager_prompt.md:4` references `Prompt/SPEED_ACCESS.md`, which isn't in `Prompt/`. It may be intentionally untracked; confirm the access notes still exist before tonight.
- **m5 —** the dossier's claim of 0.35·V holds only for V ≥ 8 (`n_tot_est = max(8, V)`, `observer_v2.py:365`). The cap of 8 makes every building with V ≥ 23 saturate at ~3.1 h.

---

## 4. Missing High-Leverage Legal Physics Levers (Q1)

**Ceiling verdict:** comfort is ≤ 9% of MAE, so the remaining gap is energy. In hot climates V2 already sits near the structural floor (SAT 12 °C, 200 Pa, mandatory 30% OA, fixed internal gains of 10 W/m² + 70 W/person). In cold climates the 30% OA tax applies to every unit of heat. **No evidence supports reaching 0.0084–0.0092 by switching or trajectory control.** The planning target should be **−2% to −4% on the LB**, and each lever below must earn its place in an exact `sbsim` ablation.

| Rank | Lever | Expected unseen-LB gain | Complexity | Overfit risk | How to validate before tuning |
|---:|---|---:|---|---|---|
| 1 | **Heating-only AHU duty-cycle at 200 Pa** (M1): coast AHUs whose zones are at the minimum damper with `T_d < 32 °C`; recover at 35 °C with minimum flow | 1–3% (cold-weighted) | Medium (new mode in a v7 copy) | Medium; slack and OAT gates required | Recompute the "excess min-flow OA gas" metric per AHU-step from a fresh trace. Proceed only if ≥ 8% of heating gas. Then a one-factor HF ablation on tune-15 cold + train_proc + v2_stress, reported per station. |
| 2 | **Adaptive optimal start** replacing the open-loop convex ramp (`precond_convex_exp/init_slack`, `switched_mpc.py:1205-1213`): fit per-AHU recovery rate vs (OAT, setback depth) from previous mornings, pooled over weekdays; start at the latest time that reaches the band by 06:00 at p95 | 1–3% (U_precond is 13–31% of cold MAE) | Medium | Low (self-calibrating physics) | U_precond bucket + 06–09 regret + `>5K` on tune-15 cold, train_proc, `v2_shift_sched` |
| 3 | **Give V2's ADMM real authority** (m2): symmetric zlo/zhi shifts up to ±0.8–1.0 K, remove the `λ_m` clip, test with the S24 η_storage check | 0.5–2% (TOU/carbon-bounded) | Low (constants → kwargs in a v7 copy) | Low–medium | One-factor HF ablation, reported by station; hot-climate CE must improve |
| 4 | **Exact economic weights** (`elec/gas/recovery_weight_scale` 0.72/0.65/0.65 → 1.0) | 0–1.5% | **Zero code; kwargs today** | Low | Night-1 one-factor ablation (§6) |
| 5 | **HWS supply-temperature reset vs coil saturation**: raise `t_hw` only when heating VAVs are capped at `0.98·g_peak` (`switched_mpc.py:888`) | 0–1% | Low | Low | Fraction of heating steps with capped `g_heat`; boiler standing loss at 6.25 W/K |
| — | *Not levers:* fan affinity laws (fan power is linear), cooling coast (M1), per-zone occupancy targeting (zone occupancy isn't observable, and the penalty is normalised by current occupancy), SAT in heating | — | — | — | — |
| Gate | **`sbsim` information-value bound** (M3): V2 with perfect weather and arrival foresight | Decides Track A | Low | None (diagnostic) | If < 2–3%, kill all learned residuals for this competition |

---

## 5. Stage 3A-Grounded Go/Kill & Next-Step Decision Matrix (Q2, Q4, Q6)

| `v7` module / proposal | Decision | Stage 3A grounding & condition |
|---|---|---|
| Patch and re-run `oracle_v3_surrogate.py` (O1–O5) | **KILL (do not patch)** | +21% replay energy bias can't resolve a 2% gate (M3). Replace with the `sbsim` information-value bound. |
| `E_wall` graph inside the 1-step KF | **KILL** | `r_wall` is between −0.011 and +0.044, so it carries no 1-step signal. |
| `E_wall` graph in the multi-step planner | **MODIFY (conditional)** | h6/h12 is −14% / −16.5%, 6/6 wins, but the absolute gain is only 0.03–0.04 K mean (0.10 K worst, fairbanks_2), smaller than the 0.12–0.22 K margins. Run decoupled and graph predictors in parallel online and **use the graph only while its rolling h6 residual is lower**. That handles both an omitted and a *mismatched* `floor_plan`. Keep only if lever 3 shows a gain. |
| KOH morning-arrival ILC (Monday vs Tue–Fri integrators) | **MODIFY → adaptive optimal start (§4 lever 2)** | A Monday integrator gets about 4 updates per episode, so it never converges, and a mild Friday followed by a cold Monday flips its sign. Condition on OAT and setback depth, not day of week. Add a leak, a clamp, and a reset on weather anomalies. Fixing `unocc_precond` prediction (RMSE 0.171–0.608 K vs 0.017–0.109 K in occupied hours) is **higher leverage** than any integrator. |
| Rolling conformal K-quantile margins | **KILL (for this window)** | Occupied 1-step RMSE is 0.017–0.109 K, so V2's 0.12 K floor is already ≈ 2σ. Conformal can save at most ~0.05 K of margin, adds lag exactly at weather fronts (where exchangeability breaks), and risks late tails. |
| `N_min = V` holiday Bayes filter | **MODIFY** | Gain ≤ `C_empty_on` (0.15–4.42% of MAE). Needs an estimated hazard, ≥ 2 workdays seen, and warm standby in extreme OAT (M6). |
| Freeze guard during holidays (`m7`) | **KEEP** | Cheap safety. Confirmed: `switched_mpc.py:1107` sets `freeze_guard_k = (not cm_now) & …`. On a holiday the comfort schedule is still on (`cm_now = True`), so the freeze guard is off exactly when the building is shut down. Fix it in v7 and add a unit test, `scripts/trace_holiday_edge.py`-style. |
| Shallow 200 Pa pulse-coast | **MODIFY → heating-only duty-cycle** | Valid only when `T_d < T_max` at minimum flow with cold OA (M1). **Never in cooling.** |
| Lone-zone micro-shedding | **MODIFY → break-even rule** | Shed only while the predicted excursion is ≤ ~0.3 K (M2). |
| Multi-step trajectory optimization (new module) | **MODIFY → widen the existing ADMM first** | Build a new solver only if lever 3 shows ≥ 1% on the climate-balanced bank and the runtime stays ≤ 5 ms/step (M7). |
| `S24` η_storage conduction-rebound check | **KEEP** | As the acceptance diagnostic for lever 3. |
| Stage 3C LF slices + co-kriging + PCE/ARD-GP + Shapley + `log1p` | **KILL** | Replace with HF designed experiments and hard tail filters (M5). |
| Paired-CRN fail-closed gating (`release: false`) | **KEEP** | Add the climate-balanced objective and the per-station filter (M4). |
| **Track A** Graph/DeepSets residual (Colab GPU ≤ 20 CU) | **KILL for this competition** | No measured headroom, 31 days left, it would be trained on a surrogate with +21% energy bias, and the OOD axes (ASHP, unseen K/V) are untested. An exact receding-horizon optimizer carries less OOD risk than a distilled net, but it is only worth it if the information-value bound is ≥ 3%, and it must still fit M7. Revisit Track A for the paper only if that bound is ≥ 4%. |

**Answer to the "immediate decision":** don't patch the oracle. Go straight to closed-loop `sbsim` ablations. They are exact, cheap, and the only evidence that can clear a 2% gate.

---

## 6. Overnight Speed `ps` Execution Blueprint & 2-Slot Portfolio Strategy (Q8)

### Before anything is submitted tonight
1. Fix B1: one combined `(config × scenario)` array, or chained arrays; count with `squeue -r`; peak `R+PD ≤ 32`.
2. Leave `switched_mpc.py` / `observer_v2.py` untouched (immutable). Tonight needs **no code**: `run_eval.py --policy-kwargs-json` already exposes the V2 knobs (`switched_mpc.py:49-80`).

### Night 1 (tonight): V2 kwarg one-factor ablations at full fidelity (exact, zero code risk)
- **Bank:** tune-15 + train_proc-8 + v2_stress-6 = **29 scenarios**, all dev. Never `conf-15`/`audit-18`.
- **Configs (~17):**
  1. A V2 anchor re-run, as a determinism/CRN check against `v6_m4_*`.
  2. `elec_weight_scale` ∈ {0.85, 1.0}
  3. `gas_weight_scale` ∈ {0.80, 1.0}
  4. `recovery_weight_scale` ∈ {0.80, 1.0}
  5. `margin_floor_k` ∈ {0.08, 0.18}
  6. `k_sigma_margin` ∈ {0.45, 0.85}
  7. `precond_convex_exp` ∈ {1.4, 2.4}
  8. `precond_init_slack` = 0.70
  9. `horizon_steps` = 12
  10. `admm_refresh_steps` = 3
  11. `enable_pulse_coast = True` (negative control)
- **Cost:** 17 × 29 ≈ 493 tasks × ~7 min ≈ 58 CPU-hours, i.e. **~2 h at 30 CPUs**, ~4 h at 16.
- **Readout per config:**
  - climate-balanced ΔMAE vs anchor
  - per-station Δ
  - hot-climate ΔCE
  - `>5K`, `worstK`
  - paired wins
  - U_precond and 06–09 regret
- **Fail-closed:** any station worse by > 0.5%, `>5K > 0` where V2 = 0, or `worstK > V2 + 0.5 K` → reject.

### Days 2–5: v7 code levers in a **new** file (`policies/switched_mpc_v7.py`, subclass or copy)
- Ranked: §4 lever 2 (optimal start), lever 1 (heating duty-cycle, only after the excess-OA metric clears ≥ 8%), lever 3 (ADMM authority), plus the M6 holiday changes.
- Each lever ships behind its own `enable_*` kwarg, defaults off, with a parity test proving that **all-off reproduces V2 bit-for-bit**.
- Also on Night 2: run the **information-value bound** (M3).

### Nights 2–3: 2^(k−p) fractional factorial (16 runs) on survivors + local refinement → freeze by ~Dec 24
- Freeze code, kwargs and `code_hash`. Pre-register thresholds in `reports/v3_preregistration.md` **before** the holdouts.

### What must be true before touching `conf-15` / `audit-18` (one shot, ~Dec 25–27)
1. Frozen v7 beats V2 on the 29-scenario dev bank by **≥ 1.5% climate-balanced**, with **no station/regime worse than −0.5%** and **hot-climate CE ≤ V2**.
2. 0.00% `>5K` wherever V2 is 0.00%; `worstK ≤ V2 + 0.5 K`.
3. Measured policy cost **≤ 5 ms/step mean, ≤ 15 ms p99**; gateway parity passes (as with `reports/smoke_v2_slotA/parity_report.json`).
4. A holiday-misspecification stress scenario (wide or shifted arrival window) passes without a full-shutoff false positive.

### 2-slot portfolio
- **V1 (`59216721`) is dominated:** V2 wins on every bank (tune 14/15, conf 13/15, audit 17/18, stress 6/6, proc 8/8) and on the Public LB, and it comes from the same family. As a hedge it is almost perfectly correlated, so it buys very little.
- **Target finals:** Slot A = V2 (`59272988`, 0.01013); **Slot B = v7** once it passes the holdout gates above **and** its Public LB is no worse than V2 + 1% (≈ 1σ, per M4). Don't demand a Public LB *win*; that only selects on noise.
- If v7 fails the holdouts, keep **V2 + V1** as now. Spend the remaining days on the paper, not on Track A.

### Schedule (31 days)
| Window | Work |
|---|---|
| Dec 15–16 | Fix B1; Night-1 kwarg ablations |
| Dec 16–20 | v7 levers 2 → 1 → 3 + holiday fix; information-value bound |
| Dec 20–24 | Factorial + refinement; freeze |
| Dec 25–27 | Pre-register; one-shot `conf-15` / `audit-18` |
| Dec 28–Jan 3 | Package, parity, Kaggle submit |
| Jan 4–15 | Buffer; select finals; Paper Track |
