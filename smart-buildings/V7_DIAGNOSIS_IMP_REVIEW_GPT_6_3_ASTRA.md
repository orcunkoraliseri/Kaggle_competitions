# IMP Review: Smart Buildings - V7 diagnosis and design

- **Model / Date:** `openai/gpt-6.3-astra` (OpenRouter) | `2026-12-20` | **Mode:** Read-only second opinion
- **Verdict: AMBER - `REVISE_V7_DESIGN_FIRST`.** The cold-start intervention merits one bounded test. The proposed stability guarantee fails even in the authors' model, and the saved traces do not identify the cause of the cited shutdowns.

## Numbered checklist

1. **P0 | Stability.** Evaluator lines 147-149: `1/0.65 = 1.53846 > 1.52960`. Remove the guarantee. Check the actual delayed equations and blind area errors before freezing the design (§2).
2. **P0 | Timing.** Diagnosis lines 33-35: the two cited lead values occur one row later. Record the actual branch, current target, action and resulting observation separately. Verify against the two saved windows (§2).
3. **P0 | Dispatch.** `plant_solver_v6.py:385-439,493`: engagement only permits operation. Check minimum-flow costs and protect against avoidable large misses even when the cheapest action is OFF (§3).
4. **P0 | Monday.** `lead_tuner_v6.py:141-189,298-308`: freeze the next arrival's class, deadline and saturation state together. Verify Sunday evening through Monday arrival, including the step before the schedule changes.
5. **P1 | Blind operation.** `observer_v6.py:416-421,758-774`: enforce one projection at both update sites. Require the entire final Monday on both platforms, including step 8443.
6. **P1 | Evidence.** Diagnosis lines 43-49,80-88: separate short interventions from full runs. Verify the day-15 peak and report the correct incremental costs of A4.
7. **P1 | Experiment.** Evaluator lines 155-157 change two factors at once. Hold return-air logic constant for one comparison. Freeze selection and all numerical gates before implementation (§4).
8. **P1 | Governance.** `reports/v6_preregistration.md:5-8` explicitly rules out V7. Record the evaluator's later owner authorization (line 20) as a dated exception in the new registration. Preserve the failed V6 record and all prior locks.

**Evidence key.** Source references below are under `src/sb_ctrl_v6/` unless specified. `Trace`, `P4`, `Ablations` refer respectively to `reports/v7_diag/{v6_cold_morning_dev_trace,p4_osc_results,v7_dev_ablations}.json`. `D`, `A`, `B`, `R` denote the supplied root-cause diagnosis, `reports/v6_stage6a_r3/stage6a_summary.md`, `reports/holdout/v6_stage6b/summary.md` and `reports/v6_preregistration.md`. All proposed settings and acceptance tests below are prospective.

## 1. Strategic verdict

Keep V3 and V2 locked. V6 earned a further design review: the fresh mean improved 6.02% and the longitudinal mean improved 5.01%. Both banks failed independent safety requirements in the sense of separate decision criteria (`B:9-21`). These summaries cannot identify either failure's mechanism. The older 33 scenarios have been used repeatedly. Calling all 57 unseen or projecting a public score from these deltas overstates the evidence.

Before any V7 controller code: resolve items 1-8 in the written specification, freeze the bank, specify the trace fields, freeze the candidates and gates, and time-box the work. If these conditions cannot be met, end the cycle. A3 cut 26 breaches to zero on the first 1,440 steps of the coldest development case. That is enough evidence to test it, with no evidence yet about A3 on day 15 or the blind afternoon failure.

## 2. Forensic audit

### 2.1 What the eigenvalues establish

I reconstructed the delayed, scalar, fixed-gain, unconstrained inverse from `observer_v6.py:431-449,717-744,778-782` and `plant_solver_v6.py:282-283,316-319`. Center at a constant target. Let `p` and `a` be actual and modeled persistence, `v` the input scaled by the modeled one-step input coefficient, `K` the actual/model ratio of those coefficients, and `d` the load in the same temperature units. The reading at decision t is `x[t-1]`. For fixed conductance, mass and neighbors:

```text
x[t+1] = p x[t] + K v[t]
d[t]   = (1-h)d[t-1] + h ((p-a)x[t-2] + (K-1)v[t-2])
v[t]   = -a² x[t-1] - a v[t-1] - (1+a)d[t]             h = disturbance rate
P(z)   = (z-1+h)((z+a)(z-p)+a²K) + (1+a)h((K-1)z+p-Ka)
```

For `p=a`, the nonzero modes solve `z³ + (h-1)z² + (K-1)[a²+(1+a)h]z - (K-1)(a²+ah) = 0`. I calculated the roots and bisected the first crossing above K=1 at `a=0.88`. Period is `2π/|arg z|`.

| h | K at crossing | Period, steps | Radius at K=2.4 | Radius at K=4 |
|---:|---:|---:|---:|---:|
| 0.85 | 1.34083 | 3.578 | 1.894 | 2.721 |
| 0.65 | 1.43291 | 3.723 | 1.725 | 2.487 |
| 0.50 | 1.52960 | 3.826 | 1.587 | 2.297 |
| 0.35 | 1.66378 | 3.915 | 1.438 | 2.090 |

This reproduces `D:72-78` to rounding. A complex unstable pair predicts growing oscillations locally. A four-step oscillation has frequency 0.25 cycles/sample; Nyquist is 0.5. Neither a periodic attractor nor chaos follows from this polynomial. The clips, changing gain, moving mass estimate, neighbor feedback, operating-point switches and actuator limits all matter.

**The coefficient matters.** In `_step_model`, `a=1/(1+gG)` and the additive heat coefficient is `b=ag`. The corresponding K is `b_true/b_hat`. Even at zero airflow and no neighbors, cold nominal `gG=300×12.45/3890=0.96015`, hence `a=0.51016` with mass held fixed (`observer_v6.py:225-234,407-414,445-449`). The slower moving mass can change apparent persistence. The report supplies no identification of 0.88 for this loop. Do not substitute the raw gain ratio while changing persistence silently.

**Counterexamples and sensitivity.** In the report's equal-persistence approximation, `h=.50`, `g_true=g0`, `g_hat=.65g0` gives radius **1.0078**. With the dossier's air-only ratio `3890/3618` and a `.70` floor it is **1.0056**. At `.80` it is **0.8173**. In a different illustration using the implicit model above, zero airflow, equal 12.45 W/(m² K) mass conductance density and those two capacitances, `.65` gives radius **0.7504**. For a hypothetical 70 m² room modeled as 120 m² with inverse slab scaling and a `.50` ratio, `a=.5102, p=.4920, K=3.5554` gives **1.6156**. These are sensitivity calculations, not measured plants. No single floor certifies blind operation.

**Units and amplitude.** `materials.py:25,45-55` confirms fixed air material. The quoted height, density and specific heat give `3×1.2×1005=3618 J/(m² K)`; configuration files were outside scope. Effective fitted gain also absorbs area, mixing, delay and delivery errors. The update already has units K/W and uses drive normalization. The defect is a fixed regularizer in watts across room sizes. At `|drive|=400 W`, `|Δg|max=.043 |err| (1+gG)/800`. With `|err|=3 K`, nominal cold coupling alone gives 49.2% of initial gain at 120 m² and 123.0% at 300 m² before clipping. At `.25g0`, inverse coupling capped at `1/.35` raises nominal `stiff=1/g+G` by **3.44×**, not 11×, with unchanged zero air and neighbor terms. These terms add; they do not multiply.

**What the saved runs show.** All four floor-plan isolators in `P4` reached a minimum ratio of .35 somewhere. Their window peaks range from .022 to 4.321 K. The floor alone cannot diagnose the event. In blind V6b, `t_obs` is already 299.59 K at 8439, before `.423 → .250` at 8440. The 11 samples show peaks four steps apart; they do not locate onset. The baseline's 1.714 is an estimate, not independent calibration. A1 changes bounds and transition learning together. Its 4,660-step peak fell from 4.321 to 1.755 K; no saved A1 blind run demonstrates rescue (`Ablations`).

### 2.2 Preheat, dispatch and alignment

`lead_tuner_v6.py:275-337` has both a global early return and a local gate. A latch applied only to the latter can be bypassed. The controller can also decline to run after engagement. The saved `Trace` contains 12 summaries and **44 sampled rows per worst window**, including gaps. It does not contain 12 complete decision logs.

| V6b, train 2 Fairbanks | Wait | Saved raw lead | Run | Next row's raw lead |
|---|---:|---:|---:|---:|
| 273 | 1.250 | 1.31 | 0 | 1.18 |
| 278 | 0.833 | 0.94 | 0 | 0.80 |

`D:34` uses the next row's value. Air did drop 1.84 and 3.56 K. At b8 steps 2277 and 2283, both recorded `ahu_run` values are 1, six steps apart. The intermediate actions are missing. An offset between a logged estimate and the actual decision is plausible. The saved fields cannot assign these OFFs to either branch. `engaged_off_preheat_steps` is a count, not a count of transitions or documented causes. A2's improvement over A1 supports testing a latch.

**Can the solver switch off? Yes.** `plant_solver_v6.py:250-256,274-329,385-439,493` prices the *sum* of misses. ON must save more penalty than its fan, cooling and coil costs, including remaining ON misses. Equality selects OFF. A 0.30 K miss costs 9 kW equivalent. A single 25 kW proposal does not establish the cost of the cheapest grid point.

Here is a sufficient synthetic example for the whole grid. Set ten zones' floating temperatures to `low-0.3` once and `low+0.1` nine times. Use equal stiffness 3,050 W/K (nominal 120 m²), minimum conductance ≥100 W/K per zone, and all supplies ≥15 K below the common low. To reach low, the minimum total coil power is at least `10×100×15 + 3050×(.3−.9) = 13,170 W`. For a miss `m<.3`, replacing conductance by its lower bound still gives a lower bound since `15-m>0`; allowing that miss saves at most `3150m` in this bound, while costing `30000m`. Any miss ≥.3 already costs at least 9 kW. OFF wins under these assumptions. This illustrates possible occupied or ramp behavior; occurrence in a particular building is **unverified**. At 5 K the OFF penalty is 285 kW, yet reducing 5.0 to 4.9 K saves only 20.4 kW. Severe capacity limits can still make OFF cheaper.

### 2.3 Cold starts, Mondays and water

`Trace`, b2 V6b: arrival updates at 288 and 576 begin from 1.0 in different classes. At 4320 the Monday update reads `1.69 → 2.197`, `sat_flag=False`. The peak four steps later lists `scale_lc=4.0` and 5.225 K. That field cannot establish a six-hour cap at wake-up. At 287 the trace already flags occupancy while `cm=0`; at 288 `cm=1`. Check the reward transition explicitly. A day index can split one physical arrival. The summary alone cannot verify the exact day-by-day allocation of all 28 breaches.

The b2 peak at 287 has 20 bar, 350 K and 41.49 kW coil heat. In all six V6b worst windows the responsible unit is ON at the recorded peak. All six summaries have zero `occ_gt5k_low_hw_steps`. Earlier lost heating time remains possible. `R:108` identifies a separate development case with an 8.62 vs 11.48 bar trigger difference. `plant_solver_v6.py:521-563` boosts only **above** 9 bar for 36 steps; a shallower ramp can postpone it. At an illustrative 2.5 K/step, 320 to 350 K takes 12 steps. A longer lead alone guarantees nothing. Reject the combined A4 intervention: incremental MAE penalties over A3 are **1.294%, 0.870%, 1.555%** on b2, train 2 and b8 (`Ablations`, matched configurations). It does not isolate precharge.

### 2.4 Other failure paths and platform effects

- **Climate and cooling:** `observer_v6.py:552-579` confirms the regime once after day one. A later freeze can retain warm parameters and the three-hour cap. Conversely a warm latch would suppress idle night cooling (`plant_solver_v6.py:461-493`). Heating and cooling share arrival-error logic. A hot arrival must not increase cold lead. Check both signs of error on light steel, Phoenix, Singapore, Atlanta and the shifted schedule.
- **Heat source and schedule:** `observer_v6.py:581-616` can permanently veto heat-pump detection after a tracking error. `switched_mpc_v10.py:206-210,314-332` records calculated delivery using assumed water temperature. A changed ramp can change both detection and subsequent learning. Verify detector timing, actual water response and first/last occupied steps; empty confirmation and the closing skip can override engagement (`lead_tuner_v6.py:238-255`).
- **Platform:** `A:66` reports zero blind breaches and 4.71 K; `Trace` records nine and 8.595 K. A matching controller hash does not isolate rounding. Check simulator and input identity, topology order, libraries, thread settings, random inputs, then compare the first unequal observation, innovation, grid margin, ON/OFF margin and normalized action. `argmin`, strict cost comparison, pressure threshold and float32 conversion remain discontinuities. P1 cannot ensure matching platforms. The asserted `1e-15` cause is **unverified**.

## 3. Exact proposed design and candidates

**P1.** Fix cold disturbance rate at **.50**; keep warm .50. Reject the single lag-two sign test as a control switch. Normal reversals can trigger it. Use `D=25 W/m² × A`, keeping `.043/.040` learning rates. This regularizer corresponds to about 1.93 K per nominal cold step before conductance. `1/g0` needs an explicit temperature multiplier to give watts. Use the existing update with `drive²+D²`; clip each increment to `±.03g` before projection. Freeze gain on `changed`, regime changes, nonfinite inputs or `|raw innovation|>2 K`. Handle invalid observations before any state update. Retain separate bounded load and mode updates; freezing gain alone leaves the load path active.

Use **[.80,2.20]** times nominal with known geometry as a conservative test; both suggested lower bounds lack margin under the report's approximation. For blind operation use **[.50,3.50]** as outer bounds, `coupling=coupling0/clip(g/g0,.50,3.50)` at initialization, changeover and update. Add a downward safeguard: maintain a per-zone reference initialized to `g0`, then the median of the last 24 accepted, same-mode, `|drive|≥D`, `|err|≤1 K` gain estimates once available. Limit gain to at least `.80×reference`; freeze reference during alarms. Store ratios across regime changes. Check adaptation on large rooms: the prior can be too high. This is a rate safeguard, not a guarantee.

For both geometries flag repeated oscillation if, in eight consecutive same-mode samples, at least four of six lag-two pairs have opposite signs with both absolute raw errors ≥1.5 K. On alarm hold gain and reference, limit the load increment to `±0.5 K × stiff` for 12 steps and log it. Require a clean 12-step interval before release. Fail development if an alarm persists into the next 12-step window or a protected peak fails. Treat these as proposed engineering limits. Neither this response nor a fitted area can rule out all limit cycles.

**P2.** Latch heating eligibility per nonempty unit for one scheduled arrival. Start only on heating demand in cold/mild conditions or the explicit cold override below. Compute `eligible = normal_gate OR valid_latch` *before* the global early return. Keep the ramp and ordinary cooling path. Clear on comfort entry after consuming the pending arrival record, episode reset, target cancellation/change or wait above 8.5 h. Preserve across midnight. Do not force continuous fan operation. Keep warm cooling and idle flush unchanged.

**Dispatch guard.** For occupied periods and the final three preheat steps use the true occupied band for the safety comparison. Include OFF and all feasible ON points. If the ordinary winner predicts maximum miss above 3.5 K, use the cheapest point meeting 3.5 K; if none meets it, minimize maximum miss, then normal cost, then fixed index. Earlier in preheat, log OFF decisions and remaining recovery slack. Test a two-step coast under a cold zone plus nine warm zones. If it predicts an avoidable breach that the one-step guard misses, stop before the sweep. No unconditional override or boiler boost.

**P3.** The proposed coefficient has units h/K. A3 bundles several changes and cannot identify these coefficients. A physically interpretable cross-check, adapted from `src/sb_ctrl/policies/switched_mpc.py:291-328,381-389`, is:

```text
E = (300/g) [Tlo-Tair]+ + Cmass,eff [Tlo-Tmass]+                 joules
P = feasible net zone heating at planned flow and water - residual losses    watts
Hcapacity = E/(3600 P) + uncovered start-up delay                 hours, P>0
```

Use the slower zone per unit. Bound heating by flow, discharge, water lift and shared capacity; exclude losses already in net heat. Flag `P≤0` as infeasible. The V6 mass estimate is a filtered temperature (`observer_v6.py:711-715,786`); its participating heat capacity is unidentified. Keep this calculation diagnostic unless independently calibrated. Avoid introducing a new estimator this cycle.

For the operational rule use `gap=max_z[Tlo−min(Tair,Tmass)]+`, `s=clip((268.15−Tout)/25,0,1)`, `w=clip((273.15−Tout)/5,0,1)`. On actual heating demand set `Hfloor=w(.09+.11s)gap`; take `clip(max(Hlearned,Hfloor),.5,8)` **after** multiplying the learned term by scale and forecast. Use cold parameters whenever `Tout≤268.15 K` and heating is needed, even after warm confirmation. Preserve the original cooling calculation separately. The continuous floor removes the 8 K switch. At `sc=.5`, `forecast=.85`, a 20 K deficit gives only .68 h learned versus 4 h floor in severe cold. At exactly 8 K the draft's strict threshold gives only the .5 h minimum. The revised rule still cannot predict an unobserved front or guarantee enough plant capacity.

Update once per scheduled arrival on heating-side lateness `L=max_z[Tlo−Tarrival]+`. For `L>.25 K` and an unsaturated learned lead, multiply by `clip(1+.30L,1.30,2.20)` and clip scale to `[.5,4]`. Preserve ordinary decay for on-time arrivals. Transfer the first late heating update to the weekday scale by maximum once. Apply `Monday=max(Monday,weekday)` after every update, in shared and per-unit paths. Log learned saturation separately from floor clipping. Record actual wake time, class and first scored arrival together.

**Stage 7A: three fixed candidates.** Same safeguards, standard grid and P1-P3 in all. Primary **V7b shared** `(per-unit learning=false, return-air iteration=false)`; **V7a per-unit** `(true,true)`; **V7c bridge** `(true,false)`. V6a cost .000043 more mean MAE but ran in 2.51 vs 3.56 ms and peaked at 1.67 vs 4.32 K on cold-heavy (`A:12-13,62`). The bridge isolates each incremental switch along this path. Keep the actual eligibility rule identical across candidates so learning is the only difference in the first comparison. No fourth arm or post hoc blend.

## 4. Fresh bank, selection and statistical hygiene

**Proposed generator targets**, subject to schema validation before freeze. Fix geometry and construction by seed; count targets are design specifications, not verified generator outputs. Include both small and large zones in each mixed plan. Use the same four windows for every row.

| Seed | Geometry | Units / zones | Construction | Heat source |
|---:|---|---:|---|---|
| 30101 | Compact deep plan, large core | 4 / 28 | Heavy masonry | Boiler |
| 30201 | Elongated, high perimeter | 6 / 48 | Curtain wall | Boiler |
| 30301 | Unequal wings, mixed 60-280 m² rooms | 8 / 64 | Medium concrete | Boiler |
| 30401 | Shallow plan, small perimeter rooms | 5 / 40 | Light steel | Heat pump |
| 30501 | One large corner room sharing a unit with nine smaller rooms | 6 / 60 | Heavy masonry | Heat pump |
| 30601 | Asymmetric mixed-size wings, 08:00-20:00 schedule | 7 / 56 | Light steel | Boiler |

Use floor plans as in the primary evaluation. Keep blind testing in development. No blind rerun of the fresh bank. If template controls are unsupported, resolve before registration or stop; never redraw after observing performance.

**Weather:** fix a metadata-only selection rule for 30 complete local days in 2023. In order, choose (1) coldest mean eligible winter Fairbanks window, preferring January if available; (2) Minneapolis window with largest fall from first seven days' mean to next 48 h mean, requiring ≥10 K drop and minimum ≤−20 °C; (3) Denver spring/autumn window with greatest mean daily range and both heating and cooling conditions (min <5 °C, max >25 °C); (4) hottest mean summer Phoenix window with a fixed +5 K shift. Break ties by earliest start. Exclude every overlapping source station/time interval from older banks, including padding, before ranking; a temperature shift does not create independence. Exclude prior development source windows as well. Require an exact interval intersection check, valid timestamps and unique geometry fingerprints. If no eligible window exists, stop and resolve before freeze. **CHECK:** eligible dates and generator support were outside this audit. Do not promise a fresh January after the prior January 10 window.

Hash the generator, inputs, material draws, schedules, station intervals, shifts, folds, scoring code and registration. Verify zero policy steps and no holdout files in development. Freeze one winner's source and bundled behavior before unsealing. The 24 observations share six buildings and four weather windows. Report paired differences by both dimensions and leave-one-building/window-out sensitivity descriptively. No independent 24-trial sign test, pooled 57-trial claim or leaderboard forecast. `B:15` calls the longitudinal evaluation the fifth touch; the prompt lists six versions. Reconcile the evaluation ledger before publishing a count. Treat the 33 as a regression screen regardless.

**Stage 7A:** retain `R:50-59` and tighten as follows, using full 8,640-step episodes:

- **D1:** b2 zero steps above 5 K, peak ≤5 K, MAE ≤.023500. Require days 15 and 29 present. A tolerance of 15 breaches would still accept the failure targeted here.
- **D2:** keep all per-case comparisons and zero-new rules. Add the fresh peak formula below wherever V3 peak <5. Require blind maximum ≤4.75 K on both platforms, cold-heavy ≤3.50 K, and no persistent alarm. Compare counts above 3.5 K against V3 per scenario and require no increase in the pooled blind count. A universal 3.5 K cutoff would reject several otherwise clean V6 controls (`A:66-70`).
- **D3-D6:** keep tune improvement ≥3% and ≥14 wins, development ≥2.5% and ≥26 wins, blind ≥1% and ≥5 wins; improve both heat-pump cases; mean ≤5 ms; extend immutable hashes through V6 and require V7 tests, finite outputs, reset and packaging parity. Reject missing or duplicate cases. Among passers select lowest development mean MAE, then lowest maximum development peak, then shared, bridge, per-unit.

**Stage 7B: keep all ten criteria in `R:65-81` verbatim with version labels updated.** Compute on unrounded values. Define `limit(v)=min(5,max(3.5,v+.5))` K. The short evaluator summary omits important relative peak and subset rules.

| Gate | Mandatory condition |
|---|---|
| F1a | Fresh mean improvement ≥2%, wins ≥18/24 |
| F1b | Each fresh count above 5 K ≤V3; zero new breaches |
| F1c | Where V3 peak <5 K, fresh peak ≤`limit(V3 peak)` |
| F1d | Fresh mean policy time ≤5 ms |
| G1 | Confirmation mean ≤.007911 and ≥9/15 wins |
| G2 | Audit mean ≤.006218 and ≥11/18 wins |
| G3 | Pooled improvement ≥.25%, mean ≤.006970 and ≥22/33 wins |
| G4 | Zero occupied steps above 5 K in each of 33, using integer counts |
| G5 | Each of 33 peaks ≤`limit(V3 peak)` |
| G6 | Longitudinal mean policy time ≤5 ms |

Freeze strict win, equality at 5 K, time denominator and missing-data behavior against the prior evaluator before coding. Unit-test exact boundaries. No retrospective exclusions.

## 5. Stop-loss and paper

**Proposed UTC deadlines:** Dec 21 06:00 signed specification and fresh lock; Dec 22 06:00 all preflight checks complete; 12:00 single detached development round complete; 18:00 one dual evaluation complete; 21:00 offline boiler and heat-pump gateway parity complete; 23:59 absolute stop. Any missed checkpoint, leakage, source drift, missing result, no eligible candidate, parity failure or failed final gate ends the cycle. Eliminate failing candidates individually. No second sweep, repair round, second winner, post-unsealing edits or waiver. One final evaluation: 48 paired fresh tasks and 33 longitudinal tasks with locked V3 references. Follow evaluator lines 44-50, including shared allocation limits and exclusion of every holdout from development. No login-node computation.

Only a complete pass permits one submission and a confirmed V7/V3 pair. Otherwise retain V3/V2. Preserve Dec 23-Jan 14 for the paper. Use a **local stability proposition for a delayed scalar inverse** with the polynomial, assumptions and counterexamples above. Present the near-four-step bursts and preheat interruptions as empirical observations. Separate controller decisions from plant delivery. Pair earlier mean-versus-tail reversals with the failed parity hypothesis only where the archived evidence supports it. A negative V7 result still tests transfer of a development intervention. Report selection history, truncated horizons, adverse cases and actual scores. No predicted leaderboard result as an observation.

## 6. Three highest-priority remaining risks

Ranked by engineering judgment; the available data cannot estimate failure probabilities. Run these checks on development inputs only, before Stage 7A.

1. **Cold recovery runs out of time (F1b/F1c, G4/G5).** Start a synthetic Monday with scale .50, forecast .85, cold mass, and a mild-to-freezing transition. Cross 8 K and 268.15 K on both sides. Require the floor to survive scaling, no lost latch and no avoidable breach when pressure stays below 9 bar for six steps. Record actual water and available heat.
2. **Blind delayed oscillation returns (D2 and evidence of broader sensitivity).** Exercise the saved afternoon pattern and small/large area errors on ARM and Linux with one-thread libraries, including a one-float32-unit input perturbation. Require bounded gain increments, no persistent alarm and protected peaks. Locate the first branch divergence. A short test cannot replace the full final Monday.
3. **A mixed unit coasts or overcools (F1c/G5 even below 5 K).** Use one cold room plus nine warm rooms, then reverse the demand on light steel. Test two-step coast, minimum flow, a shifted start and night flush with boiler and heat pump. Require the guard to choose a feasible safer point, no stale latch and no new peak violation.

## Checked and clean

- Independently reproduced the three published scalar crossings. Checked 12 development summaries, six isolators and 25 ablation records, including the separate `A4_V6aBase` rows.
- `B:3-20` confirms 81 completed tasks and rejection on F1b, F1c, G4 and G5. Only the authorized summary was used for held-out results.

## Unverified / executor handoff

No simulator rollout, individual holdout inspection, remote job, controller edit or submission was performed. The numerical counterexamples are calculations. Platform causation, availability of disjoint weather, and full-horizon performance remain open.

**Handoff to Gemini:** Reconcile the timing and Monday fields, register the bounded design and failure criteria above, and verify eligibility and isolation before coding. Use the complete operating rules in `Prompt/v7_diagnosis_imp_evaluator.md:44-50`. Stop on any missed prerequisite. Preserve the current portfolio until every promotion and parity check passes.
