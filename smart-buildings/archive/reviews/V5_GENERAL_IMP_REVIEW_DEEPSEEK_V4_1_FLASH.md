# V5 General Strategic & Technical IMP Review - Smart Buildings Competition

- **Model:** `deepseek/deepseek-v4.1-flash-1214`
- **Date:** `2026-12-19`
- **Mode:** Repo-Aware Read-Only Second Opinion (zero edits to project artifacts, zero compute, zero holdout contact)
- **Verdict:** `A_TIMEBOXED_V5_THEN_PAPER` (conditional on a hard Dec 22 stop and a fresh untouched holdout bank)

## Executive Audit Checklist (Repo-Verified Findings First)

1. **[P1 | EVIDENCE CONTRADICTION] `reports/v4_coldtail_diag/ROOT_CAUSE.md:32` vs `reports/v4_stage4a/wave1b_summary.md:65,97`:** `ROOT_CAUSE.md` calls `proc_shift/b2_fairbanks_m15k` physically infeasible ("`room_57` cannot reach `21 C` even at `25 kW` max reheat"), but `W1b_D1_TailFeas` on the same scenario cut the P-term from `-0.00187` to `-0.00000`, cut `>5K` from `3.17%` to `0.00%`, and cut `wK` from `8.06 K` to `0.14 K`, at a cost of `+59.99%` MAE (`0.02379`). **Fix:** reconcile "infeasible" vs "economically irrational to recover" before writing H1/H2 code. H1 should compare multi-step objective values, not assume infeasibility. **Verify:** replay the exact D1 command stack and report its `E+C` cost vs comfort gain.
2. **[P1 | CODE FINDING] H2 recovery weighting is already inert for boiler heating:** `src/sb_ctrl/policies/switched_mpc.py:79-80` sets `gas_weight_scale = 0.65` and `recovery_weight_scale = 0.65`; `src/sb_ctrl_v4/switched_mpc_v8.py:1047-1057` computes `lam_rht_rec = min(eff_g_scale, recovery_weight_scale) * lam_g_raw`, so `lam_rht_rec == lam_rht` for gas boilers. This exactly matches the DEV trace (`lam_rht_rec == lam_rht == 7.796e-8`). **Fix:** treat any H2 recovery discount as a new global tuning parameter with full DEV regression testing, not an already-existing safety mechanism. **Verify:** assert `lam_rht_rec == lam_rht` in a unit test on a boiler state.
3. **[P1 | CODE FINDING] Confirmed structural asymmetry in `switched_mpc_v8.py:656-701`:** the only multi-step rollout is the EoD coast-down path (`best_c != 0`, `0 < hours_left <= 0.42`, `max_oob_off <= 0.80`). There is no symmetric multi-step evaluation when `best_c == 0` under a cold deficit. Also note the EoD rollout adds only future comfort regret, not future energy/reheat cost; a cold-deficit H1 guard over `H=6..12` must include future energy, reheat, and capacity saturation or it will systematically mis-price ON vs OFF.
4. **[P2 | GOVERNANCE PRECEDENT] V3 had an owner-approved Gate-5 waiver (`reports/v3_preregistration.md:109`); V4 correctly had none.** The V3 waiver was defensible (sub-3 K excursions on two winning scenarios, worst cliff reduced `4.910 -> 4.560 K`), unlike V4's absolute `0.101% >5K` / `5.620 K` breach. Still, the existence of a prior waiver is a real temptation risk. **Fix:** write "no waiver, no post-holdout edit, no re-run" into the V5 pre-registration and disclose the V3 waiver in the paper's governance section.
5. **[P2 | SOURCE AUDIT, PROMPT WORDING] ASHP billing quirk is real but should be stated precisely:** `air_source_heat_pump.py:201-205` bills electrical power using `min(required_thermal_power_w, 180000) / COP`, so billed thermal power saturates at `180 kW`. The VAV reheat coil (`vav.py:316-411`) still computes delivered reheat from `T_hw` setpoint; ASHP has no `apply_heat_draw`/energy-balance capacity cap (`hot_water_system.py:297-330`). Do not say "`air_source_heat_pump.py` delivers uncapped heat" in the paper without this chain; describe the billing cap vs uncapped reheat delivery precisely.
6. **[P2 | DOC DRIFT] `IMPLEMENTATION_PLAN_V4.md:3-4,13` still reads as if Stage 4D is live and repeats superseded `0.0092-0.0094` projections.** `PROJECT_BOARD.md` and `v4_preregistration.md` are current. **Fix:** before paper artifact release, archive `IMPLEMENTATION_PLAN_V4.md` as historical and point readers to `reports/v4_preregistration.md` and `reports/holdout/v4_stage4d/summary.md`.
7. **[CHECKED CLEAN] Core V4 evidence verified directly:** `reports/holdout/v4_stage4d/summary.json` has `66/66`, `P_V4_Clean_Full` pooled-33 `-0.6918%`, `31/33` wins, `conf-15 -0.6551% 15/15`, `audit-18 -0.7308% 16/18`, `max_gt5k_pct 0.1012%` on `building_train_1/fairbanks_1`, `max_worst_k 5.6196 K` vs V3 `4.5601 K`, `pol_ms 2.662`. `stage4c_summary.md` reports `105/105`, `tune_15 -1.10% 15/15`, `nofp_6 -1.49% 6/6`, `dev_29_all -0.65% 24/29`, `0.000% >5K` on `nofp_6`. `ROOT_CAUSE.md` factorial numbers match the narrative (`V3 99`, `OnlyTsa 127`, `OnlyFlowTret 161`, `Clean_Full 196` `>5K` steps).
8. **[CHECKED NUANCE] V4 improved MAE even on the failed holdout scenario:** on `building_train_1/fairbanks_1`, V4 MAE is `0.04399792` vs V3 `0.04403231` (`-0.0781%`) while `>5K` rose `0.000% -> 0.1012%` and `wK 4.560 -> 5.620 K`. That is genuinely "accuracy-induced tail inversion", not a broad cold-scenario collapse. It also confirms V3 is only `0.440 K` below the cliff on that scenario.

---

## 1. Strategic Verdict & 27-Day Allocation (`Dec 19 -> Jan 15`)

### Verdict: `A_TIMEBOXED_V5_THEN_PAPER`

Spend a hard-boxed **3 days (Dec 19-22)** on a single surgical V5 cold-tail switch guard plus a **fresh untouched holdout bank**, then switch 100% to the paper track on Dec 23 regardless of outcome. Do **not** start a V5 parameter sweep. Do **not** waive V4/V5 gates.

### Why not B, C, or D

- **B (`LOCK_NOW_AND_FULL_PAPER`)** leaves a known latent cold-tail bug in both locked slots (`V3` and `V2`) and forgoes the only cheap, high-probability positive result for the paper. The 3-day cost is ~11% of remaining time; the V5 test itself is a publishable result whether it passes or fails.
- **C (`CLEAN_SHEET_LEADERBOARD_PUSH`)** fails the prompt's own admission test: no concrete, unfalsified, strictly legal mechanism is named that can deliver `-5%` to `-15%` in real `sbsim` within 20 days. The measured omniscient occupancy oracle is only `-3.70%` across `T8` (`wave1b_summary.md:26`), and the remaining legal headroom is at most a few percent.
- **D** offers nothing better: the only alternatives are a gate waiver (rejected) or another leaderboard sweep (already plateaued).

### Explicit Expected Value Math (illustrative, assumptions stated)

Assumptions: leaderboard `$25,000` pays only top ranks; paper track `$15,000` is treated as the headline prize pool; probabilities are calibrated judgments, not objective truth.

| Option | P(LB prize) | LB EV | P(paper prize) | Paper EV | Total EV | Notes |
|---|---:|---:|---:|---:|---:|---|
| **A: V5 timebox + paper** | `0.001` | `$25` | `0.12` | `$1,800` | **`~$1,825`** | Adds V5 tail-risk reduction and a positive/negative paper result; 3-day opportunity cost already reflected in `0.12` vs `0.13` ideal |
| **B: lock now + paper** | `0.0005` | `$12.5` | `0.11` | `$1,650` | `~$1,663` | Slightly lower paper upside; retains latent cold-tail risk in both slots |
| **C: leaderboard push** | `0.005` | `$125` | `0` | `$0` | `~$125` | Even generous `0.5%` prize probability cannot match paper EV; needs `-10.3%` to reach Top 10% (`0.00897`) and `-18.6%` to reach `#1` (`0.00814`) |

Sensitivity: even if the paper prize is split so the expected award is only `$5,000`, `P(paper) = 0.10` gives `$500`, still far above the leaderboard EV. The paper track dominates total EV across all reasonable assumptions. The only reason to spend 3 days on V5 is that it also reduces hidden-test tail risk and materially strengthens the paper.

### Why V5 cannot fix the leaderboard gap

- V4 already won `31/33` holdout scenarios at `-0.69%` pooled but failed tail gates. A V5 that merely fixes the tail likely lands around `0.00985-0.00995` public LB, still far from Top 50% (`0.00973`), let alone Top 10% (`0.00897`).
- The measured clean legal ceiling is roughly `-3%` to `-5%` relative to V3 even if occupancy tomography worked (`D2 OmniPM_Lagged -3.70% T8`; `D1` proves comfort feasibility; Fairbanks start-late local `-1.27%`; tank drain `-0.21%`; V4 physics `-0.69%` pooled). That maps to roughly `0.0095-0.0098`, consistent with published Round 1/2 leaders `0.00947-0.00968`, not `0.00814`.

---

## 2. Blind-Spot Audit - Are We Wrong About the `0.01000 -> 0.00814` Gap?

### The claim is mostly supported, but overstates "V3 is pinned everywhere"

- The floor-pinning evidence is strongest on `fairbanks_8`, `phoenix_6`, `singapore_4` (`64%` of `tune_fast-6`): `P_stat = 200 Pa`, `rec = 0.70`, `fight = 0`, comfort regret `0.4%-2.3%`. That part is verified in `wave1_forensic_autopsy.md:54-65`.
- It is **not** true on all scenarios. V3 still has large real headroom on `tune_15`: V4 won `-7.30%` on `phoenix_1`, `-3.80%` on `fairbanks_5`, `-3.63%` on `atlanta_1`, `-3.36%` on `denver_8` (`stage4c_summary.md:34-48`). V3 comfort regret is `7.9%` on `denver_3`, `6.0%` on `fairbanks_2`, `2.3%` on `atlanta_1` (`tier1_summary.md:25-30`). "Pinned against actuator floors on dominant scenarios" is accurate; "clean physics tops out at `0.0094-0.0099`" is a well-supported conjecture, not a theorem.
- The upper bound remains defensible because the only known large legal lever, omniscient lag-honest occupancy release, is worth `-3.70%` on `T8` (`8/8` wins, `wave1b_summary.md:26`), and combining it with all other known legal levers lands around `-5%`. `-18.6%` is roughly `5x` that oracle-adjacent bound.

### Most plausible explanations for `#1 = 0.00814` / Top 10% = `0.00897`

1. **Simulator-quirk exploitation (most likely single explanation):** the ASHP `180 kW` billing cap with uncapped VAV reheat delivery is a free-heat exploit on ASHP scenarios. V3 already triggers the quirk incidentally (`755` steps up to `721.7 kW`, `8,619 kWh` unbilled vs `31,102 kWh` billed on `v2_ashp_fairbanks`; `tier1_summary.md:32`, `PROJECT_BOARD.md:201`). A policy that intentionally keeps `T_hw` high and calls for reheat above `180 kW` can get comfort heat that is not billed. This is the fastest way to produce a `-10%..-20%` leaderboard jump. We cannot verify that any top team does this without their code, and the paper must not accuse them; but the size and existence of the quirk make it the leading hypothesis.
2. **Public/private LB selection and hidden-distribution mismatch:** top teams may have overfit the public subset or exploited scenario-specific metadata; the local `conf-15`/`audit-18` split is not the 6 unseen hidden buildings x 5 unseen stations. The `0.01000` score is rounded to 5 decimals and the top 10% band is compressed, so small unmodeled differences can move rank a lot.
3. **A genuinely untested legal mechanism** (listed below). Evidence for legal mechanisms of this size is weak, so this is the least likely explanation given the oracle bound.

### 1-3 genuinely untested, strictly legal mechanisms that might still matter

1. **Conditioned zero-FP occupancy release (salvage attempt, not broad tomography):** all prior causal tomography (`R7`, `R7b`, `R11`) failed because cooling/unseen scenarios leaked `3.8%-19.8%` FPR (`wave1c_summary.md:67-86`). A genuinely untested variant is to restrict release to heating-only, high-`N_t` periods with `p_empty >= 0.999` plus multi-step thermal-bound confirmation, and to fall back to V3/V4 whenever precision is not provable. Realistic upside if perfected: perhaps `-0.5%` to `-1.5%` mean, far below the `-3.7%` omniscient oracle, and likely `< 2%` overall. High risk, not a 20-day clean-sheet bet.
2. **Online building-level schedule / thermal-personality learning without per-zone release:** learn arrival/departure distribution and building time constant from the observed total occupancy count (`num_occupants` is raw and lagged `+1`, `COMPETITION_BRIEF.md:68) and reuse it for preconditioning timing, coast-down, and holiday detection. This is safe because it never declares an individual room empty. Upside maybe `0.5%-1.5%`; untested at full precision, not `-10%`.
3. **Full receding-horizon exact plant+slab MPC with continuous optimization:** V3/V4 use discrete grids, 1-step candidate comparisons, and an ADMM slab price that can be zero (`lambda_m[room_57] == 0.0` in `ROOT_CAUSE.md:23`). A true multi-step, capacity-aware, nonlinear/linearized optimal-control solver over 1-3 h could recover `1%-3%` on mild/shoulder scenarios missed by myopic rules. It is not a `-10%` lever either, and computational complexity is real (`2.66 ms/step` current budget, `<= 9 h` Kaggle cap).

**Bottom line:** I do not believe a strictly legal `-10%` lever currently exists in this action space. Do not chase `#1`. Treat the gap as evidence of a benchmark integrity issue, not as a target for more sweeps.

### Blind-building (`NoFP`) risk, frozen V3 vs V5

- Frozen V3 on `nofp_6`: mean MAE `0.008671`, `0.673% >5K` on `nofp/building_train_2/fairbanks_2`, `wK 6.87 K` (`stage4c_summary.md:16,78`).
- V4 on `nofp_6`: `0.008542` (`-1.49%`, `6/6`), `0.000% >5K`, `wK 4.82 K` (`stage4c_summary.md:26`). That is a real, large robustness gain on stripped metadata.
- If hidden `building_meta_data` includes `floor_plan`/`zone_map`, `NoFP` is only an adversarial stress test. If hidden test strips or omits them (or uses unfamiliar geometry/layout keys), frozen V3 is materially tail-exposed. Because that contingency is unverified from the local repo alone, a V5 that preserves V4's `NoFP` fix while removing the cold-tail regression is worth the 3-day box.
- Also note V3 is **not** a clean tail-safe floor: it has the same latent 1-step bang-bang bug (`ROOT_CAUSE.md:22` mentions V3 shutting AHU 6 OFF at `s=270` and `s=327`), and on `building_train_1/fairbanks_1` its `wK` is `4.560 K`, only `0.44 K` below the `5.0 K` cliff. If hidden cold weather is slightly harsher than the public split, V3/V2 can fail the quadratic tail too.

---

## 3. Surgical V5 Critique & Holdout Multiple-Testing Hygiene

### 3.1 Critique of H1 / H2 / H3

**H1 (`H=6..12` 2-row `Graph-2R2C` ON-vs-OFF rollout): correct principle, but several implementation traps.**

- **Use the exact objective, not just regret:** each candidate rollout must include future fan, AC, pump, and reheat energy costs as well as future comfort regret. The existing EoD code (`switched_mpc_v8.py:673-700`) only accumulates `reg_pair` for the future steps, which is defensible over the last 25 minutes but not over a 30-60 minute cold deficit. Also include the quadratic `>5 K` branch (`_regret_vec` already has it, `switched_mpc.py:192-197`).
- **Respect reheat/valve/airflow capacity:** the simple 2R2C update uses a free-air temperature trajectory and does not model VAV reheat saturation at `308.15 K` discharge (`COMPETITION_BRIEF.md:82`) or `T_hw`/`Delta P` limits. A rollout that assumes unlimited future reheat will think ON can always rescue the zone; one that ignores fan/static-pressure cost will under-price ON. Add a capacity cap per zone/AHU and a simple future cost estimate.
- **Do not gate only on `t_free < zlo - 0.5` without a principled condition:** start with the simple structural trigger `best_c == 0` and any zone on that AHU has positive occupied deficit, then compare `J_OFF(H)` vs `J_best_on(H)`. Pre-register one fixed `H` from DEV (`6`, `9`, or `12`; choose by a stated rule, not per-scenario). Verify at `step=298` of DEV `b2_fairbanks_m15k` whether the guard keeps AHU 6 ON or rationally sheds; both outcomes can be valid if the objective margin matches the trace.
- **Latency:** `12` steps x `2` candidates x `K` AHUs is still tiny in NumPy, but profile worst-case `K=3, V=10`; keep `pol_ms <= 5.0` and confirm no Python loops over steps that blow up at Kaggle scale.
- **Cleaner than H2:** an objective comparison naturally lets OFF win when the remaining `>5 K` quadratic derivative is small relative to reheat cost, and lets ON win when a `4.5 K -> 5.6 K` recoverable cliff would occur. That is exactly the clean separation you want.

**H2 (recovery `lam_rht_rec` / anti-shutoff floor): mostly a trap as written.**

- As verified in finding #2, `lam_rht_rec == lam_rht` for gas boilers because both scales are `0.65`. Raising/lowering recovery weight is a global parameter change affecting all occupied cold scenarios, not a local fix. It will create a new sweep axis and regression risk.
- A hard veto like `dev_off > 3.0 K` is a hack: it cannot distinguish infeasible/uneconomic shedding from a recoverable cliff, and it contradicts the `D1_TailFeas` evidence that forcing recovery costs `+59.99%` MAE on `b2_fairbanks_m15k`. Do not implement a fixed threshold veto. If you keep any H2 variant, make it a derived consequence of the H1 objective (or a fail-closed check only when predicted `>5 K` regret exceeds a huge penalty), and test it on DEV as a separate single-factor ablation.
- Reconcile the contradiction in finding #1 before deciding whether `b2_fairbanks_m15k` should shed or recover.

**H3 (`lambda_m` startup / mild-hot `wK` check): valuable diagnostic, not a blind sweep.**

- A zero `lambda_m` for a zone in deficit may be legitimate ADMM webbing or a real bug in the ADMM price schedule; audit it explicitly and add a unit test so a deficit zone cannot silently get zero slab shadow price when ADMM is enabled.
- Check mild/hot `wK` jumps (`denver_3 1.31 -> 2.22 K`, `phoenix_1 1.10 -> 1.97 K`, `atlanta_1 1.14 -> 1.67 K`) even though they are below the cliff; hidden buildings could amplify them. Keep the cliff-aware `wK` gate, not just `>5K%`.

### 3.2 Holdout Multiple-Testing Hygiene

**A 4th evaluation on `conf-15 + audit-18` is a serious statistical liability.** V2 was evaluated on them, V3 Stage 3E was evaluated on them (with a Gate-5 waiver), V4 Stage 4D was evaluated on them, and the exact failure scenario `building_train_1/fairbanks_1` is now known. Even with zero parameter tuning, V5 is designed after seeing that failure and after seeing DEV root-cause traces; a `31/33` or `33/33` result on the same 33 scenarios is adaptive validation, not a clean test. The reported pooled gain will be optimistically biased, and paper reviewers can reasonably ask why the same holdout was reused four times.

**Recommendation: generate a fresh untouched procedural unseen-building bank before locking V5 code, and use it as the primary selection set.**

- Build **at least 6 new procedural buildings x 5 weather stations = 30 fresh scenarios** (prefer 6 buildings x 5 stations with at least 6 cold-tail scenarios down to `-30 C` to `-35 C`, plus a 6-scenario `NoFP` blind subset if time permits). Exclude every existing `data/raw/.../building_train_*`, `building_audit_*`, `data/generated/train_proc/*`, and `v2_stress/*` directory; lock the scenario manifest with SHA-256 before evaluating V5.
- Use the fresh bank for the **MAE and tail selection gates**. Report the old `conf-15 + audit-18` 33 scenarios only as a **secondary safety diagnostic** (secondary veto on `>5K`/worst `wK`, never used to select or tune V5 parameters). Disclose all prior holdout evaluations in the paper and pre-registration.
- If the fresh bank cannot be generated, hashed, and pre-registered by Dec 22, **do not run a 4th evaluation on the old holdout for selection**; downgrade V5 to a DEV-only diagnostic and take option B (lock `{V3, V2}` and go 100% paper).

### 3.3 Exact Pre-Registered Kill Gates (Zero Ambiguity, Zero Waiver)

**DEV gates (must pass ALL before any holdout touch; compare V5 vs V3_Anchor and V4_Clean_Full):**

| # | Gate | Threshold |
|---|---|---|
| D1 | `tune_15` mean MAE vs V3 | `<= -0.90%` (allow 0.20 pp giveback from V4's `-1.10%`) and `>= 13/15` wins |
| D2 | `nofp_6` mean MAE vs V3 | `<= -1.20%`, `>= 5/6` wins, `0.000% >5K`, `max wK <= 5.00 K` |
| D3 | `dev_29_all` mean MAE vs V3 | `<= -0.45%` and `>= 21/29` wins |
| D4 | DEV tail safety (all 35 = `dev-29 + nofp-6`) | On every scenario `gt5k_pct <= V3_gt5k_pct`; on `proc_shift/b2_fairbanks_m15k` `gt5k_pct <= 3.173%` and `wK <= 8.06 K`; on `nofp_6` `0.000% >5K`; no scenario `worst_k > V3_worst_k + 0.25 K` |
| D5 | Engineering | `pol_ms <= 5.0 ms`, unit/AST tests pass, V3 fallback bit-exact when V5 enabled flag is false, zero forbidden imports |
| D6 | Stop rule | Any DEV failure before Dec 22 23:59 UTC = **STOP V5 immediately, lock `{V3, V2}`, start paper** |

**Fresh holdout gates (run once on the locked fresh bank, N >= 30; compare V5 vs V3_Anchor):**

| # | Gate | Threshold |
|---|---|---|
| H1 | Pooled mean MAE | Improves by `>= 0.25%` vs V3 and wins `>= 22/30` scenarios |
| H2 | Extreme tail | `pct_occ_steps_gt5k == 0.000%` on all fresh scenarios |
| H3 | Cliff-aware peak excursion | On every fresh scenario `worst_k <= 5.00 K` AND `worst_k <= max(V3_worst_k, 3.50 K) + 0.25 K` |
| H4 | Per-scenario regression | No scenario regresses `> +0.50%` vs V3 |
| H5 | Latency / engineering | `pol_ms <= 5.0 ms`, full gateway parity bit-exact, AST clean |
| H6 | Old-33 safety diagnostic only | On `conf-15 + audit-18`, `gt5k_pct <= V3_gt5k_pct` on all 33 and `worst_k <= 5.00 K` (cannot select on MAE; veto only) |
| H7 | Decision / no waiver | Pass all -> submit V5 once and lock `{V5, V3}`; fail any -> lock `{V3, V2}` immediately. No post-holdout edits, no re-run, no gate amendment, no owner waiver |

---

## 4. Winning the `$15,000` OpenReview Paper Track (`Jan 15, 2027`)

### 4.1 The `#757` Elephant in the Room

**Realistic assessment:** a paper from a `#757 / 1,156` team (`0.01000`) will not win on leaderboard performance, and reviewers will notice the rank if the paper is framed as a normal competition solution. Top teams can combine stronger scores with reasonable writeups. Do not pretend otherwise.

**What can win:** a rigorous, reproducible **methodology / benchmark-audit / negative-results** paper that teaches the community something generalizable and actionable, with artifacts and honesty that top leaderboard teams usually do not have time to produce. Your owner profile (professional BEM modeler, 10 active BEM/occupancy/ML papers, TMLR reward-hacking-against-EnergyPlus paper, `OpenUBEM`) materially improves credibility if the work is executed cleanly. The winning angle is not "we are #757"; it is "we built an exact-parity, pre-registered falsification laboratory and discovered general failure modes of this benchmark that affect every leaderboard interpretation."

Specific differentiation that makes this paper rank #1-worthy:

1. **Exact-parity falsification discipline:** `0.000000%` NMBE and `max|Delta r_t| = 1.7e-8` over `69,120` steps (`tier1_summary.md:1-19`), then real-`sbsim` falsification of intuitively attractive mechanisms (occupied AHU PWM, mechanical TOU pre-cooling, high `T_hw`, neural/RL) with mechanisms and exact metrics.
2. **Lag-honest occupancy oracle and precision economics:** exact `lag=+1` occupancy / `lag=+2` temperature pulse discovery (`8.6x` SNR), the `D2` `-3.70%` omniscient oracle, and why `0.6/N_t` regret makes even sub-percent false-release rates catastrophic. This is a crisp, transferable lesson about occupancy sensors in building control.
3. **Accuracy-induced tail inversion:** exact physics fixes (`TsaEchoFix`, `FlowTret`) win `31/33` holdout scenarios (`-0.69%`) yet flip a latent V2/V3 1-step bang-bang knife-edge and turn `4.560 K` into `5.620 K` (`0.101% >5K`) on one scenario, causing strict pre-registered rejection. This is a novel, honest, mechanistic finding that almost no competition paper reports.
4. **Ethical benchmark-integrity audit:** transparent documentation of the ASHP `180 kW` unbilled-heat quirk with a guard-not-exploit policy, plus the leaderboard headroom paradox (`-3.7%` legal oracle vs `-18.6%` leaderboard gap). This is the "elephant" made constructive.
5. **Pre-registration and governance:** one-shot holdout, locked hashes, strict rejection of V4 instead of a waiver. This is rare in ML competitions and appealing to OpenReview methodology reviewers.

### 4.2 Critique of the Working Thesis

**Strongest parts:**

- (i) exact parity and (ii) real-sbsim falsification are bulletproof, quantitative, and reproducible.
- (iii) occupancy oracle + precision economics has a clean theoretical hook (`0.6/N_t` cliff) and strong measurements.
- (iv) accuracy-induced tail inversion is the most original finding: it is a specific, surprising, mechanism-level result with a trace (`step=298`) and factorial decomposition.

**Weakest parts:**

- **Leaderboard standing:** no positive full-controller win over V3 on holdout; V4 was rejected, `V3` remains `#757`, and tomography is unsolved. A reviewer may ask "so what controller do you recommend?" You need the paper's answer to be "diagnostic protocol and benchmark fixes", not "a better controller".
- **External validity:** most evidence is 8/16/29/33 scenarios from one local simulator snapshot, with only one true holdout cycle and now-precious holdout reuse. The ASHP quirk claim should be verified as Round 2 local-simulator behavior vs the actual competition backend (the local repo already has PR #2/#3; state the exact commit/snapshot).
- **Attribution of the leaderboard gap:** the paper cannot claim leaders exploit the ASHP bug without evidence. Keep it as a quantified "possible distortion / hypothesis" with an exact diagnostic measure, not an accusation.
- **V4 rejection as narrative risk:** without a successful V5 fix, the paper ends on a controller that was rejected; with a successful V5 fix, it becomes much stronger (diagnose -> fix -> fresh-holdout validate). This is another reason to run the time-boxed V5.
- **Unfinished planned pieces:** ASHRAE 62.1 min-OA ablation is not yet run; citations like `EDITH = 0.00947` / `Shieh & Fu = 0.00961` / `Rudra et al. = 0.00968` must be verified directly before submission (the plan already flags `arXiv:2611.35718` as `CHECK`).

### 4.3 Additional Experiments That Would Dramatically Elevate Impact (Cheap, DEV/GCE Only)

1. **Diagnostic ASHP `180 kW` counterfactual audit (highest impact for the elephant):** on `v2_ashp_atlanta` and `v2_ashp_fairbanks` (DEV, GCE), run a strictly diagnostic, non-submitted policy variant that intentionally requests high hot-water setpoint/reheat above `180 kW` to quantify exactly how much unbilled heat and score improvement the quirk allows (without recommending or shipping it, and without touching holdout). Report the kWh and reward delta next to V3/V4's incidental triggering (`755` steps / `8,619 kWh` unbilled). This converts a vague suspicion into a precise benchmark-integrity finding and lets reviewers judge whether the leaderboard gap is plausibly explained by quirks. Fence it as an audit with an explicit anti-exploit invariant.
2. **Fresh untouched procedural unseen-building bank + paired bootstrap uncertainty:** the same bank proposed for V5 (6+ new procedural constructions x 5 weather stations, cold-tail and `NoFP` subsets). Use it in the paper as a true unseen-building generalization test for `V3`, `V4`, and `V5` (if it passes), and report paired bootstrap 95% CIs on MAE and tail metrics across scenarios and stations. This fixes the biggest reviewer objection (small/ reused holdout) and simultaneously tests whether `accuracy-induced tail inversion` generalizes beyond one scenario.
3. **Supporting cheap analyses (do one or both if time):**
   - Component factorial of `TsaEchoFix`, `FlowTret`, `PrecondArrivalHold`, `EdgeDrain` across all 29 DEV scenarios, not just `b2_fairbanks_m15k`, to show how often accuracy fixes worsen tails. Existing Stage 4C has only three configs (`V3`, `PurePhysics`, `Clean_Full`); a full 5-config factorial is ~1-2 h on GCE for <$1.
   - Oracle precision-recall frontier figure from existing rollout logs/caches: plot score delta vs FPR/recall with the `0.6/N_t` break-even curve, showing why `99.5%` precision is not enough. Zero new simulation needed if telemetry logs exist.
   - ASHRAE 62.1 minimum-OA ablation on a small DEV subset: quantify the energy/carbon cost of the mandatory 30% outdoor-air floor (`rec <= 0.70`) and discuss the comfort/carbon tradeoff. Useful, but lower priority than (1) and (2).

### 4.4 Recommended Paper Structure & Schedule (`Dec 19 -> Jan 14`)

**Suggested title (sharper working thesis):** "Exact-Parity Falsification, Lag-Honest Oracles, and Accuracy-Induced Tail Inversion: Lessons from a Pre-Registered Smart Buildings Challenge Audit" (subtitle: benchmark audit, not leaderboard solution).

**Paper outline:**

1. **Introduction:** benchmark setup, leaderboard headroom paradox (`0.01000 -> 0.00814` vs legal oracle bounds), five contributions, explicit non-exploitation statement.
2. **Benchmark, reward, and pre-registered protocol:** 30-scenario hidden setup, reward equation including `>5 K` quadratic tail, data splits (`tune_15`, `train_proc_8`, `v2_stress_6`, `nofp_6`, fresh bank), locked hashes, no-waiver governance (including transparent V3 Gate-5 waiver history and V4 rejection).
3. **Exact-parity replay and simulator integrity audit:** parity table, ASHP billing cap vs uncapped reheat chain with exact source lines, occupancy normalization/lag quirk, diagnostic counterfactual size of the exploit distortion.
4. **What fails in real `sbsim`:** occupied AHU PWM (heating and cooling), mechanical TOU pre-cooling, high `T_hw`, start-late/neural/RL comparisons, with mechanisms (`35 C` headroom, slab sink, denominator dilution, COP loss).
5. **Lag-honest occupancy bounds and precision economics:** exact lag discovery, omniscient oracle `D2`, causal tomography failures (`R7`, `R7b`, `R11`), precision-recall frontier and `0.6/N_t` cliff.
6. **Accuracy-induced tail inversion:** V4 `31/33` wins vs one `>5 K` failure, factorial decomposition, exact `step=298` knife-edge mechanism, V5 fix design and result (pass: fresh holdout validation; fail: documented negative intervention).
7. **Blind-building transfer (`NoFP`):** V3 leak (`+10.41%` Atlanta in Wave 1 local), V4 recovery `-1.49%` / `0.000% >5K`, implications for hidden metadata.
8. **Recommendations for benchmark organizers:** fix ASHP billing saturation, publish parity reference implementations, require tail-aware metrics and blind-building splits, reward pre-registration/reproducibility.
9. **Limitations and conclusion.**
10. **Reproducibility appendix:** artifact hashes, commands, scenario manifests, compute costs, zero-holdout-contact attestation.

**Schedule (with existing Jan 1 and Jan 7 checkpoints):**

| Dates | Work |
|---|---|
| **Dec 19-22** | Hard-boxed V5: H1 implementation + H3 diagnostics on DEV; fresh bank generation/hash by Dec 21; DEV gates; one fresh holdout on Dec 22; stop at Dec 22 23:59 UTC. Also do not touch `conf-15`/`audit-18` for selection. |
| **Dec 23-27** | Paper switch 100%: run experiment (1) ASHP counterfactual audit and experiment (3) component factorial/precision curve on GCE/local; lock all tables/figures; write Methods and Results drafts. |
| **Dec 28-Jan 5** | Full draft writing; internal hostile review; verify every citation/DOI/leaderboard number directly; reproducibility package script; Jan 1 checkpoint. Ensure Kaggle Entry/Merger deadline Jan 3 is satisfied and team is valid. |
| **Jan 6-9** | Revisions, anonymous artifact cleanup, figure polish; Jan 7 checkpoint; independent IMP read of the paper draft. |
| **Jan 10-12** | Final paper freeze; Kaggle final 2-slot selection in UI before Jan 15 (lock `{V5,V3}` if V5 passed, else `{V3,V2}`); no code changes after freeze. |
| **Jan 13-14** | Submit to OpenReview with 24-48 h buffer (target Jan 13, not Jan 15); verify PDF/format/anonymity requirements. |

---

## 5. Top 3 Hidden Risks We Are Currently Underestimating

1. **Holdout reuse and adaptive-selection contamination (statistical + governance risk).**
   - **Evidence:** `conf-15 + audit-18` have now been evaluated for V2, V3 Stage 3E, and V4 Stage 4D; V4's failure scenario `building_train_1/fairbanks_1` is known; V3 already had an owner-approved Gate-5 waiver (`reports/v3_preregistration.md:109`). A V5 tested on the same 33 scenarios will be optimistically biased and vulnerable to reviewer criticism.
   - **Mitigation:** build and hash a fresh untouched 30+ scenario bank before V5 code freeze; use it for selection; keep old 33 only as a secondary safety veto; pre-register zero-waiver rules; disclose all prior evaluations and the V3 waiver in the paper. If the fresh bank is not ready by Dec 22, skip V5 selection and take B.

2. **Locked V3/V2 are not actually tail-safe on hidden data (technical + competition risk).**
   - **Evidence:** V3/V2 share the latent 1-step bang-bang shutoff bug (`ROOT_CAUSE.md:22`); on `building_train_1/fairbanks_1`, V3 worst occupied excursion is already `4.560 K` (only `0.44 K` below the quadratic cliff); on DEV `proc_shift/b2_fairbanks_m15k`, V3 already has `3.173% >5K` (`stage4c_summary.md:57`); on `nofp/building_train_2/fairbanks_2`, V3 has `0.673% >5K` and `wK 6.87 K` (`stage4c_summary.md:78`). The quadratic `(dev-5)^2` term is unbounded and a single extreme cold hidden scenario can dominate mean reward.
   - **Mitigation:** treat V5 as tail-risk insurance, not just a small MAE optimization; preserve V4's `NoFP` gain in V5; include cold-tail and `NoFP` scenarios in the fresh bank; keep `worst_k` gates tight; if V5 fails, document the residual risk and do not pretend V3 is proven safe.

3. **Paper overreach on the leaderboard gap / exploit narrative plus schedule slip (paper-track risk).**
   - **Evidence:** the gap `0.00814 vs 0.01000` is circumstantial; without a measured counterfactual the ASHP exploit claim is speculative, and accusing leaders would backfire with reviewers. Meanwhile 3 weeks is tight for experiments + writing + citation verification + OpenReview submission, and the working thesis currently has more negative results than positive validation until V5 resolves.
   - **Mitigation:** frame the paper as a constructive benchmark-integrity audit, not a leaderboard complaint; run the diagnostic ASHP counterfactual (experiment #1) and report it as an upper-bound distortion, not an accusation; keep all claims tied to exact file/log evidence; make the fresh-bank generalization test the centerpiece; freeze experiments by Jan 5 and submit OpenReview by Jan 13 with buffer.

---

**Final one-line recommendation:** Execute `A_TIMEBOXED_V5_THEN_PAPER`: implement only the principled H1 multi-step ON/OFF switch guard (H2 is currently inert/trap-like; H3 is diagnostic), validate on DEV then one locked fresh unseen-building holdout with zero waiver, stop by Dec 22 23:59 UTC, and spend Dec 23-Jan 14 maximizing the `$15,000` methodology/benchmark-audit paper with the ASHP counterfactual and fresh-bank generalization experiments.
