# Overall Supervision IMP Review — V1 → V7 (Claude Sonnet 5.5, repo-aware, read-only)

**Snapshot:** 2026-12-21 ~19:05 UTC · ~29 h to V7 stop (Dec 22 23:59) · Kaggle final + paper deadline Jan 15.

**Scope and limits of this review**
- Read-only. I touched no holdout trajectory, launched no jobs, and edited nothing except this file.
- Files I actually read:
  - `PROJECT_BOARD.md`: top block and gate table.
  - `tier1_summary.md` and `oracle_bound.md`.
  - The four holdout summaries (V3, V4, V5, V6).
  - `v7_preregistration.md`: gate sections.
  - `ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`: executive summary.
  - `stage7a_summary.md`, the GCE log tail, and targeted greps of `src/sb_ctrl_v7`, `sb_ctrl_v3` and `sb_ctrl_v4`.
- Not read: the timeline HTML, `observer_v7.py` internals, and the wave1/1b/1c reports. I did not re-derive their claims.
- `stage7a_summary.md` on disk is **R1** ("Selected winner: None"). The R2 run (`5d0a5de398e440c6`) is live, so I cannot verify any R2 number.
- Every "estimate" below is my judgment, not a measurement. The reasoning is shown so you can overrule it.

---

## 0. Headline verdicts (read this if nothing else)

1. **Your projected LB (`~0.0094–0.0095`) is the optimistic end.**
   - Your own history shrinks local gains by about 0.5–0.7× when they hit the public LB (§2.3).
   - A realistic V7 central estimate is **`~0.0096` (range `0.0093–0.0098`), roughly rank `#450–520`**, not `~#330`.
2. **The `0.000% > 5 K` gate is a Goodhart proxy.**
   - It is a property of "V3 on the banks V3 was tuned on", not of safe control.
   - V3 itself breaches `> 5 K` out-of-sample: **52 steps on `fresh_v6-24` and 576 on `fresh_v5-24`**.
   - V3's "zero" on pooled-33 is selection bias plus an accidental safety margin (the `305 K` echo bug). It is not a design property.
3. **The two-slot structure is under-used.**
   - Slot B holds V2 (`0.01013`), which is dominated by V3 and nearly perfectly correlated with it.
   - If the final score is the better of the two selected slots (standard Kaggle behavior, which you must confirm on the rules page), a risky-but-better V7 in Slot B has near-zero downside.
   - The `0.000%` rule is a paper-integrity commitment. It should not also drive a Kaggle hedge decision.
4. **Unported features:** all three are real but small, and none is worth touching V7 for. Treat them as paper ablations.
   - Estimated gains on V7: EdgeDrain `0.05–0.15%`, EoD coast `0.2–0.5%`, L5 holiday `0.1–0.3%`.
5. **Biggest remaining *legal* lever:** calibrated statistical empty-room release during `13:00–19:00` and `06:00–09:00`. Estimated `0.8–1.5%` on top of V7, concentrated in mild climates. Nothing else listed is above `~0.5%`.
6. **Write the tail-rule amendment (§2.4) before reading the 7A-R2 result and before any 7B task runs.** `fresh_v7-24` is one-shot, and a rule fixed afterwards is not credible.

---

## 1. End-to-end learning audit

### 1.1 What actually moved the needle (real `sbsim`)
| # | Discovery | Evidence | Verdict |
|---|---|---|---|
| 1 | **Rule-based → switched MPC with exact plant knowledge** (V1→V2→V3) | `-3.93%` then `-1.78%` local; `-1.84%` then `-1.28%` on the public LB | Real, but with diminishing returns |
| 2 | **Exact-parity surrogate** (`0.000000%` NMBE, `max abs dr = 1.7e-8`) | Tier-1 8/8 PASS | The enabler. It made oracle bounds and kill-gates cheap, and it is the paper's strongest asset |
| 3 | **Morning preconditioning is the main addressable window** (`5.5–32%` of MAE) | Self-tuned per-AHU lead, zero-floor pump and demand-following HWS gave V6's `-5.1%` / `-6.0%` | The biggest single jump in the arc |
| 4 | **Accuracy-induced tail inversion** | Fixing the `305 K` T_sa echo (V4) removed an accidental conservatism, and breaches appeared (`+62` and `+28` steps in the factorial) | Publishable; it explains why V4 and V5 failed |
| 5 | **Period-4 Nyquist limit cycle** from an unnormalised gain LMS, with an unphysical capacitance floor, and its Schur fix | Eigenvalue analysis plus a macOS-vs-GCE trace (`wK 8.6 K`) | Strong mechanistic result. It is invisible in aggregate MAE |
| 6 | **Falsified ideas** (PWM, mechanical pre-cool, per-zone tomography, polar freeze guard, hard ASHP cap) | Waterfall: all KILL, `+0.1%` to `+190%` | Valuable negative-results table |

### 1.2 Anti-patterns to stop repeating
- **Treating `pooled-33` as held out.**
  - It has been touched 5 times already (V3 through V6, per the 6B summary); 7B would be the 6th. It is a dev set now.
  - "57/57" is really *33 seen + 24 fresh*. The independent evidence is `24/24` on `fresh_v6-24`. That is still strong, but say it plainly.
- **One scenario drove three rejections.** `building_train_1/fairbanks_1` failed V4 (`5.62 K`), V5 (`5.73 K`) and V6 (`7.05 K`).
  - That is a canary for a structural fragility, not three unlucky draws.
  - V7 has never been run on it. 7B will be the first time, and it is one-shot.
- **Ignoring the free public-LB oracle.** Only 3 submissions were used out of a budget of 5 per day.
  - Two daily slots were available throughout. The LB is the only unseen evidence from the real test distribution.
  - It also revealed the shrinkage you are now missing (§2.3).
- **Clean-sheet rewrite without a feature-parity checklist** (V6/V7 dropped 3 features, §3). A one-page "feature ledger" per version would have caught this.
- **Version churn near the deadline.** V7 had R1 → R2 → an 18:08 extension → a 18:32 freeze in under 6 h, each step tuned on `dev_29`.
  - That is defensible only because the fresh bank is untouched. Stop here.

---

## 2. The `5 °C` gate — help or trap?

### 2.1 Why was the rule never "targeted earlier"?
- V1 had `0.21% > 5K` (`7.27 K`). V2's KKT and ADMM design happened to drive it to 0%.
- The `0.000%` threshold then became the reference because V3 achieved it on the banks it was tuned on.
- It was never derived from the metric. The metric already prices tail events through the quadratic term.
- A threshold set *after* observing what the incumbent achieves is Goodhart-prone by construction.

### 2.2 Was rejecting V6 right?
Under the pre-registration as written: **yes, correct procedurally.** On the substance: **it was the right call to block that *specific* V6, but for a different reason than the gate states.**

- **What the gate got right:** V6 contained a real, mechanistically proven bug (the Period-4 limit cycle). That cycle is *platform-dependent* (macOS vs Linux floating-point tie-breaks).
  - A bug whose size depends on the platform is unbounded in kind. You cannot reason about the hidden 30 from 57 local episodes.
  - Fixing it was correct, and V7 does fix it.
- **What the gate got wrong:** it labelled the symptom (`> 5 K` count) instead of the hazard (unstable closed loop).
- **Even in the failing scenarios V6 won on the real metric.** `fbx_jan10` had `35 > 5K` steps at `8.03 K` and *still* beat V3 by `-4.37%` MAE, because the quadratic penalty was already inside the MAE.
- **Cost of the rejection:** about `0.0004–0.0006` LB points (`~0.0100 → ~0.0096`), i.e. a rank gain of about `250`. No cash prize is affected (top 8 only).
  The cost is the credibility of the paper's headline result.

### 2.3 Calibrating the LB projection (this changes your expectations)
| Step | Local gain (pooled-33) | Public LB gain | Transfer ratio |
|---|---:|---:|---:|
| V1→V2 | `-3.93%` | `-1.84%` (`0.01032→0.01013`) | `0.47` |
| V2→V3 | `-1.77%` | `-1.28%` (`0.01013→0.01000`) | `0.72` |
| V1→V3 | `-5.63%` | `-3.10%` | `0.55` |

- V7 local gain is `~-4.5…-6%`. At ratio `0.55–0.72` that is `-2.5…-4.3%` on the LB, i.e. **`0.0096–0.0097`**.
- Only at ratio `1.0` do you get `0.0094–0.0095`.
- Counter-evidence: the published `OptSplitV4` claims LB `0.00916` (`-8.4%` vs V3) while our `dev_29` shows it only `-5.11%`. That is a ratio of `~1.6`.
  - This is a self-reported number and unverified.
  - If real, it means the hidden set weights mild-climate gains (where statistical release shines) more than our dev banks do.
- **Planning range: `0.0093–0.0098`, central `0.0096`.** Rank bands from your table: `Top 50% = 0.00973` (`~#578`), `Top 25% = 0.00927` (`~#289`). Central lands near `#450–520`.
- The gap from `0.0096` is `-6.6%` to `Top 10%`, `-11%` to `Top 1%`, and `-15%` to `#1`. No lever in §4 closes more than about 1.5% of that.

### 2.4 What if V7 wins 57/57 with `≤ 5` steps at `5.1 K` on `1/57`?
**Do not hold `0.000% > 5K` unconditionally. Replace it with a tail rule that measures cost, and amend it before 7B launches.**

| Option | Paper integrity | Expected Kaggle score |
|---|---|---|
| A. Hold zero-waiver, lock V3 | Highest | Gives up an expected `~2.5–4%` LB gain with probability ~`50–60%` (see below) |
| B. Waive after seeing results | Lowest (post-hoc, forking paths) | Highest |
| **C. Amend now, before any 7B tasks run, and publish the amendment** | **High (dated, pre-unblinding)** | **High** |

**Recommended amendment (C), to be written into the pre-registration with a timestamp before 7B starts:**
1. Keep the MAE gates `F1a`, `G1`–`G3`, `F1d`, `G6` unchanged.
2. Replace the count-based tail gates `F1b`/`G4`/`G5` with:
   - **Tail cost share:** quadratic-excess penalty (the part above the `5 K` linear extension) must be `≤ 1.0%` of each scenario's MAE, and no more than V3's share + `0.25 pp`.
   - **Hard cap:** `wK ≤ 5.5 K` on every scenario, and `≤ 10` steps `> 5 K` in total across all 57.
   - **Dominance:** `0` scenarios where V7 MAE is worse than V3 by more than `+1%`.
3. **Two-tier outcome (declared in advance):**
   - *Tier 1* (all original gates pass) → Slot A = V7, paper claim "passed zero-waiver gate".
   - *Tier 2* (only the tail gates fail, but the amended rule holds) → **Slot B = V7, Slot A = V3**. The paper reports it as "did not meet the original gate; submitted as hedge".
4. Disclose in the paper that the rule was amended **after the V6 result but before any V7 holdout step**.
   That is honest, and it is a legitimate use of a never-unblinded bank.

**My own odds for V7 passing all 10 zero-waiver gates: roughly `40–50%`.**
- Reasoning: V6 failed on 2 of 57 scenarios. V7's fix was verified only on DEV (where it was tuned). The pooled-33 run is the first test on `fairbanks_1`.
- That means roughly a coin flip that you end up locked on V3 *even if V7 is clearly better*. The amendment is worth its cost.

### 2.5 The low-cost action you are not taking
- **Probe V6 on the public LB today as a pure diagnostic.** It is frozen, a notebook tooling path exists (V4 notebook exists), and it uses 1 of 5 daily slots.
- It measures the real transfer ratio of the exact architecture family you are about to bet on.
- It does not touch any local holdout bank, so there is no leakage. The only risk is a tiny public-LB selection effect, which is negligible for one probe.
- It does deviate from the "no V6 submission" line in the pre-registration, so the owner must record a dated note that this is a measurement, not a selection.
- If the owner will not deviate, V7 in Slot B (§2.4) gets you the same information a day later, with less margin to react.

---

## 3. Unified preservation audit (the three unported features)

Code verification:
- `plant_solver_v7.py`: `cold_hw_idle_k = 313.5`, `warm_hw_idle_k = 310.0`, and the idle setpoint applies only after `heat_clock >= 24` (2 h after the last heat call).
- `lead_tuner_v7.py:306–311`: `eos_skip_steps = 1`, which releases only the last 5-min step.
- `sb_ctrl_v3/switched_mpc_v7.py` has `enable_l2_eod_coast` and `enable_l5_safe_holiday`, both defaulting to `False` (enabled by config). `sb_ctrl_v4/switched_mpc_v8.py` has `enable_boiler_drain` and `boiler_drain_hours = 2.0`.
- **The dossier calls the EoD coast "L1"; the code flag is `l2_eod_coast`.** Use one name in the paper.

| Feature | Verified gap in V7? | Realistic gain on top of V7 | Tail risk | Recommendation |
|---|---|---|---|---|
| **EdgeDrain** (afternoon tank drain to `310 K`) | **Partly.** V7 already drops to `310 K` in the warm regime, and in the cold regime to `313.5 K` after 2 h idle. The *proactive* drain while heat calls continue is absent | `0.05–0.15%` (V4's tier-1 win was `-0.07…-0.40%` on V3, mean `~-0.21%`, but V7's demand-following HWS captures part of that) | Low, but cold-regime tank drain can lengthen the next morning's recovery | **Do not touch now.** Paper ablation |
| **EoD coast-down (25–30 min)** | **Yes.** Only 1 step of 12 is skipped | `0.2–0.5%` (last 30 min is about 3.8% of the 13 h occupied window, and the occupied window is `62–93%` of MAE) | Low in warm, moderate in cold unless gated by outdoor temperature | **Do not touch now.** Best-ranked ablation |
| **L5 two-stage holiday standby** | **Yes.** V7 uses a binary confirmed-empty shutoff | `0.1–0.3%` (V3 stage 3B: `-0.37%`, `26/29`, but holidays are rare in the 30-day episodes) | **Highest.** Holiday plus cold is exactly the regime where V6 broke | **Do not touch now.** Test only with the V7 cold latch active |

Also acknowledge the larger omission: **multi-step trajectory optimisation** (V2 ADMM / V5 Bellman) was replaced by a 1-step shadow price and a heuristic ramp.
That bought a `~5%` gain through plant dispatch, but it caps how well thermal mass can be charged. It is a paper-level limitation, not a V7 change.

Summed realistic upside of all three: about `0.4–0.9%`, which is inside the LB transfer noise (§2.3). **Freeze V7.**

---

## 4. Energy-efficiency bottleneck map

### 4.1 Where the loss actually is
- `92–99.6%` of MAE is energy plus carbon.
- Occupied-hour energy (`06:00–19:00`) is `61.8–92.6%`.
- Morning preconditioning is `5.5–32.4%`. V6 already harvested most of this.
- Rooms are empty `38–40%` of `06–09` and `42–45%` of `13–19`. **Whole AHUs are empty only `0.8–2.9%`.**
  - That mismatch is the single most important structural fact in the dossier.
  - The savings sit at *zone* (VAV box / reheat) granularity, but the building count sensor is whole-building.

### 4.2 Gap decomposition (`0.0096` central → targets)
| Target | Needed vs V7 central | What can plausibly close it |
|---|---:|---|
| `OptSplitV4` `0.00916` | `-4.6%` | Statistical release (`~1–1.5%`), plus whatever drives its (unverified) LB transfer |
| `Top 10%` `0.00897` | `-6.6%` | Needs the above plus a new idea |
| `Top 1%` `0.00854` | `-11%` | Not reachable by listed levers |
| `#1` `0.00814` | `-15%` | Not explained by anything in the dossier. Check whether leaders use a regime we haven't modeled (see (c) below) |

### 4.3 (a) Strictly legal, unfalsified levers (ranked)
| Rank | Lever | Realistic gain on V7 | Why |
|---|---|---:|---|
| 1 | **Calibrated statistical empty-room release** (Poisson-binomial from the building count; release a zone only when P(empty) ≥ a conservative threshold; release reheat/min-flow, not the comfort band outright) | **0.8–1.5%** (`+1.86 pp` on mild; `~0.8%` on `dev_29`; omniscient bound `-3.7%` PM-only) | Attacks the largest bucket (`13–19`, `06–09`). Distinct from the falsified tomography: it needs no new sensing, and the `0.6/N_t` cliff is handled by a posterior threshold, not a point guess |
| 2 | **EoD coast-down with outdoor-temperature gating** | `0.2–0.5%` | Section 3 |
| 3 | **Per-zone (not per-AHU) preheat lead using slab state** | `0.3–0.8%` on cold/mild (`~25–30%` of MAE in cold is preconditioning) | The lead is per-AHU today; zones differ in slab mass |
| 4 | **Afternoon tank drain / pump floor refinements** | `0.05–0.2%` | Section 3. Small, boiler scenarios only |
| 5 | **Discharge-temp and `C_kink` fine optimisation on the cooling side** | `0.1–0.3%` (I have no direct data; this is a guess) | `T_dis < 305 K` is `31–52%` of steps in cold scenarios, a non-trivial share |

The sum is about `1.5–3%` if all land with no interaction loss. Do not claim more.

### 4.4 (b) Hard physical floors (do not chase)
`200 Pa` minimum pressure, `70%` max recirculation, `10%` minimum damper, `35 °C` max discharge, no AHU heating coil, the `5 W/(m²·K)` slab sink, and fixed air capacitance. Hot scenarios sit on these floors already (V6b vs V3 on hot is `-2.3%`).
The falsified list (PWM, mechanical pre-cool, tomography) is closed unless new physics appears.

### 4.5 (c) Simulator-quirk / non-generalizable artifacts — **needs your attention**
- Tier-1 census shows V3 running **`814` ASHP steps above `180 kW`** over the two ASHP scenarios (`755` steps up to `722 kW` on `v2_ashp_fairbanks`). The oracle waterfall removes this ("hygiene") and the ASHP scenarios regress **`+19%` and `+190%`**.
- So a large part of the ASHP gain, in V3 and possibly in V6/V7 (`-13.4%`, `-8.2%` on ASHP), may come from operating in the unbilled-heat region.
- I am **not** recommending exploiting it. This is a flag for scientific honesty:
  1. Report ASHP `> 180 kW` step counts for V3 vs V7 in the paper, per scenario.
  2. Run a "capped at 165 kW" ablation on V7 and report the MAE gap separately.
  3. State the ASHP result as "includes/excludes the unbilled region".
- If the organisers patch the simulator, or if the hidden test has more ASHP buildings than your dev set, this is your largest *uncontrolled* LB risk. It is also the paper's largest reviewer-attack surface.

### 4.6 Direct answer to "what subsystem or time window to attack next?"
**Occupied-hour zone reheat and airflow in the `13:00–19:00` window** (then `06:00–09:00`), in heating-dominated and mild climates. It is the largest energy bucket, the largest verified oracle headroom, and it needs only a calibrated posterior, not new sensing. Nothing else in the dossier is above `~0.5%`.

---

## 5. Strategic roadmap

### 5.1 Next 29 hours (timestamps are targets, not promises)
The 7A-R2 run of 70 episodes should finish in roughly 1 h on the same GCE class that ran 105 episodes in `~49 min`. Expect a result by about `20:30–21:30 UTC` today.

**Preflight, do in parallel now (no new compute):**
- Dated tail-rule amendment (§2.4), committed *before* 7A-R2 is read, so the rule cannot be accused of being chosen after the results.
- Dry-run packaging of the offline notebook and gateway parity (`8,641` steps) on the already-frozen hash (`5d0a5de398e440c6`).
- Confirm Kaggle final-selection rule (best of 2 slots?) on the competition rules page.

**Decision tree:**
```
7A-R2 result
├── D1–D7 all pass  → freeze hash, SHA-lock, launch 7B tonight (not tomorrow)
│     ├── 7B all 10 gates pass        → submit; Slot A = V7, Slot B = V3. Paper claim: passed zero-waiver.
│     ├── 7B passes MAE gates, fails
│     │   only tail gates but passes
│     │   amended rule (Tier 2)       → Slot A = V3, Slot B = V7. Paper: reported as hedge.
│     └── 7B fails MAE gates OR
│         amended rule too             → lock {V3, V2}. No V8. Go to the paper.
├── 7A-R2 fails ONE D-gate narrowly → the pre-registered single-factor fix is spent. Do not iterate again.
│                                      Lock {V3, V2}; V7-R2 becomes the paper's "stability" case study.
└── 7A-R2 fails broadly             → same as above.
```
- **Time budget:** 7B (`81` tasks, `≤ 29/32` CPUs) plus packaging and the Kaggle notebook run needs about `4–6 h` end to end.
  The latest safe 7B launch is about `Dec 22 12:00 UTC`. Launching tonight gives a margin of more than 20 hours.
- **One-shot hygiene:** run V7 and V3 side by side in the same array (as pre-registered). Do not re-run any task, and do not inspect partial results before all `81` finish.

### 5.2 Should the Dec 22 freeze be questioned?
- The stop is **self-imposed** (Kaggle itself closes Jan 15). It is correct for paper time, but you are trading roughly `1–2%` of possible LB (§4.3) for it.
- Compromise: after Dec 22, run *only* DEV ablations of the §3/§4 levers. They double as paper ablations and as V8 candidates at zero marginal cost.
- A V8 submission would need a fresh bank (`fresh_v8`), so it is likely not worth the time. Decide this on **Dec 28**, not now.

### 5.3 Framing the Round 2 paper
**Thesis:** *Why accurate models make controllers less safe, and how to certify the loop.*
- **Contribution 1:** an exact-parity surrogate (`0.000000%` NMBE) used for oracle bounds, waterfalls and cheap kill-gates.
- **Contribution 2:** accuracy-induced tail inversion (the `305 K` echo story).
- **Contribution 3:** a Period-4 Nyquist limit cycle, with a Schur-bound fix and cross-platform evidence.
- **Contribution 4:** a falsification catalogue with mechanisms (PWM, tomography, pre-cool, polar guard).
- **Contribution 5:** honest generalisation accounting: local vs fresh vs public LB, and the transfer ratio.

**Top figures and tables to generate after Dec 22:**
1. **Transfer-shrinkage plot:** per version, local gain vs fresh-bank gain vs LB gain (V1, V2, V3, V6 probe, V7). This is your most original methodological figure, and §2.3 already has the first three points.
2. **Limit-cycle figure:** eigenvalue locus vs gain-ratio `K` with the macOS vs Linux trace overlaid, before and after Schur bounds.
3. **Loss census waterfall:** stacked bars by climate × time window × energy/carbon/comfort, with the oracle bounds as annotations.
4. **Falsification table:** idea, mechanism, measured regression, pre-registered gate verdict.
5. **Gate-stringency Pareto** (the point of §2): MAE benefit vs tail cost under different gate rules, showing where the zero-waiver rule sits.

*Caveat:* I do not know the Round 2 judging criteria. A rigorous negative-results plus methodology paper is a differentiated bet, but I cannot promise a prize slot among ~160 peers.

---

## 6. Top 3 blind spots

1. **Overconfidence in the LB projection and in the independence of the local banks.**
   - Pooled-33 is not held out, and the shrinkage is already in your own LB history (§2.3).
   - *Fix:* adopt `0.0096 ± 0.0003` as the working estimate. Probe the public LB with V6 now, or with V7 in Slot B. Put the transfer ratio in the paper.
2. **The tail gate measures the wrong thing, and Slot B is wasted.**
   - V3 itself fails the same rule out-of-sample (`52` and `576` steps), and the metric already prices tails.
   - *Fix:* the dated amendment in §2.4, plus V7 or V6 in Slot B instead of V2.
3. **The ASHP `> 180 kW` unbilled region may carry part of your ASHP gains** (§4.5).
   - This is both an LB risk and a reviewer risk.
   - *Fix:* per-scenario `> 180 kW` step counts, a capped ablation, and an explicit statement in the paper. Never exploit it deliberately.

*Smaller items:*
- `fairbanks_1` is a recurring canary: add a dedicated pre-7B DEV analogue before the one-shot run.
- Kaggle runs on Linux while you develop on macOS. Your cross-platform check (6-digit jitter parity) is good, but the 7B run on Speed (Linux) should be bit-compared against a Kaggle-environment run of the packaged notebook, not just local.
