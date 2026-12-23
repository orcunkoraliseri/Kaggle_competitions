# Overall Supervision IMP Review — V1 → V7 (Claude Opus 5.5)

- **Date:** 2026-12-21 ~19:30 UTC (Stage 7A-R2 `5d0a5de398e440c6` running; `reports/v7_stage7a_r2/` still empty).
- **Mode:** Repo-aware, read-only. No holdout trajectory, no SSH/SLURM/GCE, no edits to `src/`, `scripts/`, `reports/`, `submissions/`, `Prompt/`, `PROJECT_BOARD.md`, `data/raw/`.
- **Evidence read:** `reports/holdout/{v3_stage3e,v4_stage4d,v5_stage5b,v6_stage6b}/summary.md`, `reports/v4_stage4a/{tier1_summary,oracle_bound}.md`, `reports/v4_coldtail_diag/ROOT_CAUSE.md`, `reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`, `reports/v7_stage7a/stage7a_summary.md`, `reports/v7_preregistration.md` §2–4, `PROJECT_BOARD.md` (lifecycle table + waiver lines), and `src/sb_ctrl_v7/{plant_solver_v7,lead_tuner_v7}.py` at the cited lines.

---

## 0. Executive Verdict (read this if nothing else)

1. **The `5 K` gate did its job as a bug detector and failed as a submission rule.** V6's Period-4 limit cycle was a real defect, so finding it was valuable. But the gate was applied to Slot A as if it were the only submission. Locked V3 already insures the downside, and Slot B holds V2, which V3 strictly dominates. **The likely cost was ~0.0003–0.0005 LB (about 150–300 ranks).**
2. **The reward itself does not punish `5–10 K` more than linear.** Taking the dossier's reading of the reward code at face value (slope drops to 0 at 5 K and recovers to 0.20 /K at 7.5 K), the `>5 K` region is *cheaper* per Kelvin than the linear region until ~10 K. A zero-tolerance `0.000% > 5 K` per-scenario rule optimizes a minimax objective that Kaggle does not score.
3. **Projected LB numbers are optimistic.** Historical holdout-to-LB transfer was only **0.47× (V1→V2)** and **0.72× (V2→V3)**. A `−5%` pooled-33 gain therefore maps to about **0.0096–0.0098**, not 0.0094–0.0095.
4. **The single biggest legal energy lever is still untouched: soft, probability-weighted empty-room setback during occupied hours in mild and hot climates.** That is where OptSplitV4 beats you, and where ~40% of zone-hours are empty.
5. **Paper > leaderboard in expected value.** A medal needs ≤ 0.00897 (−10.3% vs V3). That is not reachable with V7 alone. The Round 2 paper with the falsification + stability + governance story is the higher-EV prize.
6. **Action before Stage 7B launches (fresh_v7-24 still at 0 steps):** file a *dated* amendment to the **promotion rule only** (not the gates): put V3 in Slot B, replacing V2, and add a bounded-tail Tier-2 rule (details in §2.3). This preserves pre-registration integrity because it happens before unblinding.

---

## 1. End-to-End Learning Audit (V1 → V7)

### 1.1 The five discoveries that actually moved the needle

| # | Discovery | Evidence on disk | Why it matters |
|---|---|---|---|
| 1 | **Exact simulator parity turns opinions into falsifiable experiments.** | `tier1_summary.md`: max `|Δr| = 1.7e-8`, NMBE `0.000000%` on 8/8. | It killed PWM, TOU pre-cool, high `T_dis`, causal departure and tomography cheaply, and it is the backbone of the paper's credibility. |
| 2 | **The loss is energy, and the morning is the controllable slice.** | Energy+carbon 92.1–99.6%; `U_pre` 5.5–32.4% of MAE (V3 census). | V6's `−5%` jump came almost entirely from self-tuning per-AHU lead + zero-floor pump + demand-following HWS, i.e., the morning window. |
| 3 | **Accuracy-induced tail inversion.** | `v4_coldtail_diag/ROOT_CAUSE.md`: correct `FlowTret` flipped a 1-step ON/OFF knife-edge (`+0.000009 → +0.000134`), giving `+62` `>5K` steps. | V3's comfort safety came partly from a *model bias*, not from design. Myopic controllers can depend on hidden bias as their safety margin. This is a strong paper result. |
| 4 | **Closed-loop stability beats model fit.** | `v7_diag/ROOT_CAUSE...md`: unnormalized LMS (`400 W` denominator) + loose `0.35·g0` floor → `K = 2.4 > K_crit = 1.341`, Period-3.6–4.0 limit cycle, platform-dependent. | Adaptive estimators need projection onto a Schur-stable set. This explains why V6 failed on one OS and not another. |
| 5 | **The clean-sheet rewrite delivered ~7× what incremental polishing did.** | V4/V5 pooled `−0.69% / −0.72%` vs V6 `−5.01%`. | Two engineering days on V4/V5 bought about one-seventh of the V6 gain. |

Runner-up: **statistical (soft) occupancy release works where deterministic per-zone inference fails.** R7/R7b tomography reached 99% heating precision and still regressed (`0.6/N_t` amplifies every false release). OptSplitV4's Poisson-binomial release is responsible for 100% of its mild-climate advantage over V6b.

### 1.2 Anti-patterns not to repeat

1. **A single-episode veto.** `building_train_1/fairbanks_1` (V3 = `4.56 K`, 0.44 K from the line) killed **V4, V5 and V6** through G4/G5. A gate that one knife-edge episode decides is a coin flip on that episode, not a safety test.
2. **Over-used "holdout".** `conf-15 + audit-18` reaches its **6th touch** in 7B. Trajectories were never inspected, but every design since V4 was shaped by knowing *which* scenario fails. The longitudinal bank is now a dev bank with extra steps. Only the `fresh_*` banks are clean.
3. **Asymmetric governance.** V3 tripped its literal Gate 5 (`dWK +0.675 K`; `holdout/v3_stage3e/summary.md` says `FAIL`) and was **submitted under an owner waiver**. V6 then won 57/57 and got zero waivers. Either rule can be defended. Applying both, in that order, cannot.
4. **Two versions of local polishing on an architecture with a known structural flaw.** The V4 root-cause report itself said the flaw was myopic 1-step switching and recommended "weigh effort vs a larger clean-sheet upgrade". V5 still went surgical first.
5. **The safety fix paid with energy.** V7 R1 gave back **1.1 pp on dev_29** (`−4.00%` vs V6b `−5.09%`) and **2.1 pp on nofp_6** (`−3.00%` vs `−5.12%`). R2 recovers part of this. Gate-driven tuning slides toward over-heating.
6. **Gate precision beyond measurement noise.** V7 R1 missed D3 on dev_29 by **0.003 pp** (`−3.997%` vs `−4.00%`). Thresholds tighter than run-to-run and platform noise produce random verdicts.
7. **Review overhead.** 5–7 external LLM reviews per stage, with ~25 KB prompts each, consumed hours that the 29-hour windows could not spare. The reviews also converged on "zero waivers" without anyone checking the portfolio (two-slot) mechanics. Consensus is not the same as scrutiny.

---

## 2. The `5 °C` Gate Dilemma — Did the Rule Help or Trap You?

### 2.1 What the metric actually charges for a `>5 K` excursion

Kaggle scores the **mean over 30 scenarios of |mean reward|**. There is no disqualification at 5 K. The comfort term's shape, per the dossier's reading of `base_setpoint_energy_carbon_reward.py:109-116`:

- Below 5 K: linear, slope 0.20 /K.
- At 5 K: slope drops to 0, then grows as `2w(d−5)`. It reaches 0.20 /K at 7.5 K, which implies `w ≈ 0.04 /K²`.
- Penalty beyond 5 K ≈ `P(5) + 0.04·(d−5)²`, compared with `P(5) + 0.20·(d−5)` if the line had continued.

| Excursion `d` | Quadratic extra | Linear-continuation extra | Verdict |
|---|---:|---:|---|
| 5.1 K | 0.0004 | 0.020 | **50× cheaper than linear** |
| 7.05 K (V6 `fairbanks_1`) | 0.168 | 0.410 | cheaper |
| 8.03 K (V6 `fbx_jan10`) | 0.367 | 0.606 | cheaper |
| 10.0 K | 1.00 | 1.00 | break-even |
| 13.0 K | 2.56 | 1.60 | the true hazard starts here |

> **Verify before citing:** this table is derived from the dossier's description, not from a fresh read of the reward file. If the linear term continues past 5 K (no slope drop), every row gets the linear extra *plus* the quadratic term, and the conclusion softens but does not reverse at these magnitudes.

**Empirical confirmation that the cliff was already priced in:** V6's two failing scenarios still **won on MAE**: `fbx_jan10` `−4.37%` and `fairbanks_1` `−5.06%`. The tail cost on the worst one was at most about **1.65 pp** of that scenario's MAE (bank average `−6.02%` minus `−4.37%`).

### 2.2 Verdict on V6

- **As a bug alarm: right.** An afternoon Period-4 oscillation reaching `8.60 K` with `±39 kW` load swings is a real defect. Finding and fixing it (V7 Pillar 1) is scientifically valuable. Shipping V6 *as the only* controller would have been reckless.
- **As a Slot A veto: wrong, given the portfolio.** Assuming the standard Kaggle rule that the better of your 2 selected submissions counts (**confirm this on the competition rules page**), V6 in Slot A with V3 in Slot B has a downside of **zero** relative to today, and an upside of ~0.0003–0.0005 LB.
- **Even with a single slot, V6 had positive expected value.** A `−5%` mean gain over 30 scenarios is worth 1.5 scenario-equivalents. One hidden scenario would have to regress by **>150%** to erase it. The worst of 57 observed V6 scenarios still *improved* 4.4%.
- **Why you didn't "target the threshold directly earlier":** you did target it, through V5's cliff barrier and V7's `C^0` floor and latch. The real mismatch is that the gate measures a *per-scenario maximum* (minimax), while the reward and Kaggle measure a *mean*. No controller tuning can make those two objectives coincide. Only the decision rule can reconcile them.

### 2.3 The V7 hypothetical (57/57, −5%, ≤5 steps at 5.1 K on 1/57)

Under the current rule this **fails** F1b or G4, and you would lock V3/V2. Per the table above, those 5 steps cost ≈ 5 × 0.0004 in raw penalty units before occupancy weighting. That is noise. Rejecting on it would be indefensible to any reviewer who reads the reward function.

**Recommendation: keep the gates as reported endpoints and amend the promotion rule now.** The amendment must be dated, added to `v7_preregistration.md` by the owner, and filed **before any fresh_v7-24 step runs**:

- **Tier 1 (unchanged):** all 10 gates pass → `{V7, V3}`.
- **Tier 2 (new, bounded-tail hedge):** F1a, F1d, G1, G2, G3, G6 pass, **and** all of the following hold → `{V7, V3}` (V3 replaces V2 in Slot B):
  - Zero persistent limit cycles (the D2 detector) on every scenario.
  - Max `wK ≤ 6.0 K` on all 57 (well inside the region where the reward is cheaper than linear).
  - Total `>5K` steps per bank ≤ V3's total on that bank.
  - No scenario regresses MAE by more than `+2%` vs V3.
- **Otherwise:** `{V3, V2}`, as today.
- **Paper wording:** "V7 passed N/10 pre-registered safety endpoints; it was promoted under the pre-declared Tier-2 hedge rule (filed `<timestamp>`, before unblinding), with V3 retained as insurance."

This is a fully honest pre-registration. What would damage integrity is changing the rule *after* seeing 7B. Changing it *before* 7B, with a written rationale, is standard practice (the SAP amendments used in clinical trials). The reason to do it at all is that the current rule bans a decision that has zero downside for the score.

> **If the owner keeps zero-waiver anyway:** at minimum, swap Slot B from V2 to V3 now and treat Slot A as V7-if-pass. V2 is strictly dominated (LB 0.01013 vs 0.01000) and highly correlated with V3, so it hedges nothing.

---

## 3. Unified Preservation Audit — Should Anything Be Recovered?

**Code verification (confirmed in source):**
- `plant_solver_v7.py:139` sets `cold_hw_idle_k = 313.5`.
- `plant_solver_v7.py:600-611` holds the active setpoint until `heat_clock ≥ 24`, then drops to idle. There is no afternoon drain.
- `lead_tuner_v7.py:301-311`: a confirmed-empty building switches straight to `all_off`, and `eos_skip_steps` skips only the final step.
- `lead_tuner_v7.py:414-420`: a single linear ramp, with no multi-step trajectory.

All three gaps described in the dossier are real.

> **Number correction:** the dossier says `EdgeDrain` won the 6 boiler scenarios by `−0.21%..−0.45%`. On disk (`oracle_bound.md`, rung `L1a_Hygiene_TankDrain`), the boiler deltas are **`−0.07%..−0.40%`** (mean ≈ `−0.21%`). That rung also bundled the ASHP hygiene changes (`+19%` / `+190%` on the ASHP scenarios). Cite the on-disk range.

| Feature | Realistic gain on top of V7 | Tail risk | Recommendation |
|---|---|---|---|
| **EdgeDrain + `cold_hw_idle_k → 310 K`** | `−0.05..−0.20%` on boiler scenarios (V7's demand-following HWS already captures part of the V3 effect), so ~`−0.1%` overall | Low. Gate it to `t_out_mean > 263 K` and no heat call for 60 min. | **Do NOT touch V7 now.** First post-cutoff paper ablation; safest V8 add. |
| **V3 25–30 min EoD coast-down (L1)** | `−0.1..−0.3%` (mostly mild and hot climates) | Low–medium. In Arctic buildings, 30 min without air can drop room air 1–3 K before 19:00. Gate it with `cold_gate`. | **Do NOT touch now.** Paper ablation. |
| **V3 two-stage holiday standby (L5)** | `0..−0.2%` beyond V7's binary shutoff. It was worth `−0.37%` on V3 only because the dev episodes contain holidays. | Medium. The return-from-holiday morning is the same cold-start bug class as Day 0. | **Do NOT touch now.** Only worth testing if the hidden-test calendar is known to include holidays. |
| **True multi-step horizon (ADMM / Bellman)** | Potentially the largest (`−0.5..−1.0%`) through optimal slab charging and optimal start | High. It is a new solver and needs a new stability proof. | Paper "future work" only. |

---

## 4. Energy Bottleneck Map — Where Are the Real Remaining Gains?

### 4.1 First, recalibrate where you actually stand

| Transition | pooled-33 gain | Kaggle LB gain | Transfer ratio |
|---|---:|---:|---:|
| V1 → V2 | `−3.93%` | `−1.84%` | **0.47** |
| V2 → V3 | `−1.78%` | `−1.28%` | **0.72** |

- **Realistic V6/V7 LB:** applying a 0.5–0.75 transfer ratio to a `−4..−5%` holdout gain gives **≈ 0.0096–0.0098**. That is around the top-50% line (0.00973), not top-25%.
- **The OptSplitV4 paradox:** it scored only `−5.11%` on dev_29 (the same as V6b) but claims LB 0.00916 (`−8.4%` vs V3). Two readings, both important:
  - **(a)** The hidden test is weighted more toward mild climates and occupancy than your cold/stress-heavy dev_29 (12 cold boiler + 6 stress + 6 proc-shift Fairbanks).
  - **(b)** The claimed LB comes from a different kernel version than the one you benchmarked.
  - Either way, **your dev banks under-weight exactly the lever you are missing.**

### 4.2 Ranking of levers

**(a) Legal, unfalsified levers, ranked:**

| Rank | Lever | Realistic LB gain | Why legal and why untried |
|---|---|---|---|
| 1 | **Soft probabilistic empty-zone setback (occupied hours, mild and hot climates).** Widen zone `z`'s band by `Δ ≤ 1.5–2 K` in proportion to `P(empty_z)`, so that expected energy saved exceeds `(1 − P)·0.6/N_t`-weighted linear comfort cost. | **`−1.0..−2.0%`** (mild group: OptSplit's release alone is worth ~2.2 pp; ~40% of zone-hours 06–09 and 13–19 are empty) | Your R7 tomography failed because it was a *hard* per-zone classifier. A *bounded soft* setback caps the downside linearly: with `Δ ≤ 2 K`, it can never reach the 5 K region. Uses only `NUM_OCCUPANTS` and clock priors. No simulator quirk is involved. |
| 2 | **Recover V7's safety tax.** Make the cold floor and latch fire only in genuinely deep-cold regimes, scaled per scenario, as R2 started doing. | `−0.5..−1.0%` (V7 R1 lost 1.1 pp vs V6b) | Already in progress. Do the rest post-cutoff. |
| 3 | **Optimal start with slab state (receding-horizon morning).** | `−0.5..−1.0%` (`U_pre` was 5.5–32% of MAE; V6 harvested part of it) | Needs a multi-step model; paper/V8. |
| 4 | **Afternoon HW tank drain + 310 K idle + EoD coast-down** | `−0.2..−0.4%` combined | Low risk; see §3. |
| 5 | **Supply-air temperature (`C_kink`) optimization in heating** | `−0.1..−0.3%` | The census shows 31–52% of steps at `T_dis < 305 K` and a `C_kink` share of 3.7–14.9% in cold and mild climates. |

**(b) Hard physical floors (do not chase):**
- The ventilation fan at the `200 Pa` static-pressure floor.
- Conditioning the `30%` minimum outdoor air: this is the bulk of Singapore and Phoenix occupied energy (86–93% of their MAE).
- The `35 °C` discharge cap.
- Reheat-only heating, because the AHU has no heating coil.
- Hot climates are pinned at the floors. Expect at most `−0.5 pp` more there, all of it from occupancy release.

**(c) Quirks and non-generalizable artifacts (never use):**
- ASHP heat above 180 kW being unbilled.
- The fixed occupancy seed `RandomState(17321)`.
- The `305 K` supply-air sensor echo.
- TOU denominator effects.

**What the leaders likely have that you don't:** the gap from about 0.0097 down to #1's 0.00814 is roughly 16%. That size of gap almost certainly means aggressive occupancy release combined with some exploitation of the quirks. Do not chase it.

### 4.3 Direct answer to the owner

> **Attack occupied-hour conditioning of empty rooms in mild and shoulder climates (06:00–09:00 and 13:00–19:00).** This is the largest addressable, legal, unexploited energy slice. Occupied-hour energy is 62–93% of total MAE, ~40% of rooms are empty in those windows, and it is the only lever where a public baseline still beats you. Second target: the cold-climate morning preheat window, recovering V7's safety tax through optimal start.

---

## 5. Strategic Supervision Roadmap

### 5.1 Decision tree for the next ~29 hours

```mermaid
flowchart TD
    A["Now, before 7B: confirm Kaggle best-of-2 rule; owner files dated promotion-rule amendment (or explicitly declines); set Slot B to V3"] --> B{"7A-R2 D1-D7"}
    B -->|"All pass"| C["Launch 7B by Dec 22 12:00 UTC, 81 tasks, cap 29/32 CPUs"]
    B -->|"Any fail"| L["Lock V3 + Slot B; pivot to paper Dec 22"]
    C --> D{"7B result"}
    D -->|"All 10 gates pass"| E["Package, gateway parity, submit V7. Final: V7 + V3"]
    D -->|"Only tail gates fail, Tier-2 criteria met"| F{"Amendment filed before 7B?"}
    F -->|"Yes"| E
    F -->|"No"| L
    D -->|"MAE gates F1a or G1-G3 fail"| L
```

- **Hard timing:** start 7B no later than **Dec 22 12:00 UTC**. That leaves ~12 h for packaging, the 8,641-step gateway parity checks on Boiler and ASHP, and one Kaggle submission.
- **No new code after the 7A-R2 freeze.** No V7 R3, whatever 7A-R2 shows.
- **The Kaggle window is open until Jan 15, not Dec 22.** The Dec 22 stop is self-imposed. Keep it for V7. Section 5.3 covers a time-boxed exception for one V8.

### 5.2 Paper framing for the Round 2 track (Dec 23 – Jan 14)

**Working title:** *"Exact-Parity Physics MPC for Building HVAC: Accuracy-Induced Tail Inversion, Adaptive-Observer Limit Cycles, and What Pre-Registered Safety Gates Cost."*

**Core contributions:**
1. Exact-parity simulator replay as a falsification instrument: 5+ plausible levers killed, with numbers.
2. Accuracy-induced tail inversion: better models made the tail worse in a myopic controller.
3. A Schur-stability analysis of delay-compensated adaptive observers, with platform-dependent Period-4 limit cycles and the fix.
4. An energy bottleneck census showing that 92–99.6% of the loss is energy, split by time window and by subsystem.
5. The honest governance lesson: three controllers rejected on a minimax safety rule versus a mean objective, and what that cost. Reviewers rarely see this, and it is your most original contribution.

**The 3 highest-impact figures and tables to generate after Dec 22 (DEV and already-run banks only):**
1. **Figure 1 — Safety–efficiency Pareto plot across V3, V4, V5, V6, V7 R1, V7 R2 and OptSplit.** x = MAE change vs V3; y = worst-case `wK` and total `>5K` steps. Show the 57 holdout scenarios as points, with the reward-shape curve from §2.1 as an inset. This one figure tells the whole gate story.
2. **Figure 2 — Mechanism panel, two parts:**
   - (a) The 1-step ON/OFF knife-edge versus model bias (V3 AreaTret vs V4 FlowTret cost gap).
   - (b) The `K_crit` stability map over `(γ_d, ĝ/g_true)`, with the V6 trajectory crossing into instability and V7's projected bounds.
3. **Table 1 — Loss decomposition and lever ledger:**
   - Census shares: occupied energy, `U_pre`, tank waste, empty-room share.
   - Every lever tested, with its result: worked, falsified, or quirk (never used).
   - Post-cutoff ablations of EdgeDrain, coast-down, L5 and soft release on DEV.

**Mandatory integrity disclosure:** see blind spot 3 (ASHP heat above 180 kW).

### 5.3 Optional, time-boxed V8 (only if the owner wants the leaderboard and the paper together)

- **Window:** Dec 27 – Jan 8.
- **Scope:** a single lever, soft empty-zone setback on top of the final V7 (or V6b-stable), evaluated on DEV plus a **newly locked, mild-weighted fresh bank**.
- **Value either way:** it doubles as the paper's ablation, so the time is not wasted even if the result is never submitted.
- **Gate it with the Tier-2 logic from §2.3, not with zero-tolerance.**

---

## 6. Top 3 Blind Spots

1. **Portfolio blindness: you gated a single slot as if it were the whole portfolio.**
   - The two-submission mechanic makes a V3-insured Slot A nearly risk-free.
   - V2 in Slot B is dead weight (dominated and correlated with V3).
   - "Zero V8" plus a Dec 22 stop ignores 24 remaining days of Kaggle eligibility.
   - **Fix:** confirm the final-scoring rule; put V3 in Slot B; file the promotion amendment from §2.3 before 7B.
2. **Evaluation-bank bias and decay.**
   - dev_29 and the longitudinal bank are cold/stress-heavy. Transfer ratios of 0.47–0.72 and the OptSplit paradox both show that the hidden test rewards different things.
   - The longitudinal bank is at its 6th touch, and one episode decides it.
   - **Fix (post-cutoff):** build a stratified 6-building × 5-station dev bank that mirrors the hidden-test design. Treat conf/audit as dev from now on. Report every holdout claim with the transfer-ratio caveat, plus bootstrap confidence intervals over scenarios.
3. **ASHP results are entangled with the unbilled-heat bug.**
   - V3's census shows **755 steps above 180 kW (peak 722 kW)** on `v2_ashp_fairbanks`.
   - Capping ASHP heat regressed that scenario by **+160–190%** (`oracle_bound.md`).
   - `plant_solver_v7.py:583-585` commands `t_hw_max` whenever the ASHP heats.
   - So V6/V7's headline ASHP wins (`−13.3%` and `−4..−9%`) may partly ride the simulator bug, even though no version targets it deliberately.
   - **Fix (paper):** report the count of steps above 180 kW and a billed-heat-corrected MAE for every version on the ASHP scenarios. Do not change V7 now; capping is falsified, and the controller does not deliberately exploit the bug. Disclosure is what keeps the paper clean.

---

*Read-only review; no repository files other than this one were created or modified. No holdout data or compute was touched.*
