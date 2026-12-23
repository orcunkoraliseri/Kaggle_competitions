# V5 General Strategic & Technical IMP Review — Claude Opus 5.5 (repo-aware, read-only)

**Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic), running as a repo-aware CLI agent in Claude Code
**Prompt:** [`Prompt/v5_strategic_general_imp_evaluator.md`](Prompt/v5_strategic_general_imp_evaluator.md)
**Date:** 2026-12-19, 27 days before `2027-01-15 23:59 UTC` · **Anchor:** V3 (`238f96383688d7e3`, Ref `59971136`, Public LB `0.01000`, rank #757 of 1,156)
**Scope kept:**
- No edits to `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md` or `data/raw/`.
- No simulator runs, no holdout runs and no SSH, SLURM or GCE.
- Of the holdout outputs I read only `reports/holdout/v4_stage4d/summary.md`. I did not open the per-scenario `summary.json`.

**Independence:** `V5_GENERAL_IMP_REVIEW_DEEPSEEK_V4_1_FLASH.md` and `V5_GENERAL_IMP_REVIEW_GEMINI_HELIUM.md` appeared in the root while I worked. I did not open them.
**New evidence this review adds:**
- **Public Kaggle notebooks.** I listed them and downloaded four with the Kaggle CLI into my scratchpad, then read them as text. I did not execute them.
- **The prize structure,** from the web.

---

## 0. Bottom Line

1. **Prize money should not drive this decision.** The probability of a leaderboard prize is about zero under every plan.
   - The 8 paid places need about `0.0084–0.0085`, which is −15% from V3. Our last two cycles delivered −1.3% and −0.7%.
   - The "$15,000 paper track" is really **about $10,000 still open**, paid as `$3,000 / $1,750 / $750 / 9 × $500`. Round One's $5,000 closed on Nov 13. These figures come from a third-party summary of the rules, which the owner must confirm on Kaggle.
   - Under any plan, the expected cash over 27 days is below about $1k. **Decide on paper quality and integrity.**
2. **The biggest blind spot is on Kaggle's Code tab, not in `sbsim`.**
   - **The notebook.** `fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916` is public, Apache-2.0, self-described as causal and zero-exploit, and was last run today. Its title claims a **public score of `0.00916`: −8.4% vs V3, about rank #225**.
   - **Its lineage.** It forks `zhk567`'s fused heat-balance controller, which builds on `vitorhugobarbedo/round-2-v9` and `nmindui`. A chain of forks like this is the most likely reason the median team (`0.00973`) beats V3.
   - **What V4 lacks.** It has three levers that V4 does not:
     - a self-tuning morning lead with anti-windup;
     - a router that picks a warm or cold sub-policy by climate;
     - per-zone vacancy release, using an exact Poisson-binomial posterior and extreme thresholds (`0.9995`).
3. **That notebook falsifies two of our claims, on the public LB at least.**
   - It falsifies the dossier's line that "strictly legal clean physics tops out around `0.0094–0.0099`".
   - It also threatens paper claim (iii), "causal per-zone release is catastrophic".
   - **The single most informative experiment available** is to run this notebook in our exact-parity harness on DEV. It costs about 1 GCE hour and touches no holdout data.
4. **Verdict: `D_OTHER` = A′. Benchmark first, run a time-boxed V5 as a paper experiment, then write the paper.**
   - Tonight: freeze the V5 pre-registration and a fresh tail bank.
   - Dec 20–22: run the public controller on DEV, then build and test V5. Hard stop Dec 22 23:59.
   - Dec 23 → Jan 14: the paper.
5. **H1 as written will not fix the bug.**
   - The end-of-day rollout it mirrors (`switched_mpc_v8.py:673-692`) lets both rows run free after step 0. It adds no supply air and no reheat, and charges no energy after step 0. A mirrored H1 therefore compares "ON for one step, then coast" with "OFF, then coast".
   - **H1 needs a held-input ON row,** with energy charged at every step and forecast occupancy weights.
   - **Replace H2's veto with a principled fix:** a Jensen (uncertainty) correction of the convex regret, using the observer's existing `sigma_innov`.
6. **"Recoverable vs infeasible" is the wrong frame.**
   - Wave 1b `D1_TailFeas` already showed that `b2_fairbanks_m15k` is comfort-feasible over the episode: P −99.9%, wK `0.14 K`, `0.00%` >5K, at +60% MAE.
   - Step 298 is infeasible only because the slab was allowed to cool.
   - The split is economic. A correct multi-step cost makes it automatically.
7. **Holdout hygiene: the MAE evidence survives a 4th look, the tail gate does not.**
   - MAE: 31/33 paired wins, sign-test p ≈ `6.5e-8`.
   - Tail: V5 is being designed *because of* the holdout failure on `fairbanks_1`, so a V5 pass there is not independent evidence.
   - Use `conf-15 + audit-18` only as unchanged non-regression gates. Take confirmatory tail evidence from a fresh bank, hashed before any V5 code exists.
8. **Calibration confession.**
   - My Dec 17 review projected V4 at a point estimate of `0.0095` (−5%). The realized gain is about −0.7% locally.
   - Our forecasts for "transfer" fixes have been 5–10× too optimistic, because no local bank measures transfer to hidden climates.
   - Treat every number in this review that is not marked as measured as an estimate.

---

## 1. Strategic Verdict & 27-Day Allocation (`Dec 19 → Jan 15`)

### 1.1 What the money actually is

| Pool | Status | Paid places | Amounts | Source |
|---|---|---:|---|---|
| Leaderboard (Private, all 30 scenarios) | open | 8 | `$5,750 / $3,750 / $3,000 / 5 × $2,500` | third-party aggregator; arXiv `2610.18511` says only "$40,000 … split across podium positions" |
| Round One paper/poster | **closed Nov 13** | 14 | `$1,000 / $750 / $500 / 11 × $250` | aggregator |
| **Final paper** | due Jan 15 | **12** | `$3,000 / $1,750 / $750 / 9 × $500` = **$10,000** | aggregator |

The sources conflict:
- **The organiser paper.** arXiv v1, dated Oct 13, lists "Round One deadline ($2K in prizes)" and "Final deadline ($38K in prizes)".
- **Kaggle.** The Overview and Rules pages return empty bodies to automated fetches.
- **What the owner must check in a browser this week:**
  - Do paper prizes require a leaderboard entry or a minimum rank?
  - Can one team win both a leaderboard prize and a paper prize?
  - What paper format and page limit apply?
  - What are the judging criteria? The aggregator says paper awards are judged on "quality and novelty of the method and the clarity of the writing, not only the score."

### 1.2 Expected value (estimates; assumptions stated)

**Assumptions:**
- **8th place** sits at about `0.0084–0.0085`, between #1 (`0.00814`) and #11 (`0.00854`).
- **Local-to-LB transfer ratio** is `0.46–0.72`, taken from V1→V3 and V2→V3.
- **A V4/V5-class gain** of −0.69% locally becomes −0.3% to −0.5% on the LB, i.e. `0.00995–0.00997`, which is about rank #725–#737.
- **The number of final papers** is unknown; I assume 20–40, with 12 paid. The average top-3 award is $1,833.

| Plan | P(LB prize) | LB EV | P(paper paid) | P(paper top-3) | Paper EV | Days on paper |
|---|---:|---:|---:|---:|---:|---:|
| `A` as written | ≈0 | $0 | 40–55% | 8–15% | $300–475 | ~23 |
| `B` lock now | ≈0 | $0 | 35–50% | 6–12% | $250–410 | 27 |
| `C` clean sheet | ≤2% (needs −15%) | ≤$70 | 10–20% | ≤3% | $50–140 | ~5 |
| **`D` = A′** | ≈0 | $0 | **45–60%** | **10–18%** | **$360–540** | ~22 |

The probabilities are judgement calls. Two things matter: the ordering, and the fact that the whole spread is a few hundred dollars. The career value (a NeurIPS competition-track paper that the owner can extend into a journal article) is much larger than the cash, and it follows the same ordering.

- **Why A′ beats B:**
  - The paper's most original section, (iv), is unfinished without a fix. The V5 work *is* that section's treatment arm, so it is not extra work.
  - The public benchmark (E1, §4.2) protects section (iii) and adds a transfer-validity result.
  - The extra cost is about 3 days.
- **Why A′ beats A:** A spends the same 3 days on V5 alone and leaves the paper exposed to the public notebook.
- **Why not C:**
  - The only set of −5%-or-better mechanisms I can name is the public notebook's. Porting it would be someone else's method, with no paper credit.
  - It would land around `0.0092` (rank ~200), which still pays $0.
  - Tuning it would be exactly the public-LB overfitting this project has avoided.

### 1.3 Schedule

| When | Work | Exit |
|---|---|---|
| **Dec 19 (tonight)** | Write `reports/v5_preregistration.md`: the §3.3 gates, the two allowed V5 variants, the σ rule and the portfolio rule. Generate the fresh tail-bank manifest (§3.2) and record its SHA-256. **Run nothing on it.** | Pre-registration committed |
| **Dec 20** | **E1:** wrap public `OptSplitV4` (Apache-2.0, with attribution) in the local harness and run `tune_15 + nofp_6 + dev_29`, plus a release-off ablation, on one detached `c2d-highcpu-32` (~1 h). In parallel, build `src/sb_ctrl_v5/` (H1′ + H2′) with unit tests. | E1 table; V5 unit tests pass |
| **Dec 21** | Run V5a and V5b on `dev_29 + nofp_6` (GCE, ~50 min). The E2 bias sweep (§4.2) shares this run. | D1–D6 evaluated |
| **Dec 22** | If DEV passes: one-shot fresh bank, then one-shot `conf-15 + audit-18` on Speed `ps`. **Decide by 23:59.** Pass → `{V3, V5}`; fail → `{V3, V2}`. **No V6.** | Decision logged |
| Dec 23 – Jan 11 | Paper (§4.3) | Draft frozen Jan 11 |
| **Jan 12** | **Manually** select the 2 finals in the Kaggle UI and take a screenshot. No Kaggle submissions after this. | |
| Jan 13–14 | OpenReview submission; Jan 15 is a buffer day | |

---

## 2. Blind-Spot Audit — Are We Wrong About the `0.01000 → 0.00814` Gap?

### 2.1 What the public notebooks show (new)

I ran `kaggle kernels list --competition neurips-2026-smart-buildings --sort-by scoreAscending` (top 20) and downloaded four notebooks.

- **Current, Round-2-era: `fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916`.**
  - Last run 2026-12-19 03:28. Its title claims a public score of `0.00916`.
  - **Lineage.** It builds on `zhk567/smart-buildings-fused-heat-balance-controller` (run 2026-12-16). That controller in turn fuses `vitorhugobarbedo/round-2-v9` and `nmindui/smartbuildingbynmindui` (38 votes).
  - **Its own header:** "No pretrained weights, no hidden simulator state, no fixed RNG seed reconstruction, and no cross-scenario state."
  - **Exploit check.** A grep for `180|ashp|heat_pump|unbill` finds no ASHP-specific logic. That is consistent with its zero-exploit claim, not proof of it.
- **Round-1-era notebooks at the top of the score sort.**
  - Penguin's Nov 14–15 notebooks cite a "confirmed public score 0.00607" reference built on hot-water storage and loop control.
  - Paul Larmuseau's `sb-v3bugsaw` is labelled "BUG TEST — not a candidate". It measures whether the tank billing error (thread 751998, starter-kit PR #2) is still present in the LB simulator.
  - These scores predate the Round 2 fixes and are not comparable to ours. They do show that **the community actively probes simulator billing bugs through the public LB.**

**What `OptSplitV4` has that V3 and V4 lack.** This comes from its docstring and its shipped `V4_CLEAN_COLD_PARAMS`. I did not run it.

| Lever | In public `0.00916` | In V4 | Our evidence |
|---|---|---|---|
| **Self-tuning morning lead** | "split weekday vs. post-weekend Monday self-tuning morning lead scales with saturation anti-windup and slack-aware decay"; per-AHU lead gating when the 24 h outside-air EMA is below 283.15 K; up to 6 h of cold lead | No: fixed scales; `R5` Start-Late was killed | Fixed scales do not transfer between climates: `fairbanks_8` 0.55× −1.27%, Atlanta +0.15%, Phoenix +5.16% (Dec 17 review §1d). **An integrator was never built.** |
| **Climate-regime router** | Chooses a warm or cold sub-policy from the step-0 outside air (24/25/26 °C by time of day), confirms after 24 h, and allows one handover | No: one parameter set | Untested |
| **Per-zone vacancy release** | Exact Poisson-binomial move DP, departure-mass gate, latch, neighbour-conduction veto from `zone_map`; thresholds such as `warm_wb_t1_v = 0.9995`, `warm_wb_t1_ratio = 200000` | No: `R7`/`R7b` killed | Our `R7` ran at 72–92% precision. The lag-honest PM oracle `D2` gave −3.70% on T8. |
| Return air | `RETURN_AIR_MODE = "last_flow"` | Yes (`FlowTret`) | — |
| Other | Asymmetric vacant release (−5 K / +3 K) after 15 min of confirmed empty building; demand-following hot-water temperature; gated night flush; 0.06 K cold margin; exact tariff weight | Partly | — |
| AHU burst/coast | Implemented but **disabled** (`BURST_HEAT_K = BURST_COOL_K = 0.0`) | — | Consistent with our PWM falsification |

**Caveats on the `0.00916` figure:**
- It is self-reported in a title.
- It was measured on a rotating public subset.
- The lineage names its variants like `H25c_ahu_cold_lead92_h19a`, so heavy public-LB iteration is likely and the private score could be worse.

It is still one fork away for any team, which is enough to explain why so many LB scores sit between `0.0090` and `0.0097`.

### 2.2 Is V3 really pinned to physical floors?

**Where it was measured, yes.** On three training scenarios (64% of `tune_fast-6`), V3 runs at 200 Pa, recirculation 0.70 and zero fight.

**Where the LB scores, it was never measured.** The hidden set uses 5 unseen weather stations and 6 unseen buildings (arXiv `2610.18511`). "97%+ of regret is unavoidable occupied/precond energy" is true *given V3's schedule*. But the morning lead, the margins and vacancy handling are exactly where the public controller spends its effort. The LB is the only signal we get from the hidden set, and it says V3 is worse than the median team.

**Likely explanations, in my order of belief:**
1. Morning-lead calibration on unseen climates.
2. Vacancy release run at the right precision.
3. Climate-regime mismatch: V3 uses a single parameter set tuned on 6 stations.
4. Robustness of priors and online identification on new buildings (V4 partly fixed this).

**Drop the "~0.0094–0.0099 legal ceiling" from the plans and the paper.**

### 2.3 Untested legal mechanisms worth ≥ 2%, and the cheap test for each

1. **M1 — Morning-lead integrator.**
   - What it is: per AHU and per day type (weekday or post-weekend), update the lead scale from the previous morning's landing error at 06:00, with anti-windup.
   - Expected gain: −1% to −3% on hidden scenarios, less on local banks, because their climates also appear in tuning.
   - Test: the E1 ablation, plus a V4 + M1 rung on `dev_29`.
2. **M2 — Climate-regime detection.**
   - What it is: route between two parameter sets using statistics of the first 24 h of outside air.
   - Local banks cannot measure its hidden-set value, because every local station was seen in tuning. That is a limitation to state, not a reason to skip it.
3. **M3 — Vacancy release at extreme posterior thresholds.**
   - Our precision-economics result predicts a break-even false-release rate of about 1% or less. The public thresholds (`0.9995`) sit exactly in that regime.
   - Re-test the public implementation in our harness with release on and off:
     - If release is net-negative locally too, our negative claim stands and gets stronger.
     - If it is positive, rescope claim (iii) to "release only pays at posterior ≥ ~0.999, which our `R7` never reached."

**None of these belong in V5,** because of the timebox and holdout hygiene. They belong in E1 and the paper.

### 2.4 What most likely explains `#1 = 0.00814`

We cannot know. In order of my belief:
1. **A public-lineage controller plus months of public-LB iteration.** The public subset is deterministic. At 5 submissions a day, and with `building_meta_data` and weather fingerprinting each scenario, per-scenario parameter selection is possible. This explains most of the top 10%.
2. **Genuinely better morning and vacancy control on unseen climates.**
3. **For #1 specifically:**
   - possibly ASHP heat above 180 kW going unbilled on a cold ASHP hidden building;
   - or luck in which scenarios the rotation shows.

The organisers re-run the top 7 end-to-end at a fixed simulator commit (arXiv), and the Private LB covers all 30 scenarios. Expect the top to shake.

### 2.5 Blind-building (`NoFP`) risk if we stay on frozen V3

- **Literal NoFP on the hidden set is unlikely.** Sample evaluation scenarios ship `floor_plan.npy` and `zone_map.npy`, and `smart_buildings/evaluate.py:433-436` loads them when present. NoFP stands in for a wrong prior on new buildings.
- **V3's exposure is small in prize terms.**
  - V3 hits 0.673% >5K at 6.87 K on `nofp/fairbanks_2`. V4 removes this (−1.49%, 6/6).
  - Staying on V3 costs at most about 1–2% on the LB, which is $0 in prizes.
  - The portfolio keeps V3 either way. A passing V5 adds this upside without removing V3.
- **The V4 tail ledger is mixed, not one-sided.**
  - On DEV, V4 *removed* >5K in 3 scenarios (`nofp/fairbanks_2`, `proc_tight/fairbanks_cold`, `b8_fairbanks_m18k`) and worsened 1 (`b2_fairbanks_m15k`).
  - On the holdout it added 1 (`fairbanks_1`).
  - G4 counts only the additions. That is a conservative gate and the right one to keep, but the paper should say so.

### 2.6 Our forecasting record, mine included

| Cycle | Projected | Realized |
|---|---|---|
| V3 plan | −2% to −4% LB | −1.3% LB |
| V4 (Tri-IMP, including my Dec 17 point estimate of `0.0095`) | −5% to −9% | −0.69% local, about −0.3% to −0.5% on the LB |

The cause is that transfer gains cannot be measured locally, so we projected them from reasoning alone. **E1 is the first experiment that checks our local ranking against a hidden ranking.**

---

## 3. Surgical V5 Critique & Holdout Hygiene

### 3.1 The control fix

**Facts from the code (`src/sb_ctrl_v4/switched_mpc_v8.py`):**
- **One-step loss (`:634-638`).** It is occupancy-weighted regret now, plus `λ_e·(fan + AC + pump)`, plus `λ_rht·q_rht`. The `lambda_m` mass term (`:644-649`) applies only when ADMM is active.
- **Recovery reheat weight (`:1047-1057`).**
  - It is `lam_rht_rec = lam_e_rec / cop`, or `lam_g_rec = min(eff_g_scale, recovery_weight_scale) · lam_g_raw`.
  - **The recovery discount is a `min()` that does nothing whenever the normal scale is already lower.** That is why `ROOT_CAUSE.md` saw `lam_rht_rec == lam_rht`.
- **End-of-day rollout (`:657-701`).**
  - After step 0, both rows propagate as `ta_p = (ak·ta_p + gm·tm_p + ua·t_out + q_int + grad_w) / (dk + ua)`.
  - There is **no `g_air·T_sa` term and no reheat term**, and energy enters only through step 0's `total_loss_ck`.
  - That is right for end of day, when everything shuts off at comfort end. It is wrong for H1.

**H1 → H1′: a held-input rollout.**
- **Trigger.** Fire only when `best_c[k] == 0` during comfort hours *and* some zone on AHU `k` has an OFF-row deviation ≥ 2 K or is falling. Otherwise the controller is bit-identical to V4.
- **ON row.** Hold the best ON candidate (`c_on, c_sat, c_p, c_rec`) for all H steps. At each step:
  - recompute `T_mix` from the rollout's flow-weighted `T_ret`;
  - re-invert reheat toward `zlo`, capped by the valve and the 308.15 K discharge limit;
  - propagate air and mass *with* the supply term;
  - charge `λ_e·P_fan + λ_rht·q_rht`.
- **OFF row.** Runs free, as it does now.
- **Regret weights.** Weight regret at each step by *forecast* occupancy rather than the current `occ_w_k`. The arrival hazard is known (hours 6–12, `p = 1/36` per step; departures in `[13, 19)`). At 06:50 the current weight is low and rising, which is half the reason the one-step comparison sheds.
- **Horizon.** `H = 6..12` (30–60 min) is short compared with slab time constants of hours. Use 24 steps (2 h), vectorized: 2 rows × K × V × 24 stays well under 1 ms.
- **No hand thresholds** such as the end-of-day `max_oob_off <= 0.80`. Let the quadratic term do the work.
- **Decision.** Choose ON when its multi-step cost is lower, and commit for one step (receding horizon).

**Recoverable vs infeasible.**
- **First, correct the `ROOT_CAUSE.md` framing.** `D1_TailFeas` (`wave1b_summary.md` §4) drove `b2_fairbanks_m15k` to `0.00%` >5K, wK `0.14 K` and P −99.9%, at MAE +59.99%.
  - The scenario is feasible. Step 298 is infeasible only because the slab was allowed to cool.
  - "`room_57` cannot reach 21 °C at 25 kW" is an instantaneous statement, not a property of the scenario.
- **H1′ separates the two cases without a classifier.**
  - If holding ON cannot move `room_57` within the horizon (capacity-bound), ON buys little regret and OFF wins on cost.
  - If holding ON keeps the zone out of the quadratic regime, ON wins.
- **Some shedding is correct.** The `OnlyFlowTret` −1.13% MAE result shows that shedding is right on this scenario. Expect V5 to shed less, not never.

**H2 → H2′: a Jensen correction instead of a veto.**
- **Why not the veto.** "Block `c = 0` when `dev_off > 3 K`" is a hand rule. We already have evidence that hand tail guards cost MAE without fixing tails: `W1c_R10_SlotB_TailGuard` gave +0.70% on T8 and +0.97% on TAIL4, and still produced 1 new >5K.
- **The principled version.** The regret is convex. Under model error ε, `E[regret(dev + ε)] > regret(dev)`, so a certainty-equivalent controller underestimates regret near the cliff.
  - V3's area-weighted `T_ret` acted as an accidental pessimism margin: a −0.000124 reheat discount on the incident step.
  - V4 removed the bias but never added the uncertainty back.
  - **That is the whole "accuracy-induced tail inversion" in one sentence.**
- **Implementation.** In the H1′ comparison only, replace the regret with its Gaussian expectation.
  - Use `σ_h = sigma_innov[z] · √h`. `sigma_innov` is already estimated per zone as an EMA of one-step error, clipped to `[0.03, 0.25] K` (`src/sb_ctrl_v3/observer_v3.py:673-678`).
  - Quadratic piece, with `μ = dev − 5`: `E[(X)₊²] = (μ² + σ²)·Φ(μ/σ) + μσ·φ(μ/σ)`.
  - Linear piece: `E[(X)₊] = μ·Φ(μ/σ) + σ·φ(μ/σ)`.
  - This is one frozen rule with no tuned threshold. It grows automatically where the model is worse: new buildings, NoFP, unseen climates.
- **Leave `recovery_weight_scale` and `lam_rht_rec` alone.** Discounting reheat during recovery distorts energy decisions everywhere.

**H3: diagnose only.**
- **The wK jumps are not a safety problem yet.** On `denver_3`, `phoenix_1` and `atlanta_1`, wK rose from 1.31 to 2.22, 1.10 to 1.97 and 1.14 to 1.67 K. They sit about 3 K from the cliff, and MAE *improved* (−0.60%, −7.30%, −3.63%).
- **Diagnosis.** Count ON→OFF flips with OFF-row deviation above 1 K in the V4 traces. If they are the same flip, H1′ covers them.
- **`lambda_m[room_57] = 0` comes from ADMM** (`:974-993`). ADMM runs only when `active_occupied` and refreshes every `admm_refresh_steps`. Whether it prices heating-side slab at all is a question for later.
- **No ADMM changes in a 3-day box.** H1′ propagates mass explicitly, so it does not depend on fixing ADMM.

**Allowed variants: exactly two.** V5a = V4 + H1′. V5b = V4 + H1′ + H2′. Choose between them on DEV only, by a pre-registered rule.

### 3.2 Holdout integrity

- **The MAE evidence is safe to reuse.** V4 won 31 of 33 paired scenarios. `P(≥31/33 | no effect) = 562 / 2³³ ≈ 6.5e-8`. Scenarios share buildings, so this sign test overstates independence somewhat, but three or four looks at 33 scenarios with two candidates each cannot manufacture that result.
- **The tail evidence is contaminated for V5.**
  - G4/G5 turned on one scenario and a handful of steps (0.101% of occupied steps).
  - V5 exists because of that result. The diagnosis stayed on DEV, but the holdout chose which bug to fix.
  - A V5 pass on `fairbanks_1` is therefore not independent confirmation.
- **Remedy, part 1.** Use `conf-15 + audit-18` for **non-regression only**, with the gates unchanged from V4's pre-registration. Failing them still kills V5.
- **Remedy, part 2: confirmatory tail evidence from a fresh bank built and hashed tonight,** before any V5 code exists:
  - **Size and buildings.** 12 scenarios on DEV buildings only (`building_train_{2,5,8}`), plus 2 new procedural constructions with new seeds (e.g. `91xx`). No `building_train_{1,4,7}` and no `building_audit_*`.
  - **Weather.** Shifted strips not used in any existing bank: 8 cold-dominated (Fairbanks, Minneapolis and Denver strips shifted −6 to −18 K) and 4 mild or hot (Atlanta, Phoenix and Singapore shifted ±3–6 K).
  - **Build.** Follow the pattern in `scripts/build_extreme_bank.py` (`_write_shifted_weather`, `_generate_procedural`) and write into a new folder. Extend `assert_scenarios_safe` so that no DEV run can touch it.
  - **Use.** Evaluate it exactly once: the selected V5 variant against V3.
- **Neither this bank nor the holdout tests unseen climates.** Say so in the paper.

### 3.3 Pre-registered kill gates for V5

| ID | Set | Gate |
|---|---|---|
| **D1** | `proc_shift/b2_fairbanks_m15k` | >5K steps ≤ `99` (V3) **and** MAE ≤ `0.023787` (V3) |
| **D2** | All 35 DEV scenarios (`dev_29 + nofp_6`) | In every scenario, V5's >5K step count ≤ V3's, and no scenario has V3 wK < 5 K with V5 wK ≥ 5 K |
| **D3** | `dev_29`, `nofp_6` | `dev_29`: mean Δ vs V3 ≤ −0.50% with ≥ 22/29 wins. `nofp_6`: Δ vs V3 ≤ −1.0% |
| **D4** | `dev_29` | Cost of the fix: mean MAE ≤ V4 × 1.0015 |
| **D5** | Runtime | Mean `pol_ms` ≤ 4.0; p99 ≤ 10 ms |
| **D6** | Blast radius | Actions bit-identical to V4 whenever the guard does not fire (unit test); guard fires on ≤ 5% of occupied AHU-steps on `tune_15` |
| **F1** | Fresh bank (one shot) | In every scenario, V5's >5K step count ≤ V3's; pooled MAE ≤ V3; ≥ 7/12 wins |
| **G1–G6** | `conf-15 + audit-18` (one shot) | **Identical to `reports/v4_preregistration.md`, with no edits** |

- **Variant selection.** Of V5a and V5b, take whichever passes D1–D6 with the lower `dev_29` MAE. If neither passes, stop.
- **Decision.** Everything passes → `{V3, V5}`. Anything fails → `{V3, V2}`. No reruns, no re-seeding, no waivers, no V6.
- **Abort.** If the D gates have not been evaluated by Dec 22 12:00, stop.

**Portfolio note.** Kaggle scores the better of the two selected submissions, so V3 already hedges V5's tail risk and slot labels do not matter. Keep the rule anyway. The cash at stake is about $0, so honouring the pre-registration is worth more than the roughly 0.3% that putting V4 in V2's place after its failure might buy. That honesty is itself an asset for the paper.

---

## 4. Winning a Paper Award (Final Round, `Jan 15, 2027`)

### 4.1 The `#757` problem

- **First place is unlikely:** I would put it at 10% or less.
- **A paid place (one of 12) is plausible,** if the paper gives the judges something the top teams will not.
- **What the top teams will write:** "our controller + our tuning".
- **Who judges, and what they need.** The organisers judge, and they are building a benchmark for real-building trials. They cannot get any of the following from leaderboard papers:
  1. whether local validation predicts the hidden leaderboard (benchmark validity);
  2. a general mechanism with a fix (tail inversion under certainty equivalence);
  3. verified negative results, backed by an exact-parity harness;
  4. benchmark-integrity findings (ASHP billing, ventilation realism), with a guard-not-exploit stance.
- **Framing.** Lead with a question. Do not lead with the rank; state it in Limitations.

### 4.2 Critique and upgrade of the working thesis

**Strongest:**
- **(iv) Accuracy-induced tail inversion.**
  - It generalizes beyond this benchmark: any certainty-equivalent MPC with a convex comfort loss is exposed.
  - It is mechanistic, it has a one-sentence explanation (§3.1) and it has a principled fix.
  - **Make it the centre of the paper.**
- **(i) The exact-parity harness.** It is rare and verifiable. Present it as the instrument that makes (ii)–(iv) clean, not as a contribution in itself.
- **(v) The billing audit and the ASHRAE 62.1 ablation.** Both are directly useful to the organisers.

**Weakest:**
- **(iii) as currently phrased.**
  - A public notebook in roughly the top 20% uses per-zone release. The organisers watch the public notebooks, and a reviewer who knows `OptSplitV4` will read "causal release is catastrophic" as an artefact of our implementation.
  - **Reframe it as a precision-economics result:** release pays only at a posterior of about 0.999 or more, and our `R7` operated at 72–92% precision. Then test that with the E1 ablation.
- **(ii) Falsifying occupied PWM and TOU pre-cooling.** This is low novelty unless it is tied to the OA-conservation argument. Keep it to a short section built around the theorem. (The public lineage implements AHU burst but ships it disabled, which is consistent.)
- **The title is a list. Pick one claim.** For example:
  - *"When Better Models Make Worse Tails: Certainty Equivalence and Transfer in the Smart Buildings Challenge"*
  - *"Does Local Validation Predict the Hidden Leaderboard? An Exact-Parity Audit of the Smart Buildings Challenge"*

**Two experiments that lift the paper.** Both run on DEV or GCE, about $2 in total.

**E1 — Local-to-hidden predictivity.**
- **Controllers.** Run those with known Round 2 public scores in the exact-parity harness on `tune_15 + nofp_6 + dev_29`:
  - V1 `0.01032`, V2 `0.01013`, V3 `0.01000`;
  - `OptSplitV4` at `0.00916`;
  - its base and upstream notebooks, if their pages state a score.
- **What to report.**
  - Local MAE against public score. With so few controllers this is descriptive; state the rotating-subset caveat.
  - A release-off ablation of `OptSplitV4`.
- **Either outcome is clean:**
  - If `OptSplitV4` beats V3 locally, "pinned to floors" was wrong even in-distribution.
  - If it does not, our local banks rank controllers differently from the hidden set. That is the core benchmark-validity finding and the honest explanation of #757.
- **Score hygiene.**
  - Use self-reported scores only from Round-2-era notebooks, and label them as self-reported.
  - Do **not** submit other people's notebooks from the team account. The public LB would then show a fork's score as ours.

**E2 — Tail inversion as a dose-response.**
- **Setup.** On 8 cold DEV scenarios, inject a controlled return-air bias `δ ∈ {−1.0, −0.5, 0, +0.5} K` into the internal models of V3 and V4.
- **Plot.** MAE and >5K steps against δ.
- **Prediction.** Tail risk is non-monotone in model accuracy for the certainty-equivalent controllers, and flat for V5b (Jensen-corrected).
- **Cost.** About 64 episodes plus the V5 runs: one GCE hour, shared with the Dec 21 run.

### 4.3 Recommended structure and schedule

1. **Introduction.** The question, three findings, and the limitations up front: a single simulator, public-subset rotation and our rank.
2. **Benchmark, metric and exact-parity harness** (1 page).
3. **Local-to-hidden transfer audit (E1).** This holds the key figure.
4. **Accuracy-induced tail inversion:**
   - the incident: the knife-edge at step 298;
   - the mechanism: certainty equivalence plus a convex loss;
   - the dose-response (E2) and the fix (H1′/H2′);
   - the pre-registered outcome, including the honest V4 rejection and the fresh-bank result.
5. **What does not transfer:**
   - occupied PWM (theorem plus falsification);
   - TOU pre-cooling;
   - look-ahead bias in occupancy oracles (the AM −3.85% artefact);
   - release precision economics, re-tested against the public implementation.
6. **Benchmark integrity:** unbilled ASHP heat above 180 kW, the ASHRAE 62.1 ventilation ablation, and recommendations to the organisers.
7. **Reproducibility:** hashes, seeds, the manifest and the code bundle.

**Schedule:**

| Dates | Work |
|---|---|
| Dec 23–26 | Figures from E1, E2 and V5; methods sections |
| Dec 27 – Jan 3 | Full draft |
| Jan 4–7 | Revision and citation check |
| Jan 8–10 | Reproducibility bundle; read-through by a co-author |
| Jan 11 | Freeze the draft |
| Jan 12 | Select the Kaggle finals |
| Jan 13–14 | Submit on OpenReview |

- **Citation check.** Fetch every cited paper. The dossier's figures (EDITH `0.00947`, Shieh & Fu `0.00961`, Rudra `0.00968`) are **unverified**. Rudra's arXiv abstract reports `0.0182 → 0.0160`.
- **Format.** Check the paper template and page limit in the call **now**, not on Jan 13.

---

## 5. Top 3 Hidden Risks

1. **The judges can see public code that contradicts our negative results.**
   - `OptSplitV4` is public and sits around the top 20%. It runs per-zone release and a self-tuning morning lead, the levers our draft calls catastrophic or non-transferable.
   - **Mitigations:**
     - run E1, with the ablation, before writing §5;
     - scope every negative claim to the operating point we actually tested;
     - cite the public lineage by Kaggle handle.
2. **Some numbers and rules we rely on are unverified.**
   - The prize split, eligibility and paper format come from a third-party page.
   - The arXiv organiser paper disagrees with that page on prize amounts and team size (4 vs 5). It also defines the official entry differently: "the latest valid Submission per Team is the official Entry", versus Kaggle's two selected submissions.
   - The paper-leader LB numbers in the dossier are unverified.
   - **Mitigations:**
     - the owner reads the Kaggle Rules and Overview pages in a browser this week;
     - check every cited number against a primary source;
     - select the 2 finals manually on Jan 12 and make no Kaggle submissions after that.
3. **The timebox can creep, and sunk cost pulls the same way.**
   - Each cycle has run longer than planned and delivered 5–10× less than projected. V5 is the next "surgical" fix, and the holiday week squeezes paper time.
   - **Mitigations:**
     - the Dec 22 hard stop and "no V6" are written into the pre-registration;
     - if the D gates are not met by Dec 22 12:00, write the V5 outcome up as a negative result in §4. It is still a paper result.

(Also covered in §3.2: the holdout's tail gates are contaminated for V5. The fresh bank handles that.)

---

## Appendix A — What I ran

**Files read:**
- the prompt;
- `reports/v4_coldtail_diag/ROOT_CAUSE.md`;
- `reports/holdout/v4_stage4d/summary.md`;
- `reports/v4_stage4c/stage4c_summary.md`;
- `reports/v4_stage4a/wave1b_summary.md`;
- the `R10` rows and the scenario tables of `wave1c_summary.md`;
- `IMPLEMENTATION_PLAN_V4.md` §5–7;
- `src/sb_ctrl_v4/switched_mpc_v8.py`, lines 560–760 and 960–1060;
- `src/sb_ctrl_v3/observer_v3.py`, lines 668–680;
- the `scripts/v4_stage4a/wave1c_policy.py` docstring;
- `COMPETITION_BRIEF.md` §1 and §4;
- `smart_buildings/evaluate.py`, lines 428–440;
- the `scripts/build_extreme_bank.py` header;
- my Dec 17 review (§0, §1 and §3.2).

**Not read:**
- `tier1_summary.md` and `wave1_forensic_autopsy.md` (my Dec 17 review already covered them);
- the holdout's per-scenario `summary.json`;
- the sibling V5 reviews.

**Kaggle CLI** (`uvx --with six --from kaggle kaggle`):
- `kernels list --competition neurips-2026-smart-buildings --sort-by scoreAscending --page-size 20`;
- `kernels pull` of 4 notebooks into my scratchpad, converted to text with a short script and read as text. Not executed.

**Web:**
- one search;
- a fetch of the aggregator page and of Kaggle's Overview and Rules pages (both Kaggle pages came back empty);
- the arXiv `2610.18511` abstract and HTML v1.

**Not done:** no simulator runs, no holdout runs, no SSH, SLURM or GCE.

## Appendix B — Speed HPC Rules & Detached Cloud Compute Compliance (embed verbatim in any V5 execution prompt)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/submit_eval.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}` and `building_audit_*`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

## Appendix C — Sources

- Public 0.00916 notebook: https://www.kaggle.com/code/fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916
- Its base: https://www.kaggle.com/code/zhk567/smart-buildings-fused-heat-balance-controller
- Upstreams: https://www.kaggle.com/code/vitorhugobarbedo/round-2-v9 · https://www.kaggle.com/code/nmindui/smartbuildingbynmindui
- Round-1-era: https://www.kaggle.com/code/penguin069/smart-buildings-cold-initial-prepared-nov15 · https://www.kaggle.com/code/penguin069/smart-buildings-hot-storage340-nov14 · https://www.kaggle.com/code/plarmuseau/sb-v3bugsaw
- Prize summary (third-party, unofficial): https://www.startupgrantsindia.com/uw-smart-buildings-challenge-2026
- Organiser paper: https://arxiv.org/abs/2610.18511 · https://arxiv.org/html/2610.18511v1
- Kaggle rules (binding; empty to automated fetch): https://www.kaggle.com/competitions/neurips-2026-smart-buildings/rules
