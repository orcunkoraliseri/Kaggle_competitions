# Overall Supervision Review, V1 → V7 (Claude Opus 5.6)

*2026-12-21, about 21:00 UTC. Read-only audit. Nothing in the project was edited, no holdout run was opened, and no cluster or cloud job was started. The last section lists what I read, what I ran and what I could not check.*

---

## Decision page

**Bottom line.** Let V7 take its one holdout test, but settle four things first. Then stop coding and write the paper. The paper can be stronger than the controller, once its story is corrected.

**The brief is out of date.** It says the second V7 repair round is still running. That round ended at 19:10 UTC and failed one of seven checks. A third round started around 20:19. Its results were not on disk when I finished.

### Settle these before the holdout is opened

| # | Issue | Recommendation |
|---|---|---|
| 1 | V6 and V7 are built on a public notebook, with no credit given. Your own rule was never to submit it, or forks of it, from this account | **Make an explicit exception with full credit, or do not enter V7.** I would enter it with credit (finding 1) |
| 2 | The V6 and V7 rules, code and holdout fingerprints were never saved in git | **Commit and push tonight.** The last commit is from before V6 began, so nothing proves what was decided when |
| 3 | What happens if V7 scores better but spends a few steps above 5 °C | **Sign the two-part rule in Section 2 before launch.** If it is not signed first, keep the strict rule whatever happens |
| 4 | V7 lets empty buildings freeze, and gets more unbilled heat than V3 | **Your call under your own ethics rule.** I would enter it and disclose both. See Section 2 |

### Six findings that change the story

1. **V6 and V7 are not a clean-sheet design.** Their core solver is the public OptSplitV4 notebook's solver, lightly edited.
   - The fan-pressure, air-temperature and recirculation grids are identical, value for value.
   - 26 of the 29 variable names in V6's core solver match the notebook's.
   - Code similarity is 0.79 for V7's core solver. Our own V3 code scores 0.09 to 0.17 against the same notebook.
   - 10 of V6's 11 distinctive morning start-up settings match the notebook's by name and value. Eight cold-weather settings are its tuned values rounded (0.8471 → 0.85, 319.85 → 320).
   - I found no credit in the V6 or V7 code or rules. The V5 rules said the notebook would never be submitted from this account.
   - Its Apache-2.0 licence allows reuse, with credit. This is fixable, but only before submission.
2. **In cold weather, V6's gain comes from switching off freeze protection.** The same controller was run with that one switch on and off. In cold climates the gain over V3 was 0.15% with it on and 5.38% with it off. V7 inherits "off".
3. **V7 leans more on unbilled heat-pump heat than V3, not less.** The board currently says the opposite. Over the same 30 days, the free share of heat rose from 21.7% to 25.6% in the Fairbanks heat-pump building, and from 3.9% to 9.3% in Atlanta. Counting all heat, V7's saving there shrinks from 8.4% to 3.7%, and from 12.3% to 7.1%.
4. **There is no scoring cliff at 5 °C.** Between 5 and 10 °C the penalty is softer than a straight line. Kaggle also keeps the better of two entries, so entering V6 beside V3 could not have lowered the result.
5. **The instability V7 repairs came in with the public notebook.** The faulty lines and constants are the same, and so is the behaviour. On one cold development building, in working hours, a room swung by up to 6.4 °C in a 20-minute cycle under the public notebook and 7.0 °C under V6. Under V7 it did not swing at all. Finding, explaining and fixing a hidden fault in a public controller is the best paper story you have.
6. **"Zero waivers" and "provably stable" are not accurate as written.** Section 6 gives wording that is.

---

## 1. End-to-end learning audit

### What actually moved the score

| Step | Local gain | Where it came from |
|---|---|---|
| V1 → V2 | −3.9% (leaderboard −1.8%) | Own planner and building model |
| V2 → V3 | −1.8% (leaderboard −1.3%) | Occupancy-heat feed-forward, holiday handling |
| V3 → V4 / V5 | −0.7% | Corrected physics, then a safety guard |
| V3 → V6, freeze protection **on** | −1.2% on all 29 development scenarios, −4.3% on the 15 regular ones | The public notebook's engine, plus own heat-pump and blind-building handling |
| V6, freeze protection **off** | A further −3.9 points on all 29, −0.6 on the regular 15 | One switch |
| V6 → V7 (round 2) | +0.3%, slightly worse | Own stability and start-up repairs |

### Five discoveries worth keeping

1. **Simple feedback beat elaborate planning.** A one-step solver that learns from yesterday's arrival did better than the 12-hour planner. The gain is real in mild (−6.7%) and hot (−2.3%) climates, where freeze protection plays no part.
2. **Better physics made the cold tail worse.** On the stress building, correcting the model raised the steps above 5 °C from 99 to 172. It pushed a near-tie between "on" and "off" the wrong way. This is surprising, clean and publishable.
3. **Fast correction plus a delayed sensor oscillates.** The limit is precise. I re-derived it independently and matched the project's figures (1.341, 1.530 and 1.664).
4. **Freeze protection is the most expensive item in cold climates**, and the score gives no credit for it.
5. **Empty rooms are the largest waste nobody has fixed.** About 40% of rooms are empty early in the day and again in the afternoon.

### Five habits not to repeat

1. **Development checks did not rehearse the holdout checks.** V6 would have failed the holdout's peak-temperature rule on development data, in 2 of 35 scenarios. A one-line check would have saved a fresh bank. V7 round 2 passes the same rehearsal 35 out of 35.
2. **Averages hid opposite effects.** The room-by-room release was labelled "permanently falsified". Against its own baseline it won in 6 of 6 heating and mild scenarios, and in 5 of 6 in a repeat. Two cooling scenarios sank the average.
3. **Dead monitors went unnoticed.** The heat-pump overload field has read zero since V4, even for V3, which is known to exceed the limit for 755 steps. The comfort and carbon fields in the same files are unusable too.
4. **The controller grades itself.** The oscillation gate reads a counter inside the controller. Round 2 narrowed that counter to occupied hours. The underlying detector still fires about 700 times in each of two hot buildings, down from about 1,300.
5. **Reviews replaced measurements.** The open questions are now measurements. I would not commission another review.

---

## 2. The 5 °C gate: did our own rule help or trap us?

**Direct answer.** Rejecting V6 was right under the rule as written. The rule was the wrong one for deciding a Kaggle entry.

### Why the rule does not match the score

| Blocked version | Peak | Penalty charged | Penalty on a straight line |
|---|---:|---:|---:|
| V4 | 5.62 °C | 1.015 | 1.124 |
| V5 | 5.73 °C | 1.021 | 1.146 |
| V6, known building | 7.05 °C | 1.168 | 1.410 |
| V6, fresh building | 8.03 °C | 1.367 | 1.606 |

The curve only overtakes the straight line at 10 °C. Every breach that blocked a version sits in the soft zone.

- **V3 has the same exposure.** Over the 57 unseen episodes, V6 spent about 50 steps above 5 °C and V3 spent 52, in different buildings. Swap their roles and V3 fails the same rule.
- **The rule demands perfection 57 times in a row.** A controller that is clean in 99% of episodes passes only 56% of the time.
- **It was applied unevenly.** V1 was submitted with 0.21% of occupied time above 5 °C. V3 failed one of its own gates and was waived through. V4 was blocked at 0.10%.
- **V3 was already the hedge.** Your own notes say Kaggle keeps the better of two finals. Confirm that once on the rules page.

**Did V6's instability justify the rejection?** Not at the time. It was diagnosed at 17:52 UTC, after the 17:15 decision. It is a good reason to prefer V7 over V6 now.

**Why wasn't the threshold targeted earlier?** V5 did target it, and cut the stress case from 196 steps to 65. But development checks allowed 65 steps above 5 °C while the holdout allowed none. V6 passed development with 28.

### If V7 misses by a few steps

Decide before the bank is opened. Suggested text, ready to sign and date:

> **Amendment, made before any `fresh_v7-24` step.**
> **Rule A, safety claim (unchanged):** V7 may be called tail-safe only if F1a–F1d and G1–G6 all pass.
> **Rule B, Kaggle entry:** V7 is submitted, with V3 kept as the second final, if (1) F1a, F1d, G1, G2, G3 and G6 pass; (2) its total steps above 5 °C over the 57 episodes do not exceed 50, or V3's total on the same episodes if that is higher; (3) no episode scores more than 0.5% worse than V3; and (4) no occupied peak exceeds 10 °C.
> The paper reports both rules, both dates and both outcomes.

- **Why 50:** V3 itself spent 52 steps above 5 °C on the last unseen set. The limit is the tail you already accepted.
- **The brief's example** (5 steps at 5.1 °C in one Arctic episode) fails Rule A and passes Rule B.
- **What Kaggle offers:** rank only. Prizes stop at place 8, around 0.0085, which V7 will not reach.
- **What the paper risks:** credibility. A rule changed before the test and published is a correction. Changed afterwards, it is a waiver.
- **The fair objection:** this change comes after V6 failed. Publishing both outcomes is the answer to that.
- **My odds** that V7 passes the strict rule outright are about 60%. That is judgement, not a calculation. V4, V5 and V6 all passed development and then failed.

### The gate watches the wrong door

It counts only occupied hours. I ran one of the coldest development buildings for nine days, including a weekend:

| Controller | Coldest empty room | Loss against V3 |
|---|---:|---:|
| V3 | −7.3 °C | – |
| V7 as it stands | **−22.7 °C** | −4.6% |
| V7 with its own freeze protection on | +1.9 °C | **+5.8%** |

No operator would accept burst pipes to save energy, and a building-science reviewer will ask. V3 is not clean either: its floor is −7 °C. The public notebook has no protection at all.

### Your call: does V7 respect your ethics rule?

Your rule bans exploiting simulator and billing loopholes. Two things touch it:

- **Freezing.** I read this as a gap in the scoring, not a billing trick. Every unit of energy is still paid for.
- **Unbilled heat.** This is the loophole your rule names. Nobody aimed for it. In Fairbanks V7 spends fewer steps above the 180 kW billing limit than V3, but peaks higher (877 kW against 722), which fits its sharper warm-ups. Your own December 17 design rule was to cap optional pre-heating there. It was never built into V6 or V7.

An earlier test with a hard 165 kW limit could not keep that Fairbanks building warm, and V3 is already entered with the same issue. So I would enter V7 and disclose both. If your rule means "no benefit at all", V7 should not be entered as it stands.

---

## 3. Is everything from V1 to V7 preserved?

**Direct answer: no, and the brief's list of what is missing needs two corrections.**

- **The 30-minute coast-down was never in the submitted V3.** It is switched off there and on only in V4 and V5, which were never entered. V3's real "L1" is a feed-forward for occupant heat at 06:00. V7 keeps it in learned form.
- **The two most important gaps are not on the list.** Freeze protection was in V1 to V5, and V6 dropped it in its second round to pass its gates. The 180 kW cap on optional pre-heating was agreed on December 17 and never built.

| Missing feature | Realistic value on V7 | Tail risk | Verdict |
|---|---|---|---|
| Tank drain and 310 K idle | Under 0.1% | Low to moderate | Do not port |
| End-of-day coast-down | 0 to −0.2% | Low | Paper ablation, only if time allows |
| Two-stage holiday standby | About 0 | Low | Do not port. Full shutoff saves more once a holiday is confirmed |
| Multi-step planning | Unproven | Moderate | After the paper |
| **Freeze protection** | **Costs up to 3.9 points in the cold-heavy set, 0.6 on regular scenarios, nothing in mild or hot** | **Removes a real hazard** | **First experiment after Dec 22** |
| **180 kW cap on optional pre-heating** | **A cost, not yet measured** | **Removes the reliance on unbilled heat** | **Second experiment after Dec 22** |

**Why the tank drain is worth so little.** The tank loses heat slowly and still holds about 96% of it at 06:00. The "stranded" heat is mostly used the next morning. Even holding the tank at 310 K instead of 320 K through every idle hour would save about 0.09% on the largest boiler case.

**What V7 genuinely adds beyond the public notebook:** heat-pump detection, blind-building handling, two-sided stability limits, safer learning, the oscillation damper, the preheat latch, the no-shutoff guard and identical results across computers. That list is your contribution.

**Verdict: do not touch V7 now.**

---

## 4. Where the remaining energy goes

**First, a caution.** The "92% to 99.6% of loss is energy" figure was measured on V3. Nobody has measured it for V6 or V7. Rerun that census before quoting it.

### Direct answer to the owner

**Stop conditioning rooms with nobody in them.** Start with 13:00–19:00, when 42–45% of rooms are empty and a working method exists. Then take on 06:00–09:00, when 38–40% are empty and no working method exists yet.

### Legal levers still open, ranked

| Rank | Lever | Realistic gain on V7 | Evidence |
|---|---|---|---|
| 1 | Release rooms that are almost certainly empty | −0.6 to −1.0% overall, about −2% in mild climates | Measured in the public notebook: −0.8 points overall, −2.2 in mild |
| 2 | Choose morning lateness on purpose | −0.1 to −0.4% in cold and mild | Today's step sizes settle at "over 1 °C late" on about 3 mornings in 10. Nobody chose that |
| 3 | Rooms not yet occupied, 06:00–09:00 | −1 to −2% if solved, low odds | Perfect knowledge was worth more in the morning (−3.9%) than the afternoon (−2.7%), in one building over 5 days |
| 4 | End-of-day coast-down | 0 to −0.2% | See Section 3 |
| 5 | Tank, pump and water-temperature polish | Under −0.1% | See Section 3 |

**How sure must a release be?** In steady state, about 99.6% sure when the building is half full, by my estimate. That fits the notebook's 99.95%+ setting. Short releases that are quickly undone can tolerate less, which is why your own version still paid off in heating. Start in heating mode only.

### Hard physical floors

- Minimum fan pressure, 30% outdoor air, 10% damper opening and 35 °C supply air cannot be beaten.
- Together they act as a ventilation tax. Each unit of useful room heat needs 44% extra at 0 °C outside, 87% extra at −20 °C and 108% extra at −30 °C.
- Pre-dawn heating is therefore the most expensive heating of the day.

### Simulator and scoring quirks (disclose, never exploit)

- **Unbilled heat-pump heat.** The simulator bills at most 180 kW but delivers whatever is asked. V7 now gets about a quarter of its Fairbanks heat this way. No version's cloud results record it, because the monitor is dead.
- **Freezing an empty building is free.**
- **Discomfort between 5 and 10 °C is discounted.**

### The gap to the leaders

- **Against the public notebook, V7 is about level on local data:** −4.8% against −5.1%. The notebook's edge is its empty-room release, worth 0.8 points.
- V7 plus levers 1 and 2 reaches roughly −6% locally.
- Perfect knowledge of every empty room would take V7 to roughly 0.0089–0.0092, if local gains carried over one for one.
- **Scores of 0.0081–0.0085 are beyond anything the local evidence can explain.** I do not know how they are reached. Do not write that the leaders exploit bugs.

---

## 5. Roadmap to January 15

### Until Dec 22, 23:59 UTC

| When | Do this |
|---|---|
| Tonight | Sync round 3. Commit and push. Sign the rule. Write the credit note |
| Round 3 passes all seven checks | Launch the holdout **by 12:00**, not 18:00. The last one took about 50 minutes, and your own estimate for the Kaggle run is 5 to 6 hours |
| Round 3 fails | Stop. No fourth round. Go to the paper |
| Holdout passes everything | Submit V7 with credit. Finals: V7 and V3 |
| Holdout misses only on the tail, Rule B was signed first, and V7 meets it | Same entry. The paper says V7 failed its safety gate |
| Anything else | Keep V3 and V2 |
| 23:59, in every case | Stop coding. Select the two finals by hand on Kaggle |

- **Round 3 cannot change the leaderboard score.** It alters only the "no floor plan" mode, and the hidden test supplies floor plans.
- **Put the credit in the Kaggle notebook and a separate notice file.** Editing the V7 source would change its locked fingerprint. Credit the notebook (`fhjzwh`) and its earlier authors. Your notes list `zhk567`, `vitorhugobarbedo` and `nmindui`; check that against the notebook page. Include the licence and list your changes.
- **If you make the exception, record it:** the "benchmark only, never submitted" promise has changed, and why.
- **Report the oscillation gate both ways:** occupied hours, and all hours as first written.

### Paper, Dec 23 to Jan 13

**Working title:** *What the score does not see: auditing and repairing a public building controller.*

**Four contributions:**
1. A hidden instability in a public controller: cause, exact limit and repair.
2. More accurate physics can make the worst cases worse.
3. What the benchmark does not price: freezing, heat above 180 kW and the soft 5–10 °C zone. Show the score after closing each gap.
4. An honest account of three blocked versions, including the flaw in the rule that blocked them.

**Figures and tables:**
- **Figure 1.** V6's gain by climate, freeze protection on and off. The data already exist: cold −0.15 / −5.38, heat pump −4.68 / −8.96, mild −6.65 / −6.65, hot −2.29 / −2.29.
- **Figure 2.** The stability map, with one room before and after the repair.
- **Table 1.** V3, the public notebook, V7 and V7 with freeze protection. Columns: as scored, heat pump fully billed, coldest empty room.

**Runs needed, development data only, about two hours on the cloud worker:**
1. V7 with freeze protection, 29 scenarios.
2. V7 with V3's −7 °C floor, for a like-for-like comparison.
3. V7 with optional pre-heating capped at 180 kW, on the heat-pump buildings.
4. The public notebook's swings across all 29 scenarios. One building is confirmed so far.
5. V7's energy split, with all heat-pump heat billed.
6. Each V7 repair switched off in turn.

**Calendar:** runs until Dec 27, draft by Jan 4, outside read by Jan 8, submit by Jan 13. Before drafting, read the four Round 1 papers that already audit rewards and billing. The heat-pump quirk may not be new.

---

## 6. The three biggest blind spots

1. **"V6 and V7 are our own clean design."** They are a hardened version of a public one. *Fix:* credit it, then make the hardening the story.
2. **"A lower score means better control."** Part of the gain is a building left to freeze, and part is heat nobody is billed for. *Fix:* report every main result three ways: as scored, with freeze protection, and with all heat billed.
3. **"Our bench and our gates measure what we think."**
   - Past local gains shrank to 47–72% on the leaderboard. The public notebook's grew to 165% of its local gain. No climate mix explains that: the best possible is −6.2%, against −8.4% claimed.
   - So the 0.0094–0.0095 projection is a guess. I would say **0.0092–0.0098**, probably in the lower half, because V7 shares the public notebook's engine.
   - *Fix:* claim only local results in the paper, compute gates outside the controller, and keep every rule in git.

**Wording to change in the paper:**

| Avoid | Accurate version |
|---|---|
| "Clean-sheet rewrite" | "Derived from a public Apache-2.0 controller, with these changes" |
| "Zero waivers" | "Gate thresholds never changed. The process was amended three times on Dec 21, before any holdout step, and one gate's counter was narrowed" |
| "Provably stable" | "Stable in our linear analysis when a floor plan is available. Blind mode relies on a damper" |
| "57 of 57 wins" as leaderboard evidence | "57 of 57 on buildings from our own generator and the training set" |

On the second row: the rules allowed one repair round, one change, from four listed settings, by 18:00. Round 2 changed at least six things outside that list and launched after 18:00. Round 3 was not covered. Each step was authorised and dated, which is fine. The phrase is not.

On the third row: with a floor plan, none of 20,000 random plausible buildings went unstable. In blind mode, rooms under about 80 m² start beyond the limit when the 120 m² default is used. Rooms under about 27 m² stay beyond it.

---

## Corrections to the evidence dossier

| The brief says | The files show |
|---|---|
| Round 2 is running | Finished 19:10, failed the oscillation gate. Round 3 launched around 20:19 |
| Morning start-up tuning was the main source of V6's −5.09% | 3.92 of the 5.09 points come from switching off freeze protection |
| Tank drain won 6 of 6 boiler cases, −0.21% to −0.45% | Two different runs. The −0.45% run won 4 of 6 boiler cases, and its average includes two heat-pump buildings with no boiler tank |
| Perfect occupancy knowledge is worth −7.8%, −6.6% and −13.6% | Those are measured against a run the team had marked as broken. Against V3 they were −2.5%, −3.4% and **+2.5%**. The clean figure is −6.55% (one building, 5 days) |
| Room-by-room detection is permanently falsified | It won 6 of 6 heating and mild scenarios. It failed in cooling and in some unusual constructions |
| *(Project board)* V7 uses less unbilled heat than V3, 5.0% to 10.7% | It uses more: 25.6% against 21.7% in Fairbanks, 9.3% against 3.9% in Atlanta. I found no saved file behind the board's figure |
| Heat-pump gains come from detection and physics | Freeze protection off accounts for about half: −4.7% with it on, −9.0% with it off |

---

## How this was checked

**Independence.** Five other supervision reviews were already in the folder. I did not open them. I did see the board's short summary of their consensus.

**Read beyond the brief's list, all development data or source code:** V7 round 2 results, V6 rounds 1 and 2 results and rules, the V3 census data, the saved V6 cold-weather trace, the public notebook extract, the V2 to V5 source, planning notes, and four simulator source files.

**Ran locally, a few minutes each, no holdout and no writes to the project:**
- Nine days of V3, V7 and V7 with freeze protection on `proc_shift/b8_fairbanks_m18k`.
- Thirty days of V3 and V7 on the two heat-pump development buildings.
- Sixteen days of V6, V7 and the public notebook on `v2_cold_heavy_m15k`. Swings were measured from room temperatures, outside the controllers. V6 served as the known-bad case and V7 as the known-good one.
- Stability, tank-loss and penalty arithmetic.

The heat-pump measurement reproduces the V3 census exactly (755 steps, 722 kW, 8,619 kWh). Both controllers' scores match the cloud runs to six decimals. That also confirms round 3 behaves the same as round 2 on those two buildings.

**Key sources**
- Penalty curve: `base_setpoint_energy_carbon_reward.py`, zone productivity function.
- Heat-pump billing: `air_source_heat_pump.py:200-205`.
- Freeze switch: `reports/v6_preregistration.md:96-100`; V6 round 1 and round 2 summaries; `lead_tuner_v7.py:443`.
- Public notebook overlap: `optsplitv4_extracted.py:142-143, 426-427, 548-583` against `plant_solver_v7.py:38-61, 266-337` and `observer_v6.py:758-767`.
- Never-submit promise: `reports/v5_preregistration.md:104`.
- Oscillation counter: `observer_v7.py:842-858`; gate text in `reports/v7_preregistration.md`, Section 3.
- Better of two finals: `reports/submission_decision.md:7`.

**Not checked**
- Whether the public notebook swings on other buildings or on Kaggle's machines. With its room release off, the same test showed smaller swings (2.5 °C).
- The notebook's claimed 0.00916, and Kaggle's current rules on finals and public code.
- A like-for-like freeze comparison. V6's protection holds about +6 °C, stricter than V3's −7 °C, so the cost quoted is the price of the stricter version.
- Intent. The overlap looks like a coding agent's port that nobody flagged. I have no evidence either way.
