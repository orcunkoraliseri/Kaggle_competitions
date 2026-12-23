# Post-V8 Review and V9 Decision (Claude Opus 5.6)

*23 December 2026. Independent, read-only review. This file is the only thing added to the project. No holdout episode was opened, no cluster or cloud job was started, and the building simulator was never stepped. Every V9 number below is therefore a projection, not a result.*

---

## Decision page

**Bottom line.** Stop coding today and start the paper. V8 was rightly stopped, its faults are now understood, and most of them can be fixed. But the fixes make the controller safer, not better, because they give back part of the gain. Even a detector that never made a mistake would land between about 0.0091 and 0.00925. The public notebook already scores 0.00916, the first prize line is far beyond that at 0.00845, and I found no paper draft in the project folder.

**What changes the picture**

1. **One specific mistake explains every two-person failure.** When two people share a room and one leaves, the detector sometimes decides the room is empty. All 36 of V8's wrong releases in two-person rooms were half-empty rooms like this. So were all 20 of the original notebook's.
2. **The most expensive mistakes are somewhere else.** Two wrong releases in the 30-room, one-person building caused about 60% of all the comfort V8 lost on the balanced 30. Both began at 16:50 with seven people left in the building. The depth limit and the cooling fix would not have prevented them.
3. **The overnight swings are not the detector's doing.** The whole increase sits in building 5 and goes with longer night cooling, which is a V7 feature.
4. **The rounding drift is harmless and can be tested away.** On one machine type V7 repeats bit for bit in 29 scenarios out of 29. Between two full runs of V8, the pooled result moved by 0.007 percentage points.
5. **Stopping is the only choice that is safe under both readings of the final-entry rule.** The organisers' paper says the latest valid upload is the entry. V7 is already that upload. If the paper is right, V3 protects nothing.

**What to do**

| When (UTC) | Do this |
|---|---|
| Today | Owner reads the final-entry rule on Kaggle's Rules page. If it lets you choose finals, select V7 and V3 by hand. Upload nothing more. Mark V8 closed |
| 24 to 27 Dec | Paper runs on Speed with frozen controllers only, including one pass over `fresh_v8-24` (section 6) |
| 4 Jan | Complete draft |
| 8 Jan | Outside read finished |
| 13 Jan | Submit on OpenReview. The official site says 15 January and gives no time zone |

---

## 1. What went wrong with V8

**The verdict was right.** The tail gate alone justifies it. On the 14 stress scenarios, steps more than 3.5 K outside comfort with someone in the room went from 1 (V7) to 72 (V8). The brief does not mention that number.

**On score alone, V8 was still the better bet.** On the balanced 30 (development scenarios, half with one person per room and half with two) it was 2.04% better, won 28 of 30, and never went beyond 3.45 K. All three cold spikes happened in invented buildings outside the organisers' range. Stopping V8 probably cost you about 0.0002 on the leaderboard, and no prize.

### The mistake behind the wrong releases

A *wrong release* means heating or cooling is cut in a room that still has someone in it. I replayed the organisers' arrival and departure model for all 22 scenarios where this happened. The replay matched the recorded peak head-count in every one, and someone was inside at every step of all 47 mistakes.

| | Two people per room | One person per room |
|---|---|---|
| Wrong releases | 36 | 11 |
| What had happened | In all 36, one of the two had left and the other had stayed | The only occupant was still there. Either another room's departure was credited to this one, or the arrival was never noticed |
| Could it be chance? | No. About a quarter of occupied rooms still held both people, so the odds are about 1 in 60,000 | – |
| Share of the comfort lost on the balanced 30 | 27% | 73% |

The code shows why. The check that asks for evidence of a departure is satisfied by *half* a departure, whether the room holds one person or two (`release_sensor_v8.py:3285`). A latch then keeps the room released until the building empties (`:3322`). What the brief calls "no re-check" is a deliberate setting in the notebook, not something our wrapper forgot.

### Every failure, classified

(a) is a fixable wrapper flaw, (b) a flaw in the detector itself, (c) a badly written gate.

| Failure | Type | What the evidence shows |
|---|---|---|
| Tail: 5.18 K in the light-steel building | **(b)**, made worse by **(a)** | A half-empty room, released with no floor and latched for 5.3 hours. Our wrapper set no depth limit |
| More than 1% wrong releases in 3 of 50 | **(b)** and **(c)** | Real mistakes, wrong yardstick. V8 still beat V7 in two of the three. The gate missed `c2/building_train_2/singapore_1`, where V8 lost 0.45% |
| +1.63% in Singapore, building 5 | **(b)**, made worse by **(a)** | On its own the notebook made 2 mistakes there and *beat* V7 by 0.82%. Bolted onto V7 it made 7 to 8 |
| Equivalence, 1.4e-5 | **(c)** | Frozen V7 fails the same 1e-9 test in 2 of 30 scenarios |
| 1.9 times slower | **(a)** | 56% to 64% of the added time is the discarded plant calculation |
| Slower than 10 ms per step | **(c)** | Our own rule. The gateway allows 60 seconds per step, and full V8 episodes took no longer than V7's (24 against 25 minutes on average) |
| Overnight swings, +23.2% | None of the three | V7's night cooling, in one building. See section 3, answer 4 |

**Why a flat 1% limit was the wrong yardstick.** A release saves energy and a mistake costs comfort, so each scenario has a break-even error rate. I computed it from each scenario's own measured savings and losses.

| Scenario | Break-even | V8's actual rate |
|---|---:|---:|
| Singapore, building 5, two people | 0.28% | 1.11% |
| Singapore, building 2, two people | 0.23% | 0.40% |
| Denver, building 8, one person | 0.19% | 0.12% |
| Light steel, Minneapolis | 1.6% | 1.3% |
| Curtain wall, Fairbanks | 2.2% | 1.2% |

The 1% limit was about four times too loose for Singapore and too strict for deep cold. It came from the 22 December review, which this same model wrote, so that error is mine.

### Why the light-steel building reached 5.18 K

1. On day 25 one of the two people in room 8 left. Fifteen minutes later, at 13:35, the detector marked the room empty.
2. The release was deep. Only the detector's cautious tier stops at 4 K. Its confident tiers allow 8 K and 25 K, which in practice means no floor.
3. The latch held it until 18:55, which is 64 steps.
4. Room air is light, so in deep cold it drops about 2.7 K in the first half hour. After that it follows the slowly cooling floor slab and creeps down by roughly half a degree an hour. These speeds come from the room model in section 3, which fits the recorded cold drifts.
5. V7's own protection never acted. Its extra penalty for large misses starts 3.5 K below the *target*, and V8 had lowered the target.

So the cause is depth multiplied by time, not light steel as such. The *heavy* building in Fairbanks reached 3.97 K the same way in 3.9 hours.

### Why Singapore building 5 lost money

- **Half-empty rooms were released eight times**, once for more than five hours. Two days (18 and 19) account for 1.4 of the 1.63 points.
- **The detector is more trusting in cooling weather.** Its lightest cooling tier accepts 40% certainty about the room itself, against 60% in heating (`:3389`, `:3404`). It relies on the building head-count for the rest.
- **There is little to win.** A released room-step there saves 13 to 22 times less than in building 8's one-person Denver and Phoenix months. V8 saved 0.56% and lost 2.19% in comfort.
- **Depth was not the problem.** The worst room drifted 2.2 K, so a 2.5 to 3 K limit changes nothing here.
- **The graft made it worse.** Across Singapore buildings 2 and 5, the notebook alone made 8 mistakes and V7 plus the detector made 21. I do not know the full reason. False readings roughly tripled in building 2 but not in building 5.

### Two more faults nobody had listed

1. **The safety promise is not true as coded.** The pre-registration says any detector fault returns the building to plain V7. But the detector catches its own errors internally (`:679`, `:1558`) and can carry on with its last release flags. I forced an error inside it on made-up inputs: it swallowed 11 errors in a row, V8's fault counter stayed at 0, and three rooms stayed released. V8's own fault test passes because it breaks V8's room map, not the detector. Stage 8A did not save the counter that would show such errors, so "zero sensor failures" is unproven.
2. **Released rooms can force the air handler on.** V7's must-run rule still measures cold rooms against the normal comfort band (`plant_solver_v7.py:451`). An empty room that is meant to be cold can trigger it. The effect on energy was not recorded.

---

## 2. Go or no-go

**`STOP_CODING_PIVOT_PAPER_NOW`**

| | V9 for Slot A | The paper |
|---|---|---|
| Likely result | 0.0091 to 0.0093, most likely about 0.0092 | A finished paper with a clean negative result |
| Chance of passing its own gates | about 40% | – |
| Chance of ending above V7 | about 35% | – |
| Chance of beating the public notebook's 0.00916 | about 15% | – |
| Chance of any prize | under 0.5%, since it needs 0.00845 | roughly 10% to 15% |
| Expected cash | about zero | roughly $80 to $125 |
| What you keep | 140 to 230 places on the board | A citable paper |

**These odds are my judgement, and you should discount them.** The 22 December review came from this same model and gave V8 a 9-in-10 chance of passing Stage 8A. It had never run the detector on the stress or no-floor-plan scenarios, and that is where most of the failures came from.

**Why below 0.0090 is out of reach.** If every mistake disappeared and nothing else changed, V8 would gain 2.45% on the balanced 30. That is the ceiling. It gives 0.00925 measured from V7's leaderboard score, and about 0.0091 measured from the notebook's.

**Why the answer changed since 22 December**

- Then, the detector looked like a free 2%. Now every fix costs part of it.
- Half of the V8 work was needed for the paper anyway: the corrected notebook runs and the balanced 30. That half is done.
- V8's lock says one attempt and no repair round. A V9 built on the same detector is that repair round under a new name.
- V5, V6, V7 and V8 were each going to be the last version.

**What V9 would cost.** The runs are cheap, about 80 CPU-hours. The real cost is your attention, in the first of the three weeks left, while the paper has no draft.

**About the money.** The official site confirms 12 final paper awards: $3,000, $1,750, $750 and nine of $500. The project's notes count about 162 accepted Round 1 papers that may still compete. Write the paper because it lasts, not for the cash.

**What would change my mind.** Two things together: Kaggle's Rules page says you choose your finals, *and* a complete paper draft exists by 4 January. V9 would then cost little and could not replace V7. Give it three days, ending 7 January at 23:59 UTC.

---

## 3. If you build V9 anyway

The smallest V9 worth building is V8 with three edits and two repairs, in a new `src/sb_ctrl_v9/` package so that V7 and V8 stay frozen. It projects to about **−1.7%** on the balanced 30, against V8's −2.04%.

| Rank | Change | Where | Effect | Risk |
|---:|---|---|---|---|
| 1 | Limit release depth to 3.0 K, heating and cooling | `switched_mpc_v12.py`, after `read_release_depths` | Wrong-release peaks stay near 3.5 K. Keeps about 95% of the gain | Low |
| 2 | No release in cooling weather when rooms hold two people | Same file, using V7's warm flag and the learned people per room | Removes all regressions on the balanced 30. Costs 0.21 points | Low to medium: chosen after seeing the results |
| 3 | Skip the detector's plant calculation | Override `_dispatch_core` to return its "off" plan | About 1.3 times V7's time instead of 1.7 to 1.9 | Very low: release flags must stay bit-identical |
| – | Repair: log swallowed errors, and drop to V7 on the first one | After each detector call | None on score | None |
| – | Repair: use the widened band in the must-run rule | Override `_read_comfort_bands` | Small and unmeasured | Low |

### Answers to the five questions

**1. Depth limit.** Use one fixed number, 3.0 K. Do not scale it by weather or cooling rate, because each extra knob is another chance to overfit. I built a small two-part room model and fitted it to the five recorded cold drifts (2.5 to 2.9, 4.0, 4.0 and 5.2 K recorded, 2.7, 3.5, 4.3 and 4.8 K modelled).

| Depth limit | Saving kept in deep cold | Saving kept elsewhere | Projected balanced 30, limit alone |
|---|---:|---:|---:|
| None (V8) | 100% | 100% | −2.04% |
| **3.0 K** | 80% | about 100% | **−1.9%** |
| 2.5 K | 68% | about 98% | −1.8% |
| 2.0 K | 55% | about 93% | −1.7% |

**2. Cooling and two-person mistakes.** Switch release off for that combination.

| Rule | Balanced 30 | One person | Two people | Scenarios worse than V7 |
|---|---:|---:|---:|---:|
| V8 as built | −2.04% | −2.77% | −1.31% | 2 |
| No release in any cooling month | −1.29% | −1.68% | −0.90% | 0 |
| **No release in cooling with two people** | **−1.83%** | −2.77% | −0.90% | **0** |

It also removes 24 of the 25 two-person mistakes on the balanced 30. The alternatives are weaker:

- **Re-checking later** is unlikely to help. The head-count still adds up after a mix-up, so little new evidence arrives until the person leaves. The 22 December review tried it on the costly Denver case and nothing changed.
- **A two-hour limit** would throw away 40% to 50% of the useful release time, right and wrong alike.
- **Higher certainty** was also tried. It made fewer mistakes and saved less.
- **Requiring both departures** before releasing a two-person room is the principled fix, because it targets the actual fault. It is untested, and two earlier detector repairs made things worse. It suits the paper better than an entry.

**3. Speed.** Skipping the plant calculation is clean, because V7's real action overwrites the detector's record anyway. Expect about 1.25 to 1.35 times V7, not 1.1 to 1.2. The remaining cost is the head-count calculation, which you need.

**4. Overnight swings.** Building 5 accounts for +249 room-steps. All other buildings together fell by 10.

- **Mechanism.** Released rooms end the day warmer, so V7's night cooling runs longer. It ran longer in all eight building-5 cases that use it. The night cooling opens and closes each room's damper at a single temperature with no gap between on and off (`plant_solver_v7.py:497`), so rooms flip back and forth around it. The diagnostic's deeper night cooling doubled the swings, from 1,000 to 1,982.
- **Fix.** Once a room reaches its night target, leave it alone until morning. That is about five lines. I expect it to remove most of the increase, but it is untested.
- **Recommendation.** Leave it out of V9 and disclose it. It is V7's behaviour, it happens when nobody is in the building, and it should not affect comfort.

**5. Anything beyond release?** No. The 3.79 K Atlanta case is one holdout episode, so tuning to it would spoil the holdout. Live pricing by head-count is worth nothing unless you know who is where. Morning timing and finer plant settings were each worth 0.2% or less in earlier tests.

---

## 4. V3 and the second slot

**V3 is not a safety hedge any more.** V7 beat it in all 57 holdout episodes, by at least 0.9% each time, so none of those buildings or climates favoured V3. On `fresh_v7-24`, V3 had 64 steps above 5 K and V7 had none. V3 is ahead only on things the score ignores: warmer empty rooms, less unbilled heat-pump heat, and code that owes nothing to the public notebook.

| If Kaggle's rule is | Finals V7 and V3 | Finals V9 and V7 |
|---|---|---|
| **Latest valid upload counts** (organisers' paper, section 2.1) | V7 counts. V3 is worth nothing | V9 counts alone. V7 gives no protection |
| **Best of two you choose** | V7 counts. V3 would have to win the 30-scenario average, which I put below 1 in 1,000 | V7 protects you from a bad V9 |

- **Keep V3 in the second slot.** It costs nothing. Its one real use is insurance if V7 were ever challenged over its licence, and only if you can choose finals.
- **Do not improve V3.** A clean-room upgrade would need more than 5% just to match V7.
- **If a V9 ever passes,** the pair becomes V9 and V7.
- **Do not enter the public notebook instead.** It would probably score as well as anything you can build in time, but it is someone else's work and it weakens the paper.

---

## 5. Rounding, the untouched bank, and the gates

### The rounding drift

**It comes from the machine type, not from chance.** V7's Stage 7A rounds 2 and 3 ran on matching 32-processor cloud machines and agree bit for bit in all 29 scenarios with a floor plan, including all eight cooling months. Speed mixes processor types. There, seven of those eight cooling months differ in about the tenth decimal place, and none of the other 21 does.

**V8 amplifies it, but not in a way that matters.** Its scores moved by more than 1e-7 in 10 of 30 scenarios, because tiny differences tip yes-or-no decisions. The largest shift was 0.27 points in one scenario, and the pooled shift was 0.007 points. What it did do was push one knife-edge gate over its line: Singapore building 5 went from 0.9993% to 1.106% wrong releases.

**Inside the controller:** add nothing. No margin makes a threshold immune to rounding. You can only make a flip cheap, and the depth limit does that.

**On Speed:**

- Run every arm of a scenario in one job, on one node, and use a single processor type for the whole stage.
- Force the same maths routines everywhere (`OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES`). Feature names depend on the NumPy version, so list them with `numpy.show_runtime()` on a compute node first.
- Record the processor model in every result file.
- Before relying on it, run one three-day cooling case on three node types and require identical results.

**A small finding for the paper.** The organisers write that results repeat "bit for bit, across processes and machines". Our cooling months do not. To learn whether the simulator or our controller is responsible, replay one saved set of actions on two node types.

### Can V9 use `fresh_v8-24`?

**Yes, once.** No controller has taken a step on it, so nothing about it has shaped V9. The conditions are: V9 and its rules are locked first, the bank's fingerprint is re-checked, every arm runs in a single pass, and the paper says V8's lock originally reserved it. If the paper runs open it first, as I recommend, any later V9 needs a new bank from the same builder with new seeds.

### Gates

Score gates use only scenarios inside the organisers' range. The 14 stress scenarios can veto on temperature, never on score.

**Stage 9A: 50 development scenarios, V9 and V7**

| Gate | Rule | Would V8 have passed? |
|---|---|---|
| **Same code** | With its additions switched off, the package reproduces V7 bit for bit on three cooling and two heating episodes, on one processor type | Probably (its prototype did, on a short run) |
| **Benefit** | Balanced 30 at least 1.5% better, one-person half 2.0%, two-person half 0.5%. Unchanged from V8 | Yes |
| **No harm** | No balanced-30 or no-floor-plan scenario more than 1.0% worse than V7 | **No** (+1.63%) |
| **Tail** | On all 50: no more steps above 5 K than V7, and no wrongly released room beyond 3.5 K | **No** (4 steps, 5.18 K) |
| **Cost of mistakes** | Comfort given back is at most 25% of the energy saved, on the balanced 30 and on the stress set | Yes (16% and 22%) |
| **Clean run** | Zero swallowed detector errors, and full episodes at most 10% longer than V7's | Unknown (not logged) |

**Stage 9B: `fresh_v8-24`, one pass.** Use V8's locked rules B1, B2, B3 and B5 exactly as written, since they were set for this bank before anyone saw it. Drop B4: `pooled-33` would be on its seventh use, so it is no longer a test, and skipping it saves 66 runs.

**Why rounding cannot trip these.** The single-scenario limit of 1.0% is almost four times the largest shift seen in one scenario. The pooled limits are at least 30 times the shift in the group they apply to. Overnight swings are reported but never gated.

---

## 6. Roadmap

A Stage 8A run took about 25 CPU-minutes on average, and the slowest took under two hours.

### Recommended: the paper

| When | Runs | Why the paper needs it |
|---|---|---|
| Today | – | One page of rules for the runs below, committed first. It says what will be compared, that everything is reported, and that nothing is uploaded because of it |
| 24 to 27 Dec | V7 with its built-in freeze protection on, 50 scenarios | Second of the three required accountings |
| 24 to 27 Dec | V3 on 50 scenarios, notebook on the 20 it has not run | Completes the main table. Older V3 runs have no one-person cases |
| 24 to 27 Dec | V3, V7, the notebook and V8 on `fresh_v8-24`: 96 runs, one pass | The only clean test with one-person buildings. It also shows whether your stop rule made the right call |
| 24 to 27 Dec | V7 and V8 on the light-steel building with temperatures saved: 2 runs | The paper's opening figure |
| In every run above | Save the heat-pump heat that is never billed | Third accounting, at no extra cost |

In total that is 218 runs, about 90 CPU-hours. Opening the bank needs owner sign-off, because V8's lock reserved it for Stage 8B.

### Only if you overrule me: V9

| Step | Runs | Stop if |
|---|---:|---|
| 0. Rules page read, complete draft exists, owner signs | – | Any is missing |
| 1. Build the version in section 3. Lock `v9_preregistration.md` and the code fingerprint before its first run | – | Anything changes afterwards |
| 2. Stage 9A: V9 and V7 on the 50 development scenarios | 100 | Any gate fails |
| 3. Stage 9B: V9, V7, V3 and the notebook on an untouched bank, one pass | 96 | Any gate fails |
| 4. Gateway match, notice, licence text, sign-off, upload | – | It is past 7 January, 23:59 UTC |

I left out the diagnostic round on purpose. With one version there is nothing to choose between, and every extra look at the same 50 scenarios is another chance to overfit. There is no waiver, no repair round and no V10.

**Speed rules for either path.** Use `sbatch` only, with `-p ps -t 7-00:00:00`, names starting `sb_`, and `umask 077`. Stay at or under 32 CPUs across running *and* waiting jobs of all projects, checked before submitting. Pin maths threads to 1, request memory explicitly, and keep caches in `$SLURM_TMPDIR`. Run no Python, installs or unpacking on login nodes. Use one watcher per job, and never touch other projects' jobs. Do not run batches on the Mac or Google Cloud.

---

## 7. The paper

**Title.** Keep the planned one: *What the score does not see, and what our own test bank did not see.*

**The story.** We repaired a public controller, added the public leaderboard's favourite trick, and our own locked tests stopped it. Here is exactly why.

| Claim | Evidence |
|---|---|
| A public controller hides a temperature swing, and V7 removes it | Exists, with the notebook's real settings. In working hours the notebook swings by more than 1.5 K in 6 of the balanced 30 (worst 4.3 K). V7 does in none (worst 0.9 K) |
| A lower score is not always better control | Needs the freeze-protection runs |
| Our test bank missed half of the likely buildings | Exists. The notebook leads V7 by 0.9% with two people per room and 2.5% with one |
| Empty-room detection fails in one explainable way | Exists, new here: 56 of 56 two-person mistakes were half-empty rooms |
| The cost of a mistake depends on who is left | Exists. One wrong release cost 6.6% of a month's score in a building with seven people left |
| Pre-registration did its job | Exists. V8 failed on development data and never reached its holdout |

**Main table.** Rows: V3, the notebook, V7, V7 with freeze protection, and V8. Columns: as scored, with all heat-pump heat billed, and coldest empty room. That covers the three required accountings.

**Opening figure.** Room 8 on day 25: people inside, temperature, and the moment the detector decided it was empty.

**Do not write these.** Three of the brief's four "free" findings need correcting first.

| Tempting | Accurate |
|---|---|
| The detector causes 5 K failures in *lightweight* buildings | It allows deep, latched releases. A heavy building reached 4.0 K. All three cases lie outside the organisers' range |
| It makes 8 to 9 repeated mistakes in tropical offices | Five of the nine in building 2 are one burst at 18:00 on the second working day, and the notebook alone makes the same burst. The rest became more common after our graft |
| It raises overnight swings by 23% | The increase is in one building and follows V7's night cooling |
| Rounding flips change the result | They change single decisions. The pooled effect is 0.007 points |

**One optional experiment, after the draft.** Test "both departures seen" on development data and report how many of the 36 mistakes it removes. It is for the paper only and never becomes an entry.

---

## 8. The three traps

1. **"V9 is a new version."** It is the repair round V8's lock ruled out, tuned on the same 50 scenarios. Honouring the stop is worth more to the paper than 0.0002 on the board. *Do instead:* close V8 today.
2. **"Fixing V8 makes it better."** It makes V8 safer and slightly weaker. The ceiling is about 0.0091 to 0.00925, level with a notebook anyone can copy, and the prize line is 0.00845. *Do instead:* judge V9 against 0.00916, not against V7.
3. **"The paper is safe money and V3 is our safety net."** No draft exists in the project folder, the field is crowded, and nine of the twelve awards are $500. V3 may count for nothing. *Do instead:* read the rule today and start writing today.

**Bluntly: yes, chasing another 2% to 3% is a distraction.** It has almost no chance of winning anything, and it uses the days the paper needs.

---

## Required final summary block

1. **`VERDICT:`** `STOP_CODING_PIVOT_PAPER_NOW`
2. **`V9_HARD_STOP_UTC:`** `NONE` (no V9. If you overrule this after a complete draft exists: `2027-01-07 23:59 UTC`)
3. **`V8_FAILURE_ROOT_CAUSES`**

| Failure | Exact Stage 8A evidence | Root cause category | Fixable in 2 days or less? |
|---|---|---|---|
| `A4` tail | `v2_light_steel_minn`: 5.18 K, 4 steps above 5 K against 0. Stress set above 3.5 K: 72 steps against 1 | Detector, plus Wrapper (no depth limit) | **Yes:** 3.0 K limit |
| `A3` wrong releases | 1.295%, 1.190% and 1.106% in 3 of 50. All 36 two-person mistakes were half-empty rooms | Detector, plus Gate (flat 1%) | **Partly:** no two-person cooling release, and gate on cost. The detector fault itself: no |
| Singapore regression | `c2/building_train_5/singapore_4` +1.63%: saved 0.56%, lost 2.19% | Detector, worse after the graft | **Yes:** same change |
| Costly late mistakes | `c1/building_train_8` Denver and Phoenix, day 11, 16:50: about 60% of all comfort lost | Detector | **No:** research problem |
| `equivalence` | 1.42e-5. V7 itself moved up to 5.9e-9 | Gate | **Yes:** one processor type, bit-exact check |
| `A5` speed | 1.9 times V7, 26 of 50 above 10 ms | Wrapper, plus Gate (self-imposed) | **Yes:** skip the plant calculation, about 1.3 times |
| Overnight swings | 1,268 against 1,029, all of the increase in building 5 | Neither: V7's night cooling | **Probably:** about five lines. Disclose instead |
| Swallowed errors (new) | Not logged in Stage 8A. In a forced test the detector hid 11 errors and V8 counted 0 | Wrapper | **Yes:** log them and drop to V7 |

4. **`V9_PROPOSED_CHANGES`** ("Keep" applies only if V9 is reopened)

| Rank | Target | Change | Expected LB gain | Risk | Keep/Kill |
|---:|---|---|---|---|---|
| 1 | V7 (Slot A) | V8's detector with a 3.0 K depth limit | −1.9% alone | Low | Keep |
| 2 | V7 (Slot A) | No release in cooling with two people per room | −1.7% together with rank 1 | Low to medium | Keep |
| 3 | V7 (Slot A) | Skip the discarded plant calculation, log detector errors, fix the must-run band | 0 | Very low | Keep |
| 4 | V7 (Slot A) | Require both departures in two-person rooms | Unknown | Medium | Paper only |
| 5 | V7 (Slot A) | Night-cooling hysteresis | About 0 | Low | Kill, disclose |
| 6 | V7 (Slot A) | Re-check, time limit, head-count pricing, finer plant settings | 0 or negative | Medium | Kill |
| 7 | V3 (Slot B) | Any improvement | Cannot catch V7 | High | Kill. Keep V3 as it is |

5. **`STAGE_9A_9B_GATES:`** no waivers, one processor type, the first complete run counts

| Stage | Benefit | Harm | Tail | Integrity |
|---|---|---|---|---|
| **9A**, 50 development scenarios | At least 1.5% pooled on the balanced 30, one-person half 2.0%, two-person half 0.5% | No in-range scenario over 1.0% worse. Comfort given back at most 25% of energy saved | Steps above 5 K no higher than V7. No wrongly released room beyond 3.5 K | Additions off equals V7 bit for bit on 5 episodes, zero swallowed errors, episodes at most 10% longer |
| **9B**, `fresh_v8-24`, once | At least 1.0% pooled, at least 18 of 24 wins, both halves better | No episode over 5.0% worse | At most 2 of 24 peaks above 3.5 K, none above 8 K. Steps above 5 K at most the larger of V7's total and 24 | All episodes complete, speed and gateway match as in V8's B5. `pooled-33` dropped |

---

## How this was checked

**Read:** the Stage 8A and diagnostic result files (100 and 180 runs), V8's pre-registration, V7's Stage 7A results and Stage 7B summary, the V7 and V8 controller code, the simulator's reward and occupancy code, the grading gateway, the project board, and the 22 December review. Online: the organisers' paper (arXiv 2610.18511) and the official competition page.

**Ran on the laptop, outside the project folder:**

- *Occupancy replay.* Only the organisers' arrival and departure draws, on development scenarios.
- *Timing split.* V7 and V8 fed with made-up readings for three days in each of three buildings. It is good for shares, not for absolute speed.
- *Fault test.* One error forced inside the detector, on made-up readings.
- *Room model.* Four fitted numbers against five recorded drifts, so treat the depth-limit table as an estimate.

The simulator was loaded but never stepped. No project file changed apart from this one.

**What I could not check**

- Any V9 result. Nothing here replaces running it.
- Kaggle's Rules page. It has to be read by hand.
- Why V7 makes the detector less accurate in Singapore.
- Whether the rounding drift starts in the simulator or in our controller.
- Whether the detector ever hit an internal error during Stage 8A.
- Whether a paper draft exists outside the project folder.
