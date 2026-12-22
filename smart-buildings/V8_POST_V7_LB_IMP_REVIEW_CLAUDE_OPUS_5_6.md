# Post-V7 Review and V8 Decision (Claude Opus 5.6)

*22 December 2026. Independent, read-only review. Nothing in the project was changed apart from adding this file. No holdout episode was opened, and no cluster or cloud job was started. The last sections list what I read, what I ran and what I could not check.*

---

## Decision page

**Bottom line.** Build V8, with one main addition: stop heating and cooling rooms that have emptied after 13:00. Stop coding on 26 December whatever the result, then write the paper. Expect roughly 0.0091 to 0.0093. That beats V7 and lands level with the public notebook's 0.00916. It will not reach prize money.

### What changes the picture

1. **Our test banks miss half of the likely hidden buildings.** The organisers' generator gives each building either 1 or 2 people per room, with equal odds. Every development scenario and every fresh holdout we built has 2.
2. **That is where the public notebook pulls ahead.** With 2 people per room it beats V7 by 1.0%. With 1 it wins by 2.6%, or 3.4% if the arctic case is left out. The real leaderboard gap is 3.4%.
3. **The fix is available, and I tested it.** I built the proposed V8 in a scratch copy and ran it for full months on development buildings. It beat V7 in all 11 tests, by 2.5% on an even mix of one- and two-person rooms. Against the public notebook it was about level: ahead on building 8, behind on building 5.
4. **Our benchmark of the notebook used the wrong settings.** It never applied the tuned values from the notebook's last cell. The effect on two-person results is small, but every `OptSplitV4` number in the project needs rerunning before the paper quotes it.
5. **Check one rule before uploading anything.** The organisers' paper says the *latest* valid submission is the official entry. If so, V3 is not a safety net, and a careless upload could replace your best one.

### The plan

| When (UTC) | Do this | Stop if |
|---|---|---|
| 22 Dec | Read Kaggle's rules on final entries. Correct the notebook's settings. Give V8's own test runner the two correct field names (Corrections table). V7's scripts stay frozen | – |
| 23 Dec | Make the one-person versions of the development buildings. Run the balanced 30, about an hour on the cloud worker | A stop rule in Section 4 is hit |
| 24 Dec | Build `src/sb_ctrl_v8/`. Lock the rules. Generate `fresh_v8-24` without running it | Stage 8A fails |
| 25 Dec | One holdout run | Any Stage 8B gate fails |
| 26 Dec, 23:59 | Package, check against the grading gateway, upload once. **Coding ends here in every case** | – |
| 27 Dec to 13 Jan | Paper only | – |

All runs follow the cluster and cloud rules in the evaluator prompt.

---
## 1. Go or no-go

**Go, with one main lever and a hard stop.**

| | V8 as proposed | The paper |
|---|---|---|
| Effort | 4 days (22 to 26 December) | 18 days (27 December to 13 January) |
| Likely result | 0.0091 to 0.0093, about rank 280 to 440 | A finished paper with a stronger story |
| Chance of beating V7 | about 90% | – |
| Chance of beating the public notebook's 0.00916 | about 50% | – |
| Chance of a top-8 cash place (0.00845) | under 1% | – |
| Expected cash | about zero | roughly $60 to $200 |

The odds are my judgement, informed by the tests below.

**What the proposed V8 did in full-month tests**

| Change against V7 | Public notebook | V8 as proposed |
|---|---:|---:|
| 2 people per room, building 8, five climates | −1.0% | −1.9% |
| 1 person per room, building 8, five climates | −2.6% | −3.0% |
| **Building 8, both together** | **−1.8%** | **−2.5%** |
| 1 person per room, building 5, Atlanta | −3.7% | −2.8% |
| 2 people per room, building 5, Atlanta (detector only) | −1.5% | −1.1% |
| Tests better than V7 | 10 of 11 | 11 of 11 |

*Minus means better than V7. The proposed V8 is V7 plus three additions: the notebook's empty-room detector, later and deeper night cooling, and a longer wait before a small building is called empty.*

**Why not skip it?** The main missing piece is known, already written and licensed for reuse. V8 beat V7 in all 11 full-month tests. About half of the work, rerunning the notebook correctly on a balanced set, is needed for the paper anyway.

**Why not do more?** Nothing else I tested is worth more than about half a percent overall. V5, V6 and V7 were each declared the last version, so the stop date has to be real this time.

**Why not simply enter the public notebook?** It would score 0.00916 for no work. But it is someone else's result, it is weaker than V7 plus the detector in hot two-person buildings, and it gives the paper nothing.

**Hard stop: 2026-12-26 23:59 UTC.** If V8 has not passed its holdout by then, V7 stays.

---

## 2. Where the gap comes from

### (a) Why the notebook leads V7 by 3.4% on the board but only 0.3% to 0.9% on our bench

**It is not a different mix of the scenarios we already have.** I searched for any weighting of our development scenarios that would reproduce the real scores of V3, V7 and the notebook together. None exists. Using only scenarios inside the organisers' stated range, the best any mix can do is a 0.7% gap.

**The biggest cause I found is the number of people per room. On average it explains about half of the gap.** I took development building 8, changed only that one setting, and ran full 30-day episodes:

| Climate | Notebook vs V7, **2 people per room** | Notebook vs V7, **1 person per room** |
|---|---:|---:|
| Singapore | +0.8% | **−4.2%** |
| Phoenix | −1.1% | **−2.8%** |
| Denver, summer | −4.1% | **−4.4%** |
| Fairbanks | −1.0% | **−1.9%** |
| Atlanta, winter | −0.9% | **−2.6%** |
| **Pooled** | **−1.0%** | **−2.6%** |
| Pooled without Fairbanks | −1.0% | **−3.4%** |

*Minus means the notebook scores better.*

A second development building (building 5, 79 rooms, Atlanta in late summer) shows the same pattern: −1.5% with two people per room, −3.7% with one.

**Why it matters.** With one person, a room is empty the moment that person leaves. With two, both must leave. From 13:00 to 19:00, rooms stand empty about 60% of the time with one person and about 40% with two. V7 conditions them all until 18:55. With six hidden buildings drawn at equal odds, the chance that all of them have two people per room is under 2%.

**How the other explanations did**

| Explanation | Verdict |
|---|---|
| Milder or different climate mix | Not enough by itself. No mix of our scenarios gets there |
| Boilers against heat pumps | Works the other way. V7's best results are on heat pumps, and the organisers' generator does not make any |
| Notebook features other than release | None. With release switched off, the notebook is 0.35% *worse* than V7 |
| Our benchmark ran the notebook with the wrong settings | True, and it needs fixing, but it moves the two-person result by only 0.2 points |
| The board shows a rotating subset | Possible contributor. I cannot measure it |

**What is still open.** With an even split of one- and two-person buildings I expect a gap of 1.8% to 2.2%, not 3.4%. The full 3.4% fits if the scenarios now on the board are mostly one-person buildings outside the arctic. I would therefore expect the notebook's lead to *shrink* on the final 30 scenarios.

### (b) How far legal engineering can go

| Target | Is it reachable? |
|---|---|
| 0.0091 to 0.0093 | **Yes.** V7 plus the public detector as it stands |
| 0.0089 to 0.0091 | **Hard.** It needs a clearly better detector. My own attempt at one made things worse |
| Below 0.0089 | **Not on an average mix.** Even perfect knowledge of which rooms are empty is worth only about 6% on top of V7 (10-day runs) |

**What could produce 0.0081 to 0.0085?** Earlier reviews, mine included, said local evidence could not explain such scores. That was wrong. With perfect afternoon knowledge, V7 would gain 10% to 16% in one-person Phoenix and Denver runs. A very accurate detector on a favourable set of scenarios could legally reach those scores. I have no evidence about what the leaders actually do.

---

## 3. The candidate levers, ranked

### Where V7's score goes

Measured on building 8 over 10 days, with 2 people per room. This is the breakdown the brief said had never been measured.

| Climate | Comfort | Morning warm-up or cool-down (03:00–09:00) | Afternoon (13:00–19:00) | Main energy use |
|---|---:|---:|---:|---|
| Atlanta, winter | 0.0% | 82% | 9% | Gas 89% |
| Fairbanks | 0.5% | 64% | 20% | Gas 95% |
| Phoenix | 0.1% | 33% | 41% | Chiller 94% |
| Singapore | 0.1% | 34% | 37% | Chiller 94% |
| Denver, summer | 0.0% | 5% | 59% | Chiller 81%, fans 19% |

- **Comfort is under 1% of the loss**, so finer comfort pricing has almost nothing left to win.
- **Releasing empty rooms works in the afternoon**, so it pays most in cooling weather.
- **In cold weather most of the loss is morning warm-up**, which none of these levers moves much.
- **Waiting for a cheaper hour hardly matters**, for the reason given under P2.

### P1: finding empty rooms

**Can 70 W be seen? Yes, clearly.**

| Room size | Effect of one person in one 5-minute step |
|---|---:|
| 50 m² | about 0.06 °C |
| 100 m² | about 0.03 °C (measured: 0.027 to 0.030) |
| 150 m² | about 0.02 °C |

- Ordinary error in the room model is only 0.001 to 0.003 °C, so one person stands out 9 to 23 times above it. The simulator adds no sensor noise.
- **The real problem is spikes.** Between 0.7% and 4.2% of readings jump by more than half a person when fans or heating change quickly.
- **Mistakes are rare but long.** In three full months I audited, the notebook made 1, 2 and 4 wrong releases. It was right more than 99.4% of the time, but a typical mistake lasted 1 to 2 hours, and the longest almost 4.

**Afternoon only, not all day.**

- After 13:00 nobody can arrive, so an empty room stays empty. Releasing it is safe if the detector is right.
- Before 13:00 every empty room may fill at any moment. Even with perfect knowledge of who is in, letting empty rooms drift by just 1 °C before 13:00 made V7 *worse*: +1.7% in Fairbanks and +8.1% in Phoenix (10 days, one person per room). New arrivals walk into uncomfortable rooms.

**The brief's "1/N" comfort pricing is worth nothing by itself.** If you do not know who is where, each room's expected share of the comfort score is the same at every head-count. V7's fixed price is already right. The useful part of the idea is to ask for more certainty when fewer people are left, and the notebook's detector already does that.

**What matters is how expensive a mistake becomes late in the day.** When one or two people are left, a wrongly released room carries most of the comfort score. In the Denver one-person month, the detector was right 99.9% of the time. Its only mistake, one room for two hours, still cost 6.5% of the month's score. All other days together gained 11.1%. The proposed V8 shows the same pattern. Without its single worst day it would have gained 6.6% in Phoenix instead of 3.9%, and 13.5% in Denver instead of 7.7%. **Avoiding about one mistake a month is therefore the biggest prize left**, but it is a research problem, not a four-day job.

**I tried to repair the detector, and failed.** Two changes looked promising: leaving switched-off rooms out of the comparison, and waiting 15 minutes before acting. They removed the costly Denver mistake (−10.3% instead of −4.6%). Over the full set they were worse, because they made new mistakes in Singapore and Phoenix:

| 30 days, building 8 | Notebook | V7 + public detector | V7 + my repaired detector |
|---|---:|---:|---:|
| 2 people per room | −1.0% | **−1.7%** | −1.5% |
| 1 person per room | −2.6% | **−2.6%** | −1.9% |

Looser thresholds were worse still. Stricter ones in hot weather made fewer mistakes but saved less. **So use the public detector with its own settings, and do not spend V8's four days improving it.** One or two misjudged rooms a month can swing a scenario by 5%, so a good result in one or two cases proves nothing.

### P2: timing and leftover features

| Idea | Result when added to V7 | Decision |
|---|---|---|
| **Free night cooling: start after midnight, cool deeper** | **−2.8% (two people) and −3.3% (one person) over a full month of Denver's late summer**, on top of the detector. Also −5.1% in one week of a Fairbanks summer. No effect in the seven other cases tested, because it only runs when nights are cool and days are warm. V7 starts at 20:00 and spends 7.5% of its Denver total on evening fans that achieve almost nothing | **Keep** |
| Moving cooling to cheaper hours | Cannot pay. The score divides each hour's bill by the largest possible bill *at that same hour*, so price differences mostly cancel. Power used in the afternoon counts only 3% more than in the morning and 7% more than at night | Kill |
| Choosing morning lateness | −0.2% to +0.05% | Defer |
| Starting warm-up later | −0.03% in Atlanta, −0.07% in Fairbanks (30% shorter warm-up) | Defer |
| Full multi-step planning | Not tested. The two simple timing settings above are already within 0.2% of their best, so I expect little | Defer |
| End-of-day coast-down, 15 minutes | +1.4% in Fairbanks, +7.1% in Phoenix. Both worse | Kill |
| Idle boiler tank at 310 K | 0.00% | Kill |
| Two-stage holiday standby | Not tested. Overnight and idle hours are 0.1% to 0.6% of the loss in most climates | Kill |

The late start is what matters. Over 10 days in Denver, cooling just as deep but starting at 20:00 gave +0.3%, while every late-start version gained 2.3% to 5.6%. The full month gave less than those short tests promised, because on several nights the fans cost more than the cooling saved. Choosing the right nights is the obvious next improvement. Neither V7 nor the public notebook does any of this, so it would be V8's own contribution.

### P3: finer equipment settings

**Kill.** V7 already contains a finer grid that is switched off. Turning it on changed the score by −0.01% in Phoenix and −0.06% in Fairbanks. The step size is not what limits V7, so continuous control has almost nothing to win either. The other ideas under this heading have little to work with: pumps are under 1% of the loss, the hot climates burn no gas at all, so there is no wasteful reheating to remove, and the organisers' generator makes no heat pumps.

### P4: machine learning or reinforcement learning

**Kill.** The room model is already accurate to a few thousandths of a degree, so there is little left to learn. A learned controller would need cross-building training, its own safety case and more than 4 days.

### A small bug of our own

V7 treats the building as empty if nobody has arrived by 06:15 in warm weather, or 06:30 in cold. In a 30-room building with one person per room, that happens on 8% of normal workdays in warm weather. V7 then switches off just before people arrive. The fix is to wait longer only where few people work: 30 minutes for this building, and no change for larger ones. In the one-person months it gained 0.7% in Phoenix and 0.6% in Singapore, and cut the worst peak in Singapore from 1.1 to 0.1 °C. Waiting 45 minutes everywhere was a mistake. It cost up to 0.7% in months with public holidays, when nobody comes at all.

---

## 4. The diagnostic plan: what was missing, and when to stop

### Verdict on the planned 8 × 4 audit

It would have answered the wrong question.

- **All eight planned scenarios have 2 people per room.** It would have measured the small half of the effect and probably killed the right idea.
- **Three of the eight are outside the organisers' range**: the shifted schedule, the heat pump and the light-steel building.
- **Perfect-knowledge runs show the ceiling, not what a real detector gets.** The working detector was already on disk and can be tested directly.
- **The notebook column would have used the wrong settings.**

### The five missing probes

| Probe | Why it matters | Status |
|---|---|---|
| 1. One-person twins: same scenario, one setting changed | Covers half the hidden buildings | **Done on building 8**, all five climates, 30 days |
| 2. The real detector running beside V7 | Shows the achievable gain, not a ceiling | **Done**, same runs |
| 3. Afternoon comfort loss, as a share of the score | Shows wrong releases directly. Averages hide them | **Done**, same runs |
| 4. Visibility of one person | Settles the 70 W question | **Done**, eight cases |
| 5. Night-cooling start time and depth | A lever nobody had listed | **Done** in six cases, on three buildings |

**What is left to do:** repeat probes 1 to 3 on the *balanced 30*. That is the existing `tune-15` set (buildings 2, 5 and 8 in five climates each) plus a one-person copy of every scenario. It takes about an hour on the cloud worker.

### Stop rules, before any `src/sb_ctrl_v8/` code is written

| # | Rule | Stop if |
|---|---|---|
| 1 | **Right benchmark.** Rerun the notebook with the settings from its last cell | Until this is done, no decision may use an `OptSplitV4` number |
| 2 | **Benefit.** V7 plus the detector against V7, on the balanced 30 | Pooled gain under 1.5%, or fewer than 26 of 30 wins |
| 3 | **Mistakes.** Comfort lost between 13:00 and 19:00, as a share of the pooled score | Above 1.0% (I measured 0.6% on an even mix) |
| 4 | **Visibility.** One person against ordinary noise, and share of spikes | Under 5 times the noise in more than 3 of 30 scenarios, or spikes above 5% |
| 5 | **Night cooling.** One fixed setting, no tuning | Under 1.0% average gain where V7 uses night cooling, or any scenario more than 0.3% worse. Then drop it and continue |
| 6 | **Clock** | Rules 2 to 4 not met by 24 December, 23:59 UTC |

---

## 5. Gates that are strict without being self-defeating

### Why the old gates rejected good controllers

- They demanded zero peaks above 3.5 °C in 57 episodes in a row. On development data, V7 had already crossed that line in 1 of 35 (3.60 °C). At that rate a clean sweep happens only 19% of the time.
- The score has no cliff at 3.5 °C or 5 °C, so those lines cannot tell you whether an entry is worth making.
- One rule was doing two jobs: deciding the entry, and deciding what the paper may claim. They need separate rules.

### Stage 8A: development, before the holdout is opened

All five must pass. "Better" always means against V7.

| Gate | Rule |
|---|---|
| **A1 Benefit** | On the balanced 30 (`tune-15` plus its one-person copies): pooled score at least 1.5% better, one-person half at least 2.0% better, two-person half at least 0.5% better |
| **A2 No harm** | At most 4 of 30 scenarios worse than V7, and none by more than 5.0% |
| **A3 Right rooms** | In every scenario, at most 1 in 100 released room-steps has someone inside. Comfort lost between 13:00 and 19:00 is at most 1.0% of the pooled score, because a tiny error rate can still be costly |
| **A4 Tail** | Steps above 5 °C no higher than V7's on the same scenarios, including the 14 stress cases and the 6 without floor plans |
| **A5 Stable and fast** | No sustained swings in room temperature, measured outside the controller at all hours. At most 10 ms per step. Same result on Mac and Linux |

### Stage 8B: one holdout run

`fresh_v8-24` = 6 new buildings from the organisers' own generator with its default ranges and unused seeds. Three have 1 person per room, three have 2. Boiler plant, 06:00–19:00, four ordinary 30-day weather strips each. No invented extremes.

| Gate | Rule |
|---|---|
| **B1 Benefit** | Pooled score at least 1.0% better, at least 18 of 24 wins, and both occupancy halves better |
| **B2 No harm** | No episode more than 5.0% worse |
| **B3 Tail** | At most 2 of 24 episodes peak above 3.5 °C, none above 8 °C, and total steps above 5 °C no more than V7's total or 24, whichever is larger |
| **B4 Old bank** | `pooled-33` no worse than V7 overall. Every other number on it is for information only, because this is its seventh use |
| **B5 Clean run** | Every episode completes, at most 10 ms per step, exact match through the grading gateway |

**Decision:** all five pass, V8 goes in. Any one fails, V7 stays and coding stops. No repair round, no exceptions, no amendments after the first holdout step.

**Do these gates work?** I simulated the benefit and no-harm gates with the results I measured, plus an occasional costly mistake. A V8 as good as the one I tested passes Stage 8A about 9 times in 10, and Stage 8B almost always. One half as good passes Stage 8A about 3 times in 100. One with a quarter of the benefit, or none, never passes. The harm limit is 5% because a single unlucky mistake can cost that much in a mild month.

### Claims are judged separately

These decide wording in the paper. They never block or unlock an entry.

| Claim | Needs |
|---|---|
| "Tail-safe" | Peak at or below 3.5 °C in at least 95% of all 57 episodes, and zero steps above 5 °C |
| "Never releases an occupied room" | Zero wrong releases in the holdout |

---

## 6. Making V8 help the paper, and staying clean

### What V8 gives the paper

V8 should be one result inside the paper, not its headline. It adds a contribution few other papers will have:

> **Our own bench said we were level with a public controller. The leaderboard said we were 3% behind. The leaderboard was right, and we can show why.**

- **Main figure:** the notebook's advantage over V7 with 1 and with 2 people per room, same building, same weather.
- **Main table:** V7, V8 and the correctly configured notebook, each scored three ways: as scored, with freeze protection, and with all heat-pump heat billed.
- **Lesson for others:** check that your test bank covers every setting the organisers' generator can draw. We tested heat pumps and −18 °C shifts it never produces, and missed a setting it draws half the time.
- **Fits the existing title.** "What the score does not see" gains a natural second half: what our own test bank did not see.

### Recheck the paper's headline before writing it

The planned lead result is a hidden instability in a public controller. My December 21 figure for it, 6.4 °C, came from the misconfigured copy, so do not quote it.

I reran the same cold stress building for 16 days with the notebook's real settings, using the project's own definition of a swing. **The instability is still there, V7 still removes it, and the V8 prototype does not bring it back:**

| Biggest 20-minute swing | Notebook, real settings | V7 | V8 prototype |
|---|---:|---:|---:|
| Working hours | 2.7 °C, in 1 room | 0.6 °C | 0.5 °C |
| Any hour | 8.1 °C, in all 40 rooms | 0.7 °C | 0.7 °C |

That building is one of our invented extremes, so also test buildings inside the organisers' range.

### Freeze protection and heat-pump billing: keep both out of V8

- V8 should change only what is needed for the score, so its effect can be read cleanly. The paper should report each of its three additions separately.
- The detector does not make freezing worse. In the full Fairbanks month the coldest empty room was −11.0 °C with V7 and −11.0 °C with the detector.
- Keep both as separate experiments for the paper. The earlier finding still stands: V7 lets empty rooms reach −24 °C, and most of V6's gain over V3 in cold climates came from switching freeze protection off.

### Licence traps when adding the notebook's detector

1. **The current notice becomes false.** `NOTICE_V7_APACHE_2_0.txt` says all empty-room release logic was *removed*. V8 puts it back, so V8 needs its own notice.
2. **"Clean-room" is no longer available.** Our agents have read and run this code. Call it "adapted from", and say what changed.
3. **Mark each adapted file.** The licence asks for a notice inside every modified file. The `src/sb_ctrl_v7/` files have none.
4. **Ship the licence text, not only a link.** Neither the V7 notebook nor the notice contains it. This matters once the code goes public with the paper.
5. **One credit points to the wrong place.** The notebook credits `mors1337/sb26-stop-heating` as a *dataset*. Our notice links it as a notebook. Datasets carry their own licence, so check that page.
6. **The "never submitted" promise needs a new exception.** Amendment A1 covered V7 only. The benchmark files still say the code will never be entered from this account.
7. **Credit the idea, not only the code.** The exact head-count calculation is the notebook author's scientific contribution, so cite it in the paper's method section.

---

## 7. The three biggest blind spots

### 1. "Our test banks look like the hidden set"

They do not, in the one way that matters most here.

| Bank | Episodes | With 1 person per room |
|---|---:|---:|
| Development set | 29 | **0** |
| Fresh holdouts for V5, V6 and V7 | 72 | **0** |
| `audit-18` | 18 | **0** |
| `conf-15` (buildings 4 and 7) | 15 | 10 |
| Organisers' generator | – | **half of all buildings** |

Also, 14 of the 29 development scenarios lie outside the organisers' stated range: heat pumps, heavy masonry, curtain walls, shifted schedules and artificially shifted weather. Much of the V4 to V7 effort went into surviving those.

**Fix:** score everything on the balanced 30 from now on. Keep the 14 as a stress test that can veto but never choose.

### 2. "V3 is our safety net"

The project assumes Kaggle keeps the better of two chosen finals. `submission_decision.md` states it without a source. The organisers' own paper says: *"The latest valid Submission per Team is the official Entry."*

- If that is how it works, V3 protects nothing, and **any upload made after your best one replaces it**.
- I could not read Kaggle's rules page, so I do not know which text applies.

**Fix:** read the rules page before any V8 upload. Until then, upload nothing you would not want judged last.

### 3. "The public leaderboard is a fixed ruler, and the paper is easy money"

- **The board moves.** The organisers' paper calls it a *"rotating"* subset of the hidden scenarios. Final standings use all 30. Scores from different weeks may not be on the same scenarios, so do not tune to it.
- **The paper pool is crowded.** There are 12 awards, and the project's notes list about 162 accepted round-one papers that may still compete. That is a base rate of about 7%, or roughly $60 to $200 in expected cash. Write the paper because it is good work that lasts, not for the prize.

**Fix:** decide on local, balanced evidence. Protect the paper time because the paper matters, not because of its expected cash.

---

## Required final summary block

1. **`VERDICT:`** `BUILD_V8_TARGETED`
2. **`V8_HARD_STOP_UTC:`** `2026-12-26 23:59 UTC`
3. **`RANKED_LEVERS`**

| Rank | Lever | Realistic LB gain vs V7 | Risk | Effort (days) | Decision |
|---:|---|---|---|---:|---|
| 1 | P1: afternoon release of empty rooms, using the public detector with its own settings | **−2% to −3%** | Medium: a wrong release can cost several percent in one scenario | 2.5 | **Keep** |
| 2 | P2: night cooling after midnight, and deeper | −0.2% overall, about −3% in summers with cool nights | Low | 0.5 | **Keep** if stop rule 5 passes |
| 3 | Own bug: longer wait before calling a small building empty | About −0.1% overall, −0.6% in hot one-person buildings | Very low | 0.25 | **Keep** |
| 4 | P2: morning start-up timing and multi-step planning | 0 to −0.2% | Low | 1 | **Defer** to the paper |
| 5 | P3: finer or continuous equipment settings | 0 to −0.1% | Low | 0.5 | **Kill** |
| 6 | P1: release before 13:00 | **2% to 8% worse**, even with perfect knowledge | High | 2 | **Kill** |
| 7 | P1: live 1/N comfort price | 0 without knowing who is where | Low | 1 | **Kill** |
| 8 | P2: coast-down, boiler drain, 310 K idle, holiday standby, moving load to cheap hours | 0, or up to 7% worse | Low | 1 | **Kill** |
| 9 | P4: machine learning or reinforcement learning | None expected | High | 10+ | **Kill** |

4. **`DIAGNOSTIC_KILL_RULES:`**
   1. No decision uses an `OptSplitV4` number until the notebook has been rerun with its real settings.
   2. Stop if V7 plus the detector gains less than 1.5% pooled on the balanced 30, or wins fewer than 26 of 30.
   3. Stop if comfort lost between 13:00 and 19:00 exceeds 1.0% of the pooled score.
   4. Stop if one person shows at under 5 times ordinary noise in more than 3 of 30 scenarios, or spikes exceed 5% of readings.
   5. Drop night cooling if one fixed setting gains under 1.0% where V7 uses night cooling, or makes any scenario more than 0.3% worse.
   6. Stop if rules 2 to 4 are not met by 24 December, 23:59 UTC.
5. **`STAGE_8A_8B_GATES:`** all against V7, no exceptions

| Stage | Benefit | Harm | Tail | Integrity |
|---|---|---|---|---|
| **8A** balanced 30, plus 14 stress and 6 blind | ≥ 1.5% pooled; one-person half ≥ 2.0%; two-person half ≥ 0.5% | At most 4 of 30 worse, none by more than 5.0%. At most 1 in 100 released room-steps occupied in any scenario. Afternoon comfort loss ≤ 1.0% of the pooled score | Steps above 5 °C no higher than V7 | No sustained swings, ≤ 10 ms, same on Mac and Linux |
| **8B** `fresh_v8-24` (three one-person and three two-person buildings) and `pooled-33` | ≥ 1.0% pooled, ≥ 18 of 24 wins, both halves better. `pooled-33` no worse overall | No episode more than 5.0% worse | At most 2 of 24 peaks above 3.5 °C, none above 8 °C. Steps above 5 °C ≤ the larger of V7's total and 24 | All episodes complete, ≤ 10 ms, exact gateway match |
| **Claims** (paper wording only, never block entry) | – | "Never releases an occupied room": zero wrong releases | "Tail-safe": ≤ 3.5 °C in 95% of 57 episodes, and zero steps above 5 °C | – |

---

## Corrections to the brief

| The brief says | What the files and tests show |
|---|---|
| Every room has 2 occupants | 1 or 2. The organisers' generator draws either with equal odds (`run_floor_generator.py:86`). Training buildings 4 and 7 have 1 |
| `OptSplitV4` scores −5.11% on `dev-29` and −5.64% on `tune-15` | Those runs used the wrong settings. The notebook sets its tuned values in its last cell (`PARAMS = dict(V4_CLEAN_COLD_PARAMS)`). Our copy left them empty. At least nine settings differ |
| Discomfort is worth up to 200× more when few people are in | True for a person whose room you know. For a room you know nothing about, the expected value is the same at every head-count (measured 0.95 to 1.00 of constant). V7's fixed comfort price is right |
| V3's 25–30 minute coast-down is a missing feature | The submitted V3 never had it, and it loses 1.4% to 7.1% when added to V7 |
| 70 W may be too faint to detect | It is clearly visible: 9 to 23 times ordinary noise. The problem is rare spikes, not faintness |
| `run_v7_dev.py` logs the wrong reward fields | Confirmed. There is a second dead field as well: the heat-pump monitor asks for `natural_gas_heating_rate`, but the real name is `natural_gas_heating_energy_rate`. It has silently returned zero in all four runners since V4 |
| Arrivals happen between 06:00 and 12:00 | Up to 12:55. Nobody can arrive after 13:00, which is why afternoon release is safe in principle |

---

## How this was checked

**Independence.** No other V8 review existed when I started. I read my own December 21 review because the brief lists it, and searched older reviews only for two facts (how the public board works, and earlier occupancy tests).

**Read beyond the brief's list**, all source code, development data or project notes: the organisers' building generator and material ranges, the grading gateway and evaluator, the base reward, the scenario loader, V7's development runner, the V7 gate document, the licence notice, the submitted V7 notebook, and development scenario settings. For the holdout banks I opened only the build scripts, to read how many people they put in a room. No holdout episode was run, traced or opened.

**Read on the web:** the organisers' paper (arXiv 2610.18511) and competition page. Kaggle's rules page would not load.

**Ran on the laptop, in a scratch copy, on development buildings only.** Nothing in the project was edited, and no cluster or cloud job was started. The project's git fingerprint was identical before and after.

- *One-person versions* are development scenarios with one setting changed, from 2 people per room to 1.
- My score breakdown adds up to the simulator's own reward to 8 decimal places.
- V7's two-person scores come from the project's own 30-day result file. Everything else I ran myself.
- In total 68 full-month runs and about 100 shorter ones, roughly 9 processor-hours on the laptop. I kept it to about a dozen at once.

**What I got wrong along the way**, so you can judge the rest:

- My first tests ran for 10 days and used the misconfigured notebook copy. They suggested one-person rooms explained the whole gap. Full 30-day runs with the right settings showed they explain about half on average.
- I first blamed the costly Denver mistake on the notebook never taking back a release. Testing showed that was not the cause.
- I then built a repaired detector that looked excellent in Denver. The full set showed it was worse, so I dropped it.
- My first V8 waited 45 minutes everywhere before calling a building empty. That cost up to 0.7% in holiday months, so I changed the rule and reran all ten cases.

**What I could not check**

- The hidden buildings, climates and occupancy themselves. The one- or two-person split comes from the organisers' code and paper.
- Kaggle's rules page, and how often the public board rotates.
- My full-month V8 tests cover building 8 in five climates. On building 5 I tested one climate, and with two people per room only the detector. The rest of the balanced 30 is still to do.
- The other levers were tested for 7 to 10 days only, enough to reject them but not to measure them exactly.
- All climates are training climates, not the five hidden ones.
- The V8 I ran is a scratch prototype, not finished code. It was told how many people work in each room, which a real V8 must learn on the first workday.

---

## Appendix for whoever builds V8

### How the detector was wired to V7

V7's code stays untouched. The notebook's controller runs beside it as a silent sensor, and its own actions are thrown away.

1. Create the notebook controller **with its tuned settings**: `class Real(OptSplitV4): PARAMS = dict(V4_CLEAN_COLD_PARAMS)`.
2. At each step, give it the observation first. Read which rooms it marks empty: `wb_rel_cold`, `wb_rel_warm`, and `released` while `leaving` is true.
3. Match rooms by name. The notebook uses `VAV_n`, and V7's rooms carry the same name in `vav_id`.
4. In V7's `compute_targets` output, widen the temperature targets for those rooms. Do this only while the building is in occupied mode.
5. Let V7 choose its actions as usual.
6. **Overwrite the notebook's record of its last action with what V7 actually did**: air flow, supply temperature and coil heat, from `observer.applied[-1]`. Also reset its `heat_clock` from V7's heating. Its predictions depend on this. Skip it and the detector watches a building that does not exist.

Added cost: about 1 ms per step.

### The repairs that did not work

- **Clean comparison:** leave rooms already switched off out of the group median the detector compares with.
- **Confirm for 15 minutes:** release only if the summed signal over the next three readings is still below minus half a person.
- **Take releases back** as people leave. This changed nothing in the Denver case, because the detector was confidently wrong about which room had emptied.

### Settings used in the other tests

| Test | Setting |
|---|---|
| One-person copy of a scenario | `work_occupancy` 2 → 1 in a copy of its `config.gin`. Never edit `data/raw/` |
| Night cooling | `flush_window_h` 10 → 6, `flush_floor_k` 2.0 → 0.5 |
| Empty-building wait | `empty_confirm_warm_h` 0.25 → 0.5 in a 30-room, one-person building. Unchanged otherwise |
| Morning lateness | `cold_late_tol_k` 0.25 and 2.0 instead of 1.0 |
| Later warm-up | `cold_lead_h_per_k` × 0.7 |
| Coast-down | `eos_skip_steps` 1 → 3 |
| Idle tank | `cold_hw_idle_k` 313.5 → 310 |
| Finer grid | `fine_grid=True` |

**Empty-building wait.** Wait until the chance of an ordinary workday with nobody in falls below 1 in 100. That is 163 ÷ (rooms × people per room) steps of 5 minutes, rounded up, and never shorter than V7's present wait. The number of people per room can be read from the first workday's peak head-count, and the notebook's detector already keeps it (`wb_cap_known`). My test took it as known.
