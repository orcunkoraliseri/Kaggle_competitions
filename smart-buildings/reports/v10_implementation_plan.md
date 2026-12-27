# Version 10 Implementation Plan

*Written 24 December 2026. Status: DONE on 26 December 2026 — Step 1 dropped all three fixes (`reports/v10_step1/summary.json`); Steps 2–3 skipped; Stage 10B (`--v9-only`, Speed `1859735`, `24/24 0:0`) scored `V9 -1.21%` (`10B1–10B3 PASS`, `10B4 FAIL` at `18.86 ms > 15.0 ms` on 222-room `building_fresh_v10_6`, locked script verdict `V7`); owner waived the speed limit and V9 was submitted to Kaggle as ref `60500284` (6th entry, 5th version, Apache-2.0 attributed) and **scored `0.00917` (`SubmissionStatus.COMPLETE`, Rank `#545 / 1,510`, top `36.1%`, `-3.27%` vs V7 `0.00948`)**. The binding rules are in `reports/v10_preregistration.md`; live state is in the manager prompt.*

*Basis: saved results from the V8 and V9 stages and the V7 holdout, plus a read of the V7 and V9 code. No new simulation was run for this plan. Targets marked "estimate" are judgement, not results.*

---

## 1. Summary for the owner

**Recommendation.** Build V10 as V9 plus at most three targeted fixes. Test V10 and V9 together on a new unseen bank. Upload whichever passes.

**Why this is better than waiving V9's failed rule.** V9 beat V7 on 62 of 74 scenarios and lost on none. It failed one temperature rule that V7 also fails on the same four episodes. A new bank with a fairer rule, fixed in advance, gives V9 a clean second test. No after-the-fact exception is needed.

**What to expect**

| | Leaderboard score (lower is better) |
|---|---:|
| V7, live now | 0.00948 |
| V9, estimate | about 0.0093 |
| **V10, estimate** | **0.0092 to 0.0093** |
| Public notebook anyone can copy | 0.00916 |
| Prize line (top 8) on 22 December | 0.00845 |

- V10 should gain places. It will very likely not win leaderboard money, because the prize line needs about 11% and V10 aims at 2% to 3%.
- The paper track ($10,000 over 12 awards) is the realistic prize. I found no draft in the project folder. This plan therefore has a hard stop.

**Hard stop proposed: 28 December 2026, 23:59 UTC.** After that the paper gets all the time until 15 January, 17:59 UTC.

**What I need from you** is in section 9.

---

## 2. What the versions taught us

| Version | Main idea | Outcome | Lesson |
|---|---|---|---|
| V1 to V3 | Rule-based, then model-based control | 0.01032, 0.01013, 0.01000 | Planning with a room model works |
| V4, V5 | Cleaner physics, safer tails | Never submitted | Safety work alone did not pay on score |
| V6, V7 | Better equipment choice, no overnight heating | V7 scored 0.00948 | Largest single gain so far (5.2%) |
| V8 | Stop conditioning rooms that emptied in the afternoon | Failed its development gates | Good score, but some occupied rooms were cut off too deeply |
| V9 | V8 with a 3 °C limit and no release in two-person rooms in hot weather | Passed development 6/6, failed one holdout rule | Safe and better, but it gave up part of the gain |

---

## 3. Where the remaining loss is

### 3.1 V9 compared with V7

| Bank | Total | Energy saved | Comfort given back |
|---|---:|---:|---:|
| Balanced 30 (development) | −1.76% | −2.04 points | +0.28 points |
| `fresh_v8-24` (unseen) | −1.62% | −1.80 points | +0.18 points |

### 3.2 Finding 1: V7 is caught out by extreme cold

This is the main new finding.

- Three deep-cold months make up **43%** of V7's total loss on `fresh_v8-24`. V9 improved them by only 0.2% to 0.5%.
- In `building_fresh_v8_4/fairbanks_0108`, **15% of the loss is cold occupied rooms**, not energy. That one episode's comfort loss is 2.8% of the whole bank's loss.
- Its worst days are its coldest. The month averages −22 °C. Days 4, 5 and 30 averaged −35 to −36 °C and cost two to three times a typical day.
- Those cold rooms are also what tripped V9's failed rule (13.68 °C outside the comfort band).

| Bank | Comfort share of V7's loss |
|---|---:|
| Balanced 30 | 0.4% |
| V7 holdout, 33 older scenarios | 1.2% |
| V7 holdout, `fresh_v7-24` | 1.3% |
| `fresh_v8-24` | 4.0% |

Our development set hides this problem, which is why earlier reviews wrote comfort off.

**Likely cause (to be proven in Step 1).** `lead_tuner_v7.py` sets the morning start mainly from past mornings:

- It accepts rooms up to 1.0 °C too cold on arrival without reacting (`cold_late_tol_k`).
- It shortens the head start by 8% after each good morning.
- It never starts more than 8 hours early (`cold_lead_max_h`).

**Correction to the manager prompt.** Option 3 there says fixing these peaks would cost leaderboard score. That is true of the old *blanket* overnight heating, which cost 0.9% to 3.0% on four cold cases. It has not been shown for heating only on nights when the forecast says rooms will be late.

### 3.3 Finding 2: V9 gave up good savings to avoid bad ones

- V9 never releases two-person rooms in hot weather. That affects 6 of the balanced 30.
- V8's detector gained on four of those six and lost on two.
- Doing this without mistakes would be worth up to **0.32 points** on the balanced 30.
- The cause of the mistakes is known. The detector accepts *half* a departure as proof that a room is empty, even when two people share it (`release_sensor_v9.py:3287`).

### 3.4 Finding 3: night cooling helps some buildings and hurts others

- V8's later and deeper night cooling was dropped because one fixed setting made some buildings worse.
- Its gains add up to 0.21 points and its losses to 0.13 points on the balanced 30.
- Buildings 2 and 8 mostly gained. Building 5 mostly lost.
- Choosing when to use it could keep most of the gains.

---

## 4. The three fixes

Each fix is tested alone on top of V9. Each has its own drop rule. A dropped fix is not repaired.

### Fix A: start heating early enough before extreme cold

**Change.** On cold nights, use the room model V7 already has to predict the temperature at opening time. Start as soon as waiting longer would leave rooms late.

- New `src/sb_ctrl_v10/lead_tuner_v10.py`, a subclass of `MorningLeadTunerV7`.
- Active only when V7 is in cold mode and it is below −5 °C outside, the same limit V7 uses for its cold-start latch (268.15 K).
- Predict arrival temperature under full heating with the observer's room gain, slab coupling and outdoor history.
- `lead = max(V7 lead, predicted lead x 1.1)`, so it can only start **earlier** than V7.
- Raise the cap from 8 to 16 hours. If a whole night is not enough, heating simply continues from closing time.
- `forecast_lead_factor` returns 1.0 beyond 12 hours. Handle this explicitly.

**Ceiling:** 2.8% of the `fresh_v8-24` total from the one bad episode, before paying for extra heating. About zero on the balanced 30.

**Estimate:** 0.5% to 1.5% on banks with extreme cold, zero elsewhere.

**Drop rule:** drop unless `building_fresh_v8_4/fairbanks_0108` improves by at least 4%, and no other cold scenario gets more than 0.3% worse than V9.

### Fix B: ask for both departures in two-person rooms

**Change.** Scale the evidence to the number of people expected in the room.

- In `src/sb_ctrl_v10/release_sensor_v10.py`, replace `has_dep = wb_dmass >= 0.5`.
- New rule for two-person rooms: `wb_dmass >= clip(expected people at 13:00 - 0.5, 0.5, 1.5)`. Take the expected count from `wb_p` when arrivals close.
- One-person rooms keep today's rule exactly.
- Then remove V9's block on hot-weather releases in two-person rooms (`switched_mpc_v13.py:173-179`).
- Keep the 3 °C depth limit.

**Ceiling:** 0.32 points on the balanced 30. **Estimate:** 0.1 to 0.25 points.

**Drop rule:** drop unless the hot-weather two-person scenarios improve by at least 0.5% together, none gets more than 0.3% worse than V9, and the other two-person scenarios lose no more than 0.1% together.

**Risk:** two earlier detector repairs looked good in short tests and failed over full months. Judge this only on 30-day runs.

### Fix C: use deep night cooling only when it pays

**Change.** Each night, compare the fan cost with the cooling it would save the next day.

- New `src/sb_ctrl_v10/plant_solver_v10.py`, a subclass of `PlantSolverV7`.
- Default is V7's present night cooling. Switch to the late, deep setting (`flush_window_h` 6, `flush_floor_k` 0.5) only if predicted savings are at least 1.5 times the fan cost.
- Value both sides with the solver's existing energy weights.
- Once a room reaches its night target, leave its damper closed until morning. Today rooms can flip open and shut. This should also reduce the overnight swings that rose 21% in V9's development runs.

**Ceiling:** 0.21 points on the balanced 30. **Estimate:** 0.1 to 0.2 points.

**Drop rule:** drop unless scenarios that use night cooling improve by at least 0.5% together and none gets more than 0.3% worse than V9.

### Expected total

| | Balanced 30, compared with V7 | Bank with extreme cold, compared with V7 |
|---|---:|---:|
| V9, measured | −1.76% | −1.62% |
| V10, estimate | −2.0% to −2.2% | −2.2% to −3.3% |

Fix A pays only if the hidden weather includes deep cold. We do not know that.

### Considered and left out

| Idea | Why not |
|---|---|
| Releasing rooms before 13:00 | 1.7% to 8.1% worse even with perfect knowledge |
| Shifting energy to cheaper hours | The scoring formula cancels most of the price difference |
| Finer equipment settings | Worth 0.01% to 0.06% |
| Turning off earlier at day's end | 1.4% to 7.1% worse |
| Machine learning controller | Too little time and too little left to learn |
| Extra guard for late-afternoon mistakes | Worth at most 0.28 points, and earlier repairs backfired |
| Better empty-room detection in deep cold | Real, since V9 finds only 9% to 22% of empty rooms in the coldest unseen months. It means changing V7's main equipment choice. Keep it for the paper's future work |

---

## 5. Test data

**Development set for V10**

- Balanced 30, plus `fresh_v8-24`. V9 has used that bank up, so it can never be a V10 holdout.
- The 14 stress scenarios and 6 without a floor plan are safety checks only.
- Saved V7 and V9 results can be reused. The simulator fingerprint and processor type must match (`ae56f298b71dca1d`, Xeon Gold 6130), and five repeat episodes must agree exactly.

**New unseen bank: `fresh_v10-24`**

- Six new buildings from the organisers' generator: three with one person per room, three with two.
- Copy `scripts/v8/build_fresh_v8_holdout.py` to `scripts/v10/`. Use seeds from 101001 and add `fresh_v8_holdout_folds.csv` to its development list.
- Lock and fingerprint it **before** any V10 controller code is written.

| Weather group | Four 30-day windows (2023) |
|---|---|
| 1 | Fairbanks 22 Jan, Phoenix 9 Jul, Atlanta 24 Sep, Singapore 7 May |
| 2 | Minneapolis 12 Feb, Denver 11 Jun, Atlanta 12 Mar, Phoenix 26 Nov |
| 3 | Denver 1 Jan, Fairbanks 23 Apr, Minneapolis 30 Jul, Singapore 19 Nov |

**One disclosed exception.** 25 of the 30 Fairbanks January days also appear in development windows. No fully unused window has a day averaging below −25 °C, and Fix A needs one. The buildings are still new. The other 11 windows do not overlap development weather. The builder's overlap check needs a named exception for this window only.

---

## 6. Gates, fixed before any result

"Worse" and "better" are on the same scenario, same processor type. There are no waivers and no repair round after Step 3 starts.

### Stage 10A: development

| Gate | Rule |
|---|---|
| Same code | With all three fixes off, V10 matches V9 exactly on 5 full episodes |
| Benefit | Balanced 30 and `fresh_v8-24` together at least 0.3% better than V9. On the balanced 30, neither the one-person nor the two-person half worse than V9 |
| No harm | No in-range scenario more than 1.0% worse than V7 |
| Tail | All 74 scenarios: no more steps above 5 °C than V7, and no wrongly released room beyond 3.5 °C |
| Cost of mistakes | On the balanced 30 and on the stress set, comfort given back is at most 25% of energy saved |
| Clean run | Zero errors, zero hidden detector faults, run time at most 15% above V7 |

**If V10 fails Stage 10A,** V10 is closed. V9 alone goes to Stage 10B.

### Stage 10B: one pass on `fresh_v10-24`, with V7, V9 and V10

| Gate | Rule, applied separately to V9 and V10 |
|---|---|
| Benefit | At least 1.0% better than V7, at least 18 of 24 wins, both halves better |
| No harm | No scenario more than 2.0% worse than V7 |
| Tail | Total steps above 5 °C no higher than V7. Each episode's peak at most the larger of 3.5 °C or V7's own peak plus 0.25 °C. No wrongly released room beyond 3.5 °C |
| Clean run | Zero errors, controller at most 15 ms per step on average, packaged notebook matches the tested code within 1e-9 |

**Why the tail rule changed.** V9's version used fixed limits that V7 itself fails, so no controller built on V7 could pass in deep cold. The new rule asks whether the candidate makes anything worse. It is fixed before the new bank exists.

**Why the speed limit changed.** Kaggle allows 60 seconds per step. At 15 ms, the controller uses about 1.1 hours of the 9-hour limit over all 259,200 steps.

**Decision**

1. V10 passes and beats V9 overall: V10 is the candidate.
2. Otherwise, V9 passes: V9 is the candidate.
3. Neither passes: V7 stays, and coding ends.

---

## 7. Steps

All simulation runs go to Speed, at most 32 processors across all your projects. Building the code takes me minutes per step. The cluster runs set the calendar. Run times below use measured averages (20 minutes per balanced-30 episode, 53 for `fresh_v8-24`, longest 92) and exclude queue waits.

### Step 0: lock (24 December)
- [x] Owner sign-offs 1 to 3 (section 9)
- [x] Write `reports/v10_preregistration.md` from sections 4 to 6
- [x] Build and fingerprint `fresh_v10-24` with zero controller steps
- [x] Write `NOTICE_V10_APACHE_2_0.txt`
- [x] Commit

### Step 1: prove or kill each fix (24 to 25 December) — DONE (all 3 dropped)
- [x] **Cold check first.** Replay V7 on `building_fresh_v8_4/fairbanks_0108` with hourly logging. Record start time, whether the 8-hour cap was hit, and whether heating ran at full power (`comfort_cut = 6.24%`, peak `13.68 -> 10.59 K`, but total MAE `+6.26%` worse)
- [x] If heating was already at full power from the earliest possible start, the building cannot be fixed. Drop Fix A (cold check allowed Fix A to be judged, then Fix A failed its own rule: `+1.85%` target, `+11.40%` worst)
- [x] Build A, B and C as separate switches in `scripts/v10/v10_candidate.py`
- [x] Run each fix alone on the scenarios it can affect: `1845850` (`6/6`) + `1845851` (`98/98`, `0:0`, `0` faults, `0.0` V9 repeat diff)
- [x] Apply the drop rules by script (`reports/v10_step1/summary.json`: Fix A, B, C all `keep: false`)

**Stopped here as all three were dropped.** V9 went straight to Stage 10B (`1859735`, completed `2026-12-25` and scored `2026-12-26`).

### Step 2: build the package (25 December) — SKIPPED (all 3 fixes dropped)
- [ ] `src/sb_ctrl_v10/` with only the surviving fixes. V7, V8 and V9 packages stay untouched
- [ ] `tests/test_v10_package.py`: same-code check, each switch, detector fault fallback, two-person departure cases, never starts later than V7
- [ ] Record the V10 fingerprint and commit

### Step 3: Stage 10A (25 to 26 December) — SKIPPED (all 3 fixes dropped)
- [ ] V10 on 74 scenarios plus the repeat checks: about 40 processor-hours, 2 to 4 hours of running
- [ ] Summarise by script. Report overnight swings whatever the verdict

### Step 4: Stage 10B (25–26 December — DONE, `1859735`, V7 + V9 only)
- [x] 24 tasks, each running V7 and V9 on one node (`1859735`, `24/24 COMPLETED 0:0`, `48/48` JSONs synced)
- [x] Open the bank once (`--open-holdout`, `reports/holdout/v10_stage10b/manifest.json`)
- [x] Score with `summarize_v10_stage.py` (`reports/holdout/v10_stage10b/summary.json`: `V9 -1.21%`, `19W/4T/1L`, `10B1–10B3 PASS`, `10B4 FAIL` at `18.86 ms > 15.0 ms` on 222-room `building_fresh_v10_6`, locked script verdict `V7`)

### Step 5: package and decide (26 December — DONE)
- [x] Ready V9 bundle verified (`kaggle_push_v9/slotA/`, `bundle_hash = feb820a29483e593`, gateway parity `5.23e-11` PASS, verbatim Apache-2.0 notices + license text)
- [x] Kaggle Rules verified (up to 2 final submissions selectable); owner granted post-hoc speed-rule waiver and approved upload
- [x] Pushed `orcunkoraliseri/sb-v9-slota-v13-bounded-release-mpc` v1 (`COMPLETE` in `836 s`) -> submitted ref `60500284` (`2026-12-26 12:51:35 UTC`, 6th entry, 5th version) -> **`COMPLETE` Public LB `0.00917` (`#545 / 1,510`, top `36.1%`, `-3.27%` vs V7 `0.00948`)**
- [x] Updated the project board, timeline, and manager prompt

**26 December onwards: paper only** (plus manually selecting `{V9 60500284, V7 60239807}` as final 2 entries before `2027-01-15 17:59:59 UTC`). V10 gives the paper useful findings: when predictive warm-up does not pay, why a safety rule should be relative to a baseline, and full disclosure of the lock lift and speed-rule waiver.

### Files to reuse

| Need | Start from |
|---|---|
| Paired runner | `scripts/v9/run_v9_stage_task.py` |
| Hourly logging and signal log | `scripts/v8/run_v8_diag_task.py` |
| Task list and summary | `scripts/v9/build_v9_stage_manifest.py`, `scripts/v9/summarize_v9_stage.py` |
| Notebook and gateway check | `scripts/v9/build_v9_submission.py`, `scripts/v9/verify_v9_gateway_parity.py` |

---

## 8. Risks

| Risk | Response |
|---|---|
| The cold building lacks heating power, so an earlier start cannot help | Step 1 checks this before Fix A is built |
| Fixes are tuned to one bad episode | Drop rules cover all cold scenarios, and a new building faces the same cold in Stage 10B |
| Two candidates share one holdout | The choice rule is fixed in advance and disclosed in the paper |
| Fixes interact badly | Stage 10A tests them together |
| V10 eats the paper's time | Hard stop on 28 December, whatever the state |
| A new upload replaces a better entry | Final-entry rule is read before any upload |

---

## 9. Owner sign-offs

| # | Decision | When |
|---|---|---|
| 1 | Lift V9's "no V10" rule. Your request for this plan points that way, but the lock needs it in writing | Before Step 0 |
| 2 | Move the hard stop from 26 to 28 December, 23:59 UTC | Before Step 0 |
| 3 | Accept V9 as a second candidate on the new bank, with the new tail and speed rules | Before Step 0 |
| 4 | Read Kaggle's Rules page: does the latest upload count, or the better of two chosen? | Before upload |
| 5 | Extend the licence exception (Amendment A1) from V7 to V9 or V10 | Before upload |
| 6 | Approve the upload itself | Before upload |

The paper must say that V9's lock ruled out a V10 and that the owner lifted it.
