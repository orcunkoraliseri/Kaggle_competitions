# Version 10 Pre-Registration

- **Locked:** `2026-12-24 10:09 UTC`, before any V10 controller code exists and with `0` controller steps on `fresh_v10-24`.
- **Hard stop:** `2026-12-28 23:59 UTC`, whatever the state. After that, paper only.
- **Plan:** `reports/v10_implementation_plan.md`. Where the two differ, this file wins.
- **Frozen baselines:** V7 (`ec3490f849fe6378`), V9 (`472ff455d94cce8a`). V7, V8 and V9 packages are never edited.
- **No waivers and no repair round** once Stage 10A starts. A dropped fix is not repaired.

## 1. Owner record

- `reports/v9_preregistration.md` said "no V10" and set a hard stop of `2026-12-26 23:59 UTC`.
- On `2026-12-24` the owner was given the plan with three sign-offs due before Step 0: (1) lift the no-V10 rule, (2) move the hard stop to `2026-12-28 23:59 UTC`, (3) accept V9 as a second candidate on the new bank with the new tail and speed rules.
- The owner answered "lets go start implemenation of v10". This is recorded as approval to start the plan as written, including 1 to 3. The owner did not answer the three items one by one.
- V9's Stage 9B `FAIL` stands. V9 gets a second test on new data, not a waiver. The paper must say that V9's lock ruled out a V10, that the owner lifted it, and that the tail rule was changed after V9 failed the old one.
- Still open, needed before any upload: (4) Kaggle's final-entry rule, (5) licence amendment `A1` extended to V9 or V10, (6) approval of the upload.

## 2. The three fixes

Each is a separate switch on top of V9. With all switches off, V10 must equal V9 bit for bit.

- **Fix A, earlier start before extreme cold.** Active only outside V7's warm regime with outdoor air below `268.15 K`; it stays active until opening once an air handler has been latched on. Predict, with the observer's own room model, the hours of full heating each air handler needs to reach the comfort minimum. `lead = max(V7 lead, 1.1 x predicted hours)`, cap `16 h` instead of `8 h`. The outdoor path comes from the observer's own past days; with no history it stays at the current temperature.
- **Fix B, both departures in two-person rooms.** Where the detector's learned capacity is two or more, replace `wb_dmass >= 0.5` with `wb_dmass >= clip(expected people - 0.5, 0.5, 1.5)`, the expected count read from `wb_p` when arrivals close. One-person rooms keep `0.5`. V9's block on hot-weather releases in two-person rooms is removed. The `3.0 K` cap stays.
- **Fix C, deep night cooling only when it pays.** Each night, per air handler, compare V7's night cooling with the late, deep setting (`flush_window_h 6`, `flush_floor_k 0.5`). Use the late, deep one only if its predicted saving in next-day cooling is at least `1.5` times its extra fan cost, both valued with the solver's energy weights at the hour they occur. Once a room reaches its night target, its damper stays closed until morning.

## 3. Step 1: prove or kill each fix

All runs are full 30-day episodes (`8640` steps) on `speed1` nodes (Xeon Gold 6130), pinned as in the V9 protocol. The comparison is the saved V9 result, allowed only if the simulator fingerprint is `ae56f298b71dca1d` and five V9 repeats match the saved scores exactly: `building_fresh_v8_4/fairbanks_0108`, `c2/building_train_5/singapore_4`, `c1/building_train_8/fairbanks_8`, `c2/building_train_8/denver_6`, `building_fresh_v8_5/phoenix_1015`. If any differs, V9 is rerun beside every fix.

"Together" means the change in the summed score. The 54 scenarios are `balanced-30` plus `fresh_v8-24`.

**Cold check, before Fix A is judged.** On `building_fresh_v8_4/fairbanks_0108`, run V7 with step logging and V7 with heating forced to start `16 h` before opening on every night below `268.15 K`. Record start time, cap hits and heating power. If the forced start cuts the comfort loss by less than `4%` of V7's total loss on that episode, no earlier start can pass Fix A's rule and Fix A is dropped.

| Fix | Scenarios run | Drop unless all hold |
|---|---|---|
| A | The 10 of 54 whose weather falls below `-5 C`: `building_fresh_v8_{1,4}/fairbanks_0108`, `building_fresh_v8_{3,6}/denver_0212`, `c{1,2}/building_train_2/fairbanks_2`, `c{1,2}/building_train_8/fairbanks_8`, `c{1,2}/building_train_2/denver_8` | `building_fresh_v8_4/fairbanks_0108` at least `4%` better than V9; none of the other 9 more than `0.3%` worse |
| B | All 27 two-person scenarios of the 54 | The 8 hot ones, where V9 tied V7 exactly, at least `0.5%` better together; none of the 8 more than `0.3%` worse; the other 19 lose at most `0.1%` together |
| C | All 54 | Scenarios whose score differs from V9 at least `0.5%` better together; none more than `0.3%` worse |

The 8 hot scenarios for Fix B: `c2/building_train_5/{atlanta_6,singapore_4}`, `c2/building_train_2/{phoenix_6,singapore_1}`, `c2/building_train_8/{phoenix_4,singapore_7}`, `building_fresh_v8_4/singapore_0326`, `building_fresh_v8_6/singapore_0813`.

If all three are dropped there is no V10, and V9 alone goes to Stage 10B.

## 4. Stage 10A: development

74 scenarios: `balanced-30`, `fresh_v8-24`, `stress-14`, `nofp-6`. In range means all except `stress-14`.

| Gate | Rule |
|---|---|
| 10A-1 Same code | All switches off equals V9 exactly (`abs_diff == 0.0`) on 5 full episodes |
| 10A-2 Benefit | `balanced-30` and `fresh_v8-24` together at least `0.3%` better than V9; on `balanced-30`, neither the one-person nor the two-person half worse than V9 |
| 10A-3 No harm | No in-range scenario more than `1.0%` worse than V7 |
| 10A-4 Tail | Over all 74: steps above `5.0 K` no higher than V7, and no wrongly released room beyond `3.5 K` |
| 10A-5 Cost of mistakes | On `balanced-30` and on `stress-14` separately, comfort given back at most `25%` of energy and carbon saved, against V7 |
| 10A-6 Clean run | `0` errors, `0` swallowed detector faults, summed run time at most `15%` above V7 |

If any gate fails, V10 is closed and V9 alone goes to Stage 10B. Overnight swings are reported whatever the verdict.

## 5. Stage 10B: one pass on `fresh_v10-24`

V7, V9 and V10 run in the same task on the same node. The bank is opened once. Rules apply separately to V9 and to V10.

| Gate | Rule |
|---|---|
| 10B-1 Benefit | At least `1.0%` better than V7, at least `18/24` wins, both halves better |
| 10B-2 No harm | No scenario more than `2.0%` worse than V7 |
| 10B-3 Tail | Total steps above `5.0 K` no higher than V7; each episode's peak at most `max(3.5 K, V7 peak + 0.25 K)`; no wrongly released room beyond `3.5 K` |
| 10B-4 Clean run | `0` errors and swallowed faults, mean controller time at most `15 ms` per step in every episode, packaged notebook matches the tested code within `1e-9` |

**Decision.** V10 passes and its pooled score beats V9's: V10 is the candidate. Otherwise, if V9 passes: V9. If neither passes: V7 stays and coding ends. Nothing is uploaded without the owner's approval.

An episode killed by cluster hardware may be resubmitted unchanged. A finished episode is never rerun.

## 6. Unseen bank `fresh_v10-24`

- `bank_sha256 = 17cc73ace17fe614908adbebca4f154d59838b69d74c3ce7ff6d36a9aaa0092f`
- `folds_csv_sha256 = a2d049a846433437d14b76f4e020adf72b3ac8253a952e81d4583319ca61eaa0`
- Builder `scripts/v10/build_fresh_v10_holdout.py`, SHA-256 `2cbdbc11653a98e038d9a63f6793c1d2e73495ed148efbbaa5783487d1110e84`.
- Six new buildings from the organisers' generator, seeds from `101001` (one seed, `101003`, rejected by the organisers' own floor-area check). Scenarios were loaded and reset only.
- **Disclosed exception:** the Fairbanks window starting 22 January overlaps development weather. No fully unused window has a day averaging below `-25 C`, and Fix A needs one. The buildings are new. The other 11 windows do not overlap development weather.
- All 12 windows partly overlap weather used by older, already opened holdout banks. The buildings differ.
- `fresh_v8-24` was opened by V9's Stage 9B. It is V10 development data.
