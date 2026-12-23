# Version 8 Pre-Registration (`V8_DetWait`)

- **Locked:** `2026-12-23 08:27 UTC`, before `src/sb_ctrl_v8/` exists and with `0` controller steps on `fresh_v8-24`.
- **Hard stop:** `2026-12-26 23:59 UTC`. If V8 has not passed Stage 8B by then, V7 (`60239807`, Public LB `0.00948`) stays.
- **No waivers, no repair round.** After the first Stage 8B step, no rule here may change.
- **Baseline:** frozen V7a, `V7_HASH = ec3490f849fe6378`. "Better" and "worse" always mean against V7 on the same scenario.

## 1. What V8 is

V7a unchanged, plus two additions already tested in the diagnostic (`reports/v8_diag/`, `v8_diag_hash = d0ade05a1a22b975`):

1. **Empty-room detector.** The public Apache-2.0 notebook's detector (`OptSplitV4`, real last-cell settings) runs beside V7 as a silent sensor. From 13:00, in occupied mode only, V7 widens the temperature targets of rooms it marks empty. The detector's own actions are discarded, and its record of the last action is overwritten with what V7 applied.
2. **Longer empty-building wait.** `ceil(163 / (rooms x people per room))` five-minute steps, never shorter than V7's own wait. People per room is learned from the first workday, never read from the scenario.

**Left out:** later/deeper night cooling (stop rule 5 failed), and every lever on the "killed" list. No setting may be tuned after this lock.

**Safety:** any detector fault drops the building back to plain V7 for the rest of the episode.

## 2. What was already known at lock time

- All `balanced-30` results of the prototype: `-2.04%` pooled, `-2.77%` one-person, `-1.32%` two-person, `28/30` wins, `0` steps above 5 K. So `A1`, `A2` and the `balanced-30` parts of `A3` and `A4` are **expected** to pass. They are a check that the package equals the prototype, not new evidence.
- Largest wrong-release share: `0.9993%` (`c2/building_train_5/singapore_4`), just under the `1.0%` cap.
- **Not known:** any V8 result on the 14 stress scenarios, the 6 without floor plans, `pooled-33`, or `fresh_v8-24`.

## 3. Stage 8A: development (all five must pass)

Scenarios: `balanced-30` + `14` stress (`8` `train_proc` + `6` `v2_stress`) + `6` without floor plan (`nofp`) = `50`. Two arms: V7a and V8. Full `8,640` steps.

| Gate | Exact rule |
|---|---|
| **A1 Benefit** | `balanced-30` pooled score `>= 1.5%` better; one-person half `>= 2.0%` better; two-person half `>= 0.5%` better |
| **A2 No harm** | On `balanced-30`: at most `4/30` worse, none by more than `5.0%` |
| **A3 Right rooms** | In **each of the 50** scenarios, at most `1.0%` of released room-steps have someone inside. Afternoon (13:00-19:00) comfort loss at most `1.0%` of the pooled `balanced-30` score |
| **A4 Tail** | Total steps above 5 K no higher than V7's, separately on `balanced-30`, the stress 14 and the no-floor-plan 6 |
| **A5 Stable and fast** | Swings, speed and same-result rules below |

**A5 swings** (20-minute measure of `scripts/v8/run_v8_diag_task.py::swings`, room temperatures only, outside the controller):
- Working hours: in every scenario, no more room-steps above `1.5 K` than V7.
- All hours: the largest swing over the 50 scenarios is no larger than V7's largest, and in no scenario is V8's largest more than `1.0 K` above V7's.

*Why this wording.* The review said "no sustained swings" without a number. A literal zero at `1.5 K` cannot be met by V7 itself: at night, in empty buildings, V7 has `818` such room-steps on `balanced-30`. This definition was written **after** seeing `balanced-30`, where the prototype has **more** of them than V7 (`1,000`, `+22%`), a smaller largest swing (`4.46` against `4.60 K`), and at most `0.94 K` in working hours (V7 `0.93 K`). The night-time increase must be reported with the result.

**A5 speed:** mean controller time `<= 10 ms` per step in every episode. Cluster nodes are shared and mixed, so an episode above `10 ms` there is re-timed once on the named machine (the owner's Apple M2 Pro Mac, nothing else running) and that number counts.

**A5 same result:** Mac and Linux scores agree within `1e-9` on three full episodes named now: `c1/building_train_8/fairbanks_8`, `v2_stress/v2_cold_heavy_m15k`, `nofp/building_train_8/atlanta_1`.

**Equivalence check (must hold before Stage 8A counts):** the package reproduces the prototype's `V8_DetWait` score on all `balanced-30` scenarios within `1e-9`.

**Also reported, never a gate:** score change on stress and no-floor-plan scenarios; spikes in `c1`/`c2` `building_train_8/fairbanks_8`; detector failures (any failure is named).

## 4. Stage 8B: one holdout run (all five must pass)

Runs once, only after Stage 8A passes and `V8_HASH` is committed. Scenarios: `fresh_v8-24` + `pooled-33` (`conf-15` + `audit-18`, seventh use) = `57`. Two arms.

| Gate | Exact rule |
|---|---|
| **B1 Benefit** | `fresh_v8-24`: pooled `>= 1.0%` better, `>= 18/24` wins, one-person and two-person halves each better |
| **B2 No harm** | No `fresh_v8-24` episode more than `5.0%` worse |
| **B3 Tail** | `fresh_v8-24`: at most `2/24` episodes peak above `3.5 K`, none above `8.0 K`, total steps above 5 K `<= max(V7 total, 24)` |
| **B4 Old bank** | `pooled-33` pooled score no worse than V7. Everything else on it is information only |
| **B5 Clean run** | All `114` episodes complete with `0` errors; `<= 10 ms` per step under the A5 speed rule; the submission notebook matches the standalone run through the grading gateway within `1e-9` on `building_train_8/atlanta_1` (`8,641` steps) |

- An episode killed by the cluster (time, memory, node failure) may be resubmitted unchanged. An episode that finishes is never rerun, except for timing.
- **Decision:** 5/5 passes V8 as an entry candidate. Anything else keeps V7 and ends V8 coding.
- **Paper wording is judged separately and never gates entry:** "tail-safe" needs a peak `<= 3.5 K` in `>= 95%` of the 57 episodes and `0` steps above 5 K; "never releases an occupied room" needs `0` wrong releases on the holdout.

## 5. The untouched bank `fresh_v8-24`

- `bank_sha256 = 7d058f81828b114e0d4ed1a3623901f9f990194ebd3d14826160f811eb711ac9`
- `folds_csv_sha256 = da5f0146d619e76157d9ef96d9498bc1349f377c2909d58bbc959a4277b98712`
- Builder `scripts/v8/build_fresh_v8_holdout.py`, SHA-256 `7a5776a5598006a5a1090bffb018f19807696b8c3ebc335a1c55a0989fd15182`.
- Six buildings from the organisers' generator with unchanged default ranges, composite shape and their stratified materials. Seeds tried in order from `81001`; the first three valid one-person and first three valid two-person draws were kept (`81001, 81004, 81008, 81005, 81007, 81011`). The organisers' own area check rejected `81002, 81003, 81006, 81009`.
- Boiler plant, 06:00-19:00, no temperature shifts. The k-th one-person and k-th two-person building share the same four weather windows.
- All 12 windows start on a Sunday, like every shipped scenario, and have zero overlap with development windows of the same station.
- **Limits to disclose:** all 12 windows partly overlap months used in older holdout banks (different buildings; no fully unused 30-day window is left at any station). Rooms per building run from 26 to 94, above the 85 seen in development.
- Holdout guard: the shared scenario loader already refuses any name containing `building_fresh_`.

## 6. Before any upload (not needed for Stages 8A and 8B)

1. Owner signs an amendment extending Apache-2.0 amendment `A1` from V7 to V8. The detector source was marked "benchmark only, never submitted" in this repo, so its use in an entry needs that signature.
2. Kaggle's official Rules page checked: does the latest submission count, or the best of two selected?
3. `NOTICE_V8_APACHE_2_0.txt`, change notices inside every adapted file, and the full Apache-2.0 text inside the notebook.
4. Owner approves the upload itself.
