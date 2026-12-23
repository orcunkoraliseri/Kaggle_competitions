# Version 9 Pre-Registration (`V9_BoundedRelease`)

- **Locked:** `2026-12-23 16:37 UTC`, before `src/sb_ctrl_v9/` exists and with `0` controller steps on `fresh_v8-24`.
- **Hard stop:** `2026-12-26 23:59 UTC`. If V9 has not passed Stage 9B by then, frozen V7 (`60239807`, Public LB `0.00948`) stays and coding ends immediately to protect the Round 2 paper.
- **No waivers, no repair round, no V10.** The first complete Stage 9A run and the first complete Stage 9B run count. After this lock, no rule or threshold may change.
- **Frozen baselines:** V7a (`V7_HASH = ec3490f849fe6378`), V8 (`V8_HASH = d86d73ab834ead80`, closed after Stage 8A FAIL), and V3 (`238f96383688d7e3`, untouched). "Better" and "worse" always mean V9 against V7a on the same scenario, run in the same job on the same processor.

## 1. What V9 is

V9 lives in a new self-contained package `src/sb_ctrl_v9/` sitting on frozen `src/sb_ctrl_v7/` (leaving `src/sb_ctrl_v7/` and `src/sb_ctrl_v8/` bit-for-bit untouched). It starts from V8 (`OptSplitV4` silent empty-room detector with `V4_CLEAN_COLD_PARAMS` + head-count-aware empty wait `ceil(163 / (rooms * people_per_room)) / 12` h) and makes **exactly three edits and two repairs** from `archive/reviews/V9_POST_V8_FAIL_IMP_REVIEW_CLAUDE_OPUS_5_6.md` (Section 3):

1. **Fixed 3.0 K release depth cap (heating and cooling).** In `switched_mpc_v13.py`, immediately after `read_release_depths`, clip both `cold` and `warm` release depths to `[0.0, 3.0]` K (`RELEASE_DEPTH_CAP_K = 3.0`). No weather- or rate-dependent scaling.
2. **No release in cooling weather for two-person (or higher) rooms.** In `switched_mpc_v13.py`, suppress all room releases (`cold = 0`, `warm = 0`) whenever V7's climate flag `st.is_warm_regime` is `True` and the learned `people_per_room >= 2` (updating `people_per_room` from `wb_cap_known` and, on Day 1 once `wb_peak > nz`, `ceil(wb_peak / nz)`).
3. **Skip the detector's discarded plant calculation.** In `release_sensor_v9.py`, subclass `OptColdV4` and `OptWarmV4` (`SensorOptColdV4`, `SensorOptWarmV4`) and override `_dispatch_core` to return its inert `"off"` plan immediately. Detector release flags must stay bit-identical to running `_dispatch_core`.
4. **Repair 1 — Catch and log swallowed detector errors, drop to V7 on the first one.** After every detector step, inspect `guarded_steps`, `last_error`, `sense_dead`, `wb_dead`, `t_dead`, inner step progression (`k`), branch-switch failures, and router fallback types. On the first fault of any kind (raised or swallowed internally), log it, increment `swallowed_sensor_errors` / `sensor_failures`, zero all release depths on that step immediately, restore V7's empty wait, and run plain V7 for the rest of the episode.
5. **Repair 2 — Use the widened lower band in V7's must-run rule.** Override `_read_comfort_bands` in `switched_mpc_v13.py` so released cold rooms widen `zlo_c` downward by `eff_cold` during active occupied release windows (`>= 13:00`, occupied, not end-of-shift, and not blocked by Edit 2). `zhi_c` stays unshifted so V7's `last_cool_step` night-flush memory is preserved; `low` and `high` are widened from raw comfort bounds in `_compute_targets` without shifting non-released rooms.

**Explicitly left out (forbidden in V9):**
- Night-cooling hysteresis (leave V7's night cooling untouched and disclose overnight swings alongside every summary).
- Re-checking latches, release time limits, live head-count pricing, morning timing tweaks, finer plant grids, "both departures" detector rewrite, or any diagnostic tuning round on the 50 development scenarios.
- Any modification to V3 (keep V3 frozen as-is).

## 2. Determinism and Hardware Protocol (Speed HPC)

All simulation batches run on Concordia Speed HPC (`sbatch -p ps -t 7-00:00:00`, `sb_*` names, `umask 077`, zero login-node compute, no Mac or GCE batches, never disturbing other projects' jobs).

- **Single processor family:** Pin all Stage 9A and Stage 9B jobs to `--constraint=speed1` (`Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz`, verified via job `1834562`).
- **Paired arms on one node:** Run both arms (`V7a` and `V9`) for a scenario inside the **same Slurm task on the same node**.
- **Pinned math routines:** Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1`, and `OPENBLAS_CORETYPE=SkylakeX` on every `speed1` task. Record `cpu_model`, `node`, and `platform` in every JSON result.
- **Pre-Stage 9A determinism check:** Before launching Stage 9A, run one 3-day cooling episode (`c2/building_train_5/singapore_4`, `864` steps) across 3 distinct `speed1` nodes and verify bit-identical MAE (`max |diff| == 0.0`).

## 3. Stage 9A: Development (All 6 Gates Must Pass)

Scenarios: `balanced-30` + `14` stress (`8` `train_proc` + `6` `v2_stress`) + `6` without floor plan (`nofp`) = `50` scenarios, `2` arms (`V7a`, `V9`) = `100` full episodes (`8,640` steps), plus the `5` same-code episodes (`V9_off` vs `V7a`). Score gates use only in-range scenarios (`balanced-30` and `nofp-6`); `stress-14` can veto on tail temperature and cost of mistakes, never on score.

| Gate | Exact Pre-Registered Rule |
|---|---|
| **9A-1 Same code** | `SwitchedMPCV13Policy(..., enable_additions=False)` reproduces `V7a` **bit-for-bit (`abs_diff == 0.0`)** on `5` full episodes (`8,640` steps) on `speed1`: 3 cooling (`c1/building_train_5/singapore_4`, `c2/building_train_5/singapore_4`, `c1/building_train_8/phoenix_4`) and 2 heating (`c1/building_train_8/fairbanks_8`, `v2_stress/v2_light_steel_minn`). |
| **9A-2 Benefit** | `balanced-30` pooled score `<= -1.5%` (at least `1.5%` better than `V7a`); one-person half (`c1`) `<= -2.0%`; two-person half (`c2`) `<= -0.5%`. |
| **9A-3 No harm** | No in-range scenario (`balanced-30` or `nofp-6`, `36` scenarios total) more than `1.0%` worse than `V7a` (`max pct <= +1.0%`). |
| **9A-4 Tail** | Across all `50` scenarios: total steps above `5.0 K` no higher than `V7a` (overall and separately on `balanced-30`, `stress-14`, `nofp-6`), AND **no wrongly released room exceeds `3.5 K`** (`max worst_wrong_k <= 3.5 K` across all `50` scenarios). |
| **9A-5 Cost of mistakes** | Comfort given back (`max(0, sum(comfort_loss_V9 - comfort_loss_V7a))`) is at most `25%` of energy+carbon saved (`sum((cost_loss + carbon_loss)_V7a - (cost_loss + carbon_loss)_V9) > 0`), separately on `balanced-30` AND on `stress-14`. |
| **9A-6 Clean run** | All `100` episodes complete with `0` errors (`reward_identity_max_err <= 1e-6`), **`0` swallowed detector errors** (`swallowed_sensor_errors == 0` and `sensor_failures == 0` in every V9 episode), and pooled V9 full-episode wall time (`sum(wall_s)`) at most `10%` longer than `V7a`'s (`<= 1.10 * V7a`). |

**Reported alongside Stage 9A, never a gate:**
- Overnight and working-hour 20-minute swings above `1.5 K` (mandatory disclosure in every summary).
- Score changes on `stress-14` and `nofp-6`.
- Per-episode policy mean/p99 ms and wall time ratios.
- `c1`/`c2` `building_train_8/fairbanks_8` visibility spike share.

## 4. Stage 9B: One Holdout Pass on `fresh_v8-24` (All 4 Gates Must Pass)

Runs **once**, only after Stage 9A passes `6/6` for the locked `V9_HASH`. Drops `pooled-33` (seventh use is no longer a test). Scenarios: `fresh_v8-24` (`24` episodes). Primary gated arms: `V7a` and `V9` (plus optional frozen `V3` and `OptSplitV4` paper-table baselines run in the same single pass so `fresh_v8-24` is never opened twice).

| Gate | Exact Pre-Registered Rule |
|---|---|
| **B1 Benefit** | `fresh_v8-24`: pooled score `<= -1.0%`, `>= 18/24` wins, one-person and two-person halves each `< 0.0%`. |
| **B2 No harm** | No `fresh_v8-24` episode more than `5.0%` worse than `V7a` (`worst_pct <= +5.0%`). |
| **B3 Tail** | `fresh_v8-24`: at most `2/24` episodes peak above `3.5 K`, none above `8.0 K`, total steps above `5.0 K <= max(V7a total, 24)`. |
| **B5 Clean run** | All Stage 9B episodes complete with `0` errors and `0` swallowed detector errors; pooled V9 episode wall time `<= 1.10 * V7a` and mean policy time `<= 10 ms` per step (if any cluster episode exceeds `10 ms`, re-timed once on the owner's M2 Pro Mac); packaged submission matches standalone V9 through Kaggle's grading gateway within `1e-9` on `building_train_8/atlanta_1` (`8,641` steps). |

- An episode killed by cluster hardware/preemption may be resubmitted unchanged; an episode that finishes is never rerun (except for timing).
- **Decision:** `4/4` passes V9 as an entry candidate (pairing `{V9, V7}` if Kaggle allows selecting 2 finals). Any failure keeps V7 live, closes V9 immediately, and starts the Round 2 paper.

## 5. Untouched Holdout Bank (`fresh_v8-24`)

- `bank_sha256 = 7d058f81828b114e0d4ed1a3623901f9f990194ebd3d14826160f811eb711ac9`
- `folds_csv_sha256 = da5f0146d619e76157d9ef96d9498bc1349f377c2909d58bbc959a4277b98712`
- Builder `scripts/v8/build_fresh_v8_holdout.py`, SHA-256 `7a5776a5598006a5a1090bffb018f19807696b8c3ebc335a1c55a0989fd15182`.
- `0` controller steps taken by any controller at V9 lock time. The Round 2 paper will disclose that V8's pre-registration originally reserved `fresh_v8-24` and V8 failed Stage 8A before opening it.

## 6. Mandatory Pre-Upload Checklist (Not Needed for Stages 9A/9B)

1. Owner checks Kaggle's official Rules page (best-of-2 selected finals vs latest valid upload).
2. Owner signs an amendment extending Apache-2.0 amendment `A1` from V7 to V9.
3. `NOTICE_V9_APACHE_2_0.txt`, `NOTICE_V7_APACHE_2_0.txt`, file-level Section 4(b) notices, and full `LICENSES/Apache-2.0.txt` bundled verbatim inside the Kaggle notebook.
4. Owner approves the upload itself before `2026-12-26 23:59 UTC`.
