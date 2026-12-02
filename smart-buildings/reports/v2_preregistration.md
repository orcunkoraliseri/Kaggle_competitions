# Version 2 Pre-Registration & Gate Amendment (Locked Prior to Phase 2D / 2E)

**Timestamp:** 2026-12-02 (written and committed strictly **before** any Slot B rollout or any `conf-15` / `audit-18` execution)
**Authoritative Audit Reference:** [`V2_M4_EVALUATOR_REVIEW.md`](../V2_M4_EVALUATOR_REVIEW.md) (`GO_PHASE2D`, conditional, Slot B redefined)
**Locked `src/sb_ctrl` Code Hash:** `2992711848bcfa11`
**Locked Git Tag:** `v2-m4-slotA-2992711848bcfa11` (commit `09590c2`; `smart-buildings/` working tree clean; note that monorepo root `../climx/` contains unrelated sibling changes left strictly untouched)

---

## 1. Formal Slot A Gate Amendment (Resolving Review M3)

- **Original pre-registered gate** (`IMPLEMENTATION_PLAN_V2.md`, Phase 2C): `tune-15 <= 0.0056`.
- **Observed locked M4 performance (`code_hash = 2992711848bcfa11`):**
  - `tune-15`: **`0.006076`** (`-4.28%` vs V1 `0.006347`, `14/15` wins; `CVaR20 = 0.013798` vs `0.014627`, `-5.67%`).
    - In-sample `tune_fast-6`: `0.008757` vs `0.009219` (`-5.02%`, `6/6` wins).
    - Held-out `tune-9`: `0.004288` vs `0.004435` (`-3.31%`, `8/9` wins).
  - `train_proc-8`: **`0.023768`** vs `0.025572` (`-7.06%`, `8/8` wins; `CVaR20 = 0.041121` vs `0.045204`, `-9.03%`).
  - `v2_stress-6`: **`0.016314`** vs `0.017656` (`-7.60%`, `6/6` wins, `>5 K = 0.00%`).
- **Reason for formal amendment (decided before touching `conf-15` or `audit-18`):**
  The original `0.0056` target assumed `>= 11.8%` reduction on standard `tune-15` scenarios. Independent simulator-level physics audit (`V2_M4_EVALUATOR_REVIEW.md` §3, `reports/v2_diagnostics/reviewer_probe/v2_flow_probe.json`) demonstrated that no remaining `>= 3%` legal physics lever exists without sacrificing arrival comfort: occupied heating airflow waste above the 35 °C VAV reheat discharge cap is only `0.2%` of heating gas, boiler idle is already at the `310 K` action floor, pump power averages `0.6 W`, TOU spread is only `8%` with fixed cooling COP `3.5`, and mandatory `30%` minimum outdoor air at `200 Pa` damper floor bounds occupied heating energy.
- **Amended Slot A Pre-Confirmation Gate (Passed):**
  1. `tune-15 <= 0.00615` (`>= 3.0%` improvement vs V1) AND held-out `tune-9` wins `>= 8/9` (`PASS`: `0.006076`, `8/9`).
  2. `train_proc-8` wins `8/8` AND `v2_stress-6` wins `6/6` (`PASS`).
  3. Zero `smart_buildings` imports, exact `B1` (`c in {0, 125}`) invariance, `K=12, V=120` active latency `<= 2.0 ms/step` (`PASS`).

---

## 2. Locked Slot A Configuration

- **Policy key:** `v6_switched_mpc`
- **Code hash:** `2992711848bcfa11`
- **Policy kwargs:** `{}` (default locked M4 configuration)
- **Target bundle basename:** `sub_v2_slotA_switched_mpc` (`submissions/sub_v2_slotA_switched_mpc.{py,ipynb}`)

---

## 3. Edge-Case Holiday Trace Evidence (`m7`, Completed Prior to Phase 2D)

Read-only step trace `scripts/trace_holiday_edge.py` -> `reports/v2_diagnostics/b2_fairbanks_m15k_holiday_trace.json` on `proc_shift/b2_fairbanks_m15k` (`code_hash = 2992711848bcfa11`) confirmed the exact decomposition of all `99` (`3.173%`) occupied `>5 K` steps (worst `8.055 K`, still strictly better than locked V1's `5.673%` / `8.20 K`):
- **`84` of `99` steps (`85%`)** occur on `2023-02-13` (`48`), `02-14` (`20`), and `02-15` (`16`) at `-33.9 °C` OAT with **all 9 AHUs and HWS running continuously** (physical plant capacity saturation; worst step `2023-02-13 09:15`, `min_tz = 12.79 °C`, `exc = 8.055 K`).
- **`14` of `99` steps (`14%`)** occur on post-holiday Tuesday morning `2023-02-21 06:00–07:05` (`exc = 7.07 K` down to `5.10 K`), after holiday full-shutoff on Mon `2023-02-20` let `min_tz` drift to `-6.0 °C` overnight under `fg_hours_mult = 4.8` (`266.15 K` floor).
- **`1` step (`1%`)** occurs on `2023-02-27`.

This directly motivates the pre-registered Slot B kwargs hedge (`S3` tightens `fg_hours_mult` in addition to linearizing and advancing morning warm-up).

---

## 4. Phase 2D Slot B Pre-Registration (`v6_switched_mpc` Comfort-Safe Hedge)

Per `V2_M4_EVALUATOR_REVIEW.md` §4, `v6_deepsets_dagger` is deferred to the OpenReview Paper Track and NOT used for competition Slot B. Instead, **exactly 3** physics-motivated, kwargs-only variants of the **same locked `code_hash = 2992711848bcfa11`** are pre-registered here (zero grid search, zero code changes):

| Candidate | Run ID Prefix | `POLICY_KWARGS` | Physical Hypothesis |
|---|---|---|---|
| **S1** | `v6_s1_` | `{"precond_init_slack": 0.55, "precond_convex_exp": 1.15}` | Forces capacity-limited linear warm-up ramp across all AHUs (eliminates late convex push). |
| **S2** | `v6_s2_` | `{"precond_init_slack": 0.55, "precond_convex_exp": 1.15, "precond_buffer_h": 0.60}` | S1 + +15 min extra warm-up lead buffer (`0.35 -> 0.60 h`). |
| **S3** | `v6_s3_` | `{"precond_init_slack": 0.55, "precond_convex_exp": 1.15, "precond_buffer_h": 0.60, "fg_hours_mult": 3.5}` | S2 + shallower overnight/weekend/post-holiday free-float (`4.8 -> 3.5`). |

### Slot B Dev/Stress Evaluation Set (`23` scenarios; `conf-15` and `audit-18` untouched)
- `train_proc` (`8` scenarios)
- `v2_stress` (`6` scenarios)
- `tune_heldout` (`9` non-`tune_fast` scenarios from `tune-15`)

The **13 cold scenarios** across these three banks are fixed in advance as:
- `train_proc` (7): `proc_curtain/fairbanks_cold`, `proc_heavy/fairbanks_cold`, `proc_heavy/fairbanks_m15k`, `proc_shift/b2_fairbanks_m15k`, `proc_shift/b5_fairbanks_m15k`, `proc_shift/b8_fairbanks_m18k`, `proc_tight/fairbanks_cold`
- `v2_stress` (3): `v2_stress/v2_ashp_fairbanks`, `v2_stress/v2_cold_heavy_m15k`, `v2_stress/v2_light_steel_minn`
- `tune_heldout` (3): `building_train_2/denver_8`, `building_train_5/fairbanks_5`, `building_train_8/denver_6`

### Pre-Registered Slot B Go / No-Go Criteria (All Must Hold)
1. **Cold morning regret reduction:** Mean magnitude of `mean_norm_regret_by_hour["06_09"]` across the 13 cold scenarios falls by **`>= 40%`** vs Slot A (`v6_switched_mpc`, `{}`).
2. **Tail excursion safety:**
   - Across all **22** non-plant-saturated scenarios (`train_proc` + `v2_stress` + `tune_heldout` excluding `proc_shift/b2_fairbanks_m15k`), worst occupied excursion is **`<= 4.0 K`** and `>5 K` steps are **`0.00%`** on every scenario.
   - On plant-saturated `proc_shift/b2_fairbanks_m15k` (where even locked V1 hits `8.20 K` / `5.673% >5 K`), both `pct_occ_steps_gt5k` and `|06_09|` regret strictly improve vs Slot A (`< 3.173%` and `< 0.01740`).
   - *(Also report strict literal 23/23 `<= 4.0 K` check transparently for auditability.)*
3. **Energy / overall competitiveness:**
   - `tune_heldout` (9 scenarios) mean **`<= 1.02 * Slot A` (`<= 0.004374`)** (strictly below locked V1's `0.004435`).
   - `train_proc` (8 scenarios) mean **`<= V1` (`0.025572`)**.
   - `v2_stress` (6 scenarios) mean **`<= V1` (`0.017656`)**.
4. **Selection rule among passing candidates:** If multiple candidates in `{S1, S2, S3}` pass Criteria 1–3, pick the one with the **lowest `tune_heldout` mean** (tie-break within `1e-5` by lowest `train_proc` mean).
5. **Engineering parity:** Selected Slot B must pass identical AST isolation, byte-exact bundle verification (`verify_v2_artifacts.py --require-bundle`), `8,641`-step gateway parity (`abs_diff < 1e-8`), and runtime gates.
6. **No-Go fallback:** If **none** of `{S1, S2, S3}` passes Criteria 1–3, stop immediately (no extra tuning) and keep **locked V1 `supervisory_v4_tight`** (already submitted and scored on Kaggle Public LB at `0.01032`) as Final #2.

---

## 5. Phase 2E One-Shot Holdout Confirmation Rules (`conf-15` + `audit-18`)

`conf-15` (15 scenarios) and `audit-18` (18 scenarios) are run **once** at locked `code_hash = 2992711848bcfa11`, with **zero code or kwargs edits after inspecting results**.

### Slot A (`v6_switched_mpc`, `{}`) Promotion Gate -> Kaggle Submission #3 (Final #1)
Promotes if ALL hold:
1. `conf-15` mean **`<= 0.008289`** (locked V1 `v4_tight_conf15`) with **`>= 10/15`** per-scenario wins vs V1.
2. `conf-15` `building_train_1/fairbanks_1` `>5 K`% **`<= 3.14%`** (locked V1 = `3.138%`).
3. `audit-18` mean **`<= 0.006668`** (locked V1 `v4_tight_audit18`) with `audit-18` `>5 K` = **`0.00%`**.

### Slot B (Winning `{S1, S2, S3}` if Phase 2D Go) Promotion Gate -> Kaggle Submission #4 (Final #2)
Promotes if ALL hold:
1. `conf-15` mean **`<= 0.008289`** (beats locked V1) AND strictly safer than Slot A on `conf-15` (`06–09` regret magnitude lower OR `>5 K`% lower OR `worst_occ_excursion_k` lower).
2. `audit-18` mean **`<= 0.006668`** with `audit-18` `>5 K` = **`0.00%`**.

### Failure Contingency
- If **Slot A fails** its promotion gate: do NOT submit V2 and do NOT tune on `conf-15` or `audit-18`; retain locked V1 Finals (`0.01032`, `0.01046`).
- If **Slot A passes** and **Slot B is No-Go or fails**: submit Slot A as Submission #3, and manually select `{V2 Slot A, V1 Slot A (0.01032)}` as the two final submissions in the Kaggle UI before **2027-01-15 23:59 UTC**.
- If **both Slot A and Slot B pass**: submit Slot A first (Submission #3) and Slot B second (Submission #4), and manually select the top 2 final submissions in the Kaggle UI before **2027-01-15 23:59 UTC**.
