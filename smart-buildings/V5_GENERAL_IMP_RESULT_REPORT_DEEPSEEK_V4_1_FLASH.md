# V5 General Strategic & Technical IMP - Result Report

**Model / Auditor:** `deepseek/deepseek-v4.1-flash-1214` (repo-aware read-only second opinion)  
**Date:** `2026-12-19`  
**Full audit report:** [`V5_GENERAL_IMP_REVIEW_DEEPSEEK_V4_1_FLASH.md`](V5_GENERAL_IMP_REVIEW_DEEPSEEK_V4_1_FLASH.md)

---

## 1. Final Verdict

**`A_TIMEBOXED_V5_THEN_PAPER`**

- Time-box V5 to **Dec 19-22** (hard stop Dec 22 23:59 UTC).
- Implement only the principled **H1** multi-step ON-vs-OFF `Graph-2R2C` switch guard on DEV.
- Validate against a **fresh untouched procedural unseen-building holdout bank** (`>= 30` scenarios), not a 4th adaptive evaluation of `conf-15 + audit-18`.
- Pass -> submit V5 once and lock `{V5, V3}`.
- Fail or miss the deadline -> lock `{V3 59971136, V2 59272988}` and switch 100% to the `$15,000` OpenReview paper track on Dec 23.
- **No gate waiver, no post-holdout edit, no re-run.**

---

## 2. EV Summary (Illustrative, Assumptions Explicit)

| Option | P(LB prize) | LB EV | P(paper prize) | Paper EV | Total EV |
|---|---:|---:|---:|---:|---:|
| **A: V5 timebox + paper** | `0.001` | `$25` | `0.12` | `$1,800` | **`~$1,825`** |
| **B: lock now + paper** | `0.0005` | `$12.5` | `0.11` | `$1,650` | `~$1,663` |
| **C: leaderboard push** | `0.005` | `$125` | `0` | `$0` | `~$125` |

Leaderboard prize EV is negligible from `#757 / 1,156` (`0.01000`). Top 10% requires `0.00897` (`-10.3%`), and `#1` requires `0.00814` (`-18.6%`), roughly `5x` the measured omniscient occupancy oracle gain (`-3.70%` on `T8`). Paper track dominates total EV.

---

## 3. Repo-Verified Key Findings

1. **Evidence contradiction to reconcile first:** `reports/v4_coldtail_diag/ROOT_CAUSE.md:32` calls `proc_shift/b2_fairbanks_m15k` physically infeasible, while `reports/v4_stage4a/wave1b_summary.md:65,97` shows `D1_TailFeas` cut `>5K` from `3.17%` to `0.00%` and `wK` from `8.06 K` to `0.14 K` at `+59.99%` MAE. Reframe as "economically irrational recovery" vs infeasibility.
2. **H2 is already inert for boiler heating:** `gas_weight_scale = 0.65` and `recovery_weight_scale = 0.65` (`src/sb_ctrl/policies/switched_mpc.py:79-80`), so `lam_rht_rec == lam_rht` (`src/sb_ctrl_v4/switched_mpc_v8.py:1047-1057`). Any H2 change is a new global parameter with regression risk.
3. **H1 asymmetry confirmed:** `switched_mpc_v8.py:656-701` only has multi-step rollout on EoD coast-down (`best_c != 0`, `hours_left <= 0.42`, `max_oob_off <= 0.80`). A cold-deficit H1 guard must also include future fan/AC/pump/reheat energy and reheat capacity saturation, not just future regret.
4. **V4 holdout evidence verified:** `reports/holdout/v4_stage4d/summary.json`: `66/66`, pooled `-0.6918%`, `31/33` wins, `conf-15 -0.6551% 15/15`, `audit-18 -0.7308% 16/18`, `max_gt5k 0.1012%` on `building_train_1/fairbanks_1`, `worst_k 5.6196 K` vs V3 `4.5601 K`, `pol_ms 2.662`. V4 MAE on that scenario actually improved `-0.0781%` while the tail worsened.
5. **Locked V3/V2 are not tail-safe:** V3 has the same latent 1-step bug, sits only `0.44 K` below the cliff on `building_train_1/fairbanks_1`, has `3.173% >5K` on DEV `proc_shift/b2_fairbanks_m15k`, and `0.673% >5K` / `wK 6.87 K` on `nofp/building_train_2/fairbanks_2`.
6. **NoFP matters:** V3 `nofp_6` mean `0.008671` with `0.673% >5K`; V4 `0.008542` (`-1.49%`, `6/6`) with `0.000% >5K` and `wK 4.82 K`.
7. **Governance precedent:** V3 Stage 3E had an owner-approved Gate-5 waiver (`reports/v3_preregistration.md:109`). V4 rejection was correct; V5 must pre-register zero waiver and disclose the V3 waiver in the paper.
8. **ASHP quirk wording:** `air_source_heat_pump.py:201-205` caps billed electrical thermal power at `180 kW`; VAV reheat delivery remains uncapped via `vav.py:316-411` because ASHP has no `apply_heat_draw`/energy-balance cap (`hot_water_system.py:297-330`). State this chain precisely in the paper.

---

## 4. Proposed V5 Gates (Crisp, Zero Waiver)

**DEV (all must pass before any holdout touch):**
- `tune_15`: mean MAE vs V3 `<= -0.90%`, wins `>= 13/15`.
- `nofp_6`: mean MAE vs V3 `<= -1.20%`, wins `>= 5/6`, `0.000% >5K`, `max wK <= 5.00 K`.
- `dev_29_all`: mean MAE vs V3 `<= -0.45%`, wins `>= 21/29`.
- Tail safety on all 35 DEV+NoFP: no scenario `gt5k_pct > V3_gt5k_pct`; `b2_fairbanks_m15k <= 3.173% >5K` and `wK <= 8.06 K`; no `worst_k > V3_worst_k + 0.25 K`.
- Engineering: `pol_ms <= 5.0 ms`, unit/AST/parity pass, V3 fallback bit-exact.
- Any failure before Dec 22 23:59 UTC -> stop V5, lock `{V3,V2}`.

**Fresh holdout (`>= 30` locked unseen procedural scenarios, evaluated once):**
- Pooled MAE improves `>= 0.25%` vs V3 and wins `>= 22/30`.
- `gt5k_pct == 0.000%` on all fresh scenarios.
- On every scenario `worst_k <= 5.00 K` and `worst_k <= max(V3_worst_k, 3.50 K) + 0.25 K`.
- No scenario regresses `> +0.50%` vs V3.
- `pol_ms <= 5.0 ms`, full gateway parity, AST clean.
- Old `conf-15 + audit-18` only as secondary safety veto (`gt5k_pct <= V3_gt5k_pct` on all 33, `worst_k <= 5.00 K`), never for MAE selection.

---

## 5. Paper Track Recommendation

- **Framing:** rigorous methodology / benchmark-audit / negative-results paper, not a leaderboard solution. Strongest contributions: exact-parity replay (`0.000000%` NMBE, `max|Delta r_t| = 1.7e-8`), real-`sbsim` falsification of occupied PWM / TOU pre-cooling / RL, lag-honest occupancy oracle and `0.6/N_t` precision economics, accuracy-induced tail inversion, ethical ASHP integrity audit, pre-registration governance.
- **Highest-impact additional experiments:**
  1. Diagnostic-only ASHP `180 kW` counterfactual audit on DEV ASHP scenarios to quantify unbilled heat and score distortion (never submitted, explicit anti-exploit framing).
  2. Fresh untouched 30+ unseen-building procedural bank with paired bootstrap CIs and `NoFP`/cold-tail subsets (also used for V5).
- **Supporting cheap analyses:** full DEV component factorial for `TsaEchoFix`, `FlowTret`, `PrecondArrivalHold`, `EdgeDrain`; oracle precision-recall frontier figure; optional ASHRAE 62.1 min-OA ablation.
- **Schedule:** V5 Dec 19-22; paper experiments Dec 23-27; full draft Dec 28-Jan 5 (Jan 1 checkpoint, verify Entry/Merger Jan 3); revisions Jan 6-9 (Jan 7 checkpoint); Kaggle final 2-slot lock Jan 10-12; OpenReview submit Jan 13-14 with buffer before Jan 15.

---

## 6. Top 3 Hidden Risks

1. **Holdout reuse / adaptive selection:** 4th evaluation on `conf-15 + audit-18` is contaminated; mitigate with fresh locked bank, no waiver, full disclosure.
2. **Locked V3/V2 tail fragility on hidden cold or blind-metadata scenarios:** quadratic `>5 K` penalty is unbounded; V5 is tail insurance, not cosmetic optimization.
3. **Paper overreach on leaderboard-gap/exploit narrative and schedule slip:** avoid accusing leaders; report the ASHP counterfactual as a measured distortion hypothesis; freeze experiments by Jan 5 and submit OpenReview by Jan 13.
