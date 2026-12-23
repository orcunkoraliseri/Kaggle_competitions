# V4 Post-Stage-4A.1 Wave 1 — Result Report

**Author / Auditor:** `DeepSeek V4.1 Flash` (repo-aware read-only IMP audit mode)  
**Date:** `2026-12-17`  
**Baseline:** Locked V3 `d08_g100_L5s2_253`, `code_hash = 238f96383688d7e3`, Public LB `0.01000` (`#757 / 1,156`)  
**Full forensic report:** [`V4_POST_WAVE1_IMP_REVIEW_DEEPSEEK_V4_1_FLASH.md`](V4_POST_WAVE1_IMP_REVIEW_DEEPSEEK_V4_1_FLASH.md)

---

## 1. Final Verdict

**`TARGET_0092_0094_ROBUST_TRANSFER_PLUS_TOMOGRAPHY`**

- **Conditional GO** for one Stage 4A.1 Wave 1b detached GCE gate run (`~35 min`, `c2d-highcpu-32`).
- **NO-GO** on `TARGET_SUB_0090_CLEAN_ARCHITECTURE`.
- **NO-GO** on chasing `#1 = 0.00814` from shipped-`sbsim` legal physics.

**Expected legal zero-exploit range from `0.01000`:**

| Case | Projected Public LB | Change vs V3 |
|---|---:|---:|
| Conservative legal clean V4 | `0.0095–0.0097` | `-3%` to `-5%` |
| Central legal clean V4 | `0.0094–0.0096` | `-4%` to `-6%` |
| Optimistic if unseen-building transfer fixes land | `0.0090–0.0093` | `-7%` to `-10%` |
| `#1 = 0.00814` | not reachable from verified legal `sbsim` physics | `-18.6%` |

---

## 2. Key Result Findings

1. **Wave 1 Tier-1 parity is verified:** `PASS 8/8`, `69,120` steps, `max |Δr| = 1.700e-08`, `|NMBE_elec| = 0.000000%`, `|NMBE_gas| = 0.000000%`, `CV(RMSE) <= 0.00001%`.
2. **Cumulative waterfall table is poisoned by the `L1_StartLate_Full` bug:** clean isolated measurements must be used for headroom budgeting.
3. **Legal oracle headroom is far smaller than the LB gap:**
   - Boiler tank drain: `6/6` wins, mean `-0.21%`.
   - Omniscient per-zone occupancy release: `-3.24%..-7.78%` depending on scenario, **weighted `≈ -3.3%` on `tune_fast-6`**.
   - Deep-cold start-late: real convex optimum `~0.55x` gives `-1.27%` on `fairbanks_8`, weighted `≈ -0.5%`.
   - Combined clean legal stack: **`≈ -4%` to `-5%`**; causal realistic **`-3%` to `-6%`**.
4. **Occupied AHU PWM is permanently KILLED:** `Strict50_0.60` raised gas `+3.0%` (`9672 -> 9962 W`) and comfort penalty `39×`; strict `200 Pa` PWM achieved only `5–6%` true `O_off` and regressed `+8–10%`; cooling PWM regressed `+9.1%`. The exact `35 °C` discharge-headroom convexity bound plus `5 W/m²K` slab coupling explains why.
5. **Wave 1 causal tomography failure is not a fair falsification of Rudra et al.:** it used a one-step residual heuristic with a hard `-2.0 K` cliff rather than the 5-step matched filter `[-1.08,+0.47,+0.24,+0.12,+0.08]` with airflow-weighted `T_ret` compensation.
6. **The main legal bridge is hidden-transfer robustness (bucket a):**
   - Verified `NoFP` tax: `atlanta_1 +10.41%` (`P 5.7×`), `fairbanks_8 +3.72%` (`P 4.6×`), `denver_3 +2.70%`, `phoenix_6 -0.04%`; weighted `≈ +2.5%` if hidden omits floor plans.
   - V3 observer uses area-weighted `T_ret` instead of exact flow-weighted `T_ret`, hard-coded `alpha0 = 12.06` / `g_mass0 ≈ 2.4×` true slab coupling, default `100 m² / 0.35 exposure` fallback when `floor_plan` is absent, and omits header resistance.
   - Hidden test is `6 unseen buildings × 5 unseen weather stations`; unseen OOD regimes can carry `5–15%+` transfer tax.
7. **Leaderboard artifact reality check:** `#1 = 0.00814` and the `115` teams below `0.00897` are plausibly driven by hidden OOD composition, public-split variance/small scenario count, and/or exploitation of the ASHP `180 kW` unbilled-heat bug (`v2_ashp_fairbanks` delivers up to `722 kW` while billing `180 kW`; `8,619 kWh` unbilled vs `31,102 kWh` billed). **This bug must not be exploited.**

---

## 3. Wave 1b — 10 Isolated Rungs (`tier1_8` + `NoFP` copies)

| Rung | Isolated lever | Gate |
|---|---|---|
| `R0` | Frozen V3 anchor re-run | Exact parity vs L0 `< 1e-6` |
| `R1` | Floor-plan-free robust topology/material fallback | `NoFP` mean `>= -4%`; regular `<= +0.5%`; `0 >5K` |
| `R2` | Exact flow-`T_ret`, `G_slab=5`, 3-node observer, header/discharge exact model | Paired `tune_fast-6 <= -0.5%`; no regression; RMSE improvement |
| `R3` | Post-13 exact matched-filter + simplex Bayes + flow-`T_ret` + continuous weights + `2.2 K` floor | Paired `<= -1.0%`; `FPR <= 0.2%`; `recall >= 50%`; `0 >5K` |
| `R4` | Separate morning arrival/empty-AHU tomography | Paired `>= -0.8%`; `FPR <= 0.1%`; `0 >5K`; else KILL |
| `R5` | Deep-cold start-late `0.55x` gated by OAT/heating load | `fairbanks_8/2 <= -0.5%`; no scenario `> +0.25%`; `0 >5K` |
| `R6` | Pre-dawn `P_AC=0` free-economizer flush only | Cooling paired `<= -0.3%`; no comfort/gas regression; else KILL |
| `R7` | Continuous cooling SAT/P_stat + observer-gated cooling margins | Cooling paired `<= -0.3%`; `0 >5K`; comfort share no worse |
| `R8` | Conformal asymmetric margins + gated weights + JIT tank-loss/drain | Paired `<= -0.3%`; `0 >5K`; else keep R2 only |
| `R9` | Schedule/holiday/18:55 hygiene + ASHP capacity-aware non-exploit guard | No tier-1 regression; ASHP no worse than V3; `0 >5K` |

---

## 4. `src/sb_ctrl_v4/` and Paper Track Plan

**Minimal architecture:**
- `src/sb_ctrl_v4/exact_billing.py` — Tier-1 parity-verified exact billing evaluator.
- `src/sb_ctrl_v4/topology_v4.py` — robust metadata parser with `NoFP` fallback, arbitrary `(K,V)`, schedules, VAVs.
- `src/sb_ctrl_v4/observer_v4.py` — exact 3-node/global-material observer, flow-weighted `T_ret`, bounded RLS/EMA, gated Bayesian tomography.
- `src/sb_ctrl_v4/switched_mpc_v8.py` — V3-derived deterministic switched MPC with only Wave-1b-winning levers; no PWM, no mechanical TOU pre-cooling, no indiscriminate `1.0×/0 mK`, no ASHP exploit.
- **Slot A:** gated V4 physics+tomography. **Slot B:** locked V3 (`0.01000`) or conservative V4 sibling with tomography/experimental levers disabled; never overwrite locked baselines.

**Paper Track (`$15,000`, due `Jan 14, 2027`):** anchor on exact `0.000000%` parity, the `35 °C` PWM falsification theorem, exact `70 W` lag `+1/+2` tomography discovery and honest causal precision/comfort trade-off, the verified `NoFP +10.41%` hidden-transfer gap, and the ASHP `180 kW` simulator billing audit without exploitation. Timeline: Wave 1b Dec 18–19 → V4 implementation/ablation Dec 20–Jan 5 → one-shot untouched holdout Jan 6–7 → Kaggle submit Jan 8 → paper submission Jan 14.
