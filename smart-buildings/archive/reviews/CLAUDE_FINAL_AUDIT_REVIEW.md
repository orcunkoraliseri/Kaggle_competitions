# Independent Final Audit: Execution, Implementation & Results (`neurips-2026-smart-buildings`)

**Auditor:** Claude (independent, adversarial, read-only) · **Date:** 2026-12-01
**Scope:** Phases 0–6. Plan, prior review closure, execution, code and physics, results, self-audit, and the two packaged notebooks.
**Method.** I trusted no claim in the project documents until I had checked it against `src/`, `submissions/`, `data/raw/`, or the raw rollout JSONs.
- **Repository changes:** none. This report is the only file written. `git status` shows no other change, and `src/` still hashes to `153a43253d69995a`.
- **Checks run** (scripts in the session scratchpad):
  - extracted the embedded bundles and diffed them byte-for-byte against `src/`;
  - recomputed all metrics from `reports/rollouts/*.json`;
  - checked observation normalization field-by-field on 12 buildings;
  - CRC-checked `data/raw` against the competition zip;
  - benchmarked runtime per building;
  - ran six in-memory 30-day rollouts.
- **Tiers used for rollouts:** `tune` and `train_proc` only. I did not run any policy on `conf` or `audit`.
- **Not done:** no SSH or SLURM jobs, no writes to `reports/`, no `--write-report`.

---

## 1. Executive Verdict: **`GO_UPLOAD`**

I found no upload blocker. Both final notebooks match the locked, validated code byte-for-byte, and that code reproduces its logged scores exactly.

**What I verified:**

| Check | Result |
| :--- | :--- |
| Embedded code | All 7 modules in each `.py` and `.ipynb` are byte-identical to `src/sb_ctrl/`. Each `.ipynb` matches its `.py`. `src/` still hashes to `153a43253d69995a`. |
| Reproducibility | Four independent 30-day reruns reproduce the logged per-scenario MAE to every printed digit. |
| Sensor normalization | The `ahs_` fix is correct on 12 buildings: 0 mismatches in 4,581 normalized fields. |
| Gateway parity | The inference contract and the 8,641-step parity both hold. |
| Splits and data | The splits are leak-free, and `data/raw` matches the competition zip (327/327 CRCs). |

**The `GO` in `PRE_SUBMISSION_REVIEW.md` still overstates three things:**

1. **Runtime margin.**
   - The reported 2.81 h was extrapolated from the smallest building on a fast desktop.
   - A building-mix-weighted local estimate is **5.3–6.0 h**.
   - Kaggle-hardware runtime has never been measured.
2. **Tail safety.**
   - `audit-18` is the mildest tier: its coldest strip averages −8.6 °C, against −21.4 °C in `conf`.
   - Its `0.00% >5K` result therefore says nothing about deep cold.
   - Slot B has a confirmed structural deep-cold comfort failure.
3. **Implemented features.** Slot B's "zero-lag ASHP detection" falsely latches on ordinary boiler buildings. I confirmed this on 3 of 4 scenarios I ran.

**Why none of these blocks the upload:**
- The ASHP latch and the cold weakness are already part of every Slot B score.
- Kaggle keeps the better of the two selected submissions, and Slot A covers deep cold.
- The runtime is about 97–99% host simulator, which no policy can change.
- Patching code now would invalidate the locked validation, and any re-tuning would leak `conf`/`audit` information.

**Recommendation:** upload both notebooks as-is. Use the first commit run to read off a Kaggle-hardware timing (§7).

## 2. Summary Counts

`BLOCKER: 0 | MAJOR: 5 | MINOR: 8 | OBSERVATION: 8`

---

## 3. End-to-End Lifecycle & `CLAUDE_PLAN_REVIEW.md` Closure Matrix

### Table 1: Phases 0–6, plan vs execution

| Phase | Planned (charter / `IMPLEMENTATION_PLAN.md`) | Status | Evidence |
| :---: | :--- | :---: | :--- |
| 0 | Simulator audit, EDA, `pid_water` anchor, gateway smoke | **VERIFIED** | Anchor recomputed from `reports/rollouts/anchor_pid_water.json`: full30 0.057872, tune 0.055122, conf 0.060621 (all MATCH). The Phase-0 smoke compared 0.0 with 0.0 on a Sunday (prior review B2); this was superseded in Phase 3D/5. |
| 1 | Architecture and 3-tier CV plan | **VERIFIED** (with drift; see m-7) | `IMPLEMENTATION_PLAN.md`, `reports/folds.csv` |
| 2 | Adversarial plan review | **VERIFIED** | `IMP_REVIEW.md`, `CLAUDE_PLAN_REVIEW.md` |
| 3 | Baselines and validated iteration; **early Kaggle smoke submission**; Branch C (ES residual) → C′; Branch D hedge | **DEVIATION_JUSTIFIED + GAP** | C → C′ (calibrated `supervisory_v5`) is justified by review §5.1. Branch D was built (`policies/hedge.py`, `hedge_v1`) and rejected on evidence (tune-15 0.011391). **GAP:** no Kaggle submission was ever made (charter Phase 3; B2 fix #2). **GAP:** O4 CMA-ES/BO + LOBO was never run; three kwargs presets were hand-picked. |
| 4 | One `conf` look per finalist; §5.3 portfolio gate | **DEVIATION_JUSTIFIED** | Exactly one `conf` run per finalist (`experiment_log.csv` rows 28–29). The pre-registered gate "A wins conf mean" **failed** for the pre-`conf` Slot A (`v5_econp`; ledger note `phase4_slotA_locked_conf15`), after which the slots were relabelled (MJ-5). No kwargs changed after `conf`. |
| 5 | Untouched `audit-18`; **runtime on Kaggle-equivalent hardware**; adversarial audit | **GAP** | Splits and parity: verified. Runtime was extrapolated from one smallest-building scenario (`scripts/smoke_gateway.py:304`; MJ-1). `audit-18` is too mild to confirm tails (MJ-4). The self-audit script has blind spots (m-6). |
| 6 | Self-contained notebooks, `DESCRIPTION.md`, maintenance prompt | **VERIFIED** (docs drift m-1…m-4) | Byte-identical bundles (§5); notebooks built 18:34 EST, **before** the `audit-18` runs (00:04 UTC = 19:04 EST), so no post-audit edits. |

### Table 2: Closure of every `CLAUDE_PLAN_REVIEW.md` item

| ID | Disposition | Proof (`file:line`) and note |
| :--- | :---: | :--- |
| **B1** occupancy single point of failure | **CLOSED** | Causal zero-level self-calibration at `src/sb_ctrl/observer.py:427-449`. Thresholds are relative to the schedule (`:458-475`), and warm standby replaces full OFF (`policies/supervisory.py:718-723, 793-798`). The regression test sets the **real** attribute (`scripts/test_core.py:74`) and asserts exact action and reward invariance for c ∈ {0, 125} (`:99-111`). |
| **B2** submission path never exercised | **PARTIALLY_CLOSED** | Full 8,641-step weekday parity on tune `b8/atlanta_1` passes with identical action SHA-256s (`reports/smoke_phase5_slot{A,B}/parity_report.json`). Still missing: a real Kaggle run (fix #2) and a measured, building-mix runtime (fix #3; MJ-1). |
| **M1** observer mass node | **PARTIALLY_CLOSED** | Slot B has a τ-bank {1.5…8 h} (`observer.py:28-29, 745-751`). However: the "keep exact α when the floor plan matches" fix was in `22f5729` and was **reverted** in `153a` (`observer.py:713-727` re-scales α by κ∈[0.55, 2.2]); g = 10 W/m²K vs the simulator's 5 (`observer.py:27`); and the docstring still says "Exact" (`:640`). Slot A keeps the legacy β = 0.08 node by design. |
| **M2** Phase-3C selection unsupported | **PARTIALLY_CLOSED** | `tune_fast` rebalanced to 2 scenarios per building (`reports/folds.csv`), and tune-15 was run for every candidate. But the pre-`conf` choice of `v5_econp` over `v4_tight` on a 0.000001 tie went **against** the "ties broken toward robustness" rule (v4 had better CVaR20 and >5K). `conf` then reversed it. |
| **M3** reproducibility | **CLOSED** | `code_hash` and kwargs are in every episode and ledger row, and the cache is keyed by hash and kwargs (`scripts/run_eval.py:91-101`). Mixed-hash runs are refused (`:141-146`), and presets are registered (`policies/__init__.py:30-34`). Residue: all Speed runs have `git_sha=nogit`, and legacy rows 0–8 still carry `tune_fast` values in `conf_p_term`. |
| **M4** extreme cold, heavy mass, capacity | **PARTIALLY_CLOSED** | `train_proc` exists: 8 scenarios, built only from **tune** windows (verified start dates 10-22, 02-12, 06-18, 06-04). The capacity-aware lead is in Slot B only (`supervisory.py:1213-1262`, cap 3.0 h). Slot A keeps the 2.5 h cap (`:1026, 1065-1072`) and the conditional 280 K floor (`:724-730`, drop 14 K, OAT < 263.15 K). Slot B's floor was loosened from a 5.5 K drop (`22f5729`) to 12.5 K (`153a`, `:1158`), and its deep-cold tail persists (MJ-2). |
| **M5** Slot B not orthogonal | **BYPASSED** | The decorrelated Branch D (`policies/hedge.py`) was built and rejected; `supervisory_hedge` was also rejected. Final Slot B shares with Slot A: `topology.py`, occupancy calibration, warm standby, HWS logic (`supervisory.py:735-856`) and the 1-step candidate solver (`:494-690`). See MJ-5. |
| **M6** plan drift / unverified claims | **PARTIALLY_CLOSED** | `mpc_pulse_v2` was dropped (good). Still open: the plan lists files that don't exist (`IMPLEMENTATION_PLAN.md:32,40,41`); the latency gate is checked only on a synthetic mock (`src/sb_ctrl/io.py:411-449`); and per-step p95/max latency is never logged (`experiment.py:122` takes the max of per-scenario **means**). |
| **m1** marginal weights | **CLOSED (B) / BYPASSED (A)** | Slot B uses exact combined denominators and holiday-as-weekend pricing (`supervisory.py:67-81`). Slot A still uses fixed denominators, now honestly labelled "Approximate" (`:53-64`). |
| **m2** single-AHU prefix | **CLOSED** | `topology.py:407-409`, with a semantic test at `io.py:356-362`. No real single-AHU building exists; every generated building uses `ahs` (12/12 checked). |
| **m3** holiday heuristic | **CLOSED** | `observer.py:458-475`, plus warm standby. |
| **m4** flow-cap prior | **PARTIALLY_CLOSED** | Slot B uses Σq_max or 20 (`observer.py:294, 400-401`). Slot A still uses 0.75·Σq_max (`:403`). |
| **m5** pump power | **CLOSED (B only)** | `supervisory.py:639-646`, enabled at `:1181`. |
| **m6** ASHP pricing | **REGRESSED** | The new detector (`observer.py:416-424`) **falsely latches on Boiler buildings** (MJ-3). It was never validated on a real multi-step ASHP run; the stress test only lowers T_hw max (`io.py:233`). |
| **m7** unocc-energy metric | **BYPASSED** | Still reported as before (`env_utils.py`); no per-regime split. Low impact. |
| **m8** SLURM hygiene | **PARTIALLY_CLOSED** | `trap` cleanup (`scripts/speed/eval_array.sbatch:24`) and `afterok` chaining (`submit_eval.sh:60-63`) added. The 7-day walltime is kept per the user's rule. The CPU cap counts only running jobs (`submit_eval.sh:31`) and still submits when over the cap (`:44-46`); see m-8. |
| **m9** conf hygiene | **CLOSED** | Parity now runs on a tune scenario, and `conf` was evaluated once per finalist. |
| **m10** runtime targets | **PARTIALLY_CLOSED** | Projection still comes from one smallest-building scenario (MJ-1). |
| **O1** ventilation debt | **CLOSED (B only)** | `supervisory.py:669-675`. |
| **O2** self-calibration | **PARTIALLY_CLOSED** | τ-bank and UA are implemented. Damper, pressure and recirculation floors are not learned. |
| **O3** capacity-aware recovery | **CLOSED (B only)** | `supervisory.py:1213-1262`. |
| **O4** CMA-ES/BO + LOBO + CVaR | **BYPASSED** | No optimizer was run. `scripts/analyze_tune_lobo.py` only summarizes three hand-set presets (`v5_def`, `v5_tcold`, `v5_econp`). |
| **O5** oracle headroom | **PARTIALLY_CLOSED** | `reports/oracle_bound.json` covers only 1,440 steps of `tune_fast` (headroom 0.08%). |
| **§5.3** two-slot design | **BYPASSED (inverted)** | Plan: Slot A = O4-tuned v5, Slot B = decorrelated conservative controller. Delivered: Slot A = legacy `v4_tight`, Slot B = `v5_econp`. Neither slot is decorrelated. |

---

## 4. Quantitative Results & Artifact Reconciliation

All values below were recomputed from `reports/rollouts/*.json`. CVaR20 is the mean of the worst ⌈0.2·n⌉ scenarios; >5K% is the mean of per-scenario percentages; worstK is the maximum over scenarios. Documents checked: `PROJECT_BOARD.md/.html`, `reports/submission_decision.md`, `PRE_SUBMISSION_REVIEW.md`, `submissions/DESCRIPTION.md`, `reports/pre_submission_audit/audit_summary.json`.

| Tier / metric | Recomputed: Slot A `v4_tight` | Recomputed: Slot B `v5_econp` | Reported | Status |
| :--- | :---: | :---: | :--- | :---: |
| tune-15 MAE / CVaR20 | 0.006347 / 0.014626 | 0.006346 / 0.014669 | same, all docs | **MATCH** |
| tune-15 0.6p / 0.2(c+e) / >5K / worstK | −0.000300 / 0.006048 / 0.05% / 6.83 | −0.000309 / 0.006037 / 0.07% / 7.75 | `PROJECT_BOARD.md:65,67` | **MATCH** |
| tune-15 B wins vs A; ratio vs `pid_water` | 8 A / **7 B**; 8.684× | 8.686× | "7/15", "8.68×" | **MATCH** |
| train_proc MAE / CVaR20 / >5K / worstK | 0.025572 / 0.045204 / 0.71% / 8.20 | 0.025415 / 0.045620 / 3.10% / 10.79 | all docs | **MATCH** |
| train_proc B wins | 2 A / **6 B** | — | "6/8" | **MATCH** |
| train_proc "8.7× better than PID" | no `pid_water` run on train_proc | — | `PROJECT_BOARD.html` (Phase 3D card) | **MISMATCH** (unsupported; the 8.7× is tune-15's ratio) |
| conf-15 MAE / CVaR20 / >5K / worstK | 0.008289 / 0.022769 / 0.21% / 7.27 | 0.008927 / 0.026003 / 2.06% / 11.36 | all docs | **MATCH** |
| conf-15 A vs B wins; vs anchor | **9 A** / 6 B; 15/15 (7.313×) | 15/15 (6.791×) | "9/15", "7.31×", "15/15" | **MATCH** |
| conf `b1/fairbanks_1` MAE / 0.6p | 0.04541 / −0.00218 | 0.05548 / −0.01544 | `submission_decision.md:26,28` | **MATCH** |
| conf non-arctic (14) mean | 0.005638 | 0.005602 | "0.005602 vs 0.005637" | **MATCH** |
| "B beats A on **all** phoenix/singapore conf scenarios" | `b4/phoenix_8`: A 0.00172 < B 0.00176 | B wins 5/6 | `submission_decision.md:17`, `PROJECT_BOARD.md:94`, `DESCRIPTION.md:83`, HTML | **MISMATCH** |
| conf c+e | 0.007891 | 0.007674 | same | **MATCH** |
| audit-18 MAE / CVaR20 / >5K / worstK | 0.006668 / 0.015286 / 0.00% / 1.78 | 0.006847 / 0.016021 / 0.00% / 1.13 | all docs | **MATCH** |
| audit per-building (1…6) | .00880/.01326/.00530/.00369/.00225/.00671 | .00873/.01393/.00537/.00367/.00231/.00707 | `PROJECT_BOARD.md:99-100` | **MATCH** |
| audit B wins (incl. all 3 on `audit_1`) | 13 A | **5 B** | "5/18" | **MATCH** |
| audit / train_proc `pid_water` anchor | — | — | "—" | **MISSING** (no baseline for difficulty) |
| max_identity_err (8 canonical runs) | ≤ 2.38e-08 | ≤ 4.77e-08 | "≤ 4.77e-08" | **MATCH** |
| Ledger `pol` mean / "max" | conf 1.58 / 4.02 | tune 2.14 / **7.15**; conf 2.56 / **5.13** | `PROJECT_BOARD.md:65,90` | **MATCH** (but "max" means the max of per-scenario **means**, inflated by contention; see m-5) |
| (K=12, V=120) synthetic active latency | 1.15 ms | 1.76 ms | 1.15/1.76 (review, `DESCRIPTION.md`, `audit_summary.json`) vs **1.06/1.68** (`submission_decision.md:30`) | **MISMATCH** (inconsistent across docs) |
| Gateway parity abs_diff; action hash | 3.64e-11; identical | 9.42e-11; identical | same | **MATCH** |
| "Gateway" wall-clock | gateway 337.72 s; standalone 338.15 s | gateway 334.56 s; standalone 337.24 s | "338.15 s / 337.24 s" | **MISMATCH** (label: these are the standalone-script times) |
| Projected 30-scenario hours | 2.814 (arithmetic correct) | 2.788 | "≤ 9 h, 2.8 h" | **MATCH arithmetically; methodology biased about 2× low (MJ-1)** |
| Slot roles in tables | Final: A = `v4_tight` | Final: B = `v5_econp` | `PROJECT_BOARD.md:65,67,79,82`, HTML cards, ledger notes rows 28–29 say the reverse | **MISMATCH** (stale labels) |

---

## 5. Runtime, Contract & Hidden-Test Edge-Case Verification

| Check | Result | Evidence |
| :--- | :---: | :--- |
| **Notebook & Embedded Hash Parity** | **PASS** | All 7 bundled modules (`__init__`, `topology`, `observer`, `policies/{__init__,supervisory,hedge,mpc}`) are SHA-256 identical to `src/sb_ctrl/` in both `.py` and `.ipynb`. The `.py` and `.ipynb` tails are identical. `POLICY_KEY`/`POLICY_KWARGS` are exact: A = `supervisory_v4_tight`, `{}`; B = `supervisory_v5` with the 6 locked kwargs. Recomputed `src` hash = `153a43253d69995a`. |
| **Offline / Isolation AST** | **PASS** | Bundled imports are stdlib, `numpy`, and optional `cv2`/`scipy.ndimage` with a pure-NumPy fallback (`topology.py:18-26, 116-122`). No `smart_buildings` or network imports. Nothing Python 3.11+-only is bundled. |
| **Kaggle Inference Server Lifecycle** | **PASS** | The real contract is a `Policy` class, not `predict()`: `SmartBuildingsInferenceServer(SubmissionPolicy).run(...)`. A fresh policy is built whenever metadata arrives (`kaggle_evaluation/smart_buildings_inference_server.py:106-107`), so no state leaks across scenarios. With `KAGGLE_IS_COMPETITION_RERUN` set it calls `serve()`; otherwise it runs a local gateway on the mounted `evaluation_scenarios` (`core/templates.py:252-264`). Outputs are float32/int32 and reshaped to spec. Benign side effect: it writes `./_sb_bundle/` into the working directory. It assumes the data is mounted at `/kaggle/input/neurips-2026-smart-buildings`; if not, it fails loudly at import (visible in the commit run). |
| **ASHP Multi-Step Readiness** | **RISK** | No ASHP building was ever simulated: the official generator hard-codes `Boiler` (`smart_control/utils/scenario_generator.py:1023`), and all 12 buildings I checked are Boiler. Slot B's detector false-latches on boilers (MJ-3). On a true ASHP, Slot A prices heat at the gas weight: roughly right in mild weather, under-priced below about −15 °C (more energy, no comfort risk). |
| **Extreme Cold / Tail Safety** | **RISK** | Slot A: conf `fairbanks_1` (−42 °C) 3.14% >5K, train_proc ≤ 5.7%. **Slot B: 30.9% >5K with all-day deficits** (MJ-2). `audit-18` cannot test this regime (MJ-4). |
| **Topology & Normalization Edge Cases** | **PASS** | Live check on 6 training and 6 audit buildings (K 3–9, V 24–85): **0 of 4,581** normalized fields differ from the simulator's own normalizer. `num_occupants` is not in the normalization metadata (read raw; B1 handles both scalings). Non-contiguous IDs, mismatched `zone_map`, NaN/Inf and 20 kPa are covered only by synthetic tests (`io.py:345-397`). |
| **9-Hour Wall-Clock Margin** | **RISK** | Local single-process benchmark (300 steps per building, sim + policy + 6.1 ms relay): training-mix **5.96 h** (A) / 5.89 h (B); audit-mix 4.68 h; `b8` alone 2.92 h. The documented 2.81 h is the `b8`-only figure. Kaggle hardware was never measured, and it is likely slower than this Core Ultra 7 265 desktop. The policy is only 0.5–2.3 ms of 74–83 ms per step (≤ 3%). |
| **Anti-Leakage & Split Hygiene** | **PASS** | No building or strip overlap across tune/conf/audit (all 48 strips covered). train_proc uses only tune windows. One `conf` and one `audit` run per finalist; no code change after `conf` (all `153a` runs; `src` last modified 20:45 UTC, before `conf` at 23:13 UTC). `data/raw` CRC-identical to the zip (327/327; extras are only `__pycache__`). |
| **Self-Audit Completeness** | **RISK** | See m-6. I independently closed each gap; all pass except the runtime and tail items above. |

---

## 6. Detailed Findings

### BLOCKER

None.

### MAJOR

#### MJ-1: Runtime safety margin overstated about 2×; Kaggle runtime never measured
- **Evidence**
  - **Where 2.81 h comes from:** `scripts/smoke_gateway.py:304` scales **one** scenario by 30. That scenario, `building_train_8/atlanta_1`, is the **smallest** building (K = 3, V = 30).
  - **Speed figures are unreliable:** sim time per step for the same building ranges 85–448 ms on `b2` (`reports/rollouts/*`), i.e. it is dominated by node contention.
  - **My single-process benchmark (sim ms/step):**

    | Building | sim ms/step |
    | :--- | :---: |
    | b8 | 33.9 |
    | b7 | 41.4 |
    | b1 | 68.9 |
    | b4 | 93.7 |
    | b5 | 93.8 |
    | b2 | 123.8 |
    | audit_4 | 109.5 |

  - **Projection with relay (6.1 ms/step, from `parity_report.json`):** 5.96 h for a 30-scenario training-like mix, 4.68 h for an audit-like mix.
  - **Requirements not met:** charter Phase 5 item 3 ("measured … on Kaggle-equivalent hardware") and B2 fix #2 (an early Kaggle submission).
  - **Possibly more scenarios:** `kaggle_evaluation/gateway.py:123` mentions "a full 48 scenario sweep". If the hidden set were larger than 30, runtime would scale linearly.
- **Impact:** If Kaggle's CPU is about 1.5× slower than this desktop on a training-like mix, the run reaches the 9 h cap. A timeout scores nothing for that submission. Two mitigating facts:
  - The policy is ≤ 3% of step time, so no policy-side change can buy meaningful margin.
  - The hosts sized the set so that "one policy over the whole set fits inside a single Kaggle session" (`smart_buildings/training_set.yaml:7-8`).
- **Fix:** no code change. Correct the runtime figure in the documents, and use the commit-run calibration check in §7.

#### MJ-2: Slot B has a structural deep-cold comfort failure (all-day, not just morning recovery)
- **Evidence**
  - **`conf b1/fairbanks_1` (mean −21.4 °C, min −42 °C):**

    | Metric | Slot B | Slot A |
    | :--- | :---: | :---: |
    | 0.6p | −0.01544 | −0.00218 |
    | Occupied steps >5 K | 30.9% | 3.14% |
    | Mean gas (heating delivered) | 140 kW | 151 kW |

    Slot B's normalized regret per hour bucket stays flat all day: −0.054 (06–09), −0.044 (09–12), −0.046 (12–16), −0.044 (16–19). Slot A's decays from −0.017 to −0.0006.
  - **The same pattern on train_proc (>5K):**

    | Scenario | Slot B | Slot A |
    | :--- | :---: | :---: |
    | `b8_fairbanks_m18k` | 6.55% | 0.00% |
    | `b2_fairbanks_m15k` | 17.15% | 5.67% |
    | `proc_heavy/fairbanks_m15k` | 0.87% | 0.00% |

  - **Not caused by the ASHP latch (MJ-3):** with the detector disabled, `b8_fairbanks_m18k` gets *worse* (0.049700 vs 0.049561), and `b2_fairbanks_m15k` is unchanged (0.025462).
  - **Likely drivers (hypothesis; not isolated):**
    - Heat is priced about 30% higher than in Slot A: 0.90 × exact gas ≈ 0.94e-6 /W vs 0.55 × 1.31e-6 ≈ 0.72e-6 /W (`supervisory.py:1196` vs `:63, 1107`).
    - `vent_debt_weight=0.50` penalizes ventilation air sent to in-band zones (`:669-675`).
    - The night drop is 12.5 K and the cold-lead cap is 3.0 h.
- **Impact:** On any hidden scenario colder than about −25 °C, Slot B loses about 0.01 MAE on that scenario (about 0.0003 on the 30-scenario mean, roughly 4%). Slot A does not have this problem, and Kaggle keeps the better submission, so the portfolio is protected as long as Slot A runs.
- **Fix:** safe to defer. Any fix is post-`conf` tuning and would need fresh validation tiers. Do not change Slot B before upload.

#### MJ-3: Slot B's "zero-lag ASHP detector" (m6) falsely latches on boiler buildings
- **Evidence**
  - **Detector rule:** a commanded gap > 2 K that is reached within 0.15 K by the next observation counts as a hit; 3 net hits latch it **permanently** (`observer.py:416-424`).
  - **Why a boiler trips it:** the energy-balance boiler fires exactly enough to land on its setpoint whenever the upward gap ≤ heating_rate × 5 min = 2.5 K (`smart_control/simulator/boiler.py:167-178`; `boiler_heating_rate = 0.5` in `config.gin`). A coil draw extends this to downward gaps as well.
  - **In-memory 30-day reruns of the locked v5_econp:**

    | Scenario | Latched? | Logged MAE reproduced exactly |
    | :--- | :--- | :---: |
    | `b8_fairbanks_m18k` | yes, day 2.1 | 0.049561 |
    | `b8/atlanta_1` | yes, day 9.0 | 0.004548 |
    | `b2/fairbanks_2` | yes, day 10.0 | 0.011616 |
    | `b2_fairbanks_m15k` | no (max 2 hits) | 0.025462 |

  - **Consequence once latched:** reheat is priced at 0.85·λe/COP (`supervisory.py:1192-1194`), and the T_hw target is forced to the maximum (`:852-853`).
    - COP = clip(3.2 + 0.05(T_out − 280.15), 1, 5), so ≤ −37 °C gives COP = 1, and heat is priced about 2.1× the gas weight.
    - At 0 °C it is about 0.74× the gas weight.
- **Impact:** The behaviour is already inside every v5 validation score, so this is not a hidden-test surprise. It does mean `DESCRIPTION.md:79` and `submission_decision.md:16` advertise a feature that misfires. Measured effect where I could isolate it: +0.28% (the latch helped).
- **Fix:** defer. Don't patch the locked bundle. If a v5.1 is ever built, latch only on evidence a boiler cannot produce (for example, a > 2.5 K upward gap closed in one step), and validate on a real ASHP scenario.

#### MJ-4: `audit-18` is the mildest tier, so the `GO`'s tail-safety claim is unsupported
- **Evidence:** 30-day strip statistics recomputed from `weather/*.yaml` and the CSVs:

  | Tier | Coldest strip (mean / min) | Mean of strip minima | Hottest strip (mean) |
  | :--- | :--- | :---: | :--- |
  | audit | `minneapolis_1`: −8.6 °C / −24.4 °C | 0.7 °C | 28.4 °C (no Phoenix summer) |
  | conf | `fairbanks_1`: −21.4 °C / −42.0 °C | 5.6 °C | `phoenix_5`: 36.8 °C |
  | tune | `fairbanks_8`: −10.6 °C / −23.9 °C (`fairbanks_2` min −25.6 °C) | 6.3 °C | `phoenix_4`: 34.4 °C |

  - All 6 audit buildings share the generator defaults: Boiler, schedule 06:00–19:00, comfort band 294–297 K (verified live).
  - No `pid_water` anchor was run on audit or train_proc (`PRE_SUBMISSION_REVIEW.md:26,28`).
- **Impact:** "`>5K = 0.00%` on unseen audit-18" (`PRE_SUBMISSION_REVIEW.md:14`, `DESCRIPTION.md:73,84`) shows generalization to new *geometry*. It does not show safety in hard climates. The unseen hidden stations may include harsher climates; the gateway docstring examples mention `riyadh_jul`.
- **Fix:** documentation only. Restate the conclusion as "new building geometries in mild-to-cold climates; deep-cold evidence comes from `conf`/`train_proc` only."

#### MJ-5: The two slots are not orthogonal; Slot B's hedge value is small, and the slot swap was a post-`conf` relabel
- **Evidence**
  - **Shared code:** the slots share the topology parser, occupancy calibration and warm standby, HWS logic and the candidate solver (Table 2, M5).
  - **Per-scenario differences are mostly small:** |ΔMAE| ≤ about 3% on most scenarios. The exceptions are 4–6% on train_proc `curtain` (A better) and `b8_phoenix_p8k` (B better), 7–10% on `audit_2/denver_1` and `audit_6/minneapolis_8` (A better), and 22% on conf `fairbanks_1` (A better).
  - **Head-to-head record:** Slot B wins only on tune (by 1e-6) and on the train_proc mean (by 0.6%). It loses `conf`, `audit-18` (13/18) and every CVaR20.
  - **Relabel:** the ledger notes show v5_econp was the pre-`conf` Slot A (`phase4_slotA_locked_conf15`). It failed the pre-registered "A wins conf mean" gate (manager prompt, step 4), after which the labels were swapped.
- **Impact:**
  - **No score bias:** both notebooks are final selections and Kaggle keeps the better one, so slot order cannot change the score and the swap introduces no selection bias.
  - **Little option value:** Slot B pays off only if the hidden set is mild-to-hot with no deep cold, and even then by ≤ about 1%.
  - **Shared blind spots:** a host occupancy or schedule change, ASHP buildings, or non-default schedules would hit both slots together.
- **Fix:** none before upload. No validated decorrelated alternative exists (`hedge_v1` and `supervisory_hedge` both lost), and Slot B costs nothing to keep. Disclose the relabel in `submission_decision.md`.

### MINOR

- **m-1: False claim "B beats A on all phoenix/singapore conf scenarios"** (`reports/submission_decision.md:17`, `PROJECT_BOARD.md:94`, `submissions/DESCRIPTION.md:83`, HTML portfolio card).
  - `b4/phoenix_8`: A 0.00172 vs B 0.00176. Correct statement: "5/6".
  - Fix: edit the wording. No upload impact.
- **m-2: Unsupported "train_proc 0.025415, 8.7× better than PID"** (`PROJECT_BOARD.html`, Phase 3D card). No `pid_water` run exists on train_proc. Fix: delete the claim or run the anchor.
- **m-3: Stale slot labels.**
  - `PROJECT_BOARD.md:65,67,79,82` mark `v5_econp` as "Slot A (Locked)" and `v4_tight` as "Slot B (Locked)".
  - The HTML has "Orthogonal Slot B Hedge Locked: v4_tight" and "locked Slot A v5_econp".
  - The ledger notes in `experiment_log.csv` rows 28–29 are reversed.
  - Fix: relabel as "pre-`conf` role" / "final role".
- **m-4: Inconsistent latency and wall-clock figures.**
  - Synthetic latency: 1.06/1.68 ms (`submission_decision.md:30`) vs 1.15/1.76 ms elsewhere.
  - "338.15 s / 337.24 s" are standalone-script times, not gateway times (gateway: 337.72 / 334.56 s).
  - Fix: harmonize, and cite `audit_summary.json`.
- **m-5: The plan's hard "≤ 5.0 ms/step max" gate (`IMPLEMENTATION_PLAN.md:105`) was never evaluated on real rollouts.**
  - The ledger's `policy_max_ms_per_step` is the max of per-scenario **means** (`experiment.py:122`). It reads 7.15/5.13 ms for B, inflated by contention (sim 446/263 ms/step on those same tasks).
  - My uncontended benchmark: per-step max 1.4–7.6 ms (`b2`) and means 0.5–2.3 ms. That is far below the 60 s per-turn limit (`gateway.py:91`), so there is no runtime consequence.
  - Fix: document the measured per-step p95/max.
- **m-6: `scripts/audit/verify_artifacts.py` has weak or tautological checks.**
  - The `.ipynb` is checked only for `nbformat` and cell count (`:97-99`); its bundle is never parsed or hash-compared.
  - The "hash match" is a substring search for the hash in the header comment (`:50`), not a byte comparison of the bundle with `src`.
  - `data/raw` integrity is not checked at all, though `PRE_SUBMISSION_REVIEW.md:17` claims it.
  - Ledger `code_hash` consistency is not checked (`v4_tight_fix_tune15` is `22f5729`).
  - Stress and latency tests are synthetic, and the "ASHP" case only lowers T_hw max (`io.py:233`).
  - The B1 test uses default v5 kwargs over 576 steps.
  - All of these gaps were closed independently in this audit (all pass), so no upload impact. Fix: add byte-diff, CRC and ledger-hash checks.
- **m-7: Plan and code drift.**
  - `conservative_shield.py`, `generate_procedural.py` and `optimize_cprime.py` are listed (`IMPLEMENTATION_PLAN.md:32,40,41`) but don't exist.
  - O4 was never run.
  - The M1 α fix was reverted (`observer.py:713-727` vs the `22f5729` bundle).
  - The "Exact … energy-balance" docstring is still there (`observer.py:640`).
  - Fix: sync the plan for the post-mortem and the Paper Track.
- **m-8: Speed scheduling hygiene.**
  - `submit_eval.sh` counts only **running** jobs toward the 32-CPU cap (`:31`) and still submits with `CAP=4` when already over the cap (`:44-46`). Back-to-back submissions can therefore exceed 32 CPUs, which explains the 3–4× sim-time inflation and the misleading `proj_259200_h` values (4.9–10.4 h).
  - All Speed runs have `git_sha=nogit`.
  - No login-node compute was found.
  - Fix: count pending tasks too, and refuse to submit when over the cap.

### OBSERVATION

- **o-1: The `code_hash` change from `22f5729` to `153a` does not affect Slot A.**
  - I extracted the `22f5729` bundle from `submissions/sub_phase3d2_supervisory_v4_econ.py` and diffed it against `src`. `topology.py` and `mpc.py` are identical. The `observer.py` changes touch only the calibrated (v5) path plus new optional parameters. The `supervisory.py` changes are new optional arguments whose defaults equal the old behaviour (`observer_beta_mass=0.08`, `disable_occ_shutoff=False`), v5 default kwargs, and the new `OrthogonalLegacyHedgePolicy`.
  - `v4_tight`'s legacy path is therefore unchanged, and `v4_tight_fix_tune15` is comparable with the `153a` runs.
  - Note the v5 **defaults** did change (night drop 5.5 → 12.5 K, lead cap 5.5 → 3.2 h, and others), but all v5 candidates ran on `153a`.
- **o-2: Reproducibility is exact.** Four locked-code in-memory reruns reproduced the logged per-scenario MAE to every printed digit (Slot B; 2 tune and 2 train_proc scenarios).
- **o-3: The CV harness truncates episodes at 8,640 steps; the gateway scores 8,641.** Logged MAEs therefore differ slightly from Kaggle scoring. For `b8/atlanta_1` the final step contributes −0.067, so the logged MAE is 0.17% low. This is immaterial to ranking.
- **o-4: The `ahs_` bug is fixed cleanly** and adds no new assumption. Lookups use exact measurement names with an `ahs_`/`ahu_N_` fallback (`topology.py:391-414`). Hidden single-AHU buildings are covered only synthetically.
- **o-5: Time handling is consistent on the shipped data.** Simulation timestamps are naive, and comfort status comes from the observation (`topology.py:455`). Pre-conditioning uses hour-of-day features (`:462-473`). A tz-aware hidden scenario would shift only the pre-conditioning timing, not comfort detection.
- **o-6: The notebook's commit run gives a free Kaggle timing point.** In non-rerun mode it runs the full `evaluation_scenarios/building_train_1/atlanta_2` episode, and the gateway log prints the elapsed seconds (`gateway.py:347-350`). Local reference: about 69.5 ms/step + 6.1 ms relay × 8,641 ≈ **650 s (about 11 min)**.
- **o-7: Performance headroom is small.**
  - Both slots are 6.8–8.7× better than `pid_water`. Comfort is ≤ 5% of MAE outside deep cold; the rest is energy and carbon, which plant physics largely bounds.
  - No low-risk pre-upload change would plausibly improve the hidden-set score more than it risks.
- **o-8: The Slot A/B swap does not bias the score.** Kaggle scores both selected submissions on the full hidden set and keeps the better one (MJ-5).

---

## 7. Final Pre-Upload Action Plan

**Verdict: upload both `submissions/sub_final_slotA_v4_tight.ipynb` and `submissions/sub_final_slotB_v5_econp.ipynb` as-is (`Internet = OFF`).** Do not modify `src/` or the bundles. Every code-level issue found is either already inside the validated scores or covered by the other slot, and fixing it now would require re-tuning against `conf`/`audit` information.

Steps, ranked by risk reduction per unit of churn:

1. **Upload Slot A first and read the commit-run timing.**
   - In the "Save & Run All" log, find `[gateway] building_train_1/atlanta_2: … in Ns`. The local reference is about 650 s.
   - Let f = N / 650. The expected hidden-run time is about 6.0 h × f for a training-like mix of 30 scenarios.

   | Commit time N | f | Meaning |
   | :--- | :---: | :--- |
   | ≤ ~16 min (975 s) | ≤ 1.5 | Margin is adequate. |
   | ≥ ~20 min | ≥ 1.8 | A timeout is possible, but no policy change can fix it (≤ 3% of step time). Raise it with the hosts on the forum rather than editing code. |

2. **Upload Slot B unchanged**, and select both as final submissions. Slot B's deep-cold weakness (MJ-2) and ASHP latch (MJ-3) cannot lower the portfolio score, because Kaggle keeps the better submission.
3. **Record the Kaggle version IDs, wall-clock and Public LB score** in `PROJECT_BOARD.md` only after you confirm success, per the existing guardrail.
4. **Optional documentation cleanup.** This does not touch code or the notebooks; do it when convenient:
   1. Replace the 2.81 h runtime claim with a building-mix estimate (MJ-1).
   2. Restate `audit-18`'s scope (MJ-4).
   3. Fix the "all phoenix/singapore" and "8.7× on train_proc" claims (m-1, m-2).
   4. Relabel the stale Slot A/B roles and disclose the post-`conf` relabel (m-3, MJ-5).
   5. Harmonize the latency and wall-clock figures (m-4).
   6. Note that the ASHP detector misfires on boilers (MJ-3).
5. **Post-competition only (Paper Track or v-next):**
   - fix the ASHP latch rule;
   - isolate Slot B's cold-weather drivers on fresh tiers;
   - add byte-diff, CRC and ledger-hash checks to `verify_artifacts.py`;
   - count pending tasks in `submit_eval.sh`;
   - add a genuinely decorrelated hedge validated on new deep-cold and hot strips.
