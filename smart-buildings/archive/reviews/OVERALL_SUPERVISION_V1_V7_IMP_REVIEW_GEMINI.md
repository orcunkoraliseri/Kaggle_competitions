# Overall Supervision IMP Audit Review (`V1 -> V7` End-to-End Audit, Energy Bottlenecks, Gate Governance & Roadmap)

- **Reviewer Role:** Independent Principal Building-Energy-Modeling (BEM) Scientist, Optimal-Control / MPC Architect, and Kaggle Competition Strategist (Repo-Aware Read-Only Audit, Gemini)
- **Audit Timestamp:** `2026-12-21 19:03 UTC` (~29 hours to `2026-12-22 23:59 UTC` V7 hard stop; 25 days to `2027-01-15 23:59 UTC` Final Kaggle & Round 2 OpenReview Paper Track deadline)
- **Read-Only & Hygiene Compliance:** Strictly read-only audit of allowed `PROJECT_BOARD.md`, `PROGRESS_TIMELINE_V1_TO_V7.html`, DEV/holdout summary reports, root-cause diagnoses, `v7_preregistration.md`, and `src/sb_ctrl_v7/` vs `src/sb_ctrl_v4/` & `src/sb_ctrl_v3/` source code. Zero holdout trajectories inspected; zero `src/`, `scripts/`, `reports/`, `submissions/`, `PROJECT_BOARD.md`, or `data/raw/` modifications; zero SSH/SLURM/GCE compute launched; zero reward-hacking recommendations.

---

## Executive Supervision Verdict

1. **Engineering & Science Trajectory (`A-`):** Your `V1 -> V7` engineering arc has uncovered genuine, publishable building-control physics—most notably `0.000000%` billing-parity falsification of five textbook HVAC myths, accuracy-induced tail inversion (`V4 -> V5`), and an exact linearized Period-4 Nyquist limit-cycle instability with cross-platform determinism proof (`V6 -> V7`). In pure physics, `V6/V7` matches published Apache-2.0 `OptSplitV4` on `dev_29` (`0.012295` vs `0.012293`) while beating it by **`-4.61 pp`** on blind `nofp_6` and **`-6.87 pp`** on ASHP plants.
2. **Governance & Kaggle Portfolio Strategy (`C+`):** Rejecting **V6** was scientifically right (it harbored a real unstable Period-4 eigenvalue $|\lambda_{\max}| = 1.894$ and ARM64/x86_64 butterfly blowups), **but your `0.000% >5 K` per-scenario gate on a 5×-touched legacy bank (`pooled-33`) has become a strategic trap**. Even your locked Slot A anchor **V3 (`0.01000`) fails `0.000% >5 K` on unseen data** (`576` `>5 K` steps on `fresh_v5-24`, `52` on `fresh_v6-24`, `0.673%` on `nofp_6`, and V3 itself required an owner waiver on `g5` `+0.675 K`). Worse, you have **two final Kaggle slots**: locking `{V3 0.01000, V2 0.01013}` wastes Slot B on a strictly dominated model instead of pairing a Schur-stable V7 (`~0.00925–0.00945` projected LB) with safety-certified V3 in Slot B.
3. **Direct Code Audit of `src/sb_ctrl_v7/`:** V7 is **not** missing V3's `L5` holiday shutoff (a correction to the prompt's own audit—`observer_v7.py:695-750` already captures >90% of `L5` via `15/30 min` hard empty-building shutoff + afternoon departure shutoff). However, V7 **is** leaving **`~0.45%–0.80%`** of completely legal, low-risk boiler/EoD savings on the table via omitted `EdgeDrain`, a 2-hour post-`18:55` `320 K` boiler hold (`heat_clock < 24`) + `313.5 K` overnight idle setpoint (`plant_solver_v7.py:139, 599-611`), omitted `25 min` multi-step EoD coast-down, and unmodeled pump power ($\Delta p^{3/2}$) + `0.90` boiler efficiency inside `_eval_grid`. **Do NOT port these into V7 before `Dec 22`**; keep `5d0a5de398e440c6` frozen and run them as clean post-cutoff paper ablations.

---

## 1. End-to-End Learning Audit (`V1 -> V7`)

### 1.1 Top 5 Genuinely Important Scientific & Engineering Discoveries

| # | Discovery | Verified Quantitative Evidence on Disk | Why It Mattered |
|---|---|---|---|
| **1** | **Exact-Parity Falsification of Five "Textbook" HVAC Heuristics** | `tier1_summary.md` (`0.000000%` NMBE parity, `max|Δr| <= 1.70e-8`) + `wave1_forensic_autopsy.md` (`52` rollouts): Occupied heating PWM `+79%` MAE (`gas +3.0%`, `P 39×`); cooling PWM `+9.12%..+9.18%`; TOU pre-cooling/flush `R6` `+3.28%` Sing / `+1.25%` Phx; `T_hw=348 K` `+0.12%..+0.80%`; `0.00 K` frontier margins `+1.47%..+3.56%`; polar night guard `+0.94%..+2.97%`. | Proved `5 W/(m²·K)` concrete slab sink, `35 °C` discharge cap, `200 Pa / 70% recirc` floors, and `0.12/K` linear comfort slope (`5×` steeper than energy) invert conventional rule-of-thumb HVAC savings in closed loop. |
| **2** | **Morning Preconditioning + Delay-Compensated Plant Dispatch Drove 95% of Real Gains** | `tier1_summary.md`: `U_pre` was **`5.5%–32.4%`** of V3 MAE (`32.4%` Atl-1/Fbx-8, `29.3%` Fbx-2). V6's self-tuning per-AHU lead, shared-wall 2R2C (`nb_kw=3.0`), `9×10×4` `(P,SAT,Rec)` grid, zero-floor pump, demand-following HWS, real ASHP detector, and `NoFP` coupled-slab invariant jumped **`-5.09%`** `dev_29` (`29/29`), **`-5.12%`** `nofp_6` (`6/6`), **`-13.38%/-8.18%`** ASHP, and **`-6.02%`** `fresh_v6-24` (`24/24`). | Showed that architectural simplicity with accurate physics + adaptive preheat beats stacked heuristic patches (`V4`/`V5` gained only `-0.65%` on `dev_29` in 3 days vs V6's `-5.09%` in 1 day). |
| **3** | **Accuracy-Induced Tail Inversion (`V4 -> V5`) & `sbsim`'s Non-Convex `C^0` `5.0 K` Cliff** | `v4_coldtail_diag/ROOT_CAUSE.md`: Fixing V3's biased `AreaTret` (`FlowTret`) and `305 K` `T_sa` echo *increased* `>5 K` steps on `b2_m15k` (`99 -> 196`, `+62` from `FlowTret`, `+28` from `TsaEchoFix`) and breached `fairbanks_1` (`4.56 -> 5.62 K`). `base_setpoint_energy_carbon_reward.py:109-116` has a verified `C^0` slope drop `0.20 -> 0.00 /K` at `5.0 K` (staying `< 0.20/K` until `7.50 K`). | Exposed a textbook control paradox: removing optimistic model bias eliminates an accidental reheat subsidy on a myopic 1-step `ON/OFF` knife-edge, plunging rooms into the `5–7.5 K` non-convex reward trap. |
| **4** | **Hidden Period-4 Nyquist Limit Cycle, Universal Air Capacitance & Cross-Platform Determinism (`V6 -> V7`)** | `v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`: Linearized 6-state observer+inverse goes unstable at $K_{\text{crit}} = g_{\text{true}}/\hat{g} = 1.341$ ($\gamma_d = 0.85$; $|\lambda_{\max}| = 1.894$, period `3.72` steps). `materials.py:25` proves universal room air capacitance `3,618.0 J/(m²·K)`. Unnormalized `400 W` LMS + ARM64 vs x86_64 FP tie-break crashed `g/g0 -> 0.25` in 1 step (`nofp/fairbanks_2` `8.60 K`, `±39 kW`). V7's Schur `[0.75, 1.35]` bounds, Kelvin NLMS, P2+P4 damper, preheat latch, and `atan2` snap achieved **`0 >5 K` on `35/35` DEV** (`b2_m15k 2.91 K`, `nofp max 2.42 K`, 6-digit `1e-9` jitter identity). | The single highest-value scientific discovery of the project: aggregate MAE completely concealed a catastrophic nonlinear limit cycle and cross-platform reproducibility failure. |
| **5** | **The `0.6 / N_t` Occupancy-Uncertainty Cliff** | `tier1_summary.md` + `wave1b`/`wave1c_summary.md`: `38.4%–45.3%` of rooms are empty in `06–09` & `13–19` (`OmniDep` oracle: `-3.70%` lag-honest PM, up to `-7.78%` Atl / `-13.64%` ASHP-Atl). Yet causal `70 W` thermal-pulse tomography (`lag=+2`, `8.6×` SNR, `99.2%–100%` heating precision) still regressed `+0.35%..+5.99%` when FPR hit `0.8%–19.8%` on cooling/unseen materials. | Proved why naive binary occupancy classification fails under occupancy-normalized comfort penalties: `0.6 / N_t` makes false-positive penalties asymmetric by `~10–50×`, demanding either `>= 99.95%` precision or bounded expected-value soft-release. |

### 1.2 Anti-Patterns & Wasted Effort Not to Repeat

1. **Cumulative waterfall sweeps without single-lever isolation (`Stage 4A.1 Wave 1`):** Running `88` full GCE episodes with 4 unverified bugs stacked in `waterfall_policy.py` (`L1_StartLate_Full` `+4.09%`, `165 kW` ASHP clamp `+190.45%`) poisoned rungs `L1..L5` and cost a full engineering day before Wave 1b/1c isolated levers cleanly.
2. **Late benchmarking against public baselines (`E1` `OptSplitV4` delayed until Dec 19):** Spending Dec 17–19 building `V4` and `V5` on top of the legacy V2/V3 codebase yielded `-0.65%` (`dev_29`) and zero submissions; running the 1-hour `E1` benchmark of Apache-2.0 `OptSplitV4` on Dec 16 would have immediately revealed the `-5%` self-tuning-lead + delay-compensated physics architecture and avoided two dead-end cycles.
3. **Clean-sheet rewrite (`V6`) without a formal feature-preservation & stability checklist:** Rewriting from scratch produced `-5.09%`, but accidentally dropped verified `EdgeDrain` (`310 K` boiler drain/idle), introduced a 2-hour `320 K` post-`18:55` boiler hold, shipped an unnormalized `400 W` LMS step without eigenvalue verification, and—after R1->R2 edits—left dead state variables (`ramp_t0`, `ramp_w0`, `_day0_transferred`) in `lead_tuner_v7.py`.
4. **Aggregate-MAE-only DEV screening:** Stage 6A R3 passed all 6 DEV gates (`35/35` wins) while hiding a Period-4 limit cycle (`v2_cold_heavy_m15k wK 4.32 K` was already visible in `stage6a_summary.md:62` vs `V6a 1.67 K`—a `+2.65 K` jump that wasn't investigated until after Stage 6B failed!).
5. **Conflating longitudinal sanity checks (`pooled-33`, touched 5–6 times) with single-slot Kaggle promotion:** Letting a single repeatedly-touched legacy episode (`building_train_1/fairbanks_1`) veto three successive architectures while leaving Slot B permanently wasted on strictly dominated `V2 (0.01013)`.

---

## 2. The `5 °C` Safety Gate Dilemma — Did Our Own Rule Help Us or Trap Us?

### 2.1 Ground-Truth Audit of Every Version Against the `5 K` Rule

First, correct an important narrative misconception visible on `PROGRESS_TIMELINE_V1_TO_V7.html:1295` (*"We follow a strict rule: no room can be more than 5 °C too cold when people are inside"*):

- **Kaggle does NOT enforce a `>5 K` disqualification.** Kaggle scores pure mean episode MAE (`|r_bar|`). Above `5.0 K`, `sbsim` adds a quadratic term—and because of the verified `C^0` slope drop (`0.20 -> 0.00 /K` at `5.0 K`), marginal comfort penalty actually *decreases* across `(5.0, 7.5) K`!
- **Our own locked Slot A submission V3 (`0.01000`) does NOT satisfy `0.000% >5 K` on unseen data:**
  - `fresh_v5-24`: **V3 logged `576` `>5 K` steps** (`V5` logged `512`—fewer than V3, passing `F1a–F1d`).
  - `fresh_v6-24`: **V3 logged `52` `>5 K` steps** (`V6` logged `35`—fewer than V3!).
  - `nofp_6`: **V3 logged `0.673% >5 K` (`6.87 K`)** (V4, V5, V6, and V7 all logged **`0.000% >5 K`**).
  - DEV `b2_fairbanks_m15k`: **V3 logged `99` `>5 K` steps (`8.06 K`)** (V6 logged `28`; V7 R1 logged **`0` (`2.91 K`)**).
  - **V3's own Stage 3E holdout (`reports/holdout/v3_stage3e/summary.md:10,13`):** V3 **failed** its own pre-registered gate `g5_worst_k_delta_le_050k` (`+0.675 K` on `building_audit_3/fairbanks_3`) and was promoted via a documented owner waiver.
- **Why V1–V3 appeared cleaner on `conf-15 + audit-18`:** V1 (`0.21% >5 K`, `7.27 K`) preceded the strict gate; V2 and V3 happened to clear `building_train_1/fairbanks_1` (`4.91 K` and `4.56 K`) largely *by accident*—their conservative static cold-morning preheat and V3's biased `AreaTret` (which accidentally subsidized reheat by `-0.000124`) masked the exact same latent 1-step bang-bang shutoff bug (`ROOT_CAUSE.md:22`).

### 2.2 Verdict 1: Was Rejecting V6 (`57/57` Wins, `-6.02%` Fresh) the Right Call?

**Brutal verdict: YES for engineering/risk reasons—NO as evidence that `0.000% >5 K` on `33/33` is a well-calibrated gate.**

1. **Why rejecting V6 was genuinely the right decision:**
   - V6 did not fail by a harmless `5.05 K` graze. It failed with **`8.031 K` (`35` steps vs V3 `0 / 4.357 K`)** on `building_fresh_v6_5/fbx_jan10` and **`7.051 K` (`0.506%` vs V3 `0 / 4.560 K`)** on `building_train_1/fairbanks_1`.
   - More importantly, the DEV autopsy proved V6 was **dynamically unstable** ($|\lambda_{\max}| = 1.894$ when $g_{\text{true}}/\hat{g} > 1.341$) and **hardware-non-deterministic** (macOS ARM64 triggered a `8.60 K` afternoon blowout on `nofp/fairbanks_2` via a 1-step `400 W` LMS crash while GCE Linux stayed `4.71 K`). Submitting an unstable controller onto Kaggle's unseen 6 buildings with hidden `materials.py` parameters carried genuine catastrophic tail risk (`10–15 K` multi-day oscillations).
   - Rejecting V6 forced the Schur-stability proof and V7 (`0 >5 K` on `35/35` DEV), which is **both** a safer controller and a dramatically stronger NeurIPS paper.
2. **Where the `0.000% >5 K` per-scenario rule (`G4`/`F1b`) IS structurally flawed:**
   - It imposes an **`L_∞` zero-error veto across `57` scenarios (`492,480` steps)** for an **`L_1` MAE competition**.
   - Even on the two breaching scenarios, V6 still **beat V3's MAE by `-4.37%` (`fbx_jan10`) and `-5.06%` (`fairbanks_1`)**, proving the quadratic cliff had not remotely eroded its net score advantage.
   - As stress banks grow harder (`-35 °C` Arctic cold snaps), a minimax `0.000%` rule inevitably suffers rising false-rejection probability on a single outlier corner room—and forces **over-preheating penalties across all 56 other scenarios** (precisely what happened in V7 R1, where defending `0 >5 K` everywhere cost `~1.1 pp` of `dev_29` MAE and `+4.11%` on `v2_ashp_fairbanks`!).
   - **Why we didn't target `>5 K` directly earlier:** Because V2/V3 accidentally passed `G4` on `pooled-33`, extreme Day-0/1 cold-start starvation, preheat chatter, and observer Schur bounds were never instrumented in DEV until V4 (`5.62 K`) and V6 (`8.03 K`) forced forensic trace analysis.

### 2.3 Verdict 2: What If V7 Wins `57/57` by `-4.5%..-5.5%`, Kills Nyquist Completely, and Has `<= 5` Steps at `5.1 K` on `1/57` Extreme Arctic Scenario?

This is the sharpest governance decision in the entire project. Stop conflating **two separate questions**: *(A) Scientific reporting integrity* and *(B) 2-slot Kaggle portfolio optimization*.

| Dimension | Option B: Strict Single-Tier Zero-Waiver (`Lock {V3, V2}`) | Option A (Recommended, **MUST Decide Pre-Holdout NOW**): Pre-Registered Two-Tier Portfolio Rule (`Lock {V7, V3}`) |
|---|---|---|
| **Kaggle Expected LB (`min(Slot A, Slot B)`)** | Stuck at **`0.01000`** (`#757`, bottom 35%). Slot B (`V2 0.01013`) adds **zero** diversification value (strictly dominated by V3 `30/33`, `-1.78%`). | Projected **`~0.00925–0.00945`** (~`#250–#450`, Top 25–35%), with **strictly zero downside** because safety-certified V3 (`0.01000`) stays locked in Slot B! |
| **Hidden-Test Catastrophic Risk** | Low (V3 baseline). | **Bounded & hedged:** Schur stability (`max |λ| = 0.970 < 1`) + determinism kills limit-cycle blowup; even if V7 somehow regressed on Kaggle, Kaggle auto-scores V3 (`0.01000`) in Slot B. |
| **Scientific / Paper Track Integrity** | Maximum purist optics ("zero waivers"), **but** weaker empirical authority (reviewers see a `0.01000` live LB score and an unsubmitted offline controller). | **100% scientifically airtight IF and ONLY IF pre-registered BEFORE Stage 7B touches `fresh_v7-24` (`0` steps today!)** AND reported transparently ("V7 failed strict Tier-1 `0.000% >5K` at `5.1 K` on `1/57` scenarios and was promoted under pre-registered Tier-2 Portfolio Dominance paired with Tier-1 V3"). |

**Unvarnished Supervision Recommendation:**
- **NEVER grant a post-hoc waiver** after seeing Stage 7B results. That corrupts pre-registration.
- **DO add a dated pre-holdout Tier-2 Portfolio Rule to `v7_preregistration.md` RIGHT NOW (while `fresh_v7-24` is still `0` steps and `7A-R2` is running):**
  - **Tier-1 Safety-Certified PASS:** All 10 existing gates (`F1a–F1d`, `G1–G6`) pass -> submit V7 as Safety-Certified Slot A alongside V3 Slot B.
  - **Tier-2 Portfolio-Dominance Fallback (strictly bounded, zero post-hoc discretion):** Triggered ONLY if V7 fails *solely* `F1b/F1c/G4/G5` AND passes ALL of:
    1. **`0` persistent limit cycles** across all 57 holdout episodes & verified cross-platform determinism;
    2. **`>= 54/57` wins** vs V3, `fresh_v7-24` MAE **`<= -3.50%`**, `pooled-33` MAE **`<= -3.50%`**;
    3. **Total `>5 K` steps `V7 <= V3`** on `fresh_v7-24`, **`<= 10` total `>5 K` steps** across all 57 episodes (`<= 0.002%` of steps), **`max wK <= 5.50 K`** across all non-V3-breaching episodes, AND **V7 beats V3's MAE on every breaching episode**.
    - Under Tier-2, submit V7 to Slot A **explicitly paired with Tier-1 V3 (`0.01000`) in Slot B** (retiring strictly dominated V2 `0.01013`), and report both Tier-1 (`FAIL`) and Tier-2 (`PASS`) verdicts verbatim in the paper.
- Why this dominates: if V7 passes Tier-1 (likely, given `0 >5 K` on `35/35` DEV!), Tier-2 never even fires; if V7 hits `3` steps at `5.1 K` on 1 extreme Arctic scenario, you avoid the irrational outcome of keeping `{V3 0.01000, V2 0.01013}` without compromising a single bit of statistical hygiene.

---

## 3. Unified Preservation Audit (`V1 -> V7`) — Direct Code Verification

We audited `src/sb_ctrl_v7/{observer_v7.py,lead_tuner_v7.py,plant_solver_v7.py,switched_mpc_v11.py}` line-by-line against `src/sb_ctrl_v4/switched_mpc_v8.py` and `src/sb_ctrl_v3/switched_mpc_v7.py`.

### 3.1 Verification of Preserved Core + 4 Newly Found Code-Level Gaps in `src/sb_ctrl_v7/`

All major architectural wins from `V1 -> V6` (2R2C air+mass physics, shared-wall conduction `nb_kw=3.0`, zero-FP Boiler/ASHP detector, exact `T_sa` elimination of `305 K` echo, `FlowTret` fixed-point return air, Day-0 zero-occ calibration, `18:55` last-step skip, self-tuning per-AHU lead, dense `(P,SAT,Rec)` grid, zero-floor pump, gated free night flush with `1.5 K` hysteresis, `NoFP` coupled-slab invariant, `P4a` `must_run` anti-shutoff guard, and Schur `[0.75, 1.35]` bounds) are **genuinely unified inside `src/sb_ctrl_v7/`**.

However, direct code inspection revealed **one important correction to the prompt's audit** and **four subtle implementation gaps** in `src/sb_ctrl_v7/`:

| Unported / Divergent Feature | Code Location Verified | Realistic Incremental MAE Gain on Top of V7 | Tail (`>5 K`) Risk | Verdict |
|---|---|---|---|---|
| **1. Afternoon Boiler Tank Drain (`EdgeDrain` to `310 K`) + Fixing V7's Post-`18:55` `320 K` / `313.5 K` Idle** | `plant_solver_v7.py:138-139, 599-613` vs `switched_mpc_v8.py:828, 1155-1191`. **New finding:** V7 not only lacks `17:00–18:55` active tank drain, it also holds `t_hw_cmd = 320 K` for **2 full hours after heating stops (`heat_clock < 24`, i.e., `19:00–21:00`)** and then drops only to **`cold_hw_idle_k = 313.5 K`** instead of `310.0 K` zero-burner standby! | **`-0.25%` to `-0.45%`** on boiler scenarios (`-0.20%` to `-0.35%` portfolio mean; `0%` ASHP/pure-cooling). V4 Wave 1b `W1b_R4_EdgeDrain` won `6/6` boiler scenarios (`-0.21%` to `-0.45%` incremental) by draining `780–1,638 MJ` stranded at `19:00`. | **Near zero (`0` new `>5 K` in V4)** when gated by `st.t_hw_obs > drain_floor` (`+2.5 K` above coil need) & `max_h_def < 0.40 K`, and immediate `310 K` standby when unoccupied (`not engaged`). | **DO NOT touch V7 now.** Top #1 post-cutoff (`Dec 23+`) paper ablation. |
| **2. V3 Multi-Step `25–30 min` EoD Coast-Down (`L1`/`L2`)** | `lead_tuner_v7.py:306-311` (`eos_skip_steps = 1`, `5 min` only) vs `switched_mpc_v8.py:656-701` (`hours_left <= 0.42`, `n_left <= 5`). **Code caveat:** V3/V4's rollout had a bug (`L673-686` free-floated *both* `OFF` and `ON` rows after step 1). | **`-0.15%` to `-0.35%`** overall once the V3/V4 rollout bug is fixed (strongest on mild/shoulder heating & cooling days; minimal on `-30 °C` Arctic days where fast decay blocks `25 min` coasting). | **Very low** if hard-capped at `max_oob_off <= 0.80 K` and evaluated with exact `ON-hold` vs `OFF-coast` dynamics. | **DO NOT touch V7 now.** Top #2 post-cutoff paper ablation. |
| **3. V3 Two-Stage Holiday Standby (`L5`) — *AUDIT CORRECTION*** | `observer_v7.py:695-750` vs `switched_mpc_v8.py:744-760`. **Correction:** V3's `L5` gained `-0.37%` over **V2** because V2 *never* hard-shut-off on holidays (`switched_mpc_v8.py:766-768`). **V7 ALREADY performs full holiday shutoff** (`is_empty_confirmed` after `15 min` warm / `30 min` cold) **plus** afternoon all-departed shutoff (`10 min` after `elapsed >= 6 h`). | **`~0.00%` to `-0.05%`** (V7 already captures `>90%` of V3's `L5` savings; adding Stage-1 `warm_standby` only affects the `06:00–06:30` confirmation window and could actually *cost* `+0.02%` if it delays hard shutoff). | **Low (minor tail insurance only):** protects tiny sparse-occupancy buildings where the first person arrives after `06:30` (`06:15` warm). | **DO NOT port.** Already superseded by `observer_v7.py`; document accurately in paper. |
| **4. Unmodeled Pump Power ($\Delta p^{3/2}$) & Boiler Efficiency (`0.90`) in `_eval_grid` + Dead R1 Remnants** | `plant_solver_v7.py:231-256, 329-336` (omits pump electricity from `(P,SAT,Rec)` grid cost & omits `1/0.90` boiler gas factor in `coil` vs `ew`). Also `lead_tuner_v7.py:151-155, 398-399` leaves dead unused variables `ramp_t0`, `ramp_w0`, `_day0_transferred` after `7A-R2` removed `low_anc`. | **`-0.08%` to `-0.20%`** for pump-coupled + `0.90`-exact dispatch (`0.00%` for dead variable cleanup). | **Zero** for `0.90`/cleanup; **low** for pump-coupled dispatch. | **DO NOT touch `5d0a5de398e440c6` now.** Clean up only post-cutoff / paper release. |

### 3.2 Crisp Freeze Decision for the Next 29 Hours

**DO NOT touch `src/sb_ctrl_v7/` (`5d0a5de398e440c6`) to recover `EdgeDrain` or EoD coast-down before `Dec 22 23:59 UTC`.**
- Combined realistic gain (`~-0.4%` to `-0.7%`) will not move V7 into Top 8 (`$25,000` prize cutoff is `~0.0085`), whereas injecting new code into the HWS/EoD loop with `<29 hours` left invalidates the running Stage 7A-R2 GCE run, risks fresh edge-case bugs on `fresh_v7-24`, and compromises your clean `V7` pre-registration story.
- Instead, run **`V7 + EdgeDrain(310 K) + Fixed-EoD`** strictly on DEV **after `Dec 22`** as a clean ablation table in the NeurIPS paper (`Section 5`).

---

## 4. Energy-Efficiency Bottleneck Map — Where Are the Real Remaining Gains (`0.0094 -> 0.0085`)?

### 4.1 First: Recalibrate Your Own LB Projection (You May Be Closer to `OptSplitV4` Than You Think!)

Look closely at the apples-to-apples cross-calibration in `stage5a_summary.md` vs `stage6a_summary.md`:
- On `dev_29_all` (`N=29`), **`V6b_PerAhuLead` (`0.012295`, `-5.09%`) essentially TIED full `OptSplitV4` (`0.012293`, `-5.11%`)**, beat `OptSplitV4_RelOff` (`0.012395`, `-4.32%`) by **`-0.77 pp`**, crushed `OptSplitV4` on ASHP by **`-6.87 pp`** (`-8.96%` vs `-2.09%`), and crushed `OptSplitV4` on blind `nofp_6` by **`-4.61 pp`** (`-5.12%` vs `-0.51%`).
- Yet `OptSplitV4` achieved **`0.00916` (`-8.40%` vs V3 `0.01000`)** on Kaggle Public LB despite only beating V3 by `-5.11%` on `dev_29` and `-5.64%` on `tune_15`!
- **Why?** Because Kaggle's hidden 6 buildings have unseen `materials.py` wall/slab parameters (and likely more mild/swing or ASHP exposure than `pooled-33`), where V3's static lead & fixed thermal parameters degrade more severely than online-adaptive `V6/V7`/`OptSplitV4`.
- **Implication:** If V7 preserves `>= 90%` of V6b's gain (`-4.5%` to `-5.0%` on `dev_29`), V7's realistic Kaggle Public LB is **`~0.00925–0.00945`** (potentially **within `0.0001–0.00025` of `OptSplitV4 0.00916` and inside the Top 25% `0.00927`**)—pure physics, zero statistical gambling!

### 4.2 Decomposing the Gap from `V7 (~0.0093–0.0094)` -> `Top 10% (0.00897)` -> `Top 1% (0.00854)` -> `#1 (0.00814)`

#### (A) Strictly Legal, Unfalsified Energy Levers Remaining Inside `sbsim` (Ranked Top 5)

| Rank | Subsystem & Time Window | Mechanism | Realistic Gain Beyond V7 | Why Untouched Today |
|---|---|---|---:|---|
| **1** | **Occupied VAV Heating/Cooling of Empty Zones (`06:00–09:00` & `13:00–19:00`, `38%–45%` empty rooms)** | **Cliff-Safe Expected-Value Occupancy Soft-Release:** Replace V4's brittle binary release with continuous expected-value band widening (`<= 1.5–2.0 K` max, strictly zero `>5 K` risk), combining (i) real-time `NUM_OCCUPANTS` curve (`N_t / N_max`), (ii) area/capacity non-uniform zone occupancy priors (small leaky corner rooms have high energy cost per expected occupant!), and (iii) heating-only `70 W` impulse confirmation (`99.2%–100%` precision in `W1c_R7b`). | **`-0.80%` to `-1.50%`** (`-1.5%..-3.5%` on mild/swing & shifted schedules) | V4 tested binary hard-release (`R7`/`R7b`) on both cooling+heating, triggering `0.6/N_t` blowups; V6/V7 sets constant `comfort_w = 30,000 W/K` on `100%` of zones regardless of $N_t$. |
| **2** | **Preconditioning (`02:00–06:00`) & Occupied Thermal-Mass Deadband (`06:00–19:00`)** | **True Multi-Step Optimal-Trajectory MPC:** (a) Replace V7's linear morning ramp (`(c_lo - t_est)/steps_left`, which keeps rooms warm too early and leaks heat to `-25 °C` air) with a **minimum-energy late-burst convex trajectory** respecting coil/fan saturation; (b) **Intra-day `2.5 K` comfort-deadband (`21–23.5 °C`) thermal-mass riding** for **ASHP diurnal-COP shifting** (charge slab when afternoon OAT lifts COP `2.2 -> 3.0`) and cooling TOU/economizer pre-cooling *inside* the comfort band; (c) **Fixed `25 min` multi-step EoD coast-down**. | **`-0.50%` to `-1.10%`** | `PlantSolverV7` is strictly myopic (`1`-step) and pins occupied temperatures rigidly to `c_lo + 0.06 K` / `c_hi - 0.03 K`, leaving `100%` of the `2.5 K` free deadband unused as a thermal battery. |
| **3** | **Boiler Tank & Hydronic Pump Loop (`17:00–21:00` & Overnight Standby)** | **Coupled Hydronic Optimization:** Restore V4's `EdgeDrain` (`17:00–18:55` drain to `310 K`), eliminate V7's 2-hour `320 K` post-`18:55` hold (`heat_clock < 24`) and `313.5 K` overnight idle floor -> immediate `310 K`, and add exact **pump power ($\Delta p^{3/2}$) + `0.90` boiler efficiency** inside `_eval_grid` with KKT `(T_hw, dp)` co-optimization. | **`-0.30%` to `-0.55%`** | Dropped during V6 clean-sheet rewrite; pump electricity is completely absent from `plant_solver_v7.py:332-336`. |
| **4** | **AHU `(P, SAT, Rec)` Continuous Refinement & Shoulder Economizer (`06:00–19:00`)** | **Continuous Coordinate / KKT Polish around the `9×10×4` Grid:** Fine-grain `P` (`200–450 Pa`), `SAT` (`285–294 K`), and `Rec` (`0.0–0.70`) eliminates discrete grid quantization waste (`~10–30 Pa` fan / `1–1.5 K` chiller over-cooling), plus aggressive `r = 0.0` free cooling inside the `2.5 K` deadband on cool mornings before hot afternoons. | **`-0.15%` to `-0.35%`** | `PlantSolverV7` searches a fixed 360-point discrete grid (`STD_PRESSURES` jumps `200 -> 260 -> 340 Pa`). |
| **5** | **Online Envelope Material / Solar-Gain Identification (`06:00–19:00` Cooling & Swing)** | **Explicit Diurnal Solar-Load Decomposition:** Separate slow wall/slab conduction (`U_ext * (T_out - T_z)`) from repeatable diurnal solar gain `q_sol(hour)` per zone (instead of lumping both into reactive disturbance `load` with `lag=2` delay), reducing afternoon cooling overshoot and morning transition lag. | **`-0.10%` to `-0.25%`** | `ObserverV7` lumps solar, weather, and occupancy into a single reactive `load + mode_step` scalar. |

- **Total Strictly Legal Headroom Beyond V7 (`~0.00935`):** **`~-1.85%` to `-3.75%`**, reaching **`~0.00895–0.00918`** (matching/beating `OptSplitV4 0.00916` and reaching the **`Top 10% = 0.00897`** threshold!).

#### (B) Hard Physical Floors Inside `sbsim` (Cannot Be Legally Breached)
- `P_stat >= 200 Pa`, `recirc <= 0.70` (mandatory `30%` outside-air ventilation heating/cooling load whenever an AHU runs), `damper >= 0.10`, `T_dis <= 35 °C`, no AHU heating coil, `1`-step sensor lag (`obs(t)` reflects `act(t-2)`), zero per-zone occupancy sensors, and steady-state occupied-hour envelope+ventilation loads (`61.8%–92.6%` of MAE, where V3/V7 is already pinned at `200 Pa / 70% recirc / 0 fighting` with `0.4%–2.3%` comfort loss).

#### (C) Explaining `Top 5% (0.00877)` -> `Top 1% (0.00854)` -> `#1 (0.00814)` (`-11.1%` Below `OptSplitV4`)
Thermodynamic accounting (`tier1_summary.md` + `wave1_forensic_autopsy.md`) makes it nearly impossible to reach **`0.00814`** (`-18.6%` below V3, `-11.1%` below `OptSplitV4`) purely through legal generalizable physics:
- Even combining **100% omniscient per-zone occupancy** (`-3.7%` PM / `-5%` full) + V6b physics (`-5.1%`) + tank drain (`-0.3%`) + multi-step MPC (`-0.8%`) lands around **`~0.0086–0.0089`** (and real causal controllers lose `~50–70%` of the omniscient occupancy gain!).
- Consequently, scores below **`~0.0087`–`0.0088`** almost certainly rely on some combination of:
  1. **Unbilled ASHP `>180 kW` simulator bug** (`air_source_heat_pump.py`—free unbilled heat pulses; explicitly audited in Round 1 OpenReview papers);
  2. **Unseeded `RandomState(17321)` occupancy replay** (`scenario_generator.py:1066-1074`—unlocks the full `-3.7%..-13.6%` omniscient occupancy oracle with `0.00%` FPR);
  3. **Exploiting the non-convex `C^0` `5.0–7.5 K` comfort slope drop** (`base_setpoint_energy_carbon_reward.py:109-116`) by deliberately abandoning high-cost corner zones into `[5.5, 7.2] K` (or heavily overfitted RL policies exploiting fixed simulator quirks).
- *(A small additional `~0.5%–1.5%` legal band around `0.0088–0.0090` may be reachable by offline RL / end-to-end neural MPC trained across hundreds of procedural buildings to exploit multi-step AHU/deadband coupling—legitimate, but outside a 29-hour window and not required to win the `\$10,000` Paper Track!)*

### 4.3 Direct Answer to the Owner: Which Energy Subsystem & Time Window to Attack Next?

If you ever pursue further legitimate efficiency gains (e.g., for post-cutoff paper ablations or future work), attack them in this exact priority order:
1. **Occupied-hour empty zones (`06:00–09:00` & `13:00–19:00`)** via **cliff-safe expected-value band widening (`<= 2.0 K`)** (`-0.8%` to `-1.5%`)—this is where `38%–45%` of heated/cooled space sits empty.
2. **Pre-dawn heating profile (`02:00–06:00`) + occupied `2.5 K` deadband riding + `25 min` EoD coast-down (`18:30–18:55`)** via true multi-step MPC (`-0.5%` to `-1.1%`).
3. **Boiler tank & pump loop (`17:00–21:00` + overnight)** via `EdgeDrain` to `310 K`, removing V7's 2-hour `320 K` post-`18:55` hold & `313.5 K` idle floor, and pricing pump $\Delta p^{3/2}$ inside `_eval_grid` (`-0.3%` to `-0.55%`).

---

## 5. Strategic Supervision Roadmap (`Dec 21 19:00 UTC -> Jan 15 23:59 UTC`)

### 5.1 Next 29 Hours Decision Tree (`Dec 21 19:00 -> Dec 22 23:59 UTC` Immutable Hard Stop)

*(Enforcing 100% Speed HPC rules: ZERO login-node compute, `<= 32` shared CPUs via `scripts/speed/_cpu_cap.sh`, `#!/bin/bash` `.sbatch` with `OMP_NUM_THREADS=1`/`OPENBLAS_NUM_THREADS=1`/`MKL_NUM_THREADS=1`, `$SLURM_TMPDIR` staging + `trap` cleanup; and 100% detached GCE policy: `c2d-highcpu-32`, `--no-address`, zero-holdout tar audit, auto-delete, `0` Colab sessions.)*

```text
[NOW: Dec 21 19:00 UTC — Stage 7A-R2 (5d0a5de398e440c6) running on GCE; fresh_v7-24 = 0 steps]
  │
  ├── STEP 0 (BEFORE 7A-R2 ends / BEFORE touching fresh_v7-24):
  │     Owner locks ONE pre-holdout portfolio decision in reports/v7_preregistration.md:
  │       • Option A (Recommended): Add bounded Tier-2 Portfolio Rule (Slot A V7 + Slot B V3)
  │       • Option B: Keep single-tier strict zero-waiver (Slot A V3 + Slot B V2 if ANY >5 K)
  │
  ├── STEP 1 (Stage 7A-R2 completes on GCE -> verify 0 active VMs -> sync reports/v7_stage7a_r2/):
  │     Verify ALL D1–D7 + local macOS ARM64 vs GCE Linux x86_64 parity (`0 >5 K`, |ΔwK| <= 0.25 K).
  │     │
  │     ├── IF ALL D1–D7 PASS (Expected):
  │     │     -> Immediately submit ONE-SHOT Speed Stage 7B (`81` tasks, `<= 29/32` CPUs via _cpu_cap.sh)
  │     │     -> Monitor with 1 lightweight watcher until terminal `sacct` (`81/81 0:0`).
  │     │
  │     └── IF ANY D1–D7 FAILS:
  │           ├── Failed D1 or D2 (tail >5 K or oscillation):
  │           │     -> HARD STOP. Zero hacks. Lock `{V3 59971136, V2 59272988}`. Start Paper Track NOW.
  │           └── Failed ONLY D3 or D7 by <0.5 pp AND clock < Dec 22 06:00 UTC:
  │                 -> At most ONE narrow pre-declared 1-knob fix + 1 GCE 7A-R3; else HARD STOP -> `{V3, V2}`.
  │
  └── STEP 2 (Stage 7B completes `81/81` on Speed — BEFORE Dec 22 23:59 UTC):
        ├── ALL 10 Tier-1 Gates (`F1a–F1d`, `G1–G6`) PASS:
        │     -> Package offline `submissions/sub_v7_slotA_stable_physics_mpc.{py,ipynb}` (`internet=False`)
        │     -> Full `8,641`-step Boiler + ASHP gateway parity (`< 10 ms/step`)
        │     -> Submit ONCE to Kaggle -> Lock `{V7 Slot A (Safety-Certified), Locked V3 59971136}`
        │     -> Pivot 100% to Round 2 Paper Track (`Dec 23 – Jan 14`).
        │
        ├── Tier-1 FAILS ONLY `F1b/F1c/G4/G5`, Option A pre-registered, AND ALL Tier-2 bounds PASS
        │   (`0` limit cycles, >=54/57 wins, <=-3.5% fresh & pooled, V7_gt5k <= V3_gt5k, <=10 total >5K,
        │    max wK <= 5.50 K, beats V3 MAE on every breaching episode):
        │     -> Package & parity-test V7 -> Submit ONCE to Kaggle
        │     -> Lock `{V7 Slot A (Tier-2 Portfolio), Locked V3 59971136 (Tier-1 Anchor)}`
        │     -> Report Tier-1 FAIL & Tier-2 PASS verbatim in paper -> Pivot 100% to Paper Track.
        │
        └── ANY OTHER FAIL OR CLOCK EXPIRY (`2026-12-22 23:59 UTC`):
              -> Zero post-hoc waivers. Zero V8. Lock `{Locked V3 59971136, Locked V2 59272988}`.
              -> Pivot 100% to Round 2 Paper Track (`Dec 23 – Jan 14`).
```

### 5.2 Winning the `\$10,000` Round 2 OpenReview Paper Track (`Dec 23 – Jan 14`, Due `Jan 15 23:59 UTC`)

**Critical Competitive Context:** **`~162` Round 1 papers are ALREADY published** (`Nov 30, 2026`, including organizers' synthesis `/forum?id=ge2oYMt92x` and 4 reward/billing audit papers `9gc4nPLlxq`, `7TIcS01sh5`, `SWIotsilaM`, `PmSdis5NAp`). A generic *"Here is our MPC controller and its score"* report will drown in the 162-paper pile.

#### Winning Paper Framing (Science-of-Control + Benchmark Diagnostics)
- **Working Title:** *"When Better Physics Breaks Control: Exact-Parity Falsification, Accuracy-Induced Tail Inversion, and Schur-Stable Supervisory MPC for Smart Buildings"*
- **Four Differentiated Contributions That Almost None of the 162 Round 1 Papers Have:**
  1. **Exact-Parity (`0.000000%` NMBE) Falsification of Textbook HVAC Heuristics & Thermodynamic Floor Census:** Quantifies the `92%–99.6%` energy dominance, proves empirically why occupied PWM (`+79%` / `+9.2%`), mechanical TOU pre-cooling (`+3.3%`), high-`T_hw`, and binary thermal-pulse tomography (`+0.4%..+6.0%` despite `8.6×` SNR) fail in real `sbsim`, and benchmarks against omniscient occupancy oracles.
  2. **Accuracy-Induced Tail Inversion (`V4 -> V5` + `E2` Dose-Response) & `sbsim` `C^0` Non-Convexity:** Demonstrates how eliminating `T_ret`/`T_sa` model bias triggers latent myopic bang-bang shutoff cliffs amplified by `base_setpoint_energy_carbon_reward.py`'s `C^0` slope drop at `5.0 K`—and evaluates a clean `sbsim` v3 patch counterfactual (`C^1` convexified penalty).
  3. **Closed-Loop Period-4 Nyquist Limit-Cycle Theory & Provable Schur Stabilization (`V6 -> V7`):** Exact 6-state eigenvalue proof ($K_{\text{crit}} = 1.341$ at $\gamma_d = 0.85$), `materials.py` universal air-capacitance invariant (`3,618 J/(m²·K)`), dimensionless Kelvin log-gain NLMS, and cross-platform ARM64 vs x86_64 deterministic reproducibility (`1e-9` jitter identity).
  4. **Pre-Registered Multi-Generation Evaluation Protocol (`V1 -> V7` + `OptSplitV4` + `NoFP` Blind Transfer + Ethical Anti-Exploit Boundary):** Shows pure-physics V6/V7 matching `OptSplitV4` on `dev_29` while winning `-4.6%` on blind `NoFP` and `-6.9%` on ASHP, alongside strict anti-reward-hacking discipline (zero `>180 kW` ASHP or `RandomState(17321)` exploitation).

#### Top 3 High-Impact Paper Figures & Tables to Generate Post-`Dec 22` (Strictly on DEV)
1. **Figure 1 — Stability & Reproducibility Centerpiece (2-Panel):** *(Left)* Analytical eigenvalue map $|\lambda_{\max}|$ vs $(g_{\text{true}}/\hat{g}, \gamma_d)$ showing the $K_{\text{crit}} = 1.341$ Nyquist cliff vs V7's certified Schur box `[0.75, 1.35]` ($|\lambda_{\max}| \le 0.970$); *(Right)* Real `sbsim` time series (`nofp/fairbanks_2 room_8` & `v2_cold_heavy_m15k room_4`) contrasting V6b's ARM64 Period-4 blowout (`8.60 K`, `±39 kW`) against V7's flat `0.89–2.42 K` deterministic response.
2. **Figure 2 — Exact-Parity Energy Bottleneck & Falsification Forest Plot (2-Panel):** *(Left)* Stacked MAE decomposition (`Occ Energy`, `U_pre`, `Comfort`, `Tank Stranded MJ`) across the 8 `tier1_8` climates with the omniscient empty-room bound; *(Right)* Ranked horizontal effect-size plot of all tested levers—contrasting verified wins (`V6/V7 -5.1%`, `ASHP -13.4%/-8.2%`, `NoFP -5.1%`, post-cutoff `EdgeDrain -0.3%`, fixed EoD `-0.25%`) against falsified myths (`PWM +79%`, `Cool PWM +9.2%`, `Tomography +6.0%`, `TOU Pre-cool +3.3%`, `Polar Guard +3.0%`).
3. **Table 1 + Figure 3 — Unified `V1 -> V7` + `OptSplitV4` Benchmark Matrix & Post-Cutoff Ablations:** Complete side-by-side table across `dev_29`, `nofp_6`, ASHP, `fresh_v5/v6/v7-24` (`k=1`), `pooled-33`, and live Kaggle Public LB, paired with the `E2` return-air bias dose-response curve (`3×` tail collapse) and 3 post-cutoff DEV ablations (`+EdgeDrain(310 K)`, `+Fixed-25m-EoD`, and `sbsim` `C^1` comfort-penalty counterfactual).

#### 23-Day Paper Sprint Calendar (`Dec 23 – Jan 15`)
- **Dec 23–25:** Read organizers' Round 1 synthesis (`/forum?id=ge2oYMt92x`) & the 4 published billing-audit papers; lock outline & LaTeX template; email organizers privately (`jag2396@columbia.edu`) regarding `RandomState(17321)` responsible disclosure *before* deciding whether to mention it publicly.
- **Dec 26–30:** Run the 3 tightly scoped post-cutoff DEV-only paper ablations (`EdgeDrain + 310 K idle`, `Fixed 25-min EoD coast-down`, `sbsim C^1 comfort counterfactual`) on GCE/Speed (`<= 32` CPUs) + generate publication-grade vector PDF figures.
- **Dec 31 – Jan 7:** Draft full paper (tight, theorem-to-experiment narrative, zero competition-diary bloat; every claim linked to deterministic artifacts).
- **Jan 8–12:** Run an adversarial multi-model reviewer simulation (acting as harsh NeurIPS Workshop Area Chairs checking novelty vs the 162 Round 1 papers, statistical claims, and reproducibility).
- **Jan 13–14:** Final polish, verify anonymous/non-anonymous rules & supplementary code archive, submit on OpenReview **24 hours early (`Jan 14`)**.

---

## 6. Top 3 Strategic or Technical Blind Spots Across the Entire Project

### Blind Spot 1: Single-Slot Minimax Thinking in a Two-Slot Competition
- **The Unchallenged Assumption:** Treating every Kaggle submission decision as a single-slot nuclear launch governed by an `L_∞` zero-error veto (`0.000% >5 K` across `33/33` scenarios on a 5×-touched legacy bank), even though V3 itself fails `0.000% >5 K` on unseen data (`576` and `52` steps) and Kaggle gives you **2 final submissions** (`min(Slot A, Slot B)`).
- **The Cost:** Keeping `{V3 0.01000, V2 0.01013}` gives zero portfolio protection beyond V3 alone while potentially sacrificing `-0.00050` to `-0.00075` MAE (`~300–450` LB ranks) and weakening paper empirical authority over a tiny `5.1 K` Arctic graze.
- **Concrete Fix:** Pre-register the bounded **Tier-2 Portfolio Rule** (Section 2.3) *today, before `fresh_v7-24` is opened*, strictly pairing Schur-stable V7 (Slot A) with safety-certified V3 (Slot B) while reporting Tier-1 and Tier-2 results transparently.

### Blind Spot 2: Abandoning All Occupancy-Aware & Multi-Step Control After Binary Tomography Failed
- **The Unchallenged Assumption:** Because binary `0/1` thermal-pulse tomography failed under the `0.6 / N_t` penalty cliff (`W1b`/`W1c`), you retreated all the way to a **myopic 1-step controller** (`PlantSolverV7`) that treats `100%` of zones as equally occupied (`30,000 W/K` constant weight) and pins temperatures rigidly to `0.06 K` inside the comfort edges—leaving `100%` of the `2.5 K` occupied comfort deadband, pump $\Delta p^{3/2}$ coupling, boiler `EdgeDrain`, and bounded expected-value soft-release untouched.
- **The Cost:** Leaves `~1.8%–3.7%` of completely legal, non-exploit efficiency on the table (the exact gap between `~0.00935` and `~0.0090`).
- **Concrete Fix:** Keep V7 frozen for `Dec 22`, then explicitly quantify **(a) `EdgeDrain + 310 K` + fixed EoD** in your post-cutoff paper ablations and **(b) cliff-safe expected-value soft-release (`<= 2.0 K` max relaxation) + multi-step deadband riding** as the formal mathematical bridge from pure-physics MPC to the legal `~0.0090` frontier in Section 6 (Discussion / Future Work).

### Blind Spot 3: Paper-Track Differentiation Risk (vs `~162` Published Round 1 Papers) & Responsible-Disclosure Timing
- **The Unchallenged Assumption:** Assuming your impressive engineering journey (`V1 -> V7`) automatically translates into a top-12 Round 2 prize paper (`\$10,000`), and overlooking the timing hazard of disclosing `scenario_generator.py:1066-1074`'s unseeded `RandomState(17321)` before the Jan 15 competition close.
- **The Risk:** (1) Without auditing the organizers' Round 1 synthesis (`/forum?id=ge2oYMt92x`) and the 4 published billing-audit papers first, you risk duplicating already-awarded Round 1 findings instead of foregrounding your truly unique contributions (Period-4 Nyquist Schur theory, cross-platform determinism, accuracy-induced tail inversion, and `0.000000%` parity falsification); (2) OpenReview Round 1 papers had `Readers: Everyone`—posting details of `RandomState(17321)` publicly *before* `2027-01-15 23:59 UTC` could hand active leaderboard competitors an exploit!
- **Concrete Fix:** On `Dec 23`, audit `/forum?id=ge2oYMt92x` and the 4 Round 1 audit papers before drafting a single paragraph; **privately disclose** `RandomState(17321)` to `jag2396@columbia.edu` first and confirm whether to embargo or redact exact exploit mechanics until after `Jan 15 23:59 UTC`.
