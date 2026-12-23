# V7 Diagnosis IMP Review — DeepSeek V4.1 Flash

- **Reviewer:** Independent Principal Control Theorist / BEM Physicist / Kaggle Auditor
- **Date:** `2026-12-20`
- **Scope:** Read-only audit of `src/sb_ctrl_v6/`, `reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md` (and permitted DEV JSON summaries), Stage 6A/6B reports, `reports/v6_preregistration.md`, `materials.py`, and V2/V3 wakeup reference. Zero holdout contact, zero SSH/SLURM/GCE runs, no writes outside this review file.
- **Verdict:** **`REVISE_V7_DESIGN_FIRST`** — diagnosis is genuinely strong, but **three proposed V7 formulas/gates are mathematically or implementation-wise unsafe as written**. Fix the mandatory items below, freeze the corrected pre-registration, then proceed with a tightly time-boxed V7.

---

## 1. Verdict & Strategic Go/No-Go Check

**`REVISE_V7_DESIGN_FIRST`** (conditional GO after pre-code corrections; hard stop unchanged at `2026-12-22 23:59 UTC`).

Why not `GO_V7_CLEAN_CYCLE` as written:
1. **P1's "mathematically guaranteed stable" claim is false for the proposed pair `(gamma_d=0.50, g_lo_mult=0.65)`** using your own physical air capacitance. The cold reference `cold_zone_j_per_m2k=3890` is 7.5% above the universal `3618 J/(m^2 K)`. Thus true-to-model gain ratio at the floor is `1.075 / 0.65 = 1.654`, which exceeds your `gamma_d=0.50` threshold `K_crit=1.530` (Section 2.1). Freezing this formula would leave a residual limit-cycle path.
2. **P1's `NoFP` floor `[0.45, 3.50] * gain0` is dangerous, not safe.** Your own `p4_osc_results.json` records `nofp/fairbanks_2 room_8` with effective true `g/g0 = 1.714` and estimated area `120 m^2` vs true `~70 m^2`. At `0.45 * gain0`, `K ≈ 1.714 / 0.45 = 3.81 >> 1.530`. This is the exact case that blew up to `wK=8.60 K`.
3. **P2's latch as specified can deadlock itself.** It is described inside the existing `if wait <= global_lead:` branch. If `ahu_leads[k]` shrinks and all current leads fall below `wait`, the branch is skipped and the latch is never consulted. It also must be restricted to cold/mild: latching in warm regime keeps `engaged=True`, which disables the free night-flush branch (`plant_solver_v6.py:461-491` requires `not engaged`).
4. **P3's `(0.09 + 0.11 * cold_sev) * gap_eff` is an empirical 3-case fit**, triggers only at `t_out < 268.15 K` and `gap_eff > 8 K`, ignores capacity/UA/coil saturation/mass balance, and can double-count or overheat for 8 h every cold night. It must be made dimensionless/physics-based or at minimum activation-gated and validated on all cold DEV scenarios, not just Fairbanks three.
5. **Your own local macOS trace and GCE Linux Stage 6A table disagree:** local `V6b_nofp` shows `9 >5K, 8.60 K`, while Stage 6A r3 summary reports `nofp_6 0.000% >5K, max wK=4.7137 K` on GCE Linux. The 25 local ablations are useful mechanism evidence, but **not gate-grade evidence** until reproduced on the same Linux x86_64 image used for Stage 7A/7B.

### Mandatory pre-code edits (do these before writing `src/sb_ctrl_v7/`)
- **M1 (P1 floor):** Use `gamma_d=0.50`, `drive_ref=25 * area_m2`, relative gain slew clip `±3%`, FP bounds `[0.75, 2.20] * gain0`, and apply the same bounds in `_configure_regime_params` (which currently has its own `[0.25, 5.0]` clip at lines 416-419).
- **M2 (NoFP):** Replace `[0.45, 3.50]` with a conservative non-downward/limited-downward rule. At minimum floor `>= 1.0 * gain0` in NoFP, cap `coupling/coupling0` to `[0.75, 1.33]` (or disable inverse `nofp_coupled_slab` scaling), and verify all 6 NoFP DEV scenarios over full 8,640 steps on GCE Linux. A single `gain0`-relative floor cannot be both stable and accurate across `24–276 m^2` area uncertainty; do not pretend otherwise.
- **M3 (P2):** Per-AHU latch array reset in `reset()`; arm when `wait <= ahu_leads[k]`; enter preheat branch when `wait <= global_lead or np.any(latched)`; engaged for latched AHUs even if `wait > ahu_leads[k]`; reset on `cm_now` exit/`wait > max_h + 0.5`; **cold/mild regime only**.
- **M4 (P3):** Replace empirical floor with energy/capacity-aware lead or dimensionless deficit floor applied as `raw_l = max(raw_l, phys_floor_h)` only during undercharge/cold-start, not every cold night; add `sc` cold-snap guard (`sc` floor `>=0.65` or fast reset when `t_out_ema_24h` drops sharply); propagate Monday coupling per-AHU `sc[1,k] = max(sc[1,k], sc[0,k])` whenever `sc[0,k]` updates.
- **M5 (Plant dispatch):** Add explicit guard against `cost[best] >= cost_off` false OFF during occupied/latched preheat when any zone is below target; check with DEV trace.
- **M6 (Platform):** Run Stage 7A and ablation verification on GCE Linux x86_64, never macOS, for gate decisions; store `min_gain_ratio`, `max_load_kw`, and `coupling_ratio` telemetry.
- **M7 (Gates):** Keep all 10 Stage 7B gates `F1a-F1d`/`G1-G6` bit-identical (zero relaxation); tighten Stage 7A `D1-D6` as specified in Section 4.

Do not start coding `src/sb_ctrl_v7/` until M1–M4 are written into the frozen pre-registration parameter table.

---

## 2. Forensic Audit of Root Causes — What Did You Miss?

### 2.1 Root Cause 1 (Period-4 limit cycle): directionally right; quantitative floor error

The mechanism is credible: 1-step-delayed deadbeat observer + deadbeat plant inverse + delayed disturbance LMS creates a discrete feedback loop whose complex pair crosses the unit circle for gain mismatch `K = g_true / g_hat > K_crit`. The dimensional bug in the LMS denominator is real: peak unnormalized step is independent of area `A` while `gain0 = 300/(3890 A)` scales as `1/A`; at `A=118 m^2`, one step can move `gain` by ~27% of `gain0`, and more for larger rooms.

**Correction to your stability claim:**
- Universal physical air capacitance: `1.2 kg/m^3 * 1005 J/(kg K) * 3.0 m = 3618 J/(m^2 K)`.
- Cold reference: `gain0 = 300 / (3890 A) = 0.07712/A`; true air gain `= 300 / (3618 A) = 0.08292/A`; ratio `g_true_ref/gain0 = 1.0752`.
- Therefore at gain floor `m * gain0` with exact floor plan: `K = 1.0752 / m`.
  - `m=0.65`: `K=1.654 > K_crit(0.50)=1.530` → still unstable in linear theory.
  - `m=0.70`: `K=1.536` → essentially on the boundary.
  - `m=0.75`: `K=1.433` → 6.3% margin.
  - `m=0.80`: `K=1.344` → 12.2% margin.
- To guarantee `K < 1.530` at `gamma_d=0.50` with the existing `3890` reference, require **`m >= 1.0752/1.530 = 0.703` ⇒ use `0.75` for margin**. (The `g/g0 ≈ 0.81` steady value in `p4_osc_results.json` is one room's empirical estimate; do not rely on it as universal because it is below the physical air-only ratio and may vary with geometry/load.)
- For NoFP, area error dominates: the p4 `room_8` effective true ratio is `1.714`. At `m=0.45`, `K=3.81`; at `m=0.75`, `K=2.29`; even `m=1.0` gives `K=1.71 > 1.53`. A same-relative floor cannot guarantee stability when estimated area can be 2–4× off in either direction (p4 has 70 m² vs 120 m² estimate; other zones can be 276 m²). Mandatory M2 is therefore not cosmetic.

**Additional code-level findings you must fix:**
- **`_configure_regime_params` escape hatch (`observer_v6.py:416-423`):** it still clips `ratio` to `[0.25, 5.0]` and can write `gain = clip(new_gain0*ratio, 0.25*new_gain0, 5.0*new_gain0)`. P1's bounds in `update()` alone can be bypassed at the 24 h regime confirmation switch. Apply the exact P1 bounds here too (including the NoFP rule).
- **`nofp_coupled_slab` positive feedback (`observer_v6.py:770-774`):** coupling scales as `1/g_ratio`, up to `2.857×` at `gain=0.25*gain0`, exactly the blow-up in `p4_osc_results.json` (`coup_rat=2.857`, `load ±39 kW`). With `gain` floor fixed to `0.75`, max coupling is `1.33×`; still clamp the ratio `[0.75, 1.33]` or disable inverse scaling for V7 and check NoFP accuracy. Note `gain*coupling` invariance is the only justification; the explicit `pull`/`need_low` terms in `plant_solver_v6.py:382-383` do not enjoy that invariance.
- **Mass-nowcast feedback:** `t_mass_now = mass + mass_rate*(t_now - mass)` (`observer_v6.py:786`) uses the nowcast `t_now`, which depends on `load` and `gain`; `record_action` stores it and feeds it into the next `_step_model` coupling term. During observer oscillation this is an extra phase-lag loop. P1 damping helps, but keep `min_gain_ratio`, `max_load_kw`, and `coupling_ratio` telemetry to verify it.
- **Platform cliff:** `nofp/building_train_2/fairbanks_2` result differs between macOS ARM64 (`9 >5K, wK=8.60 K`) and GCE Linux (`0 >5K, max wK=4.7137 K`) for the same frozen code hash. Once `gain` is near `K_crit`, `np.clip` boundaries and `np.argmin` grid ties amplify BLAS/SIMD FP-order differences into a qualitatively different trajectory. Moving spectral radius inside the unit circle with margin will make small perturbations decay, but **do not claim bit-identical cross-platform determinism**: `nb_mat @ temperature` and `np.argmin` tie-breaking can still differ by ULPs. Gate decisions must use one Linux x86_64 image for Stage 7A, Stage 7B, and Kaggle parity.

### 2.2 Root Cause 2 (Mid-preheat chatter): real; P2 has a branch-entry bug and warm-regime side effect

The stateless `engaged[k] = (wait <= ahu_leads[k])` gating evidence is convincing (`off_pre 246–498` steps; `b2_fairbanks_m15k` `s=273/278` crashes). Mandatory fixes:
- Entry condition must become `if wait <= global_lead or np.any(self.ahu_preheat_latched):`; otherwise when the only AHU (or all AHUs) shrinks below `wait`, the `if wait <= global_lead` block is skipped, returns `all_off`, and the latch never takes effect.
- Inside the block, latched AHUs must stay engaged even if `wait > ahu_leads[k]`, and their zones must receive the ramp target (`low/high`), not `idle_lo/idle_hi`.
- Reset latch on `cm_now` exit/arrival, on `wait > max_h + 0.5`, and in `reset()`.
- Apply only when `not st.is_warm_regime` (or at least only heating direction). In warm regime, keeping `engaged=True` disables free night flush (`plant_solver_v6.py:464` requires `not engaged`) and can waste cooling/fan energy; dispatch may still return `off_plan` when `cost_off==0`, but night flush is lost.

### 2.3 Root Cause 3 (Cold-start/Monday starvation): real; P3 is overfit and under-triggered

- `sc` decays with `0.92` normal / `0.90` slack and clips at `0.50`: after ~7 slack days `sc` can hit `0.50`. P3's floor only activates if `t_out < 268.15 K` (`-5 °C`) and `gap_eff > 8 K`. A cold snap at `-2 to -5 °C` or a `gap_eff` just under 8 K gives **zero protection** while `raw_l` is halved by `sc=0.50`. Add an explicit cold-snap trigger: e.g., if `t_out_mean < 273.15 K` and `t_out_ema_24h - t_out_mean > 5 K`, reset `sc` upward toward `>=0.75–0.85`, and raise cold `sc` floor from `0.50` to `0.65` (DV-only check against mild-season energy cost).
- `phys_floor_h=(0.09+0.11*cold_sev)*gap_eff` is dimensionally a linear h/K fit with two tuned constants and a hard `-5 °C` discontinuity. It ignores observed `gain`, `coupling`, `q_max`, `t_out` envelope loss, and coil saturation. On `b2_fairbanks_m15k` A3 already regresses MAE `+0.25%` vs V6b (still far below V3); on unseen cold-but-not-Arctic windows it may preheat 8 h every night and give back energy MAE, or may still undershoot on a leaky light-steel building with low `q_max` where `gap_eff` is modest but heat capacity is large.
- Better P3: compute a recovery time from estimated energy deficit and net heating power:
  - `C_air_est = DT_SEC / gain`; estimate slab effective capacity from `coupling` and a bounded slab time constant or use V3's `_compute_cold_guard_and_wakeup` (`t_heat = E_req / (q_surplus*3600)`) with observer `q_max`, `gain`, `coupling`, `t_out`, `t_mass_now`.
  - If time-box forces a simpler form, use a single dimensionless normalized deficit `clip((c_lo - min(t_air_now,t_mass_now)) / 15 K, 0, 1) * cold_lead_max_h`, gated to `t_mass_now < c_lo - 5 K` (undercharged slab) and latched/early-day states, not every cold night. Pre-register exact constants; do not tune after Stage 7A.
  - Apply as `raw_l = max(raw_l, phys_floor_h)`; do not multiply by `sc` (otherwise `sc=0.5` still halves the floor).
- Monday coupling must be per-AHU for V7a: after every update of weekday `sc[0,k]`, enforce `sc[1,k] = max(sc[1,k], sc[0,k])` (and propagate after reset). For V7b scalar version, same for `lead_scales[1]`. Day-0 Monday result should transfer to weekday (`sc[0] = max(sc[0], sc[1])` at first weekday arrival) to stop Day-2/3 crawl.

### 2.4 Additional failure modes from code inspection (root causes 4–8)

- **4. `cost[best] >= cost_off` one-step OFF shutoff (`plant_solver_v6.py:438-439`):** You asked to check this carefully. Derivation:
  - `need_low = (low - floating) * (1/gain + tie)` with `tie = coupling + nb_d`.
  - For a small deficit `0.3 K` and `1/gain + tie ≈ 2,500–5,000 W/K`, required coil is only `0.75–1.5 kW` per zone, **but** the grid `cost` includes fan energy for the whole AHU (including `MIN_DAMPER` leakage to all warm zones) plus reheat. On a large/multi-zone AHU, `cost[best]` can exceed `cost_off = 30,000 * miss_off` when `miss_off <= ~0.3 K` (e.g., `miss_off=0.3 K` ⇒ `9 kW` budget). With NoFP gain collapse `1/gain` inflates `need_low` further. The quadratic cliff at `3.5 K` protects large deficits, not early preheat/occupied small deficits. Result: AHU returns `run=0`, air crashes, next step deficit grows; this is the same class that killed V4 on `b1/fairbanks_1`.
  - **Concrete guard:** in `dispatch_ahu`, after computing `best`, if `engaged` and `cost[best] >= cost_off` and any zone has `low - floating > 0.15–0.20 K` during occupied or latched preheat, select the minimum-cost heating-capable grid point (or force `run=1` with that plan) rather than `off_plan`; alternatively add hysteresis/min-run when `cold_hw`/preheat latched. Verify `engaged_off_preheat_steps` drops and no `>5K` DEV trace remains; do not blindly force full heating when legitimate deadband/energy-saving OFF is intended.
- **5. Boiler idle-to-350 K slew lag (`plant_solver_v6.py:545-560`):** Boost only arms when `dp_cmd > 9.0 bar` for 36 steps; otherwise cold active setpoint is only `320 K` (idle `313.5 K`). In a low-demand or large-AHU preheat, `dp_cmd` may stay below 9 bar during the first 30 min, so water never reaches `350 K` until later; `A3`'s longer lead masks it on `b2_fairbanks_m15k`, but not guaranteed on a leaky/light building with low coil request or an ASHP-like small load. `A4`'s aggressive front-loaded ramp was correctly rejected (MAE +0.46%..+1.55%); instead, consider raising `cold_hw_active_k` modestly (e.g. `325–330 K`) or pre-boosting when a cold latch is armed, and verify `t_hw_obs` at arrival on all cold DEV scenarios.
- **6. `sc` cold-snap blind spot:** covered in 2.3; add a synthetic `mild→-30 °C` DEV window check before Stage 7A.
- **7. Warm/ASHP regression risk:** P1 applies in both regimes; slowing LMS and raising floor may change warm/cooling MAE (V6b warm scenarios are only `-0.25%..-9%` vs V3). P2 must not act in warm; P3 triggers only deep cold. Add warm/ASHP non-regression check in D3/D4. Also ASHP uses `water_eff=t_hw_max` and fixed t_hw_cmd; the P1 gain floor changes observer behavior but not plant; verify `v2_ashp_atlanta`/`v2_ashp_fairbanks` and `v2_hot_riyadh_p10k`, `phoenix`, `singapore` scenarios.
- **8. Telemetry/gate blindness:** current gate summaries do not record `min_gain_ratio`, `max_abs_load_kw`, `coupling_ratio`, or `engaged_off_preheat_steps`; without them a stable-looking MAE can hide a latent near-flip oscillation. Add these to Stage 7A trace output.

---

## 3. Exact Specification Critique of P1, P2, P3 & Candidate Matrix

### 3.1 P1 stability design
Recommended exact primary configuration:
- **(a) Disturbance rate:** `cold_disturbance_rate = 0.50` (matching warm default), keep `warm_disturbance_rate = 0.50`. Do **not** stack an adaptive 2-step damper in the primary candidate: `err_t * err_{t-2} < 0 & |err_t|>1.5 K` is a discontinuous detector that triggers only after oscillation grows and can chatter with occupancy/disturbance changes. If you want one optional candidate, use adaptive damper **instead of** lowering gamma (e.g., gamma 0.65 + damper), never both hidden in one candidate.
- **(b) Normalized denominator:** `drive_ref = 25.0 * area_m2` W. Dimension check: `1/gain0` is W/K, not W; multiplying by `~1.9 K` gives `≈25*A` W, physically meaning a `~2 K` one-step air response. `20*A` is slightly more aggressive and unnecessary; do not use bare `1/gain0`.
- **(c) Relative gain slew clip:** `±3%` per step (or `±4%`). With `drive_ref=25*A`, raw relative step is bounded `≈3.7%/step` at `gain0`, so `±3%` is a real guard; achieved gain adaptation from floor to nominal in ~10 steps (<1 h) is fast enough. Freeze gain on occupancy `changed` steps and `|err|>2.0 K` outliers as proposed.
- **(d) Floor/ceiling with existing `3890` reference:** FP `[0.75, 2.20] * gain0` (K at floor `1.433 < 1.530`), NoFP lower bound `>=1.0 * gain0` (not `0.45`; see M2), upper `3.50 * gain0`. If you instead change `cold_zone_j_per_m2k` to exact `3618`, FP floor `0.70` gives `K=1.429`; but changing the baseline constant is a broad behavior change, so keep it and use `0.75` for minimal diff.
- **(e) NoFP safety:** Do not claim `nofp_coupled_slab` is safe at low gain. Either (i) disable `nofp_coupled_slab` inverse scaling for V7 (`coupling=coupling0`, or clamp ratio `[0.75,1.33]`) and keep `g_lo=1.0 * gain0`, or (ii) if keeping inverse scaling, clamp `g_ratio` to at least `0.75` and floor gain at `>=1.0*gain0`; then test all `nofp_6` over full 8,640 steps on GCE Linux for both MAE and `wK`. A gain floor alone cannot compensate for `120 m²` default vs `70 m²` true rooms; be explicit in prereg that NoFP is a robustness guard, not a guarantee from the single-room linear threshold.
- Patch `_configure_regime_params` to use the same floor/ceiling and NoFP coupling clamp; otherwise the 24 h regime switch can reintroduce `0.25 * gain0`.

### 3.2 P2 / P3 details
- P2 latch: cold/mild only; reset semantics and branch-entry fix per M3/Section 2.2. Add a per-AHU latch mask, not scalar.
- P3: replace empirical formula per Section 2.3; at minimum dimensionless floor, activation-gated to undercharged slab / cold start, `max(raw_l, floor)` rather than multiplying `sc`, `sc` floor `>=0.65` and cold-snap reset, per-AHU Monday coupling, Day-0→weekday transfer. Keep `cold_lead_max_h=8.0` (but expect energy penalty; verify on `proc_shift/b2_fairbanks_m15k`, `proc_heavy/fairbanks_m15k`, `proc_tight/fairbanks_cold`, `v2_ashp_fairbanks`, `v2_light_steel_minn`, `fairbanks_8`). No change to warm lead defaults.
- `forecast_lead_factor` has no cold-snap protection; do not rely on it when future OAT buffer is sparse in week 1.

### 3.3 Primary candidate and Stage 7A matrix
**Primary: `V7a_StablePerAhu` = V6b base (`per_ahu_lead_scale=True, use_flow_tret_fixed_point=True`) + corrected P1 + P2 + P3.**
- Rationale: V6b won `dev_29` (`-5.09%`) and `fresh_v6` (`24/24`), and A1 showed eliminating the oscillation actually improved `v2_cold_heavy_m15k` MAE (`-0.28%`). Per-AHU lead is structurally valuable on heterogeneous multi-AHU buildings; V6b's failure was the induced limit cycle, not evidence that per-AHU lead is intrinsically unsafe once P1 is fixed.
- Candidate 2: **`V7b_StableShared` = V6a base (`per_ahu_lead_scale=False, use_flow_tret_fixed_point=False`) + same corrected P1/P2/P3**, checking whether shared lead is safer/faster (`~2.5 ms`) and whether per-AHU adds value.
- **Recommended: only these 2 candidates.** Every extra candidate adds selection/multiple-testing noise before one-shot holdout. If and only if time remaining after first GCE round > 12 h, a third optional `V7c_NoFPConservative` should test `V7a` with `nofp_coupled_slab=False` / conservative NoFP gain floor, not another empirical P3 constant.

---

## 4. Statistical Hygiene, `fresh_v7-24` Design & Multiple-Testing Audit

### 4.1 `fresh_v7-24` exact adversarial design
Keep 24 episodes, 6 brand-new procedural buildings `building_fresh_v7_1..6`, seeds `30101..30601`, all 4 constructions represented (**heavy masonry, curtain wall, medium concrete, light steel**), with geometry coverage `4–8` AHUs and `~27–66` zones; include at least one large-area/low-`q_max` light-steel building (capacity-limited cold recovery) and one high-mass masonry building (slow slab warm-up), plus a 2-AHU small building for per-AHU gate edge behavior. All 6 buildings should carry valid floor plans to mirror the real evaluator (`evaluate.py` ships `floor_plan.npy` and `zone_map.npy`); keep NoFP as a Stage 7A DEV robustness gate rather than silently mixing an unrealistic holdout fold (unless prior banks proved evaluator can omit floor plan; do not change environment semantics).

Recommended per-building 4-window mix (all 100% disjoint from `fresh_v5-24`, `fresh_v6-24`, `conf-15`, `audit-18`):
1. **Deep Arctic January** (Fairbanks, roughly Jan 5–Feb 5 window with `-35` to `-20 °C` overnight, Day-0 cold start + post-weekend Monday; tests P2/P3, Day-0 `sc`, 8 h cap).
2. **Cold-snap-after-mild-week** (same window spanning 3–4 mild days then sharp drop to `-30 °C`, tests `sc` decay floor/cold-snap reset and observer transient; not just a uniformly cold month).
3. **Cold ASHP or shifted-schedule** (one building/station variant ASHP cold Fairbanks/Denver, plus shifted morning start e.g. 08:00/10:00 to test `hours_to_start`/lead class; alternate constructions so all 4 see cold load).
4. **Hot/shoulder swing** (Phoenix/Singapore/Riyadh hot-humid cooling or mild-swing window to catch P1/P2 warm-regime regression and night-flush loss; include at least one high-humidity and one dry-hot).

Use LHS-consistent material draws across the 6 buildings where the generator permits; do not hand-inspect outcomes. SHA-256 lock bank manifest + folds after reset-only checks (`0` policy steps), record exact generator hash and weather-window IDs. **No gate or window changes after any V7 policy step.**

### 4.2 Multiple-testing and gate hygiene
- Longitudinal-33 has now had **6 contacts** (V1–V6; the prompt says 5 while listing 6 — correct the count in the paper/prereg). `fresh_v5-24` and `fresh_v6-24` are both spent. `fresh_v7-24` is a third draw; it is still a clean primary bank only if generated/locked before any V7 code and used exactly once. Do not iterate V7 on it.
- The 25 local DEV ablations + Stage 7A selection across candidates are adaptive model selection; keep exactly 2 pre-registered candidates and one selection rule (lowest `dev_29` mean among all-D-pass, tie-break lowest max `wK`). Report the losing candidate's metrics in the paper supplemental, not selectively.
- **Stage 7B 10 gates:** keep `F1a–F1d` and `G1–G6` **100% identical** to Stage 6B. Zero relaxation, zero waiver. F1b/F1c on 24 scenarios are familywise harsh (any single new `>5K` fails), but changing them after V6 failed would be post-hoc gate relaxation and destroy pre-registration credibility. Tightening only Stage 7A is legitimate; Stage 7B must remain unchanged.

### 4.3 Exact tightened Stage 7A DEV gates (`D1–D6`)
- **`D1` (`proc_shift/b2_fairbanks_m15k`):** `gt5k_steps <= 10` (was `<=65`) **AND** `worst_k <= 4.0 K` **AND** `mae <= 0.023500` (A3 demonstrated `0`, `3.03 K`, so this is principled margin, not luck).
- **`D2` (all `dev_29 + nofp_6`, GCE Linux):** every scenario `V7_gt5k <= V3_gt5k`; zero new `>5K`; require `V7_gt5k == 0` on all `dev_29` except D1's capped `b2` allowance; `nofp_6` `max wK <= 4.5 K`; plus **stability telemetry**: `min_gain_ratio >= g_lo_mult - 1e-6` and `max_abs_load_kw <= 25 kW` on all `nofp_6` and cold scenarios, and `engaged_off_preheat_steps` must drop versus V6b baseline on every cold scenario.
- **`D3` (MAE):** `tune_15 <= -4.00%` (`>=14/15` wins), `dev_29 <= -4.00%` (`>=28/29` wins), `nofp_6 <= -3.00%` (`6/6` wins); plus no individual DEV scenario worse than V3 by >0.5% (protects warm/hot/ASHP).
- **`D4` (ASHP):** both `v2_ashp_atlanta` and `v2_ashp_fairbanks` improve over V3 (keep; optionally require `<= -5%` each, V6b had `-13.38%` and `-8.18%`).
- **`D5` (latency):** mean `pol_ms <= 4.5 ms` on `dev_29` (tighter than 5.0 for Kaggle CPU margin; P1/P2 add negligible cost).
- **`D6` (hygiene):** frozen V2/V3/V4/V5/V6 hashes intact; AST clean/no simulator imports; `tests/test_sb_ctrl_v7.py` pass; zero-holdout bundle audit; all gates computed on the same Linux x86_64 image; add a smoke replay of `nofp/fairbanks_2` on that image to confirm no `>5K`/oscillation.

---

## 5. Stop-Loss Guardrails & Paper-Track Synergy

### 5.1 Hard abort triggers inside the 54-hour window
- **`Dec 20 22:00 UTC`:** corrected V7 prereg + `fresh_v7-24` SHA-256 bank/folds frozen. If either slips past `23:30 UTC`, **abort V7** (`ABORT_V7_PIVOT_PAPER`).
- **Stage 7A:** at most **2 GCE rounds total** (initial + at most **one** single-factor DEV fix/rerun), not 3+; all candidates/gates run together. If any candidate fails `D1–D6`, only one single-factor edit allowed if pre-registered; if still any fail at **`Dec 22 06:00 UTC`**, abort immediately, lock `{V3 59971136, V2 59272988}`, pivot to paper. No post-Stage-7B edits, no second winner try.
- **Stage 7B:** launch by **`Dec 22 16:00 UTC`** (allows ~45 min run + packaging/parity checking/submission margin before `23:59 UTC`). One Speed run only; infrastructure task failures may be retried automatically without touching policy; any policy gate fail or time overrun → **abort immediately**, lock V3/V2, no waivers.
- **Holdout leak:** any policy step on `fresh_v7-24` before Stage 7B, or any post-7A code change, is a hard abort.
- **Paper-track framing (works pass or fail):** Present the work around three reproducible scientific contributions:
  1. **Theorem 1 (linearized instability theorem, not an unconditional nonlinear theorem):** delayed deadbeat observer + unnormalized LMS + unphysical capacitance floor yields a period-4 Nyquist limit cycle with explicit `K_crit(gamma_d)`; include the 6-state derivation, caveat `a≈0.88`/clip/nonlinear saturation, and DEV counterfactual (`A1` kills `4.32 K → 1.75 K`, improves MAE).
  2. **Mechanistic failure taxonomy:** mid-preheat stateless disengagement chatter, slab-unaware cold-start/Monday starvation, plus previous "accuracy-induced tail inversion" (V4/V5 beat MAE but breach `5K` tail) and exact-parity falsification results; emphasize metric non-convexity at `5 K` and why mean MAE hides closed-loop instability.
  3. **Pre-registered zero-waiver gate methodology:** SHA-256 locked fresh banks, one-shot dual holdout, platform-consistent replay; if V7 passes, report validated fix and projected LB with uncertainty; if V7 fails, report as a rigorously documented negative result (why principled fixes still fail unseen tail gates) — both are publishable under the `$10,000` Round 2 OpenReview track where LB rank is not required. Do not claim LB improvements not actually obtained.

---

## 6. Top 3 Hidden Risks That Could Still Cause Stage 7B Failure

1. **NoFP / area-mismatch residual limit cycle still fails G4/F1b (highest probability on DEV `nofp_6`, and possibly hidden geometry).**
   - *Why:* p4 `room_8` effective true ratio `1.714`; proposed floor `0.45/0.65` is far below `1.12` needed for `K<1.530`; `_configure_regime_params` retains `0.25` clip; inverse coupling amplifies.
   - *Pre-Stage-7A verification:* instrument `min_gain_ratio`, `max_abs_load_kw`, `coupling_ratio`, and 4-step peak-to-peak oscillation on all `nofp_6` over full 8,640 steps on GCE Linux; sweep synthetic first-order plant `K ∈ [0.5, 4.0]` through `ObserverV7` linear loop to confirm spectral radius `<1`; require D2 stability telemetry pass before Stage 7B.
2. **Cold-start / Monday / cold-snap tail (or early preheat one-step OFF / boiler boost lag) still breaches F1b/F1c/G4/G5 by a single unseen scenario.**
   - *Why:* P3 empirical floor only triggers `t_out<-5°C & gap>8`; `sc` can decay to `0.50` before snap; 8 h cap may be insufficient on light-steel/low-`q_max`; `cost[best]>=cost_off` can shut off at 0.3 K deficit; boiler `350 K` requires `dp>9 bar`; fresh bank has one Arctic + one snap window.
   - *Pre-Stage-7A verification:* full-horizon DEV cold stress (Day-0 + Monday + mild→snap synthetic window) on all cold scenarios (`b2_m15k`, `fairbanks_2`, `b8_m18k`, `proc_curtain`, `proc_heavy/m15k`, `proc_tight`, `v2_cold_heavy`, `v2_light_steel_minn`, `fairbanks_8`, both ASHP): require `>5K=0`, `wK<=4.0–4.5`, `engaged_off_preheat_steps` near zero, and log `t_hw_obs`/`dp_cmd` at arrival; add charge guard for cost-off.
3. **Warm/ASHP regression or single-scenario peak-excursion gate failure from P1/P2 side effects, compounded by platform/selection noise.**
   - *Why:* P1 slows gain learning and raises floor in all regimes; P2 latched warm would disable night flush; F1c/G5 use relative peak threshold `max(3.50, V3+0.50)` plus `<=5.0`, so a mild scenario with `V3_wK~1 K` still fails if V7 peaks `>3.5 K`; macOS/GCE divergence already demonstrated.
   - *Pre-Stage-7A verification:* run all candidates once on GCE Linux and check per-scenario warm/hot/ASHP/shifted-schedule MAE vs V3 (no regression >0.5%), per-scenario `wK` and 4-step oscillation, `pol_ms<=4.5 ms`; verify P2 `latched` is always false in `is_warm_regime`; confirm D3/D4/D5 and fix two candidates before locking winner.

---

**Final call:** The V6 forensic work is exactly the right scientific move, and `V7` has a credible path to `~0.0094` LB — but do not code the proposed P1/P2/P3 verbatim. Apply M1–M7, re-verify the three numerical/implementation holes on GCE Linux, keep the 10 Stage 7B gates untouched, and keep the hard stop. `REVISE_V7_DESIGN_FIRST`.
