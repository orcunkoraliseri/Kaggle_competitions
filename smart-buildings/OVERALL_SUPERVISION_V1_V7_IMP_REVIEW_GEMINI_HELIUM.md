# Overall Supervision IMP Review (`V1 -> V7` End-to-End Audit)

- **Reviewer Role:** Independent Principal Building-Energy-Modeling (BEM) Scientist, Optimal-Control / MPC Architect & Kaggle Competition Strategist (Read-Only Audit)
- **Model:** Gemini Helium
- **Snapshot Reviewed:** `2026-12-21 19:00 UTC` (~29 h to V7 Hard Stop `2026-12-22 23:59 UTC`; Round 2 Paper & Final Competition Deadline `2027-01-15 23:59 UTC`)
- **Audit Mode & Hygiene:** Strictly read-only (`0` edits to `src/`, `scripts/`, `reports/`, `submissions/`, `PROJECT_BOARD.md`, `Prompt/`, or `data/raw/`; `0` SSH/SLURM/GCE jobs launched; `0` individual holdout trajectories inspected — only permitted aggregate summaries and DEV/code artifacts read).
- **Primary Live Risk Flag:** `src/sb_ctrl_v7/` (`7A-R2`, `V7_HASH = 5d0a5de398e440c6`) is frozen and running detached on GCE with `fresh_v7-24` unopened. Keep it untouched through `Dec 22 23:59 UTC`.

---

## Executive Verdict (Bottom Line)

1. **Rejecting V6 was right on control-stability grounds, wrong on metric grounds.** V6 suffered a real unbounded Period-4 Nyquist instability (`|\lambda| = 1.89–2.72`) triggered by single-ULP macOS/Linux tie-breaks. However, our `0.000% > 5 K` gate is **mathematically mis-specified**: in `base_setpoint_energy_carbon_reward.py:109-116`, `5.0 K` is a **non-convex slope drop (`0.20 -> 0.00 / K`)**, not a cliff — the quadratic branch stays *strictly below* linear extrapolation until **`10.0 K`**.
2. **Pure physics already matched or beat public `OptSplitV4` (`0.00916`) everywhere except occupancy release — exposing an unexplained `2.4–3.4 pp` LB transfer gap.** On `dev_29`, `V6b` (`0.012295`) literally **ties** `OptSplitV4_Full` (`0.012293`, `-0.01%`), beats `OptSplitV4_RelOff` (`-0.82%`), and crushes `OptSplitV4` on `ASHP` (`-7.0%`) and `NoFP` (`-4.6%`). Yet `OptSplitV4` claims `-8.4%` vs `V3` on Kaggle LB while `V6b` projects `-5.0%..-6.0%`.
3. **Do NOT reopen `src/sb_ctrl_v7/` for the 3 unported V2/V3/V4 features.** Combined incremental upside (`EdgeDrain`, EoD coast-down, `L5` holiday standby) is only `~-0.2% to -0.6%` (`0.00002–0.00006` MAE) — far smaller than the risk of breaking Stage 7B. Test them cleanly as post-`Dec 22` paper ablations.
4. **Main LB prize money (`Top 8 <= ~0.0085–0.0086`) is out of reach for pure physics; the `$10,000` Round 2 OpenReview Paper Track is our highest-EV target**, and our `V1 -> V7` control-pathology arc is legitimately prize-grade *if* framed around science rather than raw rank.

---

## 1. End-to-End Learning Audit (`V1 -> V7`)

### 1.1 Top 5 Genuine Scientific & Engineering Discoveries

1. **Exact-Parity Falsification Killed Textbook HVAC Myths (`0.000000%` NMBE, `max|Δr| = 1.70e-8`):**
   - Controlled real-`sbsim` ablations (`reports/v4_stage4a/wave1_forensic_autopsy.md`, `wave1b_summary.md`, `wave1c_summary.md`) decisively refuted occupied heating AHU PWM (`+2.1%` E+C, `+3.0%` gas, `39×` comfort regret, `+79%` MAE), occupied cooling PWM (`+9.12%..+9.18%`), mechanical TOU pre-cooling (`R6`: `+3.28%` Singapore, `+1.25%` Phoenix), high `T_hw = 348 K` (`+0.12%..+0.80%`), zero-margin `1.0×` weights (`+0.10%..+3.56%`), and naive start-late (`+0.15%..+5.16%`). Without `0.000000%` parity, we would have spent weeks tuning negative-value heuristics.
2. **Morning Preconditioning & Plant Dispatch — Not Actuator Tweaks — Drove the `-5.1%` / `-6.0%` Jump:**
   - The V3 census (`reports/v4_stage4a/tier1_summary.md`) showed `U_pre` consumed **`5.5%–32.4%` of total MAE** (`32.4%` on `atlanta_1` & `fairbanks_8`, `29.3%` on `fairbanks_2`). Clean-sheet V6 (`self-tuning per-AHU lead`, `zero-floor pump`, `demand-following HWS`, `shared-wall observer`, `NoFP coupled slab`) captured **`-5.09%` (`29/29`)** on `dev_29`, **`-5.12%` (`6/6`)** on `nofp_6`, **`-6.02%` (`24/24`)** on `fresh_v6-24`, and **`-5.01%` (`33/33`)** on `pooled-33` — roughly **4× larger** than V3's jump over V2 (`-1.28%` LB).
3. **Accuracy-Induced Tail Inversion (V4):**
   - Fixing two objectively real physics bugs (`TsaEchoFix` `+28 >5 K` steps, `FlowTret` `+62 >5 K` steps; `reports/v4_coldtail_diag/ROOT_CAUSE.md`) *amplified* `b2_fairbanks_m15k` `>5 K` breaches from `99` to `196` and pushed `building_train_1/fairbanks_1` from `4.56 K` to `5.62 K`. Removing optimistic `AreaTret` bias (`-0.000124` artificial reheat discount) nudged a latent myopic 1-step bang-bang knife-edge over zero (`TOT_ON: 0.010159 -> 0.010284 > 0.010150`). That is a textbook, publishable MPC pathology: **local physical fidelity can degrade global closed-loop safety when paired with a myopic switching rule.**
4. **Cross-Platform Period-4 Nyquist Limit Cycle & Universal Air Capacitance (V6 -> V7):**
   - Exact 6-state eigenvalue analysis (`reports/v7_diag/ROOT_CAUSE_V6_COLD_TAIL_AND_OSCILLATION.md`) proved V6's deadbeat disturbance observer (`γ_d = 0.85`) crossed the unit circle at $K_{\text{crit}} = 1.341$ ($\lambda = -0.184 \pm 0.983j$, period `3.58` steps), exploding to $|\lambda_{\max}| = 1.894$ at $K = 2.4$. Paired with an unnormalized `400 W` LMS denominator and an unphysical `0.35 * gain0` floor (violating `materials.py`'s universal interior air capacitance of `3,618.0 J/(m²·K)`), a single-ULP macOS ARM64 vs Linux x86_64 FP tie-break triggered a `299.6 <-> 285.4 K` (`8.60 K`) afternoon limit cycle on `nofp/fairbanks_2`. Stabilizing it in V7 R1 (`FP [0.75, 1.35]`, `γ = 0.50/0.40`, Kelvin log-gain NLMS, P2+P4 damper, preheat latch) eliminated **`>5 K` on `35/35` DEV+NoFP scenarios (`b2_m15k: 28 -> 0`, `wK = 2.91 K`, `nofp_6 max wK = 2.42 K`)**.
5. **The `0.6 / N_t` Causal Occupancy Tomography Wall (`R7 / R7b`):**
   - Even after cracking exact `lag=+1` `NUM_OCCUPANTS` (`100%`) and `lag=+2` `±70 W` convection pulses (`8.6×` SNR, `99.2–100%` precision on heating), cooling and unseen materials leaked `3.8%–19.8%` FPR (`+0.40%..+5.99%` MAE). Because comfort penalty scales as `0.6 / N_t`, **a single false release of an occupied room overwhelms several rooms of saved energy**.

### 1.2 Anti-Patterns & Wasted Effort We Must Not Repeat

- **Cumulative waterfall poisoning (`Wave 1`, 88 GCE episodes):** `waterfall_policy.py` bundled a broken `L1` step-ramp (`+33.5%` blower, `+4.9%` gas), a hard `165 kW` ASHP clamp (`+190.45%` on `v2_ashp_fairbanks`), an inactive `L3` flag, and a `289.5 K` pre-cool trigger (`+9.8%` Denver) into one cumulative chain, invalidating every downstream rung until Wave 1b/1c isolated levers individually.
- **Incremental patching before architectural bottleneck auditing (`V4 -> V5`):** Two full holdout cycles (`147` HPC tasks + `236` GCE episodes) chased `-0.69% -> -0.72%` while `U_pre` and plant dispatch were leaking `~5%`. Only the clean-sheet V6 rewrite unlocked `-5.1%..-6.0%`.
- **Conflating proxy threshold `5.0 K` with catastrophic loss & stability:** Spending weeks enforcing `0.000% > 5 K` (even rejecting V5 after it *passed* pristine `fresh_v5-24`!) while never checking that `5.0–10.0 K` sits *below* the linear penalty line.
- **Re-gating on `conf-15 + audit-18` six times:** Once a holdout bank informs a `NO_SUBMISSION` root-cause cycle, it is no longer an untouched holdout — it is a longitudinal regression set.
- **Late pre-holdout micro-threshold creep (`7A-R2`):** Three dated pre-holdout amendments in 5.5 hours (`13:12`, `18:08`, `18:32 UTC` on `Dec 21`) tuned `cold_gate` (`263.15 K`), `gap_gate` (`14 K`), and latch (`268.15 K`, `3 K`) primarily to get `v2_ashp_fairbanks` under `D7 <= +0.50%` vs `V6b`. Even with `fresh_v7-24` unopened, tuning 5 thresholds against 1 DEV outlier risks mild over-conditioning on `-5 °C` to `-10 °C` shoulder-to-freeze transitions.
- **Not running `OptSplitV4` across a difficulty-matched bank earlier:** Discovering the `2.4–3.4 pp` LB transfer gap only after V6 exposes a calibration blind spot in how we project LB scores from `dev_29` / `pooled-33`.

---

## 2. The `5 °C` Safety Gate Dilemma — Did Our Own Rule Help Us or Trap Us?

### 2.1 Exact Math of the Reward Function (`base_setpoint_energy_carbon_reward.py:106-118`)

Directly verified on disk (`w = 5.0 K`):

- For `d <= 5.0 K`: `shortfall = d / 5.0` (marginal slope **`0.200 / K`**).
- For `d > 5.0 K`: `shortfall = 1.0 + ((d - 5.0) / 5.0)^2` (marginal slope **drops** `0.200 -> 0.000 / K` at `5.0 K`, stays `< 0.200 / K` until `7.50 K`, and **stays strictly BELOW linear extrapolation `d / 5.0` until `d = 10.0 K`!**).

| Excursion `d` (K) | Actual `shortfall` | Linear Extrap `d / 5.0` | Diff vs Linear | Marginal Slope (`/ K`) |
|---:|---:|---:|---:|---:|
| `5.0` | `1.0000` | `1.0000` | `0.00%` | `0.200` (drops to `0.000+`) |
| `5.1` | `1.0004` | `1.0200` | `-1.9%` | `0.008` |
| `6.0` | `1.0400` | `1.2000` | `-13.3%` | `0.080` |
| `7.5` | `1.2500` | `1.5000` | `-16.7%` | `0.200` |
| `8.03` (`fbx_jan10`) | `1.3672` | `1.6060` | **`-14.9%`** | `0.242` |
| `10.0` (true crossover) | `2.0000` | `2.0000` | `0.00%` | `0.400` |

**Order-of-magnitude cost check on `5` steps at `5.1 K` in `1/30` scenarios:**
- Relative to `0 K`, 5 occupied steps (out of `3,120` = `0.16%`) in 1 zone (say `~1/30` of occupancy) at `5.1 K` adds roughly `0.6 × 1.0004 × (5/3120) × (1/30) × (1/30) ≈ 1e-6` to `3e-5` (even in a small 5-zone building, `< 2e-5`) to the 30-scenario MAE — and the *excess* over `5.0 K` (`0.0004`) is **`~1e-8`**.
- Compare that to V6/V7's expected MAE reduction vs `V3`: **`~0.00050–0.00055` (`-5.0%..-5.5%` on `0.01000`)** — **roughly `25×` to `500×` larger** than 5 steps at `5.1 K`!
- Meanwhile, **`V3` itself was NOT `0.000% > 5 K` outside `pooled-33`:** it logged `52 >5 K` steps on `fresh_v6-24`, `576 >5 K` steps on `fresh_v5-24`, `99 >5 K` steps on `b2_fairbanks_m15k`, and `0.673% >5 K` (`6.87 K`) on `nofp_6`. V1–V3 only *appeared* safer under our rule because V2/V3 got lucky on `pooled-33`, which lacks extreme Arctic cold-start corner cases (`V3` scored `0.00699` on `pooled-33` vs **`0.01000` on Kaggle — `+43%` harder**!).

### 2.2 Verdict #1: Was Rejecting V6 the Right Call?

- **YES on control-stability science — NO on the `0.000% > 5 K` proxy rule.**
  - Rejecting V6 (`074d6bede30ca821`) was **100% justified** because its `8.03 K` (`fbx_jan10`) and `7.05 K` (`fairbanks_1`) breaches stemmed from a **mathematically unbounded Period-4 Nyquist limit cycle** (`|\lambda| > 1`) triggered by cross-platform FP noise, plus mid-preheat chatter and Day-0/1 late starts. With `|\lambda| = 1.89–2.72`, there is **no bounded worst case** on Kaggle's unseen 6 buildings — a slightly larger $K$ could produce a `15–20 K` runaway excursion where the quadratic truly destroys an episode.
  - **However**, our `0.000% > 5 K` per-scenario rule has an **infinite shadow price**: it equates a benign `5.05 K` transient with a `20 K` instability and previously blocked **V5** even though V5 **passed** pristine `fresh_v5-24` (`-1.32%`, `21/24` wins, `512` vs `576` `>5 K`). The right rule from V4 onward would have been: **(a) hard stability certificate** (zero persistent limit cycles, `g` strictly inside Schur bounds, `wK <= 7.5–10.0 K`), paired with **(b) non-degrading MAE + aggregate tail (`total >5 K <= V3`)**.
  - **Why didn't we target `0.000% > 5 K` directly earlier?** Because `V2` and `V3` already hit `0.000%` on `pooled-33`, masking the latent bang-bang shutoff (`s=270, 327` in V3!) until accurate V4 physics exposed it.

### 2.3 Verdict #2: What If V7 Wins `57/57` (`-4.5%..-5.5%`), Kills Nyquist, and Hits `<= 5` Steps at `5.1 K` on `1/57`?

Separate **scientific integrity** from **expected-value portfolio choice** explicitly:

1. **Pre-registered audit verdict (immutable):** Under locked `reports/v7_preregistration.md` (`G4 = 0.000%`, `F1b/F1c`, zero waivers), **that outcome is strictly `PRE-REG GATE: FAIL (NO_V7_SUBMISSION)`**. Never silently waive or move a post-hoc goalpost; doing so ruins the credibility of the entire Round 2 paper.
2. **Real-world Kaggle EV verdict (separate owner decision):** With **zero** Nyquist oscillations, **zero** gain-floor crashes, `57/57` wins (`~0.0094–0.0095` est. LB — `>4×` V3's gain over V2), and `<= 5` transient `5.1 K` steps on `1/57` Arctic scenario (extra penalty `~1e-8`..`1e-5` vs gain `~5e-4`), **replacing `V2` (`0.01013`) in Slot B with `V7` (`{V7, V3}`) strictly dominates `{V3, V2}` on expected hidden-test MAE.** Remember `V3` already lives in Slot A as insurance, and `V3` itself hit `52` and `576` `>5 K` steps on `fresh_v6/v5`!
3. **Prize-aware reality check:** Neither `0.01000` (`#757`) nor `~0.00945` (`~#400–#500`) earns Main LB prize money (Top 8 requires `< ~0.0086`). Therefore, *if* that narrow `<= 5` steps @ `5.1 K` case occurs, the owner faces a clean, transparent trade:
   - **Option A (Strict Zero-Waiver Record):** Keep `{V3 0.01000, V2 0.01013}` — cleanest literal pre-registration discipline; zero change in Main LB prize money.
   - **Option B (Explicitly Disclosed Owner Portfolio Override — Recommended *only* if stability is 100% verified):** Log `PRE-REG GATE: FAIL (G4/F1b: 5 steps @ 5.1 K)` publicly in the paper and board, *and* separately record a human owner portfolio decision to submit `{V7, V3}` for MAE optimality (strictly NOT a silent waiver). Refuse Option B if **any** limit cycle occurs, if `wK > 7.5 K`, or if `> 1` scenario shows new `>5 K` breaches.

---

## 3. Unified Preservation Audit (`V1 -> V7`) — Should Anything Be Recovered?

Direct code verification (`src/sb_ctrl_v7/` vs `src/sb_ctrl_v3/switched_mpc_v7.py` and `src/sb_ctrl_v4/switched_mpc_v8.py`) confirms all major verified upgrades from V1–V6 are cleanly preserved inside `src/sb_ctrl_v7/` (including `FlowTretFP`, exact `T_sa`, shared-wall `nb_kw=3.0`, zero-FP ASHP detector, `must_run` guard, cliff barrier, self-tuning per-AHU lead, gated free night flush with `1.5 K` hysteresis, zero-floor pump, demand-following HWS, `NoFP` coupled slab, Schur bounds, log-gain NLMS, P2+P4 damper, `06:05` obs alignment, and `18:55` skip).

### Assessment of the 3 Unported `V2/V3/V4` Features (Plus Multi-Step Trajectory Control)

| Unported Feature | Exact Code Location (`V7` vs `V3/V4`) | Realistic Incremental MAE Gain on Top of V7 | Tail Risk | `Dec 22` Verdict |
|---|---|---:|---|---|
| **1. `EdgeDrain` (`17:30–18:55` drain to `310 K`) + `cold_hw_idle_k = 310 K`** | `plant_solver_v7.py:139, 599-611` idles at `313.5 K` after `heat_clock >= 24` (vs `switched_mpc_v7.py:1480-1506` `2.0 h` drain to `t_hw_min`). `v3_census.json` shows `780–1,638 MJ` total stranded at `19:00` (`40–82 MJ/day` over 20 workdays). | **`-0.05% to -0.15%` overall** (`-0.08%..-0.25%` boiler eps; *smaller* than V4's `-0.21%..-0.40%` because V7 runs `320 K` active rather than hotter V3 water). | Low (guarded by `drain_floor` + `max_h_def < 0.5 K`). | **DO NOT touch V7; test post-`Dec 22` paper ablation.** |
| **2. V3 `25–30 min` EoD Coast-Down (`L1/L2`)** | `lead_tuner_v7.py:56, 307-311` sets `eos_skip_steps = 1` (`18:55`, `5 min`), vs `switched_mpc_v7.py:1170-1182` `eod_coast_horizon_h`. | **`-0.10% to -0.35%`** (only if implemented via a physics 2-row rollout rather than blind shutoff; V4 showed aggressive free-float risks `+0.12/K` slope penalty at `18:55`). | Low-to-Med (`18:55` `wK` sensitivity on cold/hot peak days). | **DO NOT touch V7; test post-`Dec 22` paper ablation.** |
| **3. V3 `L5` Two-Stage Partial-Holiday Standby** | `observer_v7.py:254-255, 737-750` confirms empty building in `30 min` (cold) / `15 min` (warm), and `10 min` after everyone leaves (`elapsed_h >= 6.0`, `2` steps), vs `switched_mpc_v7.py:1037-1055`. | **`-0.02% to -0.15%`** (only `0–2` holidays per 30-day episode; V7 is already fast at `15–30 min` confirm, so only `15 min` cold-holiday delta remains). | Very Low (mildly safer on late-arrival cold Mondays). | **DO NOT touch V7; test post-`Dec 22` paper ablation.** |
| *(Bonus) Multi-step Horizon MPC (`H = 6..24` steps)* | V7 uses 1-step shadow price + cliff barrier + linear preheat ramp (`lead_tuner_v7.py:414-420`), replacing V2 ADMM 12h / V5 Bellman rollout. | **`-0.3% to -1.2%`** (charging/discharging thermal mass, optimal cooling pre-coast, `5–10 K` corner handling). | Low if Schur-stable. | **Post-`Dec 22` research only (impossible safely in 29 h).** |

**Crisp Decision:** Combined upside of the 3 unported V2/V3/V4 items is **`~-0.2% to -0.6%` (`0.00002–0.00006` MAE)** — zero justification to mutate frozen `7A-R2` (`5d0a5de398e440c6`) with 29 h left. Freeze V7 now and run all 3 (plus `OptSplitV4`-style occupancy release) as clean single-factor ablations on `Dec 23–28` for the Round 2 paper.

---

## 4. Energy-Efficiency Bottleneck Map (`~0.0094 -> 0.0085 -> 0.00814`)

### 4.1 Verified Local Decomposition: `V6b` vs `OptSplitV4` (`dev_29` & `nofp_6`)

Exact recomputation from `reports/v5_stage5a/stage5a_summary.json` and `reports/v6_stage6a_r3/stage6a_summary.json`:

| Subset | `V6b` MAE | `OptSplitV4_RelOff` (`Δ` vs `V6b`) | `OptSplitV4_Full` (`Δ` vs `V6b`) | Implication |
|---|---:|---:|---:|---|
| **`ALL dev_29`** | **`0.012295`** | `0.012395` (`+0.82%` worse) | **`0.012293` (`-0.01%`, tie!)** | Pure physics ties `OptSplitV4` on `dev_29`! |
| **`Non-ASHP (27)`** | `0.01260` | `0.01266` (`+0.45%` worse) | `0.01255` (`-0.38%`) | Tiny `-0.38%` gap = occupancy release only |
| **`tune_15`** | `0.00561` | `0.00563` (`+0.41%` worse) | `0.00556` (`-0.85%`) | Release value: Atl `-1.85%`, Den `-2.42%`, Phx `-1.47%`, Fbx `-1.05%`, Sin `-0.27%` |
| **`Cold (12)`** *(excl. ASHP)* | `0.01991` | `0.02004` (`+0.64%` worse) | `0.01987` (`-0.20%`) | Virtually tied |
| **`Hot (8)`** *(excl. ASHP)* | `0.00803` | `0.00804` (`+0.11%` worse) | `0.00799` (`-0.53%`) | Pinned near `200 Pa` / `70%` recirc floor |
| **`Mild (7)`** *(excl. ASHP)* | `0.00712` | `0.00713` (`+0.12%` worse) | `0.00706` (`-0.86%`) | Main legal gap (`+0.86%` to `+1.9%` on mild subset) |
| **`ASHP (2)`** | **`0.00818`** | `0.00887` (`+8.40%` worse) | `0.00880` (`+7.55%` worse) | **V6b crushes `OptSplitV4` by `-7.0%`** |
| **`nofp_6`** | **`0.00823`** | `0.00867` (`+5.43%` worse) | `0.00863` (`+4.85%` worse) | **V6b crushes `OptSplitV4` by `-4.6%`** |

> [!IMPORTANT]
> **Huge Unexplained Transfer Gap:** On Kaggle LB, `OptSplitV4` claims **`0.00916` (`-8.40%` vs V3 `0.01000`)**, whereas it only beat V3 by **`-5.11%` on `dev_29`** and **`-5.64%` on `tune_15`** (only `-0.81 pp` ahead of `V6b`'s `-4.83%`). That leaves a **`~2.4 to 3.4 pp` (`0.00024–0.00034` MAE) unexplained gap** between local benchmarks and the real hidden test set. Possible causes: (i) Kaggle's 6 hidden buildings look more like `fresh_v6-24` (where `V3` hits cold-start cliffs and `V6b` jumps `-6.02%` — meaning `V6b/V7` might actually score closer to `0.00925–0.00935`!), (ii) higher mild/shoulder-season share amplifying `OptSplitV4`'s Poisson-binomial release (`+1.8%..+2.4%` on Atlanta/Denver), or (iii) unmeasured `OptSplitV4` behavior on unseen layouts.

### 4.2 Separating Legal Levers, Physical Floors & Suspicious Frontier Gaps

#### (a) Strictly Legal, Unfalsified Energy Levers (Ranked by ROI)

| Rank | Subsystem / Lever | Realistic Gain (`%`, non-additive) | Why It Works & Key Risk |
|---:|---|---:|---|
| **1** | **Calibrated Statistical Per-Zone Empty-Room Release** (Poisson-binomial / `NUM_OCCUPANTS` survival tracking — *no seed hacking*) | **`-0.8% to -2.5%` mean** (`-3%..-5%` mild/shift) | Attacks the **#1 remaining waste**: `38.4%–39.6%` empty rooms (`06:00–09:00`) & `42.4%–45.3%` (`13:00–19:00`). `OptSplitV4`'s own release-on vs release-off adds `0.8%–2.4%`. Risk: must enforce `>= 99.95%` precision because `0.6 / N_t` punishes false releases. |
| **2** | **True Multi-Step Horizon MPC (`H = 6..24`) with Graph-2R2C Slab State** | **`-0.3% to -1.2%`** | Attacks **`61.8%–92.6%` occupied-hour energy** directly: optimal convex preheat trajectories vs linear heuristic ramp, `25–30 min` EoD coast-down, and continuous passive night pre-cooling vs discrete flush. |
| **3** | **Online Building System-ID (`COP`, `η_boiler`, `nb_kw`, `6` hidden `materials.py` scalars)** | **`-0.2% to -0.8%`** | `plant_solver_v7.py:33-34` still hardcodes `COOLING_COP = 3.50`, `FAN_EFFICIENCY = 0.90`, `nb_kw = 3.0`, and initial `C_air = 3890 J/(m²·K)`. Identifying true efficiency curves improves economizer/recirc/preheat tradeoffs. |
| **4** | **Continuous `(P, SAT, Rec)` NLP Polish + `EdgeDrain` + Economic Night-Flush Gate + `empty_confirm`** | **`-0.2% to -0.6%`** | Removes `9×10×4` grid quantization, captures `780–1,638 MJ` stranded `19:00` boiler heat (`cold_hw_idle_k: 313.5 -> 310 K`), gates night-flush fan power (`(2-r)` penalty at `r=0`!) strictly against discounted chiller savings, and trims weekday-tail lag (`1.1%–3.6%` of V3 MAE). |
| **5** | **Risk-Aware Offline RL Residual Policy (Exact Reward)** | **`-0.3% to -1.0%`** | Learns non-linear interactions across multi-zone coupling and continuous comfort-band positioning (`[c_lo, c_hi]`). High engineering cost; fragile out-of-distribution without a physics shield. |

*Realistic combined legal frontier (starting from `V6b/V7` `~0.0092–0.0095`):* **`~0.0086–0.0090`** (solid Top 5%–10% range; matches `Top 10% = 0.00897`, approaches `Top 5% = 0.00877`).

#### (b) Hard Physical Floors (Cannot Be Engineered Away)
- `200 Pa` min AHU static pressure, `70%` max recirculation (`30%` min OA — massive irreducible heating load: **`94,457 MJ`** OA heat on `fairbanks_2` alone!), `10%` min VAV damper, `35 °C` max discharge air, no AHU heating coil, `1`-step temperature lag, zero per-zone occupancy sensors, and `95.7%–97.1%` occupied rooms during `09:00–13:00`. Hot desert/tropical stations (`Phoenix`, `Singapore`, `Riyadh`) already sit within `~1–3%` of their hard actuator floor (`comf = 0.4%–0.8%`).

#### (c) Unverified Gap to `#1 = 0.00814` (`~0.0086 -> 0.00814`, `-5%` to `-11%` vs `OptSplitV4`)
- Without seeing top-8 code, we cannot prove how `#1` scored `0.00814`. Quantitatively, however, pure physics + *omniscient* PM release (`-3.7%`) only reaches `~0.0089–0.0091`. Closing the remaining gap down to `0.00814` **likely** requires one or more of: (i) near-exact per-zone occupancy prediction (note: exploiting unseeded `RandomState(17321)` is strictly illegal/unethical and zero real-world value), (ii) exploiting `air_source_heat_pump.py`'s `180 kW` unbilled-heat simulator bug (strictly off-limits), (iii) exploiting the non-convex `5.0–10.0 K` reward valley for deliberate peak-step shedding (legal gaming of the metric, zero physical energy savings), or (iv) an undiscovered genuine `sbsim` thermodynamic lever we missed (e.g., exact boiler/chiller part-load curves or hidden heat-recovery path).

### 4.3 Direct Answer: Which Energy-Consuming Subsystem & Time Window to Attack Next?
1. **#1 Target:** **Empty rooms (`38%–45%`) during `06:00–09:00` morning ramp & `13:00–19:00` afternoon tail** (within `61.8%–92.6%` occupied-hour energy) using **calibrated, non-cheating statistical occupancy survival modeling**.
2. **#2 Target:** **Occupied-hour (`06:00–19:00`) continuous heating/cooling trajectory** via **multi-step 2R2C MPC + online `COP`/`nb_kw`/slab identification** (plus `18:30–18:55` coast-down).
3. **#3 Target:** **End-of-day boiler tank (`17:30–20:55`, `780–1,638 MJ`) & night-flush fan power** (small `%`, clean low-risk polish).
- **Never re-attack:** occupied AHU PWM, mechanical TOU pre-cooling, high `T_hw = 348 K`, polar all-night freeze guard, or naive thermal-pulse zone tomography.

---

## 5. Strategic Supervision Roadmap (`Dec 21 19:00 UTC -> Jan 15 23:59 UTC`)

### 5.1 Exact 29-Hour Decision Tree (`Dec 21 19:00 UTC -> Dec 22 23:59 UTC`)

```text
Live: Detached GCE Stage 7A-R2 (V7_HASH=5d0a5de398e440c6, 70 eps, zero holdout)
  │
  ├─► Check cloud hygiene on sync: 0 active GCE VMs, 0 Colab sessions (1,776.96 CU intact)
  │
  ├─► [7A-R2 FAILS any D1–D7]
  │     └─► HARD STOP (NO 7A-R3! Zero threshold creep).
  │           Lock {Locked V3 59971136, Locked V2 59272988}.
  │           Start Round 2 Paper drafting + post-cutoff ablations immediately.
  │           (Sole exception: objective 1-line coding bug — NOT threshold tuning — fixable before Dec 22 06:00 UTC.)
  │
  └─► [7A-R2 PASSES ALL D1–D7 incl. macOS/GCE |wK_mac - wK_gce| <= 0.25 K]
        └─► Submit ONE Speed HPC Stage 7B array (81 tasks, <=29/32 CPUs, _cpu_cap.sh)
              (fresh_v7-24 single-touch k=1 + longitudinal-33, ~30–45 min)
              │
              ├─► [7B PASSES ALL 10 (F1a–F1d, G1–G6)]
              │     └─► Package isolated offline sub_v7_slotA_stable_physics_mpc.{py,ipynb}
              │         Verify 8,641-step Boiler + ASHP gateway parity (<10 ms/step)
              │         Submit ONCE -> Lock {V7 Slot A, Locked V3 59971136} -> Paper Track!
              │
              ├─► [7B FAILS with ANY Nyquist oscillation, osc_events > 0, >1 scenario new >5K, or wK > 7.5 K]
              │     └─► UNCONDITIONAL NO_V7_SUBMISSION -> Lock {V3 59971136, V2 59272988} -> Paper Track!
              │
              └─► [7B FAILS ONLY G4/F1b with 0 oscillations, 57/57 wins, <=5 steps @ 5.1 K on 1/57 Arctic ep]
                    └─► Log official "PRE-REG GATE: FAIL (NO_V7_SUBMISSION)" on board & paper.
                        Present owner explicit binary choice:
                        (A) Strict zero-waiver {V3, V2}, OR
                        (B) Transparently disclosed owner portfolio override {V7, V3} (NEVER silent waiver).
```

### 5.2 Prize-Winning Round 2 OpenReview Paper Framing (`Dec 23 – Jan 14`, `$10,000`, 12 Slots)

~162 Round 1 papers are already out — mostly presenting single controllers and leaderboard scores. **Our edge is empirical control science, rigorous falsification, and methodology.**

- **Working Title:** *"When Accurate Physics Breaks Myopic Control: Closed-Loop Stability, Parity-Driven Falsification, and Zero-Leakage Validation in Smart Buildings"*
- **5-Act Narrative:**
  1. **Exact-Parity Energy Census & Myth Falsification:** `0.000000%` NMBE parity proving textbook HVAC levers (PWM, TOU pre-cool, naive tomography) fail in coupled 2R2C slab physics while `U_pre` drives `5.5%–32.4%` of regret.
  2. **Pure-Physics Leap (`V3 -> V6b`):** Clean-sheet joint dispatch + self-tuning per-AHU lead beating `OptSplitV4` on ASHP (`-7.0%`) and `NoFP` (`-4.6%`), winning `57/57` unseen episodes (`-6.02%` fresh).
  3. **Two Publishable Control Pathologies:** *Accuracy-Induced Tail Inversion* (`V4` `AreaTret -> FlowTret` knife-edge) and *Cross-Platform Period-4 Nyquist Limit Cycle* (`V6` $K_{\text{crit}} = 1.341$, single-ULP ARM64/x86_64 trigger, `V7` Schur-stable fix).
  4. **Benchmark Pathology & Post-`Dec 22` Frontier Ablations:** Non-convex `5.0–10.0 K` reward valley (`0.20 -> 0.00 / K` slope drop), unported V2/V3/V4 ablations (`EdgeDrain`, `EoD coast`, `L5`), and a legal calibrated occupancy-release frontier study (plus constructive, permission-checked responsible disclosure of `180 kW` ASHP billing and unseeded `RandomState(17321)` for NeurIPS 2027!).
  5. **Multi-Generation Zero-Leakage Validation Protocol:** SHA-locked single-touch fresh banks (`fresh_v5/v6/v7-24`), pre-registered kill gates, and full transparency on `NO_SUBMISSION` outcomes.
- **3 Highest-Impact Post-`Dec 22` Figures / Tables:**
  - **Figure 1 (*Three-Panel Control Pathology*):** (a) `V4` `room_57` knife-edge bang-bang shutoff (`AreaTret` vs `FlowTret`), (b) `V6b` Nyquist eigenvalue locus crossing the unit circle at $K_{\text{crit}}=1.341$ + macOS/Linux live `299.6 <-> 285.4 K` limit cycle, (c) `V7` Schur-stable convergence (`0 >5 K`).
  - **Figure 2 (*Energy Bottleneck, Falsification & Reward-Curve Atlas*):** Stacked `tier1_8` loss breakdown (`Occ E / U_pre / Comfort / Tail`), forest plot of falsified myths (`+0.1%..+98%`) vs verified physics levers (`-0.2%..-6.0%`) vs `OmniDep` oracle (`-3.7%..-7.8%`), paired with the `d ∈ [0, 12] K` actual-vs-linear reward-shortfall curve highlighting the `[5, 10] K` non-convex valley.
  - **Table 1 (*Multi-Generation Zero-Leakage Matrix + Post-`Dec 22` Ablations*):** `V1 -> V7` + `OptSplitV4` (`_RelOff` & Full) across `dev_29`, `nofp_6`, `ASHP`, `fresh_v5/v6/v7-24`, `pooled-33`, `>5 K` count, `wK`, `osc_events`, `pol_ms`, plus post-cutoff single-factor ablations (`+EdgeDrain`, `+EoD coast`, `+L5`, `+Calibrated OccRelease`).

---

## 6. Top 3 Strategic or Technical Blind Spots Across the Entire Project

1. **Blind Spot #1 — Unexplained `2.4–3.4 pp` Local-to-LB Transfer Gap (`OptSplitV4 0.00916` vs `V6b ~0.00945`):**
   - `V6b` ties `OptSplitV4` on `dev_29` (`0.012295` vs `0.012293`) and beats it decisively on `ASHP` (`-7.0%`) and `NoFP` (`-4.6%`), yet `OptSplitV4` claims `-8.4%` vs `V3` on Kaggle LB while our `dev_29`/`tune_15` benchmarks show only `-5.1%..-5.6%`. We never tested `OptSplitV4` on a difficulty-matched fresh bank (`V3` jumped `+43%` harder from `pooled-33 0.00699` to LB `0.01000`).
   - **Concrete Fix (post-`Dec 22`, read-only paper study):** Run `V3`, `V6b`, `V7`, `OptSplitV4`, and `OptSplitV4_RelOff` together across `dev_29` + one unified difficulty-matched synthetic bank stratified by climate, load, and occupancy schedule to close the transfer-gap mystery quantitatively.
2. **Blind Spot #2 — Infinite-Shadow-Price `0.000% > 5 K` Gate & 6th-Touch Reuse of `pooled-33`:**
   - Gating on `0.000% > 5 K` treats a non-convex slope drop (`5.0–10.0 K`, strictly *cheaper* than linear!) identically to an unbounded instability, while V3 itself fails `>5 K` on `fresh_v5/v6`. Reusing `conf-15 + audit-18` for a 6th time amplifies single-scenario veto bias (`building_train_1/fairbanks_1`).
   - **Concrete Fix:** Replace `0.000% > 5 K` in the paper's evaluation standard with a two-part gate — **(i) Stability Certificate** (`|\lambda| < 1`, `0` persistent limit cycles, `wK <= 7.5 K`) and **(ii) Score & Tail** (MAE + total `>5 K` <= anchor + CVaR-5%) — and formally retire `pooled-33` to "longitudinal regression only."
3. **Blind Spot #3 — Late `7A-R2` Micro-Threshold Creep & Premature Abandonment of Legal Statistical Occupancy:**
   - Three pre-holdout amendments on `Dec 21` (`13:12 -> 18:08 -> 18:32 UTC`) introduced 5 hard thresholds (`263.15 K`, `14 K`, `268.15 K`, `3.0 K`, `1.5 K`) tuned largely around `v2_ashp_fairbanks` — watch `fbx_oct06_snap` (`-5..-10 °C` mild-to-freeze!) closely during Stage 7B! Meanwhile, after thermal-pulse tomography (`R7/R7b`) failed, we abandoned *all* statistical occupancy release, leaving the **single largest legal lever (`-0.8%..-2.5%` mean, `-3%..-5%` mild)** completely untouched while spending V4/V5/V7 on `0.1%–0.5%` cold-tail mechanics.
   - **Concrete Fix:** Freeze `7A-R2` with zero further tweaks (`NO 7A-R3`); post-`Dec 22`, add a clean, legal Poisson-binomial occupancy-release ablation on top of `V7` (never using `RandomState(17321)`) to chart the true **Physics + Statistical Occupancy** Pareto frontier for the Round 2 paper.

---

## Mandatory Speed HPC Rules & Detached Cloud Compute Compliance (Verified for Any Follow-Up `7B`)

- **Audit Compliance Confirmed:** Zero compute executed on Speed login nodes, zero SSH/SLURM/GCE/Colab sessions launched, zero files mutated outside this review artifact, and zero holdout trajectories accessed.
- **Required Guardrails for Any Subsequent `Stage 7B` Execution:**
  - **STRICT ZERO COMPUTE on login nodes (`speed-submit*`, 2026-11-19 AITS rule):** Only `sbatch -p ps -t 7-00:00:00`, `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, single-file reads.
  - **Shared Account Quotas:** Check `squeue -u $USER -t R,PD` first and enforce `<= 32` total CPUs (`scripts/speed/_cpu_cap.sh`, `--array=...%CAP` or `--dependency=afterok`), `<= 4` total GPUs, `sb_`-prefixed `-J`, `umask 077`; defer locally (`--workers 6..8`) if full.
  - **`tcsh` & Compute-Node Hygiene:** Never run bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."`; pin `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, request explicit `--mem`, stage temps in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, monitor with one watcher ending on terminal `sacct`.
  - **Detached Cloud Policy (GCE):** Confirm `sb-v7-stage7a-r2` self-deletes cleanly (`0` active VMs, `0` Colab sessions, `1,776.96 CU` preserved); any detached run uses `c2d-highcpu-32`, `--no-address` + Cloud NAT, zero-holdout tar exclusion, GCS checkpoints, and `EXIT` + 3h watchdog self-delete.
  - **Code Workflow:** Sync verified artifacts locally and package isolated offline Kaggle notebooks (`internet=False`, `<= 9 h`, target `< 2 h`, `< 10 ms/step`).
