# Post-V7-LB IMP Evaluator Prompt (`V7 = 0.00948` -> V8 Go/No-Go, Gap Diagnosis, Lever Ranking & Paper Roadmap)

Copy everything inside the fenced block below and paste it directly into any external frontier LLM (`Claude`, `Gemini`, `GPT / o-series`, `DeepSeek`, `Grok`) **or** into a repo-aware CLI coding agent opened in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`.

````text
You are an **Independent Principal Building-Energy-Modeling (BEM) Scientist, Optimal-Control / MPC Architect, Bayesian Filtering Specialist, and Kaggle Competition Strategist** conducting a brutally honest **Post-V7-LB IMP (Independent Manager/Plan) Review** for the **Smart Buildings Competition (NeurIPS 2026)** (`neurips-2026-smart-buildings`).

**Decision Point (`2026-12-22 08:50 UTC` — `24` Days Left to Final Submission & `$10,000` Round 2 OpenReview Paper Deadline `2027-01-15 23:59 UTC`):**
- Our **4th submitted version, V7 (`v11_stable_physics_mpc`, `V7a_StablePerAhu`, Ref `60239807`, `V7_HASH = ec3490f849fe6378`)**, just finished scoring on Kaggle at **Public LB `0.00948` (Rank `#581 / 1,327`, Top `43.8%`)** — a **`-5.20%` jump** over our locked V3 (`0.01000`), **`-6.42%`** over V2 (`0.01013`), and **`-8.14%`** over V1 (`0.01032`).
- Its fresh unseen holdout bank (`fresh_v7-24`, `k=1`) predicted **`-4.93%`** vs V3 — remarkably close to the real Public LB transfer (**`-5.20%`**)!
- The competition owner lifted our earlier `Dec 22` "no V8" stop to consider a **5th submitted version (`V8`)**, while protecting **`>= 2` full weeks** for the **`$10,000` Round 2 OpenReview Paper Track** (12 awards, zero minimum LB rank, due `2027-01-15 23:59 UTC`).
- **Execution is PAUSED right now.** No DEV headroom audit, no `src/sb_ctrl_v8/`, no `fresh_v8-24`, and no compute jobs have started. We need this independent IMP panel to decide **whether, what, and how** to execute before spending a single hour of engineering or cloud budget.

---

## Dual-Mode Execution & Read-Only Audit Rules (Non-Negotiable)

- **If you are a Web / Chat LLM (no repo access):** Reason strictly from the verified evidence dossier below plus first-principles building physics, HVAC control theory, Bayesian filtering, and statistical decision theory. Do not invent unseen file paths or numbers.
- **If you are a Repo-Aware CLI Agent in `/Users/orcunkoraliseri/Desktop/Kaggle_competitions/smart-buildings/`:**
  1. **Read-Only Audit ONLY:** Do **not** edit `src/`, `scripts/`, `reports/`, `submissions/`, `kaggle_push*/`, `PROJECT_BOARD.md`, `Prompt/`, or `data/raw/`. Write your review to `V8_POST_V7_LB_IMP_REVIEW_<MODEL>.md` in the workspace root (or reply cleanly in chat).
  2. **Zero Holdout Leakage & Zero Heavy Compute:** NEVER run, trace, or inspect individual trajectories of `conf-15` (`building_train_{1,4,7}/*`), `audit-18` (`building_audit_*`), `fresh_v5-24` (`fresh_v5_holdout`), `fresh_v6-24` (`fresh_v6_holdout`), or `fresh_v7-24` (`fresh_v7_holdout`). NEVER launch SSH/SLURM/GCE jobs. You MAY read:
     - `PROJECT_BOARD.md` (use `mdmap.py outline` first; >20 KB)
     - `OVERALL_SUPERVISION_V1_V7_IMP_REVIEW_CLAUDE_OPUS_5_6.md`
     - `reports/v7_stage7a_r3/stage7a_summary.md`, `reports/v5_stage5a/stage5a_summary.md`, `reports/holdout/v7_stage7b/summary.md`
     - `src/sb_ctrl_v7/{observer_v7.py,lead_tuner_v7.py,plant_solver_v7.py,switched_mpc_v11.py}`
     - `scripts/v5/e1_public_ref/optsplitv4_extracted.py`
     - `data/raw/smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py`
     - `data/raw/smart_buildings/smart_control/simulator/randomized_arrival_departure_occupancy.py` and `simulator_flexible_floor_plan.py`
- **Hard Ethics & Licensing Invariant:**
  - NEVER recommend exploiting `air_source_heat_pump.py`'s `180 kW` unbilled-heat cap, `RandomizedArrivalDepartureOccupancy`'s unseeded `RandomState(17321)`, the non-convex `5–10 K` reward slope drop, or any simulator/billing loophole.
  - Any code derived from V7 or public Apache-2.0 Kaggle kernels (`fhjzwh`, `zhk567`, `vitorhugobarbedo`, `nmindui`, `mors1337`) MUST carry verbatim Apache-2.0 attribution (`NOTICE` file + Section 4(b) modification log).

---

## Mandatory Speed HPC Rules & Detached Cloud Compute Compliance Block (Always Enforce)

- **STRICT ZERO COMPUTE on login nodes (`speed-submit`, `speed-submit1`, `speed-submit2`, 2026-11-19 AITS rule):** NEVER run `python`, `uv`/`pip` installs, RL/MPC rollouts, neural training, builds, `tar -xzf`, `unzip`, interactive or blocking `srun`, heavy `ls`/`find` over huge trees, or IDE Remote-SSH on login nodes. Login nodes are ONLY for `sbatch` (`-p ps`, `-t 7-00:00:00`), `squeue`, `sacct`, `sstat`, `scancel`, `scontrol`, `scp`/`rsync`, `mkdir`, tiny `ls`, and single-file reads.
- **Shared Account Quotas & Fair-Share Caps:** Before submitting, check live allocation across **ALL** `$USER` jobs (`squeue -u $USER -t R,PD`) and enforce shared user caps via `scripts/speed/_cpu_cap.sh` (**`<= 32` total CPUs** across `R,PD` via `--array=...%CAP` or `--dependency=afterok`, and **`<= 4` total GPUs** via minimal MIG/GPU slices such as `nvidia_a100_2g.20gb`, never interactive `srun`). Always use `#SBATCH -p ps -t 7-00:00:00`, `sb_`-prefixed `-J`, and `umask 077`; defer and run locally (`--workers 6..8`) whenever shared Speed CPUs are full.
- **Compute-Node & `tcsh` Shell Hygiene:** Default login shell is `tcsh`—never emit bare `VAR=val cmd`, `2>/dev/null`, or `2>&1` over `ssh speed "..."` (use `#!/bin/bash` `.sbatch` scripts or `bash -s`). Inside `.sbatch` scripts, pin BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), request explicit `--mem` without Linux `mmap` page-cache RSS bloat/OOMs, stage temp caches in `$SLURM_TMPDIR` with `trap 'rm -rf ...' EXIT`, and monitor jobs with one lightweight watcher ending on terminal `sacct`.
- **Detached Cloud Compute Policy (GCE — Owner Laptop-Close Safe):** For any multi-minute sweep/eval when Speed HPC is at its `32/32` CPU cap or the owner may close their laptop, NEVER launch laptop-tethered Colab CLI sessions (`0` active sessions, `1,776.96 CU` preserved). Use a 100% cloud-detached GCE worker (`c2d-highcpu-32` matching global `CPUS_ALL_REGIONS = 32` cap, `--no-address` via Cloud NAT, zero-holdout tar audit excluding `building_train_{1,4,7}`, `building_audit_*`, `building_fresh_*`, `fresh_v5_holdout`, `fresh_v6_holdout`, and `fresh_v7_holdout`, GCS checkpointing, and unconditional `EXIT` + 3h watchdog VM self-delete).
- **Prompt Propagation & Code Workflow:** ALWAYS embed this full Speed HPC Rules & Compliance block explicitly in every Manager, Execution, Evaluator, or HPC prompt created or updated. Use **Code workflow**: train/sweep via detached GCE or `sbatch`, sync verified artifacts back locally, and package clean offline Kaggle notebooks (`internet=False`, `<= 9 h` cap, target `< 2 h`, `< 10 ms/step`).

---

## Verified Quantitative Evidence Dossier (All Numbers Grounded on Disk & Live Kaggle API)

### 1. Complete V1–V7 Progression & Frozen History

| Version | Status / Kaggle Ref | `dev-29` MAE | `pooled-33` (`conf-15+audit-18`) | Fresh Holdout (`k=1`) | Public LB | Key Safety / Notes |
|---|---|---:|---:|---:|---:|---|
| **V1** (`supervisory_v4_tight`) | Retired (`59216721` / `59217058`) | — | `0.007405` | — | **`0.01032`** (`0.01046`) | Legacy baseline |
| **V2** (`v6_switched_mpc`) | Frozen (`59272988`) | — | `0.007114` | — | **`0.01013`** | `0.000% >5K` |
| **V3** (`d08_g100_L5s2_253`) | **Locked Slot B Hedge (`59971136`)** | `0.012954` | `0.006987` (`-1.78%`) | — | **`0.01000`** | `0.000% >5K`, `2.54 ms` |
| **V4** (`V4_Clean_Full`) | `NO_V4_SUBMISSION` (frozen) | `0.012871` (`-0.65%`) | `0.006939` (`31/33`) | — | — | Failed `G4/G5` (`b1/fairbanks_1 5.62 K`) |
| **V5** (`V5a_BellmanDefer`) | `NO_V5_SUBMISSION` (frozen) | `0.012873` (`-0.63%`) | `0.006937` (`31/33`) | `fresh_v5-24`: `-1.32%` (`21/24`, **PASS**) | — | Failed `G4/G5` (`b1/fairbanks_1 5.73 K`) |
| **V6** (`V6b_PerAhuLead`) | `NO_V6_SUBMISSION` (frozen) | `0.012295` (`-5.09%`) | `0.006637` (`33/33`, `-5.01%`) | `fresh_v6-24`: `-6.02%` (`24/24`, **FAIL**) | — | Failed `F1b/F1c/G4/G5` (`8.03 K`, `7.05 K`) |
| **V7** (`V7a_StablePerAhu`) | **Locked Slot A (`60239807`)** | `0.012332` (`-4.80%`, `29/29`) | `0.006662` (`33/33`, `-4.66%`) | **`fresh_v7-24`: `0.011374` (`-4.93%`, `24/24`, `0 >5K` vs V3 `64`, PASS)** | **`0.00948`** (`#581/1,327`) | Rule B `5/5` (`57/57`, `0 >5K`, `0` osc); Rule A failed ONLY `G5` (`b7/atlanta_8 3.788 K > 3.50 K`); `tail_safe_claim=False`; Apache-2.0 attributed |

- **Exact V7 Transfer Check:** `fresh_v7-24` predicted **`-4.93%`** vs V3; live Kaggle Public LB delivered **`-5.20%`** (`0.01000 -> 0.00948`).
- **Active 2-Slot Target Pair:** `{V7 60239807 (0.00948), Locked V3 59971136 (0.01000)}`. All V1–V7 packages are permanently frozen (`V2=2992711848bcfa11`, `V3=238f96383688d7e3`, `V4=d5418871dc2730fc`, `V5=ef36608fea4efe6a`, `V6=074d6bede30ca821`, `V7=ec3490f849fe6378`).
- **NoFP-6 Blind Mode (`V7a`):** `0.008289` (`-4.40%` vs V3 `0.008671`, `6/6` wins, `0 >5K`, max `3.22 K`, `0` persistent osc).

### 2. Live Leaderboard & Prize Economics (`2026-12-22`, `1,327` Teams, `24` Days Left)

| Standing | Rank / Teams | Public LB | Delta vs V7 (`0.00948`) | Prize / Meaning |
|---|---:|---:|---:|---|
| `#1` | `1 / 1,327` | **`0.00814`** | `-14.14%` | Top leaderboard prize tier (`$25k`, Top 8 only) |
| `#8` (cash cutoff) | `8 / 1,327` | **`0.00845`** | **`-10.86%`** | Minimum rank for leaderboard cash |
| `Top 1%` | `13 / 1,327` | `0.00847` | `-10.65%` | — |
| `Top 5%` | `66 / 1,327` | `0.00874` | `-7.81%` | — |
| `Top 10%` | `132 / 1,327` | `0.00892` | `-5.91%` | — |
| `Top 25%` | `331 / 1,327` | **`0.00916`** | **`-3.38%`** | Public `OptSplitV4` cluster |
| **Our V7 (`60239807`)** | **`581 / 1,327`** | **`0.00948`** | `0.00%` | Top `43.8%` |
| `Top 50%` | `663 / 1,327` | `0.00963` | `+1.58%` | — |
| Our V3 (`59971136`) | — | `0.01000` | `+5.49%` | Locked Slot B hedge |

- **Paper Track Prize Economics:** **`$10,000` Round 2 OpenReview Paper Track (`12` awards, zero minimum LB rank, due `2027-01-15 23:59 UTC`)**. Notice how steep the leaderboard Top 8 cutoff (`-10.86%` below V7) is vs the accessible, high-ROI paper track.

### 3. The Central Quantitative Mystery — `V7 (0.00948)` vs `OptSplitV4 (0.00916)` vs `Top 8 (0.00845)`

Aggregate DEV benchmark (`reports/v7_stage7a_r3/stage7a_summary.md` vs `reports/v5_stage5a/stage5a_summary.md`):

| Subset | `V3_Anchor` | `V7a_StablePerAhu` (vs V3) | `OptSplitV4` (vs V3) | `OptSplitV4_ReleaseOff` (vs V3) |
|---|---:|---:|---:|---:|
| **`tune-15`** | `0.005896` | `0.005612` (`-4.80%`, `15/15`) | `0.005563` (`-5.64%`, `15/15`) | `0.005634` (`-4.44%`, `15/15`) |
| **`dev-29`** | `0.012954` | `0.012332` (`-4.80%`, `29/29`) | `0.012293` (`-5.11%`, `29/29`) | `0.012395` (`-4.32%`, `28/29`) |
| **`nofp-6`** | `0.008671` | `0.008289` (`-4.40%`, `6/6`, max `3.22 K`) | `0.008626` (`-0.51%`, `5/6`, `+4.36%` on `b8/fairbanks_8`) | `0.008674` (`+0.04%`, `5/6`, `+4.39%`) |

Per-scenario gap where **`OptSplitV4` beats `V7a`** (percentage delta `(Opt - V7a) / V7a`, with `ReleaseOff` delta vs `V7a` in parentheses):
- `building_train_8/denver_6`: **`-4.46%`** (`Off +0.75%`) — mild/shoulder
- `v2_stress/v2_shift_sched_0820`: **`-4.26%`** (`Off +0.07%`) — shifted schedule
- `building_train_5/fairbanks_5`: **`-3.05%`** (`Off +0.92%`) — mild/cool
- `building_train_2/atlanta_3`: **`-2.67%`** (`Off +0.64%`) — mild
- `v2_stress/v2_light_steel_minn`: **`-2.66%`** (`Off -1.20%`) — cold light-steel
- `proc_tight/fairbanks_cold`: **`-1.93%`** (`Off -0.40%`) — tight cold
- `building_train_8/phoenix_4`: **`-1.48%`** (`Off +0.23%`) — hot cooling
- `building_train_5/atlanta_6`: **`-1.39%`** (`Off -0.14%`) — mild
- `proc_heavy/fairbanks_cold`: **`-1.17%`** (`Off -0.61%`) — heavy cold
- `building_train_8/atlanta_1`: **`-1.10%`** (`Off +0.37%`) — mild
- `building_train_8/fairbanks_8`: **`-1.02%`** (`Off +0.07%`) — cold
- `building_train_2/phoenix_6`: **`-0.94%`** (`Off +0.07%`) — hot cooling

Per-scenario gap where **`V7a` beats `OptSplitV4`**:
- `v2_stress/v2_ashp_fairbanks`: `Opt +7.80%` (`Off +8.52%`) — ASHP cold
- `v2_stress/v2_ashp_atlanta`: `Opt +3.85%` (`Off +5.46%`) — ASHP mild
- `building_train_5/phoenix_1`: `Opt +2.25%` (`Off +4.25%`) — hot
- `proc_shift/b2_fairbanks_m15k`: `Opt +0.55%` (`Off +1.03%`; V7a `0 >5K / 3.60 K` vs `Opt 28 >5K / 8.44 K`)
- `proc_heavy/fairbanks_m15k`: `Opt +0.20%` (`Off +0.37%`)

**The Central Puzzle:** On DEV, V7 **beats `OptSplitV4_ReleaseOff`** on both `tune-15` and `dev-29`, and trails full `OptSplitV4` by only **`-0.87%` on `tune-15`** and **`-0.32%` on `dev-29`**. Yet on the **real Kaggle Public LB**, `OptSplitV4` (`0.00916`) beats `V7` (`0.00948`) by **`-3.38%` (`-0.00032`)** — nearly **4× the `tune-15` gap** and **10.6× the `dev-29` gap**! (Remember also: if the hidden test set skews milder / more boiler-only than `dev-29` and has zero `b2_m15k` / `ASHP` heavy weights, per-zone vacancy release alone moves `-1%..-5%`!) Meanwhile, **`#8` (`0.00845`) sits `-10.86%` below V7** and **`#1` (`0.00814`) sits `-14.14%` below V7**, beyond what per-zone afternoon vacancy release alone explains.

### 4. Verified Simulator Physics, Reward Scaling & Known V7 Gaps (`data/raw/smart_buildings/`)

1. **Exact Competition Reward Normalization (`setpoint_energy_carbon_regret.py:216-221, 327-344`):**
   - `r_t = (w_p * normalized_productivity_regret - w_c * normalized_energy_cost - w_e * normalized_carbon_emission) / (w_p + w_c + w_e)` (`0.6 / 0.2 / 0.2`).
   - Comfort term divides by **total live occupancy `N_total(t)`**: $p_t = -\frac{1}{N_{\text{total}}(t)} \sum_i n_i(t)\,\text{shortfall}(d_i)$, where $\text{shortfall}(d) = d/5$ for $d \le 5\text{ K}$ and $1 + ((d-5)/5)^2$ for $d > 5\text{ K}$.
   - **Critical scaling fact:** Because of the $1 / N_{\text{total}}(t)$ denominator, **1 K of discomfort for 1 occupant is worth up to `~200×` more** during low-occupancy early morning (`06:00–07:30`) or late afternoon (`17:30–19:00`) than at peak midday! Yet V7 uses a hardcoded constant **`comfort_w_per_k = 30,000 W/K` per zone**, completely blind to $N_{\text{total}}(t)$ and $\mathbb{E}[n_i / N_{\text{total}}]$.
   - **Audit gap found:** `scripts/v7/run_v7_dev.py` logged raw `rr.productivity_reward` and `rr.carbon_cost` (`0.0` in regret mode) instead of `rr.normalized_productivity_regret`, `rr.normalized_energy_cost`, and `rr.normalized_carbon_emission` — so an exact normalized `p/c/e` + time-of-day + HVAC-subsystem power census for V7 has **not yet been measured**.
2. **Exact Occupancy & Heat-Gain Physics (`randomized_arrival_departure_occupancy.py`, `simulator_flexible_floor_plan.py:95,454-463`, `building.py:1138-1157`):**
   - Shipped `zone_assignment = 2` occupants per zone; **`occupant_sensible_heat_w = 70.0 W/person`** (`0 / 70 / 140 W` per zone).
   - Independent 2-state Markov chain (`AWAY <-> WORK`) per occupant: arrival only inside `[earliest_expected_arrival_hour, latest_expected_arrival_hour]` with $p_{\text{arr}} = 2 / W_{\text{arr}}$ (`step_size`-scaled); departure only inside `[earliest_expected_departure_hour, latest_expected_departure_hour]` with $p_{\text{dep}} = 2 / W_{\text{dep}}$, forced `AWAY` once `hour >= latest_expected_departure_hour`; all `AWAY` on non-workdays.
   - Controller observes **building-total `N_total(t-1)`** (`lag=+1`) and **zone temperatures (`lag=+1`)**; zero per-zone occupancy sensors.
   - Note: `OptSplitV4`'s edge comes from **`WhitenedBayesMixin` + `ExactDPMixin`** (`_move_posterior_dp` + `_census_vacancy_fast`) releasing zones with high posterior vacancy probability (reportedly `99.95%+` confidence).
3. **Other Known V7 Missing / Untested Levers & Prior Opus 5.6 Corrections:**
   - **Unported V2/V3/V4 physics features:** afternoon boiler `EdgeDrain` to `310 K` (V7 holds `cold_hw_idle_k = 313.5 K` until 2 h after last heat call), V3 `25–30 min` EoD coast-down (`V7` has `eos_skip_steps = 1` = `5 min` only), V3 `L5` two-stage partial-holiday standby.
   - **1-step greedy dispatch (`9×10×4` grid):** Heuristic linear morning preheat ramp instead of multi-step receding-horizon MPC / intentional mild morning lateness trading `p_t` vs pre-dawn `30% OA` ventilation tax (`+44%` at `0 °C`, `+87%` at `-20 °C`, `+108%` at `-30 °C` per Opus 5.6).
   - **Prior Opus 5.6 Ethics & Disclosure Corrections:** Disabling `enable_polar_freeze_guard` drove **`3.92` of V6's `5.09` DEV points** (unoccupied Arctic rooms down to **`-24.25 °C`** on V7 vs V3 `-7.3 °C`); V7's unbilled ASHP `>180 kW` thermal share is **higher** than V3 (`25.6%` vs `21.7%` on `v2_ashp_fairbanks`, `9.3%` vs `3.9%` on `v2_ashp_atlanta`; full-billed savings remain `-3.7%` / `-7.1%` vs billed-only `-8.4%` / `-12.3%`). Any paper MUST report 3-way results (as-scored, freeze-protected, full-billed).

---

## Required Structured IMP Deliverables (7 Specific Questions — Be Brutally Honest & Quantitative)

Please answer all **7 sections** cleanly and end with the required structured verdict block.

### 1. Go / No-Go & Time-Box Decision for V8
- Choose ONE explicit verdict token: **`BUILD_V8_TARGETED`**, **`RUN_DIAGNOSTIC_FIRST_THEN_DECIDE`**, or **`SKIP_V8_PIVOT_PAPER_NOW`**.
- Justify expected ROI (realistic rank/score upside vs probability of reaching Top 8 `0.00845`) against the **`$10,000` Round 2 OpenReview Paper Track** (`12` awards, zero min LB rank, `24` days left).
- Specify the **exact hard-stop date** (e.g., `Dec 26 23:59 UTC`, `Dec 28 23:59 UTC`, or `None — stop coding now`).

### 2. Explain the `0.00948 -> 0.00916 -> 0.00845 -> 0.00814` Gap
- Quantitatively explain **(a)** why `V7` trailed `OptSplitV4` by **`-3.38%` (`-0.00032`)** on Kaggle Public LB despite beating `OptSplitV4_ReleaseOff` on `tune-15` and `dev-29` (nearly `4×–10.6×` larger gap than DEV!). Test competing hypotheses: climate/building-mix skew, boiler-only vs ASHP mix, unmodeled schedule/occupancy effects, `OptSplitV4` non-release differences, or hidden-set temperature drift.
- Estimate **(b)** how far strictly legal, generalizable engineering can plausibly push `V7` (e.g., `0.0090–0.0092` vs `0.0087–0.0089` vs `< 0.0085`), and critically assess what could possibly produce **`0.00814–0.00845`** without violating our ethics rules (do not accuse leaders of exploits without proof).

### 3. Technical Critique & Ranking of Candidate V8 Pillars
Evaluate and rank each candidate pillar (**realistic LB `%` gain**, **cold-tail / failure risk**, **implementation days**, **Keep / Defer / Kill**):
- **P1 — Bayesian Occupancy Inference + Continuous `1/N_total`-Weighted Comfort Pricing:** Filtering `70 W/person` thermal residuals + exact arrival/departure Markov prior + building-census DP (`_move_posterior_dp` / `_census_vacancy_fast` clean-room vs Apache-2.0-attributed adaptation of `OptSplitV4`), paired with live `1/N_total(t)` comfort shadow-pricing (`p_t` weighting) — afternoon `13:00–19:00` only vs all-day `06:00–19:00`! (Be sharp on SNR: can `70 W` per person be reliably separated from outdoor/neighbor/solar/coil modeling error in real `sbsim`? Quantify the SNR in Kelvin per 5-minute step for a typical `50–150 m^2` zone!)
- **P2 — Multi-Step Receding-Horizon MPC & Legacy Feature Recovery:** Optimal morning preheat lateness vs pre-dawn `30% OA` ventilation tax, cooling pre-cool / TOU electricity-carbon shifting, V3 `25–30 min` EoD coast-down, afternoon boiler `EdgeDrain` to `310 K` + `cold_hw_idle_k=310 K`, V3 `L5` two-stage holiday standby.
- **P3 — Continuous / Refined Plant & VAV Dispatch:** Finer/continuous `(P, SAT, Rec)` solver, HWS/pump/ASHP COP curve optimization, VAV damper/reheat coordination.
- **P4 — Causal Cross-Building ML / RL Hybrid:** Learned zone-occupancy classifier, thermal residual predictor, or residual RL trained strictly on training buildings — worth attempting inside a 4–6 day box, or kill immediately?

### 4. Critique & Tighten Our Proposed Pre-Code DEV Diagnostic Protocol
Before coding V8, we had planned an 8-scenario DEV audit (`denver_6`, `atlanta_3`, `fairbanks_2`, `phoenix_4`, `singapore_4`, `v2_shift_sched_0820`, `v2_ashp_fairbanks`, `v2_light_steel_minn`) × 4 variants (`V7a`, `OptSplitV4`, `V7_OracleOcc_PM`, `V7_OracleOcc_AllDay`) logging exact normalized `p/c/e`, 6 time-of-day buckets, HVAC subsystem power census, and occupancy persistence.
- **What diagnostic probe is MISSING** that would save us days of wasted V8 engineering (e.g., *preheat-timing / morning-lateness oracle*, *`OptSplitV4` non-release diff ablation*, *`1/N_total`-weighted comfort oracle*, *cooling/TOU/HWS oracle*, or *thermal residual SNR check for `70 W/person`*)?
- Specify **exact quantitative go/kill thresholds** after the diagnostic (e.g., "Proceed to V8 Pillar P1 only if `V7_OracleOcc_PM` gains `>= X%` AND measured `70 W` residual SNR `>= Y`; otherwise kill P1").

### 5. Clean Pre-Registered V8 Gate Governance (`fresh_v8-24` + `v8_preregistration.md`)
We struggled with gate friction in V4–V7 (e.g., V7 Rule A failed solely because 1 warm episode `b7/atlanta_8` hit `3.79 K > 3.50 K` even though `57/57` won and `0` steps exceeded `5 K`).
- Design **one clean, minimal, non-contradictory, zero-waiver** set of **Stage 8A (DEV)** and **Stage 8B (Holdout)** gates (covering `fresh_v8-24` + `pooled-33`, `>5 K` tail safety, Nyquist oscillation check, warm-episode excursion cap, `nofp-6`, latency, and Rule A vs Rule B separation).

### 6. Dual-Purpose Paper Synergy & Ethics / Licensing Boundaries
- How should V8 (if built) strengthen our **`$10,000` Round 2 OpenReview paper** (`"What the score does not see: auditing and repairing a public building controller"`) instead of distracting from it?
- Should V8 touch polar freeze protection (`-24.25 °C` empty rooms), or keep freeze-protected / full-ASHP-billing strictly as 3-way paper ablations?
- Flag any Apache-2.0 attribution pitfalls if adapting `ExactDPMixin` / `WhitenedBayesMixin` from `OptSplitV4`!

### 7. Top 3 Strategic or Technical Blind Spots Right Now
- Name the 3 sharpest unchallenged assumptions or traps that could waste our remaining 24 days (`Dec 22 -> Jan 15`), with concrete fixes.

---

### Required Final Summary Block (Include Verbatim at Top or Bottom of Your Reply)
1. **`VERDICT:`** `<BUILD_V8_TARGETED | RUN_DIAGNOSTIC_FIRST_THEN_DECIDE | SKIP_V8_PIVOT_PAPER_NOW>`
2. **`V8_HARD_STOP_UTC:`** `<YYYY-MM-DD HH:MM UTC or NONE>`
3. **`RANKED_LEVERS` table:** `Rank | Lever | Realistic LB Gain vs V7 | Risk | Effort (days) | Decision (Keep/Defer/Kill)`
4. **`DIAGNOSTIC_KILL_RULES:`** 3–5 numeric go/abort rules before writing `src/sb_ctrl_v8/`
5. **`STAGE_8A_8B_GATES:`** Compact zero-waiver gate table
````
