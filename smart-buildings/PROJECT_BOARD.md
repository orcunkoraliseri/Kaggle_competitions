# Smart Buildings Competition — Project Board

**Competition:** Kaggle *Smart Buildings Competition (NeurIPS 2026)* (`neurips-2026-smart-buildings`)  
**Metric:** MAE vs `0.0` of per-scenario mean rewards: $-\frac{1}{|S|}\sum_{s \in S} \bar{r}_s$, where $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0$ (**lower is better**)  
**Evaluation:** `30` unseen scenarios (`6` unseen buildings × `5` unseen weather stations) × `8,640` 5-min steps (`259,200` total steps) · Offline Kaggle Notebook `<= 9h` (`internet=False`) · max `5 submissions/day` · select up to `2 final submissions`  
**Current Phase:** Phase 3 **IN PROGRESS** (Phase 3C-2 `tune_fast` sweep complete; entering Phase 3D planning)

---

## Gated Lifecycle Status

| Phase | Gate | Status | Key Artifact(s) |
| :---: | :--- | :---: | :--- |
| **0** | Charter, Physics Audit, EDA & Gateway Smoke | **DONE** | [`COMPETITION_BRIEF.md`](COMPETITION_BRIEF.md), [`scripts/eda.py`](scripts/eda.py), [`reports/eda_summary.json`](reports/eda_summary.json), [`reports/eda_summary.txt`](reports/eda_summary.txt), [`scripts/smoke_gateway.py`](scripts/smoke_gateway.py), [`reports/smoke_phase0/smoke_report.json`](reports/smoke_phase0/smoke_report.json) |
| **1** | Architecture & Cross-Building Validation Plan | **DONE** | [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) |
| **2** | Adversarial Plan Review Gate | **DONE** | [`IMP_REVIEW.md`](IMP_REVIEW.md) (`4 BLOCKERs + 5 MAJORs + 2 MINORs` all resolved) |
| **3** | Clean Baselines, Kaggle Smoke & Validated Iteration | **IN PROGRESS** | `src/sb_ctrl/`, `reports/folds.csv`, `reports/experiment_log.csv` |
| **4** | Policy Portfolio, Stress Testing & Selection | **PENDING** | `reports/submission_decision.md` |
| **5** | Independent Pre-Submission Audit | **PENDING** | `PRE_SUBMISSION_EVAL_PROMPT.md`, `PRE_SUBMISSION_REVIEW.md` |
| **6** | Packaging, Submission & Post-Submission Lock | **PENDING** | `submissions/`, `Prompt/smart_buildings_prediction_prompt.md` |

---

## Verified Phase 0 Anchors

- **Environment & Namespace:** Python `3.12.13` (`.venv/` via `uv`), competition code isolated under [`src/sb_ctrl/`](src/sb_ctrl/__init__.py) to avoid shadowing `data/raw/smart_buildings`.
- **Gateway Smoke Test ([`scripts/smoke_gateway.py`](scripts/smoke_gateway.py)):** **PASS** on `evaluation_scenarios/building_train_1/atlanta_2` (`48` steps): schema `{"row_id": String, "reward": Float32}`, `gateway_reward = 0.0`, `direct_reward = 0.0`, `abs_diff = 0.0`, `gateway_wall_s = 6.273 s`.
- **Determinism & Reward Identity ([`scripts/eda.py`](scripts/eda.py)):** `abs(r1 - r2) == 0.0` (480 steps × 2), `max_identity_err = 4.77e-8` (and `< 1e-5` across all 55 full 8,640-step rollouts).
- **Track A (`pid_water`, all 30 training scenarios):**
  - **Overall MAE vs 0:** **`0.057872`** (`0.6*p = -0.035346`, `0.2*c = 0.012514`, `0.2*e = 0.010012`)
  - **Diagnostics:** `14.4%` energy spent unoccupied (`5,509.6 / 8,640` steps have zero occupants), `14.70%` occupied steps `> 5 K` out of band, `pol_ms = 0.306 ms/step` (`46.32 ms/step` single-core sim / `72.57 ms/step` 8-worker sim -> ~`3.3–5.2 h` across 259,200 steps).
- **Track B (6-policy × 5-station matrix, `building_train_8` & `building_train_7`):**
  - `pid_water`: `0.08181` · `fixed_setpoint`: `0.09693` · `pid`: `0.10018` · `bang_bang`: `0.26151` · `all_off`: `1.14920` · `transfer`: `1.14924`

---

## Phase 3 Benchmark Progression (Frozen CV: `tune` vs Anchor `pid_water`)

- **Frozen Split Anchors ([`reports/folds.csv`](reports/folds.csv)):** `pid_water` `tune_fast` MAE = `0.077772` (6 scenarios), `tune` MAE = `0.055122` (15 scenarios), `conf` = `0.060621` (15 scenarios, untouched until candidate confirmation), `audit` = 18 scenarios (locked).
- **`supervisory_v1` (`supervisory_v1_tfast`, `tune_fast`):** MAE = `0.104038` (`p=-0.053062`, `>5K=64.77%`) — **FAILED** vs `pid_water` due to 1-step zone sensor delay causing 4-step Nyquist oscillations on small zones.
- **`supervisory_v2` (2R2C delay-compensated exact-physics, `supervisory_v2_tfast`, `tune_fast`):** **MAE = `0.010348`** (`7.52x` better than `pid_water`; `p=-0.000546`, `>5K=0.016%`, `pol=0.668 ms/step`). Gateway 48-step parity: **PASS** (`abs_diff = 0.0`, `gateway_wall_s = 5.923 s`).
- **`supervisory_v2_tune` (15-scenario `tune` on Speed HPC):** **MAE = `0.006904`** (`8.0x` better than `pid_water` `0.055122`, **15/15 wins**, `p=-0.000614`, `c=0.003350`, `e=0.002940`, `>5K=0.0064%`, `unocc_energy_share=17.29%`, `proj_259200_h=6.10 h`).
- **`supervisory_v3` (`supervisory_v3_tfast`, `tune_fast`):** MAE = `0.010228` (`p=-0.001680`, `c=0.003926`, `e=0.004621`, `>5K=2.15%`, `worstK=9.36`, `unocc=11.55%`, `pol=0.634 ms/step`) — cut `c+e` by `12.8%` vs `v2_tfast`, but fixed short `0.65h` precond caused Fairbanks cold-start `>5K` excursions.
- **`mpc_pulse_v1` (`mpc_pulse_v1_tfast`, `tune_fast`):** MAE = `0.011384` (`p=-0.002391`, `c=0.004089`, `e=0.004904`, `>5K=0.69%`, `worstK=16.33`, `unocc=10.07%`, `pol=1.341 ms/step`) — unbounded 1-step future recovery skipped morning pre-heating before `06:00`.
- **`supervisory_v4` (`tune_fast` sweep on Speed HPC):**
  - **`supervisory_v4_tight_tfast`:** **MAE = `0.009435`** (`8.24x` better than `pid_water`, **best overall**; `p=-0.000271`, `c=0.004116`, `e=0.005047`, `>5K=0.12%`, `worstK=6.83`, `unocc=25.04%`, `worst_mae=0.022106`, `pol=1.174 ms/step`, `proj=4.35 h`).
  - **`supervisory_v4_econ_tfast`:** MAE = `0.009466` (`p=-0.000512`, `c=0.004044`, `e=0.004910`, `>5K=1.06%`, `worstK=8.38`, `unocc=24.06%`, `worst_mae=0.021840`, `pol=1.065 ms/step`).
  - **`supervisory_v4_base_tfast`:** MAE = `0.009600` (`p=-0.000342`, `c=0.004134`, `e=0.005125`, `>5K=0.08%`, `worstK=6.78`, `unocc=25.66%`, `worst_mae=0.022622`, `pol=1.159 ms/step`).
- **`mpc_pulse_v2` (`mpc_pulse_v2_tfast`, `tune_fast` on Speed HPC):** **MAE = `0.010124`** (`p=-0.000465`, `c=0.004296`, `e=0.005364`, **`>5K=0.00%`** across all 6 scenarios, **`worstK=1.95`**, `unocc=27.85%`, wins `singapore_7` `0.005508`, `pol=2.618 ms/step`, `proj=3.39 h`).

