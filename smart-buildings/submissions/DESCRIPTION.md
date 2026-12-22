# Smart Buildings Competition (`neurips-2026-smart-buildings`) — Final Submissions

**Locked `code_hash`:** `153a43253d69995a` · **Pre-Submission Audit:** `GO` ([`PRE_SUBMISSION_REVIEW.md`](../PRE_SUBMISSION_REVIEW.md)) · **Independent Final Audit:** `GO_UPLOAD` ([`CLAUDE_FINAL_AUDIT_REVIEW.md`](../CLAUDE_FINAL_AUDIT_REVIEW.md), `0` blockers)  
**Kaggle Settings Required:** Offline Notebook (`Internet = OFF`), CPU Notebook (`<= 9 h`), no external datasets required (all `sb_ctrl` source code is self-contained inside the notebook).

---

## Slot A (Primary): `sub_final_slotA_v4_tight.ipynb` (`.py`)

- **Policy:** `supervisory_v4_tight` (`policy_kwargs={}`)
- **Architecture:** Physics-exact 1-step delay-compensated supervisory controller with legacy fixed-beta (`0.08`) 2R2C observer, exact `308.15 K` VAV coil discharge saturation guard, exact electricity-breakeven economizer, dynamic deficit-driven pre-conditioning (`<= 2.5 h`), `14 K / 263.15 K` deep-cold freeze guard, causal occupancy zero-level self-calibration (`occupancy_normalization_constant` invariant across `{0, 125}`), and `warm_standby`.
- **Verified Benchmarks (MAE vs `0.0`, lower is better):**
  - `tune-15`: **`0.006347`** (`CVaR20=0.014626`, `>5K=0.05%`) vs `pid_water` `0.055122` (`8.68×` better)
  - `train_proc` (8 extreme): `0.025572` (**`CVaR20=0.045204`**, `>5K=0.71%`)
  - `conf-15` (held-out): **`0.008289`** (**`CVaR20=0.022769`**, `>5K=0.21%`, `15/15` wins vs `pid_water` `0.060621`)
  - `audit-18` (unseen procedural geometries in mild-to-cold climates, `minneapolis_1` mean `-8.6 °C`; deep-cold tail evidence comes from `conf`/`train_proc`): **`0.006668`** (**`CVaR20=0.015286`**, **`>5K=0.00%`**)
- **Runtime & Parity:** `K=12, V=120` active latency `1.15 ms/step`; full `8,641`-step parity on smallest building `b8/atlanta_1` (`abs_diff = 3.64e-11`, gateway `337.72 s` / standalone `338.15 s`, `b8`-scaled `2.814 h`); building-mix local 30-scenario estimate **`5.3–6.0 h`** (`4.68 h` audit-mix, policy `<= 3%` of step time; Kaggle hardware runtime calibrated in commit run).

## Slot B (Secondary Calibrated Hedge): `sub_final_slotB_v5_econp.ipynb` (`.py`)

- **Policy:** `supervisory_v5` with locked kwargs `{"comfort_margin_k": 0.14, "elec_weight_scale": 0.85, "gas_weight_scale": 0.90, "slab_rec_frac": 0.08, "max_cold_lead_h": 3.0, "vent_debt_weight": 0.50}`
- **Architecture:** Self-calibrating coupled energy-balance `tau`-bank (`{1.5, 2.5, 4, 6, 8} h`) + causal UA observer, `exact_combined_marginal_weights`, cold outdoor-air ventilation-debt costing (`O1`), pump power (`m5`), zero-lag ASHP detection (`m6`) (note: falsely latches on boiler buildings; already reflected in all logged Slot B scores and deferred post-competition), and capacity-aware recovery (`O3`).
- **Verified Benchmarks (MAE vs `0.0`, lower is better):**
  - `tune-15`: **`0.006346`** (#1 overall, `CVaR20=0.014669`, `>5K=0.07%`)
  - `train_proc` (8 extreme): **`0.025415`** (#1 overall, `6/8` wins vs Slot A)
  - `conf-15` (held-out): `0.008927` (`15/15` wins vs `pid_water`, lower energy `c+e=0.007674`, leads `b4`, `b7`, `5/6` `phoenix`/`singapore` — Slot A wins `b4/phoenix_8`; fails comfort in deep cold on `b1/fairbanks_1` with `30.9% >5K` vs `3.14%` for Slot A)
  - `audit-18` (unseen geometries in mild-to-cold climates): `0.006847` (**`>5K=0.00%`**, leads `heavy_masonry` `building_audit_1`, `4`-floor `building_audit_4`, `singapore_5`)
- **Runtime & Parity:** `K=12, V=120` active latency `1.76 ms/step`; full `8,641`-step parity on smallest building `b8/atlanta_1` (`abs_diff = 9.42e-11`, gateway `334.56 s` / standalone `337.24 s`, `b8`-scaled `2.788 h`); building-mix local 30-scenario estimate **`5.3–5.9 h`** (policy `<= 3%` of step time; Kaggle hardware runtime calibrated in commit run).

## Submission Record — SUBMITTED (2026-12-01, Kaggle CLI 2.2.5)

| Slot | Kaggle Notebook (private, CPU, `Internet = OFF`) | Version | Submission ref | Submitted (UTC) | Commit `atlanta_2` | Status | Public LB |
|---|---|---|---|---|---|---|---|
| A | `orcunkoraliseri/sb-final-slota-v4-tight` | v2 | `59216721` | 2026-12-01 17:30 | `712 s` (reward −0.00306) | COMPLETE | **`0.01032`** |
| B | `orcunkoraliseri/sb-final-slotb-v5-econp` | v1 | `59217058` | 2026-12-01 17:41 | `730 s` (reward −0.00314) | COMPLETE | **`0.01046`** |

- **Runtime:** Kaggle `atlanta_2` ≈ `1.1×` local (~`650 s`); hidden-set submit→scored elapsed ≈ `6.1–6.3 h` including queue time, inside the `9 h` cap.
- **Mount-path shim (uploaded copies only):** Kaggle mounts competition data at `/kaggle/input/competitions/neurips-2026-smart-buildings/`, not the notebooks' default `/kaggle/input/neurips-2026-smart-buildings/` (Slot A v1 failed with `FileNotFoundError`). The staged copies in `kaggle_push/slot{A,B}/` add one first cell that only sets `SB_COMPETITION_DATA_DIR`; policy code and the locked `submissions/sub_final_*` files are unchanged (`code_hash = 153a43253d69995a`).
- **Finals:** exactly 2 submissions exist, so both count as the final evaluations. Any further submission requires re-selecting the 2 finals in the Kaggle UI before `Jan 15, 2027` (`11:59 PM UTC`).
- **Re-submit command (if ever needed):** `kaggle competitions submit -c neurips-2026-smart-buildings -k <user>/<slug> -v <N> -f submission.parquet -m "<msg>"` (CLI 2.2.5 requires `-f`).


---

## Version 2 — Switched MPC Submission (`v6_switched_mpc`, `code_hash = 2992711848bcfa11`)

- **Submitted Slot A Bundle (`submissions/sub_v2_slotA_switched_mpc.{py,ipynb}`, copied byte-exact to `kaggle_push_v2/slotA/`):**
  - Policy: `v6_switched_mpc` (`policy_kwargs = {}`, git tag `v2-m4-slotA-2992711848bcfa11`).
  - `sub_v2_slotA_switched_mpc.py` SHA-256: `f553641e0d2b1541784cf815e8a112a2108e79e7aac19d731632d56f76555331`.
  - `sub_v2_slotA_switched_mpc.ipynb` SHA-256: `48f5d7b8176719f0559ed0f4c2000ec7982da5823eefae0dfd291844b65ab1d2` (`9` embedded `sb_ctrl` modules, `byte_exact_src_match: true`, `ipynb_bundle_exact: true`, `offline_ast_pass: true`).
  - No path shim required: `build_submission.py` Cell 2 probes `/kaggle/input/competitions/neurips-2026-smart-buildings` directly before `/kaggle/input/neurips-2026-smart-buildings`.
- **Gateway Parity & Kaggle Execution:**
  - `8,641`-step gateway parity (`reports/smoke_v2_slotA/parity_report.json` on `building_train_8/atlanta_1`): **`PASS`** (`gateway_reward = -0.0042901658`, `direct_reward = -0.0042901657`, `abs_diff = 1.78e-10`, identical SHA-256 `action_hash = 665f8f9c245fc7b48edd104978710f500e3cce5f2ffa7ae254be1a24d660a09e`).
  - Kaggle commit run (`building_train_1/atlanta_2`): **`748 s`**, total reward `-25.30285673126673` (`mean = -0.0029`, matching local `-0.0029285`).
- **One-Shot Holdout Confirmation (`reports/v2_phase2e_prereg_eval.json`, zero post-hoc edits):**
  - `conf-15`: MAE **`0.008051`** (**`-2.88%`** vs V1 `0.008289`), `13 / 15` wins vs V1, `CVaR20 = 0.022039`, `>5K = 0.00%` (down from `0.21%`; `building_train_1/fairbanks_1` `>5K = 0.00%` vs `3.14%`), `worstK = 4.91 K` (down from `7.27 K`).
  - `audit-18`: MAE **`0.006333`** (**`-5.02%`** vs V1 `0.006668`), `17 / 18` wins vs V1, `CVaR20 = 0.014142`, `>5K = 0.00%`, `worstK = 2.42 K`.
  - Pre-registered promotion verdict: **`PROMOTE: true`**.
- **Slot B Decision (`reports/v2_slotB_prereg_eval.json`):** **`NO_GO:KEEP_V1_SLOTB`** — all three gentle warm-up kwargs candidates (`S1`, `S2`, `S3`) failed pre-registered comfort/06–09 gates. Locked V1 Slot A (`orcunkoraliseri/sb-final-slota-v4-tight` v2, ref `59216721`, Public LB `0.01032`) stays as the second final backup without re-submission.
- **Kaggle Submission Record (CLI 2.2.5, 2026-12-02 / Scored 2026-12-03):**
  - **V2 Slot A:** kernel `orcunkoraliseri/sb-v2-slota-switched-mpc` v1, competition submission ref **`59272988`** (`2026-12-02 22:18:48 UTC`), status `SubmissionStatus.COMPLETE`, Public LB **`0.01013`** (improves on V1 Slot A `0.01032` and V1 Slot B `0.01046`).

---

## Version 3 — Graph Switched MPC Submission (`v7_graph_switched_mpc`, `code_hash = 238f96383688d7e3`)

- **Submitted Slot A Bundle:** `submissions/sub_v3_slotA_graph_switched_mpc.{py,ipynb}` / `kaggle_push_v3/slotA/` (`bundle_hash = 4e041317503beaa1`, `d08_g100_L5s2_253`).
- **One-Shot Holdout (`reports/holdout/v3_stage3e/summary.md`):** `conf-15 = 0.007911` (`-1.74%`), `audit-18 = 0.006218` (`-1.82%`), `pooled-33 = 0.006987` (`-1.78%`, `0.000% >5K`, `max_wk = 4.56 K`).
- **Kaggle Submission Record (`2026-12-16 14:56:08 UTC`):** kernel `orcunkoraliseri/sb-v3-slota-v7-mpc`, competition submission ref **`59971136`**, `SubmissionStatus.COMPLETE`, Public LB **`0.01000`** (retained as our locked Slot B hedge beside V7).

---

## Version 7 — Stable Pure-Physics Switched MPC (`v11_stable_physics_mpc`, `V7_HASH = ec3490f849fe6378`)

- **Submitted Slot A Bundle (`submissions/sub_v7_slotA_stable_physics_mpc.{py,ipynb}`, copied byte-exact to `kaggle_push_v7/slotA/`):**
  - Config: `V7a_StablePerAhu` (`V7_HASH = ec3490f849fe6378`, `bundle_hash = 4d400a18c5263a71`, `ipynb_sha256 = a9a5122055157882`, `10` AST-audited zero-simulator-import modules).
  - **Apache-2.0 Attribution:** Verbatim `NOTICE_V7_APACHE_2_0.txt` (`notice_sha256 = 5118d5af21004de0`) embedded in Cell 0 Markdown, `.py` docstring, and extracted bundle, crediting all 5 upstream Apache-2.0 public Kaggle notebooks (`fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916`, `zhk567/smart-buildings-fused-heat-balance-controller`, `vitorhugobarbedo/round-2-v9`, `nmindui/smartbuildingbynmindui`, `mors1337/sb26-stop-heating`) with Section 4(b) modification summary.
- **Full `8,641`-Step Boiler + ASHP Gateway Parity (`reports/smoke_v7_gateway/v7_gateway_parity_report.json`):** **`PASS`** (`2` fresh `SubmissionPolicy` instantiations, `action_hash_exact_match = true`, `abs_diff_sub_vs_gw = 0.0`, Boiler `building_train_2/fairbanks_2 = -0.009862` at `3.014 ms/step`, ASHP `v2_stress/v2_ashp_atlanta = -0.002348` at `1.518 ms/step`, `gateway_wall_s = 968.47 s`).
- **One-Shot Dual Holdout (`reports/holdout/v7_stage7b/summary.md`, Pre-Holdout Commit `417cb0c`):**
  - Verdict: **`PROMOTE_V7_SLOT_A_RULE_B`** (`tail_safe_claim = False`).
  - `fresh_v7-24` (`k=1`): **`PASS` ALL `F1a–F1d`** — MAE **`0.011374`** vs V3 `0.011965` (**`-4.93%`**, `24/24` wins, **`0` `>5K` steps** vs V3 `64`, max `2.83 K`, `4.35 ms/step`).
  - `conf-15 + audit-18`: `pooled-33` **`0.006662`** (**`-4.66%`**, `33/33` wins, **`0` `>5K` steps**, `2.66 ms/step`), failed Rule A ONLY on `G5` (`building_train_7/atlanta_8` `3.79 K > 3.50 K`).
  - Pre-Holdout Rule B (`57` episodes): **`PASS 5/5`** (`57/57` wins, `0` `>5K` steps vs cap `64`, `0` internal/external P4 oscillations, coldest empty room `-24.25 °C` disclosed under Amendment `A2`).
- **Kaggle Submission Record (`2026-12-21 22:46:40 UTC`, Scored `2026-12-22 UTC`):**
  - Kernel: `orcunkoraliseri/sb-v7-slota-v11-stable-physics-mpc` v1 (`private`, `CPU`, `internet = False`) -> **`KernelWorkerStatus.COMPLETE`** in **`915 s`** (`building_train_1/atlanta_2` mean reward **`-0.002608`**, vs V2 `-0.002929` and V1 `-0.003060`).
  - Competition Submission Ref: **`60239807`** (`SubmissionStatus.COMPLETE`), Public LB **`0.00948`** (`-5.20%` vs V3 `0.01000`, `-6.42%` vs V2 `0.01013`, `-8.14%` vs V1 `0.01032`, Rank **`#581 / 1,327`**, Top `43.8%`).
  - **FINAL SELECTION RULE BEFORE `2027-01-15 23:59 UTC`:** Five submissions exist (`60239807`, `59971136`, `59272988`, `59217058`, `59216721`). `60239807` is scored and ready; manually select the 2 finals in the Kaggle UI: **`60239807` (V7 Slot A, `0.00948`)** + **`59971136` (Locked V3 Slot B hedge, `0.01000`)** unless a verified V8 submission supersedes Slot A.
