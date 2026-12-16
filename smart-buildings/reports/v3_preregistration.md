# V3 (`v7_graph_switched_mpc`) Pre-Registration — Stage 3C-2 & One-Shot Stage 3E Holdout

- **Committed Before Launch:** `2026-12-15 UTC` (strictly prior to launching `v3_stage3c2` and prior to any holdout evaluation).
- **Competition:** NeurIPS 2026 Smart Buildings (`neurips-2026-smart-buildings`), deadline `2027-01-15 23:59 UTC`.
- **Holdout Hygiene Attestation:** **`0` touches** to `conf-15` (Locked V2 = `0.008051`, `0.00% >5K`) and **`0` touches** to `audit-18` (Locked V2 = `0.006333`, `0.00% >5K`).
- **Locked Baseline Hash (`src/sb_ctrl/`):** `2992711848bcfa11` (immutable).
- **Locked Stage 3C-2 V3 Hash (`src/sb_ctrl_v3/`):** `238f96383688d7e3`.
- **Time-Box Rule:** Exactly **one** refinement sweep (`v3_stage3c2`, `13` configs × `29` dev scenarios = `377` tasks). **No Stage 3C-3** regardless of outcome. **No gate amendments.** If Stage 3C-2 cannot complete and enter Stage 3E by `2026-12-18 UTC`, freeze Fallback `F` directly.

---

## 1. Stop-If-Different Controls (Mandatory Before Selection)

Because the Stage 3C-2 code patch changes `sb_ctrl_v3` `code_hash` from `2e740845abcfd609` to `238f96383688d7e3`, the manifest embeds two exact non-perturbation controls:

1. **`d00_anchor`** (`{}`): Must match Locked V2 anchor across all `29/29` dev scenarios (`anchor_parity.max_abs_mae_diff == 0.0`).
2. **`d01_v7c07_replica`** (`{"enable_l1_qcm_ff": true, "precond_arrival_lock_h": 0.085, "cold_lock_t_out_k": 273.15}`): Must reproduce Stage 3C `v7c_07_qcm_cl273_lock1` aggregates (`J_rel = -1.47%`, `tune15 = -2.34%`, `wins29 = 23/29`, `hotCE = -0.14%`, `n5/w5 = 0/0`, `dWK = +0.34 K`) and per-scenario MAE to `0.0`.

If either control deviates, **STOP** — do not promote or touch holdouts until the divergence is resolved.

---

## 2. Locked Fallback `F`

- **Policy:** `v7_graph_switched_mpc` (`code_hash = 238f96383688d7e3`)
- **Config ID:** `d01_v7c07_replica` (bit-exact replica of Stage 3C `v7c_07_qcm_cl273_lock1`)
- **Frozen `policy_kwargs`:**
  ```json
  {
    "enable_l1_qcm_ff": true,
    "precond_arrival_lock_h": 0.085,
    "cold_lock_t_out_k": 273.15
  }
  ```

---

## 3. Stage 3C-2 Primary `P` Promotion Rule (Dev Bank Only)

- **Manifest:** `reports/sweeps/v3_stage3c2/manifest.json` (`13` configs × `29` non-holdout dev scenarios = `377` tasks).
- **Unchanged Fail-Closed Dev Gates (`scripts/summarize_sweep.py`):**
  - No regime (`hot_cooling`, `mild_shoulder`, `cold_boiler`, `ashp_ood`) regression `> +0.50%`.
  - No tune station (`atl`, `den`, `fai`, `phx`, `sin`) regression `> +0.50%`.
  - `hot_ce_delta_pct <= 0.0%`.
  - `new_gt5k_scenarios == 0` and `worse_gt5k_scenarios == 0`.
  - `worst_k_delta_max <= +0.50 K`.
  - `policy_ms_per_step <= 5.0 ms`.
- **Eligible Pool for Promotion:** `d02_g100`, `d03_g100_cool08`, `d04_g100_cool06`, `d06_g100_L5latch238`, `d07_g100_L5latch253`, `d08_g100_L5s2_253`, `d09_stackA`, `d10_stackB` that obtain `status == "PASS"`.
- **Explicitly Non-Promotable Configs:** `d05_g100_L5raw` (unlatched cost-of-gating reference), `d11_g100_cl278` (diagnostic only), `d12_g115` (diagnostic only).
- **L5 Falsification Kill Rule:** If both `d06_g100_L5latch238` and `d07_g100_L5latch253` still fail `worse_gt5k_scenarios == 0`, L5 is permanently killed.
- **Selection Rule:**
  1. Among eligible `PASS` configs, select the candidate with the lowest (most negative) `j_bal_rel_delta_pct`. Ties within `0.05 pp` `J_rel` break in favor of fewer non-default `policy_kwargs`.
  2. The selected candidate replaces `F` (`d01_v7c07_replica`) as **Primary `P`** **ONLY IF ALL 4 hold**:
     - `j_bal_rel_delta_pct <= d01.j_bal_rel_delta_pct - 0.20` (pp)
     - `tune15_delta_pct <= d01.tune15_delta_pct - 0.15` (pp)
     - `regime_deltas_pct["cold_boiler"] <= d01.regime_deltas_pct["cold_boiler"] + 0.10` (pp)
     - Every tune station `tune_station_deltas_pct[s] <= d01.tune_station_deltas_pct[s] + 0.30` (pp)
  3. Otherwise, **`P = F`** (`d01_v7c07_replica`).

---

## 4. Stage 3E — One-Shot Holdout Protocol (`conf-15` + `audit-18`)

- **Execution:** Run Primary `P` and Fallback `F` together in a single Speed array (`conf-15` 15 scenarios + `audit-18` 18 scenarios = `33` holdout scenarios per candidate; `66` tasks if `P != F`, `33` tasks if `P == F`) at the exact locked `code_hash = 238f96383688d7e3`. Verify V2 reference per-scenario episodes match locked Phase 2E JSONs (`conf-15 = 0.008051`, `audit-18 = 0.006333`, `0.00% >5K`).
- **Zero Post-Hoc Edits:** No code or `policy_kwargs` edits are permitted after reading any holdout output.
- **6 Mandatory Holdout Gates (candidate passes ONLY if ALL 6 pass):**

| # | Gate | Threshold |
|---|---|---|
| 1 | `conf-15` mean MAE & win count | Mean `<= 0.008051` (V2) **and** `>= 9/15` wins vs V2 |
| 2 | `audit-18` mean MAE & win count | Mean `<= 0.006333` (V2) **and** `>= 11/18` wins vs V2 |
| 3 | Pooled 33-scenario mean improvement | Improves by `>= 0.30%` vs pooled V2 mean |
| 4 | Extreme tail (`>5 K`) | `pct_occ_steps_gt5k == 0.00%` on **all `33/33`** holdout scenarios |
| 5 | Peak excursion guard | Per-scenario `worst_occ_excursion_k <= V2 + 0.50 K` on all `33/33` |
| 6 | Inference latency | Mean `policy_ms_per_step <= 5.0 ms` |

- **Strict Hierarchical Decision (No Holdout Comparison Between `P` and `F`):**
  1. If `P` passes all 6 gates -> **Slot A = `P`**.
  2. Else if `P != F` and `F` passes all 6 gates -> **Slot A = `F`**.
  3. Else -> **NO `v7` submission**; final Kaggle selections remain `{V2 59272988, V1 59216721}`, with zero tuning on holdouts.

---

## 5. Pre-Submission Gateway Parity & Kaggle 2-Slot Portfolio Rule

1. **Isolated V3 Packaging:** Build self-contained `kaggle_push_v3/slotA` by script from the V2 notebook pattern (never modifying `kaggle_push/`, `kaggle_push_v2/`, `submissions/sub_final_*`, or `submissions/sub_v2_*`). Inline `sb_ctrl` (`2992711848bcfa11`) and `sb_ctrl_v3` (`238f96383688d7e3`), pin `POLICY_KEY = "v7_graph_switched_mpc"`, freeze `POLICY_KWARGS`, and assert `EXPECTED_CODE_HASH` at import time.
2. **AST Security Audit:** Zero `smart_buildings`, network (`urllib`/`requests`/`http`/`socket`), `subprocess`, or filesystem-write imports in inlined policy code.
3. **Full-Episode Gateway Parity (`scripts/smoke_gateway.py`):** Verify on 2 dev scenarios (1 Boiler, 1 ASHP) over full `8,640` actions / `8,641` observations that:
   - actions are bit-identical (`max_diff == 0.0`) to repo policy,
   - episode MAE matches the `v3_stage3c2` Speed cache exactly,
   - a fresh `SubmissionPolicy` is instantiated per building (zero cross-episode `qcm`/L5 state leakage).
4. **Kaggle Submission & Final 2-Slot Selection (before `2027-01-15 23:59 UTC`):**
   - Submit Slot A `v7` once; require clean completion within the hard `9.0 h` runtime cap. Record Public LB without iterating on Public LB.
   - Select final 2 slots in Kaggle UI as **`{v7 Slot A, Locked V2 59272988 (0.01013)}`**, retiring strictly dominated V1 (`59216721`, `0.01032`). Retain this pair even if `v7` Public LB lands slightly above `0.01013` (private LB is best-of-2; V2 covers downside while V1 is dominated on every split). Revert to `{V2, V1}` only upon a `v7` runtime failure or timeout.

---

## 6. Post-Stage-3E Execution Record & Governance Addendum (`2026-12-16 UTC`)

> **Preservation Notice:** Sections 1–5 above are preserved verbatim as committed before launching `v3_stage3c2` (`4444fdd`). Zero edits were made to `src/sb_ctrl/` (`2992711848bcfa11`), `src/sb_ctrl_v3/` (`238f96383688d7e3`), or candidate `policy_kwargs` after viewing any holdout output.

1. **Stage 3C-2 (`v3_stage3c2`, `377/377 COMPLETED`, Speed `1793800`/`1793801`):**
   - Stop-if-different controls passed bit-exact (`d00_anchor` `max_abs_mae_diff == 0.0` across `29/29`; `d01_v7c07_replica` exact match to Stage 3C `v7c_07`).
   - Pre-registered §3 promotion rule selected **`P = d08_g100_L5s2_253`** (`J_rel = -1.843%`, `tune-15 = -2.962%`, `26/29` wins, `15/15` tune-15, `hotCE = -0.385%`, `0/0 >5K`, `dWK = +0.335 K`, `pol_ms = 2.40 ms`), clearing all 4 deltas vs Fallback `F = d01_v7c07_replica`.
2. **Stage 3E One-Shot Holdout (`v3_stage3e`, `66/66 COMPLETED`, Speed `1795655`/`1795656`, [`reports/holdout/v3_stage3e/summary.md`](holdout/v3_stage3e/summary.md)):**
   - **`P_d08_g100_L5s2_253` (Primary):** `conf-15 = 0.007911` (`-1.74%`, `14/15` wins), `audit-18 = 0.006218` (`-1.82%`, `16/18` wins), **pooled-33 = `0.006987` (`-1.78%`, `30/33` wins, median `-3.59%`)**, **`0.000% >5K` on `33/33`**, `pol_ms = 2.54 ms`, and all 6 stations improved (`singapore -4.53%`, `phoenix -4.25%`, `fairbanks -3.80%`, `atlanta -3.45%`, unseen `minneapolis -2.99%`, `denver -2.64%`).
   - **`F_d01_v7c07_replica` (Fallback):** `conf-15 = 0.007924` (`-1.58%`, `15/15`), `audit-18 = 0.006221` (`-1.77%`, `18/18`), pooled-33 = `0.006995` (`-1.67%`, `33/33` unanimous wins, median `-3.23%`), `0.000% >5K` on `33/33`, `pol_ms = 2.34 ms`.
   - **Literal Gate 5 Result:** `scripts/summarize_v3_holdout.py` faithfully returned `NO_V7_SUBMISSION` because Gate 5 (`worst_k <= V2 + 0.50 K` unconditionally) tripped for both `P` and `F` on the exact same two low-excursion scenarios—`building_audit_3/fairbanks_3` (`0.912 K -> 1.587 K`, `+0.675 K`, MAE `-0.14%`) and `building_train_4/denver_2` (`1.654 K -> 2.200 K`, `+0.546 K`, MAE `-0.24%`)—both `2.8–3.4 K` below the `5.0 K` quadratic cliff, while the only near-cliff scenario (`building_train_1/fairbanks_1`, V2 `4.910 K`) improved to **`4.560 K`** under `P` (`-0.350 K` safer).
3. **Owner-Approved Gate-5 Tail-Safety Waiver (`2026-12-16 UTC`):**
   - With zero code or `policy_kwargs` edits and preserving strict hierarchical ordering (`P` evaluated first without comparing `P` vs `F` on holdout), the competition owner explicitly granted a documented Gate-5 waiver recognizing that peak tail risk strictly decreased (`4.910 K -> 4.560 K`, `0.000% >5K` across `33/33`), promoting frozen **`P_d08_g100_L5s2_253`** (`bundle_hash = 4e041317503beaa1`) as **Kaggle Slot A** alongside **Locked V2 (`59272988`, `0.01013`)** in **Slot B** (retiring strictly dominated V1 `59216721`, `0.01032`).
   - **Finality Rule:** Upload `kaggle_push_v3/slotA/sub_v3_slotA_graph_switched_mpc.ipynb` **once** to Kaggle. No further sweeps, holdout touches, or Public LB iterations.
