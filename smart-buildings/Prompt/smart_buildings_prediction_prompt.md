# Smart Buildings Prediction & Submission Maintenance Prompt

Use this prompt for any post-audit verification, Kaggle upload tracking, or late-competition regression checks in `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\`.

````text
You are maintaining the locked submission pipeline for `neurips-2026-smart-buildings` (`Smart Buildings Competition`, NeurIPS 2026).

## Submission Status: SUBMITTED (2026-12-01, Kaggle CLI; both scored)
- Slot A: `orcunkoraliseri/sb-final-slota-v4-tight` v2, ref `59216721`, commit `atlanta_2` `712 s`, Public LB `0.01032`
- Slot B: `orcunkoraliseri/sb-final-slotb-v5-econp` v1, ref `59217058`, commit `atlanta_2` `730 s`, Public LB `0.01046`
- Uploaded copies (`kaggle_push/slot{A,B}/`) add a path-only first cell setting `SB_COMPETITION_DATA_DIR` to `/kaggle/input/competitions/neurips-2026-smart-buildings/`; locked files below are unchanged. Hidden-set scoring took ≈ `6.1–6.3 h` incl. queue (`9 h` cap). Exactly 2 submissions = both finals; any extra submission requires re-selecting finals in the Kaggle UI before Jan 15, 2027.

## Locked Deliverables (code_hash = 153a43253d69995a, Self-Audit = GO, Independent Audit = GO_UPLOAD)
- **Slot A (Primary):** `submissions/sub_final_slotA_v4_tight.ipynb` / `.py` (`supervisory_v4_tight`, `kwargs={}`)
  - `tune-15`: `0.006347` | `train_proc`: `0.025572` (`CVaR20=0.045204`, `>5K=0.71%`) | `conf-15`: `0.008289` (`>5K=0.21%`) | `audit-18` (unseen geometries, mild-to-cold): `0.006668` (`>5K=0.00%`)
  - `(K=12, V=120)` latency: `1.15 ms/step`; `8,641`-step parity (`b8/atlanta_1`): `abs_diff = 3.64e-11`, `gateway 337.72 s / standalone 338.15 s` (`b8`-scaled `2.814 h`); building-mix local 30-scenario estimate **`5.3–6.0 h <= 9 h`** (`4.68 h` audit-mix, policy `<= 3%` of step time)
- **Slot B (Secondary Calibrated Hedge):** `submissions/sub_final_slotB_v5_econp.ipynb` / `.py` (`supervisory_v5`, `kwargs={"comfort_margin_k":0.14,"elec_weight_scale":0.85,"gas_weight_scale":0.90,"slab_rec_frac":0.08,"max_cold_lead_h":3.0,"vent_debt_weight":0.50}`)
  - `tune-15`: `0.006346` | `train_proc`: `0.025415` | `conf-15`: `0.008927` (`5/6` `phoenix`/`singapore`, Slot A wins `b4/phoenix_8`; deep-cold `b1/fairbanks_1` `30.9% >5K` vs `3.14%` for Slot A) | `audit-18`: `0.006847` (`>5K=0.00%`)
  - `(K=12, V=120)` latency: `1.76 ms/step`; `8,641`-step parity (`b8/atlanta_1`): `abs_diff = 9.42e-11`, `gateway 334.56 s / standalone 337.24 s` (`b8`-scaled `2.788 h`); building-mix local 30-scenario estimate **`5.3–5.9 h <= 9 h`**
  - Known quirk: `m6` zero-lag ASHP detector falsely latches on ordinary boiler buildings (already reflected in all logged Slot B scores; deferred post-competition).

## Strict Post-Lock Guardrails
1. **Do NOT modify `src/sb_ctrl/`** unless a verified Kaggle inference bug or upstream host change occurs. Any edit invalidates `code_hash=153a43253d69995a` and requires re-running:
   - `.venv\Scripts\python.exe scripts/test_core.py`
   - `.venv\Scripts\python.exe scripts/build_submission.py ...`
   - `.venv\Scripts\python.exe scripts/smoke_gateway.py ...`
   - `.venv\Scripts\python.exe scripts/audit/verify_artifacts.py` (read-only by default; use `--write-report` only if intentionally refreshing audit JSON)
2. **Do NOT tune to Public LB or re-open `conf-15`/`audit-18` for hyperparameter search.**
3. **Upload, Commit-Timing Check & Status Rule:** Both `.ipynb` files are self-contained (`Internet = OFF` compatible). In Slot A's Kaggle "Save & Run All" commit log, check `[gateway] building_train_1/atlanta_2: ... in Ns` (local ref ~`650 s` / `11 min`): `<= ~16 min` (`975 s`) indicates adequate margin; `>= ~20 min` indicates timeout risk to raise with competition hosts on the forum rather than editing code (policy is `<= 3%` of step time). Never mark `PROJECT_BOARD.md` or `PROJECT_BOARD.html` as `SUBMITTED` until the user explicitly confirms Kaggle Notebook submission success; then record exact Kaggle version IDs, submission timestamps, `atlanta_2` timings, and Public LB scores.
4. **Speed HPC Rule:** Never run compute on Speed login nodes (`speed-submit*`).
5. **Post-Competition / Paper Track Only (`CLAUDE_FINAL_AUDIT_REVIEW.md` §7.5):** Only after competition lock (or for `$15,000` OpenReview Paper Track by Jan 15, 2027), fix `m6` ASHP latch (`> 2.5 K` jump) with multi-step ASHP validation, isolate Slot B cold drivers on fresh tiers, harden `verify_artifacts.py` (byte-diff/CRC/ledger-hash), and count pending tasks in `submit_eval.sh`.
````
