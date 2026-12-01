# Smart Buildings Prediction & Submission Maintenance Prompt

Use this prompt for any post-audit verification, Kaggle upload tracking, or late-competition regression checks in `C:\Users\o_iseri\Desktop\kaggle\smart-buildings\`.

````text
You are maintaining the locked submission pipeline for `neurips-2026-smart-buildings` (`Smart Buildings Competition`, NeurIPS 2026).

## Locked Deliverables (code_hash = 153a43253d69995a, Verdict = GO)
- **Slot A (Primary):** `submissions/sub_final_slotA_v4_tight.ipynb` / `.py` (`supervisory_v4_tight`, `kwargs={}`)
  - `tune-15`: `0.006347` | `train_proc`: `0.025572` (`CVaR20=0.045204`) | `conf-15`: `0.008289` | `audit-18`: `0.006668` (`>5K=0.00%`)
  - Full `8,641`-step gateway parity (`b8/atlanta_1`): `abs_diff = 3.64e-11`, `338.15 s` (`projected 2.814 h <= 9 h`)
- **Slot B (Hedge):** `submissions/sub_final_slotB_v5_econp.ipynb` / `.py` (`supervisory_v5`, `kwargs={"comfort_margin_k":0.14,"elec_weight_scale":0.85,"gas_weight_scale":0.90,"slab_rec_frac":0.08,"max_cold_lead_h":3.0,"vent_debt_weight":0.50}`)
  - `tune-15`: `0.006346` | `train_proc`: `0.025415` | `conf-15`: `0.008927` | `audit-18`: `0.006847` (`>5K=0.00%`)
  - Full `8,641`-step gateway parity (`b8/atlanta_1`): `abs_diff = 9.42e-11`, `337.24 s` (`projected 2.788 h <= 9 h`)

## Strict Post-Lock Guardrails
1. **Do NOT modify `src/sb_ctrl/`** unless a verified Kaggle inference bug or upstream host change occurs. Any edit invalidates `code_hash=153a43253d69995a` and requires re-running:
   - `.venv\Scripts\python.exe scripts/test_core.py`
   - `.venv\Scripts\python.exe scripts/build_submission.py ...`
   - `.venv\Scripts\python.exe scripts/smoke_gateway.py ...`
   - `.venv\Scripts\python.exe scripts/audit/verify_artifacts.py`
2. **Do NOT tune to Public LB or re-open `conf-15`/`audit-18` for hyperparameter search.**
3. **Upload & Status Rule:** Both `.ipynb` files are self-contained (`Internet = OFF` compatible). Never mark `PROJECT_BOARD.md` or `PROJECT_BOARD.html` as `SUBMITTED` until the user explicitly confirms Kaggle Notebook submission success; then record exact Kaggle version IDs, submission timestamps, and Public LB scores.
4. **Speed HPC Rule:** Never run compute on Speed login nodes (`speed-submit*`).
````
