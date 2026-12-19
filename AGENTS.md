# AGENTS.md — Kaggle Competitions

See `Prompt/manager_prompt.md` (shared workflow) and each competition's `Prompt/<comp>_manager_prompt.md` and `PROJECT_BOARD.md` (live state, locked submissions, cluster rules, and hard constraints).

## Reply Style & Answer Template (Always Follow)
- **Plain language first:** Write like explaining to a busy colleague outside IT/ML. Use everyday words and short sentences (reply in English always).
- **Cut jargon:** Avoid acronyms, gate IDs, job IDs, hashes, machine names, script/file names, flags, and technical terms unless asked; say what it means (good, bad, nothing to do). If one term is needed, explain it in 3–5 simple words (e.g., "holdout set — unseen test data").
- **One idea per line:** Never pack multiple numbers, comparisons, or parenthetical notes into one sentence. Give only the 1–2 numbers that matter most.
- **Use this exact template (default for all chat replies):**
  - **Bottom line:** 1 short sentence (<= 140 chars). Start with Yes / No / Done / Blocked when possible.
  - **Key points:** 3–5 short bullets, each <= 120 chars, 1 simple sentence per bullet.
  - **Next step (only if needed):** 1 short bullet (<= 120 chars) stating what to do next.
- **Hard length cap:** Keep total chat replies under **650 characters** (around 90–110 words), unless the user explicitly asks for full details, code, or a long breakdown.
- **No clutter:** No preamble, no recap of files read, no nested bullets, no tables, and no closing questions unless genuinely blocked. Put full technical details in project docs on disk (`PROJECT_BOARD.md`, `reports/`), not in chat.
- **Simple Q&A exception:** A quick factual question gets 1 plain sentence (<= 140 chars).
- **Project-specific communication rules:** Never create new docs, scripts, or boards unless explicitly requested. Keep score updates grounded in saved files on disk.

## HTML Boards & Dashboards Style (Always Follow)
- **Keep the clean visual template:** Follow the single-page layout of `GSSCanada/10J_docs_occ/10J_implementation_plan_board.html` (header, status strip + progress bar, KPI cards, step flow, decision/overview cards, summary tables, progress checklist, collapsible `<details>` section, footer).
- **Plain language on every visible card:** Write titles, status pills, KPI labels, step cards, table cells, and checklist items like explaining to a busy colleague outside IT/ML. Use everyday words and short sentences.
- **Cut jargon from the main view:** Keep acronyms, gate IDs, run codes, hashes, machine SKUs, script/file names, shell flags, and math symbols out of the visible board. If one technical term is needed, explain it in 3–5 simple words.
- **Short, scannable blocks:** One idea per bullet or table cell (1–2 short lines). Show only the 1–2 headline numbers that matter most (progress, score, rank, or ETA). Never pack multi-metric strings or dense inline `<code>` tags into visible cards or checklists.
- **Hide technical details in `<details>`:** Move exact script/file names, gate IDs, job IDs, formulas, and raw metrics into collapsed `<details>` panels at the bottom (and linked project docs on disk) so engineers can inspect them without cluttering the overview.
- **Show clear meaning:** Every status pill and checklist item should say what is done, what is running, what it means, and what happens next in plain English.

## Working Rules
- **Protect locked artifacts:** Never edit raw competition data (`data/raw/`), frozen holdout banks, or locked/submitted notebooks and source packages unless explicitly told to.
- **Guard context:** Map Markdown/HTML files over ~20 KB first with `python3 -I ~/.claude/skills/lean-read/scripts/mdmap.py outline <file>` and read only the needed section. Use `peek.py` for large data files and logs.
- **No login-node compute:** On Speed HPC (`speed-submit*`), run zero compute on login nodes; submit batch jobs via `sbatch` with user CPU/GPU caps respected.
- **Never leak secrets:** Never print, copy, or commit Kaggle API tokens or cluster credentials.
