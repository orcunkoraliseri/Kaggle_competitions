# Kaggle Competition Guide & Starter Roadmap

**Profile reviewed:** [`orcunkoraliseri`](https://www.kaggle.com/orcunkoraliseri) (PhD, Building Science; Python/Rust, OpenUBEM, physical simulation verifiers, scientific ML; Speed HPC cluster access)
**As of:** November 29, 2026

---

## 1. Account Status & How Kaggle Tiers Work

Completed and submitted both Getting Started warmup competitions inside this workspace:
- **House Prices (`house-prices/`):** Submitted 2026-11-28 (`submissions/final_blend_twin.csv`, `submissions/final_blend_market.csv`; `cv_clean = 0.10501`).
- **Store Sales (`store-sales/`):** Submitted 2026-11-29 (`submissions/ready_to_submit.zip` -> **Public LB `0.39301`**; `audit_clean = 0.37677`, `PRE_SUBMISSION_REVIEW.md` = `GO`; upload `submissions/ready_to_submit/submission_b_hedge.csv` standalone if scoring Slot 2 separately).

To grow your Kaggle profile efficiently toward medals, keep two rules in mind:
- **Getting Started** and **Playground** competitions **do not** award Competition medals or ranking points. They are best for learning the submission pipeline and publishing clean notebooks (Notebooks and Discussions have their own separate medal tracks).
- **Featured** and **Research** competitions **do** award Competition medals (Bronze = top 10% for ≥1,000 teams, top 100 for 250–999 teams, top 40% for <100 teams). Two Bronze medals reach **Competitions Expert**.
- **Prediction competitions** accept direct CSV/solution uploads — ideal when running heavy search or training on the Speed cluster. **Code competitions** require final inference to run inside an offline Kaggle notebook (usually 9h GPU/CPU cap), so you train on Speed, upload model weights as a private Kaggle Dataset, and run inference in the Kaggle notebook.

---

## 2. Recommended Path for Your Background

1. **Day 1 Warmup (Done):** Submitted **House Prices** (2026-11-28) and **Store Sales** (2026-11-29, `Public LB = 0.39301`) to validate the end-to-end pipeline, audit gates, and Kaggle workflow.
2. **Wait 3 days for December's Playground (Tabular Practice, no medals):** *Playground Series S6E11* closes Nov 30, 2026. Skip rushing it and join **Season 6 Episode 12** on Dec 1, 2026 for a fresh 1-month tabular practice run (and publish 1–2 clean EDA/baseline notebooks to earn Notebook medals).
3. **Best First Medal Targets (High Fit with Python/Rust + Speed HPC):**
   - **Santa 2026 - The Elf Calculator** *(top pick)*: Easy rules to start, CSV submission (no Kaggle notebook limit), 2 months remaining, and Rust + parallel CPU search on Speed is a huge edge.
   - **Name That LLM**: Clean 18-class text classification, 2 months remaining; great for practicing GPU fine-tuning and ensembling on Speed.
   - **Google Quantum AI - Verifiable Quantum Circuit Compilation**: Verifiable optimization with CSV/solution submission, 2 months remaining, directly matches your background in simulation verifiers and Rust.

---

## 3. Active "Getting Started" Competitions (Beginner / No Medals)

Rolling leaderboards with no fixed deadline. Best picks for your background are listed first.

| Competition | Task & Metric | Why Consider It | Link |
| :--- | :--- | :--- | :--- |
| **House Prices - Advanced Regression Techniques** | Tabular regression (RMSLE) | Closest to building/real-estate tabular features; standard gradient-boosting benchmark | [Open](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) |
| **Store Sales - Time Series Forecasting** | Tabular time series (RMSLE) | Great practice for temporal CV and energy/demand-style forecasting | [Open](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) |
| **Titanic - Machine Learning from Disaster** | Binary classification (Accuracy) | Fastest possible "hello world" submission (under 30 minutes) | [Open](https://www.kaggle.com/competitions/titanic) |
| **Spaceship Titanic** | Binary classification (Accuracy) | Slightly richer modern tabular version of Titanic | [Open](https://www.kaggle.com/competitions/spaceship-titanic) |
| **LLM Classification Finetuning** | Code comp · Text preference (Log Loss) | Good dry run for offline Kaggle Code Competition notebooks | [Open](https://www.kaggle.com/competitions/llm-classification-finetuning) |
| **Digit Recognizer** | Image/tabular multiclass (Accuracy) | Classic MNIST CNN warmup | [Open](https://www.kaggle.com/competitions/digit-recognizer) |
| **Natural Language Processing with Disaster Tweets** | NLP binary classification (F1) | Quick text-classification baseline practice | [Open](https://www.kaggle.com/competitions/nlp-getting-started) |
| **Contradictory, My Dear Watson** | Code comp · Multilingual NLP (Accuracy) | TPU/transformer practice | [Open](https://www.kaggle.com/competitions/contradictory-my-dear-watson) |
| **Petals to the Metal - Flower Classification** | Code comp · Image classification (Macro F1) | Computer vision baseline practice | [Open](https://www.kaggle.com/competitions/tpu-getting-started) |
| **Connect X** | Simulation agent (Skill Rating) | Intro to Kaggle agent-submission format | [Open](https://www.kaggle.com/competitions/connectx) |
| **Housing Prices for Kaggle Learn Users** | Tabular regression (MAE) | Paired with Kaggle Learn Intro/Intermediate ML courses | [Open](https://www.kaggle.com/competitions/home-data-for-ml-course) |

---

## 4. Active "Playground" Competitions (Intermediate Practice / No Medals)

| Competition | Deadline | Task & Prize | Fit for You | Link |
| :--- | :--- | :--- | :--- | :--- |
| **Squares in Squares** | Jul 2027 (milestone Jan 17, 2027) · 8 months left | Combinatorial geometry packing (`n` unit squares in minimal square) · \$50,000 milestones | **Very high** — pure numerical/combinatorial optimization; Rust + Speed HPC shines | [Open](https://www.kaggle.com/competitions/squares-in-squares) |
| **Predicting Credit Card Fraud (S6E11)** | Nov 30, 2026 · 3 days left | Tabular binary classification (ROC-AUC) · Swag | Skip rushing this one; start **S6E12** fresh on Dec 1 | [Open](https://www.kaggle.com/competitions/playground-series-s6e11) |
| **The Pokémon Company - PTCG AI Battle Challenge** | Jan 8, 2027 (entry Jan 1) · 1 month left | Simulation / game-playing AI agent · Swag | Fun if you want RL/search practice | [Open](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground) |

---

## 5. Active Medal-Eligible Competitions Open for Entry (Featured & Research)

All 5 below award **Competition Points and Medals**. *(A 6th active medal competition, Google Gemma 4 Developer Agent, already passed its Nov 25 entry deadline.)*

| Competition | Category & Format | Entry / Final Deadline | Prize | Task & Metric | Fit for Your Profile & Speed HPC | Link |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Santa 2026 - The Elf Calculator** | Featured · Prediction (CSV upload) | Jan 21 / Jan 28, 2027 (2 months) | \$50,000 | Discrete program synthesis (1,000 puzzles, shortest arithmetic instructions) | **Best starter medal target.** Simple rules, zero Kaggle notebook friction, huge upside from Rust + parallel CPU search on Speed. | [Open](https://www.kaggle.com/competitions/santa-2026) |
| **Name That LLM** | Featured · Code Comp (9h offline) | Jan 6 / Jan 13, 2027 (2 months) | \$50,000 | 18-class text classification (Balanced Accuracy) | **Best supervised ML medal target.** Standard NLP/tabular pipeline; train models on Speed GPUs and ensemble. | [Open](https://www.kaggle.com/competitions/name-that-llm) |
| **Google Quantum AI - Verifiable Quantum Circuit Compilation** | Featured · Prediction | Jan 13 / Jan 20, 2027 (2 months) | \$150,000 | Algorithmic search / circuit compression across 3 tasks | **Strongest domain/verifier overlap.** Matches physical simulation verifiers + Rust + Speed cluster search. | [Open](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation) |
| **Generalist Gaming Agent** | Research · Code Comp (offline) | Feb 22 / Mar 1, 2027 (3 months) | \$50,000 | Real-time RL / vision+control agent for unfamiliar browser games | Longest runway (3 months), high complexity; best as a later GPU-heavy research project. | [Open](https://www.kaggle.com/competitions/generalist-gaming-agent) |
| **Enveda CASMI 2026 - Molecule ID From Mass Spectra** | Featured · Code Comp (9h offline) | Dec 7 / Dec 14, 2026 (17 days) | \$50,000 | Predict top-25 SMILES from LC-MS/MS spectra (MRR@25) | Strong scientific ML theme, but tight 17-day sprint and domain-heavy chemistry. | [Open](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) |

---

## 6. Using the Speed Cluster Safely for Kaggle

- **Keep login nodes clean:** Never run Python training, Rust compilation of large solvers, or archive extraction on Speed login nodes. Submit all compute jobs via `sbatch`.
- **Two workflows depending on competition type:**
  - *Prediction competitions* (Getting Started tabular, Santa 2026, Squares in Squares, Quantum Circuit Compilation): Download data via the Kaggle CLI inside a compute job or locally, run optimization/training via `sbatch`, and upload the resulting `submission.csv` with `kaggle competitions submit`.
  - *Code competitions* (Name That LLM, Generalist Gaming Agent, Enveda CASMI): Train checkpoints on Speed GPU nodes via `sbatch`, push trained weights to a private Kaggle Dataset via the Kaggle CLI, and run only fast offline inference in your Kaggle submission notebook.
