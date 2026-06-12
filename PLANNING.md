# NBA Neural Network — Phase-by-Phase Planning (Cursor-Ready)

Use this document to initiate or continue implementation. Each phase is a self-contained prompt: read the phase section and implement it. **Role:** Expert Python Machine Learning Engineer. **Goal:** Persistent NBA Deep Neural Network that predicts game outcomes in 3-day cycles with Incremental Learning, from current regular season through Playoffs. **Environment:** CS-ENV (Conda) only; install packages only if not already in CS-ENV.

---

## Global Rules (Apply to All Phases)

- **Environment:** Use only CS-ENV. Install a package only if it is not already installed in CS-ENV.
- **Model persistency:** One model instance. In Phase 2, never reset weights; always load the latest checkpoint from `data/checkpoints/` so the model learns over time.
- **Timeline:** Handle Regular Season and Playoffs; schedule scraping must support Playoff series matchups (dynamic) and continue until the Finals.
- **Features:** Use high-correlation features (e.g. Net Rating, Pace, Effective FG%, H2H history). Minimize noise.
- **Data separation:** Code must explicitly separate **Training Data** (past games) from **Inference Data** (future schedule).
- **Code style:** Object-Oriented, clean, modular, separated by phase. No logic outside the designated `src/` modules.

---

## Project Layout (Reference)

```
├── README.md
├── PLANNING.md          # This file
├── main.py              # Entry point: --init, --cycle
├── data/
│   ├── raw/             # Historical logs & daily schedules
│   ├── processed/       # Scaled features
│   └── checkpoints/     # Model weights (e.g. model_v0.pth, model_latest.pth)
└── src/
    ├── config.py        # Dates, hyperparams, feature list
    ├── utils.py         # Scaler persistence, DB/CSV handlers
    ├── phase0_ingest/   # Historical data ingestion
    ├── phase1_build/
    │   ├── scheduler.py # Scrapes upcoming 3-day schedule
    │   └── network.py   # Neural network class
    └── phase2_continuous/
        ├── evaluator.py # Scrapes results of past 3 days
        └── cycle_manager.py # Evaluate -> Retrain -> Schedule -> Predict
```

---

## Phase 0: Historical Ingestion

**Purpose:** Build the initial training dataset. No model yet.

**Location:** `src/phase0_ingest/`

**Task:**

1. Scrape complete game logs for:
   - 2023-24 season (completed)
   - 2024-25 season (completed)
   - 2025-26 season (current; up to yesterday only)
2. **Strategy:** Split requests by West/East Conference to stay within nba_api limits.
3. **Output:** Cleaned historical CSV written to `data/raw/` (e.g. one file or one per season — document in `config.py`). Schema must include fields needed for features (e.g. team IDs, scores, dates) and for train/inference separation (date column).

**Cursor prompt to run this phase:**

- Implement Phase 0: historical ingestion in `src/phase0_ingest/`. Scrape 2023-24, 2024-25, and 2025-26 (up to yesterday) game logs via nba_api; split by conference to respect rate limits. Output cleaned CSV(s) to `data/raw/`. Use `src/config.py` for seasons and paths and `src/utils.py` for CSV/IO helpers. Do not add packages already in CS-ENV.

**How to run later:** Execute `python main.py --init` (which runs Phase 0 then Phase 1). If you add a `--phase0` flag, running it alone should only run Phase 0 and write to `data/raw/`.

---

## Phase 1: Model Build & First Prediction

**Purpose:** Train the initial model on Phase 0 data, then produce the first 3-day predictions.

**Location:** `src/phase1_build/` (and `src/config.py`, `src/utils.py`)

**Step A — Train:**

1. Initialize the Neural Network (PyTorch or TensorFlow; choose one and stick to it).
2. Train on Phase 0 data (read from `data/raw/` or `data/processed/` if you add a preprocessing step).
3. Save to `data/checkpoints/`:
   - `model_v0.pth` (or equivalent)
   - The **Scaler** object (e.g. sklearn StandardScaler or project-specific) so inference uses the same scaling. Persist via `src/utils.py`.

**Step B — Schedule scraping (critical):**

1. Create a **ScheduleScraper** class in `src/phase1_build/scheduler.py`.
2. **Task:** Fetch match-ups for the **next 3 days** (e.g. “Who plays tomorrow?” and the two days after).
3. **Feature generation:** Build feature vectors for these future games using the latest available team stats (Net Rating, Pace, Effective FG%, H2H, etc. — align with `config.py`). This is **Inference Data** only (no labels yet).

**Step C — Predict:**

1. Load `model_v0.pth` and the saved Scaler.
2. Run inference on the 3-day schedule feature matrix.
3. Output predictions (e.g. CSV or console) for those upcoming games.

**Cursor prompt to run this phase:**

- Implement Phase 1 in `src/phase1_build/`: (A) Define the network in `network.py`, train on Phase 0 data, save `model_v0.pth` and Scaler to `data/checkpoints/` and `utils`; (B) Implement ScheduleScraper in `scheduler.py` to fetch the next 3 days and build feature vectors; (C) Run prediction for those games and write output. Use `config.py` for features and paths. Keep Training Data (past) and Inference Data (future schedule) strictly separated.

**How to run later:** `python main.py --init` runs Phase 0 then Phase 1. Optionally support `--phase1` to run only Phase 1 (assumes Phase 0 data already in `data/raw/`).

---

## Phase 2: The Continuous Loop

**Purpose:** Every 3 days: evaluate last predictions, retrain incrementally, fetch next 3 days, predict again.

**Location:** `src/phase2_continuous/`

**Trigger:** Run every 3 days (e.g. cron or manual).

**Logic flow:**

1. **Verify:** Identify the predictions made 3 days ago (e.g. from a saved predictions file or timestamp).
2. **Scrape results:** In `evaluator.py`, get actual scores for those games (past 3 days).
3. **Evaluation:** Compute Accuracy/Loss for that batch.
4. **Incremental training:**
   - Load **latest** checkpoint from `data/checkpoints/` (e.g. `model_latest.pth`). Never reinitialize weights.
   - Fine-tune only on the new results (small learning rate for stability).
   - Save as `model_v{date}.pth` and update `model_latest.pth`.
5. **Next cycle:**
   - Call ScheduleScraper for the **next** 3 days.
   - Generate new predictions and store them for the next evaluation.
6. **Playoffs:** ScheduleScraper must detect Playoff series matchups (which may appear dynamically) and continue predictions until the Finals.

**Cursor prompt to run this phase:**

- Implement Phase 2 in `src/phase2_continuous/`: (1) Evaluator: scrape results for the games that were predicted 3 days ago and compute Accuracy/Loss; (2) Cycle manager: load latest checkpoint from `data/checkpoints/`, fine-tune on new results only (reduced LR), save `model_v{date}.pth` and `model_latest.pth`; then call ScheduleScraper for the next 3 days and generate predictions. Ensure ScheduleScraper supports Playoff series. Do not reset model weights; always load the latest checkpoint.

**How to run later:** `python main.py --cycle`. Run this every 3 days after the first `--init`.

---

## Execution Order Summary

| Order | Phase | Command / Action |
|-------|--------|------------------|
| 1 | Phase 0 | Part of `main.py --init` (or `--phase0` if added) |
| 2 | Phase 1 | Part of `main.py --init` (or `--phase1` if added) |
| 3+ | Phase 2 | `main.py --cycle` every 3 days |

---

## Cursor Quick Prompts (Copy-Paste)

- **Phase 0:** “Implement Phase 0 from PLANNING.md: historical ingestion in `src/phase0_ingest/`, output to `data/raw/`, use config and utils.”
- **Phase 1:** “Implement Phase 1 from PLANNING.md: train model in `src/phase1_build/`, save model_v0 and Scaler, add ScheduleScraper, run first 3-day predictions.”
- **Phase 2:** “Implement Phase 2 from PLANNING.md: evaluator and cycle_manager in `src/phase2_continuous/`, incremental training from latest checkpoint, next 3-day schedule and predictions.”

Keep this file next to `initialplanning.md` and `README.md`; use README for high-level run instructions and this file for phase-level initiation and Cursor prompts.
