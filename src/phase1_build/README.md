# Phase 1: NBA Win Prediction (Train + Predict + Simulate)

Phase 1 trains a small MLP on historical game data (Phase 0 raw CSVs), saves the model and scaler, and supports live prediction and schedule-based simulation.

## Goals

- **Train** on Phase 0 data only (`data/raw/`). The schedule CSV is never used for training; only for simulation (prediction and evaluation).
- **Save** `model_v0.pth` and `scaler.pkl` under `data/checkpoints/`.
- **Predict** next 3 days (via API scheduler or schedule CSV).
- **Simulate** 3-day windows from a saved schedule CSV and evaluate accuracy vs actual results.

## Inputs

- **Phase 0 raw data:** `data/raw/games_*.csv` (game_date, home_team_id, away_team_id, stats).
- **Config:** `src/config.py` (FEATURE_NAMES, LEARNING_RATE, EPOCHS, etc.).
- **Schedule CSV (simulation):** Saved at `schedule/schedule_2026_jan_feb.csv` (January through end of data). Columns: Date, Away_Team, Home_Team, Away_Score, Home_Score, Status. Used only for 3-day prediction and evaluation; not used for training.

## Outputs

- **Checkpoints:** `data/checkpoints/model_v0.pth`, `data/checkpoints/scaler.pkl`.
- **Predictions (live):** `data/checkpoints/predictions_latest.csv`.
- **Simulation:** Per-window accuracy, overall model accuracy, ELO baseline accuracy, and team ELO rank printed to stdout.

## Evaluation summary (simulation)

The simulation (`python main.py --simulate`) evaluates the model on 3-day windows from the schedule CSV and reports:

| Metric | Description |
|--------|-------------|
| **Model accuracy** | Fraction of games where the neural network’s predicted winner matches the actual winner. |
| **ELO baseline accuracy** | Fraction of games where a simple ELO rule is correct: pick home if home ELO > away ELO. ELO is built from Phase 0 data only (no future leakage). |
| **Team ELO rank** | All 30 teams sorted by ELO as of the simulation start date (2026-01-01). Top 10 and bottom 5 are printed; full list is in the returned `elo_rank`. |

ELO is computed chronologically from game outcomes (K=20, initial 1500). The model uses `elo_diff` (home ELO − away ELO) as one of its features; the ELO baseline provides a non-ML comparison for the same period.

## How to run

- **Train and first prediction:**  
  `python main.py --phase1`  
  Trains on raw data, saves model and scaler, then fetches next 3 days and predicts.

- **Train only (no prediction):**  
  Run `runner.run_training()` from code after ensuring raw data exists.

- **Simulation (3-day windows from schedule CSV):**  
  `python main.py --simulate`  
  Uses default `schedule/schedule_2026_jan_feb.csv`.  
  `python main.py --simulate --schedule path/to/schedule.csv`  
  Uses the given schedule path.  
  Requires `model_v0.pth` and `scaler.pkl` (run `--phase1` first), or ensemble checkpoints (run `--ensemble` first).

- **Tuning, ensemble, and Jan 2026–to–today simulation:**  
  See [TUNING_AND_SIMULATION.md](../../TUNING_AND_SIMULATION.md) for the workflow: `--tune` → `--ensemble` → `--simulate-2026-to-today` and how to interpret accuracy.

## Other docs

- [ARCHITECTURE.md](ARCHITECTURE.md) — Data flow: train → model → schedule → features → predict.
- [FEATURES.md](FEATURES.md) — Feature list and how they are computed.
- [NETWORK.md](NETWORK.md) — MLP design, loss, optimizer.
- [SIMULATION.md](SIMULATION.md) — Schedule CSV format, 3-day windows, accuracy.
