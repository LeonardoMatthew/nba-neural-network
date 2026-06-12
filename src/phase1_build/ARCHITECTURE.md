# Phase 1 Architecture

High-level flow: train on Phase 0 raw data, save model and scaler; then use schedule (API or CSV) to get upcoming games, build features from past games, and predict home win probability.

## Data flow

```mermaid
flowchart LR
  subgraph inputs [Inputs]
    Raw[Phase 0 raw CSVs]
    Schedule[Schedule CSV or API]
  end
  subgraph phase1 [Phase 1]
    Train[Train on Raw]
    Model[model_v0 and scaler]
    Win[3-day windows or next 3 days]
    Feat[Build features from Raw]
    Pred[Predict]
    Eval[Compare to actuals optional]
  end
  Raw --> Train --> Model
  Model --> Pred
  Schedule --> Win
  Win --> Feat
  Raw --> Feat
  Feat --> Pred
  Pred --> Eval
  Schedule --> Eval
  Eval --> Out[Per-batch accuracy]
```

## Components

| Component | Role |
|-----------|------|
| **runner.py** | Loads raw games, trains model, fits scaler; fetches next 3 days via scheduler, builds features, predicts; writes model, scaler, predictions CSV. |
| **simulation.py** | Reads schedule CSV; uses only Phase 0 data as past; loops 3-day windows; builds features, predicts; evaluates only games with Status=Final and non-null scores; prints per-window and overall accuracy. |
| **features.py** | Builds feature matrix from past games: net_rating_diff, pace_diff, efg_diff, h2h_home_win_pct, home_win_pct, away_win_pct. Used for both training and inference. |
| **network.py** | MLP (NBAWinPredictor): input → hidden layers → logit → sigmoid → P(home win). Train with BCE, Adam. |
| **scheduler.py** | Fetches next 3 days of games from API (used by runner for live prediction). |
| **team_lookup.py** | Maps team ID ↔ abbr ↔ display name; used to resolve schedule CSV team names to IDs. |

## Training vs simulation

- **Training:** Uses only Phase 0 data (`data/raw/`). No schedule CSV used for training.
- **Simulation:** Uses the same model and scaler (trained on Phase 0). Schedule CSV is the source of 3-day windows and actual results for evaluation. Past games for feature building are strictly Phase 0 (game_date < 2026-01-01).
