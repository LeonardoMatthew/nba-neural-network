# Phase 1 Features

The model uses seven inputs defined in `src/config.py` as `FEATURE_NAMES`. All are computed in `src/phase1_build/features.py` from past games only (no future leakage).

## Feature list

| Feature | Meaning |
|---------|--------|
| **net_rating_diff** | Home team net rating minus away team net rating (per 100 possessions). Net rating = (PTS - opp PTS) / possessions × 100. |
| **pace_diff** | Home pace minus away pace. Pace = possessions per 48 minutes. |
| **efg_diff** | Home effective FG% minus away effective FG%. eFG% = (FGM + 0.5 × FG3M) / FGA. |
| **h2h_home_win_pct** | Head-to-head win rate for the home team vs the away team (games before the current game date). |
| **home_win_pct** | Home team rolling win rate (last N games before game date). |
| **away_win_pct** | Away team rolling win rate (last N games before game date). |
| **elo_diff** | Home team ELO minus away team ELO. ELO is updated per game (K=20, initial 1500); only past games are used. |

## Computation details

- **Rolling window:** Win rate, net rating, pace, and eFG% use the last **20 games** (`ROLLING_WINDOW` in `features.py`) before the game date.
- **Defaults when no history:** Win rate = 0.5, net rating = 0, pace = 100, eFG% = 0.5. ELO = 1500 when a team has no prior games.
- **ELO:** Built chronologically from game outcomes only. After each game: expected_home = 1/(1+10^((away_elo−home_elo)/400)); new_elo = old_elo + K×(actual−expected). K=20, initial 1500.
- **Possessions:** Estimated as `FGA - OREB + TOV + 0.44×FTA` (per team).
- **Chronological order:** For each game, only games with `game_date` strictly before that game are used (training and inference).

## Where it lives

- **Training:** `build_features_for_training(games)` → X, y (y = 1 if home win, 0 otherwise).
- **Inference:** `build_features_for_inference(upcoming, past_games)` → X. `upcoming` is a list of dicts with `game_date`, `home_team_id`, `away_team_id`; `past_games` is a DataFrame of historical games.
