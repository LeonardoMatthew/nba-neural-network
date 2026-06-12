"""
Betting odds features for NBA game prediction.

Features derived from opening/closing spreads and moneylines:
  home_spread_closing  — closing point spread for home team (negative = home favored)
  line_movement        — closing_spread - opening_spread (positive = away team getting action)
  home_ml_implied_prob — devigged implied probability from home moneyline

Data source: data/raw/odds_{season}.csv, populated via odds_scraper.py or manual import.
CSV columns: game_id, game_date, home_team_id, away_team_id,
             opening_spread, closing_spread, home_ml, away_ml

If no odds CSV exists, all 3 features return neutral values:
  home_spread_closing = 0.0 (pick'em)
  line_movement       = 0.0 (no movement)
  home_ml_implied_prob = 0.5 (50/50)

No look-ahead: odds features use the game's OWN spread/ML (published before tip-off,
not future games). They represent pre-game market consensus — safe to use.
"""

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# Neutral defaults when no odds data available
DEFAULT_SPREAD = 0.0       # pick'em
DEFAULT_LINE_MOVEMENT = 0.0
DEFAULT_IMPLIED_PROB = 0.5  # 50/50


def _odds_path(season: str) -> str:
    return os.path.join(config.RAW_DIR, f"odds_{season}.csv")


def load_odds_data(seasons: Optional[list] = None) -> Optional[pd.DataFrame]:
    """
    Load odds CSVs for the given seasons.

    Returns merged DataFrame or None if no CSV files exist.
    Expected columns: game_id, game_date, home_team_id, away_team_id,
                      opening_spread, closing_spread, home_ml, away_ml
    """
    if seasons is None:
        seasons = config.SEASONS
    dfs = []
    for season in seasons:
        path = _odds_path(season)
        if os.path.isfile(path):
            try:
                df = pd.read_csv(path, dtype={"game_id": str})
                dfs.append(df)
            except Exception as e:
                logger.debug("Could not load %s: %s", path, e)
    if not dfs:
        return None
    return pd.concat(dfs, ignore_index=True)


def _devig_implied_prob(home_ml: float, away_ml: float) -> float:
    """
    Convert American moneylines to devigged implied probability for the home team.

    Removes the bookmaker's vig (overround) by normalizing the two raw probabilities.
    Returns 0.5 if inputs are invalid.
    """
    def _american_to_raw_prob(ml: float) -> float:
        if ml >= 100:
            return 100.0 / (ml + 100.0)
        else:
            return abs(ml) / (abs(ml) + 100.0)

    try:
        raw_home = _american_to_raw_prob(float(home_ml))
        raw_away = _american_to_raw_prob(float(away_ml))
        total = raw_home + raw_away
        if total <= 0 or not np.isfinite(total):
            return DEFAULT_IMPLIED_PROB
        result = float(raw_home / total)
        return result if np.isfinite(result) else DEFAULT_IMPLIED_PROB
    except (TypeError, ValueError, ZeroDivisionError):
        return DEFAULT_IMPLIED_PROB


def get_odds_features(
    game_id: Optional[str],
    odds_df: Optional[pd.DataFrame],
) -> tuple:
    """
    Return (home_spread_closing, line_movement, home_ml_implied_prob) for a game.

    Falls back to (0.0, 0.0, 0.5) when odds data is unavailable.

    Args:
        game_id: Game ID string for matching the odds row.
        odds_df: DataFrame from load_odds_data().
    """
    if odds_df is None or not game_id:
        return (DEFAULT_SPREAD, DEFAULT_LINE_MOVEMENT, DEFAULT_IMPLIED_PROB)

    rows = odds_df[odds_df["game_id"].astype(str) == str(game_id)]
    if rows.empty:
        return (DEFAULT_SPREAD, DEFAULT_LINE_MOVEMENT, DEFAULT_IMPLIED_PROB)

    row = rows.iloc[0]

    try:
        closing = float(row.get("closing_spread") or DEFAULT_SPREAD)
    except (TypeError, ValueError):
        closing = DEFAULT_SPREAD

    try:
        opening = float(row.get("opening_spread") or closing)
    except (TypeError, ValueError):
        opening = closing

    line_movement = closing - opening

    try:
        home_ml = float(row.get("home_ml") or 0)
        away_ml = float(row.get("away_ml") or 0)
        if home_ml == 0 or away_ml == 0:
            implied_prob = DEFAULT_IMPLIED_PROB
        else:
            implied_prob = _devig_implied_prob(home_ml, away_ml)
    except (TypeError, ValueError):
        implied_prob = DEFAULT_IMPLIED_PROB

    return (float(closing), float(line_movement), float(implied_prob))
