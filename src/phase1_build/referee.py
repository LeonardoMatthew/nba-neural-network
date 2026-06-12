"""
Referee crew features for NBA game prediction.

Features derived from per-official rolling game history:
  avg_foul_rate_crew     — rolling avg total fouls per game for the officiating crew
  avg_pace_impact_crew   — rolling avg (game_pace - league_avg_pace) for the crew
  home_whistle_bias_crew — rolling avg (home_pf_share - 0.5) for the crew

Data source: data/raw/officials_{season}.csv, scraped via officials_scraper.py.
If no officials CSV exists, all 3 features fall back to 0.0 (neutral).

No look-ahead: per-official rolling stats use only games BEFORE the target game_date.
"""

import logging
import os
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

ROLLING_WINDOW = 20  # same as features.py

# Fallback defaults when official has no history
DEFAULT_FOUL_RATE = 40.0   # ~40 total PF per game (league average ~42)
DEFAULT_PACE = 100.0       # league-average pace
DEFAULT_HOME_BIAS = 0.0    # neutral (no home whistle advantage)


def _officials_path(season: str) -> str:
    return os.path.join(config.RAW_DIR, f"officials_{season}.csv")


def load_officials_data(seasons: Optional[list] = None) -> Optional[pd.DataFrame]:
    """
    Load officials CSVs for the given seasons.

    Returns merged DataFrame (game_id, game_date, official_{1,2,3}_id, official_{1,2,3}_name)
    or None if no CSV files are found.
    """
    if seasons is None:
        seasons = config.SEASONS
    dfs = []
    for season in seasons:
        path = _officials_path(season)
        if os.path.isfile(path):
            try:
                df = pd.read_csv(path, dtype={"game_id": str})
                dfs.append(df)
            except Exception as e:
                logger.debug("Could not load %s: %s", path, e)
    if not dfs:
        return None
    return pd.concat(dfs, ignore_index=True)


def _time_decay_weights(n: int) -> np.ndarray:
    """Exponential decay weights (same formula as features.py)."""
    if n <= 0:
        return np.array([])
    lam = getattr(config, "TIME_DECAY_LAMBDA", 0.1)
    weights = np.exp(-lam * np.arange(n - 1, -1, -1, dtype=np.float64))
    s = weights.sum()
    return weights / s if s > 0 else np.ones(n, dtype=np.float64) / n


def build_official_stats(
    games_df: pd.DataFrame,
    officials_df: pd.DataFrame,
) -> dict:
    """
    Build per-official game history for rolling feature computation.

    For each game each official worked, records:
        (game_date, total_pf, pace, home_pf_share)

    Returns:
        dict: official_id (int) -> [(game_date_str, total_pf, pace, home_pf_share), ...]
        sorted chronologically.
    """
    # game_date comes from officials_df; all other stats from games_df
    stat_cols = [
        "game_id",
        "home_fga", "home_oreb", "home_tov", "home_fta", "home_min",
        "away_fga", "away_oreb", "away_tov", "away_fta", "away_min",
        "home_pf", "away_pf",
    ]
    available = [c for c in stat_cols if c in games_df.columns]
    merged = officials_df.merge(games_df[available], on="game_id", how="left")

    def _poss(fga, oreb, tov, fta) -> float:
        return max(1.0, float(fga or 0) - float(oreb or 0) + float(tov or 0) + 0.44 * float(fta or 0))

    official_history: dict = defaultdict(list)

    for _, row in merged.iterrows():
        gd = str(row.get("game_date", ""))[:10]
        if not gd or gd == "nan":
            continue

        home_poss = _poss(row.get("home_fga"), row.get("home_oreb"),
                          row.get("home_tov"), row.get("home_fta"))
        away_poss = _poss(row.get("away_fga"), row.get("away_oreb"),
                          row.get("away_tov"), row.get("away_fta"))
        avg_poss = (home_poss + away_poss) / 2.0
        home_min = float(row.get("home_min") or 240)
        pace = avg_poss * 48.0 / max(home_min, 1.0)

        home_pf = float(row.get("home_pf") or 0)
        away_pf = float(row.get("away_pf") or 0)
        total_pf = home_pf + away_pf
        home_pf_share = home_pf / max(total_pf, 1.0)

        for i in range(1, 4):
            oid = row.get(f"official_{i}_id")
            if oid is None or (isinstance(oid, float) and np.isnan(oid)):
                continue
            try:
                oid = int(oid)
            except (ValueError, TypeError):
                continue
            official_history[oid].append((gd, total_pf, pace, home_pf_share))

    for oid in official_history:
        official_history[oid].sort(key=lambda t: t[0])

    return dict(official_history)


def _official_rolling(
    history: list,
    before_date: str,
    n: int,
    idx: int,
    default: float,
) -> float:
    """Weighted rolling avg of history[*][idx] before before_date."""
    before = [t for t in history if t[0] < before_date]
    if not before:
        return default
    recent = before[-n:]
    weights = _time_decay_weights(len(recent))
    return float(np.dot(weights, [t[idx] for t in recent]))


def get_crew_features(
    game_id: Optional[str],
    game_date: str,
    officials_df: Optional[pd.DataFrame],
    official_stats: Optional[dict],
    league_avg_pace: float = DEFAULT_PACE,
) -> tuple:
    """
    Return (avg_foul_rate_crew, avg_pace_impact_crew, home_whistle_bias_crew).

    Falls back to (0.0, 0.0, 0.0) when officials data is unavailable.

    Args:
        game_id:        Game ID for looking up which officials worked this game.
        game_date:      'YYYY-MM-DD' — rolling window cutoff (strict <).
        officials_df:   Officials DataFrame from load_officials_data().
        official_stats: Per-official history from build_official_stats().
        league_avg_pace: Season avg pace for pace_impact baseline.
    """
    if officials_df is None or official_stats is None or not game_id:
        return (0.0, 0.0, 0.0)

    rows = officials_df[officials_df["game_id"].astype(str) == str(game_id)]
    if rows.empty:
        return (0.0, 0.0, 0.0)

    row = rows.iloc[0]
    official_ids = []
    for i in range(1, 4):
        oid = row.get(f"official_{i}_id")
        if oid is None or (isinstance(oid, float) and np.isnan(oid)):
            continue
        try:
            official_ids.append(int(oid))
        except (ValueError, TypeError):
            pass

    if not official_ids:
        return (0.0, 0.0, 0.0)

    foul_rates, pace_impacts, biases = [], [], []
    for oid in official_ids:
        hist = official_stats.get(oid, [])
        foul_rates.append(_official_rolling(hist, game_date, ROLLING_WINDOW, 1, DEFAULT_FOUL_RATE))
        pace_val = _official_rolling(hist, game_date, ROLLING_WINDOW, 2, league_avg_pace)
        pace_impacts.append(pace_val - league_avg_pace)
        bias_share = _official_rolling(hist, game_date, ROLLING_WINDOW, 3, 0.5)
        biases.append(bias_share - 0.5)

    return (
        float(np.mean(foul_rates)),
        float(np.mean(pace_impacts)),
        float(np.mean(biases)),
    )


def compute_league_avg_pace(games_df: pd.DataFrame) -> float:
    """Mean pace across all games in games_df. Used as baseline for pace_impact."""
    if games_df.empty:
        return DEFAULT_PACE

    def _poss(fga, oreb, tov, fta) -> float:
        return max(1.0, float(fga or 0) - float(oreb or 0) + float(tov or 0) + 0.44 * float(fta or 0))

    paces = []
    for _, row in games_df.iterrows():
        home_poss = _poss(row.get("home_fga"), row.get("home_oreb"),
                          row.get("home_tov"), row.get("home_fta"))
        away_poss = _poss(row.get("away_fga"), row.get("away_oreb"),
                          row.get("away_tov"), row.get("away_fta"))
        home_min = float(row.get("home_min") or 240)
        pace = ((home_poss + away_poss) / 2.0) * 48.0 / max(home_min, 1.0)
        paces.append(pace)

    return float(np.mean(paces)) if paces else DEFAULT_PACE
