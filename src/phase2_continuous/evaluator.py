"""
Phase 2: Evaluate last predictions against actual results.

Loads predictions from data/checkpoints/predictions_latest.csv (or a given path),
obtains actual results from data/raw/ game CSVs, and returns accuracy and per-game results.
"""

import logging
import os
from typing import Any

import pandas as pd

from src import config
from src import utils

logger = logging.getLogger(__name__)

# Default path for last predictions (Phase 1 / cycle output)
DEFAULT_PREDICTIONS_PATH = os.path.join(config.CHECKPOINTS_DIR, "predictions_latest.csv")


def _load_all_raw_games() -> pd.DataFrame:
    """Load all raw game CSVs into one DataFrame (game_date, home_team_abbr, away_team_abbr, home_wl, etc.)."""
    all_dfs = []
    for season in config.SEASONS:
        path = config.get_raw_games_path(season)
        if not os.path.isfile(path):
            continue
        df = utils.read_games_csv(path)
        if df.empty:
            continue
        all_dfs.append(df)
    if not all_dfs:
        return pd.DataFrame()
    combined = pd.concat(all_dfs, ignore_index=True)
    if "game_date" in combined.columns:
        combined["game_date"] = pd.to_datetime(combined["game_date"]).dt.strftime("%Y-%m-%d")
    return combined


def _actual_winner_from_row(row: pd.Series) -> str:
    """Return 'home' or 'away' from a raw game row (home_wl W = home wins)."""
    wl = (row.get("home_wl") or "").strip().upper()
    return "home" if wl == "W" else "away"


def log_predictions_missing_in_raw(
    predictions_path: str | None = None,
    raw_games: pd.DataFrame | None = None,
) -> int:
    """
    Optional validation: log each predicted game that has no result in raw.
    Returns count of predictions without a matching raw row (future or missing data).
    Does not change evaluation logic.
    """
    path = predictions_path or DEFAULT_PREDICTIONS_PATH
    if not os.path.isfile(path):
        return 0
    try:
        pred_df = pd.read_csv(path)
    except Exception:
        return 0
    if "game_date" not in pred_df.columns or "home" not in pred_df.columns or "away" not in pred_df.columns:
        return 0
    pred_df["game_date"] = pd.to_datetime(pred_df["game_date"]).dt.strftime("%Y-%m-%d")
    if raw_games is not None:
        raw = raw_games.copy()
        if "game_date" in raw.columns:
            raw["game_date"] = pd.to_datetime(raw["game_date"]).dt.strftime("%Y-%m-%d")
    else:
        raw = _load_all_raw_games()
    if raw.empty:
        missing = len(pred_df)
        if missing:
            logger.info(
                "Validation: %d prediction(s) have no result in raw (future or missing data).",
                missing,
            )
        return missing
    raw["_key"] = raw["game_date"].astype(str) + "|" + raw["home_team_abbr"] + "|" + raw["away_team_abbr"]
    raw_keys = set(raw["_key"])
    missing_count = 0
    for _, row in pred_df.iterrows():
        gd = str(row["game_date"])[:10]
        home = str(row["home"]).strip()
        away = str(row["away"]).strip()
        key = f"{gd}|{home}|{away}"
        if key not in raw_keys:
            missing_count += 1
            logger.debug("Prediction has no result in raw: %s %s @ %s", gd, away, home)
    if missing_count:
        logger.info(
            "Validation: %d prediction(s) without results in raw (future or missing data).",
            missing_count,
        )
    return missing_count


def evaluate_predictions(
    predictions_path: str | None = None,
    raw_games: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Load last predictions and compare to actual results from data/raw/.

    predictions_path: CSV with columns game_date, home, away, P_home_win, predicted_winner.
                      Default: data/checkpoints/predictions_latest.csv
    raw_games: Optional DataFrame of actual games (game_date, home_team_abbr, away_team_abbr, home_wl).
               If provided, used instead of loading from data/raw/ (for testing).

    Returns dict with:
      - accuracy: float (fraction correct)
      - total: int (games with actuals)
      - correct: int
      - results: list of {game_date, home, away, predicted_winner, actual_winner, correct}
    """
    path = predictions_path or DEFAULT_PREDICTIONS_PATH
    if not os.path.isfile(path):
        logger.warning("Predictions file not found: %s", path)
        return {
            "accuracy": None,
            "total": 0,
            "correct": 0,
            "results": [],
            "total_predictions_in_file": 0,
        }

    pred_df = pd.read_csv(path)
    for col in ["game_date", "home", "away", "predicted_winner"]:
        if col not in pred_df.columns:
            logger.warning("Predictions CSV missing column: %s", col)
            return {"accuracy": None, "total": 0, "correct": 0, "results": [], "total_predictions_in_file": 0}

    pred_df["game_date"] = pd.to_datetime(pred_df["game_date"]).dt.strftime("%Y-%m-%d")

    if raw_games is not None:
        raw = raw_games.copy()
        if "game_date" in raw.columns:
            raw["game_date"] = pd.to_datetime(raw["game_date"]).dt.strftime("%Y-%m-%d")
    else:
        raw = _load_all_raw_games()
    if raw.empty:
        logger.warning("No raw games in data/raw/; cannot evaluate.")
        return {"accuracy": None, "total": 0, "correct": 0, "results": [], "total_predictions_in_file": len(pred_df)}

    # Build lookup: (game_date, home_abbr, away_abbr) -> actual_winner
    raw["_key"] = raw["game_date"].astype(str) + "|" + raw["home_team_abbr"] + "|" + raw["away_team_abbr"]
    raw["_actual"] = raw.apply(_actual_winner_from_row, axis=1)
    lookup = dict(zip(raw["_key"], raw["_actual"]))

    results = []
    correct = 0
    p_col = "P_home_win" if "P_home_win" in pred_df.columns else None
    for _, row in pred_df.iterrows():
        gd = str(row["game_date"])[:10]
        home = str(row["home"]).strip()
        away = str(row["away"]).strip()
        pred_winner = str(row["predicted_winner"]).strip()
        key = f"{gd}|{home}|{away}"
        actual = lookup.get(key)
        if actual is None:
            continue
        is_correct = (pred_winner == home and actual == "home") or (pred_winner == away and actual == "away")
        if is_correct:
            correct += 1
        p_home = float(row[p_col]) if p_col and pd.notna(row.get(p_col)) else 0.5
        results.append({
            "game_date": gd,
            "home": home,
            "away": away,
            "predicted_winner": pred_winner,
            "actual_winner": actual,
            "actual_winner_abbr": home if actual == "home" else away,
            "correct": is_correct,
            "P_home_win": p_home,
        })

    total = len(results)
    accuracy = (correct / total) if total else None

    return {
        "accuracy": accuracy,
        "total": total,
        "correct": correct,
        "results": results,
        "total_predictions_in_file": len(pred_df),
    }
