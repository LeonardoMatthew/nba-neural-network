"""
Phase 1 China version: Train and predict using China-accessible schedule only.
Reuses training from runner; prediction uses schedule_helper_chineseversion (no ScheduleScraper).
"""

import logging
import os

import pandas as pd

from src import config
from src import utils
from src.phase1_build.features import build_features_for_inference, build_features_for_training
from src.phase1_build.network import load_model, predict
from src.phase1_build.runner import (
    MODEL_V0_PATH,
    PREDICTIONS_PATH,
    SCALER_PATH,
    _load_all_training_games,
    run_training,
)
from src.phase2_continuous.schedule_helper_chineseversion import fetch_schedule_for_3_days

logger = logging.getLogger(__name__)


def run_prediction() -> list[dict]:
    """
    Load model and scaler, fetch next 3 days from local CSV or China schedule URL, predict.
    Returns list of prediction dicts. Does not use ScheduleScraper.
    """
    if not os.path.isfile(MODEL_V0_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_V0_PATH}. Run training first.")
    if not os.path.isfile(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}. Run training first.")

    model = load_model(MODEL_V0_PATH)
    scaler = utils.load_scaler(SCALER_PATH)

    upcoming = fetch_schedule_for_3_days(from_date=None)
    if not upcoming:
        logger.info("China version: No upcoming games in the next 3 days.")
        return []

    past_games = _load_all_training_games()
    X = build_features_for_inference(upcoming, past_games)
    X_scaled = scaler.transform(X)
    probs = predict(model, X_scaled.astype("float32"))

    results = []
    for i, game in enumerate(upcoming):
        p = float(probs[i]) if i < len(probs) else 0.5
        winner = game["home_team_abbr"] if p >= config.HOME_WIN_THRESHOLD else game["away_team_abbr"]
        results.append({
            "game_date": game["game_date"],
            "home": game["home_team_abbr"],
            "away": game["away_team_abbr"],
            "P_home_win": round(p, 4),
            "predicted_winner": winner,
        })
        print(f"{game['game_date']} | {game['home_team_abbr']} vs {game['away_team_abbr']} | P(home)={p:.2%} -> {winner}")

    out_df = pd.DataFrame(results)
    out_df.to_csv(PREDICTIONS_PATH, index=False)
    logger.info("Predictions written to %s", PREDICTIONS_PATH)

    return results


def run_phase1() -> dict:
    """Full Phase 1 China version: train, then predict (schedule from local CSV or China URL only). Returns training summary."""
    summary = run_training()
    run_prediction()
    return summary
