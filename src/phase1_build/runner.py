"""
Phase 1: Training and inference runner.

Trains on Phase 0 data, saves model and scaler, fetches next 3 days, predicts.
"""

import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src import config
from src import utils
from src.phase1_build.features import build_features_for_inference, build_features_for_training
from src.phase1_build.network import NBAWinPredictor, load_model, predict, save_model, train_model
from src.phase1_build.scheduler import ScheduleScraper

logger = logging.getLogger(__name__)

MODEL_V0_PATH = os.path.join(config.CHECKPOINTS_DIR, "model_v0.pth")
SCALER_PATH = os.path.join(config.CHECKPOINTS_DIR, "scaler.pkl")
PREDICTIONS_PATH = os.path.join(config.CHECKPOINTS_DIR, "predictions_latest.csv")


def _load_all_training_games() -> pd.DataFrame:
    """Load all raw game CSVs, filter to game_date <= yesterday."""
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
    yesterday = config.get_yesterday_iso()
    combined = combined[combined["game_date"] <= yesterday]
    return combined.sort_values("game_date").reset_index(drop=True)


def run_training(train_cutoff_date: str | None = None, output_dir: str | None = None) -> dict:
    """
    Train model on Phase 0 data, save model_v0.pth and scaler.pkl. Returns training summary for reporting.

    If train_cutoff_date is set (e.g. "2026-01-01"), only games with game_date < train_cutoff_date
    are used for training. Use this for a fair evaluation when simulating from that date.

    If output_dir is set, save model and scaler to that directory instead of data/checkpoints/.
    """
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    games = _load_all_training_games()
    if games.empty:
        raise ValueError("No training data in data/raw/. Run Phase 0 first.")
    if train_cutoff_date:
        games = games[games["game_date"] < train_cutoff_date].sort_values("game_date").reset_index(drop=True)
        if games.empty:
            raise ValueError(f"No training data with game_date < {train_cutoff_date}. Run Phase 0 first.")
        logger.info("Training on data before %s (%d games)", train_cutoff_date, len(games))

    X, y = build_features_for_training(games)
    if len(X) == 0:
        raise ValueError("No feature rows produced from training games.")

    # Time-based split: last VAL_FRACTION = validation (rows already chronological)
    n = len(X)
    val_size = int(n * config.VAL_FRACTION)
    train_size = n - val_size
    if val_size > 0:
        X_train, X_val = X[:train_size], X[train_size:]
        y_train, y_val = y[:train_size], y[train_size:]
    else:
        X_train, y_train = X, y
        X_val, y_val = None, None

    save_dir = output_dir if output_dir is not None else config.CHECKPOINTS_DIR
    utils.ensure_dir(save_dir)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    if X_val is not None:
        X_val_scaled = scaler.transform(X_val)
    else:
        X_val_scaled = None
    scaler_path = os.path.join(save_dir, "scaler.pkl")
    utils.save_scaler(scaler, scaler_path)
    logger.info("Scaler fitted on train only and saved to %s", scaler_path)

    model = NBAWinPredictor(
        input_size=len(config.FEATURE_NAMES),
        hidden_layers=config.HIDDEN_LAYERS,
        dropout=config.DROPOUT,
    )
    train_result = train_model(
        model,
        X_train_scaled.astype(np.float32),
        y_train,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        lr=config.LEARNING_RATE,
        X_val=X_val_scaled.astype(np.float32) if X_val_scaled is not None else None,
        y_val=y_val if y_val is not None else None,
    )
    model_path = os.path.join(save_dir, "model_v0.pth")
    save_model(model, model_path)
    logger.info("Model saved to %s", model_path)

    data_min = str(games["game_date"].min())[:10] if "game_date" in games.columns and not games.empty else ""
    data_max = str(games["game_date"].max())[:10] if "game_date" in games.columns and not games.empty else ""
    summary = {
        "epochs_run": train_result["epochs_run"],
        "best_val_loss": train_result["best_val_loss"],
        "early_stopped": train_result["early_stopped"],
        "data_range_min": data_min,
        "data_range_max": data_max,
        "n_samples": len(X),
    }
    return summary


def run_prediction() -> list[dict]:
    """
    Load model and scaler, fetch next 3 days, predict.
    Returns list of prediction dicts.
    """
    if not os.path.isfile(MODEL_V0_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_V0_PATH}. Run training first.")
    if not os.path.isfile(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}. Run training first.")

    model = load_model(MODEL_V0_PATH)
    scaler = utils.load_scaler(SCALER_PATH)

    scraper = ScheduleScraper()
    upcoming = scraper.fetch_next_3_days()
    if not upcoming:
        logger.info("No upcoming games in the next 3 days.")
        return []

    past_games = _load_all_training_games()
    X = build_features_for_inference(upcoming, past_games)
    X_scaled = scaler.transform(X)
    probs = predict(model, X_scaled.astype(np.float32))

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

    # Append spread predictions (Phase 4) — optional, no-op if models not trained
    try:
        from src.phase4_spread.margin_model import predict_spread
        margins, totals = predict_spread(X)
        for i, r in enumerate(results):
            r["predicted_margin"] = round(float(margins[i]), 1) if i < len(margins) else None
            r["predicted_total"] = round(float(totals[i]), 1) if i < len(totals) else None
    except Exception as _spread_exc:
        logger.debug("Spread prediction skipped: %s", _spread_exc)

    # Write CSV
    out_df = pd.DataFrame(results)
    out_df.to_csv(PREDICTIONS_PATH, index=False)
    logger.info("Predictions written to %s", PREDICTIONS_PATH)

    return results


def run_phase1() -> dict:
    """Full Phase 1: train, then predict. Returns training summary from run_training."""
    summary = run_training()
    run_prediction()
    return summary
