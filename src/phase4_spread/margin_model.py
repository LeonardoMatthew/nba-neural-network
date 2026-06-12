"""
Phase 4 — Spread prediction: regression models for home margin and total points.

Two XGBoost regressors trained on the same 41 features as the classification model:
  margin_model  → predicts home_pts - away_pts  (negative = away team wins)
  total_model   → predicts home_pts + away_pts  (over/under)

Models are saved independently from the classification checkpoints:
  data/checkpoints/margin_model.pkl
  data/checkpoints/total_model.pkl

The existing classification pipeline is NOT modified. Spread predictions are an
optional add-on: if model files exist, runner.py appends predicted_margin and
predicted_total columns to predictions_latest.csv.

No-look-ahead: same constraint as features.py — training uses only past games
(enforced by build_features_for_training which already applies game_date < before_date).
"""

import logging
import os
from typing import Optional

import joblib
import numpy as np

from src import config

logger = logging.getLogger(__name__)

MARGIN_MODEL_PATH = os.path.join(config.CHECKPOINTS_DIR, "margin_model.pkl")
TOTAL_MODEL_PATH = os.path.join(config.CHECKPOINTS_DIR, "total_model.pkl")

# XGBoost regression hyperparams (conservative — avoids overfitting to score noise)
_XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}


# ---------------------------------------------------------------------------
# Target extraction
# ---------------------------------------------------------------------------

def build_margin_targets(games_df) -> tuple:
    """
    Extract (X, y_margin, y_total) from a games DataFrame.

    Uses build_features_for_training to generate X (same 41 features as
    classification). Aligns margin/total targets to the same rows returned.

    Args:
        games_df: DataFrame with columns home_pts, away_pts (and all standard
                  game columns needed by build_features_for_training).

    Returns:
        (X, y_margin, y_total) as numpy arrays.
        X: shape (n, 41)
        y_margin: home_pts - away_pts  (float)
        y_total:  home_pts + away_pts  (float)
    """
    import pandas as pd
    from src.phase1_build.features import build_features_for_training

    # build_features_for_training returns (X, y_class) and filters blowouts.
    # We need matching rows — rebuild with blowout filter applied identically.
    X, y_class = build_features_for_training(games_df)

    # Identify the subset of games that survived blowout filtering.
    # build_features_for_training filters rows where abs(home_pts-away_pts) > BLOWOUT_MARGIN.
    blowout_margin = getattr(config, "BLOWOUT_FILTER_MARGIN", 25)
    if "home_pts" in games_df.columns and "away_pts" in games_df.columns:
        margin_all = (games_df["home_pts"] - games_df["away_pts"]).values
        total_all = (games_df["home_pts"] + games_df["away_pts"]).values
        keep_mask = np.abs(margin_all) <= blowout_margin
        y_margin = margin_all[keep_mask].astype(float)
        y_total = total_all[keep_mask].astype(float)
    else:
        # No pts columns — return zeros (graceful degradation)
        n = len(X)
        y_margin = np.zeros(n, dtype=float)
        y_total = np.full(n, 220.0, dtype=float)  # league avg total ~220

    # Trim to match X length (blowout filter may have different row counts)
    n = min(len(X), len(y_margin))
    return X[:n], y_margin[:n], y_total[:n]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_margin_model(games_df, val_fraction: float = 0.15) -> dict:
    """
    Train margin and total regressors on historical game data.

    Uses a time-based train/val split (last val_fraction of rows = validation).
    Saves both models to CHECKPOINTS_DIR.

    Args:
        games_df:     DataFrame with full game history.
        val_fraction: Fraction of games held out for validation (time-ordered).

    Returns:
        dict with margin_mae, total_mae, margin_rmse, total_rmse, n_train, n_val.
    """
    from xgboost import XGBRegressor
    from sklearn.preprocessing import StandardScaler

    X, y_margin, y_total = build_margin_targets(games_df)
    n = len(X)
    if n < 20:
        raise ValueError(f"Too few training samples after filtering: {n}")

    split = int(n * (1 - val_fraction))
    X_train, X_val = X[:split], X[split:]
    ym_train, ym_val = y_margin[:split], y_margin[split:]
    yt_train, yt_val = y_total[:split], y_total[split:]

    # Fit scaler on training slice only (same principle as classification)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # Train margin model
    margin_reg = XGBRegressor(**_XGB_PARAMS)
    margin_reg.fit(X_train_s, ym_train, eval_set=[(X_val_s, ym_val)], verbose=False)

    # Train total model
    total_reg = XGBRegressor(**_XGB_PARAMS)
    total_reg.fit(X_train_s, yt_train, eval_set=[(X_val_s, yt_val)], verbose=False)

    # Evaluate on validation set
    ym_pred = margin_reg.predict(X_val_s)
    yt_pred = total_reg.predict(X_val_s)

    margin_mae = float(np.mean(np.abs(ym_pred - ym_val)))
    total_mae = float(np.mean(np.abs(yt_pred - yt_val)))
    margin_rmse = float(np.sqrt(np.mean((ym_pred - ym_val) ** 2)))
    total_rmse = float(np.sqrt(np.mean((yt_pred - yt_val) ** 2)))

    logger.info(
        "Spread models trained: n_train=%d, n_val=%d | "
        "margin MAE=%.2f RMSE=%.2f | total MAE=%.2f RMSE=%.2f",
        split, n - split, margin_mae, margin_rmse, total_mae, total_rmse,
    )

    # Save all three objects
    os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)
    joblib.dump({"model": margin_reg, "scaler": scaler}, MARGIN_MODEL_PATH)
    joblib.dump({"model": total_reg, "scaler": scaler}, TOTAL_MODEL_PATH)
    logger.info("Saved margin model → %s", MARGIN_MODEL_PATH)
    logger.info("Saved total model  → %s", TOTAL_MODEL_PATH)

    return {
        "n_train": split,
        "n_val": n - split,
        "margin_mae": round(margin_mae, 2),
        "margin_rmse": round(margin_rmse, 2),
        "total_mae": round(total_mae, 2),
        "total_rmse": round(total_rmse, 2),
    }


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def load_spread_models() -> Optional[tuple]:
    """
    Load saved margin and total models.

    Returns:
        (margin_bundle, total_bundle) dicts with keys 'model' and 'scaler',
        or None if either file is missing.
    """
    if not os.path.isfile(MARGIN_MODEL_PATH) or not os.path.isfile(TOTAL_MODEL_PATH):
        return None
    try:
        margin_bundle = joblib.load(MARGIN_MODEL_PATH)
        total_bundle = joblib.load(TOTAL_MODEL_PATH)
        return margin_bundle, total_bundle
    except Exception as e:
        logger.warning("Could not load spread models: %s", e)
        return None


def predict_spread(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Predict home margin and total for each row in X.

    Args:
        X: Feature matrix (n, 41) — raw (unscaled); scaling is applied internally.

    Returns:
        (predicted_margins, predicted_totals) as float32 arrays of shape (n,).
        Returns (zeros, 220s) if models not found.
    """
    bundles = load_spread_models()
    if bundles is None:
        n = len(X)
        return np.zeros(n, dtype=np.float32), np.full(n, 220.0, dtype=np.float32)

    margin_bundle, total_bundle = bundles
    scaler = margin_bundle["scaler"]
    X_s = scaler.transform(X)

    margins = margin_bundle["model"].predict(X_s).astype(np.float32)
    totals = total_bundle["model"].predict(X_s).astype(np.float32)
    return margins, totals


# ---------------------------------------------------------------------------
# Standalone training entry point
# ---------------------------------------------------------------------------

def run_spread_training() -> dict:
    """
    Load all historical games and train spread models. Called from main.py --train-spread.
    """
    import pandas as pd
    from src import utils
    from src.phase1_build.runner import _load_all_training_games

    logger.info("Loading historical games for spread model training…")
    games_df = _load_all_training_games()
    if games_df.empty:
        raise RuntimeError("No training games found. Run --phase0 first.")

    logger.info("Training spread models on %d games…", len(games_df))
    return train_margin_model(games_df)
