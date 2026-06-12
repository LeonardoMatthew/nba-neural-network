"""
Phase 1: Residual / variance model (Model 2).

Builds features from what the sub-models miss, using out-of-fold predictions.
Trains a regularized XGBoost to reduce overfitting.
"""

import logging
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from src import config
from src import utils

logger = logging.getLogger(__name__)

RESIDUAL_ROLLING_WINDOW = 10
CLOSE_GAME_MARGIN = 5
XGBOOST_PARAMS = {
    "max_depth": 4,
    "n_estimators": 100,
    "min_child_weight": 10,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "learning_rate": 0.1,
    "eval_metric": "logloss",
    "random_state": 42,
}


def build_residual_features(
    games_df: pd.DataFrame,
    y_true: np.ndarray,
    oof_strength: np.ndarray,
    oof_context: np.ndarray,
    oof_efficiency: np.ndarray,
) -> np.ndarray:
    """
    Build residual/variance features from OOF sub-model predictions and game data.

    Args:
        games_df: DataFrame with game_date, home_team_id, away_team_id, home_pts, away_pts (chronological).
        y_true: (n,) actual home win (1/0).
        oof_strength, oof_context, oof_efficiency: (n,) out-of-fold probabilities from each sub-model.

    Returns:
        X_residual: (n, n_residual_features) float array.
    """
    games_df = games_df.sort_values("game_date").reset_index(drop=True)
    n = len(games_df)
    if n == 0:
        return np.zeros((0, 13), dtype=np.float64)

    # Per-team history: list of (game_date, res_str, res_ctx, res_eff, pts, margin, close)
    team_history: dict[int, list[tuple]] = defaultdict(list)
    h2h_residuals: dict[tuple, list[float]] = defaultdict(list)

    feature_rows = []
    for i in range(n):
        row = games_df.iloc[i]
        gd = str(row["game_date"])[:10]
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])
        home_pts = float(row.get("home_pts", 0) or 0)
        away_pts = float(row.get("away_pts", 0) or 0)
        y = float(y_true[i])
        p_str = float(oof_strength[i])
        p_ctx = float(oof_context[i])
        p_eff = float(oof_efficiency[i])

        res_str = y - p_str
        res_ctx = y - p_ctx
        res_eff = y - p_eff
        margin_home = home_pts - away_pts
        margin_away = away_pts - home_pts
        close = 1.0 if abs(margin_home) < CLOSE_GAME_MARGIN else 0.0

        def rolling_residual(hist: list, idx: int) -> float:
            if len(hist) < 2:
                return 0.0
            recent = hist[-RESIDUAL_ROLLING_WINDOW:]
            return sum(t[idx] for t in recent) / len(recent)

        def rolling_std_pts(hist: list, idx: int) -> float:
            if len(hist) < 2:
                return 0.0
            recent = hist[-RESIDUAL_ROLLING_WINDOW:]
            vals = [t[idx] for t in recent]
            return float(np.std(vals))

        def rolling_slope(hist: list, idx: int) -> float:
            if len(hist) < 3:
                return 0.0
            recent = hist[-RESIDUAL_ROLLING_WINDOW:]
            vals = [t[idx] for t in recent]
            x = np.arange(len(vals), dtype=np.float64)
            if np.var(vals) < 1e-10:
                return 0.0
            slope = np.polyfit(x, vals, 1)[0]
            return float(slope)

        def rolling_close_ratio(hist: list) -> float:
            if len(hist) < 2:
                return 0.5
            recent = hist[-RESIDUAL_ROLLING_WINDOW:]
            return sum(t[6] for t in recent) / len(recent)

        home_hist = team_history[home_id]
        away_hist = team_history[away_id]

        res_str_home = rolling_residual(home_hist, 1) if home_hist else 0.0
        res_str_away = rolling_residual(away_hist, 1) if away_hist else 0.0
        res_ctx_home = rolling_residual(home_hist, 2) if home_hist else 0.0
        res_ctx_away = rolling_residual(away_hist, 2) if away_hist else 0.0
        res_eff_home = rolling_residual(home_hist, 3) if home_hist else 0.0
        res_eff_away = rolling_residual(away_hist, 3) if away_hist else 0.0
        home_pts_vol = rolling_std_pts(home_hist, 4) if home_hist else 0.0
        away_pts_vol = rolling_std_pts(away_hist, 4) if away_hist else 0.0
        home_margin_trend = rolling_slope(home_hist, 5) if home_hist else 0.0
        away_margin_trend = rolling_slope(away_hist, 5) if away_hist else 0.0
        home_consistency = rolling_close_ratio(home_hist) if home_hist else 0.5
        away_consistency = rolling_close_ratio(away_hist) if away_hist else 0.5

        key = (min(home_id, away_id), max(home_id, away_id))
        h2h_errors = h2h_residuals[key]
        matchup_residual = np.mean(h2h_errors) if h2h_errors else 0.0
        h2h_residuals[key].append(abs(y - (p_str + p_ctx + p_eff) / 3.0))

        feature_rows.append([
            res_str_home, res_str_away,
            res_ctx_home, res_ctx_away,
            res_eff_home, res_eff_away,
            home_pts_vol, away_pts_vol,
            home_margin_trend, away_margin_trend,
            matchup_residual,
            home_consistency, away_consistency,
        ])

        home_hist.append((gd, res_str, res_ctx, res_eff, home_pts, margin_home, close))
        away_hist.append((gd, res_ctx, res_str, res_eff, away_pts, margin_away, close))

    return np.array(feature_rows, dtype=np.float64)


def _rolling_residual(hist: list, idx: int) -> float:
    if len(hist) < 2:
        return 0.0
    recent = hist[-RESIDUAL_ROLLING_WINDOW:]
    return sum(t[idx] for t in recent) / len(recent)


def _rolling_std_pts(hist: list, idx: int) -> float:
    if len(hist) < 2:
        return 0.0
    recent = hist[-RESIDUAL_ROLLING_WINDOW:]
    vals = [t[idx] for t in recent]
    return float(np.std(vals))


def _rolling_slope(hist: list, idx: int) -> float:
    if len(hist) < 3:
        return 0.0
    recent = hist[-RESIDUAL_ROLLING_WINDOW:]
    vals = [t[idx] for t in recent]
    x = np.arange(len(vals), dtype=np.float64)
    if np.var(vals) < 1e-10:
        return 0.0
    slope = np.polyfit(x, vals, 1)[0]
    return float(slope)


def _rolling_close_ratio(hist: list) -> float:
    if len(hist) < 2:
        return 0.5
    recent = hist[-RESIDUAL_ROLLING_WINDOW:]
    return sum(t[6] for t in recent) / len(recent)


def build_residual_state_from_past(
    past_games_df: pd.DataFrame,
    y_true: np.ndarray,
    oof_strength: np.ndarray,
    oof_context: np.ndarray,
    oof_efficiency: np.ndarray,
) -> tuple[dict, dict]:
    """
    Build team_history and h2h_residuals from past games (with outcomes).
    Use the returned state in build_residual_features_for_inference for window games.

    Returns:
        (team_history, h2h_residuals) - same structure as inside build_residual_features.
    """
    past_games_df = past_games_df.sort_values("game_date").reset_index(drop=True)
    n = len(past_games_df)
    team_history: dict[int, list[tuple]] = defaultdict(list)
    h2h_residuals: dict[tuple, list[float]] = defaultdict(list)
    for i in range(n):
        row = past_games_df.iloc[i]
        gd = str(row["game_date"])[:10]
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])
        home_pts = float(row.get("home_pts", 0) or 0)
        away_pts = float(row.get("away_pts", 0) or 0)
        y = float(y_true[i])
        p_str = float(oof_strength[i])
        p_ctx = float(oof_context[i])
        p_eff = float(oof_efficiency[i])
        res_str = y - p_str
        res_ctx = y - p_ctx
        res_eff = y - p_eff
        margin_home = home_pts - away_pts
        margin_away = away_pts - home_pts
        close = 1.0 if abs(margin_home) < CLOSE_GAME_MARGIN else 0.0
        key = (min(home_id, away_id), max(home_id, away_id))
        h2h_residuals[key].append(abs(y - (p_str + p_ctx + p_eff) / 3.0))
        team_history[home_id].append((gd, res_str, res_ctx, res_eff, home_pts, margin_home, close))
        team_history[away_id].append((gd, res_ctx, res_str, res_eff, away_pts, margin_away, close))
    return team_history, h2h_residuals


def build_residual_features_for_inference(
    window_games: pd.DataFrame | list[dict],
    team_history: dict,
    h2h_residuals: dict,
) -> np.ndarray:
    """
    Build 13-dim residual features for window games from pre-built state (no labels).
    State must be built from past games via build_residual_state_from_past.
    Does not update state.
    """
    if isinstance(window_games, list):
        if not window_games:
            return np.zeros((0, 13), dtype=np.float64)
        games_df = pd.DataFrame(window_games)
    else:
        games_df = window_games.copy()
    games_df = games_df.reset_index(drop=True)
    n = len(games_df)
    feature_rows = []
    for i in range(n):
        row = games_df.iloc[i]
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])
        home_hist = team_history.get(home_id, [])
        away_hist = team_history.get(away_id, [])
        res_str_home = _rolling_residual(home_hist, 1)
        res_str_away = _rolling_residual(away_hist, 1)
        res_ctx_home = _rolling_residual(home_hist, 2)
        res_ctx_away = _rolling_residual(away_hist, 2)
        res_eff_home = _rolling_residual(home_hist, 3)
        res_eff_away = _rolling_residual(away_hist, 3)
        home_pts_vol = _rolling_std_pts(home_hist, 4)
        away_pts_vol = _rolling_std_pts(away_hist, 4)
        home_margin_trend = _rolling_slope(home_hist, 5)
        away_margin_trend = _rolling_slope(away_hist, 5)
        key = (min(home_id, away_id), max(home_id, away_id))
        h2h_errors = h2h_residuals.get(key, [])
        matchup_residual = float(np.mean(h2h_errors)) if h2h_errors else 0.0
        home_consistency = _rolling_close_ratio(home_hist)
        away_consistency = _rolling_close_ratio(away_hist)
        feature_rows.append([
            res_str_home, res_str_away,
            res_ctx_home, res_ctx_away,
            res_eff_home, res_eff_away,
            home_pts_vol, away_pts_vol,
            home_margin_trend, away_margin_trend,
            matchup_residual,
            home_consistency, away_consistency,
        ])
    return np.array(feature_rows, dtype=np.float64)


def update_residual_state(
    team_history: dict,
    h2h_residuals: dict,
    games_df: pd.DataFrame,
    y_true: np.ndarray,
    oof_strength: np.ndarray,
    oof_context: np.ndarray,
    oof_efficiency: np.ndarray,
) -> None:
    """
    Update team_history and h2h_residuals in place with new games (e.g. after a simulation window).
    """
    games_df = games_df.sort_values("game_date").reset_index(drop=True)
    for i in range(len(games_df)):
        row = games_df.iloc[i]
        gd = str(row["game_date"])[:10]
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])
        home_pts = float(row.get("home_pts", 0) or 0)
        away_pts = float(row.get("away_pts", 0) or 0)
        y = float(y_true[i])
        p_str = float(oof_strength[i])
        p_ctx = float(oof_context[i])
        p_eff = float(oof_efficiency[i])
        res_str = y - p_str
        res_ctx = y - p_ctx
        res_eff = y - p_eff
        margin_home = home_pts - away_pts
        margin_away = away_pts - home_pts
        close = 1.0 if abs(margin_home) < CLOSE_GAME_MARGIN else 0.0
        key = (min(home_id, away_id), max(home_id, away_id))
        h2h_residuals.setdefault(key, []).append(abs(y - (p_str + p_ctx + p_eff) / 3.0))
        team_history.setdefault(home_id, []).append((gd, res_str, res_ctx, res_eff, home_pts, margin_home, close))
        team_history.setdefault(away_id, []).append((gd, res_ctx, res_str, res_eff, away_pts, margin_away, close))


def train_residual_model(
    X_residual: np.ndarray,
    y: np.ndarray,
    X_val_residual: np.ndarray = None,
    y_val: np.ndarray = None,
) -> object:
    """
    Train XGBoost on residual features with strong regularization.
    Returns fitted classifier.
    """
    try:
        import xgboost as xgb
    except ImportError:
        raise ImportError("xgboost is required for residual model. Install with: pip install xgboost")

    params = dict(XGBOOST_PARAMS)
    model = xgb.XGBClassifier(**params)

    if X_val_residual is not None and y_val is not None and len(X_val_residual) > 0:
        model.fit(
            X_residual,
            y,
            eval_set=[(X_val_residual, y_val)],
            verbose=False,
        )
    else:
        model.fit(X_residual, y, verbose=False)

    return model


def save_residual_model(model: object, path: str) -> None:
    """Save XGBoost model (joblib)."""
    import joblib
    utils.ensure_dir(os.path.dirname(path))
    joblib.dump(model, path)


def load_residual_model(path: str) -> object:
    """Load XGBoost model."""
    import joblib
    return joblib.load(path)
