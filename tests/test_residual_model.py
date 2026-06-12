"""Tests for residual_model (build_residual_features, XGBoost params)."""

import numpy as np
import pandas as pd
import pytest

from src.phase1_build.residual_model import (
    build_residual_features,
    train_residual_model,
    XGBOOST_PARAMS,
)


def _minimal_games_df(n: int) -> pd.DataFrame:
    """Minimal games DataFrame with required columns."""
    return pd.DataFrame({
        "game_date": [f"2024-01-{i:02d}" for i in range(1, n + 1)],
        "home_team_id": [1, 2] * (n // 2) + [1] * (n % 2),
        "away_team_id": [2, 1] * (n // 2) + [2] * (n % 2),
        "home_pts": [100 + i for i in range(n)],
        "away_pts": [98 + i for i in range(n)],
    })


def test_residual_features_shape():
    """build_residual_features returns (n, 13) for n games."""
    n = 30
    games = _minimal_games_df(n)
    y = (np.random.rand(n) > 0.5).astype(np.float64)
    oof_s = np.random.rand(n).astype(np.float64)
    oof_c = np.random.rand(n).astype(np.float64)
    oof_e = np.random.rand(n).astype(np.float64)
    X_res = build_residual_features(games, y, oof_s, oof_c, oof_e)
    assert X_res.shape == (n, 13)


def test_residual_features_no_nans():
    """Residual feature matrix has no NaNs."""
    n = 30
    games = _minimal_games_df(n)
    y = np.zeros(n, dtype=np.float64)
    oof_s = np.random.rand(n).astype(np.float64)
    oof_c = np.random.rand(n).astype(np.float64)
    oof_e = np.random.rand(n).astype(np.float64)
    X_res = build_residual_features(games, y, oof_s, oof_c, oof_e)
    assert not np.isnan(X_res).any()


def test_xgboost_regularization_params():
    """XGBOOST_PARAMS includes anti-overfit settings."""
    assert XGBOOST_PARAMS["max_depth"] == 4
    assert XGBOOST_PARAMS["min_child_weight"] == 10
    assert "reg_alpha" in XGBOOST_PARAMS
    assert "reg_lambda" in XGBOOST_PARAMS
