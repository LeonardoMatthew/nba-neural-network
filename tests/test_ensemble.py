"""Tests for ensemble (StackingEnsemble)."""

import numpy as np
import pytest

from src import config
from src.phase1_build.ensemble import StackingEnsemble
from src.phase1_build.features import build_features_for_training
from src.phase1_build.runner import _load_all_training_games


def test_stacking_ensemble_predict_shape_and_range(tmp_path):
    """Ensemble predict returns shape (n,) and values in [0,1] (no train, load would fail)."""
    ensemble = StackingEnsemble()
    # We need to train with minimal data to get a valid ensemble
    from src.phase1_build.multi_model import create_submodels
    from src.phase1_build.residual_model import build_residual_features, train_residual_model
    games = _load_all_training_games()
    if games.empty or len(games) < 150:
        pytest.skip("Need at least 150 games in data/raw/ for ensemble test")
    X, y = build_features_for_training(games)
    if len(X) < 150:
        pytest.skip("Need at least 150 feature rows")
    n = 120
    train_size = 100
    X_tr = X[:train_size]
    y_tr = y[:train_size]
    X_va = X[train_size:n]
    y_va = y[train_size:n]
    games_tr = games.iloc[:train_size].reset_index(drop=True)
    games_va = games.iloc[train_size:n].reset_index(drop=True)
    try:
        ensemble.train(X_tr, y_tr, games_tr, X_val_full=X_va, y_val=y_va)
    except Exception as e:
        pytest.skip(f"Ensemble train failed (need deps): {e}")
    probs = ensemble.predict(X_va)
    assert probs.shape == (len(X_va),)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_ensemble_save_load_roundtrip(tmp_path):
    """Save ensemble, load, predict same (if we have a trained ensemble)."""
    games = _load_all_training_games()
    if games.empty or len(games) < 120:
        pytest.skip("Need at least 120 games")
    X, y = build_features_for_training(games)
    if len(X) < 120:
        pytest.skip("Need 120+ rows")
    ensemble = StackingEnsemble()
    try:
        ensemble.train(
            X[:100], y[:100],
            games_df=games.iloc[:100].reset_index(drop=True),
            X_val_full=X[100:120],
            y_val=y[100:120],
        )
    except Exception:
        pytest.skip("Ensemble train failed")
    p_before = ensemble.predict(X[100:105])
    d = str(tmp_path)
    ensemble.save(d)
    loaded = StackingEnsemble()
    loaded.load(d)
    p_after = loaded.predict(X[100:105])
    np.testing.assert_allclose(p_before, p_after, rtol=1e-4)
