"""Tests for baselines (AlwaysHome, ELO, LR, RF, XGBoost, run_model_comparison)."""

import numpy as np
import pytest

from src.phase1_build.baselines import (
    AlwaysHomeBaseline,
    EloBaseline,
    LogisticRegressionBaseline,
    RandomForestBaseline,
    XGBoostBaseline,
    run_model_comparison,
)


def test_always_home_accuracy():
    """When home always wins, AlwaysHome has 100% accuracy."""
    bl = AlwaysHomeBaseline()
    X = np.random.randn(10, 22)
    y = np.ones(10, dtype=np.float32)
    bl.train(X, y)
    out = bl.evaluate(X, y)
    assert out["accuracy"] == 1.0


def test_logistic_regression_runs():
    """LogisticRegression baseline trains and evaluates without error."""
    bl = LogisticRegressionBaseline()
    X_train = np.random.randn(50, 22).astype(np.float64)
    y_train = (np.random.rand(50) > 0.5).astype(np.float32)
    X_val = np.random.randn(20, 22).astype(np.float64)
    y_val = (np.random.rand(20) > 0.5).astype(np.float32)
    bl.train(X_train, y_train)
    out = bl.evaluate(X_val, y_val)
    assert "accuracy" in out
    assert 0 <= out["accuracy"] <= 1


def test_random_forest_runs():
    """RandomForest baseline trains and evaluates without error."""
    bl = RandomForestBaseline()
    X_train = np.random.randn(50, 22).astype(np.float64)
    y_train = (np.random.rand(50) > 0.5).astype(np.float32)
    X_val = np.random.randn(20, 22).astype(np.float64)
    y_val = (np.random.rand(20) > 0.5).astype(np.float32)
    bl.train(X_train, y_train)
    out = bl.evaluate(X_val, y_val)
    assert "accuracy" in out
    assert 0 <= out["accuracy"] <= 1


def test_xgboost_runs():
    """XGBoost baseline trains and evaluates without error (if installed)."""
    try:
        bl = XGBoostBaseline()
    except ImportError:
        pytest.skip("xgboost not installed")
    X_train = np.random.randn(50, 22).astype(np.float64)
    y_train = (np.random.rand(50) > 0.5).astype(np.float32)
    X_val = np.random.randn(20, 22).astype(np.float64)
    y_val = (np.random.rand(20) > 0.5).astype(np.float32)
    bl.train(X_train, y_train)
    out = bl.evaluate(X_val, y_val)
    assert "accuracy" in out
    assert 0 <= out["accuracy"] <= 1


def test_model_comparison_keys():
    """run_model_comparison returns dict with expected model keys."""
    X_train = np.random.randn(60, 22).astype(np.float64)
    y_train = (np.random.rand(60) > 0.5).astype(np.float32)
    X_val = np.random.randn(20, 22).astype(np.float64)
    y_val = (np.random.rand(20) > 0.5).astype(np.float32)
    result = run_model_comparison(X_train, y_train, X_val, y_val)
    for key in ("always_home", "elo", "logistic_regression", "random_forest", "xgboost"):
        assert key in result
        assert "accuracy" in result[key]
