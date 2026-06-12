"""Tests for evaluation_metrics (compute_full_metrics)."""

import numpy as np
import pytest

from src.evaluation_metrics import compute_full_metrics


def test_perfect_predictions():
    """When predictions are perfect, brier and log loss are 0, accuracy 1."""
    y_true = np.array([0, 1, 0, 1], dtype=np.float64)
    y_prob = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    m = compute_full_metrics(y_true, y_prob)
    assert m["accuracy"] == 1.0
    assert m["brier_score"] == 0.0
    assert m["log_loss"] < 1e-10  # numerically near 0


def test_random_predictions():
    """Random 0.5 probs give accuracy ~0.5, brier ~0.25."""
    np.random.seed(42)
    y_true = (np.random.rand(200) > 0.5).astype(np.float64)
    y_prob = np.full(200, 0.5, dtype=np.float64)
    m = compute_full_metrics(y_true, y_prob)
    assert 0.4 <= m["accuracy"] <= 0.6
    assert 0.2 <= m["brier_score"] <= 0.3


def test_calibration_buckets_count():
    """Calibration has 10 buckets."""
    y_true = np.array([0, 1, 0, 1] * 5)
    y_prob = np.linspace(0.05, 0.95, 20)
    m = compute_full_metrics(y_true, y_prob)
    assert len(m["calibration"]) == 10


def test_accuracy_by_confidence_keys():
    """accuracy_by_confidence has all threshold keys."""
    y_true = np.array([0, 1, 0, 1], dtype=np.float64)
    y_prob = np.array([0.2, 0.8, 0.3, 0.7], dtype=np.float64)
    m = compute_full_metrics(y_true, y_prob)
    ac = m["accuracy_by_confidence"]
    for key in ("all", "above_60", "above_70", "above_80"):
        assert key in ac
        assert "accuracy" in ac[key]
        assert "count" in ac[key]
