"""Tests for Phase 1 network (NBAWinPredictor, train, predict, save/load)."""

import numpy as np
import pytest
import torch

from src import config
from src.phase1_build.network import (
    NBAWinPredictor,
    train_model,
    predict,
    save_model,
    load_model,
)


def test_forward_pass_shape():
    """NBAWinPredictor output shape is (batch,) after flatten."""
    model = NBAWinPredictor(
        input_size=len(config.FEATURE_NAMES),
        hidden_layers=config.HIDDEN_LAYERS,
        dropout=0.2,
    )
    batch = 4
    x = torch.randn(batch, len(config.FEATURE_NAMES))
    out = model(x)
    assert out.shape == (batch, 1)
    flat = out.detach().cpu().numpy().flatten()
    assert flat.shape == (batch,)


def test_output_range():
    """Predict returns probabilities in [0, 1]."""
    model = NBAWinPredictor(input_size=7, hidden_layers=[32, 16], dropout=0.2)
    X = np.random.randn(10, 7).astype(np.float32)
    probs = predict(model, X)
    assert probs.shape == (10,)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_train_model_returns_expected_keys():
    """train_model returns dict with epochs_run, best_val_loss, early_stopped, loss_history."""
    model = NBAWinPredictor(input_size=7, hidden_layers=[8, 4], dropout=0.2)
    X = np.random.randn(50, 7).astype(np.float32)
    y = (np.random.rand(50) > 0.5).astype(np.float32)
    result = train_model(model, X, y, epochs=2, batch_size=16, lr=1e-3)
    assert "epochs_run" in result
    assert "loss_history" in result
    assert "early_stopped" in result
    assert result["epochs_run"] == 2


def test_save_load_roundtrip(tmp_path):
    """Save model, load, predict same output."""
    model = NBAWinPredictor(
        input_size=7,
        hidden_layers=config.HIDDEN_LAYERS,
        dropout=config.DROPOUT,
    )
    X = np.random.randn(5, 7).astype(np.float32)
    p_before = predict(model, X)
    path = str(tmp_path / "model.pth")
    save_model(model, path)
    loaded = load_model(path, input_size=7)
    p_after = predict(loaded, X)
    np.testing.assert_allclose(p_before, p_after, rtol=1e-5)
