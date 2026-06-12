"""Tests for multi_model (SubModelMLP, create_submodels)."""

import numpy as np
import pytest

from src import config
from src.phase1_build.multi_model import SubModelMLP, create_submodels, _feature_indices_for_group


def test_feature_indices_for_group():
    """Each group returns valid indices into FEATURE_NAMES."""
    for name in ("strength", "context", "efficiency"):
        idx = _feature_indices_for_group(name)
        assert len(idx) > 0
        assert all(0 <= i < len(config.FEATURE_NAMES) for i in idx)


def test_submodel_mlp_train_predict_shape():
    """SubModelMLP trains and predict returns correct shape and range."""
    sm = SubModelMLP(group_name="strength")
    n = 60
    X_full = np.random.randn(n, len(config.FEATURE_NAMES)).astype(np.float64)
    y = (np.random.rand(n) > 0.5).astype(np.float32)
    X_val = np.random.randn(20, len(config.FEATURE_NAMES)).astype(np.float64)
    y_val = (np.random.rand(20) > 0.5).astype(np.float32)
    sm.train(X_full, y, X_val_full=X_val, y_val=y_val, epochs=3)
    probs = sm.predict(X_full)
    assert probs.shape == (n,)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_create_submodels():
    """create_submodels returns 3 sub-models."""
    submodels = create_submodels()
    assert set(submodels.keys()) == {"strength", "context", "efficiency"}
    for name, sm in submodels.items():
        assert isinstance(sm, SubModelMLP)
        assert sm.group_name == name
