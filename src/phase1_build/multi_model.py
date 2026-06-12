"""
Phase 1: Multi-model architecture — 3 sub-MLPs (Strength, Context, Efficiency).

Each sub-model sees a subset of the 22 features to reduce overfitting.
Uses small architecture [32, 16] per sub-model.
"""

import logging
import os
from typing import Optional

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src import config
from src import utils
from src.phase1_build.network import NBAWinPredictor, train_model, predict

logger = logging.getLogger(__name__)

# Map group name -> list of feature names (from config)
FEATURE_GROUPS = {
    "strength": config.FEATURE_GROUP_STRENGTH,
    "context": config.FEATURE_GROUP_CONTEXT,
    "efficiency": config.FEATURE_GROUP_EFFICIENCY,
}


def _feature_indices_for_group(group_name: str) -> list[int]:
    """Return column indices into full 22-feature matrix for this group."""
    names = FEATURE_GROUPS.get(group_name, [])
    return [config.FEATURE_NAMES.index(n) for n in names if n in config.FEATURE_NAMES]


class SubModelMLP:
    """
    One sub-model: slices a feature group from the full X matrix, scales, trains a small MLP.
    """

    def __init__(
        self,
        group_name: str,
        feature_indices: Optional[list[int]] = None,
        hidden_layers: Optional[list[int]] = None,
        dropout: float = None,
    ):
        self.group_name = group_name
        self.feature_indices = feature_indices or _feature_indices_for_group(group_name)
        self.input_size = len(self.feature_indices)
        self.hidden_layers = hidden_layers or list(config.SUBMODEL_HIDDEN_LAYERS)
        self.dropout = dropout if dropout is not None else config.SUBMODEL_DROPOUT
        self.model = NBAWinPredictor(
            input_size=self.input_size,
            hidden_layers=self.hidden_layers,
            dropout=self.dropout,
        )
        self.scaler = StandardScaler()

    def _slice(self, X_full: np.ndarray) -> np.ndarray:
        """Extract this group's columns from full feature matrix."""
        return X_full[:, self.feature_indices].astype(np.float64)

    def train(
        self,
        X_full: np.ndarray,
        y: np.ndarray,
        X_val_full: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = None,
        batch_size: int = None,
        lr: float = None,
    ) -> dict:
        """Train on this group's features. Fits scaler on train only."""
        X = self._slice(X_full)
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X).astype(np.float32)

        X_val_scaled = None
        if X_val_full is not None and y_val is not None:
            X_val = self._slice(X_val_full)
            X_val_scaled = self.scaler.transform(X_val).astype(np.float32)

        epochs = epochs or config.EPOCHS
        batch_size = batch_size or config.BATCH_SIZE
        lr = lr or config.LEARNING_RATE

        result = train_model(
            self.model,
            X_scaled,
            y,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            X_val=X_val_scaled,
            y_val=y_val,
        )
        logger.info(
            "SubModel %s: epochs_run=%s, best_val_loss=%s",
            self.group_name,
            result["epochs_run"],
            result.get("best_val_loss"),
        )
        return result

    def fine_tune(
        self,
        X_full_new: np.ndarray,
        y_new: np.ndarray,
        epochs: int = 20,
        lr: float = 5e-5,
    ) -> None:
        """Incremental fine-tune on new games. Uses existing scaler (no refit)."""
        X = self._slice(X_full_new)
        X_scaled = self.scaler.transform(X).astype(np.float32)
        train_model(
            self.model,
            X_scaled,
            y_new,
            epochs=epochs,
            batch_size=min(32, len(y_new)),
            lr=lr,
        )

    def predict(self, X_full: np.ndarray) -> np.ndarray:
        """Return home-win probabilities for this sub-model."""
        X = self._slice(X_full)
        X_scaled = self.scaler.transform(X).astype(np.float32)
        return predict(self.model, X_scaled)

    def save(self, directory: str) -> None:
        """Save model state dict and scaler for this sub-model."""
        utils.ensure_dir(directory)
        path = os.path.join(directory, f"submodel_{self.group_name}.pth")
        torch.save(self.model.state_dict(), path)
        scaler_path = os.path.join(directory, f"scaler_{self.group_name}.pkl")
        utils.save_scaler(self.scaler, scaler_path)

    def load(self, directory: str) -> None:
        """Load model state dict and scaler."""
        path = os.path.join(directory, f"submodel_{self.group_name}.pth")
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        scaler_path = os.path.join(directory, f"scaler_{self.group_name}.pkl")
        self.scaler = utils.load_scaler(scaler_path)


def create_submodels(
    hidden_layers_per_group: Optional[dict[str, list[int]]] = None,
    dropout_per_group: Optional[dict[str, float]] = None,
) -> dict[str, SubModelMLP]:
    """Create the 3 sub-models (strength, context, efficiency)."""
    hidden_layers_per_group = hidden_layers_per_group or {}
    dropout_per_group = dropout_per_group or {}
    submodels = {}
    for name in ("strength", "context", "efficiency"):
        submodels[name] = SubModelMLP(
            group_name=name,
            hidden_layers=hidden_layers_per_group.get(name, list(config.SUBMODEL_HIDDEN_LAYERS)),
            dropout=dropout_per_group.get(name, config.SUBMODEL_DROPOUT),
        )
    return submodels
