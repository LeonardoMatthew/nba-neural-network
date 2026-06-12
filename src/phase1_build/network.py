"""
Phase 1: PyTorch neural network for NBA game outcome prediction.

MLP with configurable hidden layers, outputs home win probability (sigmoid).
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src import config


class NBAWinPredictor(nn.Module):
    """MLP for binary home-win prediction."""

    def __init__(
        self,
        input_size: int,
        hidden_layers: list[int],
        dropout: float = 0.2,
    ):
        super().__init__()
        layers = []
        in_dim = input_size
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))


def train_model(
    model: NBAWinPredictor,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> dict:
    """Train model with BCE loss and Adam. Optional validation, early stopping, LR scheduler.

    Returns dict with:
        epochs_run: number of epochs actually executed,
        best_val_loss: best validation loss (None if no validation),
        early_stopped: True if stopped by patience,
        loss_history: list of train losses per epoch.
    """
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY
    )
    criterion = nn.BCELoss()
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE,
    )

    X_t = torch.from_numpy(X).float()
    y_t = torch.from_numpy(y).float().unsqueeze(1)
    X_val_t = torch.from_numpy(X_val).float() if X_val is not None else None
    y_val_t = torch.from_numpy(y_val).float().unsqueeze(1) if y_val is not None else None

    n = len(X)
    losses = []
    best_val_loss = float("inf")
    best_state: Optional[dict] = None
    epochs_without_improvement = 0
    early_stopped = False

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            x_batch = X_t[idx]
            y_batch = y_t[idx]
            optimizer.zero_grad()
            out = model(x_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        avg_loss = epoch_loss / max(1, n_batches)
        losses.append(avg_loss)

        val_loss = None
        if X_val_t is not None and y_val_t is not None:
            model.eval()
            with torch.no_grad():
                out_val = model(X_val_t)
                val_loss = criterion(out_val, y_val_t).item()
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                early_stopped = True
                break
        else:
            scheduler.step(avg_loss)

    if config.RESTORE_BEST_WEIGHTS and best_state is not None:
        model.load_state_dict(best_state)

    epochs_run = len(losses)
    return {
        "epochs_run": epochs_run,
        "best_val_loss": best_val_loss if X_val is not None else None,
        "early_stopped": early_stopped,
        "loss_history": losses,
    }


def predict(model: NBAWinPredictor, X: np.ndarray) -> np.ndarray:
    """Return home-win probabilities for each row."""
    model.eval()
    with torch.no_grad():
        X_t = torch.from_numpy(X).float()
        out = model(X_t)
    return out.cpu().numpy().flatten()


def save_model(model: NBAWinPredictor, path: str) -> None:
    """Save model state dict."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(path: str, input_size: Optional[int] = None) -> NBAWinPredictor:
    """Load model from checkpoint. Uses config for architecture if input_size not given."""
    input_size = input_size or len(config.FEATURE_NAMES)
    model = NBAWinPredictor(
        input_size=input_size,
        hidden_layers=config.HIDDEN_LAYERS,
        dropout=config.DROPOUT,
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model
