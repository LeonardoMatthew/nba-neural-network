"""
Phase 1: Optuna hyperparameter tuning for sub-models.

Searches per-group (strength, context, efficiency) and saves best params to best_hparams.json.
"""

import json
import logging
import os
from typing import Any

import numpy as np
import torch

from src import config
from src.phase1_build.runner import _load_all_training_games
from src.phase1_build.features import build_features_for_training
from src.phase1_build.multi_model import SubModelMLP, _feature_indices_for_group

logger = logging.getLogger(__name__)

BEST_HPARAMS_PATH = os.path.join(config.CHECKPOINTS_DIR, "best_hparams.json")


def _get_train_val_split():
    """Load games, build features, time-based split. Returns (X_train, y_train, X_val, y_val)."""
    games = _load_all_training_games()
    if games.empty:
        raise ValueError("No training data in data/raw/. Run Phase 0 first.")
    X, y = build_features_for_training(games)
    if len(X) < 50:
        raise ValueError("Need at least 50 samples for tuning.")
    n = len(X)
    val_size = int(n * config.VAL_FRACTION)
    train_size = n - val_size
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:]
    y_val = y[train_size:]
    return X_train, y_train, X_val, y_val


def _tune_group(group_name: str, X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray, n_trials: int) -> dict[str, Any]:
    """Run Optuna for one sub-model group. Returns best params dict."""
    try:
        import optuna
    except ImportError:
        raise ImportError("optuna is required for tuning. Install with: pip install optuna")

    indices = _feature_indices_for_group(group_name)
    X_tr = X_train[:, indices].astype(np.float64)
    X_va = X_val[:, indices].astype(np.float64)

    def objective(trial: optuna.Trial) -> float:
        hidden = trial.suggest_categorical("hidden_layers", [[16, 8], [32, 16], [64, 32]])
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        lr = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        sm = SubModelMLP(
            group_name=group_name,
            feature_indices=indices,
            hidden_layers=list(hidden),
            dropout=dropout,
        )
        result = sm.train(
            X_full=X_train,
            y=y_train,
            X_val_full=X_val,
            y_val=y_val,
            epochs=50,
            batch_size=batch_size,
            lr=lr,
        )
        best_val = result.get("best_val_loss")
        if best_val is None:
            return float("inf")
        return best_val

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = study.best_params.copy()
    best["hidden_layers"] = [int(x) for x in best["hidden_layers"]]
    return best


def run_full_tuning(n_trials: int = 30) -> dict[str, dict[str, Any]]:
    """
    Tune each sub-model (strength, context, efficiency) with Optuna.
    Saves best_hparams.json to checkpoints.
    """
    np.random.seed(42)
    torch.manual_seed(42)
    X_train, y_train, X_val, y_val = _get_train_val_split()
    best_all = {}
    for group in ("strength", "context", "efficiency"):
        logger.info("Tuning sub-model: %s", group)
        best_all[group] = _tune_group(group, X_train, y_train, X_val, y_val, n_trials)
        logger.info("Best %s: %s", group, best_all[group])
    os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)
    with open(BEST_HPARAMS_PATH, "w") as f:
        json.dump(best_all, f, indent=2)
    logger.info("Saved best params to %s", BEST_HPARAMS_PATH)
    return best_all
