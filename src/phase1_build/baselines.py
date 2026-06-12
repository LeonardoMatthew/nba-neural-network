"""
Phase 1: Baseline models for comparison (Always Home, ELO, LR, RF, XGBoost).
"""

import logging
from typing import Optional

import numpy as np

from src import config

logger = logging.getLogger(__name__)


class AlwaysHomeBaseline:
    """Always predicts home win (P=1.0)."""

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        pass

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        preds = np.ones(len(X_test), dtype=np.float32)
        correct = (preds == y_test).sum()
        return {"accuracy": float(correct / len(y_test)), "predictions": preds}


class EloBaseline:
    """Predict home win if elo_diff > 0. Requires elo_diff column index."""

    def __init__(self, elo_diff_idx: Optional[int] = None):
        self.elo_diff_idx = elo_diff_idx
        if self.elo_diff_idx is None and "elo_diff" in config.FEATURE_NAMES:
            self.elo_diff_idx = config.FEATURE_NAMES.index("elo_diff")

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        pass

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        if self.elo_diff_idx is None:
            preds = np.ones(len(X_test), dtype=np.float32) * 0.5
        else:
            elo = X_test[:, self.elo_diff_idx]
            preds = (elo > 0).astype(np.float32)
        correct = ((preds >= 0.5) == (y_test >= 0.5)).sum()
        return {"accuracy": float(correct / len(y_test)), "predictions": preds}


class LogisticRegressionBaseline:
    """Sklearn LogisticRegression on full feature matrix."""

    def __init__(self) -> None:
        self.model = None

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression(max_iter=1000, random_state=42)
        self.model.fit(X_train, y_train)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        if self.model is None:
            raise RuntimeError("Train first")
        preds = self.model.predict(X_test).astype(np.float32)
        correct = (preds == y_test).sum()
        return {"accuracy": float(correct / len(y_test)), "predictions": preds}


class RandomForestBaseline:
    """Sklearn RandomForest on full feature matrix."""

    def __init__(self) -> None:
        self.model = None

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        from sklearn.ensemble import RandomForestClassifier
        self.model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
        self.model.fit(X_train, y_train)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        if self.model is None:
            raise RuntimeError("Train first")
        preds = self.model.predict(X_test).astype(np.float32)
        correct = (preds == y_test).sum()
        return {"accuracy": float(correct / len(y_test)), "predictions": preds}


class XGBoostBaseline:
    """XGBoost classifier on full feature matrix."""

    def __init__(self) -> None:
        self.model = None

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError("xgboost required. pip install xgboost")
        self.model = xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric="logloss",
        )
        self.model.fit(X_train, y_train, verbose=False)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        if self.model is None:
            raise RuntimeError("Train first")
        preds = (self.model.predict(X_test) >= 0.5).astype(np.float32)
        correct = (preds == y_test).sum()
        return {"accuracy": float(correct / len(y_test)), "predictions": preds}


def run_model_comparison(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    elo_diff_val: Optional[np.ndarray] = None,
) -> dict[str, dict]:
    """
    Train all baselines and evaluate on validation set.
    Returns dict of model_name -> {"accuracy": float}.
    """
    if elo_diff_val is None and X_val is not None:
        elo_idx = config.FEATURE_NAMES.index("elo_diff") if "elo_diff" in config.FEATURE_NAMES else None
        elo_diff_val = X_val[:, elo_idx] if elo_idx is not None else None

    results = {}
    # Always home
    bl = AlwaysHomeBaseline()
    bl.train(X_train, y_train)
    results["always_home"] = bl.evaluate(X_val, y_val)

    # ELO
    bl = EloBaseline()
    bl.train(X_train, y_train)
    results["elo"] = bl.evaluate(X_val, y_val)

    # Logistic Regression
    bl = LogisticRegressionBaseline()
    bl.train(X_train, y_train)
    results["logistic_regression"] = bl.evaluate(X_val, y_val)

    # Random Forest
    bl = RandomForestBaseline()
    bl.train(X_train, y_train)
    results["random_forest"] = bl.evaluate(X_val, y_val)

    # XGBoost
    try:
        bl = XGBoostBaseline()
        bl.train(X_train, y_train)
        results["xgboost"] = bl.evaluate(X_val, y_val)
    except ImportError:
        results["xgboost"] = {"accuracy": None}

    return results
