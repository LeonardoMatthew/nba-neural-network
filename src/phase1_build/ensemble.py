"""
Phase 1: Stacking ensemble — combines 3 sub-models + residual model via LogisticRegression.

Meta-features: P_strength, P_context, P_efficiency, P_residual, elo_diff, rest_diff.
"""

import json
import logging
import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from src import config
from src import utils
from src.phase1_build.features import build_features_for_training
from src.phase1_build.multi_model import create_submodels, SubModelMLP
from src.phase1_build.residual_model import (
    build_residual_features,
    train_residual_model,
    save_residual_model,
    load_residual_model,
)

logger = logging.getLogger(__name__)

CHECKPOINTS_DIR = config.CHECKPOINTS_DIR
BEST_HPARAMS_PATH = os.path.join(config.CHECKPOINTS_DIR, "best_hparams.json")


def _get_submodel_hparams() -> tuple[dict, dict]:
    """Load best_hparams.json if present; return (hidden_layers_per_group, dropout_per_group) for create_submodels."""
    hidden_layers_per_group: dict = {}
    dropout_per_group: dict = {}
    if not os.path.isfile(BEST_HPARAMS_PATH):
        return hidden_layers_per_group, dropout_per_group
    try:
        with open(BEST_HPARAMS_PATH) as f:
            best_all = json.load(f)
        for name in ("strength", "context", "efficiency"):
            if name in best_all:
                p = best_all[name]
                if "hidden_layers" in p:
                    hidden_layers_per_group[name] = [int(x) for x in p["hidden_layers"]]
                if "dropout" in p:
                    dropout_per_group[name] = float(p["dropout"])
        if hidden_layers_per_group or dropout_per_group:
            logger.info("Using tuned sub-model params from %s", BEST_HPARAMS_PATH)
    except (json.JSONDecodeError, TypeError, KeyError) as e:
        logger.warning("Could not load best_hparams: %s; using config defaults.", e)
    return hidden_layers_per_group, dropout_per_group
N_FOLDS = getattr(config, "N_FOLDS_STACKING", 5)
ELO_DIFF_IDX = config.FEATURE_NAMES.index("elo_diff")
REST_HOME_IDX = config.FEATURE_NAMES.index("rest_days_home")
REST_AWAY_IDX = config.FEATURE_NAMES.index("rest_days_away")


class StackingEnsemble:
    """
    Combines 3 sub-models + residual model via a simple meta-learner (LogisticRegression).
    """

    def __init__(self) -> None:
        self.submodels: dict[str, SubModelMLP] = {}
        self.residual_model = None
        self.meta_model: Optional[LogisticRegression] = None
        self.calibrator = None

    def _meta_features(
        self,
        p_strength: np.ndarray,
        p_context: np.ndarray,
        p_efficiency: np.ndarray,
        p_residual: np.ndarray,
        X_full: np.ndarray,
    ) -> np.ndarray:
        """Build 6-dim meta-feature matrix."""
        elo_diff = X_full[:, ELO_DIFF_IDX]
        rest_diff = X_full[:, REST_HOME_IDX] - X_full[:, REST_AWAY_IDX]
        return np.column_stack([
            p_strength, p_context, p_efficiency, p_residual,
            elo_diff, rest_diff,
        ]).astype(np.float64)

    def train(
        self,
        X_full: np.ndarray,
        y: np.ndarray,
        games_df: pd.DataFrame,
        X_val_full: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Full stacking pipeline: OOF sub-models -> residual features -> OOF Model 2 -> meta -> retrain.
        """
        n = len(X_full)
        if n < N_FOLDS * 2:
            raise ValueError(f"Need at least {N_FOLDS * 2} samples for {N_FOLDS}-fold stacking")

        hidden_layers_per_group, dropout_per_group = _get_submodel_hparams()

        # Time-based split for final val
        val_frac = config.VAL_FRACTION
        train_size = int(n * (1 - val_frac))
        train_idx = np.arange(train_size)
        val_idx = np.arange(train_size, n)
        X_train = X_full[train_idx]
        y_train = y[train_idx]
        X_val = X_full[val_idx] if len(val_idx) > 0 else None
        y_val_arr = y[val_idx] if len(val_idx) > 0 else None
        games_train = games_df.iloc[train_idx].reset_index(drop=True)
        games_val = games_df.iloc[val_idx].reset_index(drop=True) if len(val_idx) > 0 else None

        # 1) OOF predictions for 3 sub-models on train
        oof_strength = np.zeros(train_size, dtype=np.float32)
        oof_context = np.zeros(train_size, dtype=np.float32)
        oof_efficiency = np.zeros(train_size, dtype=np.float32)
        fold_size = train_size // N_FOLDS
        for f in range(N_FOLDS):
            start, end = f * fold_size, (f + 1) * fold_size if f < N_FOLDS - 1 else train_size
            fold_idx = np.arange(start, end)
            other_idx = np.concatenate([np.arange(0, start), np.arange(end, train_size)])
            X_other = X_train[other_idx]
            y_other = y_train[other_idx]
            X_fold = X_train[fold_idx]
            submodels_f = create_submodels(
                hidden_layers_per_group=hidden_layers_per_group,
                dropout_per_group=dropout_per_group,
            )
            for sm in submodels_f.values():
                sm.train(X_full=X_other, y=y_other, X_val_full=X_fold, y_val=y_train[fold_idx], epochs=30, batch_size=min(32, len(y_other)))
            oof_strength[fold_idx] = submodels_f["strength"].predict(X_fold)
            oof_context[fold_idx] = submodels_f["context"].predict(X_fold)
            oof_efficiency[fold_idx] = submodels_f["efficiency"].predict(X_fold)

        # 2) Residual features for full train (and val using sub-models trained on full train)
        submodels_full = create_submodels(
            hidden_layers_per_group=hidden_layers_per_group,
            dropout_per_group=dropout_per_group,
        )
        for sm in submodels_full.values():
            sm.train(X_full=X_train, y=y_train, X_val_full=X_val, y_val=y_val_arr, epochs=config.EPOCHS)
        probs_train = np.column_stack([
            submodels_full["strength"].predict(X_train),
            submodels_full["context"].predict(X_train),
            submodels_full["efficiency"].predict(X_train),
        ])
        if X_val is not None and len(X_val) > 0:
            probs_val = np.column_stack([
                submodels_full["strength"].predict(X_val),
                submodels_full["context"].predict(X_val),
                submodels_full["efficiency"].predict(X_val),
            ])
            probs_all = np.vstack([probs_train, probs_val])
            y_all = np.concatenate([y_train, y_val_arr])
            games_all = pd.concat([games_train, games_val], ignore_index=True)
        else:
            probs_all = probs_train
            y_all = y_train
            games_all = games_train
        X_residual_all = build_residual_features(
            games_all,
            y_all,
            probs_all[:, 0],
            probs_all[:, 1],
            probs_all[:, 2],
        )
        X_residual_train = X_residual_all[:train_size]
        X_residual_val = X_residual_all[train_size:] if len(val_idx) > 0 else None

        # 3) OOF residual probs on train
        oof_residual = np.zeros(train_size, dtype=np.float32)
        for f in range(N_FOLDS):
            start, end = f * fold_size, (f + 1) * fold_size if f < N_FOLDS - 1 else train_size
            fold_idx = np.arange(start, end)
            other_idx = np.concatenate([np.arange(0, start), np.arange(end, train_size)])
            res_model_f = train_residual_model(
                X_residual_all[other_idx],
                y_train[other_idx],
                X_residual_all[fold_idx],
                y_train[fold_idx],
            )
            oof_residual[fold_idx] = res_model_f.predict_proba(X_residual_all[fold_idx])[:, 1]

        # 4) Train residual model on full train
        self.residual_model = train_residual_model(
            X_residual_train,
            y_train,
            X_residual_val,
            y_val_arr,
        )
        if X_residual_val is not None and len(X_residual_val) > 0:
            p_residual_val = self.residual_model.predict_proba(X_residual_val)[:, 1]
        else:
            p_residual_val = np.array([0.5] * len(val_idx)) if len(val_idx) > 0 else np.array([])

        # 5) Meta-features and meta-learner
        meta_train = self._meta_features(
            oof_strength, oof_context, oof_efficiency, oof_residual, X_train
        )
        self.meta_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        self.meta_model.fit(meta_train, y_train)

        if X_val is not None and len(X_val) > 0:
            p_str_v = submodels_full["strength"].predict(X_val)
            p_ctx_v = submodels_full["context"].predict(X_val)
            p_eff_v = submodels_full["efficiency"].predict(X_val)
            meta_val = self._meta_features(p_str_v, p_ctx_v, p_eff_v, p_residual_val, X_val)
            val_acc = (self.meta_model.predict(meta_val) == y_val_arr).mean()
            logger.info("Ensemble validation accuracy: %.2f%%", val_acc * 100)
        else:
            val_acc = None

        # 6) Platt scaling on validation
        if X_val is not None and len(X_val) > 0:
            raw_val_probs = self.meta_model.predict_proba(meta_val)[:, 1]
            self.calibrator = LogisticRegression(C=1.0, max_iter=1000)
            self.calibrator.fit(raw_val_probs.reshape(-1, 1), y_val_arr)
        else:
            self.calibrator = None

        # 7) Keep sub-models (already trained on full train)
        self.submodels = submodels_full

        return {"val_accuracy": val_acc, "n_train": train_size, "n_val": len(val_idx)}

    def predict(
        self,
        X_full: np.ndarray,
        X_residual: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return calibrated P(home win) for each row."""
        p_str = self.submodels["strength"].predict(X_full)
        p_ctx = self.submodels["context"].predict(X_full)
        p_eff = self.submodels["efficiency"].predict(X_full)
        if X_residual is not None and self.residual_model is not None:
            p_res = self.residual_model.predict_proba(X_residual)[:, 1]
        else:
            p_res = np.full(len(X_full), 0.5, dtype=np.float32)
        meta = self._meta_features(p_str, p_ctx, p_eff, p_res, X_full)
        raw = self.meta_model.predict_proba(meta)[:, 1]
        if self.calibrator is not None:
            raw = self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
        return raw.astype(np.float32)

    def save(self, directory: str) -> None:
        """Save all components."""
        utils.ensure_dir(directory)
        for name, sm in self.submodels.items():
            sm.save(directory)
        if self.residual_model is not None:
            save_residual_model(self.residual_model, os.path.join(directory, "model2_residual.pkl"))
        import joblib
        if self.meta_model is not None:
            joblib.dump(self.meta_model, os.path.join(directory, "meta_model.pkl"))
        if self.calibrator is not None:
            joblib.dump(self.calibrator, os.path.join(directory, "calibrator_ensemble.pkl"))

    def load(self, directory: str) -> None:
        """Load all components."""
        self.submodels = create_submodels()
        for sm in self.submodels.values():
            sm.load(directory)
        path = os.path.join(directory, "model2_residual.pkl")
        if os.path.isfile(path):
            self.residual_model = load_residual_model(path)
        else:
            self.residual_model = None
        import joblib
        meta_path = os.path.join(directory, "meta_model.pkl")
        if os.path.isfile(meta_path):
            self.meta_model = joblib.load(meta_path)
        else:
            self.meta_model = None
        cal_path = os.path.join(directory, "calibrator_ensemble.pkl")
        if os.path.isfile(cal_path):
            self.calibrator = joblib.load(cal_path)
        else:
            self.calibrator = None


def run_ensemble_training(train_cutoff_date: str | None = None, output_dir: str | None = None) -> dict:
    """Load data, build features, run full stacking pipeline, save to checkpoints.
    If train_cutoff_date is set, only use games with game_date < train_cutoff_date.
    If output_dir is set, save to that directory instead of data/checkpoints/."""
    from src.phase1_build.runner import _load_all_training_games

    np.random.seed(42)
    torch.manual_seed(42)

    games = _load_all_training_games()
    if games.empty:
        raise ValueError("No training data in data/raw/. Run Phase 0 first.")
    if train_cutoff_date:
        games = games[games["game_date"] < train_cutoff_date].sort_values("game_date").reset_index(drop=True)
        if games.empty:
            raise ValueError(f"No training data with game_date < {train_cutoff_date}.")
        logger.info("Ensemble training on data before %s (%d games)", train_cutoff_date, len(games))
    X, y = build_features_for_training(games)
    if len(X) < 100:
        raise ValueError("Need at least 100 games for ensemble training.")

    ensemble = StackingEnsemble()
    result = ensemble.train(X_full=X, y=y, games_df=games)
    save_dir = output_dir if output_dir is not None else CHECKPOINTS_DIR
    ensemble.save(save_dir)
    logger.info("Ensemble saved to %s", save_dir)
    return result


def print_final_model_comparison() -> None:
    """
    Build X/y from training data, time-based train/val split, run baselines + single MLP + ensemble
    components on val set, and print the final comparison table.
    """
    from src.phase1_build.runner import _load_all_training_games, MODEL_V0_PATH, SCALER_PATH
    from src.phase1_build.baselines import run_model_comparison
    from src.phase1_build.network import load_model, predict
    from src.phase1_build.residual_model import build_residual_features

    games = _load_all_training_games()
    if games.empty:
        print("No training data; skipping model comparison.")
        return
    X, y = build_features_for_training(games)
    # Align games with X/y (blowout filter may have removed rows)
    blowout_threshold = getattr(config, "BLOWOUT_MARGIN_THRESHOLD", 25)
    if len(games) != len(y):
        mask = games.apply(
            lambda r: abs(float(r.get("home_pts") or 0) - float(r.get("away_pts") or 0)) <= blowout_threshold,
            axis=1,
        )
        games = games.loc[mask].reset_index(drop=True)
    n = len(X)
    if n < 80:
        print("Too few samples for comparison; skipping.")
        return
    val_frac = getattr(config, "VAL_FRACTION", 0.2)
    train_size = int(n * (1 - val_frac))
    train_idx = np.arange(train_size)
    val_idx = np.arange(train_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    results = {}

    # Baselines
    baseline_results = run_model_comparison(X_train, y_train, X_val, y_val)
    results["Always Home"] = baseline_results["always_home"]["accuracy"]
    results["ELO Baseline"] = baseline_results["elo"]["accuracy"]
    results["Logistic Regression"] = baseline_results["logistic_regression"]["accuracy"]
    results["Random Forest"] = baseline_results["random_forest"]["accuracy"]
    results["XGBoost"] = baseline_results["xgboost"]["accuracy"] or 0.0

    # Single MLP (22 feat)
    if os.path.isfile(MODEL_V0_PATH) and os.path.isfile(SCALER_PATH):
        model = load_model(MODEL_V0_PATH)
        scaler = utils.load_scaler(SCALER_PATH)
        X_val_s = scaler.transform(X_val).astype(np.float32)
        probs = predict(model, X_val_s)
        preds = (probs >= config.HOME_WIN_THRESHOLD).astype(np.float32)
        results["Single MLP (22 feat)"] = float((preds == y_val).mean())
    else:
        results["Single MLP (22 feat)"] = None

    # Ensemble components + ensemble
    meta_path = os.path.join(CHECKPOINTS_DIR, "meta_model.pkl")
    if os.path.isfile(meta_path):
        ensemble = StackingEnsemble()
        ensemble.load(CHECKPOINTS_DIR)
        p_str = ensemble.submodels["strength"].predict(X_val)
        p_ctx = ensemble.submodels["context"].predict(X_val)
        p_eff = ensemble.submodels["efficiency"].predict(X_val)
        results["Sub-Model 1a (str)"] = float(((p_str >= 0.5).astype(np.float32) == y_val).mean())
        results["Sub-Model 1b (ctx)"] = float(((p_ctx >= 0.5).astype(np.float32) == y_val).mean())
        results["Sub-Model 1c (eff)"] = float(((p_eff >= 0.5).astype(np.float32) == y_val).mean())

        p_str_full = ensemble.submodels["strength"].predict(X)
        p_ctx_full = ensemble.submodels["context"].predict(X)
        p_eff_full = ensemble.submodels["efficiency"].predict(X)
        X_residual_full = build_residual_features(games, y, p_str_full, p_ctx_full, p_eff_full)
        X_residual_val = X_residual_full[val_idx]
        if ensemble.residual_model is not None:
            p_res = ensemble.residual_model.predict_proba(X_residual_val)[:, 1]
            results["Residual (Model 2)"] = float(((p_res >= 0.5).astype(np.float32) == y_val).mean())
        else:
            results["Residual (Model 2)"] = None
        final_probs = ensemble.predict(X_val, X_residual_val)
        results["Ensemble (final)"] = float(((final_probs >= 0.5).astype(np.float32) == y_val).mean())
    else:
        results["Sub-Model 1a (str)"] = None
        results["Sub-Model 1b (ctx)"] = None
        results["Sub-Model 1c (eff)"] = None
        results["Residual (Model 2)"] = None
        results["Ensemble (final)"] = None

    print("\n=== FINAL MODEL COMPARISON (validation set) ===")
    for name, acc in results.items():
        if acc is not None:
            print(f"{name:28} {100 * acc:5.1f}%")
        else:
            print(f"{name:28}   N/A")
