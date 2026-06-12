# Phase 1 Network

The model is a small MLP that outputs the probability that the home team wins.

## Model: NBAWinPredictor

- **Module:** `src/phase1_build/network.py`, class `NBAWinPredictor`.
- **Input size:** 7 (same as `len(FEATURE_NAMES)` in config).
- **Architecture:** Linear → ReLU → Dropout (repeated for each hidden layer) → Linear(1) → Sigmoid.
- **Config:** `HIDDEN_LAYERS = [64, 32]`, `DROPOUT = 0.2` (see `src/config.py`).
- **Output:** Single value in (0, 1): P(home win).

## Training

- **Loss:** Binary cross-entropy (BCE).
- **Optimizer:** Adam, learning rate from config (`LEARNING_RATE = 1e-3`).
- **Epochs / batch size:** `EPOCHS = 100`, `BATCH_SIZE = 32`.
- Inputs are scaled with `sklearn.preprocessing.StandardScaler` before training; the same scaler is saved and used at inference.

## Inference

- Load state dict from `data/checkpoints/model_v0.pth`.
- Scale features with the saved scaler, then `model(x)` → sigmoid logit → P(home win).
- Predicted winner: home if P(home win) ≥ 0.5, else away.

## Design rationale

Single hidden stack, small width, and dropout keep the model simple and interpretable and reduce overfitting on limited seasonal data.
