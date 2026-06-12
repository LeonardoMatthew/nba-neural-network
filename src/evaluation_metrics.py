"""
Evaluation metrics: Brier score, log loss, ROC AUC, calibration, accuracy by confidence.
"""

from typing import Any

import numpy as np


def compute_full_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """
    Compute comprehensive evaluation metrics.

    Returns:
        accuracy, brier_score, log_loss, roc_auc, calibration (10 buckets),
        accuracy_by_confidence (all, above_60, above_70, above_80).
    """
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    n = len(y_true)
    if n == 0:
        return {
            "accuracy": None,
            "brier_score": None,
            "log_loss": None,
            "roc_auc": None,
            "calibration": [],
            "accuracy_by_confidence": {},
        }

    pred_binary = (y_prob >= 0.5).astype(np.float64)
    accuracy = float((pred_binary == y_true).mean())

    # Brier score
    from sklearn.metrics import brier_score_loss
    brier_score = float(brier_score_loss(y_true, y_prob))

    # Log loss
    from sklearn.metrics import log_loss
    eps = 1e-15
    y_prob_clip = np.clip(y_prob, eps, 1 - eps)
    log_loss_val = float(log_loss(y_true, y_prob_clip))

    # ROC AUC
    from sklearn.metrics import roc_auc_score
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = None

    # Calibration: 10 buckets
    calibration = []
    for i in range(10):
        lo, hi = i / 10.0, (i + 1) / 10.0
        mask = (y_prob >= lo) & (y_prob < hi) if i < 9 else (y_prob >= lo) & (y_prob <= 1.0)
        if mask.sum() == 0:
            calibration.append({
                "bucket": f"{int(lo*100)}-{int(hi*100)}%",
                "predicted_avg": (lo + hi) / 2,
                "actual_avg": None,
                "count": 0,
            })
        else:
            calibration.append({
                "bucket": f"{int(lo*100)}-{int(hi*100)}%",
                "predicted_avg": float(y_prob[mask].mean()),
                "actual_avg": float(y_true[mask].mean()),
                "count": int(mask.sum()),
            })

    # Accuracy by confidence
    conf = np.maximum(y_prob, 1.0 - y_prob)
    acc_all = (pred_binary == y_true).sum() / n
    mask_60 = conf >= 0.6
    mask_70 = conf >= 0.7
    mask_80 = conf >= 0.8
    acc_60 = (pred_binary[mask_60] == y_true[mask_60]).sum() / mask_60.sum() if mask_60.sum() > 0 else None
    acc_70 = (pred_binary[mask_70] == y_true[mask_70]).sum() / mask_70.sum() if mask_70.sum() > 0 else None
    acc_80 = (pred_binary[mask_80] == y_true[mask_80]).sum() / mask_80.sum() if mask_80.sum() > 0 else None
    accuracy_by_confidence = {
        "all": {"accuracy": acc_all, "count": n},
        "above_60": {"accuracy": acc_60, "count": int(mask_60.sum())},
        "above_70": {"accuracy": acc_70, "count": int(mask_70.sum())},
        "above_80": {"accuracy": acc_80, "count": int(mask_80.sum())},
    }

    return {
        "accuracy": accuracy,
        "brier_score": brier_score,
        "log_loss": log_loss_val,
        "roc_auc": roc_auc,
        "calibration": calibration,
        "accuracy_by_confidence": accuracy_by_confidence,
    }
