"""Binary classification and threshold calibration metrics for accident detection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_binary_metrics(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary frame/sequence classification metrics at a decision threshold."""
    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probs, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    acc = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else 0.0
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    macro_f1 = float((f1[0] + f1[1]) / 2.0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = float(fp / max(fp + tn, 1))

    roc_auc: float | None = None
    pr_auc: float | None = None
    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))

    return {
        "threshold": float(threshold),
        "support": int(len(y_true)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "precision": {"non_accident": float(prec[0]), "accident": float(prec[1])},
        "recall": {"non_accident": float(rec[0]), "accident": float(rec[1])},
        "f1": {"non_accident": float(f1[0]), "accident": float(f1[1])},
        "support_per_class": {"non_accident": int(sup[0]), "accident": int(sup[1])},
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "false_positives": fp,
        "false_negatives": fn,
        "false_positive_rate": fpr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def select_best_threshold(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    min_thr: float = 0.30,
    max_thr: float = 0.85,
    step: float = 0.05,
) -> tuple[float, dict[str, Any]]:
    """Sweep decision thresholds on validation set to maximize Macro-F1 (tie-break lower FPR)."""
    best_thr = 0.5
    best_metrics = compute_binary_metrics(labels, probs, threshold=0.5)
    best_key = (best_metrics["macro_f1"], -best_metrics["false_positive_rate"])

    thr = min_thr
    while thr <= max_thr + 1e-9:
        m = compute_binary_metrics(labels, probs, threshold=round(thr, 4))
        key = (m["macro_f1"], -m["false_positive_rate"])
        if key > best_key:
            best_key = key
            best_thr = round(thr, 4)
            best_metrics = m
        thr += step
    return best_thr, best_metrics
