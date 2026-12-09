"""Classification metrics used by spatial and temporal evaluation."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .spatial_dataset import CLASS_NAMES


def binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[float] | None = None,
) -> dict:
    y_true = list(map(int, y_true))
    y_pred = list(map(int, y_pred))
    if not y_true:
        return {"support": 0, "error": "no samples"}

    labels = [0, 1]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    metrics = {
        "support": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "precision": {"non_accident": float(precision[0]), "accident": float(precision[1])},
        "recall": {"non_accident": float(recall[0]), "accident": float(recall[1])},
        "f1": {"non_accident": float(f1[0]), "accident": float(f1[1])},
        "support_per_class": {"non_accident": int(support[0]), "accident": int(support[1])},
        "confusion_matrix": matrix,
        "confusion_matrix_labels": [CLASS_NAMES[0], CLASS_NAMES[1]],
        "false_positives": int(matrix[0][1]),
        "false_negatives": int(matrix[1][0]),
    }
    if y_prob is not None and len(set(y_true)) > 1:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, list(y_prob)))
        except Exception:
            metrics["roc_auc"] = None
    return metrics


def source_level_metrics(
    sources: Iterable[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[float],
) -> dict:
    """Aggregate frame predictions into one prediction per source video."""
    grouped = defaultdict(list)
    for source, label, pred, prob in zip(sources, y_true, y_pred, y_prob):
        grouped[source].append((int(label), int(pred), float(prob)))

    video_true, video_pred, video_prob = [], [], []
    for _, values in sorted(grouped.items()):
        labels = [v[0] for v in values]
        # A clip is positive if any frame is an accident frame (event-level recall)
        video_true.append(1 if any(labels) else 0)
        video_pred.append(1 if any(v[1] for v in values) else 0)
        video_prob.append(max(v[2] for v in values))
    metrics = binary_metrics(video_true, video_pred, video_prob)
    metrics["level"] = "source"
    return metrics


def format_metrics(metrics: dict) -> str:
    lines = [
        f"support={metrics.get('support')} accuracy={metrics.get('accuracy', 0):.4f} "
        f"macro_f1={metrics.get('macro_f1', 0):.4f}",
    ]
    if "roc_auc" in metrics:
        lines.append(f"roc_auc={metrics.get('roc_auc')}")
    cm = metrics.get("confusion_matrix")
    if cm:
        lines.append("confusion_matrix (rows=true, cols=pred):")
        lines.append(f"  normal  {cm[0]}")
        lines.append(f"  accident{cm[1]}")
    lines.append(
        "accident precision={:.4f} recall={:.4f} f1={:.4f} FP={} FN={}".format(
            metrics.get("precision", {}).get("accident", 0.0),
            metrics.get("recall", {}).get("accident", 0.0),
            metrics.get("f1", {}).get("accident", 0.0),
            metrics.get("false_positives", 0),
            metrics.get("false_negatives", 0),
        )
    )
    return "\n".join(lines)


def write_metrics(path: str | Path, metrics: dict) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return destination
