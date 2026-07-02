from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from sklearn.metrics import average_precision_score, confusion_matrix, roc_curve
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "scikit-learn is required. Install package name 'scikit-learn' "
        "(import path remains 'sklearn')."
    ) from exc


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    recall: float
    fpr: float


def _as_float_array(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _as_int_array(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=int)


def select_threshold_at_fpr(
    y_true: Any,
    y_score: Any,
    sample_weight: Any | None,
    target_fpr: float,
) -> ThresholdSelection:
    y_true_arr = _as_int_array(y_true)
    y_score_arr = _as_float_array(y_score)
    weight_arr = None if sample_weight is None else _as_float_array(sample_weight)

    fpr, tpr, thresholds = roc_curve(
        y_true_arr,
        y_score_arr,
        sample_weight=weight_arr,
        drop_intermediate=False,
    )

    best = ThresholdSelection(threshold=0.5, recall=0.0, fpr=1.0)
    for cur_fpr, cur_tpr, cur_threshold in zip(fpr, tpr, thresholds):
        if cur_fpr <= target_fpr and (
            (cur_tpr > best.recall)
            or (np.isclose(cur_tpr, best.recall) and cur_fpr < best.fpr)
        ):
            best = ThresholdSelection(
                threshold=float(cur_threshold),
                recall=float(cur_tpr),
                fpr=float(cur_fpr),
            )
    return best


def evaluate_binary_classifier(
    y_true: Any,
    y_score: Any,
    sample_weight: Any | None,
    target_fpr: float,
    threshold: float,
) -> dict[str, Any]:
    y_true_arr = _as_int_array(y_true)
    y_score_arr = _as_float_array(y_score)
    weight_arr = None if sample_weight is None else _as_float_array(sample_weight)

    pr_auc = average_precision_score(y_true_arr, y_score_arr, sample_weight=weight_arr)
    at_fpr = select_threshold_at_fpr(
        y_true=y_true_arr,
        y_score=y_score_arr,
        sample_weight=weight_arr,
        target_fpr=target_fpr,
    )

    y_pred = (y_score_arr >= threshold).astype(int)
    cm = confusion_matrix(
        y_true_arr,
        y_pred,
        labels=[0, 1],
        sample_weight=weight_arr,
    )
    tn = float(cm[0, 0])
    fp = float(cm[0, 1])
    fn = float(cm[1, 0])
    tp = float(cm[1, 1])
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / max(
        1.0,
        float(np.sum(weight_arr) if weight_arr is not None else len(y_true_arr)),
    )
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )

    return {
        "pr_auc": float(pr_auc),
        "recall_at_fpr_leq_target": float(at_fpr.recall),
        "fpr_at_recall_point": float(at_fpr.fpr),
        "threshold_at_fpr_point": float(at_fpr.threshold),
        "applied_threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "false_positive_rate": float(false_positive_rate),
        "accuracy": float(accuracy),
        "f1": float(f1),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }
