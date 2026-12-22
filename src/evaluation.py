"""Metrics for evaluating multi-label emotion predictions on labelled data."""
from __future__ import annotations

from collections.abc import Iterable, Sequence


def compute_multilabel_metrics(
    y_true: Sequence[Iterable[str]],
    y_pred: Sequence[Iterable[str]],
) -> dict[str, float]:
    """Compute micro/macro P-R-F1 and exact-match accuracy without sklearn."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must contain the same number of rows")
    if not y_true:
        raise ValueError("At least one labelled example is required")

    truth_sets = [set(labels) for labels in y_true]
    pred_sets = [set(labels) for labels in y_pred]
    label_space = sorted(set().union(*truth_sets, *pred_sets))

    total_tp = total_fp = total_fn = 0
    per_label_f1: list[float] = []
    for label in label_space:
        tp = sum(label in truth and label in pred for truth, pred in zip(truth_sets, pred_sets))
        fp = sum(label not in truth and label in pred for truth, pred in zip(truth_sets, pred_sets))
        fn = sum(label in truth and label not in pred for truth, pred in zip(truth_sets, pred_sets))
        total_tp += tp
        total_fp += fp
        total_fn += fn
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        per_label_f1.append(
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall)
        else 0.0
    )
    exact_match = sum(truth == pred for truth, pred in zip(truth_sets, pred_sets)) / len(truth_sets)

    return {
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_f1": sum(per_label_f1) / len(per_label_f1) if per_label_f1 else 0.0,
        "exact_match_accuracy": exact_match,
    }
