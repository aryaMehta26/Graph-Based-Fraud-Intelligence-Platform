"""Validation-only threshold analysis helpers for frozen binary classifiers."""
from __future__ import annotations

from typing import Iterable

import numpy as np


def threshold_metrics(y_true: Iterable[int], y_prob: Iterable[float], threshold: float) -> dict:
    """Return operational metrics for one threshold without changing a model."""
    y = np.asarray(list(y_true), dtype=np.int8)
    p = np.asarray(list(y_prob), dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and y_prob must have the same length")
    if y.ndim != 1:
        raise ValueError("y_true and y_prob must be one-dimensional")
    predicted = p >= float(threshold)
    actual = y == 1
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    tn = int(np.count_nonzero(~predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    fnr = fn / (fn + tp) if fn + tp else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if tp + tn + fp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    beta2 = 4.0
    f2 = (1 + beta2) * precision * recall / (beta2 * precision + recall) if beta2 * precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "specificity": specificity,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "accuracy": accuracy,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "alert_volume": int(np.count_nonzero(predicted)),
        "alert_percentage": float(np.count_nonzero(predicted) / max(y.size, 1)),
        "support_positive": int(np.count_nonzero(actual)),
        "support_total": int(y.size),
    }


def candidate_thresholds(y_prob: Iterable[float], *, grid_size: int = 2001) -> np.ndarray:
    """Build deterministic, bounded candidates for validation threshold search."""
    p = np.asarray(list(y_prob), dtype=float)
    if p.ndim != 1 or p.size == 0:
        return np.array([0.30], dtype=float)
    rounded = np.unique(np.round(p, 6))
    if rounded.size <= 100_000:
        candidates = rounded
    else:
        candidates = np.linspace(0.0, 1.0, grid_size)
        candidates = np.unique(np.concatenate([candidates, np.quantile(p, np.linspace(0, 1, grid_size))]))
    return np.unique(np.concatenate([candidates, np.array([0.30, 0.50, 1.0])]))


def evaluate_thresholds(y_true: Iterable[int], y_prob: Iterable[float], thresholds: Iterable[float] | None = None) -> list[dict]:
    y = np.asarray(list(y_true), dtype=np.int8)
    p = np.asarray(list(y_prob), dtype=float)
    ts = candidate_thresholds(p) if thresholds is None else np.asarray(list(thresholds), dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and y_prob must have the same length")
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    sorted_y = y[order]
    cumulative_positive = np.concatenate([[0], np.cumsum(sorted_y, dtype=np.int64)])
    total_positive = int(cumulative_positive[-1])
    total_negative = int(len(y) - total_positive)
    indices = np.searchsorted(sorted_p, ts, side="left")
    tp = total_positive - cumulative_positive[indices]
    fp = total_negative - (indices - cumulative_positive[indices])
    fn = total_positive - tp
    tn = total_negative - fp
    predicted = tp + fp
    precision = np.divide(tp, predicted, out=np.zeros_like(tp, dtype=float), where=predicted != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros_like(tp, dtype=float), where=(tn + fp) != 0)
    fpr = np.divide(fp, fp + tn, out=np.zeros_like(tp, dtype=float), where=(fp + tn) != 0)
    fnr = np.divide(fn, fn + tp, out=np.zeros_like(tp, dtype=float), where=(fn + tp) != 0)
    accuracy = (tp + tn) / max(len(y), 1)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) != 0)
    f2 = np.divide(5 * precision * recall, 4 * precision + recall, out=np.zeros_like(precision), where=(4 * precision + recall) != 0)
    return [
        {
            "threshold": float(t), "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "f2": float(f2[i]), "specificity": float(specificity[i]),
            "false_positive_rate": float(fpr[i]), "false_negative_rate": float(fnr[i]),
            "accuracy": float(accuracy[i]), "alert_percentage": float(predicted[i] / max(len(y), 1)),
            "true_positives": int(tp[i]),
            "false_positives": int(fp[i]), "true_negatives": int(tn[i]), "false_negatives": int(fn[i]),
            "alert_volume": int(predicted[i]), "support_positive": total_positive, "support_total": int(len(y)),
        }
        for i, t in enumerate(ts)
    ]


def _best(rows: list[dict], key: str) -> dict:
    return max(rows, key=lambda row: (row[key], row["precision"], row["threshold"]))


def select_operating_points(y_true: Iterable[int], y_prob: Iterable[float], current_threshold: float = 0.30) -> dict:
    """Select operating points using validation labels only."""
    y = np.asarray(list(y_true), dtype=np.int8)
    p = np.asarray(list(y_prob), dtype=float)
    rows = evaluate_thresholds(y, p)
    by_threshold = {round(row["threshold"], 6): row for row in rows}
    current = by_threshold.get(round(float(current_threshold), 6)) or threshold_metrics(y, p, current_threshold)

    def highest_precision_at_recall(min_recall: float) -> dict | None:
        eligible = [row for row in rows if row["recall"] >= min_recall]
        return max(eligible, key=lambda row: (row["precision"], row["recall"], row["threshold"])) if eligible else None

    return {
        "current": current,
        "max_validation_f1": _best(rows, "f1"),
        "max_validation_f2": _best(rows, "f2"),
        "highest_precision_recall_at_least_95": highest_precision_at_recall(0.95),
        "highest_precision_recall_at_least_90": highest_precision_at_recall(0.90),
        "search_points": len(rows),
    }
