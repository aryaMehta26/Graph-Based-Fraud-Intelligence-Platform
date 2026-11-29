"""Safe, post-hoc evaluation helpers for saved DATA 298B predictions.

These functions do not load model weights, change labels, or alter the original
benchmark metrics. They provide a second evaluation view for audit purposes.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Iterable


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def macro_classification_metrics(
    y_true: Iterable[str], y_pred: Iterable[str], labels: Iterable[str] | None = None
) -> dict[str, Any]:
    """Return macro precision/recall/F1 and per-class metrics."""
    truth, pred = list(y_true), list(y_pred)
    labels = list(labels or sorted(set(truth) | set(pred)))
    rows = {}
    for label in labels:
        tp = sum(a == label and b == label for a, b in zip(truth, pred))
        fp = sum(a != label and b == label for a, b in zip(truth, pred))
        fn = sum(a == label and b != label for a, b in zip(truth, pred))
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        rows[label] = {
            "precision": precision,
            "recall": recall,
            "f1": _safe_div(2 * precision * recall, precision + recall),
            "support": sum(value == label for value in truth),
        }
    return {
        "labels": labels,
        "per_class": rows,
        "macro_precision": _safe_div(sum(row["precision"] for row in rows.values()), len(rows)),
        "macro_recall": _safe_div(sum(row["recall"] for row in rows.values()), len(rows)),
        "macro_f1": _safe_div(sum(row["f1"] for row in rows.values()), len(rows)),
        "confusion_matrix": {
            actual: {expected: sum(a == actual and b == expected for a, b in zip(truth, pred)) for expected in labels}
            for actual in labels
        },
    }


def pattern_error_analysis(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    labels = sorted({row["ground_truth_pattern"] for row in rows} | {row["predicted_pattern"] for row in rows})
    metrics = macro_classification_metrics(
        [row["ground_truth_pattern"] for row in rows],
        [row["predicted_pattern"] for row in rows],
        labels,
    )
    errors = Counter(
        (row["ground_truth_pattern"], row["predicted_pattern"])
        for row in rows
        if row["ground_truth_pattern"] != row["predicted_pattern"]
    )
    metrics["most_common_errors"] = [
        {"actual": actual, "predicted": predicted, "count": count}
        for (actual, predicted), count in errors.most_common()
    ]
    return metrics


_STOPWORDS = {
    "the", "and", "with", "from", "this", "that", "case", "observed",
    "account", "accounts", "transaction", "transactions", "activity",
}


def _words(value: Any) -> set[str]:
    return {
        word for word in re.findall(r"[a-z][a-z0-9_]+", str(value).lower())
        if word not in _STOPWORDS and len(word) > 2
    }


def _anchors(value: Any) -> set[str]:
    text = str(value)
    found = set(re.findall(r"\b\d+(?:,\d{3})*\.\d+\b", text, flags=re.IGNORECASE))
    found.update(re.findall(r"\b\d{2,}\b", text))
    found.update(re.findall(r"\b(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9][A-Za-z0-9_-]{5,}\b", text))
    found.update(re.findall(r"\b20\d{2}(?:[-/]\d{2})?(?:[-/]\d{2})?\b", text, flags=re.IGNORECASE))
    return {item.lower() for item in found}


def claim_grounding_status(claim: Any, context: dict[str, Any]) -> str:
    """Classify one evidence claim against saved context without model calls."""
    context_text = json.dumps(context, default=str).lower()
    claim_text = str(claim)
    if claim_text.lower() in context_text:
        return "SUPPORTED"
    payment_formats = {
        str(txn.get("payment_format", "")).lower()
        for txn in context.get("transactions", [])
        if txn.get("payment_format")
    }
    if any(value and value in claim_text.lower() for value in payment_formats):
        return "SUPPORTED"
    claim_anchors = _anchors(claim_text)
    if claim_anchors and not claim_anchors.issubset(_anchors(context_text)):
        return "UNSUPPORTED"
    if claim_anchors:
        return "SUPPORTED"
    claim_words = _words(claim_text)
    if not claim_words:
        return "UNSUPPORTED"
    overlap = len(claim_words & _words(context_text)) / len(claim_words)
    if overlap >= 0.35:
        return "SUPPORTED"
    if overlap >= 0.15:
        return "PARTIALLY_SUPPORTED"
    return "UNSUPPORTED"


def grounding_metrics(traces: Iterable[dict[str, Any]]) -> dict[str, Any]:
    statuses = [
        claim_grounding_status(claim, trace.get("context", {}))
        for trace in traces
        for claim in trace.get("report", {}).get("evidence", [])
    ]
    total = len(statuses)
    return {
        "method": "anchor_and_token_overlap_v2",
        "evidence_items": total,
        "supported_claim_rate": _safe_div(statuses.count("SUPPORTED"), total),
        "partially_supported_claim_rate": _safe_div(statuses.count("PARTIALLY_SUPPORTED"), total),
        "unsupported_evidence_rate": _safe_div(statuses.count("UNSUPPORTED"), total),
        "unsupported_claims": statuses.count("UNSUPPORTED"),
    }
