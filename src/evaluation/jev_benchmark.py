"""Offline Jev benchmark preparation and metrics.

This module contains no network calls.  A caller supplies a backend object
with ``classify_case``; tests use a mock backend and real runs can inject
``JevBackend`` only after approval.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.aml.schemas import InvestigationCase, PATTERNS

INPUT_SCHEMA_VERSION = "jev_aml_state_v1"
JEV_INPUT_SCHEMA_VERSION = INPUT_SCHEMA_VERSION
JEV_INPUT_SCHEMA = {
    "version": INPUT_SCHEMA_VERSION,
    "state": "label-free InvestigationCase.agent_context()",
    "questions": ["decision", "pattern", "risk_level"],
}


def case_to_jev_state(case: InvestigationCase) -> dict[str, Any]:
    """Convert a case to the label-free state sent to Jev."""

    return case.agent_context()


def run_predictions(
    cases: Iterable[InvestigationCase],
    backend: Any,
    output_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run an injected backend and optionally save separate Jev predictions."""

    records = []
    for case in cases:
        prediction = backend.classify_case(case)
        records.append(
            {
                "case_id": case.case_id,
                "prediction": prediction,
                # Ground truth is retained only in the local evaluator record.
                "ground_truth": case.ground_truth,
                "input_schema_version": INPUT_SCHEMA_VERSION,
            }
        )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("".join(json.dumps(row, default=str) + "\n" for row in records))
    return records


def _brier(records: list[Mapping[str, Any]]) -> float | None:
    values = []
    for row in records:
        probability = row["prediction"].get("probabilities", {}).get("decision", {})
        if "SUSPICIOUS" not in probability:
            continue
        actual = row.get("ground_truth", {}).get("decision") == "SUSPICIOUS"
        values.append((float(probability["SUSPICIOUS"]) - float(actual)) ** 2)
    return sum(values) / len(values) if values else None


def _ece(records: list[Mapping[str, Any]], bins: int = 10) -> float | None:
    values = []
    for row in records:
        probability = row["prediction"].get("probabilities", {}).get("decision", {})
        if "SUSPICIOUS" not in probability:
            continue
        p = max(0.0, min(1.0, float(probability["SUSPICIOUS"])))
        actual = float(row.get("ground_truth", {}).get("decision") == "SUSPICIOUS")
        values.append((p, actual))
    if not values:
        return None
    error = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        group = [(p, y) for p, y in values if lower <= p < upper or (index == bins - 1 and p == upper)]
        if group:
            error += len(group) / len(values) * abs(statistics.mean(p for p, _ in group) - statistics.mean(y for _, y in group))
    return error


def evaluate_predictions(records: Iterable[Mapping[str, Any]], price_per_million_input_tokens: float = 0.042) -> dict[str, Any]:
    """Calculate Jev-specific classification, calibration, and efficiency metrics."""

    rows = list(records)
    y_true = [r.get("ground_truth", {}).get("decision", "LEGITIMATE") for r in rows]
    y_pred = [r.get("prediction", {}).get("decision", "LEGITIMATE") for r in rows]
    p_true = [r.get("ground_truth", {}).get("pattern", "EMERGING_UNKNOWN") for r in rows]
    p_pred = [r.get("prediction", {}).get("pattern", "EMERGING_UNKNOWN") for r in rows]

    from .metrics import classification_metrics, pattern_metrics

    latencies = [float(r.get("prediction", {}).get("latency_seconds", 0.0)) for r in rows]
    input_tokens = sum(int(r.get("prediction", {}).get("usage", {}).get("input_tokens", 0) or 0) for r in rows)
    return {
        "cases": len(rows),
        "input_schema_version": INPUT_SCHEMA_VERSION,
        "binary": classification_metrics(y_true, y_pred),
        "pattern": pattern_metrics(p_true, p_pred, labels=sorted(PATTERNS)),
        "calibration": {
            "brier_score_suspicious": _brier(rows),
            "expected_calibration_error": _ece(rows),
            "probability_definition": "Choice.probabilities.decision.SUSPICIOUS",
        },
        "efficiency": {
            "mean_latency_seconds": statistics.mean(latencies) if latencies else 0.0,
            "median_latency_seconds": statistics.median(latencies) if latencies else 0.0,
            "p95_latency_seconds": sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)] if latencies else 0.0,
            "input_tokens": input_tokens,
            "estimated_input_cost_usd": input_tokens / 1_000_000 * price_per_million_input_tokens,
        },
    }
