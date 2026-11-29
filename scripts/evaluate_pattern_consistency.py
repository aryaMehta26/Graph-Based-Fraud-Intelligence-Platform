"""Evaluate structural pattern support on an independent saved validation set."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.pattern_consistency import check_pattern_prediction
from src.evaluation.quality import macro_classification_metrics


def evaluate(path: Path) -> dict:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = []
    for case in cases:
        # Ground truth is used only after checking, for validation measurement.
        actual = case.get("ground_truth", {}).get("pattern", "EMERGING_UNKNOWN")
        result = check_pattern_prediction(actual, case.get("context", {}))
        rows.append({"case_id": case.get("case_id"), "actual_pattern": actual, **result})
    supported = sum(row["status"] == "SUPPORTED" for row in rows)
    contradicted = sum(row["status"] == "CONTRADICTED" for row in rows)
    insufficient = sum(row["status"] == "INSUFFICIENT_EVIDENCE" for row in rows)
    return {
        "source": str(path),
        "cases": len(rows),
        "note": "Ground-truth patterns are used only for post-hoc validation, never by the checker.",
        "support_rate": supported / max(len(rows), 1),
        "contradiction_rate": contradicted / max(len(rows), 1),
        "insufficient_evidence_rate": insufficient / max(len(rows), 1),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "actual_pattern_counts": dict(Counter(row["actual_pattern"] for row in rows)),
        "per_pattern": {
            pattern: {
                "cases": sum(row["actual_pattern"] == pattern for row in rows),
                "supported": sum(row["actual_pattern"] == pattern and row["status"] == "SUPPORTED" for row in rows),
                "contradicted": sum(row["actual_pattern"] == pattern and row["status"] == "CONTRADICTED" for row in rows),
                "insufficient_evidence": sum(row["actual_pattern"] == pattern and row["status"] == "INSUFFICIENT_EVIDENCE" for row in rows),
            }
            for pattern in sorted({row["actual_pattern"] for row in rows})
        },
        "rows": rows,
    }


def compare_saved_llm_traces(path: Path) -> dict:
    traces = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    actual = [trace.get("ground_truth", {}).get("pattern", "EMERGING_UNKNOWN") for trace in traces]
    original = [trace.get("report", {}).get("pattern", "EMERGING_UNKNOWN") for trace in traces]
    checks = [check_pattern_prediction(predicted, trace.get("context", {})) for predicted, trace in zip(original, traces)]
    # No correction is applied: this is intentionally a measurement-only mode.
    updated = list(original)
    return {
        "source": str(path),
        "cases": len(traces),
        "correction_strategy": "disabled; checker only",
        "original": macro_classification_metrics(actual, original),
        "updated": macro_classification_metrics(actual, updated),
        "changed_predictions": sum(a != b for a, b in zip(original, updated)),
        "checker_status_counts": dict(Counter(check["status"] for check in checks)),
        "per_case": [
            {"case_id": trace.get("case_id"), "actual": gt, "predicted": pred, "check": check}
            for trace, gt, pred, check in zip(traces, actual, original, checks)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, default=Path("artifacts/final_benchmark/heldout_val_probe.jsonl"))
    parser.add_argument("--llm-traces", type=Path, default=Path("artifacts/final_benchmark/posthoc_audit/gemma_validation_traces_guarded_v2.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final_benchmark/pattern_consistency_validation.json"))
    args = parser.parse_args()
    result = evaluate(args.validation)
    result["saved_llm_comparison"] = compare_saved_llm_traces(args.llm_traces)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("saved:", args.output)


if __name__ == "__main__":
    main()
