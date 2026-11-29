"""Evaluate saved DATA 298B predictions without model inference.

Original benchmark artifacts are read-only inputs. Results are written to a
separate evaluation_quality.json file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct execution from the repository root or from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.quality import (
    grounding_metrics,
    macro_classification_metrics,
    pattern_error_analysis,
)


MODELS = ("ministral", "phi", "qwen", "gemma")


def _load_json(path: Path):
    return json.loads(path.read_text())


def evaluate(input_dir: Path, manifest_path: Path, grounding_fixture: Path) -> dict:
    manifest = _load_json(manifest_path)
    original = manifest["llm_integrated_benchmark"]["models"]
    results = {}
    for model in MODELS:
        audit = _load_json(input_dir / f"{model}_audit.json")
        rows = audit["cases"]
        patterns = pattern_error_analysis(rows)
        binary = macro_classification_metrics(
            [row["ground_truth_decision"] for row in rows],
            [row["predicted_decision"] for row in rows],
            ["LEGITIMATE", "SUSPICIOUS"],
        )
        results[model] = {
            "cases": len(rows),
            "binary_macro": binary,
            "pattern": patterns,
            "posthoc_grounding": audit["summary"],
            "original_metrics_unchanged": original[model.title() if model != "phi" else "Phi-4"],
        }

    fixture = _load_json(grounding_fixture)
    fixture_traces = [
        {"context": case["context"], "report": {"evidence": case["evidence"]}}
        for case in fixture
    ]
    return {
        "source": "saved post-hoc prediction artifacts; no model inference",
        "models": results,
        "manual_grounding_fixture": {
            "cases": len(fixture),
            "expected_statuses": [case["expected_statuses"] for case in fixture],
            "measured": grounding_metrics(fixture_traces),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/final_benchmark/posthoc_audit"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/final_benchmark/final_metrics_manifest.json"))
    parser.add_argument("--grounding-fixture", type=Path, default=Path("tests/fixtures/evidence_grounding_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final_benchmark/posthoc_audit/evaluation_quality.json"))
    args = parser.parse_args()
    result = evaluate(args.input_dir, args.manifest, args.grounding_fixture)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("saved:", args.output)


if __name__ == "__main__":
    main()
