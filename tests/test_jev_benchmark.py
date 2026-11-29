import json
import math
from pathlib import Path

from src.aml.schemas import InvestigationCase
from src.evaluation.jev_benchmark import evaluate_predictions, run_predictions


class MockJev:
    def classify_case(self, case):
        suspicious = case.ground_truth["decision"] == "SUSPICIOUS"
        decision = "SUSPICIOUS" if suspicious else "LEGITIMATE"
        pattern = case.ground_truth["pattern"]
        return {
            "decision": decision,
            "pattern": pattern,
            "risk_level": case.ground_truth["risk_level"],
            "probabilities": {
                "decision": {"SUSPICIOUS": 0.9 if suspicious else 0.1, "LEGITIMATE": 0.1 if suspicious else 0.9}
            },
            "usage": {"input_tokens": 100, "output_tokens": 0},
            "latency_seconds": 0.01,
        }


def test_mock_jev_benchmark_writes_predictions_and_metrics(tmp_path):
    fixture = json.loads(Path("tests/fixtures/jev_synthetic_cases.json").read_text())
    cases = [InvestigationCase(**item) for item in fixture]
    output = tmp_path / "jev_predictions.jsonl"
    records = run_predictions(cases, MockJev(), output)
    metrics = evaluate_predictions(records)

    assert len(records) == 2
    assert output.exists()
    assert metrics["binary"]["f1"] == 1.0
    assert metrics["calibration"]["brier_score_suspicious"] is not None
    assert math.isclose(metrics["efficiency"]["estimated_input_cost_usd"], 0.0000084)


def test_synthetic_state_uses_case_context_without_ground_truth():
    fixture = json.loads(Path("tests/fixtures/jev_synthetic_cases.json").read_text())[0]
    case = InvestigationCase(**fixture)
    state = case.agent_context()
    assert "ground_truth" not in state
    assert state["transaction"]["amount"] == 25000.0
    assert state["receiver"]["historical_in_degree"] == 4
