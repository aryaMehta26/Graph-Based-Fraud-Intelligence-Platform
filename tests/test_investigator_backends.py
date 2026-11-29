import json

from src.aml.investigator_backends import (
    CallableBackend,
    StubBackend,
    _parse_report,
)
from src.aml.schemas import InvestigationCase


def _case(i=0):
    return InvestigationCase(
        case_id=f"case-{i}",
        context={"transaction": {"amount": 10}, "graph": {"out_degree": 2, "in_degree": 0}},
        ground_truth={"pattern": "FAN_OUT"},
    )


def test_stub_backend_returns_valid_json_report_for_five_cases():
    backend = StubBackend()
    results = [backend.generate(_case(i)) for i in range(5)]
    assert len(results) == 5
    assert all(result.report["pattern"] == "FAN_OUT" for result in results)
    for result in results:
        assert _parse_report(json.dumps(result.report)) == result.report


def test_callable_backend_normalizes_transformer_vllm_style_text():
    report = {
        "decision": "LEGITIMATE", "pattern": "NONE", "risk_level": "LOW", "confidence": 0.9,
        "evidence": [], "recommended_actions": [], "summary": "No supported pattern.",
    }
    backend = CallableBackend(lambda messages: {"text": json.dumps(report)}, "mock")
    assert backend.generate(_case()).report == report


def test_invalid_backend_report_is_rejected():
    backend = CallableBackend(lambda messages: {"text": "{}"}, "mock")
    try:
        backend.generate(_case())
    except ValueError as exc:
        assert "missing fields" in str(exc)
    else:
        raise AssertionError("invalid report should be rejected")

