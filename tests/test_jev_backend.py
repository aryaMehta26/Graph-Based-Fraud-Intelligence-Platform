import json

import pytest

from src.aml.backends.jev_backend import JevBackend, JevError
from src.aml.schemas import InvestigationCase


class FakeResponse:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


def test_jev_structured_classification_and_payload_has_no_labels():
    captured = {}

    def opener(request, timeout):
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse(
            {
                "model": "jev-1.14.0",
                "answers": {
                    "decision": {"type": "choice", "choice": "SUSPICIOUS", "confidence": 0.8, "probabilities": {"SUSPICIOUS": 0.8, "LEGITIMATE": 0.2}},
                    "pattern": {"type": "choice", "choice": "FAN_IN", "confidence": 0.7, "probabilities": {"FAN_IN": 0.7}},
                    "risk_level": {"type": "choice", "choice": "HIGH", "confidence": 0.9, "probabilities": {"HIGH": 0.9}},
                },
                "usage": {"input_tokens": 10, "output_tokens": 0},
            }
        )

    case = InvestigationCase(
        case_id="case-1",
        context={"account": "A", "pattern": "LEAKED", "amount": 10},
        ground_truth={"decision": "LEGITIMATE", "pattern": "NONE"},
        provenance={"secret": True},
    )
    result = JevBackend(api_key="test", opener=opener).classify_case(case)

    assert result["decision"] == "SUSPICIOUS"
    assert result["pattern"] == "FAN_IN"
    assert result["risk_level"] == "HIGH"
    assert result["probabilities"]["decision"]["SUSPICIOUS"] == 0.8
    assert "ground_truth" not in captured["payload"]["state"]
    assert "provenance" not in captured["payload"]["state"]


def test_jev_requires_api_key_before_network_call():
    with pytest.raises(JevError, match="TYPESAFE_API_KEY"):
        JevBackend(opener=lambda *_: pytest.fail("network should not run")).classify({"x": 1})


def test_jev_rejects_invalid_choice():
    def opener(request, timeout):
        return FakeResponse(
            {
                "answers": {
                    "decision": {"choice": "MAYBE"},
                    "pattern": {"choice": "NONE"},
                    "risk_level": {"choice": "LOW"},
                }
            }
        )

    with pytest.raises(JevError, match="invalid AML decision"):
        JevBackend(api_key="test", opener=opener).classify({"x": 1})
