"""Small, testable investigator backend adapters.

The module uses the current shared InvestigationCase/InvestigationReport schema
and is deliberately compatible with the future v3 schema work. All adapters
normalize output through one validator; the stub needs no GPU.
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .schemas import InvestigationCase, InvestigationReport, PATTERNS, RISK_LEVELS

REPORT_FIELDS = ("decision", "pattern", "risk_level", "confidence", "evidence", "recommended_actions", "summary")


def _parse_report(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        report = dict(value)
    elif isinstance(value, str):
        report = json.loads(value)
    else:
        raise ValueError("backend response is neither JSON text nor an object")
    missing = [field for field in REPORT_FIELDS if field not in report]
    if missing:
        raise ValueError(f"report missing fields: {missing}")
    errors = InvestigationReport(**{field: report[field] for field in REPORT_FIELDS}).validate()
    if errors:
        raise ValueError("invalid report: " + "; ".join(errors))
    return report


@dataclass
class BackendResult:
    report: dict[str, Any]
    backend: str
    latency_seconds: float
    raw_response: Any = None


class StubBackend:
    name = "stub"

    def generate(self, case: InvestigationCase) -> BackendResult:
        started = time.perf_counter()
        context = case.agent_context()
        graph = context.get("graph", {}) if isinstance(context, dict) else {}
        out_degree = int(graph.get("out_degree", 0) or 0)
        in_degree = int(graph.get("in_degree", 0) or 0)
        if out_degree > 1 and in_degree > 1:
            pattern = "GATHER_SCATTER"
        elif out_degree > 1:
            pattern = "FAN_OUT"
        elif in_degree > 1:
            pattern = "FAN_IN"
        else:
            pattern = "EMERGING_UNKNOWN"
        report = {"decision": "SUSPICIOUS", "pattern": pattern, "risk_level": "MEDIUM", "confidence": 0.5,
                  "evidence": ["Deterministic stub response; corroborate with retrieved evidence."],
                  "recommended_actions": ["Review linked transactions and graph context."],
                  "summary": "Stub backend response for contract and integration tests."}
        return BackendResult(_parse_report(report), self.name, time.perf_counter() - started, report)


class CallableBackend:
    """Adapter for a local Transformer runner, vLLM client, or mocked runner."""
    def __init__(self, runner: Callable[[list[dict[str, str]]], Any], name: str):
        self.runner, self.name = runner, name

    def generate(self, case: InvestigationCase) -> BackendResult:
        started = time.perf_counter()
        messages = [{"role": "system", "content": "Return only the investigation report JSON."},
                    {"role": "user", "content": json.dumps(case.agent_context(), default=str)}]
        raw = self.runner(messages)
        text = raw.get("text", raw) if isinstance(raw, Mapping) else raw
        report = _parse_report(text)
        return BackendResult(report, self.name, time.perf_counter() - started, raw)


class TransformersInvestigatorBackend(CallableBackend):
    def __init__(self, backend: Any):
        super().__init__(lambda messages: backend.generate(messages, max_tokens=512, temperature=0.0), "transformers")


class VLLMInvestigatorBackend(CallableBackend):
    def __init__(self, backend: Any):
        super().__init__(lambda messages: backend.generate(messages, max_tokens=512, temperature=0.0), "vllm")


class ModalInvestigatorBackend(CallableBackend):
    def __init__(self, endpoint: str, timeout: int = 180):
        def call(messages):
            payload = json.dumps({"messages": messages}).encode()
            request = urllib.request.Request(endpoint, payload, {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        super().__init__(call, "modal")
