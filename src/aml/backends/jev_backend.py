"""Small, structured adapter for TypeSafe Jev.

Jev is not a causal text-generation model.  This adapter intentionally exposes
typed classification results instead of pretending that Jev returned an AML
report string.  It performs no network call until ``classify`` or
``classify_case`` is invoked.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping

from ..schemas import InvestigationCase, PATTERNS, RISK_LEVELS


class JevError(RuntimeError):
    """Raised when a Jev request or response cannot be used."""


class JevBackend:
    """Call the TypeSafe System One API for AML decisions.

    The request contains only ``state`` and typed questions.  Ground-truth
    fields are removed when an ``InvestigationCase`` is supplied.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "jev-1.14.0",
        endpoint: str = "https://api.typesafe.ai/v1/systemone",
        timeout: float = 30.0,
        max_retries: int = 2,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("TYPESAFE_API_KEY")
        self.model = model
        self.endpoint = endpoint
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self._opener = opener or urllib.request.urlopen

    @staticmethod
    def _questions() -> dict[str, dict[str, Any]]:
        return {
            "decision": {
                "type": "choice",
                "instructions": "Is this AML case suspicious or legitimate?",
                "criteria": {
                    "SUSPICIOUS": "Evidence indicates potentially illicit or anomalous activity.",
                    "LEGITIMATE": "Evidence does not indicate suspicious activity.",
                },
            },
            "pattern": {
                "type": "choice",
                "instructions": "Which single transaction or graph pattern best describes this case?",
                "criteria": {pattern: pattern for pattern in sorted(PATTERNS)},
            },
            "risk_level": {
                "type": "choice",
                "instructions": "What risk level is supported by the evidence?",
                "criteria": {level: level for level in sorted(RISK_LEVELS)},
            },
        }

    def _request(self, state: Any) -> tuple[dict[str, Any], float]:
        if not self.api_key:
            raise JevError("TYPESAFE_API_KEY is required for a real Jev request")

        payload = {"model": self.model, "state": state, "questions": self._questions()}
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, default=str).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                with self._opener(request, timeout=self.timeout) as response:
                    return json.loads(response.read()), time.perf_counter() - started
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if not retryable or attempt >= self.max_retries:
                    raise JevError(f"Jev request failed with HTTP {exc.code}") from exc
                time.sleep(min(2**attempt, 4))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt >= self.max_retries:
                    raise JevError("Jev request failed") from exc
                time.sleep(min(2**attempt, 4))

        raise JevError("Jev request failed unexpectedly")

    @staticmethod
    def _answer(response: Mapping[str, Any], name: str) -> Mapping[str, Any]:
        try:
            answer = response["answers"][name]
        except (KeyError, TypeError) as exc:
            raise JevError(f"Jev response is missing answer: {name}") from exc
        if not isinstance(answer, Mapping):
            raise JevError(f"Jev answer is not an object: {name}")
        return answer

    def classify(self, state: Any) -> dict[str, Any]:
        """Return structured AML predictions and raw probability distributions."""

        response, latency = self._request(state)
        decision = self._answer(response, "decision")
        pattern = self._answer(response, "pattern")
        risk = self._answer(response, "risk_level")

        result = {
            "model": response.get("model", self.model),
            "decision": decision.get("choice"),
            "pattern": pattern.get("choice"),
            "risk_level": risk.get("choice"),
            "confidence": decision.get("confidence"),
            "probabilities": {
                "decision": decision.get("probabilities"),
                "pattern": pattern.get("probabilities"),
                "risk_level": risk.get("probabilities"),
            },
            "question_confidence": {
                "decision": decision.get("confidence"),
                "pattern": pattern.get("confidence"),
                "risk_level": risk.get("confidence"),
            },
            "usage": response.get("usage", {}),
            "latency_seconds": latency,
        }

        if result["decision"] not in {"SUSPICIOUS", "LEGITIMATE"}:
            raise JevError("Jev returned an invalid AML decision")
        if result["pattern"] not in PATTERNS:
            raise JevError("Jev returned an invalid AML pattern")
        if result["risk_level"] not in RISK_LEVELS:
            raise JevError("Jev returned an invalid AML risk level")
        return result

    def classify_case(self, case: InvestigationCase) -> dict[str, Any]:
        """Classify a case after removing evaluator-only labels and provenance."""

        return self.classify(case.agent_context())
