"""Investigator backends for case v3 (#46).

Every backend has the same interface, ``generate(case, feedback=None) -> dict``: it builds
the shared prompt (prompt.py), runs a model and returns the parsed JSON answer. The
evaluation runner wraps it in ModelInvestigator, which verifies the report and retries once.

  StubBackend               no model, no GPU: answers with the rules' output (variant A as JSON)
  RunnerBackend             any chat runner ``runner(messages, max_tokens, temperature, json_schema)``
  TransformersBackendV3     local Hugging Face model + optional LoRA adapter (GPU lab / Colab);
                            no constrained decoding, so it relies on JSON extraction + the verifier
  OpenAICompatibleBackend   a vLLM (or other OpenAI-compatible) server; sends MODEL_OUTPUT_SCHEMA
                            as response_format so decoding is constrained to valid JSON
  ModalBackend              the Modal endpoint served in #51: POST {"messages", "json_schema",
                            "max_tokens", "temperature"} -> {"text": ...}

make_backend("stub" | "transformers:<model>[@rev][,adapter=<dir>]" | "openai:<base_url>,model=<name>"
             | "modal:<url>") builds one from a short spec, e.g. on the command line.

vLLM server with n-gram speculative decoding (lower latency on long, repetitive JSON):
    vllm serve <model> --enable-lora --lora-modules aml=<adapter> \\
         --speculative-config '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}'
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .prompt import OUTPUT_SCHEMA, PROMPT_VERSION, extract_json, messages_for
from .schemas import CaseV3

Runner = Callable[..., Any]  # runner(messages, max_tokens=..., temperature=..., json_schema=...) -> text | dict


@dataclass
class BackendInfo:
    name: str
    model: Optional[str] = None
    revision: Optional[str] = None
    adapter: Optional[str] = None
    prompt_version: str = PROMPT_VERSION
    calls: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    last_raw: Any = field(default=None, repr=False)


class RunnerBackend:
    def __init__(self, runner: Runner, info: BackendInfo, max_tokens: int = 1024, temperature: float = 0.0,
                 constrained: bool = False):
        self.runner, self.info = runner, info
        self.max_tokens, self.temperature, self.constrained = max_tokens, temperature, constrained

    @property
    def name(self) -> str:
        return self.info.name

    def generate(self, case: CaseV3, feedback: Optional[str] = None) -> dict[str, Any]:
        started = time.perf_counter()
        raw = self.runner(messages_for(case, feedback), max_tokens=self.max_tokens, temperature=self.temperature,
                          json_schema=OUTPUT_SCHEMA if self.constrained else None)
        self.info.calls += 1
        self.info.seconds += time.perf_counter() - started
        self.info.last_raw = raw
        if isinstance(raw, dict):
            self.info.prompt_tokens += int(raw.get("prompt_tokens") or 0)
            self.info.output_tokens += int(raw.get("output_tokens") or 0)
        text = raw.get("text", raw) if isinstance(raw, dict) and "assessment" not in raw else raw
        return extract_json(text)

    __call__ = generate


class StubBackend(RunnerBackend):
    """Answers with the rules' report as JSON; exercises the whole path without a model."""

    def __init__(self):
        from .verifier import rules_report

        def runner(messages, **_):
            raise AssertionError("not used")
        super().__init__(runner, BackendInfo("stub", model="rules"))
        self._rules = rules_report

    def generate(self, case: CaseV3, feedback: Optional[str] = None) -> dict[str, Any]:
        started = time.perf_counter()
        r = self._rules(case)
        out = {"assessment": {"verdict": r.assessment.verdict, "pattern": r.assessment.pattern,
                              "risk_level": r.assessment.risk_level},
               "behavioral_explanation": [vars(c) for c in r.why_flagged.behavioral_explanation],
               "supporting": [vars(c) for c in r.supporting], "contradicting": [vars(c) for c in r.contradicting],
               "missing": list(r.missing), "recommended_actions": list(r.recommended_actions)}
        self.info.calls += 1
        self.info.seconds += time.perf_counter() - started
        return json.loads(json.dumps(out))

    __call__ = generate


def TransformersBackendV3(model_id: str, revision: str = "main", adapter_path: Optional[str] = None,
                          max_tokens: int = 1024, **model_kwargs) -> RunnerBackend:
    """Hugging Face model (+ LoRA adapter) through the existing src.aml.backend.TransformersBackend."""
    from ..backend import TransformersBackend

    model = TransformersBackend(model_id, revision=revision, adapter_path=adapter_path, **model_kwargs)

    def runner(messages, max_tokens, temperature, json_schema=None):
        return model.generate(messages, max_tokens=max_tokens, temperature=temperature)
    return RunnerBackend(runner, BackendInfo("transformers", model_id, revision, adapter_path), max_tokens)


def _post(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    request = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def OpenAICompatibleBackend(base_url: str, model: str, api_key: str = "local", timeout: int = 180,
                            max_tokens: int = 1024, constrained: bool = True) -> RunnerBackend:
    url = base_url.rstrip("/") + "/chat/completions"

    def runner(messages, max_tokens, temperature, json_schema=None):
        payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if json_schema is not None:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "aml_report", "schema": json_schema, "strict": True}}
        data = _post(url, payload, {"Authorization": f"Bearer {api_key}"}, timeout)
        return data["choices"][0]["message"]["content"]
    return RunnerBackend(runner, BackendInfo("openai", model), max_tokens, constrained=constrained)


def ModalBackend(endpoint: str, timeout: int = 300, max_tokens: int = 1024, model: Optional[str] = None,
                 constrained: bool = True) -> RunnerBackend:
    def runner(messages, max_tokens, temperature, json_schema=None):
        return _post(endpoint, {"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                                "json_schema": json_schema}, {}, timeout)
    return RunnerBackend(runner, BackendInfo("modal", model), max_tokens, constrained=constrained)


def make_backend(spec: str) -> RunnerBackend:
    """stub | transformers:<model>[@rev][,adapter=<dir>] | openai:<base_url>,model=<name> | modal:<url>"""
    kind, _, rest = spec.partition(":")
    parts = rest.split(",") if rest else []
    head = parts[0] if parts else ""
    opts = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
    if kind == "stub":
        return StubBackend()
    if kind == "transformers":
        model_id, _, rev = head.partition("@")
        return TransformersBackendV3(model_id, rev or "main", opts.get("adapter"),
                                     load_in_4bit=opts.get("4bit", "1") == "1", device_map="auto")
    if kind == "openai":
        if "model" not in opts:
            raise ValueError("openai backend needs model=<name>")
        import os
        return OpenAICompatibleBackend(head, opts["model"], api_key=opts.get("key", os.getenv("V3_API_KEY", "local")))
    if kind == "modal":
        return ModalBackend(rest)
    raise ValueError(f"unknown backend spec {spec!r}")
