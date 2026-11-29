"""Tests for #46: shared prompt, JSON extraction and the v3 backends.

Done-when of the issue: the same verified report from each backend on 5 cases, 0 invalid JSON,
and a stub that needs no GPU. Transformers, vLLM (OpenAI-compatible) and Modal are exercised
with fake runners / a fake HTTP server, so no model or network is needed.
"""
import io
import json
import urllib.request

import pytest

from test_retrieval import ROWS, case_for, explainer, store  # noqa: F401  (fixture)
from src.aml.v3.backends import (BackendInfo, ModalBackend, OpenAICompatibleBackend, RunnerBackend,  # noqa: E402
                                 StubBackend, make_backend)
from src.aml.v3.evaluation import ModelInvestigator  # noqa: E402
from src.aml.v3.prompt import PROMPT_VERSION, SYSTEM_PROMPT, extract_json, messages_for, sft_example  # noqa: E402
from src.aml.v3.schemas import IBM_PATTERNS, MODEL_OUTPUT_SCHEMA  # noqa: E402
from src.aml.v3.verifier import verify_with_retry  # noqa: E402

ALERT_ROWS = [17, 14, 4, 9, 8]   # five different payments of the scenario as alerts


@pytest.fixture(scope="module")
def cases(explainer):
    s = store()
    return [case_for(explainer, s=s, alert=r)[0] for r in ALERT_ROWS]


def case_id_from(messages):
    return json.loads(messages[1]["content"].split("\n", 1)[1].split("\n\n")[0])["case_id"]


def test_prompt_shape_and_content(cases):
    case = cases[0]
    msgs = messages_for(case)
    assert [m["role"] for m in msgs] == ["system", "user"]
    payload = json.loads(msgs[1]["content"].removeprefix("Case:\n"))
    assert payload == json.loads(json.dumps(case.model_input(), default=str))
    assert "provenance" not in payload and "budget" not in payload
    for p in IBM_PATTERNS:
        assert p in SYSTEM_PROMPT
    for key in MODEL_OUTPUT_SCHEMA["required"]:
        assert f'"{key}"' in SYSTEM_PROMPT
    with_feedback = messages_for(case, "Fix: ev_x does not exist.")
    assert len(with_feedback) == 2 and with_feedback[1]["content"].endswith("Fix: ev_x does not exist.")


def test_sft_example_uses_the_same_prompt(cases):
    row = sft_example(cases[0], {"assessment": {"verdict": "NOT_SUPPORTED", "pattern": "NONE", "risk_level": "LOW"}})
    assert row["messages"][:2] == messages_for(cases[0]) and row["prompt_version"] == PROMPT_VERSION
    assert json.loads(row["messages"][2]["content"])["assessment"]["verdict"] == "NOT_SUPPORTED"


@pytest.mark.parametrize("text", [
    '{"a": 1}',
    '```json\n{"a": 1}\n```',
    'Here is the report: {"a": 1} Hope this helps {"b": 2}',
    'note {not json} then {"a": 1}',
])
def test_extract_json(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_keeps_braces_inside_strings():
    assert extract_json('{"claim": "set {A, B}", "n": 2}') == {"claim": "set {A, B}", "n": 2}


def test_extract_json_fails_without_an_object():
    with pytest.raises(ValueError):
        extract_json("I think it is suspicious.")


def fake_http(monkeypatch, answers, sent):
    """Replace urlopen; answers(payload) -> response JSON; payloads are recorded in sent."""
    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(request, timeout=None):
        payload = json.loads(request.data)
        sent.append((request.full_url, payload))
        return Response(json.dumps(answers(payload)).encode())
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


def test_every_backend_gives_the_same_verified_report(cases, monkeypatch):
    stub = StubBackend()
    expected = {c.case_id: stub.generate(c) for c in cases}
    answer = lambda msgs: json.dumps(expected[case_id_from(msgs)])
    sent = []

    def server(payload):
        if "model" in payload:  # OpenAI-compatible chat completion
            return {"choices": [{"message": {"content": answer(payload["messages"])}}]}
        return {"text": answer(payload["messages"]), "prompt_tokens": 4000, "output_tokens": 300}
    fake_http(monkeypatch, server, sent)

    backends = {
        "stub": stub,
        "transformers": RunnerBackend(lambda m, **k: {"text": "```json\n" + answer(m) + "\n```", "prompt_tokens": 10,
                                                      "output_tokens": 5}, BackendInfo("transformers", "fake")),
        "openai": OpenAICompatibleBackend("http://vllm:8000/v1", "aml"),
        "modal": ModalBackend("https://modal.example/investigate"),
    }
    reports = {}
    for name, backend in backends.items():
        inv = ModelInvestigator(name, backend.generate)
        reports[name] = []
        for c in cases:
            report, attempts = inv.investigate(c)
            assert len(attempts) == 1 and attempts[0]["parsed"] and attempts[0]["hard"] == [], name  # 0 invalid JSON
            d = report.to_dict()
            d.pop("provenance")
            reports[name].append(d)
    for name in backends:
        assert reports[name] == reports["stub"], name
    verdicts = {r["verification"]["final_verdict"] for r in reports["stub"]}
    assert len(verdicts) >= 2  # the five cases are not all the same answer

    vllm_calls = [p for u, p in sent if u.endswith("/chat/completions")]
    assert vllm_calls and vllm_calls[0]["response_format"]["json_schema"]["schema"] == MODEL_OUTPUT_SCHEMA
    assert vllm_calls[0]["temperature"] == 0.0 and vllm_calls[0]["messages"][0]["content"] == SYSTEM_PROMPT
    modal_calls = [p for u, p in sent if "modal" in u]
    assert modal_calls[0]["json_schema"] == MODEL_OUTPUT_SCHEMA
    assert backends["modal"].info.prompt_tokens == 4000 * len(cases)


def test_backend_errors_become_a_failed_attempt_and_analyst_review(cases):
    def broken(messages, **_):
        raise TimeoutError("endpoint did not answer")
    backend = RunnerBackend(broken, BackendInfo("modal"))
    report, attempts = verify_with_retry(cases[0], backend.generate)
    assert len(attempts) == 2 and all("backend error" in a["hard"][0] for a in attempts)
    assert report.verification.final_verdict == "INSUFFICIENT_EVIDENCE"
    assert "analyst_review_required" in report.verification.flags


def test_prose_answer_is_retried_with_feedback(cases):
    seen = []
    good = StubBackend().generate(cases[0])

    def runner(messages, **_):
        seen.append(messages[1]["content"])
        return "The alert looks suspicious." if len(seen) == 1 else json.dumps(good)
    report, attempts = verify_with_retry(cases[0], RunnerBackend(runner, BackendInfo("transformers")).generate)
    assert len(attempts) == 2 and not attempts[0]["parsed"] and attempts[1]["hard"] == []
    assert "not a single valid JSON object" in seen[1]


def test_make_backend_specs():
    assert make_backend("stub").name == "stub"
    b = make_backend("openai:http://localhost:8000/v1,model=aml-gemma")
    assert b.info.name == "openai" and b.info.model == "aml-gemma" and b.constrained
    assert make_backend("modal:https://x.modal.run/investigate").info.name == "modal"
    with pytest.raises(ValueError):
        make_backend("openai:http://localhost:8000/v1")
    with pytest.raises(ValueError):
        make_backend("colab:anything")
