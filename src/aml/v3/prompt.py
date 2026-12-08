"""The investigator prompt for case v3, shared by training (#43) and every backend (#46).

Training and inference must see exactly the same text, so both build their messages here.
The model receives case.model_input() (alert, detector, why_flagged, evidence items with ids,
typology knowledge) and must answer with one JSON object matching MODEL_OUTPUT_SCHEMA.
Retry feedback from the verifier is appended to the same user message, because some chat
templates (Gemma) require strictly alternating roles.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from .schemas import IBM_PATTERNS, MODEL_OUTPUT_SCHEMA, CaseV3

PROMPT_VERSION = "investigator-prompt-v3.0"

SYSTEM_PROMPT = f"""You are an anti-money-laundering investigator. An automated detector (M4) raised an alert on one payment. Decide whether the evidence in the case supports the alert.

Rules:
1. Use only the case. Every claim cites the evidence ids it relies on (for example "ev_cycle"). Never cite an id that is not in the case.
2. Every number you write in a claim must appear in the evidence you cite. Do not invent amounts, counts or dates.
3. The detector score and the why_flagged reasons explain why the alert was raised. They are not proof: judge the behaviour shown in the evidence.
4. Verdict:
   - SUPPORTED: the evidence shows a laundering structure or behaviour.
   - NOT_SUPPORTED: the evidence points to ordinary activity (for example an established relationship and no laundering structure).
   - INSUFFICIENT_EVIDENCE: too little history or information to decide; list what is missing.
5. Pattern: one of {", ".join(IBM_PATTERNS)}; EMERGING_UNKNOWN for suspicious behaviour that matches none of them; NONE when the verdict is not SUPPORTED.
6. Risk level: LOW, MEDIUM, HIGH or CRITICAL.
7. Put evidence for the verdict in "supporting" and evidence against it in "contradicting". "behavioral_explanation" describes what the accounts did, in one to three cited claims.
8. Answer with one JSON object only, no other text, with exactly these fields:
{{"assessment": {{"verdict": ..., "pattern": ..., "risk_level": ...}},
 "behavioral_explanation": [{{"claim": ..., "evidence_ids": [...]}}],
 "supporting": [{{"claim": ..., "evidence_ids": [...]}}],
 "contradicting": [{{"claim": ..., "evidence_ids": [...]}}],
 "missing": [...],
 "recommended_actions": [...]}}"""


def user_message(case: CaseV3, feedback: Optional[str] = None) -> str:
    text = "Case:\n" + json.dumps(case.model_input(), separators=(",", ":"), default=str)
    if feedback:
        text += "\n\n" + feedback
    return text


def messages_for(case: CaseV3, feedback: Optional[str] = None) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(case, feedback)}]


def sft_example(case: CaseV3, target_output: dict[str, Any]) -> dict[str, Any]:
    """One chat-format training row: the same messages the backends send, plus the target answer."""
    return {"messages": messages_for(case) + [{"role": "assistant",
                                               "content": json.dumps(target_output, separators=(",", ":"))}],
            "prompt_version": PROMPT_VERSION}


def extract_json(text: Any) -> dict[str, Any]:
    """The first complete JSON object in a model answer (code fences and trailing text ignored)."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        raise ValueError("model answer is not text")
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start >= 0:
        try:
            value, _ = decoder.raw_decode(text[start:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    raise ValueError("no JSON object in the model answer")


OUTPUT_SCHEMA = MODEL_OUTPUT_SCHEMA
