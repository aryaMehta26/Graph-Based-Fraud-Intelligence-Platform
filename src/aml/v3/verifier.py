"""Verifier for investigator reports, and the rules-only investigator (ablation variant A) (#45).

verify(case, report) runs deterministic checks and fills report.verification:

  hard failures  -> final verdict INSUFFICIENT_EVIDENCE, analyst review required
    schema         the report validates against the case (enums, claims cite something,
                   why_flagged equals the code-computed SHAP list)
    citations      every cited evidence id exists in the case
    numbers        every number written in a claim appears in the evidence it cites
                   (or in the detector output), allowing rounding. Amounts and other large
                   numbers are checked reliably; a small count can match by coincidence
                   (a "4" may exist somewhere else in the cited item).
    dates          no date or time in a claim is after the alert
  soft flags     -> verdict kept, analyst review required
    pattern        the claimed pattern's graph signature is absent from the evidence
    consistency    SUPPORTED with no structural signal, NOT_SUPPORTED that ignores strong
                   structural signals without a contradicting claim, INSUFFICIENT_EVIDENCE
                   with nothing listed as missing

Every NOT_SUPPORTED final verdict carries analyst_review_required: the system advises, an
analyst closes.

verify_with_retry(case, generate) calls a backend, verifies, and on a hard failure calls it
again once with the list of problems.

rules_report(case) is variant A: a verdict, pattern and cited claims from the evidence alone,
no model. Its thresholds are fixed here and may be tuned on dev only.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .schemas import (Assessment, CaseV3, Claim, ReportV3, Verification, WhyFlagged, _parse_time)

VERIFIER_VERSION = "verifier-v3.0"

# ---------------------------------------------------------------------- signals


@dataclass
class RuleConfig:
    fan_in_distinct_7d: int = 5        # receiver paid by this many accounts in 7 days
    fan_out_distinct_7d: int = 5       # sender paid this many accounts in 7 days
    hub_distinct_7d: int = 3           # pass-through hub: in and out partners in 7 days
    weak_fan_7d: int = 3               # enough to support a FAN_* pattern claimed by a model


def signals(case: CaseV3, cfg: Optional[RuleConfig] = None) -> dict[str, Any]:
    """Structural facts read from the evidence items (absent items give None)."""
    cfg = cfg or RuleConfig()
    ev = {e.id: e.data for e in case.evidence}

    def get(item: str, *path, default=None):
        value = ev.get(item)
        for p in path:
            if not isinstance(value, dict):
                return default
            value = value.get(p)
        return default if value is None else value

    snd_out7 = get("ev_counterparties", "sender_paid", "distinct_7d", default=0)
    rcv_in7 = get("ev_counterparties", "receiver_paid_by", "distinct_7d", default=0)
    snd_received_7d = get("ev_pass_through", "received_7d", default=0)
    return {
        "items": set(ev),
        "cycle": bool(get("ev_cycle", "closes_cycle", default=False)),
        "cycle_lengths": get("ev_cycle", "cycles_by_length", default={}),
        "converging_in": len(get("ev_flow_in", "converging_origins", default=[])),
        "reconverging_out": len(get("ev_flow_out", "converging_end_points", default=[])),
        "reached_receiver": get("ev_flow_out", "paths_reaching_receiver", default=0),
        "flow_in_paths": get("ev_flow_in", "paths", default=0),
        "flow_in_intermediaries": get("ev_flow_in", "intermediaries", default=0),
        "flow_out_paths": get("ev_flow_out", "paths", default=0),
        "sender_out_7d": snd_out7,
        "receiver_in_7d": rcv_in7,
        "sender_received_7d": snd_received_7d,
        "fan_in": rcv_in7 >= cfg.fan_in_distinct_7d,
        "fan_out": snd_out7 >= cfg.fan_out_distinct_7d,
        "hub": snd_received_7d >= cfg.hub_distinct_7d and snd_out7 >= cfg.hub_distinct_7d,
        "established": get("ev_pair", "relationship") == "established",
        "pair_count": get("ev_pair", "sender_to_receiver", "count", default=0),
        "reverse_count": get("ev_pair", "receiver_to_sender", "count", default=0),
        "thin_history": (get("ev_sender_history", "recent_total", default=0) == 0
                         or get("ev_receiver_history", "recent_total", default=0) == 0),
        "truncated": {i for i in ("ev_flow_in", "ev_flow_out", "ev_cycle") if get(i, "truncated", default=False)},
    }


def strong_signals(sig: dict[str, Any]) -> list[str]:
    names = []
    if sig["cycle"]:
        names.append("cycle")
    if sig["converging_in"]:
        names.append("converging_in")
    if sig["reconverging_out"] or sig["reached_receiver"]:
        names.append("reconverging_out")
    if sig["fan_in"]:
        names.append("fan_in")
    if sig["fan_out"]:
        names.append("fan_out")
    return names


# Which evidence must be present to judge each pattern, and the signature that supports it.
_PATTERN_RULES: dict[str, tuple[tuple[str, ...], Callable[[dict, RuleConfig], bool]]] = {
    "CYCLE": (("ev_cycle",), lambda s, c: s["cycle"]),
    "FAN_IN": (("ev_counterparties",), lambda s, c: s["receiver_in_7d"] >= c.weak_fan_7d),
    "FAN_OUT": (("ev_counterparties",), lambda s, c: s["sender_out_7d"] >= c.weak_fan_7d),
    "SCATTER_GATHER": (("ev_flow_in", "ev_flow_out"),
                       lambda s, c: bool(s["converging_in"] or s["reconverging_out"] or s["reached_receiver"])),
    "GATHER_SCATTER": (("ev_counterparties", "ev_pass_through"),
                       lambda s, c: s["hub"] or (s["receiver_in_7d"] >= c.weak_fan_7d and s["sender_out_7d"] >= c.weak_fan_7d)),
    "STACK": (("ev_flow_in", "ev_flow_out"),
              lambda s, c: s["flow_in_intermediaries"] >= 2 or bool(s["reached_receiver"] or s["reconverging_out"])),
    "BIPARTITE": (("ev_counterparties",), lambda s, c: s["sender_out_7d"] >= 2 and s["receiver_in_7d"] >= 2),
    "RANDOM": (("ev_flow_in", "ev_flow_out"), lambda s, c: s["flow_in_paths"] > 0 or s["flow_out_paths"] > 0),
}


def structural_check(case: CaseV3, pattern: str, cfg: Optional[RuleConfig] = None) -> str:
    """supports / contradicts / inconclusive for a claimed pattern."""
    cfg = cfg or RuleConfig()
    if pattern not in _PATTERN_RULES:
        return "inconclusive"
    needed, rule = _PATTERN_RULES[pattern]
    sig = signals(case, cfg)
    if not all(i in sig["items"] for i in needed):
        return "inconclusive"  # evidence dropped by the budget
    if rule(sig, cfg):
        return "supports"
    return "inconclusive" if sig["truncated"] & set(needed) else "contradicts"


# ---------------------------------------------------------------------- numbers in claims

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b")
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_UNIT = re.compile(r"\b(\d+)\s*-?\s*(h|hr|hrs|hours?|days?|d|minutes?|mins?|weeks?|step|hop|hops|cycle|day)\b", re.I)
_WINDOW_UNITS = {1, 2, 3, 4, 7, 24, 30, 48, 60}
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?!\.?\w)%?")
_MULTIPLIER = re.compile(r"(\d)\s*[x\u00d7](?!\w)")
_ACCOUNT = re.compile(r"\b(?=[0-9A-F]*[A-F])[0-9A-F]{6,}\b")
_TX = re.compile(r"\bT\d+\b")


def claim_numbers(text: str) -> tuple[list[str], list[str]]:
    """(numbers to check, dates/times mentioned). Account ids, transaction ids and look-back
    windows such as '24 hours' or '7 days' are not checked."""
    dates = _DATE.findall(text)
    text = _DATE.sub(" ", text)
    text = _CLOCK.sub(" ", text)
    text = _ACCOUNT.sub(" ", text)
    text = _TX.sub(" ", text)
    text = _MULTIPLIER.sub(r"\1 ", text)
    text = _UNIT.sub(lambda m: " " if int(m.group(1)) in _WINDOW_UNITS else m.group(0), text)
    nums = [n.replace(",", "") for n in _NUMBER.findall(text)]
    return [n for n in nums if n.strip("+-")], dates


def _numeric_leaves(value: Any, out: list[float], strings: Optional[set] = None) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        out.append(float(value))
    elif isinstance(value, str):
        if strings is not None:
            strings.add(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and k.isdigit():
                out.append(float(k))  # e.g. cycles_by_length {"3": 2}
            _numeric_leaves(v, out, strings)
    elif isinstance(value, list):
        out.append(float(len(value)))
        for v in value:
            _numeric_leaves(v, out, strings)


def grounded(number: str, values: list[float]) -> bool:
    """A claimed number matches an evidence value:
    - "85%" matches 85 or a ratio 0.85; other numbers never match ratios * 100
    - "6.2" matches any value that rounds to 6.2
    - "34" matches only a whole-number value 34 (not an amount of 34.12)
    - numbers of 100 or more also match within 1% ("about 12,000")"""
    percent = number.endswith("%")
    text = number.rstrip("%")
    x = float(text)
    decimals = len(text.split(".")[1]) if "." in text else 0
    for y in values:
        for cand in ((y, y * 100) if percent else (y,)):
            if decimals and round(cand, decimals) == x:
                return True
            if not decimals and float(cand).is_integer() and cand == x:
                return True
            if not decimals and percent and round(cand) == x:
                return True
            if abs(x) >= 100 and abs(cand - x) <= 0.01 * abs(cand):
                return True
    return False


# ---------------------------------------------------------------------- verify


@dataclass
class VerifyResult:
    hard: list[str]
    soft: list[str]

    @property
    def passed(self) -> bool:
        return not self.hard


def check(case: CaseV3, report: ReportV3, cfg: Optional[RuleConfig] = None) -> tuple[VerifyResult, Verification]:
    cfg = cfg or RuleConfig()
    hard, soft = [], []
    hard += report.validate(case)
    known = case.evidence_ids()
    cited = report.cited_ids()
    invalid = sorted({i for i in cited if i not in known})
    data = {e.id: e.data for e in case.evidence}
    context: list[float] = []
    # The detector output may be quoted in any claim; feature values may not (cite the evidence).
    _numeric_leaves({"score": case.detector.score, "threshold": case.detector.threshold,
                     "calibrated": case.detector.calibrated_probability,
                     "shap": [c.shap for c in case.detector_explanation]}, context)
    cutoff = _parse_time(case.as_of)
    for where, claims in (("behavioral_explanation", report.why_flagged.behavioral_explanation),
                          ("supporting", report.supporting), ("contradicting", report.contradicting)):
        for i, claim in enumerate(claims):
            values, strings = list(context), set()
            for ev_id in claim.evidence_ids:
                if ev_id in data:
                    _numeric_leaves(data[ev_id], values, strings)
            numbers, dates = claim_numbers(claim.claim)
            bad = [n for n in numbers if n not in strings and not grounded(n, values)]
            if bad:
                hard.append(f"{where}[{i}]: numbers not in the cited evidence: {', '.join(bad)}")
            for d in dates:
                t = _parse_time(d.replace(" ", "T"))
                if t is not None and cutoff is not None and t > cutoff:
                    hard.append(f"{where}[{i}]: mentions {d}, after the alert")

    sig = signals(case, cfg)
    verdict, pattern = report.assessment.verdict, report.assessment.pattern
    structure = structural_check(case, pattern, cfg) if verdict == "SUPPORTED" else "inconclusive"
    if verdict == "SUPPORTED" and structure == "contradicts":
        soft.append(f"pattern {pattern} is not visible in the evidence")
    strong = strong_signals(sig)
    if verdict == "SUPPORTED" and not strong and structure != "supports":
        soft.append("SUPPORTED without any structural signal in the evidence")
    if verdict == "NOT_SUPPORTED" and strong and not report.contradicting:
        soft.append(f"NOT_SUPPORTED ignores structural signals ({', '.join(strong)}) without a contradicting claim")
    if verdict == "INSUFFICIENT_EVIDENCE" and not report.missing:
        soft.append("INSUFFICIENT_EVIDENCE but nothing is listed as missing")

    final = "INSUFFICIENT_EVIDENCE" if hard else verdict
    flags = []
    if hard:
        flags.append("failed_verification")
    if soft:
        flags.append("verifier_warning")
    if hard or soft or final == "NOT_SUPPORTED":
        flags.append("analyst_review_required")
    verification = Verification(
        citations_valid=sum(1 for i in cited if i in known), citations_invalid=sum(1 for i in cited if i not in known),
        invalid_ids=invalid, structural_check=structure, final_verdict=final, flags=flags)
    return VerifyResult(hard, soft), verification


def verify(case: CaseV3, report: ReportV3, cfg: Optional[RuleConfig] = None) -> VerifyResult:
    """Check the report and attach its Verification (in place)."""
    result, verification = check(case, report, cfg)
    report.verification = verification
    report.provenance = {**report.provenance, "verifier": VERIFIER_VERSION,
                         "verifier_hard": result.hard, "verifier_soft": result.soft}
    return result


def feedback(result: VerifyResult) -> str:
    lines = ["Your previous report failed verification. Fix these problems and answer again with the same JSON fields:"]
    lines += [f"- {p}" for p in result.hard]
    lines.append("Cite only evidence ids that exist in the case, and only write numbers that appear in the evidence you cite.")
    return "\n".join(lines)


def fallback_report(case: CaseV3, reason: str) -> ReportV3:
    """When the model never returns a usable report: no verdict, analyst review."""
    report = ReportV3(case_id=case.case_id, as_of=case.as_of, detector=case.detector,
                      why_flagged=WhyFlagged(list(case.detector_explanation)),
                      assessment=Assessment("INSUFFICIENT_EVIDENCE", "NONE", _risk(case)),
                      missing=["a valid investigator report"],
                      recommended_actions=["Review the case manually; the investigator output was unusable."],
                      provenance={"fallback": reason})
    report.verification = Verification(final_verdict="INSUFFICIENT_EVIDENCE",
                                       flags=["model_output_invalid", "failed_verification", "analyst_review_required"])
    return report


def verify_with_retry(case: CaseV3, generate: Callable[[CaseV3, Optional[str]], Any],
                      max_attempts: int = 2, provenance: Optional[dict] = None,
                      cfg: Optional[RuleConfig] = None) -> tuple[ReportV3, list[dict]]:
    """generate(case, feedback_or_None) returns the model output (JSON string or dict).
    Returns the verified report and one record per attempt."""
    attempts, note = [], None
    last_report: Optional[ReportV3] = None
    for n in range(1, max_attempts + 1):
        try:
            raw = generate(case, note)
        except Exception as exc:  # backend down, timeout, no JSON in the answer: counts as a failed attempt
            attempts.append({"attempt": n, "parsed": False, "hard": [f"backend error: {type(exc).__name__}: {exc}"]})
            note = feedback(VerifyResult(["the previous answer was not a single valid JSON object"], []))
            continue
        try:
            report = ReportV3.from_model_output(case, raw, {**(provenance or {}), "attempt": n})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            attempts.append({"attempt": n, "parsed": False, "hard": [f"invalid model output: {exc}"]})
            note = feedback(VerifyResult([f"the output was not valid JSON with the required fields ({exc})"], []))
            continue
        result = verify(case, report, cfg)
        attempts.append({"attempt": n, "parsed": True, "hard": result.hard, "soft": result.soft})
        last_report = report
        if result.passed:
            return report, attempts
        note = feedback(result)
    if last_report is None:
        return fallback_report(case, "no parsable output"), attempts
    return last_report, attempts


# ---------------------------------------------------------------------- variant A


def _risk(case: CaseV3) -> str:
    p = case.detector.calibrated_probability if case.detector.calibrated_probability is not None else case.detector.score
    return "CRITICAL" if p >= 0.95 else "HIGH" if p >= 0.8 else "MEDIUM" if p >= 0.5 else "LOW"


def rules_report(case: CaseV3, cfg: Optional[RuleConfig] = None) -> ReportV3:
    """Variant A: verdict and cited claims from the evidence alone (no model)."""
    cfg = cfg or RuleConfig()
    s = signals(case, cfg)
    ev = {e.id: e.data for e in case.evidence}
    supporting, contradicting, missing = [], [], []

    if s["cycle"]:
        lengths = ", ".join(f"{n} of length {k}" for k, n in sorted(s["cycle_lengths"].items()))
        supporting.append(Claim(f"This payment closes a loop back to the sender within 7 days ({lengths}).", ["ev_cycle"]))
    if s["converging_in"]:
        top = ev["ev_flow_in"]["converging_origins"][0]
        supporting.append(Claim(f"Account {top['origin']} reaches the receiver through {top['via']} different intermediaries.",
                                ["ev_flow_in"]))
    if s["reached_receiver"]:
        supporting.append(Claim(f"The sender's money already reached the receiver through {s['reached_receiver']} other path(s).",
                                ["ev_flow_out"]))
    elif s["reconverging_out"]:
        top = ev["ev_flow_out"]["converging_end_points"][0]
        supporting.append(Claim(f"Money the sender paid out reconverges at account {top['end']} through {top['via']} intermediaries.",
                                ["ev_flow_out"]))
    if s["fan_in"]:
        supporting.append(Claim(f"The receiver was paid by {s['receiver_in_7d']} different accounts in the previous 7 days.",
                                ["ev_counterparties"]))
    if s["fan_out"]:
        supporting.append(Claim(f"The sender paid {s['sender_out_7d']} different accounts in the previous 7 days.",
                                ["ev_counterparties"]))
    if s["established"]:
        contradicting.append(Claim(f"The sender has paid this receiver {s['pair_count']} time(s) before and the receiver "
                                   f"paid the sender {s['reverse_count']} time(s).", ["ev_pair"]))
    if not supporting and "ev_counterparties" in ev:
        contradicting.append(Claim(f"No fan-in or fan-out: the receiver was paid by {s['receiver_in_7d']} and the sender "
                                   f"paid {s['sender_out_7d']} distinct accounts in the previous 7 days.", ["ev_counterparties"]))
    paths = [i for i in ("ev_cycle", "ev_flow_in", "ev_flow_out") if i in ev]
    if not supporting and paths:
        contradicting.append(Claim("No cycle back to the sender and no converging flow around the pair was found.", paths))
    if s["thin_history"]:
        missing.append("account history before Sep 1, 2022 (the sender or receiver has no earlier activity in the data)")
    for item in sorted(s["truncated"]):
        missing.append(f"full path search for {item} (busy accounts were sampled)")

    if supporting:
        verdict = "SUPPORTED"
        pattern = ("CYCLE" if s["cycle"] else "SCATTER_GATHER" if (s["converging_in"] or s["reconverging_out"] or s["reached_receiver"])
                   else "GATHER_SCATTER" if s["fan_in"] and s["fan_out"] else "FAN_IN" if s["fan_in"] else "FAN_OUT")
    elif s["thin_history"]:
        verdict, pattern = "INSUFFICIENT_EVIDENCE", "NONE"
    else:
        verdict, pattern = "NOT_SUPPORTED", "NONE"
    actions = {
        "SUPPORTED": [f"Escalate for review as possible {pattern.replace('_', ' ').lower()}",
                      "Trace the cited paths and counterparties before filing"],
        "NOT_SUPPORTED": ["Review the detector reasons; the graph evidence does not show a laundering structure",
                          "Close only after an analyst confirms"],
        "INSUFFICIENT_EVIDENCE": ["Request account history and source of funds before deciding"],
    }[verdict]
    output = {
        "assessment": {"verdict": verdict, "pattern": pattern, "risk_level": _risk(case)},
        "behavioral_explanation": supporting[:1] and [{"claim": supporting[0].claim, "evidence_ids": supporting[0].evidence_ids}],
        "supporting": [{"claim": c.claim, "evidence_ids": c.evidence_ids} for c in supporting],
        "contradicting": [{"claim": c.claim, "evidence_ids": c.evidence_ids} for c in contradicting],
        "missing": missing,
        "recommended_actions": actions,
    }
    report = ReportV3.from_model_output(case, output, {"variant": "A", "investigator": "rules", "rules": VERIFIER_VERSION})
    verify(case, report, cfg)
    return report
