"""Tests for #45: verifier checks, retry path and the rules-only investigator (variant A).

Uses the hand-worked scenario from test_retrieval.py (alert A -> B closes a 2-cycle and a
3-cycle, S feeds B through X1 and X2, the receiver was paid by 4 accounts in 7 days).
"""
import copy
import json

import pytest

from test_retrieval import ROWS, case_for, explainer  # noqa: F401  (fixture)
from src.aml.v3.schemas import ReportV3, ShapContribution  # noqa: E402
from src.aml.v3.verifier import (claim_numbers, rules_report, structural_check, verify,  # noqa: E402
                                 verify_with_retry)


def output(**over):
    out = {
        "assessment": {"verdict": "SUPPORTED", "pattern": "CYCLE", "risk_level": "HIGH"},
        "behavioral_explanation": [{"claim": "The payment closes a loop back to the sender.", "evidence_ids": ["ev_cycle"]}],
        "supporting": [{"claim": "Cycles closed by this payment: 1 of length 2 and 1 of length 3.", "evidence_ids": ["ev_cycle"]},
                       {"claim": "The receiver was paid by 4 different accounts in 7 days.", "evidence_ids": ["ev_counterparties"]}],
        "contradicting": [{"claim": "The sender has paid this receiver 2 times before.", "evidence_ids": ["ev_pair"]}],
        "missing": [],
        "recommended_actions": ["Escalate"],
    }
    out.update(over)
    return out


def report(case, **over):
    return ReportV3.from_model_output(case, output(**over), {"adapter": "test"})


def test_a_grounded_report_passes(explainer):
    case, _ = case_for(explainer)
    r = report(case)
    result = verify(case, r)
    assert result.hard == [] and result.soft == []
    v = r.verification
    assert v.final_verdict == "SUPPORTED" and v.structural_check == "supports"
    assert v.citations_valid == 4 and v.citations_invalid == 0 and v.flags == []


def test_invalid_citation_fails_and_downgrades(explainer):
    case, _ = case_for(explainer)
    r = report(case, supporting=[{"claim": "Fan-in from 4 accounts.", "evidence_ids": ["ev_made_up"]}])
    result = verify(case, r)
    assert any("ev_made_up" in e for e in result.hard)
    assert r.verification.invalid_ids == ["ev_made_up"] and r.verification.final_verdict == "INSUFFICIENT_EVIDENCE"
    assert {"failed_verification", "analyst_review_required"} <= set(r.verification.flags)


def test_numbers_must_come_from_the_cited_item(explainer):
    case, _ = case_for(explainer)
    wrong = report(case, supporting=[{"claim": "The receiver was paid by 9 different accounts in 7 days.",
                                      "evidence_ids": ["ev_counterparties"]}])
    assert any("numbers not in the cited evidence: 9" in e for e in verify(case, wrong).hard)
    elsewhere = report(case, supporting=[{"claim": "The alert moved 9,000 US Dollar.", "evidence_ids": ["ev_cycle"]}])
    assert verify(case, elsewhere).hard                      # right number, wrong citation
    amount = report(case, supporting=[{"claim": "The alert moved about 9,000 US Dollar, 1.8x the last receipt.",
                                       "evidence_ids": ["ev_pass_through"]}])
    assert verify(case, amount).hard == []


def test_dates_after_the_alert_fail(explainer):
    case, _ = case_for(explainer)
    r = report(case, supporting=[{"claim": "B sent money back on 2022-09-10T11:00.", "evidence_ids": ["ev_pair"]}])
    assert any("after the alert" in e for e in verify(case, r).hard)


def test_tampered_why_flagged_fails(explainer):
    case, _ = case_for(explainer)
    r = report(case)
    r.why_flagged.detector_explanation[0] = ShapContribution("made_up", 1, 9.9, "invented")
    assert any("why_flagged" in e for e in verify(case, r).hard)


def test_pattern_not_in_evidence_is_a_soft_flag(explainer):
    case, _ = case_for(explainer)
    assert structural_check(case, "FAN_OUT") == "supports"     # sender paid 3 accounts in 7 days
    r = report(case, assessment={"verdict": "SUPPORTED", "pattern": "FAN_IN", "risk_level": "HIGH"})
    assert structural_check(case, "FAN_IN") == "supports"
    for e in case.evidence:
        if e.id == "ev_counterparties":
            e.data["receiver_paid_by"]["distinct_7d"] = 1
    result = verify(case, r)
    assert result.hard == [] and any("FAN_IN is not visible" in s for s in result.soft)
    assert r.verification.final_verdict == "SUPPORTED" and "analyst_review_required" in r.verification.flags


def test_not_supported_ignoring_strong_signals_is_flagged_and_never_auto_closed(explainer):
    case, _ = case_for(explainer)
    r = report(case, assessment={"verdict": "NOT_SUPPORTED", "pattern": "NONE", "risk_level": "LOW"},
               supporting=[], contradicting=[])
    result = verify(case, r)
    assert any("ignores structural signals" in s for s in result.soft)
    ok = report(case, assessment={"verdict": "NOT_SUPPORTED", "pattern": "NONE", "risk_level": "LOW"}, supporting=[])
    verify(case, ok)
    assert ok.verification.final_verdict == "NOT_SUPPORTED" and "analyst_review_required" in ok.verification.flags
    assert ok.to_legacy()["decision"] == "LEGITIMATE"


def test_retry_fixes_a_bad_first_answer(explainer):
    case, _ = case_for(explainer)
    seen = []

    def backend(c, note):
        seen.append(note)
        if note is None:
            return json.dumps(output(supporting=[{"claim": "Fan-in from 9 accounts.", "evidence_ids": ["ev_counterparties"]}]))
        return json.dumps(output())

    r, attempts = verify_with_retry(case, backend)
    assert len(attempts) == 2 and attempts[0]["hard"] and attempts[1]["hard"] == []
    assert "numbers not in the cited evidence: 9" in seen[1]
    assert r.verification.final_verdict == "SUPPORTED" and r.provenance["attempt"] == 2


def test_unparsable_output_falls_back_to_analyst_review(explainer):
    case, _ = case_for(explainer)
    r, attempts = verify_with_retry(case, lambda c, note: "not json at all")
    assert len(attempts) == 2 and not any(a["parsed"] for a in attempts)
    assert r.verification.final_verdict == "INSUFFICIENT_EVIDENCE"
    assert "model_output_invalid" in r.verification.flags and r.validate(case) == []


def test_rules_report_on_the_scenario(explainer):
    case, _ = case_for(explainer)
    r = rules_report(case)
    assert r.assessment.verdict == "SUPPORTED" and r.assessment.pattern == "CYCLE"
    assert r.verification.final_verdict == "SUPPORTED" and r.provenance["verifier_hard"] == []
    assert {"ev_cycle", "ev_flow_in"} <= set(r.cited_ids()) and r.contradicting  # established pair is reported
    assert r.validate(case) == []


def test_rules_report_without_structure_is_not_supported(explainer):
    rows = [("2022-09-01 08:00", "A", "Q", 50.0, 0), ("2022-09-02 08:00", "R", "B", 70.0, 0),
            ("2022-09-10 10:00", "A", "B", 9000.0, 1)]
    case, _ = case_for(explainer, rows=rows, alert=2)
    r = rules_report(case)
    assert r.assessment.verdict == "NOT_SUPPORTED" and r.verification.final_verdict == "NOT_SUPPORTED"
    assert r.contradicting and r.provenance["verifier_hard"] == []
    assert "analyst_review_required" in r.verification.flags


def test_rules_report_with_no_history_is_insufficient(explainer):
    rows = [("2022-09-01 08:00", "A", "Q", 50.0, 0), ("2022-09-10 10:00", "A", "B", 9000.0, 1)]
    case, _ = case_for(explainer, rows=rows, alert=1)
    r = rules_report(case)
    assert r.assessment.verdict == "INSUFFICIENT_EVIDENCE" and r.missing
    assert r.provenance["verifier_hard"] == [] and r.provenance["verifier_soft"] == []


@pytest.mark.parametrize("text,numbers", [
    ("B received from 6 accounts in 24 h", ["6"]),
    ("amount is 6.2x the median, 85% percentile", ["6.2", "85%"]),
    ("paid 12,500.00 to 80D4FB3E0 (T123) at 10:15", ["12500.00"]),
    ("closes a 3-step loop within 7 days", []),
])
def test_claim_numbers(text, numbers):
    assert claim_numbers(text)[0] == numbers


def test_report_round_trip_keeps_verification(explainer):
    case, _ = case_for(explainer)
    r = rules_report(case)
    again = ReportV3.from_dict(json.loads(json.dumps(r.to_dict())))
    assert again == r and copy.deepcopy(r).final_verdict() == "SUPPORTED"
