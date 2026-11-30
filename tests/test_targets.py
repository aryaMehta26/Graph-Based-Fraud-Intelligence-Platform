"""Tests for #43: every branch of the target rubric, and that every target passes the verifier."""
import pytest

from test_retrieval import ROWS, case_for, explainer  # noqa: F401  (fixture)
from src.aml.v3.schemas import ReportV3  # noqa: E402
from src.aml.v3.targets import _flow, _relationship, target_output  # noqa: E402
from src.aml.v3.verifier import verify  # noqa: E402

PLAIN = [("2022-09-01 08:00", "A", "Q", 50.0, 0), ("2022-09-02 08:00", "R", "B", 70.0, 0),
         ("2022-09-10 10:00", "A", "B", 9000.0, 1)]
THIN = [("2022-09-01 08:00", "A", "Q", 50.0, 0), ("2022-09-10 10:00", "A", "B", 9000.0, 1)]
# the scenario without any earlier A<->B payment: structure (3-cycle, converging flow) but a new relationship
NEW_PAIR = [r for i, r in enumerate(ROWS) if i not in (0, 1, 8)]


def run(explainer, laundering, pattern, rows=None, alert=17):
    case, _ = case_for(explainer, rows=rows, alert=alert)
    output, verdict, reason = target_output(case, laundering, pattern)
    report = ReportV3.from_model_output(case, output)
    result = verify(case, report)
    assert result.hard == [], result.hard          # every target must pass the verifier
    return output, verdict, reason, result


def test_laundering_with_structure_is_supported_with_the_true_pattern(explainer):
    out, verdict, reason, result = run(explainer, True, "CYCLE")
    assert verdict == "SUPPORTED" and out["assessment"]["pattern"] == "CYCLE" and result.soft == []
    assert any(c["evidence_ids"] == ["ev_cycle"] for c in out["supporting"])
    assert out["contradicting"]  # the established pair is still reported


def test_undocumented_laundering_is_emerging_unknown(explainer):
    out, verdict, _, _ = run(explainer, True, None)
    assert verdict == "SUPPORTED" and out["assessment"]["pattern"] == "EMERGING_UNKNOWN"


def test_legitimate_with_structure_and_a_relationship_is_not_supported(explainer):
    out, verdict, reason, result = run(explainer, False, None)
    assert verdict == "NOT_SUPPORTED" and "established" in reason
    assert any("relationship" in c["claim"] for c in out["contradicting"])
    assert out["supporting"]                       # the structure that was seen is not hidden
    assert result.soft == []                       # not "ignores structural signals"


def test_legitimate_with_structure_and_no_relationship_is_insufficient(explainer):
    out, verdict, reason, _ = run(explainer, False, None, rows=NEW_PAIR, alert=14)
    assert verdict == "INSUFFICIENT_EVIDENCE" and "suspicious-looking" in reason and out["missing"]


def test_legitimate_without_structure_is_not_supported(explainer):
    out, verdict, reason, result = run(explainer, False, None, rows=PLAIN, alert=2)
    assert verdict == "NOT_SUPPORTED" and reason == "legitimate, no structure" and result.soft == []
    assert out["assessment"]["risk_level"] == "LOW"


def test_laundering_without_structure_is_insufficient_never_dismissed(explainer):
    out, verdict, reason, result = run(explainer, True, "FAN_OUT", rows=PLAIN, alert=2)
    assert verdict == "INSUFFICIENT_EVIDENCE" and out["missing"] and result.soft == []


def test_thin_history_is_insufficient_for_either_label(explainer):
    for laundering in (True, False):
        out, verdict, reason, _ = run(explainer, laundering, None, rows=THIN, alert=1)
        assert verdict == "INSUFFICIENT_EVIDENCE" and "history" in reason
        assert any("no earlier activity" in c["claim"] for c in out["behavioral_explanation"])


@pytest.mark.parametrize("pair,back,text", [
    (2, 0, "The sender has paid this receiver 2 times before."),
    (0, 1, "The receiver has paid the sender 1 time."),
    (1, 2, "The sender has paid this receiver 1 time before and the receiver has paid the sender 2 times."),
])
def test_relationship_wording(pair, back, text):
    assert _relationship(pair, back) == text


def test_flow_wording():
    assert _flow(1, 0, "sent", "to") == "sent 1 payment to itself"
    assert _flow(12, 1, "received", "from") == "received 12 payments from 1 account"
