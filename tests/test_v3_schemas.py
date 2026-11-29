import json

import pytest

from src.aml.v3.schemas import (
    MODEL_OUTPUT_SCHEMA,
    Budget,
    CaseLabels,
    CaseV3,
    Detector,
    EvidenceItem,
    Knowledge,
    Metric,
    ReportV3,
    ResultsFile,
    RunResult,
    ShapContribution,
    Verification,
)


def make_case(**overrides):
    case = CaseV3(
        case_id="test_alert_01873",
        split="dev",
        as_of="2022-09-15T03:12:00",
        alert={"tx_id": "tx_90001", "from": "A", "to": "B", "amount": 12500.0, "currency": "US Dollar"},
        detector=Detector(model="m4_v2_leakfree@3", score=0.912, threshold=0.7734, calibrated_probability=0.71),
        detector_explanation=[
            ShapContribution("receiver_new_counterparty", 1, 0.84, "first payment to this receiver"),
            ShapContribution("amount_vs_sender_median", 6.2, 0.51, "6.2x the sender's usual amount"),
        ],
        evidence=[
            EvidenceItem("ev_alert", "alert_transaction", {"amount": 12500.0}, "2022-09-15T03:12:00", ["tx_90001"]),
            EvidenceItem("ev_fanin", "counterparty_counts", {"distinct_in_24h": 6}, "2022-09-15T02:00:00",
                         ["tx_88123", "tx_88131"]),
            EvidenceItem("ev_hist", "sender_history", {"payments_to_B": 3}, "2022-09-10T09:00:00", ["tx_70211"]),
        ],
        knowledge=Knowledge("aml-typologies-v1", "## FAN_IN ..."),
        budget=Budget(max_tokens=6000, used_tokens=900),
        provenance={"case_builder": "v3.0", "data_hash": "sha256:abc"},
    )
    for key, value in overrides.items():
        setattr(case, key, value)
    return case


def model_output(**overrides):
    output = {
        "assessment": {"verdict": "SUPPORTED", "pattern": "FAN_IN", "risk_level": "HIGH"},
        "behavioral_explanation": [{"claim": "B received from 6 accounts in 24 h", "evidence_ids": ["ev_fanin"]}],
        "supporting": [{"claim": "6 distinct senders in 24 h", "evidence_ids": ["ev_fanin", "ev_alert"]}],
        "contradicting": [{"claim": "A has paid B before", "evidence_ids": ["ev_hist"]}],
        "missing": ["source of funds for A"],
        "recommended_actions": ["review counterparties of B"],
    }
    output.update(overrides)
    return output


def test_example_case_is_valid_and_round_trips():
    case = make_case()
    assert case.validate() == []
    again = CaseV3.from_dict(json.loads(json.dumps(case.to_dict())))
    assert again == case


def test_evidence_after_alert_time_is_a_leak():
    case = make_case()
    case.evidence.append(EvidenceItem("ev_future", "flow_path_out", {}, "2022-09-15T05:00:00"))
    assert any("leak" in e for e in case.validate())


def test_label_fields_are_rejected_anywhere_in_model_input():
    case = make_case()
    case.evidence[1].data["community_fraud_rate"] = 0.4
    case.alert["Is Laundering"] = 1
    errors = case.validate()
    assert any("community_fraud_rate" in e for e in errors)
    assert any("Is Laundering" in e for e in errors)


def test_why_flagged_is_mandatory_on_the_case():
    assert any("why flagged" in e for e in make_case(detector_explanation=[]).validate())


def test_provenance_stays_out_of_the_prompt():
    data = make_case().model_input()
    assert "provenance" not in data and "budget" not in data
    assert [e["id"] for e in data["evidence"]] == ["ev_alert", "ev_fanin", "ev_hist"]


def test_report_from_model_output_is_valid_against_its_case():
    case = make_case()
    report = ReportV3.from_model_output(case, json.dumps(model_output()), {"adapter": "stub"})
    assert report.validate(case) == []
    assert report.why_flagged.detector_explanation == case.detector_explanation
    again = ReportV3.from_dict(json.loads(json.dumps(report.to_dict())))
    assert again == report


def test_unknown_citation_is_reported():
    case = make_case()
    output = model_output(supporting=[{"claim": "x", "evidence_ids": ["ev_made_up"]}])
    errors = ReportV3.from_model_output(case, output).validate(case)
    assert "citation ev_made_up is not in the case evidence" in errors


def test_claim_without_citation_and_bad_enums_are_rejected():
    case = make_case()
    output = model_output(
        assessment={"verdict": "MAYBE", "pattern": "SMURFING", "risk_level": "HIGH"},
        supporting=[{"claim": "looks odd", "evidence_ids": []}],
    )
    errors = ReportV3.from_model_output(case, output).validate(case)
    assert any("verdict" in e for e in errors)
    assert any("pattern" in e for e in errors)
    assert any("cites no evidence" in e for e in errors)


def test_why_flagged_cannot_be_changed_by_the_model():
    case = make_case()
    report = ReportV3.from_model_output(case, model_output())
    report.why_flagged.detector_explanation[0] = ShapContribution("made_up", 1, 0.99, "invented")
    assert any("differs from the code-computed" in e for e in report.validate(case))


def test_missing_model_fields_raise():
    with pytest.raises(ValueError):
        ReportV3.from_model_output(make_case(), {"assessment": {}})


def test_model_output_schema_matches_required_fields():
    assert set(MODEL_OUTPUT_SCHEMA["required"]) == set(model_output())
    assert MODEL_OUTPUT_SCHEMA["properties"]["assessment"]["properties"]["verdict"]["enum"] == [
        "SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE"]


def test_legacy_view_never_closes_on_its_own():
    case = make_case()
    report = ReportV3.from_model_output(case, model_output(
        assessment={"verdict": "NOT_SUPPORTED", "pattern": "NONE", "risk_level": "LOW"}, supporting=[]))
    report.verification = Verification(final_verdict="NOT_SUPPORTED", flags=["analyst_review_required"])
    legacy = report.to_legacy()
    assert legacy["decision"] == "LEGITIMATE"
    assert legacy["confidence"] == 0.71
    assert set(legacy) == {"decision", "pattern", "risk_level", "confidence", "evidence", "recommended_actions", "summary"}


def test_labels_are_separate_and_validated():
    assert CaseLabels("c1", True, pattern="FAN_IN", target_verdict="SUPPORTED").validate() == []
    assert CaseLabels("c1", True, pattern="SMURFING").validate()


def test_results_file_round_trip_and_checks():
    run = RunResult(name="D_test", split="test", n_cases=400, variant="D", dataset_manifest="sha256:def",
                    metrics={"specificity": Metric(0.62, 0.55, 0.69, 120)})
    results = ResultsFile(created_at="2026-12-01T00:00:00", runs=[run], frozen=True)
    assert results.validate() == []
    assert ResultsFile.from_json(results.to_json()) == results

    bad = RunResult(name="D_test", split="test", n_cases=1, variant="Z",
                    metrics={"f1": Metric(0.9, 0.1, 0.5)})
    errors = ResultsFile(created_at="x", runs=[run, bad], frozen=True).validate()
    assert any("duplicate run name" in e for e in errors)
    assert any("variant" in e for e in errors)
    assert any("outside its confidence interval" in e for e in errors)
    assert any("manifest" in e for e in errors)
