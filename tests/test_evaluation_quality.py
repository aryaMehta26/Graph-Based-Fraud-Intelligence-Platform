import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
import pandas as pd
import pytest

from src.aml.report_guardrails import apply_report_guardrails
from src.aml.bounded_retrieval import retrieve_cases
from src.aml.tools import bounded_neighborhood_tool
from src.evaluation.pattern_consistency import check_pattern_prediction, structural_features
from src.evaluation.quality import claim_grounding_status, macro_classification_metrics
from src.models.threshold_analysis import select_operating_points, threshold_metrics
from src.models.temporal_graph_features import (
    _CompactEdgeAggregator,
    _snapshot_from_edge_counts,
    apply_historical_community_snapshots,
    build_point_in_time_features,
    build_historical_leiden_snapshots_parquet,
    write_point_in_time_features_parquet,
)


ROOT = Path(__file__).resolve().parents[1]


def test_macro_metrics_and_pattern_confusion_matrix():
    result = macro_classification_metrics(
        ["NONE", "NONE", "FAN_IN", "FAN_IN"],
        ["NONE", "FAN_OUT", "FAN_IN", "NONE"],
        ["FAN_IN", "FAN_OUT", "NONE"],
    )
    assert result["per_class"]["FAN_IN"]["recall"] == 0.5
    assert result["confusion_matrix"]["NONE"]["FAN_OUT"] == 1
    assert result["macro_f1"] > 0


def test_grounding_fixture_statuses_are_deterministic():
    fixture = json.loads((ROOT / "tests/fixtures/evidence_grounding_cases.json").read_text())
    for case in fixture:
        statuses = [claim_grounding_status(claim, case["context"]) for claim in case["evidence"]]
        assert statuses == case["expected_statuses"]


def test_confidence_cap_is_only_for_unsupported_suspicious_reports():
    context = {"transactions": [], "accounts": [], "graph_stats": {"xgboost_max_score": 0.1}}
    report = {"decision": "SUSPICIOUS", "confidence": 0.9, "evidence": []}
    guarded = apply_report_guardrails(report, context)
    assert guarded["confidence"] == 0.5
    assert "suspicious_decision_without_structural_or_xgboost_signal" in guarded["guardrail_flags"]

    supported_context = {"transactions": [{"src_acct": "A", "dst_acct": "B", "xgboost_score": 0.9}], "accounts": [], "graph_stats": {"xgboost_max_score": 0.9}}
    supported = apply_report_guardrails(report, supported_context)
    assert supported["confidence"] == 0.9
    assert "suspicious_decision_without_structural_or_xgboost_signal" not in supported["guardrail_flags"]


def test_saved_prediction_evaluation_script_writes_separate_output(tmp_path):
    # The saved four-model benchmark outputs are local, gitignored artifacts; skip on a clean checkout.
    audit_dir = ROOT / "artifacts" / "final_benchmark" / "posthoc_audit"
    needed = [audit_dir / f"{m}_audit.json" for m in ("ministral", "phi", "qwen", "gemma")]
    needed.append(ROOT / "artifacts" / "final_benchmark" / "final_metrics_manifest.json")
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        pytest.skip(f"saved benchmark artifacts not present: {', '.join(missing)}")
    output = tmp_path / "evaluation_quality.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "scripts/evaluate_saved_predictions.py", "--output", str(output)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(output.read_text())
    assert set(result["models"]) == {"ministral", "phi", "qwen", "gemma"}
    assert result["models"]["gemma"]["pattern"]["macro_f1"] >= 0
    assert result["manual_grounding_fixture"]["measured"]["unsupported_claims"] == 2


def _context(edges):
    return {"transactions": [{"src_acct": src, "dst_acct": dst} for src, dst in edges], "accounts": []}


def test_pattern_consistency_covers_requested_structures():
    examples = {
        "FAN_IN": [("A", "C"), ("B", "C")],
        "FAN_OUT": [("A", "B"), ("A", "C")],
        "CYCLE": [("A", "B"), ("B", "C"), ("C", "A")],
        "STACK": [("A", "B"), ("B", "C"), ("C", "D")],
        "SCATTER_GATHER": [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")],
        "GATHER_SCATTER": [("A", "C"), ("B", "C"), ("C", "D"), ("C", "E")],
        "BIPARTITE": [("A", "X"), ("A", "Y"), ("B", "X"), ("B", "Y")],
    }
    for pattern, edges in examples.items():
        assert check_pattern_prediction(pattern, _context(edges))["status"] == "SUPPORTED", pattern

    assert check_pattern_prediction("RANDOM", _context([("A", "B"), ("C", "D")]))["status"] == "INSUFFICIENT_EVIDENCE"
    assert check_pattern_prediction("NONE", _context([("A", "B"), ("C", "D")]))["status"] == "SUPPORTED"


def test_pattern_consistency_handles_missing_and_contradictory_evidence():
    assert check_pattern_prediction("FAN_OUT", _context([]))["status"] == "INSUFFICIENT_EVIDENCE"
    assert check_pattern_prediction("FAN_OUT", _context([("A", "B"), ("C", "B")]))["status"] == "CONTRADICTED"
    assert check_pattern_prediction("FAN_OUT", _context([("A", "B")]))["status"] == "INSUFFICIENT_EVIDENCE"


def test_pattern_checker_does_not_read_ground_truth_labels():
    context = _context([("A", "B"), ("A", "C")])
    context["ground_truth"] = {"pattern": "CYCLE"}
    context["pattern"] = "CYCLE"
    assert check_pattern_prediction("FAN_OUT", context)["status"] == "SUPPORTED"
    assert "ground_truth" not in structural_features(context)


def test_bounded_neighborhood_tool_preserves_existing_api_and_limits_results():
    context = {"transactions": [{"src_acct": "A", "dst_acct": str(i)} for i in range(20)], "accounts": []}
    result = bounded_neighborhood_tool(context, account_id="A", max_hops=2, limit=3)
    assert result["tool"] == "bounded_neighborhood_lookup"
    assert result["transaction_count"] == 3
    assert result["max_hops"] == 2


def test_file_backed_retrieval_is_bounded_temporal_and_label_free(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.aml.bounded_retrieval import TRANSACTION_COLUMNS

    rows = []
    base = {column: None for column in TRANSACTION_COLUMNS}
    for timestamp, src, dst in [
        ("2022-01-01T00:00:00", "A", "B"),
        ("2022-01-01T00:01:00", "B", "C"),
        ("2022-01-01T00:02:00", "C", "D"),
        ("2022-01-01T00:03:00", "D", "E"),
    ]:
        row = dict(base)
        row.update({"Timestamp": timestamp, "src_acct": src, "dst_acct": dst, "Amount Paid": 10.0, "Payment Format": "ACH"})
        rows.append(row)
    source = tmp_path / "transactions.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    cases = [{"case_id": "case-1", "context": {"transactions": [
        {"src_acct": "A", "dst_acct": "B", "timestamp": "2022-01-01T00:00:00"},
        {"src_acct": "B", "dst_acct": "C", "timestamp": "2022-01-01T00:01:00"},
    ], "accounts": []}}]
    enhanced, timing = retrieve_cases(cases, source, max_hops=2, max_transactions=10, max_accounts=10)
    context = enhanced["case-1"]["context"]
    assert [tx["dst_acct"] for tx in context["transactions"]] == ["B", "C"]
    assert context["graph_stats"]["retrieval_max_hops"] == 2
    assert all("Is Laundering" not in tx for tx in context["transactions"])
    assert timing["scans"] >= 1


def test_threshold_metrics_and_operating_point_selection_are_deterministic():
    y = [0, 0, 0, 1, 1]
    p = [0.05, 0.20, 0.80, 0.70, 0.90]
    row = threshold_metrics(y, p, 0.65)
    assert row["true_positives"] == 2
    assert row["false_positives"] == 1
    assert row["false_negatives"] == 0
    assert row["alert_volume"] == 3
    assert round(row["f1"], 6) == round(2 * (2 / 3) * 1 / ((2 / 3) + 1), 6)
    assert row["f2"] > row["f1"]
    points = select_operating_points(y, p, current_threshold=0.30)
    assert points["current"]["threshold"] == 0.3
    assert points["max_validation_f1"]["f1"] >= points["current"]["f1"]
    assert points["highest_precision_recall_at_least_95"] is not None


def test_threshold_metrics_handles_no_positive_labels():
    row = threshold_metrics([0, 0], [0.1, 0.9], 0.5)
    assert row["precision"] == 0.0
    assert row["recall"] == 0.0
    assert row["specificity"] == 0.5
    assert row["false_positives"] == 1


def _temporal_fixture():
    return __import__("pandas").DataFrame([
        {"id": "a", "Timestamp": "2022-01-01T00:00:00", "src_acct": "A", "dst_acct": "B", "Amount Paid": 10.0, "Is Laundering": 0},
        {"id": "b", "Timestamp": "2022-01-01T00:01:00", "src_acct": "B", "dst_acct": "C", "Amount Paid": 20.0, "Is Laundering": 1},
        {"id": "c", "Timestamp": "2022-01-01T00:01:00", "src_acct": "A", "dst_acct": "C", "Amount Paid": 30.0, "Is Laundering": 0},
        {"id": "d", "Timestamp": "2022-01-01T00:02:00", "src_acct": "C", "dst_acct": "A", "Amount Paid": 40.0, "Is Laundering": 0},
    ])


def test_point_in_time_features_exclude_future_and_same_timestamp_edges():
    import pandas as pd
    frame = _temporal_fixture()
    built = build_point_in_time_features(frame)
    assert list(built["id"]) == ["a", "b", "c", "d"]
    assert built.loc[0, "src_out_degree"] == 0
    assert built.loc[1, "src_out_degree"] == 0
    assert built.loc[2, "src_out_degree"] == 1
    assert built.loc[3, "src_out_degree"] == 0
    assert built.loc[1, "dst_in_degree"] == 0
    assert built.loc[3, "src_in_degree"] == 2
    assert "Is Laundering" in built
    future_added = pd.concat([frame, pd.DataFrame([{"id": "future", "Timestamp": "2022-01-02", "src_acct": "A", "dst_acct": "Z", "Amount Paid": 999.0, "Is Laundering": 1}])], ignore_index=True)
    assert build_point_in_time_features(future_added).loc[0, "src_out_degree"] == built.loc[0, "src_out_degree"]


def test_historical_community_snapshot_is_strictly_prior_and_handles_new_accounts():
    frame = _temporal_fixture().iloc[[1, 3]].reset_index(drop=True)
    snapshots = [{"effective_at": "2022-01-01T00:01:00", "assignments": {"A": {"community_id": 7, "community_size": 2, "community_fraud_rate": 0.1}, "B": {"community_id": 7, "community_size": 2, "community_fraud_rate": 0.1}}}]
    built = apply_historical_community_snapshots(frame, snapshots)
    assert built.loc[0, "src_community_id"] == 7
    assert pd.isna(built.loc[0, "dst_community_id"])
    assert pd.isna(built.loc[1, "src_community_id"])
    assert built.loc[1, "dst_community_id"] == 7
    assert bool(built.loc[1, "community_snapshot_available"]) is True


def test_chunked_writer_preserves_same_timestamp_boundary_and_checkpoint(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    frame = _temporal_fixture()
    source = tmp_path / "input.parquet"
    output = tmp_path / "output.parquet"
    checkpoint = tmp_path / "checkpoint.json"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), source, row_group_size=2)
    summary = write_point_in_time_features_parquet(source, output, batch_size=2, checkpoint_path=checkpoint)
    result = pq.read_table(output).to_pandas()
    expected = build_point_in_time_features(frame)
    assert result[["id", "src_out_degree", "src_in_degree"]].to_dict("records") == expected[["id", "src_out_degree", "src_in_degree"]].to_dict("records")
    assert summary["rows_written"] == len(frame)
    assert json.loads(checkpoint.read_text())["accounts_tracked"] == 3


def test_chunked_leiden_snapshots_are_cutoff_safe_and_reproducible(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    frame = _temporal_fixture().drop(columns=["id", "Is Laundering"])
    source = tmp_path / "edges.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), source, row_group_size=2)
    cutoffs = ["2022-01-01T00:01:00", "2022-01-01T00:02:00"]
    first = build_historical_leiden_snapshots_parquet(source, cutoffs, batch_size=2)
    second = build_historical_leiden_snapshots_parquet(source, cutoffs, batch_size=3)
    assert [item["historical_transactions"] for item in first] == [1, 3]
    assert [item["historical_transactions"] for item in first] == [item["historical_transactions"] for item in second]
    assert first[0]["community_fraud_rate_included"] is False
    assert first[0]["assignments"] == second[0]["assignments"]


def test_chunked_writer_integrates_point_in_time_community_sizes(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    frame = _temporal_fixture().drop(columns=["id", "Is Laundering"])
    source = tmp_path / "input.parquet"
    output = tmp_path / "output.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), source, row_group_size=2)
    snapshots = [
        {"effective_at": "2022-01-01T00:01:00", "assignments": {
            "A": {"community_id": 7, "community_size": 2},
            "B": {"community_id": 7, "community_size": 2},
        }}
    ]
    write_point_in_time_features_parquet(source, output, batch_size=2, snapshots=snapshots)
    result = pq.read_table(output).to_pandas()
    assert "src_community_size" in result
    assert result.loc[1, "src_community_size"] == 2
    assert pd.isna(result.loc[0, "src_community_size"])
    assert "src_community_fraud_rate" not in result
    assert "dst_community_fraud_rate" not in result


def test_compact_edge_aggregation_matches_string_keyed_snapshot():
    frame = _temporal_fixture().drop(columns=["id", "Is Laundering"])
    frame = frame.iloc[:3]
    compact = _CompactEdgeAggregator()
    compact.add_frame(frame)
    compact_snapshot = compact.snapshot("2022-01-01T00:02:00")
    string_counts = Counter(
        (str(src), str(dst))
        for src, dst in frame[["src_acct", "dst_acct"]].itertuples(index=False, name=None)
    )
    string_snapshot = _snapshot_from_edge_counts(string_counts, "2022-01-01T00:02:00")
    assert compact_snapshot["unique_directed_pairs"] == string_snapshot["unique_directed_pairs"]
    assert compact_snapshot["unique_undirected_pairs"] == string_snapshot["unique_undirected_pairs"]
    assert compact_snapshot["assignments"] == string_snapshot["assignments"]
