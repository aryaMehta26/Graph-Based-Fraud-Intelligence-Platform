"""Compare original and bounded retrieval on independent saved validation cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.aml.bounded_retrieval import retrieve_cases
from src.evaluation.pattern_consistency import check_pattern_prediction, structural_features


def _token_estimate(context: dict) -> int:
    return len(json.dumps(context, default=str)) // 4


def _coverage(cases, contexts):
    rows = []
    for case in cases:
        case_id = str(case["case_id"])
        context = contexts[case_id]
        actual = case.get("ground_truth", {}).get("pattern", "EMERGING_UNKNOWN")
        check = check_pattern_prediction(actual, context)
        features = structural_features(context)
        rows.append({
            "case_id": case_id,
            "transactions": len(context.get("transactions", [])),
            "accounts": len(context.get("accounts", [])),
            "one_hop_transactions": sum(tx.get("retrieval_hop", 1) == 1 for tx in context.get("transactions", [])),
            "two_hop_transactions": sum(tx.get("retrieval_hop", 1) == 2 for tx in context.get("transactions", [])),
            # structural_features reports node count; two edges therefore need
            # at least three nodes in the directed path.
            "usable_multihop": features["longest_directed_path"] >= 3,
            "cycle_evidence": features["has_cycle"],
            "sufficient_structural_evidence": check["status"] == "SUPPORTED",
            "consistency_status": check["status"],
            "estimated_context_tokens": _token_estimate(context),
        })
    n = max(len(rows), 1)
    return {
        "cases": len(rows),
        "average_transactions": sum(r["transactions"] for r in rows) / n,
        "average_accounts": sum(r["accounts"] for r in rows) / n,
        "average_one_hop_transactions": sum(r["one_hop_transactions"] for r in rows) / n,
        "average_two_hop_transactions": sum(r["two_hop_transactions"] for r in rows) / n,
        "cases_with_usable_multihop": sum(r["usable_multihop"] for r in rows),
        "cases_with_cycle_evidence": sum(r["cycle_evidence"] for r in rows),
        "cases_with_sufficient_structural_evidence": sum(r["sufficient_structural_evidence"] for r in rows),
        "consistency_counts": {status: sum(r["consistency_status"] == status for r in rows) for status in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE")},
        "average_estimated_context_tokens": sum(r["estimated_context_tokens"] for r in rows) / n,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, default=Path("artifacts/final_benchmark/heldout_val_probe.jsonl"))
    parser.add_argument("--source", type=Path, default=Path("data/processed/transactions_graph.parquet"))
    parser.add_argument("--enhanced-cases", type=Path, default=Path("artifacts/final_benchmark/retrieval_enhanced_val_probe.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final_benchmark/retrieval_enhancement_validation.json"))
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.validation.read_text().splitlines() if line.strip()]
    original_contexts = {str(case["case_id"]): case["context"] for case in cases}
    enhanced, timing = retrieve_cases(cases, args.source)
    enhanced_contexts = {case_id: item["context"] for case_id, item in enhanced.items()}
    args.enhanced_cases.parent.mkdir(parents=True, exist_ok=True)
    with args.enhanced_cases.open("w") as handle:
        for case in cases:
            case_id = str(case["case_id"])
            record = {"case_id": case_id, "context": enhanced_contexts[case_id], "split": "validation_retrieval_only"}
            handle.write(json.dumps(record, default=str) + "\n")
    result = {
        "source": str(args.source),
        "validation": str(args.validation),
        "ground_truth_used_only_for_posthoc_checker_measurement": True,
        "original": _coverage(cases, original_contexts),
        "enhanced": _coverage(cases, enhanced_contexts),
        "retrieval_timing": timing,
        "temporal_policy": "case cutoff is the latest timestamp already visible in that case; rows after cutoff are excluded",
        "temporal_leakage_note": "community features are copied from the existing graph feature source and may be transductive; no future transaction labels are read by the retriever",
        "enhanced_cases_artifact": str(args.enhanced_cases),
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("saved:", args.output)


if __name__ == "__main__":
    main()
