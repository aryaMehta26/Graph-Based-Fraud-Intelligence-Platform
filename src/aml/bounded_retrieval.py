"""Bounded, label-free neighborhood retrieval from graph-enriched Parquet.

The retriever scans only selected columns, never loads the full transaction
table into memory, excludes label columns, applies per-case time cutoffs, and
returns deterministic provenance for every retrieved transaction.
"""
from __future__ import annotations

import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow.dataset as ds


TRANSACTION_COLUMNS = [
    "Timestamp", "From Bank", "src_acct", "To Bank", "dst_acct",
    "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
    "Payment Format", "log_amount", "hour", "dow", "is_weekend",
    "is_ACH", "is_Bitcoin", "is_Wire", "is_Cheque", "is_CC",
    "is_cross_currency", "amount_bucket",
]


def _iso(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _parse_time(value: Any) -> datetime | None:
    """Parse common parquet/JSON timestamp forms for chronological comparison."""
    text = _iso(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _row_key(row: dict[str, Any]) -> tuple:
    return (
        _iso(row["Timestamp"]), str(row["src_acct"]), str(row["dst_acct"]),
        round(float(row["Amount Paid"]), 2), str(row["Payment Format"]),
    )


def _case_cutoff(context: dict[str, Any]) -> str | None:
    values = [str(tx.get("timestamp")) for tx in context.get("transactions", []) if tx.get("timestamp")]
    return max(values) if values else None


def _serialize_transaction(row: dict[str, Any], source_path: Path, hop: int) -> dict[str, Any]:
    key = _row_key(row)
    return {
        "source_transaction_key": list(key),
        "src_acct": str(row["src_acct"]),
        "dst_acct": str(row["dst_acct"]),
        "amount": float(row["Amount Paid"]),
        "payment_format": str(row["Payment Format"]),
        "timestamp": _iso(row["Timestamp"]),
        "hour": row.get("hour"),
        "dow": row.get("dow"),
        "is_weekend": row.get("is_weekend"),
        "retrieval_hop": hop,
        "provenance": {
            "source_dataset": str(source_path),
            "source_row_key": list(key),
            "graph_relationship": f"{row['src_acct']}-[:SENT]->Transaction-[:RECEIVED_BY]->{row['dst_acct']}",
        },
    }


def _account_payload(account_id: str, original: dict[str, Any] | None, source_path: Path) -> dict[str, Any]:
    if original:
        payload = dict(original)
        payload["provenance"] = {
            "source_dataset": original.get("provenance", {}).get("source_dataset", "case_context"),
            "account_id": account_id,
        }
        return payload
    return {
        "account_id": account_id,
        "provenance": {"source_dataset": str(source_path), "account_id": account_id},
    }


def retrieve_cases(
    cases: list[dict[str, Any]],
    source_path: Path,
    *,
    max_hops: int = 2,
    max_transactions: int = 100,
    max_accounts: int = 100,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Retrieve bounded one/two-hop neighborhoods for many cases in two scans."""
    if max_hops not in {1, 2}:
        raise ValueError("max_hops must be 1 or 2")
    dataset = ds.dataset(str(source_path), format="parquet")
    contexts = {str(case["case_id"]): case.get("context", {}) for case in cases}
    original_accounts = {}
    for case_id, context in contexts.items():
        accounts = {str(a.get("account_id")): a for a in context.get("accounts", []) if a.get("account_id") is not None}
        for tx in context.get("transactions", []):
            for field in ("src_acct", "dst_acct"):
                if tx.get(field) is not None:
                    accounts.setdefault(str(tx[field]), None)
        original_accounts[case_id] = accounts
    frontier = {case_id: set(accounts) for case_id, accounts in original_accounts.items()}
    discovered = {case_id: set(accounts) for case_id, accounts in original_accounts.items()}
    transactions: dict[str, dict[tuple, dict[str, Any]]] = defaultdict(dict)
    started = time.perf_counter()
    scans = 0

    for hop in range(1, max_hops + 1):
        active = {account for accounts in frontier.values() for account in accounts}
        if not active:
            break
        scan = dataset.scanner(columns=TRANSACTION_COLUMNS, batch_size=131072)
        scans += 1
        for batch in scan.to_batches():
            for row in batch.to_pylist():
                src, dst = str(row["src_acct"]), str(row["dst_acct"])
                if src not in active and dst not in active:
                    continue
                timestamp = _iso(row["Timestamp"])
                timestamp_dt = _parse_time(row["Timestamp"])
                key = _row_key(row)
                for case_id, accounts in frontier.items():
                    if src not in accounts and dst not in accounts:
                        continue
                    cutoff = _case_cutoff(contexts[case_id])
                    cutoff_dt = _parse_time(cutoff) if cutoff else None
                    if cutoff_dt is not None and timestamp_dt is not None:
                        if timestamp_dt > cutoff_dt:
                            continue
                    elif cutoff and timestamp > cutoff:
                        continue
                    if key not in transactions[case_id] and len(transactions[case_id]) < max_transactions:
                        transactions[case_id][key] = _serialize_transaction(row, source_path, hop)
                    if len(discovered[case_id]) < max_accounts:
                        discovered[case_id].update((src, dst))
        if hop < max_hops:
            frontier = {
                case_id: set(sorted(discovered[case_id] - set(original_accounts[case_id])))
                for case_id in contexts
            }

    output = {}
    for case_id, context in contexts.items():
        txns = sorted(transactions[case_id].values(), key=lambda tx: (tx["timestamp"], tx["source_transaction_key"]))
        known = original_accounts[case_id]
        accounts = dict(known)
        for tx in txns:
            accounts.setdefault(tx["src_acct"], None)
            accounts.setdefault(tx["dst_acct"], None)
        account_payloads = [_account_payload(account_id, accounts[account_id], source_path) for account_id in sorted(accounts)[:max_accounts]]
        output[case_id] = {
            "context": {
                "subgraph_id": context.get("subgraph_id", case_id),
                "accounts": account_payloads,
                "transactions": txns,
                "graph_stats": {
                    "transaction_count": len(txns),
                    "account_count": len(account_payloads),
                    "retrieval_max_hops": max_hops,
                    "retrieval_cutoff": _case_cutoff(context),
                    "retrieval_source": str(source_path),
                },
                "retrieval_provenance": {
                    "source_dataset": str(source_path),
                    "max_hops": max_hops,
                    "max_transactions": max_transactions,
                    "max_accounts": max_accounts,
                    "labels_excluded": True,
                },
            },
            "retrieval_latency_seconds": None,
        }
    elapsed = time.perf_counter() - started
    per_case = elapsed / max(len(cases), 1)
    for item in output.values():
        item["retrieval_latency_seconds"] = per_case
    return output, {"elapsed_seconds": elapsed, "average_case_seconds": per_case, "scans": scans}
