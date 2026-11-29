"""Deterministic structural checks for AML pattern predictions.

The checker consumes only label-free case context. It never reads
``ground_truth`` or pattern labels and never changes a model prediction.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

PATTERNS = (
    "FAN_IN", "FAN_OUT", "CYCLE", "STACK", "SCATTER_GATHER",
    "GATHER_SCATTER", "BIPARTITE", "RANDOM", "NONE",
)


def _edges(context: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (str(tx.get("src_acct")), str(tx.get("dst_acct")))
        for tx in context.get("transactions", [])
        if tx.get("src_acct") is not None and tx.get("dst_acct") is not None
    ]


def _has_cycle(edges: list[tuple[str, str]]) -> bool:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for src, dst in edges:
        adjacency[src].add(dst)
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        if any(visit(child) for child in adjacency.get(node, set())):
            return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(visit(node) for node in adjacency)


def _longest_path(edges: list[tuple[str, str]]) -> int:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for src, dst in edges:
        adjacency[src].add(dst)

    def depth(node: str, seen: set[str]) -> int:
        if node in seen:
            return 0
        return 1 + max((depth(child, seen | {node}) for child in adjacency.get(node, set())), default=0)

    return max((depth(node, set()) for node in adjacency), default=0)


def structural_features(context: dict[str, Any]) -> dict[str, Any]:
    """Extract topology/timing/community features without labels."""
    edges = _edges(context)
    sources = [src for src, _ in edges]
    destinations = [dst for _, dst in edges]
    source_counts, destination_counts = Counter(sources), Counter(destinations)
    source_set, destination_set = set(sources), set(destinations)
    intermediate = source_set & destination_set
    timestamps = [str(tx.get("timestamp")) for tx in context.get("transactions", []) if tx.get("timestamp")]
    communities = {
        str(account.get("community_id"))
        for account in context.get("accounts", [])
        if account.get("community_id") is not None
    }
    repeated_transfers = len(edges) - len(set(edges))

    fan_in = len(source_set) >= 2 and len(destination_set) == 1 and max(destination_counts.values(), default=0) >= 2
    fan_out = len(source_set) == 1 and len(destination_set) >= 2 and max(source_counts.values(), default=0) >= 2
    cycle = _has_cycle(edges)
    # Scatter-gather: one source fans out through at least two intermediates,
    # then those intermediates converge on one destination.
    scatter_gather = (
        len(source_set - destination_set) == 1 and len(destination_set - source_set) == 1
        and len(intermediate) >= 2 and max(source_counts.values(), default=0) >= 2
        and max(destination_counts.values(), default=0) >= 2
    )
    # Gather-scatter: multiple sources converge on an intermediary, then it
    # distributes to at least two destinations.
    gather_scatter = (
        len(intermediate) >= 1 and len(source_set - destination_set) >= 2
        and len(destination_set - source_set) >= 2 and max(source_counts.values(), default=0) >= 2
        and max(destination_counts.values(), default=0) >= 2
    )
    stack = _longest_path(edges) >= 3 and not cycle and len(intermediate) >= 1 and not scatter_gather and not gather_scatter

    # A bipartite-style neighborhood needs at least two vertices on both sides
    # and no observed node shared by both sides. A single edge is insufficient.
    bipartite = len(edges) >= 4 and len(source_set) >= 2 and len(destination_set) >= 2 and not intermediate
    strong = {
        name for name, value in {
            "FAN_IN": fan_in,
            "FAN_OUT": fan_out,
            "CYCLE": cycle,
            "STACK": stack,
            "SCATTER_GATHER": scatter_gather,
            "GATHER_SCATTER": gather_scatter,
            "BIPARTITE": bipartite,
        }.items() if value
    }
    return {
        "transaction_count": len(edges),
        "unique_sources": len(source_set),
        "unique_destinations": len(destination_set),
        "intermediate_accounts": len(intermediate),
        "repeated_transfers": repeated_transfers,
        "timestamp_count": len(timestamps),
        "community_count": len(communities),
        "longest_directed_path": _longest_path(edges),
        "has_cycle": cycle,
        "signals": sorted(strong),
        "fan_in": fan_in,
        "fan_out": fan_out,
        "cycle": cycle,
        "stack": stack,
        "scatter_gather": scatter_gather,
        "gather_scatter": gather_scatter,
        "bipartite": bipartite,
    }


def check_pattern_prediction(predicted_pattern: str, context: dict[str, Any]) -> dict[str, Any]:
    """Return SUPPORTED, INSUFFICIENT_EVIDENCE, or CONTRADICTED."""
    features = structural_features(context)
    predicted = str(predicted_pattern or "EMERGING_UNKNOWN").upper()
    signals = set(features["signals"])
    if predicted not in PATTERNS:
        return {"status": "CONTRADICTED", "reason": "unknown_pattern", "features": features}
    if predicted in signals:
        return {"status": "SUPPORTED", "reason": f"observed_{predicted.lower()}_topology", "features": features}
    if predicted == "NONE":
        if features["transaction_count"] >= 2 and not signals:
            return {"status": "SUPPORTED", "reason": "no_structural_pattern_signal", "features": features}
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "neighborhood_too_small_or_unresolved", "features": features}
    if predicted == "RANDOM":
        if signals:
            return {"status": "CONTRADICTED", "reason": "stronger_structural_signal_present", "features": features}
        return {"status": "INSUFFICIENT_EVIDENCE", "reason": "random_is_not_proven_by_absence", "features": features}
    if signals:
        return {"status": "CONTRADICTED", "reason": "different_structural_signal_present", "features": features}
    return {"status": "INSUFFICIENT_EVIDENCE", "reason": "required_structure_not_observed", "features": features}
