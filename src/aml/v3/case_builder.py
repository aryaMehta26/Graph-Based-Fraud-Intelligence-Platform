"""Point-in-time case builder and leakage audit (#38).

A case is built from what was known at the alert minute:
- the alert transaction (display fields only, no label),
- the M4 detector score and why-flagged contributions (#42),
- the sender's and receiver's history strictly before the alert minute,
- the typology knowledge file.

Retrieval (#41) adds the remaining evidence kinds and enforces the token budget. Labels are
built separately by labels.LabelSource and written to a separate file.

The audit re-checks every case against the store: every cited transaction resolves and is
strictly before the alert minute, timestamps inside evidence are not after it, no label-like
keys, and no full-graph features (degrees, centrality, communities computed over all time).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .history import DAY, WEEK, PointInTimeStore, to_iso
from .schemas import (Budget, CaseV3, EvidenceItem, Knowledge, _label_paths, _norm_key, _parse_time)
from .why_flagged import Explanation, WhyFlaggedExplainer

BUILDER_VERSION = "case-builder-v3.0"
# Features computed over the whole graph (all splits, all time); they must never reach a case.
FULL_GRAPH_KEYS = {
    "src_out_degree", "src_in_degree", "src_total_degree", "src_degree_centrality",
    "dst_out_degree", "dst_in_degree", "dst_total_degree", "dst_degree_centrality",
    "src_community_size", "src_community_fraud_rate", "dst_community_size", "dst_community_fraud_rate",
    "out_degree", "in_degree", "total_degree", "degree_centrality", "community_id", "community_size",
    "pagerank", "betweenness",
}
_FULL_GRAPH_PATTERN = re.compile(r"(degree|centrality|community|pagerank|betweenness)")
_TIME_KEY = re.compile(r"(^time$|_time$|^first_seen$|^history_starts$)")


def estimate_tokens(value: Any) -> int:
    """Rough token count (4 characters per token) until a tokenizer is pinned in #41."""
    return math.ceil(len(json.dumps(value, separators=(",", ":"), default=str)) / 4)


@dataclass
class BuilderConfig:
    recent_n: int = 10            # most recent transactions listed per account
    top_k: int = 5                # why-flagged contributions
    max_tokens: int = 6000
    knowledge_version: str = "aml-typologies-v1"


def _counts(store: PointInTimeStore, rows: np.ndarray, codes: np.ndarray, names) -> dict[str, int]:
    if len(rows) == 0:
        return {}
    values, counts = np.unique(codes[rows], return_counts=True)
    order = np.argsort(-counts, kind="stable")
    return {str(names[values[i]]): int(counts[i]) for i in order}


def _side(store: PointInTimeStore, rows: np.ndarray, before: int, counterpart: np.ndarray,
          self_code: int, distinct_name: str) -> dict[str, Any]:
    t = store.minute[rows]
    others = counterpart[rows]
    return {
        "total": int(len(rows)),
        "last_24h": int(np.sum(t >= before - DAY)),
        "last_7d": int(np.sum(t >= before - WEEK)),
        distinct_name: int(len(np.unique(others[others != self_code]))),
        "self_transfers": int(np.sum(others == self_code)),
        "last_time": to_iso(t[-1]) if len(rows) else None,
        "formats": _counts(store, rows, store.fmt, store.formats),
        "currencies": _counts(store, rows, store.pay_cur, store.currencies),
    }


def account_history(store: PointInTimeStore, account: str, before: int, role: str,
                    recent_n: int, ev_id: str, cutoff_iso: str) -> EvidenceItem:
    code = store.account_code(account)
    sent = store.sent_before(code, before)
    received = store.received_before(code, before)
    both = np.union1d(sent, received)       # a self-transfer is in both lists; global rows are in time order
    recent = both[::-1][:recent_n]           # most recent first
    listing = []
    for r in recent:
        out = store.src[r] == code
        self_transfer = store.src[r] == store.dst[r]
        listing.append({
            "tx_id": store.tx_id(r),
            "time": to_iso(store.minute[r]),
            "direction": "self" if self_transfer else ("sent" if out else "received"),
            "counterparty": str(store.accounts[store.dst[r] if out else store.src[r]]),
            "amount": round(float(store.amount_paid[r] if out else store.amount_received[r]), 2),
            "currency": str(store.currencies[store.pay_cur[r] if out else store.recv_cur[r]]),
            "format": str(store.formats[store.fmt[r]]),
        })
    data = {
        "account": account,
        "role": role,
        "history_starts": to_iso(store.first_minute),
        "first_seen": to_iso(store.minute[both].min()) if len(both) else None,
        "sent": _side(store, sent, before, store.dst, code, "distinct_recipients"),
        "received": _side(store, received, before, store.src, code, "distinct_senders"),
        "recent_transactions": listing,
        "recent_shown": len(listing),
        "recent_total": int(len(both)),
    }
    latest = to_iso(store.minute[both].max()) if len(both) else cutoff_iso
    item = EvidenceItem(ev_id, f"{role}_history", data, latest, [x["tx_id"] for x in listing])
    item.tokens = estimate_tokens(data)
    return item


class CaseBuilder:
    def __init__(self, store: PointInTimeStore, explainer: WhyFlaggedExplainer,
                 knowledge_text: str = "", config: Optional[BuilderConfig] = None):
        self.store = store
        self.explainer = explainer
        self.config = config or BuilderConfig()
        self.knowledge = Knowledge(self.config.knowledge_version, knowledge_text) if knowledge_text else None
        manifest = store.manifest.get("splits", {})
        self.data_hashes = {k: v.get("sha256") for k, v in manifest.items()}

    def build(self, split: str, split_row: int, features: np.ndarray,
              explanation: Optional[Explanation] = None) -> CaseV3:
        explanation = explanation or self.explainer.explain(features, self.config.top_k)[0]
        return self._case(split, split_row, explanation)

    def build_many(self, split: str, split_rows: Sequence[int], X: np.ndarray) -> list[CaseV3]:
        if len(split_rows) != len(X):
            raise ValueError("one feature row per case")
        explanations = self.explainer.explain(X, self.config.top_k)
        return [self._case(split, r, e) for r, e in zip(split_rows, explanations)]

    def _case(self, split: str, split_row: int, explanation: Explanation) -> CaseV3:
        s, cfg = self.store, self.config
        g = s.global_row(split, split_row)
        before = int(s.minute[g])
        as_of = to_iso(before)
        alert = s.transaction(g)
        tx_id = alert["tx_id"]
        alert_data = {k: v for k, v in alert.items() if k != "tx_id"}
        alert_data["self_transfer"] = alert["from_account"] == alert["to_account"]
        alert_data["cross_currency"] = alert["payment_currency"] != alert["receiving_currency"]
        ev_alert = EvidenceItem("ev_alert", "alert_transaction", alert_data, as_of, [tx_id])
        ev_alert.tokens = estimate_tokens(alert_data)
        evidence = [
            ev_alert,
            account_history(s, alert["from_account"], before, "sender", cfg.recent_n, "ev_sender_history", as_of),
            account_history(s, alert["to_account"], before, "receiver", cfg.recent_n, "ev_receiver_history", as_of),
        ]
        case = CaseV3(
            case_id=f"{split}_{tx_id}", split=split, as_of=as_of, alert=alert,
            detector=explanation.detector, detector_explanation=explanation.contributions,
            evidence=evidence, knowledge=self.knowledge, budget=Budget(max_tokens=cfg.max_tokens),
            provenance={
                "case_builder": BUILDER_VERSION, "global_row": g, "split_row": int(split_row),
                "rule": "evidence strictly before the alert minute", "detector_in_sample": split == "train",
                "data_hashes": self.data_hashes, "recent_n": cfg.recent_n,
            },
        )
        case.budget.used_tokens = estimate_tokens(case.model_input())
        return case


# ---------------------------------------------------------------------- audit

def _walk(value: Any, path: str = ""):
    if isinstance(value, dict):
        for k, v in value.items():
            here = f"{path}.{k}" if path else str(k)
            yield here, k, v
            yield from _walk(v, here)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk(v, f"{path}[{i}]")


def audit_case(case: CaseV3, store: PointInTimeStore) -> dict[str, Any]:
    """Independent leakage checks of one case against the store."""
    errors = list(case.validate())
    cutoff = int(store.minute[store.row_of(case.alert["tx_id"])])
    if _parse_time(case.as_of) != _parse_time(to_iso(cutoff)):
        errors.append("case as_of differs from the alert transaction time")
    model_input = case.model_input()
    label_fields = _label_paths(model_input)
    full_graph = [p for p, k, _ in _walk(model_input)
                  if _norm_key(k) in FULL_GRAPH_KEYS or _FULL_GRAPH_PATTERN.search(_norm_key(k))]
    full_graph += [f"why_flagged.{c.feature}" for c in case.detector_explanation
                   if c.feature in FULL_GRAPH_KEYS or _FULL_GRAPH_PATTERN.search(c.feature)]
    future_rows, cited, unresolved = 0, 0, []
    alert_tx = case.alert["tx_id"]
    for item in case.evidence:
        listed = {x.get("tx_id") for x in item.data.get("recent_transactions", [])} if isinstance(item.data, dict) else set()
        if listed and listed != set(item.tx_ids):
            errors.append(f"{item.id}: tx_ids differ from the transactions listed in its data")
        for tx in item.tx_ids:
            cited += 1
            try:
                r = store.row_of(tx)
                m = int(store.minute[r])
            except (KeyError, IndexError):
                unresolved.append(tx)
                continue
            if tx == alert_tx:
                if item.kind != "alert_transaction":
                    errors.append(f"{item.id}: history contains the alert transaction itself")
            elif m >= cutoff:
                future_rows += 1
        for path, key, value in _walk(item.data):
            if isinstance(value, str) and _TIME_KEY.search(str(key)):
                t = _parse_time(value)
                if t is not None and t > _parse_time(case.as_of):
                    errors.append(f"{item.id}.{path}: time after the alert")
    if future_rows:
        errors.append(f"{future_rows} cited transactions at or after the alert minute")
    if unresolved:
        errors.append(f"unresolved transaction ids: {unresolved[:5]}")
    if label_fields:
        errors.append(f"label-like fields: {label_fields[:5]}")
    if full_graph:
        errors.append(f"full-graph fields: {full_graph[:5]}")
    return {"case_id": case.case_id, "errors": errors, "future_rows": future_rows,
            "label_fields": len(label_fields), "full_graph_fields": len(full_graph), "cited": cited}
