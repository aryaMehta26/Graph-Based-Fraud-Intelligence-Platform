"""Build point-in-time v3 cases for M4 alerts with retrieved evidence and check them for leakage (#38, #41).

For each split it scores every transaction with the deployed M4 booster, takes the alerts at the
review threshold (all of val and test, a fixed-seed sample of train, whose scores are in-sample),
builds one CaseV3 per alert, adds the retrieved evidence items under the token budget (#41)
and runs three independent checks:

  audit       every cited transaction resolves and is strictly before the alert minute, no
              timestamps after the alert, no label-like keys, no full-graph features, schema valid
  recount     for a sample of cases, recompute the history, pair, counterparty, pass-through,
              peer, 2-cycle and inflow-path facts with plain boolean masks over all 31.9M rows
              (no index, no binary search) and compare
  invariance  rebuild a sample of cases from a store whose labels are all flipped; cases must be
              byte-identical

Writes (gitignored) to --out:
  {split}_cases.jsonl   model-side cases, no labels
  {split}_labels.jsonl  evaluator-only labels (is_laundering, pattern, attempt id)
  manifest.json         inputs with hashes, parameters, counts, check results

    python scripts/v3/build_cases.py [--root REPO] [--splits val test train] [--train-sample 2000]
"""
import argparse
import collections
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.aml.typologies import load_typology_knowledge  # noqa: E402
from src.aml.v3.case_builder import BUILDER_VERSION, BuilderConfig, CaseBuilder, audit_case  # noqa: E402
from src.aml.v3.features import load_features  # noqa: E402
from src.aml.v3.history import DAY, WEEK, PointInTimeStore, default_split_dir, file_sha256, to_iso  # noqa: E402
from src.aml.v3.labels import DEFAULT_PATTERN_FILE, LabelSource  # noqa: E402
from src.aml.v3.retrieval import RetrievalConfig, Retriever  # noqa: E402
from src.aml.v3.why_flagged import WhyFlaggedExplainer  # noqa: E402

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def recount(store: PointInTimeStore, case) -> list[str]:
    """Recompute history fields with full-array masks, independent of the store's index."""
    problems = []
    cutoff = int(store.minute[store.row_of(case.alert["tx_id"])])
    past = store.minute < cutoff
    for item in case.evidence:
        if item.kind not in ("sender_history", "receiver_history"):
            continue
        d = item.data
        code = store.account_code(d["account"])
        sent = np.flatnonzero(past & (store.src == code))
        recv = np.flatnonzero(past & (store.dst == code))
        both = np.union1d(sent, recv)
        expect = {
            "sent.total": len(sent), "received.total": len(recv),
            "sent.last_24h": int((store.minute[sent] >= cutoff - DAY).sum()),
            "sent.last_7d": int((store.minute[sent] >= cutoff - WEEK).sum()),
            "received.last_24h": int((store.minute[recv] >= cutoff - DAY).sum()),
            "received.last_7d": int((store.minute[recv] >= cutoff - WEEK).sum()),
            "sent.distinct_recipients": len(set(store.dst[sent].tolist()) - {code}),
            "received.distinct_senders": len(set(store.src[recv].tolist()) - {code}),
            "recent_total": len(both),
            "first_seen": to_iso(store.minute[both].min()) if len(both) else None,
        }
        for key, want in expect.items():
            got = d
            for part in key.split("."):
                got = got[part]
            if got != want:
                problems.append(f"{case.case_id} {item.kind} {key}: case {got} vs recount {want}")
        want_ids = {store.tx_id(r) for r in both[::-1][: len(item.tx_ids)]}
        if set(item.tx_ids) != want_ids:
            problems.append(f"{case.case_id} {item.kind}: recent tx ids differ from recount")
    return problems + recount_retrieval(store, case)


def recount_retrieval(store: PointInTimeStore, case) -> list[str]:
    """Brute-force versions of the retrieved facts (#41)."""
    s, problems = store, []
    r = s.row_of(case.alert["tx_id"])
    u, v, t = int(s.src[r]), int(s.dst[r]), int(s.minute[r])
    past = s.minute < t
    win = past & (s.minute >= t - WEEK)
    ev = {e.id: e.data for e in case.evidence}

    def check(name, got, want):
        if got != want:
            problems.append(f"{case.case_id} {name}: case {got} vs recount {want}")

    if "ev_pair" in ev:
        check("pair.count", ev["ev_pair"]["sender_to_receiver"]["count"], int(np.sum(past & (s.src == u) & (s.dst == v))))
        check("pair.back", ev["ev_pair"]["receiver_to_sender"]["count"], int(np.sum(past & (s.src == v) & (s.dst == u))))
    if "ev_counterparties" in ev:
        d = ev["ev_counterparties"]
        for side, mask, other in (("sender_paid", (s.src == u) & (s.dst != u), s.dst),
                                  ("receiver_paid_by", (s.dst == v) & (s.src != v), s.src)):
            for key, lo in (("distinct_24h", t - DAY), ("distinct_7d", t - WEEK), ("distinct_all", -1)):
                check(f"{side}.{key}", d[side][key], len(set(other[past & mask & (s.minute >= lo)].tolist())))
    if "ev_pass_through" in ev:
        inc = np.flatnonzero(win & (s.dst == u) & (s.src != u))
        d = ev["ev_pass_through"]
        check("pass.received_7d", d["received_7d"], len(inc))
        check("pass.minutes_since", d["minutes_since_last_received"], int(t - s.minute[inc[-1]]) if len(inc) else None)
    if "ev_peer" in ev:
        d = ev["ev_peer"]
        peers = (s.minute >= t - d["market_window_minutes"]) & past & (s.pay_cur == s.pay_cur[r]) & (s.fmt == s.fmt[r])
        check("peer.market_peers", d["market_peers"], int(np.sum(peers)))
    if "ev_cycle" in ev and not ev["ev_cycle"]["truncated"]:
        check("cycle.len2", ev["ev_cycle"]["cycles_by_length"].get("2", 0),
              int(np.sum(win & (s.src == v) & (s.dst == u))))
    if "ev_flow_in" in ev and not ev["ev_flow_in"]["truncated"]:
        lo = int(np.searchsorted(s.minute, t - WEEK, side="left"))
        hi = int(np.searchsorted(s.minute, t, side="left"))
        src, dst, minute = s.src[lo:hi], s.dst[lo:hi], s.minute[lo:hi]   # the window is a contiguous slice
        n = 0
        for j in np.flatnonzero((dst == v) & (src != v) & (src != u)):
            w = src[j]
            n += int(np.sum((dst == w) & (src != w) & (src != v) & (minute <= minute[j])))
        check("flow_in.paths", ev["ev_flow_in"]["paths"], n)
    return problems


def signal_rates(cases, labels) -> dict:
    """Share of laundering vs legitimate alerts showing each retrieved signal (evaluator view only)."""
    def signals(c):
        ev = {e.id: e.data for e in c.evidence}
        get = lambda i, k, d=None: (ev.get(i) or {}).get(k, d)
        return {
            "closes_cycle": bool(get("ev_cycle", "closes_cycle")),
            "converging_origins_into_receiver": bool(get("ev_flow_in", "converging_origins")),
            "sender_money_reconverges": bool(get("ev_flow_out", "converging_end_points")),
            "sender_money_already_reached_receiver": (get("ev_flow_out", "paths_reaching_receiver", 0) or 0) > 0,
            "new_relationship": get("ev_pair", "relationship") == "new",
            "received_within_24h": (get("ev_pass_through", "received_24h", 0) or 0) > 0,
            "amount_above_sender_median_x2": (get("ev_peer", "alert_vs_sender_median") or 0) > 2,
        }
    out = {}
    for group, flag in (("laundering", True), ("legitimate", False)):
        rows = [signals(c) for c, l in zip(cases, labels) if l.is_laundering == flag]
        out[group] = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in (rows[0] if rows else {})}
        out[group]["n"] = len(rows)
    return out


def pct(values, q):
    return int(np.percentile(values, q)) if len(values) else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT, help="repo folder holding the local data files")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    ap.add_argument("--train-sample", type=int, default=2000, help="train alerts to build (in-sample scores)")
    ap.add_argument("--recount-sample", type=int, default=150, help="cases per split recounted by brute force")
    ap.add_argument("--invariance-sample", type=int, default=100, help="cases per split rebuilt with flipped labels")
    ap.add_argument("--recent-n", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--patterns", type=Path, default=DEFAULT_PATTERN_FILE)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "v3" / "cases")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    store = PointInTimeStore.from_splits(default_split_dir(args.root))
    log(f"store: {store.n:,} transactions, {len(store.accounts):,} accounts, "
        f"{to_iso(store.minute[0])} -> {to_iso(store.minute[-1])}")
    labels = LabelSource(store, args.patterns)
    log(f"pattern matching: {labels.match_report or 'pattern file not found, patterns left empty'}")

    explainer = WhyFlaggedExplainer.from_live_bundle(ROOT / "data" / "live")
    knowledge = load_typology_knowledge()
    builder = CaseBuilder(store, explainer, knowledge, BuilderConfig(recent_n=args.recent_n, max_tokens=args.max_tokens))
    retriever = Retriever(store, RetrievalConfig(max_tokens=args.max_tokens))

    # label-flipped twin for the invariance check: same transactions, every label inverted
    import pandas as pd
    flip_cols = {"Timestamp": pd.to_datetime(store.minute.astype("datetime64[m]")),
                 "From Bank": store.from_bank, "src_acct": store.accounts[store.src],
                 "To Bank": store.to_bank, "dst_acct": store.accounts[store.dst],
                 "Amount Paid": store.amount_paid, "Amount Received": store.amount_received,
                 "Payment Currency": store.currencies[store.pay_cur],
                 "Receiving Currency": store.currencies[store.recv_cur],
                 "Payment Format": store.formats[store.fmt],
                 "Is Laundering": 1 - store.labels_for(range(store.n))}
    flipped_store = PointInTimeStore(pd.DataFrame(flip_cols), store.split_sizes, store.manifest)
    del flip_cols
    flipped_builder = CaseBuilder(flipped_store, explainer, knowledge, BuilderConfig(recent_n=args.recent_n, max_tokens=args.max_tokens))
    flipped_retriever = Retriever(flipped_store, RetrievalConfig(max_tokens=args.max_tokens))
    log("label-flipped store built")

    summary = {}
    for split in args.splits:
        t_split = time.time()
        X = load_features(args.root, split, explainer.features)
        import xgboost as xgb
        score = np.concatenate([explainer.booster.predict(xgb.DMatrix(X[i:i + 2_000_000], feature_names=explainer.features))
                                for i in range(0, len(X), 2_000_000)])
        alerts = np.flatnonzero(score >= explainer.threshold)
        n_alerts = len(alerts)
        if split == "train" and args.train_sample < n_alerts:
            alerts = np.sort(rng.choice(alerts, args.train_sample, replace=False))
        log(f"{split}: {len(X):,} rows, {n_alerts:,} alerts, building {len(alerts):,} cases")
        cases = builder.build_many(split, alerts.tolist(), X[alerts])
        t_ret = time.time()
        cases = [retriever.apply(c) for c in cases]
        log(f"{split}: retrieval {1000 * (time.time() - t_ret) / max(len(cases), 1):.1f} ms per case")
        del X

        audits = [audit_case(c, store) for c in cases]
        sample = rng.choice(len(cases), min(args.recount_sample, len(cases)), replace=False)
        mismatches = [p for i in sample for p in recount(store, cases[i])]
        inv = rng.choice(len(cases), min(args.invariance_sample, len(cases)), replace=False)
        changed = 0
        for i in inv:
            c = cases[i]
            twin = flipped_retriever.apply(flipped_builder.build(split, c.provenance["split_row"], None,
                                                                 explanation=_explanation_of(c)))
            changed += json.dumps(twin.to_dict(), sort_keys=True) != json.dumps(c.to_dict(), sort_keys=True)

        lab = [labels.labels(c.case_id, c.provenance["global_row"], group="alert") for c in cases]
        with open(args.out / f"{split}_cases.jsonl", "w") as f:
            for c in cases:
                f.write(json.dumps(c.to_dict(), separators=(",", ":")) + "\n")
        with open(args.out / f"{split}_labels.jsonl", "w") as f:
            for l in lab:
                f.write(json.dumps(asdict(l), separators=(",", ":")) + "\n")

        tokens = [c.budget.used_tokens for c in cases]
        ev_tokens = [sum(e.tokens for e in c.evidence) for c in cases]
        no_sender = sum(1 for c in cases if c.evidence[1].data["recent_total"] == 0)
        no_receiver = sum(1 for c in cases if c.evidence[2].data["recent_total"] == 0)
        positives = sum(l.is_laundering for l in lab)
        summary[split] = {
            "alerts_at_threshold": n_alerts, "cases": len(cases),
            "laundering": positives, "precision": round(positives / max(len(cases), 1), 4),
            "patterns": dict(collections.Counter(l.pattern or ("UNDOCUMENTED" if l.is_laundering else "LEGITIMATE")
                                                 for l in lab).most_common()),
            "future_rows": sum(a["future_rows"] for a in audits),
            "label_fields": sum(a["label_fields"] for a in audits),
            "full_graph_fields": sum(a["full_graph_fields"] for a in audits),
            "cases_with_errors": sum(1 for a in audits if a["errors"]),
            "error_examples": [e for a in audits for e in a["errors"]][:5],
            "cited_transactions": sum(a["cited"] for a in audits),
            "recount_cases": len(sample), "recount_mismatches": len(mismatches),
            "recount_examples": mismatches[:5],
            "invariance_cases": len(inv), "invariance_changed": int(changed),
            "sender_without_history": no_sender, "receiver_without_history": no_receiver,
            "tokens_case": {"median": pct(tokens, 50), "p95": pct(tokens, 95), "max": max(tokens, default=0)},
            "over_budget": sum(1 for c in cases if c.budget.used_tokens > c.budget.max_tokens),
            "cases_with_drops": sum(1 for c in cases if c.budget.dropped_ids),
            "dropped": dict(collections.Counter(d for c in cases for d in c.budget.dropped_ids)),
            "evidence_items": dict(collections.Counter(len(c.evidence) for c in cases)),
            "truncated_paths": dict(collections.Counter(e.id for c in cases for e in c.evidence
                                                        if isinstance(e.data, dict) and e.data.get("truncated"))),
            "signals_by_label": signal_rates(cases, lab),
            "tokens_evidence": {"median": pct(ev_tokens, 50), "p95": pct(ev_tokens, 95), "max": max(ev_tokens, default=0)},
            "detector_in_sample": split == "train",
            "seconds": round(time.time() - t_split, 1),
        }
        s = summary[split]
        log(f"{split}: future rows {s['future_rows']}, label fields {s['label_fields']}, "
            f"full-graph fields {s['full_graph_fields']}, cases with errors {s['cases_with_errors']}, "
            f"recount mismatches {s['recount_mismatches']}/{s['recount_cases']} cases, "
            f"label-flip changes {s['invariance_changed']}/{s['invariance_cases']}")

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "case_builder": BUILDER_VERSION, "detector": explainer.model_name, "threshold": explainer.threshold,
        "rule": "evidence strictly before the alert minute",
        "inputs": {**store.manifest["splits"],
                   "model": file_sha256(ROOT / "data" / "live" / "xgboost_v2_leakfree.json"),
                   "patterns": {"path": str(args.patterns), "match": labels.match_report}},
        "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "outputs": {split: {"cases": f"{split}_cases.jsonl", "labels": f"{split}_labels.jsonl",
                            "cases_sha256": file_sha256(args.out / f"{split}_cases.jsonl")} for split in summary},
        "summary": summary,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    failed = [f"{k}: {v}" for k, s in summary.items() for v in
              (["future rows"] if s["future_rows"] else []) + (["label fields"] if s["label_fields"] else []) +
              (["full-graph fields"] if s["full_graph_fields"] else []) +
              (["audit errors"] if s["cases_with_errors"] else []) +
              (["recount mismatches"] if s["recount_mismatches"] else []) +
              (["over the token budget"] if s["over_budget"] else []) +
              (["labels changed the case"] if s["invariance_changed"] else [])]
    print("\n" + json.dumps(summary, indent=2))
    log(("PASS" if not failed else "FAIL: " + "; ".join(failed)) + f"  -> {args.out}")
    return 1 if failed else 0


def _explanation_of(case):
    from src.aml.v3.why_flagged import Explanation
    return Explanation(case.detector, case.detector_explanation, 0.0, 0.0)


if __name__ == "__main__":
    raise SystemExit(main())
