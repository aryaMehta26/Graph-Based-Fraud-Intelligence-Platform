"""Print a built v3 case in readable form (what the investigator model will receive).

    python scripts/v3/show_case.py                       # first test case
    python scripts/v3/show_case.py --split val --index 7
    python scripts/v3/show_case.py --case-id test_T27108771 --labels   # also show the evaluator label

Reads artifacts/v3/cases/ written by scripts/v3/build_cases.py.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find(path: Path, case_id=None, index=0):
    with open(path) as f:
        for i, line in enumerate(f):
            if (case_id and json.loads(line)["case_id"] == case_id) or (not case_id and i == index):
                return json.loads(line)
    raise SystemExit(f"case not found in {path}")


def side(name, d):
    return (f"{name}: {d['total']} total, {d['last_24h']} in 24h, {d['last_7d']} in 7d, "
            f"{d.get('distinct_recipients', d.get('distinct_senders'))} distinct counterparties, "
            f"{d['self_transfers']} self-transfers, last {d['last_time'] or '-'}")


def summarize(data, width=150):
    """One line of the scalar facts of a retrieved item."""
    parts = []
    for k, v in data.items():
        if k in ("examples", "recent", "top", "last", "last_received", "intermediaries"):
            continue
        if isinstance(v, dict):
            inner = {a: b for a, b in v.items() if not isinstance(b, (list, dict))}
            parts.append(f"{k}={inner}")
        elif isinstance(v, list):
            parts.append(f"{k}={len(v)}")
        else:
            parts.append(f"{k}={v}")
    line = ", ".join(parts)
    return line if len(line) <= width else line[: width - 3] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "artifacts" / "v3" / "cases")
    ap.add_argument("--split", default="test")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--case-id")
    ap.add_argument("--labels", action="store_true", help="also print the evaluator-only label")
    args = ap.parse_args()
    split = args.case_id.split("_", 1)[0] if args.case_id else args.split
    c = find(args.dir / f"{split}_cases.jsonl", args.case_id, args.index)

    a, d = c["alert"], c["detector"]
    print(f"CASE {c['case_id']}   as of {c['as_of']}   (evidence strictly before this minute)")
    print(f"  {a['from_account']} (bank {a['from_bank']}) -> {a['to_account']} (bank {a['to_bank']})  "
          f"{a['amount_paid']:,.2f} {a['payment_currency']} by {a['payment_format']}")
    print(f"\nDETECTOR {d['model']}: score {d['score']:.3f} >= {d['threshold']:.3f}, "
          f"calibrated {d['calibrated_probability']:.0%}")
    print("WHY FLAGGED (code-computed SHAP)")
    for x in c["detector_explanation"]:
        print(f"  {x['shap']:+.2f}  {x['plain']}")
    print("\nEVIDENCE")
    for e in c["evidence"]:
        print(f"  [{e['id']}] {e['kind']}  as of {e['as_of']}  ~{e['tokens']} tokens")
        data = e["data"]
        if e["kind"] == "alert_transaction":
            continue
        if e["kind"] not in ("sender_history", "receiver_history"):
            print("      " + summarize(data))
            for ex in data.get("examples", [])[:2]:
                print("        path: " + "  ->  ".join(f"{h['from']}->{h['to']} {h['amount']:,.2f} {h['time'][5:16]}"
                                                     for h in ex["hops"]))
            continue
        print(f"      first seen {data['first_seen'] or 'never (no history)'}  (data starts {data['history_starts']})")
        print("      " + side("sent", data["sent"]))
        print("      " + side("received", data["received"]))
        for t in data["recent_transactions"][:6]:
            print(f"        {t['tx_id']:>10}  {t['time']}  {t['direction']:8} {t['counterparty']:>10}  "
                  f"{t['amount']:>12,.2f} {t['currency']} {t['format']}")
        if data["recent_shown"] > 6:
            print(f"        ... {data['recent_shown'] - 6} more listed, {data['recent_total']} in history")
    k = c.get("knowledge") or {}
    print(f"\nKNOWLEDGE {k.get('version')} ({len(k.get('text', ''))} chars)   "
          f"TOKENS ~{c['budget']['used_tokens']} of {c['budget']['max_tokens']}")
    if args.labels:
        lab = find(args.dir / f"{split}_labels.jsonl", c["case_id"])
        print(f"\nEVALUATOR LABEL (never sent to the model): laundering={lab['is_laundering']} "
              f"pattern={lab['pattern']} attempt={lab['attempt_id']}")


if __name__ == "__main__":
    main()
