"""What an analyst needs next to the investigator report, computed by code from the case evidence.

  normal_vs_now(case)   this alert against the account's own history and the market, one row per check,
                        each tied to the evidence item it comes from
  next_steps(case, rep) actions that name the accounts and transactions in this case
  summary(case, rep)    a short plain-language summary of what happened, what is unusual and what to do
  priority(rep, score)  sort key for the alert queue: likely-real cases first

Nothing here calls a model, and nothing reads labels: the same code works on dev, replay and live cases.
"""
from __future__ import annotations

from typing import Any, Optional

from .schemas import CaseV3

UNUSUAL, NORMAL, INFO = "unusual", "normal", "info"
VERDICT_RANK = {"SUPPORTED": 0, "INSUFFICIENT_EVIDENCE": 1, "NOT_SUPPORTED": 2}
RISK_RANK = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}


def _ev(case: CaseV3) -> dict[str, dict]:
    return {e.id: (e.data or {}) for e in case.evidence}


def _money(x: Any, cur: str = "") -> str:
    try:
        return f"{float(x):,.2f}" + (f" {cur}" if cur else "")
    except (TypeError, ValueError):
        return "n/a"


def _row(check: str, now: str, usual: str, status: str, ev: str) -> dict[str, str]:
    return {"check": check, "now": now, "usual": usual, "status": status, "evidence_id": ev}


def normal_vs_now(case: CaseV3) -> list[dict[str, str]]:
    ev, a = _ev(case), case.alert
    cur, fmt = a.get("payment_currency", ""), a.get("payment_format", "")
    rows: list[dict[str, str]] = []

    peer = ev.get("ev_peer")
    if peer:
        ratio, pct = peer.get("alert_vs_sender_median"), peer.get("alert_percentile_in_sender_history")
        n = peer.get("sender_same_currency_payments") or 0
        if n and ratio is not None:
            rows.append(_row("Amount vs this sender's usual", f"{_money(a.get('amount_paid'), cur)} ({ratio:.2g}× the median)",
                             f"median {_money(peer.get('sender_median_amount'), cur)} over {n} payments",
                             UNUSUAL if ratio >= 3 or ratio <= 1 / 3 else NORMAL if ratio <= 1.5 else INFO, "ev_peer"))
        else:
            rows.append(_row("Amount vs this sender's usual", _money(a.get("amount_paid"), cur),
                             f"no earlier {cur} payments from this sender", INFO, "ev_peer"))
        mp = peer.get("alert_percentile_in_market")
        if mp is not None:
            rows.append(_row("Amount vs other payments that hour", f"larger than {mp:.0f}% of them",
                             f"market median {_money(peer.get('market_median_amount'), cur)}",
                             UNUSUAL if mp >= 95 else INFO, "ev_peer"))

    pair = ev.get("ev_pair")
    if pair:
        n = (pair.get("sender_to_receiver") or {}).get("count", 0)
        back = (pair.get("receiver_to_sender") or {}).get("count", 0)
        rows.append(_row("Relationship between the two accounts",
                         "first payment between them" if n == 0 else f"{n} earlier payments",
                         f"{back} payments the other way" if back else "no payments the other way",
                         INFO if n == 0 else NORMAL, "ev_pair"))

    nc = ev.get("ev_new_counterparty")
    if nc:
        age = nc.get("sender_age_days")
        if age is not None:
            rows.append(_row("How long the sender has been active", f"{age:.1f} days",
                             "data starts Sep 1, so 11+ days means seen from the start",
                             UNUSUAL if age < 3 else INFO, "ev_new_counterparty"))
        new7, all_ = nc.get("sender_new_recipients_7d"), nc.get("sender_recipients_all")
        if new7 is not None:
            rows.append(_row("New recipients in the last 7 days", f"{new7}", f"{all_} recipients in all",
                             UNUSUAL if new7 >= 5 else NORMAL if new7 <= 1 else INFO, "ev_new_counterparty"))

    sh = ev.get("ev_sender_history")
    if sh:
        sent = sh.get("sent") or {}
        formats = sent.get("formats") or {}
        total = sum(formats.values())
        if total:
            share = formats.get(fmt, 0) / total
            rows.append(_row(f"Sender's use of {fmt}", f"this payment is {fmt}",
                             f"{formats.get(fmt, 0)} of {total} earlier payments",
                             UNUSUAL if share == 0 else NORMAL if share >= .5 else INFO, "ev_sender_history"))
        if sent.get("total") is not None:
            rows.append(_row("Sender's pace", f"{sent.get('last_24h', 0)} payments in 24 h, {sent.get('last_7d', 0)} in 7 days",
                             f"{sent.get('total', 0)} payments since the data starts",
                             UNUSUAL if sent.get("last_24h", 0) >= 10 else INFO, "ev_sender_history"))

    pt = ev.get("ev_pass_through")
    if pt:
        r24 = pt.get("received_24h", 0)
        mins = pt.get("minutes_since_last_received")
        last = pt.get("last_received") or {}
        if r24:
            fast = mins is not None and mins <= 60
            rows.append(_row("Money in, then straight out", f"received {r24} payments in the 24 h before",
                             f"last one {mins} min before, {_money(last.get('amount'), last.get('currency', ''))}",
                             UNUSUAL if fast else INFO, "ev_pass_through"))
        else:
            rows.append(_row("Money in, then straight out", "nothing received in the 24 h before",
                             "no sign of pass-through", NORMAL, "ev_pass_through"))

    cyc = ev.get("ev_cycle")
    if cyc is not None:
        closes = bool(cyc.get("closes_cycle"))
        n = sum((cyc.get("cycles_by_length") or {}).values())
        rows.append(_row("Money returning to the sender (cycle)", f"closes {n} cycles in 7 days" if closes else "no cycle",
                         "", UNUSUAL if closes else NORMAL, "ev_cycle"))

    fi, fo = ev.get("ev_flow_in") or {}, ev.get("ev_flow_out") or {}
    conv_in, conv_out = fi.get("converging_origins") or [], fo.get("converging_end_points") or []
    if fi or fo:
        parts = ([f"{len(conv_in)} sources reach the receiver by several routes"] if conv_in else []) + \
                ([f"{len(conv_out)} destinations reached by several routes"] if conv_out else [])
        rows.append(_row("Several routes from or to one account", "; ".join(parts) or "none",
                         f"{fi.get('origins', 0)} sources and {fo.get('end_points', 0)} destinations within 2 hops in 7 days",
                         UNUSUAL if conv_in or conv_out else NORMAL, "ev_flow_in" if conv_in else "ev_flow_out"))

    rh = ev.get("ev_receiver_history")
    if rh:
        rec = rh.get("received") or {}
        rows.append(_row("Receiver's incoming activity", f"{rec.get('last_7d', 0)} payments in 7 days from {rec.get('distinct_senders', 0)} senders",
                         f"{rec.get('total', 0)} payments received since the data starts",
                         UNUSUAL if rec.get("distinct_senders", 0) >= 10 else INFO, "ev_receiver_history"))
    return rows


def _accounts(items: list[dict], key: str, k: int = 3) -> list[str]:
    return [str(x.get(key)) for x in items[:k] if x.get(key)]


def next_steps(case: CaseV3, verdict: str) -> list[dict[str, str]]:
    """Concrete actions for this case; each names accounts or transactions from the evidence."""
    ev, a = _ev(case), case.alert
    snd, rcv = a.get("from_account"), a.get("to_account")
    steps: list[dict[str, str]] = []
    cyc = ev.get("ev_cycle") or {}
    if cyc.get("closes_cycle"):
        hops = (cyc.get("examples") or [{}])[0].get("hops", [])
        path = " → ".join([hops[0]["from"]] + [h["to"] for h in hops]) if hops else ""
        steps.append({"step": f"Trace the cycle back to {snd}" + (f": {path}" if path else ""), "evidence_id": "ev_cycle"})
    cp = (ev.get("ev_counterparties") or {}).get("sender_paid") or {}
    nc = ev.get("ev_new_counterparty") or {}
    if (nc.get("sender_new_recipients_7d") or 0) >= 3 and cp.get("top"):
        steps.append({"step": f"Review the accounts {snd} started paying this week: " + ", ".join(_accounts(cp["top"], "account")),
                      "evidence_id": "ev_counterparties"})
    pt = ev.get("ev_pass_through") or {}
    last = pt.get("last_received") or {}
    if pt.get("received_24h") and last.get("from"):
        steps.append({"step": f"Check where the money came from: {last.get('from')} paid {snd} "
                              f"{_money(last.get('amount'), last.get('currency', ''))} {pt.get('minutes_since_last_received')} min before",
                      "evidence_id": "ev_pass_through"})
    fo = (ev.get("ev_flow_out") or {}).get("converging_end_points") or []
    if fo:
        steps.append({"step": "Look at where the money ends up: " + ", ".join(_accounts(fo, "end")) + " receive it by several routes",
                      "evidence_id": "ev_flow_out"})
    fi = (ev.get("ev_flow_in") or {}).get("converging_origins") or []
    if fi:
        steps.append({"step": "Look at the common sources: " + ", ".join(_accounts(fi, "origin")) + f" reach {rcv} by several routes",
                      "evidence_id": "ev_flow_in"})
    age = nc.get("sender_age_days")
    if age is not None and age < 3:
        steps.append({"step": f"Request KYC for {snd}: first seen {age:.1f} days before this payment", "evidence_id": "ev_new_counterparty"})
    if verdict == "SUPPORTED":
        steps.append({"step": f"Escalate {snd} → {rcv} for SAR review with the cited evidence", "evidence_id": "ev_alert"})
    elif verdict == "INSUFFICIENT_EVIDENCE":
        steps.append({"step": f"Request more history for {snd} and {rcv} before deciding (the data covers only Sep 1 onward)",
                      "evidence_id": "ev_sender_history"})
    else:
        steps.append({"step": f"If the checks above are clean, close with the reason recorded; keep {snd} on watch for 7 days",
                      "evidence_id": "ev_alert"})
    return steps


def summary(case: CaseV3, report: Optional[dict]) -> dict[str, Any]:
    a, d = case.alert, case.detector
    rows = normal_vs_now(case)
    unusual = [r for r in rows if r["status"] == UNUSUAL]
    rep = report or {}
    ver = (rep.get("verification") or {}).get("final_verdict") or (rep.get("assessment") or {}).get("verdict") or ""
    ass = rep.get("assessment") or {}
    verdict_text = {"SUPPORTED": "supports the alert", "NOT_SUPPORTED": "does not support the alert",
                    "INSUFFICIENT_EVIDENCE": "finds too little evidence to decide"}.get(ver, "has not run")
    return {
        "what_happened": f"{a.get('from_account')} paid {_money(a.get('amount_paid'), a.get('payment_currency', ''))} to "
                         f"{a.get('to_account')} by {a.get('payment_format')} at {str(a.get('time')).replace('T', ' ')}.",
        "why_flagged": f"Detector score {d.score:.3f}, above the review threshold {d.threshold:.3f}. The score raises the alert; it is not proof.",
        "what_is_unusual": [f"{r['check']}: {r['now']}" + (f" (usual: {r['usual']})" if r["usual"] else "") for r in unusual] or ["Nothing stands out against this account's own history."],
        "investigator": f"The investigator {verdict_text}" + (f" (pattern {ass.get('pattern')}, risk {ass.get('risk_level')})."
                                                             if ver == "SUPPORTED" else "."),
        "unusual_count": len(unusual), "checks": len(rows),
    }


def priority(verdict: Optional[str], risk: Optional[str], score: float) -> tuple:
    return (VERDICT_RANK.get(verdict or "", 3), RISK_RANK.get(risk or "", 4), -float(score))


def case_network(case: CaseV3, max_edges: int = 18) -> dict[str, Any]:
    """The accounts around this alert as the evidence shows them; every edge names its evidence item."""
    ev, a = _ev(case), case.alert
    snd, rcv = str(a.get("from_account")), str(a.get("to_account"))
    edges: dict[tuple, dict] = {}

    def add(f, t, amount, cur, when, eid):
        if f and t and f != t and (str(f), str(t)) not in edges and len(edges) < max_edges:
            edges[(str(f), str(t))] = {"from": str(f), "to": str(t), "amount": amount, "currency": cur, "time": when, "evidence_id": eid}

    add(snd, rcv, a.get("amount_paid"), a.get("payment_currency"), a.get("time"), "ev_alert")
    for h in ((ev.get("ev_cycle") or {}).get("examples") or [{}])[0].get("hops", []):
        add(h["from"], h["to"], h.get("amount"), h.get("currency"), h.get("time"), "ev_cycle")
    last = (ev.get("ev_pass_through") or {}).get("last_received") or {}
    if (ev.get("ev_pass_through") or {}).get("received_24h"):
        add(last.get("from"), last.get("to"), last.get("amount"), last.get("currency"), last.get("time"), "ev_pass_through")
    cp = ev.get("ev_counterparties") or {}
    for x in ((cp.get("sender_paid") or {}).get("top") or [])[:5]:
        l = x.get("last") or {}
        add(snd, x.get("account"), l.get("amount"), l.get("currency"), l.get("time"), "ev_counterparties")
    for x in ((cp.get("receiver_paid_by") or {}).get("top") or [])[:4]:
        l = x.get("last") or {}
        add(x.get("account"), rcv, l.get("amount"), l.get("currency"), l.get("time"), "ev_counterparties")
    for key in ("ev_flow_out", "ev_flow_in"):
        for ex in ((ev.get(key) or {}).get("examples") or [])[:2]:
            for h in ex.get("hops", []):
                add(h["from"], h["to"], h.get("amount"), h.get("currency"), h.get("time"), key)
    nodes = {snd: "sender", rcv: "receiver"}
    for e in edges.values():
        for n in (e["from"], e["to"]):
            if n not in nodes:
                nodes[n] = ("upstream" if e["to"] in (snd,) else "sender_paid" if e["from"] == snd
                            else "receiver_paid_by" if e["to"] == rcv else "downstream" if e["from"] == rcv else "other")
    return {"nodes": [{"id": n, "role": r} for n, r in nodes.items()], "edges": list(edges.values())}


def case_view(case: CaseV3, report: Optional[dict]) -> dict[str, Any]:
    ver = ((report or {}).get("verification") or {}).get("final_verdict") or ((report or {}).get("assessment") or {}).get("verdict", "")
    return {"normal_vs_now": normal_vs_now(case), "next_steps": next_steps(case, ver), "summary": summary(case, report),
            "network": case_network(case)}
