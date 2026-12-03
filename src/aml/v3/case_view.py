"""What an analyst needs next to the investigator report, computed by code from the case evidence.

  normal_vs_now(case)    this alert against the accounts' own history and the market, one row per check,
                         each tied to its evidence item and scored by how far from normal it is
  next_steps(case, ver)  actions that name the accounts and amounts in this case
  summary(case, report)  one-line story, what stands out (most extreme first), what looks normal
  case_accounts(case)    every account in the case with its role, for the account view
  priority(...)          sort key for the alert queue: likely-real cases first

Nothing here calls a model, and nothing reads labels: the same code works on dev, replay and live cases.
"""
from __future__ import annotations

import math
from typing import Any, Optional

from .schemas import CaseV3

UNUSUAL, NORMAL, INFO = "unusual", "normal", "info"
VERDICT_RANK = {"SUPPORTED": 0, "INSUFFICIENT_EVIDENCE": 1, "NOT_SUPPORTED": 2}
RISK_RANK = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
ROLE_TEXT = {"sender": "sender of the alert", "receiver": "receiver of the alert", "upstream": "paid the sender",
             "sender_paid": "paid by the sender", "receiver_paid_by": "paid the receiver",
             "downstream": "paid by the receiver", "other": "further along the money flow"}


def _ev(case: CaseV3) -> dict[str, dict]:
    return {e.id: (e.data or {}) for e in case.evidence}


def _money(x: Any, cur: str = "") -> str:
    try:
        return f"{float(x):,.2f}" + (f" {cur}" if cur else "")
    except (TypeError, ValueError):
        return "n/a"


def _times(ratio: float) -> str:
    """4.2e4 -> 'about 42,000×'; 0.004 -> 'about 1/250 of'"""
    if ratio >= 1:
        if ratio < 10:
            return f"{ratio:.1f}×"
        mag = 10 ** max(int(math.log10(ratio)) - 1, 0)
        return f"about {round(ratio / mag) * mag:,.0f}×"
    inv = 1 / max(ratio, 1e-9)
    mag = 10 ** max(int(math.log10(inv)) - 1, 0)
    return f"about 1/{round(inv / mag) * mag:,.0f} of"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _row(check: str, now: str, usual: str, status: str, ev: str, severity: float = 0.0) -> dict[str, Any]:
    return {"check": check, "now": now, "usual": usual, "status": status, "evidence_id": ev, "severity": round(severity, 2)}


def normal_vs_now(case: CaseV3, inflows: Optional[dict] = None) -> list[dict[str, Any]]:
    """inflows: optional AccountStore.inflows() of the sender (full history before the alert, not only the case's 24 h)."""
    ev, a = _ev(case), case.alert
    cur, fmt, amount = a.get("payment_currency", ""), a.get("payment_format", ""), float(a.get("amount_paid") or 0)
    rows: list[dict[str, Any]] = []

    peer = ev.get("ev_peer")
    if peer:
        ratio, n = peer.get("alert_vs_sender_median"), peer.get("sender_same_currency_payments") or 0
        if n and ratio:
            far = abs(math.log10(ratio)) * (1 if ratio >= 1 else .5)  # a much smaller payment matters less
            rows.append(_row("Amount vs this sender's usual", f"{_money(amount, cur)}, {_times(ratio)} the median",
                             f"median {_money(peer.get('sender_median_amount'), cur)} over {_plural(n, 'payment')}",
                             UNUSUAL if far >= .5 else NORMAL if far <= .2 else INFO, "ev_peer", far))  # >= ~3x the median
        else:
            rows.append(_row("Amount vs this sender's usual", _money(amount, cur), f"no earlier {cur} payments from this sender", INFO, "ev_peer"))
        mp = peer.get("alert_percentile_in_market")
        if mp is not None:
            now = "the largest payment that hour" if mp >= 99.95 else f"larger than {mp:.0f}% of payments that hour"
            rows.append(_row("Amount vs other payments that hour", now, f"median that hour {_money(peer.get('market_median_amount'), cur)}",
                             UNUSUAL if mp >= 99 else INFO, "ev_peer", (mp - 95) / 2 if mp >= 99 else 0))

    pt = ev.get("ev_pass_through") or {}
    if pt:
        inflow = float((pt.get("inflow_24h_by_currency") or {}).get(cur, 0) or 0)
        r24, mins, last = pt.get("received_24h", 0), pt.get("minutes_since_last_received"), pt.get("last_received") or {}
        median = float((peer or {}).get("sender_median_amount") or 0)
        big = median and amount >= 10 * median
        if big and inflows is not None:
            largest = inflows.get("largest") or []
            later = {str(x.get("end")) for x in (ev.get("ev_flow_out") or {}).get("converging_end_points") or []} | \
                    {str(h["to"]) for x in (ev.get("ev_flow_out") or {}).get("examples") or [] for h in x.get("hops", [])}
            back = [x for x in largest if x["from"] in later]
            shown = ", ".join(f"{_money(x['amount'], cur)} from {x['from']} on {x['time'][5:10]}" for x in largest[:2])
            if back:
                rows.append(_row("Where the money came from", f"{back[0]['from']} paid the sender {_money(back[0]['amount'], cur)} on {back[0]['time'][5:10]} "
                                 f"and is also where the outgoing money rejoins", "possible round trip", UNUSUAL, "history", 5.0))
            elif inflows.get("total", 0) < 0.1 * amount:
                rows.append(_row("Where the money came from", f"the sender received {_money(inflows.get('total', 0), cur)} in all since Sep 1",
                                 f"this payment is {_money(amount, cur)}: source of funds not visible", UNUSUAL, "history",
                                 math.log10(amount / max(inflows.get("total", 0), 1))))
            else:
                rows.append(_row("Where the money came from", f"largest inflows: {shown}" if shown else "earlier inflows cover it",
                                 f"{_money(inflows.get('total', 0), cur)} received since Sep 1", INFO, "history"))
        elif big and inflow < 0.1 * amount:
            got = f"only {_money(inflow, cur)}" if inflow else f"no {cur}"
            rows.append(_row("Where the money came from", f"the sender received {got} in the 24 h before",
                             f"this payment is {_money(amount, cur)}; earlier inflows are not in the case", INFO, "ev_pass_through"))
        if r24 and inflow >= 0.5 * amount and mins is not None and mins <= 120:
            rows.append(_row("Money in, then straight out", f"{_money(inflow, cur)} received in the 24 h before, last one {mins} min before",
                             f"from {last.get('from')}", UNUSUAL, "ev_pass_through", 2.0))
        elif not r24:
            rows.append(_row("Money in, then straight out", "nothing received in the 24 h before", "", NORMAL, "ev_pass_through"))
        elif not big:
            rows.append(_row("Money in, then straight out", f"{_plural(r24, 'payment')} received in the 24 h before",
                             f"last {_money(last.get('amount'), last.get('currency', ''))}, {mins} min before", INFO, "ev_pass_through"))

    nc = ev.get("ev_new_counterparty") or {}
    new7, all_ = nc.get("sender_new_recipients_7d"), nc.get("sender_recipients_all")
    if new7 is not None:
        rows.append(_row("New recipients this week", (f"all {all_} of the sender's recipients are new in the last 7 days" if new7 == all_ and new7 > 1 else f"{new7} of the sender's {all_} recipients are new in the last 7 days"), "",
                         UNUSUAL if new7 >= 5 else NORMAL if new7 <= 1 else INFO, "ev_new_counterparty", new7 / 5 if new7 >= 5 else 0))
    pair = ev.get("ev_pair")
    if pair:
        n = (pair.get("sender_to_receiver") or {}).get("count", 0)
        back = (pair.get("receiver_to_sender") or {}).get("count", 0)
        rows.append(_row("Relationship between the two accounts", "first payment between them" if n == 0 else f"{_plural(n, 'earlier payment')} between them",
                         f"{_plural(back, 'payment')} the other way" if back else "", INFO if n == 0 else NORMAL, "ev_pair"))
    age = nc.get("sender_age_days")
    if age is not None:
        rows.append(_row("How long the sender has been active",
                         f"seen since the data starts ({age:.1f} days)" if age >= 11 else f"first seen {age:.1f} days before this payment",
                         "", UNUSUAL if age < 3 else INFO, "ev_new_counterparty", 1.0 if age < 3 else 0))

    sh = ev.get("ev_sender_history")
    if sh:
        sent = sh.get("sent") or {}
        formats = sent.get("formats") or {}
        total = sum(formats.values())
        if total:
            share = formats.get(fmt, 0) / total
            rows.append(_row(f"Sender's use of {fmt}", f"{formats.get(fmt, 0)} of {total} earlier payments were {fmt}", "",
                             UNUSUAL if share == 0 else NORMAL if share >= .5 else INFO, "ev_sender_history", 1.0 if share == 0 else 0))
        if sent.get("total") is not None:
            rows.append(_row("Sender's pace", f"{_plural(sent.get('last_24h', 0), 'payment')} in 24 h, {sent.get('last_7d', 0)} in 7 days",
                             f"{sent.get('total', 0)} since the data starts", UNUSUAL if sent.get("last_24h", 0) >= 10 else INFO,
                             "ev_sender_history", sent.get("last_24h", 0) / 10 if sent.get("last_24h", 0) >= 10 else 0))

    cyc = ev.get("ev_cycle")
    if cyc is not None:
        n = sum((cyc.get("cycles_by_length") or {}).values())
        rows.append(_row("Money returning to the sender (cycle)", f"closes {_plural(n, 'cycle')} in 7 days" if cyc.get("closes_cycle") else "no cycle",
                         "", UNUSUAL if cyc.get("closes_cycle") else NORMAL, "ev_cycle", 2.0 + n / 10 if cyc.get("closes_cycle") else 0))

    fi, fo = ev.get("ev_flow_in") or {}, ev.get("ev_flow_out") or {}
    conv_in, conv_out = fi.get("converging_origins") or [], fo.get("converging_end_points") or []
    if fi or fo:
        parts = ([f"{_plural(len(conv_in), 'source')} reach the receiver by several routes"] if conv_in else []) + \
                ([f"money reconverges at {_plural(len(conv_out), 'account')}"] if conv_out else [])
        rows.append(_row("Money split and rejoined", "; ".join(parts) or "no",
                         f"within 2 hops in 7 days: {fi.get('origins', 0)} sources, {fo.get('end_points', 0)} destinations",
                         UNUSUAL if conv_in or conv_out else NORMAL, "ev_flow_out" if conv_out else "ev_flow_in",
                         1.5 + (len(conv_in) + len(conv_out)) / 5 if conv_in or conv_out else 0))

    rh = ev.get("ev_receiver_history")
    if rh:
        rec = rh.get("received") or {}
        rows.append(_row("Receiver's incoming activity", f"{_plural(rec.get('total', 0), 'payment')} from {_plural(rec.get('distinct_senders', 0), 'sender')} since the data starts",
                         f"{_plural(rec.get('last_7d', 0), 'payment')} in the last 7 days", UNUSUAL if rec.get("distinct_senders", 0) >= 10 else INFO,
                         "ev_receiver_history", rec.get("distinct_senders", 0) / 10 if rec.get("distinct_senders", 0) >= 10 else 0))
    return rows


def _accounts(items: list[dict], key: str, k: int = 3) -> list[str]:
    return [str(x.get(key)) for x in items[:k] if x.get(key)]


def next_steps(case: CaseV3, verdict: str, inflows: Optional[dict] = None) -> list[dict[str, str]]:
    """Concrete actions for this case; each names accounts or amounts from the evidence."""
    ev, a = _ev(case), case.alert
    snd, rcv, cur, amount = a.get("from_account"), a.get("to_account"), a.get("payment_currency", ""), float(a.get("amount_paid") or 0)
    checks = {r["check"]: r for r in normal_vs_now(case, inflows)}
    steps: list[dict[str, str]] = []
    src = checks.get("Where the money came from")
    if src and src["usual"] == "possible round trip":
        steps.append({"step": f"Trace the round trip: {src['now']}", "evidence_id": "history"})
    elif src and src["status"] == UNUSUAL:
        steps.append({"step": f"Find the source of the {_money(amount, cur)}: {snd} {src['now'].removeprefix('the sender ')}", "evidence_id": "history"})
    cyc = ev.get("ev_cycle") or {}
    if cyc.get("closes_cycle"):
        hops = (cyc.get("examples") or [{}])[0].get("hops", [])
        path = " → ".join([hops[0]["from"]] + [h["to"] for h in hops]) if hops else ""
        steps.append({"step": f"Trace the cycle back to {snd}" + (f": {path}" if path else ""), "evidence_id": "ev_cycle"})
    nc = ev.get("ev_new_counterparty") or {}
    new7 = nc.get("sender_new_recipients_7d") or 0
    top = ((ev.get("ev_counterparties") or {}).get("sender_paid") or {}).get("top") or []
    if new7 >= 3 and top:
        shown = _accounts(top, "account")
        steps.append({"step": f"Review the {new7} accounts {snd} started paying this week (top {len(shown)}: {', '.join(shown)})",
                      "evidence_id": "ev_counterparties"})
    fo = (ev.get("ev_flow_out") or {}).get("converging_end_points") or []
    if fo:
        steps.append({"step": "Check where the money rejoins: " + ", ".join(_accounts(fo, "end")) + " receive it by several routes",
                      "evidence_id": "ev_flow_out"})
    fi = (ev.get("ev_flow_in") or {}).get("converging_origins") or []
    if fi:
        steps.append({"step": "Check the common sources: " + ", ".join(_accounts(fi, "origin")) + f" reach {rcv} by several routes",
                      "evidence_id": "ev_flow_in"})
    pt = ev.get("ev_pass_through") or {}
    if "Money in, then straight out" in checks and checks["Money in, then straight out"]["status"] == UNUSUAL:
        last = pt.get("last_received") or {}
        steps.append({"step": f"Check the money passed straight through: {last.get('from')} paid {snd} {_money(last.get('amount'), last.get('currency', ''))} "
                              f"{pt.get('minutes_since_last_received')} min before", "evidence_id": "ev_pass_through"})
    age = nc.get("sender_age_days")
    if age is not None and age < 3:
        steps.append({"step": f"Request KYC for {snd}: first seen {age:.1f} days before this payment", "evidence_id": "ev_new_counterparty"})
    if verdict == "SUPPORTED":
        steps.append({"step": f"If confirmed, escalate {snd} → {rcv} for SAR review with the cited evidence", "evidence_id": "ev_alert"})
    elif verdict == "INSUFFICIENT_EVIDENCE":
        steps.append({"step": f"Request more history for {snd} and {rcv} before deciding (the data covers only Sep 1 onward)",
                      "evidence_id": "ev_sender_history"})
    else:
        steps.append({"step": f"If the checks above are clean, close with the reason recorded; keep {snd} on watch for 7 days",
                      "evidence_id": "ev_alert"})
    return steps


def summary(case: CaseV3, report: Optional[dict], inflows: Optional[dict] = None) -> dict[str, Any]:
    a, d = case.alert, case.detector
    rows = normal_vs_now(case, inflows)
    unusual = sorted([r for r in rows if r["status"] == UNUSUAL], key=lambda r: -r["severity"])
    normal = [r for r in rows if r["status"] == NORMAL]
    rep = report or {}
    ver = (rep.get("verification") or {}).get("final_verdict") or (rep.get("assessment") or {}).get("verdict") or ""
    ass = rep.get("assessment") or {}
    lead = {"SUPPORTED": "Likely laundering", "NOT_SUPPORTED": "Lower priority", "INSUFFICIENT_EVIDENCE": "Needs more information"}.get(ver, "Not yet investigated")
    facts = "; ".join(r["now"] for r in unusual[:3])
    story = f"{lead}. " + (facts[:1].upper() + facts[1:] + "." if facts else "Nothing stands out against these accounts' own history.")
    return {
        "story": story,
        "what_happened": f"{a.get('from_account')} paid {_money(a.get('amount_paid'), a.get('payment_currency', ''))} to "
                         f"{a.get('to_account')} by {a.get('payment_format')} at {str(a.get('time')).replace('T', ' ')}.",
        "why_flagged": f"Detector score {d.score:.3f}, above the review threshold {d.threshold:.3f}. The score raises the alert; it is not proof.",
        "unusual": unusual, "normal": normal,
        "what_is_unusual": [f"{r['check']}: {r['now']}" for r in unusual] or ["Nothing stands out against this account's own history."],
        "investigator": f"Investigator: {lead.lower()}" + (f"; pattern guess {str(ass.get('pattern')).replace('_', ' ').lower()}, risk {str(ass.get('risk_level')).lower()}."
                                                           if ver == "SUPPORTED" else "."),
        "unusual_count": len(unusual), "checks": len(rows),
    }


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




def case_accounts(case: CaseV3, network: dict) -> list[dict[str, str]]:
    roles = {n["id"]: n["role"] for n in network["nodes"]}
    return [{"account": acc, "role": role, "role_text": ROLE_TEXT.get(role, role)} for acc, role in roles.items()]


def priority(verdict: Optional[str], risk: Optional[str], score: float) -> tuple:
    return (VERDICT_RANK.get(verdict or "", 3), RISK_RANK.get(risk or "", 4), -float(score))


def case_view(case: CaseV3, report: Optional[dict], inflows: Optional[dict] = None) -> dict[str, Any]:
    ver = ((report or {}).get("verification") or {}).get("final_verdict") or ((report or {}).get("assessment") or {}).get("verdict", "")
    net = case_network(case)
    return {"normal_vs_now": normal_vs_now(case, inflows), "next_steps": next_steps(case, ver, inflows), "summary": summary(case, report, inflows),
            "network": net, "accounts": case_accounts(case, net)}
