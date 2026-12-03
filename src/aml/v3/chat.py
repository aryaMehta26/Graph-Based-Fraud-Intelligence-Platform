"""Ask about this case: grounded questions and answers for the analyst.

The fine-tuned adapter only writes reports, so questions go to the base Llama 3.1 8B Instruct served by the
same vLLM server (model name "base"). The model sees the case evidence, the investigator report and the
code-computed normal-vs-now checks, and must answer only from them, citing evidence ids in brackets.
Every answer is checked: cited ids must exist in the case, and numbers must appear in the case or report.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from .schemas import CaseV3
from .verifier import _numeric_leaves, claim_numbers, grounded

CHAT_PROMPT_VERSION = "case-chat-v2"

SYSTEM = """You help an anti-money-laundering analyst understand one alert. Below are key facts, checks of this payment against the accounts' normal behaviour, the investigator's report, and the full case evidence.

Rules:
1. Answer only from the material below. If it does not contain the answer, say so and name the data that would answer it.
2. End every sentence that states a fact with the evidence id in square brackets, for example [ev_peer]. Only use ids that appear in the material.
3. Copy numbers and account ids exactly. Do not estimate or calculate new figures.
4. FAN_OUT, FAN_IN, CYCLE, STACK, SCATTER_GATHER, GATHER_SCATTER and BIPARTITE are laundering typologies, never signs of normal activity.
5. The detector score raised the alert; it is not proof. The analyst decides: say what the evidence points to and what to check next, never close or file the case yourself.
6. Be brief: at most 5 sentences or 5 short bullet points. Name accounts by their id.

7. When asked which or who, list the account ids from KEY FACTS.
8. Checks marked "unusual" in NORMAL VS NOW are unusual; never describe them as normal. To cite the investigator's report itself, use [report]; for facts from the account history (checks marked [history]), use [history].

Example of the expected style (made-up numbers, for format only):
Q: Who did the sender pay this week?
A: The sender paid 3 accounts: 80AAAA111 (1 payment, 120.00 US Dollar), 80BBBB222 (2 payments, last 75.50 US Dollar) and 80CCCC333 (1 payment, 300.00 US Dollar) [ev_counterparties]. All three are new this week [ev_new_counterparty]. Next, check whether any of them pays the money onward."""

ACCOUNT_ID = re.compile(r"\b[0-9A-F]{9}\b")
CITE = re.compile(r"\[(ev_[a-z0-9_]+|report|history)\]")
LOOSE = re.compile(r"[\(\[]\s*((?:ev_[a-z0-9_]+|history|report)(?:\s*,\s*(?:ev_[a-z0-9_]+|history|report))*)\s*[\)\]]")


def _normalise(answer: str) -> str:
    """'(ev_a)', '[ev_a, ev_b]' -> '[ev_a] [ev_b]'"""
    return LOOSE.sub(lambda m: " ".join(f"[{x.strip()}]" for x in m.group(1).split(",")), answer)


def _key_facts(case: CaseV3) -> list[str]:
    ev = {e.id: (e.data or {}) for e in case.evidence}
    a = case.alert
    out = [f"Alert: {a.get('from_account')} paid {a.get('amount_paid')} {a.get('payment_currency')} to {a.get('to_account')} "
           f"by {a.get('payment_format')} at {a.get('time')} [ev_alert]"]
    sent: dict[str, list] = {}
    for t in (ev.get("ev_sender_history") or {}).get("recent_transactions") or []:
        if t.get("direction") == "sent":
            sent.setdefault(t["counterparty"], []).append(t)
    for x in ((ev.get("ev_counterparties") or {}).get("sender_paid") or {}).get("top") or []:
        l = x.get("last") or {}
        sent.setdefault(x.get("account"), []).append({"amount": l.get("amount"), "currency": l.get("currency"), "time": l.get("time")})
    if sent:
        n7 = ((ev.get("ev_counterparties") or {}).get("sender_paid") or {}).get("distinct_7d")
        out.append(f"Accounts the sender paid before the alert ({len(sent)} listed" + (f"; {n7} distinct in the last 7 days" if n7 is not None else "")
                   + "): " + "; ".join(f"{acc} (last {ts[-1].get('amount')} {ts[-1].get('currency')} on {ts[-1].get('time')})"
                                      for acc, ts in sent.items()) + " [ev_counterparties] [ev_sender_history]")
    got: dict[str, dict] = {}
    for t in (ev.get("ev_receiver_history") or {}).get("recent_transactions") or []:
        if t.get("direction") == "received":
            got[t["counterparty"]] = t
    for x in ((ev.get("ev_counterparties") or {}).get("receiver_paid_by") or {}).get("top") or []:
        got.setdefault(x.get("account"), x.get("last") or {})
    if got:
        out.append("Accounts that paid the receiver before the alert: " + "; ".join(
            f"{acc} (last {t.get('amount')} {t.get('currency')} on {t.get('time')})" for acc, t in list(got.items())[:8])
                   + " [ev_counterparties] [ev_receiver_history]")
    cyc = ev.get("ev_cycle") or {}
    if cyc.get("closes_cycle"):
        hops = (cyc.get("examples") or [{}])[0].get("hops", [])
        out.append("Example cycle: " + " -> ".join([hops[0]["from"]] + [h["to"] for h in hops]) + " [ev_cycle]" if hops else "Closes a cycle [ev_cycle]")
    return out


def _context(case: CaseV3, report: Optional[dict], checks: list[dict]) -> str:
    facts = "\n".join("- " + f for f in _key_facts(case))
    table = "\n".join(f"- {c['check']}: now {c['now']}; usual/context {c['usual'] or 'n/a'}; {c['status']} [{c['evidence_id']}]" for c in checks)
    model_input = case.model_input()
    model_input.pop("typology_knowledge", None)  # long; the patterns are named in rule 4
    rep = {k: report.get(k) for k in ("assessment", "supporting", "contradicting", "missing", "recommended_actions")} if report else None
    if report and report.get("verification"):
        rep["final_verdict"] = report["verification"].get("final_verdict")
    return ("KEY FACTS\n" + facts + "\n\nNORMAL VS NOW (computed by code)\n" + table
            + "\n\nINVESTIGATOR REPORT\n" + json.dumps(rep, separators=(",", ":"))
            + "\n\nFULL CASE EVIDENCE\n" + json.dumps(model_input, separators=(",", ":"), default=str))


def messages(case: CaseV3, report: Optional[dict], checks: list[dict], question: str,
             history: Optional[list[dict]] = None) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM + "\n\n" + _context(case, report, checks)}]
    for turn in (history or [])[-6:]:  # last three exchanges
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            msgs.append({"role": turn["role"], "content": str(turn["content"])[:2000]})
    msgs.append({"role": "user", "content": question.strip()[:1000] + "\n(Answer from the case material above; cite evidence ids.)"})
    return msgs


def check_answer(case: CaseV3, report: Optional[dict], checks: list[dict], answer: str) -> dict[str, Any]:
    ids = case.evidence_ids() | {"report", "history"}
    cited = list(dict.fromkeys(CITE.findall(answer)))
    values: list[float] = []
    strings: set = set()
    _numeric_leaves(case.model_input(), values, strings)
    _numeric_leaves(report or {}, values, strings)
    _numeric_leaves(checks, values, strings)
    for c in checks:  # numbers written inside the code-computed check texts (e.g. account history amounts)
        for n in claim_numbers(f"{c.get('now', '')} {c.get('usual', '')}")[0]:
            try:
                values.append(float(n.rstrip("%")))
            except ValueError:
                pass
    nums, _ = claim_numbers(answer)
    known = strings | {str(case.alert.get("from_account")), str(case.alert.get("to_account"))}
    return {"cited": [c for c in cited if c in ids], "invalid_citations": [c for c in cited if c not in ids], "uncited": not cited,
            "unknown_accounts": [a for a in dict.fromkeys(ACCOUNT_ID.findall(answer)) if a not in known],
            "ungrounded_numbers": [n for n in nums if n not in strings and not grounded(n, values)]}  # all-digit account ids are strings


def ask(generate, case: CaseV3, report: Optional[dict], checks: list[dict], question: str,
        history: Optional[list[dict]] = None) -> dict[str, Any]:
    """generate(messages) -> text. Returns the answer and its checks."""
    answer = _normalise(str(generate(messages(case, report, checks, question, history))).strip())
    return {"answer": answer, "checks": check_answer(case, report, checks, answer), "prompt_version": CHAT_PROMPT_VERSION}


def local_ask(case: CaseV3, report: Optional[dict], checks: list[dict], question: str,
              history: Optional[list[dict]] = None) -> dict[str, Any]:
    """Answer a case question without a remote model.

    This is deliberately a small, deterministic fallback for local demos.  It uses the same
    point-in-time checks and report that are sent to the hosted chat model, and it still runs
    through the citation/number verifier.  That means the Ask tab remains useful when Modal is
    stopped instead of showing an environment error or pretending that a model answered.
    """
    del history  # the local answer is grounded in the current case, not prior unverified prose
    q = question.lower()
    alert = case.alert
    sender = str(alert.get("from_account", "the sender"))
    receiver = str(alert.get("to_account", "the receiver"))
    amount = alert.get("amount_paid")
    currency = str(alert.get("payment_currency", ""))
    payment_format = str(alert.get("payment_format", ""))
    when = str(alert.get("time", "")).replace("T", " ")
    report = report or {}
    assessment = report.get("assessment") or {}
    verdict = (report.get("verification") or {}).get("final_verdict") or assessment.get("verdict", "INSUFFICIENT_EVIDENCE")
    pattern = str(assessment.get("pattern", "UNKNOWN")).replace("_", " ")
    unusual = [row for row in checks if row.get("status") == "unusual"]
    normal = [row for row in checks if row.get("status") == "normal"]

    opening = (f"Account {sender} sent {amount} {currency} to {receiver} through {payment_format} "
               f"at {when}. [ev_alert]")
    reasons = unusual[:3]
    reason_text = "; ".join(f"{r.get('check')}: {r.get('now')}" for r in reasons)
    reason_cites = " ".join(f"[{r.get('evidence_id')}]" for r in reasons if r.get("evidence_id"))
    if reason_text:
        why = f"The strongest differences from the available baseline are {reason_text}. {reason_cites}".strip()
    else:
        why = "The available checks did not identify a clearly unusual change from the recorded baseline. [history]"

    if any(word in q for word in ("why", "flag", "suspicious", "concerning")):
        answer = f"{opening} {why} The evidence is consistent with a {pattern} pattern, and the investigator's verdict is {verdict.replace('_', ' ').lower()}. [report]"
    elif any(word in q for word in ("normal", "changed", "usual", "different")):
        if normal:
            normal_text = "; ".join(f"{r.get('check')}: {r.get('now')}" for r in normal[:3])
            normal_cites = " ".join(f"[{r.get('evidence_id')}]" for r in normal[:3] if r.get("evidence_id"))
            answer = f"{opening} The recorded activity that looks normal is {normal_text}. {normal_cites} The remaining differences are {reason_text or 'not established by the available history'}. {reason_cites or '[history]'}"
        else:
            answer = f"{opening} There is not enough recorded pre-alert history to describe a reliable normal pattern for this question. [history]"
    elif any(word in q for word in ("next", "action", "prevent", "stop", "do")):
        actions = [str(item) for item in report.get("recommended_actions", [])[:3]]
        action_text = "; ".join(actions) if actions else "review the sender, receiver, and connected accounts before closing the alert"
        answer = f"{opening} Recommended next steps are: {action_text}. [report] The alert should remain a review item until those checks are complete. [report]"
    elif any(word in q for word in ("account", "sender", "receiver", "who", "paid")):
        facts = [line for line in _key_facts(case) if "Accounts" in line or "Account" in line]
        answer = f"{opening} " + (f"The case history shows: {facts[0]}" if facts else "The case identifies the sender and receiver above, but does not include a fuller account-history list for this question.")
    else:
        answer = f"{opening} {why} The current investigator assessment is {verdict.replace('_', ' ').lower()} with a {pattern} pattern hypothesis. [report]"

    answer = _normalise(answer.strip())
    return {"answer": answer, "checks": check_answer(case, report, checks, answer),
            "prompt_version": "case-chat-local-v1", "mode": "local"}
