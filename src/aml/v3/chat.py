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
