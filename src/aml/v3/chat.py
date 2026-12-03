"""Ask about this case: grounded questions and answers for the analyst.

The fine-tuned adapter only writes reports, so questions go to the base Llama 3.1 8B Instruct served by the
same vLLM server (model name "base"). Code turns the case into numbered facts, each tied to its evidence id, and
picks the facts a question needs and the finding that answers it. The model writes the answer and one sentence per
fact, so nothing is left out or added; code adds the citation and checks each sentence against its own fact. A failed sentence is retried once and
then replaced by the fact's own words. Questions code cannot route are answered freely from the whole case, with the
same checks, and are less reliable.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from .schemas import CaseV3
from .verifier import _numeric_leaves, claim_numbers, grounded

CHAT_PROMPT_VERSION = "case-chat-v3"

SYSTEM = """You help an anti-money-laundering analyst. You get a question, the finding that answers it, and numbered facts. Write the direct answer from the finding, then one clear, natural sentence for each fact, so that together they explain the answer.

Rules:
1. Answer as JSON with the key "answer" and one key per fact, for example {"answer": "...", "F1": "...", "F2": "..."}. "answer" says only what the finding says, in one or two sentences that reply to the question, without repeating itself or naming accounts and amounts that are only in the facts. Stay close to the fact's own wording. Each sentence says only what its own fact says: nothing from other facts, no reasons, intentions or conclusions of your own.
2. Keep every number, amount, currency, date and account id of the fact exactly as written, and keep who paid whom.
3. A fact marked UNUSUAL is unusual, NORMAL is normal. Never swap them.
4. Do not write fact numbers or evidence ids in the sentence.
5. A fact that is an instruction (Trace, Check, Review, Request, Find, If confirmed) stays an instruction in almost the same words."""

_ASK_EXAMPLE = ("""QUESTION
Why did the detector flag 80AAAA111's payment?

FINDING
XGBoost scored this payment 0.912, above the review threshold 0.773. 2 of 10 checks against normal behaviour are also unusual.

FACTS
F1: Detector reasons that raised the score: paid by Wire; receiver paid the sender 3 times before (money flowing back)
F2: UNUSUAL. This payment is 6,000.00 Euro, about 12× the sender's median (median 500.00 Euro over 8 payments)
F3: UNUSUAL. This payment closes 2 cycles in 7 days, so money returns to the sender""",
    json.dumps({"answer": "The detector flagged it because XGBoost scored the payment 0.912, above the review threshold 0.773, and 2 of 10 checks against normal behaviour are also unusual.",
                "F1": "The score was raised mainly because the payment was made by Wire and the receiver had paid the sender 3 times before, so money was already flowing back.",
                "F2": "The 6,000.00 Euro is about 12× the sender's median, which is 500.00 Euro over 8 payments.",
                "F3": "The payment also closes 2 cycles in 7 days, which means money returns to the sender."}, ensure_ascii=False))

OPEN_SYSTEM = """You help an anti-money-laundering analyst. Answer the question from the numbered facts only, as JSON: {"sentences": [{"text": ..., "facts": ["F1", ...]}]}.

Rules:
1. At most 4 short sentences; the first one answers the question directly. Do not repeat yourself or add background that was not asked for.
2. "facts" lists the facts that sentence uses. Say only what those facts say, and keep who paid whom. Copy numbers, dates and account ids exactly. Do not calculate.
3. If the question assumes something the facts contradict, say that the assumption is wrong and what the facts show; never repeat it as true. If the facts do not answer the question, say so in one sentence, name the data that would, and stop.
4. Facts marked UNUSUAL are unusual and facts marked NORMAL are normal. The analyst decides; never close or file the case.
5. Do not write fact numbers or evidence ids inside "text"."""

ACCOUNT_ID = re.compile(r"\b[0-9A-F]{9}\b")
CITE = re.compile(r"\[(ev_[a-z0-9_]+|report|history)\]")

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
    sent = {acc: sorted(ts, key=lambda t: str(t.get("time"))) for acc, ts in sent.items()}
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


@dataclass
class Fact:
    text: str
    ids: list[str]
    kind: str = "info"  # unusual | normal | info


_BAD_NORMAL = re.compile(r"\b(?:is|are|was|looks?|appears?|seems?|remains?)\s+(?:quite\s+|fairly\s+)?(?:normal|typical|usual|expected|not unusual)\b", re.I)
_BAD_UNUSUAL = re.compile(r"\b(?:is|are|was|looks?|appears?|seems?|remains?)\s+(?:quite\s+|highly\s+|very\s+)?(?:unusual|suspicious|abnormal)\b", re.I)


_PAIR_WORDS = r"how many|how much|how often|\bever\b|past|earlier|previous|before|history|times|dealt|transact|between"


def pair_accounts(q: str) -> list[str]:
    """The accounts named in a question about payments between two accounts; with one named, the other side is the sender or receiver."""
    named = list(dict.fromkeys(ACCOUNT_ID.findall(q.upper())))
    if not re.search(_PAIR_WORDS, q, re.I):
        return []
    if len(named) == 2:
        return named
    side = re.search(r"\b(sender|receiver)\b", q, re.I)
    return named + [side.group(1).lower()] if len(named) == 1 and side else []


def _topic(q: str) -> str:
    """The kind of question, so code can pick the facts it needs. 'open' gets everything."""
    q = q.lower()
    if ACCOUNT_ID.search(q.upper()) and re.search(r"about account|about [0-9a-f]{9}|role", q):
        return "account"
    if pair_accounts(q):
        return "pair"
    for topic, pattern in (("first", r"inspect first|look at first|which (connected )?account should"),
                           ("pair", r"sen[dt] back|paid back|pay back|between (the )?(two|them|these|those|both|sender|receiver)|(these|those|both|the) two accounts|both accounts|each other|relationship|receiver.*(pay|paid|sen[dt]).*(the )?sender"),
                           ("paid", r"(who|which accounts?|what accounts?).*(pay|paid|sent|send)"),
                           ("next", r"do next|next step|what should i do|how (do|should) i (investigate|proceed)"),
                           ("evidence", r"support|contradict|for and against"),
                           ("missing", r"missing|don.t we know|unknown"),
                           ("normal", r"looks? normal|reduce the concern|what is normal"),
                           ("changed", r"changed|different from|differs?|what is unusual|stands? out"),
                           ("why", r"why.*(flag|alert|raised|suspicious|detect)|what triggered"),
                           ("parties", r"know about the sender|about the (sender|receiver)")):
        if re.search(pattern, q):
            return topic
    return "open"


def _connected(case: CaseV3) -> Optional[tuple[str, list[Fact]]]:
    """The account next to the sender and receiver that the evidence points to most, with one fact per reason."""
    ev = {e.id: (e.data or {}) for e in case.evidence}
    ends = {str(case.alert.get("from_account")), str(case.alert.get("to_account"))}
    found: dict[str, list[tuple[int, str, str]]] = {}

    def add(acc: Any, weight: int, why: str, eid: str) -> None:
        if acc and str(acc) not in ends and all(w[1] != why for w in found.get(str(acc), [])):
            found.setdefault(str(acc), []).append((weight, why, eid))

    pt = ev.get("ev_pass_through") or {}
    last = pt.get("last_received") or {}
    if pt.get("minutes_since_last_received") is not None and pt["minutes_since_last_received"] <= 120:
        add(last.get("from"), 3, f"it paid the sender {float(last.get('amount') or 0):,.2f} {last.get('currency')} {pt['minutes_since_last_received']} min before this payment", "ev_pass_through")
    cyc = ev.get("ev_cycle") or {}
    if cyc.get("closes_cycle"):
        paths = [x.get("hops") or [] for x in cyc.get("examples") or []]
        on = {}
        for hops in paths:
            for acc in {str(h[k]) for h in hops for k in ("from", "to")}:
                on[acc] = on.get(acc, 0) + 1
        for acc, n in on.items():
            add(acc, 2 + n, f"it is on {n} of the {_n(len(paths), 'path')} in the evidence that return{'s' if len(paths) == 1 else ''} money to the sender", "ev_cycle")
        last_hops = {h[-1].get("tx_id"): h[-1] for h in paths if h}
        for h in last_hops.values():
            add(h.get("from"), 2, f"it paid the sender {float(h.get('amount') or 0):,.2f} {h.get('currency')} on {str(h.get('time')).replace('T', ' ')[:16]}, the last step of such a path", "ev_cycle")
    for x in (ev.get("ev_flow_out") or {}).get("converging_end_points") or []:
        add(x.get("end"), 2, "it receives money the sender paid out by several routes", "ev_flow_out")
    for x in (ev.get("ev_flow_in") or {}).get("converging_origins") or []:
        add(x.get("origin"), 2, "it sends money that reaches the receiver by several routes", "ev_flow_in")
    for x in ((ev.get("ev_counterparties") or {}).get("sender_paid") or {}).get("top") or []:
        add(x.get("account"), 1, f"the sender paid {x.get('account')} {x.get('payments')} time{'' if x.get('payments') == 1 else 's'} before", "ev_counterparties")
    if not found:
        return None
    acc, why = max(found.items(), key=lambda kv: sum(w[0] for w in kv[1]))
    return acc, [Fact(w[1].replace("it ", f"{acc} ", 1), [w[2]]) for w in why]


def _check_fact(c: dict) -> Fact:
    """One check of the normal-vs-now table as a full sentence that says who did what."""
    name, now, usual = c["check"], str(c["now"]), str(c["usual"] or "")
    label = {"unusual": "UNUSUAL. ", "normal": "NORMAL. "}.get(c["status"], "")
    tail = f" ({usual})" if usual else ""
    if name == "Amount vs this sender's usual":
        median = now.replace("the median", "the sender's median")
        text = f"This payment is {median}{tail}"
    elif name == "Money in, then straight out" and usual.startswith("from "):
        text = f"The sender had {now}, that last one {usual}, and then made this payment"
    elif name == "Money in, then straight out" and now.startswith("nothing"):
        text = "The sender received nothing in the 24 h before this payment, so this is not money in and straight out"
    elif name == "Relationship between the two accounts":
        text = f"The sender had paid the receiver before: {now}" if "earlier" in now else "This is the first payment from the sender to the receiver"
        text += f", and the receiver made {usual}" if usual else ""
    elif name == "Sender's pace":
        text = f"The sender made {now}{', ' + usual if usual else ''}"
    elif name == "Money returning to the sender (cycle)":
        text = f"This payment {now}, so money returns to the sender" if now.startswith("closes") else "This payment closes no cycle: no money returns to the sender"
    elif name == "Money split and rejoined":
        text = f"Money was not split and rejoined{tail}" if now == "no" else f"Money was split and rejoined: {now}{tail}"
    elif name == "Receiver's incoming activity":
        text = f"The receiver got {now}, {usual} of them"
    elif name == "Where the money came from":
        text = f"Source of the money: {now}{tail}"
    elif name == "New recipients this week":
        text = now[:1].upper() + now[1:]
    else:
        text = f"{name}: {now}{tail}"
    return Fact(label + text, [c["evidence_id"]], c["status"])


def _n(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _paid_facts(case: CaseV3, receiver: bool) -> list[Fact]:
    """One fact per account the sender paid (or that paid the receiver) before the alert, newest first."""
    ev = {e.id: (e.data or {}) for e in case.evidence}
    who, hist = ("receiver_paid_by", "ev_receiver_history") if receiver else ("sender_paid", "ev_sender_history")
    last: dict[str, dict] = {}
    count: dict[str, int] = {}
    ids: dict[str, str] = {}
    rows = [(x.get("account"), x.get("last") or {}, "ev_counterparties") for x in ((ev.get("ev_counterparties") or {}).get(who) or {}).get("top") or []]
    count = {x["account"]: x["payments"] for x in ((ev.get("ev_counterparties") or {}).get(who) or {}).get("top") or [] if x.get("payments")}
    rows += [(t["counterparty"], t, hist) for t in (ev.get(hist) or {}).get("recent_transactions") or [] if t.get("direction") == ("received" if receiver else "sent")]
    for acc, t, eid in rows:
        if acc and t.get("time") and str(t["time"]) > str((last.get(acc) or {}).get("time", "")):
            last[acc], ids[acc] = t, eid
    end = str(case.alert.get("to_account") if receiver else case.alert.get("from_account"))
    out = []
    for acc, t in sorted(last.items(), key=lambda kv: str(kv[1]["time"]), reverse=True)[:8]:
        money = f"{float(t.get('amount') or 0):,.2f} {t.get('currency')} on {str(t['time']).replace('T', ' ')[:16]}"
        times = f", {_n(count[acc], 'payment')} in all" if acc in count else ""
        out.append(Fact(f"{acc} paid {end}{times}, the latest {money}" if receiver else f"{end} paid {acc}{times}, the latest {money}",
                        list(dict.fromkeys([ids[acc]] + (["ev_counterparties"] if acc in count else [])))))
    return out


def _pair_facts(case: CaseV3) -> list[Fact]:
    data = next((e.data for e in case.evidence if e.id == "ev_pair"), None) or {}
    out = []
    for side in ("receiver_to_sender", "sender_to_receiver"):
        for t in ((data.get(side) or {}).get("recent") or [])[:2]:
            out.append(Fact(f"{t['from']} paid {t['to']} {float(t['amount']):,.2f} {t['currency']} by {t['format']} on {str(t['time']).replace('T', ' ')[:16]}", ["ev_pair"]))
    return out


def _pair_lead(case: CaseV3) -> Fact:
    data = next((e.data for e in case.evidence if e.id == "ev_pair"), None) or {}
    out, back = (data.get("sender_to_receiver") or {}).get("count", 0), (data.get("receiver_to_sender") or {}).get("count", 0)
    shown = len(_pair_facts(case))
    return Fact(f"Before this alert the sender {case.alert.get('from_account')} paid the receiver {case.alert.get('to_account')} {_n(out, 'time')}, and the receiver paid the sender back {_n(back, 'time')}."
                + (" Some of those payments are listed below." if out + back > min(shown, MAX_POINTS) else ""), ["ev_pair"])


def facts_for(case: CaseV3, report: Optional[dict], checks: list[dict], question: str, steps: Optional[list[dict]] = None,
              extra: Optional[list[Fact]] = None) -> tuple[Optional[Fact], list[Fact]]:
    """The direct answer and the facts behind it. The direct answer is None for a question code cannot route; then the
    facts are the whole case. report is None until an investigator report exists, so an answer cannot reveal one that
    has not been run."""
    topic, a, d = _topic(question), case.alert, case.detector
    snd, rcv = str(a.get("from_account")), str(a.get("to_account"))
    unusual = [_check_fact(c) for c in sorted((c for c in checks if c["status"] == "unusual"), key=lambda c: -c.get("severity", 0))]
    normal = [_check_fact(c) for c in checks if c["status"] == "normal"]
    info = [_check_fact(c) for c in checks if c["status"] == "info"]
    ids = lambda fs: list(dict.fromkeys(i for f in fs for i in f.ids))
    alert = Fact(f"{snd} (the sender) paid {float(a.get('amount_paid') or 0):,.2f} {a.get('payment_currency')} to {rcv} (the receiver) by "
                 f"{a.get('payment_format')} on {str(a.get('time')).replace('T', ' ')[:16]}", ["ev_alert"])
    up = [w.plain for w in case.detector_explanation if w.shap >= 0]
    down = [w.plain for w in case.detector_explanation if w.shap < 0]
    detector = ([Fact("Detector reasons that raised the score: " + "; ".join(up[:5]), ["report"])] if up else []) + \
               ([Fact("Detector reasons that lowered the score: " + "; ".join(down[:3]), ["report"])] if down else [])
    score = f"XGBoost scored this payment {d.score:.3f}, above the review threshold {d.threshold:.3f}."
    ass = (report or {}).get("assessment") or {}
    ver = ((report or {}).get("verification") or {}).get("final_verdict") or ass.get("verdict")
    words = {"SUPPORTED": "likely laundering", "NOT_SUPPORTED": "lower priority", "INSUFFICIENT_EVIDENCE": "needs more information"}.get(str(ver), "")
    verdict = f" The investigator report says: {words}." if words else ""

    if topic == "why":
        tail = f" {len(unusual)} of {len(checks)} checks against normal behaviour are also unusual." if unusual else " None of the checks against normal behaviour is unusual."
        return Fact(score + tail + verdict, ["report"]), detector + unusual
    if topic == "changed":
        return Fact(f"{len(unusual)} of {len(checks)} checks are unusual for this payment." if unusual else "None of the checks is unusual for this payment.", ids(unusual) or ["report"]), unusual or normal
    if topic == "normal":
        if not normal:
            return Fact(f"None of the {len(checks)} checks clearly looks normal, and {len(unusual)} are unusual.", ids(unusual) or ["report"]), unusual
        lead = (f"{len(normal)} of {len(checks)} checks look{'s' if len(normal) == 1 else ''} normal, but that does not clear the payment: {_n(len(unusual), 'other check')} {'is' if len(unusual) == 1 else 'are'} unusual." if unusual
                else f"{len(normal)} of {len(checks)} checks look normal and none is unusual, which lowers the concern.")
        return Fact(lead, ids(normal + unusual)), normal + unusual
    if topic == "evidence":
        return Fact(f"{_n(len(unusual), 'unusual check')} support{'s' if len(unusual) == 1 else ''} the alert and {_n(len(normal), 'normal check')} count{'s' if len(normal) == 1 else ''} against it.{verdict}",
                    (["report"] if verdict else []) + ids(unusual + normal) or ["report"]), unusual + normal
    if topic == "first":
        found = _connected(case)
        if found:
            return Fact(f"Inspect {found[0]} first: apart from the sender and receiver, the evidence points to it most.", ids(found[1])), found[1]
        return Fact(f"The evidence names no other account that stands out, so start with the receiver {rcv}.", ["ev_alert"]), [alert]
    if topic == "paid":
        receiver = bool(re.search(r"paid (the )?receiver|receiver (was )?(get|got|receive)|paid " + rcv.lower(), question.lower()))
        fs = _paid_facts(case, receiver)
        data = ((next((e.data for e in case.evidence if e.id == "ev_counterparties"), None) or {}).get("receiver_paid_by" if receiver else "sender_paid") or {})
        total = data.get("distinct_all")
        verb = f"accounts paid the receiver {rcv}" if receiver else f"accounts were paid by the sender {snd}"
        if fs:
            extra_note = "" if max(total or 0, len(fs)) <= MAX_POINTS else f"; the most recent are below"
            return Fact(f"{max(total or 0, len(fs))} {verb} before this alert{extra_note}.", ["ev_counterparties"]), fs
        return Fact(f"The case evidence lists no accounts that {'paid the receiver' if receiver else 'the sender paid'} before this alert.", ["ev_counterparties"]), []
    if topic == "pair":
        return (extra[0], extra[1:]) if extra else (_pair_lead(case), _pair_facts(case))
    if topic == "next" and steps:
        return Fact("Take the steps listed below in order; after that, record your decision.", ids([Fact("", [s["evidence_id"]]) for s in steps])), [Fact(s["step"], [s["evidence_id"]]) for s in steps]
    if topic == "missing":
        fs = [Fact(_PLAIN_ID.sub(lambda x: _PLAIN.get(x.group(0), "the evidence"), str(m)), ["report"]) for m in (report or {}).get("missing") or []]
        return Fact("The case holds payments only. It has no customer identity, business purpose or KYC records, and nothing from before September.", ["history"]), fs
    if topic == "parties":
        mine = [f for f in unusual + info + normal if re.search(r"sender|receiver", f.text, re.I)]
        return Fact(alert.text + ".", ["ev_alert"]), mine[:8]
    if topic == "account" and extra:
        named = ACCOUNT_ID.findall(question.upper())
        if snd in named:
            lead = f" {len(unusual)} of {len(checks)} checks on this payment are unusual, so its activity does not look normal." if unusual else " No check on this payment is unusual."
            return Fact(extra[0].text + "." + lead, extra[0].ids + ids(unusual)), extra[1:] + unusual
        return Fact(extra[0].text + ". The checks compare this payment with the sender's and receiver's behaviour, so they do not say whether this account's other activity is normal."
                    if rcv not in named else extra[0].text + ".", extra[0].ids),\
            extra[1:] + ([f for f in unusual + info if "Receiver" in f.text] if rcv in named else [])
    everything = [alert, Fact(score, ["report"])] + detector + unusual + normal + info + _paid_facts(case, False) + _paid_facts(case, True)
    everything += [_pair_lead(case)] + _pair_facts(case)
    everything += [Fact("Next step: " + s["step"], [s["evidence_id"]]) for s in steps or []] + list(extra or [])
    if words:
        everything.append(Fact(f"The investigator report's verdict is {words}", ["report"]))
    everything += [Fact(f"Evidence {e.id} ({e.kind.replace('_', ' ')}): " + json.dumps(e.data, separators=(",", ":"), default=str), [e.id]) for e in case.evidence if e.data]
    return None, everything


def _allowed(facts: list[Fact], case: CaseV3) -> tuple[list[float], set]:
    """Numbers and strings a sentence may use: its facts' own text. The alert's amount and accounts can be named anywhere."""
    values: list[float] = []
    strings: set = set()
    for f in facts:
        for n in claim_numbers(f.text)[0]:
            try:
                values.append(float(n.rstrip("%")))
            except ValueError:
                pass
        strings.update(ACCOUNT_ID.findall(f.text))
    _numeric_leaves(case.alert, values, strings)
    return values, strings


def sentence_problems(case: CaseV3, facts: list[Fact], text: str) -> list[str]:
    out = []
    values, strings = _allowed(facts, case)
    wrong = [n for n in claim_numbers(text)[0] if n not in strings and not grounded(n, values)] + [x for x in ACCOUNT_ID.findall(text) if x not in strings]
    if wrong:
        out.append(f"uses {', '.join(dict.fromkeys(wrong))}, which its fact does not contain")
    if re.search(r"\bF\d+\b|\bev_[a-z]", text):
        out.append("names a fact number or evidence id in the text")
    w = re.findall(r"[\w,.]+", text.lower())
    runs = [" ".join(w[i:i + 3]) for i in range(len(w) - 2)]
    if any(runs.count(x) >= 4 for x in set(runs)):
        out.append("repeats itself")
    kinds = {f.kind for f in facts}
    if "unusual" in kinds and "normal" not in kinds and _BAD_NORMAL.search(text):
        out.append("calls an unusual check normal")
    if "normal" in kinds and "unusual" not in kinds and _BAD_UNUSUAL.search(text):
        out.append("calls a normal check unusual")
    return out


def _left_out(fact: Fact, text: str) -> list[str]:
    words = "zero one two three four five six seven eight nine ten".split()
    text = re.sub(r"\bonce\b", "1", re.sub(r"\btwice\b", "2", text, flags=re.I), flags=re.I)
    digits = re.sub(r"\b(" + "|".join(words) + r")\b", lambda m: str(words.index(m.group(1).lower())), text, flags=re.I)
    have = set(claim_numbers(digits)[0]) | set(claim_numbers(text)[0])
    return [n for n in dict.fromkeys(claim_numbers(fact.text)[0]) if n not in have] + [x for x in dict.fromkeys(ACCOUNT_ID.findall(fact.text)) if x not in text]


_NEGATION = re.compile(r"\b(?:no|not|none|never|nothing|without|0|zero|lacks?|lacking|missing|absent)\b|n't", re.I)
_VERDICTS = ("likely laundering", "lower priority", "needs more information")


def _meaning_lost(fact: Fact, text: str) -> list[str]:
    """Wording that changes the meaning without changing a number: a dropped 'not', or another verdict."""
    out = [] if not _NEGATION.search(fact.text) or _NEGATION.search(text) else ["drops the 'no' or 'not' of its fact"]
    return out + [f"does not say '{v}'" for v in _VERDICTS if v in fact.text and v not in text.lower()]


_PLAIN_ID = re.compile(r"\bev_[a-z_]+")
_PLAIN = {"ev_flow_in": "money flowing in", "ev_flow_out": "money flowing out", "ev_cycle": "cycles back to the sender"}


def _own_words(f: Fact) -> str:
    t = f.text.removeprefix("UNUSUAL. ").removeprefix("NORMAL. ")
    return t[:1].upper() + t[1:] + ("" if t.endswith(".") else ".")


def _cited(text: str, ids: list[str]) -> str:
    return text.strip() + "".join(f" [{i}]" for i in ids)


def plain_answer(lead: Optional[Fact], facts: list[Fact]) -> str:
    """The same facts in their own words, when no model is available."""
    if lead is None:
        return "The local assistant can only answer the suggested questions. Start the model for free questions."
    return "\n".join([_cited(lead.text, lead.ids)] + ["- " + _cited(_own_words(f), f.ids) for f in facts])


def check_answer(case: CaseV3, report: Optional[dict], checks: list[dict], answer: str, facts: Optional[list[Fact]] = None) -> dict[str, Any]:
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
    if facts:  # numbers and accounts in the facts the answer was written from (account history, counts)
        v, st = _allowed(facts, case)
        values += v
        strings |= st
    nums, _ = claim_numbers(answer)
    for c in checks:  # accounts the code itself names from the account history
        strings.update(ACCOUNT_ID.findall(f"{c.get('now', '')} {c.get('usual', '')}"))
    known = strings | {str(case.alert.get("from_account")), str(case.alert.get("to_account"))}
    return {"cited": [c for c in cited if c in ids], "invalid_citations": [c for c in cited if c not in ids], "uncited": not cited,
            "unknown_accounts": [a for a in dict.fromkeys(ACCOUNT_ID.findall(answer)) if a not in known],
            "ungrounded_numbers": [n for n in nums if n not in strings and not grounded(n, values)]}  # all-digit account ids are strings


MAX_POINTS = 4  # short answers: the direct answer plus the strongest few facts


def _shorten(facts: list[Fact], question: str) -> list[Fact]:
    """The first few facts (they are in order of strength). Where both sides matter, some of each. Next steps stay whole."""
    if len(facts) <= MAX_POINTS or _topic(question) == "next":
        return facts
    normal = [f for f in facts if f.kind == "normal"]
    other = [f for f in facts if f.kind != "normal"]
    if _topic(question) in ("evidence", "normal") and normal and other:
        first, second = (normal, other) if _topic(question) == "normal" else (other, normal)
        k = min(len(second), MAX_POINTS // 2)
        picked = first[:MAX_POINTS - k] + second[:k]
        return picked
    return facts[:MAX_POINTS]


def _ask_routed(generate, case: CaseV3, lead: Fact, facts: list[Fact], question: str) -> dict[str, Any]:
    parts = {"answer": lead, **{f"F{i + 1}": f for i, f in enumerate(facts)}}
    schema = {"type": "object", "additionalProperties": False, "required": list(parts), "properties": {k: {"type": "string", "minLength": 10, "maxLength": 500} for k in parts}}
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": _ASK_EXAMPLE[0]}, {"role": "assistant", "content": _ASK_EXAMPLE[1]},
            {"role": "user", "content": f"QUESTION\n{question.strip()[:1000]}\n\nFINDING\n{lead.text}\n\nFACTS\n" + ("\n".join(f"{k}: {f.text}" for k, f in parts.items() if k != "answer") or "none")}]
    good: dict[str, str] = {}
    problems: list[str] = []
    for attempt in (1, 2):
        raw = str(generate(msgs, schema))
        try:
            written = json.loads(raw)
        except ValueError:
            written = {}
        problems = []
        for k, f in parts.items():
            if k in good:
                continue
            text = str(written.get(k) or "").strip()
            allowed = [f] if k != "answer" else [f] + [Fact(x.text, x.ids) for x in facts]  # the opening may name what is listed below it
            bad = sentence_problems(case, allowed, text) + _meaning_lost(f, text) if text else ["is missing"]
            gone = _left_out(f, text) if text else []
            if k == "answer":  # "the sender" and "the receiver" are enough there
                gone = [x for x in gone if x not in (str(case.alert.get("from_account")), str(case.alert.get("to_account")))]
            if _NEGATION.search(text):  # "never" for 0
                gone = [x for x in gone if x != "0"]
            if gone:
                bad.append(f"leaves out {', '.join(gone)}")
            if bad:
                problems.append(f"{k} {'; '.join(bad)}")
            else:
                good[k] = text
        if not problems:
            break
        msgs = msgs[:4] + [{"role": "assistant", "content": raw}, {"role": "user", "content": "Write all the sentences again and fix these problems:\n- " + "\n- ".join(problems)}]
    lines = [("" if k == "answer" else "- ") + _cited(good.get(k) or _own_words(f), f.ids) for k, f in parts.items()]
    return {"answer": "\n".join(lines), "attempts": attempt, "problems": problems, "replaced": len(parts) - len(good)}


def _ask_open(generate, case: CaseV3, facts: list[Fact], question: str, history: Optional[list[dict]]) -> dict[str, Any]:
    keys = [f"F{i + 1}" for i in range(len(facts))]
    schema = {"type": "object", "additionalProperties": False, "required": ["sentences"], "properties": {"sentences": {
        "type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "object", "additionalProperties": False, "required": ["text", "facts"], "properties": {
            "text": {"type": "string", "maxLength": 400}, "facts": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string", "enum": keys}}}}}}}
    earlier = [str(t["content"])[:300] for t in (history or [])[-4:] if t.get("role") == "user"]
    body = "FACTS\n" + "\n".join(f"{k}: {f.text}" for k, f in zip(keys, facts)) + ("\n\nEARLIER QUESTIONS\n" + "\n".join(earlier) if earlier else "")
    msgs = [{"role": "system", "content": OPEN_SYSTEM}, {"role": "user", "content": f"{body}\n\nQUESTION\n{question.strip()[:1000]}"}]
    kept: list[str] = []
    for attempt in (1, 2):
        raw = str(generate(msgs, schema))
        kept, problems = [], []
        try:
            sentences = json.loads(raw)["sentences"]
        except (ValueError, KeyError):
            sentences, problems = [], ["the answer was cut off; write fewer, shorter sentences"]
        said = ""
        for s in sentences:
            core = re.sub(r"^(?:yes|no),? ", "", s["text"].strip().lower()).rstrip(".")
            if core in said:  # said already
                continue
            said += " " + core
            picked = [facts[keys.index(k)] for k in dict.fromkeys(s["facts"])]
            bad = sentence_problems(case, picked, s["text"])
            if bad:
                problems.append(f'"{s["text"][:80]}" {"; ".join(bad)}')
            else:
                kept.append(_cited(re.sub(r"\s*[\(\[]F\d+(?:, ?F\d+)*[\)\]]", "", s["text"]), list(dict.fromkeys(i for f in picked for i in f.ids))))
        if not problems:
            break
        msgs = msgs[:2] + [{"role": "assistant", "content": raw}, {"role": "user", "content": "Write the whole answer again and fix these problems:\n- " + "\n- ".join(problems)}]
    kept = list(dict.fromkeys(kept))
    return {"answer": "\n".join(kept) or "I could not write an answer to this that matches the case evidence. Please use one of the suggested questions, or check the evidence directly.",
            "attempts": attempt, "problems": problems, "replaced": 0, "free_question": True}


def ask(generate, case: CaseV3, report: Optional[dict], checks: list[dict], question: str,
        history: Optional[list[dict]] = None, steps: Optional[list[dict]] = None, extra: Optional[list[Fact]] = None) -> dict[str, Any]:
    """generate(messages, schema) -> JSON text. Returns the answer and its checks."""
    lead, facts = facts_for(case, report, checks, question, steps, extra)
    if lead is not None:
        facts = _shorten(facts, question)
    out = _ask_open(generate, case, facts, question, history) if lead is None else _ask_routed(generate, case, lead, facts, question)
    return {**out, "checks": check_answer(case, report, checks, out["answer"], facts + ([lead] if lead else [])), "prompt_version": CHAT_PROMPT_VERSION}


STAND_OUT_VERSION = "case-stand-out-v1"
STAND_OUT_SYSTEM = """You help an anti-money-laundering analyst. You get one alert: its key facts with earlier transactions, and a table of checks that compare this payment with the accounts' normal behaviour.

Pick the checks that make this payment look suspicious and write them up, most extreme first. Answer as JSON: {"points": [{"check": ..., "finding": ..., "context": ...}]}.

Rules:
1. "check" is the exact name of a check in the table. Use each check at most once.
2. "finding" is one short phrase with what is suspicious, using that check's own numbers, dates and account ids copied exactly. Start with the account id when the check names who paid.
3. "context" is the usual value or the background from the same check, or "" if there is none.
4. Leave out checks that look normal, found nothing, or only give background.
5. Do not calculate, do not add facts, do not give a verdict."""

_STAND_OUT_EXAMPLE = ("""CHECKS
- Amount vs this sender's usual: now 6,000.00 Euro, about 12× the median; usual/context median 500.00 Euro over 8 payments{u}
- New recipients this week: now 1 of the sender's 6 recipients are new in the last 7 days; usual/context n/a{n}
- Money returning to the sender (cycle): now closes 2 cycles in 7 days; usual/context n/a{u}
- Where the money came from: now 80AAAA111 paid the sender 5,100.00 Euro on 09-04 and is also where the outgoing money rejoins; usual/context possible round trip{u}
- Sender's pace: now 1 payment in 24 h, 3 in 7 days; usual/context 9 since the data starts{i}""",
    json.dumps({"points": [{"check": "Where the money came from", "finding": "80AAAA111 paid the sender 5,100.00 Euro on 09-04 and is also where the outgoing money rejoins", "context": "possible round trip"},
                           {"check": "Money returning to the sender (cycle)", "finding": "closes 2 cycles in 7 days", "context": ""},
                           {"check": "Amount vs this sender's usual", "finding": "6,000.00 Euro, about 12× the median", "context": "median 500.00 Euro over 8 payments"}]},
               ensure_ascii=False))


def stand_out_request(case: CaseV3, checks: list[dict], with_status: bool = True) -> tuple[list[dict[str, str]], dict]:
    tag = (lambda st: f"; {st}") if with_status else (lambda st: "")
    rows = "\n".join(f"- {c['check']}: now {c['now']}; usual/context {c['usual'] or 'n/a'}{tag(c['status'])}" for c in checks)
    example = _STAND_OUT_EXAMPLE[0].replace("{u}", tag("unusual")).replace("{n}", tag("normal")).replace("{i}", tag("info"))
    extra = "\n6. The table marks each check unusual, normal or info. Pick every check marked unusual and no other." if with_status else ""
    facts = "\n".join("- " + f for f in _key_facts(case))
    schema = {"type": "object", "additionalProperties": False, "required": ["points"], "properties": {"points": {
        "type": "array", "maxItems": len(checks), "items": {
            "type": "object", "additionalProperties": False, "required": ["check", "finding", "context"], "properties": {
                "check": {"type": "string", "enum": [c["check"] for c in checks]},
                "finding": {"type": "string", "maxLength": 300}, "context": {"type": "string", "maxLength": 200}}}}}}
    return [{"role": "system", "content": STAND_OUT_SYSTEM + extra}, {"role": "user", "content": example},
            {"role": "assistant", "content": _STAND_OUT_EXAMPLE[1]},
            {"role": "user", "content": f"KEY FACTS\n{facts}\n\nCHECKS\n{rows}"}], schema


def stand_out(generate, case: CaseV3, checks: list[dict], with_status: bool = True) -> dict[str, Any]:
    """What stands out, picked and written by the model from the normal-vs-now table and the earlier transactions.
    generate(messages, schema) -> JSON text. Code attaches the evidence id and checks every point against its own row."""
    msgs, schema = stand_out_request(case, checks, with_status)
    by_name, points, problems = {c["check"]: c for c in checks}, [], []
    for p in json.loads(generate(msgs, schema))["points"]:
        row = by_name.pop(p["check"], None)
        if row is None:  # named twice
            continue
        source = f"{row['now']} {row['usual']}"
        p["finding"] = p["finding"].removeprefix("now ")
        text = f"{p['finding']} {p['context']}"
        allowed = set(claim_numbers(source)[0])
        wrong = [n for n in claim_numbers(text)[0] if n not in allowed] + [a for a in ACCOUNT_ID.findall(text) if a not in source]
        if wrong:
            problems.append(f"{p['check']}: {', '.join(dict.fromkeys(wrong))} not in that check")
        dropped = [a for a in ACCOUNT_ID.findall(source) if a not in text]
        if dropped:
            problems.append(f"{p['check']}: left out {', '.join(dict.fromkeys(dropped))}")
        points.append({"check": p["check"], "now": p["finding"], "usual": p["context"], "evidence_id": row["evidence_id"], "status": row["status"],
                       "severity": row.get("severity", 0)})
    points.sort(key=lambda p: -p["severity"])  # the model picks and writes; the order is the checks' own severity
    problems += [f"{p['check']}: the code checks do not mark it unusual" for p in points if p["status"] != "unusual"]
    problems += [f"{c['check']}: marked unusual by the code checks but not picked" for c in by_name.values() if c["status"] == "unusual"]
    return {"points": points, "problems": problems, "checks_read": len(checks), "prompt_version": STAND_OUT_VERSION}


def local_ask(case: CaseV3, report: Optional[dict], checks: list[dict], question: str, history: Optional[list[dict]] = None,
              steps: Optional[list[dict]] = None, extra: Optional[list[Fact]] = None) -> dict[str, Any]:
    """Answer without a model: the facts picked for this question, as they are. Keeps the Ask tab useful when Modal is stopped."""
    del history
    lead, facts = facts_for(case, report, checks, question, steps, extra)
    if lead is not None:
        facts = _shorten(facts, question)
    answer = plain_answer(lead, facts)
    return {"answer": answer, "checks": check_answer(case, report, checks, answer, facts + ([lead] if lead else [])), "prompt_version": "case-chat-local-v2", "mode": "local"}
