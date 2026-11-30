"""Evidence-based target answers for SFT v3 (#43) and target-verdict accuracy (#47, #50).

The target verdict comes from a rubric over the case evidence. The ground-truth label only
chooses between answers the evidence allows; it never puts a claim in the answer:

  laundering, evidence shows structure (cycle, converging or reconverging flow, fan-in/out,
      or the true pattern's signature)                              -> SUPPORTED
  laundering, no visible structure                                   -> INSUFFICIENT_EVIDENCE
  legitimate, no strong structure                                    -> NOT_SUPPORTED
  legitimate, strong structure but real counter-evidence
      (an established relationship between the two accounts)        -> NOT_SUPPORTED
  legitimate, strong structure and no counter-evidence               -> INSUFFICIENT_EVIDENCE
  either label, an account with no history and no structure          -> INSUFFICIENT_EVIDENCE

So the model is never taught to claim SUPPORTED without evidence, never taught to dismiss
real laundering as NOT_SUPPORTED, and never taught to ignore structure it can see. Patterns:
the true IBM pattern when its graph signature is visible or cannot be judged (evidence
dropped or truncated), otherwise the pattern the evidence shows; EMERGING_UNKNOWN for
undocumented laundering. Every claim cites the evidence it reads from, and every number in it
comes from that evidence, so each target passes the verifier.
"""
from __future__ import annotations

from typing import Any, Optional

from .schemas import CaseV3
from .verifier import RuleConfig, signals, strong_signals, structural_check

RUBRIC_VERSION = "target-rubric-v1"

_PATTERN_WORDS = {
    "FAN_IN": "many accounts paying one receiver", "FAN_OUT": "one sender paying many accounts",
    "CYCLE": "money returning to the sender", "SCATTER_GATHER": "money split across intermediaries and gathered again",
    "GATHER_SCATTER": "money gathered into one account and spread out again", "STACK": "parallel layered transfers",
    "BIPARTITE": "a group of senders paying a group of receivers", "RANDOM": "a chain of transfers through unrelated accounts",
    "EMERGING_UNKNOWN": "an unusual flow that matches no listed typology",
}


def _n(k: int, one: str, many: Optional[str] = None) -> str:
    return f"{k} {one if k == 1 else (many or one + 's')}"


def _relationship(pair: int, back: int) -> str:
    parts = []
    if pair:
        parts.append(f"the sender has paid this receiver {_n(pair, 'time')} before")
    if back:
        parts.append(f"the receiver has paid the sender {_n(back, 'time')}")
    text = " and ".join(parts)
    return text[0].upper() + text[1:] + "."


def _flow(total: int, distinct: int, verb: str, prep: str) -> str:
    if total and not distinct:
        return f"{verb} {_n(total, 'payment')} {prep} itself"
    return f"{verb} {_n(total, 'payment')} {prep} {_n(distinct, 'account')}"


def _claim(text: str, *ids: str) -> dict[str, Any]:
    return {"claim": text, "evidence_ids": list(ids)}


def _risk(case: CaseV3, verdict: str) -> str:
    p = case.detector.calibrated_probability if case.detector.calibrated_probability is not None else case.detector.score
    if verdict == "NOT_SUPPORTED":
        return "LOW"
    if verdict == "INSUFFICIENT_EVIDENCE":
        return "MEDIUM"
    return "CRITICAL" if p >= 0.95 else "HIGH"


def target_verdict(case: CaseV3, is_laundering: bool, pattern: Optional[str], cfg: Optional[RuleConfig] = None) -> tuple[str, str]:
    """(verdict, reason) from the rubric."""
    cfg = cfg or RuleConfig()
    s = signals(case, cfg)
    strong = strong_signals(s)
    pattern_visible = bool(pattern) and structural_check(case, pattern, cfg) == "supports"
    if is_laundering:
        if strong or pattern_visible:
            return "SUPPORTED", "laundering with visible structure"
        return "INSUFFICIENT_EVIDENCE", ("laundering, account history missing" if s["thin_history"]
                                         else "laundering without visible structure")
    if not strong:
        return ("INSUFFICIENT_EVIDENCE", "legitimate, account history missing") if s["thin_history"] else \
            ("NOT_SUPPORTED", "legitimate, no structure")
    if s["established"]:
        return "NOT_SUPPORTED", "legitimate, structure explained by an established relationship"
    return "INSUFFICIENT_EVIDENCE", "legitimate with suspicious-looking structure"


def target_pattern(case: CaseV3, verdict: str, pattern: Optional[str], cfg: Optional[RuleConfig] = None,
                   rules=None) -> str:
    """The pattern the target answer names: the true IBM pattern unless the evidence contradicts it,
    then the pattern the evidence shows; EMERGING_UNKNOWN for undocumented laundering; NONE unless SUPPORTED."""
    if verdict != "SUPPORTED":
        return "NONE"
    if pattern is None:
        return "EMERGING_UNKNOWN"
    cfg = cfg or RuleConfig()
    if structural_check(case, pattern, cfg) != "contradicts":
        return pattern
    if rules is None:
        from .verifier import rules_report
        rules = rules_report(case, cfg)
    return rules.assessment.pattern if rules.assessment.pattern != "NONE" else "EMERGING_UNKNOWN"


def eval_targets(case: CaseV3, is_laundering: bool, pattern: Optional[str], cfg: Optional[RuleConfig] = None) -> dict:
    """Target verdict and pattern for scoring an evaluation case (the same rubric as the SFT answers)."""
    verdict, reason = target_verdict(case, is_laundering, pattern, cfg)
    return {"target_verdict": verdict, "target_pattern": target_pattern(case, verdict, pattern, cfg), "rubric_reason": reason}


def _history_claims(case: CaseV3) -> list[dict[str, Any]]:
    ev = {e.id: e.data for e in case.evidence}
    out = []
    for item, who in (("ev_sender_history", "sender"), ("ev_receiver_history", "receiver")):
        d = ev.get(item)
        if not d:
            continue
        if d["recent_total"] == 0:
            out.append(_claim(f"The {who} has no earlier activity in the data.", item))
            continue
        sent = _flow(d["sent"]["total"], d["sent"]["distinct_recipients"], "sent", "to")
        received = _flow(d["received"]["total"], d["received"]["distinct_senders"], "received", "from")
        out.append(_claim(f"Before the alert the {who} {sent} and {received}.", item))
    return out


def _pattern_claim(case: CaseV3, pattern: str, s: dict) -> Optional[dict[str, Any]]:
    ev = {e.id: e.data for e in case.evidence}
    if pattern == "CYCLE" and s["cycle"]:
        lengths = ", ".join(f"{n} of length {k}" for k, n in sorted(s["cycle_lengths"].items()))
        return _claim(f"This payment closes a loop back to the sender ({lengths}).", "ev_cycle")
    if pattern == "FAN_IN" and "ev_counterparties" in ev:
        return _claim(f"The receiver was paid by {s['receiver_in_7d']} different accounts in the previous 7 days.", "ev_counterparties")
    if pattern == "FAN_OUT" and "ev_counterparties" in ev:
        return _claim(f"The sender paid {s['sender_out_7d']} different accounts in the previous 7 days.", "ev_counterparties")
    if pattern in ("SCATTER_GATHER", "STACK") and s["converging_in"]:
        top = ev["ev_flow_in"]["converging_origins"][0]
        return _claim(f"Account {top['origin']} reaches the receiver through {top['via']} different intermediaries.", "ev_flow_in")
    if pattern in ("SCATTER_GATHER", "STACK") and s["reached_receiver"]:
        return _claim(f"The sender's money already reached the receiver through {s['reached_receiver']} other path(s).", "ev_flow_out")
    if pattern in ("SCATTER_GATHER", "STACK") and s["reconverging_out"]:
        top = ev["ev_flow_out"]["converging_end_points"][0]
        return _claim(f"Money the sender paid out reconverges at account {top['end']} through {top['via']} intermediaries.",
                      "ev_flow_out")
    if pattern == "STACK" and s["flow_in_intermediaries"] >= 2:
        return _claim(f"{s['flow_in_intermediaries']} intermediaries passed money on to the receiver within 7 days "
                      f"({s['flow_in_paths']} two-step paths).", "ev_flow_in")
    if pattern == "GATHER_SCATTER" and "ev_pass_through" in ev and "ev_counterparties" in ev:
        return _claim(f"The sender received {ev['ev_pass_through']['received_7d']} payments in 7 days and paid "
                      f"{s['sender_out_7d']} different accounts.", "ev_pass_through", "ev_counterparties")
    if pattern == "BIPARTITE" and "ev_counterparties" in ev:
        return _claim(f"The sender paid {s['sender_out_7d']} different accounts and the receiver was paid by "
                      f"{s['receiver_in_7d']} different accounts in the previous 7 days.", "ev_counterparties")
    if pattern == "RANDOM" and (s["flow_in_paths"] or s["flow_out_paths"]):
        return _claim(f"The pair sits on transfer chains: {s['flow_in_paths']} two-step paths into the receiver and "
                      f"{s['flow_out_paths']} out of the sender within 7 days.", "ev_flow_in", "ev_flow_out")
    return None


def target_output(case: CaseV3, is_laundering: bool, pattern: Optional[str],
                  cfg: Optional[RuleConfig] = None) -> tuple[dict[str, Any], str, str]:
    """(model output JSON, target verdict, rubric reason)."""
    cfg = cfg or RuleConfig()
    from .verifier import rules_report

    verdict, reason = target_verdict(case, is_laundering, pattern, cfg)
    s = signals(case, cfg)
    rules = rules_report(case, cfg)
    structural = [{"claim": c.claim, "evidence_ids": c.evidence_ids} for c in rules.supporting]
    ev = {e.id: e.data for e in case.evidence}
    history = _history_claims(case)
    contradicting, supporting, missing = [], [], []

    if s["established"]:
        contradicting.append(_claim(_relationship(s["pair_count"], s["reverse_count"]) +
                                    " The two accounts already have a relationship.", "ev_pair"))
    if verdict == "SUPPORTED":
        chosen = target_pattern(case, verdict, pattern, cfg, rules)
        extra = _pattern_claim(case, chosen, s)
        supporting = ([extra] if extra and extra not in structural else []) + structural
        if not supporting:  # visible only through the pattern rule
            supporting = [extra] if extra else structural
        behavioral = [supporting[0]] + history[:1]
        actions = [f"Escalate: the flow is consistent with {_PATTERN_WORDS.get(chosen, chosen.lower())}.",
                   "Trace the cited accounts and paths before filing a report."]
    elif verdict == "NOT_SUPPORTED":
        chosen = "NONE"
        if "ev_counterparties" in ev:
            contradicting.append(_claim(f"No fan-in or fan-out: the receiver was paid by {s['receiver_in_7d']} and the "
                                        f"sender paid {s['sender_out_7d']} distinct accounts in the previous 7 days.",
                                        "ev_counterparties"))
        paths = [i for i in ("ev_cycle", "ev_flow_in", "ev_flow_out") if i in ev]
        if paths and not strong_signals(s):
            contradicting.append(_claim("No cycle back to the sender and no converging flow around the pair was found.", *paths))
        supporting = structural  # structure that was seen is reported, not hidden
        behavioral = history[:2]
        actions = ["The evidence does not show a laundering structure; an analyst confirms before closing.",
                   "Keep monitoring the two accounts."]
    else:
        chosen = "NONE"
        supporting = structural
        behavioral = history[:2]
        if s["thin_history"]:
            missing.append("earlier history of the accounts (one of them has no activity before the alert in the data)")
        if not strong_signals(s):
            missing.append("links beyond two hops or older than 7 days, which the evidence does not cover")
        else:
            missing.append("whether the structure is ordinary business: source of funds and purpose of the payments")
        for item in sorted(s["truncated"]):
            missing.append(f"the full path search for {item} (busy accounts were sampled)")
        actions = ["Request source of funds and account information before deciding.",
                   "Review the cited history with an analyst."]

    present = case.evidence_ids()
    keep = lambda claims: [c for c in claims if c and c["evidence_ids"] and set(c["evidence_ids"]) <= present]
    behavioral, supporting, contradicting = keep(behavioral), keep(supporting), keep(contradicting)
    output = {
        "assessment": {"verdict": verdict, "pattern": chosen, "risk_level": _risk(case, verdict)},
        "behavioral_explanation": behavioral,
        "supporting": supporting,
        "contradicting": contradicting,
        "missing": missing,
        "recommended_actions": actions,
    }
    return output, verdict, reason
