"""GraphRAG retrieval: point-in-time evidence items for a case, under a token budget (#41).

The case builder (#38) supplies the alert and the sender/receiver history. This module adds
eight more evidence kinds, each read from the transaction store strictly before the alert
minute and, for paths, inside a look-back window (7 days by default):

  ev_pair              repeated_pair        prior sender->receiver and receiver->sender payments
  ev_counterparties    counterparty_counts  distinct counterparties over 24h / 7d / all, top partners
  ev_flow_in           flow_path_in         two-hop paths x -> w -> receiver, grouped by origin
  ev_flow_out          flow_path_out        two-hop paths sender -> y -> z, grouped by end point
  ev_pass_through      pass_through         the sender's recent inflow compared with this payment
  ev_cycle             cycle_indicator      paths receiver -> ... -> sender that this payment closes
  ev_new_counterparty  new_counterparty     account ages, new pair, new counterparties in 7 days
  ev_peer              peer_comparison      amount vs the sender's own payments and vs same-currency,
                                            same-format payments in the previous hour

Paths are time-respecting: every hop happens at or after the previous one. Path search
expands each account's ``fanout_k`` most recent edges in the window, so very busy accounts
are summarised, not enumerated; items say when that happened (``truncated``).

Every listed transaction carries its id, and the item's ``tx_ids`` are exactly the ids it
lists, so a citation can be traced to raw rows. Labels are never read.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from .history import DAY, WEEK, PointInTimeStore, to_iso
from .schemas import Budget, CaseV3, EvidenceItem, _parse_time

RETRIEVAL_VERSION = "retrieval-v3.1"


@dataclass
class RetrievalConfig:
    window: int = WEEK            # look-back for paths, cycles and "new" counterparties (minutes)
    fanout_k: int = 25            # most recent edges per account expanded in path search
    max_listed: int = 5           # paths / transactions listed per item
    top_counterparties: int = 3
    peer_minutes: int = 60        # market peers: same currency and format in this many minutes
    max_tokens: int = 6000


def _cents(x: float) -> int:
    return int(round(float(x) * 100))


class Retriever:
    def __init__(self, store: PointInTimeStore, config: Optional[RetrievalConfig] = None,
                 token_counter: Optional[Callable[[Any], int]] = None):
        from .case_builder import estimate_tokens

        self.s = store
        self.cfg = config or RetrievalConfig()
        self.count_tokens = token_counter or estimate_tokens

    # ------------------------------------------------------------------ helpers
    def _tx(self, r: int) -> dict[str, Any]:
        s = self.s
        return {"tx_id": s.tx_id(r), "time": to_iso(s.minute[r]),
                "from": str(s.accounts[s.src[r]]), "to": str(s.accounts[s.dst[r]]),
                "amount": round(float(s.amount_paid[r]), 2), "currency": str(s.currencies[s.pay_cur[r]]),
                "format": str(s.formats[s.fmt[r]])}

    def _recent(self, rows: np.ndarray, k: int) -> np.ndarray:
        return rows[::-1][:k]  # rows are time-ordered; most recent first

    def _out(self, code: int, before: int, since: Optional[int] = None, k: Optional[int] = None) -> np.ndarray:
        rows = self.s.sent_before(code, before, since)
        rows = rows[self.s.dst[rows] != code]  # self-transfers are not flows
        return rows[-k:] if k else rows

    def _in(self, code: int, before: int, since: Optional[int] = None, k: Optional[int] = None) -> np.ndarray:
        rows = self.s.received_before(code, before, since)
        rows = rows[self.s.src[rows] != code]
        return rows[-k:] if k else rows

    def _item(self, ev_id: str, kind: str, data: dict, listed_rows: list[int], as_of_iso: str) -> EvidenceItem:
        rows = list(dict.fromkeys(int(r) for r in listed_rows))
        latest = max((int(self.s.minute[r]) for r in rows), default=None)
        item = EvidenceItem(ev_id, kind, data, to_iso(latest) if latest is not None else as_of_iso,
                            [self.s.tx_id(r) for r in rows])
        item.tokens = self.count_tokens(data)
        return item

    # ------------------------------------------------------------------ evidence items
    def repeated_pair(self, u: int, v: int, t: int, alert_row: int, as_of: str) -> EvidenceItem:
        s = self.s
        sent = s.sent_before(u, t)
        pair = sent[s.dst[sent] == v]
        back = s.sent_before(v, t)
        back = back[s.dst[back] == u]
        alert_cents = _cents(s.amount_paid[alert_row])
        same = int(sum(_cents(a) == alert_cents for a in s.amount_paid[pair])) if len(pair) else 0
        listed_fwd = self._recent(pair, self.cfg.max_listed)
        listed_back = self._recent(back, 3)
        data = {
            "sender_to_receiver": {
                "count": int(len(pair)),
                "first_time": to_iso(s.minute[pair[0]]) if len(pair) else None,
                "last_time": to_iso(s.minute[pair[-1]]) if len(pair) else None,
                "same_amount_as_alert": same,
                "recent": [self._tx(r) for r in listed_fwd],
            },
            "receiver_to_sender": {
                "count": int(len(back)),
                "last_time": to_iso(s.minute[back[-1]]) if len(back) else None,
                "recent": [self._tx(r) for r in listed_back],
            },
            "relationship": "new" if not len(pair) and not len(back) else "established",
        }
        return self._item("ev_pair", "repeated_pair", data, list(listed_fwd) + list(listed_back), as_of)

    def _partners(self, rows: np.ndarray, other: np.ndarray, t: int) -> dict[str, Any]:
        s = self.s
        times = s.minute[rows]
        partners = other[rows]
        out = {
            "distinct_24h": int(len(np.unique(partners[times >= t - DAY]))),
            "distinct_7d": int(len(np.unique(partners[times >= t - WEEK]))),
            "distinct_all": int(len(np.unique(partners))),
            "payments_7d": int(np.sum(times >= t - WEEK)),
            "top": [],
        }
        listed = []
        for code, n in Counter(partners.tolist()).most_common(self.cfg.top_counterparties):
            last = rows[partners == code][-1]
            listed.append(int(last))
            out["top"].append({"account": str(s.accounts[code]), "payments": int(n), "last": self._tx(last)})
        return out, listed

    def counterparty_counts(self, u: int, v: int, t: int, as_of: str) -> EvidenceItem:
        s = self.s
        u_out, l1 = self._partners(self._out(u, t), s.dst, t)
        v_in, l2 = self._partners(self._in(v, t), s.src, t)
        u_in = self._in(u, t)
        v_out = self._out(v, t)
        data = {
            "sender_paid": u_out,
            "receiver_paid_by": v_in,
            "sender_paid_by_distinct_all": int(len(np.unique(s.src[u_in]))),
            "receiver_paid_distinct_all": int(len(np.unique(s.dst[v_out]))),
        }
        return self._item("ev_counterparties", "counterparty_counts", data, l1 + l2, as_of)

    def flow_path_in(self, u: int, v: int, t: int, as_of: str) -> EvidenceItem:
        """x -> w -> v with t(x->w) <= t(w->v) < t, both hops in the window."""
        s, cfg = self.s, self.cfg
        since = t - cfg.window
        last_hop = self._in(v, t, since, cfg.fanout_k)
        truncated = len(self._in(v, t, since)) > len(last_hop)
        paths = []
        for r2 in last_hop[::-1]:
            w = int(s.src[r2])
            if w == u:
                continue  # the sender's own earlier payments are in ev_pair
            first_hop = self._in(w, int(s.minute[r2]) + 1, since, cfg.fanout_k)
            truncated |= len(self._in(w, int(s.minute[r2]) + 1, since)) > len(first_hop)
            for r1 in first_hop[::-1]:
                if int(s.src[r1]) != v:
                    paths.append((int(r1), int(r2)))
        by_origin = defaultdict(set)
        for r1, r2 in paths:
            by_origin[int(s.src[r1])].add(int(s.src[r2]))
        converging = sorted(((x, ws) for x, ws in by_origin.items() if len(ws) >= 2), key=lambda p: -len(p[1]))
        listed = paths[: cfg.max_listed]
        data = {
            "window_days": cfg.window // DAY,
            "paths": len(paths),
            "intermediaries": len({int(s.src[r2]) for _, r2 in paths}),
            "origins": len(by_origin),
            "sender_is_origin": u in by_origin,
            "converging_origins": [{"origin": str(s.accounts[x]), "via": len(ws),
                                    "intermediaries": [str(s.accounts[w]) for w in sorted(ws)][:5]}
                                   for x, ws in converging[:3]],
            "examples": [{"hops": [self._tx(r1), self._tx(r2)]} for r1, r2 in listed],
            "truncated": bool(truncated),
        }
        return self._item("ev_flow_in", "flow_path_in", data, [r for p in listed for r in p], as_of)

    def flow_path_out(self, u: int, v: int, t: int, as_of: str) -> EvidenceItem:
        """u -> y -> z with t(u->y) <= t(y->z) < t, both hops in the window."""
        s, cfg = self.s, self.cfg
        since = t - cfg.window
        first_hop = self._out(u, t, since, cfg.fanout_k)
        truncated = len(self._out(u, t, since)) > len(first_hop)
        paths = []
        for r1 in first_hop[::-1]:
            y = int(s.dst[r1])
            second = self._out(y, t, int(s.minute[r1]), cfg.fanout_k)
            truncated |= len(self._out(y, t, int(s.minute[r1]))) > len(second)
            for r2 in second[::-1]:
                if int(s.dst[r2]) != u:
                    paths.append((int(r1), int(r2)))
        by_end = defaultdict(set)
        for r1, r2 in paths:
            by_end[int(s.dst[r2])].add(int(s.dst[r1]))
        converging = sorted(((z, ys) for z, ys in by_end.items() if len(ys) >= 2), key=lambda p: -len(p[1]))
        reached_receiver = [(r1, r2) for r1, r2 in paths if int(s.dst[r2]) == v]
        listed = (reached_receiver + [p for p in paths if p not in reached_receiver])[: cfg.max_listed]
        data = {
            "window_days": cfg.window // DAY,
            "paths": len(paths),
            "first_hop_recipients": len({int(s.dst[r1]) for r1 in first_hop}),
            "end_points": len(by_end),
            "paths_reaching_receiver": len(reached_receiver),
            "converging_end_points": [{"end": str(s.accounts[z]), "via": len(ys),
                                       "intermediaries": [str(s.accounts[y]) for y in sorted(ys)][:5]}
                                      for z, ys in converging[:3]],
            "examples": [{"hops": [self._tx(r1), self._tx(r2)]} for r1, r2 in listed],
            "truncated": bool(truncated),
        }
        return self._item("ev_flow_out", "flow_path_out", data, [r for p in listed for r in p], as_of)

    def pass_through(self, u: int, t: int, alert_row: int, as_of: str) -> EvidenceItem:
        s = self.s
        incoming = self._in(u, t, t - WEEK)
        day = incoming[s.minute[incoming] >= t - DAY]
        cur = int(s.pay_cur[alert_row])
        amount = float(s.amount_paid[alert_row])
        inflow_24h: dict[str, float] = defaultdict(float)
        for r in day:
            inflow_24h[str(s.currencies[s.recv_cur[r]])] += float(s.amount_received[r])
        last = int(incoming[-1]) if len(incoming) else None
        data = {
            "alert_amount": round(amount, 2), "alert_currency": str(s.currencies[cur]),
            "received_24h": int(len(day)), "received_7d": int(len(incoming)),
            "inflow_24h_by_currency": {k: round(v, 2) for k, v in sorted(inflow_24h.items())},
            "last_received": None, "minutes_since_last_received": None,
            "alert_vs_last_received": None, "alert_vs_inflow_24h": None,
        }
        listed = []
        if last is not None:
            listed.append(last)
            data["last_received"] = {**self._tx(last), "amount": round(float(s.amount_received[last]), 2),
                                     "currency": str(s.currencies[s.recv_cur[last]])}
            data["minutes_since_last_received"] = int(t - s.minute[last])
            if int(s.recv_cur[last]) == cur and s.amount_received[last] > 0:
                data["alert_vs_last_received"] = round(amount / float(s.amount_received[last]), 3)
            same = inflow_24h.get(str(s.currencies[cur]))
            if same:
                data["alert_vs_inflow_24h"] = round(amount / same, 3)
        return self._item("ev_pass_through", "pass_through", data, listed, as_of)

    def cycle_indicator(self, u: int, v: int, t: int, as_of: str) -> EvidenceItem:
        """Time-respecting paths v -> ... -> u of length 1-3 in the window; the alert u -> v closes them."""
        s, cfg = self.s, self.cfg
        since = t - cfg.window
        found: list[tuple[int, ...]] = []
        truncated = False
        hops1 = self._out(v, t, since, cfg.fanout_k)
        truncated |= len(self._out(v, t, since)) > len(hops1)
        for r1 in hops1[::-1]:
            w = int(s.dst[r1])
            if w == u:
                found.append((int(r1),))
                continue
            hops2 = self._out(w, t, int(s.minute[r1]), cfg.fanout_k)
            truncated |= len(self._out(w, t, int(s.minute[r1]))) > len(hops2)
            for r2 in hops2[::-1]:
                x = int(s.dst[r2])
                if x == u:
                    found.append((int(r1), int(r2)))
                elif x != v:
                    for r3 in self._out(x, t, int(s.minute[r2]), cfg.fanout_k)[::-1]:
                        if int(s.dst[r3]) == u:
                            found.append((int(r1), int(r2), int(r3)))
        by_len = Counter(len(p) + 1 for p in found)  # cycle length counts the alert hop
        listed = found[: cfg.max_listed]
        data = {
            "window_days": cfg.window // DAY,
            "closes_cycle": bool(found),
            "cycles_by_length": {str(k): int(by_len[k]) for k in sorted(by_len)},
            "examples": [{"hops": [self._tx(r) for r in p]} for p in listed],
            "truncated": bool(truncated),
        }
        return self._item("ev_cycle", "cycle_indicator", data, [r for p in listed for r in p], as_of)

    def new_counterparty(self, u: int, v: int, t: int, as_of: str) -> EvidenceItem:
        s, cfg = self.s, self.cfg

        def first_seen(code: int) -> Optional[int]:
            a, b = s.sent_before(code, t), s.received_before(code, t)
            times = [int(s.minute[x[0]]) for x in (a, b) if len(x)]
            return min(times) if times else None

        def new_partners(rows: np.ndarray, other: np.ndarray) -> tuple[int, int]:
            if not len(rows):
                return 0, 0
            partners = other[rows]
            _, first_idx = np.unique(partners, return_index=True)  # rows are time-ordered
            firsts = s.minute[rows[first_idx]]
            return int(np.sum(firsts >= t - cfg.window)), int(len(first_idx))

        fu, fv = first_seen(u), first_seen(v)
        pair = s.sent_before(u, t)
        u_new, u_all = new_partners(self._out(u, t), s.dst)
        v_new, v_all = new_partners(self._in(v, t), s.src)
        data = {
            "history_starts": to_iso(s.first_minute),
            "sender_first_seen": to_iso(fu) if fu is not None else None,
            "receiver_first_seen": to_iso(fv) if fv is not None else None,
            "sender_age_days": round((t - fu) / DAY, 2) if fu is not None else None,
            "receiver_age_days": round((t - fv) / DAY, 2) if fv is not None else None,
            "first_payment_sender_to_receiver": bool(not np.any(s.dst[pair] == v)),
            "sender_new_recipients_7d": u_new, "sender_recipients_all": u_all,
            "receiver_new_senders_7d": v_new, "receiver_senders_all": v_all,
        }
        return self._item("ev_new_counterparty", "new_counterparty", data, [], as_of)

    def peer_comparison(self, u: int, t: int, alert_row: int, as_of: str) -> EvidenceItem:
        s, cfg = self.s, self.cfg
        amount = float(s.amount_paid[alert_row])
        cur, fmt = int(s.pay_cur[alert_row]), int(s.fmt[alert_row])
        v = int(s.dst[alert_row])
        own = self._out(u, t)
        own = own[s.pay_cur[own] == cur]
        own_amounts = s.amount_paid[own]
        received = self._in(v, t)
        received = received[s.recv_cur[received] == cur]
        received_amounts = s.amount_received[received]
        lo = int(np.searchsorted(s.minute, t - cfg.peer_minutes, side="left"))
        hi = int(np.searchsorted(s.minute, t, side="left"))  # strictly before the alert minute
        window = np.arange(lo, hi)
        peers = window[(s.pay_cur[lo:hi] == cur) & (s.fmt[lo:hi] == fmt)]
        peer_amounts = s.amount_paid[peers]

        def pct(values: np.ndarray) -> Optional[float]:
            return round(float(np.mean(values < amount) * 100), 1) if len(values) else None

        data = {
            "alert_amount": round(amount, 2), "currency": str(s.currencies[cur]), "format": str(s.formats[fmt]),
            "sender_same_currency_payments": int(len(own)),
            "sender_mean_amount": round(float(np.mean(own_amounts)), 2) if len(own) else None,
            "sender_median_amount": round(float(np.median(own_amounts)), 2) if len(own) else None,
            "alert_vs_sender_median": round(amount / float(np.median(own_amounts)), 3)
            if len(own) and np.median(own_amounts) > 0 else None,
            "alert_percentile_in_sender_history": pct(own_amounts),
            "receiver_same_currency_received": int(len(received)),
            "receiver_mean_amount": round(float(np.mean(received_amounts)), 2) if len(received) else None,
            "receiver_median_amount": round(float(np.median(received_amounts)), 2) if len(received) else None,
            "alert_vs_receiver_median": round(amount / float(np.median(received_amounts)), 3)
            if len(received) and np.median(received_amounts) > 0 else None,
            "alert_percentile_in_receiver_history": pct(received_amounts),
            "market_window_minutes": cfg.peer_minutes,
            "market_peers": int(len(peers)),
            "market_median_amount": round(float(np.median(peer_amounts)), 2) if len(peers) else None,
            "alert_percentile_in_market": pct(peer_amounts),
        }
        return self._item("ev_peer", "peer_comparison", data, [], as_of)

    # ------------------------------------------------------------------ case level
    def items_for(self, case: CaseV3) -> list[EvidenceItem]:
        s = self.s
        r = s.row_of(case.alert["tx_id"])
        u, v, t = int(s.src[r]), int(s.dst[r]), int(s.minute[r])
        return [
            self.repeated_pair(u, v, t, r, case.as_of),
            self.counterparty_counts(u, v, t, case.as_of),
            self.flow_path_in(u, v, t, case.as_of),
            self.flow_path_out(u, v, t, case.as_of),
            self.pass_through(u, t, r, case.as_of),
            self.cycle_indicator(u, v, t, case.as_of),
            self.new_counterparty(u, v, t, case.as_of),
            self.peer_comparison(u, t, r, case.as_of),
        ]

    def apply(self, case: CaseV3) -> CaseV3:
        """Add the retrieved items to the case and enforce the token budget in place."""
        have = case.evidence_ids()
        case.evidence.extend(i for i in self.items_for(case) if i.id not in have)
        enforce_budget(case, self.cfg.max_tokens, self.count_tokens)
        case.provenance["retrieval"] = RETRIEVAL_VERSION
        case.provenance["retrieval_window_days"] = self.cfg.window / DAY
        return case


def enforce_budget(case: CaseV3, max_tokens: int, count_tokens: Callable[[Any], int]) -> CaseV3:
    """Drop evidence by priority (highest number first, later items first within a priority) until
    the whole model input fits. Alert and history items (priority 0-1) are never dropped."""
    dropped = []
    used = count_tokens(case.model_input())
    while used > max_tokens:
        droppable = [(e.priority, i) for i, e in enumerate(case.evidence) if e.priority >= 2]
        if not droppable:
            break
        _, idx = max(droppable)
        dropped.append(case.evidence.pop(idx).id)
        used = count_tokens(case.model_input())
    case.budget = Budget(max_tokens=max_tokens, used_tokens=used, dropped_ids=case.budget.dropped_ids + dropped)
    return case


def check_evidence_times(case: CaseV3) -> list[str]:
    """Every evidence item is dated no later than the case (used by tests and the build script)."""
    cutoff = _parse_time(case.as_of)
    return [e.id for e in case.evidence if _parse_time(e.as_of) is None or _parse_time(e.as_of) > cutoff]
