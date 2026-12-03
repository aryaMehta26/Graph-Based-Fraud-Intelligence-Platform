"""v3 investigator service for the dashboard API (#51 / #52).

Two case sources, both built by the v3 case builder (point in time, leakage-audited):
  dev     the 400 dev cases, with the labels and the saved reports of every evaluated investigator
          (rules, Llama v3, Llama v3-dropout), so analysts can compare them side by side
  replay  the dashboard's replay alerts (the first hours of the test period), matched to their
          prebuilt v3 cases. Labels are never returned for these: the test period stays blind.

Reports for any case can be produced on demand:
  rules   variant A, computed instantly on the laptop (free)
  llm     the fine-tuned model behind an OpenAI-compatible endpoint (vLLM on Modal), enabled when
          V3_LLM_BACKEND is set, e.g. "openai:https://<endpoint>/v1,model=aml". Every LLM answer goes
          through the same verifier, retry and fallback as in evaluation.
"""
from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Optional

from .accounts import evidence_profile
from .case_view import case_view, priority
from .evaluation import ModelInvestigator, RulesInvestigator
from .schemas import CaseV3, ReportV3
from .targets import eval_targets

LIVE_PREFIX, LIVE_MIN_UNUSUAL = "live_", 4  # live demo set: see V3Service.live_set
LIVE_RUN = "llama-live"  # report run from the dashboard for a replay alert; kept, and used as its main report

# saved dev runs shown in the dashboard: label -> report file under <reports_dir>
SAVED_RUNS = {
    "llama-dropout": ("llama31-8b-v3-dropout_dev.jsonl", "Llama 3.1 8B v3, score dropout (best on dev)"),
    "llama-v3": ("llama31-8b-v3_dev.jsonl", "Llama 3.1 8B v3 (score always shown)"),
}


def _alert_key(time_: str, sender: str, receiver: str, amount: float) -> tuple:
    return (str(time_)[:16].replace(" ", "T"), str(sender), str(receiver), round(float(amount), 2))


class V3Service:
    def __init__(self, artifacts: Path, eval_sets: Path, reports_dir: Optional[Path] = None,
                 llm_backend: Optional[str] = None, history_path: Optional[Path] = None):
        self.artifacts = Path(artifacts)
        self.eval_sets = Path(eval_sets)
        self.reports_dir = Path(reports_dir) if reports_dir else self.artifacts / "modal" / "v3" / "reports"
        self.llm_backend_spec = llm_backend if llm_backend is not None else os.getenv("V3_LLM_BACKEND", "")
        self._lock = threading.Lock()
        self._dev: Optional[dict[str, CaseV3]] = None
        self._labels: dict[str, dict] = {}
        self._targets: dict[str, dict] = {}
        self._saved: dict[str, dict[str, dict]] = {}
        self._replay: dict[str, CaseV3] = {}
        self._replay_keys: dict[tuple, str] = {}
        self._llm = None
        self._chat = None
        self._writer = None
        self._live_set: Optional[dict[str, CaseV3]] = None
        self._live_unusual: dict[str, int] = {}
        self._rules = RulesInvestigator()
        self.decisions_path = self.artifacts / "decisions.json"
        self.live_reports_path = self.artifacts / "live_reports.json"
        self.case_files = self.artifacts / "case_files"  # one JSON per case: questions and answers (audit trail)
        from .accounts import AccountStore
        self.accounts = AccountStore(self.artifacts / "case_accounts.parquet")
        # Fall back to the dashboard's point-in-time history bundle until the
        # optional per-case account artifact has been generated.
        self.history_accounts = AccountStore(history_path) if history_path else None

    # ------------------------------------------------------------------ loading
    def _load_dev(self) -> None:
        if self._dev is not None:
            return
        from .eval_sets import load_set
        _, cases, labels = load_set(self.eval_sets / "dev.json", self.artifacts / "cases")
        self._dev = {c.case_id: c for c in cases}
        self._labels = labels
        self._targets = {c.case_id: eval_targets(c, bool(labels[c.case_id]["is_laundering"]), labels[c.case_id].get("pattern"))
                         for c in cases}
        for run, (fname, _) in SAVED_RUNS.items():
            path = self.reports_dir / fname
            if path.exists():
                self._saved[run] = {(d := json.loads(line))["case_id"]: d for line in open(path)}

    def load_replay(self, alerts: Iterable[dict]) -> int:
        """Match replay alerts (dicts with Timestamp, src_acct, dst_acct, Amount Paid) to prebuilt test cases."""
        wanted = {_alert_key(a["Timestamp"], a["src_acct"], a["dst_acct"], a["Amount Paid"]) for a in alerts}
        path = self.artifacts / "cases" / "test_cases.jsonl"
        if not wanted or not path.exists():
            return 0
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                a = d["alert"]
                key = _alert_key(a["time"], a["from_account"], a["to_account"], a["amount_paid"])
                if key in wanted:
                    case = CaseV3.from_dict(d)
                    self._replay[case.case_id] = case
                    self._replay_keys[key] = case.case_id
        return len(self._replay)

    def replay_case_id(self, alert: dict) -> Optional[str]:
        return self._replay_keys.get(_alert_key(alert["Timestamp"], alert["src_acct"], alert["dst_acct"], alert["Amount Paid"]))

    # ------------------------------------------------------------------ queries
    def _case(self, case_id: str) -> tuple[CaseV3, str]:
        with self._lock:
            self._load_dev()
        if case_id.startswith(LIVE_PREFIX) and case_id in self.live_set():
            return self.live_set()[case_id], "live"
        if case_id.removeprefix(LIVE_PREFIX) in self._replay and case_id.startswith(LIVE_PREFIX):  # an Overview alert with fewer unusual checks
            return dataclasses.replace(self._replay[case_id.removeprefix(LIVE_PREFIX)], case_id=case_id), "live"
        if case_id in self._dev:
            return self._dev[case_id], "dev"
        if case_id in self._replay:
            return self._replay[case_id], "replay"
        raise KeyError(f"unknown case {case_id}")

    def live_set(self) -> dict[str, CaseV3]:
        """Live demo queue: validation and replay cases where at least LIVE_MIN_UNUSUAL code checks are unusual. Chosen by
        that rule only, never by label; training cases and the frozen test set are not used. They get their own id
        (live_<case>), so saved reports, labels, decisions and questions of the original case stay out of sight."""
        if self._live_set is None:
            with self._lock:
                self._load_dev()
            pool = {**self._dev, **self._replay}
            path = self.artifacts / "cases" / "val_cases.jsonl"
            if path.exists():
                with open(path) as f:
                    pool.update({d["case_id"]: CaseV3.from_dict(d) for d in map(json.loads, f) if d["case_id"] not in pool})
            self._live_unusual = {LIVE_PREFIX + cid: case_view(c, None, self._inflows(c))["summary"]["unusual_count"] for cid, c in pool.items()}
            self._live_set = {LIVE_PREFIX + cid: c for cid, c in pool.items() if self._live_unusual[LIVE_PREFIX + cid] >= LIVE_MIN_UNUSUAL}
        return self._live_set

    def red_checks(self, live_id: str) -> Optional[int]:
        """How many code checks are unusual for a validation or replay case (by its live_ id)."""
        self.live_set()
        return self._live_unusual.get(live_id)

    def status(self) -> dict[str, Any]:
        _, account_source = self._account_store()
        return {"llm_enabled": bool(self.llm_backend_spec), "chat_enabled": True,
                "chat_mode": "modal" if os.getenv("V3_CHAT_BACKEND") else "local",
                "account_history": account_source,
                "saved_runs": {k: v[1] for k, v in SAVED_RUNS.items()}, "replay_cases": len(self._replay)}

    def list_cases(self, source: str = "dev") -> list[dict[str, Any]]:
        with self._lock:
            self._load_dev()
        cases = self._dev if source == "dev" else self._replay if source == "replay" else self.live_set()
        out = []
        for cid, c in sorted(cases.items(), key=lambda kv: kv[1].as_of):
            row = {"case_id": cid, "as_of": c.as_of, "from": c.alert.get("from_account"), "to": c.alert.get("to_account"),
                   "amount": c.alert.get("amount_paid"), "currency": c.alert.get("payment_currency"),
                   "format": c.alert.get("payment_format"), "score": c.detector.score,
                   "rules": self._rules.investigate(c)[0].final_verdict()}
            if source == "live":
                row["unusual"] = self._live_unusual[cid]
            if source == "dev":
                lab = self._labels[cid]
                row.update({"is_laundering": bool(lab["is_laundering"]), "pattern": lab.get("pattern"),
                            "target_verdict": self._targets[cid]["target_verdict"]})
                for run, reports in self._saved.items():
                    if cid in reports:
                        row[run] = reports[cid]["report"]["verification"]["final_verdict"]
            out.append(row)
        return out

    def case_detail(self, case_id: str) -> dict[str, Any]:
        case, source = self._case(case_id)
        rules, _ = self._rules.investigate(case)
        reports = {"rules": {"label": "Rules (variant A)", "report": rules.to_dict(), "attempts": None, "latency_s": 0.0}}
        if source == "dev":
            for run, saved in self._saved.items():
                if case_id in saved:
                    d = saved[case_id]
                    reports[run] = {"label": SAVED_RUNS[run][1], "report": d["report"], "attempts": d["attempts"],
                                    "latency_s": d.get("latency_s")}
        else:
            live = self.live_reports().get(case_id)
            if live:
                reports[LIVE_RUN] = {"label": f"Llama 3.1 8B v3 dropout, run live ({live['at'].replace('T', ' ')})",
                                     "report": live["report"], "attempts": live["attempts"], "latency_s": live["latency_s"],
                                     "stands_out": live.get("stands_out")}
        primary = next(k for k in (LIVE_RUN, "llama-dropout", "rules") if k in reports)
        main = reports[primary]
        detail = {"case_id": case_id, "source": source, "case": case.model_input(), "reports": reports,
                  "primary": primary,
                  "view": case_view(case, main["report"], self._inflows(case)), "decision": self.decisions().get(case_id),
                  "chat": self.case_file(case_id).get("chat", [])}
        if detail["chat"]:  # re-run the answer checks with the current checker
            from .chat import check_answer
            for t in detail["chat"]:
                if t.get("role") == "assistant" and t.get("meta") and t["meta"].get("prompt_version") in ("case-chat-v1", "case-chat-v2"):  # newer ones were checked against their facts
                    t["meta"]["checks"] = check_answer(case, main["report"], detail["view"]["normal_vs_now"], t["content"])
        if source == "dev":  # labels only for dev; the replay (test period) stays blind
            detail["label"] = {**self._labels[case_id], **self._targets[case_id]}
        return detail

    def investigate(self, case_id: str, investigator: str = "rules") -> dict[str, Any]:
        case, source = self._case(case_id)
        t0 = time.perf_counter()
        if investigator == "rules":
            report, attempts = self._rules.investigate(case)
        elif investigator == "llm":
            if not self.llm_backend_spec:
                raise RuntimeError("the LLM endpoint is off: start it on Modal and set V3_LLM_BACKEND")
            if self._llm is None:
                from .backends import make_backend
                backend = make_backend(self.llm_backend_spec)
                self._llm = ModelInvestigator("llm", backend.generate, model=backend.info.model, backend=backend.info.name)
            report, attempts = self._llm.investigate(case)
        else:
            raise ValueError(f"unknown investigator {investigator}")
        out = {"case_id": case_id, "investigator": investigator, "report": report.to_dict(), "attempts": attempts,
               "latency_s": round(time.perf_counter() - t0, 2)}
        if investigator == "llm":
            if report.provenance.get("fallback"):  # no usable model answer: say so, never show the fallback as the model's
                problems = [str(h) for a in attempts for h in a.get("hard") or []]
                raise RuntimeError(f"the model gave no usable report: {(problems or ['no parsable output'])[-1][:300]}")
            if source != "dev":  # dev cases keep their evaluated reports
                out["stands_out"] = self._stand_out(case)
                with self._lock:
                    saved = self.live_reports()
                    saved[case_id] = {"report": out["report"], "attempts": attempts, "latency_s": out["latency_s"],
                                      "stands_out": out["stands_out"], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                    self.live_reports_path.write_text(json.dumps(saved, indent=1, default=str))
        return out

    def live_reports(self) -> dict[str, dict]:
        try:
            return json.loads(self.live_reports_path.read_text())
        except (FileNotFoundError, ValueError):
            return {}

    # ------------------------------------------------------------------ workflow
    def queue(self, source: str = "dev") -> list[dict[str, Any]]:
        """Alerts in the order an analyst should open them: investigator verdict, then risk, then score."""
        rows = self.list_cases(source)
        decisions = self.decisions()
        live = self.live_reports() if source != "dev" else {}
        for r in rows:
            saved = self._saved.get("llama-dropout", {}).get(r["case_id"]) if source == "dev" else live.get(r["case_id"])
            rep = saved["report"] if saved else self._rules.investigate(self._case(r["case_id"])[0])[0].to_dict()
            r["verdict"] = rep["verification"]["final_verdict"] if rep.get("verification") else rep["assessment"]["verdict"]
            r["risk"] = rep["assessment"]["risk_level"]
            r["pattern"] = rep["assessment"]["pattern"] if r["verdict"] == "SUPPORTED" else None
            r["verdict_by"] = ("llama-dropout" if source == "dev" else LIVE_RUN) if saved else "rules"
            r["decision"] = (decisions.get(r["case_id"]) or {}).get("action")
        if source == "replay":
            # The live Overview and Live replay queue are one demo stream. Keep
            # replay rows chronological so the same first alerts are visible in
            # both places; the labelled Dev queue keeps analyst-priority order.
            rows.sort(key=lambda r: (r["as_of"], r["case_id"]))
        elif source == "live":  # most unusual checks first, then the detector score
            rows.sort(key=lambda r: (-r["unusual"], -r["score"], r["case_id"]))
        else:
            rows.sort(key=lambda r: priority(r["verdict"], r["risk"], r["score"]))
        return rows

    def decisions(self) -> dict[str, dict]:
        try:
            return json.loads(self.decisions_path.read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def decide(self, case_id: str, action: str, note: str = "") -> dict[str, Any]:
        if action not in ("escalate", "request_kyc", "monitor", "close"):
            raise ValueError(f"unknown action {action}")
        self._case(case_id)
        with self._lock:
            d = self.decisions()
            d[case_id] = {"action": action, "note": note[:1000], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            self.decisions_path.write_text(json.dumps(d, indent=1))
        return d[case_id]

    def _inflows(self, case: CaseV3) -> Optional[dict]:
        store, _ = self._account_store()
        if store is None:
            return None
        a = case.alert
        currency = str(a.get("payment_currency"))
        out = store.inflows(str(a.get("from_account")), case.as_of, currency)
        # The fallback history bundle covers few accounts. If the case evidence shows more payments received than the
        # file holds, the file is incomplete for this sender: "received 0.00" would be false, so do not use it.
        received = next((e.data.get("received") or {} for e in case.evidence if e.id == "ev_sender_history" and e.data), {})
        expected = (received.get("currencies") or {}).get(currency, 0) - (received.get("self_transfers") or 0)
        return out if out["count"] >= expected else None

    def _account_store(self):
        """Return the best available point-in-time account-history source."""
        if self.accounts.available():
            return self.accounts, "case account artifact"
        if self.history_accounts is not None and self.history_accounts.available():
            return self.history_accounts, "point-in-time history bundle"
        return None, "unavailable"

    def case_file(self, case_id: str) -> dict[str, Any]:
        try:
            return json.loads((self.case_files / f"{case_id}.json").read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def _save_case_file(self, case_id: str, data: dict) -> None:
        self.case_files.mkdir(parents=True, exist_ok=True)
        (self.case_files / f"{case_id}.json").write_text(json.dumps(data, indent=1))

    def clear_chat(self, case_id: str) -> dict[str, Any]:
        with self._lock:
            f = self.case_file(case_id)
            f["chat"] = []
            self._save_case_file(case_id, f)
        return {"chat": []}

    def account(self, case_id: str, account: str) -> dict[str, Any]:
        case, _ = self._case(case_id)
        roles = {a["account"]: a["role_text"] for a in case_view(case, None)["accounts"]}
        store, source = self._account_store()
        out = store.profile(account, case.as_of, roles) if store is not None else {"found": False}
        if store is not self.accounts:  # no full history: the bundle holds few accounts and not all their payments
            listed = evidence_profile(case, account, roles)
            if listed["found"] and listed["transactions_before_alert"] >= out.get("transactions_before_alert", 0):
                out, source = listed, "case evidence"
        if not out["found"]:
            out.update(account=account, as_of=case.as_of, recent=[], linked_case_accounts=[],
                       note="" if store is self.accounts else "The account history on this machine does not cover this account, and the case evidence lists no payments for it.")
        out["role_in_case"] = roles.get(account, "mentioned in the evidence")
        out["history_source"] = source
        return out

    def _pair_history(self, case: CaseV3, named: list[str]) -> list:
        """Every payment between two accounts before the alert, from the full history: the finding first, then the facts."""
        from .chat import Fact, _n
        if not self.accounts.available():
            return []  # the case evidence covers the sender and receiver
        snd, rcv = str(case.alert.get("from_account")), str(case.alert.get("to_account"))
        a, b = [{"sender": snd, "receiver": rcv}.get(x, x) for x in named] if named else (snd, rcv)
        if a == b:
            return []
        pays, week = self.accounts.between(a, b, case.as_of), (datetime.fromisoformat(case.as_of) - timedelta(days=7)).isoformat()
        out, back = [p for p in pays if p["from"] == a], [p for p in pays if p["from"] == b]
        if not pays:
            return [Fact(f"{a} and {b} made no payments to each other before this alert.", ["history"])]
        facts = [Fact(f"There {'was' if len(pays) == 1 else 'were'} {_n(len(pays), 'payment')} between {a} and {b} before this alert.", ["history"])]
        for src, dst, side in ((a, b, out), (b, a, back)):
            if not side:
                facts.append(Fact(f"{src} never paid {dst} before this alert", ["history"]))
            elif len(side) == 1:
                facts.append(Fact(f"{src} paid {dst} once: {side[0]['amount']:,.2f} {side[0]['currency']} by {side[0]['format']} on {side[0]['time'].replace('T', ' ')[:16]}", ["history"]))
            else:
                total = f", {sum(p['amount'] for p in side):,.2f} {side[0]['currency']} in total" if len({p["currency"] for p in side}) == 1 and len(side) > 1 else ""
                facts.append(Fact(f"{src} paid {dst} {_n(len(side), 'time')}{total}; {sum(p['time'] >= week for p in side)} of them in the last 7 days; the latest was "
                                  f"{side[0]['amount']:,.2f} {side[0]['currency']} by {side[0]['format']} on {side[0]['time'].replace('T', ' ')[:16]}", ["history"]))
        return facts

    def _account_facts(self, case_id: str, account: str) -> list:
        """Facts about one account named in a question, from the same profile the Accounts tab shows."""
        from .chat import Fact
        p = self.account(case_id, account)
        if not p["found"]:
            return [Fact(f"Account {account}: no transactions before the alert are available", ["history"])]
        out = [Fact(f"Account {account} is the {p['role_in_case']}" if p["role_in_case"].startswith(("sender", "receiver")) else f"Account {account}'s role in this case: {p['role_in_case']}", ["history"])]
        for side, word in (("sent", "sent"), ("received", "received")):
            x = p.get(side) or {}
            if not x.get("total"):
                out.append(Fact(f"Account {account} {word} no payments before the alert that are visible here", ["history"]))
                continue
            text = f"Account {account} {word} {x['total']} payments before the alert"
            if x.get("last_7d") is not None:
                text += f", {x['last_7d']} in the last 7 days and {x['last_24h']} in 24 h"
            text += f", with {x['counterparties']} counterpart{'y' if x['counterparties'] == 1 else 'ies'}"
            if x.get("median_amount") is not None:
                text += f"; median {x['median_amount']:,.2f} {x['main_currency']}, largest {x['largest_amount']:,.2f} {x['main_currency']}"
            out.append(Fact(text, ["history"]))
        if p.get("partial"):
            out.append(Fact(f"Account {account}: {p['note']}", ["history"]))
        return out

    @staticmethod
    def _chat_model(spec: str, max_tokens: int = 320):
        from .backends import _post
        base, _, rest = spec.removeprefix("openai:").partition(",")
        opts = dict(p.split("=", 1) for p in rest.split(",") if "=" in p)
        url, model, key = base.rstrip("/") + "/chat/completions", opts.get("model", "base"), os.getenv("V3_API_KEY", "local")

        def generate(msgs, schema=None, calls=None):
            payload = {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0}
            if schema is not None:
                payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}}
            t0 = time.perf_counter()
            data = _post(url, payload, {"Authorization": f"Bearer {key}"}, 300)
            if calls is not None:  # the server's own record of the call, shown under the answer
                usage = data.get("usage") or {}
                calls.append({"id": data.get("id"), "model": data.get("model"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              "seconds": round(time.perf_counter() - t0, 2), "prompt_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens")})
            return data["choices"][0]["message"]["content"]
        return generate

    def _stand_out(self, case: CaseV3) -> dict[str, Any]:
        """The model's own "what stands out" next to a live report. A failure here never loses the report itself."""
        from .chat import stand_out
        spec = os.getenv("V3_CHAT_BACKEND", "")
        if not spec:
            return {"error": "V3_CHAT_BACKEND is not set"}
        t0 = time.perf_counter()
        try:
            if self._writer is None:
                self._writer = self._chat_model(spec, max_tokens=900)
            out = stand_out(self._writer, case, case_view(case, None, self._inflows(case))["normal_vs_now"])
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}
        return {**out, "latency_s": round(time.perf_counter() - t0, 2)}

    def ask(self, case_id: str, question: str, history: Optional[list] = None) -> dict[str, Any]:
        from .chat import ACCOUNT_ID, _topic, ask, local_ask, pair_accounts

        detail = self.case_detail(case_id)
        case, _ = self._case(case_id)
        # no investigator report yet on a live case: answer from the evidence only
        report = None if detail["source"] != "dev" and detail["primary"] == "rules" else detail["reports"][detail["primary"]]["report"]
        checks, steps = detail["view"]["normal_vs_now"], detail["view"]["next_steps"]
        extra = [f for acc in dict.fromkeys(ACCOUNT_ID.findall(question.upper())) for f in self._account_facts(case_id, acc)] if _topic(question) in ("open", "account") else []
        if _topic(question) == "pair":
            extra = self._pair_history(case, pair_accounts(question))
        t0 = time.perf_counter()
        saved = detail["chat"]
        if history is None:  # the server keeps the conversation; the client only sends the question
            history = [{"role": t["role"], "content": t["content"]} for t in saved]

        # Prefer the configured Modal/compatible endpoint, but keep the Ask tab
        # useful when that optional service is stopped. The local answer is
        # generated only from this case's report and verified evidence.
        spec = os.getenv("V3_CHAT_BACKEND", "")
        if spec:
            try:
                if self._chat is None:
                    self._chat = self._chat_model(spec, max_tokens=900)
                calls: list[dict] = []
                out = ask(lambda msgs, schema=None: self._chat(msgs, schema, calls), case, report, checks, question, history, steps, extra)
                out["mode"], out["calls"] = "modal", calls
                for c in calls:
                    print(f"ask {case_id}: LLM call {c['id']} model={c['model']} {c['prompt_tokens']} tokens in, {c['output_tokens']} out, {c['seconds']} s, {c['at']}", flush=True)
            except Exception as exc:
                out = local_ask(case, report, checks, question, history, steps, extra)
                out["mode"] = "local-fallback"
                out["fallback_reason"] = str(exc)
        else:
            out = local_ask(case, report, checks, question, history, steps, extra)
        out["latency_s"] = round(time.perf_counter() - t0, 2)
        with self._lock:
            f = self.case_file(case_id)
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            f["chat"] = f.get("chat", []) + [{"role": "user", "content": question, "at": now},
                                             {"role": "assistant", "content": out["answer"], "at": now, "meta": out}]
            self._save_case_file(case_id, f)
        return out


def report_summary(report: ReportV3) -> dict[str, Any]:
    return {"verdict": report.final_verdict(), "pattern": report.assessment.pattern, "risk": report.assessment.risk_level}
