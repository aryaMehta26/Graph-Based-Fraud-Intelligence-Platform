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

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from .case_view import case_view, priority
from .evaluation import ModelInvestigator, RulesInvestigator
from .schemas import CaseV3, ReportV3
from .targets import eval_targets

# saved dev runs shown in the dashboard: label -> report file under <reports_dir>
SAVED_RUNS = {
    "llama-dropout": ("llama31-8b-v3-dropout_dev.jsonl", "Llama 3.1 8B v3, score dropout (best on dev)"),
    "llama-v3": ("llama31-8b-v3_dev.jsonl", "Llama 3.1 8B v3 (score always shown)"),
}
# final model's saved reports on the frozen test sample (500 cases); some replay alerts are in it
TEST_RUN = ("final_modal/v3/reports/llama31-8b-v3-dropout_test.jsonl", "Llama 3.1 8B v3, score dropout (final model, saved test run)")
LIVE_LABEL = "Llama 3.1 8B v3, score dropout (final model, run from the dashboard)"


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
        self._rules = RulesInvestigator()
        self.decisions_path = self.artifacts / "decisions.json"
        self.live_reports = self.artifacts / "live_reports"  # one JSON per case: final-model runs started from the dashboard
        self._test_saved: Optional[dict[str, dict]] = None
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
        if case_id in self._dev:
            return self._dev[case_id], "dev"
        if case_id in self._replay:
            return self._replay[case_id], "replay"
        raise KeyError(f"unknown case {case_id}")

    def status(self) -> dict[str, Any]:
        _, account_source = self._account_store()
        return {"llm_enabled": bool(self.llm_backend_spec), "chat_enabled": True,
                "chat_mode": "modal" if os.getenv("V3_CHAT_BACKEND") else "local",
                "account_history": account_source,
                "saved_runs": {k: v[1] for k, v in SAVED_RUNS.items()}, "replay_cases": len(self._replay)}

    def list_cases(self, source: str = "dev") -> list[dict[str, Any]]:
        with self._lock:
            self._load_dev()
        cases = self._dev if source == "dev" else self._replay
        out = []
        for cid, c in sorted(cases.items(), key=lambda kv: kv[1].as_of):
            row = {"case_id": cid, "as_of": c.as_of, "from": c.alert.get("from_account"), "to": c.alert.get("to_account"),
                   "amount": c.alert.get("amount_paid"), "currency": c.alert.get("payment_currency"),
                   "format": c.alert.get("payment_format"), "score": c.detector.score,
                   "rules": self._rules.investigate(c)[0].final_verdict()}
            if source == "dev":
                lab = self._labels[cid]
                row.update({"is_laundering": bool(lab["is_laundering"]), "pattern": lab.get("pattern"),
                            "target_verdict": self._targets[cid]["target_verdict"]})
                for run, reports in self._saved.items():
                    if cid in reports:
                        row[run] = reports[cid]["report"]["verification"]["final_verdict"]
            out.append(row)
        return out

    def _test_run(self) -> dict[str, dict]:
        if self._test_saved is None:
            path = self.artifacts / TEST_RUN[0]
            self._test_saved = {(d := json.loads(line))["case_id"]: d for line in open(path)} if path.exists() else {}
        return self._test_saved

    def _live_report(self, case_id: str) -> Optional[dict]:
        try:
            return json.loads((self.live_reports / f"{case_id}.json").read_text())
        except (FileNotFoundError, ValueError):
            return None

    def _model_reports(self, case_id: str, source: str) -> dict[str, dict]:
        """Final-model reports for a case, best first: saved dev run, saved test run, then a run from the dashboard."""
        out: dict[str, dict] = {}
        if source == "dev":
            for run, saved in self._saved.items():
                if case_id in saved:
                    d = saved[case_id]
                    out[run] = {"label": SAVED_RUNS[run][1], "report": d["report"], "attempts": d["attempts"], "latency_s": d.get("latency_s")}
        elif case_id in self._test_run():
            d = self._test_run()[case_id]
            out["llama-dropout"] = {"label": TEST_RUN[1], "report": d["report"], "attempts": d["attempts"], "latency_s": d.get("latency_s")}
        live = self._live_report(case_id)
        if live:
            out["llama-live"] = {"label": LIVE_LABEL, "report": live["report"], "attempts": live.get("attempts"),
                                 "latency_s": live.get("latency_s"), "at": live.get("at")}
        return out

    @staticmethod
    def _primary(reports: dict) -> str:
        # the newest run of the final model wins, so "Run again" changes what the analyst sees
        return next((k for k in ("llama-live", "llama-dropout") if k in reports), "rules")

    def case_detail(self, case_id: str) -> dict[str, Any]:
        case, source = self._case(case_id)
        rules, _ = self._rules.investigate(case)
        reports = {"rules": {"label": "Rules (variant A)", "report": rules.to_dict(), "attempts": None, "latency_s": 0.0}}
        reports.update(self._model_reports(case_id, source))
        primary = self._primary(reports)
        main = reports[primary]
        detail = {"case_id": case_id, "source": source, "case": case.model_input(), "reports": reports,
                  "primary": primary,
                  "view": case_view(case, main["report"], self._inflows(case)), "decision": self.decisions().get(case_id),
                  "chat": self.case_file(case_id).get("chat", [])}
        if detail["chat"]:  # re-run the answer checks with the current checker
            from .chat import check_answer
            for t in detail["chat"]:
                if t.get("role") == "assistant" and t.get("meta"):
                    t["meta"]["checks"] = check_answer(case, main["report"], detail["view"]["normal_vs_now"], t["content"])
        if source == "dev":  # labels only for dev; the replay (test period) stays blind
            detail["label"] = {**self._labels[case_id], **self._targets[case_id]}
        return detail

    def investigate(self, case_id: str, investigator: str = "rules") -> dict[str, Any]:
        case, _ = self._case(case_id)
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
        if investigator == "llm":  # keep it: the case's tabs, queue and questions use it from now on
            self.live_reports.mkdir(parents=True, exist_ok=True)
            out["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            (self.live_reports / f"{case_id}.json").write_text(json.dumps(out, indent=1))
        return out


    # ------------------------------------------------------------------ workflow
    def queue(self, source: str = "dev") -> list[dict[str, Any]]:
        """Alerts in the order an analyst should open them: investigator verdict, then risk, then score."""
        rows = self.list_cases(source)
        decisions = self.decisions()
        for r in rows:
            models = self._model_reports(r["case_id"], source)
            best = self._primary(models)
            saved = models.get(best)
            rep = saved["report"] if saved else self._rules.investigate(self._case(r["case_id"])[0])[0].to_dict()
            r["verdict"] = rep["verification"]["final_verdict"] if rep.get("verification") else rep["assessment"]["verdict"]
            r["risk"] = rep["assessment"]["risk_level"]
            r["pattern"] = rep["assessment"]["pattern"] if r["verdict"] == "SUPPORTED" else None
            r["verdict_by"] = best
            r["decision"] = (decisions.get(r["case_id"]) or {}).get("action")
        if source == "replay":
            # The live Overview and Live replay queue are one demo stream. Keep
            # replay rows chronological so the same first alerts are visible in
            # both places; the labelled Dev queue keeps analyst-priority order.
            rows.sort(key=lambda r: (r["as_of"], r["case_id"]))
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
        return store.inflows(str(a.get("from_account")), case.as_of, str(a.get("payment_currency")))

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
        if store is None:
            return {"account": account, "found": False, "as_of": case.as_of,
                    "role_in_case": roles.get(account, "mentioned in the evidence"),
                    "linked_case_accounts": [], "recent": [],
                    "note": "Point-in-time account history is not available in this checkout."}
        out = store.profile(account, case.as_of, roles)
        out["role_in_case"] = roles.get(account, "mentioned in the evidence")
        out["history_source"] = source
        return out

    def ask(self, case_id: str, question: str, history: Optional[list] = None) -> dict[str, Any]:
        from .chat import ask, local_ask

        detail = self.case_detail(case_id)
        case, _ = self._case(case_id)
        report = detail["reports"][detail["primary"]]["report"]
        checks = detail["view"]["normal_vs_now"]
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
                    from .backends import _post
                    base, _, rest = spec.removeprefix("openai:").partition(",")
                    opts = dict(p.split("=", 1) for p in rest.split(",") if "=" in p)
                    url = base.rstrip("/") + "/chat/completions"
                    model = opts.get("model", "base")
                    key = os.getenv("V3_API_KEY", "local")

                    def generate(msgs):
                        data = _post(url, {"model": model, "messages": msgs, "max_tokens": 320, "temperature": 0.0},
                                     {"Authorization": f"Bearer {key}"}, 300)
                        return data["choices"][0]["message"]["content"]

                    self._chat = generate
                out = ask(self._chat, case, report, checks, question, history)
                out["mode"] = "modal"
            except Exception as exc:
                out = local_ask(case, report, checks, question, history)
                out["mode"] = "local-fallback"
                out["fallback_reason"] = str(exc)
        else:
            out = local_ask(case, report, checks, question, history)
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
