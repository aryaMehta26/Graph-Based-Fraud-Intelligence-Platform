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

from .evaluation import ModelInvestigator, RulesInvestigator
from .schemas import CaseV3, ReportV3
from .targets import eval_targets

# saved dev runs shown in the dashboard: label -> report file under <reports_dir>
SAVED_RUNS = {
    "llama-dropout": ("llama31-8b-v3-dropout_dev.jsonl", "Llama 3.1 8B v3, score dropout (best on dev)"),
    "llama-v3": ("llama31-8b-v3_dev.jsonl", "Llama 3.1 8B v3 (score always shown)"),
}


def _alert_key(time_: str, sender: str, receiver: str, amount: float) -> tuple:
    return (str(time_)[:16].replace(" ", "T"), str(sender), str(receiver), round(float(amount), 2))


class V3Service:
    def __init__(self, artifacts: Path, eval_sets: Path, reports_dir: Optional[Path] = None,
                 llm_backend: Optional[str] = None):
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
        self._rules = RulesInvestigator()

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
        return {"llm_enabled": bool(self.llm_backend_spec), "saved_runs": {k: v[1] for k, v in SAVED_RUNS.items()},
                "replay_cases": len(self._replay)}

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
        detail = {"case_id": case_id, "source": source, "case": case.model_input(), "reports": reports}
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
        return {"case_id": case_id, "investigator": investigator, "report": report.to_dict(), "attempts": attempts,
                "latency_s": round(time.perf_counter() - t0, 2)}


def report_summary(report: ReportV3) -> dict[str, Any]:
    return {"verdict": report.final_verdict(), "pattern": report.assessment.pattern, "risk": report.assessment.risk_level}
