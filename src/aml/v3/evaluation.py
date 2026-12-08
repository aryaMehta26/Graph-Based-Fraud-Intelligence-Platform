"""Evaluation runner for investigators: metrics with bootstrap confidence intervals (#47).

An investigator turns a CaseV3 into a verified ReportV3. Two kinds exist:
  RulesInvestigator   ablation variant A (no model)
  ModelInvestigator   any backend exposing generate(case, feedback) -> JSON text or dict; the
                      report goes through verify_with_retry (one retry on a failed check)
Stub backends (no GPU) exercise the whole path: ``always_supported_stub`` reproduces the old
Gemma behaviour (SUPPORTED on every alert); ``rules_json_stub`` answers like a model with the
rules' output as JSON and can corrupt its first answer to exercise the retry path.

Metrics are computed on the final (verified) verdict against the evaluator labels:
  laundering alerts kept SUPPORTED (recall), dismissed as NOT_SUPPORTED, false positives cleared
  (specificity), false positives left SUPPORTED (false-positive rate), precision of SUPPORTED,
  balanced accuracy, F1, abstentions, pattern accuracy and macro-F1, citation validity,
  verification failures, retries, analyst-review rate, latency, and the confusion matrix.
Every rate has a 95% percentile bootstrap interval over cases.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .schemas import IBM_PATTERNS, CaseV3, Metric, ReportV3, RunResult
from .verifier import VERIFIER_VERSION, rules_report, verify_with_retry

EVALUATION_VERSION = "evaluation-v3.0"


# ---------------------------------------------------------------------- investigators

class RulesInvestigator:
    name, variant, model, backend = "rules", "A", None, "rules"

    def investigate(self, case: CaseV3) -> tuple[ReportV3, list[dict]]:
        report = rules_report(case)
        return report, [{"attempt": 1, "parsed": True, "hard": report.provenance["verifier_hard"],
                         "soft": report.provenance["verifier_soft"]}]


@dataclass
class ScoreOnlyInvestigator:
    """Control: the verdict comes from the detector score alone (two thresholds fitted on the SFT
    training period). If an LLM does no better than this, it learned to re-threshold the score
    instead of reading the evidence. The report body is the rules report, so it still verifies."""
    low: float
    high: float
    name: str = "score-only"
    variant: Optional[str] = None
    model: Optional[str] = None
    backend: str = "score"

    def verdict(self, score: float) -> str:
        return "SUPPORTED" if score >= self.high else "NOT_SUPPORTED" if score < self.low else "INSUFFICIENT_EVIDENCE"

    def investigate(self, case: CaseV3) -> tuple[ReportV3, list[dict]]:
        from .verifier import verify
        report = rules_report(case)
        v = self.verdict(case.detector.score)
        pattern = report.assessment.pattern if v == "SUPPORTED" and report.assessment.pattern != "NONE" else \
            ("EMERGING_UNKNOWN" if v == "SUPPORTED" else "NONE")
        report.assessment.verdict, report.assessment.pattern = v, pattern
        result = verify(case, report)
        return report, [{"attempt": 1, "parsed": True, "hard": result.hard, "soft": result.soft}]


def fit_score_thresholds(scores: Sequence[float], target_verdicts: Sequence[str], grid: int = 101) -> tuple[float, float, float]:
    """(low, high, agreement): the two score cut-offs that best reproduce the target verdicts."""
    s, t = np.asarray(scores, float), np.asarray(target_verdicts)
    qs = np.unique(np.quantile(s, np.linspace(0, 1, grid)))
    qs = np.append(qs, np.inf)
    best = (0.0, 0.0, -1.0)
    for i, lo in enumerate(qs):
        for hi in qs[i:]:
            pred = np.where(s >= hi, "SUPPORTED", np.where(s < lo, "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE"))
            acc = float((pred == t).mean())
            if acc > best[2]:
                best = (float(lo), float(hi), acc)
    return best


HIDE_OPTIONS = ("score", "reasons")


class _HiddenView(CaseV3):
    """The same case with detector fields left out of the model's input (verification still sees them)."""
    _hide: frozenset = frozenset()

    def model_input(self) -> dict[str, Any]:
        data = super().model_input()
        if "score" in self._hide:
            data["detector"] = {"model": self.detector.model, "decision": self.detector.decision}
        if "reasons" in self._hide:
            data.pop("why_flagged", None)
        return data


def hide_from_model(case: CaseV3, hide: Sequence[str]) -> CaseV3:
    """A view of the case whose prompt omits the detector score ('score') and/or its SHAP reasons
    ('reasons'). Used for the shortcut test and the no-score ablation; the verifier and the report
    keep the full case, so why_flagged and the score still appear in the saved report."""
    bad = set(hide) - set(HIDE_OPTIONS)
    if bad:
        raise ValueError(f"unknown hide option(s) {sorted(bad)}; use {HIDE_OPTIONS}")
    if not hide:
        return case
    from dataclasses import fields as _fields
    view = _HiddenView(**{f.name: getattr(case, f.name) for f in _fields(CaseV3)})
    view._hide = frozenset(hide)
    return view


@dataclass
class ModelInvestigator:
    name: str
    generate: Callable[[CaseV3, Optional[str]], Any]
    variant: Optional[str] = None
    model: Optional[str] = None
    backend: Optional[str] = None
    max_attempts: int = 2
    hide: tuple = ()

    def investigate(self, case: CaseV3) -> tuple[ReportV3, list[dict]]:
        generate = self.generate if not self.hide else \
            (lambda c, feedback=None: self.generate(hide_from_model(c, self.hide), feedback))
        return verify_with_retry(case, generate, self.max_attempts,
                                 {"investigator": self.name, "model": self.model, "backend": self.backend,
                                  "hidden_from_model": list(self.hide)})


def always_supported_stub(case: CaseV3, feedback: Optional[str] = None) -> str:
    """The failure mode of the deployed Gemma v2: SUPPORTED on every alert."""
    return json.dumps({
        "assessment": {"verdict": "SUPPORTED", "pattern": "FAN_OUT", "risk_level": "HIGH"},
        "behavioral_explanation": [{"claim": "The transaction was flagged by the detector.", "evidence_ids": ["ev_alert"]}],
        "supporting": [{"claim": "The detector flagged this payment.", "evidence_ids": ["ev_alert"]}],
        "contradicting": [], "missing": [], "recommended_actions": ["Escalate for review"],
    })


def rules_json_stub(corrupt_first: float = 0.0, seed: int = 0) -> Callable[[CaseV3, Optional[str]], str]:
    """A fake model that answers with the rules' output as JSON. With probability
    ``corrupt_first`` its first answer cites a made-up evidence id (fixed on retry)."""
    rng = random.Random(seed)

    def generate(case: CaseV3, feedback: Optional[str] = None) -> str:
        r = rules_report(case)
        out = {"assessment": {"verdict": r.assessment.verdict, "pattern": r.assessment.pattern,
                              "risk_level": r.assessment.risk_level},
               "behavioral_explanation": [vars(c) for c in r.why_flagged.behavioral_explanation],
               "supporting": [vars(c) for c in r.supporting], "contradicting": [vars(c) for c in r.contradicting],
               "missing": r.missing, "recommended_actions": r.recommended_actions}
        if feedback is None and rng.random() < corrupt_first:
            out["supporting"] = out["supporting"] + [{"claim": "Extra unsupported point.", "evidence_ids": ["ev_invented"]}]
        return json.dumps(out)
    return generate


# ---------------------------------------------------------------------- running

@dataclass
class CaseResult:
    case_id: str
    is_laundering: bool
    pattern_label: Optional[str]
    target_verdict: Optional[str]
    report: ReportV3
    attempts: list[dict]
    latency_s: float
    target_pattern: Optional[str] = None

    @property
    def verdict(self) -> str:
        return self.report.final_verdict()


def run(investigator, cases: Sequence[CaseV3], labels: dict[str, dict],
        progress: Optional[Callable[[int, int], None]] = None, workers: int = 1) -> list[CaseResult]:
    """Investigate every case. With workers > 1 cases are sent concurrently (a vLLM server batches
    them); results keep the input order and latency is still measured per case."""
    def one(case: CaseV3) -> CaseResult:
        lab = labels[case.case_id]
        t0 = time.perf_counter()
        report, attempts = investigator.investigate(case)
        return CaseResult(case.case_id, bool(lab["is_laundering"]), lab.get("pattern"),
                          lab.get("target_verdict"), report, attempts, time.perf_counter() - t0,
                          lab.get("target_pattern"))

    if workers <= 1:
        results = []
        for i, case in enumerate(cases):
            results.append(one(case))
            if progress:
                progress(i + 1, len(cases))
        return results
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, cases))
    if progress:
        progress(len(cases), len(cases))
    return results


# ---------------------------------------------------------------------- metrics

def _arrays(results: Sequence[CaseResult]) -> dict[str, np.ndarray]:
    v = np.array([r.verdict for r in results])
    laundering = np.array([r.is_laundering for r in results])
    cited = [r.report.verification for r in results]
    valid = np.array([(x.citations_valid if x else 0) for x in cited], float)
    invalid = np.array([(x.citations_invalid if x else 0) for x in cited], float)
    flags = [set(x.flags) if x else set() for x in cited]
    return {
        "laundering": laundering,
        "sup": v == "SUPPORTED", "not": v == "NOT_SUPPORTED", "ins": v == "INSUFFICIENT_EVIDENCE",
        "documented": np.array([r.is_laundering and r.pattern_label is not None for r in results]),
        "pattern_ok": np.array([r.report.assessment.pattern == r.pattern_label for r in results]),
        "pred_pattern": np.array([r.report.assessment.pattern if r.verdict == "SUPPORTED" else "NONE" for r in results]),
        "true_pattern": np.array([r.pattern_label or "NONE" for r in results]),
        "has_target": np.array([r.target_verdict is not None for r in results]),
        "target_ok": np.array([r.target_verdict == r.verdict for r in results]),
        # pattern against the rubric's visible pattern, on cases both the rubric and the report call SUPPORTED
        "visible_both": np.array([r.target_verdict == "SUPPORTED" and r.verdict == "SUPPORTED" and r.target_pattern is not None
                                  for r in results]),
        "visible_ok": np.array([r.report.assessment.pattern == r.target_pattern for r in results]),
        "cite_valid": valid, "cite_total": valid + invalid,
        "failed": np.array(["failed_verification" in f for f in flags]),
        "review": np.array(["analyst_review_required" in f for f in flags]),
        "warning": np.array(["verifier_warning" in f for f in flags]),
        "unparsed": np.array(["model_output_invalid" in f for f in flags]),
        "first_ok": np.array([bool(r.attempts) and r.attempts[0].get("parsed", False) and not r.attempts[0].get("hard")
                              for r in results]),
        "retried": np.array([len(r.attempts) > 1 for r in results]),
        "latency": np.array([r.latency_s for r in results]),
    }


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def _macro_f1(true: np.ndarray, pred: np.ndarray) -> float:
    scores = []
    for p in IBM_PATTERNS:
        tp = np.sum((pred == p) & (true == p))
        fp = np.sum((pred == p) & (true != p))
        fn = np.sum((pred != p) & (true == p))
        if tp + fp + fn:
            scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else float("nan")


def _rates(a: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, float]:
    L, sup, nos, ins = a["laundering"][idx], a["sup"][idx], a["not"][idx], a["ins"][idx]
    G = ~L
    nL, nG = L.sum(), G.sum()
    kept = _div((sup & L).sum(), nL)
    cleared = _div((nos & G).sum(), nG)
    precision = _div((sup & L).sum(), sup.sum())
    doc = a["documented"][idx]
    return {
        "laundering_kept_supported": kept,
        "laundering_dismissed_not_supported": _div((nos & L).sum(), nL),
        "laundering_insufficient": _div((ins & L).sum(), nL),
        "false_positives_cleared": cleared,
        "false_positives_left_supported": _div((sup & G).sum(), nG),
        "false_positives_insufficient": _div((ins & G).sum(), nG),
        "precision_supported": precision,
        "f1_supported": _div(2 * precision * kept, precision + kept) if precision == precision and kept == kept else float("nan"),
        "balanced_accuracy": (kept + cleared) / 2 if kept == kept and cleared == cleared else float("nan"),
        "abstention_rate": float(ins.mean()) if len(idx) else float("nan"),
        "pattern_accuracy_when_supported": _div((a["pattern_ok"][idx] & sup & doc).sum(), (sup & doc).sum()),
        "pattern_macro_f1": _macro_f1(a["true_pattern"][idx][doc], a["pred_pattern"][idx][doc]),
        "visible_pattern_accuracy": _div((a["visible_ok"][idx] & a["visible_both"][idx]).sum(), a["visible_both"][idx].sum()),
        "target_verdict_accuracy": _div((a["target_ok"][idx] & a["has_target"][idx]).sum(), a["has_target"][idx].sum()),
        "citation_validity": _div(a["cite_valid"][idx].sum(), a["cite_total"][idx].sum()),
        "failed_verification_rate": float(a["failed"][idx].mean()),
        "first_attempt_pass_rate": float(a["first_ok"][idx].mean()),
        "retry_rate": float(a["retried"][idx].mean()),
        "unparsable_output_rate": float(a["unparsed"][idx].mean()),
        "verifier_warning_rate": float(a["warning"][idx].mean()),
        "analyst_review_rate": float(a["review"][idx].mean()),
        "latency_p50_s": float(np.percentile(a["latency"][idx], 50)),
        "latency_p90_s": float(np.percentile(a["latency"][idx], 90)),
    }


def compute_metrics(results: Sequence[CaseResult], n_boot: int = 1000, seed: int = 0) -> dict[str, Metric]:
    """Point estimates on all cases, 95% percentile-bootstrap intervals over cases, and the
    confusion matrix as counts. Undefined metrics (e.g. no target verdicts yet) are left out."""
    a = _arrays(results)
    n = len(results)
    full = _rates(a, np.arange(n))
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in full}
    for _ in range(n_boot):
        sample = _rates(a, rng.integers(0, n, n))
        for k, v in sample.items():
            if v == v:
                boot[k].append(v)
    denominators = {
        "laundering": int(a["laundering"].sum()), "legitimate": int((~a["laundering"]).sum()),
        "supported": int(a["sup"].sum()), "documented_supported": int((a["sup"] & a["documented"]).sum()),
        "documented": int(a["documented"].sum()), "citations": int(a["cite_total"].sum()),
        "targets": int(a["has_target"].sum()), "visible_both": int(a["visible_both"].sum()),
    }
    count_for = {
        "laundering_": "laundering", "false_positives_": "legitimate", "precision_supported": "supported",
        "f1_supported": "laundering", "pattern_accuracy": "documented_supported", "pattern_macro": "documented",
        "citation": "citations", "target": "targets", "visible_pattern": "visible_both",
    }
    metrics: dict[str, Metric] = {}
    for k, value in full.items():
        if value != value:
            continue
        lo, hi = (np.percentile(boot[k], [2.5, 97.5]) if boot[k] else (value, value))
        lo, hi = min(float(lo), value), max(float(hi), value)
        m = next((denominators[d] for prefix, d in count_for.items() if k.startswith(prefix)), n)
        metrics[k] = Metric(round(value, 6), round(lo, 6), round(hi, 6), m)
    for group, mask in (("laundering", a["laundering"]), ("legitimate", ~a["laundering"])):
        for verdict, key in (("SUPPORTED", "sup"), ("NOT_SUPPORTED", "not"), ("INSUFFICIENT_EVIDENCE", "ins")):
            metrics[f"confusion_{group}_{verdict}"] = Metric(float((mask & a[key]).sum()), n=int(mask.sum()))
    return metrics


# ---------------------------------------------------------------------- results and logging

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def case_ids_sha256(case_ids: Sequence[str]) -> str:
    return "sha256:" + hashlib.sha256("\n".join(case_ids).encode()).hexdigest()


def git_commit(root: Path) -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@dataclass
class RunConfig:
    name: str
    split: str
    variant: Optional[str] = None
    investigator: str = ""
    model: Optional[str] = None
    backend: Optional[str] = None
    sample: Optional[int] = None
    seed: int = 0
    n_boot: int = 1000
    extra: dict[str, Any] = field(default_factory=dict)


def run_result(cfg: RunConfig, results: Sequence[CaseResult], metrics: dict[str, Metric],
               dataset_manifest: str, commit: Optional[str]) -> RunResult:
    return RunResult(name=cfg.name, split=cfg.split, n_cases=len(results), metrics=metrics, variant=cfg.variant,
                     backend=cfg.backend, model=cfg.model, dataset_manifest=dataset_manifest, git_commit=commit)


def log_mlflow(cfg: RunConfig, result: RunResult, artifacts: Sequence[Path], tracking_uri: str,
               experiment: str = "aml-investigator-v3") -> str:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        location = None
        if tracking_uri.startswith("sqlite:///"):
            location = (Path(tracking_uri[len("sqlite:///"):]).parent / "artifacts").resolve().as_uri()
        mlflow.create_experiment(experiment, artifact_location=location)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=cfg.name) as run:
        mlflow.log_params({"split": cfg.split, "variant": cfg.variant, "investigator": cfg.investigator,
                           "model": cfg.model, "backend": cfg.backend, "sample": cfg.sample, "seed": cfg.seed,
                           "n_boot": cfg.n_boot, "n_cases": result.n_cases, **cfg.extra})
        mlflow.set_tags({"dataset_manifest": result.dataset_manifest, "git_commit": result.git_commit,
                         "evaluation": EVALUATION_VERSION, "verifier": VERIFIER_VERSION})
        flat = {}
        for k, m in result.metrics.items():
            flat[k] = m.value
            if m.ci_low is not None and not k.startswith("confusion_"):
                flat[f"{k}_ci_low"], flat[f"{k}_ci_high"] = m.ci_low, m.ci_high
        mlflow.log_metrics(flat)
        for path in artifacts:
            mlflow.log_artifact(str(path))
        return run.info.run_id

