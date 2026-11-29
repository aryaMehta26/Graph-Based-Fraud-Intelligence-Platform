"""Investigator v3 contracts: the case the model receives, the report it returns,
and the results file every final number comes from.

Who fills what:
- Code fills the case (alert, detector score, SHAP explanation, evidence items),
  the report's detector and why_flagged.detector_explanation, its verification
  and its provenance.
- The model fills only MODEL_OUTPUT_SCHEMA: assessment, behavioural
  explanation, supporting and contradicting claims, missing information and
  recommended actions. Every claim must cite evidence IDs from the case.

Ground-truth labels never appear in a case. They live in CaseLabels, which only
the evaluator reads.

Standard library only, so the app, training and evaluation code can all import it.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from typing import Any, Optional

SCHEMA_VERSION = "v3.0"

IBM_PATTERNS = ("FAN_IN", "FAN_OUT", "CYCLE", "STACK", "SCATTER_GATHER", "GATHER_SCATTER", "BIPARTITE", "RANDOM")
PATTERNS = IBM_PATTERNS + ("EMERGING_UNKNOWN", "NONE")
VERDICTS = ("SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE")
RISK_LEVELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
DETECTOR_DECISIONS = ("SUSPICIOUS", "LEGITIMATE")
SPLITS = ("train", "val", "dev", "test", "live")
STRUCTURAL_CHECKS = ("supports", "contradicts", "inconclusive")
ABLATION_VARIANTS = ("A", "B", "C", "D", "E")

# Evidence kinds produced by retrieval (#41), in drop order: when the token
# budget is exceeded, the highest-numbered priority is dropped first.
EVIDENCE_KINDS = {
    "alert_transaction": 0,
    "sender_history": 1,
    "receiver_history": 1,
    "repeated_pair": 2,
    "counterparty_counts": 2,
    "flow_path_in": 3,
    "flow_path_out": 3,
    "pass_through": 3,
    "cycle_indicator": 3,
    "new_counterparty": 4,
    "peer_comparison": 5,
}

# Keys that would leak the label into model input. Matched after lower-casing
# and replacing spaces with underscores.
LABEL_KEYS = {
    "is_laundering", "laundering", "label", "fraud_label", "ground_truth",
    "pattern_type", "typology_label", "community_fraud_rate", "fraud_rate",
}


def _norm_key(key: Any) -> str:
    return str(key).strip().lower().replace(" ", "_").replace("-", "_")


def _parse_time(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00").replace("/", "-"))
    except ValueError:
        return None


def _label_paths(value: Any, path: str = "") -> list[str]:
    """Return the paths of label-like keys anywhere inside a nested value."""
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            here = f"{path}.{key}" if path else str(key)
            if _norm_key(key) in LABEL_KEYS:
                found.append(here)
            found.extend(_label_paths(item, here))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            found.extend(_label_paths(item, f"{path}[{i}]"))
    return found


def _from_dict(cls, data: dict[str, Any]):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


# ---------------------------------------------------------------- shared parts

@dataclass
class Detector:
    model: str
    score: float
    threshold: float
    decision: str = "SUSPICIOUS"
    calibrated_probability: Optional[float] = None

    def validate(self) -> list[str]:
        errors = []
        if self.decision not in DETECTOR_DECISIONS:
            errors.append(f"detector.decision must be one of {DETECTOR_DECISIONS}")
        for name in ("score", "threshold", "calibrated_probability"):
            value = getattr(self, name)
            if value is not None and not (isinstance(value, (int, float)) and 0.0 <= value <= 1.0):
                errors.append(f"detector.{name} must be a number in [0, 1]")
        return errors


@dataclass
class ShapContribution:
    """One M4 feature contribution, computed by code with pred_contribs (#42)."""
    feature: str
    value: Any
    shap: float
    plain: str

    def validate(self) -> list[str]:
        errors = []
        if not self.feature:
            errors.append("shap contribution needs a feature name")
        if not isinstance(self.shap, (int, float)):
            errors.append(f"shap value for {self.feature} must be a number")
        if not self.plain:
            errors.append(f"shap contribution {self.feature} needs a plain-language description")
        return errors


@dataclass
class Claim:
    claim: str
    evidence_ids: list[str] = field(default_factory=list)

    def validate(self, where: str) -> list[str]:
        errors = []
        if not self.claim:
            errors.append(f"{where}: empty claim")
        if not self.evidence_ids:
            errors.append(f"{where}: claim cites no evidence")
        return errors


# ---------------------------------------------------------------- case v3

@dataclass
class EvidenceItem:
    """One retrieved fact. `id` is what the model cites; `tx_ids` are the
    transactions it is built from, so a citation can be traced to raw rows."""
    id: str
    kind: str
    data: dict[str, Any]
    as_of: str
    tx_ids: list[str] = field(default_factory=list)
    tokens: int = 0

    @property
    def priority(self) -> int:
        return EVIDENCE_KINDS.get(self.kind, 99)


@dataclass
class Budget:
    max_tokens: int = 6000
    used_tokens: int = 0
    dropped_ids: list[str] = field(default_factory=list)


@dataclass
class Knowledge:
    version: str
    text: str


@dataclass
class CaseV3:
    case_id: str
    split: str
    as_of: str
    alert: dict[str, Any]
    detector: Detector
    detector_explanation: list[ShapContribution]
    evidence: list[EvidenceItem]
    knowledge: Optional[Knowledge] = None
    budget: Budget = field(default_factory=Budget)
    provenance: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def evidence_ids(self) -> set[str]:
        return {item.id for item in self.evidence}

    def cited_tx_ids(self) -> set[str]:
        ids = set()
        for item in self.evidence:
            ids.update(item.tx_ids)
        return ids

    def validate(self) -> list[str]:
        errors = []
        if self.split not in SPLITS:
            errors.append(f"split must be one of {SPLITS}")
        cutoff = _parse_time(self.as_of)
        if cutoff is None:
            errors.append("as_of must be an ISO timestamp")
        if not self.alert.get("tx_id"):
            errors.append("alert needs a tx_id")
        errors += self.detector.validate()
        if not self.detector_explanation:
            errors.append("detector_explanation (why flagged) is mandatory")
        for contribution in self.detector_explanation:
            errors += contribution.validate()
        seen = set()
        for item in self.evidence:
            if item.id in seen:
                errors.append(f"duplicate evidence id {item.id}")
            seen.add(item.id)
            if item.kind not in EVIDENCE_KINDS:
                errors.append(f"{item.id}: unknown evidence kind {item.kind}")
            item_time = _parse_time(item.as_of)
            if item_time is None:
                errors.append(f"{item.id}: as_of must be an ISO timestamp")
            elif cutoff is not None and item_time > cutoff:
                errors.append(f"{item.id}: evidence after the alert time (leak)")
        if not any(item.kind == "alert_transaction" for item in self.evidence):
            errors.append("evidence must include the alert_transaction item")
        leaks = _label_paths(self.model_input())
        errors += [f"label-like field in model input: {path}" for path in leaks]
        return errors

    def model_input(self) -> dict[str, Any]:
        """What the model receives. Provenance stays out of the prompt."""
        data = {
            "case_id": self.case_id,
            "as_of": self.as_of,
            "alert": self.alert,
            "detector": asdict(self.detector),
            "why_flagged": [asdict(c) for c in self.detector_explanation],
            "evidence": [{"id": e.id, "kind": e.kind, "as_of": e.as_of, "data": e.data} for e in self.evidence],
        }
        if self.knowledge:
            data["typology_knowledge"] = {"version": self.knowledge.version, "text": self.knowledge.text}
        return data

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CaseV3":
        data = dict(data)
        data["detector"] = _from_dict(Detector, data["detector"])
        data["detector_explanation"] = [_from_dict(ShapContribution, c) for c in data.get("detector_explanation", [])]
        data["evidence"] = [_from_dict(EvidenceItem, e) for e in data.get("evidence", [])]
        if data.get("knowledge"):
            data["knowledge"] = _from_dict(Knowledge, data["knowledge"])
        data["budget"] = _from_dict(Budget, data.get("budget") or {})
        return _from_dict(cls, data)


@dataclass
class CaseLabels:
    """Evaluator-only ground truth. Never passed to retrieval or the model."""
    case_id: str
    is_laundering: bool
    pattern: Optional[str] = None
    attempt_id: Optional[str] = None
    group: Optional[str] = None  # e.g. true_alert, look_alike, insufficient
    target_verdict: Optional[str] = None  # from the evidence rubric, kept apart from the label

    def validate(self) -> list[str]:
        errors = []
        if self.pattern is not None and self.pattern not in PATTERNS:
            errors.append("labels.pattern is not a known pattern")
        if self.target_verdict is not None and self.target_verdict not in VERDICTS:
            errors.append("labels.target_verdict is not a known verdict")
        return errors


# ---------------------------------------------------------------- report v3

# JSON Schema for the part the model writes. Backends pass it to constrained
# decoding (vLLM structured output); validation still runs afterwards.
_CLAIM = {
    "type": "object",
    "properties": {
        "claim": {"type": "string", "minLength": 1},
        "evidence_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    },
    "required": ["claim", "evidence_ids"],
    "additionalProperties": False,
}
MODEL_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "assessment": {
            "type": "object",
            "properties": {
                "verdict": {"enum": list(VERDICTS)},
                "pattern": {"enum": list(PATTERNS)},
                "risk_level": {"enum": list(RISK_LEVELS)},
            },
            "required": ["verdict", "pattern", "risk_level"],
            "additionalProperties": False,
        },
        "behavioral_explanation": {"type": "array", "items": _CLAIM},
        "supporting": {"type": "array", "items": _CLAIM},
        "contradicting": {"type": "array", "items": _CLAIM},
        "missing": {"type": "array", "items": {"type": "string"}},
        "recommended_actions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["assessment", "behavioral_explanation", "supporting", "contradicting", "missing", "recommended_actions"],
    "additionalProperties": False,
}


@dataclass
class Assessment:
    verdict: str
    pattern: str
    risk_level: str

    def validate(self) -> list[str]:
        errors = []
        if self.verdict not in VERDICTS:
            errors.append(f"assessment.verdict must be one of {VERDICTS}")
        if self.pattern not in PATTERNS:
            errors.append("assessment.pattern is not a known pattern")
        if self.risk_level not in RISK_LEVELS:
            errors.append(f"assessment.risk_level must be one of {RISK_LEVELS}")
        return errors


@dataclass
class WhyFlagged:
    detector_explanation: list[ShapContribution]
    behavioral_explanation: list[Claim] = field(default_factory=list)


@dataclass
class Verification:
    citations_valid: int = 0
    citations_invalid: int = 0
    invalid_ids: list[str] = field(default_factory=list)
    structural_check: str = "inconclusive"
    final_verdict: Optional[str] = None
    flags: list[str] = field(default_factory=list)  # e.g. analyst_review_required


@dataclass
class ReportV3:
    case_id: str
    as_of: str
    detector: Detector
    why_flagged: WhyFlagged
    assessment: Assessment
    supporting: list[Claim] = field(default_factory=list)
    contradicting: list[Claim] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    recommended_actions: list[str] = field(default_factory=list)
    verification: Optional[Verification] = None
    provenance: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def claims(self) -> list[Claim]:
        return self.why_flagged.behavioral_explanation + self.supporting + self.contradicting

    def cited_ids(self) -> list[str]:
        return [i for claim in self.claims() for i in claim.evidence_ids]

    def validate(self, case: Optional[CaseV3] = None) -> list[str]:
        """Structural checks. With a case, also checks that every citation
        resolves and that why_flagged matches the code-computed explanation.
        Value-level checks (amounts, structure) belong to the verifier (#45)."""
        errors = self.detector.validate() + self.assessment.validate()
        if not self.why_flagged.detector_explanation:
            errors.append("why_flagged.detector_explanation is mandatory")
        for contribution in self.why_flagged.detector_explanation:
            errors += contribution.validate()
        for name in ("behavioral_explanation", "supporting", "contradicting"):
            items = getattr(self.why_flagged, name) if name == "behavioral_explanation" else getattr(self, name)
            for i, claim in enumerate(items):
                errors += claim.validate(f"{name}[{i}]")
        if self.assessment.verdict == "SUPPORTED" and not self.supporting:
            errors.append("SUPPORTED verdict needs at least one supporting claim")
        if self.verification and self.verification.final_verdict not in (None,) + VERDICTS:
            errors.append("verification.final_verdict is not a known verdict")
        if self.verification and self.verification.structural_check not in STRUCTURAL_CHECKS:
            errors.append(f"verification.structural_check must be one of {STRUCTURAL_CHECKS}")
        if case is not None:
            if case.case_id != self.case_id:
                errors.append("report case_id does not match the case")
            known = case.evidence_ids()
            errors += [f"citation {i} is not in the case evidence" for i in self.cited_ids() if i not in known]
            expected = [(c.feature, c.shap) for c in case.detector_explanation]
            got = [(c.feature, c.shap) for c in self.why_flagged.detector_explanation]
            if got != expected:
                errors.append("why_flagged.detector_explanation differs from the code-computed values")
        return errors

    @classmethod
    def from_model_output(cls, case: CaseV3, output: dict[str, Any] | str,
                          provenance: Optional[dict[str, Any]] = None) -> "ReportV3":
        """Assemble a report: code-owned parts come from the case, the rest from
        the model output. Raises ValueError if the output is not a JSON object
        with the required fields."""
        if isinstance(output, str):
            output = json.loads(output)
        if not isinstance(output, dict):
            raise ValueError("model output must be a JSON object")
        missing = [k for k in MODEL_OUTPUT_SCHEMA["required"] if k not in output]
        if missing:
            raise ValueError(f"model output missing fields: {missing}")
        claims = lambda key: [_from_dict(Claim, c) for c in output.get(key) or []]
        return cls(
            case_id=case.case_id,
            as_of=case.as_of,
            detector=case.detector,
            why_flagged=WhyFlagged(list(case.detector_explanation), claims("behavioral_explanation")),
            assessment=_from_dict(Assessment, output["assessment"]),
            supporting=claims("supporting"),
            contradicting=claims("contradicting"),
            missing=list(output.get("missing") or []),
            recommended_actions=list(output.get("recommended_actions") or []),
            provenance=dict(provenance or {}),
        )

    def final_verdict(self) -> str:
        if self.verification and self.verification.final_verdict:
            return self.verification.final_verdict
        return self.assessment.verdict

    def to_legacy(self) -> dict[str, Any]:
        """Old InvestigationReport fields, so existing pages keep working.
        NOT_SUPPORTED maps to LEGITIMATE for display only; it is advice to the
        analyst, never an automatic close."""
        verdict = self.final_verdict()
        return {
            "decision": "LEGITIMATE" if verdict == "NOT_SUPPORTED" else "SUSPICIOUS",
            "pattern": self.assessment.pattern,
            "risk_level": self.assessment.risk_level,
            "confidence": self.detector.calibrated_probability if self.detector.calibrated_probability is not None else self.detector.score,
            "evidence": [c.claim for c in self.supporting],
            "recommended_actions": list(self.recommended_actions),
            "summary": "; ".join(c.claim for c in self.why_flagged.behavioral_explanation),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReportV3":
        data = dict(data)
        why = data["why_flagged"]
        data["detector"] = _from_dict(Detector, data["detector"])
        data["why_flagged"] = WhyFlagged(
            [_from_dict(ShapContribution, c) for c in why.get("detector_explanation", [])],
            [_from_dict(Claim, c) for c in why.get("behavioral_explanation", [])],
        )
        data["assessment"] = _from_dict(Assessment, data["assessment"])
        for key in ("supporting", "contradicting"):
            data[key] = [_from_dict(Claim, c) for c in data.get(key, [])]
        if data.get("verification"):
            data["verification"] = _from_dict(Verification, data["verification"])
        return _from_dict(cls, data)


# ---------------------------------------------------------------- results file

@dataclass
class Metric:
    value: float
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    n: Optional[int] = None


@dataclass
class RunResult:
    """One evaluated configuration, e.g. ablation variant D on the frozen test set."""
    name: str
    split: str
    n_cases: int
    metrics: dict[str, Metric]
    variant: Optional[str] = None
    backend: Optional[str] = None
    model: Optional[str] = None
    dataset_manifest: Optional[str] = None  # sha256 of the case manifest
    mlflow_run_id: Optional[str] = None
    git_commit: Optional[str] = None

    def validate(self) -> list[str]:
        errors = []
        if self.split not in SPLITS:
            errors.append(f"{self.name}: split must be one of {SPLITS}")
        if self.variant is not None and self.variant not in ABLATION_VARIANTS:
            errors.append(f"{self.name}: variant must be one of {ABLATION_VARIANTS}")
        for key, metric in self.metrics.items():
            lo, hi = metric.ci_low, metric.ci_high
            if lo is not None and hi is not None and not (lo <= metric.value <= hi):
                errors.append(f"{self.name}.{key}: value outside its confidence interval")
        return errors


@dataclass
class ResultsFile:
    """The single file the report, slides, poster and app read numbers from."""
    created_at: str
    runs: list[RunResult] = field(default_factory=list)
    frozen: bool = False
    notes: str = ""
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> list[str]:
        errors = []
        names = [run.name for run in self.runs]
        errors += [f"duplicate run name {n}" for n in sorted(set(names)) if names.count(n) > 1]
        for run in self.runs:
            errors += run.validate()
        if self.frozen and any(run.split == "test" and not run.dataset_manifest for run in self.runs):
            errors.append("frozen test runs must record their dataset manifest hash")
        return errors

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "ResultsFile":
        data = json.loads(text)
        runs = []
        for run in data.get("runs", []):
            run = dict(run)
            run["metrics"] = {k: _from_dict(Metric, m) for k, m in run.get("metrics", {}).items()}
            runs.append(_from_dict(RunResult, run))
        data["runs"] = runs
        return _from_dict(cls, data)
