"""Dev and frozen test evaluation sets drawn from real M4 alerts (#40).

An evaluation set is a list of case ids plus hashes, stored as a small JSON manifest under
data/v3/eval_sets/ and committed to git. The cases themselves stay in the gitignored
artifacts/v3/cases/ and are rebuilt by scripts/v3/build_cases.py; loading a set checks that the
rebuilt cases are byte-for-byte what the manifest recorded.

Sampling keeps the alert distribution M4 produces: within a split, laundering and legitimate
alerts are drawn in their real proportion (stratified on the label, fixed seed). The label is
used only to keep that proportion; it never reaches a case.

  dev       400 val alerts   tuning, prompt and threshold choices, all development runs
  dev_mini   50 val alerts   GPU smoke test before a full run (a subset of dev)
  test      500 test alerts  frozen: tagged in git before any model sees it, run once in #50
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Optional, Sequence

from .schemas import CaseV3

EVAL_SETS_VERSION = "eval-sets-v1"


def _sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def case_content_hash(case: CaseV3) -> str:
    """Hash of what the model sees (model_input), canonical JSON."""
    return _sha(json.dumps(case.model_input(), sort_keys=True, separators=(",", ":"), default=str))


def ids_hash(case_ids: Sequence[str]) -> str:
    return _sha("\n".join(sorted(case_ids)))


def set_content_hash(cases: Sequence[CaseV3]) -> str:
    return _sha("\n".join(case_content_hash(c) for c in sorted(cases, key=lambda c: c.case_id)))


def labels_hash(labels: Sequence[dict]) -> str:
    return _sha("\n".join(json.dumps(l, sort_keys=True) for l in sorted(labels, key=lambda l: l["case_id"])))


def stratified_sample(case_ids: Sequence[str], is_laundering: dict[str, bool], n: int, seed: int) -> list[str]:
    """n ids keeping the laundering / legitimate proportion of case_ids (largest-remainder rounding)."""
    ids = sorted(case_ids)
    if n >= len(ids):
        return ids
    groups = {g: [i for i in ids if is_laundering[i] == g] for g in (True, False)}
    exact = {g: n * len(v) / len(ids) for g, v in groups.items()}
    take = {g: int(x) for g, x in exact.items()}
    for g in sorted(groups, key=lambda g: exact[g] - take[g], reverse=True)[: n - sum(take.values())]:
        take[g] += 1
    rng = random.Random(seed)
    chosen = []
    for g in (True, False):
        chosen += rng.sample(groups[g], take[g])
    return sorted(chosen)


def make_manifest(name: str, split: str, cases: Sequence[CaseV3], labels: Sequence[dict], *,
                  seed: int, population: int, population_laundering: int, frozen: bool,
                  build_manifest: dict[str, Any], parent: Optional[str] = None, purpose: str = "") -> dict[str, Any]:
    from collections import Counter

    patterns = Counter((l["pattern"] or "UNDOCUMENTED") if l["is_laundering"] else "LEGITIMATE" for l in labels)
    return {
        "name": name, "version": EVAL_SETS_VERSION, "split": split, "purpose": purpose, "frozen": frozen,
        "parent": parent, "seed": seed, "sampling": "stratified on the label, proportional to the split's alerts",
        "population_alerts": population, "population_laundering": population_laundering,
        "n_cases": len(cases), "n_laundering": sum(1 for l in labels if l["is_laundering"]),
        "n_legitimate": sum(1 for l in labels if not l["is_laundering"]),
        "pattern_counts": dict(sorted(patterns.items(), key=lambda kv: -kv[1])),
        "case_ids": sorted(c.case_id for c in cases),
        "hashes": {"case_ids": ids_hash([c.case_id for c in cases]), "case_content": set_content_hash(cases),
                   "labels": labels_hash(labels)},
        "built_from": {"case_builder": build_manifest.get("case_builder"), "detector": build_manifest.get("detector"),
                       "threshold": build_manifest.get("threshold"),
                       "data": {k: v.get("sha256") for k, v in build_manifest.get("inputs", {}).items()
                                if isinstance(v, dict) and "sha256" in v},
                       "model": build_manifest.get("inputs", {}).get("model")},
    }


def load_set(manifest_path: Path, cases_dir: Path) -> tuple[dict, list[CaseV3], dict[str, dict]]:
    """The manifest, its cases and labels. Raises if the rebuilt cases differ from what was recorded."""
    manifest = json.loads(Path(manifest_path).read_text())
    wanted = set(manifest["case_ids"])
    split = manifest["split"]
    cases = [c for c in (CaseV3.from_dict(json.loads(line)) for line in open(Path(cases_dir) / f"{split}_cases.jsonl"))
             if c.case_id in wanted]
    labels = {}
    for line in open(Path(cases_dir) / f"{split}_labels.jsonl"):
        lab = json.loads(line)
        if lab["case_id"] in wanted:
            labels[lab["case_id"]] = lab
    problems = []
    if {c.case_id for c in cases} != wanted:
        problems.append(f"{len(wanted - {c.case_id for c in cases})} case ids of the set are missing from the built cases")
    elif set_content_hash(cases) != manifest["hashes"]["case_content"]:
        problems.append("the built cases differ from the ones recorded in the manifest (rebuilt with other data or code?)")
    if labels_hash(list(labels.values())) != manifest["hashes"]["labels"]:
        problems.append("labels differ from the manifest")
    if problems:
        raise ValueError(f"{manifest['name']}: " + "; ".join(problems))
    return manifest, sorted(cases, key=lambda c: c.case_id), labels
