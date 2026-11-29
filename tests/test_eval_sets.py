"""Tests for #40: stratified sampling, manifests and hash-checked loading of evaluation sets."""
import json
from pathlib import Path

import pytest

from test_retrieval import case_for, explainer, store  # noqa: F401  (fixture)
from src.aml.v3.eval_sets import load_set, make_manifest, stratified_sample  # noqa: E402

REPO_SETS = Path(__file__).resolve().parents[1] / "data" / "v3" / "eval_sets"


def test_stratified_sample_keeps_the_proportion_and_is_deterministic():
    ids = [f"c{i:03d}" for i in range(1000)]
    is_l = {i: n % 5 != 0 for n, i in enumerate(ids)}   # 80% laundering
    a = stratified_sample(ids, is_l, 100, seed=7)
    assert len(a) == 100 and sum(is_l[i] for i in a) == 80
    assert a == stratified_sample(list(reversed(ids)), is_l, 100, seed=7)   # input order does not matter
    assert a != stratified_sample(ids, is_l, 100, seed=8)
    odd = stratified_sample(ids, is_l, 7, seed=1)
    assert len(odd) == 7 and sum(is_l[i] for i in odd) in (5, 6)
    assert stratified_sample(ids[:10], is_l, 50, seed=1) == sorted(ids[:10])


@pytest.fixture
def built(explainer, tmp_path):
    s = store()
    cases = [case_for(explainer, s=s, alert=r)[0] for r in (17, 14, 4, 9, 8)]
    labels = [{"case_id": c.case_id, "is_laundering": i % 2 == 0, "pattern": "CYCLE" if i % 2 == 0 else None,
               "attempt_id": None, "group": "alert", "target_verdict": None} for i, c in enumerate(cases)]
    with open(tmp_path / "test_cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c.to_dict()) + "\n")
    with open(tmp_path / "test_labels.jsonl", "w") as f:
        for lab in labels:
            f.write(json.dumps(lab) + "\n")
    m = make_manifest("t", "test", cases[:4], labels[:4], seed=1, population=5, population_laundering=3,
                      frozen=True, build_manifest={"case_builder": "x", "inputs": {}})
    (tmp_path / "t.json").write_text(json.dumps(m))
    return tmp_path, cases, labels


def test_manifest_round_trip(built):
    d, cases, labels = built
    manifest, got, labs = load_set(d / "t.json", d)
    assert [c.case_id for c in got] == sorted(c.case_id for c in cases[:4]) and len(labs) == 4
    assert manifest["n_laundering"] == 2 and manifest["frozen"] is True
    assert manifest["pattern_counts"] == {"CYCLE": 2, "LEGITIMATE": 2}


def test_changed_case_content_is_detected(built):
    d, cases, _ = built
    lines = (d / "test_cases.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["evidence"][0]["data"]["amount_paid"] = 1.0
    lines[0] = json.dumps(first)
    (d / "test_cases.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="differ"):
        load_set(d / "t.json", d)


def test_missing_case_is_detected(built):
    d, _, _ = built
    lines = (d / "test_cases.jsonl").read_text().splitlines()
    (d / "test_cases.jsonl").write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(ValueError, match="missing"):
        load_set(d / "t.json", d)


def test_changed_label_is_detected(built):
    d, _, _ = built
    lines = (d / "test_labels.jsonl").read_text().splitlines()
    lab = json.loads(lines[0])
    lab["is_laundering"] = not lab["is_laundering"]
    lines[0] = json.dumps(lab)
    (d / "test_labels.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="labels"):
        load_set(d / "t.json", d)


@pytest.mark.skipif(not (REPO_SETS / "test.json").exists(), reason="committed eval sets not present")
def test_committed_sets_are_consistent():
    sets = {n: json.loads((REPO_SETS / f"{n}.json").read_text()) for n in ("dev", "dev_mini", "test")}
    assert sets["test"]["frozen"] and not sets["dev"]["frozen"]
    assert set(sets["dev_mini"]["case_ids"]) <= set(sets["dev"]["case_ids"])
    assert all(i.startswith("val_") for i in sets["dev"]["case_ids"])
    assert all(i.startswith("test_") for i in sets["test"]["case_ids"])
    for m in sets.values():
        assert m["n_cases"] == len(m["case_ids"]) == m["n_laundering"] + m["n_legitimate"]
        share, population = m["n_laundering"] / m["n_cases"], m["population_laundering"] / m["population_alerts"]
        assert abs(share - population) < 0.02
