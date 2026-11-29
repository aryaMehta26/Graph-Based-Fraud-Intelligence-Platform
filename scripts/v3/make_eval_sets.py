"""Create the dev, dev_mini and frozen test evaluation sets (#40).

    python scripts/v3/make_eval_sets.py            # writes data/v3/eval_sets/{dev,dev_mini,test}.json

Reads the built cases (artifacts/v3/cases/, from build_cases.py). Refuses to overwrite an existing
frozen test manifest unless --replace-frozen-test is given; the test set must not change after it
is tagged.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.aml.v3.eval_sets import load_set, make_manifest, stratified_sample  # noqa: E402
from src.aml.v3.schemas import CaseV3  # noqa: E402


def read(split, cases_dir):
    cases = {c.case_id: c for c in (CaseV3.from_dict(json.loads(l)) for l in open(cases_dir / f"{split}_cases.jsonl"))}
    labels = {l["case_id"]: l for l in (json.loads(x) for x in open(cases_dir / f"{split}_labels.jsonl"))}
    return cases, labels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=ROOT / "artifacts" / "v3" / "cases")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "v3" / "eval_sets")
    ap.add_argument("--dev", type=int, default=400)
    ap.add_argument("--dev-mini", type=int, default=50)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--replace-frozen-test", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "test.json").exists() and not args.replace_frozen_test:
        raise SystemExit("data/v3/eval_sets/test.json exists and is frozen; it is not regenerated")
    build = json.loads((args.cases / "manifest.json").read_text())

    plan = [("dev", "val", args.dev, None, False, "development: prompts, thresholds, all tuning"),
            ("dev_mini", "val", args.dev_mini, "dev", False, "GPU smoke test before a full run (subset of dev)"),
            ("test", "test", args.test, None, True, "frozen final evaluation, run once in #50")]
    chosen = {}
    for name, split, n, parent, frozen, purpose in plan:
        cases, labels = read(split, args.cases)
        pool = chosen[parent] if parent else sorted(cases)
        is_l = {i: bool(labels[i]["is_laundering"]) for i in pool}
        ids = stratified_sample(pool, is_l, n, args.seed)
        chosen[name] = ids
        m = make_manifest(name, split, [cases[i] for i in ids], [labels[i] for i in ids], seed=args.seed,
                          population=len(cases), population_laundering=sum(l["is_laundering"] for l in labels.values()),
                          frozen=frozen, build_manifest=build, parent=parent, purpose=purpose)
        path = args.out / f"{name}.json"
        path.write_text(json.dumps(m, indent=1) + "\n")
        load_set(path, args.cases)  # round trip: the rebuilt cases match the recorded hashes
        share = 100 * m["n_laundering"] / m["n_cases"]
        pop = 100 * m["population_laundering"] / m["population_alerts"]
        print(f"{name:9} {split:5} {m['n_cases']:4} cases: {m['n_laundering']} laundering ({share:.1f}%) / "
              f"{m['n_legitimate']} legitimate   [split alerts: {m['population_alerts']:,}, {pop:.1f}% laundering]")
        print(f"          patterns: {m['pattern_counts']}")
        print(f"          content {m['hashes']['case_content'][:23]}...  ids {m['hashes']['case_ids'][:23]}...")
    assert set(chosen["dev_mini"]) <= set(chosen["dev"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
