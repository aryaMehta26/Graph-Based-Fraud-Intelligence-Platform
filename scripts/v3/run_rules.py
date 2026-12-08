"""Run the rules-only investigator (ablation variant A) over built cases and check the verifier (#45).

For each split:
  1. rules_report() for every case, verified (hard failures must be 0 for the rules themselves)
  2. mutation check: each report is corrupted twice (a made-up citation; a changed number in a
     claim) and the verifier must reject both
  3. verdicts against the evaluator labels: how many laundering alerts are SUPPORTED, how many
     false-positive alerts are NOT_SUPPORTED, pattern accuracy

The test split is frozen until the single final run (#50); it is refused unless
--final-test-run is given.

    python scripts/v3/run_rules.py [--splits val train]
Writes artifacts/v3/reports/A_{split}.jsonl (gitignored).
"""
import argparse
import collections
import copy
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.aml.v3.schemas import CaseV3, Claim  # noqa: E402
from src.aml.v3.verifier import rules_report, verify  # noqa: E402


def mutations(report):
    """Two corrupted copies; the verifier must reject both."""
    bad_cite = copy.deepcopy(report)
    target = (bad_cite.supporting or bad_cite.contradicting)
    if target:
        target[0] = Claim(target[0].claim, target[0].evidence_ids + ["ev_not_in_case"])
    else:
        bad_cite.supporting.append(Claim("Unsupported claim.", ["ev_not_in_case"]))
    bad_number = None
    for claims in (report.supporting, report.contradicting):
        for i, c in enumerate(claims):
            m = re.search(r"(?<![\w.])(\d+)(?![\w.])", c.claim)
            if m:
                bad_number = copy.deepcopy(report)
                changed = str(int(m.group(1)) * 7 + 13)
                getattr(bad_number, "supporting" if claims is report.supporting else "contradicting")[i] = Claim(
                    c.claim[:m.start()] + changed + c.claim[m.end():], c.evidence_ids)
                break
        if bad_number:
            break
    return bad_cite, bad_number


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=ROOT / "artifacts" / "v3" / "cases")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "v3" / "reports")
    ap.add_argument("--splits", nargs="+", default=["val", "train"])
    ap.add_argument("--final-test-run", action="store_true", help="allow the frozen test split (once, in #50)")
    args = ap.parse_args()
    if "test" in args.splits and not args.final_test_run:
        raise SystemExit("the test split is frozen until the final run (#50); pass --final-test-run only then")
    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for split in args.splits:
        t0 = time.time()
        cases = [CaseV3.from_dict(json.loads(l)) for l in open(args.cases / f"{split}_cases.jsonl")]
        labels = {json.loads(l)["case_id"]: json.loads(l) for l in open(args.cases / f"{split}_labels.jsonl")}
        reports = [rules_report(c) for c in cases]
        hard = sum(1 for r in reports if r.provenance["verifier_hard"])
        soft = sum(1 for r in reports if r.provenance["verifier_soft"])
        caught_cite = caught_num = n_num = 0
        for c, r in zip(cases, reports):
            bad_cite, bad_number = mutations(r)
            caught_cite += not verify(c, bad_cite).passed
            if bad_number is not None:
                n_num += 1
                caught_num += not verify(c, bad_number).passed
        with open(args.out / f"A_{split}.jsonl", "w") as f:
            for r in reports:
                f.write(json.dumps(r.to_dict(), separators=(",", ":")) + "\n")

        table = collections.Counter()
        pattern_hits = pattern_n = 0
        for r in reports:
            lab = labels[r.case_id]
            group = "laundering" if lab["is_laundering"] else "legitimate"
            table[(group, r.final_verdict())] += 1
            if lab["is_laundering"] and lab["pattern"] and r.final_verdict() == "SUPPORTED":
                pattern_n += 1
                pattern_hits += r.assessment.pattern == lab["pattern"]
        n_l = sum(v for (g, _), v in table.items() if g == "laundering")
        n_g = sum(v for (g, _), v in table.items() if g == "legitimate")
        print(f"\n== variant A on {split}: {len(cases):,} cases ({n_l:,} laundering, {n_g:,} legitimate)  "
              f"{1000 * (time.time() - t0) / len(cases):.1f} ms per case")
        print(f"{'':12} {'SUPPORTED':>10} {'NOT_SUPP.':>10} {'INSUFF.':>10}")
        for g, n in (("laundering", n_l), ("legitimate", n_g)):
            row = [table[(g, v)] for v in ("SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE")]
            print(f"{g:12} " + " ".join(f"{x:5,} {100 * x / max(n, 1):3.0f}%" for x in row))
        sup = table[("laundering", "SUPPORTED")] + table[("legitimate", "SUPPORTED")]
        print(f"laundering kept (SUPPORTED): {100 * table[('laundering', 'SUPPORTED')] / max(n_l, 1):.1f}%   "
              f"false positives cleared (NOT_SUPPORTED): {100 * table[('legitimate', 'NOT_SUPPORTED')] / max(n_g, 1):.1f}%   "
              f"laundering dismissed (NOT_SUPPORTED): {100 * table[('laundering', 'NOT_SUPPORTED')] / max(n_l, 1):.1f}%")
        print(f"precision of SUPPORTED: {100 * table[('laundering', 'SUPPORTED')] / max(sup, 1):.1f}% "
              f"(alert base rate {100 * n_l / len(cases):.1f}%)   pattern correct when SUPPORTED: "
              f"{100 * pattern_hits / max(pattern_n, 1):.1f}% of {pattern_n:,}")
        print(f"verifier on the rules' own reports: hard failures {hard}, soft warnings {soft}")
        print(f"mutation check: made-up citation caught {caught_cite:,}/{len(cases):,}, "
              f"changed number caught {caught_num:,}/{n_num:,} ({100 * caught_num / max(n_num, 1):.1f}%)")
        # A changed small count can still match another number in the cited item by coincidence,
        # so numbers are held to >= 95% and the rate is reported; citations must be caught every time.
        if hard or caught_cite != len(cases) or caught_num < 0.95 * n_num:
            failed.append(split)
    print("\nPASS" if not failed else f"\nFAIL: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
