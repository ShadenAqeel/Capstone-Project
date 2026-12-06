"""End-to-end pipelines side by side on the development sets, from their newest result files: the fz2 runs that
RESULTS.md reports, and the fz run of the pipeline scored after the freeze.

    python -m nlp.scripts.pipeline_compare

Pipelines: llm-v1 + hybrid (delivered), regex-v2 + rules-tfidf (baselines), regex-v2 + hybrid (what the site runs
without an API key, scored after the freeze). dev_hard is given for part B only (reports d11-d20), as in RESULTS.md.
Per set: correct/n, accuracy, recall of contradicting with counts, and how many gold consistent claims were judged
contradicting. Writes nlp/results/pipeline_compare.json and prints a Markdown table. No claim text is printed.
"""
import json

from nlp.data import REPO_ROOT, read_csv
from nlp.scripts.freeze_tables import SETS, newest

RESULTS = REPO_ROOT / "nlp" / "results"
PIPELINES = {"llm-v1 + hybrid": "fz2-system-llm-hybrid",
             "regex-v2 + rules-tfidf": "fz2-system-regex-rules-tfidf-v4",
             "regex-v2 + hybrid": "fz-system-regex-hybrid"}


def row(which: str, label: str) -> dict:
    path = newest(which, label)
    run = json.loads(path.read_text(encoding="utf-8"))
    details = run["verification_details"]
    if which == "dev_hard":
        part_of = {r["claim_id"]: r["part"] for r in read_csv(REPO_ROOT / "nlp" / which / "dev_claims.csv")}
        details = [d for d in details if part_of.get(d["claim_id"]) == "B"]
    n, correct = len(details), sum(d["predicted"] == d["gold"] for d in details)
    contra = [d for d in details if d["gold"] == "contradicting"]
    consistent = [d for d in details if d["gold"] == "consistent"]
    found = sum(d["predicted"] == "contradicting" for d in contra)
    return {"file": path.name, "commit": run["repo"]["commit"], "dirty": run["repo"]["dirty"],
            "correct": f"{correct}/{n}", "accuracy": round(correct / n, 4) if n else None,
            "contradicting_found": f"{found}/{len(contra)}",
            "recall_contradicting": round(found / len(contra), 4) if contra else None,
            "consistent_judged_contradicting": f"{sum(d['predicted'] == 'contradicting' for d in consistent)}/{len(consistent)}"}


def test_row(path) -> dict:
    """The same counts from a saved test result file, plus how extraction errors fared. Reads only nlp/results."""
    run = json.loads(path.read_text(encoding="utf-8"))
    details = run["verification_details"]
    right = {d["claim_id"] for d in details if d["predicted"] == d["gold"]}
    field_errors = {e["claim_id"] for d in run["extraction_details"] for e in d["field_errors"]}
    contra = [d for d in details if d["gold"] == "contradicting"]
    consistent = [d for d in details if d["gold"] == "consistent"]
    return {"file": path.name, "tag": run["repo"]["final_tag"], "commit": run["repo"]["commit"],
            "dirty": run["repo"]["dirty"], "correct": f"{len(right)}/{len(details)}",
            "contradicting_found": f"{sum(d['predicted'] == 'contradicting' for d in contra)}/{len(contra)}",
            "consistent_judged_contradicting":
                f"{sum(d['predicted'] == 'contradicting' for d in consistent)}/{len(consistent)}",
            "wrong_claims": sorted(d["claim_id"] for d in details if d["claim_id"] not in right),
            "extraction_field_errors": len(field_errors),
            "extraction_field_errors_with_gold_verdict": len(field_errors & right)}


def main() -> dict:
    out = {"what": "end-to-end pipelines on the development sets (dev_hard: part B only) and on the test", "sets": {}}
    for which in SETS:
        out["sets"][which] = {name: row(which, label) for name, label in PIPELINES.items()}
    test_labels = {name: "final-" + label.split("-", 1)[1].replace("-v4", "") for name, label in PIPELINES.items()}
    out["test"] = {name: test_row(newest("test", label)) for name, label in test_labels.items()}
    (RESULTS / "pipeline_compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["| Set | Pipeline | Accuracy (correct/n) | Recall contradicting | Consistent judged contradicting |",
             "|---|---|---|---|---|"]
    for which, block in out["sets"].items():
        name_set = "dev_hard part B" if which == "dev_hard" else which
        for name, r in block.items():
            lines.append(f"| {name_set} | {name} | {r['accuracy']} ({r['correct']}) | {r['recall_contradicting']} "
                         f"({r['contradicting_found']}) | {r['consistent_judged_contradicting']} |")
    print("\n".join(lines))
    return out


if __name__ == "__main__":
    main()
