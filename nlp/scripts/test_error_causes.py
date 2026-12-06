"""Wrong verdicts of the final test runs, grouped by cause, for the test section of nlp/ERROR_ANALYSIS.md.

    python -m nlp.scripts.test_error_causes

Reads only nlp/results/test_error_listing.json (the wrong verdicts with their test evidence, written after the test)
and the test result files it names; never data/test_claims.csv. Same causes and order as nlp.scripts.error_causes:
  extraction: type          extracted with another type than the label (end to end only)
  extraction: value         right type, value differs from the label (end to end only)
  no record found           not_enough_evidence without a record: nothing matched or reached tau
  wrong record              a record was used, but not one the test evidence names
  right record, wrong label a record the test evidence names was used and the comparison or the model decided wrongly
The test evidence is a description ("facts.csv doc_id=...; action_plan; <item, sometimes shortened>; status"), so a
record counts as named when file, report or task, kind and field agree and the record's item starts with the listed one.
Writes nlp/results/test_error_causes.json: counts by cause and claim ids per run.
"""
import json
from collections import Counter

from nlp.data import REPO_ROOT
from nlp.schema import values_equal

RESULTS = REPO_ROOT / "nlp" / "results"
END_TO_END = ("final-system-llm-hybrid", "final-system-regex-rules-tfidf")


def named(test_evidence: str, used: dict) -> bool:
    """Whether the record used is one the test evidence names."""
    file, _, rest = test_evidence.partition(" ")
    if used["file"] != file:
        return False
    parts = [p.strip() for p in rest.split(";")]
    key = parts[0].split("=", 1)[1]
    if file == "reports.csv":                       # "doc_id=X; orig_closing vs rev_closing" -> either field
        doc, _, field = used["ref"].partition(":")
        return doc == key and field in parts[1].split(" vs ")
    if file == "demo_portfolio.csv":                # "task_id=G3; planned_finish"
        return used["ref"] == f"{key}:{parts[1]}"
    doc, kind, item, field = used["ref"].split("|")  # facts.csv: "doc_id=X; kind; item; field"
    return doc == key and kind == parts[1] and field == parts[3] and item.startswith(parts[2])


def cause(row: dict, wrong_fields: dict, end_to_end: bool) -> str:
    if end_to_end and row["claim_id"] in wrong_fields:
        t, v = wrong_fields[row["claim_id"]]
        if t != row["claim_type"]:
            return "extraction: type"
        if not values_equal(t, v, row["claimed_value"]):
            return "extraction: value"
    if row["evidence_used"] is None:
        return "no record found"
    if not named(row["test_evidence"], row["evidence_used"]):
        return "wrong record"
    return "right record, wrong label"


def main() -> None:
    listing = json.loads((RESULTS / "test_error_listing.json").read_text(encoding="utf-8"))
    out = {"source": "test_error_listing.json and the result files it names", "runs": {}}
    for label, entry in listing["verification"].items():
        run = json.loads((RESULTS / entry["result_file"]).read_text(encoding="utf-8"))
        wrong_fields = {e["claim_id"]: (e["predicted"]["type"], e["predicted"]["value"])
                        for d in run.get("extraction_details", []) for e in d["field_errors"]}
        rows = {r["claim_id"]: cause(r, wrong_fields, label in END_TO_END) for r in entry["rows"]}
        out["runs"][label] = {
            "result_file": entry["result_file"],
            "wrong": f"{entry['wrong']}/{entry['of']}",
            "by_cause": dict(Counter(rows.values())),
            "by_cause_and_type": dict(Counter(f"{c} | {r['claim_type']}" for r in entry["rows"]
                                              for c in [rows[r["claim_id"]]])),
            "claims": rows,
        }
    path = RESULTS / "test_error_causes.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path)
    for label, r in out["runs"].items():
        print(label, r["wrong"], r["by_cause"])


if __name__ == "__main__":
    main()
