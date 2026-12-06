"""Wrong verdicts of the fz runs, grouped by cause, for nlp/ERROR_ANALYSIS.md (development sets only).

    python -m nlp.scripts.error_causes [--prefix fz] [--sets dev_hard dev_probe dev_probe2]

dev_probe3 is not listed by default: its errors are not listed anywhere (its u3 verdict reasons were scanned once, for
the two claims part 1c decided).
For each verifier, labeled and end to end, every wrong verdict gets one cause, the first that applies:
  extraction: missed        the claim was not extracted (end to end only)
  extraction: type          extracted with another type than the label (end to end only)
  extraction: value         right type, value differs from the label (end to end only)
  no record found           not_enough_evidence without a record: nothing matched or reached tau
  wrong record              a record was used, but not the gold evidence_ref
  right record, wrong label the gold record was used and the comparison or the model decided wrongly
                            (for a gold not_enough_evidence claim: any record used is listed as wrong record)
The extracted claim is llm-v1's (or regex-v2's for the baseline end to end), taken from the extraction details of the
same result file. Writes nlp/results/freeze_error_causes.json: counts by cause and type, claim ids, no sentence.
"""
import argparse
import json
from collections import Counter

from nlp.data import REPO_ROOT, read_csv
from nlp.schema import values_equal
from nlp.scripts.freeze_tables import VERIFIERS, newest

RESULTS = REPO_ROOT / "nlp" / "results"


def extracted(run: dict) -> dict:
    """claim_id -> (type, value) of the extracted claim, for matched claims with a field error; others are right."""
    return {e["claim_id"]: (e["predicted"]["type"], e["predicted"]["value"])
            for d in run.get("extraction_details", []) for e in d["field_errors"]}


def cause(d: dict, gold: dict, wrong_fields: dict, end_to_end: bool) -> str:
    if d["predicted"] == "missed":
        return "extraction: missed"
    if end_to_end and d["claim_id"] in wrong_fields:
        t, v = wrong_fields[d["claim_id"]]
        if t != gold["claim_type"]:
            return "extraction: type"
        if not values_equal(t, v, gold["claimed_value"]):
            return "extraction: value"
    if d["evidence"] is None:
        return "no record found"
    if (gold["evidence_ref"] or None) != d["evidence"]["ref"]:
        return "wrong record"
    return "right record, wrong label"


def analyse(which: str, prefix: str) -> dict:
    gold = {r["claim_id"]: r for r in read_csv(REPO_ROOT / "nlp" / which / "dev_claims.csv")}
    out = {}
    runs = {f"{name} | labeled": f"{prefix}-{suffix}" for name, suffix in VERIFIERS.items()}
    runs |= {f"{name} | end to end, llm-v1": f"{prefix}-system-llm-{suffix}" for name, suffix in VERIFIERS.items()}
    runs["rules-tfidf (baseline) | end to end, regex-v2"] = f"{prefix}-system-regex-rules-tfidf-v4"
    for key, label in runs.items():
        path = newest(which, label)
        run = json.loads(path.read_text(encoding="utf-8"))
        fields = extracted(run)
        wrong = [d for d in run["verification_details"] if d["predicted"] != d["gold"]]
        listed = [{"claim_id": d["claim_id"], "claim_type": d["claim_type"], "gold": d["gold"], "predicted": d["predicted"],
                   "cause": cause(d, gold[d["claim_id"]], fields, run["mode"] == "predicted")} for d in wrong]
        out[key] = {"file": path.name, "wrong": f"{len(wrong)}/{len(run['verification_details'])}",
                    "by_cause": dict(Counter(x["cause"] for x in listed).most_common()),
                    "claims": listed}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", default="fz2")
    p.add_argument("--sets", nargs="+", default=["dev_hard", "dev_probe", "dev_probe2"])
    a = p.parse_args()
    from nlp.evalkit.run import repo_state
    out = {"what": "wrong verdicts of the freeze runs by cause (development sets; dev_probe3 not listed)",
           "sets": {s: analyse(s, a.prefix) for s in a.sets}, "repo": repo_state()}
    target = RESULTS / "freeze_error_causes.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for s, block in out["sets"].items():
        for key, v in block.items():
            print(s, "|", key, "|", v["wrong"], v["by_cause"])
    print(f"saved: {target}")


if __name__ == "__main__":
    main()
