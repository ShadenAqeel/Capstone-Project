"""Split an extraction result by wording: claims written with a dev-only template versus the others.

    python -m nlp.scripts.by_wording nlp/results/<result>.json

A claim counts as correct when it was matched and its type and value are right (the result file's field_errors
lists the matched claims with a wrong type or value; extraction_details lists the missed ones).
Writes <result>_by_wording.json next to the result.
"""
import json
import sys
from pathlib import Path

import yaml

from nlp.data import REPO_ROOT, read_csv

DEV = REPO_ROOT / "nlp" / "dev"


def split(result_path: Path) -> dict:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    templates = yaml.safe_load((DEV / "templates.yaml").read_text(encoding="utf-8"))["templates"]
    dev_only = {w["id"] for wordings in templates.values() for w in wordings if w.get("dev_only")}
    wrong = {e["claim_id"] for d in result["extraction_details"] for e in d["field_errors"]}
    missed = {c for d in result["extraction_details"] for c in d["missed"]}
    out = {}
    for row in read_csv(DEV / "dev_claims.csv"):
        group = "dev_only_wording" if row["template_id"] in dev_only else "seen_wording"
        counts = out.setdefault(group, {"claims": 0, "type_and_value_correct": 0, "by_type": {}})
        ok = row["claim_id"] not in wrong and row["claim_id"] not in missed
        counts["claims"] += 1
        counts["type_and_value_correct"] += ok
        t = counts["by_type"].setdefault(row["claim_type"], [0, 0])
        t[0] += ok
        t[1] += 1
    for counts in out.values():
        counts["by_type"] = {k: f"{a}/{b}" for k, (a, b) in sorted(counts["by_type"].items())}
    return {"result_file": result_path.name, "label": result["label"], **out}


if __name__ == "__main__":
    path = Path(sys.argv[1])
    summary = split(path)
    target = path.with_name(path.stem + "_by_wording.json")
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
