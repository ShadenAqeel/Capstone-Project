"""Split a dev_hard result by part: A (reports d01-d10) and B (d11-d20), by claim type. Outside evalkit; it uses
evalkit's own verification metric on each part so the numbers mean the same as in the result file.

    python -m nlp.scripts.by_part nlp/results/dev_hard_<label>_<time>.json [--exclude d12-c1,d13-c3]

Extraction: a claim counts as correct when it was matched and its type and value are right. Verification: the
labels in verification_details, scored per part. Writes <result>_by_part.json next to the result; with
--exclude, the listed claims are left out and the file is <result>_by_part_excluding.json (it names them).
"""
import json
import sys
from pathlib import Path

from nlp.data import REPO_ROOT, read_csv
from nlp.evalkit import metrics as M


def split(result_path: Path, exclude: frozenset[str] = frozenset()) -> dict:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    rows = [r for r in read_csv(REPO_ROOT / "nlp" / result["set"] / "dev_claims.csv") if r["claim_id"] not in exclude]
    part_of = {r["claim_id"]: r["part"] for r in rows}
    out: dict = {"what": f"{result_path.stem} by part (A: d01-d10, B: d11-d20)", "excluded": sorted(exclude)}
    for part in sorted(set(part_of.values())):
        ids = [r for r in rows if r["part"] == part]
        block: dict = {"claims": len(ids)}
        if "extraction_details" in result:
            wrong = {e["claim_id"] for d in result["extraction_details"] for e in d["field_errors"]}
            missed = {c for d in result["extraction_details"] for c in d["missed"]}
            by_type: dict[str, list[int]] = {}
            for r in ids:
                by_type.setdefault(r["claim_type"], []).append(int(r["claim_id"] not in wrong | missed))
            block["extraction_type_and_value_correct"] = f"{sum(sum(v) for v in by_type.values())}/{len(ids)}"
            block["extraction_by_type"] = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_type.items())}
        if "verification_details" in result:
            details = [d for d in result["verification_details"] if part_of.get(d["claim_id"]) == part]
            scores = M.verification_scores([d["predicted"] for d in details], [d["gold"] for d in details])
            block["verification"] = {k: scores[k] for k in ("n", "accuracy", "macro_f1", "recall_contradicting")}
            by_type = {}
            for d in details:
                by_type.setdefault(d["claim_type"], []).append(int(d["predicted"] == d["gold"]))
            block["verification_by_type"] = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_type.items())}
        out[part] = block
    return out


def main(path: str, exclude: frozenset[str] = frozenset()) -> dict:
    result_path = Path(path)
    out = split(result_path, exclude)
    suffix = "_by_part_excluding.json" if exclude else "_by_part.json"
    result_path.with_name(result_path.stem + suffix).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    excluded = frozenset(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[2] == "--exclude" else frozenset()
    print(json.dumps(main(sys.argv[1], excluded), ensure_ascii=False, indent=1))
