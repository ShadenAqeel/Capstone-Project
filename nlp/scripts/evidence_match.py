"""Did a verification run use the gold evidence row? Writes <result>_evidence.json beside the result file.

For every development claim with a gold evidence_ref, the run's evidence ref is compared with it, by claim type.
Claims that got the gold label from another row are listed: their label is right, their evidence is not.

    python -m nlp.scripts.evidence_match nlp/results/dev_<label>_<time>.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

from nlp.data import read_csv
from nlp.settings import NLP_ROOT


def main(result_file: str) -> dict:
    path = Path(result_file)
    run = json.loads(path.read_text(encoding="utf-8"))
    gold = {r["claim_id"]: r for r in read_csv(NLP_ROOT / run["set"] / "dev_claims.csv")}
    total, same = Counter(), Counter()
    right_label_wrong_row = []
    for d in run["verification_details"]:
        g = gold[d["claim_id"]]
        if not g["evidence_ref"]:
            continue
        claim_type = g["claim_type"]
        total[claim_type] += 1
        ref = (d.get("evidence") or {}).get("ref")
        if ref == g["evidence_ref"]:
            same[claim_type] += 1
        elif d["predicted"] == d["gold"]:
            right_label_wrong_row.append({"claim_id": d["claim_id"], "gold_ref": g["evidence_ref"], "used_ref": ref})
    out = {"what": f"{path.stem}: evidence row chosen equals the gold evidence_ref",
           "by_type": {t: f"{same[t]}/{total[t]}" for t in sorted(total)},
           "total": f"{sum(same.values())}/{sum(total.values())}",
           "right_label_wrong_row": right_label_wrong_row}
    path.with_name(path.stem + "_evidence.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                            encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), ensure_ascii=False, indent=1))
