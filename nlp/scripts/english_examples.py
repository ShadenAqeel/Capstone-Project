"""Run both extractors on the English key_issues of a few val-project reports (SPEC step 2, qualitative only).

    python -m nlp.scripts.english_examples

There are no labels for English text, so nothing is scored: the output is kept as an example for the report.
Reports: val projects only, key_issues of 400 to 1,500 characters that mention an amount or a percentage,
the first three by doc_id. Output: nlp/results/step2_english_examples.json.
"""
import json
import re

from nlp import data
from nlp.extract import llm_v1, regex_v1

OUT = data.REPO_ROOT / "nlp" / "results" / "step2_english_examples.json"


def main(n: int = 3) -> None:
    val = data.projects_in("val")
    rows = [r for r in data.read_csv(data.data_dir() / "reports.csv")
            if r["project_id"] in val and 400 <= len(r["key_issues"]) <= 1500
            and re.search(r"US\$|USD|percent|%", r["key_issues"])]
    chosen = sorted(rows, key=lambda r: r["doc_id"])[:n]
    examples = []
    for r in chosen:
        text = r["key_issues"]
        examples.append({"doc_id": r["doc_id"], "project_id": r["project_id"], "text": text,
                         "regex": regex_v1.extract(text), "llm": llm_v1.extract(text)})
    from nlp.evalkit.run import repo_state
    OUT.write_text(json.dumps({"what": __doc__.strip().splitlines()[0], "repo": repo_state(), "examples": examples,
                               "llm_run_stats": llm_v1.run_stats()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(examples)} reports -> {OUT}")


if __name__ == "__main__":
    main()
