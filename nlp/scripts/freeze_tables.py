"""The development tables of the freeze (step 5): every method scored once at the freeze commit (labels fz-*).

    python -m nlp.scripts.freeze_tables [--prefix fz]

Reads the newest result file of each fz label on dev_hard, dev_probe, dev_probe2 and dev_probe3 and copies its scores:
extraction (llm-v1, regex-v2), verification labeled and end to end (four verifiers with llm-v1, rules-tfidf with
regex-v2), by claim type. dev_hard is also given for part B (reports d11-d20) through nlp.scripts.by_part. Writes
nlp/results/freeze_dev_tables.json and prints the same tables as Markdown (for nlp/RESULTS.md). No claim, sentence
or detail is printed.
"""
import argparse
import json

from nlp.data import REPO_ROOT
from nlp.evalkit.run import repo_state
from nlp.scripts.by_part import split

RESULTS = REPO_ROOT / "nlp" / "results"
SETS = ("dev_hard", "dev_probe", "dev_probe2", "dev_probe3")
EXTRACTORS = ("llm-v1", "regex-v2")
VERIFIERS = {"rules-tfidf (baseline)": "rules-tfidf-v4", "nli-zero-shot": "nli-zero-shot",
             "nli-finetuned": "nli-finetuned", "hybrid (delivered)": "hybrid"}
TYPES = ("disbursed", "pct", "closing", "closing_original", "rating", "indicator", "action_status", "action_owner",
         "task_finish", "task_status", "none")


def newest(which: str, label: str):
    files = sorted(p for p in RESULTS.glob(f"{which}_{label}_2*.json")
                   if not p.stem.endswith(("_by_part", "_evidence", "_stats", "_excluding")))
    if not files:
        raise SystemExit(f"no {which} result for {label}")
    return files[-1]


def verification(which: str, label: str) -> dict:
    path = newest(which, label)
    run = json.loads(path.read_text(encoding="utf-8"))
    v, det = run["verification"], run["verification_details"]
    out = {"file": path.name, "commit": run["repo"]["commit"], "dirty": run["repo"]["dirty"],
           "correct": f"{sum(d['predicted'] == d['gold'] for d in det)}/{v['n']}", "accuracy": v["accuracy"],
           "macro_f1": v["macro_f1"], "recall_contradicting": v["recall_contradicting"],
           "by_type": v["correct_by_claim_type"]}
    if which == "dev_hard":
        b = split(path)["B"]
        out["part_b"] = {**b["verification"], "by_type": b["verification_by_type"]}
    return out


def extraction(which: str, label: str) -> dict:
    path = newest(which, label)
    run = json.loads(path.read_text(encoding="utf-8"))
    e, m = run["extraction"], run["extraction"]["matched"]
    out = {"file": path.name, "commit": run["repo"]["commit"], "dirty": run["repo"]["dirty"],
           "precision": e["detection"]["precision"], "recall": e["detection"]["recall"],
           "matched": f"{m}/{e['n_gold']}", "predicted": e["n_predicted"],
           "type": f"{round(e['field_accuracy']['type'] * m)}/{m}", "value": f"{round(e['field_accuracy']['value'] * m)}/{m}",
           "all_fields": e["all_fields_correct"]["matched"]}
    if which == "dev_hard":
        out["part_b_type_and_value"] = split(path)["B"]["extraction_type_and_value_correct"]
    return out


def tables(prefix: str) -> dict:
    out: dict = {"what": f"development tables at the freeze: labels {prefix}-*", "sets": {}}
    for which in SETS:
        block: dict = {"extraction": {n: extraction(which, f"{prefix}-{n}") for n in EXTRACTORS}, "verification": {}}
        for name, suffix in VERIFIERS.items():
            block["verification"][name] = {"labeled": verification(which, f"{prefix}-{suffix}"),
                                           "end_to_end_llm_v1": verification(which, f"{prefix}-system-llm-{suffix}")}
        block["verification"]["rules-tfidf (baseline)"]["end_to_end_regex_v2"] = \
            verification(which, f"{prefix}-system-regex-rules-tfidf-v4")
        out["sets"][which] = block
    return out


def markdown(t: dict) -> str:
    lines = []
    for which, block in t["sets"].items():
        lines += [f"#### {which}", "", "Extraction", "",
                  "| Extractor | Precision | Recall | Type | Value | All fields | Result file |", "|---|---|---|---|---|---|---|"]
        for name, e in block["extraction"].items():
            lines.append(f"| {name} | {e['precision']} | {e['recall']} ({e['matched']}) | {e['type']} | {e['value']} | "
                         f"{e['all_fields']} | {e['file']} |")
        if which == "dev_hard":
            lines += ["", "Part B, type and value right: " + ", ".join(
                f"{n} {e['part_b_type_and_value']}" for n, e in block["extraction"].items())]
        lines += ["", "Verification", "", "| Verifier | Input | Correct | Accuracy | Macro-F1 | Recall contradicting |"
                  + (" Part B correct (accuracy) |" if which == "dev_hard" else ""),
                  "|---|---|---|---|---|---|" + ("---|" if which == "dev_hard" else "")]
        for name, modes in block["verification"].items():
            for mode, v in modes.items():
                shown = {"labeled": "labeled claims", "end_to_end_llm_v1": "end to end, llm-v1",
                         "end_to_end_regex_v2": "end to end, regex-v2"}[mode]
                row = f"| {name} | {shown} | {v['correct']} | {v['accuracy']} | {v['macro_f1']} | {v['recall_contradicting']} |"
                if which == "dev_hard":
                    b = v["part_b"]
                    row += f" {round(b['accuracy'] * b['n'])}/{b['n']} ({b['accuracy']}) |"
                lines.append(row)
        lines += ["", "Correct by claim type", "", "| Verifier | Input | " + " | ".join(TYPES) + " |",
                  "|---|---|" + "---|" * len(TYPES)]
        for name, modes in block["verification"].items():
            for mode, v in modes.items():
                shown = {"labeled": "labeled", "end_to_end_llm_v1": "e2e llm-v1", "end_to_end_regex_v2": "e2e regex-v2"}[mode]
                lines.append(f"| {name} | {shown} | " + " | ".join(v["by_type"].get(k, "-") for k in TYPES) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", default="fz2")
    a = p.parse_args()
    t = tables(a.prefix)
    t["repo"] = repo_state()
    (RESULTS / "freeze_dev_tables.json").write_text(json.dumps(t, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(markdown(t))


if __name__ == "__main__":
    main()
