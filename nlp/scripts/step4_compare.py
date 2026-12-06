"""The step 4 comparison: four verifiers on dev_hard and dev, labeled claims and end to end with llm-v1.

    python -m nlp.scripts.step4_compare

For each (verifier, set, mode) the newest result file of its label is used. Only score fields are copied: the
verification block (accuracy, macro-F1, recall of contradicting, correct by claim type) and, for dev_hard, the
_by_part.json scores of parts A and B. No claim, sentence or detail is read. Part A chose every threshold; part B
is the clean number. Fine-tuned and hybrid rows carry the seed spread of step4_train_report.json (validation-pair
scores over three seeds; dev_hard is scored with the first seed only). Writes nlp/results/step4_comparison.json.
"""
import json

from nlp.data import REPO_ROOT

RESULTS = REPO_ROOT / "nlp" / "results"
LABELS = {   # verifier -> set -> mode -> result label
    "rules-tfidf-v4 (baseline)": {
        "dev_hard": {"labeled": "dh2-rules-tfidf-v4-tn3", "end_to_end": "dh2-system-llm-rules-tn3"},
        "dev": {"labeled": "rules-tfidf-v4-tn3", "end_to_end": "system-llm-rules-tn3"}},
    "nli-zero-shot": {s: {"labeled": "s4-nli-zero-shot-fp32", "end_to_end": "s4-system-llm-nli-zero-shot-fp32"}
                      for s in ("dev_hard", "dev")},
    "nli-finetuned": {s: {"labeled": "s4-nli-finetuned", "end_to_end": "s4-system-llm-nli-finetuned"}
                      for s in ("dev_hard", "dev")},
    "hybrid": {s: {"labeled": "s4-hybrid", "end_to_end": "s4-system-llm-hybrid"} for s in ("dev_hard", "dev")},
}


def newest(which: str, label: str):
    files = sorted(p for p in RESULTS.glob(f"{which}_{label}_2*.json")
                   if not p.stem.endswith(("_by_part", "_evidence", "_stats", "_excluding")))
    return files[-1] if files else None


def block(which: str, label: str) -> dict | None:
    path = newest(which, label)
    if path is None:
        return None
    v = json.loads(path.read_text(encoding="utf-8"))["verification"]
    out = {"file": path.name, "n": v["n"], "accuracy": v["accuracy"], "macro_f1": v["macro_f1"],
           "recall_contradicting": v["recall_contradicting"], "by_type": v["correct_by_claim_type"]}
    part_file = path.with_name(path.stem + "_by_part.json")
    if which == "dev_hard" and part_file.exists():
        parts = json.loads(part_file.read_text(encoding="utf-8"))
        out["by_part"] = {p: {**parts[p]["verification"], "by_type": parts[p]["verification_by_type"]} for p in ("A", "B")}
    return out


def main() -> dict:
    train = RESULTS / "step4_train_report.json"
    spread = json.loads(train.read_text(encoding="utf-8"))["spread_over_seeds"] if train.exists() else None
    out = {"what": "step 4: verifiers compared on dev_hard and dev, labeled claims and end to end (extractor llm-v1)",
           "notes": ["part A of dev_hard chose every threshold; part B is the clean number",
                     "dev shares templates with the training pairs: fine-tuned and hybrid scores on dev say little",
                     "seed_spread: validation-pair scores over three seeds (step4_train_report.json); the "
                     "development sets are scored with the first seed's weights only"],
           "verifiers": {}}
    for name, sets in LABELS.items():
        out["verifiers"][name] = {s: {m: block(s, label) for m, label in modes.items()} for s, modes in sets.items()}
        if name in ("nli-finetuned", "hybrid") and spread:
            out["verifiers"][name]["seed_spread_on_check_pairs"] = spread
    (RESULTS / "step4_comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    result = main()
    for name, sets in result["verifiers"].items():
        for s in ("dev_hard", "dev"):
            for m in ("labeled", "end_to_end"):
                b = sets[s][m]
                if b:
                    parts = (f" A {b['by_part']['A']['accuracy']} B {b['by_part']['B']['accuracy']}"
                             if "by_part" in b else "")
                    print(f"{name:28} {s:8} {m:10} acc {b['accuracy']} mF1 {b['macro_f1']}{parts}")
