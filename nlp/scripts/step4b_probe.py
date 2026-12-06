"""Step 4b: the four verifiers on dev_probe, and what the fine-tuned model and the hybrid got wrong.

    python -m nlp.scripts.step4b_probe

Reads the newest dev_probe result file of each label; changes no method and no setting. Writes
nlp/results/step4b_comparison.json (scores and correct by claim type, labeled and end to end) and
nlp/results/step4b_probe_errors.json:
- every wrong verdict of nli-finetuned and hybrid, labeled and end to end: claim id, type, gold and predicted label,
  the record chosen and the gold record, and the fine-tuned model's pair scores for every candidate record
  (P(entailment), P(neutral), P(contradiction), 1 - P(neutral)), read from the NLI cache. The verdict is decided again
  from those scores and must equal the one in the result file. Hybrid claims of a single-record type are decided by
  the rules alone; their pair scores are listed but were not used.
- the extraction field errors of llm-v1 (type or value differs from the label).
End to end, the claims are llm-v1's, re-extracted from its cache through evalkit's own matching.
Each output file carries the repository state it was written from. The verdicts are decided again with the code
checked out, so the script reproduces the s4b files only at their commit (2088a98 code); later code stops it.
"""
import json

from nlp.data import REPO_ROOT
from nlp.evalkit.run import load_set, repo_state, run_extraction
from nlp.extract import llm_v1
from nlp.schema import normalize_value
from nlp.verify import hybrid, nli
from nlp.verify.rules import default_tables

RESULTS = REPO_ROOT / "nlp" / "results"
SET = "dev_probe"
VERIFIERS = {  # name -> (labeled label, end to end label)
    "rules-tfidf-v4 (baseline)": ("s4b-rules-tfidf-v4", "s4b-system-llm-rules-tfidf-v4"),
    "nli-zero-shot": ("s4b-nli-zero-shot", "s4b-system-llm-nli-zero-shot"),
    "nli-finetuned": ("s4b-nli-finetuned", "s4b-system-llm-nli-finetuned"),
    "hybrid": ("s4b-hybrid", "s4b-system-llm-hybrid"),
}
EXTRACTION = {"llm-v1": "s4b-llm-v1", "regex-v2": "s4b-regex-v2"}


def newest(label: str) -> tuple[str, dict]:
    files = sorted(p for p in RESULTS.glob(f"{SET}_{label}_2*.json")
                   if not p.stem.endswith(("_evidence", "_stats", "_by_part")))
    if not files:
        raise SystemExit(f"no {SET} result for {label}")
    return files[-1].name, json.loads(files[-1].read_text(encoding="utf-8"))


def comparison() -> dict:
    out: dict = {"what": "step 4b: verifiers on dev_probe (32 claims, 3 reports), labeled claims and end to end "
                         "(extractor llm-v1); extraction alone for llm-v1 and regex-v2",
                 "verifiers": {}, "extraction": {}}
    for name, labels in VERIFIERS.items():
        out["verifiers"][name] = {}
        for mode, label in zip(("labeled", "end_to_end"), labels, strict=True):
            file, run = newest(label)
            v = run["verification"]
            out["verifiers"][name][mode] = {"file": file, "commit": run["repo"]["commit"], "dirty": run["repo"]["dirty"],
                                            "n": v["n"], "accuracy": v["accuracy"], "macro_f1": v["macro_f1"],
                                            "recall_contradicting": v["recall_contradicting"],
                                            "by_type": v["correct_by_claim_type"]}
    for name, label in EXTRACTION.items():
        file, run = newest(label)
        e = run["extraction"]
        out["extraction"][name] = {"file": file, "commit": run["repo"]["commit"], "dirty": run["repo"]["dirty"],
                                   **{k: e[k] for k in ("n_gold", "n_predicted", "matched", "spurious", "missed",
                                                        "detection", "field_accuracy", "all_fields_correct")}}
    return out


def gold_claim(row: dict) -> dict:
    return {"claim": row["claim_text_ar"], "project": row["project_id"] or None, "type": row["claim_type"],
            "value": normalize_value(row["claim_type"], row["claimed_value"]), "date": None}


def pair_scores(ranked: list) -> list[dict]:
    return [{"ref": c.evidence["ref"], "value": c.evidence["value"], "entailment": round(p[0], 4),
             "neutral": round(p[1], 4), "contradiction": round(p[2], 4), "about": round(nli.about(p), 4)}
            for c, p in ranked]


def errors() -> dict:
    rows, base = load_set(SET)
    gold = {r["claim_id"]: r for r in rows}
    tables = default_tables()
    scorer = nli.finetuned_scorer()
    tau_ft, tau_hy = nli.threshold("tau_finetuned"), nli.threshold("tau_about_hybrid")
    _, _, extracted = run_extraction(llm_v1.extract, rows, base)
    out: dict = {"what": f"{SET}: wrong verdicts of nli-finetuned and hybrid, with the fine-tuned pair scores; "
                         "extraction field errors of llm-v1",
                 "tau_finetuned": tau_ft, "tau_about_hybrid": tau_hy, "wrong_verdicts": {}}
    for name in ("nli-finetuned", "hybrid"):
        for mode, label in zip(("labeled", "end_to_end"), VERIFIERS[name], strict=True):
            file, run = newest(label)
            listed = []
            for d in run["verification_details"]:
                if d["predicted"] == d["gold"]:
                    continue
                g = gold[d["claim_id"]]
                claim = gold_claim(g) if mode == "labeled" else extracted.get(d["claim_id"])
                item = {"claim_id": d["claim_id"], "claim_type": d["claim_type"], "gold": d["gold"],
                        "predicted": d["predicted"], "chosen_record": d["evidence"],
                        "gold_record": g["evidence_ref"] or None, "gold_value": g["true_value"] or None,
                        "reason": d["reason"]}
                if claim is None:
                    item["pair_scores"] = None
                    listed.append(item)
                    continue
                if mode == "end_to_end":
                    item["extracted"] = {"type": claim["type"], "value": claim["value"]}
                ranked, why = nli.scored(claim, tables, scorer)
                item["pair_scores"] = pair_scores(ranked) or why
                if name == "nli-finetuned":
                    again = nli.decide(ranked, why, tau_ft)["label"]
                else:
                    if claim["type"] in hybrid.SINGLE_RECORD or claim["type"] == "none" or not claim.get("project"):
                        item["note"] = "decided by the rules alone; pair scores not used"
                    elif claim.get("value") is None:
                        item["note"] = "no value read from the claim: decided without the model; pair scores not used"
                    again = hybrid.verify(claim, tables)["label"]
                if again != d["predicted"]:
                    raise SystemExit(f"{name} {mode} {d['claim_id']}: decided again as {again}, file says {d['predicted']}")
                listed.append(item)
            out["wrong_verdicts"][f"{name} {mode}"] = {"file": file, "count": f"{len(listed)}/{len(run['verification_details'])}",
                                                       "claims": listed}
    file, run = newest(EXTRACTION["llm-v1"])
    field_errors = [dict(e, claim_text=gold[e["claim_id"]]["claim_text_ar"])
                    for d in run["extraction_details"] for e in d["field_errors"]]
    out["llm_v1_field_errors"] = {"file": file, "count": f"{len(field_errors)}/{run['extraction']['matched']}",
                                  "errors": field_errors}
    return out


def main() -> None:
    for name, payload in (("step4b_comparison.json", comparison()), ("step4b_probe_errors.json", errors())):
        payload["repo"] = repo_state()
        (RESULTS / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"saved: {RESULTS / name}")


if __name__ == "__main__":
    main()
