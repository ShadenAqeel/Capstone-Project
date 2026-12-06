"""Choose an NLI threshold on part A of dev_hard (reports d01-d10) only.

    python -m nlp.scripts.tune_threshold zero_shot|finetuned|hybrid

Part B is dropped from the claims before any model call, so no part B claim is ever scored here. Each threshold
of verification.nli.threshold_grid is scored with evalkit's own verification metric on the labeled claims of
part A. Chosen: the highest macro-F1, then the highest accuracy, then the threshold closest to 0.5. Writes
nlp/results/step4_threshold_<method>.json; copying the value into settings.yaml is a separate, visible step.
"""
import json
import sys

from nlp.data import REPO_ROOT, read_csv
from nlp.evalkit import metrics as M
from nlp.evalkit.run import gold_claim
from nlp.settings import NLP_ROOT
from nlp.verify import hybrid, nli
from nlp.verify.rules import default_tables

SETTING = {"zero_shot": "tau_zero_shot", "finetuned": "tau_finetuned", "hybrid": "tau_about_hybrid"}


def part_a_rows() -> list[dict]:
    rows = [r for r in read_csv(NLP_ROOT / "dev_hard" / "dev_claims.csv") if r["part"] == "A"]
    if not rows or any(int(r["report_file"][-6:-4]) > 10 for r in rows):
        raise SystemExit("part A must be reports d01-d10 only")
    return rows


def labels_at(method: str, prepared: list, tau: float) -> list[str]:
    out = []
    for claim, ranked, why in prepared:
        if method == "hybrid" and ranked is None:          # a single-record type: the rules answer, no threshold
            out.append(why["label"])
        elif method == "hybrid":
            out.append(hybrid.choose_and_compare(claim, ranked, why, tau)["label"])
        else:
            out.append(nli.decide(ranked, why, tau)["label"])
    return out


def prepare(method: str, rows: list[dict]) -> list:
    tables = default_tables()
    scorer = nli.zero_shot_scorer() if method == "zero_shot" else nli.finetuned_scorer()
    prepared = []
    for row in rows:
        claim = gold_claim(row)
        if method == "hybrid" and (claim["type"] in hybrid.SINGLE_RECORD or claim["type"] == "none"
                                   or not claim.get("project") or claim.get("value") is None):
            prepared.append((claim, None, hybrid.verify(claim, tables, tau=1.0)))
            continue
        ranked, why = nli.scored(claim, tables, scorer)
        prepared.append((claim, ranked, why))
    return prepared


def main(method: str) -> dict:
    if method not in SETTING:
        raise SystemExit(f"method is one of {sorted(SETTING)}")
    rows = part_a_rows()
    gold = [r["label"] for r in rows]
    prepared = prepare(method, rows)
    grid = []
    for tau in nli.cfg()["threshold_grid"]:
        s = M.verification_scores(labels_at(method, prepared, tau), gold)
        grid.append({"tau": tau, "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
                     "recall_contradicting": s["recall_contradicting"]})
    best = max(grid, key=lambda g: (g["macro_f1"], g["accuracy"], -abs(g["tau"] - 0.5)))
    out = {"what": f"threshold {SETTING[method]} for {method}, chosen on dev_hard part A gold claims only",
           "rule": "highest macro_f1, then accuracy, then closest to 0.5",
           "n_claims": len(rows), "setting": SETTING[method], "chosen": best["tau"], "grid": grid}
    if method != "zero_shot":
        out["weights"] = nli.finetuned_scorer().key
    target = REPO_ROOT / "nlp" / "results" / f"step4_threshold_{method}.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else ""), ensure_ascii=False, indent=1))
