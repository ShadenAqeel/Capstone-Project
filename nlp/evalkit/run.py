"""Score extraction and verification on the development set or, once, on the final test.

    python -m nlp.evalkit.run --set dev --task extraction   --extractor nlp.extract.regex_v1:extract --label regex-v1
    python -m nlp.evalkit.run --set dev --task verification --verifier  nlp.verify.rules:verify      --label rules-tfidf
    python -m nlp.evalkit.run --set dev --task all --mode predicted --label system-v1

--extractor and --verifier take "module:function" with the signatures of nlp.api.extract_claims and
nlp.api.verify, so every method is scored by the same code. Results go to nlp/results/.

Both sets use the columns of data/test_claims.csv:
    claim_id, report_file, project_id, claim_text_ar, claim_type, claimed_value, label
dev:  nlp/dev/dev_claims.csv, report_file relative to nlp/dev/
dev_hard: nlp/dev_hard/dev_claims.csv, report_file relative to nlp/dev_hard/ (the development claims rewritten)
test: data/test_claims.csv,   report_file relative to data/

The test set runs only from a clean tree on a tag m2-final-*. Every test run is appended to
nlp/results/TEST_RUNS.md, so the report can state how many times the test was run.
"""
import argparse
import importlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from nlp import data
from nlp.evalkit import metrics as M
from nlp.schema import check_claim, check_verdict, normalize_value

RESULTS = data.REPO_ROOT / "nlp" / "results"
FINAL_TAG_PREFIX = "m2-final-"


def resolve(spec: str):
    module, _, name = spec.partition(":")
    if not name:
        raise SystemExit(f"expected module:function, got {spec!r}")
    return getattr(importlib.import_module(module), name)


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=data.REPO_ROOT, capture_output=True, text=True,
                              timeout=20, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def repo_state() -> dict:
    tags = [t for t in git("tag", "--points-at", "HEAD").splitlines() if t.startswith(FINAL_TAG_PREFIX)]
    return {"commit": git("rev-parse", "--short", "HEAD") or None,
            "dirty": bool(git("status", "--porcelain", "--", ".", ":(exclude)nlp/results")),
            "final_tag": tags[0] if tags else None}


def load_set(which: str) -> tuple[list[dict], Path]:
    base = data.data_dir() if which == "test" else data.REPO_ROOT / "nlp" / which
    path = base / ("test_claims.csv" if which == "test" else "dev_claims.csv")
    if not path.exists():
        raise SystemExit(f"{path} not found")
    return data.read_csv(path), base


def gold_claim(row: dict) -> dict:
    """A labeled row as a claim of the team interface: the input for verification scored on its own."""
    return {"claim": row["claim_text_ar"], "project": row["project_id"] or None, "type": row["claim_type"],
            "value": normalize_value(row["claim_type"], row["claimed_value"]), "date": None}


def run_extraction(extractor, rows: list[dict], base: Path) -> tuple[dict, list, dict]:
    by_report: dict[str, list[dict]] = {}
    for row in rows:
        by_report.setdefault(row["report_file"], []).append(row)
    pairs, details, matched_claim = [], [], {}
    n_predicted = not_located = 0
    for report_file, gold_rows in sorted(by_report.items()):
        text = (base / report_file).read_text(encoding="utf-8")
        predicted = [check_claim(c) for c in extractor(text)]
        spans = [M.locate(c["claim"], text) for c in predicted]
        not_located += sum(s is None for s in spans)
        gold_spans = [M.locate(r["claim_text_ar"], text) for r in gold_rows]
        if any(s is None for s in gold_spans):
            raise SystemExit(f"{report_file}: a labeled claim is not a substring of its report")
        found = M.match(spans, gold_spans)
        n_predicted += len(predicted)
        for p, g in found:
            pairs.append((predicted[p], gold_rows[g]))
            matched_claim[gold_rows[g]["claim_id"]] = predicted[p]
        hit_p, hit_g = {p for p, _ in found}, {g for _, g in found}
        details.append({"report_file": report_file,
                        "missed": [r["claim_id"] for i, r in enumerate(gold_rows) if i not in hit_g],
                        "spurious": [c["claim"] for i, c in enumerate(predicted) if i not in hit_p],
                        "field_errors": [{"claim_id": gold_rows[g]["claim_id"], "predicted": predicted[p],
                                          "gold_type": gold_rows[g]["claim_type"], "gold_value": gold_rows[g]["claimed_value"]}
                                         for p, g in found
                                         if predicted[p]["type"] != gold_rows[g]["claim_type"]
                                         or not M.values_equal(gold_rows[g]["claim_type"], predicted[p]["value"], gold_rows[g]["claimed_value"])]})
    scores = M.extraction_scores(pairs, n_predicted, len(rows))
    scores["reports"] = len(by_report)
    scores["predicted_not_in_text"] = not_located       # a returned sentence that is not a substring of its report
    return scores, details, matched_claim


def run_verification(verifier, rows: list[dict], claims: dict) -> tuple[dict, list]:
    """claims maps claim_id -> claim dict. A row without one (never extracted) gets the label "missed"."""
    predicted, details = [], []
    for row in rows:
        claim = claims.get(row["claim_id"])
        verdict = check_verdict(verifier(claim)) if claim is not None else {"label": "missed", "evidence": None, "reason": "claim not extracted"}
        predicted.append(verdict["label"])
        details.append({"claim_id": row["claim_id"], "claim_type": row["claim_type"], "gold": row["label"],
                        "predicted": verdict["label"], "evidence": verdict["evidence"], "reason": verdict["reason"]})
    scores = M.verification_scores(predicted, [r["label"] for r in rows])
    by_type: dict[str, list[int]] = {}
    for row, label in zip(rows, predicted, strict=True):
        by_type.setdefault(row["claim_type"], []).append(int(label == row["label"]))
    scores["correct_by_claim_type"] = {t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_type.items())}
    return scores, details


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", dest="which", choices=("dev", "dev_hard", "dev_probe", "dev_probe2", "dev_probe3", "test"), default="dev")
    p.add_argument("--task", choices=("extraction", "verification", "all"), default="all")
    p.add_argument("--mode", choices=("gold", "predicted"), default="gold",
                   help="verification input: the labeled claims (verification alone) or the extracted ones (end to end)")
    p.add_argument("--extractor", default="nlp.api:extract_claims")
    p.add_argument("--verifier", default="nlp.api:verify")
    p.add_argument("--label", required=True, help="short name of the method, e.g. regex-v1")
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    state = repo_state()
    if args.which == "test" and (state["dirty"] or not state["final_tag"]):
        raise SystemExit(f"The final test runs only from a clean tree on a tag {FINAL_TAG_PREFIX}*. "
                         "Freeze first: commit everything, then tag.")
    if args.which == "test" and args.no_save:
        raise SystemExit("A test run is always saved and counted.")
    rows, base = load_set(args.which)
    result = {"label": args.label, "set": args.which, "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "repo": state, "n_claims": len(rows), "extractor": args.extractor, "verifier": args.verifier, "mode": args.mode}

    matched_claim = None
    if args.task in ("extraction", "all") or args.mode == "predicted":
        scores, details, matched_claim = run_extraction(resolve(args.extractor), rows, base)
        result["extraction"], result["extraction_details"] = scores, details
    if args.task in ("verification", "all"):
        claims = matched_claim if args.mode == "predicted" else {r["claim_id"]: gold_claim(r) for r in rows}
        scores, details = run_verification(resolve(args.verifier), rows, claims)
        result["verification"], result["verification_details"] = scores, details

    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_details")}, ensure_ascii=False, indent=2))
    if not args.no_save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        target = RESULTS / f"{args.which}_{args.label}_{stamp}.json"
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved: {target}")
        if args.which == "test":
            with open(RESULTS / "TEST_RUNS.md", "a", encoding="utf-8") as log:
                log.write(f"- {result['time_utc']} | {args.label} | task {args.task}, mode {args.mode} | "
                          f"tag {state['final_tag']} | commit {state['commit']} | {target.name}\n")
    return result


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
